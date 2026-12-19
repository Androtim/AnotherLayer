#![forbid(unsafe_code)]
//! Deterministic CPU-only mutation, forwarder-graph, API-Set, ordinal, and CodeView debug
//! path hardening suite for `al-runtime` safe parsers (`export_forwarder` and loader bridges).
//!
//! Strictly CPU-only and offline (zero FFI calls, zero GPU/network access). Uses a
//! zero-dependency `splitmix64` PRNG to fuzz and verify:
//! - Forwarded export string parsing (`Dll.Sym`, `Dll.#Ordinal`, malformed boundaries)
//! - Runtime forwarder graph resolution (`resolve_runtime_export`): self/multi-hop/mixed HLE cycles,
//!   exact `MAX_EXPORT_FORWARD_DEPTH` (16) boundary, ordinal hints, RVA/base-addr overflow guards
//! - `find_guest_module`, `synthetic_parent_dll_fallback`, and API-Set contract normalization
//! - `ModuleDebugId::from_codeview`, `strip_pdb_directory_prefix`, `get_module_debug_id`, and
//!   `get_module_debug_id_from_mapped` on mutated PE64 buffers.

use al_hle::resolve_ordinal_symbol;
use al_loader::debug_exports::{
    parse_forwarder_string, strip_pdb_directory_prefix, CodeViewRsds, ExportDirectory, ExportEntry,
    ExportTarget, ForwardedSymbol, CODEVIEW_RSDS_SIGNATURE, IMAGE_DEBUG_DIRECTORY_SIZE,
    IMAGE_DEBUG_TYPE_CODEVIEW, MAX_EXPORT_FORWARD_DEPTH,
};
use al_loader::{
    canonical_module_name, is_api_set_name, normalize_dll_name, Pe64Image, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use al_runtime::export_forwarder::{
    build_synthetic_hle_forward_dirs, find_guest_module, get_module_debug_id,
    get_module_debug_id_from_mapped, resolve_runtime_export, synthetic_parent_dll_fallback,
    ExportLookupStart, ExportResolveFailure, GuestModuleExportRecord, HleExportLookup,
    ModuleDebugId,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn random_adversarial_text(&mut self, frags: &[&str], max_len: usize) -> String {
        let count = 1 + self.next_usize(10);
        let mut out = String::new();
        for _ in 0..count {
            if out.len() >= max_len {
                break;
            }
            if self.next_usize(4) == 0 {
                let b = (self.next_u64() & 0x7F) as u8;
                out.push(b as char);
            } else {
                out.push_str(frags[self.next_usize(frags.len())]);
            }
        }
        let mut cut = out.len().min(max_len);
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out
    }

    fn mutate_bytes(&mut self, seed: &[u8]) -> Vec<u8> {
        if seed.is_empty() {
            return Vec::new();
        }
        let mut out = seed.to_vec();
        let ops = 1 + self.next_usize(4);
        for _ in 0..ops {
            if out.is_empty() {
                break;
            }
            match self.next_usize(5) {
                0 => {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= 1u8 << self.next_usize(8);
                }
                1 if out.len() >= 4 => {
                    let poisons = [0xFFFF_FFFFu32, 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32];
                    let off = self.next_usize(out.len() - 3);
                    let val = poisons[self.next_usize(poisons.len())];
                    out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                2 => {
                    let new_len = self.next_usize(out.len());
                    out.truncate(new_len);
                }
                3 => {
                    let extra = 1 + self.next_usize(16);
                    for _ in 0..extra {
                        out.push(self.next_u64() as u8);
                    }
                }
                _ => {
                    let idx = self.next_usize(out.len());
                    out[idx] = self.next_u64() as u8;
                }
            }
        }
        out
    }
}

struct FuzzHleLookup {
    synthetic_dlls: BTreeSet<String>,
    pre_emitted: BTreeMap<(String, String), u64>,
    direct: BTreeMap<(String, String), u64>,
}

impl FuzzHleLookup {
    fn new() -> Self {
        let mut synthetic_dlls = BTreeSet::new();
        for dll in [
            "kernel32.dll",
            "kernelbase.dll",
            "ntdll.dll",
            "ws2_32.dll",
            "wsock32.dll",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
            "d3d12.dll",
            "d3d12core.dll",
            "ucrtbase.dll",
            "user32.dll",
            "advapi32.dll",
            "shell32.dll",
        ] {
            synthetic_dlls.insert(dll.to_owned());
        }
        let mut pre_emitted = BTreeMap::new();
        pre_emitted.insert(
            ("kernel32.dll".to_owned(), "VirtualAlloc".to_owned()),
            0x7FFF_1000,
        );
        pre_emitted.insert(("ws2_32.dll".to_owned(), "#115".to_owned()), 0x7FFF_2000);
        pre_emitted.insert(
            ("ws2_32.dll".to_owned(), "WSAStartup".to_owned()),
            0x7FFF_2000,
        );

        let mut direct = BTreeMap::new();
        direct.insert(
            ("ntdll.dll".to_owned(), "RtlEnterCriticalSection".to_owned()),
            0x7FFF_3000,
        );
        direct.insert(
            ("d3d12.dll".to_owned(), "D3D12CreateDevice".to_owned()),
            0x7FFF_4000,
        );
        direct.insert(
            (
                "vcruntime140.dll".to_owned(),
                "__C_specific_handler".to_owned(),
            ),
            0x7FFF_5000,
        );

        Self {
            synthetic_dlls,
            pre_emitted,
            direct,
        }
    }
}

impl HleExportLookup for FuzzHleLookup {
    fn has_synthetic_dll(&self, canonical_dll: &str) -> bool {
        self.synthetic_dlls.contains(canonical_dll)
    }

    fn lookup_pre_emitted_thunk(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        self.pre_emitted
            .get(&(canonical_dll.to_owned(), symbol_name.to_owned()))
            .copied()
    }

    fn lookup_direct_export(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        self.direct
            .get(&(canonical_dll.to_owned(), symbol_name.to_owned()))
            .copied()
    }
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn build_minimal_pe64_with_codeview(pdb_path: &str) -> Vec<u8> {
    let mut rdata = Vec::new();
    let mut rsds = Vec::new();
    rsds.extend_from_slice(&CODEVIEW_RSDS_SIGNATURE);
    rsds.extend_from_slice(&[0x11u8; 16]);
    rsds.extend_from_slice(&3u32.to_le_bytes());
    rsds.extend_from_slice(pdb_path.as_bytes());
    rsds.push(0);

    let dir_va = 0x2000u32;
    let rsds_offset = IMAGE_DEBUG_DIRECTORY_SIZE;
    let rsds_va = dir_va + (rsds_offset as u32);
    let rsds_file = 0x600u32 + (rsds_offset as u32);

    rdata.resize(rsds_offset + rsds.len(), 0);
    write_u32(&mut rdata, 12, IMAGE_DEBUG_TYPE_CODEVIEW);
    write_u32(&mut rdata, 16, rsds.len() as u32);
    write_u32(&mut rdata, 20, rsds_va);
    write_u32(&mut rdata, 24, rsds_file);
    rdata[rsds_offset..].copy_from_slice(&rsds);

    let pe_off = 0x80usize;
    let opt_size = 112 + 16 * 8;
    let size_of_headers = 0x400usize;
    let rdata_file_off = 0x600usize;
    let rdata_raw_size = rdata.len().div_ceil(0x200).max(1) * 0x200;
    let size_of_image = (0x2000 + rdata_raw_size).div_ceil(0x1000) * 0x1000;

    let mut pe = vec![0u8; rdata_file_off + rdata_raw_size];
    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, pe_off as u32);
    write_u32(&mut pe, pe_off, IMAGE_NT_SIGNATURE);

    let coff = pe_off + 4;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 2);
    write_u16(&mut pe, coff + 16, opt_size as u16);
    write_u16(&mut pe, coff + 18, 0x2022);

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut pe, opt + 4, 0x200);
    write_u64(&mut pe, opt + 24, 0x0001_8000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(&mut pe, opt + 56, size_of_image as u32);
    write_u32(&mut pe, opt + 60, size_of_headers as u32);
    write_u16(&mut pe, opt + 68, 3);
    write_u32(&mut pe, opt + 108, 16);

    let dbg_dd = opt + 112 + 6 * 8;
    write_u32(&mut pe, dbg_dd, dir_va);
    write_u32(&mut pe, dbg_dd + 4, IMAGE_DEBUG_DIRECTORY_SIZE as u32);

    let sec0 = opt + opt_size;
    pe[sec0..sec0 + 5].copy_from_slice(b".text");
    write_u32(&mut pe, sec0 + 8, 0x200);
    write_u32(&mut pe, sec0 + 12, 0x1000);
    write_u32(&mut pe, sec0 + 16, 0x200);
    write_u32(&mut pe, sec0 + 20, 0x400);
    write_u32(&mut pe, sec0 + 36, 0x6000_0020);

    let sec1 = sec0 + 40;
    pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut pe, sec1 + 8, rdata.len().max(0x200) as u32);
    write_u32(&mut pe, sec1 + 12, dir_va);
    write_u32(&mut pe, sec1 + 16, rdata_raw_size as u32);
    write_u32(&mut pe, sec1 + 20, rdata_file_off as u32);
    write_u32(&mut pe, sec1 + 36, 0x4000_0040);

    pe[rdata_file_off..rdata_file_off + rdata.len()].copy_from_slice(&rdata);
    pe
}

#[test]
fn export_forwarder_apiset_and_codeview_fuzz_hardening_under_one_second() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0151_E890_F00D_0002);

    let synthetic_fwds = build_synthetic_hle_forward_dirs();
    assert!(synthetic_fwds.contains_key("kernel32.dll"));
    assert!(synthetic_fwds.contains_key("kernelbase.dll"));
    let hle = FuzzHleLookup::new();

    // 1. Fuzz forwarded export strings, ordinals, and API-Set normalization.
    let fwd_frags = [
        "NTDLL",
        "kernel32",
        "api-ms-win-core-synch-l1-2-0",
        "ext-ms-win-ntuser-window-l1-1-0",
        ".",
        "#",
        "0",
        "1",
        "65535",
        "65536",
        "999999",
        "-1",
        "RtlEnterCriticalSection",
        " ",
        "\0",
        "/",
        "\\",
        ".dll",
        "l--0",
    ];
    for i in 0..2000 {
        let s = if i == 0 {
            format!("{}.{}", "A".repeat(4096), "B".repeat(256))
        } else {
            rng.random_adversarial_text(&fwd_frags, 96)
        };
        let _ = parse_forwarder_string(&s);
        let _ = is_api_set_name(&s);
        let _ = normalize_dll_name(&s);
        let _ = canonical_module_name(&s);
        let _ = synthetic_parent_dll_fallback(&s);
        let _ = resolve_ordinal_symbol(&s, rng.next_u16());
    }

    // Verify invalid ordinals & boundary forwarder strings reject cleanly.
    assert!(parse_forwarder_string("").is_err());
    assert!(parse_forwarder_string("NTDLL.").is_err());
    assert!(parse_forwarder_string(".Sym").is_err());
    assert!(parse_forwarder_string("NTDLL.#").is_err());
    assert_eq!(
        parse_forwarder_string("NTDLL.#0").expect("#0 parses as u16 ordinal 0"),
        ("NTDLL".to_owned(), ForwardedSymbol::Ordinal(0))
    );
    assert!(parse_forwarder_string("NTDLL.#65536").is_err());
    assert!(parse_forwarder_string("NTDLL.#abc").is_err());
    assert!(parse_forwarder_string("NTDLL.RtlEnterCriticalSection").is_ok());
    assert!(parse_forwarder_string("WS2_32.#115").is_ok());

    // 2. Fuzz randomized guest forwarder graphs + mixed Guest/HLE cycles & depth bounds.
    let mod_names = [
        "alpha.dll",
        "BETA.DLL",
        "gamma",
        "kernelbase.dll",
        "api-ms-win-core-memory-l1-1-0.dll",
        "empty_exports.dll",
        "overflow_base.dll",
        "d3d12core.dll",
    ];
    let sym_pool = [
        "Fn0",
        "Fn1",
        "Fn2",
        "Fn3",
        "VirtualAlloc",
        "EnterCriticalSection",
        "D3D12CreateDevice",
        "MissingSym",
    ];

    for round in 0..500 {
        let count = 2 + rng.next_usize(18);
        let mut guests = Vec::with_capacity(count);
        for m in 0..count {
            let mut entries = Vec::new();
            let num_exports = 1 + rng.next_usize(5);
            for e in 0..num_exports {
                let ord = (e as u32) + 1;
                let name = if (e & 1) == 0 || e == 0 {
                    Some(sym_pool[(m + e + round) % sym_pool.len()].to_owned())
                } else {
                    None
                };
                let target = match rng.next_usize(6) {
                    0 => ExportTarget::LocalRva(0),        // Invalid RVA 0
                    1 => ExportTarget::LocalRva(0x2_0000), // >= image_size
                    2 => ExportTarget::LocalRva(0x1200),   // Valid RVA (unless overflow_base)
                    3 => {
                        let next_m = rng.next_usize(count);
                        let dll = if (next_m & 1) == 0 {
                            format!("mod{next_m}.dll")
                        } else {
                            format!("MOD{next_m}")
                        };
                        let sym = if rng.next_usize(3) == 0 {
                            ForwardedSymbol::Ordinal(1 + (rng.next_u16() % 6))
                        } else {
                            ForwardedSymbol::Name(
                                sym_pool[rng.next_usize(sym_pool.len())].to_owned(),
                            )
                        };
                        ExportTarget::Forwarded { dll, symbol: sym }
                    }
                    4 => ExportTarget::Forwarded {
                        dll: mod_names[rng.next_usize(mod_names.len())].to_owned(),
                        symbol: if rng.next_usize(2) == 0 {
                            ForwardedSymbol::Ordinal(rng.next_u16())
                        } else {
                            ForwardedSymbol::Name(
                                sym_pool[rng.next_usize(sym_pool.len())].to_owned(),
                            )
                        },
                    },
                    _ => ExportTarget::Forwarded {
                        dll: "api-ms-win-core-memory-l1-1-0.dll".to_owned(),
                        symbol: ForwardedSymbol::Name("VirtualAlloc".to_owned()),
                    },
                };
                entries.push(ExportEntry {
                    ordinal: ord,
                    name,
                    aliases: Vec::new(),
                    target,
                });
            }

            let is_empty = m == count - 1 && (round % 7) == 0;
            let base_addr = if (round % 11) == 0 && m == 0 {
                u64::MAX - 0x800
            } else {
                0x7000_0000 + (m as u64) * 0x10_0000
            };
            let mod_name = if m < 2 && (round % 5) == 0 {
                mod_names[m].to_owned()
            } else {
                format!("mod{m}.dll")
            };
            guests.push(Arc::new(GuestModuleExportRecord {
                base_addr,
                image_size: 0x1_0000,
                module_name: mod_name.clone(),
                exports: if is_empty {
                    None
                } else {
                    Some(ExportDirectory {
                        characteristics: 0,
                        time_date_stamp: 0,
                        major_version: 0,
                        minor_version: 0,
                        dll_name: mod_name,
                        ordinal_base: 1,
                        number_of_functions: entries.len() as u32,
                        number_of_names: entries.len() as u32,
                        entries,
                    })
                },
            }));
        }

        let probe_dll = rng.random_adversarial_text(&fwd_frags, 48);
        let _ = find_guest_module(&guests, &probe_dll);

        let start_node = if (round & 1) == 0 {
            ExportLookupStart::Guest(&guests[0])
        } else {
            ExportLookupStart::SyntheticHle(mod_names[round % mod_names.len()])
        };
        let sym = if (round % 3) == 0 {
            ForwardedSymbol::Ordinal(rng.next_u16() % 8)
        } else {
            ForwardedSymbol::Name(sym_pool[round % sym_pool.len()].to_owned())
        };
        match resolve_runtime_export(start_node, &sym, &guests, &synthetic_fwds, &hle) {
            Ok(resolved) => {
                assert!(resolved.hops() <= MAX_EXPORT_FORWARD_DEPTH);
                assert_ne!(resolved.address(), 0);
            }
            Err(
                ExportResolveFailure::NotFound
                | ExportResolveFailure::ModuleNotFound
                | ExportResolveFailure::CycleDetected
                | ExportResolveFailure::DepthExceeded
                | ExportResolveFailure::InvalidRva,
            ) => {}
        }
    }

    // Explicit regression: base_addr + rva u64 overflow must return InvalidRva.
    let overflow_rec = Arc::new(GuestModuleExportRecord {
        base_addr: u64::MAX - 0x500,
        image_size: 0x1_0000,
        module_name: "ovf.dll".to_owned(),
        exports: Some(ExportDirectory {
            characteristics: 0,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            dll_name: "ovf.dll".to_owned(),
            ordinal_base: 1,
            number_of_functions: 1,
            number_of_names: 1,
            entries: vec![ExportEntry {
                ordinal: 1,
                name: Some("Boom".to_owned()),
                aliases: Vec::new(),
                target: ExportTarget::LocalRva(0x1000),
            }],
        }),
    });
    assert_eq!(
        resolve_runtime_export(
            ExportLookupStart::Guest(&overflow_rec),
            &ForwardedSymbol::Name("Boom".to_owned()),
            &[Arc::clone(&overflow_rec)],
            &synthetic_fwds,
            &hle,
        ),
        Err(ExportResolveFailure::InvalidRva)
    );

    // Explicit regression: companion fallback -> guest cycle must return CycleDetected cleanly.
    let guest_k32_cycle = Arc::new(GuestModuleExportRecord {
        base_addr: 0x7000_0000,
        image_size: 0x1_0000,
        module_name: "kernel32.dll".to_owned(),
        exports: Some(ExportDirectory {
            characteristics: 0,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            dll_name: "kernel32.dll".to_owned(),
            ordinal_base: 1,
            number_of_functions: 1,
            number_of_names: 1,
            entries: vec![ExportEntry {
                ordinal: 1,
                name: Some("LoopSym".to_owned()),
                aliases: Vec::new(),
                target: ExportTarget::Forwarded {
                    dll: "kernelbase.dll".to_owned(),
                    symbol: ForwardedSymbol::Name("LoopSym".to_owned()),
                },
            }],
        }),
    });
    assert_eq!(
        resolve_runtime_export(
            ExportLookupStart::SyntheticHle("kernelbase.dll"),
            &ForwardedSymbol::Name("LoopSym".to_owned()),
            &[guest_k32_cycle],
            &synthetic_fwds,
            &hle,
        ),
        Err(ExportResolveFailure::CycleDetected)
    );

    // 3. Fuzz CodeView debug paths, ModuleDebugId::from_codeview, and mutated PE64 debug buffers.
    let pdb_frags = [
        "C:\\Users\\Secret\\",
        "/home/alice/",
        "\\\\?\\D:\\work\\",
        "Z:",
        "ä:",
        "..",
        "/",
        "\\",
        "mod.pdb",
        "\0",
        "🦀",
        " ",
    ];
    for i in 0..800 {
        let raw_pdb = rng.random_adversarial_text(&pdb_frags, 96);
        let stripped = strip_pdb_directory_prefix(&raw_pdb);
        assert!(!stripped.contains('\\'));
        assert!(!stripped.contains('/'));

        let mut guid = [0u8; 16];
        rng.fill_bytes(&mut guid);
        let cv = CodeViewRsds {
            guid,
            guid_string: "{00000000-0000-0000-0000-000000000000}".to_owned(),
            symbol_server_key: "000000000000000000000000000000001".to_owned(),
            age: rng.next_u32(),
            pdb_path: raw_pdb.clone(),
            pdb_basename: raw_pdb,
        };
        let id = ModuleDebugId::from_codeview(&cv);
        assert!(!id.pdb_basename.contains('\\'));
        assert!(!id.pdb_basename.contains('/'));

        if i < 300 {
            let pe_seed = build_minimal_pe64_with_codeview(r"C:\Users\Dev\out\mod.pdb");
            let mutated_pe = if i == 0 {
                pe_seed
            } else {
                rng.mutate_bytes(&pe_seed)
            };
            if let Ok(pe) = Pe64Image::parse(&mutated_pe) {
                let _ = get_module_debug_id(&mutated_pe, &pe);
                if let Ok(mapped) = pe.map_image_buffer(&mutated_pe, None) {
                    let _ = get_module_debug_id_from_mapped(&mapped, &pe);
                }
            }
        }
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "runtime_fuzz_hardening exceeded 30.0s budget: {:?}",
        start.elapsed()
    );
}

#[test]
fn runtime_tls_args_seh_and_prewarm_edge_case_fuzz() {
    use al_loader::RuntimeFunction;
    use al_runtime::plugin_host::{inspect_prewarm_manifest, PluginHostConfig};
    use al_runtime::{parse_guest_args_string, PerThreadStaticTls, SehUnwindTable};
    use std::path::Path;

    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0255_8017_0004);

    // 1. PerThreadStaticTls offset overflow & oversized zero-fill cap checks.
    let tls = PerThreadStaticTls::new(vec![1, 2, 3, 4, 5, 6, 7, 8], 16);
    assert!(tls
        .write_current_thread_u64(0, 0xDEAD_BEEF_CAFE_BABE)
        .is_ok());
    assert!(tls.write_current_thread_u64(usize::MAX, 1).is_err());
    assert!(tls.write_current_thread_u64(usize::MAX - 7, 1).is_err());
    assert!(tls.write_current_thread_u64(24, 1).is_err());
    let capped_tls = PerThreadStaticTls::new(vec![0xAA; 16], u32::MAX);
    assert!(capped_tls.ensure_current_thread_slot() != 0);
    let snap = capped_tls
        .snapshot_current_thread_slot()
        .expect("snapshot exists");
    assert!(snap.len() <= 64 * 1024 * 1024);

    // 2. parse_guest_args_string under 2,000 mutated/adversarial strings.
    let arg_frags = [
        "\"",
        "\\\"",
        "\\\\",
        " ",
        "\t",
        "\n",
        "--flag",
        "val=1",
        "C:\\dir with spaces\\app.exe",
        "\0",
        "🦀",
    ];
    for i in 0..2_000 {
        let s = if i == 0 {
            "\"".repeat(256)
        } else {
            rng.random_adversarial_text(&arg_frags, 128)
        };
        let tokens = parse_guest_args_string(&s);
        let _ = tokens.len();
    }

    // 3. SehUnwindTable under extreme/inverted/overflowing ranges and u64::MAX bases.
    for round in 0..1_000 {
        let base = if cfg!(all(target_os = "windows", target_arch = "x86_64")) && round % 2 == 0 {
            u64::MAX - 16
        } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            0x0000_0200_0000_0000
        } else {
            match rng.next_usize(4) {
                0 => 0,
                1 => u64::MAX - 16,
                2 => u64::MAX,
                _ => rng.next_u64(),
            }
        };
        let count = rng.next_usize(12);
        let funcs: Vec<RuntimeFunction> = (0..count)
            .map(|_| {
                let a = rng.next_u32();
                let b = rng.next_u32();
                if round % 3 == 0 {
                    RuntimeFunction {
                        begin_rva: a.max(b),
                        end_rva: a.min(b),
                        unwind_info_rva: rng.next_u32(),
                    }
                } else {
                    RuntimeFunction {
                        begin_rva: a % 0x10_0000,
                        end_rva: (a % 0x10_0000).saturating_add(1 + (b % 0x100)),
                        unwind_info_rva: rng.next_u32() % 0x10_0000,
                    }
                }
            })
            .collect();
        if let Ok(table) = SehUnwindTable::register(base, &funcs, None) {
            let _ = table.lookup_function_entry(rng.next_u64());
            let _ = table.lookup_function_entry(u64::MAX);
            let _ = table.lookup_function_entry(0);
        }
    }

    // 4. PluginHostConfig default disabled policy & malformed/missing prewarm manifest path.
    let cfg = PluginHostConfig::disabled();
    assert!(!cfg.is_enabled());
    assert!(!cfg.auto_load_dynamic);
    assert!(inspect_prewarm_manifest(Path::new("nonexistent_entry255.alpw")).is_err());

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "runtime_tls_args_seh_and_prewarm_edge_case_fuzz exceeded 30.0s budget: {:?}",
        start.elapsed()
    );
}
