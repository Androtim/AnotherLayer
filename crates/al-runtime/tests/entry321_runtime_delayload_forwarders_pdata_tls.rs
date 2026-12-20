use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::debug_exports::{
    parse_export_directory, ForwardedSymbol, IMAGE_EXPORT_DIRECTORY_SIZE, MAX_EXPORT_FORWARD_DEPTH,
};
use al_loader::{
    lookup_runtime_function, normalize_runtime_functions, DataDirectory,
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_TLS,
    IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64,
};
use al_runtime::export_forwarder::{
    resolve_runtime_export_detailed, ExportLookupStart, ExportResolveError,
    GuestModuleExportRecord, HleExportLookup, ResolvedRuntimeExport,
};
use al_runtime::{bind_and_prepare_pe64, RuntimeBindConfig};
use std::collections::BTreeMap;
use std::sync::Arc;

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("u32 slice"))
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().expect("u64 slice"))
}

fn align_up(value: usize, align: usize) -> usize {
    if value == 0 {
        align
    } else {
        value.div_ceil(align) * align
    }
}

struct NoopHleLookup;

impl HleExportLookup for NoopHleLookup {
    fn has_synthetic_dll(&self, _canonical_dll: &str) -> bool {
        false
    }

    fn lookup_pre_emitted_thunk(&self, _canonical_dll: &str, _symbol_name: &str) -> Option<u64> {
        None
    }

    fn lookup_direct_export(&self, _canonical_dll: &str, _symbol_name: &str) -> Option<u64> {
        None
    }
}

struct RdataBuilder {
    base_va: u32,
    buf: Vec<u8>,
}

impl RdataBuilder {
    fn new(base_va: u32) -> Self {
        Self {
            base_va,
            buf: Vec::new(),
        }
    }

    fn cur_va(&self) -> u32 {
        self.base_va + (self.buf.len() as u32)
    }

    fn align4(&mut self) {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn push_c_str(&mut self, text: &str) -> u32 {
        let va = self.cur_va();
        self.buf.extend_from_slice(text.as_bytes());
        self.buf.push(0);
        va
    }

    fn push_zeroed(&mut self, len: usize) -> (usize, u32) {
        let off = self.buf.len();
        let va = self.cur_va();
        self.buf.resize(off + len, 0);
        (off, va)
    }
}

#[derive(Clone, Copy)]
enum ExpTarget<'a> {
    Rva(u32),
    Forward(&'a str),
}

#[derive(Clone, Copy)]
struct ExpSpec<'a> {
    name: Option<&'a str>,
    target: ExpTarget<'a>,
}

fn build_export_dll(dll_name: &str, ordinal_base: u32, specs: &[ExpSpec<'_>]) -> Vec<u8> {
    let mut b = RdataBuilder::new(0x2000);
    let (dir_off, dir_va) = b.push_zeroed(IMAGE_EXPORT_DIRECTORY_SIZE);
    let dll_name_va = b.push_c_str(dll_name);
    b.align4();

    let (eat_off, eat_va) = b.push_zeroed(specs.len() * 4);
    let mut named_pairs: Vec<(u32, u16)> = Vec::new();
    for (idx, spec) in specs.iter().enumerate() {
        let rva = match spec.target {
            ExpTarget::Rva(addr) => addr,
            ExpTarget::Forward(fwd) => b.push_c_str(fwd),
        };
        write_u32(&mut b.buf, eat_off + idx * 4, rva);
        if let Some(name) = spec.name {
            let sym_va = b.push_c_str(name);
            named_pairs.push((sym_va, idx as u16));
        }
    }
    b.align4();
    let dir_end_va = b.cur_va();

    let (enpt_off, enpt_va) = b.push_zeroed(named_pairs.len() * 4);
    let (eot_off, eot_va) = b.push_zeroed(named_pairs.len() * 2);
    for (pos, (sym_va, eat_idx)) in named_pairs.iter().enumerate() {
        write_u32(&mut b.buf, enpt_off + pos * 4, *sym_va);
        write_u16(&mut b.buf, eot_off + pos * 2, *eat_idx);
    }
    b.align4();

    write_u32(&mut b.buf, dir_off + 12, dll_name_va);
    write_u32(&mut b.buf, dir_off + 16, ordinal_base);
    write_u32(&mut b.buf, dir_off + 20, specs.len() as u32);
    write_u32(&mut b.buf, dir_off + 24, named_pairs.len() as u32);
    write_u32(&mut b.buf, dir_off + 28, eat_va);
    write_u32(&mut b.buf, dir_off + 32, enpt_va);
    write_u32(&mut b.buf, dir_off + 36, eot_va);

    let rdata = b.buf;
    let rdata_raw_size = align_up(rdata.len().max(1), 0x200);
    let size_of_image = align_up(0x2000 + rdata.len().max(0x200), 0x1000);
    let mut img = vec![0u8; 0x600 + rdata_raw_size];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let pe_off = 0x80usize;
    write_u32(&mut img, 0x3C, pe_off as u32);
    write_u32(&mut img, pe_off, IMAGE_NT_SIGNATURE);

    let coff_off = pe_off + 4;
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 2);
    write_u16(&mut img, coff_off + 16, 240);
    write_u16(&mut img, coff_off + 18, 0x2022);

    let opt_off = coff_off + 20;
    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u64(&mut img, opt_off + 24, 0x0001_8000_0000);
    write_u32(&mut img, opt_off + 32, 0x1000);
    write_u32(&mut img, opt_off + 36, 0x200);
    write_u32(&mut img, opt_off + 56, size_of_image as u32);
    write_u32(&mut img, opt_off + 60, 0x400);
    write_u16(&mut img, opt_off + 68, 3);
    write_u32(&mut img, opt_off + 108, 16);

    let dd_off = opt_off + 112;
    let export_dd = DataDirectory {
        virtual_address: dir_va,
        size: dir_end_va - dir_va,
    };
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_EXPORT * 8,
        export_dd.virtual_address,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4,
        export_dd.size,
    );

    let sec0 = opt_off + 240;
    img[sec0..sec0 + 5].copy_from_slice(b".text");
    write_u32(&mut img, sec0 + 8, 0x200);
    write_u32(&mut img, sec0 + 12, 0x1000);
    write_u32(&mut img, sec0 + 16, 0x200);
    write_u32(&mut img, sec0 + 20, 0x400);
    write_u32(&mut img, sec0 + 36, 0x6000_0020);
    img[0x400] = 0xC3;

    let sec1 = sec0 + 40;
    img[sec1..sec1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, sec1 + 8, rdata.len().max(0x200) as u32);
    write_u32(&mut img, sec1 + 12, 0x2000);
    write_u32(&mut img, sec1 + 16, rdata_raw_size as u32);
    write_u32(&mut img, sec1 + 20, 0x600);
    write_u32(&mut img, sec1 + 36, 0x4000_0040);
    img[0x600..0x600 + rdata.len()].copy_from_slice(&rdata);

    img
}

fn export_record(base: u64, name: &str, pe_bytes: &[u8]) -> Arc<GuestModuleExportRecord> {
    let pe = al_loader::Pe64Image::parse(pe_bytes).expect("valid export PE64");
    let exports = parse_export_directory(pe_bytes, &pe).expect("valid export directory");
    Arc::new(GuestModuleExportRecord {
        base_addr: base,
        image_size: u64::from(pe.optional.size_of_image),
        module_name: name.to_owned(),
        exports,
    })
}

#[test]
fn entry321_chained_export_forwarders_ordinal_cycle_and_depth_rejection() {
    let dll_a = build_export_dll(
        "alpha.dll",
        1,
        &[
            ExpSpec {
                name: Some("Entry"),
                target: ExpTarget::Forward("beta.dll.MidStep"),
            },
            ExpSpec {
                name: Some("SelfCycle"),
                target: ExpTarget::Forward("alpha.dll.SelfCycle"),
            },
            ExpSpec {
                name: Some("TwoHopCycle"),
                target: ExpTarget::Forward("beta.dll.BackToAlpha"),
            },
            ExpSpec {
                name: Some("UnloadedTarget"),
                target: ExpTarget::Forward("sidecar_lazy.dll.Run"),
            },
        ],
    );
    let dll_b = build_export_dll(
        "beta.dll",
        10,
        &[
            ExpSpec {
                name: Some("MidStep"),
                target: ExpTarget::Forward("gamma.dll.#27"),
            },
            ExpSpec {
                name: Some("BackToAlpha"),
                target: ExpTarget::Forward("alpha.dll.TwoHopCycle"),
            },
        ],
    );
    let dll_c = build_export_dll(
        "gamma.dll",
        25,
        &[
            ExpSpec {
                name: Some("Unused"),
                target: ExpTarget::Rva(0x1010),
            },
            ExpSpec {
                name: Some("Target26"),
                target: ExpTarget::Rva(0x1020),
            },
            ExpSpec {
                name: None,
                target: ExpTarget::Rva(0x1040),
            },
        ],
    );

    let rec_a = export_record(0x1_0000_0000, "alpha.dll", &dll_a);
    let rec_b = export_record(0x2_0000_0000, "beta.dll", &dll_b);
    let rec_c = export_record(0x3_0000_0000, "gamma.dll", &dll_c);
    let mods = vec![Arc::clone(&rec_a), rec_b, rec_c];
    let empty_syn = BTreeMap::new();
    let hle = NoopHleLookup;

    // 1. Multi-hop name -> ordinal forwarder chain
    let resolved = resolve_runtime_export_detailed(
        ExportLookupStart::Guest(&rec_a),
        &ForwardedSymbol::Name("Entry".to_owned()),
        &mods,
        &empty_syn,
        &hle,
    )
    .expect("chained forwarder should resolve");
    assert_eq!(
        resolved,
        ResolvedRuntimeExport::Guest {
            module_name: "gamma.dll".to_owned(),
            base_addr: 0x3_0000_0000,
            rva: 0x1040,
            address: 0x3_0000_1040,
            hops: 2,
            chain: vec![
                (
                    "alpha.dll".to_owned(),
                    ForwardedSymbol::Name("Entry".to_owned())
                ),
                (
                    "beta.dll".to_owned(),
                    ForwardedSymbol::Name("MidStep".to_owned())
                ),
                ("gamma.dll".to_owned(), ForwardedSymbol::Ordinal(27)),
            ],
        }
    );

    // 2. Self-cycle and two-hop cycle rejected
    for sym in ["SelfCycle", "TwoHopCycle"] {
        let err = resolve_runtime_export_detailed(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name(sym.to_owned()),
            &mods,
            &empty_syn,
            &hle,
        )
        .unwrap_err();
        assert_eq!(err, ExportResolveError::CycleDetected, "for {sym}");
    }

    // 3. Missing forwarder DLL returns its exact name for lazy auto-loading
    let missing_err = resolve_runtime_export_detailed(
        ExportLookupStart::Guest(&rec_a),
        &ForwardedSymbol::Name("UnloadedTarget".to_owned()),
        &mods,
        &empty_syn,
        &hle,
    )
    .unwrap_err();
    assert_eq!(
        missing_err,
        ExportResolveError::ModuleNotFound {
            target_dll: "sidecar_lazy.dll".to_owned()
        }
    );

    // 4. Forwarder chain exceeding MAX_EXPORT_FORWARD_DEPTH (16) rejected
    let total_hops = MAX_EXPORT_FORWARD_DEPTH + 2;
    let mut chain_mods = Vec::with_capacity(total_hops + 1);
    for idx in 0..total_hops {
        let cur_name = format!("hop{idx}.dll");
        let fwd_target = format!("hop{}.dll.Go", idx + 1);
        let bytes = build_export_dll(
            &cur_name,
            1,
            &[ExpSpec {
                name: Some("Go"),
                target: ExpTarget::Forward(&fwd_target),
            }],
        );
        chain_mods.push(export_record(
            0x4_0000_0000 + (idx as u64) * 0x10_0000,
            &cur_name,
            &bytes,
        ));
    }
    let final_name = format!("hop{total_hops}.dll");
    let final_bytes = build_export_dll(
        &final_name,
        1,
        &[ExpSpec {
            name: Some("Go"),
            target: ExpTarget::Rva(0x1008),
        }],
    );
    chain_mods.push(export_record(
        0x4_0000_0000 + (total_hops as u64) * 0x10_0000,
        &final_name,
        &final_bytes,
    ));

    let depth_err = resolve_runtime_export_detailed(
        ExportLookupStart::Guest(&chain_mods[0]),
        &ForwardedSymbol::Name("Go".to_owned()),
        &chain_mods,
        &empty_syn,
        &hle,
    )
    .unwrap_err();
    assert_eq!(depth_err, ExportResolveError::DepthExceeded);
}

/// Builds a synthetic PE64 image exercising:
/// - Split writable sections: `.didat` (`0x5000`) holds delay IAT, `.data` (`0x6000`) holds `phmod`
///   plus TLS `AddressOfIndex` (`0x6010`).
/// - Unsorted `.pdata` (`0x3000`) with 3 `RUNTIME_FUNCTION` records.
/// - Relocated `.tls` (`0x2100`) with `AddressOfCallBacks` patched by `.reloc` (`0x4000`).
fn build_entry321_binder_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1000];
    let preferred_base: u64 = 0x0000_0001_4000_0000;

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let pe_off = 0x80usize;
    write_u32(&mut img, 0x3C, pe_off as u32);
    write_u32(&mut img, pe_off, IMAGE_NT_SIGNATURE);

    let coff_off = pe_off + 4;
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 6);
    write_u16(&mut img, coff_off + 16, 240);
    write_u16(&mut img, coff_off + 18, 0x0022);

    let opt_off = coff_off + 20;
    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 4, 0x200);
    write_u32(&mut img, opt_off + 16, 0x1000);
    write_u64(&mut img, opt_off + 24, preferred_base);
    write_u32(&mut img, opt_off + 32, 0x1000);
    write_u32(&mut img, opt_off + 36, 0x200);
    write_u32(&mut img, opt_off + 56, 0x7000);
    write_u32(&mut img, opt_off + 60, 0x400);
    write_u16(&mut img, opt_off + 68, 3);
    write_u32(&mut img, opt_off + 108, 16);

    let dd_off = opt_off + 112;
    // .pdata: 3 entries (36 bytes)
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        0x3000,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
        36,
    );
    // .reloc: 1 block with 2 DIR64 entries (12 bytes)
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        0x4000,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4,
        12,
    );
    // .tls: IMAGE_TLS_DIRECTORY64 (40 bytes) at 0x2100
    write_u32(&mut img, dd_off + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2100);
    write_u32(&mut img, dd_off + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    // Delay import directory: 2 * 32 bytes (1 descriptor + null terminator) at 0x2000
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        0x2000,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec_base = opt_off + 240;
    let sections = [
        (
            *b".text\0\0\0",
            0x200u32,
            0x1000u32,
            0x200u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 36, 0x3000, 0x200, 0x800, 0x4000_0040),
        (*b".reloc\0\0", 12, 0x4000, 0x200, 0xA00, 0x4200_0040),
        (*b".didat\0\0", 0x200, 0x5000, 0x200, 0xC00, 0xC000_0040),
        (*b".data\0\0\0", 0x200, 0x6000, 0x200, 0xE00, 0xC000_0040),
    ];
    for (i, (name, vsize, va, rsize, ptr, chars)) in sections.iter().enumerate() {
        let off = sec_base + i * 40;
        img[off..off + 8].copy_from_slice(name);
        write_u32(&mut img, off + 8, *vsize);
        write_u32(&mut img, off + 12, *va);
        write_u32(&mut img, off + 16, *rsize);
        write_u32(&mut img, off + 20, *ptr);
        write_u32(&mut img, off + 36, *chars);
    }

    // .text (raw 0x400): tiny ret stubs for entry + 2 TLS callbacks
    img[0x400..0x600].fill(0xCC);
    img[0x400] = 0xC3;
    img[0x440] = 0xC3; // TLS callback 1 @ RVA 0x1040
    img[0x480] = 0xC3; // TLS callback 2 @ RVA 0x1080

    // .rdata (raw 0x600, RVA 0x2000): Delay-load descriptor (RVA-based, grAttrs=1)
    write_u32(&mut img, 0x600, 1); // grAttrs = dlattrRva
    write_u32(&mut img, 0x604, 0x2080); // szName -> "kernel32.dll"
    write_u32(&mut img, 0x608, 0x6000); // phmod in SEPARATE writable .data section!
    write_u32(&mut img, 0x60C, 0x5000); // pIAT in writable .didat section!
    write_u32(&mut img, 0x610, 0x20A0); // pINT in .rdata
                                        // Descriptor[1] at 0x620..0x640 is already zero (null terminator).
    let dll_name = b"kernel32.dll\0";
    img[0x680..0x680 + dll_name.len()].copy_from_slice(dll_name);
    // Delay INT @ RVA 0x20A0 (raw 0x6A0): 1 named symbol + 1 ordinal + NULL
    write_u64(&mut img, 0x6A0, 0x20C0);
    write_u64(&mut img, 0x6A8, IMAGE_ORDINAL_FLAG64 | 42);
    write_u64(&mut img, 0x6B0, 0);
    // Hint/Name @ RVA 0x20C0 (raw 0x6C0)
    write_u16(&mut img, 0x6C0, 7);
    let sym = b"GetCurrentThreadId\0";
    img[0x6C2..0x6C2 + sym.len()].copy_from_slice(sym);

    // IMAGE_TLS_DIRECTORY64 @ RVA 0x2100 (raw 0x700)
    write_u64(&mut img, 0x700, preferred_base + 0x2140); // StartAddressOfRawData
    write_u64(&mut img, 0x708, preferred_base + 0x2148); // EndAddressOfRawData (8 bytes template)
    write_u64(&mut img, 0x710, preferred_base + 0x6010); // AddressOfIndex in .data
    write_u64(&mut img, 0x718, preferred_base + 0x2160); // AddressOfCallBacks
    write_u32(&mut img, 0x720, 24); // SizeOfZeroFill
    write_u32(&mut img, 0x724, 0x0050_0000); // 16-byte align

    // TLS raw template bytes @ RVA 0x2140 (raw 0x740)
    write_u64(&mut img, 0x740, 0x1122_3344_5566_7788);
    // TLS callbacks array @ RVA 0x2160 (raw 0x760), ordered [0x1080, 0x1040, 0]
    write_u64(&mut img, 0x760, preferred_base + 0x1080);
    write_u64(&mut img, 0x768, preferred_base + 0x1040);
    write_u64(&mut img, 0x770, 0);

    // .pdata (raw 0x800, RVA 0x3000): intentionally UNSORTED 3 RUNTIME_FUNCTION entries
    let rf_entries = [
        (0x1120u32, 0x1160u32, 0x2200u32),
        (0x1000u32, 0x1030u32, 0x2210u32),
        (0x1040u32, 0x1090u32, 0x2220u32),
    ];
    for (idx, (b, e, u)) in rf_entries.iter().enumerate() {
        write_u32(&mut img, 0x800 + idx * 12, *b);
        write_u32(&mut img, 0x800 + idx * 12 + 4, *e);
        write_u32(&mut img, 0x800 + idx * 12 + 8, *u);
    }

    // .reloc (raw 0xA00, RVA 0x4000): relocate TLS AddressOfCallBacks (0x2118) and cb[0] (0x2160)
    write_u32(&mut img, 0xA00, 0x2000); // Page RVA
    write_u32(&mut img, 0xA04, 12); // Block size
    write_u16(&mut img, 0xA08, (10u16 << 12) | 0x118); // DIR64 @ 0x2118 (AddressOfCallBacks)
    write_u16(&mut img, 0xA0A, (10u16 << 12) | 0x160); // DIR64 @ 0x2160 (callback[0])

    // .didat (raw 0xC00, RVA 0x5000): placeholder delay IAT slots
    write_u64(&mut img, 0xC00, 0xDEAD_BEEF_0000_0001);
    write_u64(&mut img, 0xC08, 0xDEAD_BEEF_0000_0002);

    // .data (raw 0xE00, RVA 0x6000): phmod = 0, AddressOfIndex = 0xFFFFFFFF
    write_u64(&mut img, 0xE00, 0);
    write_u32(&mut img, 0xE10, 0xFFFF_FFFF);

    img
}

#[test]
fn entry321_binder_wires_split_delay_load_pdata_binary_search_and_relocated_tls() {
    let pe_bytes = build_entry321_binder_pe64();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry321-binder",
        "AnotherLayer",
        "entry321",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let cfg = RuntimeBindConfig {
        tls_index: 7,
        ..RuntimeBindConfig::default()
    };
    let mut rt = bind_and_prepare_pe64(&pe_bytes, cfg, rec).expect("bind entry321 PE64");
    let base = rt.mapped.base_addr();

    // 1. Delay-load table parsed cleanly by both Entry #320 strict parser and Pe64Image.
    let strict_delay = rt
        .pe
        .parse_delay_imports_table(&pe_bytes)
        .expect("strict delay import table");
    assert_eq!(strict_delay.len(), 1);
    assert_eq!(rt.pe.delay_imports.len(), 1);
    assert_eq!(strict_delay[0].entries.len(), 2);
    assert_eq!(strict_delay[0].entries[0].iat_rva, 0x5000);
    assert_eq!(strict_delay[0].entries[1].iat_rva, 0x5008);

    // Split-section resolution: pIAT in .didat (0x5000), phmod in .data (0x6000).
    let res = rt
        .resolve_delay_import_rva(0x5000)
        .expect("resolve split-section delay-load slot");
    assert_eq!(res.iat_slot_rva, 0x5000);
    assert_eq!(res.module_handle_rva, 0x6000);
    assert_ne!(res.resolved_address, 0);
    assert_ne!(res.module_handle, 0);
    let patched_iat = read_u64(rt.mapped.as_slice(), 0x5000);
    let patched_hmod = read_u64(rt.mapped.as_slice(), 0x6000);
    assert_eq!(patched_iat, res.resolved_address);
    assert_eq!(patched_hmod, res.module_handle);
    assert!(rt.mapped.is_wx_finalized());

    // 2. Unsorted .pdata entries sorted & searchable via binary search matching al-loader.
    let mut sorted_loader_funcs = rt.pdata_scan.runtime_functions.clone();
    normalize_runtime_functions(&mut sorted_loader_funcs);
    assert_eq!(rt.seh_table.unwind_entry_count(), 3);
    for rva in [
        0x0FFF, 0x1000, 0x1018, 0x1030, 0x1040, 0x108F, 0x1090, 0x1120, 0x115F, 0x1160,
    ] {
        let rt_hit = rt.seh_table.lookup_function_entry(base + u64::from(rva));
        let loader_hit = lookup_runtime_function(&sorted_loader_funcs, rva);
        assert_eq!(
            rt_hit.map(|e| (e.begin_address, e.end_address, e.unwind_info_address)),
            loader_hit.map(|f| (f.begin_rva, f.end_rva, f.unwind_info_rva)),
            "mismatch at RVA 0x{rva:04x}"
        );
    }

    // 3. Post-relocation .tls parsing installed tls_index=7 and preserved callback order [0x1080, 0x1040].
    let tls = rt.tls.as_ref().expect("bound TLS state");
    assert_eq!(tls.tls_index, 7);
    assert_eq!(read_u32(rt.mapped.as_slice(), 0x6010), 7);
    assert_eq!(tls.template_bytes, 0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(tls.zero_fill_bytes, 24);
    assert_eq!(tls.thread_slot_bytes, 32);
    assert_eq!(tls.callback_rvas, vec![0x1080, 0x1040]);
    assert_eq!(tls.callback_vas_rebased, vec![base + 0x1080, base + 0x1040]);
}
