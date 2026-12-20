//! Deterministic mutation fuzz and security regression suite for `al-loader` (M15).
//!
//! Covers PE64 DOS/NT/section headers, W^X and overlapping section checks, base relocations,
//! eager/delay-load imports, ordinal-only exports and forwarders, `.pdata` unwind metadata,
//! TLS zero-fill caps, API-Set v6 schema, Load Config, Debug/CodeView, and `.rsrc` trees.

#![forbid(unsafe_code)]

use al_loader::apiset::{canonical_module_name, is_api_set_name, resolve_api_set, ApiSetResolver};
use al_loader::debug_exports::{
    parse_codeview_rsds, parse_debug_directory, parse_export_directory,
    parse_export_directory_from_mapped, parse_forwarder_string, resolve_export_chain,
    ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol, MAX_EXPORT_NAME_BYTES,
};
use al_loader::delay_imports::{
    parse_delay_imports as parse_delay_imports_v2, parse_delay_imports_from_mapped,
};
use al_loader::load_config::{parse_load_config, parse_load_config_from_mapped};
use al_loader::pdata_isa::{
    parse_runtime_functions, parse_unwind_info, resolve_unwind_info,
    rewrite_amd_isa_in_mapped_image, scan_code_buffer_amd_isa, scan_pdata_amd_isa, RuntimeFunction,
};
use al_loader::reloc::{apply_base_relocations, parse_base_relocations};
use al_loader::resources::{
    extract_manifest_utf8, extract_version_info, list_resource_types, list_resources,
    parse_vs_fixed_file_info,
};
use al_loader::tls::{parse_static_tls, parse_static_tls_from_mapped};
use al_loader::{
    run_m1_loader_pipeline, Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC,
    IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_WRITE,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const DOS_LFANEW_OFF: usize = 0x3C;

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
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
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

fn build_seed_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1600];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, DOS_LFANEW_OFF, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 7);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x2022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x8000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, 0x20A0);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4, 0x80);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    write_u32(&mut img, dd + 2 * 8, 0x7000);
    write_u32(&mut img, dd + 2 * 8 + 4, 0x200);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x4000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 24);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x5000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    write_u32(&mut img, dd + 6 * 8, 0x2120);
    write_u32(&mut img, dd + 6 * 8 + 4, 28);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x6000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8, 0x2200);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8 + 4,
        328,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        0x3000,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec = opt + 240;
    struct SecSpec<'a>(&'a [u8], u32, u32, u32, u32, u32);
    let specs = [
        SecSpec(b".text", 0x200, 0x1000, 0x200, 0x400, 0x6000_0020),
        SecSpec(b".rdata", 0x400, 0x2000, 0x400, 0x600, 0x4000_0040),
        SecSpec(b".didat", 0x200, 0x3000, 0x200, 0xA00, 0xC000_0040),
        SecSpec(b".pdata", 0x200, 0x4000, 0x200, 0xC00, 0x4000_0040),
        SecSpec(b".reloc", 0x200, 0x5000, 0x200, 0xE00, 0x4200_0040),
        SecSpec(b".tls", 0x200, 0x6000, 0x200, 0x1000, 0xC000_0040),
        SecSpec(b".rsrc", 0x200, 0x7000, 0x200, 0x1200, 0x4000_0040),
    ];
    for (i, SecSpec(name, vsz, va, rsz, rptr, chars)) in specs.into_iter().enumerate() {
        let off = sec + i * 40;
        img[off..off + name.len()].copy_from_slice(name);
        write_u32(&mut img, off + 8, vsz);
        write_u32(&mut img, off + 12, va);
        write_u32(&mut img, off + 16, rsz);
        write_u32(&mut img, off + 20, rptr);
        write_u32(&mut img, off + 36, chars);
    }

    // .text
    img[0x400..0x40A]
        .copy_from_slice(&[0x0F, 0x01, 0xFC, 0x0F, 0x01, 0xFA, 0x0F, 0x01, 0xFB, 0xC3]);
    write_u64(&mut img, 0x440, IMAGE_BASE + 0x2000);
    // .rdata imports
    write_u32(&mut img, 0x600, 0x2030);
    write_u32(&mut img, 0x600 + 12, 0x2050);
    write_u32(&mut img, 0x600 + 16, 0x2040);
    write_u64(&mut img, 0x630, IMAGE_ORDINAL_FLAG64 | 7);
    let imp_dll = b"api-ms-win-core-heap-l1-1-0.dll\0";
    img[0x650..0x650 + imp_dll.len()].copy_from_slice(imp_dll);
    // .rdata exports (1 named + 1 ordinal-only)
    write_u32(&mut img, 0x6A0 + 16, 1);
    write_u32(&mut img, 0x6A0 + 20, 2);
    write_u32(&mut img, 0x6A0 + 24, 1);
    write_u32(&mut img, 0x6A0 + 28, 0x20D0);
    write_u32(&mut img, 0x6A0 + 32, 0x20D8);
    write_u32(&mut img, 0x6A0 + 36, 0x20E0);
    write_u32(&mut img, 0x6D0, 0x1000);
    write_u32(&mut img, 0x6D4, 0x1009);
    write_u32(&mut img, 0x6D8, 0x20E8);
    write_u16(&mut img, 0x6E0, 0);
    img[0x6E8..0x6EE].copy_from_slice(b"Entry\0");
    // .rdata debug RSDS
    write_u32(&mut img, 0x720 + 12, 2);
    write_u32(&mut img, 0x720 + 16, 32);
    write_u32(&mut img, 0x720 + 20, 0x2140);
    img[0x740..0x744].copy_from_slice(b"RSDS");
    img[0x758..0x760].copy_from_slice(b"foo.pdb\0");
    // .rdata load config
    write_u32(&mut img, 0x800, 328);
    // .didat delay import
    write_u32(&mut img, 0xA00, 1);
    write_u32(&mut img, 0xA04, 0x3050);
    write_u32(&mut img, 0xA08, 0x3030);
    write_u32(&mut img, 0xA0C, 0x3038);
    write_u32(&mut img, 0xA10, 0x3040);
    write_u64(&mut img, 0xA40, IMAGE_ORDINAL_FLAG64 | 1);
    img[0xA50..0xA5C].copy_from_slice(b"user32.dll\0\0");
    // .pdata
    write_u32(&mut img, 0xC00, 0x1000);
    write_u32(&mut img, 0xC04, 0x100A);
    write_u32(&mut img, 0xC08, 0x2180);
    img[0x780..0x784].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
    // .reloc
    write_u32(&mut img, 0xE00, 0x1000);
    write_u32(&mut img, 0xE04, 12);
    write_u16(&mut img, 0xE08, (10u16 << 12) | 0x040);
    write_u16(&mut img, 0xE0A, 0);
    // .tls
    write_u64(&mut img, 0x1000, IMAGE_BASE + 0x6040);
    write_u64(&mut img, 0x1008, IMAGE_BASE + 0x6050);
    write_u64(&mut img, 0x1010, IMAGE_BASE + 0x6060);
    write_u64(&mut img, 0x1018, IMAGE_BASE + 0x6070);
    write_u32(&mut img, 0x1020, 64);
    write_u64(&mut img, 0x1070, IMAGE_BASE + 0x1000);
    img
}

#[test]
fn loader_security_regressions_fixed() {
    // 1. Ordinal-only export directory (NumberOfFunctions > 0, NumberOfNames == 0) must not panic.
    let mut ord_exp = vec![0u8; 0x100];
    let exp_base = 0x40usize;
    write_u32(&mut ord_exp, exp_base + 16, 1); // Base
    write_u32(&mut ord_exp, exp_base + 20, 3); // NumberOfFunctions
    write_u32(&mut ord_exp, exp_base + 24, 0); // NumberOfNames = 0
    write_u32(&mut ord_exp, exp_base + 28, 0x80); // AddressOfFunctions
    write_u32(&mut ord_exp, 0x80, 0x1000);
    write_u32(&mut ord_exp, 0x84, 0);
    write_u32(&mut ord_exp, 0x88, 0x1020);
    let parsed_exp = parse_export_directory_from_mapped(&ord_exp, exp_base as u32, 0xC0)
        .expect("ordinal-only export directory parses without panic")
        .expect("export directory present");
    assert_eq!(parsed_exp.entries.len(), 2);
    assert_eq!(parsed_exp.entries[0].ordinal, 1);
    assert!(parsed_exp.entries[0].name.is_none());
    assert_eq!(parsed_exp.entries[1].ordinal, 3);

    // 2. Oversized forwarder string rejected cleanly.
    let long_fwd = format!("KERNEL32.{}", "A".repeat(MAX_EXPORT_NAME_BYTES + 16));
    assert!(parse_forwarder_string(&long_fwd).is_err());

    // 3. TLS size_of_zero_fill = u32::MAX rejected cleanly (prevents 4 GiB OOM).
    let mut tls_pe = build_seed_pe64();
    write_u32(&mut tls_pe, 0x1020, u32::MAX);
    let pe = Pe64Image::parse(&tls_pe).expect("parse seed PE");
    assert!(parse_static_tls(&tls_pe, &pe, None).is_err());
    let mapped = pe.map_image_buffer(&tls_pe, None).expect("map seed PE");
    assert!(parse_static_tls_from_mapped(&mapped, &pe, IMAGE_BASE, None).is_err());

    // 4. Import hint/name entry with reserved upper bits [62:31] set is rejected.
    let mut bad_imp = build_seed_pe64();
    write_u64(&mut bad_imp, 0x630, 0x0000_0001_0000_2080);
    assert!(Pe64Image::parse(&bad_imp).is_err());

    // 5. Overlapping mapped sections are detected and rejected by map_image_buffer.
    let mut overlap = build_seed_pe64();
    let sec6_off = 0x84 + 20 + 240 + 6 * 40;
    write_u32(&mut overlap, sec6_off + 12, 0x6100); // overlaps .tls [0x6000..0x6200)
    let overlap_pe = Pe64Image::parse(&overlap).expect("header parses");
    assert!(!overlap_pe.overlapping_sections().is_empty());
    assert!(overlap_pe.map_image_buffer(&overlap, None).is_err());

    // 6. W^X section detection helper flags RWX sections.
    let mut rwx = build_seed_pe64();
    let sec0_off = 0x84 + 20 + 240;
    write_u32(
        &mut rwx,
        sec0_off + 36,
        IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE,
    );
    let rwx_pe = Pe64Image::parse(&rwx).expect("RWX PE parses");
    assert_eq!(rwx_pe.writable_executable_sections().len(), 1);

    // 7. Delay-import directory without terminator stops at dir_size in both parsers.
    let mut bad_delay = build_seed_pe64();
    let dd_delay = 0x84 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
    write_u32(&mut bad_delay, dd_delay + 4, 32); // only 1 descriptor, non-zero
    assert!(Pe64Image::parse(&bad_delay).is_err());
    let mut bad_delay_pe = Pe64Image::parse(&build_seed_pe64()).expect("base parse");
    bad_delay_pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT].size = 32;
    assert!(parse_delay_imports_v2(&bad_delay_pe, &bad_delay).is_err());

    // 8. 14 legacy prefixes + REX + CLZERO (> 15 bytes) must never emit len > 15.
    let mut long_clzero = vec![0x66u8; 14];
    long_clzero.extend_from_slice(&[0x48, 0x0F, 0x01, 0xFC]);
    let scan = scan_code_buffer_amd_isa(&long_clzero, 0x1000);
    assert!(scan.detected_sites.iter().all(|s| s.len <= 15));

    // 9. API-Set prefix check handles huge and multi-byte UTF-8 inputs safely without alloc panic.
    let huge_non_api = format!("\u{00E9}{}", "x".repeat(65_536));
    assert!(!is_api_set_name(&huge_non_api));
    assert!(is_api_set_name("API-ms-win-core-file-l1-1-0.dll"));
    assert!(is_api_set_name("ext-ms-win-ntuser-window-l1-1-0.dll"));

    // 10. Short mapped image (< 7 bytes) in rewrite_amd_isa_in_mapped_image never panics.
    let clzero = [0x0F, 0x01, 0xFC];
    let cl_scan = scan_code_buffer_amd_isa(&clzero, 0);
    let mut tiny = vec![0xCCu8; 4];
    let _ = rewrite_amd_isa_in_mapped_image(&mut tiny, &cl_scan, Some(0), None);
}

#[test]
fn deterministic_loader_mutation_fuzz_3200_cases() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0253_15A0_F022_C0DE);

    let seed = build_seed_pe64();
    let seed_pe = Pe64Image::parse(&seed).expect("seed PE64 parses");
    let seed_mapped = seed_pe.map_image_buffer(&seed, None).expect("seed maps");

    let cases = 3200usize;
    for iter in 0..cases {
        let mut buf = if iter % 8 == 0 {
            let len = rng.next_usize(384);
            (0..len).map(|_| rng.next_u8()).collect()
        } else if iter % 2 == 0 {
            seed.clone()
        } else {
            seed_mapped.clone()
        };

        let mode = iter % 5;
        if !buf.is_empty() {
            match mode {
                0 => {
                    let flips = 1 + rng.next_usize(6);
                    for _ in 0..flips {
                        let idx = rng.next_usize(buf.len());
                        buf[idx] ^= 1u8 << (rng.next_u8() & 7);
                    }
                }
                1 if buf.len() >= 4 => {
                    let poisons = [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFF0, 0xFFFF_FFFF];
                    let off = rng.next_usize(buf.len() - 3);
                    let val = poisons[rng.next_usize(poisons.len())];
                    write_u32(&mut buf, off, val);
                }
                2 => {
                    let cut = rng.next_usize(buf.len());
                    buf.truncate(cut);
                }
                3 => {
                    let off = 0x400usize.min(buf.len());
                    if buf.len() > off {
                        let edits = 2 + rng.next_usize(10);
                        for _ in 0..edits {
                            let idx = off + rng.next_usize(buf.len() - off);
                            buf[idx] = rng.next_u8();
                        }
                    }
                }
                _ => {
                    let idx = rng.next_usize(buf.len());
                    buf[idx] = rng.next_u8();
                }
            }
        }

        let rva_a = rng.next_u32();
        let size_a = rng.next_u32();
        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(pe) = Pe64Image::parse(&buf) {
                let _ = pe.writable_executable_sections();
                let _ = pe.overlapping_sections();
                let _ = parse_base_relocations(&buf, &pe);
                let _ = parse_export_directory(&buf, &pe);
                let _ = parse_debug_directory(&buf, &pe);
                let _ = parse_load_config(&pe, &buf);
                let _ = parse_delay_imports_v2(&pe, &buf);
                let _ = parse_static_tls(&buf, &pe, None);
                let _ = parse_runtime_functions(&buf, &pe);
                let _ = scan_pdata_amd_isa(&buf, &pe, None);
                if pe.optional.size_of_image <= 1024 * 1024 {
                    if let Ok(mut mapped) = pe.map_image_buffer(&buf, None) {
                        if let Ok(relocs) = parse_base_relocations(&buf, &pe) {
                            let _ = apply_base_relocations(
                                &mut mapped,
                                &relocs,
                                pe.optional.image_base,
                                pe.optional.image_base.wrapping_add(0x10_0000),
                                None,
                            );
                        }
                        let _ = parse_static_tls_from_mapped(&mapped, &pe, IMAGE_BASE, None);
                    }
                }
            }
            let _ = run_m1_loader_pipeline(&buf, None, None, None);
            let _ = parse_export_directory_from_mapped(&buf, rva_a, size_a);
            let _ = parse_codeview_rsds(&buf);
            let _ = parse_load_config_from_mapped(&buf);
            let _ = parse_delay_imports_from_mapped(&buf, IMAGE_BASE);
            let _ = parse_unwind_info(&buf, (rva_a as usize) % (buf.len().max(1)));
            let _ = resolve_unwind_info(
                &buf,
                RuntimeFunction {
                    begin_rva: rva_a,
                    end_rva: rva_a.wrapping_add(16),
                    unwind_info_rva: size_a,
                },
            );
            let _ = list_resources(&buf, rva_a, size_a);
            let _ = list_resource_types(&buf, rva_a, size_a);
            let _ = extract_manifest_utf8(&buf, rva_a, size_a);
            let _ = extract_version_info(&buf, rva_a, size_a);
            let _ = parse_vs_fixed_file_info(&buf);
        }));
        assert!(res.is_ok(), "panic on loader fuzz iteration {iter}");
    }

    // Export chain cycle and API-Set resolver edge cases
    let self_mod = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "loop.dll".to_owned(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("SelfRef".to_owned()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "loop.dll".to_owned(),
                symbol: ForwardedSymbol::Name("SelfRef".to_owned()),
            },
        }],
    };
    assert!(resolve_export_chain(
        &self_mod,
        &ForwardedSymbol::Name("SelfRef".to_owned()),
        |name| name.eq_ignore_ascii_case("loop.dll").then_some(&self_mod),
    )
    .is_err());

    let resolver = ApiSetResolver::new();
    for s in [
        "api-ms-win-core-file-l1-1-0.dll",
        "ext-ms-win-ntuser-window-l1-1-0.dll",
        "api-",
        "ext-",
        "...",
        "",
    ] {
        let _ = resolver.resolve(s);
        let _ = resolve_api_set(s);
        let _ = canonical_module_name(s);
    }

    assert!(
        start.elapsed() < Duration::from_secs(30),
        "loader fuzz suite exceeded 30s hang guard: {:?}",
        start.elapsed()
    );
}
