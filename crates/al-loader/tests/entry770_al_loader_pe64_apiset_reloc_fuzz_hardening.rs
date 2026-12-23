//! Entry #770: M13 Hardening Regression Tests & 3x 1,000-Case Deterministic Fuzz Harnesses
//! for `crates/al-loader` (PE64 headers/sections/imports/exports/resources, base relocations/
//! TLS/delay-load/exception `.pdata`, and API-Set v6 resolver + binary schema parser).

use al_loader::{
    apply_base_relocations, canonical_module_name, choose_aslr_base, decode_accelerator_table,
    decode_bitmap, decode_manifest, delay_imports, extract_manifest_info_in_pe,
    extract_version_info_in_pe, is_api_set_name, list_resources_in_pe, normalize_dll_name,
    parse_apiset_v6_schema, parse_base_relocations, parse_dialog_template, parse_export_directory,
    parse_export_directory_from_mapped, parse_group_icon, parse_icon_image_info, parse_load_config,
    parse_load_config_from_mapped, parse_menu_template, parse_runtime_functions,
    parse_security_directory, parse_static_tls, parse_static_tls_from_mapped, parse_tls_directory,
    parse_tls_directory_from_mapped, parse_unwind_info, resolve_api_set, resolve_unwind_chain,
    resolve_unwind_info, rewrite_amd_isa_in_mapped_image, run_m1_loader_pipeline,
    scan_code_buffer_amd_isa, scan_pdata_amd_isa, ApiSetResolver, CoffHeader, DataDirectory,
    OptionalHeader64, Pe64Image, RuntimeFunction, SectionHeader, API_SET_SCHEMA_VERSION_V6,
    COFF_HEADER_SIZE, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_RESOURCE, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    PE64_OPTIONAL_HEADER_MIN_SIZE, SECTION_HEADER_SIZE,
};
use std::time::Instant;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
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

fn build_minimal_valid_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0xC00];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 4);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + COFF_HEADER_SIZE;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 4, 0x200);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, 0x0000_0001_4000_0000);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x5000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
    // Exception (.pdata) at 0x3000, size 12
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x3000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
    // BaseReloc (.reloc) at 0x4000, size 12
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x4000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 12);
    // TLS at 0x2000, size 40
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

    let sec_base = opt + 240;
    let specs = [
        (
            *b".text\0\0\0",
            0x180u32,
            0x1000u32,
            0x200u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 0x00C, 0x3000, 0x200, 0x800, 0x4000_0040),
        (*b".reloc\0\0", 0x00C, 0x4000, 0x200, 0xA00, 0x4200_0040),
    ];
    for (i, (name, vs, va, rs, ptr, ch)) in specs.iter().enumerate() {
        let s = sec_base + i * SECTION_HEADER_SIZE;
        img[s..s + 8].copy_from_slice(name);
        write_u32(&mut img, s + 8, *vs);
        write_u32(&mut img, s + 12, *va);
        write_u32(&mut img, s + 16, *rs);
        write_u32(&mut img, s + 20, *ptr);
        write_u32(&mut img, s + 36, *ch);
    }

    // .text: ret + 64-bit reloc target at RVA 0x1040
    img[0x400] = 0xC3;
    write_u64(&mut img, 0x440, 0x0000_0001_4000_2000);

    // .rdata: valid IMAGE_TLS_DIRECTORY64 at RVA 0x2000 (file 0x600)
    write_u64(&mut img, 0x600, 0x0000_0001_4000_2040);
    write_u64(&mut img, 0x608, 0x0000_0001_4000_2050);
    write_u64(&mut img, 0x610, 0x0000_0001_4000_2030);
    write_u64(&mut img, 0x618, 0x0000_0001_4000_2060);
    write_u32(&mut img, 0x620, 16);
    write_u32(&mut img, 0x624, 0x0050_0000);
    write_u64(&mut img, 0x660, 0x0000_0001_4000_1000);
    write_u64(&mut img, 0x668, 0);

    // .pdata: 1 RUNTIME_FUNCTION at 0x1000..0x1001
    write_u32(&mut img, 0x800, 0x1000);
    write_u32(&mut img, 0x804, 0x1001);
    write_u32(&mut img, 0x808, 0x2080);

    // .reloc: 1 block (page 0x1000, size 12 = header + 2 entries)
    write_u32(&mut img, 0xA00, 0x1000);
    write_u32(&mut img, 0xA04, 12);
    write_u16(&mut img, 0xA08, (10u16 << 12) | 0x040);
    write_u16(&mut img, 0xA0A, 0);

    img
}

fn build_valid_apiset_v6_blob(entries: &[(&str, &[(&str, &str)])]) -> Vec<u8> {
    // Header: 28 bytes
    // Entry array: count * 24 bytes
    // Value arrays: total_values * 20 bytes
    // UTF-16LE string pool after value arrays
    let count = entries.len();
    let total_values: usize = entries.iter().map(|(_, vals)| vals.len()).sum();
    let entry_offset = 28usize;
    let values_base = entry_offset + count * 24;
    let mut string_pool = Vec::<u8>::new();
    let string_base = values_base + total_values * 20;

    let mut push_utf16 = |s: &str| -> (u32, u32) {
        if s.is_empty() {
            return (0, 0);
        }
        while string_pool.len() % 2 != 0 {
            string_pool.push(0);
        }
        let off = (string_base + string_pool.len()) as u32;
        for u in s.encode_utf16() {
            string_pool.extend_from_slice(&u.to_le_bytes());
        }
        let len = (s.encode_utf16().count() * 2) as u32;
        (off, len)
    };

    let mut entry_bytes = Vec::with_capacity(count * 24);
    let mut value_bytes = Vec::with_capacity(total_values * 20);
    let mut cur_val_idx = 0usize;

    for (name, vals) in entries {
        let (name_off, name_len) = push_utf16(name);
        let hashed_len = name
            .rsplit_once('-')
            .map(|(prefix, _)| (prefix.encode_utf16().count() * 2) as u32)
            .unwrap_or(name_len);
        let val_off = (values_base + cur_val_idx * 20) as u32;
        let val_cnt = vals.len() as u32;

        entry_bytes.extend_from_slice(&1u32.to_le_bytes()); // flags = sealed
        entry_bytes.extend_from_slice(&name_off.to_le_bytes());
        entry_bytes.extend_from_slice(&name_len.to_le_bytes());
        entry_bytes.extend_from_slice(&hashed_len.to_le_bytes());
        entry_bytes.extend_from_slice(&val_off.to_le_bytes());
        entry_bytes.extend_from_slice(&val_cnt.to_le_bytes());

        for (alias, host) in *vals {
            let (alias_off, alias_len) = push_utf16(alias);
            let (host_off, host_len) = push_utf16(host);
            value_bytes.extend_from_slice(&0u32.to_le_bytes()); // flags
            value_bytes.extend_from_slice(&alias_off.to_le_bytes());
            value_bytes.extend_from_slice(&alias_len.to_le_bytes());
            value_bytes.extend_from_slice(&host_off.to_le_bytes());
            value_bytes.extend_from_slice(&host_len.to_le_bytes());
            cur_val_idx += 1;
        }
    }

    let total_size = string_base + string_pool.len();
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&API_SET_SCHEMA_VERSION_V6.to_le_bytes());
    out.extend_from_slice(&(total_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&(entry_offset as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // hash_offset (optional)
    out.extend_from_slice(&31u32.to_le_bytes()); // hash_factor
    out.extend_from_slice(&entry_bytes);
    out.extend_from_slice(&value_bytes);
    out.extend_from_slice(&string_pool);
    out
}

#[test]
fn regression_map_image_buffer_rejects_overlapping_bss_tails_and_pure_bss() {
    let bytes = build_minimal_valid_pe64();
    let base_pe = Pe64Image::parse(&bytes).expect("baseline PE64 parses");

    // 1. BSS tail overlap: .text virtual_size = 0x1800 overlaps .rdata at 0x2000,
    // even though raw file-backed copy is only 0x200 bytes.
    let mut bss_tail_pe = base_pe.clone();
    bss_tail_pe.sections[0].virtual_size = 0x1800;
    let err = bss_tail_pe
        .map_image_buffer(&bytes, None)
        .expect_err("overlapping BSS tail must be rejected");
    assert!(
        err.to_string().contains("overlapping mapped section"),
        "unexpected error: {err}"
    );

    // 2. Pure BSS section (size_of_raw_data == 0, pointer_to_raw_data == 0) overlapping .rdata.
    let mut pure_bss_pe = base_pe.clone();
    pure_bss_pe.sections.push(SectionHeader {
        name: ".bss".to_owned(),
        virtual_size: 0x400,
        virtual_address: 0x2100,
        size_of_raw_data: 0,
        pointer_to_raw_data: 0,
        characteristics: 0xC000_0080,
    });
    let err2 = pure_bss_pe
        .map_image_buffer(&bytes, None)
        .expect_err("overlapping pure BSS section must be rejected");
    assert!(
        err2.to_string().contains("overlapping mapped section"),
        "unexpected error: {err2}"
    );

    // 3. Valid FileAlignment padding (VirtualSize < SizeOfRawData) still maps cleanly.
    let mapped = base_pe
        .map_image_buffer(&bytes, None)
        .expect("valid PE64 with FileAlignment padding must still map");
    assert_eq!(mapped.len(), base_pe.optional.size_of_image as usize);
}

#[test]
fn regression_choose_aslr_base_near_u64_max_preserves_alignment_and_nonzero_delta() {
    let extreme_bases = [
        0u64,
        0x1_0000,
        0x0000_0001_4000_0000,
        u64::MAX - 0xFFFF,
        0xFFFF_FFFF_FFFF_0000,
        u64::MAX,
    ];
    for base in extreme_bases {
        for seed in 0u64..64 {
            let chosen = choose_aslr_base(base, seed);
            assert_ne!(
                chosen, base,
                "choose_aslr_base(0x{base:016x}, {seed}) must always slide away from preferred_base"
            );
            if (base & 0xFFFF) == 0 {
                assert_eq!(
                    chosen & 0xFFFF,
                    0,
                    "choose_aslr_base(0x{base:016x}, {seed}) broke 64 KiB alignment: 0x{chosen:016x}"
                );
            }
        }
    }
}

#[test]
fn regression_resources_rva_span_in_pe_ignores_overflowing_earlier_section() {
    let bytes = vec![0xABu8; 0x800];
    let mut data_directories = vec![DataDirectory::default(); 16];
    data_directories[IMAGE_DIRECTORY_ENTRY_RESOURCE] = DataDirectory {
        virtual_address: 0x1020,
        size: 0x100,
    };
    let pe = Pe64Image {
        e_lfanew: 0x80,
        coff: CoffHeader {
            machine: IMAGE_FILE_MACHINE_AMD64,
            number_of_sections: 2,
            time_date_stamp: 0,
            pointer_to_symbol_table: 0,
            number_of_symbols: 0,
            size_of_optional_header: 240,
            characteristics: 0x0022,
        },
        optional: OptionalHeader64 {
            magic: IMAGE_NT_OPTIONAL_HDR64_MAGIC,
            major_linker_version: 14,
            minor_linker_version: 0,
            size_of_code: 0x200,
            address_of_entry_point: 0x1000,
            image_base: 0x1_4000_0000,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x3000,
            size_of_headers: 0x400,
            subsystem: 3,
            dll_characteristics: 0,
            number_of_rva_and_sizes: 16,
            data_directories,
        },
        sections: vec![
            // Section 0 has pointer_to_raw_data + delta overflow for RVA 0x1020
            SectionHeader {
                name: ".bad".to_owned(),
                virtual_size: 0x40,
                virtual_address: 0x1000,
                size_of_raw_data: 0x40,
                pointer_to_raw_data: 0xFFFF_FFF0,
                characteristics: 0x4000_0040,
            },
            // Section 1 legitimately backs RVA 0x1020 with 0x200 bytes
            SectionHeader {
                name: ".rsrc".to_owned(),
                virtual_size: 0x200,
                virtual_address: 0x1000,
                size_of_raw_data: 0x200,
                pointer_to_raw_data: 0x400,
                characteristics: 0x4000_0040,
            },
        ],
        imports: Vec::new(),
        delay_imports: Vec::new(),
    };
    // Must not fail with a false section-0 remaining-bytes error; instead parses section 1
    // (which contains 0xAB bytes and cleanly returns a parse error on directory header/count).
    let res = list_resources_in_pe(&bytes, &pe);
    assert!(res.is_err());
    let msg = res.unwrap_err().to_string();
    assert!(
        !msg.contains(".bad"),
        "must not check bounds against skipped overflowing section: {msg}"
    );
}

#[test]
fn regression_tls_and_pdata_ignore_u32_wrapping_section_spans() {
    let bytes = build_minimal_valid_pe64();
    let mut pe = Pe64Image::parse(&bytes).expect("baseline PE64 parses");
    // Prepend a pathological section whose virtual_address + mapped_span wraps u32.
    pe.sections.insert(
        0,
        SectionHeader {
            name: ".wrap".to_owned(),
            virtual_size: 0x4000,
            virtual_address: 0xFFFF_E000,
            size_of_raw_data: 0x4000,
            pointer_to_raw_data: 0x400,
            characteristics: 0x4000_0040,
        },
    );
    // TLS and .pdata must still parse cleanly without matching the wrapping section.
    let tls_meta = parse_tls_directory(&bytes, &pe).expect("TLS metadata parses");
    assert!(tls_meta.is_some());
    let tls_plan = parse_static_tls(&bytes, &pe, None).expect("static TLS parses");
    assert!(tls_plan.is_some());
    let pdata_scan = scan_pdata_amd_isa(&bytes, &pe, None).expect("pdata scan succeeds");
    assert_eq!(pdata_scan.runtime_functions.len(), 1);
}

#[test]
fn regression_apiset_chained_and_cyclic_overrides_and_empty_version_prefix() {
    let mut resolver = ApiSetResolver::new();
    // 2-hop chain: A -> B -> kernelbase.dll
    resolver.insert_override(
        "api-ms-win-core-chain-a-l1-1-0.dll",
        "api-ms-win-core-chain-b-l1-1-0.dll",
    );
    resolver.insert_override("api-ms-win-core-chain-b-l1-1-0.dll", "kernelbase.dll");
    let chained = resolver.resolve("api-ms-win-core-chain-a-l1-1-0.dll");
    assert_eq!(chained.canonical_module, "kernelbase.dll");

    // 2-node cycle: X -> Y -> X must terminate cleanly and fall back to built-in mapping.
    resolver.insert_override(
        "api-ms-win-crt-cycle-x-l1-1-0.dll",
        "api-ms-win-crt-cycle-y-l1-1-0.dll",
    );
    resolver.insert_override(
        "api-ms-win-crt-cycle-y-l1-1-0.dll",
        "api-ms-win-crt-cycle-x-l1-1-0.dll",
    );
    let cyclic = resolver.resolve("api-ms-win-crt-cycle-x-l1-1-0.dll");
    assert_eq!(cyclic.canonical_module, "ucrtbase.dll");

    // Self-loop: S -> S must terminate cleanly and fall back to built-in mapping.
    resolver.insert_override(
        "api-ms-win-core-self-l1-1-0.dll",
        "api-ms-win-core-self-l1-1-0.dll",
    );
    let self_loop = resolver.resolve("api-ms-win-core-self-l1-1-0.dll");
    assert_eq!(self_loop.canonical_module, "kernel32.dll");

    // Empty contract prefix before version tag must yield version_tag == None.
    let empty_prefix = resolver.resolve("-l1-1-0.dll");
    assert_eq!(empty_prefix.version_tag, None);
}

#[test]
fn regression_apiset_v6_binary_schema_valid_and_adversarial_rejection() {
    let blob = build_valid_apiset_v6_blob(&[
        (
            "api-ms-win-core-synch-l1-2-0",
            &[("", "kernelbase.dll"), ("kernelbase.dll", "ntdll.dll")],
        ),
        ("api-ms-win-crt-heap-l1-1-0", &[("", "ucrtbase.dll")]),
    ]);

    let schema = parse_apiset_v6_schema(&blob).expect("valid API-Set v6 schema parses");
    assert_eq!(schema.version, API_SET_SCHEMA_VERSION_V6);
    assert_eq!(schema.entries.len(), 2);
    assert_eq!(
        schema
            .resolve("api-ms-win-core-synch-l1-2-0.dll", None)
            .as_deref(),
        Some("kernelbase.dll")
    );
    // Host-specific alias override when imported from kernelbase.dll
    assert_eq!(
        schema
            .resolve("api-ms-win-core-synch-l1-2-1.dll", Some("KERNELBASE.DLL"))
            .as_deref(),
        Some("ntdll.dll")
    );
    assert_eq!(
        schema
            .resolve("api-ms-win-crt-heap-l1-1-9.dll", None)
            .as_deref(),
        Some("ucrtbase.dll")
    );
    assert_eq!(schema.resolve("kernel32.dll", None), None);

    let resolver = schema.into_resolver();
    assert_eq!(
        resolver
            .resolve("api-ms-win-core-synch-l1-2-0.dll")
            .canonical_module,
        "kernelbase.dll"
    );

    // Adversarial rejections:
    // 1. Bad schema version (v4 instead of v6)
    let mut bad_ver = blob.clone();
    write_u32(&mut bad_ver, 0, 4);
    assert!(parse_apiset_v6_schema(&bad_ver).is_err());

    // 2. Declared size exceeds buffer length
    let mut bad_size = blob.clone();
    write_u32(&mut bad_size, 4, (blob.len() as u32) + 16);
    assert!(parse_apiset_v6_schema(&bad_size).is_err());

    // 3. Odd UTF-16LE name_length
    let mut odd_len = blob.clone();
    write_u32(&mut odd_len, 28 + 8, 15);
    assert!(parse_apiset_v6_schema(&odd_len).is_err());

    // 4. hashed_length > name_length
    let mut bad_hash_len = blob.clone();
    write_u32(&mut bad_hash_len, 28 + 12, 0x1000);
    assert!(parse_apiset_v6_schema(&bad_hash_len).is_err());

    // 5. Huge entry count overflow
    let mut huge_count = blob.clone();
    write_u32(&mut huge_count, 12, u32::MAX);
    assert!(parse_apiset_v6_schema(&huge_count).is_err());
}

#[test]
fn fuzz_1000_pe64_headers_sections_imports_exports_debug_resources() {
    let start = Instant::now();
    let baseline = build_minimal_valid_pe64();
    let mut rng = SplitMix64::new(0x0770_0001_CAFE_BABE);
    let mut parsed_ok = 0usize;

    for case in 0..1000usize {
        let mut buf = if case % 4 == 0 {
            let len = rng.next_usize(1536);
            let mut b = vec![0u8; len];
            rng.fill_bytes(&mut b);
            b
        } else {
            let mut b = baseline.clone();
            let mutations = 1 + rng.next_usize(12);
            for _ in 0..mutations {
                let pos = rng.next_usize(b.len());
                b[pos] ^= (rng.next_u32() & 0xFF) as u8;
            }
            if case % 5 == 0 {
                let trunc = rng.next_usize(b.len());
                b.truncate(trunc);
            } else if case % 7 == 0 {
                // Inject adversarial directory entries for export/import/resource/debug
                let opt = 0x84 + COFF_HEADER_SIZE;
                let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
                if dd + 16 * 8 <= b.len() {
                    let idx = match case % 3 {
                        0 => IMAGE_DIRECTORY_ENTRY_EXPORT,
                        1 => IMAGE_DIRECTORY_ENTRY_IMPORT,
                        _ => IMAGE_DIRECTORY_ENTRY_RESOURCE,
                    };
                    write_u32(&mut b, dd + idx * 8, rng.next_u32());
                    write_u32(&mut b, dd + idx * 8 + 4, rng.next_u32());
                }
            }
            b
        };

        if let Ok(pe) = Pe64Image::parse(&buf) {
            parsed_ok += 1;
            let _ = pe.overlapping_sections();
            let _ = pe.writable_executable_sections();
            let _ = pe.canonical_import_modules();
            let _ = parse_export_directory(&buf, &pe);
            let _ = al_loader::debug_exports::parse_debug_directory(&buf, &pe);
            let _ = parse_load_config(&pe, &buf);
            let _ = parse_security_directory(&buf, &pe);
            let _ = list_resources_in_pe(&buf, &pe);
            let _ = extract_manifest_info_in_pe(&buf, &pe);
            let _ = extract_version_info_in_pe(&buf, &pe);
            if pe.optional.size_of_image <= 256 * 1024 {
                if let Ok(mapped) = pe.map_image_buffer(&buf, None) {
                    let _ = parse_load_config_from_mapped(&mapped);
                    let rva = rng.next_u32() & 0x3FFF;
                    let sz = rng.next_u32() & 0x0FFF;
                    let _ = parse_export_directory_from_mapped(&mapped, rva, sz);
                    let _ = al_loader::debug_exports::parse_debug_directory_from_mapped(
                        &mapped, rva, sz,
                    );
                }
            }
        }

        // Also fuzz standalone resource payload decoders on bounded slices.
        let slice = &buf[..buf.len().min(512)];
        let _ = parse_dialog_template(slice);
        let _ = parse_menu_template(slice);
        let _ = decode_bitmap(slice);
        let _ = decode_accelerator_table(slice);
        let _ = parse_group_icon(slice);
        let _ = parse_icon_image_info(slice);
        let _ = decode_manifest(slice);
        buf.clear();
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 15,
        "1,000-case PE64 header/section/import/export/resource fuzz exceeded time budget: {elapsed:?}"
    );
    eprintln!(
        "[entry770 fuzz 1/3] 1000 PE64 header+section+import+export+resource cases completed in {elapsed:?} (parsed_ok={parsed_ok})"
    );
}

#[test]
fn fuzz_1000_reloc_tls_delay_load_and_pdata_unwind() {
    let start = Instant::now();
    let baseline = build_minimal_valid_pe64();
    let mut rng = SplitMix64::new(0x0770_0002_DEAD_BEEF);
    let mut pipeline_ok = 0usize;

    for case in 0..1000usize {
        let mut buf = baseline.clone();
        let target_region = case % 5;
        let mutations = 1 + rng.next_usize(10);
        for _ in 0..mutations {
            let pos = match target_region {
                0 => 0xA00 + rng.next_usize(0x200), // .reloc
                1 => 0x600 + rng.next_usize(0x200), // .rdata (TLS)
                2 => 0x800 + rng.next_usize(0x200), // .pdata
                3 => 0x400 + rng.next_usize(0x200), // .text
                _ => rng.next_usize(buf.len()),
            };
            buf[pos] ^= (rng.next_u32() & 0xFF) as u8;
        }
        if case % 6 == 0 {
            let opt = 0x84 + COFF_HEADER_SIZE;
            let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
            write_u32(
                &mut buf,
                dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
                0x2000 + (rng.next_u32() & 0x1FC),
            );
            write_u32(
                &mut buf,
                dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
                (rng.next_u32() & 0x1F) * 32,
            );
        }
        if case % 11 == 0 {
            let trunc = 0x400 + rng.next_usize(buf.len() - 0x400);
            buf.truncate(trunc);
        }

        if let Ok(pe) = Pe64Image::parse(&buf) {
            let _ = parse_tls_directory(&buf, &pe);
            let _ = parse_static_tls(&buf, &pe, None);
            let _ = delay_imports::parse_delay_imports(&pe, &buf);
            let _ = parse_runtime_functions(&buf, &pe);
            let scan = scan_pdata_amd_isa(&buf, &pe, None);

            if pe.optional.size_of_image <= 256 * 1024 {
                if let Ok(mut mapped) = pe.map_image_buffer(&buf, None) {
                    let target_base = choose_aslr_base(pe.optional.image_base, rng.next_u64());
                    if let Ok(reloc_table) = parse_base_relocations(&buf, &pe) {
                        let _ = apply_base_relocations(
                            &mut mapped,
                            &reloc_table,
                            pe.optional.image_base,
                            target_base,
                            None,
                        );
                    }
                    let _ = parse_static_tls_from_mapped(&mapped, &pe, target_base, None);
                    let _ = parse_tls_directory_from_mapped(&mapped, &pe, target_base);
                    let _ = delay_imports::parse_delay_imports_from_mapped(
                        &mapped,
                        pe.optional.image_base,
                    );
                    let rf = RuntimeFunction {
                        begin_rva: 0x1000,
                        end_rva: 0x1020,
                        unwind_info_rva: rng.next_u32() & 0x4FFF,
                    };
                    let _ = resolve_unwind_info(&mapped, rf);
                    let _ = resolve_unwind_chain(&mapped, rf);
                    let _ = parse_unwind_info(&mapped, (rng.next_u32() & 0x4FFF) as usize);
                    if let Ok(report) = scan {
                        let _ = rewrite_amd_isa_in_mapped_image(
                            &mut mapped,
                            &report,
                            Some(0x1100),
                            None,
                        );
                    }
                }
            }

            if pe.optional.size_of_image <= 256 * 1024
                && run_m1_loader_pipeline(&buf, Some(0x1_4010_0000), Some(0x1100), None).is_ok()
            {
                pipeline_ok += 1;
            }
        }

        // Direct x86-64 decoder fuzz on random code bytes
        let mut code = [0u8; 64];
        rng.fill_bytes(&mut code);
        let _ = scan_code_buffer_amd_isa(&code, 0x1000);
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 15,
        "1,000-case reloc/TLS/delay-load/pdata fuzz exceeded time budget: {elapsed:?}"
    );
    eprintln!(
        "[entry770 fuzz 2/3] 1000 reloc+TLS+delay-load+pdata cases completed in {elapsed:?} (pipeline_ok={pipeline_ok})"
    );
}

#[test]
fn fuzz_1000_apiset_v6_resolver_and_binary_schema() {
    let start = Instant::now();
    let baseline_schema = build_valid_apiset_v6_blob(&[
        (
            "api-ms-win-core-processthreads-l1-1-0",
            &[("", "kernel32.dll"), ("kernel32.dll", "kernelbase.dll")],
        ),
        ("api-ms-win-crt-runtime-l1-1-0", &[("", "ucrtbase.dll")]),
        ("ext-ms-win-ntuser-window-l1-1-0", &[("", "user32.dll")]),
    ]);
    let mut rng = SplitMix64::new(0x0770_0003_FACE_FEED);
    let mut binary_ok = 0usize;

    let prefixes = [
        "api-ms-win-core-",
        "api-ms-win-crt-",
        "ext-ms-win-ntuser-",
        "api-",
        "ext-",
        "-",
        "",
        "KERNEL32",
    ];
    let suffixes = [
        "-l1-1-0.dll",
        "-l1-2-99.DLL",
        "-l--0.dll",
        ".",
        "..",
        ".dll\0",
        "",
        "-\u{00E9}-l1-1-0.dll",
    ];

    for case in 0..1000usize {
        // Part A: Binary API-Set v6 schema fuzzing
        let mut blob = if case % 4 == 0 {
            let len = rng.next_usize(512);
            let mut b = vec![0u8; len];
            rng.fill_bytes(&mut b);
            if b.len() >= 4 && case % 8 == 0 {
                write_u32(&mut b, 0, API_SET_SCHEMA_VERSION_V6);
            }
            b
        } else {
            let mut b = baseline_schema.clone();
            let mutations = 1 + rng.next_usize(8);
            for _ in 0..mutations {
                let pos = rng.next_usize(b.len());
                b[pos] ^= (rng.next_u32() & 0xFF) as u8;
            }
            if case % 5 == 0 {
                let trunc = rng.next_usize(b.len());
                b.truncate(trunc);
            }
            b
        };

        if let Ok(schema) = parse_apiset_v6_schema(&blob) {
            binary_ok += 1;
            let _ = schema.resolve("api-ms-win-core-processthreads-l1-1-0.dll", None);
            let _ = schema.resolve(
                "api-ms-win-core-processthreads-l1-1-5.dll",
                Some("kernel32.dll"),
            );
            let from_schema = schema.into_resolver();
            let _ = from_schema.resolve("api-ms-win-crt-runtime-l1-1-0.dll");
        }
        blob.clear();

        // Part B: String API-Set resolver & cyclic override graph fuzzing
        let p = prefixes[rng.next_usize(prefixes.len())];
        let s = suffixes[rng.next_usize(suffixes.len())];
        let mid_len = rng.next_usize(24);
        let mut mid = String::with_capacity(mid_len);
        for _ in 0..mid_len {
            let ch = (b'a' + (rng.next_u32() % 26) as u8) as char;
            mid.push(ch);
        }
        let query = format!("{p}{mid}{s}");

        let _ = is_api_set_name(&query);
        let _ = normalize_dll_name(&query);
        let _ = resolve_api_set(&query);
        let _ = canonical_module_name(&query);

        let mut resolver = ApiSetResolver::new();
        let node_a = format!("api-ms-win-core-fuzz{case}a-l1-1-0.dll");
        let node_b = format!("api-ms-win-core-fuzz{case}b-l1-1-0.dll");
        if case % 2 == 0 {
            // Cyclic override graph A -> B -> A
            resolver.insert_override(&node_a, &node_b);
            resolver.insert_override(&node_b, &node_a);
        } else {
            // Acyclic 2-hop override chain A -> B -> kernelbase.dll
            resolver.insert_override(&node_a, &node_b);
            resolver.insert_override(&node_b, "kernelbase.dll");
        }
        let resolved_a = resolver.resolve(&node_a);
        assert!(!resolved_a.canonical_module.is_empty());
        let _ = resolver.resolve(&query);
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 15,
        "1,000-case API-Set v6 resolver + binary schema fuzz exceeded time budget: {elapsed:?}"
    );
    eprintln!(
        "[entry770 fuzz 3/3] 1000 API-Set v6 resolver+binary schema cases completed in {elapsed:?} (binary_ok={binary_ok})"
    );
}
