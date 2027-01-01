//! Entry #824: M13 deep security/stability hardening regression tests and 4x 1,000-case
//! deterministic fuzz harnesses for `al-loader`:
//! - `lib.rs` (PE64 headers, sections, imports, image mapping)
//! - `resources.rs` (`.rsrc` trees, cycles, depth, UTF-16 names, `VS_FIXEDFILEINFO`, manifest XML)
//! - `resource_decoders.rs` (`RT_DIALOG`, `RT_MENU`, `RT_VERSION`, `RT_ICON`/`RT_GROUP_ICON`,
//!   `RT_STRING`, `RT_BITMAP`, `RT_ACCELERATOR`, `RT_MANIFEST`)
//! - `pdata_isa.rs` (`.pdata` `RUNTIME_FUNCTION`, `.xdata` `UNWIND_INFO`/chains, x64 ISA decoder)
//! - `debug_exports.rs` (export directory, forwarders, chain resolver, debug directory, CodeView RSDS)

use al_loader::debug_exports::{
    format_microsoft_guid, parse_codeview_rsds, parse_debug_directory_from_mapped,
    strip_pdb_directory_prefix, CODEVIEW_RSDS_SIGNATURE, IMAGE_DEBUG_DIRECTORY_SIZE,
    IMAGE_DEBUG_TYPE_CODEVIEW, IMAGE_EXPORT_DIRECTORY_SIZE, MAX_EXPORT_FORWARD_DEPTH,
};
use al_loader::resources::MAX_MANIFEST_XML_TAGS;
use al_loader::{
    decode_accelerator_table, decode_bitmap, decode_manifest, decode_manifest_xml, emulate_clzero,
    emulate_extrq_imm, emulate_extrq_reg, emulate_insertq_imm, emulate_insertq_reg,
    extract_decoded_manifest, extract_manifest_info, extract_manifest_utf8, extract_version_info,
    extract_version_info_full, find_resource, is_forwarded_export_rva, list_resource_types,
    list_resources, lookup_runtime_function, normalize_runtime_functions, parse_dialog_template,
    parse_export_directory_from_mapped, parse_forwarder_string, parse_group_icon,
    parse_icon_image_info, parse_manifest_info, parse_menu_template, parse_runtime_functions,
    parse_string_table_block, parse_unwind_info, parse_version_info, parse_vs_fixed_file_info,
    resolve_export_chain, resolve_unwind_chain, resolve_unwind_info,
    rewrite_amd_isa_in_mapped_image, scan_code_buffer_amd_isa, scan_pdata_amd_isa, CoffHeader,
    ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol, OptionalHeader64, Pe64Image,
    ResourceId, RuntimeFunction, SectionHeader, COFF_HEADER_SIZE, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, MAX_PE_SECTIONS,
    PE64_OPTIONAL_HEADER_MIN_SIZE, PNG_SIGNATURE, RT_MANIFEST, SECTION_HEADER_SIZE,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_exclusive
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf {
            *b = self.next_u8();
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

/// Builds a minimal valid PE64 image with `.text`, `.rdata` (1 import), and `.pdata` (1 function).
fn build_minimal_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0xA00];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    write_u32(&mut img, 0x3C, e_lfanew as u32);
    write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 3);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + COFF_HEADER_SIZE;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, 0x0000_0001_4000_0000);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x4000); // SizeOfImage
    write_u32(&mut img, opt + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x3000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);

    let sec_base = opt + 240;
    let specs = [
        (
            *b".text\0\0\0",
            0x100u32,
            0x1000u32,
            0x200u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 0x00C, 0x3000, 0x200, 0x800, 0x4000_0040),
    ];
    for (i, (name, vsize, va, rsize, ptr, chars)) in specs.iter().enumerate() {
        let s = sec_base + i * SECTION_HEADER_SIZE;
        img[s..s + 8].copy_from_slice(name);
        write_u32(&mut img, s + 8, *vsize);
        write_u32(&mut img, s + 12, *va);
        write_u32(&mut img, s + 16, *rsize);
        write_u32(&mut img, s + 20, *ptr);
        write_u32(&mut img, s + 36, *chars);
    }

    // .text: CLZERO + RET
    img[0x400..0x404].copy_from_slice(&[0x0F, 0x01, 0xFC, 0xC3]);

    // .rdata: 1 import descriptor (KERNEL32.dll -> ExitProcess)
    write_u32(&mut img, 0x600, 0x2040);
    write_u32(&mut img, 0x600 + 12, 0x2060);
    write_u32(&mut img, 0x600 + 16, 0x2070);
    write_u64(&mut img, 0x640, 0x2080);
    write_u64(&mut img, 0x648, 0);
    img[0x660..0x66D].copy_from_slice(b"KERNEL32.dll\0");
    write_u16(&mut img, 0x680, 1);
    img[0x682..0x68E].copy_from_slice(b"ExitProcess\0");

    // .pdata: 1 RUNTIME_FUNCTION covering 0x1000..0x1004
    write_u32(&mut img, 0x800, 0x1000);
    write_u32(&mut img, 0x804, 0x1004);
    write_u32(&mut img, 0x808, 0x20A0);

    img
}

// ============================================================================
// Targeted Regression Tests (1 per module)
// ============================================================================

#[test]
fn entry824_pe64_section_cap_header_overlap_empty_imports_and_sweep_overlaps() {
    // 1. Reject section count above MAX_PE_SECTIONS.
    let over_cap = (MAX_PE_SECTIONS + 1) as u16;
    let needed = 0x80 + 4 + COFF_HEADER_SIZE + 240 + usize::from(over_cap) * SECTION_HEADER_SIZE;
    let mut huge_sec_pe = vec![0u8; needed];
    write_u16(&mut huge_sec_pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut huge_sec_pe, 0x3C, 0x80);
    write_u32(&mut huge_sec_pe, 0x80, IMAGE_NT_SIGNATURE);
    write_u16(&mut huge_sec_pe, 0x84, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut huge_sec_pe, 0x86, over_cap);
    write_u16(&mut huge_sec_pe, 0x84 + 16, 240);
    let opt = 0x84 + COFF_HEADER_SIZE;
    write_u16(&mut huge_sec_pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut huge_sec_pe, opt + 108, 16);
    assert!(
        Pe64Image::parse(&huge_sec_pe).is_err(),
        "section count exceeding MAX_PE_SECTIONS must be rejected"
    );

    // 2. Reject section overlapping PE headers in map_image_buffer.
    let mut hdr_overlap = build_minimal_pe64();
    let sec0_off = 0x80 + 4 + COFF_HEADER_SIZE + 240;
    write_u32(&mut hdr_overlap, sec0_off + 12, 0x100); // VirtualAddress inside 0x400 headers
    let pe = Pe64Image::parse(&hdr_overlap).expect("header parse succeeds before map");
    assert!(
        pe.map_image_buffer(&hdr_overlap, None).is_err(),
        "section overlapping PE headers must fail map_image_buffer"
    );

    // 3. Reject empty import DLL name and empty import symbol name.
    let mut empty_dll = build_minimal_pe64();
    empty_dll[0x660] = 0; // empty DLL name
    assert!(
        Pe64Image::parse(&empty_dll).is_err(),
        "empty import DLL name must be rejected"
    );

    let mut empty_sym = build_minimal_pe64();
    empty_sym[0x682] = 0; // empty symbol name
    assert!(
        Pe64Image::parse(&empty_sym).is_err(),
        "empty import symbol name must be rejected"
    );

    // 4. Sweep-line overlapping_sections stays bounded even on manually constructed huge section sets.
    let synthetic = Pe64Image {
        e_lfanew: 0x80,
        coff: CoffHeader {
            machine: IMAGE_FILE_MACHINE_AMD64,
            number_of_sections: 200,
            time_date_stamp: 0,
            pointer_to_symbol_table: 0,
            number_of_symbols: 0,
            size_of_optional_header: 240,
            characteristics: 0,
        },
        optional: OptionalHeader64 {
            magic: IMAGE_NT_OPTIONAL_HDR64_MAGIC,
            major_linker_version: 14,
            minor_linker_version: 0,
            size_of_code: 0,
            address_of_entry_point: 0x1000,
            image_base: 0x1_4000_0000,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x2000,
            size_of_headers: 0x400,
            subsystem: 3,
            dll_characteristics: 0,
            number_of_rva_and_sizes: 16,
            data_directories: Vec::new(),
        },
        sections: (0..200)
            .map(|i| SectionHeader {
                name: format!(".s{i}"),
                virtual_size: 0x1000,
                virtual_address: 0x1000,
                size_of_raw_data: 0,
                pointer_to_raw_data: 0,
                characteristics: 0,
            })
            .collect(),
        imports: Vec::new(),
        delay_imports: Vec::new(),
    };
    let overlaps = synthetic.overlapping_sections();
    assert_eq!(overlaps.len(), 4096, "overlapping_sections must be capped");
}

#[test]
fn entry824_rsrc_cycles_depth_empty_or_nul_names_and_manifest_construct_cap() {
    // 1. Empty resource name string (len_units == 0) is accepted as "" to match the Windows
    // loader on real-world PE images (e.g. Godot icon-patched executables; Entry #950).
    let mut rsrc_empty_name = vec![0u8; 64];
    write_u16(&mut rsrc_empty_name, 12, 1); // 1 named entry
    write_u32(&mut rsrc_empty_name, 16, 0x8000_0020); // name string at 0x20 (len=0)
    write_u32(&mut rsrc_empty_name, 20, 0x8000_0028); // subdir at 0x28
    let empty_types = list_resource_types(&rsrc_empty_name, 0, rsrc_empty_name.len() as u32)
        .expect("empty UTF-16 resource name should be accepted like Windows loader");
    assert_eq!(empty_types.len(), 1);

    // 2. Interior NUL in UTF-16 resource name must be rejected.
    let mut rsrc_nul_name = vec![0u8; 64];
    write_u16(&mut rsrc_nul_name, 12, 1);
    write_u32(&mut rsrc_nul_name, 16, 0x8000_0020);
    write_u32(&mut rsrc_nul_name, 20, 0x8000_0030);
    write_u16(&mut rsrc_nul_name, 0x20, 3); // 3 UTF-16 units: 'A', '\0', 'B'
    write_u16(&mut rsrc_nul_name, 0x22, b'A' as u16);
    write_u16(&mut rsrc_nul_name, 0x24, 0);
    write_u16(&mut rsrc_nul_name, 0x26, b'B' as u16);
    assert!(
        list_resource_types(&rsrc_nul_name, 0, rsrc_nul_name.len() as u32).is_err(),
        "interior NUL in UTF-16 resource name must be rejected"
    );

    // 3. Comment-flooding DoS in parse_manifest_info must hit MAX_MANIFEST_XML_TAGS.
    let mut comment_bomb = String::from("<assembly>");
    for _ in 0..=MAX_MANIFEST_XML_TAGS {
        comment_bomb.push_str("<!---->");
    }
    comment_bomb.push_str("</assembly>");
    assert!(
        parse_manifest_info(&comment_bomb).is_err(),
        "comment flood must be bounded by MAX_MANIFEST_XML_TAGS"
    );

    // 4. Unquoted '<' inside tag must be rejected by parse_manifest_info.
    assert!(
        parse_manifest_info("<assembly <bad>></assembly>").is_err(),
        "unexpected '<' inside XML tag must be rejected"
    );

    // 5. extract_manifest_utf8 rejects interior NUL bytes.
    let mut rsrc = vec![0u8; 0x100];
    // Root dir at 0x00: 1 ID entry (RT_MANIFEST = 24) -> 0x20
    write_u16(&mut rsrc, 14, 1);
    write_u32(&mut rsrc, 16, RT_MANIFEST);
    write_u32(&mut rsrc, 20, 0x8000_0020);
    // Name dir at 0x20: 1 ID entry (1) -> 0x40
    write_u16(&mut rsrc, 0x20 + 14, 1);
    write_u32(&mut rsrc, 0x20 + 16, 1);
    write_u32(&mut rsrc, 0x20 + 20, 0x8000_0040);
    // Lang dir at 0x40: 1 ID entry (0x0409) -> data entry at 0x60
    write_u16(&mut rsrc, 0x40 + 14, 1);
    write_u32(&mut rsrc, 0x40 + 16, 0x0409);
    write_u32(&mut rsrc, 0x40 + 20, 0x60);
    // Data entry at 0x60: payload at 0x80, len 12
    write_u32(&mut rsrc, 0x60, 0x80);
    write_u32(&mut rsrc, 0x64, 12);
    rsrc[0x80..0x8C].copy_from_slice(b"<a/>\0<b/>   ");
    assert!(
        extract_manifest_utf8(&rsrc, 0, rsrc.len() as u32).is_err(),
        "extract_manifest_utf8 must reject interior NUL bytes"
    );
}

#[test]
fn entry824_resource_decoders_icon_png_dib_manifest_construct_cap_and_trees() {
    // 1. Invalid PNG bit depth for RGBA (color type 6 only permits 8 or 16) and oversized dims.
    let mut bad_png = Vec::new();
    bad_png.extend_from_slice(&PNG_SIGNATURE);
    bad_png.extend_from_slice(&13u32.to_be_bytes());
    bad_png.extend_from_slice(b"IHDR");
    bad_png.extend_from_slice(&32u32.to_be_bytes());
    bad_png.extend_from_slice(&32u32.to_be_bytes());
    bad_png.push(4); // invalid bit depth for color type 6
    bad_png.push(6);
    assert!(parse_icon_image_info(&bad_png).is_err());

    let mut huge_png = bad_png.clone();
    huge_png[16..20].copy_from_slice(&100_000u32.to_be_bytes());
    huge_png[24] = 8;
    assert!(parse_icon_image_info(&huge_png).is_err());

    // 2. DIB icon with i32::MIN height must be rejected.
    let mut bad_dib = vec![0u8; 40];
    write_u32(&mut bad_dib, 0, 40);
    write_u32(&mut bad_dib, 4, 32);
    write_u32(&mut bad_dib, 8, i32::MIN as u32);
    write_u16(&mut bad_dib, 14, 32);
    assert!(parse_icon_image_info(&bad_dib).is_err());

    // 3. Comment-flooding DoS in decode_manifest_xml must hit MAX_MANIFEST_XML_TAGS.
    let mut comment_bomb = String::from("<assembly>");
    for _ in 0..=MAX_MANIFEST_XML_TAGS {
        comment_bomb.push_str("<!---->");
    }
    comment_bomb.push_str("</assembly>");
    assert!(
        decode_manifest_xml(&comment_bomb).is_err(),
        "decode_manifest_xml must cap XML construct floods"
    );

    // 4. extract_decoded_manifest reads exact LANG_NEUTRAL entry without falling back to en-US.
    let mut rsrc = vec![0u8; 0x200];
    write_u16(&mut rsrc, 14, 1);
    write_u32(&mut rsrc, 16, RT_MANIFEST);
    write_u32(&mut rsrc, 20, 0x8000_0020);
    write_u16(&mut rsrc, 0x20 + 14, 1);
    write_u32(&mut rsrc, 0x20 + 16, 1);
    write_u32(&mut rsrc, 0x20 + 20, 0x8000_0040);
    // 2 languages: LANG_NEUTRAL (0) first, LANG_EN_US (0x0409) second
    write_u16(&mut rsrc, 0x40 + 14, 2);
    write_u32(&mut rsrc, 0x40 + 16, 0x0000);
    write_u32(&mut rsrc, 0x40 + 20, 0x70);
    write_u32(&mut rsrc, 0x40 + 24, 0x0409);
    write_u32(&mut rsrc, 0x40 + 28, 0x80);
    let m0 = b"<assembly><longPathAware>true</longPathAware></assembly>";
    let m1 = b"<assembly><longPathAware>false</longPathAware></assembly>";
    write_u32(&mut rsrc, 0x70, 0xA0);
    write_u32(&mut rsrc, 0x74, m0.len() as u32);
    write_u32(&mut rsrc, 0x80, 0x100);
    write_u32(&mut rsrc, 0x84, m1.len() as u32);
    rsrc[0xA0..0xA0 + m0.len()].copy_from_slice(m0);
    rsrc[0x100..0x100 + m1.len()].copy_from_slice(m1);
    let decoded = extract_decoded_manifest(&rsrc, 0, rsrc.len() as u32)
        .expect("should parse")
        .expect("manifest present");
    assert_eq!(decoded.long_path_aware, Some(true));
}

#[test]
fn entry824_pdata_inverted_rf_cyclic_xdata_oob_unwind_and_isa_decoder() {
    // 1. resolve_unwind_info & resolve_unwind_chain must reject initial inverted RUNTIME_FUNCTION.
    let mut mapped = vec![0u8; 0x100];
    mapped[0x20] = 1; // version 1, flags 0
    let inverted = RuntimeFunction {
        begin_rva: 0x2000,
        end_rva: 0x1000,
        unwind_info_rva: 0x20,
    };
    assert!(
        resolve_unwind_info(&mapped, inverted).is_err(),
        "resolve_unwind_info must reject begin_rva > end_rva"
    );
    assert!(
        resolve_unwind_chain(&mapped, inverted).is_err(),
        "resolve_unwind_chain must reject begin_rva > end_rva"
    );

    // 2. Cyclic bit-0 indirect RUNTIME_FUNCTION must be rejected.
    write_u32(&mut mapped, 0x40, 0x1000);
    write_u32(&mut mapped, 0x44, 0x1100);
    write_u32(&mut mapped, 0x48, 0x41); // points back to itself with bit 0 set
    let indirect_rf = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1100,
        unwind_info_rva: 0x41,
    };
    assert!(resolve_unwind_info(&mapped, indirect_rf).is_err());

    // 3. Multi-slot UWOP_ALLOC_LARGE (needs 3 slots) in a 1-slot UNWIND_INFO must be rejected.
    let mut bad_unwind = vec![0u8; 16];
    bad_unwind[0] = 1; // version 1
    bad_unwind[2] = 1; // count_of_codes = 1
    bad_unwind[4] = 4; // code_offset
    bad_unwind[5] = (1 << 4) | 1; // op_info = 1, unwind_op = 1 (UWOP_ALLOC_LARGE, 3 slots)
    assert!(parse_unwind_info(&bad_unwind, 0).is_err());

    // 4. Extreme base_rva near u32::MAX in scan_code_buffer_amd_isa & rewrite_amd_isa_in_mapped_image.
    let code = [0x0F, 0x01, 0xFC, 0x0F, 0x01, 0xFA, 0x0F, 0x01, 0xFB, 0xC3];
    let scan = scan_code_buffer_amd_isa(&code, u32::MAX - 2);
    assert_eq!(scan.detected_sites.len(), 3);
    let mut tiny_mapped = vec![0xCCu8; 32];
    let plan = rewrite_amd_isa_in_mapped_image(&mut tiny_mapped, &scan, Some(16), None)
        .expect("rewrite should handle OOB site RVAs cleanly");
    assert_eq!(plan.sites.len(), 3);
}

#[test]
fn entry824_debug_exports_empty_sym_dotted_forwarder_cycles_and_codeview() {
    // 1. Forwarder strings with leading/trailing dots must be rejected.
    for bad in [
        "..Foo",
        "kernel32..Sleep",
        ".Foo",
        "kernel32.",
        "kernel32.#99999",
    ] {
        assert!(
            parse_forwarder_string(bad).is_err(),
            "malformed forwarder `{bad}` must be rejected"
        );
    }

    // 2. Empty exported symbol name in AddressOfNames must be rejected.
    let mut img = vec![0u8; 0x200];
    let dir_rva = 0x40u32;
    let eat_rva = 0x80u32;
    let enpt_rva = 0x90u32;
    let eot_rva = 0xA0u32;
    let empty_name_rva = 0xB0u32;
    write_u32(&mut img, dir_rva as usize + 16, 1); // ordinal_base
    write_u32(&mut img, dir_rva as usize + 20, 1); // NumberOfFunctions
    write_u32(&mut img, dir_rva as usize + 24, 1); // NumberOfNames
    write_u32(&mut img, dir_rva as usize + 28, eat_rva);
    write_u32(&mut img, dir_rva as usize + 32, enpt_rva);
    write_u32(&mut img, dir_rva as usize + 36, eot_rva);
    write_u32(&mut img, eat_rva as usize, 0x1000);
    write_u32(&mut img, enpt_rva as usize, empty_name_rva);
    write_u16(&mut img, eot_rva as usize, 0);
    img[empty_name_rva as usize] = 0; // empty string
    assert!(
        parse_export_directory_from_mapped(&img, dir_rva, 0x80).is_err(),
        "empty exported symbol name must be rejected"
    );

    // 3. Direct self-cycle in resolve_export_chain must be rejected.
    let dir = ExportDirectory {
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
            name: Some("Spin".to_owned()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "loop.dll".to_owned(),
                symbol: ForwardedSymbol::Name("Spin".to_owned()),
            },
        }],
    };
    assert!(
        resolve_export_chain(&dir, &ForwardedSymbol::Name("Spin".to_owned()), |_| None).is_err()
    );

    // 4. Forwarder chain exceeding MAX_EXPORT_FORWARD_DEPTH must be rejected.
    let chain_dirs: Vec<ExportDirectory> = (0..=MAX_EXPORT_FORWARD_DEPTH + 1)
        .map(|i| ExportDirectory {
            characteristics: 0,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            dll_name: format!("hop{i}.dll"),
            ordinal_base: 1,
            number_of_functions: 1,
            number_of_names: 1,
            entries: vec![ExportEntry {
                ordinal: 1,
                name: Some("Fn".to_owned()),
                aliases: Vec::new(),
                target: if i <= MAX_EXPORT_FORWARD_DEPTH {
                    ExportTarget::Forwarded {
                        dll: format!("hop{}.dll", i + 1),
                        symbol: ForwardedSymbol::Name("Fn".to_owned()),
                    }
                } else {
                    ExportTarget::LocalRva(0x1000)
                },
            }],
        })
        .collect();
    assert!(
        resolve_export_chain(
            &chain_dirs[0],
            &ForwardedSymbol::Name("Fn".to_owned()),
            |dll| {
                chain_dirs
                    .iter()
                    .find(|d| d.dll_name.eq_ignore_ascii_case(dll))
            }
        )
        .is_err(),
        "forwarder chain exceeding MAX_EXPORT_FORWARD_DEPTH must be rejected"
    );

    // 5. Truncated CodeView RSDS & unaligned debug directory must be rejected.
    assert!(parse_codeview_rsds(b"RSDS\x00\x01\x02").is_err());
    assert!(parse_debug_directory_from_mapped(&img, 0x40, 27).is_err());
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses (4,000+ cases, zero panics)
// ============================================================================

#[test]
fn entry824_fuzz_1000_pe64_headers_sections_and_imports() {
    let mut rng = XorShift64::new(0x0824_0001_5045_3634);
    let base_pe = build_minimal_pe64();
    let mut parsed_ok = 0usize;

    for case in 0..1000usize {
        let mut buf = if case % 4 == 0 {
            let len = rng.next_usize(4096);
            let mut raw = vec![0u8; len];
            rng.fill_bytes(&mut raw);
            raw
        } else {
            let mut mutated = base_pe.clone();
            let mutations = 1 + rng.next_usize(12);
            for _ in 0..mutations {
                let idx = rng.next_usize(mutated.len());
                mutated[idx] = rng.next_u8();
            }
            if case % 7 == 0 {
                let trunc = rng.next_usize(mutated.len());
                mutated.truncate(trunc);
            }
            mutated
        };

        // Inject targeted extreme header values on selected cases.
        if case % 11 == 0 && buf.len() >= 0x200 {
            let opt = 0x80 + 4 + COFF_HEADER_SIZE;
            if opt + 64 <= buf.len() {
                write_u32(&mut buf, opt + 56, u32::MAX); // huge SizeOfImage
            }
        }

        if let Ok(pe) = Pe64Image::parse(&buf) {
            parsed_ok += 1;
            let _ = pe.overlapping_sections();
            let _ = pe.writable_executable_sections();
            let _ = pe.canonical_import_modules();
            let _ = pe.rva_to_file_offset(rng.next_u32());
            // Exercise map_image_buffer for both reasonable sizes and >512 MiB OOM rejections.
            if pe.optional.size_of_image <= 2 * 1024 * 1024
                || pe.optional.size_of_image > 512 * 1024 * 1024
            {
                let _ = pe.map_image_buffer(&buf, None);
            }
        }
    }

    assert!(
        parsed_ok > 0,
        "at least some mutated PE64 cases should parse"
    );
}

#[test]
fn entry824_fuzz_1000_rsrc_trees_and_resource_decoders() {
    let mut rng = XorShift64::new(0x0824_0002_5253_5243);

    for case in 0..1000usize {
        let len = rng.next_usize(1024);
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);

        // Seed structured prefixes on alternating cases to exercise deeper parser branches.
        if buf.len() >= 32 {
            match case % 8 {
                0 => {
                    // Valid-looking root .rsrc directory header
                    write_u16(&mut buf, 12, rng.next_u16() % 4);
                    write_u16(&mut buf, 14, rng.next_u16() % 4);
                }
                1 => {
                    // DLGTEMPLATEEX signature
                    write_u16(&mut buf, 0, 1);
                    write_u16(&mut buf, 2, 0xFFFF);
                }
                2 => {
                    // MENUEX header
                    write_u16(&mut buf, 0, (case % 2) as u16);
                    write_u16(&mut buf, 2, 0);
                }
                3 => {
                    // PNG icon prefix
                    buf[0..8].copy_from_slice(&PNG_SIGNATURE);
                    buf[8..12].copy_from_slice(&13u32.to_be_bytes());
                    buf[12..16].copy_from_slice(b"IHDR");
                }
                4 => {
                    // DIB header prefix
                    write_u32(&mut buf, 0, 40);
                    write_u32(&mut buf, 4, 1 + (rng.next_u32() % 16));
                    write_u32(&mut buf, 8, 2 + (rng.next_u32() % 16));
                    write_u16(&mut buf, 12, 1);
                    write_u16(&mut buf, 14, [1, 4, 8, 24, 32][case % 5]);
                }
                5 => {
                    // GRPICONDIR header
                    write_u16(&mut buf, 0, 0);
                    write_u16(&mut buf, 2, 1);
                    write_u16(&mut buf, 4, rng.next_u16() % 8);
                }
                6 => {
                    // VS_VERSIONINFO prefix
                    let clamped_len = buf.len().min(65535) as u16;
                    write_u16(&mut buf, 0, clamped_len);
                    write_u16(&mut buf, 4, 0);
                }
                _ => {}
            }
        }

        let rva = if case % 3 == 0 {
            0
        } else {
            rng.next_usize(buf.len().saturating_add(16)) as u32
        };
        let sz = (buf.len() as u32).saturating_sub(rva.min(buf.len() as u32));

        let _ = list_resource_types(&buf, rva, sz);
        let _ = list_resources(&buf, rva, sz);
        let _ = find_resource(
            &buf,
            rva,
            sz,
            ResourceId::Id(RT_MANIFEST),
            ResourceId::Id(1),
            0,
        );
        let _ = extract_manifest_utf8(&buf, rva, sz);
        let _ = extract_manifest_info(&buf, rva, sz);
        let _ = extract_version_info(&buf, rva, sz);
        let _ = extract_version_info_full(&buf, rva, sz);
        let _ = extract_decoded_manifest(&buf, rva, sz);

        let _ = parse_dialog_template(&buf);
        let _ = parse_menu_template(&buf);
        let _ = parse_version_info(&buf);
        let _ = parse_vs_fixed_file_info(&buf);
        let _ = parse_group_icon(&buf);
        let _ = parse_icon_image_info(&buf);
        let _ = parse_string_table_block((case as u32) + 1, &buf);
        let _ = decode_bitmap(&buf);
        let _ = decode_accelerator_table(&buf);
        let _ = decode_manifest(&buf);

        let xml_lossy = String::from_utf8_lossy(&buf);
        let _ = parse_manifest_info(&xml_lossy);
        let _ = decode_manifest_xml(&xml_lossy);
    }
}

#[test]
fn entry824_fuzz_1000_pdata_xdata_and_x64_isa_decoder() {
    let mut rng = XorShift64::new(0x0824_0003_5044_4154);
    let base_pe = build_minimal_pe64();

    for case in 0..1000usize {
        // 1. Fuzz .xdata UNWIND_INFO & unwind chain resolution.
        let img_len = 16 + rng.next_usize(512);
        let mut mapped = vec![0u8; img_len];
        rng.fill_bytes(&mut mapped);

        let offset = rng.next_usize(img_len + 16);
        let _ = parse_unwind_info(&mapped, offset);

        let rf = RuntimeFunction {
            begin_rva: rng.next_u32(),
            end_rva: rng.next_u32(),
            unwind_info_rva: rng.next_u32() % (img_len as u32 + 32),
        };
        let _ = resolve_unwind_info(&mapped, rf);
        let _ = resolve_unwind_chain(&mapped, rf);

        // 2. Fuzz lookup_runtime_function & normalize_runtime_functions.
        let mut rfs = vec![
            rf,
            RuntimeFunction {
                begin_rva: rng.next_u32(),
                end_rva: rng.next_u32(),
                unwind_info_rva: rng.next_u32(),
            },
        ];
        normalize_runtime_functions(&mut rfs);
        let _ = lookup_runtime_function(&rfs, rng.next_u32());

        // 3. Fuzz x64 ISA decoder & rewriter + reference emulators.
        let code_len = rng.next_usize(256);
        let mut code = vec![0u8; code_len];
        rng.fill_bytes(&mut code);
        let base_rva = rng.next_u32();
        let scan = scan_code_buffer_amd_isa(&code, base_rva);
        let _ =
            rewrite_amd_isa_in_mapped_image(&mut mapped, &scan, Some(rng.next_u32() % 256), None);

        let a = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
        let b = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
        let _ = emulate_extrq_imm(a, rng.next_u8(), rng.next_u8());
        let _ = emulate_extrq_reg(a, b);
        let _ = emulate_insertq_imm(a, b, rng.next_u8(), rng.next_u8());
        let _ = emulate_insertq_reg(a, b);
        let _ = emulate_clzero(&mut mapped, rng.next_usize(img_len + 128));

        // 4. Fuzz full PE64 .pdata parsing + scan_pdata_amd_isa.
        let mut pe_buf = base_pe.clone();
        for _ in 0..(1 + rng.next_usize(6)) {
            let idx = 0x800 + rng.next_usize(0x200);
            pe_buf[idx] = rng.next_u8();
        }
        if case % 5 == 0 {
            let dd = 0x80 + 4 + COFF_HEADER_SIZE + PE64_OPTIONAL_HEADER_MIN_SIZE;
            write_u32(
                &mut pe_buf,
                dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
                rng.next_u32() % 600,
            );
        }
        if let Ok(pe) = Pe64Image::parse(&pe_buf) {
            let _ = parse_runtime_functions(&pe_buf, &pe);
            let _ = scan_pdata_amd_isa(&pe_buf, &pe, None);
        }
    }
}

#[test]
fn entry824_fuzz_1000_debug_exports_forwarders_and_codeview() {
    let mut rng = XorShift64::new(0x0824_0004_4558_5054);

    for case in 0..1000usize {
        let len = rng.next_usize(1024);
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);

        // Seed structured Export / Debug / RSDS headers on alternating cases.
        if buf.len() >= IMAGE_EXPORT_DIRECTORY_SIZE {
            let buf_len_u32 = buf.len() as u32;
            match case % 4 {
                0 => {
                    // Export directory at offset 0
                    write_u32(&mut buf, 20, rng.next_u32() % 16); // NumberOfFunctions
                    write_u32(&mut buf, 24, rng.next_u32() % 16); // NumberOfNames
                    write_u32(&mut buf, 28, rng.next_u32() % buf_len_u32);
                    write_u32(&mut buf, 32, rng.next_u32() % buf_len_u32);
                    write_u32(&mut buf, 36, rng.next_u32() % buf_len_u32);
                }
                1 => {
                    // Debug directory at offset 0
                    write_u32(&mut buf, 12, IMAGE_DEBUG_TYPE_CODEVIEW);
                    write_u32(&mut buf, 16, rng.next_u32() % buf_len_u32);
                    write_u32(&mut buf, 20, rng.next_u32() % buf_len_u32);
                }
                2 => {
                    // CodeView RSDS prefix
                    buf[0..4].copy_from_slice(&CODEVIEW_RSDS_SIGNATURE);
                }
                _ => {}
            }
        }

        let rva = rng.next_usize(buf.len().saturating_add(16)) as u32;
        let sz = rng.next_usize(buf.len().saturating_add(32)) as u32;

        let _ = parse_export_directory_from_mapped(&buf, rva, sz);
        let _ = parse_export_directory_from_mapped(&buf, 0, buf.len() as u32);
        let _ = parse_debug_directory_from_mapped(&buf, rva, sz);
        let _ = parse_debug_directory_from_mapped(
            &buf,
            0,
            ((buf.len() / IMAGE_DEBUG_DIRECTORY_SIZE) * IMAGE_DEBUG_DIRECTORY_SIZE) as u32,
        );
        let _ = parse_codeview_rsds(&buf);
        let _ = is_forwarded_export_rva(rng.next_u32(), rva, sz);

        let text = String::from_utf8_lossy(&buf);
        let _ = parse_forwarder_string(&text);
        let _ = strip_pdb_directory_prefix(&text);

        if buf.len() >= 16 {
            let mut guid = [0u8; 16];
            guid.copy_from_slice(&buf[..16]);
            let _ = format_microsoft_guid(&guid);
        }

        if let Ok(Some(dir)) = parse_export_directory_from_mapped(&buf, 0, buf.len() as u32) {
            if let Some(first) = dir.entries.first() {
                let sym = match &first.name {
                    Some(n) => ForwardedSymbol::Name(n.clone()),
                    None => ForwardedSymbol::Ordinal(first.ordinal as u16),
                };
                let _ = resolve_export_chain(&dir, &sym, |_| Some(&dir));
            }
        }
    }
}
