//! Entry #725: M13 `al-loader` PE64 hardening edge-case tests and two
//! deterministic 1,000-case fuzz harnesses (PE64 loader/tables and x86-64 decoder/rewriter).

use al_loader::debug_exports::parse_export_directory;
use al_loader::delay_imports;
use al_loader::load_config::parse_load_config;
use al_loader::pdata_isa::{
    emulate_clzero, emulate_extrq_imm, emulate_extrq_reg, emulate_insertq_imm, emulate_insertq_reg,
    parse_runtime_functions, resolve_unwind_chain, rewrite_amd_isa_in_mapped_image,
    scan_code_buffer_amd_isa, scan_pdata_amd_isa, RewriteStrategy,
};
use al_loader::reloc::{apply_base_relocations, parse_base_relocations};
use al_loader::resource_decoders::{
    decode_accelerator_table, decode_bitmap, parse_dialog_template, parse_group_icon,
    parse_icon_image_info, parse_menu_template, parse_string_table_block, BITMAPINFOHEADER_SIZE,
};
use al_loader::resources::{
    extract_manifest_info_in_pe, extract_version_info_in_pe, list_resources_in_pe,
    parse_manifest_info, IMAGE_DIRECTORY_ENTRY_RESOURCE, IMAGE_RESOURCE_DATA_IS_DIRECTORY,
    IMAGE_RESOURCE_NAME_IS_STRING,
};
use al_loader::security::parse_security_directory;
use al_loader::tls::{
    parse_static_tls, parse_static_tls_from_mapped, parse_tls_directory,
    parse_tls_directory_from_mapped,
};
use al_loader::{
    run_m1_loader_pipeline, Pe64Image, COFF_HEADER_SIZE, IMAGE_DIRECTORY_ENTRY_BASERELOC,
    IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG,
    IMAGE_DIRECTORY_ENTRY_SECURITY, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    IMAGE_ORDINAL_FLAG64, PE64_OPTIONAL_HEADER_MIN_SIZE, SECTION_HEADER_SIZE,
};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive == 0 {
            return 0;
        }
        (self.next_u64() as usize) % upper_exclusive
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for b in dst {
            *b = self.next_u8();
        }
    }
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn make_single_section_pe64(
    sec_name: &[u8],
    sec_va: u32,
    sec_data: &[u8],
    data_dir_idx: usize,
    dir_rva: u32,
    dir_size: u32,
) -> Vec<u8> {
    let raw_off = 0x400usize;
    let raw_len = sec_data.len().max(0x200).div_ceil(0x200) * 0x200;
    let virt_span = (raw_len as u32).div_ceil(0x1000) * 0x1000;
    let size_of_image = sec_va + virt_span;
    let mut img = vec![0u8; raw_off + raw_len];

    put_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    put_u32(&mut img, 0x3C, 0x80);
    put_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    put_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    put_u16(&mut img, coff + 2, 1);
    put_u16(&mut img, coff + 16, 240);
    put_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + COFF_HEADER_SIZE;
    put_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    put_u32(&mut img, opt + 16, sec_va);
    put_u64(&mut img, opt + 24, 0x0000_0001_4000_0000);
    put_u32(&mut img, opt + 32, 0x1000);
    put_u32(&mut img, opt + 36, 0x200);
    put_u32(&mut img, opt + 56, size_of_image);
    put_u32(&mut img, opt + 60, 0x400);
    put_u16(&mut img, opt + 68, 3);
    put_u32(&mut img, opt + 108, 16);

    let dd_off = opt + PE64_OPTIONAL_HEADER_MIN_SIZE + data_dir_idx * 8;
    put_u32(&mut img, dd_off, dir_rva);
    put_u32(&mut img, dd_off + 4, dir_size);

    let sec = opt + 240;
    let n = sec_name.len().min(8);
    img[sec..sec + n].copy_from_slice(&sec_name[..n]);
    put_u32(&mut img, sec + 8, sec_data.len() as u32);
    put_u32(&mut img, sec + 12, sec_va);
    put_u32(&mut img, sec + 16, raw_len as u32);
    put_u32(&mut img, sec + 20, raw_off as u32);
    put_u32(&mut img, sec + 36, 0xC000_0040);

    img[raw_off..raw_off + sec_data.len()].copy_from_slice(sec_data);
    img
}

/// Rich synthetic PE64 image with `.text`, `.rdata`, `.idata`, `.didat`, `.pdata`, `.reloc`,
/// `.tls`, `.rsrc`, and a small security certificate blob appended at EOF.
fn build_rich_synthetic_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x2400];
    put_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    put_u32(&mut img, 0x3C, 0x80);
    put_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    put_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    put_u16(&mut img, coff + 2, 6);
    put_u16(&mut img, coff + 16, 240);
    put_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + COFF_HEADER_SIZE;
    put_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    put_u32(&mut img, opt + 16, 0x1000);
    put_u64(&mut img, opt + 24, 0x0000_0001_4000_0000);
    put_u32(&mut img, opt + 32, 0x1000);
    put_u32(&mut img, opt + 36, 0x200);
    put_u32(&mut img, opt + 56, 0x7000);
    put_u32(&mut img, opt + 60, 0x400);
    put_u16(&mut img, opt + 68, 3);
    put_u16(&mut img, opt + 70, 0x0140);
    put_u32(&mut img, opt + 108, 16);

    let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
    let dirs = [
        (IMAGE_DIRECTORY_ENTRY_EXPORT, 0x2100u32, 0x60u32),
        (IMAGE_DIRECTORY_ENTRY_IMPORT, 0x2000, 40),
        (IMAGE_DIRECTORY_ENTRY_RESOURCE, 0x6000, 0x100),
        (IMAGE_DIRECTORY_ENTRY_EXCEPTION, 0x3000, 24),
        (IMAGE_DIRECTORY_ENTRY_SECURITY, 0x2200, 16), // raw file offset
        (IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x4000, 16),
        (IMAGE_DIRECTORY_ENTRY_TLS, 0x2180, 40),
        (IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, 0x2200, 72),
        (IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, 0x5000, 64),
    ];
    for (idx, rva, sz) in dirs {
        put_u32(&mut img, dd + idx * 8, rva);
        put_u32(&mut img, dd + idx * 8 + 4, sz);
    }

    let specs = [
        (
            *b".text\0\0\0",
            0x200u32,
            0x1000u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x400, 0x2000, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 0x200, 0x3000, 0xA00, 0x4000_0040),
        (*b".reloc\0\0", 0x200, 0x4000, 0xC00, 0x4200_0040),
        (*b".didat\0\0", 0x200, 0x5000, 0xE00, 0xC000_0040),
        (*b".rsrc\0\0\0", 0x200, 0x6000, 0x1000, 0x4000_0040),
    ];
    let sec_base = opt + 240;
    for (i, (name, vsize, va, raw, chars)) in specs.iter().enumerate() {
        let s = sec_base + i * SECTION_HEADER_SIZE;
        img[s..s + 8].copy_from_slice(name);
        put_u32(&mut img, s + 8, *vsize);
        put_u32(&mut img, s + 12, *va);
        put_u32(&mut img, s + 16, *vsize);
        put_u32(&mut img, s + 20, *raw);
        put_u32(&mut img, s + 36, *chars);
    }

    // .text (raw 0x400, VA 0x1000): clzero + extrq + monitorx + mwaitx + ret + slack
    img[0x400..0x4C0].fill(0xCC);
    let code = [
        0x0F, 0x01, 0xFC, // clzero
        0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, // extrq xmm0, 8, 4
        0x0F, 0x01, 0xFA, // monitorx
        0x0F, 0x01, 0xFB, // mwaitx
        0xC3, // ret
    ];
    img[0x400..0x400 + code.len()].copy_from_slice(&code);
    put_u64(&mut img, 0x440, 0x0000_0001_4000_2000);
    put_u32(&mut img, 0x450, 0x4000_2010);

    // .rdata (raw 0x600, VA 0x2000)
    // Import dir at 0x2000 (raw 0x600)
    put_u32(&mut img, 0x600, 0x2040);
    put_u32(&mut img, 0x60C, 0x2060);
    put_u32(&mut img, 0x610, 0x2070);
    put_u64(&mut img, 0x640, 0x2080);
    img[0x660..0x66D].copy_from_slice(b"KERNEL32.dll\0");
    put_u16(&mut img, 0x680, 1);
    img[0x682..0x68A].copy_from_slice(b"ExitApp\0");

    // Export dir at 0x2100 (raw 0x700)
    put_u32(&mut img, 0x700 + 12, 0x2130); // dll name
    put_u32(&mut img, 0x700 + 16, 1); // base
    put_u32(&mut img, 0x700 + 20, 1); // funcs
    put_u32(&mut img, 0x700 + 24, 1); // names
    put_u32(&mut img, 0x700 + 28, 0x2140); // EAT
    put_u32(&mut img, 0x700 + 32, 0x2144); // ENPT
    put_u32(&mut img, 0x700 + 36, 0x2148); // EOT
    img[0x730..0x739].copy_from_slice(b"synth.dll");
    put_u32(&mut img, 0x740, 0x1000);
    put_u32(&mut img, 0x744, 0x2150);
    put_u16(&mut img, 0x748, 0);
    img[0x750..0x757].copy_from_slice(b"MainFn\0");

    // TLS dir at 0x2180 (raw 0x780)
    put_u64(&mut img, 0x780, 0x0000_0001_4000_21C0);
    put_u64(&mut img, 0x788, 0x0000_0001_4000_21D0);
    put_u64(&mut img, 0x790, 0x0000_0001_4000_21B0);
    put_u64(&mut img, 0x798, 0x0000_0001_4000_21E0);
    put_u32(&mut img, 0x7A0, 16);
    put_u32(&mut img, 0x7A4, 0x0050_0000);
    put_u64(&mut img, 0x7E0, 0x0000_0001_4000_1000);
    put_u64(&mut img, 0x7E8, 0);

    // LoadConfig64 at 0x2200 (raw 0x800)
    put_u32(&mut img, 0x800, 72);

    // .pdata (raw 0xA00, VA 0x3000)
    put_u32(&mut img, 0xA00, 0x1000);
    put_u32(&mut img, 0xA04, 0x1010);
    put_u32(&mut img, 0xA08, 0x2280);
    // UNWIND_INFO v1 no codes at 0x2280 (raw 0x880)
    img[0x880] = 0x01;

    // .reloc (raw 0xC00, VA 0x4000)
    put_u32(&mut img, 0xC00, 0x1000);
    put_u32(&mut img, 0xC04, 16);
    put_u16(&mut img, 0xC08, (10u16 << 12) | 0x040);
    put_u16(&mut img, 0xC0A, (3u16 << 12) | 0x050);

    // .didat (raw 0xE00, VA 0x5000)
    put_u32(&mut img, 0xE00, 1); // RVA mode
    put_u32(&mut img, 0xE04, 0x5080); // name
    put_u32(&mut img, 0xE08, 0x5050); // hmod
    put_u32(&mut img, 0xE0C, 0x5060); // pIAT
    put_u32(&mut img, 0xE10, 0x5070); // pINT
    put_u64(&mut img, 0xE70, 0x5090);
    img[0xE80..0xE8A].copy_from_slice(b"delay.dll\0");
    put_u16(&mut img, 0xE90, 0);
    img[0xE92..0xE99].copy_from_slice(b"LazyFn\0");

    // .rsrc (raw 0x1000, VA 0x6000): minimal valid 3-level tree with 1 RCDATA entry
    put_u16(&mut img, 0x100E, 1); // root num_id = 1
    put_u32(&mut img, 0x1010, 10); // RT_RCDATA
    put_u32(&mut img, 0x1014, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24);
    put_u16(&mut img, 0x1018 + 14, 1);
    put_u32(&mut img, 0x1018 + 16, 1);
    put_u32(&mut img, 0x1018 + 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 48);
    put_u16(&mut img, 0x1030 + 14, 1);
    put_u32(&mut img, 0x1030 + 16, 0x0409);
    put_u32(&mut img, 0x1030 + 20, 72);
    put_u32(&mut img, 0x1048, 0x6060);
    put_u32(&mut img, 0x104C, 8);

    // WIN_CERTIFICATE at raw file offset 0x2200
    put_u32(&mut img, 0x2200, 16);
    put_u16(&mut img, 0x2204, 0x0200);
    put_u16(&mut img, 0x2206, 0x0002);

    img
}

#[test]
fn hardening_import_symbol_and_name_aliasing_bombs_rejected() {
    // 1. Eager import descriptor aliasing bomb: 12 descriptors each sharing a 25,000-entry ILT
    //    -> 300,000 total symbols > MAX_TOTAL_IMPORT_SYMBOLS (262,144).
    let desc_count = 12usize;
    let thunks_per_ilt = 25_000usize;
    let ilt_off = (desc_count + 1) * 20;
    let name_off = ilt_off + (thunks_per_ilt + 1) * 8;
    let mut idata = vec![0u8; name_off + 16];
    let base_rva = 0x2000u32;
    let ilt_rva = base_rva + ilt_off as u32;
    let name_rva = base_rva + name_off as u32;
    idata[name_off..name_off + 6].copy_from_slice(b"a.dll\0");
    for i in 0..desc_count {
        put_u32(&mut idata, i * 20, ilt_rva);
        put_u32(&mut idata, i * 20 + 12, name_rva);
        put_u32(&mut idata, i * 20 + 16, ilt_rva);
    }
    for i in 0..thunks_per_ilt {
        put_u64(
            &mut idata,
            ilt_off + i * 8,
            IMAGE_ORDINAL_FLAG64 | ((i & 0xFFFF) as u64),
        );
    }
    let pe_bytes = make_single_section_pe64(
        b".idata",
        base_rva,
        &idata,
        IMAGE_DIRECTORY_ENTRY_IMPORT,
        base_rva,
        ((desc_count + 1) * 20) as u32,
    );
    let err = Pe64Image::parse(&pe_bytes).expect_err("aliased eager import bomb must fail");
    assert!(
        err.to_string().contains("262144"),
        "unexpected error: {err}"
    );

    // 2. Delay-load import aliasing bomb (both `delay_import` and strict `delay_imports`).
    let d_count = 12usize;
    let d_dir_size = (d_count + 1) * 32;
    let d_ilt_off = d_dir_size;
    let d_name_off = d_ilt_off + (thunks_per_ilt + 1) * 8;
    let mut didat = vec![0u8; d_name_off + 16];
    let d_ilt_rva = base_rva + d_ilt_off as u32;
    let d_name_rva = base_rva + d_name_off as u32;
    didat[d_name_off..d_name_off + 6].copy_from_slice(b"d.dll\0");
    for i in 0..d_count {
        let o = i * 32;
        put_u32(&mut didat, o, 1); // RVA mode
        put_u32(&mut didat, o + 4, d_name_rva);
        put_u32(&mut didat, o + 12, d_ilt_rva);
        put_u32(&mut didat, o + 16, d_ilt_rva);
    }
    for i in 0..thunks_per_ilt {
        put_u64(
            &mut didat,
            d_ilt_off + i * 8,
            IMAGE_ORDINAL_FLAG64 | ((i & 0xFFFF) as u64),
        );
    }
    let delay_bytes = make_single_section_pe64(
        b".didat",
        base_rva,
        &didat,
        IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
        base_rva,
        d_dir_size as u32,
    );
    let err2 = Pe64Image::parse(&delay_bytes).expect_err("aliased delay-import bomb must fail");
    assert!(
        err2.to_string().contains("262144"),
        "unexpected error: {err2}"
    );

    // Build an empty-delay-dir Pe64Image metadata wrapper pointing at the malicious `.didat`
    // so we can exercise `delay_imports::parse_delay_imports` directly.
    let mut pe_stub =
        Pe64Image::parse(&make_single_section_pe64(b".didat", base_rva, &[], 0, 0, 0)).unwrap();
    pe_stub.sections[0].virtual_size = didat.len() as u32;
    pe_stub.sections[0].size_of_raw_data = didat.len().div_ceil(0x200) as u32 * 0x200;
    pe_stub.optional.data_directories[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT] =
        al_loader::DataDirectory {
            virtual_address: base_rva,
            size: d_dir_size as u32,
        };
    let mut raw_delay_sec = didat.clone();
    raw_delay_sec.resize(pe_stub.sections[0].size_of_raw_data as usize, 0);
    let mut full_raw = vec![0u8; 0x400];
    full_raw.extend_from_slice(&raw_delay_sec);
    let err3 = delay_imports::parse_delay_imports(&pe_stub, &full_raw)
        .expect_err("strict delay_imports aliasing bomb must fail");
    assert!(
        err3.to_string().contains("262144"),
        "unexpected error: {err3}"
    );

    // 3. Eager Hint/Name string aliasing bomb: 5,000 entries sharing one 4,000-byte name (> 16 MiB).
    let alias_count = 5_000usize;
    let s_ilt_off = 40usize;
    let s_hn_off = s_ilt_off + (alias_count + 1) * 8;
    let mut s_idata = vec![0u8; s_hn_off + 2 + 4001 + 16];
    let s_dll_off = s_hn_off + 2 + 4001;
    s_idata[s_dll_off..s_dll_off + 6].copy_from_slice(b"s.dll\0");
    put_u16(&mut s_idata, s_hn_off, 0);
    s_idata[s_hn_off + 2..s_hn_off + 2 + 4000].fill(b'A');
    s_idata[s_hn_off + 2 + 4000] = 0;
    put_u32(&mut s_idata, 0, base_rva + s_ilt_off as u32);
    put_u32(&mut s_idata, 12, base_rva + s_dll_off as u32);
    put_u32(&mut s_idata, 16, base_rva + s_ilt_off as u32);
    let hn_rva = (base_rva + s_hn_off as u32) as u64;
    for i in 0..alias_count {
        put_u64(&mut s_idata, s_ilt_off + i * 8, hn_rva);
    }
    let s_bytes = make_single_section_pe64(
        b".idata",
        base_rva,
        &s_idata,
        IMAGE_DIRECTORY_ENTRY_IMPORT,
        base_rva,
        40,
    );
    let err4 = Pe64Image::parse(&s_bytes).expect_err("aliased Hint/Name string bomb must fail");
    assert!(
        err4.to_string().contains("16777216"),
        "unexpected error: {err4}"
    );
}

#[test]
fn hardening_export_name_and_forwarder_aliasing_bombs_rejected() {
    let base_rva = 0x2000u32;
    let count = 5_000usize;
    let eat_off = 40usize;
    let enpt_off = eat_off + 4;
    let eot_off = enpt_off + count * 4;
    let str_off = eot_off + count * 2;
    let name_len = 4_000usize;
    let mut edata = vec![0u8; str_off + name_len + 16];
    let str_rva = base_rva + str_off as u32;
    edata[str_off..str_off + name_len].fill(b'E');
    edata[str_off + name_len] = 0;

    put_u32(&mut edata, 12, str_rva);
    put_u32(&mut edata, 16, 1);
    put_u32(&mut edata, 20, 1);
    put_u32(&mut edata, 24, count as u32);
    put_u32(&mut edata, 28, base_rva + eat_off as u32);
    put_u32(&mut edata, 32, base_rva + enpt_off as u32);
    put_u32(&mut edata, 36, base_rva + eot_off as u32);
    put_u32(&mut edata, eat_off, 0x1000);
    for i in 0..count {
        put_u32(&mut edata, enpt_off + i * 4, str_rva);
        put_u16(&mut edata, eot_off + i * 2, 0);
    }

    let pe_bytes = make_single_section_pe64(
        b".edata",
        base_rva,
        &edata,
        IMAGE_DIRECTORY_ENTRY_EXPORT,
        base_rva,
        edata.len() as u32,
    );
    let pe = Pe64Image::parse(&pe_bytes).expect("PE parses cleanly");
    let err = parse_export_directory(&pe_bytes, &pe).expect_err("export name bomb must fail");
    assert!(
        err.to_string().contains("16777216"),
        "unexpected error: {err}"
    );
}

#[test]
fn hardening_resource_string_aliasing_and_unmatched_manifest_close_rejected() {
    // 1. Unmatched closing XML tag at depth 0 rejected by `parse_manifest_info`.
    assert!(parse_manifest_info("</assembly>").is_err());

    // 2. 100 distinct type directories each containing 1 named entry pointing to the SAME
    //    3,000-unit UTF-16 string -> 300,000 cumulative UTF-16 units > 262,144 cap.
    let base_rva = 0x2000u32;
    let type_count = 100usize;
    let child_dirs_off = 16 + type_count * 8;
    let child_dir_stride = 16 + 8; // 1 entry per child directory
    let empty_lang_off = child_dirs_off + type_count * child_dir_stride;
    let str_off = empty_lang_off + 16;
    let str_units = 3_000usize;
    let mut rsrc = vec![0u8; str_off + 2 + str_units * 2];
    put_u16(&mut rsrc, 14, type_count as u16); // root num_id
    put_u16(&mut rsrc, str_off, str_units as u16);
    for i in 0..str_units {
        put_u16(&mut rsrc, str_off + 2 + i * 2, u16::from(b'X'));
    }
    for i in 0..type_count {
        let child_off = child_dirs_off + i * child_dir_stride;
        let e = 16 + i * 8;
        put_u32(&mut rsrc, e, (i as u32) + 1);
        put_u32(
            &mut rsrc,
            e + 4,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | child_off as u32,
        );
        put_u16(&mut rsrc, child_off + 12, 1); // child num_named = 1
        put_u32(
            &mut rsrc,
            child_off + 16,
            IMAGE_RESOURCE_NAME_IS_STRING | str_off as u32,
        );
        put_u32(
            &mut rsrc,
            child_off + 20,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | empty_lang_off as u32,
        );
    }
    let pe_bytes = make_single_section_pe64(
        b".rsrc",
        base_rva,
        &rsrc,
        IMAGE_DIRECTORY_ENTRY_RESOURCE,
        base_rva,
        rsrc.len() as u32,
    );
    let pe = Pe64Image::parse(&pe_bytes).expect("PE parses");
    let err = list_resources_in_pe(&pe_bytes, &pe).expect_err("resource string bomb must fail");
    assert!(
        err.to_string().contains("262144"),
        "unexpected error: {err}"
    );
}

#[test]
fn hardening_icon_i32_min_height_and_trampoline_overlap_and_illegal_vex_prefix() {
    // 1. DIB RT_ICON with biHeight == i32::MIN computes unsigned_abs() safely without overflow.
    let mut dib = vec![0u8; BITMAPINFOHEADER_SIZE];
    put_u32(&mut dib, 0, BITMAPINFOHEADER_SIZE as u32);
    put_u32(&mut dib, 4, 16);
    put_u32(&mut dib, 8, i32::MIN as u32);
    put_u16(&mut dib, 12, 1);
    put_u16(&mut dib, 14, 32);
    let parsed_dib = parse_icon_image_info(&dib).expect("i32::MIN biHeight must not panic");
    assert_eq!(parsed_dib.height, i32::MIN.unsigned_abs() / 2);

    // 2. Illegal mandatory prefix (66/F2/F3/F0) before VEX/EVEX triggers fallback_1 safely.
    for prefix in [0x66u8, 0xF2, 0xF3, 0xF0] {
        for vex in [0xC5u8, 0xC4, 0x62] {
            let mut code = vec![prefix, vex, 0xF8, 0x77, 0x0F, 0x01, 0xFC, 0xC3];
            let report = scan_code_buffer_amd_isa(&code, 0x1000);
            assert!(report.decode_fallback_bytes >= 1);
            // Make sure full stream terminates cleanly with no panic.
            code.push(0x90);
            let _ = scan_code_buffer_amd_isa(&code, 0x1000);
        }
    }

    // 3. Overlapping `trampoline_cursor_rva` pointing directly at a CLZERO site must NOT
    //    clobber the site (falls back cleanly to `TrampolineDescriptorOnly`).
    let mut mapped = vec![0xCCu8; 0x80];
    mapped[0x20..0x29].copy_from_slice(&[0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, 0xC3, 0x90, 0x90]);
    let scan = scan_code_buffer_amd_isa(&mapped[0x20..0x27], 0x20);
    assert_eq!(scan.detected_sites.len(), 1);
    let plan = rewrite_amd_isa_in_mapped_image(&mut mapped, &scan, Some(0x20), None)
        .expect("overlap must not error or panic");
    assert_eq!(
        plan.sites[0].strategy,
        RewriteStrategy::TrampolineDescriptorOnly
    );
    assert!(!plan.sites[0].applied);
}

#[test]
fn fuzz_1000_pe64_loader_and_tables() {
    let base = build_rich_synthetic_pe64();
    let mut rng = SplitMix64::new(0x0725_F022_C0DE_5EED);
    const MAX_FUZZ_MAP_BYTES: u32 = 2 * 1024 * 1024;

    for case_idx in 0..1000usize {
        let buf = match case_idx % 5 {
            0..=2 => {
                // Mutate valid rich synthetic PE64 image.
                let mut mutated = base.clone();
                let flips = 1 + rng.next_usize(12);
                for _ in 0..flips {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] = match rng.next_usize(6) {
                        0 => 0x00,
                        1 => 0xFF,
                        2 => mutated[pos] ^ (1 << rng.next_usize(8)),
                        3 => 0x7F,
                        4 => 0x80,
                        _ => rng.next_u8(),
                    };
                }
                if case_idx % 10 == 0 {
                    // Exercise truncated tails.
                    let new_len = rng.next_usize(mutated.len().max(1));
                    mutated.truncate(new_len);
                }
                mutated
            }
            3 => {
                // Adversarial header boundaries (extreme sizes / RVAs).
                let mut adv = base.clone();
                let opt = 0x84 + COFF_HEADER_SIZE;
                match rng.next_usize(6) {
                    0 => put_u32(&mut adv, 0x3C, u32::MAX),
                    1 => put_u32(&mut adv, opt + 56, u32::MAX), // size_of_image
                    2 => put_u32(&mut adv, opt + 56, 0),
                    3 => put_u32(&mut adv, opt + 108, u32::MAX), // NumberOfRvaAndSizes
                    4 => put_u16(&mut adv, 0x86, u16::MAX),      // NumberOfSections
                    _ => put_u32(&mut adv, opt + 60, u32::MAX),  // size_of_headers
                }
                adv
            }
            _ => {
                // Pure random bytes of varied lengths.
                let len = rng.next_usize(512);
                let mut rand_buf = vec![0u8; len];
                rng.fill_bytes(&mut rand_buf);
                if len >= 2 && case_idx % 2 == 0 {
                    rand_buf[0] = b'M';
                    rand_buf[1] = b'Z';
                }
                rand_buf
            }
        };

        // Always exercise standalone resource payload decoders on raw bytes.
        let _ = parse_dialog_template(&buf);
        let _ = parse_menu_template(&buf);
        let _ = parse_group_icon(&buf);
        let _ = parse_icon_image_info(&buf);
        let _ = decode_bitmap(&buf);
        let _ = decode_accelerator_table(&buf);
        let _ = parse_string_table_block(1, &buf);

        if let Ok(pe) = Pe64Image::parse(&buf) {
            let _ = parse_base_relocations(&buf, &pe);
            let _ = parse_tls_directory(&buf, &pe);
            let _ = parse_static_tls(&buf, &pe, None);
            let _ = parse_runtime_functions(&buf, &pe);
            let _ = scan_pdata_amd_isa(&buf, &pe, None);
            let _ = parse_export_directory(&buf, &pe);
            let _ = delay_imports::parse_delay_imports(&pe, &buf);
            let _ = parse_load_config(&pe, &buf);
            let _ = parse_security_directory(&buf, &pe);
            let _ = list_resources_in_pe(&buf, &pe);
            let _ = extract_manifest_info_in_pe(&buf, &pe);
            let _ = extract_version_info_in_pe(&buf, &pe);

            if pe.optional.size_of_image <= MAX_FUZZ_MAP_BYTES {
                if let Ok(mut mapped) = pe.map_image_buffer(&buf, None) {
                    assert_eq!(mapped.len(), pe.optional.size_of_image as usize);
                    if let Ok(relocs) = parse_base_relocations(&buf, &pe) {
                        let new_base = pe.optional.image_base.wrapping_add(0x1_0000);
                        let _ = apply_base_relocations(
                            &mut mapped,
                            &relocs,
                            pe.optional.image_base,
                            new_base,
                            None,
                        );
                    }
                    let _ =
                        parse_static_tls_from_mapped(&mapped, &pe, pe.optional.image_base, None);
                    let _ = parse_tls_directory_from_mapped(&mapped, &pe, pe.optional.image_base);
                    if let Ok(rfs) = parse_runtime_functions(&buf, &pe) {
                        for rf in rfs.iter().take(4) {
                            let _ = resolve_unwind_chain(&mapped, *rf);
                        }
                    }
                }
                let _ = run_m1_loader_pipeline(&buf, None, None, None);
            }
        }
    }
}

#[test]
fn fuzz_1000_x64_decoder_and_amd_isa_rewriter() {
    let mut rng = SplitMix64::new(0x0725_D3C0_DE86_64AA);
    let legacy_prefixes = [
        0x66u8, 0x67, 0xF0, 0xF2, 0xF3, 0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65,
    ];
    let amd_snippets: &[&[u8]] = &[
        &[0x0F, 0x01, 0xFC],
        &[0x0F, 0x01, 0xFA],
        &[0x0F, 0x01, 0xFB],
        &[0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04],
        &[0x66, 0x0F, 0x79, 0xC1],
        &[0xF2, 0x0F, 0x78, 0xD3, 0x0C, 0x10],
        &[0xF2, 0x0F, 0x79, 0xD4],
        &[0xC5, 0xF8, 0x77],
        &[0xC4, 0xE3, 0x7D, 0x00, 0xC0, 0x01],
        &[0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC1],
    ];

    for case_idx in 0..1000usize {
        let mut code = Vec::with_capacity(64);
        match case_idx % 5 {
            0 => {
                // Prefix flood + optional REX + VEX/EVEX or AMD opcode + random tail.
                let prefix_count = 1 + rng.next_usize(18);
                for _ in 0..prefix_count {
                    code.push(legacy_prefixes[rng.next_usize(legacy_prefixes.len())]);
                }
                if rng.next_usize(2) == 0 {
                    code.push(0x40 + rng.next_usize(16) as u8);
                }
                let snip = amd_snippets[rng.next_usize(amd_snippets.len())];
                code.extend_from_slice(snip);
                let tail_len = rng.next_usize(16);
                let start = code.len();
                code.resize(start + tail_len, 0);
                rng.fill_bytes(&mut code[start..]);
            }
            1 => {
                // Truncated VEX/EVEX/REX/0F instruction tails.
                let snip = amd_snippets[rng.next_usize(amd_snippets.len())];
                let take = rng.next_usize(snip.len() + 1);
                code.extend_from_slice(&snip[..take]);
            }
            2 => {
                // ModR/M + SIB + disp8/disp32/RIP-rel sweep with Group 3 F6/F7.
                let ops = [0x01u8, 0x8B, 0x8D, 0xF6, 0xF7, 0xC7, 0x81, 0xFF];
                for _ in 0..8 {
                    code.push(ops[rng.next_usize(ops.len())]);
                    code.push(rng.next_u8());
                    if rng.next_usize(2) == 0 {
                        code.push(rng.next_u8());
                    }
                    let extra = rng.next_usize(5);
                    for _ in 0..extra {
                        code.push(rng.next_u8());
                    }
                }
            }
            3 => {
                // Mix of valid AMD-ISA encodings with random INT3/NOP slack.
                let total = 16 + rng.next_usize(48);
                code.resize(total, 0xCC);
                let mut off = 0usize;
                while off + 8 < total {
                    let snip = amd_snippets[rng.next_usize(amd_snippets.len())];
                    if off + snip.len() <= total {
                        code[off..off + snip.len()].copy_from_slice(snip);
                        off += snip.len() + rng.next_usize(4);
                    } else {
                        break;
                    }
                }
            }
            _ => {
                // Pure random bytes (0..=48).
                let len = rng.next_usize(49);
                code.resize(len, 0);
                rng.fill_bytes(&mut code);
            }
        }

        let base_rva = if case_idx % 20 == 0 {
            u32::MAX - (code.len() as u32).min(16)
        } else {
            0x1000
        };
        let scan = scan_code_buffer_amd_isa(&code, base_rva);
        assert!(scan.decode_fallback_bytes <= code.len() as u64);
        for site in &scan.detected_sites {
            assert!((1..=15).contains(&site.len));
            assert_eq!(site.raw_bytes.len(), usize::from(site.len));
        }

        // Exercise rewriter with valid, missing, out-of-bounds, and overlapping trampoline cursors.
        if base_rva == 0x1000 && !code.is_empty() {
            let mut mapped = vec![0xCCu8; code.len() + 0x100];
            mapped[..code.len()].copy_from_slice(&code);
            let shifted = scan_code_buffer_amd_isa(&code, 0);
            let cursor = match case_idx % 4 {
                0 => Some(code.len() as u32),
                1 => Some(0), // intentionally overlaps site
                2 => Some(u32::MAX - 4),
                _ => None,
            };
            let _ = rewrite_amd_isa_in_mapped_image(&mut mapped, &shifted, cursor, None);
        }

        // Exercise pure-Rust software reference emulators with randomized inputs.
        let x1 = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
        let x2 = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
        let _ = emulate_extrq_imm(x1, rng.next_u8(), rng.next_u8());
        let _ = emulate_extrq_reg(x1, x2);
        let _ = emulate_insertq_imm(x1, x2, rng.next_u8(), rng.next_u8());
        let _ = emulate_insertq_reg(x1, x2);
        let mut line = [0x5Au8; 128];
        let _ = emulate_clzero(&mut line, rng.next_usize(192));
    }
}
