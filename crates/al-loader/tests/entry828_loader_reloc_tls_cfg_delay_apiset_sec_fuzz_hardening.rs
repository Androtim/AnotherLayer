//! Entry #828: M13 deep security/stability hardening regression tests and 4x 1,000-case
//! deterministic fuzz harnesses completing 100% of `al-loader`:
//! - `reloc.rs` (base relocation block parsing, atomic apply, ASLR base selection)
//! - `tls.rs` (static TLS directory, raw template bounds, callback chains, slot manager)
//! - `load_config.rs` (`IMAGE_LOAD_CONFIG_DIRECTORY64`, GuardCF/SafeSEH/EH tables, RVA helpers)
//! - `delay_imports.rs` & `delay_import.rs` (RVA and legacy VA delay-load imports, lazy patching)
//! - `apiset.rs` (API-Set v6 binary schema, UTF-16LE NUL/length guards, override cycle guard)
//! - `security.rs` (`WIN_CERTIFICATE` bounds, section overlap guard, ASN.1/PKCS#7 DER envelope)

use al_loader::apiset::{
    API_SET_V6_ENTRY_SIZE, API_SET_V6_HEADER_SIZE, API_SET_V6_VALUE_SIZE, MAX_APISET_V6_ENTRIES,
};
use al_loader::delay_imports::{self, DELAY_IMPORT_DESCRIPTOR_SIZE, DLATTR_RVA};
use al_loader::load_config::{
    MAX_LOAD_CONFIG64_SIZE, MAX_LOAD_CONFIG_TABLE_ENTRIES, MIN_LOAD_CONFIG64_SIZE,
};
use al_loader::reloc::{
    IMAGE_REL_BASED_ABSOLUTE, IMAGE_REL_BASED_DIR64, IMAGE_REL_BASED_HIGHADJ,
    IMAGE_REL_BASED_HIGHLOW,
};
use al_loader::security::{validate_pkcs7_der_envelope, WIN_CERTIFICATE_ALIGNMENT};
use al_loader::{
    apply_base_relocations, canonical_module_name, choose_aslr_base, find_delay_import_slot,
    is_api_set_name, normalize_dll_name, parse_apiset_v6_schema, parse_base_relocations,
    parse_delay_imports, parse_load_config, parse_load_config_from_mapped,
    parse_security_directory, parse_static_tls, parse_static_tls_from_mapped, parse_tls_directory,
    parse_tls_directory_from_mapped, patch_delay_slot_in_image, resolve_api_set,
    resolve_delay_import, validate_security_directory_bounds, ApiSetResolver, BaseRelocationBlock,
    BaseRelocationEntry, BaseRelocationTable, DataDirectory, DelayImportDescriptor, GuardFlags,
    ImageTlsDirectory64, ImportSymbol, LoadConfig64, Pe64Image, RelocationType, TlsSlotManager,
    API_SET_SCHEMA_VERSION_V6, COFF_HEADER_SIZE, IMAGE_DIRECTORY_ENTRY_BASERELOC,
    IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG,
    IMAGE_DIRECTORY_ENTRY_SECURITY, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    IMAGE_ORDINAL_FLAG64, PE64_OPTIONAL_HEADER_MIN_SIZE, SECTION_HEADER_SIZE,
    WIN_CERTIFICATE_HEADER_SIZE, WIN_CERT_REVISION_2_0, WIN_CERT_TYPE_PKCS_SIGNED_DATA,
    WIN_CERT_TYPE_X509,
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

const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const TEXT_VA: u32 = 0x1000;
const TEXT_RAW: usize = 0x400;
const RDATA_VA: u32 = 0x2000;
const RDATA_RAW: usize = 0x600;
const DIDAT_VA: u32 = 0x3000;
const DIDAT_RAW: usize = 0xA00;
const RELOC_VA: u32 = 0x4000;
const RELOC_RAW: usize = 0xE00;
const SEC_RAW: usize = 0x1000;

/// Builds a compact valid PE64 image with `.text`, `.rdata` (TLS + LoadConfig),
/// `.didat` (delay imports), `.reloc`, and an appended Authenticode security blob.
fn build_full_synthetic_pe64(image_base: u64) -> Vec<u8> {
    let mut img = vec![0u8; 0x1200];

    // DOS + NT + COFF
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    write_u32(&mut img, 0x3C, e_lfanew as u32);
    write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 4); // .text, .rdata, .didat, .reloc
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + COFF_HEADER_SIZE;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, TEXT_VA);
    write_u64(&mut img, opt + 24, image_base);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x5000); // SizeOfImage
    write_u32(&mut img, opt + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
    // DataDirectory[4]: Security (file offset 0x1000, size 24)
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_SECURITY * 8,
        SEC_RAW as u32,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_SECURITY * 8 + 4, 24);
    // DataDirectory[5]: BaseReloc (RVA 0x4000, size 16)
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, RELOC_VA);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    // DataDirectory[9]: TLS (RVA 0x2000, size 40)
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, RDATA_VA);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    // DataDirectory[10]: LoadConfig (RVA 0x2100, size 328)
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8,
        RDATA_VA + 0x100,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8 + 4,
        328,
    );
    // DataDirectory[13]: DelayImport (RVA 0x3000, size 64)
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        DIDAT_VA,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec_base = opt + 240;
    let specs = [
        (
            *b".text\0\0\0",
            0x200u32,
            TEXT_VA,
            0x200u32,
            TEXT_RAW as u32,
            0x6000_0020u32,
        ),
        (
            *b".rdata\0\0",
            0x400,
            RDATA_VA,
            0x400,
            RDATA_RAW as u32,
            0x4000_0040,
        ),
        (
            *b".didat\0\0",
            0x400,
            DIDAT_VA,
            0x400,
            DIDAT_RAW as u32,
            0xC000_0040,
        ),
        (
            *b".reloc\0\0",
            0x200,
            RELOC_VA,
            0x200,
            RELOC_RAW as u32,
            0x4200_0040,
        ),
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

    // .text: ret + DIR64 target @ 0x1040 + HIGHLOW target @ 0x1050
    img[TEXT_RAW] = 0xC3;
    write_u64(&mut img, TEXT_RAW + 0x40, image_base + 0x2000);
    write_u32(&mut img, TEXT_RAW + 0x50, 0x4000_2010);

    // .rdata + 0x000: IMAGE_TLS_DIRECTORY64 (40 bytes)
    // template @ RVA 0x2060..0x2070, index @ RVA 0x2070, callbacks @ RVA 0x2080
    write_u64(&mut img, RDATA_RAW, image_base + u64::from(RDATA_VA + 0x60));
    write_u64(
        &mut img,
        RDATA_RAW + 8,
        image_base + u64::from(RDATA_VA + 0x70),
    );
    write_u64(
        &mut img,
        RDATA_RAW + 16,
        image_base + u64::from(RDATA_VA + 0x70),
    );
    write_u64(
        &mut img,
        RDATA_RAW + 24,
        image_base + u64::from(RDATA_VA + 0x80),
    );
    write_u32(&mut img, RDATA_RAW + 32, 16); // size_of_zero_fill
    write_u32(&mut img, RDATA_RAW + 36, 0x0050_0000); // 16-byte alignment
    img[RDATA_RAW + 0x60..RDATA_RAW + 0x70].copy_from_slice(b"TLS_TEMPLATE_828");
    write_u64(&mut img, RDATA_RAW + 0x80, image_base + u64::from(TEXT_VA));
    write_u64(&mut img, RDATA_RAW + 0x88, 0);

    // .rdata + 0x100: IMAGE_LOAD_CONFIG_DIRECTORY64 (328 bytes)
    let lc = RDATA_RAW + 0x100;
    write_u32(&mut img, lc, 328);
    write_u64(&mut img, lc + 88, image_base + u64::from(RDATA_VA + 0x280)); // security_cookie
    write_u64(&mut img, lc + 128, image_base + u64::from(RDATA_VA + 0x290)); // guard_cf_function_table
    write_u64(&mut img, lc + 136, 2); // guard_cf_function_count
    write_u32(&mut img, lc + 144, GuardFlags::CF_INSTRUMENTED);

    // .didat + 0x000: 1 RVA ImgDelayDescr + 1 zero terminator
    write_u32(&mut img, DIDAT_RAW, DLATTR_RVA);
    write_u32(&mut img, DIDAT_RAW + 4, DIDAT_VA + 0x080); // szName
    write_u32(&mut img, DIDAT_RAW + 8, DIDAT_VA + 0x060); // phmod
    write_u32(&mut img, DIDAT_RAW + 12, DIDAT_VA + 0x0A0); // pIAT
    write_u32(&mut img, DIDAT_RAW + 16, DIDAT_VA + 0x0C0); // pINT
    img[DIDAT_RAW + 0x080..DIDAT_RAW + 0x08B].copy_from_slice(b"user32.dll\0");
    write_u64(&mut img, DIDAT_RAW + 0x0C0, u64::from(DIDAT_VA + 0x100));
    write_u64(&mut img, DIDAT_RAW + 0x0C8, IMAGE_ORDINAL_FLAG64 | 11);
    write_u64(&mut img, DIDAT_RAW + 0x0D0, 0);
    write_u16(&mut img, DIDAT_RAW + 0x100, 3);
    img[DIDAT_RAW + 0x102..DIDAT_RAW + 0x10E].copy_from_slice(b"MessageBoxW\0");

    // .reloc + 0x000: 1 block (page 0x1000, size 16, DIR64 @ 0x40, HIGHLOW @ 0x50, 2x ABSOLUTE)
    write_u32(&mut img, RELOC_RAW, TEXT_VA);
    write_u32(&mut img, RELOC_RAW + 4, 16);
    write_u16(
        &mut img,
        RELOC_RAW + 8,
        (IMAGE_REL_BASED_DIR64 << 12) | 0x040,
    );
    write_u16(
        &mut img,
        RELOC_RAW + 10,
        (IMAGE_REL_BASED_HIGHLOW << 12) | 0x050,
    );
    write_u16(&mut img, RELOC_RAW + 12, IMAGE_REL_BASED_ABSOLUTE << 12);
    write_u16(&mut img, RELOC_RAW + 14, IMAGE_REL_BASED_ABSOLUTE << 12);

    // Security directory at file offset 0x1000 (24 bytes): valid PKCS#7 DER SEQUENCE header
    write_u32(&mut img, SEC_RAW, 18); // dwLength = 8 + 10
    write_u16(&mut img, SEC_RAW + 4, WIN_CERT_REVISION_2_0);
    write_u16(&mut img, SEC_RAW + 6, WIN_CERT_TYPE_PKCS_SIGNED_DATA);
    // 10-byte DER SEQUENCE: tag 0x30, len 0x08, 8 payload bytes
    img[SEC_RAW + 8] = 0x30;
    img[SEC_RAW + 9] = 0x08;
    img[SEC_RAW + 10..SEC_RAW + 18].copy_from_slice(b"DER_SIGN");

    img
}

fn encode_utf16le(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 2);
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn build_valid_apiset_v6_schema(contract: &str, alias: &str, host: &str) -> Vec<u8> {
    let name_bytes = encode_utf16le(contract);
    let alias_bytes = encode_utf16le(alias);
    let host_bytes = encode_utf16le(host);

    let entry_off = API_SET_V6_HEADER_SIZE;
    let val_off = entry_off + API_SET_V6_ENTRY_SIZE;
    let name_off = val_off + API_SET_V6_VALUE_SIZE;
    let alias_off = name_off + name_bytes.len();
    let host_off = alias_off + alias_bytes.len();
    let total_size = host_off + host_bytes.len();

    let mut buf = vec![0u8; total_size];
    write_u32(&mut buf, 0, API_SET_SCHEMA_VERSION_V6);
    write_u32(&mut buf, 4, total_size as u32);
    write_u32(&mut buf, 8, 0);
    write_u32(&mut buf, 12, 1); // count
    write_u32(&mut buf, 16, entry_off as u32);
    write_u32(&mut buf, 20, 0); // hash_offset
    write_u32(&mut buf, 24, 31); // hash_factor

    // Entry 0
    write_u32(&mut buf, entry_off, 0);
    write_u32(&mut buf, entry_off + 4, name_off as u32);
    write_u32(&mut buf, entry_off + 8, name_bytes.len() as u32);
    write_u32(&mut buf, entry_off + 12, name_bytes.len() as u32);
    write_u32(&mut buf, entry_off + 16, val_off as u32);
    write_u32(&mut buf, entry_off + 20, 1);

    // Value 0
    write_u32(&mut buf, val_off, 0);
    write_u32(&mut buf, val_off + 4, alias_off as u32);
    write_u32(&mut buf, val_off + 8, alias_bytes.len() as u32);
    write_u32(&mut buf, val_off + 12, host_off as u32);
    write_u32(&mut buf, val_off + 16, host_bytes.len() as u32);

    buf[name_off..name_off + name_bytes.len()].copy_from_slice(&name_bytes);
    buf[alias_off..alias_off + alias_bytes.len()].copy_from_slice(&alias_bytes);
    buf[host_off..host_off + host_bytes.len()].copy_from_slice(&host_bytes);
    buf
}

// ============================================================================
// Targeted Regression Tests (1 per module)
// ============================================================================

#[test]
fn entry828_reloc_atomic_apply_oob_invalid_block_size_highadj_and_aslr() {
    let base = build_full_synthetic_pe64(IMAGE_BASE);
    let pe = Pe64Image::parse(&base).expect("synthetic PE parses");

    // 1. Block size < 8 (0, 2, 4, 7) and odd sizes must be rejected without looping.
    for bad_size in [0u32, 2, 4, 7, 9, 11, u32::MAX] {
        let mut mutated = base.clone();
        write_u32(&mut mutated, RELOC_RAW, TEXT_VA); // non-zero page_rva
        write_u32(&mut mutated, RELOC_RAW + 4, bad_size);
        assert!(
            parse_base_relocations(&mutated, &pe).is_err(),
            "block_size={bad_size} must fail"
        );
    }

    // 2. Truncated HIGHADJ missing trailing 16-bit parameter slot must fail.
    let mut trunc_ha = base.clone();
    write_u32(&mut trunc_ha, RELOC_RAW + 4, 10); // header(8) + 1 u16
    write_u16(
        &mut trunc_ha,
        RELOC_RAW + 8,
        (IMAGE_REL_BASED_HIGHADJ << 12) | 0x10,
    );
    assert!(parse_base_relocations(&trunc_ha, &pe).is_err());

    // 3. Atomic apply_base_relocations: entry 0 valid, entry 1 OOB must leave buffer untouched.
    let mut mapped = pe.map_image_buffer(&base, None).expect("map image");
    let before = mapped.clone();
    let table_oob = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: TEXT_VA,
            block_size: 12,
            entries: vec![
                BaseRelocationEntry {
                    kind: RelocationType::Dir64,
                    offset: 0x040,
                    rva: TEXT_VA + 0x040,
                },
                BaseRelocationEntry {
                    kind: RelocationType::Dir64,
                    offset: 0xFFC,
                    rva: (mapped.len() as u32) - 4, // OOB for 8-byte DIR64
                },
            ],
        }],
        total_entries: 2,
    };
    assert!(apply_base_relocations(
        &mut mapped,
        &table_oob,
        IMAGE_BASE,
        IMAGE_BASE + 0x10_0000,
        None
    )
    .is_err());
    assert_eq!(
        mapped, before,
        "failed apply_base_relocations must not partially mutate mapped_image"
    );

    // 4. Atomic apply_base_relocations on Unknown kind after valid DIR64.
    let table_unknown = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: TEXT_VA,
            block_size: 12,
            entries: vec![
                BaseRelocationEntry {
                    kind: RelocationType::Dir64,
                    offset: 0x040,
                    rva: TEXT_VA + 0x040,
                },
                BaseRelocationEntry {
                    kind: RelocationType::Unknown(15),
                    offset: 0x050,
                    rva: TEXT_VA + 0x050,
                },
            ],
        }],
        total_entries: 2,
    };
    assert!(apply_base_relocations(
        &mut mapped,
        &table_unknown,
        IMAGE_BASE,
        IMAGE_BASE + 0x10_0000,
        None
    )
    .is_err());
    assert_eq!(mapped, before);

    // 5. choose_aslr_base never panics and always differs from preferred_base.
    for &pref in &[0u64, 0x1_0000, IMAGE_BASE, u64::MAX - 0x1000, u64::MAX] {
        for seed in 0..16u64 {
            let chosen = choose_aslr_base(pref, seed);
            assert_ne!(chosen, pref);
        }
    }
}

#[test]
fn entry828_tls_null_start_section_span_overflow_va_underflow_and_callback_wrap() {
    // 1. Null StartAddressOfRawData with non-zero EndAddressOfRawData rejected even at image_base == 0.
    let mut zero_base = build_full_synthetic_pe64(0);
    write_u64(&mut zero_base, RDATA_RAW, 0);
    write_u64(&mut zero_base, RDATA_RAW + 8, 0x100);
    write_u64(&mut zero_base, RDATA_RAW + 16, 0);
    write_u64(&mut zero_base, RDATA_RAW + 24, 0);
    let pe_zero = Pe64Image::parse(&zero_base).expect("PE parses");
    let mapped_zero = pe_zero.map_image_buffer(&zero_base, None).expect("map");
    assert!(parse_tls_directory(&zero_base, &pe_zero).is_err());
    assert!(parse_static_tls(&zero_base, &pe_zero, None).is_err());
    assert!(parse_static_tls_from_mapped(&mapped_zero, &pe_zero, 0, None).is_err());

    // 2. TLS raw template extending past containing section virtual bounds (.rdata span = 0x400) rejected.
    let mut past_sec = build_full_synthetic_pe64(IMAGE_BASE);
    write_u64(
        &mut past_sec,
        RDATA_RAW,
        IMAGE_BASE + u64::from(RDATA_VA + 0x60),
    );
    write_u64(
        &mut past_sec,
        RDATA_RAW + 8,
        IMAGE_BASE + u64::from(RDATA_VA + 0x600),
    );
    let pe_past = Pe64Image::parse(&past_sec).expect("PE parses");
    assert!(parse_tls_directory(&past_sec, &pe_past).is_err());
    assert!(parse_static_tls(&past_sec, &pe_past, None).is_err());

    // 3. Callback VA wraparound when actual_base is near u64::MAX in parse_static_tls_from_mapped.
    let base = build_full_synthetic_pe64(IMAGE_BASE);
    let pe = Pe64Image::parse(&base).expect("PE parses");
    let mapped = pe.map_image_buffer(&base, None).expect("map");
    assert!(parse_static_tls_from_mapped(&mapped, &pe, u64::MAX - 0x100, None).is_err());

    // 4. Alignment code boundary check (0..=15) never shifts out of range.
    for code in 0..=15u32 {
        let dir = ImageTlsDirectory64 {
            start_address_of_raw_data: 0,
            end_address_of_raw_data: 0,
            address_of_index: 0,
            address_of_callbacks: 0,
            size_of_zero_fill: 0,
            characteristics: code << 20,
        };
        let align = dir.alignment_bytes();
        assert!(align.is_power_of_two() && align <= 8192);
    }
}

#[test]
fn entry828_load_config_size_truncation_table_counts_null_va_and_rva_helpers() {
    let base = build_full_synthetic_pe64(IMAGE_BASE);
    let lc = RDATA_RAW + 0x100;

    // 1. Valid baseline parses cleanly.
    let pe = Pe64Image::parse(&base).expect("PE parses");
    let cfg = parse_load_config(&pe, &base)
        .expect("load config parses")
        .expect("present");
    assert_eq!(cfg.guard_cf_function_count, Some(2));

    // 2. Non-zero table count with NULL table VA must be rejected for all 5 tables.
    for (table_off, count_off) in [(96, 104), (128, 136), (160, 168), (176, 184), (264, 272)] {
        let mut null_tbl = base.clone();
        write_u64(&mut null_tbl, lc + table_off, 0);
        write_u64(&mut null_tbl, lc + count_off, 4);
        let pe_n = Pe64Image::parse(&null_tbl).unwrap();
        assert!(
            parse_load_config(&pe_n, &null_tbl).is_err(),
            "null table at offset {table_off} with non-zero count must fail"
        );
    }

    // 3. Huge table counts exceeding MAX_LOAD_CONFIG_TABLE_ENTRIES or overflowing u64 must fail.
    for &bad_count in &[MAX_LOAD_CONFIG_TABLE_ENTRIES + 1, u64::MAX] {
        let mut huge = base.clone();
        write_u64(&mut huge, lc + 128, IMAGE_BASE + 0x2200);
        write_u64(&mut huge, lc + 136, bad_count);
        let pe_h = Pe64Image::parse(&huge).unwrap();
        assert!(parse_load_config(&pe_h, &huge).is_err());
    }

    // 4. Checked VA-to-RVA helper handles 0, underflow, >4 GiB delta, and valid VA.
    assert_eq!(LoadConfig64::va_to_rva(0, IMAGE_BASE), None);
    assert_eq!(LoadConfig64::va_to_rva(IMAGE_BASE - 1, IMAGE_BASE), None);
    assert_eq!(
        LoadConfig64::va_to_rva(IMAGE_BASE + (u64::from(u32::MAX) + 1), IMAGE_BASE),
        None
    );
    assert_eq!(
        LoadConfig64::va_to_rva(IMAGE_BASE + 0x2200, IMAGE_BASE),
        Some(0x2200)
    );
}

#[test]
fn entry828_delay_imports_empty_names_iat_wrap_va_underflow_and_caps() {
    let base = build_full_synthetic_pe64(IMAGE_BASE);

    // 1. Empty delay-import DLL name rejected in both raw and mapped parsers.
    let mut empty_dll = base.clone();
    empty_dll[DIDAT_RAW + 0x080] = 0;
    assert!(Pe64Image::parse(&empty_dll).is_err());
    let pe_base = Pe64Image::parse(&base).unwrap();
    assert!(delay_imports::parse_delay_imports(&pe_base, &empty_dll).is_err());
    let mut mapped_empty = pe_base.map_image_buffer(&base, None).unwrap();
    mapped_empty[(DIDAT_VA as usize) + 0x080] = 0;
    assert!(delay_imports::parse_delay_imports_from_mapped(&mapped_empty, IMAGE_BASE).is_err());

    // 2. Empty Hint/Name symbol name rejected in both parsers.
    let mut empty_sym = base.clone();
    empty_sym[DIDAT_RAW + 0x102] = 0;
    assert!(Pe64Image::parse(&empty_sym).is_err());
    assert!(delay_imports::parse_delay_imports(&pe_base, &empty_sym).is_err());

    // 3. Delay IAT RVA near u32::MAX (8-byte slot wraparound) rejected in delay_imports.
    let mut wrap_iat = base.clone();
    write_u32(&mut wrap_iat, DIDAT_RAW + 12, u32::MAX - 3);
    assert!(delay_imports::parse_delay_imports(&pe_base, &wrap_iat).is_err());
}

#[test]
fn entry828_delay_import_empty_names_null_iat_patch_and_legacy_va() {
    // 1. Legacy VA delay-import with empty symbol name must be rejected.
    let legacy_base = 0x1000_0000u64;
    let mut legacy = build_full_synthetic_pe64(legacy_base);
    // Switch delay descriptor to legacy VA mode (grAttrs = 0).
    write_u32(&mut legacy, DIDAT_RAW, 0);
    write_u32(
        &mut legacy,
        DIDAT_RAW + 4,
        (legacy_base as u32) + DIDAT_VA + 0x080,
    );
    write_u32(
        &mut legacy,
        DIDAT_RAW + 8,
        (legacy_base as u32) + DIDAT_VA + 0x060,
    );
    write_u32(
        &mut legacy,
        DIDAT_RAW + 12,
        (legacy_base as u32) + DIDAT_VA + 0x0A0,
    );
    write_u32(
        &mut legacy,
        DIDAT_RAW + 16,
        (legacy_base as u32) + DIDAT_VA + 0x0C0,
    );
    write_u64(
        &mut legacy,
        DIDAT_RAW + 0x0C0,
        legacy_base + u64::from(DIDAT_VA + 0x100),
    );
    // Valid legacy VA parses cleanly first.
    let pe_ok = Pe64Image::parse(&legacy).expect("valid legacy VA PE parses");
    assert_eq!(pe_ok.delay_imports.len(), 1);
    // Corrupt symbol name to empty string -> must fail.
    legacy[DIDAT_RAW + 0x102] = 0;
    assert!(Pe64Image::parse(&legacy).is_err());

    // 2. patch_delay_slot_in_image must reject null iat_rva without corrupting offset 0 ("MZ").
    let mut mapped = vec![0xAAu8; 0x200];
    mapped[0..2].copy_from_slice(b"MZ");
    let desc = DelayImportDescriptor {
        attributes: DLATTR_RVA,
        uses_rva: true,
        dll_name: "user32.dll".to_owned(),
        canonical_dll_name: "user32.dll".to_owned(),
        module_handle_rva: 0,
        iat_rva: 0,
        int_rva: 0x100,
        bound_iat_rva: 0,
        unload_iat_rva: 0,
        timestamp: 0,
        symbols: vec![ImportSymbol::ByOrdinal(1)],
    };
    assert!(patch_delay_slot_in_image(
        &mut mapped,
        &desc,
        0,
        &ImportSymbol::ByOrdinal(1),
        0x1000,
        0x2000
    )
    .is_err());
    assert_eq!(&mapped[0..2], b"MZ");
}

#[test]
fn entry828_apiset_v6_header_overlap_interior_nul_odd_utf16_and_cycles() {
    let valid = build_valid_apiset_v6_schema("api-ms-win-core-synch-l1-2-0", "", "kernelbase.dll");
    let parsed = parse_apiset_v6_schema(&valid).expect("valid v6 schema parses");
    assert_eq!(
        parsed
            .resolve("api-ms-win-core-synch-l1-2-0.dll", None)
            .as_deref(),
        Some("kernelbase.dll")
    );

    // 1. Entry table overlapping 28-byte header must fail.
    let mut overlap_entry = valid.clone();
    write_u32(&mut overlap_entry, 16, 12);
    assert!(parse_apiset_v6_schema(&overlap_entry).is_err());

    // 2. Hash table overlapping 28-byte header must fail.
    let mut overlap_hash = valid.clone();
    write_u32(&mut overlap_hash, 20, 8);
    assert!(parse_apiset_v6_schema(&overlap_hash).is_err());

    // 3. Value table overlapping 28-byte header must fail.
    let mut overlap_val = valid.clone();
    write_u32(&mut overlap_val, API_SET_V6_HEADER_SIZE + 16, 4);
    assert!(parse_apiset_v6_schema(&overlap_val).is_err());

    // 4. Interior NUL in contract name or host DLL must fail.
    let nul_contract =
        build_valid_apiset_v6_schema("api-ms-win-core\0synch-l1-2-0", "", "kernelbase.dll");
    assert!(parse_apiset_v6_schema(&nul_contract).is_err());
    let nul_host =
        build_valid_apiset_v6_schema("api-ms-win-core-synch-l1-2-0", "", "kernel\0base.dll");
    assert!(parse_apiset_v6_schema(&nul_host).is_err());

    // 5. Odd UTF-16LE byte length and excessive entry count must fail.
    let mut odd_len = valid.clone();
    write_u32(&mut odd_len, API_SET_V6_HEADER_SIZE + 8, 11);
    write_u32(&mut odd_len, API_SET_V6_HEADER_SIZE + 12, 10);
    assert!(parse_apiset_v6_schema(&odd_len).is_err());

    let mut huge_count = valid.clone();
    write_u32(&mut huge_count, 12, (MAX_APISET_V6_ENTRIES + 1) as u32);
    assert!(parse_apiset_v6_schema(&huge_count).is_err());

    // 6. Cyclic override chain breaks cleanly and falls back to built-in mapping.
    let mut resolver = ApiSetResolver::new();
    resolver.insert_override(
        "api-ms-win-core-a-l1-1-0.dll",
        "api-ms-win-core-b-l1-1-0.dll",
    );
    resolver.insert_override(
        "api-ms-win-core-b-l1-1-0.dll",
        "api-ms-win-core-a-l1-1-0.dll",
    );
    let res = resolver.resolve("api-ms-win-core-a-l1-1-0.dll");
    assert_eq!(res.canonical_module, "kernel32.dll");
}

#[test]
fn entry828_security_section_overlap_dwlength_loop_and_pkcs7_der_bounds() {
    let base = build_full_synthetic_pe64(IMAGE_BASE);
    let pe = Pe64Image::parse(&base).expect("PE parses");

    // 1. Valid security directory and DER SEQUENCE envelope pass.
    let certs = parse_security_directory(&base, &pe).expect("certs parse");
    assert_eq!(certs.len(), 1);
    assert!(certs[0].is_authenticode_pkcs7());
    assert_eq!(certs[0].validate_pkcs7_der_bounds(&base).unwrap(), 10);

    // 2. Security directory overlapping `.text` section raw data on disk must be rejected.
    let mut sec_overlap = base.clone();
    let dd_sec = 0x80
        + 4
        + COFF_HEADER_SIZE
        + PE64_OPTIONAL_HEADER_MIN_SIZE
        + IMAGE_DIRECTORY_ENTRY_SECURITY * 8;
    write_u32(&mut sec_overlap, dd_sec, TEXT_RAW as u32);
    write_u32(&mut sec_overlap, dd_sec + 4, 24);
    let pe_ov = Pe64Image::parse(&sec_overlap).unwrap();
    assert!(validate_security_directory_bounds(&sec_overlap, &pe_ov).is_err());
    assert!(parse_security_directory(&sec_overlap, &pe_ov).is_err());

    // 3. ASN.1/PKCS#7 DER envelope validation rejects malformed encodings cleanly.
    assert!(validate_pkcs7_der_envelope(&[]).is_err());
    assert!(validate_pkcs7_der_envelope(&[0x30]).is_err());
    assert!(validate_pkcs7_der_envelope(&[0x31, 0x00]).is_err()); // wrong tag (SET)
    assert!(validate_pkcs7_der_envelope(&[0x30, 0x80, 0x00, 0x00]).is_err()); // indefinite length
    assert!(validate_pkcs7_der_envelope(&[0x30, 0x85, 1, 2, 3, 4, 5]).is_err()); // >4 length octets
    assert!(validate_pkcs7_der_envelope(&[0x30, 0x82, 0x00, 0x80]).is_err()); // leading zero
    assert!(validate_pkcs7_der_envelope(&[0x30, 0x81, 0x10, 0, 0]).is_err()); // non-canonical < 128
    assert!(validate_pkcs7_der_envelope(&[0x30, 0x10, 1, 2, 3]).is_err()); // exceeds payload

    // Valid long-form DER SEQUENCE (128 bytes content, total 131 bytes).
    let mut valid_long = vec![0u8; 131];
    valid_long[0] = 0x30;
    valid_long[1] = 0x81;
    valid_long[2] = 0x80;
    assert_eq!(validate_pkcs7_der_envelope(&valid_long).unwrap(), 131);
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses (4,000+ cases, zero panics)
// ============================================================================

#[test]
fn entry828_fuzz_1000_base_relocations() {
    let mut rng = XorShift64::new(0x0828_0001_CAFE_BABEu64);
    let base_pe_bytes = build_full_synthetic_pe64(IMAGE_BASE);
    let base_pe = Pe64Image::parse(&base_pe_bytes).expect("base PE parses");
    let dd_reloc = 0x80
        + 4
        + COFF_HEADER_SIZE
        + PE64_OPTIONAL_HEADER_MIN_SIZE
        + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;

    let mut ok_parses = 0usize;
    let mut ok_applies = 0usize;

    for case in 0..1000usize {
        let mut buf = base_pe_bytes.clone();
        let mut pe = base_pe.clone();
        match case % 5 {
            0 => {
                // Corrupt reloc block header/entries inside .reloc.
                let flips = 1 + rng.next_usize(16);
                for _ in 0..flips {
                    let off = RELOC_RAW + rng.next_usize(0x200);
                    buf[off] = rng.next_u8();
                }
            }
            1 => {
                // Adversarial block sizes (<8, odd, huge, wrapping).
                let bad_sizes = [0u32, 1, 4, 7, 8, 10, 12, 15, 16, 0x200, 0x202, u32::MAX];
                let sz = bad_sizes[rng.next_usize(bad_sizes.len())];
                write_u32(&mut buf, RELOC_RAW, rng.next_u32());
                write_u32(&mut buf, RELOC_RAW + 4, sz);
                for i in 0..8 {
                    write_u16(&mut buf, RELOC_RAW + 8 + i * 2, rng.next_u16());
                }
            }
            2 => {
                // Mutate DataDirectory[5] RVA and Size.
                let dir_rva = rng.next_u32() & 0xFFFF;
                let dir_sz = rng.next_u32() & 0x1FFF;
                write_u32(&mut buf, dd_reloc, dir_rva);
                write_u32(&mut buf, dd_reloc + 4, dir_sz);
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_BASERELOC] = DataDirectory {
                    virtual_address: dir_rva,
                    size: dir_sz,
                };
            }
            3 => {
                // Random HIGHADJ / DIR64 / HIGHLOW / HIGH / LOW / Unknown mix.
                let count = 1 + rng.next_usize(20);
                let block_sz = (8 + count * 2) as u32;
                write_u32(&mut buf, RELOC_RAW, TEXT_VA);
                write_u32(&mut buf, RELOC_RAW + 4, block_sz);
                for i in 0..count {
                    write_u16(&mut buf, RELOC_RAW + 8 + i * 2, rng.next_u16());
                }
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_BASERELOC].size = block_sz;
            }
            _ => {
                // Truncated file buffer.
                let cut = rng.next_usize(buf.len() + 1);
                buf.truncate(cut);
            }
        }

        if let Ok(table) = parse_base_relocations(&buf, &pe) {
            ok_parses += 1;
            let map_len = if case % 4 == 0 {
                rng.next_usize(0x6000)
            } else {
                0x5000
            };
            let mut mapped = vec![0u8; map_len];
            let pref = if case % 3 == 0 {
                rng.next_u64()
            } else {
                IMAGE_BASE
            };
            let actual = if case % 2 == 0 {
                choose_aslr_base(pref, rng.next_u64())
            } else {
                rng.next_u64()
            };
            let before = mapped.clone();
            match apply_base_relocations(&mut mapped, &table, pref, actual, None) {
                Ok(_) => ok_applies += 1,
                Err(_) => {
                    // Atomicity invariant: failed apply must leave mapped unchanged.
                    assert_eq!(mapped, before);
                }
            }
        }
    }
    assert!(ok_parses > 0 && ok_applies > 0);
}

#[test]
fn entry828_fuzz_1000_tls_and_load_config() {
    let mut rng = XorShift64::new(0x0828_0002_DEAD_BEEFu64);
    let base_pe_bytes = build_full_synthetic_pe64(IMAGE_BASE);
    let base_pe = Pe64Image::parse(&base_pe_bytes).expect("base PE parses");
    let base_mapped = base_pe.map_image_buffer(&base_pe_bytes, None).expect("map");

    let mut tls_ok = 0usize;
    let mut lc_ok = 0usize;

    for case in 0..1000usize {
        let mut buf = base_pe_bytes.clone();
        let mut mapped = base_mapped.clone();
        let mut pe = base_pe.clone();

        match case % 5 {
            0 => {
                // Mutate IMAGE_TLS_DIRECTORY64 fields (VAs, zero_fill, characteristics).
                for i in 0..5 {
                    let val = match rng.next_usize(5) {
                        0 => 0,
                        1 => IMAGE_BASE.wrapping_add(u64::from(rng.next_u32() & 0x7FFF)),
                        2 => IMAGE_BASE.wrapping_sub(u64::from(rng.next_u16())),
                        3 => u64::MAX.wrapping_sub(u64::from(rng.next_u16())),
                        _ => rng.next_u64(),
                    };
                    if i < 4 {
                        write_u64(&mut buf, RDATA_RAW + i * 8, val);
                        write_u64(&mut mapped, (RDATA_VA as usize) + i * 8, val);
                    } else {
                        write_u64(&mut buf, RDATA_RAW + 32, val);
                        write_u64(&mut mapped, (RDATA_VA as usize) + 32, val);
                    }
                }
            }
            1 => {
                // Mutate TLS callback table entries.
                for i in 0..8 {
                    let cb = if rng.next_usize(4) == 0 {
                        0
                    } else {
                        IMAGE_BASE.wrapping_add(u64::from(rng.next_u32() & 0x7FFF))
                    };
                    write_u64(&mut buf, RDATA_RAW + 0x80 + i * 8, cb);
                    write_u64(&mut mapped, (RDATA_VA as usize) + 0x80 + i * 8, cb);
                }
            }
            2 => {
                // Mutate IMAGE_LOAD_CONFIG_DIRECTORY64 size, guard_flags, and table counts/VAs.
                let lc_raw = RDATA_RAW + 0x100;
                let lc_map = (RDATA_VA as usize) + 0x100;
                let sz = match rng.next_usize(6) {
                    0 => 0,
                    1 => (MIN_LOAD_CONFIG64_SIZE - 4) as u32,
                    2 => 92,
                    3 => 328,
                    4 => (MAX_LOAD_CONFIG64_SIZE + 8) as u32,
                    _ => rng.next_u32(),
                };
                write_u32(&mut buf, lc_raw, sz);
                write_u32(&mut mapped, lc_map, sz);
                for _ in 0..6 {
                    let rel = rng.next_usize(320);
                    let b = rng.next_u8();
                    buf[lc_raw + rel] = b;
                    mapped[lc_map + rel] = b;
                }
            }
            3 => {
                // Mutate DataDirectory[9] and DataDirectory[10] RVAs/sizes.
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS] = DataDirectory {
                    virtual_address: rng.next_u32() & 0x7FFF,
                    size: rng.next_u32() & 0x1FF,
                };
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG] = DataDirectory {
                    virtual_address: rng.next_u32() & 0x7FFF,
                    size: rng.next_u32() & 0x1FFF,
                };
            }
            _ => {
                // Random raw mapped buffer or truncated file.
                let len = rng.next_usize(0x300);
                let mut rand_buf = vec![0u8; len];
                rng.fill_bytes(&mut rand_buf);
                let _ = parse_load_config_from_mapped(&rand_buf);
                let cut = rng.next_usize(buf.len() + 1);
                buf.truncate(cut);
            }
        }

        if let Ok(Some(decoded)) = parse_tls_directory(&buf, &pe) {
            tls_ok += 1;
            assert!(decoded.alignment_bytes.is_power_of_two());
        }
        if let Ok(Some(plan)) = parse_static_tls(&buf, &pe, None) {
            if plan.total_slot_bytes() <= 4096 {
                let mgr = TlsSlotManager::new(plan, case as u32);
                let _ = mgr.allocate_thread_slot();
                let mut scratch = vec![0u8; 0x5000];
                let _ = mgr.install_index_in_image(&mut scratch);
            }
        }
        let actual_base = if case % 3 == 0 {
            IMAGE_BASE + 0x20_0000
        } else {
            IMAGE_BASE
        };
        let _ = parse_static_tls_from_mapped(&mapped, &pe, actual_base, None);
        let _ = parse_tls_directory_from_mapped(&mapped, &pe, actual_base);

        if let Ok(Some(cfg)) = parse_load_config(&pe, &buf) {
            lc_ok += 1;
            let _ = cfg.security_cookie_rva(IMAGE_BASE);
            let _ = cfg.dynamic_value_reloc_table_rva(IMAGE_BASE);
            let _ = cfg.uses_security_cookie();
            if let Some(gf) = cfg.parsed_guard_flags() {
                assert!(gf.cf_function_table_stride() >= 4);
            }
        }
        let _ = parse_load_config_from_mapped(&mapped);
    }

    assert!(tls_ok > 0 && lc_ok > 0);
}

#[test]
fn entry828_fuzz_1000_delay_imports_both_parsers() {
    let mut rng = XorShift64::new(0x0828_0003_F00D_FACEu64);
    let base_pe_bytes = build_full_synthetic_pe64(IMAGE_BASE);
    let base_pe = Pe64Image::parse(&base_pe_bytes).expect("base PE parses");
    let base_mapped = base_pe.map_image_buffer(&base_pe_bytes, None).expect("map");

    let mut strict_ok = 0usize;
    let mut legacy_ok = 0usize;

    for case in 0..1000usize {
        let mut buf = base_pe_bytes.clone();
        let mut mapped = base_mapped.clone();
        let mut pe = base_pe.clone();

        match case % 5 {
            0 => {
                // Flip bytes inside `.didat` (descriptors, INT, names, Hint/Name).
                let flips = 1 + rng.next_usize(16);
                for _ in 0..flips {
                    let rel = rng.next_usize(0x200);
                    let v = rng.next_u8();
                    buf[DIDAT_RAW + rel] = v;
                    mapped[(DIDAT_VA as usize) + rel] = v;
                }
            }
            1 => {
                // Toggle DLATTR_RVA vs legacy VA mode and mutate descriptor fields.
                let attrs = if rng.next_usize(2) == 0 {
                    DLATTR_RVA
                } else {
                    0
                };
                write_u32(&mut buf, DIDAT_RAW, attrs);
                write_u32(&mut mapped, DIDAT_VA as usize, attrs);
                for field in 1..8 {
                    let v = match rng.next_usize(4) {
                        0 => 0,
                        1 => DIDAT_VA.wrapping_add(rng.next_u32() & 0x3FF),
                        2 => u32::MAX.wrapping_sub(rng.next_u32() & 0xF),
                        _ => rng.next_u32(),
                    };
                    write_u32(&mut buf, DIDAT_RAW + field * 4, v);
                    write_u32(&mut mapped, (DIDAT_VA as usize) + field * 4, v);
                }
            }
            2 => {
                // Mutate INT thunk entries (ordinal flag, reserved bits, huge RVAs).
                for slot in 0..4 {
                    let thunk = match rng.next_usize(5) {
                        0 => 0,
                        1 => IMAGE_ORDINAL_FLAG64 | u64::from(rng.next_u16()),
                        2 => IMAGE_ORDINAL_FLAG64 | rng.next_u64(),
                        3 => u64::from(DIDAT_VA + 0x100),
                        _ => rng.next_u64(),
                    };
                    write_u64(&mut buf, DIDAT_RAW + 0x0C0 + slot * 8, thunk);
                    write_u64(&mut mapped, (DIDAT_VA as usize) + 0x0C0 + slot * 8, thunk);
                }
            }
            3 => {
                // Mutate DataDirectory[13] size/alignment (non-multiples of 32, <32, huge).
                let sizes = [
                    0u32,
                    16,
                    31,
                    DELAY_IMPORT_DESCRIPTOR_SIZE as u32,
                    48,
                    64,
                    96,
                    0x400,
                    u32::MAX,
                ];
                let sz = sizes[rng.next_usize(sizes.len())];
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT].size = sz;
                let dd_delay = 0x80
                    + 4
                    + COFF_HEADER_SIZE
                    + PE64_OPTIONAL_HEADER_MIN_SIZE
                    + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
                write_u32(&mut mapped, dd_delay + 4, sz);
            }
            _ => {
                // Truncated raw buffer or random mapped image.
                let cut = rng.next_usize(buf.len() + 1);
                buf.truncate(cut);
            }
        }

        if let Ok(descs) = delay_imports::parse_delay_imports(&pe, &buf) {
            strict_ok += 1;
            for d in &descs {
                let _ = d.entry_by_iat_rva(DIDAT_VA + 0x0A0);
            }
        }
        let _ = delay_imports::parse_delay_imports_from_mapped(&mapped, pe.optional.image_base);

        if let Ok(descs) = parse_delay_imports(&buf, &pe.optional, &pe.sections) {
            legacy_ok += 1;
            let query_rva = DIDAT_VA.wrapping_add((rng.next_u32() & 0xFF) & !7);
            let _ = find_delay_import_slot(&descs, query_rva);
            let mut img_copy = mapped.clone();
            let _ = resolve_delay_import(&mut img_copy, &descs, query_rva, |_dll, _sym| {
                Some((0x7FFE_0000_0000, 0x7FFE_0000_1234))
            });
        }
    }

    assert!(strict_ok > 0 && legacy_ok > 0);
}

#[test]
fn entry828_fuzz_1000_apiset_schema_and_security_directory() {
    let mut rng = XorShift64::new(0x0828_0004_1234_5678u64);
    let base_schema =
        build_valid_apiset_v6_schema("api-ms-win-core-file-l1-2-0", "app.exe", "kernelbase.dll");
    let base_pe_bytes = build_full_synthetic_pe64(IMAGE_BASE);
    let base_pe = Pe64Image::parse(&base_pe_bytes).expect("base PE parses");

    let mut apiset_ok = 0usize;
    let mut sec_ok = 0usize;

    for case in 0..1000usize {
        // --- Part A: ApiSet v6 binary schema + string resolver ---
        let mut schema = if case % 3 == 0 {
            let len = rng.next_usize(256);
            let mut b = vec![0u8; len];
            rng.fill_bytes(&mut b);
            if len >= 4 && case % 6 == 0 {
                write_u32(&mut b, 0, API_SET_SCHEMA_VERSION_V6);
            }
            b
        } else {
            let mut s = base_schema.clone();
            let flips = 1 + rng.next_usize(8);
            for _ in 0..flips {
                let off = rng.next_usize(s.len());
                s[off] = rng.next_u8();
            }
            if case % 5 == 0 {
                let cut = rng.next_usize(s.len() + 1);
                s.truncate(cut);
            }
            s
        };

        if case == 0 {
            schema = base_schema.clone();
        }

        if let Ok(parsed) = parse_apiset_v6_schema(&schema) {
            apiset_ok += 1;
            let _ = parsed.resolve("api-ms-win-core-file-l1-2-1.dll", Some("app.exe"));
            let _ = parsed.resolve("kernel32.dll", None);
            let resolver = parsed.into_resolver();
            let _ = resolver.resolve("api-ms-win-core-file-l1-2-0.dll");
        }

        // Arbitrary UTF-8/ASCII DLL name fuzzing for string helpers.
        let mut raw_str = vec![0u8; rng.next_usize(48)];
        rng.fill_bytes(&mut raw_str);
        let lossy = String::from_utf8_lossy(&raw_str);
        let _ = is_api_set_name(&lossy);
        let _ = normalize_dll_name(&lossy);
        let _ = resolve_api_set(&lossy);
        let _ = canonical_module_name(&lossy);

        // --- Part B: Security directory + ASN.1/PKCS#7 DER envelope ---
        let mut pe_buf = base_pe_bytes.clone();
        let mut pe = base_pe.clone();
        match case % 4 {
            0 => {
                // Mutate WIN_CERTIFICATE header and payload bytes.
                let flips = 1 + rng.next_usize(12);
                for _ in 0..flips {
                    let off = SEC_RAW + rng.next_usize(pe_buf.len() - SEC_RAW);
                    pe_buf[off] = rng.next_u8();
                }
            }
            1 => {
                // Adversarial dwLength values (<8, unaligned, wrapping, huge).
                let lens = [0u32, 1, 7, 8, 9, 15, 16, 24, 25, u32::MAX - 7, u32::MAX];
                let dw_len = lens[rng.next_usize(lens.len())];
                write_u32(&mut pe_buf, SEC_RAW, dw_len);
                write_u16(&mut pe_buf, SEC_RAW + 4, rng.next_u16());
                write_u16(&mut pe_buf, SEC_RAW + 6, rng.next_u16());
            }
            2 => {
                // Mutate DataDirectory[4] file offset and size.
                let off = match rng.next_usize(4) {
                    0 => 0,
                    1 => TEXT_RAW as u32, // section overlap
                    2 => (SEC_RAW as u32) + (rng.next_u32() & 7),
                    _ => rng.next_u32() & 0x3FFF,
                };
                let sz = rng.next_u32() & 0x1FFF;
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_SECURITY] = DataDirectory {
                    virtual_address: off,
                    size: sz,
                };
            }
            _ => {
                // Multi-certificate table with mixed types/padding.
                let mut extra = vec![0u8; WIN_CERTIFICATE_ALIGNMENT * 4];
                write_u32(&mut extra, 0, (WIN_CERTIFICATE_HEADER_SIZE + 3) as u32);
                write_u16(&mut extra, 4, WIN_CERT_REVISION_2_0);
                write_u16(&mut extra, 6, WIN_CERT_TYPE_X509);
                write_u32(&mut extra, 16, (WIN_CERTIFICATE_HEADER_SIZE + 4) as u32);
                write_u16(&mut extra, 20, WIN_CERT_REVISION_2_0);
                write_u16(&mut extra, 22, WIN_CERT_TYPE_PKCS_SIGNED_DATA);
                pe_buf[SEC_RAW..SEC_RAW + extra.len()].copy_from_slice(&extra);
                pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_SECURITY] = DataDirectory {
                    virtual_address: SEC_RAW as u32,
                    size: extra.len() as u32,
                };
            }
        }

        if case == 0 {
            pe_buf = base_pe_bytes.clone();
            pe = base_pe.clone();
        }

        let _ = validate_security_directory_bounds(&pe_buf, &pe);
        if let Ok(certs) = parse_security_directory(&pe_buf, &pe) {
            sec_ok += 1;
            for cert in &certs {
                let _ = cert.validate_pkcs7_der_bounds(&pe_buf);
            }
        }

        // Direct random DER envelope fuzzing.
        let der_len = rng.next_usize(64);
        let mut der = vec![0u8; der_len];
        rng.fill_bytes(&mut der);
        if der_len >= 1 && case % 2 == 0 {
            der[0] = 0x30;
        }
        let _ = validate_pkcs7_der_envelope(&der);
    }

    assert!(apiset_ok > 0 && sec_ok > 0);
}
