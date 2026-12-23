//! Entry #320 PE64 specification ABI audit, targeted regression tests, and
//! 2,560-case deterministic malformed PE64 fuzz harness for `al-loader`.
//!
//! Strictly safe Rust (`#![forbid(unsafe_code)]`), zero external crates, and
//! zero em dashes or banned prose terms.

#![forbid(unsafe_code)]

use al_loader::debug_exports::{
    parse_debug_directory, parse_export_directory_from_mapped, parse_forwarder_string,
    resolve_export_chain, ExportTarget, ForwardedSymbol, IMAGE_DEBUG_DIRECTORY_SIZE,
    IMAGE_DIRECTORY_ENTRY_DEBUG, IMAGE_EXPORT_DIRECTORY_SIZE,
};
use al_loader::delay_import;
use al_loader::delay_imports::{self, DELAY_IMPORT_DESCRIPTOR_SIZE};
use al_loader::load_config::{
    parse_load_config, parse_load_config_from_mapped, MIN_LOAD_CONFIG64_SIZE,
};
use al_loader::pdata_isa::{
    parse_runtime_functions, parse_unwind_info, resolve_unwind_info, RuntimeFunction,
    RUNTIME_FUNCTION_SIZE,
};
use al_loader::reloc::{
    apply_base_relocations, parse_base_relocations, BaseRelocationBlock, BaseRelocationEntry,
    BaseRelocationTable, RelocationType, IMAGE_REL_BASED_ABSOLUTE, IMAGE_REL_BASED_DIR64,
    IMAGE_REL_BASED_HIGH, IMAGE_REL_BASED_HIGHADJ, IMAGE_REL_BASED_HIGHLOW, IMAGE_REL_BASED_LOW,
    RELOC_BLOCK_HEADER_SIZE,
};
use al_loader::tls::{parse_static_tls, parse_static_tls_from_mapped, TLS_DIRECTORY64_SIZE};
use al_loader::{
    DataDirectory, ImportSymbol, Pe64Image, SectionHeader, COFF_HEADER_SIZE,
    DATA_DIRECTORY_ENTRY_SIZE, DOS_HEADER_SIZE, IMAGE_DIRECTORY_ENTRY_ARCHITECTURE,
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT,
    IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_GLOBALPTR,
    IMAGE_DIRECTORY_ENTRY_IAT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG,
    IMAGE_DIRECTORY_ENTRY_RESERVED, IMAGE_DIRECTORY_ENTRY_RESOURCE, IMAGE_DIRECTORY_ENTRY_SECURITY,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_FILE_MACHINE_ARM64, IMAGE_FILE_MACHINE_I386, IMAGE_NT_OPTIONAL_HDR32_MAGIC,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64, IMAGE_SCN_CNT_CODE,
    IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_CNT_UNINITIALIZED_DATA, IMAGE_SCN_MEM_DISCARDABLE,
    IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_NOT_CACHED, IMAGE_SCN_MEM_NOT_PAGED, IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_SHARED, IMAGE_SCN_MEM_WRITE, IMPORT_DESCRIPTOR_SIZE,
    PE64_OPTIONAL_HEADER_MIN_SIZE, SECTION_HEADER_SIZE,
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

struct SecSpec<'a> {
    name: &'a [u8],
    vsize: u32,
    va: u32,
    rsize: u32,
    rptr: u32,
    chars: u32,
}

fn write_sec(buf: &mut [u8], off: usize, spec: SecSpec<'_>) {
    buf[off..off + spec.name.len()].copy_from_slice(spec.name);
    write_u32(buf, off + 8, spec.vsize);
    write_u32(buf, off + 12, spec.va);
    write_u32(buf, off + 16, spec.rsize);
    write_u32(buf, off + 20, spec.rptr);
    write_u32(buf, off + 36, spec.chars);
}

/// Builds a compact PE64 image with `.text`, `.rdata`, `.didat`, `.pdata`, `.reloc`, and `.tls`.
fn build_audit_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1000];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, DOS_LFANEW_OFF, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 6);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x2022);

    let opt = coff + COFF_HEADER_SIZE;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x7000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, 0x2080);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4, 0x80);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x4000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 24);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x5000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x6000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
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
    let specs = [
        SecSpec {
            name: b".text",
            vsize: 0x200,
            va: 0x1000,
            rsize: 0x200,
            rptr: 0x400,
            chars: 0x6000_0020,
        },
        SecSpec {
            name: b".rdata",
            vsize: 0x200,
            va: 0x2000,
            rsize: 0x200,
            rptr: 0x600,
            chars: 0x4000_0040,
        },
        SecSpec {
            name: b".didat",
            vsize: 0x200,
            va: 0x3000,
            rsize: 0x200,
            rptr: 0x800,
            chars: 0xC000_0040,
        },
        SecSpec {
            name: b".pdata",
            vsize: 0x200,
            va: 0x4000,
            rsize: 0x200,
            rptr: 0xA00,
            chars: 0x4000_0040,
        },
        SecSpec {
            name: b".reloc",
            vsize: 0x200,
            va: 0x5000,
            rsize: 0x200,
            rptr: 0xC00,
            chars: 0x4200_0040,
        },
        SecSpec {
            name: b".tls",
            vsize: 0x200,
            va: 0x6000,
            rsize: 0x200,
            rptr: 0xE00,
            chars: 0xC000_0040,
        },
    ];
    for (idx, spec) in specs.into_iter().enumerate() {
        write_sec(&mut img, sec + idx * 40, spec);
    }

    // .text
    img[0x400] = 0xC3;
    write_u64(&mut img, 0x440, IMAGE_BASE + 0x2000);

    // .rdata imports: 1 descriptor + terminator, ordinal 42
    write_u32(&mut img, 0x600, 0x2030);
    write_u32(&mut img, 0x600 + 12, 0x2048);
    write_u32(&mut img, 0x600 + 16, 0x2040);
    write_u64(&mut img, 0x630, IMAGE_ORDINAL_FLAG64 | 42);
    img[0x648..0x655].copy_from_slice(b"kernel32.dll\0");

    // .rdata exports at 0x2080 (file 0x680), size 0x80: 1 local, 1 forwarder
    write_u32(&mut img, 0x680 + 12, 0x20A8);
    write_u32(&mut img, 0x680 + 16, 1);
    write_u32(&mut img, 0x680 + 20, 2);
    write_u32(&mut img, 0x680 + 24, 2);
    write_u32(&mut img, 0x680 + 28, 0x20B8);
    write_u32(&mut img, 0x680 + 32, 0x20C0);
    write_u32(&mut img, 0x680 + 36, 0x20E8);
    img[0x6A8..0x6B2].copy_from_slice(b"audit.dll\0");
    write_u32(&mut img, 0x6B8, 0x1000);
    write_u32(&mut img, 0x6BC, 0x20C8); // forwarder inside [0x2080, 0x2100)
    write_u32(&mut img, 0x6C0, 0x20D8);
    write_u32(&mut img, 0x6C4, 0x20E0);
    img[0x6C8..0x6D6].copy_from_slice(b"KERNEL32.#42\0\0");
    img[0x6D8..0x6DE].copy_from_slice(b"Local\0");
    img[0x6E0..0x6E4].copy_from_slice(b"Fwd\0");
    write_u16(&mut img, 0x6E8, 0);
    write_u16(&mut img, 0x6EA, 1);

    // .didat delay-load import (RVA-based, grAttrs = 1)
    write_u32(&mut img, 0x800, 1);
    write_u32(&mut img, 0x804, 0x3060);
    write_u32(&mut img, 0x808, 0x3040);
    write_u32(&mut img, 0x80C, 0x3048);
    write_u32(&mut img, 0x810, 0x3050);
    write_u64(&mut img, 0x850, IMAGE_ORDINAL_FLAG64 | 7);
    img[0x860..0x86B].copy_from_slice(b"user32.dll\0");

    // .pdata (2 entries)
    write_u32(&mut img, 0xA00, 0x1000);
    write_u32(&mut img, 0xA04, 0x1001);
    write_u32(&mut img, 0xA08, 0x2120);
    write_u32(&mut img, 0xA0C, 0x1010);
    write_u32(&mut img, 0xA10, 0x1020);
    write_u32(&mut img, 0xA14, 0x2120);
    img[0x720..0x724].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);

    // .reloc (1 block, DIR64 + ABSOLUTE)
    write_u32(&mut img, 0xC00, 0x1000);
    write_u32(&mut img, 0xC04, 12);
    write_u16(&mut img, 0xC08, (IMAGE_REL_BASED_DIR64 << 12) | 0x040);
    write_u16(&mut img, 0xC0A, IMAGE_REL_BASED_ABSOLUTE << 12);

    // .tls (IMAGE_TLS_DIRECTORY64 + 1 callback + terminator)
    write_u64(&mut img, 0xE00, IMAGE_BASE + 0x6040);
    write_u64(&mut img, 0xE08, IMAGE_BASE + 0x6050);
    write_u64(&mut img, 0xE10, IMAGE_BASE + 0x6060);
    write_u64(&mut img, 0xE18, IMAGE_BASE + 0x6070);
    write_u32(&mut img, 0xE20, 32);
    write_u64(&mut img, 0xE70, IMAGE_BASE + 0x1000);
    write_u64(&mut img, 0xE78, 0);

    img
}

#[test]
fn pe64_spec_abi_constants_and_struct_sizes_match_microsoft_spec() {
    // Signatures and machine IDs
    assert_eq!(IMAGE_DOS_SIGNATURE, 0x5A4D);
    assert_eq!(IMAGE_NT_SIGNATURE, 0x0000_4550);
    assert_eq!(IMAGE_FILE_MACHINE_I386, 0x014C);
    assert_eq!(IMAGE_FILE_MACHINE_AMD64, 0x8664);
    assert_eq!(IMAGE_FILE_MACHINE_ARM64, 0xAA64);
    assert_eq!(IMAGE_NT_OPTIONAL_HDR32_MAGIC, 0x010B);
    assert_eq!(IMAGE_NT_OPTIONAL_HDR64_MAGIC, 0x020B);
    assert_eq!(IMAGE_ORDINAL_FLAG64, 1u64 << 63);

    // All 16 Data Directory indices (0..=15)
    assert_eq!(IMAGE_DIRECTORY_ENTRY_EXPORT, 0);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_IMPORT, 1);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_RESOURCE, 2);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_EXCEPTION, 3);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_SECURITY, 4);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_BASERELOC, 5);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_DEBUG, 6);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_ARCHITECTURE, 7);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_GLOBALPTR, 8);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_TLS, 9);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, 10);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT, 11);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_IAT, 12);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, 13);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR, 14);
    assert_eq!(IMAGE_DIRECTORY_ENTRY_RESERVED, 15);

    // Relocation types
    assert_eq!(IMAGE_REL_BASED_ABSOLUTE, 0);
    assert_eq!(IMAGE_REL_BASED_HIGH, 1);
    assert_eq!(IMAGE_REL_BASED_LOW, 2);
    assert_eq!(IMAGE_REL_BASED_HIGHLOW, 3);
    assert_eq!(IMAGE_REL_BASED_HIGHADJ, 4);
    assert_eq!(IMAGE_REL_BASED_DIR64, 10);
    assert_eq!(RelocationType::from_raw(0), RelocationType::Absolute);
    assert_eq!(RelocationType::from_raw(1), RelocationType::High);
    assert_eq!(RelocationType::from_raw(2), RelocationType::Low);
    assert_eq!(RelocationType::from_raw(3), RelocationType::HighLow);
    assert_eq!(RelocationType::from_raw(4), RelocationType::HighAdj(0));
    assert_eq!(RelocationType::from_raw(10), RelocationType::Dir64);

    // Section characteristic flags
    assert_eq!(IMAGE_SCN_CNT_CODE, 0x0000_0020);
    assert_eq!(IMAGE_SCN_CNT_INITIALIZED_DATA, 0x0000_0040);
    assert_eq!(IMAGE_SCN_CNT_UNINITIALIZED_DATA, 0x0000_0080);
    assert_eq!(IMAGE_SCN_MEM_DISCARDABLE, 0x0200_0000);
    assert_eq!(IMAGE_SCN_MEM_NOT_CACHED, 0x0400_0000);
    assert_eq!(IMAGE_SCN_MEM_NOT_PAGED, 0x0800_0000);
    assert_eq!(IMAGE_SCN_MEM_SHARED, 0x1000_0000);
    assert_eq!(IMAGE_SCN_MEM_EXECUTE, 0x2000_0000);
    assert_eq!(IMAGE_SCN_MEM_READ, 0x4000_0000);
    assert_eq!(IMAGE_SCN_MEM_WRITE, 0x8000_0000);

    // Canonical PE/COFF 64-bit struct sizes
    assert_eq!(DOS_HEADER_SIZE, 64);
    assert_eq!(COFF_HEADER_SIZE, 20);
    assert_eq!(PE64_OPTIONAL_HEADER_MIN_SIZE, 112);
    assert_eq!(DATA_DIRECTORY_ENTRY_SIZE, 8);
    assert_eq!(SECTION_HEADER_SIZE, 40);
    assert_eq!(IMPORT_DESCRIPTOR_SIZE, 20);
    assert_eq!(DELAY_IMPORT_DESCRIPTOR_SIZE, 32);
    assert_eq!(IMAGE_EXPORT_DIRECTORY_SIZE, 40);
    assert_eq!(IMAGE_DEBUG_DIRECTORY_SIZE, 28);
    assert_eq!(RUNTIME_FUNCTION_SIZE, 12);
    assert_eq!(RELOC_BLOCK_HEADER_SIZE, 8);
    assert_eq!(TLS_DIRECTORY64_SIZE, 40);
    assert_eq!(MIN_LOAD_CONFIG64_SIZE, 72);
}

#[test]
fn pe64_image_exposes_all_directories_exports_and_delay_imports() {
    let bytes = build_audit_pe64();
    let pe = Pe64Image::parse(&bytes).expect("audit PE64 parses");

    assert!(pe.export_directory().is_some());
    assert!(pe.import_directory().is_some());
    assert!(pe.exception_directory().is_some());
    assert!(pe.reloc_directory().is_some());
    assert!(pe.tls_directory().is_some());
    assert!(pe.delay_import_directory().is_some());
    assert!(pe.resource_directory().is_none());
    assert!(pe.security_directory().is_none());
    assert!(pe.debug_directory().is_none());
    assert!(pe.load_config_directory().is_none());
    assert!(pe.bound_import_directory().is_none());
    assert!(pe.iat_directory().is_none());
    assert!(pe.com_descriptor_directory().is_none());
    assert_eq!(pe.data_directory(IMAGE_DIRECTORY_ENTRY_RESERVED), None);
    assert_eq!(pe.data_directory(99), None);

    let exports = pe.parse_exports(&bytes).unwrap().expect("exports present");
    assert_eq!(exports.entries.len(), 2);
    let fwds = pe.forwarded_exports(&bytes).unwrap();
    assert_eq!(fwds.len(), 1);
    assert_eq!(
        fwds[0].target,
        ExportTarget::Forwarded {
            dll: "KERNEL32".to_owned(),
            symbol: ForwardedSymbol::Ordinal(42),
        }
    );

    let delay_tbl = pe.parse_delay_imports_table(&bytes).unwrap();
    assert_eq!(delay_tbl.len(), 1);
    assert!(delay_tbl[0].uses_rva());
    assert_eq!(delay_tbl[0].entries.len(), 1);
    assert_eq!(delay_tbl[0].entries[0].iat_rva, 0x3048);
    assert_eq!(delay_tbl[0].entries[0].symbol, ImportSymbol::ByOrdinal(7));
}

#[test]
fn entry320_delay_import_and_ordinal_import_hardening_regressions() {
    // 1. Ordinal import with non-zero reserved bits [62:16] must be rejected.
    let mut bad_ord = build_audit_pe64();
    write_u64(&mut bad_ord, 0x630, IMAGE_ORDINAL_FLAG64 | 0x0001_002A);
    assert!(Pe64Image::parse(&bad_ord).is_err());

    // 2. Hint/Name import with bit 31 set must be rejected.
    let mut bad_hint = build_audit_pe64();
    write_u64(&mut bad_hint, 0x630, 0x0000_0000_8000_2048);
    assert!(Pe64Image::parse(&bad_hint).is_err());

    // 3. Delay-import dir.size < 32 rejected by BOTH delay_import and delay_imports.
    let mut small_delay = build_audit_pe64();
    let dd = 0x84 + COFF_HEADER_SIZE + PE64_OPTIONAL_HEADER_MIN_SIZE;
    write_u32(
        &mut small_delay,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        16,
    );
    assert!(Pe64Image::parse(&small_delay).is_err());

    // 4. Delay-import dir.size not multiple of 32 rejected by delay_import.
    let mut unaligned_delay = build_audit_pe64();
    write_u32(
        &mut unaligned_delay,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        40,
    );
    assert!(Pe64Image::parse(&unaligned_delay).is_err());

    // 5. Delay-import dir.size spilling past .didat raw bounds rejected.
    let mut bleed_delay = build_audit_pe64();
    write_u32(
        &mut bleed_delay,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        0x400,
    );
    assert!(Pe64Image::parse(&bleed_delay).is_err());

    // 6. Delay-import missing terminator inside dir.size (32 bytes) rejected.
    let mut no_term_delay = build_audit_pe64();
    write_u32(
        &mut no_term_delay,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        32,
    );
    assert!(Pe64Image::parse(&no_term_delay).is_err());

    // 7. Delay-import ordinal with reserved bits [62:16] set rejected in both parsers.
    let mut bad_delay_ord = build_audit_pe64();
    write_u64(
        &mut bad_delay_ord,
        0x850,
        IMAGE_ORDINAL_FLAG64 | 0x0002_0007,
    );
    assert!(Pe64Image::parse(&bad_delay_ord).is_err());
    let base_pe = Pe64Image::parse(&build_audit_pe64()).unwrap();
    assert!(delay_imports::parse_delay_imports(&base_pe, &bad_delay_ord).is_err());

    // 8. Delay-import RVA Hint/Name with bit 31 set rejected in delay_imports.rs.
    let mut bad_delay_rva = build_audit_pe64();
    write_u64(&mut bad_delay_rva, 0x850, 0x0000_0000_8000_3060);
    assert!(delay_imports::parse_delay_imports(&base_pe, &bad_delay_rva).is_err());
    assert!(delay_import::parse_delay_imports(
        &bad_delay_rva,
        &base_pe.optional,
        &base_pe.sections
    )
    .is_err());

    // 9. Export forwarder pointing inside the 40-byte IMAGE_EXPORT_DIRECTORY header rejected.
    let mut bad_fwd = build_audit_pe64();
    write_u32(&mut bad_fwd, 0x6BC, 0x2084);
    let mapped = base_pe.map_image_buffer(&bad_fwd, None).unwrap();
    assert!(parse_export_directory_from_mapped(&mapped, 0x2080, 0x80).is_err());

    // 10. Forwarder string with control characters rejected.
    assert!(parse_forwarder_string("KERNEL32.Sleep\n").is_err());
    assert!(parse_forwarder_string("KERNEL32\t.Sleep").is_err());
    assert!(parse_forwarder_string("KERNEL32.Sleep\0").is_err());
}

#[test]
fn entry320_pdata_tls_reloc_and_section_bounds_regressions() {
    let base_bytes = build_audit_pe64();
    let base_pe = Pe64Image::parse(&base_bytes).unwrap();

    // 1. .pdata skips unbacked .bss section even if it has bogus size_of_raw_data.
    let mut pdata_pe = base_pe.clone();
    pdata_pe.sections.insert(
        0,
        SectionHeader {
            name: ".bss".to_owned(),
            virtual_size: 0x200,
            virtual_address: 0x4000,
            size_of_raw_data: 0x200,
            pointer_to_raw_data: 0,
            characteristics: IMAGE_SCN_CNT_UNINITIALIZED_DATA,
        },
    );
    assert_eq!(
        parse_runtime_functions(&base_bytes, &pdata_pe)
            .unwrap()
            .len(),
        2
    );

    // 2. Cyclic indirect RUNTIME_FUNCTION fails immediately with cycle message.
    let mut cyc = vec![0u8; 0x100];
    write_u32(&mut cyc, 0x40, 0x1000);
    write_u32(&mut cyc, 0x44, 0x1020);
    write_u32(&mut cyc, 0x48, 0x41); // points back to 0x40 (bit 0 set)
    let err = resolve_unwind_info(
        &cyc,
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1020,
            unwind_info_rva: 0x41,
        },
    )
    .expect_err("self-referential indirect RUNTIME_FUNCTION must error");
    assert!(err.to_string().contains("cyclic"), "err: {err}");

    // 3. UNWIND_INFO rejecting reserved flags, CHAININFO+EHANDLER, invalid UWOP_ALLOC_LARGE op_info.
    assert!(parse_unwind_info(&[0x41, 0x00, 0x00, 0x00], 0).is_err()); // reserved flag bit
    assert!(parse_unwind_info(&[0x29, 0x00, 0x00, 0x00], 0).is_err()); // CHAININFO | EHANDLER
    assert!(parse_unwind_info(&[0x01, 0x04, 0x01, 0x00, 0x04, 0x21], 0).is_err()); // ALLOC_LARGE op_info=2

    // 4. Inverted chained RUNTIME_FUNCTION inside UNWIND_INFO rejected.
    let mut inv_chain = vec![0u8; 16];
    inv_chain[0] = 0x21; // version 1, UNW_FLAG_CHAININFO (0x4 << 3)
    write_u32(&mut inv_chain, 4, 0x2000); // begin
    write_u32(&mut inv_chain, 8, 0x1000); // end < begin
    write_u32(&mut inv_chain, 12, 0x3000);
    assert!(parse_unwind_info(&inv_chain, 0).is_err());

    // 5. TLS directory spilling past section raw bounds rejected.
    let mut tls_bleed_pe = base_pe.clone();
    tls_bleed_pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS] = DataDirectory {
        virtual_address: 0x61F0, // only 16 bytes left in .tls
        size: 40,
    };
    assert!(parse_static_tls(&base_bytes, &tls_bleed_pe, None).is_err());

    // 6. parse_static_tls_from_mapped ignores dir.size < 40 when VA != 0 and 40 bytes fit,
    //    but still rejects when fewer than 40 bytes remain in mapped image bounds.
    let mapped = base_pe.map_image_buffer(&base_bytes, None).unwrap();
    let mut small_tls_pe = base_pe.clone();
    small_tls_pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS] = DataDirectory {
        virtual_address: 0x6000,
        size: 20,
    };
    assert!(
        parse_static_tls_from_mapped(&mapped, &small_tls_pe, IMAGE_BASE, None)
            .unwrap()
            .is_some()
    );
    small_tls_pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].virtual_address =
        base_pe.optional.size_of_image - 20;
    assert!(parse_static_tls_from_mapped(&mapped, &small_tls_pe, IMAGE_BASE, None).is_err());

    // 7. TLS AddressOfIndex at end of SizeOfImage (only 2 bytes left) rejected.
    let mut bad_idx = base_bytes.clone();
    write_u64(&mut bad_idx, 0xE10, IMAGE_BASE + 0x6FFE);
    assert!(parse_static_tls(&bad_idx, &base_pe, None).is_err());

    // 8. Unterminated TLS callback table (> 1024 entries) rejected.
    let mut unterm_tls = vec![0u8; 0x5000];
    let mut unterm_pe = base_pe.clone();
    unterm_pe.optional.size_of_image = 0x9000;
    unterm_pe.sections.push(SectionHeader {
        name: ".tlscb".to_owned(),
        virtual_size: 0x3000,
        virtual_address: 0x7000,
        size_of_raw_data: 0x3000,
        pointer_to_raw_data: 0x1000,
        characteristics: IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
    });
    // Point TLS directory at 0x6000, callbacks at 0x7000 filled with non-zero pointers.
    unterm_tls[..base_bytes.len()].copy_from_slice(&base_bytes);
    write_u64(&mut unterm_tls, 0xE18, IMAGE_BASE + 0x7000);
    for i in 0..1030 {
        write_u64(&mut unterm_tls, 0x1000 + i * 8, IMAGE_BASE + 0x1000);
    }
    assert!(parse_static_tls(&unterm_tls, &unterm_pe, None).is_err());

    // 9. .reloc directory spilling past containing section raw bounds rejected.
    let mut reloc_bleed_pe = base_pe.clone();
    reloc_bleed_pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_BASERELOC] = DataDirectory {
        virtual_address: 0x5000,
        size: 0x400, // .reloc only has 0x200 raw bytes
    };
    assert!(parse_base_relocations(&base_bytes, &reloc_bleed_pe).is_err());

    // 10. .reloc SizeOfBlock < 8 and HIGHADJ missing trailing slot rejected.
    let mut small_blk = base_bytes.clone();
    write_u32(&mut small_blk, 0xC04, 6);
    assert!(parse_base_relocations(&small_blk, &base_pe).is_err());
    let mut bad_highadj = base_bytes.clone();
    write_u32(&mut bad_highadj, 0xC04, 10); // 1 slot only
    write_u16(
        &mut bad_highadj,
        0xC08,
        (IMAGE_REL_BASED_HIGHADJ << 12) | 0x040,
    );
    assert!(parse_base_relocations(&bad_highadj, &base_pe).is_err());

    // 11. HIGHADJ positive carry rounding from +0x8000.
    let mut reloc_img = vec![0u8; 0x2000];
    write_u16(&mut reloc_img, 0x1000, 0x2000);
    let tbl = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0x1000,
            block_size: 12,
            entries: vec![BaseRelocationEntry {
                kind: RelocationType::HighAdj(0x4000),
                offset: 0,
                rva: 0x1000,
            }],
        }],
        total_entries: 1,
    };
    // (0x2000 << 16) + 0x4000 + 0x0001_5000 + 0x8000 = 0x2002_1000 -> high 16 = 0x2002
    let rep = apply_base_relocations(&mut reloc_img, &tbl, 0x1000_0000, 0x1001_5000, None)
        .expect("HIGHADJ rounds cleanly");
    assert_eq!(rep.applied_total, 1);
    assert_eq!(
        u16::from_le_bytes([reloc_img[0x1000], reloc_img[0x1001]]),
        0x2002
    );

    // 12. Section VirtualSize > SizeOfRawData zero-padded tail returns None for raw offset.
    let padded_sec = SectionHeader {
        name: ".data".to_owned(),
        virtual_size: 0x1000,
        virtual_address: 0x3000,
        size_of_raw_data: 0x200,
        pointer_to_raw_data: 0x800,
        characteristics: IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    };
    assert_eq!(padded_sec.rva_to_file_offset(0x31FF), Some(0x9FF));
    assert_eq!(padded_sec.rva_to_file_offset(0x3200), None);
    assert_eq!(padded_sec.rva_to_file_offset(0x3FFF), None);
    let bss_sec = SectionHeader {
        pointer_to_raw_data: 0,
        ..padded_sec
    };
    assert_eq!(bss_sec.rva_to_file_offset(0x3000), None);
}

#[test]
fn entry320_deterministic_pe64_audit_fuzz_2560_cases() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0320_9E64_A0D1_F022);
    let seed = build_audit_pe64();
    let seed_pe = Pe64Image::parse(&seed).expect("seed PE64 parses");
    let seed_mapped = seed_pe.map_image_buffer(&seed, None).expect("seed maps");

    // 2,560 deterministic malformed PE64 cases targeting delay-load, exports/forwarders,
    // ordinal imports, .pdata/.xdata, .tls, .reloc, and LoadConfig64.
    let cases = 2560usize;
    let critical_offsets = [
        0x3Cusize, // e_lfanew
        0x86,      // NumberOfSections
        0x98,      // OptionalHeader magic
        0x98 + 24, // ImageBase
        0x98 + 56, // SizeOfImage
        0x600,     // import desc
        0x630,     // ordinal import thunk
        0x680,     // export dir
        0x6BC,     // export forwarder RVA
        0x800,     // delay import grAttrs
        0x850,     // delay import INT thunk
        0xA00,     // .pdata entry
        0xC00,     // .reloc page RVA
        0xC04,     // .reloc SizeOfBlock
        0xC08,     // .reloc TypeOffset
        0xE00,     // .tls StartAddressOfRawData
        0xE18,     // .tls AddressOfCallBacks
        0xE20,     // .tls SizeOfZeroFill
    ];

    let poisons_u32 = [
        0u32,
        1,
        2,
        3,
        6,
        7,
        8,
        10,
        11,
        31,
        32,
        40,
        0x2080,
        0x2084,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFF0,
        0xFFFF_FFFF,
    ];
    let poisons_u64 = [
        0u64,
        IMAGE_ORDINAL_FLAG64,
        IMAGE_ORDINAL_FLAG64 | 1,
        IMAGE_ORDINAL_FLAG64 | 0x0001_0001,
        0x0000_0000_8000_0000,
        0x0000_0001_0000_2000,
        IMAGE_BASE,
        IMAGE_BASE + 0x6FFE,
        u64::MAX,
    ];

    for iter in 0..cases {
        let mut buf = if iter % 3 == 0 {
            seed_mapped.clone()
        } else {
            seed.clone()
        };

        match iter % 6 {
            0 => {
                // Poison targeted directory/table fields with spec boundary values.
                let off = critical_offsets[rng.next_usize(critical_offsets.len())];
                if off + 4 <= buf.len() {
                    let val = poisons_u32[rng.next_usize(poisons_u32.len())];
                    write_u32(&mut buf, off, val);
                }
            }
            1 => {
                // Poison 64-bit thunk/TLS/base pointers.
                let off = [0x630usize, 0x850, 0xE00, 0xE08, 0xE10, 0xE18, 0xE70][rng.next_usize(7)];
                if off + 8 <= buf.len() {
                    let val = poisons_u64[rng.next_usize(poisons_u64.len())];
                    write_u64(&mut buf, off, val);
                }
            }
            2 => {
                // Toggle legacy VA delay-load encoding (grAttrs = 0) with mutated ImageBase.
                if buf.len() > 0x858 {
                    write_u32(&mut buf, 0x800, 0);
                    write_u64(&mut buf, 0x98 + 24, 0x1000_0000);
                    write_u32(&mut buf, 0x804, 0x1000_3060);
                    write_u32(&mut buf, 0x808, 0x1000_3040);
                    write_u32(&mut buf, 0x80C, 0x1000_3048);
                    write_u32(&mut buf, 0x810, 0x1000_3050);
                    let flip = rng.next_usize(0x860 - 0x800);
                    buf[0x800 + flip] ^= rng.next_u8();
                }
            }
            3 => {
                // Random truncation across header or section boundaries.
                let new_len = rng.next_usize(buf.len().saturating_add(1));
                buf.truncate(new_len);
            }
            4 => {
                // Multi-byte burst corruption inside .pdata/.reloc/.tls/.didat.
                let edits = 2 + rng.next_usize(8);
                for _ in 0..edits {
                    let idx = rng.next_usize(buf.len());
                    buf[idx] = rng.next_u8();
                }
            }
            _ => {
                // Random .reloc block with malformed SizeOfBlock or HIGHADJ.
                if buf.len() > 0xC10 {
                    write_u32(
                        &mut buf,
                        0xC04,
                        poisons_u32[rng.next_usize(poisons_u32.len())],
                    );
                    write_u16(
                        &mut buf,
                        0xC08,
                        (rng.next_u8() as u16) << 8 | rng.next_u8() as u16,
                    );
                }
            }
        }

        let rva_a = rng.next_u32();
        let size_a = rng.next_u32();
        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(pe) = Pe64Image::parse(&buf) {
                let _ = pe.parse_exports(&buf);
                let _ = pe.forwarded_exports(&buf);
                let _ = pe.parse_delay_imports_table(&buf);
                let _ = parse_debug_directory(&buf, &pe);
                let _ = parse_load_config(&pe, &buf);
                let _ = parse_base_relocations(&buf, &pe);
                let _ = parse_static_tls(&buf, &pe, None);
                let _ = parse_runtime_functions(&buf, &pe);
                if pe.optional.size_of_image <= 256 * 1024 {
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
                        let _ = parse_load_config_from_mapped(&mapped);
                    }
                }
            }
            let _ = parse_export_directory_from_mapped(&buf, rva_a, size_a);
            let _ = delay_imports::parse_delay_imports_from_mapped(&buf, IMAGE_BASE);
            let _ = parse_load_config_from_mapped(&buf);
            let _ = parse_unwind_info(&buf, (rva_a as usize) % buf.len().max(1));
            let _ = resolve_unwind_info(
                &buf,
                RuntimeFunction {
                    begin_rva: rva_a,
                    end_rva: rva_a.wrapping_add(8),
                    unwind_info_rva: size_a | 1,
                },
            );
            let _ = resolve_export_chain(
                &al_loader::ExportDirectory {
                    characteristics: 0,
                    time_date_stamp: 0,
                    major_version: 0,
                    minor_version: 0,
                    dll_name: "a.dll".to_owned(),
                    ordinal_base: 1,
                    number_of_functions: 1,
                    number_of_names: 1,
                    entries: vec![al_loader::ExportEntry {
                        ordinal: 1,
                        name: Some("Loop".to_owned()),
                        aliases: Vec::new(),
                        target: ExportTarget::Forwarded {
                            dll: "a.dll".to_owned(),
                            symbol: ForwardedSymbol::Name("Loop".to_owned()),
                        },
                    }],
                },
                &ForwardedSymbol::Name("Loop".to_owned()),
                |_| None,
            );
        }));
        assert!(res.is_ok(), "panic on entry320 fuzz case {iter}");
    }

    assert!(
        start.elapsed() < Duration::from_secs(30),
        "entry320 fuzz exceeded 30s guard: {:?}",
        start.elapsed()
    );
}
