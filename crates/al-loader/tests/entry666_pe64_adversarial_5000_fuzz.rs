#![forbid(unsafe_code)]
//! Entry #666: M15 stability & security hardening for `al-loader` PE64 parsing.
//!
//! Includes targeted regression tests for:
//! - Delay-load imports (`DataDirectory[13]`)
//! - Export directory & forwarder chains (`DataDirectory[0]`)
//! - `.pdata` / `UNWIND_INFO` (`DataDirectory[3]`)
//! - Base relocations (`DataDirectory[5]`)
//!
//! Plus a deterministic 5,000-case mutation fuzz suite over a full valid PE64
//! binary exercising headers, sections, imports, exports, delay-imports,
//! relocations, TLS, and `.pdata`/`.xdata` with zero panics, zero hangs, and
//! bounded runtime (< 5s).

use al_loader::debug_exports::{
    is_forwarded_export_rva, parse_export_directory, parse_export_directory_from_mapped,
    parse_forwarder_string, resolve_export_chain, ExportDirectory, ExportEntry, ExportTarget,
    ForwardedSymbol, MAX_EXPORT_ENTRIES, MAX_EXPORT_FORWARD_DEPTH,
};
use al_loader::delay_imports;
use al_loader::pdata_isa::{
    parse_runtime_functions, parse_unwind_info, resolve_unwind_chain, resolve_unwind_info,
    scan_pdata_amd_isa, RuntimeFunction,
};
use al_loader::reloc::{
    apply_base_relocations, parse_base_relocations, BaseRelocationBlock, BaseRelocationEntry,
    BaseRelocationTable, RelocationType, IMAGE_REL_BASED_DIR64, IMAGE_REL_BASED_HIGHADJ,
};
use al_loader::tls::parse_tls_directory;
use al_loader::{
    Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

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

/// Builds a rich valid PE32+ image containing:
/// - `.text`  (RVA 0x1000, Raw 0x400, Size 0x200)
/// - `.rdata` (RVA 0x2000, Raw 0x600, Size 0x400): Export, Import, TLS, `.xdata`
/// - `.didat` (RVA 0x3000, Raw 0xA00, Size 0x200): Delay-load imports
/// - `.pdata` (RVA 0x4000, Raw 0xC00, Size 0x200): `RUNTIME_FUNCTION` table
/// - `.reloc` (RVA 0x5000, Raw 0xE00, Size 0x200): Base relocations
fn build_seed_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1000];

    put_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    put_u32(&mut img, 0x3C, e_lfanew as u32);
    put_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    put_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    put_u16(&mut img, coff + 2, 5);
    put_u16(&mut img, coff + 16, 240);
    put_u16(&mut img, coff + 18, 0x2022);

    let opt = coff + 20;
    put_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    put_u32(&mut img, opt + 16, 0x1000); // AddressOfEntryPoint
    put_u64(&mut img, opt + 24, 0x0000_0001_4000_0000); // ImageBase
    put_u32(&mut img, opt + 32, 0x1000); // SectionAlignment
    put_u32(&mut img, opt + 36, 0x200); // FileAlignment
    put_u32(&mut img, opt + 56, 0x6000); // SizeOfImage
    put_u32(&mut img, opt + 60, 0x400); // SizeOfHeaders
    put_u16(&mut img, opt + 68, 3); // Subsystem: CUI
    put_u32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

    let dd = opt + 112;
    // [0] Export
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, 0x2000);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4, 0x100);
    // [1] Import
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2100);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    // [3] Exception (.pdata)
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x4000);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
    // [5] Base Relocation (.reloc)
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x5000);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    // [9] TLS
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2200);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    // [13] Delay Import
    put_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        0x3000,
    );
    put_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec = opt + 240;
    let specs: [([u8; 8], u32, u32, u32, u32, u32); 5] = [
        (*b".text\0\0\0", 0x200, 0x1000, 0x200, 0x400, 0x6000_0020),
        (*b".rdata\0\0", 0x400, 0x2000, 0x400, 0x600, 0x4000_0040),
        (*b".didat\0\0", 0x200, 0x3000, 0x200, 0xA00, 0xC000_0040),
        (*b".pdata\0\0", 0x200, 0x4000, 0x200, 0xC00, 0x4000_0040),
        (*b".reloc\0\0", 0x200, 0x5000, 0x200, 0xE00, 0x4200_0040),
    ];
    for (i, (name, vs, va, rs, ptr, ch)) in specs.iter().enumerate() {
        let s = sec + i * 40;
        img[s..s + 8].copy_from_slice(name);
        put_u32(&mut img, s + 8, *vs);
        put_u32(&mut img, s + 12, *va);
        put_u32(&mut img, s + 16, *rs);
        put_u32(&mut img, s + 20, *ptr);
        put_u32(&mut img, s + 36, *ch);
    }

    // .text (file 0x400, RVA 0x1000)
    img[0x400..0x404].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    img[0x404..0x408].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    img[0x408] = 0xC3; // ret
    put_u64(&mut img, 0x440, 0x0000_0001_4000_1000); // DIR64 target

    // .rdata Exports at RVA 0x2000 (file 0x600), size 0x100
    put_u32(&mut img, 0x60C, 0x2050); // Name RVA
    put_u32(&mut img, 0x610, 1); // Base = 1
    put_u32(&mut img, 0x614, 2); // NumberOfFunctions = 2
    put_u32(&mut img, 0x618, 2); // NumberOfNames = 2
    put_u32(&mut img, 0x61C, 0x2030); // AddressOfFunctions
    put_u32(&mut img, 0x620, 0x2038); // AddressOfNames
    put_u32(&mut img, 0x624, 0x2040); // AddressOfNameOrdinals
    put_u32(&mut img, 0x630, 0x1000); // EAT[0] -> local RVA
    put_u32(&mut img, 0x634, 0x2080); // EAT[1] -> forwarder inside export dir
    put_u32(&mut img, 0x638, 0x2060); // Names[0] -> "LocalFn"
    put_u32(&mut img, 0x63C, 0x2070); // Names[1] -> "FwdFn"
    put_u16(&mut img, 0x640, 0);
    put_u16(&mut img, 0x642, 1);
    img[0x650..0x659].copy_from_slice(b"seed.dll\0");
    img[0x660..0x668].copy_from_slice(b"LocalFn\0");
    img[0x670..0x676].copy_from_slice(b"FwdFn\0");
    img[0x680..0x691].copy_from_slice(b"ntdll.RtlExitUsr\0");

    // .rdata Imports at RVA 0x2100 (file 0x700)
    put_u32(&mut img, 0x700, 0x2140); // OriginalFirstThunk
    put_u32(&mut img, 0x70C, 0x2160); // Name
    put_u32(&mut img, 0x710, 0x2150); // FirstThunk
    put_u64(&mut img, 0x740, 0x2180); // Hint/Name RVA
    put_u64(&mut img, 0x750, 0x2180);
    img[0x760..0x76D].copy_from_slice(b"kernel32.dll\0");
    put_u16(&mut img, 0x780, 1);
    img[0x782..0x78F].copy_from_slice(b"ExitProcess\0\0");

    // .rdata TLS at RVA 0x2200 (file 0x800)
    put_u64(&mut img, 0x800, 0x0000_0001_4000_2240); // StartAddressOfRawData
    put_u64(&mut img, 0x808, 0x0000_0001_4000_2250); // EndAddressOfRawData
    put_u64(&mut img, 0x810, 0x0000_0001_4000_2260); // AddressOfIndex
    put_u64(&mut img, 0x818, 0x0000_0001_4000_2270); // AddressOfCallBacks
    put_u64(&mut img, 0x870, 0x0000_0001_4000_1000); // callback[0]
    put_u64(&mut img, 0x878, 0); // terminator

    // .rdata .xdata UNWIND_INFO at RVA 0x2300 (file 0x900)
    img[0x900] = 1; // version=1, flags=0
    img[0x901] = 4; // size_of_prolog
    img[0x902] = 1; // count_of_codes = 1 (odd!)
    img[0x903] = 0; // frame_reg/offset
    img[0x904] = 4; // code_offset
    img[0x905] = (4 << 4) | 2; // UWOP_ALLOC_SMALL (2), op_info=4

    // .didat Delay Imports at RVA 0x3000 (file 0xA00)
    put_u32(&mut img, 0xA00, 1); // grAttrs = dlattrRva
    put_u32(&mut img, 0xA04, 0x3080); // szName
    put_u32(&mut img, 0xA08, 0x3040); // phmod
    put_u32(&mut img, 0xA0C, 0x3050); // pIAT
    put_u32(&mut img, 0xA10, 0x3060); // pINT
    put_u64(&mut img, 0xA60, 0x30A0); // INT[0] ByName
    put_u64(&mut img, 0xA68, IMAGE_ORDINAL_FLAG64 | 7); // INT[1] ByOrdinal(7)
    put_u64(&mut img, 0xA70, 0); // terminator
    img[0xA80..0xA8B].copy_from_slice(b"user32.dll\0");
    put_u16(&mut img, 0xAA0, 0);
    img[0xAA2..0xAAE].copy_from_slice(b"MessageBoxA\0");

    // .pdata RUNTIME_FUNCTION at RVA 0x4000 (file 0xC00)
    put_u32(&mut img, 0xC00, 0x1000);
    put_u32(&mut img, 0xC04, 0x1010);
    put_u32(&mut img, 0xC08, 0x2300);

    // .reloc block at RVA 0x5000 (file 0xE00), size 16
    put_u32(&mut img, 0xE00, 0x1000); // page RVA
    put_u32(&mut img, 0xE04, 16); // block size
    put_u16(&mut img, 0xE08, (IMAGE_REL_BASED_DIR64 << 12) | 0x040);
    put_u16(&mut img, 0xE0A, (IMAGE_REL_BASED_HIGHADJ << 12) | 0x050);
    put_u16(&mut img, 0xE0C, 0x1234); // HIGHADJ trailing slot
    put_u16(&mut img, 0xE0E, 0); // ABSOLUTE pad

    img
}

#[test]
fn delay_import_edge_cases_rva_va_huge_rva_and_overlap() {
    // 1. Huge name RVA (0xFFFF_FFF0) is rejected cleanly.
    let mut huge_rva = build_seed_pe64();
    put_u32(&mut huge_rva, 0xA04, 0xFFFF_FFF0);
    assert!(Pe64Image::parse(&huge_rva).is_err());

    // 2. Legacy VA mode (grAttrs = 0) with field below ImageBase is rejected cleanly.
    let mut bad_va = build_seed_pe64();
    put_u32(&mut bad_va, 0xA00, 0); // grAttrs = 0 (VA mode)
    assert!(Pe64Image::parse(&bad_va).is_err());

    // 3. Unterminated descriptor table (missing null descriptor inside dir_size).
    let mut no_term = build_seed_pe64();
    put_u32(&mut no_term, 0xA20, 1);
    put_u32(&mut no_term, 0xA24, 0x3080);
    put_u32(&mut no_term, 0xA2C, 0x3050);
    put_u32(&mut no_term, 0xA30, 0x3060);
    let pe_opt_dd = 0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
    put_u32(&mut no_term, pe_opt_dd + 4, 64);
    assert!(Pe64Image::parse(&no_term).is_err());

    // 4. Strict delay_imports parser on valid mapped seed image succeeds.
    let seed = build_seed_pe64();
    let pe = Pe64Image::parse(&seed).expect("seed PE64 parses");
    let mapped = pe.map_image_buffer(&seed, None).expect("seed maps");
    let descs = delay_imports::parse_delay_imports_from_mapped(&mapped, pe.optional.image_base)
        .expect("mapped delay imports parse");
    assert_eq!(descs.len(), 1);
    assert_eq!(descs[0].dll_name, "user32.dll");
    assert_eq!(descs[0].entries.len(), 2);
}

#[test]
fn export_directory_ordinal_overflow_zero_counts_and_forwarder_cycles() {
    let seed = build_seed_pe64();
    let pe = Pe64Image::parse(&seed).expect("seed parses");

    // 1. Valid forwarder strings (DLL.Symbol and DLL.#Ordinal).
    assert_eq!(
        parse_forwarder_string("KERNEL32.CreateFileW").unwrap(),
        (
            "KERNEL32".to_string(),
            ForwardedSymbol::Name("CreateFileW".to_string())
        )
    );
    assert_eq!(
        parse_forwarder_string("NTDLL.#42").unwrap(),
        ("NTDLL".to_string(), ForwardedSymbol::Ordinal(42))
    );
    assert!(parse_forwarder_string("KERNEL32.#99999").is_err());
    assert!(parse_forwarder_string(".MissingDll").is_err());
    assert!(parse_forwarder_string("MissingSym.").is_err());

    // 2. Forwarder RVA just outside export directory is treated as local RVA.
    assert!(is_forwarded_export_rva(0x2080, 0x2000, 0x100));
    assert!(!is_forwarded_export_rva(0x2100, 0x2000, 0x100));
    assert!(is_forwarded_export_rva(0xFFFF_FFFF, 0xFFFF_FFF0, 0x10));
    assert!(!is_forwarded_export_rva(0x0000_0005, 0xFFFF_FFF0, 0x20));

    // 3. OrdinalBase overflow (u32::MAX with 2 exported slots).
    let mut overflow_ord = seed.clone();
    put_u32(&mut overflow_ord, 0x610, u32::MAX);
    assert!(parse_export_directory(&overflow_ord, &pe).is_err());

    // 4. Zero-count export directory succeeds with empty entries.
    let mut zero_exp = seed.clone();
    put_u32(&mut zero_exp, 0x614, 0);
    put_u32(&mut zero_exp, 0x618, 0);
    let parsed_zero = parse_export_directory(&zero_exp, &pe)
        .expect("zero-count export dir parses")
        .expect("export dir present");
    assert!(parsed_zero.entries.is_empty());

    // 5. Oversized NumberOfFunctions / NumberOfNames rejected cleanly.
    let mut huge_funcs = seed.clone();
    put_u32(&mut huge_funcs, 0x614, (MAX_EXPORT_ENTRIES as u32) + 1);
    assert!(parse_export_directory(&huge_funcs, &pe).is_err());

    // 6. Cyclic forwarder chain terminates immediately with error.
    let dir_a = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "a.dll".to_string(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("Foo".to_string()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "b.dll".to_string(),
                symbol: ForwardedSymbol::Name("Bar".to_string()),
            },
        }],
    };
    let dir_b = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "b.dll".to_string(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("Bar".to_string()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "a.dll".to_string(),
                symbol: ForwardedSymbol::Name("Foo".to_string()),
            },
        }],
    };
    let err = resolve_export_chain(&dir_a, &ForwardedSymbol::Name("Foo".to_string()), |dll| {
        if dll == "b.dll" {
            Some(&dir_b)
        } else if dll == "a.dll" {
            Some(&dir_a)
        } else {
            None
        }
    })
    .unwrap_err();
    assert!(
        err.to_string().contains("cycle"),
        "expected cycle error, got: {err}"
    );
    const {
        assert!(MAX_EXPORT_FORWARD_DEPTH >= 8);
    }
}

#[test]
fn pdata_unwind_chain_cycles_odd_counts_and_truncated_opcodes() {
    // 1. Self-referential UNW_FLAG_CHAININFO rejected.
    let mut buf = vec![0u8; 0x100];
    // UNWIND_INFO at offset 0x20: version=1, flags=CHAININFO (4), codes=0
    buf[0x20] = (0x04 << 3) | 1;
    buf[0x21] = 0;
    buf[0x22] = 0;
    buf[0x23] = 0;
    // Chained RUNTIME_FUNCTION pointing back to 0x20
    put_u32(&mut buf, 0x24, 0x1000);
    put_u32(&mut buf, 0x28, 0x1010);
    put_u32(&mut buf, 0x2C, 0x20);
    assert!(parse_unwind_info(&buf, 0x20).is_err());

    // 2. Two-node circular UNW_FLAG_CHAININFO rejected without hang or stack overflow.
    buf.fill(0);
    buf[0x20] = (0x04 << 3) | 1;
    put_u32(&mut buf, 0x24, 0x1000);
    put_u32(&mut buf, 0x28, 0x1010);
    put_u32(&mut buf, 0x2C, 0x40);
    buf[0x40] = (0x04 << 3) | 1;
    put_u32(&mut buf, 0x44, 0x1010);
    put_u32(&mut buf, 0x48, 0x1020);
    put_u32(&mut buf, 0x4C, 0x20);
    let rf = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1010,
        unwind_info_rva: 0x20,
    };
    assert!(resolve_unwind_chain(&buf, rf).is_err());

    // 3. Odd unwind code count (count = 3) pads to 4-byte boundary before chained RF.
    buf.fill(0);
    buf[0x20] = (0x04 << 3) | 1;
    buf[0x22] = 3; // 3 codes = 6 bytes, padded to 8 -> chained RF at 0x2C
    buf[0x24] = 1;
    buf[0x25] = 0; // UWOP_PUSH_NONVOL
    buf[0x26] = 2;
    buf[0x27] = 0; // UWOP_PUSH_NONVOL
    buf[0x28] = 3;
    buf[0x29] = 0; // UWOP_PUSH_NONVOL
    put_u32(&mut buf, 0x2C, 0x1000);
    put_u32(&mut buf, 0x30, 0x1010);
    put_u32(&mut buf, 0x34, 0x60);
    buf[0x60] = 1; // leaf UNWIND_INFO
    let chain = resolve_unwind_chain(&buf, rf).expect("valid odd-count chain resolves");
    assert_eq!(chain.len(), 2);

    // 4. Truncated multi-slot opcodes rejected cleanly.
    // UWOP_ALLOC_LARGE (op=1, op_info=0 needs 2 slots) with count=1.
    let alloc_large_0 = [1u8, 0, 1, 0, 0, 1];
    assert!(parse_unwind_info(&alloc_large_0, 0).is_err());
    // UWOP_ALLOC_LARGE (op=1, op_info=1 needs 3 slots) with count=2.
    let alloc_large_1 = [1u8, 0, 2, 0, 0, (1 << 4) | 1, 0, 0];
    assert!(parse_unwind_info(&alloc_large_1, 0).is_err());
    // UWOP_SAVE_NONVOL_FAR (op=5 needs 3 slots) with count=2.
    let save_nonvol_far = [1u8, 0, 2, 0, 0, 5, 0, 0];
    assert!(parse_unwind_info(&save_nonvol_far, 0).is_err());
    // UWOP_SAVE_XMM128_FAR (op=9 needs 3 slots) with count=2.
    let save_xmm128_far = [1u8, 0, 2, 0, 0, 9, 0, 0];
    assert!(parse_unwind_info(&save_xmm128_far, 0).is_err());
}

#[test]
fn reloc_zero_block_size_highadj_and_dir64_page_boundary() {
    // 1. Zero SizeOfBlock with non-zero VirtualAddress must fail cleanly (no infinite loop).
    let mut zero_block = build_seed_pe64();
    put_u32(&mut zero_block, 0xE00, 0x1000);
    put_u32(&mut zero_block, 0xE04, 0);
    let pe = Pe64Image::parse(&zero_block).expect("header parses");
    assert!(parse_base_relocations(&zero_block, &pe).is_err());

    // 2. Truncated IMAGE_REL_BASED_HIGHADJ (missing trailing parameter slot) rejected.
    let mut trunc_highadj = build_seed_pe64();
    put_u32(&mut trunc_highadj, 0xE04, 10); // 1 slot only
    put_u16(
        &mut trunc_highadj,
        0xE08,
        (IMAGE_REL_BASED_HIGHADJ << 12) | 0x010,
    );
    let pe2 = Pe64Image::parse(&trunc_highadj).expect("header parses");
    assert!(parse_base_relocations(&trunc_highadj, &pe2).is_err());

    // 3. DIR64 crossing a 4 KiB page boundary inside the image succeeds; past end fails.
    let mut mapped = vec![0u8; 0x3000];
    put_u64(&mut mapped, 0x1FFC, 0x0000_0001_4000_0000);
    let table_ok = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0x1000,
            block_size: 10,
            entries: vec![BaseRelocationEntry {
                kind: RelocationType::Dir64,
                offset: 0x0FFC,
                rva: 0x1FFC,
            }],
        }],
        total_entries: 1,
    };
    let report = apply_base_relocations(
        &mut mapped,
        &table_ok,
        0x0000_0001_4000_0000,
        0x0000_0001_4010_0000,
        None,
    )
    .expect("cross-page DIR64 inside image applies cleanly");
    assert_eq!(report.dir64_count, 1);
    assert_eq!(
        u64::from_le_bytes(mapped[0x1FFC..0x2004].try_into().unwrap()),
        0x0000_0001_4010_0000
    );

    let table_oob = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0x2000,
            block_size: 10,
            entries: vec![BaseRelocationEntry {
                kind: RelocationType::Dir64,
                offset: 0x0FFC,
                rva: 0x2FFC,
            }],
        }],
        total_entries: 1,
    };
    assert!(apply_base_relocations(
        &mut mapped,
        &table_oob,
        0x0000_0001_4000_0000,
        0x0000_0001_4010_0000,
        None
    )
    .is_err());
}

#[test]
fn pe64_adversarial_5000_deterministic_fuzz() {
    let start = Instant::now();
    let seed = build_seed_pe64();
    let mut rng = SplitMix64::new(0xE666_F022_5000_CAFE);

    for case_idx in 0..5_000usize {
        let mut mutated = seed.clone();
        let mode = case_idx % 8;

        match mode {
            0 => {
                // Random byte flips across headers/directories/sections
                let flips = 1 + rng.next_usize(10);
                for _ in 0..flips {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] ^= (rng.next_u32() as u8).max(1);
                }
            }
            1 => {
                // Delay-import directory mutations (.didat + DD[13])
                let dd_delay = 0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
                let sub = rng.next_usize(4);
                if sub == 0 {
                    put_u32(&mut mutated, 0xA00, rng.next_u32());
                } else if sub == 1 {
                    put_u32(&mut mutated, 0xA04, rng.next_u32());
                } else if sub == 2 {
                    put_u32(&mut mutated, dd_delay + 4, rng.next_u32() & 0x1FFF);
                } else {
                    let off = 0xA00 + rng.next_usize(0x100);
                    mutated[off] = rng.next_u32() as u8;
                }
            }
            2 => {
                // Export directory & forwarder mutations
                let sub = rng.next_usize(4);
                if sub == 0 {
                    put_u32(&mut mutated, 0x610, rng.next_u32()); // OrdinalBase
                } else if sub == 1 {
                    put_u32(&mut mutated, 0x614, rng.next_u32()); // NumberOfFunctions
                } else if sub == 2 {
                    put_u32(&mut mutated, 0x618, rng.next_u32()); // NumberOfNames
                } else {
                    let off = 0x600 + rng.next_usize(0x100);
                    mutated[off] = rng.next_u32() as u8;
                }
            }
            3 => {
                // .pdata / .xdata UNWIND_INFO mutations
                let sub = rng.next_usize(3);
                if sub == 0 {
                    let off = 0x900 + rng.next_usize(0x40);
                    mutated[off] = rng.next_u32() as u8;
                } else if sub == 1 {
                    put_u32(&mut mutated, 0xC00 + rng.next_usize(3) * 4, rng.next_u32());
                } else {
                    mutated[0x900] = ((rng.next_u32() as u8) & 0xF8) | 1;
                    mutated[0x902] = (rng.next_u32() as u8) & 0x0F;
                }
            }
            4 => {
                // .reloc block & entry mutations
                let sub = rng.next_usize(3);
                if sub == 0 {
                    put_u32(&mut mutated, 0xE04, rng.next_u32() & 0x3FF);
                } else if sub == 1 {
                    put_u32(&mut mutated, 0xE00, rng.next_u32());
                } else {
                    put_u16(
                        &mut mutated,
                        0xE08 + rng.next_usize(4) * 2,
                        rng.next_u32() as u16,
                    );
                }
            }
            5 => {
                // TLS directory mutations
                let off = 0x800 + rng.next_usize(0x80);
                mutated[off] = rng.next_u32() as u8;
            }
            6 => {
                // Truncation fuzzing
                let new_len = rng.next_usize(mutated.len());
                mutated.truncate(new_len);
            }
            _ => {
                // DataDirectory RVA/size fuzzing
                let idx = rng.next_usize(16);
                let dd_off = 0x80 + 4 + 20 + 112 + idx * 8;
                if rng.next_usize(2) == 0 {
                    put_u32(&mut mutated, dd_off, rng.next_u32());
                } else {
                    put_u32(&mut mutated, dd_off + 4, rng.next_u32());
                }
            }
        }

        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(pe) = Pe64Image::parse(&mutated) {
                let _ = parse_export_directory(&mutated, &pe);
                let _ = delay_imports::parse_delay_imports(&pe, &mutated);
                let _ = parse_tls_directory(&mutated, &pe);
                let _ = parse_runtime_functions(&mutated, &pe);
                let _ = scan_pdata_amd_isa(&mutated, &pe, None);

                if let Ok(relocs) = parse_base_relocations(&mutated, &pe) {
                    if pe.optional.size_of_image <= 0x20_000 {
                        if let Ok(mut mapped) = pe.map_image_buffer(&mutated, None) {
                            let _ = apply_base_relocations(
                                &mut mapped,
                                &relocs,
                                pe.optional.image_base,
                                pe.optional.image_base.wrapping_add(0x10_0000),
                                None,
                            );
                            let _ = delay_imports::parse_delay_imports_from_mapped(
                                &mapped,
                                pe.optional.image_base,
                            );
                            if let Some(exp) = pe.export_directory() {
                                let _ = parse_export_directory_from_mapped(
                                    &mapped,
                                    exp.virtual_address,
                                    exp.size,
                                );
                            }
                            if let Ok(rfs) = parse_runtime_functions(&mutated, &pe) {
                                for rf in rfs.iter().take(4) {
                                    let _ = resolve_unwind_info(&mapped, *rf);
                                    let _ = resolve_unwind_chain(&mapped, *rf);
                                }
                            }
                        }
                    }
                }
            }
            if mutated.len() > 0x920 {
                let _ = parse_unwind_info(&mutated, 0x900);
            }
        }));

        assert!(
            res.is_ok(),
            "panic during entry666 fuzz case {case_idx} (mode={mode})"
        );
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "5,000-case fuzz suite took {elapsed:?} (budget: 5s)"
    );
}
