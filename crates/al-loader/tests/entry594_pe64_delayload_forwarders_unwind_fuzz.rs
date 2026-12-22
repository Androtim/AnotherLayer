#![forbid(unsafe_code)]
//! Entry #594: Targeted PE64/DLL edge-case regressions and a deterministic 2,000-case
//! adversarial fuzz suite covering delay-load imports, export forwarder chains,
//! base relocations, TLS callbacks, and `.pdata` / `UNWIND_INFO` / x86-64 decoding.

use al_loader::debug_exports::{
    is_forwarded_export_rva, parse_export_directory, parse_forwarder_string, resolve_export_chain,
    ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol,
};
use al_loader::delay_import::{
    find_delay_import_slot, patch_delay_slot_in_image, DelayImportDescriptor,
};
use al_loader::delay_imports;
use al_loader::pdata_isa::{
    parse_runtime_functions, parse_unwind_info, resolve_unwind_chain, resolve_unwind_info,
    scan_code_buffer_amd_isa, scan_pdata_amd_isa, RuntimeFunction,
};
use al_loader::reloc::{apply_base_relocations, parse_base_relocations};
use al_loader::tls::parse_tls_directory;
use al_loader::{
    ImportSymbol, Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64,
};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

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

/// Builds a compact PE32+ image containing all six directories under audit:
/// Export (with forwarder), Import, Delay-Import, Exception (`.pdata`/`.xdata`),
/// BaseReloc (`.reloc`), and TLS (with template + callback array).
fn build_full_audit_pe64() -> Vec<u8> {
    // Layout:
    // - Headers: 0x000..0x400
    // - .text  : RVA 0x1000, Raw 0x400, Size 0x200
    // - .rdata : RVA 0x2000, Raw 0x600, Size 0x400 (exports, imports, tls, xdata)
    // - .didat : RVA 0x3000, Raw 0xA00, Size 0x200 (delay imports)
    // - .pdata : RVA 0x4000, Raw 0xC00, Size 0x200
    // - .reloc : RVA 0x5000, Raw 0xE00, Size 0x200
    let mut img = vec![0u8; 0x1000];

    put_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    put_u32(&mut img, 0x3C, e_lfanew as u32);
    put_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    put_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    put_u16(&mut img, coff + 2, 5); // 5 sections
    put_u16(&mut img, coff + 16, 240);
    put_u16(&mut img, coff + 18, 0x2022); // DLL + executable

    let opt = coff + 20;
    put_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    put_u32(&mut img, opt + 16, 0x1000);
    put_u64(&mut img, opt + 24, 0x0000_0001_4000_0000);
    put_u32(&mut img, opt + 32, 0x1000);
    put_u32(&mut img, opt + 36, 0x200);
    put_u32(&mut img, opt + 56, 0x6000); // SizeOfImage
    put_u32(&mut img, opt + 60, 0x400);
    put_u16(&mut img, opt + 68, 3);
    put_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    // [0] Export directory at RVA 0x2000, size 0x100
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, 0x2000);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4, 0x100);
    // [1] Import directory at RVA 0x2100, size 40
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2100);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    // [3] Exception directory at RVA 0x4000, size 12
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x4000);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
    // [5] Base relocation directory at RVA 0x5000, size 16
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x5000);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    // [9] TLS directory at RVA 0x2200, size 40
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2200);
    put_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    // [13] Delay import directory at RVA 0x3000, size 64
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
    for (i, (name, vsize, va, rsize, ptr, chars)) in specs.iter().enumerate() {
        let s = sec + i * 40;
        img[s..s + 8].copy_from_slice(name);
        put_u32(&mut img, s + 8, *vsize);
        put_u32(&mut img, s + 12, *va);
        put_u32(&mut img, s + 16, *rsize);
        put_u32(&mut img, s + 20, *ptr);
        put_u32(&mut img, s + 36, *chars);
    }

    // .text (raw 0x400, RVA 0x1000)
    img[0x400..0x408].copy_from_slice(&[0x48, 0x89, 0xC8, 0x0F, 0x01, 0xFC, 0xC3, 0xCC]);
    put_u64(&mut img, 0x440, 0x0000_0001_4000_2250);
    put_u32(&mut img, 0x450, 0x4000_2250);

    // .rdata Export Directory at RVA 0x2000 (raw 0x600), size 0x100
    put_u32(&mut img, 0x600 + 12, 0x2060); // Name RVA
    put_u32(&mut img, 0x600 + 16, 10); // Base ordinal
    put_u32(&mut img, 0x600 + 20, 2); // NumberOfFunctions
    put_u32(&mut img, 0x600 + 24, 2); // NumberOfNames
    put_u32(&mut img, 0x600 + 28, 0x2030); // AddressOfFunctions
    put_u32(&mut img, 0x600 + 32, 0x2038); // AddressOfNames
    put_u32(&mut img, 0x600 + 36, 0x2040); // AddressOfNameOrdinals
                                           // EAT: [0] = local 0x1000, [1] = forwarder at 0x2080 (inside [0x2000, 0x2100))
    put_u32(&mut img, 0x630, 0x1000);
    put_u32(&mut img, 0x634, 0x2080);
    // Names: [0] -> 0x2070 ("LocalFn"), [1] -> 0x2078 ("FwdFn")
    put_u32(&mut img, 0x638, 0x2070);
    put_u32(&mut img, 0x63C, 0x2078);
    // Ordinals: [0] = 0, [1] = 1
    put_u16(&mut img, 0x640, 0);
    put_u16(&mut img, 0x642, 1);
    let mod_name = b"audit.dll\0";
    img[0x660..0x660 + mod_name.len()].copy_from_slice(mod_name);
    let fn0 = b"LocalFn\0";
    img[0x670..0x670 + fn0.len()].copy_from_slice(fn0);
    let fn1 = b"FwdFn\0";
    img[0x678..0x678 + fn1.len()].copy_from_slice(fn1);
    let fwd = b"KERNEL32.#42\0";
    img[0x680..0x680 + fwd.len()].copy_from_slice(fwd);

    // .rdata Import Directory at RVA 0x2100 (raw 0x700)
    put_u32(&mut img, 0x700, 0x2140);
    put_u32(&mut img, 0x700 + 12, 0x2160);
    put_u32(&mut img, 0x700 + 16, 0x2150);
    put_u64(&mut img, 0x740, 0x2180);
    put_u64(&mut img, 0x748, 0);
    let k32 = b"KERNEL32.dll\0";
    img[0x760..0x760 + k32.len()].copy_from_slice(k32);
    put_u16(&mut img, 0x780, 1);
    let sym = b"TlsAlloc\0";
    img[0x782..0x782 + sym.len()].copy_from_slice(sym);

    // .rdata TLS Directory at RVA 0x2200 (raw 0x800)
    put_u64(&mut img, 0x800, 0x0000_0001_4000_2250);
    put_u64(&mut img, 0x808, 0x0000_0001_4000_2260);
    put_u64(&mut img, 0x810, 0x0000_0001_4000_2240);
    put_u64(&mut img, 0x818, 0x0000_0001_4000_2270);
    put_u32(&mut img, 0x820, 16);
    put_u32(&mut img, 0x824, 0x0050_0000);
    img[0x850..0x860].copy_from_slice(b"AL_AUDIT_TLS0001");
    put_u64(&mut img, 0x870, 0x0000_0001_4000_1000);
    put_u64(&mut img, 0x878, 0);

    // .rdata UNWIND_INFO at RVA 0x2300 (raw 0x900)
    img[0x900..0x908].copy_from_slice(&[0x01, 0x04, 0x02, 0x00, 0x04, 0x12, 0x01, 0x50]);

    // .didat Delay Import Directory at RVA 0x3000 (raw 0xA00)
    put_u32(&mut img, 0xA00, 1); // grAttrs = RVA mode
    put_u32(&mut img, 0xA04, 0x30C0); // szName
    put_u32(&mut img, 0xA08, 0x3060); // phmod
    put_u32(&mut img, 0xA0C, 0x3080); // pIAT
    put_u32(&mut img, 0xA10, 0x30A0); // pINT
    put_u64(&mut img, 0xA80, 0x0000_0001_4000_1000);
    put_u64(&mut img, 0xAA0, 0x3100);
    put_u64(&mut img, 0xAA8, IMAGE_ORDINAL_FLAG64 | 77);
    put_u64(&mut img, 0xAB0, 0);
    let ddll = b"delaytarget.dll\0";
    img[0xAC0..0xAC0 + ddll.len()].copy_from_slice(ddll);
    put_u16(&mut img, 0xB00, 3);
    let dsym = b"DelayedFn\0";
    img[0xB02..0xB02 + dsym.len()].copy_from_slice(dsym);

    // .pdata at RVA 0x4000 (raw 0xC00)
    put_u32(&mut img, 0xC00, 0x1000);
    put_u32(&mut img, 0xC04, 0x1007);
    put_u32(&mut img, 0xC08, 0x2300);

    // .reloc at RVA 0x5000 (raw 0xE00)
    put_u32(&mut img, 0xE00, 0x1000);
    put_u32(&mut img, 0xE04, 16);
    put_u16(&mut img, 0xE08, (10u16 << 12) | 0x040); // DIR64
    put_u16(&mut img, 0xE0A, (3u16 << 12) | 0x050); // HIGHLOW
    put_u16(&mut img, 0xE0C, 0); // ABSOLUTE
    put_u16(&mut img, 0xE0E, 0); // ABSOLUTE

    img
}

#[test]
fn patch_delay_slot_is_atomic_when_hmod_slot_is_out_of_bounds() {
    let mut mapped = vec![0u8; 0x100];
    let sentinel = 0xDEAD_BEEF_CAFE_BABEu64;
    put_u64(&mut mapped, 0x20, sentinel);

    let desc = DelayImportDescriptor {
        attributes: 1,
        uses_rva: true,
        dll_name: "late.dll".to_string(),
        canonical_dll_name: "late.dll".to_string(),
        module_handle_rva: 0x0FF8, // out of bounds for 0x100-byte buffer
        iat_rva: 0x20,
        int_rva: 0x40,
        bound_iat_rva: 0,
        unload_iat_rva: 0,
        timestamp: 0,
        symbols: vec![ImportSymbol::ByOrdinal(5)],
    };

    let err = patch_delay_slot_in_image(
        &mut mapped,
        &desc,
        0,
        &desc.symbols[0],
        0x7FFE_0001_0000,
        0x7FFE_0001_1234,
    );
    assert!(err.is_err());

    // IAT slot must remain untouched when `phmod` validation fails.
    let after = u64::from_le_bytes(mapped[0x20..0x28].try_into().unwrap());
    assert_eq!(after, sentinel);
}

#[test]
fn delay_import_slot_lookup_rejects_unaligned_and_missing_iat() {
    let desc_zero_iat = DelayImportDescriptor {
        attributes: 1,
        uses_rva: true,
        dll_name: "noiat.dll".to_string(),
        canonical_dll_name: "noiat.dll".to_string(),
        module_handle_rva: 0,
        iat_rva: 0,
        int_rva: 0x2000,
        bound_iat_rva: 0,
        unload_iat_rva: 0,
        timestamp: 0,
        symbols: vec![ImportSymbol::ByOrdinal(1)],
    };
    let desc_valid = DelayImportDescriptor {
        attributes: 1,
        uses_rva: true,
        dll_name: "ok.dll".to_string(),
        canonical_dll_name: "ok.dll".to_string(),
        module_handle_rva: 0,
        iat_rva: 0x3000,
        int_rva: 0x3020,
        bound_iat_rva: 0,
        unload_iat_rva: 0,
        timestamp: 0,
        symbols: vec![ImportSymbol::ByOrdinal(10), ImportSymbol::ByOrdinal(11)],
    };
    let list = [desc_zero_iat, desc_valid];

    assert!(find_delay_import_slot(&list, 0).is_none());
    assert!(find_delay_import_slot(&list, 0x3004).is_none()); // unaligned
    assert!(find_delay_import_slot(&list, 0x3010).is_none()); // past last slot
    let (_, idx, sym) = find_delay_import_slot(&list, 0x3008).expect("slot 1 matches");
    assert_eq!(idx, 1);
    assert_eq!(*sym, ImportSymbol::ByOrdinal(11));
}

#[test]
fn export_forwarder_bounds_ordinal_overflow_and_cycles() {
    // Overflow safety on u32::MAX boundary.
    assert!(is_forwarded_export_rva(u32::MAX, u32::MAX - 4, 16));
    assert!(!is_forwarded_export_rva(u32::MAX, 0x2000, 0x100));
    assert!(!is_forwarded_export_rva(0x2000, 0, 0x100));

    // Dotted DLL name forwarders split on the rightmost dot.
    let (dll, sym) = parse_forwarder_string("my.mod.v2.dll.TargetSym").expect("dotted forwarder");
    assert_eq!(dll, "my.mod.v2.dll");
    assert_eq!(sym, ForwardedSymbol::Name("TargetSym".to_string()));

    let (dll_ord, sym_ord) = parse_forwarder_string("KERNEL32.#42").expect("ordinal forwarder");
    assert_eq!(dll_ord, "KERNEL32");
    assert_eq!(sym_ord, ForwardedSymbol::Ordinal(42));

    assert!(parse_forwarder_string("KERNEL32.#70000").is_err());
    assert!(parse_forwarder_string("KERNEL32.#").is_err());
    assert!(parse_forwarder_string(".Symbol").is_err());
    assert!(parse_forwarder_string("KERNEL32.").is_err());

    // 2-hop cycle A -> B -> A must be rejected immediately.
    let mut modules = BTreeMap::new();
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
            name: Some("Spin".to_string()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "b.dll".to_string(),
                symbol: ForwardedSymbol::Name("Spin".to_string()),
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
            name: Some("Spin".to_string()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "a.dll".to_string(),
                symbol: ForwardedSymbol::Name("Spin".to_string()),
            },
        }],
    };
    modules.insert("a.dll", dir_a);
    modules.insert("b.dll", dir_b);

    let root = modules.get("a.dll").unwrap();
    let err = resolve_export_chain(root, &ForwardedSymbol::Name("Spin".to_string()), |name| {
        modules.get(name)
    });
    assert!(err.is_err());
}

#[test]
fn indirect_runtime_function_rejects_inverted_bounds_and_chaininfo_cycles() {
    let mut buf = vec![0u8; 0x80];

    // Indirect RUNTIME_FUNCTION at 0x10 with end_rva < begin_rva must be rejected.
    put_u32(&mut buf, 0x10, 0x2000); // begin_rva
    put_u32(&mut buf, 0x14, 0x1000); // end_rva < begin_rva
    put_u32(&mut buf, 0x18, 0x40); // unwind_info_rva
    buf[0x40..0x44].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);

    let bad_indirect = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1020,
        unwind_info_rva: 0x10 | 1,
    };
    assert!(resolve_unwind_info(&buf, bad_indirect).is_err());

    // 2-hop UNW_FLAG_CHAININFO cycle: 0x20 -> 0x40 -> 0x20.
    // Flags = 4 (CHAININFO) -> byte 0 = (4 << 3) | 1 = 0x21.
    buf[0x20..0x24].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
    put_u32(&mut buf, 0x24, 0x1000);
    put_u32(&mut buf, 0x28, 0x1020);
    put_u32(&mut buf, 0x2C, 0x40);

    buf[0x40..0x44].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
    put_u32(&mut buf, 0x44, 0x1020);
    put_u32(&mut buf, 0x48, 0x1040);
    put_u32(&mut buf, 0x4C, 0x20);

    let rf = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1020,
        unwind_info_rva: 0x20,
    };
    assert!(resolve_unwind_chain(&buf, rf).is_err());

    // UWOP_ALLOC_LARGE (op=1, info=1 -> 3 slots) + UWOP_SAVE_XMM128 (op=8 -> 2 slots) + UWOP_PUSH_NONVOL (op=0 -> 1 slot).
    let mut xdata = vec![0u8; 20];
    xdata[0..4].copy_from_slice(&[0x01, 0x10, 0x06, 0x00]);
    xdata[4..10].copy_from_slice(&[0x0C, 0x11, 0x00, 0x10, 0x00, 0x00]); // ALLOC_LARGE far (0x1000)
    xdata[10..14].copy_from_slice(&[0x06, 0x68, 0x04, 0x00]); // SAVE_XMM128 xmm6
    xdata[14..16].copy_from_slice(&[0x01, 0x50]); // PUSH_NONVOL rbp
    let parsed = parse_unwind_info(&xdata, 0).expect("valid multi-slot UNWIND_INFO");
    assert_eq!(parsed.unwind_codes.len(), 3);
    assert_eq!(parsed.unwind_codes[0].operand, 0x1000);
    assert_eq!(parsed.unwind_codes[1].unwind_op, 8);
    assert_eq!(parsed.unwind_codes[2].unwind_op, 0);

    // UWOP_SET_FPREG (op=3) without frame_register must fail.
    let bad_fpreg: [u8; 8] = [0x01, 0x04, 0x01, 0x00, 0x04, 0x03, 0x00, 0x00];
    assert!(parse_unwind_info(&bad_fpreg, 0).is_err());
}

#[test]
fn full_audit_pe64_baseline_parses_all_directories_cleanly() {
    let bytes = build_full_audit_pe64();
    let pe = Pe64Image::parse(&bytes).expect("baseline PE64 parses");
    assert_eq!(pe.delay_imports.len(), 1);
    assert_eq!(pe.delay_imports[0].symbols.len(), 2);

    let strict_delay = delay_imports::parse_delay_imports(&pe, &bytes).expect("strict delay");
    assert_eq!(strict_delay.len(), 1);
    assert_eq!(strict_delay[0].entries.len(), 2);

    let exports = parse_export_directory(&bytes, &pe)
        .expect("exports parse")
        .expect("exports present");
    assert_eq!(exports.entries.len(), 2);
    assert!(exports.find_by_name("FwdFn").unwrap().is_forwarded());

    let relocs = parse_base_relocations(&bytes, &pe).expect("relocs parse");
    assert_eq!(relocs.total_entries, 4);

    let tls = parse_tls_directory(&bytes, &pe)
        .expect("tls parse")
        .expect("tls present");
    assert_eq!(tls.callback_rvas, vec![0x1000]);

    let pdata = parse_runtime_functions(&bytes, &pe).expect("pdata parse");
    assert_eq!(pdata.len(), 1);
    let scan = scan_pdata_amd_isa(&bytes, &pe, None).expect("pdata scan");
    assert_eq!(scan.detected_sites.len(), 1);

    let mut mapped = pe.map_image_buffer(&bytes, None).expect("map image");
    let report = apply_base_relocations(
        &mut mapped,
        &relocs,
        pe.optional.image_base,
        pe.optional.image_base + 0x10_0000,
        None,
    )
    .expect("reloc apply");
    assert_eq!(report.applied_total, 4);
}

#[test]
fn adversarial_pe64_fuzz_2000_cases_zero_panics() {
    let seed_pe = build_full_audit_pe64();
    let mut rng = SplitMix64::new(0x594A_10AD_E594_0594);

    let dir_offsets = [
        0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_EXPORT * 8,
        0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
        0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_TLS * 8,
        0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
    ];

    for case_idx in 0..2000usize {
        let mut buf = seed_pe.clone();
        match case_idx % 5 {
            0 => {
                // Random byte mutations across headers and directory payloads.
                let flips = 1 + rng.next_usize(12);
                for _ in 0..flips {
                    let pos = rng.next_usize(buf.len());
                    buf[pos] ^= (rng.next_u32() as u8).max(1);
                }
            }
            1 => {
                // Aggressive truncation at arbitrary offsets.
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
            2 => {
                // Boundary/overflow RVAs and sizes in data directories.
                let dd = dir_offsets[rng.next_usize(dir_offsets.len())];
                let bad_vals = [0u32, 1, 0xFFFF, 0x7FFF_FFFF, 0xFFFF_FFF0, u32::MAX];
                let rva = bad_vals[rng.next_usize(bad_vals.len())];
                let size = bad_vals[rng.next_usize(bad_vals.len())];
                put_u32(&mut buf, dd, rva);
                put_u32(&mut buf, dd + 4, size);
            }
            3 => {
                // Mutate export forwarders, delay descriptors, TLS, .pdata, or .reloc directly.
                let regions = [0x600usize, 0x700, 0x800, 0x900, 0xA00, 0xC00, 0xE00];
                let base = regions[rng.next_usize(regions.len())];
                let count = 1 + rng.next_usize(16);
                for _ in 0..count {
                    let pos = base + rng.next_usize(0x100);
                    if pos < buf.len() {
                        buf[pos] = rng.next_u32() as u8;
                    }
                }
            }
            _ => {
                // Corrupt x86-64 code bytes and UNWIND_INFO opcodes.
                for byte in &mut buf[0x400..0x420] {
                    *byte = rng.next_u32() as u8;
                }
                for byte in &mut buf[0x900..0x918] {
                    *byte = rng.next_u32() as u8;
                }
            }
        }

        let res = catch_unwind(AssertUnwindSafe(|| {
            if buf.len() >= 16 {
                let _ = scan_code_buffer_amd_isa(&buf[..buf.len().min(64)], 0x1000);
            }
            let _ = parse_unwind_info(&buf, rng.next_usize(buf.len().saturating_add(1)));

            if let Ok(pe) = Pe64Image::parse(&buf) {
                let _ = parse_export_directory(&buf, &pe);
                let _ = delay_imports::parse_delay_imports(&pe, &buf);
                let _ = parse_tls_directory(&buf, &pe);
                let _ = scan_pdata_amd_isa(&buf, &pe, None);
                if let Ok(rfs) = parse_runtime_functions(&buf, &pe) {
                    if let Some(first) = rfs.first().copied() {
                        let _ = resolve_unwind_chain(&buf, first);
                    }
                }
                if let Ok(relocs) = parse_base_relocations(&buf, &pe) {
                    if let Ok(mut mapped) = pe.map_image_buffer(&buf, None) {
                        let _ = apply_base_relocations(
                            &mut mapped,
                            &relocs,
                            pe.optional.image_base,
                            pe.optional.image_base.wrapping_add(0x10_0000),
                            None,
                        );
                    }
                }
            }
        }));
        assert!(
            res.is_ok(),
            "fuzz case {case_idx} panicked on adversarial PE64 input"
        );
    }
}
