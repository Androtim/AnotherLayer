//! Entry #618: Deep verification & hardening tests for `al-loader`:
//! - TLS Directory (`IMAGE_TLS_DIRECTORY64`): multiple callbacks, zero-terminated list,
//!   truncated/out-of-bounds callback lists, `AddressOfIndex`, template sizing & zero-fill,
//!   and post-relocation high-VA parsing.
//! - Export Forwarding & Ordinal Resolution: `DLLName.FuncName`, `DLLName.#Ordinal`,
//!   malformed forwarders (missing dot, non-ASCII, unterminated, control chars),
//!   ordinal base bias edge cases, and cyclic/excessive forwarder chains.
//! - High-VA (>4 GiB) Base Relocations: `DIR64`, `HIGHLOW`, `ABSOLUTE`, unknown types,
//!   negative delta, unaligned `DIR64`, and out-of-bounds/overflow rejection.
//! - PE Resource Directory (`.rsrc`): 3-level `Type -> Name/ID -> Language` trees with
//!   string-named entries, cyclic subdirectory offset rejection at every level, depth-cap
//!   rejection, and out-of-bounds data entry rejection.

use al_core::ErrorKind;
use al_loader::reloc::{
    BaseRelocationBlock, BaseRelocationEntry, BaseRelocationTable, RelocationType,
    IMAGE_REL_BASED_ABSOLUTE, IMAGE_REL_BASED_DIR64, IMAGE_REL_BASED_HIGHADJ,
    IMAGE_REL_BASED_HIGHLOW,
};
use al_loader::resources::{
    find_resource_data, list_resources, ResourceId, IMAGE_RESOURCE_DATA_IS_DIRECTORY,
    IMAGE_RESOURCE_NAME_IS_STRING, LANG_EN_US, LANG_NEUTRAL, RT_RCDATA,
};
use al_loader::{
    apply_base_relocations, is_forwarded_export_rva, parse_base_relocations,
    parse_export_directory, parse_forwarder_string, parse_static_tls, parse_static_tls_from_mapped,
    parse_tls_directory, resolve_export_chain, ExportDirectory, ExportEntry, ExportTarget,
    ForwardedSymbol, Pe64Image, TlsSlotManager, IMAGE_DIRECTORY_ENTRY_BASERELOC,
    IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_WRITE,
};
use std::collections::BTreeMap;

fn w16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn w32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn w64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

struct SecSpec<'a> {
    name: &'a [u8],
    vsize: u32,
    vaddr: u32,
    raw_size: u32,
    raw_ptr: u32,
    chars: u32,
}

fn write_section_header(buf: &mut [u8], off: usize, spec: &SecSpec<'_>) {
    let n = spec.name.len().min(8);
    buf[off..off + n].copy_from_slice(&spec.name[..n]);
    w32(buf, off + 8, spec.vsize);
    w32(buf, off + 12, spec.vaddr);
    w32(buf, off + 16, spec.raw_size);
    w32(buf, off + 20, spec.raw_ptr);
    w32(buf, off + 36, spec.chars);
}

/// Builds a minimal valid PE64 image with `.text` (RVA 0x1000, raw 0x400, len 0x200)
/// and `.rdata` (RVA 0x2000, raw 0x600, len 0x200..0x2400).
fn build_pe64_skeleton(image_base: u64, rdata_size: usize) -> Vec<u8> {
    let rdata_raw_len = rdata_size.max(0x200).div_ceil(0x200) * 0x200;
    let rdata_va = 0x2000u32;
    let rdata_raw_ptr = 0x600u32;
    let size_of_image = rdata_va + ((rdata_raw_len as u32).div_ceil(0x1000) * 0x1000);
    let mut img = vec![0u8; rdata_raw_ptr as usize + rdata_raw_len];

    w16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    w32(&mut img, 0x3C, e_lfanew as u32);
    w32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    w16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    w16(&mut img, coff + 2, 2); // .text + .rdata
    w16(&mut img, coff + 16, 240);
    w16(&mut img, coff + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    let opt = coff + 20;
    w16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    w32(&mut img, opt + 16, 0x1000); // entry point
    w64(&mut img, opt + 24, image_base);
    w32(&mut img, opt + 32, 0x1000); // section alignment
    w32(&mut img, opt + 36, 0x200); // file alignment
    w32(&mut img, opt + 56, size_of_image);
    w32(&mut img, opt + 60, 0x400); // size of headers
    w16(&mut img, opt + 68, 3); // CONSOLE
    w32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

    let sec = opt + 240;
    write_section_header(
        &mut img,
        sec,
        &SecSpec {
            name: b".text",
            vsize: 0x200,
            vaddr: 0x1000,
            raw_size: 0x200,
            raw_ptr: 0x400,
            chars: IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
        },
    );
    write_section_header(
        &mut img,
        sec + 40,
        &SecSpec {
            name: b".rdata",
            vsize: rdata_raw_len as u32,
            vaddr: rdata_va,
            raw_size: rdata_raw_len as u32,
            raw_ptr: rdata_raw_ptr,
            chars: IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        },
    );

    img
}

fn set_data_dir(img: &mut [u8], index: usize, rva: u32, size: u32) {
    let dd_off = 0x80 + 4 + 20 + 112 + index * 8;
    w32(img, dd_off, rva);
    w32(img, dd_off + 4, size);
}

#[test]
fn tls_multiple_callbacks_template_sizing_and_high_va_mapped() {
    let base = 0x0000_0001_4000_0000u64;
    let mut img = build_pe64_skeleton(base, 0x400);
    // Layout inside .rdata (RVA 0x2000, raw 0x600):
    // 0x2000: IMAGE_TLS_DIRECTORY64 (40 bytes)
    // 0x2040: raw TLS template (20 bytes)
    // 0x2080: AddressOfIndex (u32)
    // 0x20A0: callbacks array (4 callbacks + NULL terminator = 40 bytes)
    set_data_dir(&mut img, IMAGE_DIRECTORY_ENTRY_TLS, 0x2000, 40);

    let template = b"ENTRY618_TLS_DATA_20";
    img[0x640..0x640 + template.len()].copy_from_slice(template);

    let callbacks = [
        base + 0x1010,
        base + 0x1020,
        base + 0x1030,
        base + 0x1040,
        0u64,
    ];
    for (i, cb) in callbacks.iter().enumerate() {
        w64(&mut img, 0x6A0 + i * 8, *cb);
    }

    w64(&mut img, 0x600, base + 0x2040); // StartAddressOfRawData
    w64(&mut img, 0x608, base + 0x2040 + template.len() as u64); // EndAddressOfRawData
    w64(&mut img, 0x610, base + 0x2080); // AddressOfIndex
    w64(&mut img, 0x618, base + 0x20A0); // AddressOfCallBacks
    w32(&mut img, 0x620, 44); // SizeOfZeroFill
    w32(&mut img, 0x624, 5u32 << 20); // IMAGE_SCN_ALIGN_16BYTES (1 << (5 - 1))

    let pe = Pe64Image::parse(&img).expect("PE parses");
    let decoded = parse_tls_directory(&img, &pe)
        .expect("tls dir parses")
        .expect("tls present");
    assert_eq!(decoded.raw_data_size, 20);
    assert_eq!(decoded.size_of_zero_fill, 44);
    assert_eq!(decoded.alignment_bytes, 16);
    assert_eq!(decoded.index_rva, Some(0x2080));
    assert_eq!(decoded.callback_rvas, vec![0x1010, 0x1020, 0x1030, 0x1040]);

    let plan = parse_static_tls(&img, &pe, None)
        .expect("static tls parses")
        .expect("tls plan present");
    assert_eq!(plan.template_data, template);
    assert_eq!(plan.total_slot_bytes(), 64);

    let mgr = TlsSlotManager::new(plan, 3);
    let mut mapped = pe.map_image_buffer(&img, None).expect("map image");
    mgr.install_index_in_image(&mut mapped)
        .expect("install tls index");
    assert_eq!(
        u32::from_le_bytes(mapped[0x2080..0x2084].try_into().unwrap()),
        3
    );
    let slot = mgr.allocate_thread_slot();
    assert_eq!(&slot[..20], template);
    assert!(slot[20..].iter().all(|&b| b == 0));

    // Relocate to high VA > 4 GiB and parse TLS directly from the relocated mapped image.
    let high_base = 0x0000_7FF6_1000_0000u64;
    let delta = high_base.wrapping_sub(base);
    w64(&mut mapped, 0x2000, (base + 0x2040).wrapping_add(delta));
    w64(&mut mapped, 0x2008, (base + 0x2054).wrapping_add(delta));
    w64(&mut mapped, 0x2010, (base + 0x2080).wrapping_add(delta));
    w64(&mut mapped, 0x2018, (base + 0x20A0).wrapping_add(delta));
    for i in 0..4 {
        let old = u64::from_le_bytes(mapped[0x20A0 + i * 8..0x20A8 + i * 8].try_into().unwrap());
        w64(&mut mapped, 0x20A0 + i * 8, old.wrapping_add(delta));
    }
    let relocated_plan = parse_static_tls_from_mapped(&mapped, &pe, high_base, None)
        .expect("relocated tls parses")
        .expect("relocated tls present");
    assert_eq!(
        relocated_plan.callback_rvas,
        vec![0x1010, 0x1020, 0x1030, 0x1040]
    );
    assert_eq!(relocated_plan.callback_vas[0], high_base + 0x1010);
    assert_eq!(relocated_plan.template_data, template);
}

#[test]
fn tls_rejects_unterminated_oob_and_inverted_tables() {
    let base = 0x0000_0001_4000_0000u64;

    // 1. Unterminated callback table exceeding MAX_TLS_CALLBACKS (1024).
    let mut big = build_pe64_skeleton(base, 0x2400);
    set_data_dir(&mut big, IMAGE_DIRECTORY_ENTRY_TLS, 0x2000, 40);
    w64(&mut big, 0x618, base + 0x2040); // callbacks start at 0x2040
    for i in 0..1030 {
        w64(&mut big, 0x640 + i * 8, base + 0x1000);
    }
    let pe_big = Pe64Image::parse(&big).unwrap();
    assert!(parse_tls_directory(&big, &pe_big).is_err());
    assert!(parse_static_tls(&big, &pe_big, None).is_err());

    // 2. Callback table truncated at end of section (no zero terminator).
    let mut trunc = build_pe64_skeleton(base, 0x200);
    set_data_dir(&mut trunc, IMAGE_DIRECTORY_ENTRY_TLS, 0x2000, 40);
    w64(&mut trunc, 0x618, base + 0x21F8); // room for only 1 qword
    w64(&mut trunc, 0x7F8, base + 0x1000); // non-zero -> truncated
    let pe_trunc = Pe64Image::parse(&trunc).unwrap();
    assert!(parse_tls_directory(&trunc, &pe_trunc).is_err());

    // 3. Callback VA outside image bounds (past SizeOfImage).
    let mut oob_cb = build_pe64_skeleton(base, 0x200);
    set_data_dir(&mut oob_cb, IMAGE_DIRECTORY_ENTRY_TLS, 0x2000, 40);
    w64(&mut oob_cb, 0x618, base + 0x2040);
    w64(&mut oob_cb, 0x640, base + 0x9999_0000);
    let pe_oob = Pe64Image::parse(&oob_cb).unwrap();
    assert!(parse_static_tls(&oob_cb, &pe_oob, None).is_err());

    // 4. Inverted template bounds (End < Start).
    let mut inv = build_pe64_skeleton(base, 0x200);
    set_data_dir(&mut inv, IMAGE_DIRECTORY_ENTRY_TLS, 0x2000, 40);
    w64(&mut inv, 0x600, base + 0x2080);
    w64(&mut inv, 0x608, base + 0x2070);
    let pe_inv = Pe64Image::parse(&inv).unwrap();
    assert!(parse_static_tls(&inv, &pe_inv, None).is_err());

    // 5. AddressOfIndex extending past SizeOfImage.
    let mut bad_idx = build_pe64_skeleton(base, 0x200);
    set_data_dir(&mut bad_idx, IMAGE_DIRECTORY_ENTRY_TLS, 0x2000, 40);
    let size_of_image = Pe64Image::parse(&bad_idx).unwrap().optional.size_of_image;
    w64(&mut bad_idx, 0x610, base + u64::from(size_of_image) - 2);
    let pe_bad_idx = Pe64Image::parse(&bad_idx).unwrap();
    assert!(parse_static_tls(&bad_idx, &pe_bad_idx, None).is_err());
}

#[test]
fn export_forwarders_reject_malformed_non_ascii_unterminated_and_cycles() {
    // Valid named and ordinal forwarders, including dotted DLL name.
    assert_eq!(
        parse_forwarder_string("KERNEL32.HeapAlloc").unwrap(),
        (
            "KERNEL32".to_owned(),
            ForwardedSymbol::Name("HeapAlloc".to_owned())
        )
    );
    assert_eq!(
        parse_forwarder_string("my.mod.v2.dll.#42").unwrap(),
        ("my.mod.v2.dll".to_owned(), ForwardedSymbol::Ordinal(42))
    );

    // Malformed forwarders: missing dot, empty parts, non-ASCII, whitespace, control, bad ordinal.
    for bad in [
        "",
        "NoDotHere",
        ".LeadingDot",
        "TrailingDot.",
        "KERNEL32.#",
        "KERNEL32.#abc",
        "KERNEL32.#70000",
        "KERNEL32.Has Space",
        "KERNEL32.Has\tTab",
        "KERNEL32.Has\nNewline",
        "ntdll.F\u{00fc}n\u{00e7}",
        "k\u{00e9}rnel32.Foo",
    ] {
        assert!(
            parse_forwarder_string(bad).is_err(),
            "expected malformed forwarder `{bad}` to be rejected"
        );
    }

    assert!(is_forwarded_export_rva(0x2080, 0x2000, 0x100));
    assert!(!is_forwarded_export_rva(0x2100, 0x2000, 0x100));
    assert!(!is_forwarded_export_rva(0x1FFF, 0x2000, 0x100));

    // Binary PE64 export directory with ordinal_base = 100, local, named forwarder, ordinal forwarder.
    let base = 0x0000_0001_8000_0000u64;
    let mut img = build_pe64_skeleton(base, 0x200);
    set_data_dir(&mut img, IMAGE_DIRECTORY_ENTRY_EXPORT, 0x2000, 0x120);
    w32(&mut img, 0x600 + 12, 0x2060); // Name RVA
    w32(&mut img, 0x600 + 16, 100); // Base = 100
    w32(&mut img, 0x600 + 20, 3); // NumberOfFunctions
    w32(&mut img, 0x600 + 24, 2); // NumberOfNames
    w32(&mut img, 0x600 + 28, 0x2030); // AddressOfFunctions
    w32(&mut img, 0x600 + 32, 0x2040); // AddressOfNames
    w32(&mut img, 0x600 + 36, 0x2050); // AddressOfNameOrdinals

    // EAT: [0]=local 0x1010 (ord 100), [1]=forwarder 0x2080 (ord 101), [2]=forwarder 0x20A0 (ord 102, ordinal-only)
    w32(&mut img, 0x630, 0x1010);
    w32(&mut img, 0x634, 0x2080);
    w32(&mut img, 0x638, 0x20A0);

    // Names: [0]->"LocalFn"(idx 0), [1]->"FwdFn"(idx 1)
    w32(&mut img, 0x640, 0x20C0);
    w32(&mut img, 0x644, 0x20D0);
    w16(&mut img, 0x650, 0);
    w16(&mut img, 0x652, 1);

    img[0x660..0x66A].copy_from_slice(b"test6.dll\0");
    img[0x680..0x68F].copy_from_slice(b"NTDLL.RtlLeave\0");
    img[0x6A0..0x6AC].copy_from_slice(b"KERNEL32.#7\0");
    img[0x6C0..0x6C8].copy_from_slice(b"LocalFn\0");
    img[0x6D0..0x6D6].copy_from_slice(b"FwdFn\0");

    let pe = Pe64Image::parse(&img).unwrap();
    let exp = parse_export_directory(&img, &pe).unwrap().unwrap();
    assert_eq!(exp.ordinal_base, 100);
    assert_eq!(
        exp.find_by_ordinal(100).unwrap().name.as_deref(),
        Some("LocalFn")
    );
    assert_eq!(
        exp.find_by_name("FwdFn").unwrap().target,
        ExportTarget::Forwarded {
            dll: "NTDLL".to_owned(),
            symbol: ForwardedSymbol::Name("RtlLeave".to_owned()),
        }
    );
    assert_eq!(
        exp.find_by_ordinal(102).unwrap().target,
        ExportTarget::Forwarded {
            dll: "KERNEL32".to_owned(),
            symbol: ForwardedSymbol::Ordinal(7),
        }
    );

    // Ordinal base overflow rejected cleanly.
    let mut ovf = img.clone();
    w32(&mut ovf, 0x600 + 16, u32::MAX);
    let pe_ovf = Pe64Image::parse(&ovf).unwrap();
    assert!(parse_export_directory(&ovf, &pe_ovf).is_err());

    // Unterminated forwarder string inside export directory rejected cleanly.
    let mut unterm = img.clone();
    unterm[0x680..0x720].fill(b'A');
    let pe_unterm = Pe64Image::parse(&unterm).unwrap();
    assert!(parse_export_directory(&unterm, &pe_unterm).is_err());

    // Forwarder RVA pointing inside the 40-byte IMAGE_EXPORT_DIRECTORY header rejected.
    let mut hdr_fwd = img.clone();
    w32(&mut hdr_fwd, 0x634, 0x2010);
    let pe_hdr = Pe64Image::parse(&hdr_fwd).unwrap();
    assert!(parse_export_directory(&hdr_fwd, &pe_hdr).is_err());

    // Cyclic forwarder chain A.Foo -> B.Bar -> A.Foo (case-insensitive module match).
    let dir_a = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "Alpha.DLL".to_owned(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("Foo".to_owned()),
            aliases: vec![],
            target: ExportTarget::Forwarded {
                dll: "beta.dll".to_owned(),
                symbol: ForwardedSymbol::Name("Bar".to_owned()),
            },
        }],
    };
    let dir_b = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "BETA.dll".to_owned(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("Bar".to_owned()),
            aliases: vec![],
            target: ExportTarget::Forwarded {
                dll: "alpha".to_owned(),
                symbol: ForwardedSymbol::Ordinal(1),
            },
        }],
    };
    let mut modules = BTreeMap::new();
    modules.insert("alpha.dll", &dir_a);
    modules.insert("beta.dll", &dir_b);
    let err = resolve_export_chain(&dir_a, &ForwardedSymbol::Name("Foo".to_owned()), |m| {
        modules.get(m.to_ascii_lowercase().as_str()).copied()
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ParseError);
}

#[test]
fn reloc_high_va_dir64_negative_delta_unaligned_and_bounds_checks() {
    let preferred = 0x0000_0001_4000_0000u64;
    let mut img = build_pe64_skeleton(preferred, 0x200);
    set_data_dir(&mut img, IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x2000, 24);

    // .text (raw 0x400, RVA 0x1000):
    // 0x1008: aligned DIR64
    // 0x1012: unaligned DIR64 (like movabs rax, imm64 immediate)
    w64(&mut img, 0x408, preferred + 0x1234);
    w64(&mut img, 0x412, preferred + 0x5678);

    // One relocation block for page 0x1000: DIR64@0x008, DIR64@0x012, ABSOLUTE@0, ABSOLUTE@0
    // Block size = 8 + 4 * 2 = 16 bytes, plus an 8-byte zero terminator block header.
    w32(&mut img, 0x600, 0x1000);
    w32(&mut img, 0x604, 16);
    w16(&mut img, 0x608, (IMAGE_REL_BASED_DIR64 << 12) | 0x008);
    w16(&mut img, 0x60A, (IMAGE_REL_BASED_DIR64 << 12) | 0x012);
    w16(&mut img, 0x60C, IMAGE_REL_BASED_ABSOLUTE << 12);
    w16(&mut img, 0x60E, IMAGE_REL_BASED_ABSOLUTE << 12);

    let pe = Pe64Image::parse(&img).unwrap();
    let table = parse_base_relocations(&img, &pe).unwrap();
    assert_eq!(table.total_entries, 4);

    // 1. High-VA (> 4 GiB) positive rebase.
    let mut mapped_hi = pe.map_image_buffer(&img, None).unwrap();
    let high_base = 0x0000_7FF6_8000_0000u64;
    let rep_hi = apply_base_relocations(&mut mapped_hi, &table, preferred, high_base, None)
        .expect("high-VA DIR64 rebase succeeds");
    assert_eq!(rep_hi.dir64_count, 2);
    assert_eq!(rep_hi.absolute_count, 2);
    assert_eq!(
        u64::from_le_bytes(mapped_hi[0x1008..0x1010].try_into().unwrap()),
        high_base + 0x1234
    );
    assert_eq!(
        u64::from_le_bytes(mapped_hi[0x1012..0x101A].try_into().unwrap()),
        high_base + 0x5678
    );

    // 2. Negative delta (loaded below ImageBase).
    let mut mapped_lo = pe.map_image_buffer(&img, None).unwrap();
    let low_base = 0x0000_0000_8000_0000u64;
    let rep_lo = apply_base_relocations(&mut mapped_lo, &table, preferred, low_base, None)
        .expect("negative-delta DIR64 rebase succeeds");
    assert_eq!(rep_lo.delta, low_base as i64 - preferred as i64);
    assert_eq!(
        u64::from_le_bytes(mapped_lo[0x1008..0x1010].try_into().unwrap()),
        low_base + 0x1234
    );

    // 3. Out-of-bounds relocation RVA rejected cleanly without panic.
    let oob_table = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0xFFFF_F000,
            block_size: 12,
            entries: vec![BaseRelocationEntry {
                kind: RelocationType::Dir64,
                offset: 0xFFD,
                rva: 0xFFFF_FFFD,
            }],
        }],
        total_entries: 1,
    };
    let mut small_img = vec![0u8; 0x2000];
    assert!(
        apply_base_relocations(&mut small_img, &oob_table, preferred, high_base, None).is_err()
    );

    // 4. Unknown relocation type returns ErrorKind::Unsupported.
    let unk_table = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0x1000,
            block_size: 10,
            entries: vec![BaseRelocationEntry {
                kind: RelocationType::Unknown(15),
                offset: 0x010,
                rva: 0x1010,
            }],
        }],
        total_entries: 1,
    };
    let err_unk =
        apply_base_relocations(&mut small_img, &unk_table, preferred, high_base, None).unwrap_err();
    assert_eq!(err_unk.kind(), ErrorKind::Unsupported);

    // 5. HIGHLOW overflow on > 4 GiB delta rejected with ErrorKind::InvalidInput.
    let hl_table = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0x1000,
            block_size: 10,
            entries: vec![BaseRelocationEntry {
                kind: RelocationType::HighLow,
                offset: 0x010,
                rva: 0x1010,
            }],
        }],
        total_entries: 1,
    };
    let err_hl =
        apply_base_relocations(&mut small_img, &hl_table, preferred, high_base, None).unwrap_err();
    assert_eq!(err_hl.kind(), ErrorKind::InvalidInput);

    // 6. HIGHADJ missing trailing 16-bit parameter slot rejected at parse time.
    let mut bad_adj = build_pe64_skeleton(preferred, 0x200);
    set_data_dir(&mut bad_adj, IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x2000, 10);
    w32(&mut bad_adj, 0x600, 0x1000);
    w32(&mut bad_adj, 0x604, 10);
    w16(&mut bad_adj, 0x608, (IMAGE_REL_BASED_HIGHADJ << 12) | 0x010);
    let pe_adj = Pe64Image::parse(&bad_adj).unwrap();
    assert!(parse_base_relocations(&bad_adj, &pe_adj).is_err());

    // Keep unused constant warning clean.
    let _ = IMAGE_REL_BASED_HIGHLOW;
}

fn write_rsrc_string_u16(buf: &mut [u8], off: usize, text: &str) {
    let units: Vec<u16> = text.encode_utf16().collect();
    w16(buf, off, units.len() as u16);
    for (i, u) in units.iter().enumerate() {
        w16(buf, off + 2 + i * 2, *u);
    }
}

#[test]
fn rsrc_named_nested_tree_cycles_depth_and_oob_data_rejection() {
    // Valid 3-level .rsrc at RVA 0x0000:
    //   0x000: Root dir (1 named: "CUSTOMTYPE" -> 0x020, 1 id: RT_RCDATA -> 0x060)
    //   0x020: Name dir (1 named: "ConfigBlob" -> 0x040)
    //   0x040: Lang dir (1 id: LANG_EN_US -> DataEntry@0x0B0)
    //   0x060: Name dir (1 id: 42 -> 0x080)
    //   0x080: Lang dir (1 id: 0x0409 -> DataEntry@0x0C0)
    //   0x0B0: DataEntry -> RVA 0x100, size 5 ("HELLO")
    //   0x0C0: DataEntry -> RVA 0x110, size 4 ("TEST")
    //   0x120: String "CUSTOMTYPE"
    //   0x140: String "ConfigBlob"
    let mut rsrc = vec![0u8; 0x200];
    // Root
    w16(&mut rsrc, 12, 1);
    w16(&mut rsrc, 14, 1);
    w32(&mut rsrc, 16, IMAGE_RESOURCE_NAME_IS_STRING | 0x120);
    w32(&mut rsrc, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 0x020);
    w32(&mut rsrc, 24, RT_RCDATA);
    w32(&mut rsrc, 28, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 0x060);

    // Name dir for CUSTOMTYPE
    w16(&mut rsrc, 0x020 + 12, 1);
    w32(&mut rsrc, 0x020 + 16, IMAGE_RESOURCE_NAME_IS_STRING | 0x140);
    w32(
        &mut rsrc,
        0x020 + 20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | 0x040,
    );

    // Lang dir for CUSTOMTYPE/ConfigBlob
    w16(&mut rsrc, 0x040 + 14, 1);
    w32(&mut rsrc, 0x040 + 16, u32::from(LANG_EN_US));
    w32(&mut rsrc, 0x040 + 20, 0x0B0);

    // Name dir for RT_RCDATA
    w16(&mut rsrc, 0x060 + 14, 1);
    w32(&mut rsrc, 0x060 + 16, 42);
    w32(
        &mut rsrc,
        0x060 + 20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | 0x080,
    );

    // Lang dir for RT_RCDATA/#42
    w16(&mut rsrc, 0x080 + 14, 1);
    w32(&mut rsrc, 0x080 + 16, u32::from(LANG_EN_US));
    w32(&mut rsrc, 0x080 + 20, 0x0C0);

    // Data entries & payloads
    w32(&mut rsrc, 0x0B0, 0x100);
    w32(&mut rsrc, 0x0B4, 5);
    w32(&mut rsrc, 0x0C0, 0x110);
    w32(&mut rsrc, 0x0C4, 4);
    rsrc[0x100..0x105].copy_from_slice(b"HELLO");
    rsrc[0x110..0x114].copy_from_slice(b"TEST");

    write_rsrc_string_u16(&mut rsrc, 0x120, "CUSTOMTYPE");
    write_rsrc_string_u16(&mut rsrc, 0x140, "ConfigBlob");

    let all = list_resources(&rsrc, 0, rsrc.len() as u32).expect("valid .rsrc lists cleanly");
    assert_eq!(all.len(), 2);

    // Case-insensitive lookup with LANG_NEUTRAL fallback to en-US.
    let (_entry, payload) = find_resource_data(
        &rsrc,
        0,
        rsrc.len() as u32,
        ResourceId::Name("customtype".to_owned()),
        ResourceId::Name("configblob".to_owned()),
        LANG_NEUTRAL,
    )
    .unwrap()
    .expect("named resource found");
    assert_eq!(payload, b"HELLO");

    // 1. Cycle: Name dir points back to root dir (0x000).
    let mut cycle_to_root = rsrc.clone();
    w32(
        &mut cycle_to_root,
        0x060 + 20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY,
    );
    assert!(list_resources(&cycle_to_root, 0, cycle_to_root.len() as u32).is_err());

    // 2. Cycle: Lang dir has a subdirectory pointing back to its parent Name dir (0x060).
    let mut cycle_lang = rsrc.clone();
    w32(
        &mut cycle_lang,
        0x080 + 20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | 0x060,
    );
    assert!(list_resources(&cycle_lang, 0, cycle_lang.len() as u32).is_err());

    // 3. Out-of-bounds payload data_rva + size (u32 wrap/overflow).
    let mut oob_data = rsrc.clone();
    w32(&mut oob_data, 0x0B0, 0xFFFF_FFF8);
    w32(&mut oob_data, 0x0B4, 32);
    assert!(list_resources(&oob_data, 0, oob_data.len() as u32).is_err());

    // 4. Truncated IMAGE_RESOURCE_DATA_ENTRY near end of .rsrc.
    let mut trunc_entry = rsrc.clone();
    w32(&mut trunc_entry, 0x080 + 20, 0x1F8);
    assert!(list_resources(&trunc_entry, 0, trunc_entry.len() as u32).is_err());

    // 5. Invalid unpaired UTF-16LE surrogate in resource name string.
    let mut bad_utf16 = rsrc.clone();
    w16(&mut bad_utf16, 0x120, 1);
    w16(&mut bad_utf16, 0x122, 0xD800);
    assert!(list_resources(&bad_utf16, 0, bad_utf16.len() as u32).is_err());
}
