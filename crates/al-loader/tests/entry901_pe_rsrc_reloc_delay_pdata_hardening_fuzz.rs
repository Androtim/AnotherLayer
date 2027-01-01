//! Entry #901: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-loader` PE `.rsrc`, `.reloc`, delay-import, export/debug, and `.pdata`/UNWIND_INFO parsers.

use al_loader::debug_exports::{
    parse_codeview_rsds, parse_debug_directory_from_mapped, parse_export_directory_from_mapped,
    parse_forwarder_string, resolve_export_chain, ExportDirectory, ExportEntry, ExportTarget,
    ForwardedSymbol,
};
use al_loader::delay_import::{patch_delay_slot_in_image, DelayImportDescriptor};
use al_loader::delay_imports::parse_delay_imports_from_mapped;
use al_loader::pdata_isa::{
    parse_runtime_functions, parse_unwind_info, resolve_unwind_chain, resolve_unwind_info,
    RuntimeFunction,
};
use al_loader::reloc::{
    apply_base_relocations, parse_base_relocations, BaseRelocationBlock, BaseRelocationEntry,
    BaseRelocationTable, RelocationType,
};
use al_loader::resource_decoders::{
    decode_manifest, parse_dialog_template, parse_group_icon, parse_icon_image_info,
    parse_menu_template, parse_string_table_block, parse_version_info,
};
use al_loader::resources::{
    extract_manifest_info, find_resource, list_resource_types, list_resources, parse_manifest_info,
    parse_vs_fixed_file_info, IMAGE_RESOURCE_DATA_IS_DIRECTORY, IMAGE_RESOURCE_NAME_IS_STRING,
    LANG_NEUTRAL, RT_RCDATA,
};
use al_loader::{ImportSymbol, Pe64Image};

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            *b = self.next_u32() as u8;
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[test]
fn rsrc_rejects_cycles_deep_nesting_huge_counts_and_truncated_headers() {
    // 1. Self-cycle at root offset 0.
    let mut self_cycle = vec![0u8; 64];
    write_u16(&mut self_cycle, 14, 1); // 1 ID entry
    write_u32(&mut self_cycle, 16, RT_RCDATA);
    write_u32(&mut self_cycle, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY);
    assert!(list_resource_types(&self_cycle, 0, self_cycle.len() as u32).is_err());
    assert!(list_resources(&self_cycle, 0, self_cycle.len() as u32).is_err());
    assert!(find_resource(
        &self_cycle,
        0,
        self_cycle.len() as u32,
        RT_RCDATA,
        1u32,
        LANG_NEUTRAL
    )
    .is_err());

    // 2. Two-node mutual cycle: root (0) -> dir1 (32) -> root (0).
    let mut mutual = vec![0u8; 96];
    write_u16(&mut mutual, 14, 1);
    write_u32(&mut mutual, 16, RT_RCDATA);
    write_u32(&mut mutual, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 32);
    write_u16(&mut mutual, 32 + 14, 1);
    write_u32(&mut mutual, 32 + 16, 1);
    write_u32(&mut mutual, 32 + 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY);
    assert!(list_resources(&mutual, 0, mutual.len() as u32).is_err());

    // 3. Huge entry count claiming 65535 + 65535 entries in tiny 32-byte buffer.
    let mut huge = vec![0u8; 32];
    write_u16(&mut huge, 12, u16::MAX);
    write_u16(&mut huge, 14, u16::MAX);
    assert!(list_resources(&huge, 0, huge.len() as u32).is_err());

    // 4. Truncated directory header (smaller than 16 bytes).
    let trunc = vec![0u8; 12];
    assert!(list_resources(&trunc, 0, trunc.len() as u32).is_err());

    // 5. String offset pointing out of bounds.
    let mut bad_str = vec![0u8; 32];
    write_u16(&mut bad_str, 12, 1);
    write_u32(&mut bad_str, 16, IMAGE_RESOURCE_NAME_IS_STRING | 0x7FFF);
    write_u32(&mut bad_str, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24);
    assert!(list_resources(&bad_str, 0, bad_str.len() as u32).is_err());

    // 6. Malformed VS_VERSIONINFO and RT_MANIFEST nesting bombs.
    assert!(parse_vs_fixed_file_info(&[0u8; 4]).is_err());
    let mut deep_xml = String::new();
    for _ in 0..100 {
        deep_xml.push_str("<a>");
    }
    for _ in 0..100 {
        deep_xml.push_str("</a>");
    }
    assert!(parse_manifest_info(&deep_xml).is_err());
    assert!(decode_manifest(deep_xml.as_bytes()).is_err());
}

#[test]
fn reloc_delay_import_export_and_pdata_reject_crafted_overflows_and_cycles() {
    // 1. Base relocation bounds / 32-bit delta overflow / unsupported type leave image untouched.
    let mut mapped = vec![0xA5u8; 0x2000];
    let bad_table = BaseRelocationTable {
        blocks: vec![BaseRelocationBlock {
            page_rva: 0x1000,
            block_size: 16,
            entries: vec![
                BaseRelocationEntry {
                    kind: RelocationType::Dir64,
                    offset: 0,
                    rva: 0x1000,
                },
                BaseRelocationEntry {
                    kind: RelocationType::Unknown(9),
                    offset: 8,
                    rva: 0x1008,
                },
            ],
        }],
        total_entries: 2,
    };
    assert!(
        apply_base_relocations(&mut mapped, &bad_table, 0x1000_0000, 0x2000_0000, None).is_err()
    );
    // Atomic pre-validation must ensure first entry was not partially patched.
    assert!(mapped.iter().all(|&b| b == 0xA5));

    // 2. Delay-import patch_delay_slot_in_image rejects OOB phmod atomically.
    let desc = DelayImportDescriptor {
        attributes: 1,
        uses_rva: true,
        dll_name: "demo.dll".to_owned(),
        canonical_dll_name: "demo.dll".to_owned(),
        module_handle_rva: 0x1FFF, // 8-byte read/write extends past 0x2000
        iat_rva: 0x1000,
        int_rva: 0x1100,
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
        0x7FFE_1000,
        0x7FFE_2000,
    )
    .is_err());
    assert!(mapped[0x1000..0x1008].iter().all(|&b| b == 0xA5));

    // 3. Export forwarder self-cycle and malformed forwarder strings.
    let cyclic_dir = ExportDirectory {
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
    assert!(resolve_export_chain(
        &cyclic_dir,
        &ForwardedSymbol::Name("Spin".to_owned()),
        |_| Some(&cyclic_dir)
    )
    .is_err());
    assert!(parse_forwarder_string("").is_err());
    assert!(parse_forwarder_string("nodot").is_err());
    assert!(parse_forwarder_string("bad.#999999").is_err());

    // 4. UNWIND_INFO CHAININFO cycle and bit-0 indirect cycle.
    let mut uw_img = vec![0u8; 0x400];
    // UNWIND_INFO A at 0x100: version=1, flags=CHAININFO (4), codes=0 -> chained RF points to 0x140.
    uw_img[0x100] = 1 | (0x04 << 3);
    write_u32(&mut uw_img, 0x104, 0x0010);
    write_u32(&mut uw_img, 0x108, 0x0020);
    write_u32(&mut uw_img, 0x10C, 0x140);
    // UNWIND_INFO B at 0x140: chained RF points back to 0x100.
    uw_img[0x140] = 1 | (0x04 << 3);
    write_u32(&mut uw_img, 0x144, 0x0020);
    write_u32(&mut uw_img, 0x148, 0x0030);
    write_u32(&mut uw_img, 0x14C, 0x100);
    let root_rf = RuntimeFunction {
        begin_rva: 0x0010,
        end_rva: 0x0020,
        unwind_info_rva: 0x100,
    };
    assert!(resolve_unwind_chain(&uw_img, root_rf).is_err());

    // Bit-0 indirect cycle at 0x200 pointing to itself (0x201).
    write_u32(&mut uw_img, 0x200, 0x0010);
    write_u32(&mut uw_img, 0x204, 0x0020);
    write_u32(&mut uw_img, 0x208, 0x201);
    let ind_rf = RuntimeFunction {
        begin_rva: 0x0010,
        end_rva: 0x0020,
        unwind_info_rva: 0x201,
    };
    assert!(resolve_unwind_info(&uw_img, ind_rf).is_err());

    // Truncated multi-slot UWOP_ALLOC_LARGE (op=1, op_info=1 needs 3 slots, count=2).
    let bad_uw = [1u8, 8, 2, 0, 4, 0x11, 0, 0];
    assert!(parse_unwind_info(&bad_uw, 0).is_err());
}

#[test]
fn fuzz_pe_rsrc_and_resource_decoders_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry901-loader-rsrc-fuzz", || {
        let mut rng = XorShift64(0xE901_5253_5243_0001);
        let mut buf = Vec::new();
        for case in 0..1_000usize {
            let len = rng.next_usize(384);
            buf.resize(len, 0);
            rng.fill_bytes(&mut buf);

            // Seed plausible directory / decoder headers on half the cases to exercise deep paths.
            if (case & 1) == 0 && len >= 32 {
                let n_named = (rng.next_u32() % 4) as u16;
                let n_id = (rng.next_u32() % 4) as u16;
                write_u16(&mut buf, 12, n_named);
                write_u16(&mut buf, 14, n_id);
            }

            let rsrc_rva = if (case % 7) == 0 { rng.next_u32() } else { 0 };
            let rsrc_size = if (case % 5) == 0 {
                rng.next_u32()
            } else {
                len as u32
            };

            let _ = list_resource_types(&buf, rsrc_rva, rsrc_size);
            let _ = list_resources(&buf, rsrc_rva, rsrc_size);
            let _ = find_resource(&buf, rsrc_rva, rsrc_size, RT_RCDATA, 1u32, LANG_NEUTRAL);
            let _ = extract_manifest_info(&buf, rsrc_rva, rsrc_size);

            // Exercise all classic Win32 resource payload decoders on raw fuzzed bytes.
            let _ = parse_dialog_template(&buf);
            let _ = parse_string_table_block((case as u32 % 16) + 1, &buf);
            let _ = parse_version_info(&buf);
            let _ = parse_vs_fixed_file_info(&buf);
            let _ = parse_group_icon(&buf);
            let _ = parse_icon_image_info(&buf);
            let _ = parse_menu_template(&buf);
            let _ = decode_manifest(&buf);
        }
    });
}

#[test]
fn fuzz_pe_headers_reloc_delay_exports_pdata_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry901-loader-pe-fuzz", || {
        let mut rng = XorShift64(0xE901_5045_3634_0002);
        let mut buf = Vec::new();
        for case in 0..1_000usize {
            let len = rng.next_usize(512);
            buf.resize(len, 0);
            rng.fill_bytes(&mut buf);

            if len >= 0x84 && (case & 1) == 0 {
                buf[0] = b'M';
                buf[1] = b'Z';
                write_u32(&mut buf, 0x3C, 0x40);
                if len >= 0x44 {
                    buf[0x40..0x44].copy_from_slice(b"PE\0\0");
                }
            }

            if let Ok(pe) = Pe64Image::parse(&buf) {
                let _ = parse_base_relocations(&buf, &pe);
                let _ = parse_runtime_functions(&buf, &pe);
                let _ = pe.parse_exports(&buf);
                let _ = pe.parse_delay_imports_table(&buf);
            }

            let _ = parse_delay_imports_from_mapped(&buf, 0x1_4000_0000);
            let _ = parse_export_directory_from_mapped(&buf, 0, len as u32);
            let _ = parse_debug_directory_from_mapped(&buf, 0, len as u32);
            let _ = parse_codeview_rsds(&buf);

            if len >= 16 {
                let off = rng.next_usize(len);
                let _ = parse_unwind_info(&buf, off);
                let rf = RuntimeFunction {
                    begin_rva: rng.next_u32() % (len as u32).max(1),
                    end_rva: rng.next_u32() % (len as u32).max(1),
                    unwind_info_rva: rng.next_u32() % ((len as u32).saturating_add(16)).max(1),
                };
                let _ = resolve_unwind_info(&buf, rf);
                let _ = resolve_unwind_chain(&buf, rf);
            }
        }
    });
}
