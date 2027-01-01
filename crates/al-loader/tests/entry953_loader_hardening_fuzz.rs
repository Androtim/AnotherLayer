//! Entry #953: M13/M15 deep hardening & 1 MiB stack fuzzing for `al-loader`:
//! - `delay_imports` and `delay_import`
//! - `load_config`
//! - `resources` and `resource_decoders`
//! - `tls`
//! - `pdata_isa`
//! - `debug_exports`
//! - `reloc`
//!
//! Strictly CPU-only, offline, zero external crates, zero panics or stack overflows
//! on 1,200+ deterministic malformed/truncated/boundary inputs executing on explicit
//! 1 MiB worker thread stacks.

use al_loader::debug_exports::{
    parse_codeview_rsds, parse_debug_directory, parse_debug_directory_from_mapped,
    parse_export_directory, parse_export_directory_from_mapped, parse_forwarder_string,
    resolve_export_chain, strip_pdb_directory_prefix, ExportDirectory, ExportEntry, ExportTarget,
    ForwardedSymbol,
};
use al_loader::delay_import::{
    find_delay_import_slot, parse_delay_imports as parse_delay_imports_legacy,
    patch_delay_slot_in_image, DelayImportDescriptor as LegacyDelayDesc,
};
use al_loader::delay_imports::{parse_delay_imports, parse_delay_imports_from_mapped};
use al_loader::load_config::{
    parse_load_config, parse_load_config_from_mapped, GuardFlags, LoadConfig64,
};
use al_loader::pdata_isa::{
    emulate_clzero, emulate_extrq_imm, emulate_extrq_reg, emulate_insertq_imm, emulate_insertq_reg,
    lookup_runtime_function, normalize_runtime_functions, parse_runtime_functions,
    parse_unwind_info, resolve_unwind_chain, resolve_unwind_info, rewrite_amd_isa_in_mapped_image,
    scan_code_buffer_amd_isa, scan_pdata_amd_isa, RuntimeFunction,
};
use al_loader::reloc::{
    apply_base_relocations, choose_aslr_base, parse_base_relocations, BaseRelocationBlock,
    BaseRelocationEntry, BaseRelocationTable, RelocationType,
};
use al_loader::resource_decoders::{
    decode_accelerator_table, decode_bitmap, decode_manifest, decode_manifest_text,
    decode_manifest_xml, parse_dialog_template, parse_group_icon, parse_icon_image_info,
    parse_menu_template, parse_string_table_block, parse_version_info, BITMAPINFOHEADER_SIZE,
    BI_BITFIELDS, BI_RGB, DLGTEMPLATEEX_SIGNATURE, ICON_TYPE_ICON, MENUEX_RESINFO_END,
    MENUEX_RESINFO_POPUP, MF_END, MF_POPUP, PNG_SIGNATURE,
};
use al_loader::resources::{
    extract_manifest_info, find_resource, find_resource_data, list_resource_types, list_resources,
    list_resources_of_type, parse_manifest_info, parse_vs_fixed_file_info,
    IMAGE_RESOURCE_DATA_IS_DIRECTORY, IMAGE_RESOURCE_NAME_IS_STRING, LANG_NEUTRAL, RT_MANIFEST,
    RT_RCDATA,
};
use al_loader::tls::{
    parse_static_tls, parse_static_tls_from_mapped, parse_tls_directory,
    parse_tls_directory_from_mapped, TlsSlotManager,
};
use al_loader::{ImportSymbol, Pe64Image, IMAGE_DOS_SIGNATURE, IMAGE_NT_OPTIONAL_HDR64_MAGIC};

const FUZZ_CASES: usize = 1_200;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    fn bytes_up_to(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut buf = vec![0u8; len];
        self.fill_bytes(&mut buf);
        buf
    }

    fn mutate_in_place(&mut self, buf: &mut Vec<u8>) {
        if buf.is_empty() {
            return;
        }
        let ops = 1 + self.next_usize(8);
        for _ in 0..ops {
            match self.next_usize(6) {
                0 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] ^= 1u8 << self.next_usize(8);
                }
                1 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] = self.next_u8();
                }
                2 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] = if (self.next_u8() & 1) == 0 {
                        0x00
                    } else {
                        0xFF
                    };
                }
                3 if buf.len() >= 4 => {
                    let idx = self.next_usize(buf.len() - 3);
                    let interesting = [
                        0u32,
                        1,
                        2,
                        4,
                        0x7FFF_FFFF,
                        0x8000_0000,
                        0xFFFF_FFFE,
                        u32::MAX,
                    ];
                    let val = interesting[self.next_usize(interesting.len())];
                    buf[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
                }
                4 if buf.len() > 2 => {
                    let new_len = 1 + self.next_usize(buf.len() - 1);
                    buf.truncate(new_len);
                }
                _ => {
                    let extra = self.bytes_up_to(24);
                    buf.extend_from_slice(&extra);
                }
            }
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
        .expect("spawn 1 MiB stack worker thread");
    handle.join().expect("1 MiB stack worker thread panicked");
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    if off + 2 <= buf.len() {
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    if off + 4 <= buf.len() {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    if off + 8 <= buf.len() {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }
}

/// Builds a compact valid synthetic PE64 image (2 sections: `.text` at RVA 0x1000,
/// `.rdata` at RVA 0x2000) with populated data directories for mutation fuzzing.
fn build_seed_pe64(rng: &mut SplitMix64) -> Vec<u8> {
    let mut img = vec![0u8; 0x3000];
    // DOS header
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    // NT header at 0x80
    img[0x80..0x84].copy_from_slice(b"PE\0\0");
    // COFF header (20 bytes at 0x84)
    write_u16(&mut img, 0x84, 0x8664); // AMD64
    write_u16(&mut img, 0x86, 2); // NumberOfSections
    write_u16(&mut img, 0x94, 0xF0); // SizeOfOptionalHeader (240)
    write_u16(&mut img, 0x96, 0x0022); // Characteristics
                                       // Optional header (240 bytes at 0x98)
    let opt = 0x98;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000); // AddressOfEntryPoint
    write_u64(&mut img, opt + 24, 0x0000_0001_4000_0000); // ImageBase
    write_u32(&mut img, opt + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt + 36, 0x0200); // FileAlignment
    write_u32(&mut img, opt + 56, 0x3000); // SizeOfImage
    write_u32(&mut img, opt + 60, 0x0400); // SizeOfHeaders
    write_u32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

    // Populate a random subset of data directories pointing into .rdata (RVA 0x2000..0x2FFF)
    let dd_base = opt + 112;
    let interesting_dirs = [0usize, 2, 3, 5, 6, 9, 10, 13];
    for &idx in &interesting_dirs {
        let off = dd_base + idx * 8;
        let rva = 0x2000u32 + (rng.next_u32() & 0x03F0);
        let size = (rng.next_u32() % 0x0400) + 16;
        write_u32(&mut img, off, rva);
        write_u32(&mut img, off + 4, size);
    }

    // Section 0: .text (RVA 0x1000, Raw 0x1000, Size 0x1000)
    let s0 = opt + 0xF0;
    img[s0..s0 + 5].copy_from_slice(b".text");
    write_u32(&mut img, s0 + 8, 0x1000);
    write_u32(&mut img, s0 + 12, 0x1000);
    write_u32(&mut img, s0 + 16, 0x1000);
    write_u32(&mut img, s0 + 20, 0x1000);
    write_u32(&mut img, s0 + 36, 0x6000_0020);

    // Section 1: .rdata (RVA 0x2000, Raw 0x2000, Size 0x1000)
    let s1 = s0 + 40;
    img[s1..s1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, s1 + 8, 0x1000);
    write_u32(&mut img, s1 + 12, 0x2000);
    write_u32(&mut img, s1 + 16, 0x1000);
    write_u32(&mut img, s1 + 20, 0x2000);
    write_u32(&mut img, s1 + 36, 0x4000_0040);

    // Fill .text and .rdata with deterministic pseudo-random bytes
    rng.fill_bytes(&mut img[0x1000..0x3000]);
    img
}

fn build_seed_dib(rng: &mut SplitMix64) -> Vec<u8> {
    let hdr_sizes = [BITMAPINFOHEADER_SIZE, 108, 124];
    let hdr_sz = hdr_sizes[rng.next_usize(hdr_sizes.len())];
    let bpps = [1u16, 4, 8, 24, 32];
    let bpp = bpps[rng.next_usize(bpps.len())];
    let w = (1 + rng.next_u32() % 16) as i32;
    let h_abs = (1 + rng.next_u32() % 16) as i32;
    let h = if (rng.next_u8() & 1) == 0 {
        h_abs
    } else {
        -h_abs
    };
    let comp = if bpp == 32 && (rng.next_u8() & 1) == 0 {
        BI_BITFIELDS
    } else {
        BI_RGB
    };

    let mut buf = vec![0u8; hdr_sz + 1024];
    write_u32(&mut buf, 0, hdr_sz as u32);
    write_u32(&mut buf, 4, w as u32);
    write_u32(&mut buf, 8, h as u32);
    write_u16(&mut buf, 12, 1); // planes
    write_u16(&mut buf, 14, bpp);
    write_u32(&mut buf, 16, comp);
    if comp == BI_BITFIELDS {
        write_u32(&mut buf, 40, 0x00FF_0000);
        write_u32(&mut buf, 44, 0x0000_FF00);
        write_u32(&mut buf, 48, 0x0000_00FF);
        if hdr_sz >= 108 {
            write_u32(&mut buf, 52, 0xFF00_0000);
        }
    }
    rng.fill_bytes(&mut buf[hdr_sz..]);
    buf
}

fn build_seed_manifest(rng: &mut SplitMix64) -> Vec<u8> {
    let base = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>",
        "<assembly xmlns=\"urn:schemas-microsoft-com:asm.v1\" manifestVersion=\"1.0\">",
        "<assemblyIdentity name=\"App\" version=\"1.0.0.0\" processorArchitecture=\"amd64\"/>",
        "<trustInfo><security><requestedPrivileges>",
        "<requestedExecutionLevel level=\"asInvoker\" uiAccess=\"false\"/>",
        "</requestedPrivileges></security></trustInfo>",
        "<application><windowsSettings>",
        "<dpiAwareness>PerMonitorV2</dpiAwareness>",
        "<longPathAware>true</longPathAware>",
        "</windowsSettings></application></assembly>"
    );
    let mut bytes = if (rng.next_u8() & 3) == 0 {
        // UTF-16LE with BOM
        let mut out = vec![0xFFu8, 0xFEu8];
        for cu in base.encode_utf16() {
            out.extend_from_slice(&cu.to_le_bytes());
        }
        out
    } else {
        base.as_bytes().to_vec()
    };
    rng.mutate_in_place(&mut bytes);
    bytes
}

#[test]
fn entry953_loader_1mib_stack_adversarial_fuzz_1200_cases() {
    run_on_1mib_stack("entry953-loader-fuzz", || {
        let mut rng = SplitMix64::new(0x0953_10AD_E455_9001);

        for case in 0..FUZZ_CASES {
            // 1. PE64 container + delay_imports + delay_import + load_config + tls + reloc + debug_exports + pdata + rsrc
            if case % 4 == 0 {
                let mut pe_bytes = build_seed_pe64(&mut rng);
                if case % 8 == 4 {
                    rng.mutate_in_place(&mut pe_bytes);
                }
                let _ = parse_delay_imports_from_mapped(&pe_bytes, 0x0000_0001_4000_0000);
                let _ = parse_load_config_from_mapped(&pe_bytes);
                let rva = 0x2000u32 + (rng.next_u32() & 0x03FF);
                let size = rng.next_u32() % 0x0800;
                let _ = parse_debug_directory_from_mapped(&pe_bytes, rva, size);
                let _ = parse_export_directory_from_mapped(&pe_bytes, rva, size);
                let _ = list_resource_types(&pe_bytes, rva, size);
                let _ = list_resources(&pe_bytes, rva, size);
                let _ = list_resources_of_type(&pe_bytes, rva, size, RT_MANIFEST);
                let _ = find_resource(&pe_bytes, rva, size, RT_RCDATA, 1u32, LANG_NEUTRAL);
                let _ = find_resource_data(&pe_bytes, rva, size, RT_RCDATA, 1u32, LANG_NEUTRAL);
                let _ = extract_manifest_info(&pe_bytes, rva, size);

                if let Ok(pe) = Pe64Image::parse(&pe_bytes) {
                    let _ = parse_delay_imports(&pe, &pe_bytes);
                    let _ = parse_delay_imports_legacy(&pe_bytes, &pe.optional, &pe.sections);
                    let _ = parse_load_config(&pe, &pe_bytes);
                    let _ = parse_debug_directory(&pe_bytes, &pe);
                    let _ = parse_export_directory(&pe_bytes, &pe);
                    let _ = parse_tls_directory(&pe_bytes, &pe);
                    let _ = parse_tls_directory_from_mapped(
                        &pe_bytes,
                        &pe,
                        pe.optional.image_base.wrapping_add(0x0010_0000),
                    );
                    if let Ok(Some(plan)) = parse_static_tls(&pe_bytes, &pe, None) {
                        let _ = plan.try_materialize_thread_slot();
                        let mgr = TlsSlotManager::new(plan, 1);
                        let mut mapped_copy = pe_bytes.clone();
                        let _ = mgr.install_index_in_image(&mut mapped_copy);
                    }
                    let _ = parse_static_tls_from_mapped(
                        &pe_bytes,
                        &pe,
                        pe.optional.image_base.wrapping_add(0x0010_0000),
                        None,
                    );
                    if let Ok(table) = parse_base_relocations(&pe_bytes, &pe) {
                        let mut mapped_copy = pe_bytes.clone();
                        let target_base = choose_aslr_base(pe.optional.image_base, rng.next_u64());
                        let _ = apply_base_relocations(
                            &mut mapped_copy,
                            &table,
                            pe.optional.image_base,
                            target_base,
                            None,
                        );
                    }
                    let _ = parse_runtime_functions(&pe_bytes, &pe);
                    let _ = scan_pdata_amd_isa(&pe_bytes, &pe, None);
                }
            }

            // 2. Resource decoders: bitmap, icon, group_icon, dialog, menu, version, string table, accel, manifest
            let mut raw = rng.bytes_up_to(512);
            if case % 5 == 0 {
                let mut dib = build_seed_dib(&mut rng);
                rng.mutate_in_place(&mut dib);
                let _ = decode_bitmap(&dib);
                let _ = parse_icon_image_info(&dib);
            } else {
                let _ = decode_bitmap(&raw);
                let _ = parse_icon_image_info(&raw);
            }

            if case % 6 == 0 {
                let mut png_ico = PNG_SIGNATURE.to_vec();
                png_ico.extend_from_slice(&raw);
                let _ = parse_icon_image_info(&png_ico);
            }

            if case % 5 == 1 {
                let mut grp = vec![0u8; 6 + 14 * 3];
                write_u16(&mut grp, 2, ICON_TYPE_ICON);
                write_u16(&mut grp, 4, 3);
                rng.mutate_in_place(&mut grp);
                let _ = parse_group_icon(&grp);
            } else {
                let _ = parse_group_icon(&raw);
            }

            if case % 5 == 2 {
                // DialogTemplateEx seed
                let mut dlg = vec![0u8; 64];
                write_u16(&mut dlg, 0, 1);
                write_u16(&mut dlg, 2, DLGTEMPLATEEX_SIGNATURE);
                rng.mutate_in_place(&mut dlg);
                let _ = parse_dialog_template(&dlg);
            } else {
                let _ = parse_dialog_template(&raw);
            }

            if case % 5 == 3 {
                // Deeply nested MENU / MENUEX seed
                let mut menu = vec![0u8; 4];
                let extended = (rng.next_u8() & 1) != 0;
                write_u16(&mut menu, 0, u16::from(extended));
                for _ in 0..8 {
                    if extended {
                        menu.extend_from_slice(&0u32.to_le_bytes());
                        menu.extend_from_slice(&0u32.to_le_bytes());
                        menu.extend_from_slice(&1u32.to_le_bytes());
                        let ri = if (rng.next_u8() & 1) == 0 {
                            MENUEX_RESINFO_POPUP
                        } else {
                            MENUEX_RESINFO_END
                        };
                        menu.extend_from_slice(&ri.to_le_bytes());
                        menu.extend_from_slice(&[b'A', 0, 0, 0]);
                        if (ri & MENUEX_RESINFO_POPUP) != 0 {
                            menu.extend_from_slice(&0u32.to_le_bytes());
                        }
                    } else {
                        let fl = if (rng.next_u8() & 1) == 0 {
                            MF_POPUP
                        } else {
                            MF_END
                        };
                        menu.extend_from_slice(&fl.to_le_bytes());
                        if (fl & MF_POPUP) == 0 {
                            menu.extend_from_slice(&1u16.to_le_bytes());
                        }
                        menu.extend_from_slice(&[b'M', 0, 0, 0]);
                    }
                }
                rng.mutate_in_place(&mut menu);
                let _ = parse_menu_template(&menu);
            } else {
                let _ = parse_menu_template(&raw);
            }

            let manifest = build_seed_manifest(&mut rng);
            let _ = decode_manifest(&manifest);
            let _ = decode_manifest_text(&manifest);
            if let Ok(s) = std::str::from_utf8(&manifest) {
                let _ = decode_manifest_xml(s);
                let _ = parse_manifest_info(s);
            }
            let _ = parse_version_info(&raw);
            let _ = parse_vs_fixed_file_info(&raw);
            let _ = parse_string_table_block(1 + (rng.next_u32() % 16), &raw);
            let _ = decode_accelerator_table(&raw);

            // 3. .rsrc directory fuzzing with explicit cycle/string flags
            if raw.len() >= 24 {
                write_u16(&mut raw, 12, rng.next_u16() & 7);
                write_u16(&mut raw, 14, rng.next_u16() & 7);
                let flag = if (rng.next_u8() & 1) == 0 {
                    IMAGE_RESOURCE_DATA_IS_DIRECTORY
                } else {
                    IMAGE_RESOURCE_NAME_IS_STRING
                };
                write_u32(&mut raw, 20, flag | (rng.next_u32() & 0xFF));
                let _ = list_resource_types(&raw, 0, raw.len() as u32);
                let _ = list_resources(&raw, 0, raw.len() as u32);
            }

            // 4. pdata_isa: x86-64 decoder, rewrite, unwind info, AMD ISA software emulators
            let code = rng.bytes_up_to(128);
            let scan = scan_code_buffer_amd_isa(&code, rng.next_u32());
            let mut mapped_code = vec![0x90u8; 256];
            let copy_len = code.len().min(mapped_code.len());
            mapped_code[..copy_len].copy_from_slice(&code[..copy_len]);
            let _ = rewrite_amd_isa_in_mapped_image(&mut mapped_code, &scan, Some(128), None);

            let _ = parse_unwind_info(&raw, rng.next_usize(raw.len().saturating_add(1)));
            let rf = RuntimeFunction {
                begin_rva: rng.next_u32(),
                end_rva: rng.next_u32(),
                unwind_info_rva: rng.next_u32(),
            };
            let mut normalized = [rf];
            normalize_runtime_functions(&mut normalized);
            let _ = lookup_runtime_function(&normalized, rng.next_u32());
            let _ = resolve_unwind_info(&raw, rf);
            let _ = resolve_unwind_chain(&raw, rf);

            let mut cl_buf = vec![0xAAu8; 128];
            let _ = emulate_clzero(&mut cl_buf, rng.next_usize(192));
            let _ = emulate_extrq_imm(
                u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64),
                rng.next_u8(),
                rng.next_u8(),
            );
            let _ = emulate_extrq_reg(u128::from(rng.next_u64()), u128::from(rng.next_u64()));
            let _ = emulate_insertq_imm(
                u128::from(rng.next_u64()),
                u128::from(rng.next_u64()),
                rng.next_u8(),
                rng.next_u8(),
            );
            let _ = emulate_insertq_reg(
                u128::from(rng.next_u64()),
                u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64),
            );

            // 5. debug_exports + reloc + delay_import helpers + LoadConfig helpers
            let _ = parse_codeview_rsds(&raw);
            if let Ok(s) = std::str::from_utf8(&raw) {
                let _ = parse_forwarder_string(s);
                let _ = strip_pdb_directory_prefix(s);
            }
            if case % 12 == 0 {
                let mut rsds = b"RSDS".to_vec();
                rsds.extend_from_slice(&raw);
                let _ = parse_codeview_rsds(&rsds);
            }

            let gf = GuardFlags::from_raw(rng.next_u32());
            let _ = gf.cf_function_table_stride();
            let _ = LoadConfig64::va_to_rva(rng.next_u64(), rng.next_u64());

            let reloc_tbl = BaseRelocationTable {
                blocks: vec![BaseRelocationBlock {
                    page_rva: rng.next_u32() & 0x0FFF,
                    block_size: 12,
                    entries: vec![BaseRelocationEntry {
                        kind: RelocationType::from_raw(rng.next_u16() & 0x0F),
                        offset: rng.next_u16() & 0x0FFF,
                        rva: rng.next_u32() & 0x01FF,
                    }],
                }],
                total_entries: 1,
            };
            let mut reloc_img = vec![0u8; 256];
            let _ = apply_base_relocations(
                &mut reloc_img,
                &reloc_tbl,
                rng.next_u64(),
                rng.next_u64(),
                None,
            );

            let legacy_desc = LegacyDelayDesc {
                attributes: 1,
                uses_rva: true,
                dll_name: "kernel32.dll".to_owned(),
                canonical_dll_name: "kernel32.dll".to_owned(),
                module_handle_rva: rng.next_u32() & 0x01FF,
                iat_rva: rng.next_u32() & 0x01FF,
                int_rva: 0,
                bound_iat_rva: 0,
                unload_iat_rva: 0,
                timestamp: 0,
                symbols: vec![ImportSymbol::ByOrdinal(1)],
            };
            let _ = find_delay_import_slot(std::slice::from_ref(&legacy_desc), rng.next_u32());
            let _ = patch_delay_slot_in_image(
                &mut reloc_img,
                &legacy_desc,
                rng.next_usize(4),
                &ImportSymbol::ByOrdinal(1),
                0x1000,
                0x2000,
            );

            if case % 20 == 0 {
                let dir = ExportDirectory {
                    characteristics: 0,
                    time_date_stamp: 0,
                    major_version: 0,
                    minor_version: 0,
                    dll_name: "a.dll".to_owned(),
                    ordinal_base: 1,
                    number_of_functions: 1,
                    number_of_names: 1,
                    entries: vec![ExportEntry {
                        ordinal: 1,
                        name: Some("Foo".to_owned()),
                        aliases: Vec::new(),
                        target: ExportTarget::Forwarded {
                            dll: "a".to_owned(),
                            symbol: ForwardedSymbol::Name("Foo".to_owned()),
                        },
                    }],
                };
                let _ = resolve_export_chain(&dir, &ForwardedSymbol::Name("Foo".to_owned()), |d| {
                    if d.eq_ignore_ascii_case("a.dll") || d.eq_ignore_ascii_case("a") {
                        Some(&dir)
                    } else {
                        None
                    }
                });
            }
        }
    });
}
