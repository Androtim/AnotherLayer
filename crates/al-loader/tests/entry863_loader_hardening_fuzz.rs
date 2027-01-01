//! Entry #863: Deep security, memory-safety, integer-overflow, and ABI hardening
//! regression tests and 2x 1,000-case deterministic fuzz harnesses for `al-loader`.

use al_loader::apiset::parse_apiset_v6_schema;
use al_loader::debug_exports::{
    parse_codeview_rsds, parse_debug_directory_from_mapped, parse_export_directory_from_mapped,
    parse_forwarder_string,
};
use al_loader::delay_imports::parse_delay_imports_from_mapped;
use al_loader::load_config::{
    parse_load_config_from_mapped, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, MIN_LOAD_CONFIG64_SIZE,
};
use al_loader::pdata_isa::{parse_unwind_info, resolve_unwind_chain, RuntimeFunction};
use al_loader::reloc::parse_base_relocations;
use al_loader::resource_decoders::{
    decode_accelerator_table, decode_bitmap, decode_manifest, parse_dialog_template,
    parse_group_icon, parse_icon_image_info, parse_menu_template, parse_string_table_block,
    parse_version_info,
};
use al_loader::resources::{
    find_resource, list_resources, parse_manifest_info, parse_vs_fixed_file_info, ResourceId,
};
use al_loader::security::{parse_security_directory, validate_pkcs7_der_envelope};
use al_loader::tls::{ImageTlsDirectory64, StaticTlsPlan};
use al_loader::{
    Pe64Image, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE,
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

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn build_mapped_pe64_with_load_config(load_cfg: &[u8]) -> Vec<u8> {
    let lc_rva = 0x1000usize;
    let total = lc_rva + load_cfg.len().max(0x200);
    let mut img = vec![0u8; total];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    write_u32(&mut img, 0x3C, e_lfanew as u32);
    write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 1);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, 0x0000_0001_4000_0000);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, total as u32);
    write_u32(&mut img, opt + 60, 0x400);
    write_u32(&mut img, opt + 108, 16);

    let dd_off = opt + 112 + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8;
    write_u32(&mut img, dd_off, lc_rva as u32);
    write_u32(&mut img, dd_off + 4, load_cfg.len() as u32);

    img[lc_rva..lc_rva + load_cfg.len()].copy_from_slice(load_cfg);
    img
}

#[test]
fn entry863_load_config_table_va_overflow_rejected() {
    let mut lc = vec![0u8; 160];
    let lc_len = lc.len() as u32;
    write_u32(&mut lc, 0, lc_len);
    // Valid SEHandlerTable + count inside address space must parse cleanly.
    write_u64(&mut lc, 96, 0x0000_0001_4000_2000);
    write_u64(&mut lc, 104, 8);
    let ok_img = build_mapped_pe64_with_load_config(&lc);
    let parsed = parse_load_config_from_mapped(&ok_img)
        .expect("valid load config should parse")
        .expect("load config present");
    assert_eq!(parsed.size, lc.len() as u32);
    assert!(parsed.size as usize >= MIN_LOAD_CONFIG64_SIZE);

    // Table VA near u64::MAX where VA + count * stride wraps around 64-bit space must fail.
    write_u64(&mut lc, 96, u64::MAX - 8);
    write_u64(&mut lc, 104, 4); // 4 * 4 = 16 bytes -> wraps past u64::MAX
    let bad_img = build_mapped_pe64_with_load_config(&lc);
    let err = parse_load_config_from_mapped(&bad_img)
        .expect_err("wrapping LoadConfig table VA + byte_span must be rejected");
    assert!(
        err.to_string().contains("overflows u64"),
        "unexpected error: {err}"
    );
}

#[test]
fn entry863_tls_try_materialize_slot_rejects_oversized_zero_fill() {
    let plan = StaticTlsPlan {
        directory: ImageTlsDirectory64 {
            start_address_of_raw_data: 0,
            end_address_of_raw_data: 0,
            address_of_index: 0,
            address_of_callbacks: 0,
            size_of_zero_fill: u32::MAX,
            characteristics: 0,
        },
        template_data: vec![0xAA; 16],
        zero_fill_bytes: u32::MAX,
        index_rva: None,
        callback_vas: Vec::new(),
        callback_rvas: Vec::new(),
    };
    let err = plan
        .try_materialize_thread_slot()
        .expect_err("oversized TLS slot must be rejected instead of OOM panicking");
    assert!(
        err.to_string().contains("safety cap"),
        "unexpected error: {err}"
    );
    // Non-panicking materialize_thread_slot returns empty on rejected oversized plans.
    assert!(plan.materialize_thread_slot().is_empty());

    // Normal bounded plan materializes accurately.
    let small = StaticTlsPlan {
        template_data: vec![1, 2, 3, 4],
        zero_fill_bytes: 12,
        ..plan
    };
    let slot = small
        .try_materialize_thread_slot()
        .expect("bounded TLS slot should materialize");
    assert_eq!(slot.len(), 16);
    assert_eq!(&slot[..4], &[1, 2, 3, 4]);
    assert!(slot[4..].iter().all(|&b| b == 0));
}

#[test]
fn fuzz_1000_pe64_delay_load_config_debug_export_reloc_security_tls() {
    let mut rng = XorShift64::new(0x0863_10AD_CAFE_0001);
    for case in 0..1_000u32 {
        let len = (rng.next_u32() as usize) % 2048;
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);

        // Stamp valid DOS/PE headers on half the cases to push deeper into directory parsers.
        if (case & 1) == 0 && buf.len() >= 0x200 {
            write_u16(&mut buf, 0, IMAGE_DOS_SIGNATURE);
            write_u32(&mut buf, 0x3C, 0x80);
            write_u32(&mut buf, 0x80, IMAGE_NT_SIGNATURE);
            write_u16(&mut buf, 0x84, IMAGE_FILE_MACHINE_AMD64);
            write_u16(&mut buf, 0x84 + 16, 240);
            write_u16(&mut buf, 0x84 + 20, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
            write_u32(&mut buf, 0x84 + 20 + 108, 16);
        }

        if let Ok(pe) = Pe64Image::parse(&buf) {
            let _ = parse_base_relocations(&buf, &pe);
            let _ = parse_security_directory(&buf, &pe);
            let _ = pe.parse_exports(&buf);
            let _ = pe.parse_delay_imports_table(&buf);
        }

        let rva = rng.next_u32() % (buf.len().max(1) as u32);
        let sz = rng.next_u32() % 512;
        let _ = parse_delay_imports_from_mapped(&buf, rng.next_u64());
        let _ = parse_load_config_from_mapped(&buf);
        let _ = parse_debug_directory_from_mapped(&buf, rva, sz);
        let _ = parse_export_directory_from_mapped(&buf, rva, sz);
        let _ = parse_codeview_rsds(&buf);
        let _ = validate_pkcs7_der_envelope(&buf);
        let _ = parse_apiset_v6_schema(&buf);
        let _ = parse_unwind_info(&buf, rva as usize);
        let _ = resolve_unwind_chain(
            &buf,
            RuntimeFunction {
                begin_rva: rva,
                end_rva: rva.saturating_add(sz),
                unwind_info_rva: rng.next_u32() % (buf.len().max(1) as u32),
            },
        );
        if let Ok(s) = std::str::from_utf8(&buf[..buf.len().min(64)]) {
            let _ = parse_forwarder_string(s);
        }
    }
}

#[test]
fn fuzz_1000_resource_decoders_dialog_menu_bitmap_icon_version_manifest_accel() {
    let mut rng = XorShift64::new(0x0863_5253_5243_0002);
    for case in 0..1_000u32 {
        let len = (rng.next_u32() as usize) % 1024;
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);

        let _ = parse_dialog_template(&buf);
        let _ = parse_string_table_block((case % 16) + 1, &buf);
        let _ = parse_version_info(&buf);
        let _ = parse_vs_fixed_file_info(&buf);
        let _ = parse_group_icon(&buf);
        let _ = parse_icon_image_info(&buf);
        let _ = parse_menu_template(&buf);
        let _ = decode_manifest(&buf);
        let _ = decode_bitmap(&buf);
        let _ = decode_accelerator_table(&buf);

        let rsrc_rva = rng.next_u32() % (buf.len().max(1) as u32);
        let rsrc_size = rng.next_u32() % (buf.len().max(1) as u32);
        let _ = list_resources(&buf, rsrc_rva, rsrc_size);
        let _ = find_resource(
            &buf,
            rsrc_rva,
            rsrc_size,
            ResourceId::Id(case % 32),
            ResourceId::Id(1),
            0,
        );

        // Also fuzz XML manifest scanner with structured tag soup.
        let mut xml = String::with_capacity(128);
        for _ in 0..((case % 24) + 1) {
            let tok = match rng.next_u32() % 12 {
                0 => "<assembly>",
                1 => "</assembly>",
                2 => "<dpiAwareness>PerMonitorV2</dpiAwareness>",
                3 => "<dpiAware>true/pm</dpiAware>",
                4 => "<longPathAware>true</longPathAware>",
                5 => "<requestedExecutionLevel =foo level=\"asInvoker\"/>",
                6 => "<!-- comment -->",
                7 => "<![CDATA[data]]>",
                8 => "<supportedOS Id=\"{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}\"/>",
                9 => "<",
                10 => "</>",
                _ => "text",
            };
            xml.push_str(tok);
        }
        let _ = parse_manifest_info(&xml);
        let _ = decode_manifest(xml.as_bytes());
    }
}
