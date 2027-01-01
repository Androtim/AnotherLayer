#![forbid(unsafe_code)]
//! Entry #344: PE64 `.rsrc` Resource Directory, `RT_MANIFEST` (DPI awareness & `longPathAware`),
//! `RT_VERSION` (`VS_FIXEDFILEINFO`), Security/Authenticode `WIN_CERTIFICATE`, Reloc/TLS/Debug
//! bounds hardening tests plus **3,500 deterministic fuzz cases** (including `al-core`
//! crash-report sanitization and plugin-ABI validation).

use al_core::plugin_abi::{AlPluginCapabilities, PluginManifest};
use al_core::{
    sanitize_crash_text, sanitize_path_or_label, CompiledShaderHashEntry, CrashDiagnosticBundle,
    FaultContext, FlightRecorder, HardwareProbeSummary, HostCpuFeatures, ProvenanceMetadata,
    RunKind,
};
use al_loader::debug_exports::{
    parse_codeview_rsds, parse_debug_directory, parse_debug_directory_from_mapped,
    IMAGE_DEBUG_DIRECTORY_SIZE, IMAGE_DEBUG_TYPE_CODEVIEW, IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS,
};
use al_loader::reloc::parse_base_relocations;
use al_loader::resources::{
    extract_manifest_info, extract_manifest_info_in_pe, extract_manifest_utf8,
    extract_version_info, find_resource, list_resource_types, list_resources, parse_manifest_info,
    parse_vs_fixed_file_info, ApplicationManifestInfo, DpiAwareness,
    CREATEPROCESS_MANIFEST_RESOURCE_ID, IMAGE_RESOURCE_DATA_IS_DIRECTORY,
    IMAGE_RESOURCE_NAME_IS_STRING, LANG_EN_US, MAX_MANIFEST_XML_DEPTH, MAX_MANIFEST_XML_TAGS,
    RT_MANIFEST, RT_VERSION, VS_FFI_SIGNATURE, VS_FIXEDFILEINFO_SIZE,
};
use al_loader::security::{
    parse_security_directory, validate_security_directory_bounds, MAX_SECURITY_CERTIFICATES,
    WIN_CERTIFICATE_HEADER_SIZE, WIN_CERT_REVISION_2_0, WIN_CERT_TYPE_PKCS_SIGNED_DATA,
    WIN_CERT_TYPE_X509,
};
use al_loader::tls::{parse_static_tls, parse_static_tls_from_mapped};
use al_loader::{
    Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DEBUG,
    IMAGE_DIRECTORY_ENTRY_RESOURCE, IMAGE_DIRECTORY_ENTRY_SECURITY, IMAGE_DIRECTORY_ENTRY_TLS,
    IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE,
};
use std::time::Instant;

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

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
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

fn build_pe64_single_section(
    section_name: &[u8],
    section_va: u32,
    section_data: &[u8],
    dir_index: Option<usize>,
    dir_va: u32,
    dir_size: u32,
) -> Vec<u8> {
    let raw_len = section_data.len().max(0x200).div_ceil(0x200) * 0x200;
    let virt_pages = (raw_len as u32).div_ceil(0x1000) * 0x1000;
    let size_of_image = section_va + virt_pages;
    let mut pe = vec![0u8; 0x400 + raw_len];

    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, 0x80);
    write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 1);
    write_u16(&mut pe, coff + 16, 240);
    write_u16(&mut pe, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut pe, opt + 16, section_va);
    write_u64(&mut pe, opt + 24, 0x0000_0001_4000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(&mut pe, opt + 56, size_of_image);
    write_u32(&mut pe, opt + 60, 0x400);
    write_u16(&mut pe, opt + 68, 2);
    write_u32(&mut pe, opt + 108, 16);

    if let Some(idx) = dir_index {
        let dd_off = opt + 112 + idx * 8;
        write_u32(&mut pe, dd_off, dir_va);
        write_u32(&mut pe, dd_off + 4, dir_size);
    }

    let sec = opt + 240;
    let name_len = section_name.len().min(8);
    pe[sec..sec + name_len].copy_from_slice(&section_name[..name_len]);
    write_u32(&mut pe, sec + 8, section_data.len().max(0x10) as u32);
    write_u32(&mut pe, sec + 12, section_va);
    write_u32(&mut pe, sec + 16, raw_len as u32);
    write_u32(&mut pe, sec + 20, 0x400);
    write_u32(&mut pe, sec + 36, 0x4000_0040);

    pe[0x400..0x400 + section_data.len()].copy_from_slice(section_data);
    pe
}

fn build_rsrc_with_manifest(rsrc_rva: u32, xml: &[u8]) -> (Vec<u8>, u32) {
    // Root(16+8) + NameDir(16+8) + LangDir(16+8) + DataEntry(16) + xml
    let root = 0usize;
    let name_dir = 24usize;
    let lang_dir = 48usize;
    let data_entry = 72usize;
    let xml_off = 88usize;
    let mut buf = vec![0u8; xml_off + xml.len()];

    write_u16(&mut buf, root + 14, 1);
    write_u32(&mut buf, root + 16, RT_MANIFEST);
    write_u32(
        &mut buf,
        root + 20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | (name_dir as u32),
    );

    write_u16(&mut buf, name_dir + 14, 1);
    write_u32(&mut buf, name_dir + 16, CREATEPROCESS_MANIFEST_RESOURCE_ID);
    write_u32(
        &mut buf,
        name_dir + 20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | (lang_dir as u32),
    );

    write_u16(&mut buf, lang_dir + 14, 1);
    write_u32(&mut buf, lang_dir + 16, u32::from(LANG_EN_US));
    write_u32(&mut buf, lang_dir + 20, data_entry as u32);

    write_u32(&mut buf, data_entry, rsrc_rva + (xml_off as u32));
    write_u32(&mut buf, data_entry + 4, xml.len() as u32);
    write_u32(&mut buf, data_entry + 8, 65001);
    buf[xml_off..].copy_from_slice(xml);

    let sz = buf.len() as u32;
    (buf, sz)
}

#[test]
fn entry344_manifest_dpi_awareness_modes_precedence_and_long_path() {
    let cases: &[(&str, DpiAwareness, Option<bool>, bool)] = &[
        (
            r#"<?xml version="1.0" encoding="UTF-8"?>
            <assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
              <application xmlns="urn:schemas-microsoft-com:asm.v3">
                <windowsSettings>
                  <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true</dpiAware>
                  <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2, PerMonitor</dpiAwareness>
                  <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
                </windowsSettings>
              </application>
            </assembly>"#,
            DpiAwareness::PerMonitorV2,
            Some(true),
            true,
        ),
        (
            r#"<assembly><asmv3:windowsSettings>
                <ws2:dpiAwareness>permonitor</ws2:dpiAwareness>
                <ws2:longPathAware>false</ws2:longPathAware>
            </asmv3:windowsSettings></assembly>"#,
            DpiAwareness::PerMonitor,
            Some(false),
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAware>true/pm</dpiAware></windowsSettings></assembly>"#,
            DpiAwareness::PerMonitor,
            None,
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAware>true</dpiAware></windowsSettings></assembly>"#,
            DpiAwareness::System,
            None,
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAwareness>system</dpiAwareness></windowsSettings></assembly>"#,
            DpiAwareness::System,
            None,
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAware>false</dpiAware></windowsSettings></assembly>"#,
            DpiAwareness::Unaware,
            None,
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAwareness>unaware</dpiAwareness></windowsSettings></assembly>"#,
            DpiAwareness::Unaware,
            None,
            true,
        ),
        (
            // Commented-out spoofed PerMonitorV2 must be ignored.
            r#"<assembly><!-- <dpiAwareness>PerMonitorV2</dpiAwareness> -->
               <windowsSettings><dpiAware>false</dpiAware></windowsSettings></assembly>"#,
            DpiAwareness::Unaware,
            None,
            true,
        ),
        (
            // Comment + CDATA inside element text.
            "\u{FEFF}<assembly><dpiAwareness><!-- hdr --><![CDATA[PerMonitorV2]]></dpiAwareness><longPathAware>1</longPathAware></assembly>",
            DpiAwareness::PerMonitorV2,
            Some(true),
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAwareness>gdiScaled, UnknownMode</dpiAwareness></windowsSettings></assembly>"#,
            DpiAwareness::Unknown,
            None,
            true,
        ),
        (
            r#"<assembly><windowsSettings><dpiAwareness>UnknownMode</dpiAwareness><dpiAware>true</dpiAware></windowsSettings></assembly>"#,
            DpiAwareness::System,
            None,
            true,
        ),
    ];

    for (idx, (xml, expected_dpi, expected_long_path, expected_root)) in cases.iter().enumerate() {
        let info: ApplicationManifestInfo =
            parse_manifest_info(xml).unwrap_or_else(|e| panic!("case {idx} failed: {e}"));
        assert_eq!(info.dpi_awareness, *expected_dpi, "case {idx} dpi mismatch");
        assert_eq!(
            info.long_path_aware, *expected_long_path,
            "case {idx} longPathAware"
        );
        assert_eq!(info.has_assembly_root, *expected_root, "case {idx} root");
        assert_eq!(info.dpi_awareness.to_string(), expected_dpi.as_str());
    }

    // Extract from both raw PE64 and flat mapped image.
    let xml = br#"<assembly manifestVersion="1.0"><windowsSettings><dpiAwareness>PerMonitorV2</dpiAwareness><longPathAware>true</longPathAware></windowsSettings></assembly>"#;
    let (rsrc, rsrc_sz) = build_rsrc_with_manifest(0x2000, xml);
    let pe_bytes = build_pe64_single_section(
        b".rsrc",
        0x2000,
        &rsrc,
        Some(IMAGE_DIRECTORY_ENTRY_RESOURCE),
        0x2000,
        rsrc_sz,
    );
    let pe = Pe64Image::parse(&pe_bytes).expect("PE parses");
    let raw_info = extract_manifest_info_in_pe(&pe_bytes, &pe)
        .expect("extract raw")
        .expect("manifest present");
    assert_eq!(raw_info.dpi_awareness, DpiAwareness::PerMonitorV2);
    assert_eq!(raw_info.long_path_aware, Some(true));

    let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map PE");
    let map_info = extract_manifest_info(&mapped, 0x2000, rsrc_sz)
        .expect("extract mapped")
        .expect("manifest present");
    assert_eq!(map_info, raw_info);

    // Reject malformed XML: NUL, unclosed comment, unclosed CDATA, unclosed tag, depth bomb, tag bomb.
    assert!(parse_manifest_info("<assembly>\0</assembly>").is_err());
    assert!(parse_manifest_info("<assembly><!-- unclosed").is_err());
    assert!(parse_manifest_info("<assembly><![CDATA[unclosed").is_err());
    assert!(parse_manifest_info("<assembly><dpiAwareness>PerMonitorV2").is_err());
    assert!(parse_manifest_info("<>").is_err());
    assert!(parse_manifest_info("</ >").is_err());
    let deep = format!(
        "{}{}",
        "<a>".repeat(MAX_MANIFEST_XML_DEPTH + 2),
        "</a>".repeat(MAX_MANIFEST_XML_DEPTH + 2)
    );
    assert!(parse_manifest_info(&deep).is_err());
    let many_tags = "<a/>".repeat(MAX_MANIFEST_XML_TAGS + 2);
    assert!(parse_manifest_info(&many_tags).is_err());
}

#[test]
fn entry344_security_directory_win_certificate_bounds_and_loop_guards() {
    let base = build_pe64_single_section(b".rdata", 0x2000, &[0u8; 32], None, 0, 0);
    let sec_off = base.len(); // 0x600 (8-byte aligned, past SizeOfHeaders 0x400)
    assert_eq!(sec_off % 8, 0);

    // Two valid WIN_CERTIFICATE entries:
    // Entry 0: len = 13 (8 header + 5 payload), padded to 16 bytes
    // Entry 1: len = 16 (8 header + 8 payload)
    let mut cert_table = vec![0u8; 32];
    write_u32(&mut cert_table, 0, 13);
    write_u16(&mut cert_table, 4, WIN_CERT_REVISION_2_0);
    write_u16(&mut cert_table, 6, WIN_CERT_TYPE_PKCS_SIGNED_DATA);
    cert_table[8..13].copy_from_slice(b"PKCS7");

    write_u32(&mut cert_table, 16, 16);
    write_u16(&mut cert_table, 20, WIN_CERT_REVISION_2_0);
    write_u16(&mut cert_table, 22, WIN_CERT_TYPE_X509);
    cert_table[24..32].copy_from_slice(b"X509DATA");

    let mut signed = base.clone();
    signed.extend_from_slice(&cert_table);
    let opt = 0x80 + 4 + 20;
    let dd_sec = opt + 112 + IMAGE_DIRECTORY_ENTRY_SECURITY * 8;
    write_u32(&mut signed, dd_sec, sec_off as u32);
    write_u32(&mut signed, dd_sec + 4, cert_table.len() as u32);

    let pe = Pe64Image::parse(&signed).expect("signed PE parses");
    assert_eq!(
        validate_security_directory_bounds(&signed, &pe).unwrap(),
        Some((sec_off, sec_off + cert_table.len()))
    );
    let certs = parse_security_directory(&signed, &pe).expect("certs parse");
    assert_eq!(certs.len(), 2);
    assert!(certs[0].is_authenticode_pkcs7());
    assert_eq!(certs[0].payload(&signed), Some(&b"PKCS7"[..]));
    assert!(!certs[1].is_authenticode_pkcs7());
    assert_eq!(certs[1].payload(&signed), Some(&b"X509DATA"[..]));

    // Overlapping PE headers must be rejected.
    let mut overlap = signed.clone();
    write_u32(&mut overlap, dd_sec, 0x100);
    let pe_ov = Pe64Image::parse(&overlap).unwrap();
    assert!(parse_security_directory(&overlap, &pe_ov).is_err());

    // Unaligned file offset must be rejected.
    let mut unaligned = signed.clone();
    write_u32(&mut unaligned, dd_sec, (sec_off + 4) as u32);
    let pe_ua = Pe64Image::parse(&unaligned).unwrap();
    assert!(parse_security_directory(&unaligned, &pe_ua).is_err());

    // Zero dwLength (infinite-loop guard) and dwLength < 8 must be rejected.
    for bad_len in [0u32, 4, 7, 33, u32::MAX] {
        let mut bad = signed.clone();
        write_u32(&mut bad, sec_off, bad_len);
        let pe_bad = Pe64Image::parse(&bad).unwrap();
        assert!(
            parse_security_directory(&bad, &pe_bad).is_err(),
            "dwLength={bad_len} must fail"
        );
    }

    // Overflowing offset + size must be rejected.
    let mut ovf = signed.clone();
    write_u32(&mut ovf, dd_sec, u32::MAX - 7);
    write_u32(&mut ovf, dd_sec + 4, 16);
    let pe_ovf = Pe64Image::parse(&ovf).unwrap();
    assert!(parse_security_directory(&ovf, &pe_ovf).is_err());

    // Exceeding MAX_SECURITY_CERTIFICATES cap must be rejected.
    let mut many = base;
    let count = MAX_SECURITY_CERTIFICATES + 1;
    let mut many_certs = vec![0u8; count * WIN_CERTIFICATE_HEADER_SIZE];
    for i in 0..count {
        let off = i * WIN_CERTIFICATE_HEADER_SIZE;
        write_u32(&mut many_certs, off, WIN_CERTIFICATE_HEADER_SIZE as u32);
        write_u16(&mut many_certs, off + 4, WIN_CERT_REVISION_2_0);
        write_u16(&mut many_certs, off + 6, WIN_CERT_TYPE_X509);
    }
    many.extend_from_slice(&many_certs);
    write_u32(&mut many, dd_sec, sec_off as u32);
    write_u32(&mut many, dd_sec + 4, many_certs.len() as u32);
    let pe_many = Pe64Image::parse(&many).unwrap();
    assert!(parse_security_directory(&many, &pe_many).is_err());
}

#[test]
fn entry344_reloc_tls_and_debug_bounds_edge_cases() {
    // Reloc: non-zero PageRVA with zero SizeOfBlock must fail (no infinite loop).
    let mut reloc_data = vec![0u8; 16];
    write_u32(&mut reloc_data, 0, 0x1000);
    write_u32(&mut reloc_data, 4, 0);
    let pe_bytes = build_pe64_single_section(
        b".reloc",
        0x2000,
        &reloc_data,
        Some(IMAGE_DIRECTORY_ENTRY_BASERELOC),
        0x2000,
        16,
    );
    let pe = Pe64Image::parse(&pe_bytes).unwrap();
    assert!(parse_base_relocations(&pe_bytes, &pe).is_err());

    // Reloc: HIGHADJ missing trailing 16-bit parameter slot must fail.
    let mut highadj = vec![0u8; 10];
    write_u32(&mut highadj, 0, 0x1000);
    write_u32(&mut highadj, 4, 10);
    write_u16(&mut highadj, 8, 4u16 << 12);
    let pe_ha = build_pe64_single_section(
        b".reloc",
        0x2000,
        &highadj,
        Some(IMAGE_DIRECTORY_ENTRY_BASERELOC),
        0x2000,
        10,
    );
    let parsed_ha = Pe64Image::parse(&pe_ha).unwrap();
    assert!(parse_base_relocations(&pe_ha, &parsed_ha).is_err());

    // TLS: parse_static_tls_from_mapped rejects directory past SizeOfImage even if slice is larger.
    let tls_data = vec![0u8; 40];
    let pe_tls = build_pe64_single_section(
        b".tls",
        0x2000,
        &tls_data,
        Some(IMAGE_DIRECTORY_ENTRY_TLS),
        0x2FF0, // 0x2FF0 + 40 > 0x3000 (SizeOfImage)
        40,
    );
    let parsed_tls = Pe64Image::parse(&pe_tls).unwrap();
    let padded_mapped = vec![0u8; 0x4000]; // larger than SizeOfImage (0x3000)
    assert!(
        parse_static_tls_from_mapped(&padded_mapped, &parsed_tls, 0x1_4000_0000, None).is_err()
    );

    // Debug: truncated CodeView RSDS and truncated EX_DLLCHARACTERISTICS fail cleanly.
    let mut dbg = vec![0u8; IMAGE_DEBUG_DIRECTORY_SIZE + 8];
    write_u32(&mut dbg, 12, IMAGE_DEBUG_TYPE_CODEVIEW);
    write_u32(&mut dbg, 16, 4); // < 24-byte RSDS header
    write_u32(&mut dbg, 20, 0x2000 + IMAGE_DEBUG_DIRECTORY_SIZE as u32);
    write_u32(&mut dbg, 24, 0x400 + IMAGE_DEBUG_DIRECTORY_SIZE as u32);
    let pe_dbg = build_pe64_single_section(
        b".rdata",
        0x2000,
        &dbg,
        Some(IMAGE_DIRECTORY_ENTRY_DEBUG),
        0x2000,
        IMAGE_DEBUG_DIRECTORY_SIZE as u32,
    );
    let parsed_dbg = Pe64Image::parse(&pe_dbg).unwrap();
    assert!(parse_debug_directory(&pe_dbg, &parsed_dbg).is_err());

    let mut ex_dbg = vec![0u8; IMAGE_DEBUG_DIRECTORY_SIZE + 4];
    write_u32(&mut ex_dbg, 12, IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS);
    write_u32(&mut ex_dbg, 16, 2); // < 4 bytes
    write_u32(&mut ex_dbg, 20, 0x2000 + IMAGE_DEBUG_DIRECTORY_SIZE as u32);
    write_u32(&mut ex_dbg, 24, 0x400 + IMAGE_DEBUG_DIRECTORY_SIZE as u32);
    let pe_ex = build_pe64_single_section(
        b".rdata",
        0x2000,
        &ex_dbg,
        Some(IMAGE_DIRECTORY_ENTRY_DEBUG),
        0x2000,
        IMAGE_DEBUG_DIRECTORY_SIZE as u32,
    );
    let parsed_ex = Pe64Image::parse(&pe_ex).unwrap();
    assert!(parse_debug_directory(&pe_ex, &parsed_ex).is_err());
}

#[test]
fn entry344_core_crash_sanitization_and_plugin_json_limits() {
    // Quoted Windows path with spaces must not leak middle folder names.
    let scrubbed = sanitize_crash_text(
        r#"Failed loading "C:\Users\alice\My Secret Project\sub\bad_mod.dll", retrying"#,
    );
    assert!(!scrubbed.contains("alice"), "leaked alice: {scrubbed}");
    assert!(!scrubbed.contains("Secret"), "leaked Secret: {scrubbed}");
    assert!(scrubbed.contains("<redacted>/bad_mod.dll"), "{scrubbed}");

    // file:// URI and single-backslash root-relative Windows path must be redacted.
    let uri_scrub = sanitize_path_or_label("file:///D:/private/vault/asset.spv");
    assert_eq!(uri_scrub, "<redacted>/asset.spv");
    let root_bs = sanitize_path_or_label(r"\private\vault\mod.dll");
    assert_eq!(root_bs, "<redacted>/mod.dll");

    // Non-finite or out-of-range pressure_0_1 must clamp strictly into [0.0, 1.0].
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry344-core",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let mut snap = rec.snapshot(4);
    snap.memory.pressure_0_1 = 42.5;
    let bundle = CrashDiagnosticBundle::builder(
        &snap,
        FaultContext::new(
            0xC000_0005,
            "AV",
            0,
            0,
            0,
            "C:\\Users\\bob\\x.dll",
            1,
            "boom",
        ),
    )
    .with_hardware_probe(HardwareProbeSummary::default())
    .with_shader_hashes(vec![CompiledShaderHashEntry {
        shader_name: "file:///E:/secret/fs.alsc".to_owned(),
        stage: "Fragment".to_owned(),
        key_sha256: "00".to_owned(),
        spirv_sha256: "11".to_owned(),
        cache_hit: false,
        elapsed_us: 10,
    }])
    .build();
    assert_eq!(bundle.pressure_0_1, 1.0);
    let json = bundle.to_json();
    assert!(json.contains("\"pressure_0_1\": 1.0000"));
    assert!(!json.contains("bob"));
    assert!(!json.contains("secret"));

    // Unknown capability bits must be rejected (bits 0..=7 are defined in ABI v1/v2).
    for bit in 8u32..32 {
        assert!(AlPluginCapabilities::from_bits(1u32 << bit).is_none());
    }

    // Flat JSON array exceeding MAX_NODES (65_536) must fail cleanly.
    let mut huge_json = String::from(
        r#"{"id":"p","name":"P","version":"1","abi_version":1,"entry_library":"p.dll","capabilities":[],"extra":["#,
    );
    for i in 0..70_000 {
        if i > 0 {
            huge_json.push(',');
        }
        huge_json.push('0');
    }
    huge_json.push_str("]}");
    assert!(PluginManifest::parse_str(&huge_json).is_err());
}

#[test]
fn entry344_deterministic_3500_fuzz_cases() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0344_CAFE_BABE_F00D);
    let mut total_cases = 0usize;

    // 1) 1,000 .rsrc directory tree + VS_FIXEDFILEINFO fuzz cases (cycles, depth bombs, DAGs, UTF-16).
    for case_idx in 0..1_000usize {
        let len = 16 + rng.next_usize(384);
        let mut buf = vec![0u8; len];
        if case_idx % 4 == 0 {
            // Structured 3-level header with mutated offsets/cycles/counts.
            write_u16(&mut buf, 12, rng.next_u16() % 6);
            write_u16(&mut buf, 14, rng.next_u16() % 6);
            let max_entries = (len.saturating_sub(16)) / 8;
            for i in 0..max_entries.min(8) {
                let off = 16 + i * 8;
                let key = match rng.next_usize(4) {
                    0 => RT_MANIFEST,
                    1 => RT_VERSION,
                    2 => IMAGE_RESOURCE_NAME_IS_STRING | (rng.next_u32() % (len as u32 + 32)),
                    _ => rng.next_u32(),
                };
                let target = if rng.next_usize(3) == 0 {
                    IMAGE_RESOURCE_DATA_IS_DIRECTORY | (rng.next_u32() % (len as u32 + 32))
                } else {
                    rng.next_u32() % (len as u32 + 64)
                };
                write_u32(&mut buf, off, key);
                write_u32(&mut buf, off + 4, target);
            }
        } else if case_idx % 4 == 1 {
            // Mutated VS_VERSIONINFO / VS_FIXEDFILEINFO payload.
            rng.fill_bytes(&mut buf);
            if buf.len() >= 64 {
                let wlen = (6 + rng.next_usize(buf.len() - 5)) as u16;
                write_u16(&mut buf, 0, wlen);
                write_u16(&mut buf, 2, (rng.next_usize(80)) as u16);
                write_u16(&mut buf, 4, (rng.next_usize(3)) as u16);
                if rng.next_usize(2) == 0 {
                    for (j, u) in "VS_VERSION_INFO\0".encode_utf16().enumerate() {
                        write_u16(&mut buf, 6 + j * 2, u);
                    }
                    write_u32(&mut buf, 40, VS_FFI_SIGNATURE);
                }
            }
            let _ = parse_vs_fixed_file_info(&buf);
            total_cases += 1;
            continue;
        } else {
            rng.fill_bytes(&mut buf);
        }

        let sz = buf.len() as u32;
        let _ = list_resource_types(&buf, 0, sz);
        let _ = list_resources(&buf, 0, sz);
        let _ = find_resource(&buf, 0, sz, RT_VERSION, 1u32, 0);
        let _ = extract_version_info(&buf, 0, sz);
        let _ = extract_manifest_utf8(&buf, 0, sz);
        let _ = extract_manifest_info(&buf, 0, sz);
        total_cases += 1;
    }

    // 2) 800 RT_MANIFEST XML fuzz cases.
    const XML_FRAGS: &[&str] = &[
        "<?xml version=\"1.0\"?>",
        "<assembly>",
        "</assembly>",
        "<asmv3:windowsSettings>",
        "</asmv3:windowsSettings>",
        "<ws2:dpiAwareness>",
        "</ws2:dpiAwareness>",
        "<dpiAware>",
        "</dpiAware>",
        "<ws2:longPathAware>",
        "</ws2:longPathAware>",
        "PerMonitorV2",
        "PerMonitor",
        "System",
        "Unaware",
        "True/PM",
        "true",
        "false",
        ",",
        "<!--",
        "-->",
        "<![CDATA[",
        "]]>",
        "<a/>",
        "<a>",
        "</a>",
        "<>",
        "\u{FEFF}",
        "\0",
        "日本語",
        "attr=\"x>y\"",
    ];
    for _ in 0..800 {
        let mut s = String::new();
        let count = rng.next_usize(16);
        for _ in 0..count {
            s.push_str(XML_FRAGS[rng.next_usize(XML_FRAGS.len())]);
            if rng.next_usize(5) == 0 {
                s.push(' ');
            }
        }
        if let Ok(info) = parse_manifest_info(&s) {
            assert!(!info.dpi_awareness.as_str().is_empty());
        }
        total_cases += 1;
    }

    // 3) 600 Security / WIN_CERTIFICATE fuzz cases.
    for _ in 0..600 {
        let tail_len = rng.next_usize(96);
        let mut extra = vec![0u8; tail_len];
        rng.fill_bytes(&mut extra);
        if extra.len() >= 8 && rng.next_usize(2) == 0 {
            let l = (rng.next_usize(extra.len() + 16)) as u32;
            write_u32(&mut extra, 0, l);
            write_u16(&mut extra, 4, WIN_CERT_REVISION_2_0);
            write_u16(&mut extra, 6, rng.next_u16() % 6);
        }
        let mut pe_bytes = build_pe64_single_section(b".rdata", 0x2000, &[0u8; 16], None, 0, 0);
        let sec_off = match rng.next_usize(5) {
            0 => pe_bytes.len() as u32,
            1 => (pe_bytes.len() + 3) as u32, // unaligned
            2 => 0x100,                       // overlaps headers
            3 => u32::MAX - 4,                // overflow
            _ => rng.next_u32(),
        };
        let sec_sz = match rng.next_usize(4) {
            0 => tail_len as u32,
            1 => rng.next_u32() % 128,
            _ => rng.next_u32(),
        };
        pe_bytes.extend_from_slice(&extra);
        let dd_sec = 0x80 + 4 + 20 + 112 + IMAGE_DIRECTORY_ENTRY_SECURITY * 8;
        write_u32(&mut pe_bytes, dd_sec, sec_off);
        write_u32(&mut pe_bytes, dd_sec + 4, sec_sz);
        if let Ok(pe) = Pe64Image::parse(&pe_bytes) {
            let _ = validate_security_directory_bounds(&pe_bytes, &pe);
            let _ = parse_security_directory(&pe_bytes, &pe);
        }
        total_cases += 1;
    }

    // 4) 600 Reloc / TLS / Debug / CodeView fuzz cases.
    for i in 0..600usize {
        let data_len = 8 + rng.next_usize(128);
        let mut data = vec![0u8; data_len];
        rng.fill_bytes(&mut data);
        match i % 3 {
            0 => {
                // Reloc
                if data.len() >= 8 && rng.next_usize(2) == 0 {
                    write_u32(&mut data, 4, (rng.next_usize(40)) as u32);
                }
                let pe_bytes = build_pe64_single_section(
                    b".reloc",
                    0x2000,
                    &data,
                    Some(IMAGE_DIRECTORY_ENTRY_BASERELOC),
                    0x2000,
                    data.len() as u32,
                );
                if let Ok(pe) = Pe64Image::parse(&pe_bytes) {
                    let _ = parse_base_relocations(&pe_bytes, &pe);
                }
            }
            1 => {
                // TLS
                let pe_bytes = build_pe64_single_section(
                    b".tls",
                    0x2000,
                    &data,
                    Some(IMAGE_DIRECTORY_ENTRY_TLS),
                    0x2000,
                    data.len() as u32,
                );
                if let Ok(pe) = Pe64Image::parse(&pe_bytes) {
                    let _ = parse_static_tls(&pe_bytes, &pe, None);
                    if let Ok(mapped) = pe.map_image_buffer(&pe_bytes, None) {
                        let _ = parse_static_tls_from_mapped(
                            &mapped,
                            &pe,
                            pe.optional.image_base,
                            None,
                        );
                    }
                }
            }
            _ => {
                // Debug / CodeView
                let _ = parse_codeview_rsds(&data);
                let _ = parse_debug_directory_from_mapped(&data, 0, data.len() as u32);
                let pe_bytes = build_pe64_single_section(
                    b".rdata",
                    0x2000,
                    &data,
                    Some(IMAGE_DIRECTORY_ENTRY_DEBUG),
                    0x2000,
                    ((data.len() / IMAGE_DEBUG_DIRECTORY_SIZE) * IMAGE_DEBUG_DIRECTORY_SIZE) as u32,
                );
                if let Ok(pe) = Pe64Image::parse(&pe_bytes) {
                    let _ = parse_debug_directory(&pe_bytes, &pe);
                }
            }
        }
        total_cases += 1;
    }

    // 5) 500 al-core crash-report sanitization & plugin-ABI fuzz cases.
    const PATH_FRAGS: &[&str] = &[
        "C:\\Users\\alice\\",
        "\"C:\\Users\\bob\\My Folder\\app.dll\"",
        "file:///D:/private/data.bin",
        "/home/carol/work/",
        "\\secret\\dir\\x.dll",
        "key=C:\\Users\\dave\\file.spv",
        "AppData\\Local\\",
        "日本語/パス",
        " ",
        ",",
        "\"",
        "'",
        "ok_label",
        "\n\t\r",
    ];
    for i in 0..500usize {
        if i % 2 == 0 {
            let mut msg = String::new();
            for _ in 0..1 + rng.next_usize(6) {
                msg.push_str(PATH_FRAGS[rng.next_usize(PATH_FRAGS.len())]);
            }
            let cleaned = sanitize_crash_text(&msg);
            assert!(!cleaned.contains("C:\\Users\\"), "leak in `{cleaned}`");
            assert!(!cleaned.contains("/home/carol/"), "leak in `{cleaned}`");
            assert!(!cleaned.contains("file:///D:/"), "leak in `{cleaned}`");
            let _ = sanitize_path_or_label(&msg);
        } else {
            let bits = rng.next_u32();
            if let Some(cap) = AlPluginCapabilities::from_bits(bits) {
                assert_eq!(cap.bits() & !AlPluginCapabilities::ALL.bits(), 0);
            } else {
                assert_ne!(bits & !AlPluginCapabilities::ALL.bits(), 0);
            }
            let manifest = format!(
                r#"{{"id":"p-{i}","name":"P","version":"1.0","abi_version":{},"entry_library":"{}","capabilities":["{}"]}}"#,
                1 + (rng.next_usize(3)),
                if i % 5 == 0 { "../evil.dll" } else { "ok.dll" },
                if i % 4 == 0 { "bogus" } else { "overlay" },
            );
            let _ = PluginManifest::parse_str(&manifest);
        }
        total_cases += 1;
    }

    assert!(
        total_cases >= 3_000,
        "expected >= 3,000 cases, got {total_cases}"
    );
    assert!(
        start.elapsed().as_secs() < 30,
        "fuzz suite took too long: {:?}",
        start.elapsed()
    );
    // Sanity check VS_FIXEDFILEINFO size constant.
    assert_eq!(VS_FIXEDFILEINFO_SIZE, 52);
}
