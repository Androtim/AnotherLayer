#![forbid(unsafe_code)]
//! Entry #395: Pure-Rust PE64 Loader & Resource Decoder hardening tests covering
//! `RT_MANIFEST` (UTF-8 / UTF-16LE XML), `RT_BITMAP` (DIB 1/4/8/24/32-bpp BI_RGB & BI_BITFIELDS),
//! `RT_ACCELERATOR` (`ACCELTABLEENTRY`), Delay-Load Imports (RVA and legacy VA), and TLS
//! Directory callback extraction, plus **4,500 deterministic adversarial fuzz cases**.

use al_loader::delay_import;
use al_loader::delay_imports;
use al_loader::resource_decoders::{
    decode_accelerator_table, decode_bitmap, decode_manifest, decode_manifest_text,
    decode_manifest_xml, extract_decoded_manifest, extract_decoded_manifest_in_pe,
    RequestedExecutionLevel, ACCELTABLEENTRY_SIZE, BITMAPINFOHEADER_SIZE, BITMAPV4HEADER_SIZE,
    BITMAPV5HEADER_SIZE, BI_BITFIELDS, BI_RGB, FALT, FCONTROL, FEND, FNOINVERT, FSHIFT, FVIRTKEY,
    MAX_ACCELERATOR_ENTRIES, MAX_BITMAP_HEIGHT, MAX_BITMAP_PIXELS, MAX_BITMAP_WIDTH,
};
use al_loader::resources::{DpiAwareness, IMAGE_DIRECTORY_ENTRY_RESOURCE, LANG_EN_US, RT_MANIFEST};
use al_loader::tls::{parse_tls_directory, parse_tls_directory_from_mapped, TLS_DIRECTORY64_SIZE};
use al_loader::{
    Pe64Image, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    IMAGE_ORDINAL_FLAG64,
};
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

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&bytes[..n]);
        }
    }
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_i32(buf: &mut [u8], off: usize, val: i32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn encode_utf16le(text: &str, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 2 + 2);
    if with_bom {
        out.extend_from_slice(&[0xFF, 0xFE]);
    }
    for unit in text.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out
}

fn build_dib_header(
    header_size: usize,
    width: i32,
    height: i32,
    bit_count: u16,
    compression: u32,
    colors_used: u32,
) -> Vec<u8> {
    let mut buf = vec![0u8; header_size];
    write_u32(&mut buf, 0, header_size as u32);
    write_i32(&mut buf, 4, width);
    write_i32(&mut buf, 8, height);
    write_u16(&mut buf, 12, 1); // planes
    write_u16(&mut buf, 14, bit_count);
    write_u32(&mut buf, 16, compression);
    write_u32(&mut buf, 32, colors_used);
    buf
}

fn build_accel_bytes(entries: &[(u16, u16, u16, u16)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(entries.len() * ACCELTABLEENTRY_SIZE);
    for &(flags, key, id, pad) in entries {
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&key.to_le_bytes());
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&pad.to_le_bytes());
    }
    out
}

/// Builds a minimal PE64 image with a single `.rsrc` section containing one `RT_MANIFEST`
/// entry (type 24, id 1, language `LANG_EN_US`).
fn build_pe64_with_manifest(manifest_bytes: &[u8]) -> (Vec<u8>, u32, u32) {
    let rsrc_rva = 0x1000u32;
    let mut rsrc = vec![0u8; 0x80];
    // Root directory (offset 0x00): 1 id entry -> type 24 (offset 0x18)
    write_u16(&mut rsrc, 14, 1);
    write_u32(&mut rsrc, 16, RT_MANIFEST);
    write_u32(&mut rsrc, 20, 0x8000_0018);

    // Name directory (offset 0x18): 1 id entry -> id 1 (offset 0x30)
    write_u16(&mut rsrc, 0x18 + 14, 1);
    write_u32(&mut rsrc, 0x18 + 16, 1);
    write_u32(&mut rsrc, 0x18 + 20, 0x8000_0030);

    // Language directory (offset 0x30): 1 id entry -> LANG_EN_US -> data entry (offset 0x48)
    write_u16(&mut rsrc, 0x30 + 14, 1);
    write_u32(&mut rsrc, 0x30 + 16, u32::from(LANG_EN_US));
    write_u32(&mut rsrc, 0x30 + 20, 0x48);

    // Data entry (offset 0x48) pointing to manifest payload at 0x60
    let data_off = 0x60usize;
    write_u32(&mut rsrc, 0x48, rsrc_rva + data_off as u32);
    write_u32(&mut rsrc, 0x4C, manifest_bytes.len() as u32);

    rsrc.resize(data_off, 0);
    rsrc.extend_from_slice(manifest_bytes);

    let rsrc_size = rsrc.len() as u32;
    let raw_size = rsrc.len().div_ceil(0x200) * 0x200;
    rsrc.resize(raw_size, 0);

    let pe = build_single_section_pe64(
        0x1_4000_0000,
        b".rsrc\0\0\0",
        rsrc_rva,
        &rsrc,
        IMAGE_DIRECTORY_ENTRY_RESOURCE,
        rsrc_rva,
        rsrc_size,
    );
    (pe, rsrc_rva, rsrc_size)
}

fn build_single_section_pe64(
    image_base: u64,
    sec_name: &[u8; 8],
    sec_rva: u32,
    sec_data: &[u8],
    dir_index: usize,
    dir_rva: u32,
    dir_size: u32,
) -> Vec<u8> {
    let e_lfanew = 0x80usize;
    let opt_size = 112 + 16 * 8; // 240 bytes
    let sec_hdr_off = e_lfanew + 4 + 20 + opt_size;
    let file_align = 0x200usize;
    let raw_ptr = (sec_hdr_off + 40).div_ceil(file_align) * file_align;
    let sec_vsize = sec_data.len() as u32;
    let sec_raw_size = sec_data.len().div_ceil(file_align) * file_align;
    let size_of_image = sec_rva + ((sec_vsize + 0xFFF) & !0xFFF);

    let mut pe = vec![0u8; raw_ptr + sec_raw_size];
    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, e_lfanew as u32);
    write_u32(&mut pe, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 1); // NumberOfSections
    write_u16(&mut pe, coff + 16, opt_size as u16);

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u64(&mut pe, opt + 24, image_base);
    write_u32(&mut pe, opt + 32, 0x1000); // SectionAlignment
    write_u32(&mut pe, opt + 36, file_align as u32);
    write_u32(&mut pe, opt + 56, size_of_image);
    write_u32(&mut pe, opt + 60, raw_ptr as u32); // SizeOfHeaders
    write_u32(&mut pe, opt + 108, 16); // NumberOfRvaAndSizes

    let dd = opt + 112 + dir_index * 8;
    write_u32(&mut pe, dd, dir_rva);
    write_u32(&mut pe, dd + 4, dir_size);

    pe[sec_hdr_off..sec_hdr_off + 8].copy_from_slice(sec_name);
    write_u32(&mut pe, sec_hdr_off + 8, sec_vsize);
    write_u32(&mut pe, sec_hdr_off + 12, sec_rva);
    write_u32(&mut pe, sec_hdr_off + 16, sec_raw_size as u32);
    write_u32(&mut pe, sec_hdr_off + 20, raw_ptr as u32);
    write_u32(&mut pe, sec_hdr_off + 36, 0x4000_0040);

    pe[raw_ptr..raw_ptr + sec_data.len()].copy_from_slice(sec_data);
    pe
}

fn build_pe64_with_delay_imports(
    image_base: u64,
    uses_rva: bool,
    dll_name: &str,
    sym_name: &str,
    ordinal: u16,
) -> Vec<u8> {
    let sec_rva = 0x1000u32;
    let base_bias = if uses_rva { 0u32 } else { image_base as u32 };
    let mut sec = vec![0u8; 0x200];

    // Layout inside .didat (RVA 0x1000):
    // 0x00: ImgDelayDescr[0] (32B)
    // 0x20: ImgDelayDescr[1] terminator (32B zeros)
    // 0x40: DLL name C-string
    // 0x80: phmod slot (8B)
    // 0x90: pIAT (3 * 8B)
    // 0xB0: pINT (3 * 8B)
    // 0xD0: pBoundIAT (3 * 8B)
    // 0xF0: pUnloadIAT (3 * 8B)
    // 0x120: Hint/Name entry (u16 hint + C-string)
    let desc_size = 64u32;
    let name_off = 0x40usize;
    let hmod_off = 0x80usize;
    let iat_off = 0x90usize;
    let int_off = 0xB0usize;
    let bound_off = 0xD0usize;
    let unload_off = 0xF0usize;
    let hint_name_off = 0x120usize;

    let attrs = if uses_rva { 1u32 } else { 0u32 };
    write_u32(&mut sec, 0, attrs);
    write_u32(&mut sec, 4, base_bias + sec_rva + name_off as u32);
    write_u32(&mut sec, 8, base_bias + sec_rva + hmod_off as u32);
    write_u32(&mut sec, 12, base_bias + sec_rva + iat_off as u32);
    write_u32(&mut sec, 16, base_bias + sec_rva + int_off as u32);
    write_u32(&mut sec, 20, base_bias + sec_rva + bound_off as u32);
    write_u32(&mut sec, 24, base_bias + sec_rva + unload_off as u32);
    write_u32(&mut sec, 28, 0x1234_5678);

    sec[name_off..name_off + dll_name.len()].copy_from_slice(dll_name.as_bytes());
    sec[name_off + dll_name.len()] = 0;

    write_u16(&mut sec, hint_name_off, 42);
    let sym_start = hint_name_off + 2;
    sec[sym_start..sym_start + sym_name.len()].copy_from_slice(sym_name.as_bytes());
    sec[sym_start + sym_name.len()] = 0;

    let int_sym_entry = if uses_rva {
        u64::from(sec_rva + hint_name_off as u32)
    } else {
        image_base + u64::from(sec_rva + hint_name_off as u32)
    };
    let int_ord_entry = IMAGE_ORDINAL_FLAG64 | u64::from(ordinal);
    write_u64(&mut sec, int_off, int_sym_entry);
    write_u64(&mut sec, int_off + 8, int_ord_entry);
    write_u64(&mut sec, int_off + 16, 0);

    build_single_section_pe64(
        image_base,
        b".didat\0\0",
        sec_rva,
        &sec,
        IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
        sec_rva,
        desc_size,
    )
}

fn build_pe64_with_tls(
    image_base: u64,
    template: &[u8],
    zero_fill: u32,
    characteristics: u32,
    callback_rvas: &[u32],
) -> Vec<u8> {
    let sec_rva = 0x1000u32;
    let mut sec = vec![0u8; 0x200];

    // 0x00: IMAGE_TLS_DIRECTORY64 (40B)
    // 0x40: raw template data
    // 0xA0: TLS index (u32)
    // 0xB0: callback table (u64 VAs + 0 terminator)
    let raw_off = 0x40usize;
    let idx_off = 0xA0usize;
    let cb_off = 0xB0usize;

    let start_va = image_base + u64::from(sec_rva + raw_off as u32);
    let end_va = start_va + template.len() as u64;
    let idx_va = image_base + u64::from(sec_rva + idx_off as u32);
    let cb_va = image_base + u64::from(sec_rva + cb_off as u32);

    write_u64(&mut sec, 0, start_va);
    write_u64(&mut sec, 8, end_va);
    write_u64(&mut sec, 16, idx_va);
    write_u64(&mut sec, 24, cb_va);
    write_u32(&mut sec, 32, zero_fill);
    write_u32(&mut sec, 36, characteristics);

    sec[raw_off..raw_off + template.len()].copy_from_slice(template);
    for (i, &rva) in callback_rvas.iter().enumerate() {
        write_u64(&mut sec, cb_off + i * 8, image_base + u64::from(rva));
    }
    write_u64(&mut sec, cb_off + callback_rvas.len() * 8, 0);

    build_single_section_pe64(
        image_base,
        b".tls\0\0\0\0",
        sec_rva,
        &sec,
        IMAGE_DIRECTORY_ENTRY_TLS,
        sec_rva,
        TLS_DIRECTORY64_SIZE as u32,
    )
}

#[test]
fn manifest_decodes_utf8_and_utf16le_with_all_fields() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="1.0.0.0" name="Sample.App" type="win32"/>
  <dependency>
    <dependentAssembly>
      <assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" version="6.0.0.0" processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/>
    </dependentAssembly>
  </dependency>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="requireAdministrator" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <!-- Win10/11 -->
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
      <supportedOS Id="{1f676c76-80e1-4239-95bb-83d0f6d0da78}"/>
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <asmv3:windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2, PerMonitor</dpiAwareness>
      <ws2:longPathAware xmlns:ws2="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</ws2:longPathAware>
      <activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>
    </asmv3:windowsSettings>
  </application>
</assembly>"#;

    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(xml.as_bytes());
    let utf16_bom = encode_utf16le(xml, true);
    let utf16_nobom = encode_utf16le(xml, false);

    for (label, raw) in [
        ("utf8", xml.as_bytes()),
        ("utf8_bom", utf8_bom.as_slice()),
        ("utf16_bom", utf16_bom.as_slice()),
        ("utf16_nobom", utf16_nobom.as_slice()),
    ] {
        let decoded = decode_manifest(raw).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(decoded.has_assembly_root, "{label}");
        assert!(decoded.common_controls_v6, "{label}");
        assert_eq!(
            decoded.requested_execution_level,
            Some(RequestedExecutionLevel::RequireAdministrator),
            "{label}"
        );
        assert_eq!(decoded.dpi_aware, Some(true), "{label}");
        assert_eq!(decoded.dpi_awareness, DpiAwareness::PerMonitorV2, "{label}");
        assert_eq!(decoded.long_path_aware, Some(true), "{label}");
        assert_eq!(
            decoded.active_code_page.as_deref(),
            Some("UTF-8"),
            "{label}"
        );
        assert_eq!(
            decoded.supported_os_guids,
            vec![
                "{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}".to_owned(),
                "{1f676c76-80e1-4239-95bb-83d0f6d0da78}".to_owned(),
            ],
            "{label}"
        );
    }

    // End-to-end extraction from PE64 .rsrc section using UTF-16LE manifest.
    let (pe_bytes, rsrc_rva, rsrc_size) = build_pe64_with_manifest(&utf16_bom);
    let pe = Pe64Image::parse(&pe_bytes).unwrap();
    let extracted_pe = extract_decoded_manifest_in_pe(&pe_bytes, &pe)
        .unwrap()
        .unwrap();
    assert!(extracted_pe.common_controls_v6);
    assert_eq!(extracted_pe.dpi_awareness, DpiAwareness::PerMonitorV2);

    let mapped = pe.map_image_buffer(&pe_bytes, None).unwrap();
    let extracted_mapped = extract_decoded_manifest(&mapped, rsrc_rva, rsrc_size)
        .unwrap()
        .unwrap();
    assert_eq!(extracted_mapped, extracted_pe);
}

#[test]
fn manifest_handles_execution_levels_dpi_precedence_and_rejects_bad_inputs() {
    let as_invoker = r#"<assembly><trustInfo><requestedExecutionLevel level='asInvoker'/></trustInfo><assemblyIdentity name='Microsoft.Windows.Common-Controls' version='6.0.0.0'/></assembly>"#;
    let m1 = decode_manifest_xml(as_invoker).unwrap();
    assert_eq!(
        m1.requested_execution_level,
        Some(RequestedExecutionLevel::AsInvoker)
    );
    // App's own assemblyIdentity must NOT mark common_controls_v6.
    assert!(!m1.common_controls_v6);

    let highest = r#"<assembly><dependency><dependentAssembly><assemblyIdentity name="Microsoft.Windows.Common-Controls" version="5.82.0.0"/></dependentAssembly></dependency><requestedExecutionLevel level="highestAvailable"/><dpiAware>false</dpiAware></assembly>"#;
    let m2 = decode_manifest_xml(highest).unwrap();
    assert_eq!(
        m2.requested_execution_level,
        Some(RequestedExecutionLevel::HighestAvailable)
    );
    assert!(!m2.common_controls_v6);
    assert_eq!(m2.dpi_aware, Some(false));
    assert_eq!(m2.dpi_awareness, DpiAwareness::Unaware);

    // Invalid UTF-16LE odd byte count, empty, NUL byte, unclosed tag.
    assert!(decode_manifest_text(&[]).is_err());
    assert!(decode_manifest_text(&[0xFF, 0xFE, b'<']).is_err());
    assert!(decode_manifest_text(b"<assembly>\0</assembly>").is_err());
    assert!(decode_manifest_xml("<assembly>").is_err());
    assert!(decode_manifest_xml("</assembly>").is_err());
}

#[test]
fn bitmap_decodes_1_4_8_24_32_bpp_bottom_up_and_top_down_and_bitfields() {
    // 1-bpp 2x2 bottom-up (row 0 = bottom, row 1 = top, stride 4 bytes).
    let mut b1 = build_dib_header(BITMAPINFOHEADER_SIZE, 2, 2, 1, BI_RGB, 0);
    // Palette: index 0 = blue (255,0,0,0 BGR0), index 1 = red (0,0,255,0 BGR0).
    b1.extend_from_slice(&[255, 0, 0, 0, 0, 0, 255, 0]);
    // Bottom row: [1, 0] -> 0b1000_0000; Top row: [0, 1] -> 0b0100_0000.
    b1.extend_from_slice(&[0x80, 0, 0, 0, 0x40, 0, 0, 0]);
    let d1 = decode_bitmap(&b1).unwrap();
    assert!(!d1.top_down);
    assert_eq!(d1.width, 2);
    assert_eq!(d1.height, 2);
    assert_eq!(
        d1.pixels_rgba8,
        vec![
            0, 0, 255, 255, 255, 0, 0, 255, // top row: blue, red
            255, 0, 0, 255, 0, 0, 255, 255, // bottom row: red, blue
        ]
    );

    // 4-bpp 2x1 top-down with explicit palette count = 2.
    let mut b4 = build_dib_header(BITMAPINFOHEADER_SIZE, 2, -1, 4, BI_RGB, 2);
    b4.extend_from_slice(&[0, 255, 0, 0, 255, 255, 0, 0]); // green, cyan
    b4.extend_from_slice(&[0x01, 0, 0, 0]); // nibbles: 0, 1
    let d4 = decode_bitmap(&b4).unwrap();
    assert!(d4.top_down);
    assert_eq!(d4.colors_used, 2);
    assert_eq!(d4.pixels_rgba8, vec![0, 255, 0, 255, 0, 255, 255, 255]);

    // 8-bpp 2x1 with 3-entry palette.
    let mut b8 = build_dib_header(BITMAPINFOHEADER_SIZE, 2, -1, 8, BI_RGB, 3);
    b8.extend_from_slice(&[10, 20, 30, 0, 40, 50, 60, 0, 70, 80, 90, 0]);
    b8.extend_from_slice(&[2, 0, 0, 0]);
    let d8 = decode_bitmap(&b8).unwrap();
    assert_eq!(d8.pixels_rgba8, vec![90, 80, 70, 255, 30, 20, 10, 255]);

    // 24-bpp 3x1 (odd width -> 9 bytes padded to 12-byte stride).
    let mut b24 = build_dib_header(BITMAPINFOHEADER_SIZE, 3, -1, 24, BI_RGB, 0);
    b24.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 0xAA, 0xBB, 0xCC]);
    let d24 = decode_bitmap(&b24).unwrap();
    assert_eq!(
        d24.pixels_rgba8,
        vec![3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255]
    );

    // 32-bpp BI_RGB (reserved byte becomes alpha 255).
    let mut b32 = build_dib_header(BITMAPINFOHEADER_SIZE, 1, -1, 32, BI_RGB, 0);
    b32.extend_from_slice(&[10, 20, 30, 0]);
    let d32 = decode_bitmap(&b32).unwrap();
    assert_eq!(d32.pixels_rgba8, vec![30, 20, 10, 255]);

    // 32-bpp BITMAPINFOHEADER BI_BITFIELDS (12-byte masks following 40B header).
    let mut b32_bf = build_dib_header(BITMAPINFOHEADER_SIZE, 1, -1, 32, BI_BITFIELDS, 0);
    b32_bf.extend_from_slice(&0x0000_00FFu32.to_le_bytes()); // R
    b32_bf.extend_from_slice(&0x0000_FF00u32.to_le_bytes()); // G
    b32_bf.extend_from_slice(&0x00FF_0000u32.to_le_bytes()); // B
    b32_bf.extend_from_slice(&0xFF33_2211u32.to_le_bytes());
    let d32_bf = decode_bitmap(&b32_bf).unwrap();
    assert_eq!(d32_bf.pixels_rgba8, vec![0x11, 0x22, 0x33, 0xFF]);

    // 32-bpp BITMAPV4HEADER (108B) with BI_BITFIELDS and alpha mask.
    let mut v4 = build_dib_header(BITMAPV4HEADER_SIZE, 1, -1, 32, BI_BITFIELDS, 0);
    write_u32(&mut v4, 40, 0x00FF_0000);
    write_u32(&mut v4, 44, 0x0000_FF00);
    write_u32(&mut v4, 48, 0x0000_00FF);
    write_u32(&mut v4, 52, 0xFF00_0000);
    v4.extend_from_slice(&0x80AA_BBCCu32.to_le_bytes());
    let dv4 = decode_bitmap(&v4).unwrap();
    assert_eq!(dv4.header_size, BITMAPV4HEADER_SIZE as u32);
    assert_eq!(dv4.pixels_rgba8, vec![0xAA, 0xBB, 0xCC, 0x80]);

    // 32-bpp BITMAPV5HEADER (124B) with custom 10-10-10-2 masks.
    let mut v5 = build_dib_header(BITMAPV5HEADER_SIZE, 1, -1, 32, BI_BITFIELDS, 0);
    write_u32(&mut v5, 40, 0x3FF0_0000);
    write_u32(&mut v5, 44, 0x000F_FC00);
    write_u32(&mut v5, 48, 0x0000_03FF);
    write_u32(&mut v5, 52, 0xC000_0000);
    let px = (3u32 << 30) | (1023u32 << 20) | (512u32 << 10);
    v5.extend_from_slice(&px.to_le_bytes());
    let dv5 = decode_bitmap(&v5).unwrap();
    assert_eq!(dv5.header_size, BITMAPV5HEADER_SIZE as u32);
    assert_eq!(dv5.pixels_rgba8[0], 255);
    assert_eq!(dv5.pixels_rgba8[1], 128);
    assert_eq!(dv5.pixels_rgba8[2], 0);
    assert_eq!(dv5.pixels_rgba8[3], 255);
}

#[test]
fn bitmap_rejects_malformed_and_oversized_headers() {
    let min_h = build_dib_header(BITMAPINFOHEADER_SIZE, 1, i32::MIN, 32, BI_RGB, 0);
    assert!(decode_bitmap(&min_h).is_err());

    let huge_w = build_dib_header(
        BITMAPINFOHEADER_SIZE,
        (MAX_BITMAP_WIDTH + 1) as i32,
        1,
        32,
        BI_RGB,
        0,
    );
    assert!(decode_bitmap(&huge_w).is_err());

    let huge_px = build_dib_header(
        BITMAPINFOHEADER_SIZE,
        MAX_BITMAP_WIDTH as i32,
        MAX_BITMAP_HEIGHT as i32,
        32,
        BI_RGB,
        0,
    );
    assert!(MAX_BITMAP_WIDTH as usize * MAX_BITMAP_HEIGHT as usize > MAX_BITMAP_PIXELS);
    assert!(decode_bitmap(&huge_px).is_err());

    let bad_bpp = build_dib_header(BITMAPINFOHEADER_SIZE, 1, 1, 17, BI_RGB, 0);
    assert!(decode_bitmap(&bad_bpp).is_err());

    let mut non_contig = build_dib_header(BITMAPINFOHEADER_SIZE, 1, 1, 32, BI_BITFIELDS, 0);
    non_contig.extend_from_slice(&0x00F0_00F0u32.to_le_bytes());
    non_contig.extend_from_slice(&0x0000_FF00u32.to_le_bytes());
    non_contig.extend_from_slice(&0x0000_000Fu32.to_le_bytes());
    non_contig.extend_from_slice(&0u32.to_le_bytes());
    assert!(decode_bitmap(&non_contig).is_err());

    // Palette index out of range (clr_used = 1, pixel index = 1).
    let mut oob_pal = build_dib_header(BITMAPINFOHEADER_SIZE, 1, -1, 8, BI_RGB, 1);
    oob_pal.extend_from_slice(&[0, 0, 0, 0]);
    oob_pal.extend_from_slice(&[1, 0, 0, 0]);
    assert!(decode_bitmap(&oob_pal).is_err());
}

#[test]
fn accelerator_table_decodes_flags_and_rejects_bad_tables() {
    let raw = build_accel_bytes(&[
        (FVIRTKEY | FCONTROL | FSHIFT, b'S' as u16, 40001, 0),
        (FALT | FNOINVERT | FEND, b'X' as u16, 40002, 0),
        // Trailing bytes after FEND are ignored cleanly when aligned.
        (FVIRTKEY, b'Z' as u16, 40003, 0),
    ]);
    let entries = decode_accelerator_table(&raw).unwrap();
    assert_eq!(entries.len(), 2);
    assert!(entries[0].is_virt_key());
    assert!(entries[0].is_control());
    assert!(entries[0].is_shift());
    assert!(!entries[0].is_alt());
    assert!(!entries[0].is_end());
    assert_eq!(entries[0].key, b'S' as u16);
    assert_eq!(entries[0].id, 40001);

    assert!(entries[1].is_alt());
    assert!(entries[1].is_no_invert());
    assert!(entries[1].is_end());
    assert_eq!(entries[1].id, 40002);

    assert!(decode_accelerator_table(&[]).is_err());
    assert!(decode_accelerator_table(&raw[..raw.len() - 1]).is_err());
    let no_end = build_accel_bytes(&[(FVIRTKEY, b'A' as u16, 1, 0)]);
    assert!(decode_accelerator_table(&no_end).is_err());

    let too_many = vec![0u8; (MAX_ACCELERATOR_ENTRIES + 1) * ACCELTABLEENTRY_SIZE];
    assert!(decode_accelerator_table(&too_many).is_err());
}

#[test]
fn delay_imports_support_rva_and_legacy_va_and_reject_corrupt_descriptors() {
    // RVA-based PE64 (64-bit image base)
    let pe_rva = build_pe64_with_delay_imports(0x1_4000_0000, true, "user32.dll", "MessageBoxW", 7);
    let parsed_rva = Pe64Image::parse(&pe_rva).unwrap();

    let descs_a =
        delay_import::parse_delay_imports(&pe_rva, &parsed_rva.optional, &parsed_rva.sections)
            .unwrap();
    assert_eq!(descs_a.len(), 1);
    assert!(descs_a[0].uses_rva);
    assert_eq!(descs_a[0].dll_name, "user32.dll");
    assert_eq!(descs_a[0].symbols.len(), 2);

    let descs_b = delay_imports::parse_delay_imports(&parsed_rva, &pe_rva).unwrap();
    assert_eq!(descs_b.len(), 1);
    assert!(descs_b[0].uses_rva());
    assert_eq!(descs_b[0].dll_name, "user32.dll");
    assert_eq!(descs_b[0].bound_iat_rva, 0x10D0);
    assert_eq!(descs_b[0].unload_iat_rva, 0x10F0);
    assert_eq!(descs_b[0].entries.len(), 2);

    let mapped_rva = parsed_rva.map_image_buffer(&pe_rva, None).unwrap();
    let descs_mapped =
        delay_imports::parse_delay_imports_from_mapped(&mapped_rva, 0x1_4000_0000).unwrap();
    assert_eq!(descs_mapped, descs_b);

    // Legacy VA-based PE64 (32-bit image base 0x0040_0000)
    let pe_va = build_pe64_with_delay_imports(0x0040_0000, false, "gdi32.dll", "CreateDCW", 19);
    let parsed_va = Pe64Image::parse(&pe_va).unwrap();
    let va_a = delay_import::parse_delay_imports(&pe_va, &parsed_va.optional, &parsed_va.sections)
        .unwrap();
    assert_eq!(va_a.len(), 1);
    assert!(!va_a[0].uses_rva);
    assert_eq!(va_a[0].dll_name, "gdi32.dll");
    assert_eq!(va_a[0].symbols.len(), 2);

    let va_b = delay_imports::parse_delay_imports(&parsed_va, &pe_va).unwrap();
    assert_eq!(va_b.len(), 1);
    assert!(!va_b[0].uses_rva());
    assert_eq!(va_b[0].entries.len(), 2);

    // Corrupt legacy VA equal to image_base (resolves to name_rva == 0) must fail cleanly.
    let mut bad_va = pe_va.clone();
    let didat_off = parsed_va.rva_to_file_offset(0x1000).unwrap();
    write_u32(&mut bad_va, didat_off + 4, 0x0040_0000);
    assert!(
        delay_import::parse_delay_imports(&bad_va, &parsed_va.optional, &parsed_va.sections)
            .is_err()
    );
    assert!(delay_imports::parse_delay_imports(&parsed_va, &bad_va).is_err());
}

#[test]
fn tls_directory_extracts_metadata_and_callbacks_and_rejects_bad_ranges() {
    let image_base = 0x1_4000_0000u64;
    let pe_bytes = build_pe64_with_tls(
        image_base,
        b"TLS_DATA",
        48,
        0x0050_0000, // IMAGE_SCN_ALIGN_16BYTES
        &[0x1028, 0x1040, 0x1050],
    );
    let pe = Pe64Image::parse(&pe_bytes).unwrap();
    let tls = parse_tls_directory(&pe_bytes, &pe).unwrap().unwrap();
    assert_eq!(tls.raw_data_size, 8);
    assert_eq!(tls.size_of_zero_fill, 48);
    assert_eq!(tls.index_rva, Some(0x10A0));
    assert_eq!(tls.alignment_bytes, 16);
    assert_eq!(tls.callback_rvas, vec![0x1028, 0x1040, 0x1050]);
    assert_eq!(
        tls.callback_vas,
        vec![
            image_base + 0x1028,
            image_base + 0x1040,
            image_base + 0x1050
        ]
    );

    let mapped = pe.map_image_buffer(&pe_bytes, None).unwrap();
    let tls_mapped = parse_tls_directory_from_mapped(&mapped, &pe, image_base)
        .unwrap()
        .unwrap();
    assert_eq!(tls_mapped, tls);

    // Inverted raw data range must be rejected cleanly.
    let mut bad = pe_bytes.clone();
    let off = pe.rva_to_file_offset(0x1000).unwrap();
    write_u64(&mut bad, off + 8, image_base + 0x1000);
    assert!(parse_tls_directory(&bad, &pe).is_err());

    // PE without TLS returns Ok(None).
    let no_tls = build_single_section_pe64(
        image_base,
        b".text\0\0\0",
        0x1000,
        &[0xC3; 64],
        IMAGE_DIRECTORY_ENTRY_TLS,
        0,
        0,
    );
    let no_tls_pe = Pe64Image::parse(&no_tls).unwrap();
    assert!(parse_tls_directory(&no_tls, &no_tls_pe).unwrap().is_none());
}

#[test]
fn fuzz_4500_adversarial_manifest_bitmap_accel_delayload_tls() {
    let mut rng = SplitMix64::new(0xE395_2026_1220_0001);
    let mut total_cases = 0usize;

    // 1) 900 RT_MANIFEST adversarial cases (random bytes, UTF-16LE mutations, truncated XML).
    let base_xml = "<assembly><dependency><dependentAssembly><assemblyIdentity name=\"Microsoft.Windows.Common-Controls\" version=\"6.0.0.0\"/></dependentAssembly></dependency><requestedExecutionLevel level=\"asInvoker\"/><dpiAwareness>PerMonitorV2</dpiAwareness><supportedOS Id=\"{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}\"/><longPathAware>true</longPathAware><activeCodePage>UTF-8</activeCodePage></assembly>";
    let base_utf16 = encode_utf16le(base_xml, true);
    for i in 0..900usize {
        let input = match i % 4 {
            0 => {
                let len = rng.next_usize(160);
                let mut buf = vec![0u8; len];
                rng.fill_bytes(&mut buf);
                buf
            }
            1 => {
                let mut buf = base_xml.as_bytes().to_vec();
                let flips = 1 + rng.next_usize(6);
                for _ in 0..flips {
                    let pos = rng.next_usize(buf.len());
                    buf[pos] = rng.next_u16() as u8;
                }
                let cut = rng.next_usize(buf.len() + 1);
                buf.truncate(cut);
                buf
            }
            2 => {
                let mut buf = base_utf16.clone();
                let flips = 1 + rng.next_usize(5);
                for _ in 0..flips {
                    let pos = rng.next_usize(buf.len());
                    buf[pos] ^= (1 + rng.next_usize(255)) as u8;
                }
                let cut = rng.next_usize(buf.len() + 1);
                buf.truncate(cut);
                buf
            }
            _ => {
                let mut buf = vec![0xFF, 0xFE];
                let len = rng.next_usize(96);
                let tail_start = buf.len();
                buf.resize(tail_start + len, 0);
                rng.fill_bytes(&mut buf[tail_start..]);
                buf
            }
        };
        let res = catch_unwind(AssertUnwindSafe(|| decode_manifest(&input)));
        assert!(res.is_ok(), "RT_MANIFEST fuzz case {i} panicked");
        total_cases += 1;
    }

    // 2) 1,000 RT_BITMAP adversarial cases (random, mutated 40B/108B/124B headers, extreme dims).
    let base_v5 = build_dib_header(BITMAPV5HEADER_SIZE, 2, -2, 32, BI_BITFIELDS, 0);
    for i in 0..1000usize {
        let input = match i % 4 {
            0 => {
                let len = rng.next_usize(180);
                let mut buf = vec![0u8; len];
                rng.fill_bytes(&mut buf);
                buf
            }
            1 => {
                let hdr_sz = [
                    BITMAPINFOHEADER_SIZE,
                    BITMAPV4HEADER_SIZE,
                    BITMAPV5HEADER_SIZE,
                ][i % 3];
                let bpp = [1u16, 4, 8, 24, 32][rng.next_usize(5)];
                let comp = if i % 2 == 0 { BI_RGB } else { BI_BITFIELDS };
                let w = ((rng.next_u32() % 9) as i32) - 2;
                let h = ((rng.next_u32() % 9) as i32) - 4;
                let clr = rng.next_u32() % 300;
                let mut buf = build_dib_header(hdr_sz, w, h, bpp, comp, clr);
                let extra = rng.next_usize(128);
                let start = buf.len();
                buf.resize(start + extra, 0);
                rng.fill_bytes(&mut buf[start..]);
                buf
            }
            2 => {
                let mut buf = base_v5.clone();
                let tail = buf.len();
                buf.resize(tail + 16, 0);
                rng.fill_bytes(&mut buf[tail..]);
                write_i32(&mut buf, 4, rng.next_u32() as i32);
                write_i32(&mut buf, 8, rng.next_u32() as i32);
                buf
            }
            _ => {
                let mut buf = build_dib_header(BITMAPINFOHEADER_SIZE, 4, 4, 8, BI_RGB, 0);
                buf.resize(40 + rng.next_usize(1200), 0);
                rng.fill_bytes(&mut buf[40..]);
                buf
            }
        };
        let res = catch_unwind(AssertUnwindSafe(|| decode_bitmap(&input)));
        assert!(res.is_ok(), "RT_BITMAP fuzz case {i} panicked");
        if let Ok(Ok(bmp)) = res {
            assert_eq!(
                bmp.pixels_rgba8.len(),
                bmp.width as usize * bmp.height as usize * 4
            );
            assert!(bmp.width <= MAX_BITMAP_WIDTH);
            assert!(bmp.height <= MAX_BITMAP_HEIGHT);
        }
        total_cases += 1;
    }

    // 3) 700 RT_ACCELERATOR adversarial cases.
    for i in 0..700usize {
        let len = if i % 3 == 0 {
            rng.next_usize(128)
        } else {
            (rng.next_usize(16)) * ACCELTABLEENTRY_SIZE
        };
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        let res = catch_unwind(AssertUnwindSafe(|| decode_accelerator_table(&buf)));
        assert!(res.is_ok(), "RT_ACCELERATOR fuzz case {i} panicked");
        if let Ok(Ok(entries)) = res {
            assert!(!entries.is_empty());
            assert!(entries.len() <= MAX_ACCELERATOR_ENTRIES);
            assert!(entries.last().unwrap().is_end());
        }
        total_cases += 1;
    }

    // 4) 1,000 Delay-Load Import adversarial cases (both RVA and legacy VA modes, both parsers).
    let base_delay_rva =
        build_pe64_with_delay_imports(0x1_4000_0000, true, "advapi32.dll", "RegOpenKeyW", 3);
    let base_delay_va =
        build_pe64_with_delay_imports(0x0040_0000, false, "shell32.dll", "SHGetFolderPathW", 5);
    for i in 0..1000usize {
        let mut pe_buf = if i % 2 == 0 {
            base_delay_rva.clone()
        } else {
            base_delay_va.clone()
        };
        if let Ok(pe_probe) = Pe64Image::parse(&pe_buf) {
            if let Some(sec_off) = pe_probe.rva_to_file_offset(0x1000) {
                let mut_count = 1 + rng.next_usize(10);
                for _ in 0..mut_count {
                    let delta = rng.next_usize(0x160);
                    let pos = sec_off + delta;
                    if pos < pe_buf.len() {
                        pe_buf[pos] = rng.next_u16() as u8;
                    }
                }
            }
        }
        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(pe) = Pe64Image::parse(&pe_buf) {
                let _ = delay_import::parse_delay_imports(&pe_buf, &pe.optional, &pe.sections);
                let _ = delay_imports::parse_delay_imports(&pe, &pe_buf);
            }
        }));
        assert!(res.is_ok(), "delay-import fuzz case {i} panicked");
        total_cases += 1;
    }

    // 5) 900 TLS Directory adversarial cases.
    let base_tls = build_pe64_with_tls(
        0x1_4000_0000,
        b"0123456789ABCDEF",
        32,
        0x0050_0000,
        &[0x1010, 0x1020],
    );
    for i in 0..900usize {
        let mut pe_buf = base_tls.clone();
        if let Ok(pe_probe) = Pe64Image::parse(&pe_buf) {
            if let Some(sec_off) = pe_probe.rva_to_file_offset(0x1000) {
                let mut_count = 1 + rng.next_usize(8);
                for _ in 0..mut_count {
                    let delta = rng.next_usize(0x100);
                    let pos = sec_off + delta;
                    if pos < pe_buf.len() {
                        pe_buf[pos] = rng.next_u16() as u8;
                    }
                }
            }
        }
        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(pe) = Pe64Image::parse(&pe_buf) {
                let _ = parse_tls_directory(&pe_buf, &pe);
            }
        }));
        assert!(res.is_ok(), "TLS directory fuzz case {i} panicked");
        total_cases += 1;
    }

    assert_eq!(total_cases, 4500);
}
