//! Entry #738: M13 hardening & 2x 1,000-case deterministic fuzz harnesses for
//! WIC image decoders (`wic_com`, `wic_gif`, `wic_ico_tiff`, `wic_jpeg`, `wic_webp`,
//! `wic_encode`) and the Direct2D COM layer (`d2d1_com`).
//!
//! Strictly CPU-only, offline, zero external crates, zero panics on arbitrary
//! malformed inputs or hostile COM parameters.

use al_hle::d2d1_com::{
    hle_d2d1_create_factory, hle_d2d1_invert_matrix, hle_d2d1_is_matrix_invertible,
    hle_d2d1_make_rotate_matrix, hle_d2d1_make_skew_matrix, D2d1ArcSegment, D2d1BezierSegment,
    D2d1BitmapBrushProperties, D2d1BitmapProperties, D2d1BrushProperties, D2d1ColorF, D2d1Ellipse,
    D2d1GradientStop, D2d1HwndRenderTargetProperties, D2d1LayerParameters,
    D2d1LinearGradientBrushProperties, D2d1Matrix3x2F, D2d1PixelFormat, D2d1Point2F, D2d1Point2U,
    D2d1QuadraticBezierSegment, D2d1RadialGradientBrushProperties, D2d1RectF, D2d1RectU,
    D2d1RenderTargetProperties, D2d1RoundedRect, D2d1SizeF, D2d1SizeU, D2d1StrokeStyleProperties,
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_DASH_STYLE_CUSTOM, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_FIGURE_BEGIN_FILLED, D2D1_FIGURE_END_CLOSED, D2D1_FILL_MODE_ALTERNATE,
    D2D1_FILL_MODE_WINDING, D2D1_GAMMA_2_2, DXGI_FORMAT_B8G8R8A8_UNORM, IID_ID2D1_FACTORY,
};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, S_OK};
use al_hle::wic_com::{
    decode_image_bytes, decode_image_frames_with_dpi, try_co_create_wic_factory, DecodedImage,
    WicPixelFormat, WicRect, CLSID_WIC_IMAGING_FACTORY, GUID_CONTAINER_FORMAT_BMP,
    GUID_WIC_PIXEL_FORMAT_24BPP_BGR, GUID_WIC_PIXEL_FORMAT_24BPP_RGB,
    GUID_WIC_PIXEL_FORMAT_32BPP_BGRA, GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
    GUID_WIC_PIXEL_FORMAT_32BPP_RGBA, GUID_WIC_PIXEL_FORMAT_8BPP_GRAY, IID_IWIC_IMAGING_FACTORY,
    WINCODEC_ERR_BADHEADER, WINCODEC_ERR_BADIMAGE,
};
use std::ffi::c_void;
use std::ptr;

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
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

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_f32_adversarial(&mut self) -> f32 {
        match self.next_usize(16) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => 1e38,
            6 => -1e38,
            7 => f32::MIN_POSITIVE,
            _ => {
                let raw = (self.next_u32() % 2000) as f32;
                (raw - 1000.0) * 0.25
            }
        }
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn mutate_bytes(&mut self, seed_buf: &[u8]) -> Vec<u8> {
        if seed_buf.is_empty() {
            return Vec::new();
        }
        let mut out = seed_buf.to_vec();
        match self.next_usize(6) {
            0 => {
                // Bit flips
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    let bit = 1u8 << self.next_usize(8);
                    out[idx] ^= bit;
                }
            }
            1 => {
                // Truncation
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            2 => {
                // Interesting 16/32-bit integer injection (overflows / bombs)
                if out.len() >= 4 {
                    let idx = self.next_usize(out.len() - 3);
                    let interesting: [u32; 8] = [
                        0,
                        1,
                        0xFFFF,
                        0x7FFF_FFFF,
                        0x8000_0000,
                        0xFFFF_FFFF,
                        16_384,
                        65_536,
                    ];
                    let val = interesting[self.next_usize(interesting.len())];
                    let bytes = if self.next_usize(2) == 0 {
                        val.to_le_bytes()
                    } else {
                        val.to_be_bytes()
                    };
                    out[idx..idx + 4].copy_from_slice(&bytes);
                }
            }
            3 => {
                // Append garbage bytes
                let extra = 1 + self.next_usize(64);
                let old_len = out.len();
                out.resize(old_len + extra, 0);
                self.fill_bytes(&mut out[old_len..]);
            }
            4 => {
                // Overwrite a random slice with zeros or 0xFF
                let start = self.next_usize(out.len());
                let span = (1 + self.next_usize(16)).min(out.len() - start);
                let fill = if self.next_usize(2) == 0 { 0x00 } else { 0xFF };
                out[start..start + span].fill(fill);
            }
            _ => {
                // Random byte replacements
                let edits = 1 + self.next_usize(12);
                for _ in 0..edits {
                    let idx = self.next_usize(out.len());
                    out[idx] = self.next_u8();
                }
            }
        }
        out
    }
}

#[inline]
unsafe fn vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = unsafe { *(obj.cast::<*const *const c_void>()) };
    unsafe { *vtbl.add(slot) }
}

unsafe fn com_release(obj: *mut c_void) -> u32 {
    if obj.is_null() {
        return 0;
    }
    let f: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(vtbl_slot(obj, 2)) };
    unsafe { f(obj) }
}

// ---- Minimal Valid Seed Builders (Zero External Crates) ----

fn seed_bmp_2x2() -> Vec<u8> {
    let mut b = vec![0u8; 54 + 16];
    b[0..2].copy_from_slice(b"BM");
    b[2..6].copy_from_slice(&70u32.to_le_bytes());
    b[10..14].copy_from_slice(&54u32.to_le_bytes());
    b[14..18].copy_from_slice(&40u32.to_le_bytes());
    b[18..22].copy_from_slice(&2i32.to_le_bytes());
    b[22..26].copy_from_slice(&2i32.to_le_bytes());
    b[26..28].copy_from_slice(&1u16.to_le_bytes());
    b[28..30].copy_from_slice(&32u16.to_le_bytes());
    b[34..38].copy_from_slice(&16u32.to_le_bytes());
    for i in 0..16 {
        b[54 + i] = (i as u8).wrapping_mul(17);
    }
    b
}

fn seed_bmp_bitfields_2x2() -> Vec<u8> {
    let mut b = vec![0u8; 66 + 16];
    b[0..2].copy_from_slice(b"BM");
    b[2..6].copy_from_slice(&82u32.to_le_bytes());
    b[10..14].copy_from_slice(&66u32.to_le_bytes());
    b[14..18].copy_from_slice(&40u32.to_le_bytes());
    b[18..22].copy_from_slice(&2i32.to_le_bytes());
    b[22..26].copy_from_slice(&(-2i32).to_le_bytes());
    b[26..28].copy_from_slice(&1u16.to_le_bytes());
    b[28..30].copy_from_slice(&32u16.to_le_bytes());
    b[30..34].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
    b[54..58].copy_from_slice(&0x00FF_0000u32.to_le_bytes());
    b[58..62].copy_from_slice(&0x0000_FF00u32.to_le_bytes());
    b[62..66].copy_from_slice(&0x0000_00FFu32.to_le_bytes());
    b
}

fn seed_tga_2x2() -> Vec<u8> {
    let mut t = vec![0u8; 18 + 16];
    t[2] = 2; // uncompressed true-color
    t[12..14].copy_from_slice(&2u16.to_le_bytes());
    t[14..16].copy_from_slice(&2u16.to_le_bytes());
    t[16] = 32;
    t[17] = 0x20; // top-left origin
    t
}

fn seed_gif_1x1() -> Vec<u8> {
    vec![
        b'G', b'I', b'F', b'8', b'9', b'a', 1, 0, 1, 0, 0x80, 0, 0, 0xFF, 0x00, 0x00, 0x00, 0xFF,
        0x00, 0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3B,
    ]
}

fn seed_ico_2x2_dib() -> Vec<u8> {
    // ICONDIR (6) + ICONDIRENTRY (16) + BITMAPINFOHEADER (40) + XOR 2x2x32bpp (16) + AND 2x4 (8)
    let mut ico = Vec::new();
    ico.extend_from_slice(&0u16.to_le_bytes());
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&1u16.to_le_bytes());
    // Entry
    ico.push(2); // w
    ico.push(2); // h
    ico.push(0);
    ico.push(0);
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&32u16.to_le_bytes());
    ico.extend_from_slice(&64u32.to_le_bytes()); // size
    ico.extend_from_slice(&22u32.to_le_bytes()); // offset
                                                 // DIB header
    ico.extend_from_slice(&40u32.to_le_bytes());
    ico.extend_from_slice(&2i32.to_le_bytes());
    ico.extend_from_slice(&4i32.to_le_bytes()); // doubled height
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&32u16.to_le_bytes());
    ico.extend_from_slice(&[0u8; 24]);
    // XOR + AND
    ico.extend_from_slice(&[0xFFu8; 16]);
    ico.extend_from_slice(&[0x00u8; 8]);
    ico
}

fn seed_tiff_le_2x2() -> Vec<u8> {
    // Minimal uncompressed 2x2 8-bit grayscale LE TIFF
    let mut t = Vec::new();
    t.extend_from_slice(b"II\x2a\x00");
    t.extend_from_slice(&8u32.to_le_bytes()); // IFD at offset 8
                                              // 7 IFD entries: 2 + 7*12 + 4 = 90 bytes -> pixel data at offset 98
    t.extend_from_slice(&7u16.to_le_bytes());
    let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_entry(&mut t, 256, 4, 1, 2); // width = 2
    push_entry(&mut t, 257, 4, 1, 2); // height = 2
    push_entry(&mut t, 258, 3, 1, 8); // bps = 8
    push_entry(&mut t, 259, 3, 1, 1); // compression = None
    push_entry(&mut t, 262, 3, 1, 1); // BlackIsZero
    push_entry(&mut t, 273, 4, 1, 98); // strip offset = 98
    push_entry(&mut t, 279, 4, 1, 4); // strip byte count = 4
    t.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    t.extend_from_slice(&[10, 20, 30, 40]);
    t
}

fn seed_png_header_stub() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    // IHDR length 13
    p.extend_from_slice(&13u32.to_be_bytes());
    let ihdr_start = p.len();
    p.extend_from_slice(b"IHDR");
    p.extend_from_slice(&2u32.to_be_bytes());
    p.extend_from_slice(&2u32.to_be_bytes());
    p.extend_from_slice(&[8, 6, 0, 0, 0]);
    let crc = al_shader::crc32_ieee(&p[ihdr_start..]);
    p.extend_from_slice(&crc.to_be_bytes());
    // Stored zlib block for 2 rows * (1 + 8) = 18 bytes
    let raw = [0u8; 18];
    let mut zlib = vec![0x78, 0x01, 0x01, 18, 0, !18u8, !0u8];
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&0x0012_0001u32.to_be_bytes()); // adler32 of 18 zeros = (18<<16)|1
    p.extend_from_slice(&(zlib.len() as u32).to_be_bytes());
    let idat_start = p.len();
    p.extend_from_slice(b"IDAT");
    p.extend_from_slice(&zlib);
    let crc = al_shader::crc32_ieee(&p[idat_start..]);
    p.extend_from_slice(&crc.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    let iend_start = p.len();
    p.extend_from_slice(b"IEND");
    let crc = al_shader::crc32_ieee(&p[iend_start..]);
    p.extend_from_slice(&crc.to_be_bytes());
    p
}

fn seed_jpeg_stub() -> Vec<u8> {
    vec![
        0xFF, 0xD8, // SOI
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x11, 0x00, // SOF0
        0xFF, 0xD9, // EOI
    ]
}

fn seed_webp_stub() -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&20u32.to_le_bytes());
    w.extend_from_slice(b"WEBP");
    w.extend_from_slice(b"VP8L");
    w.extend_from_slice(&8u32.to_le_bytes());
    w.extend_from_slice(&[0x2F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    w
}

// ---- Test 1: Targeted Regression Tests for Every Hardening Fix ----

#[test]
fn entry738_targeted_regression_edge_cases() {
    // 1. Truncated / zero-dim DecodedImage must never panic in copy_pixels, convert, scale, flip_rotate.
    let truncated = DecodedImage {
        width: 16,
        height: 16,
        format: WicPixelFormat::Rgba32,
        container: GUID_CONTAINER_FORMAT_BMP,
        pixels: vec![1, 2, 3], // far too short
    };
    let mut dst = vec![0u8; 16 * 16 * 4];
    assert_eq!(
        truncated.copy_pixels(None, 16 * 4, &mut dst),
        Err(WINCODEC_ERR_BADIMAGE)
    );
    assert_eq!(
        truncated.convert(WicPixelFormat::Bgra32),
        Err(WINCODEC_ERR_BADIMAGE)
    );
    assert_eq!(truncated.scale(8, 8, 1), Err(WINCODEC_ERR_BADIMAGE));
    assert_eq!(truncated.flip_rotate(1), Err(WINCODEC_ERR_BADIMAGE));

    let zero_dim = DecodedImage {
        width: 0,
        height: 0,
        format: WicPixelFormat::Rgba32,
        container: GUID_CONTAINER_FORMAT_BMP,
        pixels: Vec::new(),
    };
    assert_eq!(zero_dim.scale(4, 4, 0), Err(WINCODEC_ERR_BADHEADER));
    assert_eq!(zero_dim.flip_rotate(1), Err(WINCODEC_ERR_BADHEADER));
    assert_eq!(
        zero_dim.convert(WicPixelFormat::Gray8),
        Err(WINCODEC_ERR_BADHEADER)
    );

    // 2. Progressive JPEG SOF2 giant coefficient grid bomb (16384x5200 3-comp would allocate >1 GiB).
    let prog_bomb = vec![
        0xFF, 0xD8, // SOI
        0xFF, 0xC2, 0x00, 0x11, // SOF2 len=17
        0x08, // 8-bit
        0x14, 0x50, // height = 5200
        0x40, 0x00, // width = 16384
        0x03, // 3 components
        1, 0x11, 0, // Y
        2, 0x11, 0, // Cb
        3, 0x11, 0, // Cr
        0xFF, 0xD9,
    ];
    assert_eq!(decode_image_bytes(&prog_bomb), Err(E_OUTOFMEMORY));

    // 3. TIFF IFD tag with huge count = 10_000_000 on tag 256 (width) must reject immediately.
    let mut tiff_tag_bomb = Vec::new();
    tiff_tag_bomb.extend_from_slice(b"II\x2a\x00");
    tiff_tag_bomb.extend_from_slice(&8u32.to_le_bytes());
    tiff_tag_bomb.extend_from_slice(&1u16.to_le_bytes());
    tiff_tag_bomb.extend_from_slice(&256u16.to_le_bytes()); // ImageWidth
    tiff_tag_bomb.extend_from_slice(&1u16.to_le_bytes()); // BYTE
    tiff_tag_bomb.extend_from_slice(&10_000_000u32.to_le_bytes()); // huge count
    tiff_tag_bomb.extend_from_slice(&0u32.to_le_bytes());
    tiff_tag_bomb.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(decode_image_bytes(&tiff_tag_bomb), Err(E_OUTOFMEMORY));

    // 4. Tiny truncated GIF with large image descriptor must fail cleanly without OOM spike.
    let gif_trunc_bomb = vec![
        b'G', b'I', b'F', b'8', b'9', b'a', 0x00, 0x10, 0x00, 0x10, // 4096x4096 canvas
        0x80, 0, 0, 0, 0, 0, 255, 255, 255, // 2-color GCT
        0x2C, 0, 0, 0, 0, 0x00, 0x10, 0x00, 0x10, 0x00, // 4096x4096 frame
        0x08, 0x01, 0x00, 0x00, 0x3B,
    ];
    assert!(decode_image_bytes(&gif_trunc_bomb).is_err());

    // 5. Direct2D CreateGeometryGroup huge count + PathGeometry NaN/Inf + StrokeStyle extreme dash_offset.
    unsafe {
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                &mut fac,
            ),
            S_OK
        );
        assert!(!fac.is_null());

        // CreateGeometryGroup (slot 8) with count = 1_000_000_000 must fail cleanly (no OOM panic).
        let create_group: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const *mut c_void,
            u32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 8));
        let dummy_geo: *mut c_void = ptr::null_mut();
        let mut out_group: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_group(
                fac,
                D2D1_FILL_MODE_ALTERNATE,
                &dummy_geo,
                1_000_000_000,
                &mut out_group,
            ),
            E_INVALIDARG
        );
        assert!(out_group.is_null());

        // CreatePathGeometry (slot 10) + Open (slot 17) + NaN/Inf cubic, qbezier, extreme arc.
        let create_path: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(fac, 10));
        let mut path: *mut c_void = ptr::null_mut();
        assert_eq!(create_path(fac, &mut path), S_OK);
        let path_open: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(path, 17));
        let mut sink: *mut c_void = ptr::null_mut();
        assert_eq!(path_open(path, &mut sink), S_OK);

        let begin_fig: unsafe extern "win64" fn(*mut c_void, D2d1Point2F, u32) =
            std::mem::transmute(vtbl_slot(sink, 5));
        let add_bezier: unsafe extern "win64" fn(*mut c_void, *const D2d1BezierSegment) =
            std::mem::transmute(vtbl_slot(sink, 11));
        let add_qbezier: unsafe extern "win64" fn(*mut c_void, *const D2d1QuadraticBezierSegment) =
            std::mem::transmute(vtbl_slot(sink, 12));
        let add_arc: unsafe extern "win64" fn(*mut c_void, *const D2d1ArcSegment) =
            std::mem::transmute(vtbl_slot(sink, 14));
        let end_fig: unsafe extern "win64" fn(*mut c_void, u32) =
            std::mem::transmute(vtbl_slot(sink, 8));
        let close_sink: unsafe extern "win64" fn(*mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(sink, 9));

        begin_fig(
            sink,
            D2d1Point2F { x: 1e38, y: 1e38 },
            D2D1_FIGURE_BEGIN_FILLED,
        );
        let bad_bz = D2d1BezierSegment {
            point1: D2d1Point2F {
                x: f32::NAN,
                y: 0.0,
            },
            point2: D2d1Point2F {
                x: f32::INFINITY,
                y: 1.0,
            },
            point3: D2d1Point2F { x: 2.0, y: 2.0 },
        };
        add_bezier(sink, &bad_bz);
        let bad_qbz = D2d1QuadraticBezierSegment {
            point1: D2d1Point2F {
                x: f32::NEG_INFINITY,
                y: 0.0,
            },
            point2: D2d1Point2F {
                x: 5.0,
                y: f32::NAN,
            },
        };
        add_qbezier(sink, &bad_qbz);
        let extreme_arc = D2d1ArcSegment {
            point: D2d1Point2F { x: -1e38, y: -1e38 },
            size: D2d1SizeF {
                width: 1e38,
                height: 1e38,
            },
            rotation_angle: 45.0,
            sweep_direction: 0,
            arc_size: 1,
        };
        add_arc(sink, &extreme_arc);
        end_fig(sink, D2D1_FIGURE_END_CLOSED);
        assert_eq!(close_sink(sink), S_OK);

        // StrokeStyle with extreme dash_offset = 1e38 + DrawGeometry with NaN stroke_width.
        let create_stroke: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1StrokeStyleProperties,
            *const f32,
            u32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 11));
        let ss_props = D2d1StrokeStyleProperties {
            dash_style: D2D1_DASH_STYLE_CUSTOM,
            dash_offset: 1e38,
            ..D2d1StrokeStyleProperties::default()
        };
        let dashes = [2.0f32, 1.0, f32::NAN, f32::INFINITY];
        let mut stroke: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_stroke(fac, &ss_props, dashes.as_ptr(), 4, &mut stroke),
            S_OK
        );

        // Null/low-address COM pointer rejection on WIC and D2D1 entrypoints.
        assert_eq!(
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                ptr::null_mut(),
            ),
            E_POINTER
        );
        let mut dummy_wic: *mut c_void = ptr::null_mut();
        assert_eq!(
            try_co_create_wic_factory(
                &CLSID_WIC_IMAGING_FACTORY,
                ptr::null_mut(),
                &IID_IWIC_IMAGING_FACTORY,
                ptr::null_mut(),
            ),
            Some(E_POINTER)
        );
        assert_eq!(
            try_co_create_wic_factory(
                &CLSID_WIC_IMAGING_FACTORY,
                ptr::null_mut(),
                &IID_IWIC_IMAGING_FACTORY,
                &mut dummy_wic,
            ),
            Some(S_OK)
        );

        // Corrupt-magic fake object passed to WIC & D2D1 vtable methods must return clean errors.
        let mut fake_obj = [0usize; 8];
        let fake_ptr = fake_obj.as_mut_ptr().cast::<c_void>();
        let wic_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(dummy_wic, 0));
        let mut out_qi: *mut c_void = ptr::null_mut();
        assert_eq!(
            wic_qi(fake_ptr, &IID_IWIC_IMAGING_FACTORY, &mut out_qi),
            E_INVALIDARG
        );
        let d2d_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(fac, 0));
        assert_eq!(
            d2d_qi(fake_ptr, &IID_ID2D1_FACTORY, &mut out_qi),
            E_INVALIDARG
        );

        com_release(dummy_wic);
        com_release(stroke);
        com_release(sink);
        com_release(path);
        com_release(fac);
    }
}

// ---- Test 2: 1,000-Case Deterministic WIC Image Decoder + COM Fuzz Harness ----

#[test]
fn entry738_wic_image_decoders_1000_fuzz_cases() {
    let mut rng = SplitMix64::new(0xE738_0001_5749_4301);
    let seeds: Vec<Vec<u8>> = vec![
        seed_png_header_stub(),
        seed_bmp_2x2(),
        seed_bmp_bitfields_2x2(),
        seed_jpeg_stub(),
        seed_gif_1x1(),
        seed_ico_2x2_dib(),
        seed_tiff_le_2x2(),
        seed_webp_stub(),
        seed_tga_2x2(),
    ];
    let all_formats = [
        WicPixelFormat::Gray8,
        WicPixelFormat::Rgb24,
        WicPixelFormat::Bgr24,
        WicPixelFormat::Rgba32,
        WicPixelFormat::Bgra32,
        WicPixelFormat::Pbgra32,
    ];
    let all_format_guids = [
        GUID_WIC_PIXEL_FORMAT_8BPP_GRAY,
        GUID_WIC_PIXEL_FORMAT_24BPP_RGB,
        GUID_WIC_PIXEL_FORMAT_24BPP_BGR,
        GUID_WIC_PIXEL_FORMAT_32BPP_RGBA,
        GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
        GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
    ];

    let mut wic_fac: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            try_co_create_wic_factory(
                &CLSID_WIC_IMAGING_FACTORY,
                ptr::null_mut(),
                &IID_IWIC_IMAGING_FACTORY,
                &mut wic_fac,
            )
        },
        Some(S_OK)
    );
    assert!(!wic_fac.is_null());

    let mut decoded_ok = 0usize;
    let mut com_ok = 0usize;

    for case in 0..1000usize {
        let payload = if case < seeds.len() {
            seeds[case].clone()
        } else if case % 10 == 0 {
            let len = rng.next_usize(256);
            let mut buf = vec![0u8; len];
            rng.fill_bytes(&mut buf);
            buf
        } else {
            let base = &seeds[rng.next_usize(seeds.len())];
            let mut m = rng.mutate_bytes(base);
            if rng.next_usize(3) == 0 {
                m = rng.mutate_bytes(&m);
            }
            m
        };

        // Direct pure-Rust decoder path across all formats.
        if let Ok((_container, frames)) = decode_image_frames_with_dpi(&payload) {
            decoded_ok += 1;
            for (img, dpi_x, dpi_y) in frames.iter().take(2) {
                assert!(dpi_x.is_finite() && *dpi_x > 0.0);
                assert!(dpi_y.is_finite() && *dpi_y > 0.0);
                assert!(img.width > 0 && img.height > 0);
                assert_eq!(
                    img.pixels.len(),
                    (img.width as usize) * (img.height as usize) * img.format.bytes_per_pixel()
                );

                // Exercise format conversion, scaling, clipping, flip/rotate, and CopyPixels.
                let target_fmt = all_formats[rng.next_usize(all_formats.len())];
                let _ = img.convert(target_fmt);

                let sw = 1 + (rng.next_u32() % 8);
                let sh = 1 + (rng.next_u32() % 8);
                let mode = rng.next_u32() % 6;
                let _ = img.scale(sw, sh, mode);

                let rx = (rng.next_u32() as i32) % 5 - 1;
                let ry = (rng.next_u32() as i32) % 5 - 1;
                let rw = (rng.next_u32() as i32) % 5 - 1;
                let rh = (rng.next_u32() as i32) % 5 - 1;
                let rect = WicRect {
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh,
                };
                let _ = img.clip(rect);
                let _ = img.flip_rotate(rng.next_u32() & 0x3F);

                let stride = rng.next_u32() % 64;
                let buf_len = rng.next_usize(128);
                let mut dst = vec![0u8; buf_len];
                let _ = img.copy_pixels(
                    if rng.next_usize(2) == 0 {
                        None
                    } else {
                        Some(rect)
                    },
                    stride,
                    &mut dst,
                );
            }
        }

        // Exercise WIC COM pipeline every 4th case (250 COM round-trips):
        // CreateStream -> InitializeFromMemory -> CreateDecoderFromStream -> GetFrame ->
        // CreateFormatConverter -> Initialize -> CopyPixels.
        if case % 4 == 0 {
            unsafe {
                let create_stream: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
                    std::mem::transmute(vtbl_slot(wic_fac, 14));
                let mut stream: *mut c_void = ptr::null_mut();
                if create_stream(wic_fac, &mut stream) == S_OK && !stream.is_null() {
                    let init_mem: unsafe extern "win64" fn(*mut c_void, *const u8, u32) -> i32 =
                        std::mem::transmute(vtbl_slot(stream, 16));
                    let ptr_in = if payload.is_empty() {
                        ptr::null()
                    } else {
                        payload.as_ptr()
                    };
                    let hr_init = init_mem(stream, ptr_in, payload.len() as u32);
                    if hr_init == S_OK {
                        let create_dec: unsafe extern "win64" fn(
                            *mut c_void,
                            *mut c_void,
                            *const Guid,
                            u32,
                            *mut *mut c_void,
                        ) -> i32 = std::mem::transmute(vtbl_slot(wic_fac, 4));
                        let mut dec: *mut c_void = ptr::null_mut();
                        if create_dec(wic_fac, stream, ptr::null(), 0, &mut dec) == S_OK
                            && !dec.is_null()
                        {
                            let get_frame: unsafe extern "win64" fn(
                                *mut c_void,
                                u32,
                                *mut *mut c_void,
                            )
                                -> i32 = std::mem::transmute(vtbl_slot(dec, 13));
                            let mut frame: *mut c_void = ptr::null_mut();
                            if get_frame(dec, 0, &mut frame) == S_OK && !frame.is_null() {
                                let create_conv: unsafe extern "win64" fn(
                                    *mut c_void,
                                    *mut *mut c_void,
                                )
                                    -> i32 = std::mem::transmute(vtbl_slot(wic_fac, 10));
                                let mut conv: *mut c_void = ptr::null_mut();
                                if create_conv(wic_fac, &mut conv) == S_OK && !conv.is_null() {
                                    let conv_init: unsafe extern "win64" fn(
                                        *mut c_void,
                                        *mut c_void,
                                        *const Guid,
                                        u32,
                                        *mut c_void,
                                        f64,
                                        u32,
                                    )
                                        -> i32 = std::mem::transmute(vtbl_slot(conv, 8));
                                    let dst_guid =
                                        &all_format_guids[rng.next_usize(all_format_guids.len())];
                                    if conv_init(conv, frame, dst_guid, 0, ptr::null_mut(), 0.0, 0)
                                        == S_OK
                                    {
                                        let copy_px: unsafe extern "win64" fn(
                                            *mut c_void,
                                            *const WicRect,
                                            u32,
                                            u32,
                                            *mut u8,
                                        )
                                            -> i32 = std::mem::transmute(vtbl_slot(conv, 7));
                                        let mut out_buf = [0u8; 64];
                                        let stride = rng.next_u32() % 32;
                                        let _ = copy_px(
                                            conv,
                                            ptr::null(),
                                            stride,
                                            out_buf.len() as u32,
                                            out_buf.as_mut_ptr(),
                                        );
                                        com_ok += 1;
                                    }
                                    com_release(conv);
                                }
                                com_release(frame);
                            }
                            com_release(dec);
                        }
                    }
                    com_release(stream);
                }
            }
        }
    }

    unsafe {
        com_release(wic_fac);
    }
    assert!(decoded_ok >= 5, "expected valid seeds to decode cleanly");
    assert!(
        com_ok >= 1,
        "expected COM decode + convert pipeline to succeed on valid seeds"
    );
}

// ---- Test 3: 1,000-Case Deterministic Direct2D COM Layer Fuzz Harness ----

#[test]
fn entry738_d2d1_com_layer_1000_fuzz_cases() {
    let mut rng = SplitMix64::new(0xE738_0002_4432_4431);

    unsafe {
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                &mut fac,
            ),
            S_OK
        );

        let create_hwnd_rt: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1RenderTargetProperties,
            *const D2d1HwndRenderTargetProperties,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 14));
        let rt_props = D2d1RenderTargetProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
            ..D2d1RenderTargetProperties::default()
        };
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: 0x0007_3800usize as *mut c_void,
            pixel_size: D2d1SizeU {
                width: 32,
                height: 32,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(create_hwnd_rt(fac, &rt_props, &hwnd_props, &mut rt), S_OK);

        // Pre-bind key vtable methods.
        let create_rect_geo: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1RectF,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 5));
        let create_rrect_geo: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1RoundedRect,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 6));
        let create_ellipse_geo: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1Ellipse,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 7));
        let create_geo_group: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const *mut c_void,
            u32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 8));
        let create_xform_geo: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D2d1Matrix3x2F,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 9));
        let create_path_geo: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(fac, 10));
        let create_stroke_style: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1StrokeStyleProperties,
            *const f32,
            u32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(fac, 11));

        let rt_create_bitmap: unsafe extern "win64" fn(
            *mut c_void,
            D2d1SizeU,
            *const c_void,
            u32,
            *const D2d1BitmapProperties,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(rt, 4));
        let rt_create_bitmap_brush: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D2d1BitmapBrushProperties,
            *const D2d1BrushProperties,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(rt, 7));
        let rt_create_solid_brush: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1ColorF,
            *const D2d1BrushProperties,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(rt, 8));
        let rt_create_stops: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1GradientStop,
            u32,
            u32,
            u32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(rt, 9));
        let rt_create_lgb: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1LinearGradientBrushProperties,
            *const D2d1BrushProperties,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(rt, 10));
        let rt_create_rgb: unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1RadialGradientBrushProperties,
            *const D2d1BrushProperties,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(vtbl_slot(rt, 11));
        let rt_draw_line: unsafe extern "win64" fn(
            *mut c_void,
            D2d1Point2F,
            D2d1Point2F,
            *mut c_void,
            f32,
            *mut c_void,
        ) = std::mem::transmute(vtbl_slot(rt, 15));
        let rt_fill_rect: unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, *mut c_void) =
            std::mem::transmute(vtbl_slot(rt, 17));
        let rt_draw_geo: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            f32,
            *mut c_void,
        ) = std::mem::transmute(vtbl_slot(rt, 22));
        let rt_fill_geo: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *mut c_void,
        ) = std::mem::transmute(vtbl_slot(rt, 23));
        let rt_draw_bitmap: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D2d1RectF,
            f32,
            u32,
            *const D2d1RectF,
        ) = std::mem::transmute(vtbl_slot(rt, 26));
        let rt_set_transform: unsafe extern "win64" fn(*mut c_void, *const D2d1Matrix3x2F) =
            std::mem::transmute(vtbl_slot(rt, 30));
        let rt_push_layer: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void) =
            std::mem::transmute(vtbl_slot(rt, 40));
        let rt_pop_layer: unsafe extern "win64" fn(*mut c_void) =
            std::mem::transmute(vtbl_slot(rt, 41));
        let rt_push_clip: unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, u32) =
            std::mem::transmute(vtbl_slot(rt, 45));
        let rt_pop_clip: unsafe extern "win64" fn(*mut c_void) =
            std::mem::transmute(vtbl_slot(rt, 46));
        let rt_clear: unsafe extern "win64" fn(*mut c_void, *const D2d1ColorF) =
            std::mem::transmute(vtbl_slot(rt, 47));
        let rt_begin_draw: unsafe extern "win64" fn(*mut c_void) =
            std::mem::transmute(vtbl_slot(rt, 48));
        let rt_end_draw: unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32 =
            std::mem::transmute(vtbl_slot(rt, 49));

        // Create a baseline solid brush and 4x4 bitmap for draw ops.
        let mut base_brush: *mut c_void = ptr::null_mut();
        let base_color = D2d1ColorF {
            r: 0.8,
            g: 0.4,
            b: 0.2,
            a: 0.9,
        };
        assert_eq!(
            rt_create_solid_brush(rt, &base_color, ptr::null(), &mut base_brush),
            S_OK
        );
        let bmp_src = [0xAAu8; 4 * 4 * 4];
        let mut base_bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            rt_create_bitmap(
                rt,
                D2d1SizeU {
                    width: 4,
                    height: 4,
                },
                bmp_src.as_ptr().cast(),
                16,
                ptr::null(),
                &mut base_bmp,
            ),
            S_OK
        );

        let mut ops_executed = 0usize;

        for case in 0..1000usize {
            let mut m = D2d1Matrix3x2F {
                m11: rng.next_f32_adversarial(),
                m12: rng.next_f32_adversarial(),
                m21: rng.next_f32_adversarial(),
                m22: rng.next_f32_adversarial(),
                dx: rng.next_f32_adversarial(),
                dy: rng.next_f32_adversarial(),
            };
            let _ = hle_d2d1_is_matrix_invertible(&m);
            let _ = hle_d2d1_invert_matrix(&mut m);
            let mut rot_m = D2d1Matrix3x2F::identity();
            hle_d2d1_make_rotate_matrix(
                rng.next_f32_adversarial(),
                D2d1Point2F {
                    x: rng.next_f32_adversarial(),
                    y: rng.next_f32_adversarial(),
                },
                &mut rot_m,
            );
            hle_d2d1_make_skew_matrix(
                rng.next_f32_adversarial(),
                rng.next_f32_adversarial(),
                D2d1Point2F {
                    x: rng.next_f32_adversarial(),
                    y: rng.next_f32_adversarial(),
                },
                &mut rot_m,
            );

            match case % 8 {
                0 => {
                    // Bitmap creation & CopyFromMemory / CopyFromBitmap edge cases
                    let w = if rng.next_usize(4) == 0 {
                        rng.next_u32()
                    } else {
                        rng.next_u32() % 16
                    };
                    let h = if rng.next_usize(4) == 0 {
                        rng.next_u32()
                    } else {
                        rng.next_u32() % 16
                    };
                    let mut tmp_bmp: *mut c_void = ptr::null_mut();
                    let hr = rt_create_bitmap(
                        rt,
                        D2d1SizeU {
                            width: w,
                            height: h,
                        },
                        ptr::null(),
                        rng.next_u32() % 64,
                        ptr::null(),
                        &mut tmp_bmp,
                    );
                    if hr == S_OK && !tmp_bmp.is_null() {
                        let copy_mem: unsafe extern "win64" fn(
                            *mut c_void,
                            *const D2d1RectU,
                            *const c_void,
                            u32,
                        ) -> i32 = std::mem::transmute(vtbl_slot(tmp_bmp, 10));
                        let dr = D2d1RectU {
                            left: rng.next_u32() % 8,
                            top: rng.next_u32() % 8,
                            right: rng.next_u32() % 12,
                            bottom: rng.next_u32() % 12,
                        };
                        let small_buf = [0x55u8; 64];
                        let pitch = if rng.next_usize(3) == 0 {
                            0
                        } else {
                            4 * (1 + (rng.next_u32() % 4))
                        };
                        let _ = copy_mem(
                            tmp_bmp,
                            &dr,
                            if rng.next_usize(4) == 0 {
                                ptr::null()
                            } else {
                                small_buf.as_ptr().cast()
                            },
                            pitch,
                        );
                        let copy_bmp: unsafe extern "win64" fn(
                            *mut c_void,
                            *const D2d1Point2U,
                            *mut c_void,
                            *const D2d1RectU,
                        ) -> i32 = std::mem::transmute(vtbl_slot(tmp_bmp, 8));
                        let pt = D2d1Point2U {
                            x: rng.next_u32() % 16,
                            y: rng.next_u32() % 16,
                        };
                        let _ = copy_bmp(tmp_bmp, &pt, base_bmp, &dr);
                        com_release(tmp_bmp);
                    }
                }
                1 => {
                    // Solid, LinearGradient, RadialGradient, and Bitmap brushes with adversarial params
                    let stops_arr = [
                        D2d1GradientStop {
                            position: rng.next_f32_adversarial(),
                            color: D2d1ColorF {
                                r: rng.next_f32_adversarial(),
                                g: rng.next_f32_adversarial(),
                                b: rng.next_f32_adversarial(),
                                a: rng.next_f32_adversarial(),
                            },
                        },
                        D2d1GradientStop {
                            position: rng.next_f32_adversarial(),
                            color: base_color,
                        },
                    ];
                    let mut sc: *mut c_void = ptr::null_mut();
                    let hr = rt_create_stops(
                        rt,
                        stops_arr.as_ptr(),
                        rng.next_u32() % 3,
                        D2D1_GAMMA_2_2,
                        rng.next_u32() % 4,
                        &mut sc,
                    );
                    if hr == S_OK && !sc.is_null() {
                        let lg_props = D2d1LinearGradientBrushProperties {
                            start_point: D2d1Point2F {
                                x: rng.next_f32_adversarial(),
                                y: rng.next_f32_adversarial(),
                            },
                            end_point: D2d1Point2F {
                                x: rng.next_f32_adversarial(),
                                y: rng.next_f32_adversarial(),
                            },
                        };
                        let mut lgb: *mut c_void = ptr::null_mut();
                        if rt_create_lgb(rt, &lg_props, ptr::null(), sc, &mut lgb) == S_OK {
                            let r = D2d1RectF {
                                left: 0.0,
                                top: 0.0,
                                right: 8.0,
                                bottom: 8.0,
                            };
                            rt_begin_draw(rt);
                            rt_fill_rect(rt, &r, lgb);
                            let _ = rt_end_draw(rt, ptr::null_mut(), ptr::null_mut());
                            com_release(lgb);
                        }
                        let rg_props = D2d1RadialGradientBrushProperties {
                            center: D2d1Point2F {
                                x: rng.next_f32_adversarial(),
                                y: rng.next_f32_adversarial(),
                            },
                            gradient_origin_offset: D2d1Point2F {
                                x: rng.next_f32_adversarial(),
                                y: rng.next_f32_adversarial(),
                            },
                            radius_x: rng.next_f32_adversarial(),
                            radius_y: rng.next_f32_adversarial(),
                        };
                        let mut rgb: *mut c_void = ptr::null_mut();
                        if rt_create_rgb(rt, &rg_props, ptr::null(), sc, &mut rgb) == S_OK {
                            com_release(rgb);
                        }
                        com_release(sc);
                    }
                    let bb_props = D2d1BitmapBrushProperties {
                        extend_mode_x: rng.next_u32() % 4,
                        extend_mode_y: rng.next_u32() % 4,
                        interpolation_mode: rng.next_u32() % 3,
                    };
                    let mut bb: *mut c_void = ptr::null_mut();
                    if rt_create_bitmap_brush(rt, base_bmp, &bb_props, ptr::null(), &mut bb) == S_OK
                    {
                        com_release(bb);
                    }
                }
                2 => {
                    // PathGeometry + GeometrySink with lines, beziers, qbeziers, arcs + Fill/DrawGeometry
                    let mut path: *mut c_void = ptr::null_mut();
                    if create_path_geo(fac, &mut path) == S_OK && !path.is_null() {
                        let path_open: unsafe extern "win64" fn(
                            *mut c_void,
                            *mut *mut c_void,
                        ) -> i32 = std::mem::transmute(vtbl_slot(path, 17));
                        let mut sink: *mut c_void = ptr::null_mut();
                        if path_open(path, &mut sink) == S_OK && !sink.is_null() {
                            let begin_fig: unsafe extern "win64" fn(*mut c_void, D2d1Point2F, u32) =
                                std::mem::transmute(vtbl_slot(sink, 5));
                            let add_line: unsafe extern "win64" fn(*mut c_void, D2d1Point2F) =
                                std::mem::transmute(vtbl_slot(sink, 10));
                            let add_bezier: unsafe extern "win64" fn(
                                *mut c_void,
                                *const D2d1BezierSegment,
                            ) = std::mem::transmute(vtbl_slot(sink, 11));
                            let add_qbezier: unsafe extern "win64" fn(
                                *mut c_void,
                                *const D2d1QuadraticBezierSegment,
                            ) = std::mem::transmute(vtbl_slot(sink, 12));
                            let add_arc: unsafe extern "win64" fn(
                                *mut c_void,
                                *const D2d1ArcSegment,
                            ) = std::mem::transmute(vtbl_slot(sink, 14));
                            let end_fig: unsafe extern "win64" fn(*mut c_void, u32) =
                                std::mem::transmute(vtbl_slot(sink, 8));
                            let close_sink: unsafe extern "win64" fn(*mut c_void) -> i32 =
                                std::mem::transmute(vtbl_slot(sink, 9));

                            begin_fig(
                                sink,
                                D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                                rng.next_u32() % 2,
                            );
                            add_line(
                                sink,
                                D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                            );
                            let bz = D2d1BezierSegment {
                                point1: D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                                point2: D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                                point3: D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                            };
                            add_bezier(sink, &bz);
                            let qbz = D2d1QuadraticBezierSegment {
                                point1: D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                                point2: D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                            };
                            add_qbezier(sink, &qbz);
                            let arc = D2d1ArcSegment {
                                point: D2d1Point2F {
                                    x: rng.next_f32_adversarial(),
                                    y: rng.next_f32_adversarial(),
                                },
                                size: D2d1SizeF {
                                    width: rng.next_f32_adversarial(),
                                    height: rng.next_f32_adversarial(),
                                },
                                rotation_angle: rng.next_f32_adversarial(),
                                sweep_direction: rng.next_u32() % 2,
                                arc_size: rng.next_u32() % 2,
                            };
                            add_arc(sink, &arc);
                            end_fig(sink, rng.next_u32() % 2);
                            let _ = close_sink(sink);
                            com_release(sink);
                        }
                        rt_begin_draw(rt);
                        rt_fill_geo(rt, path, base_brush, ptr::null_mut());
                        rt_draw_geo(
                            rt,
                            path,
                            base_brush,
                            rng.next_f32_adversarial(),
                            ptr::null_mut(),
                        );
                        let _ = rt_end_draw(rt, ptr::null_mut(), ptr::null_mut());
                        com_release(path);
                    }
                }
                3 => {
                    // Rect, RoundedRect, Ellipse, GeometryGroup, TransformedGeometry
                    let r = D2d1RectF {
                        left: rng.next_f32_adversarial(),
                        top: rng.next_f32_adversarial(),
                        right: rng.next_f32_adversarial(),
                        bottom: rng.next_f32_adversarial(),
                    };
                    let mut g1: *mut c_void = ptr::null_mut();
                    let mut g2: *mut c_void = ptr::null_mut();
                    let _ = create_rect_geo(fac, &r, &mut g1);
                    let rr = D2d1RoundedRect {
                        rect: r,
                        radius_x: rng.next_f32_adversarial(),
                        radius_y: rng.next_f32_adversarial(),
                    };
                    let _ = create_rrect_geo(fac, &rr, &mut g2);
                    let el = D2d1Ellipse {
                        point: D2d1Point2F {
                            x: rng.next_f32_adversarial(),
                            y: rng.next_f32_adversarial(),
                        },
                        radius_x: rng.next_f32_adversarial(),
                        radius_y: rng.next_f32_adversarial(),
                    };
                    let mut g3: *mut c_void = ptr::null_mut();
                    let _ = create_ellipse_geo(fac, &el, &mut g3);
                    if !g1.is_null() && !g2.is_null() && !g3.is_null() {
                        let arr = [g1, g2, g3];
                        let mut grp: *mut c_void = ptr::null_mut();
                        let count = if rng.next_usize(10) == 0 { u32::MAX } else { 3 };
                        if create_geo_group(
                            fac,
                            if rng.next_usize(2) == 0 {
                                D2D1_FILL_MODE_ALTERNATE
                            } else {
                                D2D1_FILL_MODE_WINDING
                            },
                            arr.as_ptr(),
                            count,
                            &mut grp,
                        ) == S_OK
                            && !grp.is_null()
                        {
                            let mut xg: *mut c_void = ptr::null_mut();
                            if create_xform_geo(fac, grp, &m, &mut xg) == S_OK && !xg.is_null() {
                                rt_begin_draw(rt);
                                rt_fill_geo(rt, xg, base_brush, ptr::null_mut());
                                let _ = rt_end_draw(rt, ptr::null_mut(), ptr::null_mut());
                                com_release(xg);
                            }
                            com_release(grp);
                        }
                    }
                    com_release(g3);
                    com_release(g2);
                    com_release(g1);
                }
                4 => {
                    // StrokeStyle + dashed DrawLine with adversarial stroke_width / dash_offset
                    let ss_props = D2d1StrokeStyleProperties {
                        start_cap: rng.next_u32() % 5,
                        end_cap: rng.next_u32() % 5,
                        dash_cap: rng.next_u32() % 5,
                        line_join: rng.next_u32() % 5,
                        miter_limit: rng.next_f32_adversarial(),
                        dash_style: rng.next_u32() % 7,
                        dash_offset: rng.next_f32_adversarial(),
                    };
                    let dashes = [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ];
                    let mut ss: *mut c_void = ptr::null_mut();
                    if create_stroke_style(
                        fac,
                        &ss_props,
                        dashes.as_ptr(),
                        rng.next_u32() % 4,
                        &mut ss,
                    ) == S_OK
                        && !ss.is_null()
                    {
                        rt_begin_draw(rt);
                        rt_draw_line(
                            rt,
                            D2d1Point2F {
                                x: rng.next_f32_adversarial(),
                                y: rng.next_f32_adversarial(),
                            },
                            D2d1Point2F {
                                x: rng.next_f32_adversarial(),
                                y: rng.next_f32_adversarial(),
                            },
                            base_brush,
                            rng.next_f32_adversarial(),
                            ss,
                        );
                        let _ = rt_end_draw(rt, ptr::null_mut(), ptr::null_mut());
                        com_release(ss);
                    }
                }
                5 => {
                    // Layers, clips, transforms, Clear, and DrawBitmap
                    let clip_r = D2d1RectF {
                        left: rng.next_f32_adversarial(),
                        top: rng.next_f32_adversarial(),
                        right: rng.next_f32_adversarial(),
                        bottom: rng.next_f32_adversarial(),
                    };
                    let lp = D2d1LayerParameters {
                        content_bounds: clip_r,
                        geometric_mask: ptr::null_mut(),
                        mask_antialias_mode: rng.next_u32() % 2,
                        mask_transform: m,
                        opacity: rng.next_f32_adversarial(),
                        opacity_brush: ptr::null_mut(),
                        layer_options: rng.next_u32() % 2,
                    };
                    rt_begin_draw(rt);
                    rt_set_transform(rt, &m);
                    rt_push_clip(rt, &clip_r, rng.next_u32() % 2);
                    rt_push_layer(
                        rt,
                        (&lp as *const D2d1LayerParameters).cast(),
                        ptr::null_mut(),
                    );
                    let c = D2d1ColorF {
                        r: rng.next_f32_adversarial(),
                        g: rng.next_f32_adversarial(),
                        b: rng.next_f32_adversarial(),
                        a: rng.next_f32_adversarial(),
                    };
                    rt_clear(rt, &c);
                    rt_draw_bitmap(
                        rt,
                        base_bmp,
                        &clip_r,
                        rng.next_f32_adversarial(),
                        rng.next_u32() % 3,
                        ptr::null(),
                    );
                    rt_pop_layer(rt);
                    rt_pop_clip(rt);
                    let id = D2d1Matrix3x2F::identity();
                    rt_set_transform(rt, &id);
                    let _ = rt_end_draw(rt, ptr::null_mut(), ptr::null_mut());
                }
                6 => {
                    // Null / low-address / corrupt COM pointers across RT & Factory calls
                    let bad_ptr = (rng.next_u16() as usize & 0x0FFF) as *mut c_void;
                    let mut out_p: *mut c_void = ptr::null_mut();
                    let _ = create_rect_geo(bad_ptr, ptr::null(), &mut out_p);
                    let _ = create_geo_group(fac, 0, bad_ptr.cast(), 4, &mut out_p);
                    let _ = rt_create_solid_brush(bad_ptr, &base_color, ptr::null(), &mut out_p);
                    rt_fill_rect(rt, ptr::null(), bad_ptr);
                    rt_draw_geo(rt, bad_ptr, base_brush, 1.0, bad_ptr);
                }
                _ => {
                    // Unbalanced PopLayer / PopAxisAlignedClip / EndDraw safety
                    rt_pop_layer(rt);
                    rt_pop_clip(rt);
                    let _ = rt_end_draw(rt, ptr::null_mut(), ptr::null_mut());
                }
            }
            ops_executed += 1;
        }

        assert_eq!(ops_executed, 1000);
        com_release(base_bmp);
        com_release(base_brush);
        com_release(rt);
        com_release(fac);
    }
}
