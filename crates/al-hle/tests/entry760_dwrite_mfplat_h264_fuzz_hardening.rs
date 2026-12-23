//! Entry #760 (M13): DirectWrite, MFPlat COM, and H.264 decoder security-boundary fuzz hardening.
//!
//! 3x 1,000-case deterministic `SplitMix64` fuzz harnesses (3,000 total structured + mutated cases,
//! zero external crates) plus targeted regressions covering:
//! 1. `dwrite_com.rs`: SFNT/TTC/cmap/name/hmtx/loca/glyf parsing, `font_match_key` overflow guard,
//!    tracked `FontTableContext` double-release & forged-pointer protection, `GetDesignGlyphMetrics`
//!    batch cap & slice bounds, `CreateGlyphRunAnalysis` / `GetGlyphRunOutline` slice validation,
//!    `IDWriteFactory5` container bounds, and `IDWriteFontFallbackBuilder` range/count bounds.
//! 2. `mfplat_com.rs`: canonical slice-range validation across `IMFAttributes`, `IMFByteStream`,
//!    `IMF2DBuffer`, `MfPropVariant`, and `com_vtable_slot` (vtable range + slot pointer validation),
//!    `IMFDXGIBuffer::SetUnknown` cap, `WAV` seek `u128` clamping without truncation, and 1,000
//!    mutated container/COM fuzz cases.
//! 3. `mfplat_h264.rs`: Annex-B/AVCC NAL framing, RBSP unescaping, Exp-Golomb bitreader, SPS/PPS/
//!    slice header parsing, multi-slice mid-frame SPS mismatch rejection, DPB resolution-mismatch
//!    collocated bounds in `is_col_zero`/`derive_temporal_direct_block`, POC/MV overflow-safe math
//!    in deblocking & implicit bi-prediction weights, and 1,000 structured + mutated decode cases.

use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, S_OK};
use al_hle::dwrite_com::{
    analyze_sfnt_header, lookup_export as lookup_dwrite_export, parse_sfnt_font,
    DwriteGlyphMetrics, DwriteGlyphOffset, DwriteGlyphRun, DwriteMatrix, DwriteUnicodeRange,
    DWRITE_FACTORY_TYPE_ISOLATED, DWRITE_FONT_FACE_TYPE_TRUETYPE, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_NORMAL, IID_IDWRITE_FACTORY5,
};
use al_hle::mfplat_com::{
    lookup_mfplat_export, mf_prop_variant_clear, MfAttributesStore, MfComObject,
    MfMediaBufferState, MfPlatformState, MfPropVariant, MfSampleState, IID_IMF_2D_BUFFER,
    IID_IMF_DXGI_BUFFER, MF_MAX_ATTRIBUTES_PER_STORE, MF_SOURCE_READER_FIRST_AUDIO_STREAM,
    MF_SOURCE_READER_FIRST_VIDEO_STREAM, VT_UNKNOWN, VT_VECTOR_UI1,
};
use al_hle::mfplat_h264::{
    extract_mp4_avcc_configs, extract_mp4_video_colorimetry, parse_annex_b_h264,
    parse_mp4_clli_box, parse_mp4_colr_box, parse_mp4_mdcv_box, split_annex_b_nals,
    split_length_prefixed_nals, unescape_rbsp, AvccConfig, H264BitReader, H264Decoder,
    H264OutputFormat, Pps, Sps,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    fn mutate_bytes(&mut self, buf: &mut Vec<u8>) {
        let ops = 1 + self.next_usize(6);
        for _ in 0..ops {
            if buf.is_empty() {
                buf.push(self.next_u64() as u8);
                continue;
            }
            match self.next_usize(5) {
                0 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] ^= 1u8 << self.next_usize(8);
                }
                1 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] = self.next_u64() as u8;
                }
                2 => {
                    let idx = self.next_usize(buf.len());
                    let b = self.next_u64() as u8;
                    if buf.len() < 16_384 {
                        buf.insert(idx, b);
                    }
                }
                3 => {
                    if buf.len() > 1 {
                        let new_len = 1 + self.next_usize(buf.len());
                        buf.truncate(new_len);
                    }
                }
                _ => {
                    let idx = self.next_usize(buf.len());
                    let interesting: [u8; 8] = [0x00, 0x01, 0x03, 0x7F, 0x80, 0xFE, 0xFF, 0x42];
                    buf[idx] = interesting[self.next_usize(interesting.len())];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! com_fn {
    ($($args:ty),* => $ret:ty) => {
        unsafe extern "win64" fn($($args),*) -> $ret
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! com_fn {
    ($($args:ty),* => $ret:ty) => {
        unsafe extern "system" fn($($args),*) -> $ret
    };
}

unsafe fn vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = unsafe { *obj.cast::<*const *const c_void>() };
    unsafe { *vtbl.add(slot) }
}

unsafe fn com_release(obj: *mut c_void) -> u32 {
    type FnRelease = com_fn!(*mut c_void => u32);
    let f: FnRelease = unsafe { std::mem::transmute(vtbl_slot(obj, 2)) };
    unsafe { f(obj) }
}

unsafe fn com_qi(obj: *mut c_void, iid: &Guid, out: *mut *mut c_void) -> i32 {
    type FnQi = com_fn!(*mut c_void, *const Guid, *mut *mut c_void => i32);
    let f: FnQi = unsafe { std::mem::transmute(vtbl_slot(obj, 0)) };
    unsafe { f(obj, iid, out) }
}

// ============================================================================
// Harness 1: DirectWrite (`dwrite_com.rs`) — Targeted Regressions + 1,000 Fuzz Cases
// ============================================================================

fn build_minimal_sfnt(format12_unsorted: bool) -> Vec<u8> {
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[40..42].copy_from_slice(&600i16.to_be_bytes());
    head[42..44].copy_from_slice(&800i16.to_be_bytes());

    let num_glyphs: u16 = 8;
    let mut maxp = vec![0u8; 6];
    maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

    let mut hmtx = Vec::with_capacity(usize::from(num_glyphs) * 4);
    for _ in 0..num_glyphs {
        hmtx.extend_from_slice(&600u16.to_be_bytes());
        hmtx.extend_from_slice(&40i16.to_be_bytes());
    }

    let fam_utf16: Vec<u8> = "Entry760Test"
        .encode_utf16()
        .flat_map(u16::to_be_bytes)
        .collect();
    let mut name = Vec::new();
    name.extend_from_slice(&0u16.to_be_bytes());
    name.extend_from_slice(&1u16.to_be_bytes());
    name.extend_from_slice(&(6u16 + 12).to_be_bytes());
    for v in [3u16, 1, 0x0409, 1, fam_utf16.len() as u16, 0] {
        name.extend_from_slice(&v.to_be_bytes());
    }
    name.extend_from_slice(&fam_utf16);

    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    if format12_unsorted {
        // Platform 3, Encoding 10 -> Format 12 with intentionally unsorted groups
        cmap.extend_from_slice(&3u16.to_be_bytes());
        cmap.extend_from_slice(&10u16.to_be_bytes());
        cmap.extend_from_slice(&12u32.to_be_bytes());
        let mut sub12 = Vec::new();
        sub12.extend_from_slice(&12u16.to_be_bytes()); // format
        sub12.extend_from_slice(&0u16.to_be_bytes()); // reserved
        sub12.extend_from_slice(&(16u32 + 2 * 12).to_be_bytes()); // length
        sub12.extend_from_slice(&0u32.to_be_bytes()); // language
        sub12.extend_from_slice(&2u32.to_be_bytes()); // numGroups
                                                      // Group 0 (higher codepoints first — unsorted!)
        sub12.extend_from_slice(&0x0061u32.to_be_bytes()); // 'a'
        sub12.extend_from_slice(&0x0063u32.to_be_bytes()); // 'c'
        sub12.extend_from_slice(&4u32.to_be_bytes()); // gid 4..=6
                                                      // Group 1 (lower codepoints second)
        sub12.extend_from_slice(&0x0041u32.to_be_bytes()); // 'A'
        sub12.extend_from_slice(&0x0043u32.to_be_bytes()); // 'C'
        sub12.extend_from_slice(&1u32.to_be_bytes()); // gid 1..=3
        cmap.extend_from_slice(&sub12);
    } else {
        cmap.extend_from_slice(&3u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&12u32.to_be_bytes());
        let mut sub4 = Vec::new();
        let seg_count = 2u16;
        let seg_count_x2 = seg_count * 2;
        let sub_len = 14 + usize::from(seg_count_x2) * 4 + 2;
        sub4.extend_from_slice(&4u16.to_be_bytes());
        sub4.extend_from_slice(&(sub_len as u16).to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&seg_count_x2.to_be_bytes());
        sub4.extend_from_slice(&2u16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&2u16.to_be_bytes());
        for ec in [0x0046u16, 0xFFFF] {
            sub4.extend_from_slice(&ec.to_be_bytes());
        }
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for sc in [0x0041u16, 0xFFFF] {
            sub4.extend_from_slice(&sc.to_be_bytes());
        }
        for delta in [-64i16, 1i16] {
            sub4.extend_from_slice(&delta.to_be_bytes());
        }
        for _ in 0..seg_count {
            sub4.extend_from_slice(&0u16.to_be_bytes());
        }
        cmap.extend_from_slice(&sub4);
    }

    let tables: &[([u8; 4], &[u8])] = &[
        (*b"cmap", &cmap),
        (*b"head", &head),
        (*b"hhea", &hhea),
        (*b"hmtx", &hmtx),
        (*b"maxp", &maxp),
        (*b"name", &name),
    ];
    let num_tables = tables.len() as u16;
    let dir_size = 12 + tables.len() * 16;
    let mut data_off = (dir_size + 3) & !3;
    let mut out = vec![0u8; data_off];
    out[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    out[4..6].copy_from_slice(&num_tables.to_be_bytes());
    for (idx, (tag, payload)) in tables.iter().enumerate() {
        let rec_off = 12 + idx * 16;
        out[rec_off..rec_off + 4].copy_from_slice(tag);
        out[rec_off + 8..rec_off + 12].copy_from_slice(&(data_off as u32).to_be_bytes());
        out[rec_off + 12..rec_off + 16].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
        let pad = (4 - (payload.len() & 3)) & 3;
        out.resize(out.len() + pad, 0);
        data_off = out.len();
    }
    out
}

#[test]
fn entry760_dwrite_com_1000_case_sfnt_com_fuzz_hardening() {
    // --- Targeted regressions ---
    // 1. Format 12 cmap with unsorted groups must still map codepoints deterministically.
    let sfnt_f12 = parse_sfnt_font(Arc::new(build_minimal_sfnt(true)), 0)
        .expect("minimal format-12 sfnt should parse");
    assert_eq!(sfnt_f12.glyph_index('A' as u32), 1);
    assert_eq!(sfnt_f12.glyph_index('B' as u32), 2);
    assert_eq!(sfnt_f12.glyph_index('a' as u32), 4);
    assert_eq!(sfnt_f12.glyph_index('c' as u32), 6);

    // 2. Create IDWriteFactory5 via exported DWriteCreateFactory.
    type FnCreateFactory = com_fn!(u32, *const Guid, *mut *mut c_void => i32);
    let create_factory: FnCreateFactory = unsafe {
        std::mem::transmute(
            lookup_dwrite_export("DWriteCreateFactory").expect("DWriteCreateFactory export")
                as usize,
        )
    };
    let mut factory: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            create_factory(
                DWRITE_FACTORY_TYPE_ISOLATED,
                &IID_IDWRITE_FACTORY5,
                &mut factory,
            )
        },
        S_OK
    );
    assert!(!factory.is_null());

    // 3. font_match_key overflow regression: GetFirstMatchingFont with weight=0x8000_0000 & stretch=u32::MAX.
    type FnGetSysColl = com_fn!(*mut c_void, *mut *mut c_void, i32 => i32);
    type FnGetFam = com_fn!(*mut c_void, u32, *mut *mut c_void => i32);
    type FnGetFirstMatch = com_fn!(*mut c_void, u32, u32, u32, *mut *mut c_void => i32);
    let mut coll: *mut c_void = ptr::null_mut();
    let get_sys_coll: FnGetSysColl = unsafe { std::mem::transmute(vtbl_slot(factory, 3)) };
    assert_eq!(unsafe { get_sys_coll(factory, &mut coll, 0) }, S_OK);
    let mut fam: *mut c_void = ptr::null_mut();
    let get_fam: FnGetFam = unsafe { std::mem::transmute(vtbl_slot(coll, 4)) };
    assert_eq!(unsafe { get_fam(coll, 0, &mut fam) }, S_OK);
    let get_first_match: FnGetFirstMatch = unsafe { std::mem::transmute(vtbl_slot(fam, 7)) };
    for &(w, sr, st) in &[
        (0x8000_0000u32, u32::MAX, 0u32),
        (u32::MAX, 0x8000_0000u32, 2u32),
        (0x7FFF_FFFFu32, 0x7FFF_FFFFu32, 1u32),
    ] {
        let mut matched: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { get_first_match(fam, w, sr, st, &mut matched) },
            S_OK
        );
        assert!(!matched.is_null());
        unsafe { com_release(matched) };
    }
    unsafe {
        com_release(fam);
        com_release(coll);
    }

    // 4. Create an in-memory font file + font face for COM hardening regressions.
    type FnCreateInMemLoader = com_fn!(*mut c_void, *mut *mut c_void => i32);
    type FnCreateInMemRef =
        com_fn!(*mut c_void, *mut c_void, *const c_void, u32, *mut c_void, *mut *mut c_void => i32);
    type FnCreateFontFace =
        com_fn!(*mut c_void, u32, u32, *const *mut c_void, u32, u32, *mut *mut c_void => i32);
    let create_loader: FnCreateInMemLoader = unsafe { std::mem::transmute(vtbl_slot(factory, 44)) };
    let mut loader: *mut c_void = ptr::null_mut();
    assert_eq!(unsafe { create_loader(factory, &mut loader) }, S_OK);

    let sfnt_bytes = build_minimal_sfnt(false);
    let create_ref: FnCreateInMemRef = unsafe { std::mem::transmute(vtbl_slot(loader, 4)) };
    let mut font_file: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            create_ref(
                loader,
                factory,
                sfnt_bytes.as_ptr().cast(),
                sfnt_bytes.len() as u32,
                ptr::null_mut(),
                &mut font_file,
            )
        },
        S_OK
    );

    let create_face: FnCreateFontFace = unsafe { std::mem::transmute(vtbl_slot(factory, 9)) };
    let mut face: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            create_face(
                factory,
                DWRITE_FONT_FACE_TYPE_TRUETYPE,
                1,
                &font_file,
                0,
                0,
                &mut face,
            )
        },
        S_OK
    );

    // 5. GetDesignGlyphMetrics: reject batch > 65_536 and near-top-of-address-space slice ranges.
    type FnGetDesignMetrics =
        com_fn!(*mut c_void, *const u16, u32, *mut DwriteGlyphMetrics, i32 => i32);
    let get_design_metrics: FnGetDesignMetrics =
        unsafe { std::mem::transmute(vtbl_slot(face, 10)) };
    let mut out_gm = [DwriteGlyphMetrics::default(); 2];
    let gids = [1u16, 2u16];
    assert_eq!(
        unsafe { get_design_metrics(face, gids.as_ptr(), u32::MAX, out_gm.as_mut_ptr(), 0) },
        E_INVALIDARG
    );
    #[cfg(target_pointer_width = "64")]
    {
        let edge_ptr = 0x0000_7FFF_FFFF_FFF8usize as *const u16;
        assert_eq!(
            unsafe { get_design_metrics(face, edge_ptr, 16, out_gm.as_mut_ptr(), 0) },
            E_INVALIDARG
        );
    }

    // 6. TryGetFontTable + ReleaseFontTable double-release & forged-pointer safety.
    type FnTryGetTable =
        com_fn!(*mut c_void, u32, *mut *const c_void, *mut u32, *mut *mut c_void, *mut i32 => i32);
    type FnReleaseTable = com_fn!(*mut c_void, *mut c_void => ());
    let try_get_table: FnTryGetTable = unsafe { std::mem::transmute(vtbl_slot(face, 12)) };
    let release_table: FnReleaseTable = unsafe { std::mem::transmute(vtbl_slot(face, 13)) };
    let mut tbl_ptr: *const c_void = ptr::null();
    let mut tbl_size: u32 = 0;
    let mut tbl_ctx: *mut c_void = ptr::null_mut();
    let mut exists: i32 = 0;
    let head_tag = u32::from_le_bytes(*b"head");
    assert_eq!(
        unsafe {
            try_get_table(
                face,
                head_tag,
                &mut tbl_ptr,
                &mut tbl_size,
                &mut tbl_ctx,
                &mut exists,
            )
        },
        S_OK
    );
    assert_eq!(exists, 1);
    assert!(!tbl_ctx.is_null());
    unsafe {
        // Valid release, then double-release, then forged pointer — must all be safe no-ops after first.
        release_table(face, tbl_ctx);
        release_table(face, tbl_ctx);
        release_table(face, 0x0000_0000_1234_5678usize as *mut c_void);
    }

    // 7. CreateGlyphRunAnalysis rejects non-canonical slice ranges on glyph_advances / glyph_offsets.
    #[cfg(target_pointer_width = "64")]
    {
        type FnCreateGra = com_fn!(
            *mut c_void, *const DwriteGlyphRun, f32, *const DwriteMatrix, u32, u32, f32, f32, *mut *mut c_void => i32
        );
        let create_gra: FnCreateGra = unsafe { std::mem::transmute(vtbl_slot(factory, 23)) };
        let bad_run = DwriteGlyphRun {
            font_face: face,
            font_em_size: 16.0,
            glyph_count: 2,
            glyph_indices: gids.as_ptr(),
            glyph_advances: 0x0000_7FFF_FFFF_FFFEusize as *const f32,
            glyph_offsets: ptr::null(),
            is_sideways: 0,
            bidi_level: 0,
        };
        let mut gra: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_gra(
                    factory,
                    &bad_run,
                    1.0,
                    ptr::null(),
                    0,
                    0,
                    0.0,
                    0.0,
                    &mut gra,
                )
            },
            E_INVALIDARG
        );
        assert!(gra.is_null());

        let bad_run_off = DwriteGlyphRun {
            glyph_advances: ptr::null(),
            glyph_offsets: 0x0000_7FFF_FFFF_FFFEusize as *const DwriteGlyphOffset,
            ..bad_run
        };
        assert_eq!(
            unsafe {
                create_gra(
                    factory,
                    &bad_run_off,
                    1.0,
                    ptr::null(),
                    0,
                    0,
                    0.0,
                    0.0,
                    &mut gra,
                )
            },
            E_INVALIDARG
        );

        // IDWriteFactory5::AnalyzeContainerType & UnpackFontFile near canonical top.
        type FnAnalyzeContainer = com_fn!(*mut c_void, *const c_void, u32 => u32);
        type FnUnpackFont = com_fn!(*mut c_void, u32, *const c_void, u32, *mut *mut c_void => i32);
        let analyze_container: FnAnalyzeContainer =
            unsafe { std::mem::transmute(vtbl_slot(factory, 46)) };
        let unpack_font: FnUnpackFont = unsafe { std::mem::transmute(vtbl_slot(factory, 47)) };
        assert_eq!(
            unsafe { analyze_container(factory, 0x0000_7FFF_FFFF_FFFEusize as *const c_void, 4) },
            0
        );
        let mut out_stream: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                unpack_font(
                    factory,
                    1,
                    0x0000_7FFF_FFFF_FFFEusize as *const c_void,
                    16,
                    &mut out_stream,
                )
            },
            E_INVALIDARG
        );
    }

    // 8. IDWriteFontFallbackBuilder::AddMapping rejects out-of-range slices cleanly.
    #[cfg(target_pointer_width = "64")]
    {
        type FnCreateFfb = com_fn!(*mut c_void, *mut *mut c_void => i32);
        type FnAddMapping = com_fn!(
            *mut c_void, *const DwriteUnicodeRange, u32, *const *const u16, u32, *mut c_void, *const u16, *const u16, f32 => i32
        );
        let create_ffb: FnCreateFfb = unsafe { std::mem::transmute(vtbl_slot(factory, 27)) };
        let mut ffb: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_ffb(factory, &mut ffb) }, S_OK);
        let add_mapping: FnAddMapping = unsafe { std::mem::transmute(vtbl_slot(ffb, 3)) };
        let fam_w: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        let fam_ptrs = [fam_w.as_ptr()];
        assert_eq!(
            unsafe {
                add_mapping(
                    ffb,
                    0x0000_7FFF_FFFF_FFFCusize as *const DwriteUnicodeRange,
                    4,
                    fam_ptrs.as_ptr(),
                    1,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    1.0,
                )
            },
            E_INVALIDARG
        );
        unsafe { com_release(ffb) };
    }

    // --- 1,000-case deterministic SplitMix64 fuzz harness ---
    let mut rng = SplitMix64::new(0x0760_D117_E001_CAFE);
    let seed_sfnt_4 = build_minimal_sfnt(false);
    let seed_sfnt_12 = build_minimal_sfnt(true);
    let mut parsed_ok = 0usize;

    type FnCreateTextFmt = com_fn!(
        *mut c_void, *const u16, *mut c_void, u32, u32, u32, f32, *const u16, *mut *mut c_void => i32
    );
    type FnCreateTextLayout =
        com_fn!(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void => i32);
    let create_text_fmt: FnCreateTextFmt = unsafe { std::mem::transmute(vtbl_slot(factory, 15)) };
    let create_text_layout: FnCreateTextLayout =
        unsafe { std::mem::transmute(vtbl_slot(factory, 18)) };
    let fam_w: Vec<u16> = "AnotherLayer Sans\0".encode_utf16().collect();
    let loc_w: Vec<u16> = "en-us\0".encode_utf16().collect();
    let mut base_fmt: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            create_text_fmt(
                factory,
                fam_w.as_ptr(),
                ptr::null_mut(),
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                5,
                16.0,
                loc_w.as_ptr(),
                &mut base_fmt,
            )
        },
        S_OK
    );

    for case in 0..1_000usize {
        let blob = match case % 5 {
            0 => {
                let mut v = seed_sfnt_4.clone();
                rng.mutate_bytes(&mut v);
                v
            }
            1 => {
                let mut v = seed_sfnt_12.clone();
                rng.mutate_bytes(&mut v);
                v
            }
            2 => {
                // Synthetic TTC header wrapping mutated SFNT
                let mut v = Vec::new();
                v.extend_from_slice(b"ttcf");
                v.extend_from_slice(&1u16.to_be_bytes());
                v.extend_from_slice(&0u16.to_be_bytes());
                let n_faces = (rng.next_u32() % 4).max(1);
                v.extend_from_slice(&n_faces.to_be_bytes());
                let base_off = 12 + n_faces * 4;
                for _ in 0..n_faces {
                    v.extend_from_slice(&base_off.to_be_bytes());
                }
                v.extend_from_slice(&seed_sfnt_4);
                rng.mutate_bytes(&mut v);
                v
            }
            3 => {
                let len = rng.next_usize(512);
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                v
            }
            _ => {
                // Adversarial UTF-16 text layout + extreme float metrics
                let n_units = rng.next_usize(64);
                let mut units = Vec::with_capacity(n_units);
                for _ in 0..n_units {
                    units.push((rng.next_u64() & 0xFFFF) as u16);
                }
                let mw = match case % 7 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => 0.0,
                    _ => (rng.next_u32() % 500) as f32,
                };
                let mh = match (case / 7) % 5 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    _ => (rng.next_u32() % 500) as f32,
                };
                let mut layout: *mut c_void = ptr::null_mut();
                let hr = unsafe {
                    create_text_layout(
                        factory,
                        units.as_ptr(),
                        units.len() as u32,
                        base_fmt,
                        mw,
                        mh,
                        &mut layout,
                    )
                };
                if hr == S_OK && !layout.is_null() {
                    unsafe { com_release(layout) };
                }
                continue;
            }
        };

        let _ = analyze_sfnt_header(&blob);
        let face_idx = rng.next_u32() % 3;
        if let Ok(font) = parse_sfnt_font(Arc::new(blob), face_idx) {
            parsed_ok += 1;
            let cp = rng.next_u32() % 0x11_0000;
            let gid = font.glyph_index(cp);
            let _ = font.h_metric(gid);
            let _ = font.char_for_glyph(gid);
            let _ = font.glyph_outline(gid, None);
            let _ = font.raw_table(b"head");
            let _ = font.raw_table(b"glyf");
        }
    }

    unsafe {
        com_release(base_fmt);
        com_release(face);
        com_release(font_file);
        com_release(loader);
        com_release(factory);
    }
    eprintln!(
        "[entry760] dwrite_com fuzz: 1000 cases passed (0 panics, {} mutated SFNTs parsed)",
        parsed_ok
    );
}

// ============================================================================
// Harness 2: MFPlat COM (`mfplat_com.rs`) — Targeted Regressions + 1,000 Fuzz Cases
// ============================================================================

fn build_pcm_wav(channels: u16, sample_rate: u32, bits_per_sample: u16, frames: usize) -> Vec<u8> {
    let block_align = channels * (bits_per_sample / 8);
    let data_bytes = frames * usize::from(block_align);
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate.saturating_mul(u32::from(block_align))).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    out.resize(out.len() + data_bytes, 0x11);
    out
}

#[test]
fn entry760_mfplat_com_1000_case_attrs_buffers_reader_fuzz_hardening() {
    let platform = MfPlatformState::new();
    let key = Guid::new(0x1122_3344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);

    // --- Targeted regressions ---
    // 1. IMFAttributes canonical slice bounds on SetBlob / GetBlob / GetString / SetItem / SetUnknown.
    let mut attrs: *mut MfComObject = ptr::null_mut();
    assert_eq!(unsafe { platform.create_attributes(&mut attrs, 4) }, S_OK);
    let attrs_raw = attrs.cast::<c_void>();

    type FnSetItem = com_fn!(*mut c_void, *const Guid, *const MfPropVariant => i32);
    type FnSetBlob = com_fn!(*mut c_void, *const Guid, *const u8, u32 => i32);
    type FnGetBlob = com_fn!(*mut c_void, *const Guid, *mut u8, u32, *mut u32 => i32);
    type FnSetStr = com_fn!(*mut c_void, *const Guid, *const u16 => i32);
    type FnGetStr = com_fn!(*mut c_void, *const Guid, *mut u16, u32, *mut u32 => i32);
    type FnSetUnk = com_fn!(*mut c_void, *const Guid, *mut c_void => i32);

    let set_item: FnSetItem = unsafe { std::mem::transmute(vtbl_slot(attrs_raw, 18)) };
    let set_blob: FnSetBlob = unsafe { std::mem::transmute(vtbl_slot(attrs_raw, 26)) };
    let get_blob: FnGetBlob = unsafe { std::mem::transmute(vtbl_slot(attrs_raw, 15)) };
    let set_str: FnSetStr = unsafe { std::mem::transmute(vtbl_slot(attrs_raw, 25)) };
    let get_str: FnGetStr = unsafe { std::mem::transmute(vtbl_slot(attrs_raw, 12)) };
    let set_unk: FnSetUnk = unsafe { std::mem::transmute(vtbl_slot(attrs_raw, 27)) };

    let valid_blob = [1u8, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(
        unsafe {
            set_blob(
                attrs_raw,
                &key,
                valid_blob.as_ptr(),
                valid_blob.len() as u32,
            )
        },
        S_OK
    );

    #[cfg(target_pointer_width = "64")]
    {
        let near_top = 0x0000_7FFF_FFFF_FFFCusize;
        assert_eq!(
            unsafe { set_blob(attrs_raw, &key, near_top as *const u8, 16) },
            E_INVALIDARG
        );
        let mut out_sz = 0u32;
        assert_eq!(
            unsafe { get_blob(attrs_raw, &key, near_top as *mut u8, 16, &mut out_sz) },
            E_POINTER
        );
        // VT_VECTOR_UI1 in MfPropVariant spanning past MAX_VALID_GUEST_PTR
        let mut pv = MfPropVariant::empty();
        pv.vt = VT_VECTOR_UI1;
        pv.payload[0] = 16;
        pv.payload[1] = near_top as u64;
        assert_eq!(unsafe { set_item(attrs_raw, &key, &pv) }, E_INVALIDARG);

        // SetString + GetString near canonical top
        let ok_str: Vec<u16> = "HelloMF\0".encode_utf16().collect();
        let str_key = Guid::new(0x2233_4455, 1, 2, [0; 8]);
        assert_eq!(
            unsafe { set_str(attrs_raw, &str_key, ok_str.as_ptr()) },
            S_OK
        );
        assert_eq!(
            unsafe { get_str(attrs_raw, &str_key, near_top as *mut u16, 16, &mut out_sz) },
            E_POINTER
        );

        // Forged COM object with null vtable slot must be rejected by com_vtable_slot (no jump to 0x0).
        let null_vtbl: [*const c_void; 4] = [ptr::null(); 4];
        let mut fake_com: *const *const c_void = null_vtbl.as_ptr();
        assert_eq!(
            unsafe {
                set_unk(
                    attrs_raw,
                    &key,
                    (&mut fake_com as *mut *const *const c_void).cast(),
                )
            },
            E_INVALIDARG
        );
    }

    // 2. mf_prop_variant_clear ignores non-canonical pointers safely.
    let mut bad_pv = MfPropVariant::empty();
    bad_pv.vt = VT_UNKNOWN;
    bad_pv.payload[0] = u64::MAX;
    assert_eq!(unsafe { mf_prop_variant_clear(&mut bad_pv) }, S_OK);
    assert_eq!(bad_pv.vt, 0);

    // 3. IMFByteStream Read / Write slice-range rejection near canonical top.
    let mut bs: *mut MfComObject = ptr::null_mut();
    assert_eq!(
        unsafe { platform.create_memory_byte_stream(vec![1, 2, 3, 4], &mut bs) },
        S_OK
    );
    let bs_raw = bs.cast::<c_void>();
    #[cfg(target_pointer_width = "64")]
    {
        type FnBsRead = com_fn!(*mut c_void, *mut u8, u32, *mut u32 => i32);
        type FnBsWrite = com_fn!(*mut c_void, *const u8, u32, *mut u32 => i32);
        let bs_read: FnBsRead = unsafe { std::mem::transmute(vtbl_slot(bs_raw, 9)) };
        let bs_write: FnBsWrite = unsafe { std::mem::transmute(vtbl_slot(bs_raw, 12)) };
        let near_top = 0x0000_7FFF_FFFF_FFFEusize;
        let mut n = 0u32;
        assert_eq!(
            unsafe { bs_read(bs_raw, near_top as *mut u8, 8, &mut n) },
            E_POINTER
        );
        assert_eq!(
            unsafe { bs_write(bs_raw, near_top as *const u8, 8, &mut n) },
            E_POINTER
        );
    }
    unsafe { com_release(bs_raw) };

    // 4. IMF2DBuffer ContiguousCopyTo / ContiguousCopyFrom slice-range checks + IMFDXGIBuffer SetUnknown cap.
    type FnCreateDxgiSurfBuf = com_fn!(*const Guid, *mut c_void, u32, i32, *mut *mut c_void => i32);
    let create_dxgi_buf: FnCreateDxgiSurfBuf = unsafe {
        std::mem::transmute(
            lookup_mfplat_export("MFCreateDXGISurfaceBuffer").expect("MFCreateDXGISurfaceBuffer")
                as usize,
        )
    };
    let mut dxgi_media_buf: *mut c_void = ptr::null_mut();
    let iid_any = Guid::new(0x1, 0, 0, [0; 8]);
    if unsafe { create_dxgi_buf(&iid_any, attrs_raw, 0, 0, &mut dxgi_media_buf) } == S_OK
        && !dxgi_media_buf.is_null()
    {
        let mut buf2d: *mut c_void = ptr::null_mut();
        if unsafe { com_qi(dxgi_media_buf, &IID_IMF_2D_BUFFER, &mut buf2d) } == S_OK
            && !buf2d.is_null()
        {
            #[cfg(target_pointer_width = "64")]
            {
                type FnCopyFrom = com_fn!(*mut c_void, *const u8, u32 => i32);
                let copy_from: FnCopyFrom = unsafe { std::mem::transmute(vtbl_slot(buf2d, 9)) };
                let near_top = 0x0000_7FFF_FFFF_FFFEusize;
                assert_eq!(
                    unsafe { copy_from(buf2d, near_top as *const u8, 16) },
                    E_POINTER
                );
            }
            unsafe { com_release(buf2d) };
        }
        let mut dxgibuf: *mut c_void = ptr::null_mut();
        if unsafe { com_qi(dxgi_media_buf, &IID_IMF_DXGI_BUFFER, &mut dxgibuf) } == S_OK
            && !dxgibuf.is_null()
        {
            type FnSetUnknown = com_fn!(*mut c_void, *const Guid, *mut c_void => i32);
            let set_unknown: FnSetUnknown = unsafe { std::mem::transmute(vtbl_slot(dxgibuf, 6)) };
            // Fill to MF_MAX_ATTRIBUTES_PER_STORE and verify the next distinct key returns E_OUTOFMEMORY.
            for i in 0..MF_MAX_ATTRIBUTES_PER_STORE {
                let g = Guid::new(i as u32 + 1, 0xAA, 0xBB, [0; 8]);
                assert_eq!(unsafe { set_unknown(dxgibuf, &g, attrs_raw) }, S_OK);
            }
            let overflow_g = Guid::new(MF_MAX_ATTRIBUTES_PER_STORE as u32 + 99, 0xAA, 0xBB, [0; 8]);
            assert_eq!(
                unsafe { set_unknown(dxgibuf, &overflow_g, attrs_raw) },
                E_OUTOFMEMORY
            );
            unsafe { com_release(dxgibuf) };
        }
        unsafe { com_release(dxgi_media_buf) };
    }

    // 5. WAV seek_to_100ns u128 clamping regression: i64::MAX on high sample_rate must clamp to EOS, not wrap!
    let wav_hi_rate = build_pcm_wav(1, 3_000_000_000, 16, 16);
    let mut sr_wav: *mut MfComObject = ptr::null_mut();
    assert_eq!(
        unsafe { platform.create_source_reader_from_bytes(wav_hi_rate, &mut sr_wav) },
        S_OK
    );
    let sr_raw = sr_wav.cast::<c_void>();
    type FnSetCurPos = com_fn!(*mut c_void, *const Guid, *const MfPropVariant => i32);
    type FnReadSample =
        com_fn!(*mut c_void, u32, u32, *mut u32, *mut u32, *mut i64, *mut *mut MfComObject => i32);
    let set_pos: FnSetCurPos = unsafe { std::mem::transmute(vtbl_slot(sr_raw, 8)) };
    let read_sample: FnReadSample = unsafe { std::mem::transmute(vtbl_slot(sr_raw, 9)) };
    let mut pos_pv = MfPropVariant::empty();
    pos_pv.vt = 20; // VT_I8
    pos_pv.payload[0] = i64::MAX as u64;
    let guid_null = Guid::new(0, 0, 0, [0; 8]);
    assert_eq!(unsafe { set_pos(sr_raw, &guid_null, &pos_pv) }, S_OK);
    let mut actual_idx = 0u32;
    let mut flags = 0u32;
    let mut ts = 0i64;
    let mut sample_out: *mut MfComObject = ptr::null_mut();
    assert_eq!(
        unsafe {
            read_sample(
                sr_raw,
                MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                0,
                &mut actual_idx,
                &mut flags,
                &mut ts,
                &mut sample_out,
            )
        },
        S_OK
    );
    // MF_SOURCE_READERF_ENDOFSTREAM = 0x2 — must be EOS, NOT wrapped back to frame 0!
    assert_ne!(flags & 0x2, 0, "seeking to i64::MAX must clamp to EOF");
    if !sample_out.is_null() {
        unsafe { com_release(sample_out.cast()) };
    }
    unsafe {
        com_release(sr_raw);
        com_release(attrs_raw);
    }

    // --- 1,000-case deterministic SplitMix64 fuzz harness ---
    let mut rng = SplitMix64::new(0x0760_11F9_A702_BEEF);
    let wav_seed = build_pcm_wav(2, 48_000, 16, 32);
    let y4m_seed = b"YUV4MPEG2 W16 H16 F30:1 Ip A1:1 C420jpeg\nFRAME\n".to_vec();
    let mut readers_opened = 0usize;

    for case in 0..1_000usize {
        match case % 5 {
            0..=2 => {
                // Mutated container bytes fed into SourceReader
                let data = match case % 6 {
                    0 => {
                        let mut v = wav_seed.clone();
                        rng.mutate_bytes(&mut v);
                        v
                    }
                    1 => {
                        let mut v = y4m_seed.clone();
                        v.resize(v.len() + 16 * 16 * 3 / 2, 0x80);
                        rng.mutate_bytes(&mut v);
                        v
                    }
                    2 => {
                        let mut v = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomavc1".to_vec();
                        let extra = rng.next_usize(128);
                        let base = v.len();
                        v.resize(base + extra, 0);
                        rng.fill_bytes(&mut v[base..]);
                        rng.mutate_bytes(&mut v);
                        v
                    }
                    3 => {
                        let mut v = b"\x1A\x45\xDF\xA3".to_vec();
                        let extra = rng.next_usize(96);
                        let base = v.len();
                        v.resize(base + extra, 0);
                        rng.fill_bytes(&mut v[base..]);
                        v
                    }
                    4 => {
                        let mut v = b"fLaC\x80\x00\x00\x22".to_vec();
                        let extra = rng.next_usize(96);
                        let base = v.len();
                        v.resize(base + extra, 0);
                        rng.fill_bytes(&mut v[base..]);
                        v
                    }
                    _ => {
                        let len = rng.next_usize(256);
                        let mut v = vec![0u8; len];
                        rng.fill_bytes(&mut v);
                        v
                    }
                };
                let mut sr: *mut MfComObject = ptr::null_mut();
                let hr = unsafe { platform.create_source_reader_from_bytes(data, &mut sr) };
                if hr == S_OK && !sr.is_null() {
                    readers_opened += 1;
                    let raw = sr.cast::<c_void>();
                    let r_sample: FnReadSample = unsafe { std::mem::transmute(vtbl_slot(raw, 9)) };
                    let s_pos: FnSetCurPos = unsafe { std::mem::transmute(vtbl_slot(raw, 8)) };
                    let mut p = MfPropVariant::empty();
                    p.vt = 20;
                    p.payload[0] = rng.next_u64();
                    let _ = unsafe { s_pos(raw, &guid_null, &p) };
                    for stream in [
                        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ] {
                        let mut idx = 0u32;
                        let mut flg = 0u32;
                        let mut t = 0i64;
                        let mut smp: *mut MfComObject = ptr::null_mut();
                        let _ = unsafe {
                            r_sample(raw, stream, 0, &mut idx, &mut flg, &mut t, &mut smp)
                        };
                        if !smp.is_null() {
                            unsafe { com_release(smp.cast()) };
                        }
                    }
                    unsafe { com_release(raw) };
                }
            }
            3 => {
                // MfAttributesStore + MfMediaBufferState + MfSampleState boundary fuzz
                let store = MfAttributesStore::new();
                let k = Guid::new(rng.next_u32(), 0, 0, [0; 8]);
                let _ = store.set_u32(k, rng.next_u32());
                let _ = store.set_u64(k, rng.next_u64());
                let _ = store.set_double(k, f64::from_bits(rng.next_u64()));
                let mut b = vec![0u8; rng.next_usize(64)];
                rng.fill_bytes(&mut b);
                let _ = store.set_blob(k, &b);
                let _ = store.get_blob(k);
                let _ = store.delete_item(k);

                let align = 1usize << (rng.next_usize(14));
                let sz = if case % 20 == 0 {
                    usize::MAX
                } else {
                    rng.next_usize(1024)
                };
                if let Ok(buf) = MfMediaBufferState::new(sz, align) {
                    let _ = buf.write_bytes(&b);
                    let _ = buf.set_current_length(rng.next_usize(2048));
                    let _ = buf.read_bytes();
                }
            }
            _ => {
                let sample = MfSampleState::new();
                sample.set_sample_flags(rng.next_u32());
                sample.set_sample_time(rng.next_u64() as i64);
                sample.set_sample_duration(rng.next_u64() as i64);
                let _ = sample.sample_time();
                let _ = sample.sample_duration();
                let _ = sample.buffer_count();
            }
        }
    }

    platform.reset();
    eprintln!(
        "[entry760] mfplat_com fuzz: 1000 cases passed (0 panics, {} mutated readers opened)",
        readers_opened
    );
}

// ============================================================================
// Harness 3: H.264 Decoder (`mfplat_h264.rs`) — Targeted Regressions + 1,000 Fuzz Cases
// ============================================================================

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | ((b & 1) as u8);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.write_bit((val >> i) & 1);
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code = val + 1;
        let len = 32 - code.leading_zeros();
        for _ in 0..(len - 1) {
            self.write_bit(0);
        }
        self.write_bits(code, len as u8);
    }

    fn write_se(&mut self, val: i32) {
        let code = if val <= 0 {
            ((-val) as u32) * 2
        } else {
            (val as u32) * 2 - 1
        };
        self.write_ue(code);
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.write_bit(1);
        while self.bits != 0 {
            self.write_bit(0);
        }
        self.bytes
    }
}

fn escape_nal(header: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 8);
    out.push(header);
    let mut zeros = 0u32;
    for &b in rbsp {
        if zeros == 2 && b <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn build_sps_nal(sps_id: u32, mb_w: u32, mb_h: u32, profile_idc: u8, poc_type: u32) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bits(u32::from(profile_idc), 8);
    bw.write_bits(0x00, 8); // constraint flags
    bw.write_bits(31, 8); // level 3.1
    bw.write_ue(sps_id);
    if profile_idc == 100 || profile_idc == 110 {
        bw.write_ue(1); // chroma_format_idc = 4:2:0
        bw.write_ue(if profile_idc == 110 { 2 } else { 0 }); // bit_depth_luma_minus8
        bw.write_ue(if profile_idc == 110 { 2 } else { 0 }); // bit_depth_chroma_minus8
        bw.write_bit(0); // qpprime_y_zero_transform_bypass_flag
        bw.write_bit(0); // seq_scaling_matrix_present_flag
    }
    bw.write_ue(0); // log2_max_frame_num_minus4 = 0 (max 16)
    bw.write_ue(poc_type);
    if poc_type == 0 {
        bw.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
    } else if poc_type == 1 {
        bw.write_bit(0); // delta_pic_order_always_zero_flag
        bw.write_se(0); // offset_for_non_ref_pic
        bw.write_se(0); // offset_for_top_to_bottom_field
        bw.write_ue(1); // num_ref_frames_in_pic_order_cnt_cycle
        bw.write_se(2); // offset_for_ref_frame[0]
    }
    bw.write_ue(2); // max_num_ref_frames
    bw.write_bit(0); // gaps_in_frame_num_value_allowed_flag
    bw.write_ue(mb_w.saturating_sub(1));
    bw.write_ue(mb_h.saturating_sub(1));
    bw.write_bit(1); // frame_mbs_only_flag
    bw.write_bit(1); // direct_8x8_inference_flag
    bw.write_bit(0); // frame_cropping_flag
    bw.write_bit(0); // vui_parameters_present_flag
    escape_nal(0x67, &bw.finish_rbsp())
}

fn build_pps_nal(pps_id: u32, sps_id: u32, cabac: bool) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(pps_id);
    bw.write_ue(sps_id);
    bw.write_bit(u32::from(cabac));
    bw.write_bit(0); // bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0); // num_slice_groups_minus1
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_bit(0); // weighted_pred_flag
    bw.write_bits(0, 2); // weighted_bipred_idc
    bw.write_se(0); // pic_init_qp_minus26
    bw.write_se(0); // pic_init_qs_minus26
    bw.write_se(0); // chroma_qp_index_offset
    bw.write_bit(0); // deblocking_filter_control_present_flag
    bw.write_bit(0); // constrained_intra_pred_flag
    bw.write_bit(0); // redundant_pic_cnt_present_flag
    escape_nal(0x68, &bw.finish_rbsp())
}

fn build_i_pcm_slice_nal(
    nal_hdr: u8,
    pps_id: u32,
    first_mb: u32,
    mb_count: usize,
    frame_num: u32,
    is_idr: bool,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(first_mb);
    bw.write_ue(2); // I-slice
    bw.write_ue(pps_id);
    bw.write_bits(frame_num, 4);
    if is_idr {
        bw.write_ue(0); // idr_pic_id
    }
    bw.write_bits(0, 4); // pic_order_cnt_lsb
    if is_idr {
        bw.write_bit(0); // no_output_of_prior_pics_flag
        bw.write_bit(0); // long_term_reference_flag
    } else if (nal_hdr >> 5) & 3 != 0 {
        bw.write_bit(0); // adaptive_ref_pic_marking_mode_flag
    }
    bw.write_se(0); // slice_qp_delta
    for _ in 0..mb_count {
        bw.write_ue(25); // I_PCM
        while bw.bits != 0 {
            bw.write_bit(0);
        }
        for _ in 0..256 {
            bw.write_bits(128, 8);
        }
        for _ in 0..128 {
            bw.write_bits(128, 8);
        }
    }
    escape_nal(nal_hdr, &bw.finish_rbsp())
}

fn build_cabac_b_skip_slice_nal(
    pps_id: u32,
    frame_num: u32,
    poc_lsb: u32,
    direct_spatial: bool,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(0); // first_mb_in_slice
    bw.write_ue(1); // B-slice
    bw.write_ue(pps_id);
    bw.write_bits(frame_num, 4);
    bw.write_bits(poc_lsb, 4);
    bw.write_bit(u32::from(direct_spatial));
    bw.write_bit(0); // num_ref_idx_active_override_flag
    bw.write_bit(0); // ref_pic_list_modification_flag_l0
    bw.write_bit(0); // ref_pic_list_modification_flag_l1
    bw.write_ue(0); // cabac_init_idc
    bw.write_se(0); // slice_qp_delta
                    // Align to byte boundary with 1-bits (cabac_alignment_one_bit)
    while bw.bits != 0 {
        bw.write_bit(1);
    }
    // Emit CABAC payload bytes (all 0xFF tends to decode mb_skip_flag = 1 / end_of_slice)
    for _ in 0..32 {
        bw.write_bits(0xFF, 8);
    }
    escape_nal(0x01, &bw.finish_rbsp())
}

#[test]
fn entry760_mfplat_h264_1000_case_nal_sps_pps_slice_fuzz_hardening() {
    // --- Targeted regressions ---
    // 1. Multi-slice mid-frame SPS resolution change must return Err instead of OOB panicking!
    {
        let mut dec = H264Decoder::new();
        let sps0 = build_sps_nal(0, 2, 2, 66, 0); // 32x32 (4 MBs)
        let pps0 = build_pps_nal(0, 0, false);
        let sps1 = build_sps_nal(1, 4, 4, 66, 0); // 64x64 (16 MBs)
        let pps1 = build_pps_nal(1, 1, false);
        assert!(dec.feed_nal(&sps0).is_ok());
        assert!(dec.feed_nal(&pps0).is_ok());
        assert!(dec.feed_nal(&sps1).is_ok());
        assert!(dec.feed_nal(&pps1).is_ok());

        // Partial slice 1: only 1 of 4 MBs decoded, leaving active_frame (2x2) live.
        let slice1 = build_i_pcm_slice_nal(0x65, 0, 0, 1, 0, true);
        assert!(dec.feed_nal(&slice1).is_ok());

        // Malicious slice 2: first_mb_in_slice = 5 referencing 4x4 SPS1 -> must Err, NOT panic OOB!
        let slice2 = build_i_pcm_slice_nal(0x65, 1, 5, 1, 0, true);
        assert!(
            dec.feed_nal(&slice2).is_err(),
            "mid-frame SPS dimension mismatch must return Err"
        );
    }

    // 2. DPB resolution mismatch on B-slice Spatial & Temporal Direct mode (16x16 ref -> 32x32 B-frame).
    for direct_spatial in [true, false] {
        let mut dec = H264Decoder::new();
        let sps_small = build_sps_nal(0, 1, 1, 77, 0); // 16x16
        let pps_small = build_pps_nal(0, 0, false);
        let sps_big = build_sps_nal(1, 2, 2, 77, 0); // 32x32
        let pps_big_cabac = build_pps_nal(1, 1, true);
        assert!(dec.feed_nal(&sps_small).is_ok());
        assert!(dec.feed_nal(&pps_small).is_ok());
        assert!(dec.feed_nal(&sps_big).is_ok());
        assert!(dec.feed_nal(&pps_big_cabac).is_ok());

        // Decode a complete 16x16 IDR reference frame into the DPB.
        let idr_16x16 = build_i_pcm_slice_nal(0x65, 0, 0, 1, 0, true);
        let frame = dec.feed_nal(&idr_16x16).expect("valid 16x16 IDR");
        assert!(frame.is_some());

        // Now feed a 32x32 CABAC B-slice whose collocated ref_list1[0] is only 16x16!
        // Previously panicked OOB in is_col_zero / derive_temporal_direct_block.
        let b_slice = build_cabac_b_skip_slice_nal(1, 1, 2, direct_spatial);
        let _ = dec.feed_nal(&b_slice);
    }

    // 3. Exp-Golomb bitreader & container box edge cases.
    // Plus targeted regression for Intra_16x16 vertical/horizontal/plane at (0,0) (px==0, py==0).
    {
        let mut dec = H264Decoder::new();
        let sps = build_sps_nal(0, 1, 1, 66, 0);
        let pps = build_pps_nal(0, 0, false);
        assert!(dec.feed_nal(&sps).is_ok());
        assert!(dec.feed_nal(&pps).is_ok());
        // Intra_16x16 modes 0 (Vertical), 1 (Horizontal), 3 (Plane) at mb (0,0) via mb_type = 1, 2, 4.
        for mb_type in [1u32, 2u32, 4u32] {
            let mut bw = BitWriter::new();
            bw.write_ue(0); // first_mb_in_slice
            bw.write_ue(2); // I-slice
            bw.write_ue(0); // pps_id
            bw.write_bits(0, 4); // frame_num
            bw.write_ue(0); // idr_pic_id
            bw.write_bits(0, 4); // pic_order_cnt_lsb
            bw.write_bit(0); // no_output_of_prior_pics
            bw.write_bit(0); // long_term_reference
            bw.write_se(0); // slice_qp_delta
            bw.write_ue(mb_type); // I_16x16 with pred_mode = (mb_type - 1) & 3
            bw.write_ue(1); // intra_chroma_pred_mode = Horizontal (px==0!)
            bw.write_se(0); // mb_qp_delta
                            // DC coeff (zero)
            bw.write_bit(1);
            let nal = escape_nal(0x65, &bw.finish_rbsp());
            let _ = dec.feed_nal(&nal);
        }
    }
    let mut zero_br = H264BitReader::new(&[0u8; 8]);
    assert!(zero_br.read_ue().is_err());
    assert!(zero_br.read_se().is_err());
    assert!(AvccConfig::parse(&[1, 66, 0, 31, 0xFF, 0xE1, 0x00, 0x00]).is_err());
    assert!(split_length_prefixed_nals(&[0, 0, 0, 10, 0x67], 4).is_err());
    assert!(unescape_rbsp(&[0x00, 0x00, 0x03, 0x04]).is_err());

    // --- 1,000-case deterministic SplitMix64 fuzz harness ---
    let mut rng = SplitMix64::new(0x0760_4264_A7C3_D00D);
    let seed_sps = build_sps_nal(0, 1, 1, 66, 0);
    let seed_pps_cavlc = build_pps_nal(0, 0, false);
    let seed_pps_cabac = build_pps_nal(1, 0, true);
    let seed_idr = build_i_pcm_slice_nal(0x65, 0, 0, 1, 0, true);
    let seed_b = build_cabac_b_skip_slice_nal(1, 1, 2, false);

    let mut seed_annex_b = Vec::new();
    for nal in [&seed_sps, &seed_pps_cavlc, &seed_idr] {
        seed_annex_b.extend_from_slice(&[0, 0, 0, 1]);
        seed_annex_b.extend_from_slice(nal);
    }
    let mut frames_decoded = 0usize;

    for case in 0..1_000usize {
        match case % 5 {
            0 => {
                // Mutated Annex-B bitstream -> parse_annex_b_h264 + H264Decoder::decode_annex_b_au
                let mut stream = seed_annex_b.clone();
                if case % 10 == 5 {
                    stream.extend_from_slice(&[0, 0, 0, 1]);
                    stream.extend_from_slice(&seed_pps_cabac);
                    stream.extend_from_slice(&[0, 0, 0, 1]);
                    stream.extend_from_slice(&seed_b);
                }
                rng.mutate_bytes(&mut stream);
                let _ = split_annex_b_nals(&stream);
                let _ = parse_annex_b_h264(&stream);
                let mut dec = H264Decoder::new();
                if let Ok(Some(f)) = dec.decode_annex_b_au(&stream) {
                    frames_decoded += 1;
                    let _ = f.encode_as(H264OutputFormat::Nv12);
                    let _ = f.encode_as(H264OutputFormat::Rgb32);
                }
                let _ = dec.drain_output();
            }
            1 => {
                // Mutated SPS / PPS / RBSP + bitreader fuzz
                let mut nal = if case % 2 == 0 {
                    seed_sps.clone()
                } else {
                    seed_pps_cabac.clone()
                };
                rng.mutate_bytes(&mut nal);
                if let Ok(rbsp) = unescape_rbsp(&nal) {
                    let _ = Sps::parse(&rbsp);
                    let _ = Pps::parse(&rbsp);
                    let mut br = H264BitReader::new(&rbsp);
                    for _ in 0..8 {
                        if br.read_ue().is_err() {
                            break;
                        }
                        if br.read_se().is_err() {
                            break;
                        }
                    }
                }
            }
            2 => {
                // Mutated AVCC config + length-prefixed AU decode
                let mut avcc_bytes = vec![1, 66, 0, 31, 0xFF, 0xE1];
                avcc_bytes.extend_from_slice(&(seed_sps.len() as u16).to_be_bytes());
                avcc_bytes.extend_from_slice(&seed_sps);
                avcc_bytes.push(1);
                avcc_bytes.extend_from_slice(&(seed_pps_cavlc.len() as u16).to_be_bytes());
                avcc_bytes.extend_from_slice(&seed_pps_cavlc);
                rng.mutate_bytes(&mut avcc_bytes);
                if let Ok(cfg) = AvccConfig::parse(&avcc_bytes) {
                    let mut au = Vec::new();
                    let mut slice = seed_idr.clone();
                    rng.mutate_bytes(&mut slice);
                    let len_sz = cfg.nal_length_size;
                    let len_be = (slice.len() as u32).to_be_bytes();
                    au.extend_from_slice(&len_be[4 - len_sz..]);
                    au.extend_from_slice(&slice);
                    if let Ok(mut dec) = H264Decoder::new_from_avcc(&cfg) {
                        if let Ok(Some(_)) = dec.decode_avcc_au(&au, len_sz) {
                            frames_decoded += 1;
                        }
                    }
                }
            }
            3 => {
                // Stateful multi-NAL decode with random valid/mutated slices (tests DPB/POC/CABAC)
                let mut dec = H264Decoder::new();
                let _ = dec.feed_nal(&seed_sps);
                let _ = dec.feed_nal(&seed_pps_cavlc);
                let _ = dec.feed_nal(&seed_pps_cabac);
                let _ = dec.feed_nal(&seed_idr);
                let mut slice = if case % 2 == 0 {
                    seed_b.clone()
                } else {
                    seed_idr.clone()
                };
                rng.mutate_bytes(&mut slice);
                let _ = dec.feed_nal(&slice);
                let _ = dec.drain_output();
            }
            _ => {
                // MP4 avcC / colr / cLLI / mDCv box fuzz
                let len = rng.next_usize(256);
                let mut mp4 = vec![0u8; len];
                rng.fill_bytes(&mut mp4);
                let _ = extract_mp4_avcc_configs(&mp4);
                let _ = extract_mp4_video_colorimetry(&mp4);
                let _ = parse_mp4_colr_box(&mp4);
                let _ = parse_mp4_clli_box(&mp4);
                let _ = parse_mp4_mdcv_box(&mp4);
            }
        }
    }

    eprintln!(
        "[entry760] mfplat_h264 fuzz: 1000 cases passed (0 panics, {} frames decoded)",
        frames_decoded
    );
}
