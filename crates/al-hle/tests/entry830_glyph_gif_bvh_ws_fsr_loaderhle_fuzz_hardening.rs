//! Entry #830: Deep security and stability hardening regression tests plus
//! four deterministic 1,000-case fuzz harnesses (4,000+ adversarial cases, zero panics)
//! covering `dwrite_glyph`, `wic_gif`, `wic_encode`, `bvh_builder`, `websocket`,
//! `fidelityfx`, and `loader_hle`.

#[allow(dead_code)]
#[path = "../src/dwrite_glyph.rs"]
mod dwrite_glyph;

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::bvh_builder::{
    compute_prebuild_sizes, BvhAccelKind, BvhBatchedBuildDesc, BvhBuildFlags, BvhBuilderHandle,
    BvhBuilderRuntime, BvhCopyMode, BvhPrebuildInputs, MAX_BVH_BATCH_SIZE, MAX_BVH_BUILDERS,
};
use al_hle::d3d12_com::Guid;
use al_hle::fidelityfx::{
    FfxCreateContextDesc, FfxDispatchDesc, FfxEffectKind, FfxQueryRequest, FfxQueryResult,
    FfxRuntime, FfxUpscaleQualityMode, MAX_FFX_CONTEXTS, MAX_FFX_DIM, MAX_JITTER_PHASE_COUNT,
};
use al_hle::loader_hle::{
    bcrypt_gen_random, DynamicModuleRegistry, ProcLookup, ERROR_MOD_NOT_FOUND,
    ERROR_PROC_NOT_FOUND, MAX_MODULE_NAME_BYTES, MAX_REGISTERED_MODULES, MAX_SYMBOL_NAME_BYTES,
};
use al_hle::websocket::{
    validate_upgrade, DataKind, Decoder, Encoder, Error as WsError, MAX_HANDSHAKE_HEADERS,
    MAX_HANDSHAKE_HEADER_BYTES,
};
use al_hle::wic_com::{
    DecodedImage, WicPixelFormat, GUID_CONTAINER_FORMAT_BMP, GUID_CONTAINER_FORMAT_PNG,
};
use al_hle::wic_encode::{encode_bmp, encode_image_bytes, encode_png};
use al_hle::wic_gif::decode_gif;
use al_loader::ImportSymbol;

/// Deterministic SplitMix64 PRNG for reproducible fuzz harnesses.
struct Rng(u64);

impl Rng {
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

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u16(&mut self) -> u16 {
        (self.next_u64() >> 48) as u16
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn range_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_f32_adversarial(&mut self) -> f32 {
        match self.next_u8() % 12 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f32::MAX,
            6 => f32::MIN,
            7 => 1e30,
            8 => -1e30,
            9 => 1e-30,
            _ => f32::from_bits(self.next_u32()),
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = self.next_u8();
        }
    }
}

fn test_recorder(name: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        name,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

// ============================================================================
// Targeted Regression Tests
// ============================================================================

#[test]
fn regression_dwrite_glyph_compound_dag_bomb_and_edge_cases() {
    // Build a 7-level DAG compound glyph bomb:
    // glyph i (0..6) has 64 components all referencing glyph i + 1;
    // glyph 6 is an empty glyph (0 bytes).
    // Without MAX_COMPOUND_EXPANSIONS, this would execute 64^6 = 68B recursive calls.
    let mut glyf = Vec::new();
    let mut offsets: Vec<u32> = Vec::new();
    for lvl in 0..6u16 {
        offsets.push(glyf.len() as u32);
        // Header: num_contours = -1 (compound), bbox = 0
        glyf.extend_from_slice(&(-1i16).to_be_bytes());
        glyf.extend_from_slice(&[0u8; 8]);
        let child = lvl + 1;
        for c in 0..64u16 {
            let flags: u16 = if c < 63 { 0x0022 } else { 0x0002 }; // MORE_COMPONENTS | ARGS_ARE_XY_VALUES
            glyf.extend_from_slice(&flags.to_be_bytes());
            glyf.extend_from_slice(&child.to_be_bytes());
            glyf.extend_from_slice(&[0u8, 0u8]); // dx=0, dy=0 (i8)
        }
    }
    // Glyph 6: empty glyph (start == end)
    offsets.push(glyf.len() as u32);
    offsets.push(glyf.len() as u32);

    let mut loca = Vec::new();
    for off in &offsets {
        loca.extend_from_slice(&off.to_be_bytes());
    }
    // Must terminate quickly and return None when MAX_COMPOUND_EXPANSIONS is exceeded.
    assert!(dwrite_glyph::parse_glyf_outline(&glyf, &loca, 1, 7, 0).is_none());

    // Self-cycle glyph 0 -> 0 must return None.
    let mut cyc_glyf = Vec::new();
    cyc_glyf.extend_from_slice(&(-1i16).to_be_bytes());
    cyc_glyf.extend_from_slice(&[0u8; 8]);
    cyc_glyf.extend_from_slice(&0x0002u16.to_be_bytes());
    cyc_glyf.extend_from_slice(&0u16.to_be_bytes());
    cyc_glyf.extend_from_slice(&[0u8, 0u8]);
    let mut cyc_loca = Vec::new();
    cyc_loca.extend_from_slice(&0u32.to_be_bytes());
    cyc_loca.extend_from_slice(&(cyc_glyf.len() as u32).to_be_bytes());
    assert!(dwrite_glyph::parse_glyf_outline(&cyc_glyf, &cyc_loca, 1, 1, 0).is_none());

    // Duplicate endPtsOfContours [0, 0] must be rejected cleanly.
    let mut dup_glyf = Vec::new();
    dup_glyf.extend_from_slice(&2i16.to_be_bytes());
    dup_glyf.extend_from_slice(&[0u8; 8]);
    dup_glyf.extend_from_slice(&0u16.to_be_bytes());
    dup_glyf.extend_from_slice(&0u16.to_be_bytes());
    dup_glyf.extend_from_slice(&0u16.to_be_bytes()); // instr_len
    dup_glyf.push(0x01); // flag
    dup_glyf.extend_from_slice(&[0u8; 4]);
    let mut dup_loca = Vec::new();
    dup_loca.extend_from_slice(&0u32.to_be_bytes());
    dup_loca.extend_from_slice(&(dup_glyf.len() as u32).to_be_bytes());
    assert!(dwrite_glyph::parse_glyf_outline(&dup_glyf, &dup_loca, 1, 1, 0).is_none());

    // Fallback outline with units_per_em = 0 must not divide by zero.
    let fb = dwrite_glyph::fallback_glyph_outline('A', 0);
    assert!(!fb.is_empty());
    let bmp = dwrite_glyph::rasterize_outline_matrix(&fb, dwrite_glyph::GlyphTransform::identity());
    assert!(!bmp.is_empty());

    // Extreme / NaN coordinates in externally constructed outline must not panic.
    let extreme = dwrite_glyph::GlyphOutline {
        contours: vec![dwrite_glyph::GlyphContour {
            start: dwrite_glyph::GlyphPoint::new(-1e30, 1e30),
            segments: vec![
                dwrite_glyph::GlyphSegment::QuadTo {
                    ctrl: dwrite_glyph::GlyphPoint::new(1e38, -1e38),
                    end: dwrite_glyph::GlyphPoint::new(f32::MAX, f32::MIN),
                },
                dwrite_glyph::GlyphSegment::LineTo(dwrite_glyph::GlyphPoint::new(f32::NAN, 0.0)),
            ],
        }],
    };
    let res =
        dwrite_glyph::rasterize_outline_matrix(&extreme, dwrite_glyph::GlyphTransform::identity());
    assert!(res.is_empty());

    // composite_glyph_bitmaps with huge width/offset must not wrap negatively or panic.
    let bad_bmp = dwrite_glyph::GlyphBitmap {
        width: u32::MAX,
        height: 1,
        offset_x: i32::MAX - 1,
        offset_y: i32::MIN,
        alpha: vec![255],
    };
    assert!(dwrite_glyph::composite_glyph_bitmaps(&[bad_bmp]).is_empty());
}

#[test]
fn regression_wic_gif_and_encode_hardening() {
    // Build a 1x1 canvas GIF with multiple 4096x4096 off-canvas image descriptors
    // to verify cumulative_lzw_pixels stops the LZW expansion bomb cleanly.
    let mut bomb = Vec::new();
    bomb.extend_from_slice(b"GIF89a");
    bomb.extend_from_slice(&1u16.to_le_bytes()); // canvas w = 1
    bomb.extend_from_slice(&1u16.to_le_bytes()); // canvas h = 1
    bomb.extend_from_slice(&[0x80, 0, 0]); // GCT 2 entries
    bomb.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
    for _ in 0..8 {
        bomb.push(0x2C);
        bomb.extend_from_slice(&100u16.to_le_bytes()); // left
        bomb.extend_from_slice(&100u16.to_le_bytes()); // top
        bomb.extend_from_slice(&4096u16.to_le_bytes()); // img_w
        bomb.extend_from_slice(&4096u16.to_le_bytes()); // img_h (16M pixels * 4 = 64MiB)
        bomb.push(0x00);
        bomb.push(2); // min code size
        bomb.push(1);
        bomb.push(0x05); // EOI
        bomb.push(0);
    }
    bomb.push(0x3B);
    assert!(decode_gif(&bomb).is_err());

    // Encoder rejects zero dims, oversized dims, truncated pixel buffers, and unknown container.
    let zero_img = DecodedImage {
        width: 0,
        height: 16,
        format: WicPixelFormat::Rgba32,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels: Vec::new(),
    };
    assert!(encode_bmp(&zero_img).is_err());
    assert!(encode_png(&zero_img).is_err());

    let trunc_img = DecodedImage {
        width: 16,
        height: 16,
        format: WicPixelFormat::Rgb24,
        container: GUID_CONTAINER_FORMAT_BMP,
        pixels: vec![0u8; 10],
    };
    assert!(encode_bmp(&trunc_img).is_err());
    assert!(encode_png(&trunc_img).is_err());

    let huge_img = DecodedImage {
        width: u32::MAX,
        height: u32::MAX,
        format: WicPixelFormat::Gray8,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels: vec![0u8; 64],
    };
    assert!(encode_bmp(&huge_img).is_err());
    assert!(encode_png(&huge_img).is_err());

    let ok_img = DecodedImage {
        width: 2,
        height: 2,
        format: WicPixelFormat::Rgba32,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels: vec![0xAA; 16],
    };
    assert!(encode_image_bytes(&Guid::new(0, 0, 0, [0; 8]), &ok_img).is_err());
    assert!(encode_image_bytes(&GUID_CONTAINER_FORMAT_BMP, &ok_img).is_ok());
    assert!(encode_image_bytes(&GUID_CONTAINER_FORMAT_PNG, &ok_img).is_ok());
}

#[test]
fn regression_bvh_builder_overflow_and_bounds_hardening() {
    let rec = test_recorder("bvh-reg");
    let mut rt = BvhBuilderRuntime::default();
    let h = rt.create_builder(None, true, &rec).expect("create builder");
    assert_ne!(h.0, 0, "Default runtime must not issue handle 0");

    // Rehydrate with huge near-u64::MAX aligned size and then Compact:
    // Previously `result_data_max_size_bytes * 3` panicked with u64 overflow in debug builds!
    let huge_aligned = u64::MAX - 255;
    rt.rehydrate_batched_2x(h, &[0x1000], &[huge_aligned], None, &rec)
        .expect("rehydrate huge aligned");
    let compacted = rt
        .copy_acceleration_structure(h, 0x2000, 0x1000, BvhCopyMode::Compact, &rec)
        .expect("compact huge without overflow");
    assert_eq!(compacted % 256, 0);
    assert!(compacted <= huge_aligned);

    // Unalignable near-u64::MAX size (> u64::MAX - 255) must be rejected cleanly.
    assert!(rt
        .rehydrate_batched_2x(h, &[0x3000], &[u64::MAX], None, &rec)
        .is_err());

    // Partial batch error must be atomic (must not increment built_count).
    let before = rt.builder_stats(h).unwrap().0;
    let bad_batches = [
        BvhBatchedBuildDesc {
            dst_gpu_va: 0x4000,
            scratch_gpu_va: 0x5000,
            inputs: BvhPrebuildInputs {
                kind: BvhAccelKind::BottomLevel,
                geometry_count: 1,
                primitive_or_instance_count: 10,
                flags: BvhBuildFlags::default(),
                stream_compressed: false,
            },
        },
        BvhBatchedBuildDesc {
            dst_gpu_va: 0x4001, // misaligned!
            scratch_gpu_va: 0x6000,
            inputs: BvhPrebuildInputs {
                kind: BvhAccelKind::TopLevel,
                geometry_count: 1,
                primitive_or_instance_count: 10,
                flags: BvhBuildFlags::default(),
                stream_compressed: false,
            },
        },
    ];
    assert!(rt.build_batched_2x(h, &bad_batches, None, &rec).is_err());
    assert_eq!(rt.builder_stats(h).unwrap().0, before);

    // Extreme u32::MAX counts in compute_prebuild_sizes must not overflow.
    let max_info = compute_prebuild_sizes(
        BvhPrebuildInputs {
            kind: BvhAccelKind::BottomLevel,
            geometry_count: u32::MAX,
            primitive_or_instance_count: u32::MAX,
            flags: BvhBuildFlags {
                allow_update: true,
                allow_compaction: true,
                prefer_fast_trace: true,
                prefer_fast_build: false,
            },
            stream_compressed: true,
        },
        true,
    );
    assert_eq!(max_info.result_data_max_size_bytes % 256, 0);
    assert_eq!(max_info.scratch_data_size_bytes % 256, 0);

    // Oversized batch slice rejected.
    let too_many = vec![bad_batches[0]; MAX_BVH_BATCH_SIZE + 1];
    assert!(rt.build_batched_2x(h, &too_many, None, &rec).is_err());

    // Active builder cap enforced.
    let mut cap_rt = BvhBuilderRuntime::new();
    for _ in 0..MAX_BVH_BUILDERS {
        assert!(cap_rt.create_builder(None, false, &rec).is_ok());
    }
    assert!(cap_rt.create_builder(None, false, &rec).is_err());
    assert!(cap_rt
        .destroy_builder(BvhBuilderHandle(u64::MAX), &rec)
        .is_err());
}

#[test]
fn regression_websocket_fidelityfx_loader_hle_hardening() {
    let rec = test_recorder("ws-ffx-loader-reg");

    // 1. WebSocket handshake limits and invalid key chars.
    let too_many_headers: Vec<(String, String)> = (0..=MAX_HANDSHAKE_HEADERS)
        .map(|i| (format!("X-H-{i}"), "v".to_owned()))
        .collect();
    assert_eq!(
        validate_upgrade(101, &too_many_headers, "dGhlIHNhbXBsZSBub25jZQ==", &[]),
        Err(WsError::InvalidHandshake)
    );
    let huge_val = vec![(
        "Upgrade".to_owned(),
        "a".repeat(MAX_HANDSHAKE_HEADER_BYTES + 1),
    )];
    assert_eq!(
        validate_upgrade(101, &huge_val, "dGhlIHNhbXBsZSBub25jZQ==", &[]),
        Err(WsError::InvalidHandshake)
    );
    assert_eq!(
        validate_upgrade(101, &[], "bad\r\nkey", &[]),
        Err(WsError::InvalidHandshake)
    );

    // WebSocket oversized 64-bit frame length (MSB=1) and fragmented control frame.
    let mut dec = Decoder::default();
    let mut msb_frame: &[u8] = &[0x82, 127, 0x80, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(dec.consume(&mut msb_frame), Err(WsError::InvalidFrame));
    let mut dec2 = Decoder::default();
    let mut frag_ping: &[u8] = &[0x09, 0x00];
    assert_eq!(dec2.consume(&mut frag_ping), Err(WsError::InvalidFrame));

    // 2. FidelityFX NaN/Inf/extreme dimensions & context cap.
    let mut ffx = FfxRuntime::default();
    let ctx = ffx
        .create_context(
            FfxCreateContextDesc {
                effect: FfxEffectKind::Upscaler,
                max_render_width: 1920,
                max_render_height: 1080,
                max_upscale_width: 3840,
                max_upscale_height: 2160,
                hdr_input: true,
                inverted_depth: false,
            },
            &rec,
        )
        .expect("create ffx ctx");
    assert_ne!(ctx.0, 0);

    // Extreme dimensions rejected.
    assert!(ffx
        .create_context(
            FfxCreateContextDesc {
                effect: FfxEffectKind::Upscaler,
                max_render_width: MAX_FFX_DIM + 1,
                max_render_height: 1080,
                max_upscale_width: 3840,
                max_upscale_height: 2160,
                hdr_input: false,
                inverted_depth: false,
            },
            &rec,
        )
        .is_err());

    // Extreme jitter phase count ratio clamped cleanly.
    let jp = ffx
        .query(
            Some(ctx),
            FfxQueryRequest::GetJitterPhaseCount {
                render_width: 1,
                display_width: MAX_FFX_DIM,
            },
            &rec,
        )
        .expect("clamped jitter phase count");
    assert_eq!(jp, FfxQueryResult::JitterPhaseCount(MAX_JITTER_PHASE_COUNT));

    // Extreme i32::MIN / i32::MAX jitter offsets never panic.
    let jo = ffx
        .query(
            Some(ctx),
            FfxQueryRequest::GetJitterOffset {
                index: i32::MIN,
                phase_count: i32::MAX,
            },
            &rec,
        )
        .expect("extreme jitter offset");
    if let FfxQueryResult::JitterOffset { x, y } = jo {
        assert!(x.is_finite() && y.is_finite());
    } else {
        panic!("expected JitterOffset");
    }

    // NaN/Inf/negative delta/out-of-range sharpness rejected in dispatch.
    for bad in [
        FfxDispatchDesc {
            render_width: 1920,
            render_height: 1080,
            output_width: 3840,
            output_height: 2160,
            jitter_x: f32::NAN,
            jitter_y: 0.0,
            frame_time_delta_ms: 16.6,
            sharpness: 0.5,
            reset: false,
        },
        FfxDispatchDesc {
            render_width: 1920,
            render_height: 1080,
            output_width: 3840,
            output_height: 2160,
            jitter_x: 0.0,
            jitter_y: f32::INFINITY,
            frame_time_delta_ms: 16.6,
            sharpness: 0.5,
            reset: false,
        },
        FfxDispatchDesc {
            render_width: 1920,
            render_height: 1080,
            output_width: 3840,
            output_height: 2160,
            jitter_x: 0.0,
            jitter_y: 0.0,
            frame_time_delta_ms: -1.0,
            sharpness: 0.5,
            reset: false,
        },
        FfxDispatchDesc {
            render_width: 1920,
            render_height: 1080,
            output_width: 3840,
            output_height: 2160,
            jitter_x: 0.0,
            jitter_y: 0.0,
            frame_time_delta_ms: 16.6,
            sharpness: 1.5,
            reset: false,
        },
    ] {
        assert!(ffx.dispatch(ctx, &bad, &rec).is_err());
    }

    // Context cap enforced.
    let mut cap_ffx = FfxRuntime::new();
    let valid_desc = FfxCreateContextDesc {
        effect: FfxEffectKind::Blur,
        max_render_width: 640,
        max_render_height: 360,
        max_upscale_width: 640,
        max_upscale_height: 360,
        hdr_input: false,
        inverted_depth: false,
    };
    for _ in 0..MAX_FFX_CONTEXTS {
        assert!(cap_ffx.create_context(valid_desc, &rec).is_ok());
    }
    assert!(cap_ffx.create_context(valid_desc, &rec).is_err());

    // 3. loader_hle bounds, NUL rejection, and module cap.
    let reg = DynamicModuleRegistry::new();
    let orig_guest = reg.get_module_handle(None, true, &rec).unwrap();
    reg.register_guest_image("bad.exe", 0, "C:\\bad.exe");
    assert_eq!(reg.get_module_handle(None, true, &rec).unwrap(), orig_guest);

    let overlong_mod = "a".repeat(MAX_MODULE_NAME_BYTES + 1);
    assert_eq!(
        reg.load_library(&overlong_mod, false, &rec),
        Err(ERROR_MOD_NOT_FOUND)
    );
    assert_eq!(
        reg.load_library("kernel32\0.dll", false, &rec),
        Err(ERROR_MOD_NOT_FOUND)
    );
    assert_eq!(
        reg.register_custom_module("bad\0.dll", "C:\\x.dll", false),
        0
    );

    let k32 = reg
        .get_module_handle(Some("kernel32.dll"), false, &rec)
        .unwrap();
    let overlong_sym = "S".repeat(MAX_SYMBOL_NAME_BYTES + 1);
    assert_eq!(
        reg.get_proc_address(k32, ProcLookup::Name(&overlong_sym), &rec),
        Err(ERROR_PROC_NOT_FOUND)
    );
    assert_eq!(
        reg.get_proc_address(k32, ProcLookup::Name("Get\0Proc"), &rec),
        Err(ERROR_PROC_NOT_FOUND)
    );

    // Module registration cap enforced.
    let cap_reg = DynamicModuleRegistry::new();
    let mut hit_cap = false;
    for i in 0..(MAX_REGISTERED_MODULES + 16) {
        let h = cap_reg.register_custom_module(
            &format!("mod_{i}.dll"),
            &format!("C:\\mods\\mod_{i}.dll"),
            false,
        );
        if h == 0 {
            hit_cap = true;
            break;
        }
    }
    assert!(hit_cap, "module registry cap must trigger");
}

// ============================================================================
// Fuzz Harness 1: 1,000-case fuzz for dwrite_glyph
// ============================================================================

#[test]
fn fuzz_1000_dwrite_glyph() {
    let mut rng = Rng::new(0x0830_D417_E617_0001);
    let mut parsed_ok = 0usize;
    let mut raster_nonempty = 0usize;

    for case in 0..1000usize {
        // Part A: Corrupted / synthetic TTF loca + glyf tables.
        let num_glyphs = (rng.next_u16() % 16).max(1);
        let format = match case % 4 {
            0 => 0i16,
            1 => 1i16,
            2 => -1i16,
            _ => 2i16,
        };
        let glyf_len = rng.range_usize(512);
        let mut glyf = vec![0u8; glyf_len];
        rng.fill_bytes(&mut glyf);

        let loca_len = if format == 0 {
            (usize::from(num_glyphs) + 1) * 2
        } else {
            (usize::from(num_glyphs) + 1) * 4
        };
        let mut loca = vec![0u8; loca_len];
        if case % 3 == 0 {
            // Structured monotonic offsets with mutated glyf body to penetrate deep into
            // simple & compound glyph parsers.
            let mut off = 0usize;
            for g in 0..=usize::from(num_glyphs) {
                if format == 0 {
                    let v = ((off / 2) as u16).to_be_bytes();
                    loca[g * 2..g * 2 + 2].copy_from_slice(&v);
                } else {
                    let v = (off as u32).to_be_bytes();
                    loca[g * 4..g * 4 + 4].copy_from_slice(&v);
                }
                if off < glyf_len {
                    off = (off + (rng.range_usize(64) & !1)).min(glyf_len);
                }
            }
        } else {
            rng.fill_bytes(&mut loca);
            if case % 5 == 0 && !loca.is_empty() {
                loca.truncate(rng.range_usize(loca.len()));
            }
        }

        let gid = rng.next_u16() % (num_glyphs + 2);
        let _ = dwrite_glyph::parse_loca_range(&loca, format, num_glyphs, gid);
        if let Some(outline) =
            dwrite_glyph::parse_glyf_outline(&glyf, &loca, format, num_glyphs, gid)
        {
            parsed_ok += 1;
            let tf = dwrite_glyph::GlyphTransform {
                m11: rng.next_f32_adversarial(),
                m12: rng.next_f32_adversarial(),
                m21: rng.next_f32_adversarial(),
                m22: rng.next_f32_adversarial(),
                dx: rng.next_f32_adversarial(),
                dy: rng.next_f32_adversarial(),
            };
            let bmp = dwrite_glyph::rasterize_outline_matrix(&outline, tf);
            if !bmp.is_empty() {
                raster_nonempty += 1;
            }
        }

        // Part B: Direct outline + fallback + compositor fuzzing.
        let ch = char::from_u32(rng.next_u32() % 0x120).unwrap_or('?');
        let upm = match case % 5 {
            0 => 0,
            1 => 1,
            2 => u16::MAX,
            _ => rng.next_u16(),
        };
        let fb = dwrite_glyph::fallback_glyph_outline(ch, upm);
        let scale = if case % 4 == 0 {
            rng.next_f32_adversarial()
        } else {
            0.02 + (rng.next_u8() as f32) * 0.001
        };
        let bmp1 = dwrite_glyph::rasterize_outline_matrix(
            &fb,
            dwrite_glyph::GlyphTransform {
                m11: scale,
                m12: 0.0,
                m21: 0.0,
                m22: -scale,
                dx: (rng.next_u8() as f32) * 0.1,
                dy: (rng.next_u8() as f32) * 0.1,
            },
        );
        if !bmp1.is_empty() {
            raster_nonempty += 1;
        }

        // Synthetic adversarial contour with NaN/Inf/extreme QuadTo + LineTo.
        let n_seg = rng.range_usize(12);
        let mut segs = Vec::with_capacity(n_seg);
        for _ in 0..n_seg {
            if rng.next_u8() & 1 == 0 {
                segs.push(dwrite_glyph::GlyphSegment::LineTo(
                    dwrite_glyph::GlyphPoint::new(
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ),
                ));
            } else {
                segs.push(dwrite_glyph::GlyphSegment::QuadTo {
                    ctrl: dwrite_glyph::GlyphPoint::new(
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ),
                    end: dwrite_glyph::GlyphPoint::new(
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ),
                });
            }
        }
        let synth = dwrite_glyph::GlyphOutline {
            contours: vec![dwrite_glyph::GlyphContour {
                start: dwrite_glyph::GlyphPoint::new(
                    rng.next_f32_adversarial(),
                    rng.next_f32_adversarial(),
                ),
                segments: segs,
            }],
        };
        let bmp2 = dwrite_glyph::rasterize_outline_matrix(
            &synth,
            dwrite_glyph::GlyphTransform::identity(),
        );
        let _ = dwrite_glyph::composite_glyph_bitmaps(&[bmp1, bmp2]);
    }

    assert!(parsed_ok > 0 || raster_nonempty > 0);
}

// ============================================================================
// Fuzz Harness 2: 1,000-case fuzz for wic_gif & wic_encode
// ============================================================================

#[test]
fn fuzz_1000_wic_gif_and_encode() {
    let mut rng = Rng::new(0x0830_61F0_E4C0_0002);
    let mut encoded_ok = 0usize;

    let formats = [
        WicPixelFormat::Gray8,
        WicPixelFormat::Rgb24,
        WicPixelFormat::Bgr24,
        WicPixelFormat::Rgba32,
        WicPixelFormat::Bgra32,
        WicPixelFormat::Pbgra32,
    ];

    for case in 0..1000usize {
        // Part A: Malformed & mutated GIF87a / GIF89a streams.
        let mut gif = Vec::new();
        if case % 5 == 0 {
            // Pure random bytes.
            let len = rng.range_usize(512);
            gif.resize(len, 0);
            rng.fill_bytes(&mut gif);
        } else {
            // Structured GIF header + mutated LSD/GCT/GCE/Image Descriptor/LZW sub-blocks.
            gif.extend_from_slice(if case & 1 == 0 { b"GIF89a" } else { b"GIF87a" });
            let cw: u16 = match case % 7 {
                0 => 0,
                1 => u16::MAX,
                _ => (rng.next_u16() % 32).max(1),
            };
            let ch: u16 = match case % 8 {
                0 => 0,
                1 => u16::MAX,
                _ => (rng.next_u16() % 32).max(1),
            };
            gif.extend_from_slice(&cw.to_le_bytes());
            gif.extend_from_slice(&ch.to_le_bytes());
            let lsd_packed = rng.next_u8();
            gif.extend_from_slice(&[lsd_packed, rng.next_u8(), rng.next_u8()]);
            if (lsd_packed & 0x80) != 0 {
                let gct_entries = 1usize << (usize::from(lsd_packed & 0x07) + 1);
                let gct_bytes = gct_entries * 3;
                let mut gct = vec![0u8; gct_bytes];
                rng.fill_bytes(&mut gct);
                gif.extend_from_slice(&gct);
            }
            let frame_count = (rng.next_u8() % 4) + 1;
            for _ in 0..frame_count {
                if rng.next_u8() & 1 == 0 {
                    // GCE extension
                    gif.extend_from_slice(&[
                        0x21,
                        0xF9,
                        4,
                        rng.next_u8(),
                        rng.next_u8(),
                        rng.next_u8(),
                        rng.next_u8(),
                        0,
                    ]);
                }
                gif.push(0x2C);
                let left = rng.next_u16() % 64;
                let top = rng.next_u16() % 64;
                let iw = match rng.next_u8() % 6 {
                    0 => 0,
                    1 => u16::MAX,
                    _ => (rng.next_u16() % 32).max(1),
                };
                let ih = match rng.next_u8() % 6 {
                    0 => 0,
                    1 => u16::MAX,
                    _ => (rng.next_u16() % 32).max(1),
                };
                gif.extend_from_slice(&left.to_le_bytes());
                gif.extend_from_slice(&top.to_le_bytes());
                gif.extend_from_slice(&iw.to_le_bytes());
                gif.extend_from_slice(&ih.to_le_bytes());
                let packed = rng.next_u8();
                gif.push(packed);
                if (packed & 0x80) != 0 {
                    let lct_entries = 1usize << (usize::from(packed & 0x07) + 1);
                    let mut lct = vec![0u8; lct_entries * 3];
                    rng.fill_bytes(&mut lct);
                    gif.extend_from_slice(&lct);
                }
                // LZW min_code_size (including invalid 0, 1, 9..255) + random sub-blocks.
                let min_cs = match rng.next_u8() % 5 {
                    0 => rng.next_u8(),
                    _ => (rng.next_u8() % 7) + 2,
                };
                gif.push(min_cs);
                let sub_blocks = rng.next_u8() % 4;
                for _ in 0..sub_blocks {
                    let blen = rng.next_u8() % 64;
                    gif.push(blen);
                    if blen == 0 {
                        break;
                    }
                    let mut blk = vec![0u8; usize::from(blen)];
                    rng.fill_bytes(&mut blk);
                    gif.extend_from_slice(&blk);
                }
                gif.push(0); // sub-block terminator
            }
            gif.push(0x3B);
            if case % 6 == 0 && !gif.is_empty() {
                gif.truncate(rng.range_usize(gif.len()));
            }
        }
        let _ = decode_gif(&gif);

        // Part B: WIC BMP/PNG encoder fuzzing with valid, truncated, and extreme dims.
        let fmt = formats[rng.range_usize(formats.len())];
        let (w, h, pix_len) = match case % 6 {
            0 => (0u32, rng.next_u32() % 64, 0usize),
            1 => (u32::MAX, u32::MAX, 16usize),
            2 => (20_000u32, 20_000u32, 32usize),
            3 => {
                // Valid dims, truncated pixels
                let w = (rng.next_u32() % 32).max(1);
                let h = (rng.next_u32() % 32).max(1);
                (w, h, rng.range_usize((w * h) as usize))
            }
            _ => {
                // Valid dims & sufficient pixels
                let w = (rng.next_u32() % 24).max(1);
                let h = (rng.next_u32() % 24).max(1);
                (w, h, (w as usize) * (h as usize) * fmt.bytes_per_pixel())
            }
        };
        let mut pixels = vec![0u8; pix_len];
        rng.fill_bytes(&mut pixels);
        let img = DecodedImage {
            width: w,
            height: h,
            format: fmt,
            container: GUID_CONTAINER_FORMAT_PNG,
            pixels,
        };
        if encode_bmp(&img).is_ok() {
            encoded_ok += 1;
        }
        if encode_png(&img).is_ok() {
            encoded_ok += 1;
        }
        let container = match case % 3 {
            0 => GUID_CONTAINER_FORMAT_BMP,
            1 => GUID_CONTAINER_FORMAT_PNG,
            _ => Guid::new(rng.next_u32(), 0, 0, [0; 8]),
        };
        let _ = encode_image_bytes(&container, &img);
    }

    assert!(encoded_ok > 200);
}

// ============================================================================
// Fuzz Harness 3: 1,000-case fuzz for bvh_builder
// ============================================================================

#[test]
fn fuzz_1000_bvh_builder() {
    let mut rng = Rng::new(0x0830_B01D_EA75_0003);
    let rec = test_recorder("fuzz-bvh");
    let mut rt = BvhBuilderRuntime::new();
    let mut handles: Vec<BvhBuilderHandle> = Vec::new();
    let mut successful_ops = 0usize;

    let copy_modes = [
        BvhCopyMode::Clone,
        BvhCopyMode::Compact,
        BvhCopyMode::Serialize,
        BvhCopyMode::Deserialize,
    ];

    for case in 0..1000usize {
        let inputs = BvhPrebuildInputs {
            kind: if rng.next_u8() & 1 == 0 {
                BvhAccelKind::BottomLevel
            } else {
                BvhAccelKind::TopLevel
            },
            geometry_count: match rng.next_u8() % 5 {
                0 => 0,
                1 => u32::MAX,
                _ => rng.next_u32() % 1024,
            },
            primitive_or_instance_count: match rng.next_u8() % 5 {
                0 => 0,
                1 => u32::MAX,
                _ => rng.next_u32() % 100_000,
            },
            flags: BvhBuildFlags {
                allow_update: rng.next_u8() & 1 != 0,
                allow_compaction: rng.next_u8() & 1 != 0,
                prefer_fast_trace: rng.next_u8() & 1 != 0,
                prefer_fast_build: rng.next_u8() & 1 != 0,
            },
            stream_compressed: rng.next_u8() & 1 != 0,
        };
        let info = compute_prebuild_sizes(inputs, rng.next_u8() & 1 != 0);
        assert_eq!(info.result_data_max_size_bytes % 256, 0);
        assert_eq!(info.scratch_data_size_bytes % 256, 0);

        if handles.is_empty() || (case % 25 == 0 && handles.len() < 16) {
            if let Ok(h) = rt.create_builder(None, rng.next_u8() & 1 != 0, &rec) {
                handles.push(h);
                successful_ops += 1;
            }
        }

        let h = if rng.next_u8() % 10 == 0 {
            BvhBuilderHandle(rng.next_u64())
        } else {
            handles[rng.range_usize(handles.len())]
        };

        match case % 6 {
            0 => {
                if rt
                    .set_64bit_morton_codes(h, rng.next_u8() & 1 != 0, &rec)
                    .is_ok()
                {
                    successful_ops += 1;
                }
            }
            1 => {
                if rt.get_prebuild_info(h, inputs, &rec).is_ok() {
                    successful_ops += 1;
                }
            }
            2 => {
                let n = rng.range_usize(6);
                let mut batches = Vec::with_capacity(n);
                for _ in 0..n {
                    let dst_va = match rng.next_u8() % 4 {
                        0 => 0,
                        1 => rng.next_u64(),
                        _ => (rng.next_u64() & 0x0FFF_FFFF_FFFF_FF00).max(0x1000),
                    };
                    let scratch_va = match rng.next_u8() % 4 {
                        0 => 0,
                        1 => rng.next_u64(),
                        _ => (rng.next_u64() & 0x0FFF_FFFF_FFFF_FF00).max(0x2000),
                    };
                    batches.push(BvhBatchedBuildDesc {
                        dst_gpu_va: dst_va,
                        scratch_gpu_va: scratch_va,
                        inputs,
                    });
                }
                if rt.build_batched_2x(h, &batches, None, &rec).is_ok() {
                    successful_ops += 1;
                }
            }
            3 => {
                let n = rng.range_usize(5);
                let mut vas = Vec::with_capacity(n);
                let mut sizes = Vec::with_capacity(n);
                for _ in 0..n {
                    let va = if rng.next_u8() % 3 == 0 {
                        rng.next_u64()
                    } else {
                        ((rng.next_u64() % 64) + 1) * 256
                    };
                    let sz = match rng.next_u8() % 5 {
                        0 => 0,
                        1 => u64::MAX,
                        2 => u64::MAX - 255,
                        _ => (rng.next_u64() % 1_000_000).max(1),
                    };
                    vas.push(va);
                    sizes.push(sz);
                }
                if rng.next_u8() % 8 == 0 && !sizes.is_empty() {
                    sizes.pop();
                }
                if rt.rehydrate_batched_2x(h, &vas, &sizes, None, &rec).is_ok() {
                    successful_ops += 1;
                }
            }
            4 => {
                let src_va = if rng.next_u8() % 3 == 0 {
                    0
                } else {
                    ((rng.next_u64() % 64) + 1) * 256
                };
                let dst_va = if rng.next_u8() % 3 == 0 {
                    0
                } else {
                    ((rng.next_u64() % 64) + 1) * 256
                };
                let mode = copy_modes[rng.range_usize(copy_modes.len())];
                if rt
                    .copy_acceleration_structure(h, dst_va, src_va, mode, &rec)
                    .is_ok()
                {
                    successful_ops += 1;
                }
            }
            _ => {
                let _ = rt.builder_stats(h);
                if handles.len() > 2 && case % 17 == 0 {
                    let removed = handles.pop().unwrap();
                    let _ = rt.destroy_builder(removed, &rec);
                }
            }
        }
    }

    assert!(successful_ops > 100);
}

// ============================================================================
// Fuzz Harness 4: 1,000-case fuzz for websocket, fidelityfx, & loader_hle
// ============================================================================

#[test]
fn fuzz_1000_websocket_fidelityfx_loader_hle() {
    let mut rng = Rng::new(0x0830_F540_10AD_0004);
    let rec = test_recorder("fuzz-ws-ffx-loader");
    let mut ffx = FfxRuntime::new();
    let reg = DynamicModuleRegistry::new();
    let mut ws_encoded = 0usize;
    let mut ffx_ok = 0usize;

    let effects = [
        FfxEffectKind::Upscaler,
        FfxEffectKind::FrameGeneration,
        FfxEffectKind::Denoiser,
        FfxEffectKind::Blur,
    ];
    let qualities = [
        FfxUpscaleQualityMode::NativeAA,
        FfxUpscaleQualityMode::Quality,
        FfxUpscaleQualityMode::Balanced,
        FfxUpscaleQualityMode::Performance,
        FfxUpscaleQualityMode::UltraPerformance,
    ];

    let valid_ctx = ffx
        .create_context(
            FfxCreateContextDesc {
                effect: FfxEffectKind::Upscaler,
                max_render_width: 2560,
                max_render_height: 1440,
                max_upscale_width: 3840,
                max_upscale_height: 2160,
                hdr_input: true,
                inverted_depth: true,
            },
            &rec,
        )
        .expect("seed ffx context");

    for case in 0..1000usize {
        // ---- A. WebSocket framing & upgrade fuzzing ----
        let hdr_count = rng.range_usize(8);
        let mut hdrs = Vec::with_capacity(hdr_count);
        for _ in 0..hdr_count {
            let name = match rng.next_u8() % 6 {
                0 => "Upgrade",
                1 => "Connection",
                2 => "Sec-WebSocket-Accept",
                3 => "Sec-WebSocket-Protocol",
                4 => "Sec-WebSocket-Extensions",
                _ => "X-Fuzz",
            };
            let vlen = rng.range_usize(48);
            let mut vbytes = vec![0u8; vlen];
            rng.fill_bytes(&mut vbytes);
            let val: String = vbytes.into_iter().map(|b| (b % 96 + 32) as char).collect();
            hdrs.push((name.to_owned(), val));
        }
        let status = if case % 3 == 0 {
            101
        } else {
            rng.next_u32() % 600
        };
        let _ = validate_upgrade(status, &hdrs, "dGhlIHNhbXBsZSBub25jZQ==", &["chat", "v1"]);

        // Random/mutated RFC 6455 wire frames fed both whole and chunked.
        let wire_len = rng.range_usize(256);
        let mut wire = vec![0u8; wire_len];
        rng.fill_bytes(&mut wire);
        let mut dec = Decoder::default();
        let mut slice: &[u8] = &wire;
        for _ in 0..8 {
            match dec.consume(&mut slice) {
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            }
        }
        // Chunked 1-byte-at-a-time decode on smaller slice.
        let mut dec_step = Decoder::default();
        for b in wire.iter().take(32) {
            let mut one = std::slice::from_ref(b);
            if dec_step.consume(&mut one).is_err() {
                break;
            }
        }
        // Encoder fuzzing.
        let mut enc = Encoder::default();
        let kind = if case & 1 == 0 {
            DataKind::Text
        } else {
            DataKind::Binary
        };
        let plen = rng.range_usize(140);
        let mut payload = vec![0u8; plen];
        rng.fill_bytes(&mut payload);
        if enc.data(kind, rng.next_u8() & 1 != 0, &payload).is_ok() {
            ws_encoded += 1;
        }
        let _ = enc.pong(&payload);
        let close_code = if rng.next_u8() & 1 == 0 {
            Some(rng.next_u16())
        } else {
            None
        };
        let _ = enc.close(close_code, &payload);

        // ---- B. FidelityFX fuzzing ----
        let req = match case % 5 {
            0 => FfxQueryRequest::GetProviderVersion,
            1 => FfxQueryRequest::GetUpscaleRatioFromQualityMode(
                qualities[rng.range_usize(qualities.len())],
            ),
            2 => FfxQueryRequest::GetRenderResolutionFromQualityMode {
                display_width: match rng.next_u8() % 4 {
                    0 => 0,
                    1 => u32::MAX,
                    _ => (rng.next_u32() % 8192).max(1),
                },
                display_height: match rng.next_u8() % 4 {
                    0 => 0,
                    1 => u32::MAX,
                    _ => (rng.next_u32() % 4320).max(1),
                },
                quality_mode: qualities[rng.range_usize(qualities.len())],
            },
            3 => FfxQueryRequest::GetJitterPhaseCount {
                render_width: match rng.next_u8() % 4 {
                    0 => 0,
                    1 => u32::MAX,
                    _ => (rng.next_u32() % 4096).max(1),
                },
                display_width: match rng.next_u8() % 4 {
                    0 => 0,
                    1 => u32::MAX,
                    _ => (rng.next_u32() % 8192).max(1),
                },
            },
            _ => FfxQueryRequest::GetJitterOffset {
                index: rng.next_u32() as i32,
                phase_count: rng.next_u32() as i32,
            },
        };
        if ffx.query(Some(valid_ctx), req, &rec).is_ok() {
            ffx_ok += 1;
        }
        let dispatch_desc = FfxDispatchDesc {
            render_width: rng.next_u32() % 3000,
            render_height: rng.next_u32() % 2000,
            output_width: rng.next_u32() % 4500,
            output_height: rng.next_u32() % 2500,
            jitter_x: rng.next_f32_adversarial(),
            jitter_y: rng.next_f32_adversarial(),
            frame_time_delta_ms: rng.next_f32_adversarial(),
            sharpness: rng.next_f32_adversarial(),
            reset: rng.next_u8() & 1 != 0,
        };
        let _ = ffx.dispatch(valid_ctx, &dispatch_desc, &rec);
        if case % 50 == 0 {
            let tmp = ffx.create_context(
                FfxCreateContextDesc {
                    effect: effects[rng.range_usize(effects.len())],
                    max_render_width: rng.next_u32() % (MAX_FFX_DIM + 64),
                    max_render_height: rng.next_u32() % (MAX_FFX_DIM + 64),
                    max_upscale_width: rng.next_u32() % (MAX_FFX_DIM + 64),
                    max_upscale_height: rng.next_u32() % (MAX_FFX_DIM + 64),
                    hdr_input: rng.next_u8() & 1 != 0,
                    inverted_depth: rng.next_u8() & 1 != 0,
                },
                &rec,
            );
            if let Ok(h) = tmp {
                let _ = ffx.destroy_context(h, &rec);
            }
        }

        // ---- C. loader_hle fuzzing ----
        let mod_name = match case % 7 {
            0 => "kernel32.dll".to_owned(),
            1 => "api-ms-win-core-processthreads-l1-1-0.dll".to_owned(),
            2 => "bad\0name.dll".to_owned(),
            3 => "x".repeat(MAX_MODULE_NAME_BYTES + 10),
            4 => String::new(),
            _ => format!("fuzz_mod_{}.dll", rng.next_u8() % 16),
        };
        let sym_name = match case % 6 {
            0 => "GetSystemInfo".to_owned(),
            1 => "bad\0sym".to_owned(),
            2 => "y".repeat(MAX_SYMBOL_NAME_BYTES + 10),
            3 => String::new(),
            _ => format!("FuzzSym_{}", rng.next_u8() % 32),
        };
        let wide = rng.next_u8() & 1 != 0;
        let h_opt = reg.load_library(&mod_name, wide, &rec).ok();
        let _ = reg.get_module_handle(
            if case % 5 == 0 {
                None
            } else {
                Some(mod_name.as_str())
            },
            wide,
            &rec,
        );
        if let Some(h) = h_opt {
            let lookup = if rng.next_u8() & 1 == 0 {
                ProcLookup::Name(&sym_name)
            } else {
                ProcLookup::Ordinal(rng.next_u16() % 32)
            };
            let _ = reg.get_proc_address(h, lookup, &rec);
            let _ = reg.get_module_file_name(Some(h), wide, &rec);
            let _ = reg.free_library(h, &rec);
        } else {
            let _ = reg.get_proc_address(rng.next_u64(), ProcLookup::Name(&sym_name), &rec);
        }
        let _ = reg.resolve_export_for_module(
            &mod_name,
            &ImportSymbol::ByName {
                hint: 0,
                name: sym_name.clone(),
            },
        );
        if case % 20 == 0 {
            let mut rnd = [0u8; 16];
            let _ = bcrypt_gen_random(&mut rnd, &rec);
        }
    }

    assert!(ws_encoded > 0);
    assert!(ffx_ok > 200);
}
