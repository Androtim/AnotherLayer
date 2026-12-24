//! Entry #819: M13 deep security/stability regression tests and 4x 1,000-case
//! deterministic fuzz harnesses for `resolver`, `pso_library`, `spatial_audio`,
//! `video_bridge`, `xg_layout`, and `evdev_poll`.

use al_core::{sha256, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audio_wasapi::AudioSink;
use al_hle::evdev::{
    parse_input_events, EvdevGamepadState, EvdevGamepadTracker, LinuxInputEvent, ABS_HAT0X,
    ABS_HAT0Y, ABS_RX, ABS_RY, ABS_RZ, ABS_X, ABS_Y, ABS_Z, BTN_DPAD_DOWN, BTN_DPAD_LEFT,
    BTN_DPAD_RIGHT, BTN_DPAD_UP, BTN_EAST, BTN_SOUTH, EV_ABS, EV_KEY, EV_SYN,
    LINUX_INPUT_EVENT_BYTES, SYN_DROPPED, SYN_REPORT,
};
use al_hle::evdev_map::{evdev_to_xinput, AxisRange, EvdevAxisRanges, EvdevCalibration};
use al_hle::evdev_poll::{EvdevGamepad, EvdevReportAccumulator, MAX_EVDEV_POLL_BATCH_EVENTS};
use al_hle::pso_library::{
    compute_pso_desc_hash, decode_pipeline_blob, decode_pipeline_library, encode_pipeline_blob,
    encode_pipeline_library, CachedPsoPayload, PipelineCacheIdentity, ALPB_MAGIC, ALPL_MAGIC,
    HRESULT_INVALIDARG, MAX_PIPELINE_LIBRARY_ENTRIES, MAX_PSO_BINDINGS, MAX_PSO_INPUT_ELEMENTS,
    MAX_PSO_STRING_BYTES, MAX_PSO_VS_INPUTS, PIPELINE_BLOB_VERSION,
};
use al_hle::resolver::{
    audit_imports, classify_import, resolve_import_symbol_name, resolve_ordinal_symbol,
    ImportAuditReport, ImportResolution,
};
use al_hle::spatial_audio::{
    AudioListener3D, SchroederReverbBus, SpatialAudioEngine, SpatialEmitterDesc,
    SpatialEmitterParams, MAX_EMITTER_PCM_SAMPLES, MAX_SPATIAL_EMITTERS,
    MAX_SPATIAL_MIX_QUANTUM_FRAMES,
};
use al_hle::video_bridge::{
    bt709_studio_yuv_to_rgba8, decode_nv12_bt709_to_rgba8, decode_yuv420p_bt709_to_rgba8,
    encode_rgba8_to_nv12_bt709, BinkOpenOptions, Nv12Frame, VideoBridgeRuntime, Yuv420pFrame,
    MAX_BINK_SESSIONS, MAX_QUEUED_VIDEO_FRAMES, MAX_VIDEO_DIM,
};
use al_hle::xg_layout::{
    compute_texture_layout, tile_linear_to_xg_64kb, untile_xg_64kb_to_linear, XgFormat,
    XgLayoutRuntime, XgMipLevelLayout, XgSwizzleMode, XgTextureDesc, XgTextureDimension,
    XgTextureLayout, MAX_XG_COMPUTERS,
};
use al_loader::{CoffHeader, ImportDescriptorEntry, ImportSymbol, OptionalHeader64, Pe64Image};
use al_rhi::d3d12_vk_exec::{D3d12ExecInputElement, D3d12ExecShaderBindingSpec};
use std::collections::BTreeMap;
use std::path::Path;

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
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

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_f32_adversarial(&mut self) -> f32 {
        match self.next_u64() % 12 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f32::MAX,
            6 => f32::MIN,
            7 => f32::MIN_POSITIVE,
            8 => 1.0e30,
            9 => -1.0e30,
            _ => {
                let raw = (self.next_u32() % 200_000) as f32 - 100_000.0;
                raw * 0.01
            }
        }
    }
}

fn test_recorder(tag: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn test_pso_identity() -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 5_608_100,
        compiler_tag: "al-shader-entry819".to_owned(),
    }
}

fn sample_pso_payload() -> CachedPsoPayload {
    CachedPsoPayload {
        is_compute: false,
        desc_hash: 0x8190_1234_5678_9ABC,
        vs_spirv: Some(vec![0x0723_0203, 0x0001_0500, 0, 1, 0]),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(vec![0x0723_0203, 0x0001_0500, 0, 2, 0]),
        cs_spirv: None,
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 0,
            register: 0,
            space: 0,
            spirv_binding: 0,
        }],
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: 2,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: true,
        depth_write: true,
        depth_func: 4,
        depth_bounds_test_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 40,
    }
}

fn build_signed_envelope(magic: [u8; 4], id: &PipelineCacheIdentity, tail: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + tail.len());
    out.extend_from_slice(&magic);
    out.extend_from_slice(&PIPELINE_BLOB_VERSION.to_le_bytes());
    out.extend_from_slice(&id.vendor_id.to_le_bytes());
    out.extend_from_slice(&id.device_id.to_le_bytes());
    out.extend_from_slice(&id.driver_version.to_le_bytes());
    out.extend_from_slice(&(id.compiler_tag.len() as u32).to_le_bytes());
    out.extend_from_slice(id.compiler_tag.as_bytes());
    out.extend_from_slice(tail);
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    out
}

struct MisbehavingAudioSink {
    return_frames: usize,
}

impl AudioSink for MisbehavingAudioSink {
    fn backend_name(&self) -> &'static str {
        "misbehaving-test-sink"
    }
    fn sample_rate_hz(&self) -> u32 {
        48_000
    }
    fn channels(&self) -> usize {
        2
    }
    fn write_stereo_f32(&mut self, _interleaved_lr: &[f32]) -> Result<usize, String> {
        Ok(self.return_frames)
    }
    fn underrun_count(&self) -> u64 {
        0
    }
    fn frames_written(&self) -> u64 {
        0
    }
}

#[test]
fn entry819_resolver_bounds_ordinal_strictness_and_report_saturation() {
    // Overflow-safe ImportAuditReport::covered_ratio
    let report = ImportAuditReport {
        dll_count: 1,
        total_imports: 10,
        native_forward: u64::MAX,
        hle_implemented: u64::MAX,
        hle_stubbed: u64::MAX,
        unsupported: 0,
        per_dll: Vec::new(),
    };
    let ratio = report.covered_ratio();
    assert!(ratio.is_finite() && (0.0..=1.0).contains(&ratio));

    // Ordinal resolution rejects 0, NUL bytes, and oversized DLL names
    assert_eq!(resolve_ordinal_symbol("WS2_32.dll", 0), None);
    assert_eq!(resolve_ordinal_symbol("WS2_32.dll\0", 1), None);
    let huge_dll = "A".repeat(1024);
    assert_eq!(resolve_ordinal_symbol(&huge_dll, 1), None);

    // Strict ordinal parsing rejects signed "+1" while preserving "#1"
    assert_eq!(resolve_import_symbol_name("WS2_32.dll", "#+1"), "#+1");
    assert_eq!(resolve_import_symbol_name("WS2_32.dll", "#1"), "accept");
    assert_eq!(
        resolve_import_symbol_name("WS2_32.dll", "WS2_32.dll#1"),
        "accept"
    );

    // classify_import rejects NUL-containing and oversized names
    assert_eq!(
        classify_import(
            "kernel32.dll\0",
            &ImportSymbol::ByName {
                hint: 0,
                name: "VirtualAlloc".to_owned(),
            }
        ),
        ImportResolution::Unsupported
    );
    assert_eq!(
        classify_import(
            "kernel32.dll",
            &ImportSymbol::ByName {
                hint: 0,
                name: "X".repeat(5000),
            }
        ),
        ImportResolution::Unsupported
    );

    // audit_imports caps stored unsupported symbols per DLL without panicking
    let mut symbols = Vec::with_capacity(1500);
    for i in 0..1500 {
        symbols.push(ImportSymbol::ByName {
            hint: 0,
            name: format!("UnknownSym_{i}"),
        });
    }
    let pe = Pe64Image {
        e_lfanew: 0x80,
        coff: CoffHeader {
            machine: 0x8664,
            number_of_sections: 0,
            time_date_stamp: 0,
            pointer_to_symbol_table: 0,
            number_of_symbols: 0,
            size_of_optional_header: 0,
            characteristics: 0,
        },
        optional: OptionalHeader64 {
            magic: 0x020B,
            major_linker_version: 0,
            minor_linker_version: 0,
            size_of_code: 0,
            address_of_entry_point: 0x1000,
            image_base: 0x0001_4000_0000,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x10000,
            size_of_headers: 0x200,
            subsystem: 3,
            dll_characteristics: 0,
            number_of_rva_and_sizes: 0,
            data_directories: Vec::new(),
        },
        sections: Vec::new(),
        imports: vec![ImportDescriptorEntry {
            dll_name: "unknown_custom.dll".to_owned(),
            original_first_thunk_rva: 0,
            time_date_stamp: 0,
            forwarder_chain: 0,
            first_thunk_rva: 0,
            symbols,
        }],
        delay_imports: Vec::new(),
    };
    let mut rec = test_recorder("entry819-resolver");
    let audit = audit_imports(&pe, &mut rec);
    assert_eq!(audit.total_imports, 1500);
    assert_eq!(audit.per_dll[0].unsupported, 1500);
    assert_eq!(audit.per_dll[0].unsupported_symbols.len(), 1024);
}

#[test]
fn entry819_pso_library_caps_non_finite_bias_and_oversized_counts() {
    let id = test_pso_identity();

    // Non-finite slope_scaled_depth_bias must be rejected even with a valid SHA-256
    for bad_bias in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut p = sample_pso_payload();
        p.slope_scaled_depth_bias = bad_bias;
        let blob = encode_pipeline_blob(&id, &p);
        assert_eq!(decode_pipeline_blob(&blob, &id), Err(HRESULT_INVALIDARG));
    }

    // Oversized compiler_tag string rejected
    let bad_id = PipelineCacheIdentity {
        compiler_tag: "X".repeat(MAX_PSO_STRING_BYTES + 1),
        ..id.clone()
    };
    let oversized_tag_blob = encode_pipeline_blob(&bad_id, &sample_pso_payload());
    assert_eq!(
        decode_pipeline_blob(&oversized_tag_blob, &bad_id),
        Err(HRESULT_INVALIDARG)
    );

    // Oversized binding_count rejected
    let mut p_bind = sample_pso_payload();
    p_bind.bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 0,
            register: 0,
            space: 0,
            spirv_binding: 0,
        };
        MAX_PSO_BINDINGS + 1
    ];
    let blob_bind = encode_pipeline_blob(&id, &p_bind);
    assert_eq!(
        decode_pipeline_blob(&blob_bind, &id),
        Err(HRESULT_INVALIDARG)
    );

    // Oversized vs_inputs rejected
    let mut p_vs = sample_pso_payload();
    p_vs.vs_inputs = vec![("TEXCOORD".to_owned(), 0, 0); MAX_PSO_VS_INPUTS + 1];
    let blob_vs = encode_pipeline_blob(&id, &p_vs);
    assert_eq!(decode_pipeline_blob(&blob_vs, &id), Err(HRESULT_INVALIDARG));

    // Oversized input_elements rejected
    let mut p_ie = sample_pso_payload();
    p_ie.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: 2,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        };
        MAX_PSO_INPUT_ELEMENTS + 1
    ];
    let blob_ie = encode_pipeline_blob(&id, &p_ie);
    assert_eq!(decode_pipeline_blob(&blob_ie, &id), Err(HRESULT_INVALIDARG));

    // Oversized ALPL entry count rejected even when payload has enough padding bytes
    let count = (MAX_PIPELINE_LIBRARY_ENTRIES + 1) as u32;
    let mut tail = Vec::with_capacity(4 + (count as usize) * 8);
    tail.extend_from_slice(&count.to_le_bytes());
    tail.resize(4 + (count as usize) * 8, 0);
    let oversized_lib = build_signed_envelope(ALPL_MAGIC, &id, &tail);
    assert_eq!(
        decode_pipeline_library(&oversized_lib, &id),
        Err(HRESULT_INVALIDARG)
    );

    // compute_pso_desc_hash handles empty and populated inputs deterministically
    let h1 = compute_pso_desc_hash(&[b"vs", b"ps"], &[1, 2, 3]);
    let h2 = compute_pso_desc_hash(&[b"vs", b"ps"], &[1, 2, 3]);
    assert_eq!(h1, h2);
}

#[test]
fn entry819_spatial_audio_nan_clamp_panic_emitter_caps_and_sink_bounds() {
    let mut engine = SpatialAudioEngine::new(4096);

    // Regression: ref_distance > 100.0 with max_distance = NaN previously panicked in f32::clamp!
    engine
        .submit_emitter(SpatialEmitterDesc {
            pcm_mono: vec![0.5, -0.5, 0.25, -0.25],
            position: [1e30, -1e30, 1e30],
            velocity: [f32::INFINITY, f32::NAN, -1e30],
            gain: f32::MAX,
            ref_distance: 250.0,
            max_distance: f32::NAN,
            rolloff_factor: f32::INFINITY,
            doppler_factor: f32::NAN,
            reverb_send: f32::INFINITY,
            looping: true,
        })
        .expect("submit adversarial emitter");

    // Adversarial listener with NaN/Inf pose and speed of sound
    engine.set_listener(AudioListener3D {
        position: [f32::NAN, f32::INFINITY, -1e30],
        forward: [f32::NAN, 0.0, 0.0],
        up: [0.0, f32::NEG_INFINITY, 0.0],
        velocity: [f32::INFINITY, f32::NAN, f32::NEG_INFINITY],
        speed_of_sound_mps: f32::INFINITY,
    });
    engine.reverb = SchroederReverbBus::new(f32::NAN, f32::INFINITY, f32::NAN);

    let st = engine.mix_frames(256, None);
    assert!(st.peak_abs.is_finite() && st.peak_abs <= 1.0);
    assert!(st.rms_left.is_finite() && st.rms_right.is_finite());
    assert!(st.reverb_rms_left.is_finite() && st.reverb_rms_right.is_finite());

    // Extreme frame_count is clamped cleanly instead of overflowing frame_count * 2
    let st_clamped = engine.mix_frames(usize::MAX, None);
    assert_eq!(st_clamped.frames_requested, MAX_SPATIAL_MIX_QUANTUM_FRAMES);

    // Oversized PCM buffer rejected
    assert!(engine
        .submit_emitter(SpatialEmitterDesc {
            pcm_mono: vec![0.0; MAX_EMITTER_PCM_SAMPLES + 1],
            ..SpatialEmitterDesc::default()
        })
        .is_err());

    // Emitter cap enforced
    let mut cap_engine = SpatialAudioEngine::new(1024);
    for _ in 0..MAX_SPATIAL_EMITTERS {
        cap_engine
            .submit_emitter(SpatialEmitterDesc {
                pcm_mono: vec![0.1; 16],
                looping: true,
                ..SpatialEmitterDesc::default()
            })
            .expect("within emitter cap");
    }
    assert!(cap_engine
        .submit_emitter(SpatialEmitterDesc {
            pcm_mono: vec![0.1; 16],
            looping: true,
            ..SpatialEmitterDesc::default()
        })
        .is_err());

    // Misbehaving AudioSink returning usize::MAX must not panic in VecDeque::drain
    let mut bad_sink = MisbehavingAudioSink {
        return_frames: usize::MAX,
    };
    let pumped = cap_engine
        .pump_to_sink(64, &mut bad_sink, None)
        .expect("clamped sink drain");
    assert_eq!(pumped.frames_written, 64);
}

#[test]
fn entry819_video_bridge_and_xg_layout_overflow_caps_and_swizzle_parity() {
    let rec = test_recorder("entry819-video-xg");

    // VideoBridgeRuntime::default() starts at non-zero handle 1
    let mut vb = VideoBridgeRuntime::default();
    let h1 = vb
        .open_with_options(
            BinkOpenOptions {
                width: 16,
                height: 8,
                total_frames: 10,
                ..BinkOpenOptions::default()
            },
            &rec,
        )
        .expect("open default runtime");
    assert_ne!(h1.0, 0);

    // Reject oversized dimensions and fps_den == 0
    assert!(vb
        .open_with_options(
            BinkOpenOptions {
                width: MAX_VIDEO_DIM + 2,
                height: 8,
                ..BinkOpenOptions::default()
            },
            &rec,
        )
        .is_err());
    assert!(vb
        .open_with_options(
            BinkOpenOptions {
                width: 16,
                height: 8,
                fps_den: 0,
                ..BinkOpenOptions::default()
            },
            &rec,
        )
        .is_err());

    // Reject stride overflow in NV12 and YUV420p decoders
    assert!(decode_nv12_bt709_to_rgba8(&Nv12Frame {
        width: 4,
        height: 4,
        y_stride: usize::MAX,
        uv_stride: 4,
        pts_us: 0,
        y_plane: vec![16; 64],
        uv_plane: vec![128; 32],
    })
    .is_err());
    assert!(decode_yuv420p_bt709_to_rgba8(&Yuv420pFrame {
        width: 4,
        height: 4,
        y_stride: 4,
        u_stride: usize::MAX,
        v_stride: 2,
        pts_us: 0,
        y_plane: vec![16; 16],
        u_plane: vec![128; 4],
        v_plane: vec![128; 4],
    })
    .is_err());
    assert!(encode_rgba8_to_nv12_bt709(&[], MAX_VIDEO_DIM + 2, 2, 0).is_err());

    // Enforce MAX_QUEUED_VIDEO_FRAMES per session
    let valid_nv12 = Nv12Frame {
        width: 16,
        height: 8,
        y_stride: 16,
        uv_stride: 16,
        pts_us: 1000,
        y_plane: vec![128; 16 * 8],
        uv_plane: vec![128; 16 * 4],
    };
    for i in 0..MAX_QUEUED_VIDEO_FRAMES {
        let mut f = valid_nv12.clone();
        f.pts_us = (i as u64) * 1000;
        vb.submit_nv12_frame(h1, &f, &rec).expect("enqueue frame");
    }
    assert!(vb.submit_nv12_frame(h1, &valid_nv12, &rec).is_err());

    // Enforce MAX_BINK_SESSIONS
    for _ in 1..MAX_BINK_SESSIONS {
        vb.open_with_options(
            BinkOpenOptions {
                width: 16,
                height: 8,
                total_frames: 2,
                ..BinkOpenOptions::default()
            },
            &rec,
        )
        .expect("within session cap");
    }
    assert!(vb
        .open_with_options(
            BinkOpenOptions {
                width: 16,
                height: 8,
                total_frames: 2,
                ..BinkOpenOptions::default()
            },
            &rec,
        )
        .is_err());

    // Async thread cap
    let mut started = 0usize;
    for tid in 0..32u32 {
        if vb.start_async_thread(tid, &rec) {
            started += 1;
        }
    }
    assert_eq!(started, 16);

    // XgLayoutRuntime::default() starts at handle 1 and rejects u64 overflow in compute_texture_layout
    let mut xg = XgLayoutRuntime::default();
    let small_desc = XgTextureDesc {
        dimension: XgTextureDimension::Tex2D,
        width: 9,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: XgFormat::R32G32B32A32Float,
        allow_display: false,
        allow_render_target: false,
        allow_unordered_access: false,
    };
    let (xh, layout_9x1) = xg
        .create_texture_computer(&small_desc, &rec)
        .expect("9x1 RGBA32F layout");
    assert_ne!(xh.0, 0);

    // Regression: 9x1 RGBA32F (tiles_x=2, tile_bytes=1024 -> tiled_capacity=2048 > mip.size_bytes=256)
    // must round-trip bit-exact without dropping texel (8, 0)!
    let linear_9x1: Vec<u8> = (0..(9 * 16)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
    let tiled_9x1 = tile_linear_to_xg_64kb(&small_desc, &layout_9x1, 0, &linear_9x1).expect("tile");
    let untiled_9x1 =
        untile_xg_64kb_to_linear(&small_desc, &layout_9x1, 0, &tiled_9x1).expect("untile");
    assert_eq!(untiled_9x1, linear_9x1);

    // Huge 3D texture must return Err on overflow instead of saturating to u64::MAX
    let overflow_desc = XgTextureDesc {
        dimension: XgTextureDimension::Tex3D,
        width: u32::MAX,
        height: u32::MAX,
        depth_or_array_size: u32::MAX,
        mip_levels: 4,
        format: XgFormat::R32G32B32A32Float,
        allow_display: false,
        allow_render_target: false,
        allow_unordered_access: false,
    };
    assert!(compute_texture_layout(&overflow_desc).is_err());

    // Enforce MAX_XG_COMPUTERS
    for _ in 1..MAX_XG_COMPUTERS {
        xg.create_texture_computer(&small_desc, &rec)
            .expect("within xg cap");
    }
    assert!(xg.create_texture_computer(&small_desc, &rec).is_err());
}

#[test]
fn entry819_evdev_poll_batch_cap_dropped_recovery_and_axis_bounds() {
    // Oversized event batch is capped at MAX_EVDEV_POLL_BATCH_EVENTS and marks dropped for resync
    let mut acc =
        EvdevReportAccumulator::new(EvdevGamepadTracker::new(), EvdevCalibration::default());
    let mut huge_batch = Vec::with_capacity(MAX_EVDEV_POLL_BATCH_EVENTS + 10);
    for _ in 0..(MAX_EVDEV_POLL_BATCH_EVENTS + 10) {
        huge_batch.push(LinuxInputEvent {
            time_sec: 0,
            time_usec: 0,
            event_type: EV_KEY,
            code: BTN_SOUTH,
            value: 1,
        });
    }
    let processed = acc
        .consume(&huge_batch, || unreachable!(), |_| {})
        .expect("consume capped batch");
    assert_eq!(processed, MAX_EVDEV_POLL_BATCH_EVENTS);
    assert!(acc.is_dropped());

    // Next SYN_REPORT recovers cleanly via snapshot
    let mut emitted = 0usize;
    acc.consume(
        &[LinuxInputEvent {
            time_sec: 1,
            time_usec: 0,
            event_type: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        }],
        || Ok((EvdevGamepadTracker::new(), EvdevCalibration::default())),
        |_| emitted += 1,
    )
    .expect("snapshot recovery");
    assert!(!acc.is_dropped());
    assert_eq!(emitted, 1);

    // Degenerate axis ranges (min == max, min > max, i32::MIN..=i32::MAX) never divide by zero
    let state = EvdevGamepadState {
        buttons: 0xFFFF,
        left_x: i32::MIN,
        left_y: i32::MAX,
        right_x: 0,
        right_y: i32::MIN,
        left_trigger: i32::MAX,
        right_trigger: i32::MIN,
        hat_x: i32::MIN,
        hat_y: i32::MAX,
    };
    for ranges in [
        EvdevAxisRanges {
            stick: AxisRange { min: 0, max: 0 },
            trigger: AxisRange { min: 42, max: 42 },
        },
        EvdevAxisRanges {
            stick: AxisRange {
                min: 100,
                max: -100,
            },
            trigger: AxisRange { min: 255, max: 0 },
        },
        EvdevAxisRanges {
            stick: AxisRange {
                min: i32::MIN,
                max: i32::MAX,
            },
            trigger: AxisRange {
                min: i32::MIN,
                max: i32::MAX,
            },
        },
    ] {
        let _ = evdev_to_xinput(&state, &ranges);
    }

    // Non-discovered path rejected cleanly
    assert!(EvdevGamepad::open(Path::new("/nonexistent/anotherlayer/event999")).is_err());
}

#[test]
fn entry819_fuzz_1000_resolver_and_pso_library() {
    let mut rng = Rng::new(0x8190_0001_CAFE_BABE);
    let id = test_pso_identity();
    let seed_payload = sample_pso_payload();
    let seed_alpb = encode_pipeline_blob(&id, &seed_payload);
    let mut seed_map = BTreeMap::new();
    seed_map.insert("MainPass".to_owned(), seed_payload.clone());
    let seed_alpl = encode_pipeline_library(&id, &seed_map);

    let dll_pool = [
        "kernel32.dll",
        "WS2_32.dll",
        "GameInput.dll",
        "d3d12.dll",
        "xg_xs.dll",
        "Bink2Scarlett.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "pixman-1-0.dll",
        "WinPixEventRuntime.dll",
        "",
        "bad\0name.dll",
    ];
    let sym_pool = [
        "VirtualAlloc",
        "#1",
        "#+1",
        "#0",
        "WS2_32.dll#115",
        "a#b#1",
        "D3D12CreateDevice",
        "BinkOpen",
        "bad\0sym",
        "",
    ];

    for i in 0..1000usize {
        // 1. Resolver fuzzing
        let dll = if i % 17 == 0 {
            "Z".repeat(rng.next_usize(1024))
        } else {
            dll_pool[rng.next_usize(dll_pool.len())].to_owned()
        };
        let sym = if i % 19 == 0 {
            format!("#{}", rng.next_u32())
        } else {
            sym_pool[rng.next_usize(sym_pool.len())].to_owned()
        };
        let _ = resolve_ordinal_symbol(&dll, rng.next_u16());
        let _ = resolve_import_symbol_name(&dll, &sym);
        let imp = if i % 2 == 0 {
            ImportSymbol::ByName {
                hint: rng.next_u16(),
                name: sym,
            }
        } else {
            ImportSymbol::ByOrdinal(rng.next_u16())
        };
        let _ = classify_import(&dll, &imp);

        // 2. PSO library fuzzing (signed malformed envelopes, bitflips, truncations, random bytes)
        let candidate = match i % 5 {
            0 => {
                let mut tail = vec![0u8; rng.next_usize(96)];
                for b in &mut tail {
                    *b = rng.next_u64() as u8;
                }
                let magic = if (i & 1) == 0 { ALPB_MAGIC } else { ALPL_MAGIC };
                build_signed_envelope(magic, &id, &tail)
            }
            1 => {
                let mut m = seed_alpb.clone();
                let flips = 1 + rng.next_usize(8);
                for _ in 0..flips {
                    let pos = rng.next_usize(m.len());
                    m[pos] ^= (rng.next_u64() & 0xFF) as u8;
                }
                m
            }
            2 => {
                let mut m = seed_alpl.clone();
                let flips = 1 + rng.next_usize(8);
                for _ in 0..flips {
                    let pos = rng.next_usize(m.len());
                    m[pos] ^= (rng.next_u64() & 0xFF) as u8;
                }
                m
            }
            3 => {
                let src = if (i & 1) == 0 { &seed_alpb } else { &seed_alpl };
                src[..rng.next_usize(src.len())].to_vec()
            }
            _ => {
                let len = rng.next_usize(160);
                (0..len).map(|_| rng.next_u64() as u8).collect()
            }
        };
        let _ = decode_pipeline_blob(&candidate, &id);
        let _ = decode_pipeline_library(&candidate, &id);
        let _ = compute_pso_desc_hash(&[&candidate[..candidate.len().min(32)]], &[rng.next_u32()]);
    }
}

#[test]
fn entry819_fuzz_1000_spatial_audio() {
    let mut rng = Rng::new(0x8190_0002_DEAD_BEEF);
    let mut engine = SpatialAudioEngine::new(2048);
    let mut handles = Vec::new();
    let mut out_buf = vec![0.0f32; 256];

    for i in 0..1000usize {
        match i % 6 {
            0 => {
                let pcm_len = rng.next_usize(64);
                let pcm: Vec<f32> = (0..pcm_len).map(|_| rng.next_f32_adversarial()).collect();
                if let Ok(h) = engine.submit_emitter(SpatialEmitterDesc {
                    pcm_mono: pcm,
                    position: [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ],
                    velocity: [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ],
                    gain: rng.next_f32_adversarial(),
                    ref_distance: rng.next_f32_adversarial(),
                    max_distance: rng.next_f32_adversarial(),
                    rolloff_factor: rng.next_f32_adversarial(),
                    doppler_factor: rng.next_f32_adversarial(),
                    reverb_send: rng.next_f32_adversarial(),
                    looping: (rng.next_u64() & 1) != 0,
                }) {
                    handles.push(h);
                }
            }
            1 => {
                engine.set_listener(AudioListener3D {
                    position: [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ],
                    forward: [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ],
                    up: [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ],
                    velocity: [
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                    ],
                    speed_of_sound_mps: rng.next_f32_adversarial(),
                });
            }
            2 => {
                if !handles.is_empty() {
                    let h = handles[rng.next_usize(handles.len())];
                    let _ = engine.update_emitter(
                        h,
                        SpatialEmitterParams {
                            position: [
                                rng.next_f32_adversarial(),
                                rng.next_f32_adversarial(),
                                rng.next_f32_adversarial(),
                            ],
                            velocity: [
                                rng.next_f32_adversarial(),
                                rng.next_f32_adversarial(),
                                rng.next_f32_adversarial(),
                            ],
                            gain: rng.next_f32_adversarial(),
                            reverb_send: rng.next_f32_adversarial(),
                        },
                    );
                }
            }
            3 => {
                if !handles.is_empty() {
                    let idx = rng.next_usize(handles.len());
                    let h = handles.swap_remove(idx);
                    let _ = engine.remove_emitter(h);
                }
            }
            4 => {
                engine.reverb = SchroederReverbBus::new(
                    rng.next_f32_adversarial(),
                    rng.next_f32_adversarial(),
                    rng.next_f32_adversarial(),
                );
            }
            _ => {
                let frames = if i % 47 == 0 {
                    usize::MAX
                } else {
                    rng.next_usize(128)
                };
                let frames = if frames == usize::MAX { 64 } else { frames };
                let st = engine.mix_frames(frames, None);
                assert!(st.peak_abs.is_finite() && st.peak_abs <= 1.0);
                assert!(st.rms_left.is_finite() && st.rms_right.is_finite());
                assert!(st.reverb_rms_left.is_finite() && st.reverb_rms_right.is_finite());
                let _ = engine.read_output_frames(&mut out_buf);
                for &s in &out_buf {
                    assert!(s.is_finite());
                }
            }
        }
    }
}

#[test]
fn entry819_fuzz_1000_video_bridge_and_xg_layout() {
    let mut rng = Rng::new(0x8190_0003_1337_F00D);
    let rec = test_recorder("entry819-fuzz-video-xg");
    let mut vb = VideoBridgeRuntime::new();
    let mut xg = XgLayoutRuntime::new();
    let mut bink_handles = Vec::new();

    let formats = [
        XgFormat::R8Unorm,
        XgFormat::R8G8B8A8Unorm,
        XgFormat::B8G8R8A8Unorm,
        XgFormat::R16G16B16A16Float,
        XgFormat::R32G32B32A32Float,
        XgFormat::D32Float,
        XgFormat::Bc1Unorm,
        XgFormat::Bc3Unorm,
        XgFormat::Bc5Unorm,
        XgFormat::Bc7Unorm,
    ];

    for i in 0..1000usize {
        // 1. Video bridge fuzzing
        let _ = bt709_studio_yuv_to_rgba8(
            rng.next_u64() as u8,
            rng.next_u64() as u8,
            rng.next_u64() as u8,
        );
        match i % 5 {
            0 => {
                let w = match i % 7 {
                    0 => 0,
                    1 => u32::MAX,
                    2 => MAX_VIDEO_DIM + 4,
                    _ => ((rng.next_u32() % 16) + 1) * 2,
                };
                let h = match i % 5 {
                    0 => 0,
                    1 => u32::MAX,
                    _ => ((rng.next_u32() % 16) + 1) * 2,
                };
                if let Ok(bh) = vb.open_with_options(
                    BinkOpenOptions {
                        label: format!("vid_{i}"),
                        width: w,
                        height: h,
                        total_frames: rng.next_u32() % 64,
                        fps_num: rng.next_u32(),
                        fps_den: rng.next_u32() % 4,
                        has_alpha: (rng.next_u64() & 1) != 0,
                        flags: rng.next_u64(),
                    },
                    &rec,
                ) {
                    bink_handles.push(bh);
                }
            }
            1 => {
                let w = ((rng.next_u32() % 8) + 1) * 2;
                let h = ((rng.next_u32() % 8) + 1) * 2;
                let y_stride = if i % 11 == 0 {
                    usize::MAX
                } else {
                    rng.next_usize(32)
                };
                let uv_stride = if i % 13 == 0 {
                    usize::MAX
                } else {
                    rng.next_usize(32)
                };
                let frame = Nv12Frame {
                    width: w,
                    height: h,
                    y_stride,
                    uv_stride,
                    pts_us: rng.next_u64(),
                    y_plane: vec![rng.next_u64() as u8; rng.next_usize(512)],
                    uv_plane: vec![rng.next_u64() as u8; rng.next_usize(256)],
                };
                let _ = decode_nv12_bt709_to_rgba8(&frame);
                if let Some(&bh) = bink_handles.first() {
                    let _ = vb.submit_nv12_frame(bh, &frame, &rec);
                }
            }
            2 => {
                let w = ((rng.next_u32() % 8) + 1) * 2;
                let h = ((rng.next_u32() % 8) + 1) * 2;
                let frame = Yuv420pFrame {
                    width: w,
                    height: h,
                    y_stride: rng.next_usize(32),
                    u_stride: rng.next_usize(16),
                    v_stride: rng.next_usize(16),
                    pts_us: rng.next_u64(),
                    y_plane: vec![rng.next_u64() as u8; rng.next_usize(512)],
                    u_plane: vec![rng.next_u64() as u8; rng.next_usize(128)],
                    v_plane: vec![rng.next_u64() as u8; rng.next_usize(128)],
                };
                let _ = decode_yuv420p_bt709_to_rgba8(&frame);
            }
            3 => {
                if let Some(&bh) = bink_handles.get(rng.next_usize(bink_handles.len().max(1))) {
                    let _ = vb.get_frame_buffers_info(bh, &rec);
                    let _ = vb.next_frame(bh, &rec);
                    let _ = vb.goto_frame(bh, rng.next_u32(), &rec);
                    let _ = vb.get_key_frame(bh, rng.next_u32(), &rec);
                    let _ = vb.pop_ready_frame(bh, rng.next_u64(), &rec);
                }
            }
            _ => {
                if bink_handles.len() > 8 {
                    let bh = bink_handles.swap_remove(rng.next_usize(bink_handles.len()));
                    let _ = vb.close(bh, &rec);
                }
            }
        }

        // 2. XG layout fuzzing
        let dim = if (rng.next_u64() & 1) == 0 {
            XgTextureDimension::Tex2D
        } else {
            XgTextureDimension::Tex3D
        };
        let w = match i % 9 {
            0 => 0,
            1 => u32::MAX,
            2 => 65_536,
            _ => (rng.next_u32() % 64) + 1,
        };
        let h = match i % 11 {
            0 => 0,
            1 => u32::MAX,
            _ => (rng.next_u32() % 64) + 1,
        };
        let d = match i % 13 {
            0 => 0,
            1 => u32::MAX,
            _ => (rng.next_u32() % 8) + 1,
        };
        let mips = match i % 15 {
            0 => 0,
            1 => 64,
            _ => (rng.next_u32() % 6) + 1,
        };
        let desc = XgTextureDesc {
            dimension: dim,
            width: w,
            height: h,
            depth_or_array_size: d,
            mip_levels: mips,
            format: formats[rng.next_usize(formats.len())],
            allow_display: (rng.next_u64() & 1) != 0,
            allow_render_target: (rng.next_u64() & 2) != 0,
            allow_unordered_access: (rng.next_u64() & 4) != 0,
        };
        let _ = XgFormat::from_dxgi_format(rng.next_u32() % 128);
        if let Ok(layout) = compute_texture_layout(&desc) {
            if w <= 32 && h <= 32 && d <= 4 {
                let src = vec![0xA5u8; rng.next_usize(512)];
                let mip_idx = rng.next_u32() % (layout.mips.len() as u32 + 2);
                let _ = tile_linear_to_xg_64kb(&desc, &layout, mip_idx, &src);
                let _ = untile_xg_64kb_to_linear(&desc, &layout, mip_idx, &src);
            }
            if i < 64 {
                let _ = xg.create_texture_computer(&desc, &rec);
            }
        }
        if i % 37 == 0 {
            // Crafted malformed XgTextureLayout with extreme mip fields
            let fake = XgTextureLayout {
                swizzle_mode: XgSwizzleMode::Standard64KB,
                base_alignment_bytes: 65536,
                total_size_bytes: u64::MAX,
                eligible_for_4kib_pool: false,
                saved_vs_64kib_bytes: 0,
                mips: vec![XgMipLevelLayout {
                    mip_level: 0,
                    width: u32::MAX,
                    height: u32::MAX,
                    depth: 1,
                    offset_bytes: 0,
                    row_pitch_bytes: u64::MAX,
                    slice_pitch_bytes: u64::MAX,
                    size_bytes: u64::MAX,
                }],
            };
            let _ = tile_linear_to_xg_64kb(&desc, &fake, 0, &[1, 2, 3, 4]);
            let _ = untile_xg_64kb_to_linear(&desc, &fake, 0, &[1, 2, 3, 4]);
        }
    }
}

#[test]
fn entry819_fuzz_1000_evdev_poll() {
    let mut rng = Rng::new(0x8190_0004_0BAD_C0DE);
    let mut acc =
        EvdevReportAccumulator::new(EvdevGamepadTracker::new(), EvdevCalibration::default());

    let known_codes = [
        SYN_REPORT,
        SYN_DROPPED,
        BTN_SOUTH,
        BTN_EAST,
        BTN_DPAD_UP,
        BTN_DPAD_DOWN,
        BTN_DPAD_LEFT,
        BTN_DPAD_RIGHT,
        ABS_X,
        ABS_Y,
        ABS_Z,
        ABS_RX,
        ABS_RY,
        ABS_RZ,
        ABS_HAT0X,
        ABS_HAT0Y,
    ];

    for i in 0..1000usize {
        // 1. Raw byte parsing fuzz (valid multiples and partial/misaligned lengths)
        let raw_len = if i % 3 == 0 {
            rng.next_usize(8) * LINUX_INPUT_EVENT_BYTES
        } else {
            rng.next_usize(LINUX_INPUT_EVENT_BYTES * 4 + 7)
        };
        let raw: Vec<u8> = (0..raw_len).map(|_| rng.next_u64() as u8).collect();
        let parsed = parse_input_events(&raw);

        // 2. Build adversarial event batch with random types, codes, extreme i32 values, SYN_DROPPED
        let mut batch = parsed.unwrap_or_default();
        let extra = rng.next_usize(12);
        for _ in 0..extra {
            let event_type = match rng.next_u64() % 5 {
                0 => EV_SYN,
                1 => EV_KEY,
                2 => EV_ABS,
                3 => 0x17, // EV_FF_STATUS
                _ => rng.next_u16(),
            };
            let code = if (rng.next_u64() & 1) == 0 {
                known_codes[rng.next_usize(known_codes.len())]
            } else {
                rng.next_u16()
            };
            let value = match rng.next_u64() % 6 {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => 0,
                3 => 1,
                4 => -1,
                _ => rng.next_i32(),
            };
            batch.push(LinuxInputEvent {
                time_sec: rng.next_u64() as i64,
                time_usec: rng.next_u64() as i64,
                event_type,
                code,
                value,
            });
        }

        let fail_snapshot = i % 13 == 0;
        let _ = acc.consume(
            &batch,
            || {
                if fail_snapshot {
                    Err(al_core::AlError::invalid_input("fuzz", "snapshot err"))
                } else {
                    Ok((EvdevGamepadTracker::new(), EvdevCalibration::default()))
                }
            },
            |_pad| {},
        );
        let _ = acc.state();

        // 3. Adversarial axis calibration mapping (including min == max, min > max, i32 extremes)
        let ranges = EvdevAxisRanges {
            stick: AxisRange {
                min: rng.next_i32(),
                max: rng.next_i32(),
            },
            trigger: AxisRange {
                min: rng.next_i32(),
                max: rng.next_i32(),
            },
        };
        let state = EvdevGamepadState {
            buttons: rng.next_u16(),
            left_x: rng.next_i32(),
            left_y: rng.next_i32(),
            right_x: rng.next_i32(),
            right_y: rng.next_i32(),
            left_trigger: rng.next_i32(),
            right_trigger: rng.next_i32(),
            hat_x: rng.next_i32(),
            hat_y: rng.next_i32(),
        };
        let _ = evdev_to_xinput(&state, &ranges);
    }
}
