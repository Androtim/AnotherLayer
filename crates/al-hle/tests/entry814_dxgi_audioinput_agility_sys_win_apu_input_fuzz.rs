//! Entry #814: M13 hardening regression tests and 4x 1,000-case deterministic fuzz harnesses
//! for `d3d12_com_dxgi`, `audio_input_com`, `d3d12_agility`, `sys_services`, `window`,
//! `audio_apu`, and `input`.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audio_apu::{
    AcpHalHandle, AudioApuRuntime, AudioMixerEngine, MixerVoiceDesc, MixerVoicePcm,
    StereoPcmRingBuffer, XApuCommand, MAX_APU_ALIGNMENT, MAX_MIXER_RING_FRAMES, MAX_MIXER_VOICES,
    MAX_MIX_QUANTUM_FRAMES, MAX_XAPU_PENDING_RESULTS, MAX_XDSP_STREAMS,
};
use al_hle::audio_input_com::{
    AudioInputComBridge, AudioInputComKind, GameInputGamepadState, WaveFormatEx,
    GAMEINPUT_KIND_GAMEPAD,
};
use al_hle::audio_wasapi::AudioSink;
use al_hle::d3d12_agility::{
    hle_d3d12_create_root_signature_deserializer,
    hle_d3d12_create_versioned_root_signature_deserializer, hle_d3d12_enable_experimental_features,
    hle_d3d12_get_debug_interface, hle_d3d12_get_interface, CLSID_D3D12_SDK_CONFIGURATION,
    IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER, IID_ID3D12_SDK_CONFIGURATION,
    IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, DxgiSampleDesc, DxgiSwapChainDesc1, GuestComObject, Guid,
    DXGI_FORMAT_R8G8B8A8_UNORM, E_INVALIDARG, E_POINTER, IID_IUNKNOWN, S_OK,
};
use al_hle::d3dcompiler::E_OUTOFMEMORY;
use al_hle::input::{
    normalize_thumbstick_circular, normalize_trigger, InputRuntime, XInputGamepad, XInputVibration,
    ERROR_DEVICE_NOT_CONNECTED,
};
use al_hle::sys_services::{LogicalProcessorRelation, SysServicesRuntime};
use al_hle::threading::ThreadingRuntime;
use al_hle::window::{
    CreateWindowDesc, WindowRuntime, PM_REMOVE, SW_HIDE, SW_MINIMIZE, SW_RESTORE, SW_SHOW,
};
use al_hle::SimulatedRhiDevice;
use al_loader::RuntimeFunction;
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

const FUZZ_CASES: usize = 1_000;
const WM_APP_TEST: u32 = 0x8001;

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
    (fn($($arg:ty),* $(,)?)) => { unsafe extern "win64" fn($($arg),*) };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
    (fn($($arg:ty),* $(,)?)) => { unsafe extern "system" fn($($arg),*) };
}

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_u64() as u8);
        }
        out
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

fn new_cpu_bridge(tag: &str) -> Arc<D3D12ComBridge> {
    let sim =
        SimulatedRhiDevice::vulkan_baseline("AnotherLayer Entry814 Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    D3D12ComBridge::new(caps, budget, None, None, test_recorder(tag))
        .expect("synthetic D3D12ComBridge")
}

struct MaliciousAudioSink {
    report_frames: usize,
}

impl AudioSink for MaliciousAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        48_000
    }

    fn channels(&self) -> usize {
        2
    }

    fn write_stereo_f32(&mut self, _interleaved_lr: &[f32]) -> Result<usize, String> {
        Ok(self.report_frames)
    }

    fn underrun_count(&self) -> u64 {
        0
    }

    fn frames_written(&self) -> u64 {
        0
    }
}

#[test]
fn entry814_dxgi_swapchain_caps_pointer_guards_and_finite_checks() {
    let bridge = new_cpu_bridge("entry814-dxgi");
    let factory = bridge.create_dxgi_factory4();
    assert!(!factory.is_null());

    unsafe {
        let f_vtbl = (*factory).lp_vtbl;
        let f_release: abi_fn!(fn(*mut GuestComObject) -> u32) =
            std::mem::transmute(*f_vtbl.add(2));
        let f_get_parent: abi_fn!(
            fn(*mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32
        ) = std::mem::transmute(*f_vtbl.add(6));
        let f_make_assoc: abi_fn!(fn(*mut GuestComObject, u64, u32) -> i32) =
            std::mem::transmute(*f_vtbl.add(8));
        let f_create_sc_hwnd: abi_fn!(
            fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32
        ) = std::mem::transmute(*f_vtbl.add(15));

        // Low/non-canonical pointer must return E_INVALIDARG instead of crashing.
        let bad_ptr = 0x1234usize as *mut *mut GuestComObject;
        let non_canon = 0xFFFF_8000_0000_1000usize as *mut *mut GuestComObject;
        assert_eq!(f_get_parent(factory, &IID_IUNKNOWN, bad_ptr), E_INVALIDARG);
        assert_eq!(
            f_get_parent(factory, &IID_IUNKNOWN, non_canon),
            E_INVALIDARG
        );

        // Valid swapchain creation (with clamped buffer_count) + NaN/Inf rejection + low-ptr guards.
        let ok_desc = DxgiSwapChainDesc1 {
            width: 320,
            height: 240,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        };
        let mut sc: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_sc_hwnd(
                factory,
                ptr::null_mut(),
                0,
                &ok_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc,
            ),
            S_OK
        );
        assert!(!sc.is_null());

        let sc_vtbl = (*sc).lp_vtbl;
        let sc_release: abi_fn!(fn(*mut GuestComObject) -> u32) =
            std::mem::transmute(*sc_vtbl.add(2));
        let sc_resize: abi_fn!(fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32) =
            std::mem::transmute(*sc_vtbl.add(13));
        let sc_get_last_present: abi_fn!(fn(*mut GuestComObject, *mut u32) -> i32) =
            std::mem::transmute(*sc_vtbl.add(17));
        let sc_set_bg: abi_fn!(fn(*mut GuestComObject, *const [f32; 4]) -> i32) =
            std::mem::transmute(*sc_vtbl.add(25));
        let sc_set_mat: abi_fn!(fn(*mut GuestComObject, *const [f32; 6]) -> i32) =
            std::mem::transmute(*sc_vtbl.add(34));

        assert_eq!(sc_resize(sc, 17, 320, 240, 0, 0), E_INVALIDARG);
        assert_eq!(
            sc_get_last_present(sc, 0x100usize as *mut u32),
            E_INVALIDARG
        );
        let nan_color = [f32::NAN, 0.0, 0.0, 1.0];
        assert_eq!(sc_set_bg(sc, &nan_color), E_INVALIDARG);
        let inf_mat = [f32::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(sc_set_mat(sc, &inf_mat), E_INVALIDARG);

        // Window association table cap at 256.
        for i in 0..256u64 {
            assert_eq!(f_make_assoc(factory, 0x1000 + i, 0), S_OK);
        }
        assert_eq!(f_make_assoc(factory, 0x9999, 0), E_OUTOFMEMORY);

        assert_eq!(sc_release(sc), 0);
        assert_eq!(f_release(factory), 0);
    }
}

#[test]
fn entry814_agility_pointer_guards_refcount_and_oversized_root_sig_rejection() {
    unsafe {
        let low_out = 0x20usize as *mut *mut c_void;
        let non_canon_out = 0xFFFF_8000_0000_0040usize as *mut *mut c_void;
        assert_eq!(
            hle_d3d12_get_interface(
                &CLSID_D3D12_SDK_CONFIGURATION,
                &IID_ID3D12_SDK_CONFIGURATION,
                low_out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            hle_d3d12_get_interface(
                &CLSID_D3D12_SDK_CONFIGURATION,
                &IID_ID3D12_SDK_CONFIGURATION,
                non_canon_out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            hle_d3d12_get_debug_interface(&IID_IUNKNOWN, low_out),
            E_INVALIDARG
        );

        // Experimental feature count cap (> 64) and config pointer consistency.
        assert_eq!(
            hle_d3d12_enable_experimental_features(65, &IID_IUNKNOWN, ptr::null(), ptr::null()),
            E_INVALIDARG
        );
        assert_eq!(
            hle_d3d12_enable_experimental_features(
                1,
                &IID_IUNKNOWN,
                &IID_IUNKNOWN as *const Guid as *const c_void,
                ptr::null()
            ),
            E_INVALIDARG
        );

        // SDK configuration rejects sdk_version == 0 and low non-null sdk_path.
        let mut cfg: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d3d12_get_interface(
                &CLSID_D3D12_SDK_CONFIGURATION,
                &IID_ID3D12_SDK_CONFIGURATION,
                &mut cfg,
            ),
            S_OK
        );
        let vtbl = *(cfg as *const *const *const c_void);
        let release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*vtbl.add(2));
        let set_ver: abi_fn!(fn(*mut c_void, u32, *const u8) -> i32) =
            std::mem::transmute(*vtbl.add(3));
        assert_eq!(set_ver(cfg, 0, ptr::null()), E_INVALIDARG);
        assert_eq!(set_ver(cfg, 614, 0x40usize as *const u8), E_INVALIDARG);
        assert_eq!(release(cfg), 0);

        // ALRS blob with oversized num_params (> 128) must be rejected instead of truncated.
        let mut bad_alrs = Vec::new();
        bad_alrs.extend_from_slice(b"ALRS");
        bad_alrs.extend_from_slice(&3u32.to_le_bytes()); // codec_ver = 3
        bad_alrs.extend_from_slice(&0u64.to_le_bytes()); // id
        bad_alrs.extend_from_slice(&2u32.to_le_bytes()); // d3d12_version = 1.1
        bad_alrs.extend_from_slice(&500u32.to_le_bytes()); // num_params = 500 > 128
        let mut deser: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d3d12_create_versioned_root_signature_deserializer(
                bad_alrs.as_ptr().cast(),
                bad_alrs.len(),
                &IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                &mut deser,
            ),
            E_INVALIDARG
        );
        assert!(deser.is_null());
    }
}

#[test]
fn entry814_audio_input_com_resampling_bomb_destroyed_voice_and_pointer_guards() {
    let rec = test_recorder("entry814-audio-input-com");
    let input = Arc::new(InputRuntime::new());
    let bridge = AudioInputComBridge::with_hardware_polling(rec, input, false);

    // Resampling bomb: 8 kHz mono PCM16 with 0.125x freq_ratio = 48x expansion.
    // 20,000 frames -> 960,000 resampled frames (> MAX_RESAMPLED_FRAMES = 480,000) -> rejected.
    let fmt = WaveFormatEx {
        format_tag: 1,
        channels: 1,
        samples_per_sec: 8_000,
        avg_bytes_per_sec: 16_000,
        block_align: 2,
        bits_per_sample: 16,
        cb_size: 0,
    };
    let sv_id = bridge
        .xaudio2_create_source_voice(1, fmt)
        .expect("create source voice");
    assert_eq!(bridge.source_voice_set_frequency_ratio(sv_id, 0.125), S_OK);
    let bomb_pcm = vec![0u8; 20_000 * 2];
    assert!(bridge
        .source_voice_submit_bytes(sv_id, &bomb_pcm, 1)
        .is_err());

    // Destroyed voice rejects subsequent submit/start/stop/flush.
    bridge.voice_destroy(AudioInputComKind::XAudio2SourceVoice, sv_id);
    assert!(bridge
        .source_voice_submit_bytes(sv_id, &[0u8; 64], 2)
        .is_err());
    assert_eq!(bridge.source_voice_start(sv_id), E_INVALIDARG);
    assert_eq!(bridge.source_voice_stop(sv_id), E_INVALIDARG);
    assert_eq!(bridge.source_voice_flush(sv_id), E_INVALIDARG);

    // Invalid/low COM pointers are rejected without crashing.
    let xa2 = bridge.alloc_xaudio2_com() as *mut c_void;
    let gi = bridge.alloc_game_input_com() as *mut c_void;
    unsafe {
        let xa2_vtbl = *(xa2 as *const *const *const c_void);
        let xa2_qi: abi_fn!(fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32) =
            std::mem::transmute(*xa2_vtbl.add(0));
        let xa2_release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*xa2_vtbl.add(2));
        let xa2_create_sv: abi_fn!(
            fn(
                *mut c_void,
                *mut *mut c_void,
                *const WaveFormatEx,
                u32,
                f32,
                *mut c_void,
                *const c_void,
                *const c_void,
            ) -> i32
        ) = std::mem::transmute(*xa2_vtbl.add(5));

        assert_eq!(
            xa2_qi(xa2, ptr::null(), 0x10usize as *mut *mut c_void),
            E_INVALIDARG
        );
        assert_eq!(xa2_qi(xa2, ptr::null(), ptr::null_mut()), E_POINTER);
        // Wrong COM kind (passing IGameInput to IXAudio2::CreateSourceVoice) rejected.
        let mut out_sv: *mut c_void = ptr::null_mut();
        assert_eq!(
            xa2_create_sv(
                gi,
                &mut out_sv,
                &fmt,
                0,
                2.0,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
            ),
            E_INVALIDARG
        );

        let gi_vtbl = *(gi as *const *const *const c_void);
        let gi_release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*gi_vtbl.add(2));
        assert_eq!(xa2_release(xa2), 0);
        assert_eq!(gi_release(gi), 0);
    }
}

#[test]
fn entry814_window_and_sys_services_caps_reserved_names_and_queue_flood_guards() {
    let rec = test_recorder("entry814-win-sys");
    let win = WindowRuntime::new();

    // Oversized class_name, title, and dimensions are safely bounded.
    let hwnd = win
        .create_window_ex(
            true,
            CreateWindowDesc {
                class_name: "C".repeat(2_000),
                title: "T".repeat(16_000),
                width: i32::MAX,
                height: i32::MAX,
                ..CreateWindowDesc::default()
            },
            &rec,
        )
        .expect("create bounded window");
    let st = win.window_state(hwnd).expect("window state");
    assert!(st.class_name.len() <= 256);
    assert!(st.title.len() <= 4_096);
    assert!(st.width <= 16_384 && st.height <= 16_384);

    // Message queue flood cap rejects excess post_message cleanly.
    let mut accepted = 0usize;
    for i in 0..5_000u64 {
        if win.post_message(hwnd, WM_APP_TEST, i, 0) {
            accepted += 1;
        }
    }
    assert!(accepted <= 4_096);
    assert!(!win.post_message(hwnd, WM_APP_TEST, 9999, 0));
    assert!(win.destroy_window(hwnd, &rec));

    // SysServicesRuntime: debug string truncation, env cap, and Windows reserved device name rejection.
    let next_id = Arc::new(AtomicU64::new(0x1000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
    let sys = SysServicesRuntime::new(next_id, threading);

    sys.output_debug_string(false, &"A".repeat(20_000), &rec);
    assert!(sys.recent_debug_strings()[0].len() <= 4_096);

    sys.set_command_line("X".repeat(100_000));
    assert!(sys.get_command_line(false, &rec).len() <= 32_768);

    // Storage sandbox rejects Windows reserved device names and trailing dots/spaces.
    let root = std::env::temp_dir().join(format!(
        "al_entry814_sys_test_{}_{}",
        std::process::id(),
        sys.query_performance_counter(&rec)
    ));
    std::fs::create_dir_all(&root).expect("create temp root");
    sys.set_storage_root(&root).expect("set root");
    let prov = sys
        .initialize_storage_provider(1, "scid_814", &rec)
        .expect("init provider");
    let cont = sys
        .create_container(prov, "slot0", &rec)
        .expect("create container");
    for bad in [
        "CON",
        "NUL",
        "AUX.txt",
        "COM1",
        "LPT9.bin",
        "trailing.",
        "space ",
    ] {
        assert!(
            sys.write_blob(cont, bad, b"hello", &rec).is_err(),
            "must reject `{bad}`"
        );
    }
    assert!(sys.write_blob(cont, &"a".repeat(200), b"x", &rec).is_err());
    sys.close_container(cont, &rec).expect("close container");
    sys.close_provider(prov, &rec).expect("close provider");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn entry814_audio_apu_alignment_overflow_ring_cap_sink_clamping_and_input_guards() {
    let rec = test_recorder("entry814-apu-input");

    // 1. StereoPcmRingBuffer clamps absurd capacity_frames instead of OOMing.
    let ring = StereoPcmRingBuffer::new(usize::MAX);
    assert_eq!(ring.capacity_frames(), MAX_MIXER_RING_FRAMES);

    // 2. AudioMixerEngine caps mix_frames quantum and clamps malicious AudioSink return count.
    let mut mixer = AudioMixerEngine::new(256);
    let _vh = mixer
        .submit_voice(MixerVoiceDesc {
            pcm: MixerVoicePcm::Mono(vec![0.25; 64]),
            gain: 1.0,
            pan: 0.0,
            looping: false,
        })
        .expect("submit voice");
    let stats = mixer.mix_frames(usize::MAX, Some(&rec));
    assert_eq!(stats.frames_requested, MAX_MIX_QUANTUM_FRAMES);
    let mut bad_sink = MaliciousAudioSink {
        report_frames: usize::MAX,
    };
    let flushed = mixer
        .flush_ring_to_sink(&mut bad_sink)
        .expect("flush clamps malicious sink return");
    assert!(flushed <= 256);

    // 3. ApuAlloc rejects alignment > MAX_APU_ALIGNMENT (previously panicked in next_power_of_two()).
    let mut apu = AudioApuRuntime::new();
    apu.apu_create_heap(4096, 64 * 1024 * 1024, &rec)
        .expect("create heap");
    assert!(apu.apu_alloc(1024, u32::MAX, 0, &rec).is_err());
    assert!(apu.apu_alloc(1024, MAX_APU_ALIGNMENT + 1, 0, &rec).is_err());
    assert!(apu.apu_alloc(u32::MAX, 64, 0, &rec).is_err());

    // 4. XDspConnect rejects oversized max_streams (> MAX_XDSP_STREAMS).
    assert!(apu.xdsp_connect(MAX_XDSP_STREAMS + 1, &rec).is_err());
    assert!(apu.xdsp_connect(u32::MAX, &rec).is_err());

    // 5. InputRuntime rejects out-of-range slots cleanly.
    let input = InputRuntime::new();
    assert_eq!(
        input.xinput_get_state(u32::MAX, &rec),
        Err(ERROR_DEVICE_NOT_CONNECTED)
    );
    assert_ne!(input.game_input_create(&rec), 0);
}

#[test]
fn entry814_fuzz_1000_dxgi_and_agility_swapchain_and_rootsig_ops() {
    let bridge = new_cpu_bridge("entry814-fuzz-dxgi-agility");
    let factory = bridge.create_dxgi_factory4();
    let mut rng = XorShift64::new(0x0814_D312_AA01_0001);

    unsafe {
        let f_vtbl = (*factory).lp_vtbl;
        let f_release: abi_fn!(fn(*mut GuestComObject) -> u32) =
            std::mem::transmute(*f_vtbl.add(2));
        let f_create_sc_hwnd: abi_fn!(
            fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32
        ) = std::mem::transmute(*f_vtbl.add(15));
        let f_make_assoc: abi_fn!(fn(*mut GuestComObject, u64, u32) -> i32) =
            std::mem::transmute(*f_vtbl.add(8));
        let f_check_feat: abi_fn!(fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32) =
            std::mem::transmute(*f_vtbl.add(28));

        let mut live_sc: *mut GuestComObject = ptr::null_mut();
        let init_desc = DxgiSwapChainDesc1 {
            width: 320,
            height: 240,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        };
        assert_eq!(
            f_create_sc_hwnd(
                factory,
                ptr::null_mut(),
                0,
                &init_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut live_sc,
            ),
            S_OK
        );
        let sc_vtbl = (*live_sc).lp_vtbl;
        let sc_release: abi_fn!(fn(*mut GuestComObject) -> u32) =
            std::mem::transmute(*sc_vtbl.add(2));
        let sc_resize: abi_fn!(fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32) =
            std::mem::transmute(*sc_vtbl.add(13));
        let sc_set_bg: abi_fn!(fn(*mut GuestComObject, *const [f32; 4]) -> i32) =
            std::mem::transmute(*sc_vtbl.add(25));
        let sc_set_mat: abi_fn!(fn(*mut GuestComObject, *const [f32; 6]) -> i32) =
            std::mem::transmute(*sc_vtbl.add(34));
        let sc_check_cs: abi_fn!(fn(*mut GuestComObject, u32, *mut u32) -> i32) =
            std::mem::transmute(*sc_vtbl.add(37));
        let sc_set_hdr: abi_fn!(fn(*mut GuestComObject, u32, u32, *const c_void) -> i32) =
            std::mem::transmute(*sc_vtbl.add(40));

        for _ in 0..FUZZ_CASES {
            match rng.next_usize(6) {
                0 => {
                    let w = rng.next_u32() % 20_000;
                    let h = rng.next_u32() % 20_000;
                    let fmt = rng.next_u32() % 300;
                    let cnt = rng.next_u32() % 24;
                    let _ = sc_resize(live_sc, cnt, w, h, fmt, rng.next_u32());
                }
                1 => {
                    let color = [
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                    ];
                    let _ = sc_set_bg(live_sc, &color);
                    let mat = [f32::from_bits(rng.next_u32()), 0.0, 0.0, 1.0, 0.0, 0.0];
                    let _ = sc_set_mat(live_sc, &mat);
                }
                2 => {
                    let mut sup = 0u32;
                    let _ = sc_check_cs(live_sc, rng.next_u32() % 32, &mut sup);
                    let hdr_len = rng.next_usize(80);
                    let hdr_buf = rng.next_bytes(hdr_len);
                    let _ = sc_set_hdr(
                        live_sc,
                        rng.next_u32() % 4,
                        hdr_buf.len() as u32,
                        hdr_buf.as_ptr().cast(),
                    );
                }
                3 => {
                    let _ = f_make_assoc(factory, rng.next_u64() % 512, rng.next_u32());
                    let mut tearing = 0u32;
                    let _ = f_check_feat(
                        factory,
                        rng.next_u32() % 4,
                        (&mut tearing as *mut u32).cast(),
                        rng.next_u32() % 8,
                    );
                }
                4 => {
                    let blob_len = rng.next_usize(128);
                    let mut blob = rng.next_bytes(blob_len);
                    if blob.len() >= 4 {
                        if rng.next_u32() & 1 == 0 {
                            blob[0..4].copy_from_slice(b"DXBC");
                        } else {
                            blob[0..4].copy_from_slice(b"ALRS");
                        }
                    }
                    let mut deser: *mut c_void = ptr::null_mut();
                    let hr = if rng.next_u32() & 1 == 0 {
                        hle_d3d12_create_root_signature_deserializer(
                            blob.as_ptr().cast(),
                            blob.len(),
                            &IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
                            &mut deser,
                        )
                    } else {
                        hle_d3d12_create_versioned_root_signature_deserializer(
                            blob.as_ptr().cast(),
                            blob.len(),
                            &IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                            &mut deser,
                        )
                    };
                    if hr == S_OK && !deser.is_null() {
                        let vtbl = *(deser as *const *const *const c_void);
                        let rel: abi_fn!(fn(*mut c_void) -> u32) =
                            std::mem::transmute(*vtbl.add(2));
                        let _ = rel(deser);
                    }
                }
                _ => {
                    let n = rng.next_u32() % 96;
                    let _ = hle_d3d12_enable_experimental_features(
                        n,
                        if n & 1 == 0 {
                            &IID_IUNKNOWN
                        } else {
                            ptr::null()
                        },
                        ptr::null(),
                        ptr::null(),
                    );
                }
            }
        }

        assert_eq!(sc_release(live_sc), 0);
        assert_eq!(f_release(factory), 0);
    }
}

#[test]
fn entry814_fuzz_1000_audio_input_com_and_input_ops() {
    let rec = test_recorder("entry814-fuzz-audio-input");
    let input = Arc::new(InputRuntime::new());
    let bridge = AudioInputComBridge::with_hardware_polling(rec.clone(), Arc::clone(&input), false);
    let mut rng = XorShift64::new(0x0814_A1C0_0002);

    let mut sv_ids = Vec::new();
    for _ in 0..FUZZ_CASES {
        match rng.next_usize(6) {
            0 => {
                let fmt = WaveFormatEx {
                    format_tag: (rng.next_u32() % 5) as u16,
                    channels: (rng.next_u32() % 4) as u16,
                    samples_per_sec: match rng.next_usize(4) {
                        0 => 0,
                        1 => 8_000,
                        2 => 48_000,
                        _ => rng.next_u32(),
                    },
                    avg_bytes_per_sec: 0,
                    block_align: 2,
                    bits_per_sample: match rng.next_usize(3) {
                        0 => 16,
                        1 => 32,
                        _ => (rng.next_u32() % 64) as u16,
                    },
                    cb_size: 0,
                };
                if let Ok(id) = bridge.xaudio2_create_source_voice(1, fmt) {
                    if sv_ids.len() >= 16 {
                        let old = sv_ids.remove(0);
                        bridge.voice_destroy(AudioInputComKind::XAudio2SourceVoice, old);
                    }
                    sv_ids.push(id);
                }
            }
            1 => {
                if let Some(&id) = sv_ids.get(rng.next_usize(sv_ids.len().max(1))) {
                    let ratio = f32::from_bits(rng.next_u32());
                    let _ = bridge.source_voice_set_frequency_ratio(id, ratio);
                    let pcm_len = rng.next_usize(512);
                    let pcm = rng.next_bytes(pcm_len);
                    let _ = bridge.source_voice_submit_bytes(id, &pcm, rng.next_u64());
                }
            }
            2 => {
                if let Some(&id) = sv_ids.get(rng.next_usize(sv_ids.len().max(1))) {
                    let _ = bridge.source_voice_start(id);
                    let _ = bridge.source_voice_flush(id);
                }
            }
            3 => {
                let slot = rng.next_u32() % 6;
                let _ = input.set_connected(slot, (rng.next_u32() & 1) != 0);
                let gp = XInputGamepad {
                    buttons: rng.next_u32() as u16,
                    left_trigger: rng.next_u32() as u8,
                    right_trigger: rng.next_u32() as u8,
                    thumb_lx: rng.next_u32() as i16,
                    thumb_ly: rng.next_u32() as i16,
                    thumb_rx: rng.next_u32() as i16,
                    thumb_ry: rng.next_u32() as i16,
                };
                let _ = input.push_input(slot, gp);
                let _ = input.xinput_get_state(slot, &rec);
                let _ = input.xinput_set_state(slot, rng.next_u32(), rng.next_u32(), &rec);
            }
            4 => {
                let st = normalize_thumbstick_circular(
                    rng.next_u32() as i16,
                    rng.next_u32() as i16,
                    rng.next_u32() as i16,
                );
                assert!(st.x.is_finite() && st.y.is_finite() && st.magnitude.is_finite());
                let tr = normalize_trigger(rng.next_u32() as u8, rng.next_u32() as u8);
                assert!(tr.is_finite() && (0.0..=1.0).contains(&tr));
                let _vib = XInputVibration::from_normalized_clamped(
                    f32::from_bits(rng.next_u32()),
                    f32::from_bits(rng.next_u32()),
                );
            }
            _ => {
                let _ = input.set_connected(0, true);
                if let Ok(rid) =
                    bridge.game_input_get_current_reading_handle(GAMEINPUT_KIND_GAMEPAD)
                {
                    let st: Option<GameInputGamepadState> = bridge.reading_get_gamepad_state(rid);
                    if let Some(g) = st {
                        assert!(g.left_trigger.is_finite() && g.right_trigger.is_finite());
                    }
                }
            }
        }
    }
    for id in sv_ids {
        bridge.voice_destroy(AudioInputComKind::XAudio2SourceVoice, id);
    }
}

#[test]
fn entry814_fuzz_1000_window_and_sys_services_ops() {
    let rec = test_recorder("entry814-fuzz-win-sys");
    let win = WindowRuntime::new();
    let next_id = Arc::new(AtomicU64::new(0x2000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
    let sys = SysServicesRuntime::new(next_id, threading);
    let mut rng = XorShift64::new(0x0814_5715_0003);

    let mut hwnds = Vec::new();
    for _ in 0..FUZZ_CASES {
        match rng.next_usize(6) {
            0 => {
                let desc = CreateWindowDesc {
                    class_name: "W".repeat(rng.next_usize(400)),
                    title: "T".repeat(rng.next_usize(600)),
                    width: (rng.next_u32() as i32).wrapping_rem(50_000),
                    height: (rng.next_u32() as i32).wrapping_rem(50_000),
                    ..CreateWindowDesc::default()
                };
                if let Ok(h) = win.create_window_ex((rng.next_u32() & 1) != 0, desc, &rec) {
                    if hwnds.len() >= 16 {
                        let old = hwnds.remove(0);
                        let _ = win.destroy_window(old, &rec);
                    }
                    hwnds.push(h);
                }
            }
            1 => {
                if let Some(&h) = hwnds.get(rng.next_usize(hwnds.len().max(1))) {
                    let cmd = match rng.next_usize(4) {
                        0 => SW_HIDE,
                        1 => SW_SHOW,
                        2 => SW_MINIMIZE,
                        _ => SW_RESTORE,
                    };
                    let _ = win.show_window(h, cmd, &rec);
                    let _ = win.resize_window(
                        h,
                        rng.next_u32() % 30_000,
                        rng.next_u32() % 30_000,
                        &rec,
                    );
                }
            }
            2 => {
                if let Some(&h) = hwnds.get(rng.next_usize(hwnds.len().max(1))) {
                    let msg = if rng.next_u32() & 1 == 0 {
                        WM_APP_TEST
                    } else {
                        0x0100 + (rng.next_u32() % 12)
                    };
                    let _ = win.post_message(h, msg, rng.next_u64(), rng.next_u64());
                    let _ = win.peek_message_a(h, 0, 0, PM_REMOVE, &rec);
                }
            }
            3 => {
                let s = "D".repeat(rng.next_usize(8_192));
                sys.output_debug_string((rng.next_u32() & 1) != 0, &s, &rec);
                sys.set_sandbox_env_var(format!("K_{}", rng.next_u32() % 2048), "V".repeat(32));
                let _ = sys.get_environment_variable("K_1", false, &rec);
            }
            4 => {
                let base = 0x1_0000_0000u64 + (u64::from(rng.next_u32() % 64) << 20);
                let sz = u64::from(rng.next_u32() % 0x10_0000);
                sys.register_unwind_table(
                    base,
                    sz,
                    vec![RuntimeFunction {
                        begin_rva: 0x100,
                        end_rva: 0x200,
                        unwind_info_rva: 0x300,
                    }],
                );
                let _ = sys.rtl_lookup_function_entry(base + 0x120, &rec);
            }
            _ => {
                let rel = match rng.next_usize(6) {
                    0 => LogicalProcessorRelation::ProcessorCore,
                    1 => LogicalProcessorRelation::NumaNode,
                    2 => LogicalProcessorRelation::Cache,
                    3 => LogicalProcessorRelation::ProcessorPackage,
                    4 => LogicalProcessorRelation::Group,
                    _ => LogicalProcessorRelation::All,
                };
                let bytes = sys
                    .get_logical_processor_information_ex(rel, &rec)
                    .to_win64_bytes();
                assert!(!bytes.is_empty());
            }
        }
    }
    for h in hwnds {
        let _ = win.destroy_window(h, &rec);
    }
}

#[test]
fn entry814_fuzz_1000_audio_apu_heap_dsp_and_mixer_ops() {
    let rec = test_recorder("entry814-fuzz-apu");
    let mut apu = AudioApuRuntime::new();
    apu.apu_create_heap(65_536, 128 * 1024 * 1024, &rec)
        .expect("create heap");
    let hal: AcpHalHandle = apu.acp_hal_create(&rec);
    let xapu = apu.xapu_connect(&rec);
    let dsp = apu.xdsp_connect(32, &rec).expect("dsp connect");
    let mut rng = XorShift64::new(0x0814_A900_0004);

    let mut allocs = Vec::new();
    let mut pools = Vec::new();
    for _ in 0..FUZZ_CASES {
        match rng.next_usize(6) {
            0 => {
                let sz = rng.next_u32() % 16_384;
                let align = match rng.next_usize(4) {
                    0 => 0,
                    1 => 256,
                    2 => 4096,
                    _ => rng.next_u32(),
                };
                if let Ok(a) = apu.apu_alloc(sz, align, rng.next_u32(), &rec) {
                    assert!(apu.apu_is_virtual_address_valid(a.virtual_addr, &rec));
                    if allocs.len() >= 32 {
                        let old = allocs.remove(0);
                        let _ = apu.apu_free(old, &rec);
                    }
                    allocs.push(a.virtual_addr);
                }
            }
            1 => {
                if let Ok(p) = apu.acp_hal_allocate_shape_contexts(hal, rng.next_u32() % 16, &rec) {
                    if pools.len() >= 16 {
                        let old = pools.remove(0);
                        let _ = apu.acp_hal_release_shape_contexts(hal, old, &rec);
                    }
                    pools.push(p.pool_id);
                }
            }
            2 => {
                let _ = apu.xapu_enqueue_command(
                    xapu,
                    XApuCommand {
                        opcode: rng.next_u32(),
                        command_id: rng.next_u64(),
                        payload_bytes: rng.next_u32(),
                    },
                    &rec,
                );
                if rng.next_u32() & 1 == 0 {
                    let _ = apu.xapu_dequeue_result(xapu, &rec);
                }
                assert!(
                    apu.xapu_get_result_count(xapu, &rec).unwrap_or(0) <= MAX_XAPU_PENDING_RESULTS
                );
            }
            3 => {
                let sid = rng.next_u32() % 64;
                if rng.next_u32() & 1 == 0 {
                    let _ = apu.xdsp_activate(dsp, sid, &rec);
                    let _ = apu.xdsp_submit_command(dsp, sid, &rec);
                } else {
                    let _ = apu.xdsp_deactivate(dsp, sid, &rec);
                }
            }
            4 => {
                let n = 1 + rng.next_usize(32);
                let pcm: Vec<f32> = (0..n).map(|_| f32::from_bits(rng.next_u32())).collect();
                let _ = apu.mixer.submit_voice(MixerVoiceDesc {
                    pcm: MixerVoicePcm::Mono(pcm),
                    gain: f32::from_bits(rng.next_u32()),
                    pan: f32::from_bits(rng.next_u32()),
                    looping: (rng.next_u32() & 3) == 0,
                });
                assert!(apu.mixer.stats().active_voices <= MAX_MIXER_VOICES);
            }
            _ => {
                let frames = rng.next_usize(256);
                let st = apu.mixer.mix_frames(frames, Some(&rec));
                assert!(st.peak_abs.is_finite() && st.peak_abs <= 1.0);
                let mut out = vec![0.0f32; frames * 2];
                let _ = apu.mixer.read_output_frames(&mut out);
                assert!(out.iter().all(|s| s.is_finite()));
            }
        }
    }

    for va in allocs {
        let _ = apu.apu_free(va, &rec);
    }
    for pid in pools {
        let _ = apu.acp_hal_release_shape_contexts(hal, pid, &rec);
    }
    let _ = apu.xapu_disconnect(xapu, &rec);
    let _ = apu.xdsp_disconnect(dsp, &rec);
}
