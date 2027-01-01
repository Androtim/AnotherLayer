//! Entry #877: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle`
//! Audio (`audio_wasapi`, `xaudio2_com`, `X3DAudio`), DirectWrite (`dwrite_com`),
//! and D3D11/D3D12 COM (`d3d11_com`, `d3d12_com`) boundary surfaces.
//!
//! Strictly CPU-only, offline, zero external crates (`SplitMix64` PRNG).

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audio_wasapi::winmm_waveout::{
    wave_out_close, wave_out_open_with_sink, wave_out_prepare_header, wave_out_unprepare_header,
    wave_out_write, WaveHdr, CALLBACK_NULL, MMSYSERR_INVALPARAM, MMSYSERR_NOERROR, WAVE_MAPPER,
};
use al_hle::audio_wasapi::{
    create_audio_client_with_sink, decode_pcm_to_f32, mix_to_stereo_48k, AudioSink,
    CaptureAudioSink, ParsedWaveFormat, SharedCaptureSink, IID_IAUDIO_RENDER_CLIENT,
    MAX_CAPTURE_SINK_FRAMES, MAX_RESAMPLED_STEREO_FRAMES,
};
use al_hle::d3d11_com::{
    create_d3d11_device_with_bridge, D3d11BufferDesc, D3d11ComObject, D3d11MappedSubresource,
    D3d11Texture2dDesc, D3d11Texture3dDesc, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_WRITE,
    D3D11_MAP_WRITE, D3D11_USAGE_STAGING,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc, D3d12HeapProperties,
    D3d12ResourceDesc, DxgiSampleDesc, GuestComObject, Guid,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON, DXGI_FORMAT_R8G8B8A8_UNORM,
    E_INVALIDARG, E_OUTOFMEMORY, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_RESOURCE, S_OK,
};
use al_hle::dwrite_com::{
    hle_dwrite_create_factory, DwriteClusterMetrics, DwriteHitTestMetrics, DwriteLineMetrics,
    DwriteTextMetrics, DwriteTextRange, DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_LINE_SPACING_METHOD_PROPORTIONAL,
    DWRITE_LINE_SPACING_METHOD_UNIFORM, IID_IDWRITE_FACTORY,
};
use al_hle::xaudio2_com::{
    hle_x3daudio_calculate, hle_x3daudio_initialize, hle_xaudio2_create, render_frames,
    X3DAudioDspSettings, X3DAudioEmitter, X3DAudioListener, X3DAudioVector, XAudio2Buffer,
    XAudio2FilterParameters, XAudio2WaveFormatEx, WAVE_FORMAT_PCM, X3DAUDIO_CALCULATE_DELAY,
    X3DAUDIO_CALCULATE_DOPPLER, X3DAUDIO_CALCULATE_EMITTER_ANGLE, X3DAUDIO_CALCULATE_LPF_DIRECT,
    X3DAUDIO_CALCULATE_MATRIX, X3DAUDIO_HANDLE_BYTESIZE, X3DAUDIO_SPEED_OF_SOUND,
    XAUDIO2_COMMIT_NOW, XAUDIO2_DEFAULT_CHANNELS, XAUDIO2_DEFAULT_FREQ_RATIO,
    XAUDIO2_DEFAULT_PROCESSOR, XAUDIO2_DEFAULT_SAMPLERATE, XAUDIO2_E_INVALID_CALL,
    XAUDIO2_VOICE_USEFILTER,
};
use al_hle::SimulatedRhiDevice;
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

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

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_f32_adversarial(&mut self) -> f32 {
        match self.next_usize(12) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => -1.0,
            6 => 1.0,
            7 => 1e38,
            8 => -1e38,
            9 => f32::MIN_POSITIVE,
            _ => {
                let raw = self.next_u32();
                f32::from_bits(raw)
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
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

unsafe fn vslot<Obj, T: Copy>(obj: *mut Obj, index: usize) -> T {
    let vtbl = *(obj.cast::<*const *const c_void>());
    let p = *vtbl.add(index);
    std::mem::transmute_copy(&p)
}

macro_rules! abi_fn {
    ($name:ident ( $($arg:ty),* $(,)? ) -> $ret:ty) => {
        #[cfg(target_arch = "x86_64")]
        type $name = unsafe extern "win64" fn($($arg),*) -> $ret;
        #[cfg(not(target_arch = "x86_64"))]
        type $name = unsafe extern "system" fn($($arg),*) -> $ret;
    };
    ($name:ident ( $($arg:ty),* $(,)? )) => {
        #[cfg(target_arch = "x86_64")]
        type $name = unsafe extern "win64" fn($($arg),*);
        #[cfg(not(target_arch = "x86_64"))]
        type $name = unsafe extern "system" fn($($arg),*);
    };
}

abi_fn!(FnRelease(*mut c_void) -> u32);
abi_fn!(FnVoiceDestroy(*mut c_void));

// WASAPI guest COM
abi_fn!(FnAcInit(*mut c_void, u32, u32, i64, i64, *const c_void, *const Guid) -> i32);
abi_fn!(FnAcGetService(*mut c_void, *const Guid, *mut *mut c_void) -> i32);
abi_fn!(FnRcGetBuffer(*mut c_void, u32, *mut *mut u8) -> i32);
abi_fn!(FnRcReleaseBuffer(*mut c_void, u32, u32) -> i32);

// XAudio2 COM
abi_fn!(
    FnXa2CreateSourceVoice(
        *mut c_void,
        *mut *mut c_void,
        *const XAudio2WaveFormatEx,
        u32,
        f32,
        *mut c_void,
        *const c_void,
        *const c_void,
    ) -> i32
);
abi_fn!(
    FnXa2CreateMasteringVoice(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        *const u16,
        *const c_void,
        u32,
    ) -> i32
);
abi_fn!(FnXa2SetFilter(*mut c_void, *const XAudio2FilterParameters, u32) -> i32);
abi_fn!(FnXa2SetVolume(*mut c_void, f32, u32) -> i32);
abi_fn!(FnXa2GetVolume(*mut c_void, *mut f32));
abi_fn!(FnXa2SrcStart(*mut c_void, u32, u32) -> i32);
abi_fn!(FnXa2SrcSubmit(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32);
abi_fn!(FnXa2SrcSetFreq(*mut c_void, f32, u32) -> i32);
abi_fn!(FnXa2SrcGetFreq(*mut c_void, *mut f32));
abi_fn!(FnXa2MasterGetMask(*mut c_void, *mut u32) -> i32);

// DirectWrite COM
abi_fn!(
    FnDwCreateTextFormat(
        *mut c_void,
        *const u16,
        *mut c_void,
        u32,
        u32,
        u32,
        f32,
        *const u16,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnDwCreateTextLayout(
        *mut c_void,
        *const u16,
        u32,
        *mut c_void,
        f32,
        f32,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(FnDwSetLineSpacing(*mut c_void, u32, f32, f32) -> i32);
abi_fn!(FnDwTlSetFontSize(*mut c_void, f32, DwriteTextRange) -> i32);
abi_fn!(FnDwTlGetLineMetrics(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32);
abi_fn!(FnDwTlGetMetrics(*mut c_void, *mut DwriteTextMetrics) -> i32);
abi_fn!(FnDwTlGetClusterMetrics(*mut c_void, *mut DwriteClusterMetrics, u32, *mut u32) -> i32);
abi_fn!(
    FnDwTlHitTestPoint(*mut c_void, f32, f32, *mut i32, *mut i32, *mut DwriteHitTestMetrics) -> i32
);

// D3D12 COM
abi_fn!(
    FnD3d12CreateDescHeap(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d12CreateCommittedResource(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d12HeapGetCpuStart(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle
);

// D3D11 COM
abi_fn!(
    FnD3d11CreateBuffer(
        *mut D3d11ComObject,
        *const D3d11BufferDesc,
        *const c_void,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d11CreateTexture2d(
        *mut D3d11ComObject,
        *const D3d11Texture2dDesc,
        *const c_void,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d11CreateTexture3d(
        *mut D3d11ComObject,
        *const D3d11Texture3dDesc,
        *const c_void,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d11CtxMap(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        u32,
        u32,
        *mut D3d11MappedSubresource,
    ) -> i32
);
abi_fn!(FnD3d11CtxUnmap(*mut D3d11ComObject, *mut D3d11ComObject, u32));

fn new_cpu_bridge(tag: &str) -> Arc<D3D12ComBridge> {
    let sim =
        SimulatedRhiDevice::vulkan_baseline("AnotherLayer Entry877 Sim", 2 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
}

fn wide_z(s: &str) -> Vec<u16> {
    let mut out: Vec<u16> = s.encode_utf16().collect();
    out.push(0);
    out
}

#[test]
fn entry877_wasapi_capture_sink_and_resampler_bounds() {
    // Bug 1.1: CaptureAudioSink::new must clamp extreme capacity_frames cleanly without overflow/OOM.
    let mut huge_sink = CaptureAudioSink::new(usize::MAX);
    assert_eq!(huge_sink.write_stereo_f32(&[0.25, -0.25]).unwrap(), 1);
    assert_eq!(huge_sink.available_frames(), 1);
    const { assert!(MAX_CAPTURE_SINK_FRAMES >= 4096) };

    // Bug 1.2: mix_to_stereo_48k rejects sub-100 Hz sample rates and invalid channel counts,
    // and caps huge low-rate resampling outputs safely.
    let mut out = Vec::new();
    let samples = vec![0.5f32; 4096];
    mix_to_stereo_48k(&samples, 1, 1, &mut out);
    assert!(out.is_empty(), "1 Hz sample rate must be rejected");
    mix_to_stereo_48k(&samples, 99, 48_000, &mut out);
    assert!(out.is_empty(), "channel count > 8 must be rejected");
    mix_to_stereo_48k(&samples, 1, 100, &mut out);
    assert!(out.len() <= MAX_RESAMPLED_STEREO_FRAMES * 2);

    // Bug 1.5: Extreme finite amplitudes (1e38 / -1e38) must not overflow to Inf/NaN during
    // multichannel downmix or linear resampling.
    let extreme = [
        1.0e38f32, -1.0e38, 1.0e38, -1.0e38, 1.0e38, -1.0e38, 1.0e38, -1.0e38,
    ];
    mix_to_stereo_48k(&extreme, 4, 44_100, &mut out);
    assert!(!out.is_empty());
    assert!(out.iter().all(|s| s.is_finite()));

    // Bug 1.3: guest_wasapi AUDCLNT_BUFFERFLAGS_SILENT at 100 Hz must not OOM.
    let cap = SharedCaptureSink::new(4096);
    let client = create_audio_client_with_sink(Box::new(cap));
    let mut wfex = [0u8; 18];
    wfex[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
    wfex[2..4].copy_from_slice(&1u16.to_le_bytes()); // mono
    wfex[4..8].copy_from_slice(&100u32.to_le_bytes()); // 100 Hz min supported
    wfex[8..12].copy_from_slice(&200u32.to_le_bytes());
    wfex[12..14].copy_from_slice(&2u16.to_le_bytes());
    wfex[14..16].copy_from_slice(&16u16.to_le_bytes());
    unsafe {
        let init: FnAcInit = vslot(client, 3);
        assert_eq!(
            init(
                client,
                0,
                0,
                100_000_000,
                0,
                wfex.as_ptr().cast(),
                ptr::null()
            ),
            S_OK
        );
        let get_svc: FnAcGetService = vslot(client, 14);
        let mut rc: *mut c_void = ptr::null_mut();
        assert_eq!(get_svc(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc), S_OK);
        let get_buf: FnRcGetBuffer = vslot(rc, 3);
        let rel_buf: FnRcReleaseBuffer = vslot(rc, 4);
        let mut data: *mut u8 = ptr::null_mut();
        assert_eq!(get_buf(rc, 480, &mut data), S_OK);
        assert_eq!(rel_buf(rc, 480, 0x2), S_OK); // AUDCLNT_BUFFERFLAGS_SILENT
        let rel_rc: FnRelease = vslot(rc, 2);
        let rel_ac: FnRelease = vslot(client, 2);
        rel_rc(rc);
        rel_ac(client);
    }

    // Bug 1.4: winmm waveOutWrite must reject oversized dw_buffer_length (> 16 MiB).
    let mut hwo: *mut c_void = ptr::null_mut();
    let mut wfex48 = [0u8; 18];
    wfex48[0..2].copy_from_slice(&1u16.to_le_bytes());
    wfex48[2..4].copy_from_slice(&2u16.to_le_bytes());
    wfex48[4..8].copy_from_slice(&48_000u32.to_le_bytes());
    wfex48[8..12].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
    wfex48[12..14].copy_from_slice(&4u16.to_le_bytes());
    wfex48[14..16].copy_from_slice(&16u16.to_le_bytes());
    unsafe {
        assert_eq!(
            wave_out_open_with_sink(
                &mut hwo,
                WAVE_MAPPER,
                wfex48.as_ptr().cast(),
                0,
                0,
                CALLBACK_NULL,
                Some(Box::new(CaptureAudioSink::new(1024))),
            ),
            MMSYSERR_NOERROR
        );
        let mut dummy = [0u8; 16];
        let mut hdr = WaveHdr {
            lp_data: dummy.as_mut_ptr(),
            dw_buffer_length: u32::MAX,
            dw_bytes_recorded: 0,
            dw_user: 0,
            dw_flags: 0,
            dw_loops: 0,
            lp_next: ptr::null_mut(),
            reserved: 0,
        };
        let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
        assert_eq!(
            wave_out_prepare_header(hwo, (&raw mut hdr).cast(), hdr_sz),
            MMSYSERR_NOERROR
        );
        assert_eq!(
            wave_out_write(hwo, (&raw mut hdr).cast(), hdr_sz),
            MMSYSERR_INVALPARAM
        );
        assert_eq!(
            wave_out_unprepare_header(hwo, (&raw mut hdr).cast(), hdr_sz),
            MMSYSERR_NOERROR
        );
        assert_eq!(wave_out_close(hwo), MMSYSERR_NOERROR);
    }
}

#[test]
fn entry877_xaudio2_loop_range_and_pending_op_caps() {
    unsafe {
        let mut xa2: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
            S_OK
        );
        let create_master: FnXa2CreateMasteringVoice = vslot(xa2, 7);
        let mut master: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_master(
                xa2,
                &mut master,
                XAUDIO2_DEFAULT_CHANNELS,
                XAUDIO2_DEFAULT_SAMPLERATE,
                0,
                ptr::null(),
                ptr::null(),
                0,
            ),
            S_OK
        );

        let fmt = XAudio2WaveFormatEx {
            w_format_tag: WAVE_FORMAT_PCM,
            n_channels: 1,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 96_000,
            n_block_align: 2,
            w_bits_per_sample: 16,
            cb_size: 0,
        };
        let create_src: FnXa2CreateSourceVoice = vslot(xa2, 5);
        let mut src: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_src(
                xa2,
                &mut src,
                &fmt,
                XAUDIO2_VOICE_USEFILTER,
                XAUDIO2_DEFAULT_FREQ_RATIO,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );

        // Bug 2.1: SubmitSourceBuffer must reject loop_end <= play_begin.
        let pcm = [0i16; 100];
        let bad_loop_buf = XAudio2Buffer {
            flags: 0,
            audio_bytes: 200,
            p_audio_data: pcm.as_ptr().cast(),
            play_begin: 50,
            play_length: 50,
            loop_begin: 10,
            loop_length: 20,
            loop_count: 1,
            p_context: ptr::null_mut(),
        };
        let submit: FnXa2SrcSubmit = vslot(src, 21);
        assert_eq!(
            submit(src, &bad_loop_buf, ptr::null()),
            XAUDIO2_E_INVALID_CALL
        );

        // Bug 2.2: Pending deferred operation queue must be capped instead of growing unboundedly.
        let set_vol: FnXa2SetVolume = vslot(src, 12);
        let mut hit_cap = false;
        for i in 0..4200u32 {
            let hr = set_vol(src, 0.5, 1 + (i % 7));
            if hr == E_OUTOFMEMORY {
                hit_cap = true;
                break;
            }
            assert_eq!(hr, S_OK);
        }
        assert!(hit_cap, "pending_ops must enforce XAUDIO2_MAX_PENDING_OPS");

        // Bug 2.3: Unaligned pointer writes in getters must succeed safely.
        let mut unaligned_buf = [0u8; 16];
        let get_vol: FnXa2GetVolume = vslot(src, 13);
        get_vol(src, unaligned_buf.as_mut_ptr().add(1).cast::<f32>());
        let get_freq: FnXa2SrcGetFreq = vslot(src, 27);
        get_freq(src, unaligned_buf.as_mut_ptr().add(1).cast::<f32>());
        let get_mask: FnXa2MasterGetMask = vslot(master, 19);
        assert_eq!(
            get_mask(master, unaligned_buf.as_mut_ptr().add(1).cast::<u32>()),
            S_OK
        );

        let destroy_src: FnVoiceDestroy = vslot(src, 18);
        let destroy_master: FnVoiceDestroy = vslot(master, 18);
        let release_xa2: FnRelease = vslot(xa2, 2);
        destroy_src(src);
        destroy_master(master);
        release_xa2(xa2);
    }
}

#[test]
fn entry877_dwrite_line_spacing_and_override_cap() {
    unsafe {
        let mut factory: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dwrite_create_factory(
                DWRITE_FACTORY_TYPE_SHARED,
                &IID_IDWRITE_FACTORY,
                &mut factory
            ),
            S_OK
        );
        let family = wide_z("Segoe UI");
        let locale = wide_z("en-US");
        let create_fmt: FnDwCreateTextFormat = vslot(factory, 15);
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_fmt(
                factory,
                family.as_ptr(),
                ptr::null_mut(),
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                16.0,
                locale.as_ptr(),
                &mut tf,
            ),
            S_OK
        );

        // Bug 3.2: Negative, NaN, Inf, or huge line spacing / baseline must be rejected.
        let set_ls: FnDwSetLineSpacing = vslot(tf, 10);
        assert_eq!(
            set_ls(tf, DWRITE_LINE_SPACING_METHOD_UNIFORM, -1.0, 12.0),
            E_INVALIDARG
        );
        assert_eq!(
            set_ls(tf, DWRITE_LINE_SPACING_METHOD_PROPORTIONAL, 1e20, 1.0),
            E_INVALIDARG
        );
        assert_eq!(
            set_ls(tf, DWRITE_LINE_SPACING_METHOD_UNIFORM, 20.0, f32::INFINITY),
            E_INVALIDARG
        );
        assert_eq!(
            set_ls(tf, DWRITE_LINE_SPACING_METHOD_UNIFORM, 20.0, 16.0),
            S_OK
        );

        // Bug 3.3: TextLayout with surrogate pairs, lone surrogates, and >4096 range overrides
        // must stay bounded and produce finite metrics.
        let text_u16: Vec<u16> = vec![
            b'A' as u16,
            0xD83D,
            0xDE00, // U+1F600 surrogate pair
            0xD800, // lone high surrogate
            0xDC00, // lone low surrogate
            b'\r' as u16,
            b'\n' as u16,
            b'Z' as u16,
        ];
        let create_tl: FnDwCreateTextLayout = vslot(factory, 18);
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_tl(
                factory,
                text_u16.as_ptr(),
                text_u16.len() as u32,
                tf,
                120.0,
                200.0,
                &mut tl,
            ),
            S_OK
        );

        let set_size: FnDwTlSetFontSize = vslot(tl, 35);
        for i in 0..4300u32 {
            let range = DwriteTextRange {
                start_position: i % 8,
                length: 1,
            };
            assert_eq!(set_size(tl, 12.0 + (i % 10) as f32, range), S_OK);
        }

        let get_metrics: FnDwTlGetMetrics = vslot(tl, 60);
        let mut metrics = DwriteTextMetrics::default();
        assert_eq!(get_metrics(tl, &mut metrics), S_OK);
        assert!(metrics.width.is_finite());
        assert!(metrics.height.is_finite());
        assert!(metrics.line_count >= 2);

        let rel_tl: FnRelease = vslot(tl, 2);
        let rel_tf: FnRelease = vslot(tf, 2);
        let rel_fac: FnRelease = vslot(factory, 2);
        rel_tl(tl);
        rel_tf(tf);
        rel_fac(factory);
    }
}

#[test]
fn entry877_d3d12_d3d11_resource_and_map_bounds() {
    let bridge = new_cpu_bridge("entry877_d3d12_d3d11");
    let dev12 = bridge.create_d3d12_device();
    unsafe {
        // Bug 4.1: Extreme mip_levels / array_size (formerly 4.29B loop DoS) must be rejected fast.
        let heap_props = D3d12HeapProperties {
            kind: 1,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let bad_tex = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: u16::MAX,
            mip_levels: u16::MAX,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: 0,
        };
        let create_res: FnD3d12CreateCommittedResource = vslot(dev12, 27);
        let mut res_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_res(
                dev12,
                &heap_props,
                0,
                &bad_tex,
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut res_out,
            ),
            E_INVALIDARG
        );
        assert!(res_out.is_null());

        // Bug 4.2: GetCPUDescriptorHandleForHeapStart with low non-null pointer must not crash.
        let create_heap: FnD3d12CreateDescHeap = vslot(dev12, 14);
        let hdesc = D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: 0,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_heap(dev12, &hdesc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut heap_ptr),
            S_OK
        );
        let get_cpu: FnD3d12HeapGetCpuStart = vslot(heap_ptr.cast::<GuestComObject>(), 9);
        let low_out = 0x100usize as *mut D3d12CpuDescriptorHandle;
        assert_eq!(get_cpu(heap_ptr.cast::<GuestComObject>(), low_out), low_out);

        let rel_heap: FnRelease = vslot(heap_ptr, 2);
        let rel_dev12: FnRelease = vslot(dev12.cast::<c_void>(), 2);
        rel_heap(heap_ptr);
        rel_dev12(dev12.cast::<c_void>());

        // Bug 4.3: D3D11 immediate-context Map must reject out-of-range subresource indices.
        let (dev11, ctx11) = create_d3d11_device_with_bridge(&bridge, 1, 0xB000, 0, 1);
        let bdesc = D3d11BufferDesc {
            byte_width: 64,
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0,
            structure_byte_stride: 0,
        };
        let create_buf: FnD3d11CreateBuffer = vslot(dev11, 3);
        let mut buf: *mut c_void = ptr::null_mut();
        assert_eq!(create_buf(dev11, &bdesc, ptr::null(), &mut buf), S_OK);

        let t2desc = D3d11Texture2dDesc {
            width: 8,
            height: 8,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0,
        };
        let create_t2: FnD3d11CreateTexture2d = vslot(dev11, 5);
        let mut t2: *mut c_void = ptr::null_mut();
        assert_eq!(create_t2(dev11, &t2desc, ptr::null(), &mut t2), S_OK);

        let t3desc = D3d11Texture3dDesc {
            width: 4,
            height: 4,
            depth: 4,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0,
        };
        let create_t3: FnD3d11CreateTexture3d = vslot(dev11, 6);
        let mut t3: *mut c_void = ptr::null_mut();
        assert_eq!(create_t3(dev11, &t3desc, ptr::null(), &mut t3), S_OK);

        let map_fn: FnD3d11CtxMap = vslot(ctx11, 14);
        let unmap_fn: FnD3d11CtxUnmap = vslot(ctx11, 15);
        let mut mapped = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(
            map_fn(ctx11, buf.cast(), 1, D3D11_MAP_WRITE, 0, &mut mapped),
            E_INVALIDARG
        );
        assert_eq!(
            map_fn(ctx11, t2.cast(), 999, D3D11_MAP_WRITE, 0, &mut mapped),
            E_INVALIDARG
        );
        assert_eq!(
            map_fn(ctx11, t3.cast(), 99, D3D11_MAP_WRITE, 0, &mut mapped),
            E_INVALIDARG
        );
        assert_eq!(
            map_fn(ctx11, buf.cast(), 0, D3D11_MAP_WRITE, 0, &mut mapped),
            S_OK
        );
        assert!(!mapped.p_data.is_null());
        unmap_fn(ctx11, buf.cast(), 0);

        let rel_buf: FnRelease = vslot(buf, 2);
        let rel_t2: FnRelease = vslot(t2, 2);
        let rel_t3: FnRelease = vslot(t3, 2);
        let rel_ctx11: FnRelease = vslot(ctx11.cast::<c_void>(), 2);
        let rel_dev11: FnRelease = vslot(dev11.cast::<c_void>(), 2);
        rel_buf(buf);
        rel_t2(t2);
        rel_t3(t3);
        rel_ctx11(ctx11.cast::<c_void>());
        rel_dev11(dev11.cast::<c_void>());
    }
}

#[test]
fn fuzz_1000_audio_wasapi_xaudio2_x3daudio_1mib_stack() {
    run_on_1mib_stack("fuzz_877_audio", || {
        let mut rng = SplitMix64::new(0x0877_A0D1_0000_0001);
        let mut sink = CaptureAudioSink::new(256);
        let mut decoded = Vec::new();
        let mut stereo = Vec::new();

        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let create_master: FnXa2CreateMasteringVoice = vslot(xa2, 7);
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_master(xa2, &mut master, 2, 48_000, 0, ptr::null(), ptr::null(), 0,),
                S_OK
            );
            let fmt = XAudio2WaveFormatEx {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: 2,
                n_samples_per_sec: 48_000,
                n_avg_bytes_per_sec: 192_000,
                n_block_align: 4,
                w_bits_per_sample: 16,
                cb_size: 0,
            };
            let create_src: FnXa2CreateSourceVoice = vslot(xa2, 5);
            let mut src: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_src(
                    xa2,
                    &mut src,
                    &fmt,
                    XAUDIO2_VOICE_USEFILTER,
                    XAUDIO2_DEFAULT_FREQ_RATIO,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                ),
                S_OK
            );
            let start_src: FnXa2SrcStart = vslot(src, 19);
            assert_eq!(start_src(src, 0, XAUDIO2_COMMIT_NOW), S_OK);

            let set_filter: FnXa2SetFilter = vslot(src, 8);
            let set_vol: FnXa2SetVolume = vslot(src, 12);
            let submit: FnXa2SrcSubmit = vslot(src, 21);
            let set_freq: FnXa2SrcSetFreq = vslot(src, 26);

            let mut x3d_handle = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
            assert_eq!(
                hle_x3daudio_initialize(0x3, X3DAUDIO_SPEED_OF_SOUND, x3d_handle.as_mut_ptr()),
                S_OK
            );

            let pcm_bytes = [0u8; 256];
            let mut mix_out = [0.0f32; 64];

            for case_idx in 0..1000usize {
                // 1. Fuzz ParsedWaveFormat::from_raw + decode_pcm_to_f32 + mix_to_stereo_48k
                let tag = match rng.next_usize(4) {
                    0 => 1u16,
                    1 => 3u16,
                    2 => 0xFFFEu16,
                    _ => rng.next_u32() as u16,
                };
                let ch = match rng.next_usize(6) {
                    0 => 0u16,
                    1 => 1u16,
                    2 => 2u16,
                    3 => 6u16,
                    4 => 8u16,
                    _ => (rng.next_u32() % 32) as u16,
                };
                let sr = match rng.next_usize(6) {
                    0 => 0u32,
                    1 => 1u32,
                    2 => 100u32,
                    3 => 44_100u32,
                    4 => 48_000u32,
                    _ => rng.next_u32() % 500_000,
                };
                let bits = [0u16, 8, 16, 24, 32, 64, 128][rng.next_usize(7)];
                let _ = ParsedWaveFormat::from_raw(tag, ch, sr, bits);

                let raw_len = rng.next_usize(64);
                let mut raw = [0u8; 64];
                for b in &mut raw[..raw_len] {
                    *b = rng.next_u32() as u8;
                }
                let _ = decode_pcm_to_f32(&raw[..raw_len], tag, bits, &mut decoded);
                let in_f32: [f32; 16] = std::array::from_fn(|_| rng.next_f32_adversarial());
                mix_to_stereo_48k(&in_f32, usize::from(ch), sr, &mut stereo);
                for &s in &stereo {
                    assert!(s.is_finite(), "case {case_idx}: non-finite mixed sample");
                }
                let _ = sink.write_stereo_f32(&stereo[..(stereo.len() & !1)]);
                if case_idx % 8 == 0 {
                    let _ = sink.drain_frames(64);
                }

                // 2. Fuzz XAudio2 voice params, buffer ranges, and render_frames
                let _ = set_vol(src, rng.next_f32_adversarial(), XAUDIO2_COMMIT_NOW);
                let _ = set_freq(src, rng.next_f32_adversarial(), XAUDIO2_COMMIT_NOW);
                let fp = XAudio2FilterParameters {
                    filter_type: rng.next_u32() % 10,
                    frequency: rng.next_f32_adversarial(),
                    one_over_q: rng.next_f32_adversarial(),
                };
                let _ = set_filter(src, &fp, XAUDIO2_COMMIT_NOW);
                let buf = XAudio2Buffer {
                    flags: rng.next_u32() & 0xFF,
                    audio_bytes: (rng.next_u32() % 256) & !3,
                    p_audio_data: pcm_bytes.as_ptr(),
                    play_begin: rng.next_u32() % 80,
                    play_length: rng.next_u32() % 80,
                    loop_begin: rng.next_u32() % 80,
                    loop_length: rng.next_u32() % 80,
                    loop_count: rng.next_u32() % 4,
                    p_context: ptr::null_mut(),
                };
                let _ = submit(src, &buf, ptr::null());
                let _ = render_frames(xa2, &mut mix_out);
                for &s in &mix_out {
                    assert!(s.is_finite(), "case {case_idx}: non-finite xaudio2 output");
                }

                // 3. Fuzz X3DAudioCalculate with adversarial vectors
                let mut mat = [0.0f32; 16];
                let mut delays = [0.0f32; 8];
                let listener = X3DAudioListener {
                    orient_front: X3DAudioVector {
                        x: rng.next_f32_adversarial(),
                        y: rng.next_f32_adversarial(),
                        z: rng.next_f32_adversarial(),
                    },
                    orient_top: X3DAudioVector {
                        x: rng.next_f32_adversarial(),
                        y: rng.next_f32_adversarial(),
                        z: rng.next_f32_adversarial(),
                    },
                    position: X3DAudioVector {
                        x: rng.next_f32_adversarial(),
                        y: rng.next_f32_adversarial(),
                        z: rng.next_f32_adversarial(),
                    },
                    velocity: X3DAudioVector {
                        x: rng.next_f32_adversarial(),
                        y: rng.next_f32_adversarial(),
                        z: rng.next_f32_adversarial(),
                    },
                    p_cone: ptr::null(),
                };
                let emitter = X3DAudioEmitter {
                    position: X3DAudioVector {
                        x: rng.next_f32_adversarial(),
                        y: rng.next_f32_adversarial(),
                        z: rng.next_f32_adversarial(),
                    },
                    velocity: X3DAudioVector {
                        x: rng.next_f32_adversarial(),
                        y: rng.next_f32_adversarial(),
                        z: rng.next_f32_adversarial(),
                    },
                    inner_radius: rng.next_f32_adversarial(),
                    curve_distance_scaler: rng.next_f32_adversarial(),
                    doppler_scaler: rng.next_f32_adversarial(),
                    ..X3DAudioEmitter::default()
                };
                let mut dsp = X3DAudioDspSettings {
                    p_matrix_coefficients: mat.as_mut_ptr(),
                    p_delay_times: delays.as_mut_ptr(),
                    src_channel_count: 1 + (rng.next_u32() % 2),
                    dst_channel_count: 1 + (rng.next_u32() % 2),
                    ..X3DAudioDspSettings::default()
                };
                hle_x3daudio_calculate(
                    x3d_handle.as_ptr(),
                    &listener,
                    &emitter,
                    X3DAUDIO_CALCULATE_MATRIX
                        | X3DAUDIO_CALCULATE_DELAY
                        | X3DAUDIO_CALCULATE_LPF_DIRECT
                        | X3DAUDIO_CALCULATE_DOPPLER
                        | X3DAUDIO_CALCULATE_EMITTER_ANGLE,
                    &mut dsp,
                );
                assert!(dsp.doppler_factor.is_finite());
                assert!(dsp.emitter_to_listener_distance.is_finite());
            }

            let destroy_src: FnVoiceDestroy = vslot(src, 18);
            let destroy_master: FnVoiceDestroy = vslot(master, 18);
            let release_xa2: FnRelease = vslot(xa2, 2);
            destroy_src(src);
            destroy_master(master);
            release_xa2(xa2);
        }
    });
}

#[test]
fn fuzz_1000_dwrite_layout_d3d11_d3d12_com_bounds_1mib_stack() {
    run_on_1mib_stack("fuzz_877_dwrite_d3d", || {
        let mut rng = SplitMix64::new(0x0877_D3D0_0000_0002);
        let bridge = new_cpu_bridge("entry877_fuzz_d3d");
        let dev12 = bridge.create_d3d12_device();
        let (dev11, ctx11) = create_d3d11_device_with_bridge(&bridge, 1, 0xB000, 0, 1);

        unsafe {
            let mut dw_factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY,
                    &mut dw_factory,
                ),
                S_OK
            );
            let family = wide_z("AnotherLayerFuzzFallback");
            let locale = wide_z("en-US");
            let create_fmt: FnDwCreateTextFormat = vslot(dw_factory, 15);
            let create_tl: FnDwCreateTextLayout = vslot(dw_factory, 18);
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_fmt(
                    dw_factory,
                    family.as_ptr(),
                    ptr::null_mut(),
                    DWRITE_FONT_WEIGHT_NORMAL,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    14.0,
                    locale.as_ptr(),
                    &mut tf,
                ),
                S_OK
            );
            let set_ls: FnDwSetLineSpacing = vslot(tf, 10);

            let create_res12: FnD3d12CreateCommittedResource = vslot(dev12, 27);
            let create_buf11: FnD3d11CreateBuffer = vslot(dev11, 3);
            let create_t2_11: FnD3d11CreateTexture2d = vslot(dev11, 5);
            let map11: FnD3d11CtxMap = vslot(ctx11, 14);
            let unmap11: FnD3d11CtxUnmap = vslot(ctx11, 15);

            let mut utf16_buf = Vec::with_capacity(64);
            let mut lines_buf = [DwriteLineMetrics::default(); 32];
            let mut clusters_buf = [DwriteClusterMetrics::default(); 64];

            for _ in 0..1000usize {
                // 1. Fuzz DirectWrite text format line spacing + text layout with surrogate/control mix
                let _ = set_ls(
                    tf,
                    rng.next_u32() % 5,
                    rng.next_f32_adversarial(),
                    rng.next_f32_adversarial(),
                );
                utf16_buf.clear();
                let slen = rng.next_usize(32);
                for _ in 0..slen {
                    let u = match rng.next_usize(7) {
                        0 => 0xD83D,
                        1 => 0xDE00,
                        2 => 0xD800,
                        3 => 0x000A,
                        4 => 0x000D,
                        5 => 0x0020,
                        _ => (rng.next_u32() & 0xFFFF) as u16,
                    };
                    utf16_buf.push(u);
                }
                let mut tl: *mut c_void = ptr::null_mut();
                let hr = create_tl(
                    dw_factory,
                    utf16_buf.as_ptr(),
                    utf16_buf.len() as u32,
                    tf,
                    rng.next_f32_adversarial(),
                    rng.next_f32_adversarial(),
                    &mut tl,
                );
                if hr == S_OK && !tl.is_null() {
                    let get_metrics: FnDwTlGetMetrics = vslot(tl, 60);
                    let get_lines: FnDwTlGetLineMetrics = vslot(tl, 59);
                    let get_clusters: FnDwTlGetClusterMetrics = vslot(tl, 62);
                    let hit_test: FnDwTlHitTestPoint = vslot(tl, 64);
                    let mut m = DwriteTextMetrics::default();
                    let _ = get_metrics(tl, &mut m);
                    let mut actual = 0u32;
                    let _ = get_lines(tl, lines_buf.as_mut_ptr(), 32, &mut actual);
                    let _ = get_clusters(tl, clusters_buf.as_mut_ptr(), 64, &mut actual);
                    let mut trailing = 0i32;
                    let mut inside = 0i32;
                    let mut htm = DwriteHitTestMetrics::default();
                    let _ = hit_test(
                        tl,
                        rng.next_f32_adversarial(),
                        rng.next_f32_adversarial(),
                        &mut trailing,
                        &mut inside,
                        &mut htm,
                    );
                    let rel_tl: FnRelease = vslot(tl, 2);
                    rel_tl(tl);
                }

                // 2. Fuzz D3D12 CreateCommittedResource bounds
                let heap_props = D3d12HeapProperties {
                    kind: 1 + (rng.next_u32() % 4),
                    cpu_page_property: 0,
                    memory_pool_preference: 0,
                    creation_node_mask: 1,
                    visible_node_mask: 1,
                };
                let dim = rng.next_u32() % 6;
                let w = match rng.next_usize(5) {
                    0 => 0u64,
                    1 => 16,
                    2 => 64,
                    3 => 100_000,
                    _ => u64::MAX,
                };
                let desc12 = D3d12ResourceDesc {
                    dimension: dim,
                    alignment: 0,
                    width: w,
                    height: if dim == D3D12_RESOURCE_DIMENSION_BUFFER {
                        1
                    } else {
                        [0u32, 1, 16, 32_768][rng.next_usize(4)]
                    },
                    depth_or_array_size: [0u16, 1, 2, 4096, u16::MAX][rng.next_usize(5)],
                    mip_levels: [0u16, 1, 2, 32, u16::MAX][rng.next_usize(5)],
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 0,
                    flags: 0,
                };
                let mut res12: *mut c_void = ptr::null_mut();
                if create_res12(
                    dev12,
                    &heap_props,
                    0,
                    &desc12,
                    D3D12_RESOURCE_STATE_COMMON,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut res12,
                ) == S_OK
                    && !res12.is_null()
                {
                    let rel_r: FnRelease = vslot(res12, 2);
                    rel_r(res12);
                }

                // 3. Fuzz D3D11 CreateBuffer / CreateTexture2D + Map/Unmap bounds
                let mut mapped = D3d11MappedSubresource {
                    p_data: ptr::null_mut(),
                    row_pitch: 0,
                    depth_pitch: 0,
                };
                if rng.next_u32() & 1 == 0 {
                    let bdesc = D3d11BufferDesc {
                        byte_width: [0u32, 16, 256, u32::MAX][rng.next_usize(4)],
                        usage: D3D11_USAGE_STAGING,
                        bind_flags: 0,
                        cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                        misc_flags: 0,
                        structure_byte_stride: 0,
                    };
                    let mut b: *mut c_void = ptr::null_mut();
                    if create_buf11(dev11, &bdesc, ptr::null(), &mut b) == S_OK && !b.is_null() {
                        let sub = [0u32, 1, u32::MAX][rng.next_usize(3)];
                        if map11(ctx11, b.cast(), sub, D3D11_MAP_WRITE, 0, &mut mapped) == S_OK {
                            unmap11(ctx11, b.cast(), sub);
                        }
                        let rel_b: FnRelease = vslot(b, 2);
                        rel_b(b);
                    }
                } else {
                    let tdesc = D3d11Texture2dDesc {
                        width: [0u32, 4, 8, 65_536][rng.next_usize(4)],
                        height: [0u32, 4, 8, 65_536][rng.next_usize(4)],
                        mip_levels: [0u32, 1, 2, 99][rng.next_usize(4)],
                        array_size: [0u32, 1, 2, 9999][rng.next_usize(4)],
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        sample_desc: DxgiSampleDesc {
                            count: [0u32, 1, 3, 32][rng.next_usize(4)],
                            quality: 0,
                        },
                        usage: D3D11_USAGE_STAGING,
                        bind_flags: if rng.next_u32() & 1 == 0 {
                            0
                        } else {
                            D3D11_BIND_SHADER_RESOURCE
                        },
                        cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                        misc_flags: 0,
                    };
                    let mut t: *mut c_void = ptr::null_mut();
                    if create_t2_11(dev11, &tdesc, ptr::null(), &mut t) == S_OK && !t.is_null() {
                        let sub = [0u32, 1, 5, u32::MAX][rng.next_usize(4)];
                        if map11(ctx11, t.cast(), sub, D3D11_MAP_WRITE, 0, &mut mapped) == S_OK {
                            unmap11(ctx11, t.cast(), sub);
                        }
                        let rel_t: FnRelease = vslot(t, 2);
                        rel_t(t);
                    }
                }
            }

            let rel_tf: FnRelease = vslot(tf, 2);
            let rel_fac: FnRelease = vslot(dw_factory, 2);
            let rel_ctx11: FnRelease = vslot(ctx11.cast::<c_void>(), 2);
            let rel_dev11: FnRelease = vslot(dev11.cast::<c_void>(), 2);
            let rel_dev12: FnRelease = vslot(dev12.cast::<c_void>(), 2);
            rel_tf(tf);
            rel_fac(dw_factory);
            rel_ctx11(ctx11.cast::<c_void>());
            rel_dev11(dev11.cast::<c_void>());
            rel_dev12(dev12.cast::<c_void>());
        }
    });
}
