//! Built-from-scratch XAudio2 (`xaudio2_9.dll` / `xaudio2_8.dll`) COM engine
//! and pull-based software audio mixer.
//!
//! Written from public Microsoft `xaudio2.h` and `mmreg.h` specifications using
//! Rust `std` only and zero external crates.

use crate::d3d12_com::{
    Guid, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use crate::win64_os_ext::read_guid_unaligned;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ---- Magic tags & safety limits ----

const XAUDIO2_ENGINE_MAGIC: u64 = 0x414C_5841_5544_494F; // "ALXAUDIO"
const XAUDIO2_VOICE_MAGIC: u64 = 0x414C_5841_564F_4943; // "ALXAVOIC"
const MIN_VALID_GUEST_PTR: usize = 0x10000;

mod live;
pub use live::{set_live_pump_host, LivePump, LivePumpHost};

/// Maximum single source buffer payload accepted by `SubmitSourceBuffer` (64 MiB).
pub const XAUDIO2_MAX_OWNED_BUFFER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum queued buffers allowed per source voice.
pub const XAUDIO2_MAX_QUEUED_BUFFERS: usize = 64;
/// Maximum audio channels allowed on a voice.
pub const XAUDIO2_MAX_AUDIO_CHANNELS: u32 = 64;
/// Minimum valid sample rate in Hz.
pub const XAUDIO2_MIN_SAMPLE_RATE: u32 = 1_000;
/// Maximum valid sample rate in Hz.
pub const XAUDIO2_MAX_SAMPLE_RATE: u32 = 200_000;
/// Maximum submix processing stages.
pub const XAUDIO2_MAX_PROCESSING_STAGES: u32 = 64;
/// Maximum finite loop count (`XAUDIO2_LOOP_INFINITE` is 255).
pub const XAUDIO2_MAX_LOOP_COUNT: u32 = 254;
/// Maximum number of effects allowed in a voice effect chain.
const XAUDIO2_MAX_EFFECT_COUNT: usize = 32;
/// Maximum number of sends allowed in a voice send list.
const XAUDIO2_MAX_SEND_COUNT: usize = 64;
/// Maximum byte size accepted for a single effect parameter block.
const XAUDIO2_MAX_EFFECT_PARAM_BYTES: usize = 64 * 1024;
/// Maximum simultaneous voices tracked by a single `IXAudio2` engine.
const XAUDIO2_MAX_VOICES: usize = 1024;
/// Maximum deferred `operation_set` commands buffered before `CommitChanges`.
const XAUDIO2_MAX_PENDING_OPS: usize = 4096;
/// Maximum engine callbacks registered on a single `IXAudio2` engine.
const XAUDIO2_MAX_ENGINE_CALLBACKS: usize = 64;
/// Default mastering output channel count.
const DEFAULT_MASTERING_CHANNELS: u32 = 2;
/// Default mastering output sample rate in Hz.
const DEFAULT_MASTERING_SAMPLE_RATE: u32 = 48_000;
/// Nominal quantum size reported in performance data (10 ms at 48 kHz).
const DEFAULT_QUANTUM_FRAMES: u32 = 480;

// ---- HRESULT & XAudio2 constants (`xaudio2.h` / `mmreg.h`) ----

pub const XAUDIO2_E_INVALID_CALL: i32 = 0x8896_0001u32 as i32;
pub const XAUDIO2_E_XMA_DECODER_ERROR: i32 = 0x8896_0002u32 as i32;
pub const XAUDIO2_E_XAPO_CREATION_FAILED: i32 = 0x8896_0003u32 as i32;
pub const XAUDIO2_E_DEVICE_INVALIDATED: i32 = 0x8896_0004u32 as i32;

pub const XAUDIO2_COMMIT_NOW: u32 = 0;
pub const XAUDIO2_COMMIT_ALL: u32 = 0;
pub const XAUDIO2_DEFAULT_CHANNELS: u32 = 0;
pub const XAUDIO2_DEFAULT_SAMPLERATE: u32 = 0;
pub const XAUDIO2_DEFAULT_FREQ_RATIO: f32 = 2.0;
pub const XAUDIO2_MIN_FREQ_RATIO: f32 = 1.0 / 1024.0;
pub const XAUDIO2_MAX_FREQ_RATIO: f32 = 1024.0;
pub const XAUDIO2_DEFAULT_FILTER_FREQUENCY: f32 = 1.0;
pub const XAUDIO2_DEFAULT_FILTER_ONEOVERQ: f32 = 1.0;
pub const XAUDIO2_MAX_FILTER_ONEOVERQ: f32 = 1.5;
pub const XAUDIO2_MAX_FILTER_FREQUENCY: f32 = 1.0;
pub const XAUDIO2_MAX_VOLUME_LEVEL: f32 = 16_777_216.0; // 2^24
pub const XAUDIO2_LOOP_INFINITE: u32 = 255;

pub const XAUDIO2_VOICE_NOPITCH: u32 = 0x0002;
pub const XAUDIO2_VOICE_NOSRC: u32 = 0x0004;
pub const XAUDIO2_VOICE_USEFILTER: u32 = 0x0008;
pub const XAUDIO2_PLAY_TAILS: u32 = 0x0020;
pub const XAUDIO2_END_OF_STREAM: u32 = 0x0040;
pub const XAUDIO2_SEND_USEFILTER: u32 = 0x0080;
pub const XAUDIO2_VOICE_NOSAMPLESPLAYED: u32 = 0x0100;

pub const XAUDIO2_DEBUG_ENGINE: u32 = 0x0001;
pub const XAUDIO2_DEFAULT_PROCESSOR: u32 = 0x0000_0001;
pub const XAUDIO2_ANY_PROCESSOR: u32 = 0xFFFF_FFFF;

pub const XAUDIO2_FILTER_LOW_PASS: u32 = 0;
pub const XAUDIO2_FILTER_BAND_PASS: u32 = 1;
pub const XAUDIO2_FILTER_HIGH_PASS: u32 = 2;
pub const XAUDIO2_FILTER_NOTCH: u32 = 3;
pub const XAUDIO2_FILTER_LOW_PASS_ONE_POLE: u32 = 4;
pub const XAUDIO2_FILTER_HIGH_PASS_ONE_POLE: u32 = 5;

pub const WAVE_FORMAT_PCM: u16 = 0x0001;
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

// ---- GUIDs ----

/// `IID_IXAudio2` for XAudio2.9 (`2B02E3CF-2E0B-4EC3-BE45-1B2A3FE7210D`).
pub const IID_IXAUDIO2: Guid = Guid::new(
    0x2b02_e3cf,
    0x2e0b,
    0x4ec3,
    [0xbe, 0x45, 0x1b, 0x2a, 0x3f, 0xe7, 0x21, 0x0d],
);

/// `IID_IXAudio2` for XAudio2.8 (`60D8DAC8-5AA1-4E8E-B597-2F5E2883D484`).
pub const IID_IXAUDIO2_8: Guid = Guid::new(
    0x60d8_dac8,
    0x5aa1,
    0x4e8e,
    [0xb5, 0x97, 0x2f, 0x5e, 0x28, 0x83, 0xd4, 0x84],
);

/// `KSDATAFORMAT_SUBTYPE_PCM` (`00000001-0000-0010-8000-00aa00389b71`).
pub const KSDATAFORMAT_SUBTYPE_PCM: Guid = Guid::new(
    0x0000_0001,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` (`00000003-0000-0010-8000-00aa00389b71`).
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

// ---- Windows x64 packed ABI structs (`xaudio2.h` uses `#pragma pack(push, 1)`) ----

/// Packed `WAVEFORMATEX` (18 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2WaveFormatEx {
    pub w_format_tag: u16,
    pub n_channels: u16,
    pub n_samples_per_sec: u32,
    pub n_avg_bytes_per_sec: u32,
    pub n_block_align: u16,
    pub w_bits_per_sample: u16,
    pub cb_size: u16,
}

#[repr(transparent)]
struct SyncVtbl<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for SyncVtbl<N> {}

impl<const N: usize> SyncVtbl<N> {
    #[inline]
    const fn as_ptr(&self) -> *const *const c_void {
        self.0.as_ptr()
    }
}

/// Packed `WAVEFORMATEXTENSIBLE` (40 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XAudio2WaveFormatExtensible {
    pub format: XAudio2WaveFormatEx,
    pub samples: u16,
    pub dw_channel_mask: u32,
    pub sub_format: Guid,
}

impl Default for XAudio2WaveFormatExtensible {
    fn default() -> Self {
        Self {
            format: XAudio2WaveFormatEx::default(),
            samples: 0,
            dw_channel_mask: 0,
            sub_format: Guid::new(0, 0, 0, [0; 8]),
        }
    }
}

/// Packed `XAUDIO2_VOICE_DETAILS` (16 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2VoiceDetails {
    pub creation_flags: u32,
    pub active_flags: u32,
    pub input_channels: u32,
    pub input_sample_rate: u32,
}

/// Packed `XAUDIO2_SEND_DESCRIPTOR` (12 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2SendDescriptor {
    pub flags: u32,
    pub p_output_voice: *mut c_void,
}

/// Packed `XAUDIO2_VOICE_SENDS` (12 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2VoiceSends {
    pub send_count: u32,
    pub p_sends: *const XAudio2SendDescriptor,
}

/// Packed `XAUDIO2_EFFECT_DESCRIPTOR` (16 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2EffectDescriptor {
    pub p_effect: *mut c_void,
    pub initial_state: i32,
    pub output_channels: u32,
}

/// Packed `XAUDIO2_EFFECT_CHAIN` (12 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2EffectChain {
    pub effect_count: u32,
    pub p_effect_descriptors: *const XAudio2EffectDescriptor,
}

/// Packed `XAUDIO2_FILTER_PARAMETERS` (12 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XAudio2FilterParameters {
    pub filter_type: u32,
    pub frequency: f32,
    pub one_over_q: f32,
}

impl Default for XAudio2FilterParameters {
    fn default() -> Self {
        Self {
            filter_type: XAUDIO2_FILTER_LOW_PASS,
            frequency: XAUDIO2_DEFAULT_FILTER_FREQUENCY,
            one_over_q: XAUDIO2_DEFAULT_FILTER_ONEOVERQ,
        }
    }
}

/// Packed `XAUDIO2_BUFFER` (44 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2Buffer {
    pub flags: u32,
    pub audio_bytes: u32,
    pub p_audio_data: *const u8,
    pub play_begin: u32,
    pub play_length: u32,
    pub loop_begin: u32,
    pub loop_length: u32,
    pub loop_count: u32,
    pub p_context: *mut c_void,
}

impl Default for XAudio2Buffer {
    fn default() -> Self {
        Self {
            flags: 0,
            audio_bytes: 0,
            p_audio_data: ptr::null(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ptr::null_mut(),
        }
    }
}

/// Packed `XAUDIO2_BUFFER_WMA` (12 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2BufferWma {
    pub p_decoded_packet_cumulative_bytes: *const u32,
    pub packet_count: u32,
}

/// Packed `XAUDIO2_VOICE_STATE` (20 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2VoiceState {
    pub p_current_buffer_context: *mut c_void,
    pub buffers_queued: u32,
    pub samples_played: u64,
}

impl Default for XAudio2VoiceState {
    fn default() -> Self {
        Self {
            p_current_buffer_context: ptr::null_mut(),
            buffers_queued: 0,
            samples_played: 0,
        }
    }
}

/// Packed `XAUDIO2_PERFORMANCE_DATA` (64 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2PerformanceData {
    pub audio_cycles_since_last_quantum: u64,
    pub total_cycles_since_last_quantum: u64,
    pub minimum_cycles_per_quantum: u32,
    pub maximum_cycles_per_quantum: u32,
    pub memory_usage_in_bytes: u32,
    pub current_latency_in_samples: u32,
    pub glitches_since_engine_started: u32,
    pub active_source_voice_count: u32,
    pub total_source_voice_count: u32,
    pub active_submix_voice_count: u32,
    pub active_resampler_count: u32,
    pub active_matrix_mix_count: u32,
    pub active_xma_source_voices: u32,
    pub active_xma_streams: u32,
}

/// Packed `XAUDIO2_DEBUG_CONFIGURATION` (24 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2DebugConfiguration {
    pub trace_mask: u32,
    pub break_mask: u32,
    pub log_thread_id: i32,
    pub log_file_name: i32,
    pub log_function_name: i32,
    pub log_timing: i32,
}

// ---- Callback vtables (exact xaudio2.h order; neither inherits IUnknown) ----

#[repr(C)]
struct VoiceCallbackVtbl {
    on_voice_processing_pass_start: unsafe extern "win64" fn(*mut c_void, u32),
    on_voice_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    on_stream_end: unsafe extern "win64" fn(*mut c_void),
    on_buffer_start: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    on_buffer_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    on_loop_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    on_voice_error: unsafe extern "win64" fn(*mut c_void, *mut c_void, i32),
}

#[repr(C)]
struct EngineCallbackVtbl {
    on_processing_pass_start: unsafe extern "win64" fn(*mut c_void),
    on_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    on_critical_error: unsafe extern "win64" fn(*mut c_void, i32),
}

// ---- Pointer validation helpers ----

#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

#[inline]
fn is_valid_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_mut_ptr<T>(ptr: *mut T) -> bool {
    let addr = ptr as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline]
fn clamp_output_sample(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn default_channel_mask(channels: u32) -> u32 {
    match channels {
        1 => 0x0000_0004, // SPEAKER_FRONT_CENTER
        2 => 0x0000_0003, // FL | FR
        3 => 0x0000_0007, // FL | FR | FC
        4 => 0x0000_0033, // FL | FR | BL | BR
        5 => 0x0000_0037, // FL | FR | FC | BL | BR
        6 => 0x0000_003F, // 5.1
        7 => 0x0000_013F, // 6.1
        8 => 0x0000_063F, // 7.1
        n if n >= 32 => u32::MAX,
        n => (1u32 << n) - 1,
    }
}

fn default_output_matrix(src_ch: usize, dst_ch: usize) -> Vec<f32> {
    let mut matrix = vec![0.0f32; src_ch.saturating_mul(dst_ch)];
    if src_ch == 0 || dst_ch == 0 {
        return matrix;
    }
    if src_ch == dst_ch {
        for c in 0..src_ch {
            matrix[c * src_ch + c] = 1.0;
        }
    } else if src_ch == 1 && dst_ch >= 2 {
        matrix[0] = 1.0;
        matrix[1] = 1.0;
    } else if src_ch == 2 && dst_ch == 1 {
        matrix[0] = 0.5;
        matrix[1] = 0.5;
    } else {
        let copy_ch = src_ch.min(dst_ch);
        for c in 0..copy_ch {
            matrix[c * src_ch + c] = 1.0;
        }
    }
    matrix
}

/// Anti-OOM upper bound on resampled frames produced by a single voice quantum.
const MAX_RESAMPLED_FRAMES: usize = 1_048_576;

/// Frame count after a linear sample-rate conversion, rounded to nearest with
/// a minimum of one frame for non-empty input and bounded to [`MAX_RESAMPLED_FRAMES`].
fn resampled_frame_count(frames: usize, dst_sr: u32, src_sr: u32) -> usize {
    if frames == 0 || src_sr == 0 || dst_sr == 0 || dst_sr == src_sr {
        return frames.min(MAX_RESAMPLED_FRAMES);
    }
    let n = (frames as u128 * u128::from(dst_sr) + u128::from(src_sr) / 2) / u128::from(src_sr);
    usize::try_from(n.max(1))
        .unwrap_or(MAX_RESAMPLED_FRAMES)
        .min(MAX_RESAMPLED_FRAMES)
}

/// Linearly resamples interleaved `f32` frames from `src_sr` to `dst_sr`.
fn resample_frames(
    input: &[f32],
    src_ch: usize,
    src_frames: usize,
    src_sr: u32,
    dst_sr: u32,
) -> Vec<f32> {
    if src_frames == 0 || src_ch == 0 {
        return Vec::new();
    }
    let avail_frames = (input.len() / src_ch).min(src_frames);
    if avail_frames == 0 {
        return Vec::new();
    }
    if src_sr == 0 || dst_sr == 0 || src_sr == dst_sr {
        let needed = avail_frames.saturating_mul(src_ch).min(input.len());
        return input[..needed]
            .iter()
            .copied()
            .map(sanitize_sample)
            .collect();
    }
    let dst_frames = resampled_frame_count(avail_frames, dst_sr, src_sr);
    let step = f64::from(src_sr) / f64::from(dst_sr);
    if !step.is_finite() || step <= 0.0 {
        return Vec::new();
    }
    let last = avail_frames - 1;
    let Some(out_cap) = dst_frames.checked_mul(src_ch) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(out_cap);
    for i in 0..dst_frames {
        let pos = i as f64 * step;
        let a = (pos as usize).min(last);
        let b = (a + 1).min(last);
        let t = ((pos - a as f64) as f32).clamp(0.0, 1.0);
        for c in 0..src_ch {
            let s0 = sanitize_sample(input[a * src_ch + c]);
            let s1 = sanitize_sample(input[b * src_ch + c]);
            out.push(sanitize_sample(s0 + (s1 - s0) * t));
        }
    }
    out
}

fn validate_filter_params(p: &XAudio2FilterParameters) -> bool {
    p.filter_type <= XAUDIO2_FILTER_HIGH_PASS_ONE_POLE
        && p.frequency.is_finite()
        && p.frequency >= 0.0
        && p.frequency <= XAUDIO2_MAX_FILTER_FREQUENCY
        && p.one_over_q.is_finite()
        && p.one_over_q > 0.0
        && p.one_over_q <= XAUDIO2_MAX_FILTER_ONEOVERQ
}

// ---- Sample format parsing & decoding ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleEncoding {
    PcmU8,
    PcmI16,
    PcmI24,
    PcmI32,
    Float32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedWaveFormat {
    encoding: SampleEncoding,
    channels: u32,
    sample_rate: u32,
    block_align: usize,
    bits_per_sample: u16,
}

unsafe fn parse_wave_format(fmt_ptr: *const XAudio2WaveFormatEx) -> Result<ParsedWaveFormat, i32> {
    if !is_valid_ptr(fmt_ptr) {
        return Err(E_POINTER);
    }
    let fmt = ptr::read_unaligned(fmt_ptr);
    let tag = fmt.w_format_tag;
    let channels = u32::from(fmt.n_channels);
    let sample_rate = fmt.n_samples_per_sec;
    let bits = fmt.w_bits_per_sample;
    let block_align = usize::from(fmt.n_block_align);
    let cb_size = fmt.cb_size;

    if channels == 0 || channels > XAUDIO2_MAX_AUDIO_CHANNELS {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    if !(XAUDIO2_MIN_SAMPLE_RATE..=XAUDIO2_MAX_SAMPLE_RATE).contains(&sample_rate) {
        return Err(XAUDIO2_E_INVALID_CALL);
    }

    let bytes_per_sample = match bits {
        8 => 1usize,
        16 => 2usize,
        24 => 3usize,
        32 => 4usize,
        _ => return Err(XAUDIO2_E_INVALID_CALL),
    };
    let expected_align = (channels as usize)
        .checked_mul(bytes_per_sample)
        .ok_or(XAUDIO2_E_INVALID_CALL)?;
    if block_align == 0 || block_align != expected_align {
        return Err(XAUDIO2_E_INVALID_CALL);
    }

    let encoding = match tag {
        WAVE_FORMAT_PCM => match bits {
            8 => SampleEncoding::PcmU8,
            16 => SampleEncoding::PcmI16,
            24 => SampleEncoding::PcmI24,
            32 => SampleEncoding::PcmI32,
            _ => return Err(XAUDIO2_E_INVALID_CALL),
        },
        WAVE_FORMAT_IEEE_FLOAT => {
            if bits != 32 {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            SampleEncoding::Float32
        }
        WAVE_FORMAT_EXTENSIBLE => {
            if cb_size < 22 {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            let ext_ptr = fmt_ptr.cast::<XAudio2WaveFormatExtensible>();
            let ext = ptr::read_unaligned(ext_ptr);
            let sub_format = ext.sub_format;
            if sub_format == KSDATAFORMAT_SUBTYPE_PCM {
                match bits {
                    8 => SampleEncoding::PcmU8,
                    16 => SampleEncoding::PcmI16,
                    24 => SampleEncoding::PcmI24,
                    32 => SampleEncoding::PcmI32,
                    _ => return Err(XAUDIO2_E_INVALID_CALL),
                }
            } else if sub_format == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                if bits != 32 {
                    return Err(XAUDIO2_E_INVALID_CALL);
                }
                SampleEncoding::Float32
            } else {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
        }
        _ => return Err(XAUDIO2_E_INVALID_CALL),
    };

    Ok(ParsedWaveFormat {
        encoding,
        channels,
        sample_rate,
        block_align,
        bits_per_sample: bits,
    })
}

#[inline]
fn decode_sample(data: &[u8], fmt: ParsedWaveFormat, frame: usize, ch: usize) -> f32 {
    let bps = usize::from(fmt.bits_per_sample / 8);
    let offset = match frame
        .checked_mul(fmt.block_align)
        .and_then(|o| o.checked_add(ch.saturating_mul(bps)))
    {
        Some(o) => o,
        None => return 0.0,
    };
    if offset + bps > data.len() {
        return 0.0;
    }
    match fmt.encoding {
        SampleEncoding::PcmU8 => (f32::from(data[offset]) - 128.0) / 128.0,
        SampleEncoding::PcmI16 => {
            let v = i16::from_le_bytes([data[offset], data[offset + 1]]);
            f32::from(v) / 32_768.0
        }
        SampleEncoding::PcmI24 => {
            let raw = i32::from(data[offset])
                | (i32::from(data[offset + 1]) << 8)
                | (i32::from(data[offset + 2]) << 16);
            let signed = (raw << 8) >> 8;
            (signed as f32) / 8_388_608.0
        }
        SampleEncoding::PcmI32 => {
            let v = i32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]);
            (v as f32) / 2_147_483_648.0
        }
        SampleEncoding::Float32 => {
            let v = f32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]);
            sanitize_sample(v)
        }
    }
}

// ---- Trapezoidal state-variable biquad filter (unconditionally stable) ----

#[derive(Debug, Clone, Copy, Default)]
struct BiquadChannelState {
    ic1eq: f32,
    ic2eq: f32,
    lp1p: f32,
}

impl BiquadChannelState {
    #[inline]
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.lp1p = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, params: &XAudio2FilterParameters) -> f32 {
        let v0 = sanitize_sample(input);
        match params.filter_type {
            XAUDIO2_FILTER_LOW_PASS_ONE_POLE => {
                let f = params.frequency.clamp(0.0, 1.0);
                self.lp1p += f * (v0 - self.lp1p);
                if self.lp1p.abs() < 1e-20 || !self.lp1p.is_finite() {
                    self.lp1p = 0.0;
                }
                self.lp1p
            }
            XAUDIO2_FILTER_HIGH_PASS_ONE_POLE => {
                let f = params.frequency.clamp(0.0, 1.0);
                self.lp1p += f * (v0 - self.lp1p);
                if self.lp1p.abs() < 1e-20 || !self.lp1p.is_finite() {
                    self.lp1p = 0.0;
                }
                v0 - self.lp1p
            }
            _ => {
                let sin_half = (params.frequency * 0.5).clamp(0.0, 0.9999);
                let g = sin_half.asin().tan().clamp(0.0, 100.0);
                let k = params.one_over_q.clamp(1e-4, 2.0);
                let a1 = 1.0 / (1.0 + g * (g + k));
                let a2 = g * a1;
                let a3 = g * a2;

                let v3 = v0 - self.ic2eq;
                let v1 = a1 * self.ic1eq + a2 * v3;
                let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
                self.ic1eq = 2.0 * v1 - self.ic1eq;
                self.ic2eq = 2.0 * v2 - self.ic2eq;

                if self.ic1eq.abs() < 1e-20 || !self.ic1eq.is_finite() {
                    self.ic1eq = 0.0;
                }
                if self.ic2eq.abs() < 1e-20 || !self.ic2eq.is_finite() {
                    self.ic2eq = 0.0;
                }

                let out = match params.filter_type {
                    XAUDIO2_FILTER_LOW_PASS => v2,
                    XAUDIO2_FILTER_BAND_PASS => v1,
                    XAUDIO2_FILTER_HIGH_PASS => v0 - k * v1 - v2,
                    XAUDIO2_FILTER_NOTCH => v0 - k * v1,
                    _ => v0,
                };
                sanitize_sample(out)
            }
        }
    }
}

// ---- Voice & engine internal state ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceKind {
    Source,
    Submix,
    Mastering,
}

#[derive(Debug, Clone)]
struct EffectSlot {
    enabled: bool,
    params: Vec<u8>,
}

#[derive(Debug, Clone)]
struct SendRoute {
    dest_id: u64,
    use_filter: bool,
    filter_params: XAudio2FilterParameters,
    filter_state: Vec<BiquadChannelState>,
    output_matrix: Vec<f32>,
    matrix_src_ch: usize,
    matrix_dst_ch: usize,
}

struct QueuedBuffer {
    data: Vec<u8>,
    format: ParsedWaveFormat,
    flags: u32,
    play_end: usize,
    loop_begin: usize,
    loop_end: usize,
    loops_remaining: u32,
    p_context: usize,
    frame_pos: f64,
    started_notified: bool,
    total_frames_played_in_buf: f64,
}

struct VoiceState {
    kind: VoiceKind,
    creation_flags: u32,
    active_flags: u32,
    channels: u32,
    sample_rate: u32,
    processing_stage: u32,
    volume: f32,
    channel_volumes: Vec<f32>,
    filter_params: XAudio2FilterParameters,
    filter_state: Vec<BiquadChannelState>,
    effects: Vec<EffectSlot>,
    sends: Vec<SendRoute>,
    use_default_master_send: bool,
    // Source-voice specific fields:
    format: Option<ParsedWaveFormat>,
    max_frequency_ratio: f32,
    frequency_ratio: f32,
    started: bool,
    callback_ptr: usize,
    buffers: VecDeque<QueuedBuffer>,
    samples_played: u64,
    samples_played_frac: f64,
    // Scratch mix accumulator for submix/mastering voices:
    mix_accum: Vec<f32>,
}

impl VoiceState {
    fn new_common(
        kind: VoiceKind,
        creation_flags: u32,
        channels: u32,
        sample_rate: u32,
        processing_stage: u32,
    ) -> Self {
        let ch = channels as usize;
        Self {
            kind,
            creation_flags,
            active_flags: 0,
            channels,
            sample_rate,
            processing_stage,
            volume: 1.0,
            channel_volumes: vec![1.0; ch],
            filter_params: XAudio2FilterParameters::default(),
            filter_state: vec![BiquadChannelState::default(); ch],
            effects: Vec::new(),
            sends: Vec::new(),
            use_default_master_send: kind != VoiceKind::Mastering,
            format: None,
            max_frequency_ratio: XAUDIO2_DEFAULT_FREQ_RATIO,
            frequency_ratio: 1.0,
            started: false,
            callback_ptr: 0,
            buffers: VecDeque::new(),
            samples_played: 0,
            samples_played_frac: 0.0,
            mix_accum: Vec::new(),
        }
    }

    fn effective_gain_for_channel(&self, ch: usize) -> f32 {
        let cv = self.channel_volumes.get(ch).copied().unwrap_or(1.0);
        self.volume * cv
    }

    fn reset_filter_state(&mut self) {
        for s in &mut self.filter_state {
            s.reset();
        }
    }
}

enum DeferredOp {
    SetVolume {
        voice_id: u64,
        volume: f32,
    },
    SetChannelVolumes {
        voice_id: u64,
        volumes: Vec<f32>,
    },
    SetOutputMatrix {
        voice_id: u64,
        dest_id: Option<u64>,
        src_ch: usize,
        dst_ch: usize,
        matrix: Vec<f32>,
    },
    SetFilterParameters {
        voice_id: u64,
        params: XAudio2FilterParameters,
    },
    SetOutputFilterParameters {
        voice_id: u64,
        dest_id: Option<u64>,
        params: XAudio2FilterParameters,
    },
    SetEffectEnabled {
        voice_id: u64,
        index: usize,
        enabled: bool,
    },
    SetEffectParameters {
        voice_id: u64,
        index: usize,
        params: Vec<u8>,
    },
    Start {
        voice_id: u64,
    },
    Stop {
        voice_id: u64,
    },
    ExitLoop {
        voice_id: u64,
    },
    SetFrequencyRatio {
        voice_id: u64,
        ratio: f32,
    },
}

enum PendingVoiceEvent {
    BufferStart(usize),
    LoopEnd(usize),
    BufferEnd(usize),
    StreamEnd,
}

struct CallbackBatch {
    callback_ptr: usize,
    events: Vec<PendingVoiceEvent>,
}

struct EngineState {
    running: bool,
    next_voice_id: u64,
    mastering_voice_id: Option<u64>,
    voices: BTreeMap<u64, VoiceState>,
    engine_callbacks: Vec<usize>,
    pending_ops: Vec<(u32, DeferredOp)>,
    debug_config: XAudio2DebugConfiguration,
    perf_data: XAudio2PerformanceData,
    owned_buffer_bytes: usize,
}

impl EngineState {
    fn new() -> Self {
        Self {
            running: true,
            next_voice_id: 1,
            mastering_voice_id: None,
            voices: BTreeMap::new(),
            engine_callbacks: Vec::new(),
            pending_ops: Vec::new(),
            debug_config: XAudio2DebugConfiguration::default(),
            perf_data: XAudio2PerformanceData {
                current_latency_in_samples: DEFAULT_QUANTUM_FRAMES,
                ..XAudio2PerformanceData::default()
            },
            owned_buffer_bytes: 0,
        }
    }

    fn push_pending_op(&mut self, operation_set: u32, op: DeferredOp) -> i32 {
        if self.pending_ops.len() >= XAUDIO2_MAX_PENDING_OPS {
            return E_OUTOFMEMORY;
        }
        self.pending_ops.push((operation_set, op));
        S_OK
    }

    fn alloc_voice_id(&mut self) -> u64 {
        let id = self.next_voice_id;
        self.next_voice_id = self.next_voice_id.saturating_add(1);
        id
    }

    fn apply_op(&mut self, op: DeferredOp) {
        match op {
            DeferredOp::SetVolume { voice_id, volume } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    v.volume = volume;
                }
            }
            DeferredOp::SetChannelVolumes { voice_id, volumes } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    v.channel_volumes = volumes;
                }
            }
            DeferredOp::SetOutputMatrix {
                voice_id,
                dest_id,
                src_ch,
                dst_ch,
                matrix,
            } => {
                let resolved = dest_id.or(self.mastering_voice_id);
                if let Some(target_id) = resolved {
                    self.ensure_default_send(voice_id, target_id);
                    if let Some(v) = self.voices.get_mut(&voice_id) {
                        if let Some(send) = v.sends.iter_mut().find(|s| s.dest_id == target_id) {
                            send.output_matrix = matrix;
                            send.matrix_src_ch = src_ch;
                            send.matrix_dst_ch = dst_ch;
                        }
                    }
                }
            }
            DeferredOp::SetFilterParameters { voice_id, params } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    v.filter_params = params;
                }
            }
            DeferredOp::SetOutputFilterParameters {
                voice_id,
                dest_id,
                params,
            } => {
                let resolved = dest_id.or(self.mastering_voice_id);
                if let Some(target_id) = resolved {
                    self.ensure_default_send(voice_id, target_id);
                    if let Some(v) = self.voices.get_mut(&voice_id) {
                        if let Some(send) = v.sends.iter_mut().find(|s| s.dest_id == target_id) {
                            send.filter_params = params;
                        }
                    }
                }
            }
            DeferredOp::SetEffectEnabled {
                voice_id,
                index,
                enabled,
            } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    if let Some(slot) = v.effects.get_mut(index) {
                        slot.enabled = enabled;
                    }
                }
            }
            DeferredOp::SetEffectParameters {
                voice_id,
                index,
                params,
            } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    if let Some(slot) = v.effects.get_mut(index) {
                        slot.params = params;
                    }
                }
            }
            DeferredOp::Start { voice_id } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    if v.kind == VoiceKind::Source {
                        v.started = true;
                        v.active_flags = 1;
                    }
                }
            }
            DeferredOp::Stop { voice_id } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    if v.kind == VoiceKind::Source {
                        v.started = false;
                        v.active_flags = 0;
                    }
                }
            }
            DeferredOp::ExitLoop { voice_id } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    if let Some(buf) = v.buffers.front_mut() {
                        buf.loops_remaining = 0;
                    }
                }
            }
            DeferredOp::SetFrequencyRatio { voice_id, ratio } => {
                if let Some(v) = self.voices.get_mut(&voice_id) {
                    v.frequency_ratio = ratio;
                }
            }
        }
    }

    fn ensure_default_send(&mut self, voice_id: u64, dest_id: u64) {
        let Some(dst_ch) = self.voices.get(&dest_id).map(|v| v.channels as usize) else {
            return;
        };
        let Some(v) = self.voices.get_mut(&voice_id) else {
            return;
        };
        if v.sends.is_empty() && v.use_default_master_send {
            let src_ch = v.channels as usize;
            v.sends.push(SendRoute {
                dest_id,
                use_filter: false,
                filter_params: XAudio2FilterParameters::default(),
                filter_state: vec![BiquadChannelState::default(); dst_ch],
                output_matrix: default_output_matrix(src_ch, dst_ch),
                matrix_src_ch: src_ch,
                matrix_dst_ch: dst_ch,
            });
        }
    }

    fn would_create_send_cycle(&self, src_id: u64, sends: &[SendRoute]) -> bool {
        let mut stack: Vec<u64> = sends.iter().map(|s| s.dest_id).collect();
        let mut visited: Vec<u64> = Vec::new();
        while let Some(curr) = stack.pop() {
            if curr == src_id {
                return true;
            }
            if visited.contains(&curr) {
                continue;
            }
            visited.push(curr);
            if let Some(v) = self.voices.get(&curr) {
                for s in &v.sends {
                    if !visited.contains(&s.dest_id) {
                        stack.push(s.dest_id);
                    }
                }
            }
        }
        false
    }

    fn effective_sends(&self, voice: &VoiceState) -> Vec<SendRoute> {
        if !voice.sends.is_empty() {
            return voice.sends.clone();
        }
        if voice.use_default_master_send {
            if let Some(master_id) = self.mastering_voice_id {
                if let Some(master) = self.voices.get(&master_id) {
                    let src_ch = voice.channels as usize;
                    let dst_ch = master.channels as usize;
                    return vec![SendRoute {
                        dest_id: master_id,
                        use_filter: false,
                        filter_params: XAudio2FilterParameters::default(),
                        filter_state: vec![BiquadChannelState::default(); dst_ch],
                        output_matrix: default_output_matrix(src_ch, dst_ch),
                        matrix_src_ch: src_ch,
                        matrix_dst_ch: dst_ch,
                    }];
                }
            }
        }
        Vec::new()
    }

    fn update_perf_data(&mut self) {
        let mut active_src = 0u32;
        let mut total_src = 0u32;
        let mut active_sub = 0u32;
        let mut active_resamp = 0u32;
        let mut active_matrix = 0u32;
        let master_sr = self
            .mastering_voice_id
            .and_then(|id| self.voices.get(&id))
            .map_or(DEFAULT_MASTERING_SAMPLE_RATE, |m| m.sample_rate);
        let master_ch = self
            .mastering_voice_id
            .and_then(|id| self.voices.get(&id))
            .map_or(DEFAULT_MASTERING_CHANNELS, |m| m.channels);

        for v in self.voices.values() {
            match v.kind {
                VoiceKind::Source => {
                    total_src = total_src.saturating_add(1);
                    if v.started && !v.buffers.is_empty() {
                        active_src = active_src.saturating_add(1);
                        if v.sample_rate != master_sr
                            || (v.frequency_ratio - 1.0).abs() > f32::EPSILON
                        {
                            active_resamp = active_resamp.saturating_add(1);
                        }
                        if v.channels != master_ch || !v.sends.is_empty() {
                            active_matrix = active_matrix.saturating_add(1);
                        }
                    }
                }
                VoiceKind::Submix => {
                    active_sub = active_sub.saturating_add(1);
                    if v.sample_rate != master_sr {
                        active_resamp = active_resamp.saturating_add(1);
                    }
                }
                VoiceKind::Mastering => {}
            }
        }

        self.perf_data.active_source_voice_count = active_src;
        self.perf_data.total_source_voice_count = total_src;
        self.perf_data.active_submix_voice_count = active_sub;
        self.perf_data.active_resampler_count = active_resamp;
        self.perf_data.active_matrix_mix_count = active_matrix;
        self.perf_data.memory_usage_in_bytes =
            self.owned_buffer_bytes.min(u32::MAX as usize) as u32;
        self.perf_data.current_latency_in_samples = DEFAULT_QUANTUM_FRAMES;
    }

    fn mix_into(&mut self, out_interleaved: &mut [f32]) -> (usize, Vec<CallbackBatch>) {
        let Some(master_id) = self.mastering_voice_id else {
            return (0, Vec::new());
        };
        let Some((master_ch, master_sr)) = self
            .voices
            .get(&master_id)
            .map(|m| (m.channels as usize, m.sample_rate))
        else {
            return (0, Vec::new());
        };
        if !self.running || master_ch == 0 || master_sr == 0 {
            return (0, Vec::new());
        }
        let frames = out_interleaved.len() / master_ch;
        if frames == 0 {
            return (0, Vec::new());
        }
        let total_samples = frames * master_ch;
        out_interleaved[..total_samples].fill(0.0);

        // Prepare zeroed accumulation buffers for submix + mastering voices.
        // Each submix accumulates at its own input sample rate; source voices
        // render at the mastering rate (see `route_buffer` for per-send SRC).
        let mut submix_order: Vec<(u32, u64, usize)> = Vec::new();
        let mut source_order: Vec<u64> = Vec::new();
        for (&id, v) in &mut self.voices {
            match v.kind {
                VoiceKind::Source => {
                    if v.started && !v.buffers.is_empty() {
                        source_order.push(id);
                    }
                }
                VoiceKind::Submix => {
                    let sub_frames = resampled_frame_count(frames, v.sample_rate, master_sr);
                    let len = sub_frames.saturating_mul(v.channels as usize);
                    v.mix_accum.resize(len, 0.0);
                    v.mix_accum.fill(0.0);
                    submix_order.push((v.processing_stage, id, sub_frames));
                }
                VoiceKind::Mastering => {
                    let len = frames.saturating_mul(v.channels as usize);
                    v.mix_accum.resize(len, 0.0);
                    v.mix_accum.fill(0.0);
                }
            }
        }
        submix_order.sort_unstable();

        let mut callbacks: Vec<CallbackBatch> = Vec::new();

        // Step 1: render every active source voice and route into its destinations.
        for src_id in source_order {
            let Some((
                src_ch,
                src_sr,
                freq_ratio,
                use_filter,
                filter_params,
                vol,
                ch_vols,
                sends,
                cb_ptr,
            )) = self.voices.get(&src_id).map(|v| {
                (
                    v.channels as usize,
                    v.sample_rate,
                    v.frequency_ratio,
                    (v.creation_flags & XAUDIO2_VOICE_USEFILTER) != 0,
                    v.filter_params,
                    v.volume,
                    v.channel_volumes.clone(),
                    self.effective_sends(v),
                    v.callback_ptr,
                )
            })
            else {
                continue;
            };
            if src_ch == 0 || src_sr == 0 || !freq_ratio.is_finite() || freq_ratio <= 0.0 {
                continue;
            }
            let step = (f64::from(src_sr) * f64::from(freq_ratio)) / f64::from(master_sr);
            if !step.is_finite() || step <= 0.0 {
                continue;
            }
            let Some(rendered_len) = frames.checked_mul(src_ch) else {
                continue;
            };
            let mut rendered = vec![0.0f32; rendered_len];
            let mut events: Vec<PendingVoiceEvent> = Vec::new();

            if let Some(src) = self.voices.get_mut(&src_id) {
                let mut frame_idx = 0usize;
                while frame_idx < frames {
                    let Some(front) = src.buffers.front_mut() else {
                        break;
                    };
                    if !front.started_notified {
                        front.started_notified = true;
                        events.push(PendingVoiceEvent::BufferStart(front.p_context));
                    }
                    if front.data.is_empty() || front.play_end == 0 {
                        let finished = src.buffers.pop_front().expect("checked front");
                        self.owned_buffer_bytes =
                            self.owned_buffer_bytes.saturating_sub(finished.data.len());
                        events.push(PendingVoiceEvent::BufferEnd(finished.p_context));
                        if (finished.flags & XAUDIO2_END_OF_STREAM) != 0 {
                            events.push(PendingVoiceEvent::StreamEnd);
                        }
                        continue;
                    }

                    let mut pos = front.frame_pos;
                    let loop_active =
                        front.loops_remaining > 0 && front.loop_end > front.loop_begin;
                    let bound = if loop_active {
                        front.loop_end as f64
                    } else {
                        front.play_end as f64
                    };

                    if pos < bound {
                        let f0 = pos.floor() as usize;
                        let frac = (pos - (f0 as f64)) as f32;
                        let f1 = if loop_active && f0 + 1 >= front.loop_end {
                            front.loop_begin
                        } else {
                            (f0 + 1).min(front.play_end.saturating_sub(1))
                        };

                        for c in 0..src_ch {
                            let s0 = decode_sample(&front.data, front.format, f0, c);
                            let s1 = decode_sample(&front.data, front.format, f1, c);
                            let mut sample = s0 + (s1 - s0) * frac;
                            if use_filter {
                                if let Some(fs) = src.filter_state.get_mut(c) {
                                    sample = fs.process(sample, &filter_params);
                                }
                            }
                            let gain = vol * ch_vols.get(c).copied().unwrap_or(1.0);
                            rendered[frame_idx * src_ch + c] = sanitize_sample(sample * gain);
                        }

                        pos += step;
                        front.frame_pos = pos;
                        let advance_clamped = if pos > bound {
                            step - (pos - bound)
                        } else {
                            step
                        };
                        let delta = advance_clamped.max(0.0);
                        front.total_frames_played_in_buf += delta;
                        src.samples_played_frac += delta;
                        let whole = src.samples_played_frac.floor() as u64;
                        if whole > 0 {
                            src.samples_played = src.samples_played.saturating_add(whole);
                            src.samples_played_frac -= whole as f64;
                        }
                        frame_idx += 1;
                    }

                    if pos >= bound {
                        if loop_active {
                            let overshoot = (pos - bound).max(0.0);
                            let loop_len = (front.loop_end - front.loop_begin) as f64;
                            front.frame_pos = (front.loop_begin as f64) + (overshoot % loop_len);
                            if front.loops_remaining != XAUDIO2_LOOP_INFINITE {
                                front.loops_remaining = front.loops_remaining.saturating_sub(1);
                            }
                            events.push(PendingVoiceEvent::LoopEnd(front.p_context));
                        } else {
                            let finished = src.buffers.pop_front().expect("checked front");
                            self.owned_buffer_bytes =
                                self.owned_buffer_bytes.saturating_sub(finished.data.len());
                            events.push(PendingVoiceEvent::BufferEnd(finished.p_context));
                            if (finished.flags & XAUDIO2_END_OF_STREAM) != 0 {
                                events.push(PendingVoiceEvent::StreamEnd);
                            }
                        }
                    }
                }
            }

            if cb_ptr != 0 && !events.is_empty() {
                callbacks.push(CallbackBatch {
                    callback_ptr: cb_ptr,
                    events,
                });
            }

            self.route_buffer(src_id, &rendered, src_ch, frames, master_sr, &sends);
        }

        // Step 2: process submix voices in ascending ProcessingStage order.
        for (_stage, sub_id, sub_frames) in submix_order {
            let Some((sub_sr, sub_ch, use_filter, filter_params, vol, ch_vols, mut buf)) =
                self.voices.get_mut(&sub_id).map(|v| {
                    let b = std::mem::take(&mut v.mix_accum);
                    (
                        v.sample_rate,
                        v.channels as usize,
                        (v.creation_flags & XAUDIO2_VOICE_USEFILTER) != 0,
                        v.filter_params,
                        v.volume,
                        v.channel_volumes.clone(),
                        b,
                    )
                })
            else {
                continue;
            };
            let sends = self
                .voices
                .get(&sub_id)
                .map(|v| self.effective_sends(v))
                .unwrap_or_default();

            if sub_ch == 0 {
                continue;
            }
            if let Some(sub) = self.voices.get_mut(&sub_id) {
                for f in 0..sub_frames {
                    for c in 0..sub_ch {
                        let idx = f * sub_ch + c;
                        let mut sample = buf.get(idx).copied().unwrap_or(0.0);
                        if use_filter {
                            if let Some(fs) = sub.filter_state.get_mut(c) {
                                sample = fs.process(sample, &filter_params);
                            }
                        }
                        let gain = vol * ch_vols.get(c).copied().unwrap_or(1.0);
                        buf[idx] = sanitize_sample(sample * gain);
                    }
                }
            }
            self.route_buffer(sub_id, &buf, sub_ch, sub_frames, sub_sr, &sends);
            if let Some(sub) = self.voices.get_mut(&sub_id) {
                buf.fill(0.0);
                sub.mix_accum = buf;
            }
        }

        // Step 3: apply mastering gain and write clamped interleaved f32 output.
        if let Some(master) = self.voices.get(&master_id) {
            for f in 0..frames {
                for c in 0..master_ch {
                    let idx = f * master_ch + c;
                    let sample = master.mix_accum.get(idx).copied().unwrap_or(0.0);
                    let gain = master.effective_gain_for_channel(c);
                    out_interleaved[idx] = clamp_output_sample(sample * gain);
                }
            }
        }

        self.update_perf_data();
        (frames, callbacks)
    }

    fn route_buffer(
        &mut self,
        src_id: u64,
        src_buf: &[f32],
        src_ch: usize,
        src_frames: usize,
        src_sr: u32,
        sends: &[SendRoute],
    ) {
        for (send_idx, send) in sends.iter().enumerate() {
            let dest_id = send.dest_id;
            let Some((dst_ch, dst_sr)) = self
                .voices
                .get(&dest_id)
                .map(|v| (v.channels as usize, v.sample_rate))
            else {
                continue;
            };
            if dst_ch == 0 || dst_sr == 0 || src_sr == 0 || src_ch == 0 || src_frames == 0 {
                continue;
            }
            let resampled = if dst_sr == src_sr {
                None
            } else {
                Some(resample_frames(src_buf, src_ch, src_frames, src_sr, dst_sr))
            };
            let src_converted: &[f32] = resampled.as_deref().unwrap_or(src_buf);
            let frames =
                resampled_frame_count(src_frames, dst_sr, src_sr).min(src_converted.len() / src_ch);
            if frames == 0 {
                continue;
            }
            let Some(tmp_len) = frames.checked_mul(dst_ch) else {
                continue;
            };
            let mut tmp = vec![0.0f32; tmp_len];
            let m_src = send.matrix_src_ch;
            let m_dst = send.matrix_dst_ch;
            let use_custom =
                m_src == src_ch && m_dst == dst_ch && send.output_matrix.len() == m_src * m_dst;
            let fallback;
            let matrix: &[f32] = if use_custom {
                &send.output_matrix
            } else {
                fallback = default_output_matrix(src_ch, dst_ch);
                &fallback
            };

            for f in 0..frames {
                let s_base = f * src_ch;
                let d_base = f * dst_ch;
                for d in 0..dst_ch {
                    let mut acc = 0.0f32;
                    let row = d * src_ch;
                    for s in 0..src_ch {
                        acc += src_converted[s_base + s] * matrix[row + s];
                    }
                    tmp[d_base + d] = acc;
                }
            }

            if send.use_filter {
                if let Some(src_v) = self.voices.get_mut(&src_id) {
                    if let Some(real_send) = src_v.sends.get_mut(send_idx) {
                        if real_send.filter_state.len() != dst_ch {
                            real_send
                                .filter_state
                                .resize(dst_ch, BiquadChannelState::default());
                        }
                        let fp = real_send.filter_params;
                        for f in 0..frames {
                            let d_base = f * dst_ch;
                            for (d, fs) in real_send.filter_state.iter_mut().enumerate() {
                                tmp[d_base + d] = fs.process(tmp[d_base + d], &fp);
                            }
                        }
                    }
                }
            }

            if let Some(dst_v) = self.voices.get_mut(&dest_id) {
                let need = frames * dst_ch;
                if dst_v.mix_accum.len() < need {
                    dst_v.mix_accum.resize(need, 0.0);
                }
                for (dst_s, &val) in dst_v.mix_accum[..need].iter_mut().zip(tmp.iter()) {
                    *dst_s += val;
                }
            }
        }
    }
}

struct EngineInner {
    state: Mutex<EngineState>,
}

impl EngineInner {
    fn lock(&self) -> std::sync::MutexGuard<'_, EngineState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

// ---- COM object wrappers ----

#[repr(C)]
struct XAudio2ComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    inner: Arc<EngineInner>,
}

#[repr(C)]
struct VoiceComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
    kind: VoiceKind,
    voice_id: u64,
    inner: Arc<EngineInner>,
}

unsafe fn as_engine(this: *mut c_void) -> Option<&'static XAudio2ComObject> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let obj = &*(this.cast::<XAudio2ComObject>());
    if obj.magic != XAUDIO2_ENGINE_MAGIC {
        return None;
    }
    Some(obj)
}

unsafe fn as_voice(this: *mut c_void) -> Option<&'static VoiceComObject> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let obj = &*(this.cast::<VoiceComObject>());
    if obj.magic != XAUDIO2_VOICE_MAGIC {
        return None;
    }
    Some(obj)
}

unsafe fn read_send_list(
    p_send_list: *const XAudio2VoiceSends,
    src_ch: usize,
    src_engine: &Arc<EngineInner>,
    src_voice_id: Option<u64>,
    state: &EngineState,
) -> Result<(Vec<SendRoute>, bool), i32> {
    if p_send_list.is_null() {
        return Ok((Vec::new(), true));
    }
    if !is_valid_ptr(p_send_list) {
        return Err(E_POINTER);
    }
    let list = ptr::read_unaligned(p_send_list);
    let count = list.send_count as usize;
    if count > XAUDIO2_MAX_SEND_COUNT {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    if count == 0 {
        return Ok((Vec::new(), false));
    }
    if !is_valid_ptr(list.p_sends) {
        return Err(E_POINTER);
    }
    let src_submix_stage = src_voice_id
        .and_then(|id| state.voices.get(&id))
        .filter(|v| v.kind == VoiceKind::Submix)
        .map(|v| v.processing_stage);
    let mut routes = Vec::with_capacity(count);
    for i in 0..count {
        let desc = ptr::read_unaligned(list.p_sends.add(i));
        let Some(dst_obj) = as_voice(desc.p_output_voice) else {
            return Err(XAUDIO2_E_INVALID_CALL);
        };
        if !Arc::ptr_eq(&dst_obj.inner, src_engine) {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        if dst_obj.kind == VoiceKind::Source {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        if src_voice_id == Some(dst_obj.voice_id) {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        let Some(dst_state) = state.voices.get(&dst_obj.voice_id) else {
            return Err(XAUDIO2_E_INVALID_CALL);
        };
        if let Some(stage) = src_submix_stage {
            if dst_state.kind == VoiceKind::Submix && dst_state.processing_stage <= stage {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
        }
        let dst_ch = dst_state.channels as usize;
        routes.push(SendRoute {
            dest_id: dst_obj.voice_id,
            use_filter: (desc.flags & XAUDIO2_SEND_USEFILTER) != 0,
            filter_params: XAudio2FilterParameters::default(),
            filter_state: vec![BiquadChannelState::default(); dst_ch],
            output_matrix: default_output_matrix(src_ch, dst_ch),
            matrix_src_ch: src_ch,
            matrix_dst_ch: dst_ch,
        });
    }
    if let Some(src_id) = src_voice_id {
        if state.would_create_send_cycle(src_id, &routes) {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
    }
    Ok((routes, false))
}

unsafe fn read_effect_chain(p_chain: *const XAudio2EffectChain) -> Result<Vec<EffectSlot>, i32> {
    if p_chain.is_null() {
        return Ok(Vec::new());
    }
    if !is_valid_ptr(p_chain) {
        return Err(E_POINTER);
    }
    let chain = ptr::read_unaligned(p_chain);
    let count = chain.effect_count as usize;
    if count > XAUDIO2_MAX_EFFECT_COUNT {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if !is_valid_ptr(chain.p_effect_descriptors) {
        return Err(E_POINTER);
    }
    let mut slots = Vec::with_capacity(count);
    for i in 0..count {
        let desc = ptr::read_unaligned(chain.p_effect_descriptors.add(i));
        slots.push(EffectSlot {
            enabled: desc.initial_state != 0,
            params: Vec::new(),
        });
    }
    Ok(slots)
}

unsafe fn invoke_voice_cb_pass_start(cb_ptr: usize, bytes_required: u32) {
    if cb_ptr < MIN_VALID_GUEST_PTR {
        return;
    }
    let vtbl_ptr = *(cb_ptr as *const *const VoiceCallbackVtbl);
    if !is_valid_ptr(vtbl_ptr) {
        return;
    }
    ((*vtbl_ptr).on_voice_processing_pass_start)(cb_ptr as *mut c_void, bytes_required);
}

unsafe fn invoke_voice_cb_pass_end(cb_ptr: usize) {
    if cb_ptr < MIN_VALID_GUEST_PTR {
        return;
    }
    let vtbl_ptr = *(cb_ptr as *const *const VoiceCallbackVtbl);
    if !is_valid_ptr(vtbl_ptr) {
        return;
    }
    ((*vtbl_ptr).on_voice_processing_pass_end)(cb_ptr as *mut c_void);
}

unsafe fn invoke_voice_cb_events(batch: &CallbackBatch) {
    if batch.callback_ptr < MIN_VALID_GUEST_PTR {
        return;
    }
    let vtbl_ptr = *(batch.callback_ptr as *const *const VoiceCallbackVtbl);
    if !is_valid_ptr(vtbl_ptr) {
        return;
    }
    let cb = batch.callback_ptr as *mut c_void;
    let vtbl = &*vtbl_ptr;
    for ev in &batch.events {
        match *ev {
            PendingVoiceEvent::BufferStart(ctx) => (vtbl.on_buffer_start)(cb, ctx as *mut c_void),
            PendingVoiceEvent::LoopEnd(ctx) => (vtbl.on_loop_end)(cb, ctx as *mut c_void),
            PendingVoiceEvent::BufferEnd(ctx) => (vtbl.on_buffer_end)(cb, ctx as *mut c_void),
            PendingVoiceEvent::StreamEnd => (vtbl.on_stream_end)(cb),
        }
    }
}

unsafe fn invoke_engine_cb_pass_start(cb_ptr: usize) {
    if cb_ptr < MIN_VALID_GUEST_PTR {
        return;
    }
    let vtbl_ptr = *(cb_ptr as *const *const EngineCallbackVtbl);
    if !is_valid_ptr(vtbl_ptr) {
        return;
    }
    ((*vtbl_ptr).on_processing_pass_start)(cb_ptr as *mut c_void);
}

unsafe fn invoke_engine_cb_pass_end(cb_ptr: usize) {
    if cb_ptr < MIN_VALID_GUEST_PTR {
        return;
    }
    let vtbl_ptr = *(cb_ptr as *const *const EngineCallbackVtbl);
    if !is_valid_ptr(vtbl_ptr) {
        return;
    }
    ((*vtbl_ptr).on_processing_pass_end)(cb_ptr as *mut c_void);
}

// ---- IXAudio2 vtable (13 slots: IUnknown 0..2 + IXAudio2 3..12) ----

unsafe extern "win64" fn xa2_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    *ppv = ptr::null_mut();
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    let Some(iid) = read_guid_unaligned(riid) else {
        return E_POINTER;
    };
    if iid == IID_IUNKNOWN || iid == IID_IXAUDIO2 || iid == IID_IXAUDIO2_8 {
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
        *ppv = this;
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn xa2_add_ref(this: *mut c_void) -> u32 {
    let Some(obj) = as_engine(this) else {
        return 0;
    };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn xa2_release(this: *mut c_void) -> u32 {
    let Some(obj) = as_engine(this) else {
        return 0;
    };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unregister_engine(this as usize);
        let mut boxed = Box::from_raw(this.cast::<XAudio2ComObject>());
        boxed.magic = 0;
        drop(boxed);
        0
    } else {
        prev.saturating_sub(1)
    }
}

unsafe extern "win64" fn xa2_register_for_callbacks(
    this: *mut c_void,
    p_callback: *mut c_void,
) -> i32 {
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_mut_ptr(p_callback) {
        return E_POINTER;
    }
    let ptr_val = p_callback as usize;
    let mut g = obj.inner.lock();
    if !g.engine_callbacks.contains(&ptr_val) {
        if g.engine_callbacks.len() >= XAUDIO2_MAX_ENGINE_CALLBACKS {
            return E_OUTOFMEMORY;
        }
        g.engine_callbacks.push(ptr_val);
    }
    S_OK
}

unsafe extern "win64" fn xa2_unregister_for_callbacks(this: *mut c_void, p_callback: *mut c_void) {
    let Some(obj) = as_engine(this) else {
        return;
    };
    let ptr_val = p_callback as usize;
    let mut g = obj.inner.lock();
    g.engine_callbacks.retain(|&c| c != ptr_val);
}

unsafe extern "win64" fn xa2_create_source_voice(
    this: *mut c_void,
    pp_source_voice: *mut *mut c_void,
    p_source_format: *const XAudio2WaveFormatEx,
    flags: u32,
    max_frequency_ratio: f32,
    p_callback: *mut c_void,
    p_send_list: *const XAudio2VoiceSends,
    p_effect_chain: *const XAudio2EffectChain,
) -> i32 {
    if !is_valid_mut_ptr(pp_source_voice) {
        return E_POINTER;
    }
    *pp_source_voice = ptr::null_mut();
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    let parsed_fmt = match parse_wave_format(p_source_format) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    let max_ratio = if !(1.0..=XAUDIO2_MAX_FREQ_RATIO).contains(&max_frequency_ratio) {
        return XAUDIO2_E_INVALID_CALL;
    } else {
        max_frequency_ratio
    };
    let effects = match read_effect_chain(p_effect_chain) {
        Ok(e) => e,
        Err(hr) => return hr,
    };

    let mut g = obj.inner.lock();
    if g.voices.len() >= XAUDIO2_MAX_VOICES {
        return E_OUTOFMEMORY;
    }
    let (sends, use_default) = match read_send_list(
        p_send_list,
        parsed_fmt.channels as usize,
        &obj.inner,
        None,
        &g,
    ) {
        Ok(res) => res,
        Err(hr) => return hr,
    };

    let id = g.alloc_voice_id();
    let mut voice = VoiceState::new_common(
        VoiceKind::Source,
        flags,
        parsed_fmt.channels,
        parsed_fmt.sample_rate,
        0,
    );
    voice.format = Some(parsed_fmt);
    voice.max_frequency_ratio = max_ratio;
    voice.callback_ptr = if is_valid_mut_ptr(p_callback) {
        p_callback as usize
    } else {
        0
    };
    voice.effects = effects;
    voice.sends = sends;
    voice.use_default_master_send = use_default;
    g.voices.insert(id, voice);
    g.update_perf_data();
    drop(g);

    let com = Box::new(VoiceComObject {
        lp_vtbl: SOURCE_VOICE_VTBL.as_ptr(),
        magic: XAUDIO2_VOICE_MAGIC,
        kind: VoiceKind::Source,
        voice_id: id,
        inner: Arc::clone(&obj.inner),
    });
    *pp_source_voice = Box::into_raw(com).cast::<c_void>();
    S_OK
}

unsafe extern "win64" fn xa2_create_submix_voice(
    this: *mut c_void,
    pp_submix_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    flags: u32,
    processing_stage: u32,
    p_send_list: *const XAudio2VoiceSends,
    p_effect_chain: *const XAudio2EffectChain,
) -> i32 {
    if !is_valid_mut_ptr(pp_submix_voice) {
        return E_POINTER;
    }
    *pp_submix_voice = ptr::null_mut();
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    if input_channels == 0 || input_channels > XAUDIO2_MAX_AUDIO_CHANNELS {
        return XAUDIO2_E_INVALID_CALL;
    }
    if !(XAUDIO2_MIN_SAMPLE_RATE..=XAUDIO2_MAX_SAMPLE_RATE).contains(&input_sample_rate) {
        return XAUDIO2_E_INVALID_CALL;
    }
    if processing_stage >= XAUDIO2_MAX_PROCESSING_STAGES {
        return XAUDIO2_E_INVALID_CALL;
    }
    let effects = match read_effect_chain(p_effect_chain) {
        Ok(e) => e,
        Err(hr) => return hr,
    };

    let mut g = obj.inner.lock();
    if g.voices.len() >= XAUDIO2_MAX_VOICES {
        return E_OUTOFMEMORY;
    }
    let (sends, use_default) =
        match read_send_list(p_send_list, input_channels as usize, &obj.inner, None, &g) {
            Ok(res) => res,
            Err(hr) => return hr,
        };

    let id = g.alloc_voice_id();
    let mut voice = VoiceState::new_common(
        VoiceKind::Submix,
        flags,
        input_channels,
        input_sample_rate,
        processing_stage,
    );
    voice.effects = effects;
    voice.sends = sends;
    voice.use_default_master_send = use_default;
    g.voices.insert(id, voice);
    g.update_perf_data();
    drop(g);

    let com = Box::new(VoiceComObject {
        lp_vtbl: SUBMIX_VOICE_VTBL.as_ptr(),
        magic: XAUDIO2_VOICE_MAGIC,
        kind: VoiceKind::Submix,
        voice_id: id,
        inner: Arc::clone(&obj.inner),
    });
    *pp_submix_voice = Box::into_raw(com).cast::<c_void>();
    S_OK
}

unsafe extern "win64" fn xa2_create_mastering_voice(
    this: *mut c_void,
    pp_mastering_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    flags: u32,
    _sz_device_id: *const u16,
    p_effect_chain: *const XAudio2EffectChain,
    _stream_category: u32,
) -> i32 {
    if !is_valid_mut_ptr(pp_mastering_voice) {
        return E_POINTER;
    }
    *pp_mastering_voice = ptr::null_mut();
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    let channels = if input_channels == XAUDIO2_DEFAULT_CHANNELS {
        DEFAULT_MASTERING_CHANNELS
    } else {
        input_channels
    };
    let sample_rate = if input_sample_rate == XAUDIO2_DEFAULT_SAMPLERATE {
        DEFAULT_MASTERING_SAMPLE_RATE
    } else {
        input_sample_rate
    };
    if channels == 0 || channels > XAUDIO2_MAX_AUDIO_CHANNELS {
        return XAUDIO2_E_INVALID_CALL;
    }
    if !(XAUDIO2_MIN_SAMPLE_RATE..=XAUDIO2_MAX_SAMPLE_RATE).contains(&sample_rate) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let effects = match read_effect_chain(p_effect_chain) {
        Ok(e) => e,
        Err(hr) => return hr,
    };

    let mut g = obj.inner.lock();
    if g.mastering_voice_id.is_some() {
        return XAUDIO2_E_INVALID_CALL;
    }
    let id = g.alloc_voice_id();
    let mut voice = VoiceState::new_common(VoiceKind::Mastering, flags, channels, sample_rate, 0);
    voice.effects = effects;
    g.voices.insert(id, voice);
    g.mastering_voice_id = Some(id);
    g.update_perf_data();
    drop(g);

    let com = Box::new(VoiceComObject {
        lp_vtbl: MASTERING_VOICE_VTBL.as_ptr(),
        magic: XAUDIO2_VOICE_MAGIC,
        kind: VoiceKind::Mastering,
        voice_id: id,
        inner: Arc::clone(&obj.inner),
    });
    *pp_mastering_voice = Box::into_raw(com).cast::<c_void>();
    S_OK
}

unsafe extern "win64" fn xa2_start_engine(this: *mut c_void) -> i32 {
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    obj.inner.lock().running = true;
    S_OK
}

unsafe extern "win64" fn xa2_stop_engine(this: *mut c_void) {
    let Some(obj) = as_engine(this) else {
        return;
    };
    obj.inner.lock().running = false;
}

unsafe extern "win64" fn xa2_commit_changes(this: *mut c_void, operation_set: u32) -> i32 {
    let Some(obj) = as_engine(this) else {
        return E_INVALIDARG;
    };
    let mut g = obj.inner.lock();
    let to_apply: Vec<DeferredOp> = if operation_set == XAUDIO2_COMMIT_ALL {
        g.pending_ops.drain(..).map(|(_, op)| op).collect()
    } else {
        let mut matched = Vec::new();
        let mut remaining = Vec::with_capacity(g.pending_ops.len());
        for (set_id, op) in g.pending_ops.drain(..) {
            if set_id == operation_set {
                matched.push(op);
            } else {
                remaining.push((set_id, op));
            }
        }
        g.pending_ops = remaining;
        matched
    };
    for op in to_apply {
        g.apply_op(op);
    }
    g.update_perf_data();
    S_OK
}

unsafe extern "win64" fn xa2_get_performance_data(
    this: *mut c_void,
    p_perf_data: *mut XAudio2PerformanceData,
) {
    if !is_valid_mut_ptr(p_perf_data) {
        return;
    }
    let Some(obj) = as_engine(this) else {
        return;
    };
    let mut g = obj.inner.lock();
    g.update_perf_data();
    ptr::write_unaligned(p_perf_data, g.perf_data);
}

unsafe extern "win64" fn xa2_set_debug_configuration(
    this: *mut c_void,
    p_debug_config: *const XAudio2DebugConfiguration,
    _p_reserved: *mut c_void,
) {
    let Some(obj) = as_engine(this) else {
        return;
    };
    let cfg = if is_valid_ptr(p_debug_config) {
        ptr::read_unaligned(p_debug_config)
    } else {
        XAudio2DebugConfiguration::default()
    };
    obj.inner.lock().debug_config = cfg;
}

static XAUDIO2_VTBL: SyncVtbl<13> = SyncVtbl([
    xa2_query_interface as *const c_void,
    xa2_add_ref as *const c_void,
    xa2_release as *const c_void,
    xa2_register_for_callbacks as *const c_void,
    xa2_unregister_for_callbacks as *const c_void,
    xa2_create_source_voice as *const c_void,
    xa2_create_submix_voice as *const c_void,
    xa2_create_mastering_voice as *const c_void,
    xa2_start_engine as *const c_void,
    xa2_stop_engine as *const c_void,
    xa2_commit_changes as *const c_void,
    xa2_get_performance_data as *const c_void,
    xa2_set_debug_configuration as *const c_void,
]);

// ---- IXAudio2Voice vtable methods (19 slots: 0..18, NO IUnknown) ----

unsafe extern "win64" fn voice_get_voice_details(
    this: *mut c_void,
    p_details: *mut XAudio2VoiceDetails,
) {
    if !is_valid_mut_ptr(p_details) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        return;
    };
    let g = obj.inner.lock();
    let details = g
        .voices
        .get(&obj.voice_id)
        .map_or_else(XAudio2VoiceDetails::default, |v| XAudio2VoiceDetails {
            creation_flags: v.creation_flags,
            active_flags: v.active_flags,
            input_channels: v.channels,
            input_sample_rate: v.sample_rate,
        });
    ptr::write_unaligned(p_details, details);
}

unsafe extern "win64" fn voice_set_output_voices(
    this: *mut c_void,
    p_send_list: *const XAudio2VoiceSends,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind == VoiceKind::Mastering {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    let Some(src_ch) = g.voices.get(&obj.voice_id).map(|v| v.channels as usize) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    let (sends, use_default) =
        match read_send_list(p_send_list, src_ch, &obj.inner, Some(obj.voice_id), &g) {
            Ok(res) => res,
            Err(hr) => return hr,
        };
    if let Some(v) = g.voices.get_mut(&obj.voice_id) {
        v.sends = sends;
        v.use_default_master_send = use_default;
    }
    S_OK
}

unsafe extern "win64" fn voice_set_effect_chain(
    this: *mut c_void,
    p_effect_chain: *const XAudio2EffectChain,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    let effects = match read_effect_chain(p_effect_chain) {
        Ok(e) => e,
        Err(hr) => return hr,
    };
    let mut g = obj.inner.lock();
    g.pending_ops.retain(|(_, op)| {
        !matches!(
            op,
            DeferredOp::SetEffectEnabled { voice_id, .. }
                | DeferredOp::SetEffectParameters { voice_id, .. }
                if *voice_id == obj.voice_id
        )
    });
    if let Some(v) = g.voices.get_mut(&obj.voice_id) {
        v.effects = effects;
        S_OK
    } else {
        XAUDIO2_E_INVALID_CALL
    }
}

unsafe extern "win64" fn voice_enable_effect(
    this: *mut c_void,
    effect_index: u32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    let idx = effect_index as usize;
    let mut g = obj.inner.lock();
    let valid = g
        .voices
        .get(&obj.voice_id)
        .is_some_and(|v| idx < v.effects.len());
    if !valid {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::SetEffectEnabled {
        voice_id: obj.voice_id,
        index: idx,
        enabled: true,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_disable_effect(
    this: *mut c_void,
    effect_index: u32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    let idx = effect_index as usize;
    let mut g = obj.inner.lock();
    let valid = g
        .voices
        .get(&obj.voice_id)
        .is_some_and(|v| idx < v.effects.len());
    if !valid {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::SetEffectEnabled {
        voice_id: obj.voice_id,
        index: idx,
        enabled: false,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_effect_state(
    this: *mut c_void,
    effect_index: u32,
    p_enabled: *mut i32,
) {
    if !is_valid_mut_ptr(p_enabled) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        ptr::write_unaligned(p_enabled, 0);
        return;
    };
    let g = obj.inner.lock();
    let enabled = g
        .voices
        .get(&obj.voice_id)
        .and_then(|v| v.effects.get(effect_index as usize))
        .is_some_and(|e| e.enabled);
    ptr::write_unaligned(p_enabled, i32::from(enabled));
}

unsafe extern "win64" fn voice_set_effect_parameters(
    this: *mut c_void,
    effect_index: u32,
    p_parameters: *const c_void,
    parameters_byte_size: u32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    let size = parameters_byte_size as usize;
    if size > XAUDIO2_MAX_EFFECT_PARAM_BYTES {
        return XAUDIO2_E_INVALID_CALL;
    }
    if size > 0 && !is_valid_ptr(p_parameters) {
        return E_POINTER;
    }
    let idx = effect_index as usize;
    let params = if size > 0 {
        std::slice::from_raw_parts(p_parameters.cast::<u8>(), size).to_vec()
    } else {
        Vec::new()
    };
    let mut g = obj.inner.lock();
    let valid = g
        .voices
        .get(&obj.voice_id)
        .is_some_and(|v| idx < v.effects.len());
    if !valid {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::SetEffectParameters {
        voice_id: obj.voice_id,
        index: idx,
        params,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_effect_parameters(
    this: *mut c_void,
    effect_index: u32,
    p_parameters: *mut c_void,
    parameters_byte_size: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    let size = parameters_byte_size as usize;
    if size > 0 && !is_valid_mut_ptr(p_parameters) {
        return E_POINTER;
    }
    let g = obj.inner.lock();
    let Some(slot) = g
        .voices
        .get(&obj.voice_id)
        .and_then(|v| v.effects.get(effect_index as usize))
    else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if slot.params.len() > size {
        return E_INVALIDARG;
    }
    if !slot.params.is_empty() {
        ptr::copy_nonoverlapping(
            slot.params.as_ptr(),
            p_parameters.cast::<u8>(),
            slot.params.len(),
        );
    }
    S_OK
}

unsafe extern "win64" fn voice_set_filter_parameters(
    this: *mut c_void,
    p_parameters: *const XAudio2FilterParameters,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_parameters) {
        return E_POINTER;
    }
    let params = ptr::read_unaligned(p_parameters);
    if !validate_filter_params(&params) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if (v.creation_flags & XAUDIO2_VOICE_USEFILTER) == 0 {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::SetFilterParameters {
        voice_id: obj.voice_id,
        params,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_filter_parameters(
    this: *mut c_void,
    p_parameters: *mut XAudio2FilterParameters,
) {
    if !is_valid_mut_ptr(p_parameters) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        return;
    };
    let g = obj.inner.lock();
    let fp = g
        .voices
        .get(&obj.voice_id)
        .map_or_else(XAudio2FilterParameters::default, |v| v.filter_params);
    ptr::write_unaligned(p_parameters, fp);
}

unsafe extern "win64" fn voice_set_output_filter_parameters(
    this: *mut c_void,
    p_dest_voice: *mut c_void,
    p_parameters: *const XAudio2FilterParameters,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_parameters) {
        return E_POINTER;
    }
    let params = ptr::read_unaligned(p_parameters);
    if !validate_filter_params(&params) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let dest_id = if p_dest_voice.is_null() {
        None
    } else {
        let Some(dst) = as_voice(p_dest_voice) else {
            return XAUDIO2_E_INVALID_CALL;
        };
        if !Arc::ptr_eq(&dst.inner, &obj.inner) || dst.kind == VoiceKind::Source {
            return XAUDIO2_E_INVALID_CALL;
        }
        Some(dst.voice_id)
    };
    let mut g = obj.inner.lock();
    let op = DeferredOp::SetOutputFilterParameters {
        voice_id: obj.voice_id,
        dest_id,
        params,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_output_filter_parameters(
    this: *mut c_void,
    p_dest_voice: *mut c_void,
    p_parameters: *mut XAudio2FilterParameters,
) {
    if !is_valid_mut_ptr(p_parameters) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        return;
    };
    let dest_id = if p_dest_voice.is_null() {
        None
    } else {
        as_voice(p_dest_voice)
            .filter(|d| Arc::ptr_eq(&d.inner, &obj.inner))
            .map(|d| d.voice_id)
    };
    let g = obj.inner.lock();
    let target = dest_id.or(g.mastering_voice_id);
    let fp = g
        .voices
        .get(&obj.voice_id)
        .and_then(|v| target.and_then(|tid| v.sends.iter().find(|s| s.dest_id == tid)))
        .map_or_else(XAudio2FilterParameters::default, |s| s.filter_params);
    ptr::write_unaligned(p_parameters, fp);
}

unsafe extern "win64" fn voice_set_volume(
    this: *mut c_void,
    volume: f32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if !volume.is_finite() || volume.abs() > XAUDIO2_MAX_VOLUME_LEVEL {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    if !g.voices.contains_key(&obj.voice_id) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::SetVolume {
        voice_id: obj.voice_id,
        volume,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_volume(this: *mut c_void, p_volume: *mut f32) {
    if !is_valid_mut_ptr(p_volume) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        ptr::write_unaligned(p_volume, 0.0);
        return;
    };
    let g = obj.inner.lock();
    ptr::write_unaligned(
        p_volume,
        g.voices.get(&obj.voice_id).map_or(0.0, |v| v.volume),
    );
}

unsafe extern "win64" fn voice_set_channel_volumes(
    this: *mut c_void,
    channels: u32,
    p_volumes: *const f32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_volumes) {
        return E_POINTER;
    }
    let mut g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if channels != v.channels {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut vols = Vec::with_capacity(channels as usize);
    for i in 0..(channels as usize) {
        let val = ptr::read_unaligned(p_volumes.add(i));
        if !val.is_finite() || val.abs() > XAUDIO2_MAX_VOLUME_LEVEL {
            return XAUDIO2_E_INVALID_CALL;
        }
        vols.push(val);
    }
    let op = DeferredOp::SetChannelVolumes {
        voice_id: obj.voice_id,
        volumes: vols,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_channel_volumes(
    this: *mut c_void,
    channels: u32,
    p_volumes: *mut f32,
) {
    if !is_valid_mut_ptr(p_volumes) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        return;
    };
    let g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return;
    };
    let count = (channels as usize).min(v.channel_volumes.len());
    for (i, &vol) in v.channel_volumes.iter().enumerate().take(count) {
        ptr::write_unaligned(p_volumes.add(i), vol);
    }
}

unsafe extern "win64" fn voice_set_output_matrix(
    this: *mut c_void,
    p_dest_voice: *mut c_void,
    source_channels: u32,
    destination_channels: u32,
    p_level_matrix: *const f32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind == VoiceKind::Mastering {
        return XAUDIO2_E_INVALID_CALL;
    }
    if !is_valid_ptr(p_level_matrix) {
        return E_POINTER;
    }
    let src_ch = source_channels as usize;
    let dst_ch = destination_channels as usize;
    let Some(len) = src_ch.checked_mul(dst_ch) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if len == 0
        || src_ch > XAUDIO2_MAX_AUDIO_CHANNELS as usize
        || dst_ch > XAUDIO2_MAX_AUDIO_CHANNELS as usize
    {
        return XAUDIO2_E_INVALID_CALL;
    }
    let dest_id = if p_dest_voice.is_null() {
        None
    } else {
        let Some(dst) = as_voice(p_dest_voice) else {
            return XAUDIO2_E_INVALID_CALL;
        };
        if !Arc::ptr_eq(&dst.inner, &obj.inner) || dst.kind == VoiceKind::Source {
            return XAUDIO2_E_INVALID_CALL;
        }
        Some(dst.voice_id)
    };
    let mut matrix = Vec::with_capacity(len);
    for i in 0..len {
        let val = ptr::read_unaligned(p_level_matrix.add(i));
        if !val.is_finite() || val.abs() > XAUDIO2_MAX_VOLUME_LEVEL {
            return XAUDIO2_E_INVALID_CALL;
        }
        matrix.push(val);
    }

    let mut g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if src_ch != v.channels as usize {
        return XAUDIO2_E_INVALID_CALL;
    }
    let resolved = dest_id.or(g.mastering_voice_id);
    if let Some(tid) = resolved {
        let Some(dst_v) = g.voices.get(&tid) else {
            return XAUDIO2_E_INVALID_CALL;
        };
        if dst_ch != dst_v.channels as usize {
            return XAUDIO2_E_INVALID_CALL;
        }
    } else {
        return XAUDIO2_E_INVALID_CALL;
    }

    let op = DeferredOp::SetOutputMatrix {
        voice_id: obj.voice_id,
        dest_id,
        src_ch,
        dst_ch,
        matrix,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn voice_get_output_matrix(
    this: *mut c_void,
    p_dest_voice: *mut c_void,
    source_channels: u32,
    destination_channels: u32,
    p_level_matrix: *mut f32,
) {
    if !is_valid_mut_ptr(p_level_matrix) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        return;
    };
    let src_ch = source_channels as usize;
    let dst_ch = destination_channels as usize;
    if src_ch == 0
        || dst_ch == 0
        || src_ch > XAUDIO2_MAX_AUDIO_CHANNELS as usize
        || dst_ch > XAUDIO2_MAX_AUDIO_CHANNELS as usize
    {
        return;
    }
    let Some(len) = src_ch.checked_mul(dst_ch) else {
        return;
    };
    let dest_id = if p_dest_voice.is_null() {
        None
    } else {
        as_voice(p_dest_voice)
            .filter(|d| Arc::ptr_eq(&d.inner, &obj.inner))
            .map(|d| d.voice_id)
    };
    let g = obj.inner.lock();
    let target = dest_id.or(g.mastering_voice_id);
    let mat = g
        .voices
        .get(&obj.voice_id)
        .and_then(|v| target.and_then(|tid| v.sends.iter().find(|s| s.dest_id == tid)))
        .filter(|s| s.output_matrix.len() == len)
        .map_or_else(
            || default_output_matrix(src_ch, dst_ch),
            |s| s.output_matrix.clone(),
        );
    for (i, &val) in mat.iter().take(len).enumerate() {
        ptr::write_unaligned(p_level_matrix.add(i), val);
    }
}

unsafe extern "win64" fn voice_destroy_voice(this: *mut c_void) {
    let Some(obj) = as_voice(this) else {
        return;
    };
    let voice_id = obj.voice_id;
    let kind = obj.kind;
    let inner = Arc::clone(&obj.inner);
    {
        let mut g = inner.lock();
        if let Some(removed) = g.voices.remove(&voice_id) {
            for b in removed.buffers {
                g.owned_buffer_bytes = g.owned_buffer_bytes.saturating_sub(b.data.len());
            }
        }
        if kind == VoiceKind::Mastering && g.mastering_voice_id == Some(voice_id) {
            g.mastering_voice_id = None;
        }
        for v in g.voices.values_mut() {
            v.sends.retain(|s| s.dest_id != voice_id);
        }
        g.update_perf_data();
    }
    let mut boxed = Box::from_raw(this.cast::<VoiceComObject>());
    boxed.magic = 0;
    drop(boxed);
}

// ---- IXAudio2SourceVoice extra methods (slots 19..28) ----

unsafe extern "win64" fn src_start(this: *mut c_void, _flags: u32, operation_set: u32) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    if !g.voices.contains_key(&obj.voice_id) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::Start {
        voice_id: obj.voice_id,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
    } else {
        let hr = g.push_pending_op(operation_set, op);
        if hr != S_OK {
            return hr;
        }
    }
    g.update_perf_data();
    S_OK
}

unsafe extern "win64" fn src_stop(this: *mut c_void, _flags: u32, operation_set: u32) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    if !g.voices.contains_key(&obj.voice_id) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::Stop {
        voice_id: obj.voice_id,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
    } else {
        let hr = g.push_pending_op(operation_set, op);
        if hr != S_OK {
            return hr;
        }
    }
    g.update_perf_data();
    S_OK
}

unsafe extern "win64" fn src_submit_source_buffer(
    this: *mut c_void,
    p_buffer: *const XAudio2Buffer,
    _p_buffer_wma: *const XAudio2BufferWma,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    if !is_valid_ptr(p_buffer) {
        return E_POINTER;
    }
    let buf = ptr::read_unaligned(p_buffer);
    let audio_bytes = buf.audio_bytes as usize;
    if audio_bytes > XAUDIO2_MAX_OWNED_BUFFER_BYTES {
        return XAUDIO2_E_INVALID_CALL;
    }
    let is_eos = (buf.flags & XAUDIO2_END_OF_STREAM) != 0;
    if audio_bytes == 0 && !is_eos {
        return E_INVALIDARG;
    }
    if audio_bytes > 0 && !is_valid_ptr(buf.p_audio_data) {
        return E_POINTER;
    }

    let mut g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if v.buffers.len() >= XAUDIO2_MAX_QUEUED_BUFFERS {
        return XAUDIO2_E_INVALID_CALL;
    }
    let Some(fmt) = v.format else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if audio_bytes % fmt.block_align != 0 {
        return XAUDIO2_E_INVALID_CALL;
    }
    let total_frames = audio_bytes / fmt.block_align;
    let play_begin = buf.play_begin as usize;
    let play_end = if total_frames == 0 {
        0
    } else {
        if play_begin >= total_frames {
            return XAUDIO2_E_INVALID_CALL;
        }
        let play_len = if buf.play_length == 0 {
            total_frames - play_begin
        } else {
            buf.play_length as usize
        };
        match play_begin.checked_add(play_len) {
            Some(end) if end <= total_frames => end,
            _ => return XAUDIO2_E_INVALID_CALL,
        }
    };

    let loop_count = buf.loop_count;
    let (loop_begin, loop_end) = if loop_count > 0 && total_frames > 0 {
        if loop_count > XAUDIO2_MAX_LOOP_COUNT && loop_count != XAUDIO2_LOOP_INFINITE {
            return XAUDIO2_E_INVALID_CALL;
        }
        let lb = buf.loop_begin as usize;
        if lb >= total_frames {
            return XAUDIO2_E_INVALID_CALL;
        }
        let ll = if buf.loop_length == 0 {
            play_end.saturating_sub(lb)
        } else {
            buf.loop_length as usize
        };
        if ll == 0 {
            return XAUDIO2_E_INVALID_CALL;
        }
        match lb.checked_add(ll) {
            Some(end) if end <= total_frames && end <= play_end && end > play_begin => (lb, end),
            _ => return XAUDIO2_E_INVALID_CALL,
        }
    } else {
        (0, 0)
    };

    let data = if audio_bytes > 0 {
        std::slice::from_raw_parts(buf.p_audio_data, audio_bytes).to_vec()
    } else {
        Vec::new()
    };

    let owned_len = data.len();
    if let Some(v) = g.voices.get_mut(&obj.voice_id) {
        v.buffers.push_back(QueuedBuffer {
            data,
            format: fmt,
            flags: buf.flags,
            play_end,
            loop_begin,
            loop_end,
            loops_remaining: loop_count,
            p_context: buf.p_context as usize,
            frame_pos: play_begin as f64,
            started_notified: false,
            total_frames_played_in_buf: 0.0,
        });
    }
    g.owned_buffer_bytes = g.owned_buffer_bytes.saturating_add(owned_len);
    g.update_perf_data();
    S_OK
}

unsafe extern "win64" fn src_flush_source_buffers(this: *mut c_void) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    let mut freed = 0usize;
    if let Some(v) = g.voices.get_mut(&obj.voice_id) {
        for b in v.buffers.drain(..) {
            freed = freed.saturating_add(b.data.len());
        }
        v.reset_filter_state();
    } else {
        return XAUDIO2_E_INVALID_CALL;
    }
    g.owned_buffer_bytes = g.owned_buffer_bytes.saturating_sub(freed);
    g.update_perf_data();
    S_OK
}

unsafe extern "win64" fn src_discontinuity(this: *mut c_void) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    if let Some(v) = g.voices.get_mut(&obj.voice_id) {
        if let Some(last) = v.buffers.back_mut() {
            last.flags |= XAUDIO2_END_OF_STREAM;
        }
        S_OK
    } else {
        XAUDIO2_E_INVALID_CALL
    }
}

unsafe extern "win64" fn src_exit_loop(this: *mut c_void, operation_set: u32) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    if !g.voices.contains_key(&obj.voice_id) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::ExitLoop {
        voice_id: obj.voice_id,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn src_get_state(
    this: *mut c_void,
    p_voice_state: *mut XAudio2VoiceState,
    flags: u32,
) {
    if !is_valid_mut_ptr(p_voice_state) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        ptr::write_unaligned(p_voice_state, XAudio2VoiceState::default());
        return;
    };
    let g = obj.inner.lock();
    let state = g
        .voices
        .get(&obj.voice_id)
        .map_or_else(XAudio2VoiceState::default, |v| XAudio2VoiceState {
            p_current_buffer_context: v
                .buffers
                .front()
                .map_or(ptr::null_mut(), |b| b.p_context as *mut c_void),
            buffers_queued: v.buffers.len() as u32,
            samples_played: if (flags & XAUDIO2_VOICE_NOSAMPLESPLAYED) != 0 {
                0
            } else {
                v.samples_played
            },
        });
    ptr::write_unaligned(p_voice_state, state);
}

unsafe extern "win64" fn src_set_frequency_ratio(
    this: *mut c_void,
    ratio: f32,
    operation_set: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    if !ratio.is_finite() || ratio < XAUDIO2_MIN_FREQ_RATIO {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if ratio > v.max_frequency_ratio {
        return XAUDIO2_E_INVALID_CALL;
    }
    let op = DeferredOp::SetFrequencyRatio {
        voice_id: obj.voice_id,
        ratio,
    };
    if operation_set == XAUDIO2_COMMIT_NOW {
        g.apply_op(op);
        S_OK
    } else {
        g.push_pending_op(operation_set, op)
    }
}

unsafe extern "win64" fn src_get_frequency_ratio(this: *mut c_void, p_ratio: *mut f32) {
    if !is_valid_mut_ptr(p_ratio) {
        return;
    }
    let Some(obj) = as_voice(this) else {
        ptr::write_unaligned(p_ratio, 1.0);
        return;
    };
    let g = obj.inner.lock();
    ptr::write_unaligned(
        p_ratio,
        g.voices
            .get(&obj.voice_id)
            .map_or(1.0, |v| v.frequency_ratio),
    );
}

unsafe extern "win64" fn src_set_source_sample_rate(
    this: *mut c_void,
    new_source_sample_rate: u32,
) -> i32 {
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Source {
        return XAUDIO2_E_INVALID_CALL;
    }
    if !(XAUDIO2_MIN_SAMPLE_RATE..=XAUDIO2_MAX_SAMPLE_RATE).contains(&new_source_sample_rate) {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut g = obj.inner.lock();
    let Some(v) = g.voices.get_mut(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if !v.buffers.is_empty() {
        return XAUDIO2_E_INVALID_CALL;
    }
    v.sample_rate = new_source_sample_rate;
    if let Some(ref mut fmt) = v.format {
        fmt.sample_rate = new_source_sample_rate;
    }
    S_OK
}

// ---- IXAudio2MasteringVoice extra method (slot 19) ----

unsafe extern "win64" fn master_get_channel_mask(
    this: *mut c_void,
    p_channel_mask: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_channel_mask) {
        return E_POINTER;
    }
    let Some(obj) = as_voice(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != VoiceKind::Mastering {
        return XAUDIO2_E_INVALID_CALL;
    }
    let g = obj.inner.lock();
    let Some(v) = g.voices.get(&obj.voice_id) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    ptr::write_unaligned(p_channel_mask, default_channel_mask(v.channels));
    S_OK
}

static SUBMIX_VOICE_VTBL: SyncVtbl<19> = SyncVtbl([
    voice_get_voice_details as *const c_void,
    voice_set_output_voices as *const c_void,
    voice_set_effect_chain as *const c_void,
    voice_enable_effect as *const c_void,
    voice_disable_effect as *const c_void,
    voice_get_effect_state as *const c_void,
    voice_set_effect_parameters as *const c_void,
    voice_get_effect_parameters as *const c_void,
    voice_set_filter_parameters as *const c_void,
    voice_get_filter_parameters as *const c_void,
    voice_set_output_filter_parameters as *const c_void,
    voice_get_output_filter_parameters as *const c_void,
    voice_set_volume as *const c_void,
    voice_get_volume as *const c_void,
    voice_set_channel_volumes as *const c_void,
    voice_get_channel_volumes as *const c_void,
    voice_set_output_matrix as *const c_void,
    voice_get_output_matrix as *const c_void,
    voice_destroy_voice as *const c_void,
]);

static MASTERING_VOICE_VTBL: SyncVtbl<20> = SyncVtbl([
    voice_get_voice_details as *const c_void,
    voice_set_output_voices as *const c_void,
    voice_set_effect_chain as *const c_void,
    voice_enable_effect as *const c_void,
    voice_disable_effect as *const c_void,
    voice_get_effect_state as *const c_void,
    voice_set_effect_parameters as *const c_void,
    voice_get_effect_parameters as *const c_void,
    voice_set_filter_parameters as *const c_void,
    voice_get_filter_parameters as *const c_void,
    voice_set_output_filter_parameters as *const c_void,
    voice_get_output_filter_parameters as *const c_void,
    voice_set_volume as *const c_void,
    voice_get_volume as *const c_void,
    voice_set_channel_volumes as *const c_void,
    voice_get_channel_volumes as *const c_void,
    voice_set_output_matrix as *const c_void,
    voice_get_output_matrix as *const c_void,
    voice_destroy_voice as *const c_void,
    master_get_channel_mask as *const c_void,
]);

static SOURCE_VOICE_VTBL: SyncVtbl<29> = SyncVtbl([
    voice_get_voice_details as *const c_void,
    voice_set_output_voices as *const c_void,
    voice_set_effect_chain as *const c_void,
    voice_enable_effect as *const c_void,
    voice_disable_effect as *const c_void,
    voice_get_effect_state as *const c_void,
    voice_set_effect_parameters as *const c_void,
    voice_get_effect_parameters as *const c_void,
    voice_set_filter_parameters as *const c_void,
    voice_get_filter_parameters as *const c_void,
    voice_set_output_filter_parameters as *const c_void,
    voice_get_output_filter_parameters as *const c_void,
    voice_set_volume as *const c_void,
    voice_get_volume as *const c_void,
    voice_set_channel_volumes as *const c_void,
    voice_get_channel_volumes as *const c_void,
    voice_set_output_matrix as *const c_void,
    voice_get_output_matrix as *const c_void,
    voice_destroy_voice as *const c_void,
    src_start as *const c_void,
    src_stop as *const c_void,
    src_submit_source_buffer as *const c_void,
    src_flush_source_buffers as *const c_void,
    src_discontinuity as *const c_void,
    src_exit_loop as *const c_void,
    src_get_state as *const c_void,
    src_set_frequency_ratio as *const c_void,
    src_get_frequency_ratio as *const c_void,
    src_set_source_sample_rate as *const c_void,
]);

// ---- Public DLL entry points & offline pull helper ----

fn live_engines() -> &'static Mutex<BTreeMap<usize, Arc<EngineInner>>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<usize, Arc<EngineInner>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn register_engine(ptr_key: usize, inner: Arc<EngineInner>) {
    live_engines()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr_key, inner);
}

fn unregister_engine(ptr_key: usize) {
    live_engines()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&ptr_key);
}

fn lookup_engine(ptr_key: usize) -> Option<Arc<EngineInner>> {
    if ptr_key < MIN_VALID_GUEST_PTR {
        return None;
    }
    live_engines()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&ptr_key)
        .cloned()
}

/// Creates a new `IXAudio2` COM engine (`xaudio2_9.dll` / `xaudio2_8.dll`).
///
/// # Safety
/// `pp_xaudio2` must be a valid writable pointer to a `*mut c_void`.
#[no_mangle]
pub unsafe extern "win64" fn hle_xaudio2_create(
    pp_xaudio2: *mut *mut c_void,
    _flags: u32,
    _xaudio2_processor: u32,
) -> i32 {
    if !is_valid_mut_ptr(pp_xaudio2) {
        return E_POINTER;
    }
    *pp_xaudio2 = ptr::null_mut();
    let inner = Arc::new(EngineInner {
        state: Mutex::new(EngineState::new()),
    });
    let com = Box::new(XAudio2ComObject {
        lp_vtbl: XAUDIO2_VTBL.as_ptr(),
        magic: XAUDIO2_ENGINE_MAGIC,
        ref_count: AtomicU32::new(1),
        inner: Arc::clone(&inner),
    });
    let raw = Box::into_raw(com).cast::<c_void>();
    if raw.is_null() {
        return E_OUTOFMEMORY;
    }
    register_engine(raw as usize, Arc::clone(&inner));
    live::start(&inner, raw as usize);
    *pp_xaudio2 = raw;
    S_OK
}

/// Thin wrapper matching `XAudio2CreateWithVersionInfo` (Windows 10+ SDK).
///
/// # Safety
/// `pp_xaudio2` must be a valid writable pointer to a `*mut c_void`.
#[no_mangle]
pub unsafe extern "win64" fn hle_xaudio2_create_with_version_info(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    xaudio2_processor: u32,
    _ntddi_version: u32,
) -> i32 {
    hle_xaudio2_create(pp_xaudio2, flags, xaudio2_processor)
}

/// Honest stub for `CreateAudioReverb` (no built-in reverb APO yet).
///
/// # Safety
/// If non-null, `pp_apo` must be writable.
#[no_mangle]
pub unsafe extern "win64" fn hle_create_audio_reverb(pp_apo: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(pp_apo) {
        *pp_apo = ptr::null_mut();
    }
    E_NOTIMPL
}

/// Honest stub for `CreateAudioVolumeMeter` (no built-in volume meter APO yet).
///
/// # Safety
/// If non-null, `pp_apo` must be writable.
#[no_mangle]
pub unsafe extern "win64" fn hle_create_audio_volume_meter(pp_apo: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(pp_apo) {
        *pp_apo = ptr::null_mut();
    }
    E_NOTIMPL
}

// ---- X3DAudio (`x3daudio.h` / `xaudio2_9.dll` / `x3daudio1_7.dll`) ----

pub const X3DAUDIO_HANDLE_BYTESIZE: usize = 20;
pub const X3DAUDIO_SPEED_OF_SOUND: f32 = 343.5;

pub const X3DAUDIO_CALCULATE_MATRIX: u32 = 0x0000_0001;
pub const X3DAUDIO_CALCULATE_DELAY: u32 = 0x0000_0002;
pub const X3DAUDIO_CALCULATE_LPF_DIRECT: u32 = 0x0000_0004;
pub const X3DAUDIO_CALCULATE_LPF_REVERB: u32 = 0x0000_0008;
pub const X3DAUDIO_CALCULATE_REVERB: u32 = 0x0000_0010;
pub const X3DAUDIO_CALCULATE_DOPPLER: u32 = 0x0000_0020;
pub const X3DAUDIO_CALCULATE_EMITTER_ANGLE: u32 = 0x0000_0040;
pub const X3DAUDIO_CALCULATE_ZEROCENTER: u32 = 0x0001_0000;
pub const X3DAUDIO_CALCULATE_REDIRECT_TO_LFE: u32 = 0x0002_0000;

const SPEAKER_FRONT_LEFT: u32 = 0x0000_0001;
const SPEAKER_FRONT_RIGHT: u32 = 0x0000_0002;
const SPEAKER_FRONT_CENTER: u32 = 0x0000_0004;
const SPEAKER_LOW_FREQUENCY: u32 = 0x0000_0008;
const SPEAKER_BACK_LEFT: u32 = 0x0000_0010;
const SPEAKER_BACK_RIGHT: u32 = 0x0000_0020;
const SPEAKER_FRONT_LEFT_OF_CENTER: u32 = 0x0000_0040;
const SPEAKER_FRONT_RIGHT_OF_CENTER: u32 = 0x0000_0080;
const SPEAKER_BACK_CENTER: u32 = 0x0000_0100;
const SPEAKER_SIDE_LEFT: u32 = 0x0000_0200;
const SPEAKER_SIDE_RIGHT: u32 = 0x0000_0400;

const X3DAUDIO_HANDLE_MAGIC: u32 = 0x4433_4C41; // "AL3D"
const X3DAUDIO_MAX_CURVE_POINTS: usize = 256;

/// Packed `X3DAUDIO_VECTOR` (12 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct X3DAudioVector {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Packed `X3DAUDIO_DISTANCE_CURVE_POINT` (8 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct X3DAudioDistanceCurvePoint {
    pub distance: f32,
    pub dsp_setting: f32,
}

/// Packed `X3DAUDIO_DISTANCE_CURVE` (12 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct X3DAudioDistanceCurve {
    pub p_points: *const X3DAudioDistanceCurvePoint,
    pub point_count: u32,
}

/// Packed `X3DAUDIO_CONE` (32 bytes).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct X3DAudioCone {
    pub inner_angle: f32,
    pub outer_angle: f32,
    pub inner_volume: f32,
    pub outer_volume: f32,
    pub inner_lpf: f32,
    pub outer_lpf: f32,
    pub inner_reverb: f32,
    pub outer_reverb: f32,
}

/// Packed `X3DAUDIO_LISTENER` (56 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct X3DAudioListener {
    pub orient_front: X3DAudioVector,
    pub orient_top: X3DAudioVector,
    pub position: X3DAudioVector,
    pub velocity: X3DAudioVector,
    pub p_cone: *const X3DAudioCone,
}

impl Default for X3DAudioListener {
    fn default() -> Self {
        Self {
            orient_front: X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            orient_top: X3DAudioVector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            position: X3DAudioVector::default(),
            velocity: X3DAudioVector::default(),
            p_cone: ptr::null(),
        }
    }
}

/// Packed `X3DAUDIO_EMITTER` (132 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct X3DAudioEmitter {
    pub p_cone: *const X3DAudioCone,
    pub orient_front: X3DAudioVector,
    pub orient_top: X3DAudioVector,
    pub position: X3DAudioVector,
    pub velocity: X3DAudioVector,
    pub inner_radius: f32,
    pub inner_radius_angle: f32,
    pub channel_count: u32,
    pub channel_radius: f32,
    pub p_channel_azimuths: *const f32,
    pub p_volume_curve: *const X3DAudioDistanceCurve,
    pub p_lfe_curve: *const X3DAudioDistanceCurve,
    pub p_lpf_direct_curve: *const X3DAudioDistanceCurve,
    pub p_lpf_reverb_curve: *const X3DAudioDistanceCurve,
    pub p_reverb_curve: *const X3DAudioDistanceCurve,
    pub curve_distance_scaler: f32,
    pub doppler_scaler: f32,
}

impl Default for X3DAudioEmitter {
    fn default() -> Self {
        Self {
            p_cone: ptr::null(),
            orient_front: X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            orient_top: X3DAudioVector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            position: X3DAudioVector::default(),
            velocity: X3DAudioVector::default(),
            inner_radius: 0.0,
            inner_radius_angle: 0.0,
            channel_count: 1,
            channel_radius: 0.0,
            p_channel_azimuths: ptr::null(),
            p_volume_curve: ptr::null(),
            p_lfe_curve: ptr::null(),
            p_lpf_direct_curve: ptr::null(),
            p_lpf_reverb_curve: ptr::null(),
            p_reverb_curve: ptr::null(),
            curve_distance_scaler: 1.0,
            doppler_scaler: 1.0,
        }
    }
}

/// Packed `X3DAUDIO_DSP_SETTINGS` (56 bytes on x64).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy)]
pub struct X3DAudioDspSettings {
    pub p_matrix_coefficients: *mut f32,
    pub p_delay_times: *mut f32,
    pub src_channel_count: u32,
    pub dst_channel_count: u32,
    pub lpf_direct_coefficient: f32,
    pub lpf_reverb_coefficient: f32,
    pub reverb_level: f32,
    pub doppler_factor: f32,
    pub emitter_to_listener_angle: f32,
    pub emitter_to_listener_distance: f32,
    pub emitter_velocity_component: f32,
    pub listener_velocity_component: f32,
}

impl Default for X3DAudioDspSettings {
    fn default() -> Self {
        Self {
            p_matrix_coefficients: ptr::null_mut(),
            p_delay_times: ptr::null_mut(),
            src_channel_count: 0,
            dst_channel_count: 0,
            lpf_direct_coefficient: 0.0,
            lpf_reverb_coefficient: 0.0,
            reverb_level: 0.0,
            doppler_factor: 1.0,
            emitter_to_listener_angle: 0.0,
            emitter_to_listener_distance: 0.0,
            emitter_velocity_component: 0.0,
            listener_velocity_component: 0.0,
        }
    }
}

#[inline]
fn vec3_sanitize(v: X3DAudioVector) -> [f32; 3] {
    [
        if v.x.is_finite() { v.x } else { 0.0 },
        if v.y.is_finite() { v.y } else { 0.0 },
        if v.z.is_finite() { v.z } else { 0.0 },
    ]
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_len(v: [f32; 3]) -> f32 {
    let l = vec3_dot(v, v).sqrt();
    if l.is_finite() {
        l
    } else {
        0.0
    }
}

#[inline]
fn vec3_normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = vec3_len(v);
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}

unsafe fn eval_distance_curve(
    curve_ptr: *const X3DAudioDistanceCurve,
    norm_dist: f32,
) -> Option<f32> {
    if !is_valid_ptr(curve_ptr) {
        return None;
    }
    let curve = ptr::read_unaligned(curve_ptr);
    let count = curve.point_count as usize;
    if count == 0 || count > X3DAUDIO_MAX_CURVE_POINTS || !is_valid_ptr(curve.p_points) {
        return None;
    }
    let d = norm_dist.clamp(0.0, 1.0);
    let p0 = ptr::read_unaligned(curve.p_points);
    if count == 1 || !p0.distance.is_finite() || d <= p0.distance {
        return Some(if p0.dsp_setting.is_finite() {
            p0.dsp_setting
        } else {
            1.0
        });
    }
    let mut prev = p0;
    for i in 1..count {
        let cur = ptr::read_unaligned(curve.p_points.add(i));
        if !cur.distance.is_finite() || !cur.dsp_setting.is_finite() {
            continue;
        }
        if d <= cur.distance {
            let span = cur.distance - prev.distance;
            let t = if span > 1e-6 {
                ((d - prev.distance) / span).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let prev_val = if prev.dsp_setting.is_finite() {
                prev.dsp_setting
            } else {
                1.0
            };
            return Some(prev_val + (cur.dsp_setting - prev_val) * t);
        }
        prev = cur;
    }
    Some(if prev.dsp_setting.is_finite() {
        prev.dsp_setting
    } else {
        0.0
    })
}

fn speaker_direction(mask_bit: u32) -> (f32, f32, bool, bool) {
    // Returns (x_right, z_front, is_center, is_lfe)
    match mask_bit {
        SPEAKER_FRONT_LEFT => (-0.7071_0677, 0.7071_0677, false, false),
        SPEAKER_FRONT_RIGHT => (0.7071_0677, 0.7071_0677, false, false),
        SPEAKER_FRONT_CENTER => (0.0, 1.0, true, false),
        SPEAKER_LOW_FREQUENCY => (0.0, 0.0, false, true),
        SPEAKER_BACK_LEFT => (-0.7071_0677, -0.7071_0677, false, false),
        SPEAKER_BACK_RIGHT => (0.7071_0677, -0.7071_0677, false, false),
        SPEAKER_FRONT_LEFT_OF_CENTER => (-0.3826_8343, 0.9238_795, false, false),
        SPEAKER_FRONT_RIGHT_OF_CENTER => (0.3826_8343, 0.9238_795, false, false),
        SPEAKER_BACK_CENTER => (0.0, -1.0, false, false),
        SPEAKER_SIDE_LEFT => (-1.0, 0.0, false, false),
        SPEAKER_SIDE_RIGHT => (1.0, 0.0, false, false),
        _ => (0.0, 1.0, false, false),
    }
}

/// Initializes an `X3DAUDIO_HANDLE` instance (`X3DAudioInitialize`).
///
/// # Safety
/// `instance` must point to at least `X3DAUDIO_HANDLE_BYTESIZE` (20) writable bytes.
#[no_mangle]
pub unsafe extern "win64" fn hle_x3daudio_initialize(
    speaker_channel_mask: u32,
    speed_of_sound: f32,
    instance: *mut u8,
) -> i32 {
    if !is_valid_mut_ptr(instance) {
        return E_POINTER;
    }
    if !speed_of_sound.is_finite() || speed_of_sound <= 0.0 {
        return E_INVALIDARG;
    }
    let mask = if speaker_channel_mask == 0 {
        SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
    } else {
        speaker_channel_mask
    };
    let mut handle = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
    handle[0..4].copy_from_slice(&X3DAUDIO_HANDLE_MAGIC.to_le_bytes());
    handle[4..8].copy_from_slice(&mask.to_le_bytes());
    handle[8..12].copy_from_slice(&speed_of_sound.to_le_bytes());
    handle[12..16].copy_from_slice(&mask.count_ones().to_le_bytes());
    handle[16..20].copy_from_slice(&1u32.to_le_bytes());
    ptr::copy_nonoverlapping(handle.as_ptr(), instance, X3DAUDIO_HANDLE_BYTESIZE);
    S_OK
}

/// Computes 3D audio DSP settings (`X3DAudioCalculate`).
///
/// Computes distance, inverse-distance (or custom curve) attenuation,
/// stereo/multichannel pan matrix coefficients, and Doppler shift factor
/// with full null and NaN safety.
///
/// # Safety
/// Non-null pointers must satisfy the Windows `x3daudio.h` struct contracts.
#[no_mangle]
pub unsafe extern "win64" fn hle_x3daudio_calculate(
    instance: *const u8,
    p_listener: *const X3DAudioListener,
    p_emitter: *const X3DAudioEmitter,
    flags: u32,
    p_dsp_settings: *mut X3DAudioDspSettings,
) {
    if !is_valid_ptr(instance)
        || !is_valid_ptr(p_listener)
        || !is_valid_ptr(p_emitter)
        || !is_valid_mut_ptr(p_dsp_settings)
    {
        return;
    }

    let mut handle = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
    ptr::copy_nonoverlapping(instance, handle.as_mut_ptr(), X3DAUDIO_HANDLE_BYTESIZE);
    let magic = u32::from_le_bytes([handle[0], handle[1], handle[2], handle[3]]);
    let (speaker_mask, speed_of_sound) = if magic == X3DAUDIO_HANDLE_MAGIC {
        let m = u32::from_le_bytes([handle[4], handle[5], handle[6], handle[7]]);
        let s = f32::from_le_bytes([handle[8], handle[9], handle[10], handle[11]]);
        (
            if m == 0 {
                SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
            } else {
                m
            },
            if s.is_finite() && s > 0.0 {
                s
            } else {
                X3DAUDIO_SPEED_OF_SOUND
            },
        )
    } else {
        (
            SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT,
            X3DAUDIO_SPEED_OF_SOUND,
        )
    };

    let listener = ptr::read_unaligned(p_listener);
    let emitter = ptr::read_unaligned(p_emitter);
    let mut dsp = ptr::read_unaligned(p_dsp_settings);

    let l_pos = vec3_sanitize(listener.position);
    let e_pos = vec3_sanitize(emitter.position);
    let l_vel = vec3_sanitize(listener.velocity);
    let e_vel = vec3_sanitize(emitter.velocity);

    let front = vec3_normalize_or(vec3_sanitize(listener.orient_front), [0.0, 0.0, 1.0]);
    let up = vec3_normalize_or(vec3_sanitize(listener.orient_top), [0.0, 1.0, 0.0]);
    // Left-handed basis (+X right, +Y up, +Z forward) matching X3DAudio specification.
    let right = vec3_normalize_or(vec3_cross(up, front), [1.0, 0.0, 0.0]);

    let to_emitter = [
        e_pos[0] - l_pos[0],
        e_pos[1] - l_pos[1],
        e_pos[2] - l_pos[2],
    ];
    let distance = vec3_len(to_emitter);
    let dir = if distance > 1e-6 {
        [
            to_emitter[0] / distance,
            to_emitter[1] / distance,
            to_emitter[2] / distance,
        ]
    } else {
        [0.0, 0.0, 0.0]
    };

    let inner_radius = if emitter.inner_radius.is_finite() && emitter.inner_radius > 0.0 {
        emitter.inner_radius
    } else {
        0.0
    };
    let scaler = if emitter.curve_distance_scaler.is_finite() && emitter.curve_distance_scaler > 0.0
    {
        emitter.curve_distance_scaler
    } else {
        1.0
    };

    let effective_dist = (distance - inner_radius).max(0.0);
    let norm_dist = distance / scaler;
    let eff_norm = effective_dist / scaler;
    let mut attenuation = eval_distance_curve(emitter.p_volume_curve, norm_dist)
        .unwrap_or(1.0 / (1.0 + eff_norm * eff_norm))
        .clamp(0.0, 4.0);
    let lfe_attenuation = eval_distance_curve(emitter.p_lfe_curve, norm_dist)
        .unwrap_or(attenuation)
        .clamp(0.0, 4.0);

    let e_front = vec3_normalize_or(vec3_sanitize(emitter.orient_front), [0.0, 0.0, 1.0]);
    let cos_angle = if distance > 1e-6 {
        vec3_dot(e_front, [-dir[0], -dir[1], -dir[2]]).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let emitter_angle = cos_angle.acos();

    let mut cone_lpf = 1.0f32;
    let mut cone_reverb = 1.0f32;
    if is_valid_ptr(emitter.p_cone) && distance > 1e-6 {
        let cone = ptr::read_unaligned(emitter.p_cone);
        let inner = if cone.inner_angle.is_finite() {
            cone.inner_angle.clamp(0.0, std::f32::consts::TAU) * 0.5
        } else {
            0.0
        };
        let outer = if cone.outer_angle.is_finite() {
            cone.outer_angle.clamp(inner * 2.0, std::f32::consts::TAU) * 0.5
        } else {
            std::f32::consts::PI
        };
        let t = if outer > inner + 1e-6 {
            ((emitter_angle - inner) / (outer - inner)).clamp(0.0, 1.0)
        } else if emitter_angle <= inner {
            0.0
        } else {
            1.0
        };
        let lerp_finite = |a: f32, b: f32, frac: f32, fallback: f32| -> f32 {
            let av = if a.is_finite() { a } else { fallback };
            let bv = if b.is_finite() { b } else { fallback };
            av + (bv - av) * frac
        };
        attenuation = (attenuation * lerp_finite(cone.inner_volume, cone.outer_volume, t, 1.0))
            .clamp(0.0, 4.0);
        cone_lpf = lerp_finite(cone.inner_lpf, cone.outer_lpf, t, 0.0).clamp(0.0, 1.0);
        cone_reverb = lerp_finite(cone.inner_reverb, cone.outer_reverb, t, 1.0).clamp(0.0, 4.0);
    }

    dsp.emitter_to_listener_distance = distance;

    if (flags & X3DAUDIO_CALCULATE_EMITTER_ANGLE) != 0 {
        dsp.emitter_to_listener_angle = emitter_angle;
    }

    if (flags & X3DAUDIO_CALCULATE_DOPPLER) != 0 {
        let e_comp = vec3_dot(e_vel, dir);
        let l_comp = vec3_dot(l_vel, dir);
        let doppler_scaler = if emitter.doppler_scaler.is_finite() && emitter.doppler_scaler >= 0.0
        {
            emitter.doppler_scaler
        } else {
            1.0
        };
        let min_speed = 0.01 * speed_of_sound;
        let denom = (speed_of_sound + e_comp * doppler_scaler).max(min_speed);
        let num = (speed_of_sound + l_comp * doppler_scaler).max(min_speed);
        let factor = num / denom;
        dsp.emitter_velocity_component = if e_comp.is_finite() { e_comp } else { 0.0 };
        dsp.listener_velocity_component = if l_comp.is_finite() { l_comp } else { 0.0 };
        dsp.doppler_factor = if factor.is_finite() {
            factor.clamp(0.01, 100.0)
        } else {
            1.0
        };
    }

    if (flags & X3DAUDIO_CALCULATE_LPF_DIRECT) != 0 {
        let base_lpf = eval_distance_curve(emitter.p_lpf_direct_curve, norm_dist)
            .unwrap_or_else(|| (1.0 - (eff_norm / 100.0).min(0.5)).clamp(0.0, 1.0));
        let lpf = (base_lpf * cone_lpf).clamp(0.0, 1.0);
        dsp.lpf_direct_coefficient = if lpf.is_finite() { lpf } else { 0.0 };
    }
    if (flags & X3DAUDIO_CALCULATE_LPF_REVERB) != 0 {
        let base_lpf_rev = eval_distance_curve(emitter.p_lpf_reverb_curve, norm_dist)
            .unwrap_or_else(|| (1.0 - (eff_norm / 150.0).min(0.5)).clamp(0.0, 1.0));
        let lpf_rev = base_lpf_rev.clamp(0.0, 1.0);
        dsp.lpf_reverb_coefficient = if lpf_rev.is_finite() { lpf_rev } else { 0.0 };
    }
    if (flags & X3DAUDIO_CALCULATE_REVERB) != 0 {
        let rev = eval_distance_curve(emitter.p_reverb_curve, norm_dist).unwrap_or(0.0);
        dsp.reverb_level = (rev * cone_reverb).clamp(0.0, 4.0);
    }

    let src_ch = dsp.src_channel_count as usize;
    let dst_ch = dsp.dst_channel_count as usize;

    let radius_blend = if inner_radius > 0.0 && distance < inner_radius {
        (distance / inner_radius).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let x = (vec3_dot(dir, right) * radius_blend).clamp(-1.0, 1.0);
    let y = (vec3_dot(dir, up) * radius_blend).clamp(-1.0, 1.0);
    let z = (vec3_dot(dir, front) * radius_blend).clamp(-1.0, 1.0);
    // Smooth horizontal weight: 1.0 in the listener's horizontal plane, 0.0 directly overhead/underfoot.
    let horiz_weight = (1.0 - y * y).max(0.0).sqrt();

    if (flags & X3DAUDIO_CALCULATE_DELAY) != 0
        && is_valid_mut_ptr(dsp.p_delay_times)
        && dst_ch > 0
        && dst_ch <= XAUDIO2_MAX_AUDIO_CHANNELS as usize
    {
        let mut active_bits: Vec<u32> = Vec::with_capacity(dst_ch);
        let mut rem = speaker_mask;
        while rem != 0 && active_bits.len() < dst_ch {
            let bit = rem & rem.wrapping_neg();
            active_bits.push(bit);
            rem &= rem - 1;
        }
        for i in 0..dst_ch {
            let delay_ms = if active_bits.len() == dst_ch {
                let (sx, sz, _is_center, is_lfe) = speaker_direction(active_bits[i]);
                if is_lfe {
                    0.0
                } else {
                    let align = (sx * x + sz * z).clamp(-1.0, 1.0) * horiz_weight;
                    ((1.0 - align) * 0.25).clamp(0.0, 1.0)
                }
            } else {
                0.0
            };
            ptr::write_unaligned(
                dsp.p_delay_times.add(i),
                if delay_ms.is_finite() { delay_ms } else { 0.0 },
            );
        }
    }

    if (flags & X3DAUDIO_CALCULATE_MATRIX) != 0
        && is_valid_mut_ptr(dsp.p_matrix_coefficients)
        && src_ch > 0
        && dst_ch > 0
        && src_ch <= XAUDIO2_MAX_AUDIO_CHANNELS as usize
        && dst_ch <= XAUDIO2_MAX_AUDIO_CHANNELS as usize
    {
        let mut dst_gains = vec![0.0f32; dst_ch];
        if dst_ch == 1 {
            dst_gains[0] = attenuation;
        } else if dst_ch == 2 {
            // Equal-power stereo panning across [-1 (left), +1 (right)], softened by elevation.
            let x_elev = (x * horiz_weight).clamp(-1.0, 1.0);
            let pan_angle = (x_elev + 1.0) * (std::f32::consts::FRAC_PI_4);
            let l_gain = pan_angle.cos().max(0.0) * attenuation;
            let r_gain = pan_angle.sin().max(0.0) * attenuation;
            dst_gains[0] = if l_gain.is_finite() { l_gain } else { 0.0 };
            dst_gains[1] = if r_gain.is_finite() { r_gain } else { 0.0 };
        } else {
            let zero_center = (flags & X3DAUDIO_CALCULATE_ZEROCENTER) != 0;
            let redirect_lfe = (flags & X3DAUDIO_CALCULATE_REDIRECT_TO_LFE) != 0;
            let mut active_bits: Vec<u32> = Vec::with_capacity(dst_ch);
            let mut rem = speaker_mask;
            while rem != 0 && active_bits.len() < dst_ch {
                let bit = rem & rem.wrapping_neg();
                active_bits.push(bit);
                rem &= rem - 1;
            }
            if active_bits.len() == dst_ch {
                let mut energy = 0.0f32;
                let mut is_lfe_flags = vec![false; dst_ch];
                for (i, &bit) in active_bits.iter().enumerate() {
                    let (sx, sz, is_center, is_lfe) = speaker_direction(bit);
                    is_lfe_flags[i] = is_lfe;
                    if is_lfe {
                        dst_gains[i] = if redirect_lfe { lfe_attenuation } else { 0.0 };
                        continue;
                    }
                    if is_center && zero_center {
                        dst_gains[i] = 0.0;
                        continue;
                    }
                    let align = (sx * x + sz * z) * 0.5 * horiz_weight + 0.5;
                    let w = (align * align).max(0.0);
                    dst_gains[i] = w;
                    energy += w * w;
                }
                let norm = energy.sqrt();
                for i in 0..dst_ch {
                    if !is_lfe_flags[i] {
                        let g = if norm > 1e-6 {
                            dst_gains[i] / norm * attenuation
                        } else {
                            0.0
                        };
                        dst_gains[i] = if g.is_finite() { g } else { 0.0 };
                    }
                }
            } else {
                // Fallback when speaker mask bit count does not match dst_ch.
                let x_elev = (x * horiz_weight).clamp(-1.0, 1.0);
                let pan_angle = (x_elev + 1.0) * std::f32::consts::FRAC_PI_4;
                dst_gains[0] = pan_angle.cos().max(0.0) * attenuation;
                dst_gains[1] = pan_angle.sin().max(0.0) * attenuation;
            }
        }

        let inv_src = 1.0 / (src_ch as f32).sqrt();
        for (dst, &gain) in dst_gains.iter().enumerate() {
            let scaled = if src_ch == 1 { gain } else { gain * inv_src };
            let out = if scaled.is_finite() { scaled } else { 0.0 };
            for src in 0..src_ch {
                ptr::write_unaligned(dsp.p_matrix_coefficients.add(dst * src_ch + src), out);
            }
        }
    }

    ptr::write_unaligned(p_dsp_settings, dsp);
}

/// Export lookup table for `x3daudio1_7.dll`.
#[must_use]
pub fn lookup_x3daudio_export(symbol: &str) -> Option<usize> {
    match symbol {
        "X3DAudioInitialize" => Some(hle_x3daudio_initialize as *const () as usize),
        "X3DAudioCalculate" => Some(hle_x3daudio_calculate as *const () as usize),
        _ => None,
    }
}

/// Export lookup table for `xaudio2_9.dll` / `xaudio2_8.dll` / `xaudio2_9redist.dll`.
#[must_use]
pub fn lookup_export(symbol: &str) -> Option<usize> {
    match symbol {
        "XAudio2Create" => Some(hle_xaudio2_create as *const () as usize),
        "XAudio2CreateWithVersionInfo" => {
            Some(hle_xaudio2_create_with_version_info as *const () as usize)
        }
        "CreateAudioReverb" => Some(hle_create_audio_reverb as *const () as usize),
        "CreateAudioVolumeMeter" => Some(hle_create_audio_volume_meter as *const () as usize),
        "X3DAudioInitialize" => Some(hle_x3daudio_initialize as *const () as usize),
        "X3DAudioCalculate" => Some(hle_x3daudio_calculate as *const () as usize),
        _ => None,
    }
}

/// Pull-based software mix pass rendering interleaved `f32` frames into
/// `out_interleaved_f32` for the mastering voice.
///
/// All `IXAudio2EngineCallback` and `IXAudio2VoiceCallback` notifications are
/// invoked outside the internal engine lock so callbacks can safely call
/// `SubmitSourceBuffer`, `Start`, `Stop`, `GetState`, or `FlushSourceBuffers`
/// without deadlocking.
///
/// Returns the number of frames rendered (`0` if stopped, invalid pointer, or
/// no mastering voice exists).
pub fn render_frames(xaudio2: *mut c_void, out_interleaved_f32: &mut [f32]) -> usize {
    let Some(inner) = lookup_engine(xaudio2 as usize) else {
        return 0;
    };

    // Snapshot callbacks for processing-pass-start outside the lock.
    let (engine_cbs, voice_pass_cbs) = {
        let g = inner.lock();
        if !g.running || g.mastering_voice_id.is_none() {
            return 0;
        }
        let master_ch = g
            .mastering_voice_id
            .and_then(|id| g.voices.get(&id))
            .map_or(0, |m| m.channels as usize);
        let frames = out_interleaved_f32
            .len()
            .checked_div(master_ch)
            .unwrap_or(0);
        let voice_cbs: Vec<(usize, u32)> = g
            .voices
            .values()
            .filter(|v| v.kind == VoiceKind::Source && v.started && v.callback_ptr != 0)
            .map(|v| {
                let bytes_req =
                    (frames as u32).saturating_mul(v.format.map_or(0, |f| f.block_align as u32));
                (v.callback_ptr, bytes_req)
            })
            .collect();
        (g.engine_callbacks.clone(), voice_cbs)
    };

    unsafe {
        for cb in &engine_cbs {
            invoke_engine_cb_pass_start(*cb);
        }
        for (cb, bytes_req) in &voice_pass_cbs {
            invoke_voice_cb_pass_start(*cb, *bytes_req);
        }
    }

    let (frames, batches) = {
        let mut g = inner.lock();
        g.mix_into(out_interleaved_f32)
    };

    unsafe {
        for batch in &batches {
            invoke_voice_cb_events(batch);
        }
        for (cb, _) in &voice_pass_cbs {
            invoke_voice_cb_pass_end(*cb);
        }
        for cb in &engine_cbs {
            invoke_engine_cb_pass_end(*cb);
        }
    }

    frames
}

// ---- Unit tests calling exact extern "win64" COM vtables ----

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::f32::consts::TAU;

    // Minimal typed vtable views matching exact xaudio2.h slot indices.
    #[repr(C)]
    struct IXAudio2Vtbl {
        query_interface:
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
        release: unsafe extern "win64" fn(*mut c_void) -> u32,
        register_for_callbacks: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
        unregister_for_callbacks: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        create_source_voice: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            *const XAudio2WaveFormatEx,
            u32,
            f32,
            *mut c_void,
            *const XAudio2VoiceSends,
            *const XAudio2EffectChain,
        ) -> i32,
        create_submix_voice: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *const XAudio2VoiceSends,
            *const XAudio2EffectChain,
        ) -> i32,
        create_mastering_voice: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            u32,
            u32,
            u32,
            *const u16,
            *const XAudio2EffectChain,
            u32,
        ) -> i32,
        start_engine: unsafe extern "win64" fn(*mut c_void) -> i32,
        stop_engine: unsafe extern "win64" fn(*mut c_void),
        commit_changes: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
        get_performance_data: unsafe extern "win64" fn(*mut c_void, *mut XAudio2PerformanceData),
        set_debug_configuration:
            unsafe extern "win64" fn(*mut c_void, *const XAudio2DebugConfiguration, *mut c_void),
    }

    #[repr(C)]
    struct VoiceVtbl {
        get_voice_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails),
        set_output_voices: unsafe extern "win64" fn(*mut c_void, *const XAudio2VoiceSends) -> i32,
        set_effect_chain: unsafe extern "win64" fn(*mut c_void, *const XAudio2EffectChain) -> i32,
        enable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
        disable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
        get_effect_state: unsafe extern "win64" fn(*mut c_void, u32, *mut i32),
        set_effect_parameters:
            unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32, u32) -> i32,
        get_effect_parameters: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
        set_filter_parameters:
            unsafe extern "win64" fn(*mut c_void, *const XAudio2FilterParameters, u32) -> i32,
        get_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut XAudio2FilterParameters),
        set_output_filter_parameters: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const XAudio2FilterParameters,
            u32,
        ) -> i32,
        get_output_filter_parameters:
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut XAudio2FilterParameters),
        set_volume: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
        get_volume: unsafe extern "win64" fn(*mut c_void, *mut f32),
        set_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *const f32, u32) -> i32,
        get_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *mut f32),
        set_output_matrix:
            unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *const f32, u32) -> i32,
        get_output_matrix: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *mut f32),
        destroy_voice: unsafe extern "win64" fn(*mut c_void),
        // SourceVoice slots 19..28 (or MasteringVoice slot 19 = GetChannelMask):
        start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
        stop: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
        submit_source_buffer: unsafe extern "win64" fn(
            *mut c_void,
            *const XAudio2Buffer,
            *const XAudio2BufferWma,
        ) -> i32,
        flush_source_buffers: unsafe extern "win64" fn(*mut c_void) -> i32,
        discontinuity: unsafe extern "win64" fn(*mut c_void) -> i32,
        exit_loop: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
        get_state: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32),
        set_frequency_ratio: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
        get_frequency_ratio: unsafe extern "win64" fn(*mut c_void, *mut f32),
        set_source_sample_rate: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    }

    #[repr(C)]
    struct MasteringTailVtbl {
        base: [usize; 19],
        get_channel_mask: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    }

    unsafe fn xa2_vtbl(p: *mut c_void) -> &'static IXAudio2Vtbl {
        let vt = *(p as *const *const IXAudio2Vtbl);
        &*vt
    }

    unsafe fn voice_vtbl(p: *mut c_void) -> &'static VoiceVtbl {
        let vt = *(p as *const *const VoiceVtbl);
        &*vt
    }

    unsafe fn master_vtbl(p: *mut c_void) -> &'static MasteringTailVtbl {
        let vt = *(p as *const *const MasteringTailVtbl);
        &*vt
    }

    fn make_wave_fmt(tag: u16, ch: u16, sr: u32, bits: u16) -> XAudio2WaveFormatEx {
        let block_align = ch * (bits / 8);
        XAudio2WaveFormatEx {
            w_format_tag: tag,
            n_channels: ch,
            n_samples_per_sec: sr,
            n_avg_bytes_per_sec: sr * u32::from(block_align),
            n_block_align: block_align,
            w_bits_per_sample: bits,
            cb_size: 0,
        }
    }

    #[repr(C)]
    struct RecordingCallback {
        lp_vtbl: *const VoiceCallbackVtbl,
        events: RefCell<Vec<String>>,
        reentrant_voice: RefCell<*mut c_void>,
        reentrant_pcm: RefCell<Vec<u8>>,
        reentrant_fired: RefCell<bool>,
    }

    unsafe extern "win64" fn cb_pass_start(this: *mut c_void, _bytes: u32) {
        let c = &*(this.cast::<RecordingCallback>());
        c.events.borrow_mut().push("PassStart".into());
    }
    unsafe extern "win64" fn cb_pass_end(this: *mut c_void) {
        let c = &*(this.cast::<RecordingCallback>());
        c.events.borrow_mut().push("PassEnd".into());
    }
    unsafe extern "win64" fn cb_stream_end(this: *mut c_void) {
        let c = &*(this.cast::<RecordingCallback>());
        c.events.borrow_mut().push("StreamEnd".into());
    }
    unsafe extern "win64" fn cb_buffer_start(this: *mut c_void, ctx: *mut c_void) {
        let c = &*(this.cast::<RecordingCallback>());
        c.events
            .borrow_mut()
            .push(format!("BufferStart({})", ctx as usize));
    }
    unsafe extern "win64" fn cb_buffer_end(this: *mut c_void, ctx: *mut c_void) {
        let c = &*(this.cast::<RecordingCallback>());
        c.events
            .borrow_mut()
            .push(format!("BufferEnd({})", ctx as usize));
        let voice = *c.reentrant_voice.borrow();
        if !voice.is_null() && !*c.reentrant_fired.borrow() {
            *c.reentrant_fired.borrow_mut() = true;
            let pcm = c.reentrant_pcm.borrow();
            let buf = XAudio2Buffer {
                flags: XAUDIO2_END_OF_STREAM,
                audio_bytes: pcm.len() as u32,
                p_audio_data: pcm.as_ptr(),
                p_context: 99usize as *mut c_void,
                ..XAudio2Buffer::default()
            };
            let hr = (voice_vtbl(voice).submit_source_buffer)(voice, &buf, ptr::null());
            assert_eq!(hr, S_OK, "re-entrant SubmitSourceBuffer must not deadlock");
        }
    }
    unsafe extern "win64" fn cb_loop_end(this: *mut c_void, ctx: *mut c_void) {
        let c = &*(this.cast::<RecordingCallback>());
        c.events
            .borrow_mut()
            .push(format!("LoopEnd({})", ctx as usize));
    }
    unsafe extern "win64" fn cb_error(_this: *mut c_void, _ctx: *mut c_void, _err: i32) {}

    static REC_CB_VTBL: VoiceCallbackVtbl = VoiceCallbackVtbl {
        on_voice_processing_pass_start: cb_pass_start,
        on_voice_processing_pass_end: cb_pass_end,
        on_stream_end: cb_stream_end,
        on_buffer_start: cb_buffer_start,
        on_buffer_end: cb_buffer_end,
        on_loop_end: cb_loop_end,
        on_voice_error: cb_error,
    };

    fn new_recording_cb() -> Box<RecordingCallback> {
        Box::new(RecordingCallback {
            lp_vtbl: &REC_CB_VTBL,
            events: RefCell::new(Vec::new()),
            reentrant_voice: RefCell::new(ptr::null_mut()),
            reentrant_pcm: RefCell::new(Vec::new()),
            reentrant_fired: RefCell::new(false),
        })
    }

    #[test]
    fn xaudio2_formats_decode_and_exports_work() {
        assert!(lookup_export("XAudio2Create").is_some());
        assert!(lookup_export("XAudio2CreateWithVersionInfo").is_some());
        assert!(lookup_export("CreateAudioReverb").is_some());
        assert!(lookup_export("CreateAudioVolumeMeter").is_some());
        assert!(lookup_export("X3DAudioInitialize").is_some());
        assert!(lookup_export("X3DAudioCalculate").is_some());
        assert!(lookup_x3daudio_export("X3DAudioInitialize").is_some());
        assert!(lookup_x3daudio_export("X3DAudioCalculate").is_some());
        assert!(lookup_x3daudio_export("XAudio2Create").is_none());
        assert!(lookup_export("NonExistentExport").is_none());

        unsafe {
            let mut apo: *mut c_void = ptr::null_mut();
            assert_eq!(hle_create_audio_reverb(&mut apo), E_NOTIMPL);
            assert!(apo.is_null());
            assert_eq!(hle_create_audio_volume_meter(&mut apo), E_NOTIMPL);
            assert!(apo.is_null());

            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            assert!(!xa2.is_null());

            // QueryInterface checks
            let mut qi: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).query_interface)(xa2, &IID_IXAUDIO2, &mut qi),
                S_OK
            );
            assert_eq!(qi, xa2);
            assert_eq!((xa2_vtbl(xa2).release)(qi), 1);
            assert_eq!(
                (xa2_vtbl(xa2).query_interface)(xa2, &IID_IXAUDIO2_8, &mut qi),
                S_OK
            );
            assert_eq!((xa2_vtbl(xa2).release)(qi), 1);
            assert_eq!(
                (xa2_vtbl(xa2).query_interface)(xa2, &KSDATAFORMAT_SUBTYPE_PCM, &mut qi),
                E_NOINTERFACE
            );

            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );
            let mut mask = 0u32;
            assert_eq!(
                (master_vtbl(master).get_channel_mask)(master, &mut mask),
                S_OK
            );
            assert_eq!(mask, 0x0000_0003);

            // Helper to submit a constant +0.5 mono buffer across all 5 encodings.
            let check_format =
                |fmt_ptr: *const XAudio2WaveFormatEx, payload: &[u8], expected: f32| {
                    let mut sv: *mut c_void = ptr::null_mut();
                    assert_eq!(
                        (xa2_vtbl(xa2).create_source_voice)(
                            xa2,
                            &mut sv,
                            fmt_ptr,
                            0,
                            2.0,
                            ptr::null_mut(),
                            ptr::null(),
                            ptr::null()
                        ),
                        S_OK
                    );
                    let buf = XAudio2Buffer {
                        flags: XAUDIO2_END_OF_STREAM,
                        audio_bytes: payload.len() as u32,
                        p_audio_data: payload.as_ptr(),
                        ..XAudio2Buffer::default()
                    };
                    assert_eq!(
                        (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                        S_OK
                    );
                    assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);
                    let mut out = [0.0f32; 64 * 2];
                    let frames = render_frames(xa2, &mut out);
                    assert_eq!(frames, 64);
                    assert!(
                        (out[0] - expected).abs() < 0.01 && (out[1] - expected).abs() < 0.01,
                        "expected ~{expected}, got L={} R={}",
                        out[0],
                        out[1]
                    );
                    (voice_vtbl(sv).destroy_voice)(sv);
                };

            // PCM8 (+0.5 -> 192)
            let f8 = make_wave_fmt(WAVE_FORMAT_PCM, 1, 48_000, 8);
            let p8 = vec![192u8; 64];
            check_format(&f8, &p8, 0.5);

            // PCM16 (+0.5 -> 16384)
            let f16 = make_wave_fmt(WAVE_FORMAT_PCM, 1, 48_000, 16);
            let p16: Vec<u8> = (0..64).flat_map(|_| 16_384i16.to_le_bytes()).collect();
            check_format(&f16, &p16, 0.5);

            // PCM24 (+0.5 -> 4_194_304)
            let f24 = make_wave_fmt(WAVE_FORMAT_PCM, 1, 48_000, 24);
            let s24 = 4_194_304i32.to_le_bytes();
            let p24: Vec<u8> = (0..64).flat_map(|_| [s24[0], s24[1], s24[2]]).collect();
            check_format(&f24, &p24, 0.5);

            // IEEE Float32 (+0.5)
            let ff32 = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let pf32: Vec<u8> = (0..64).flat_map(|_| 0.5f32.to_le_bytes()).collect();
            check_format(&ff32, &pf32, 0.5);

            // WAVEFORMATEXTENSIBLE (Float32)
            let ext = XAudio2WaveFormatExtensible {
                format: XAudio2WaveFormatEx {
                    w_format_tag: WAVE_FORMAT_EXTENSIBLE,
                    n_channels: 1,
                    n_samples_per_sec: 48_000,
                    n_avg_bytes_per_sec: 48_000 * 4,
                    n_block_align: 4,
                    w_bits_per_sample: 32,
                    cb_size: 22,
                },
                samples: 32,
                dw_channel_mask: 0x04,
                sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };
            check_format(&ext.format, &pf32, 0.5);

            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_callbacks_state_and_reentrant_submit() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create_with_version_info(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR, 0),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            let cb = new_recording_cb();
            let cb_raw = (&*cb as *const RecordingCallback) as *mut c_void;
            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    cb_raw,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            let pcm1: Vec<u8> = (0..100).flat_map(|_| 0.4f32.to_le_bytes()).collect();
            let pcm2: Vec<u8> = (0..50).flat_map(|_| 0.2f32.to_le_bytes()).collect();
            *cb.reentrant_voice.borrow_mut() = sv;
            *cb.reentrant_pcm.borrow_mut() = pcm2;

            let buf = XAudio2Buffer {
                flags: XAUDIO2_END_OF_STREAM,
                audio_bytes: pcm1.len() as u32,
                p_audio_data: pcm1.as_ptr(),
                p_context: 42usize as *mut c_void,
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

            let mut state = XAudio2VoiceState::default();
            (voice_vtbl(sv).get_state)(sv, &mut state, 0);
            let queued_before = state.buffers_queued;
            assert_eq!(queued_before, 1);

            let mut out = [0.0f32; 128 * 2];
            assert_eq!(render_frames(xa2, &mut out), 128);

            // Re-entrant buffer (50 frames) should have been queued inside OnBufferEnd.
            (voice_vtbl(sv).get_state)(sv, &mut state, 0);
            let queued_after = state.buffers_queued;
            let played_after = state.samples_played;
            assert_eq!(queued_after, 1);
            assert_eq!(played_after, 100);

            // NOSAMPLESPLAYED returns 0.
            (voice_vtbl(sv).get_state)(sv, &mut state, XAUDIO2_VOICE_NOSAMPLESPLAYED);
            let played_masked = state.samples_played;
            assert_eq!(played_masked, 0);

            let evs = cb.events.borrow().clone();
            assert_eq!(
                evs,
                vec![
                    "PassStart",
                    "BufferStart(42)",
                    "BufferEnd(42)",
                    "StreamEnd",
                    "PassEnd",
                ]
            );

            // Drain second buffer.
            assert_eq!(render_frames(xa2, &mut out), 128);
            (voice_vtbl(sv).get_state)(sv, &mut state, 0);
            let queued_final = state.buffers_queued;
            let played_final = state.samples_played;
            assert_eq!(queued_final, 0);
            assert_eq!(played_final, 150);

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_volume_matrix_submix_and_commit_changes() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(master).set_volume)(master, 0.5, XAUDIO2_COMMIT_NOW),
                S_OK
            );

            // Submix (stage 0) -> Mastering (0.5x)
            let mut submix: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut submix,
                    2,
                    48_000,
                    0,
                    0,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(submix).set_volume)(submix, 0.5, XAUDIO2_COMMIT_NOW),
                S_OK
            );

            let send_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: submix,
            };
            let send_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &send_desc,
            };
            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    4.0,
                    ptr::null_mut(),
                    &send_list,
                    ptr::null()
                ),
                S_OK
            );

            let pcm: Vec<u8> = (0..128).flat_map(|_| 0.8f32.to_le_bytes()).collect();
            let buf = XAudio2Buffer {
                audio_bytes: pcm.len() as u32,
                p_audio_data: pcm.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

            // Source (0.8) -> Submix (0.5x) -> Mastering (0.5x) = 0.2 on both L & R.
            let mut out = [0.0f32; 16 * 2];
            assert_eq!(render_frames(xa2, &mut out), 16);
            assert!((out[0] - 0.2).abs() < 1e-4);
            assert!((out[1] - 0.2).abs() < 1e-4);

            // Pan mono source to RIGHT channel only via deferred op set 7.
            let pan_right = [0.0f32, 1.0f32];
            assert_eq!(
                (voice_vtbl(sv).set_output_matrix)(sv, submix, 1, 2, pan_right.as_ptr(), 7),
                S_OK
            );
            // Before CommitChanges(7), still centered at 0.2 L / 0.2 R.
            assert_eq!(render_frames(xa2, &mut out), 16);
            assert!((out[0] - 0.2).abs() < 1e-4);
            assert!((out[1] - 0.2).abs() < 1e-4);

            // After CommitChanges(7), L = 0.0, R = 0.2.
            assert_eq!((xa2_vtbl(xa2).commit_changes)(xa2, 7), S_OK);
            assert_eq!(render_frames(xa2, &mut out), 16);
            assert!(out[0].abs() < 1e-4);
            assert!((out[1] - 0.2).abs() < 1e-4);

            // SetChannelVolumes on submix (L=1.0, R=0.5) => R = 0.1.
            let ch_vols = [1.0f32, 0.5f32];
            assert_eq!(
                (voice_vtbl(submix).set_channel_volumes)(
                    submix,
                    2,
                    ch_vols.as_ptr(),
                    XAUDIO2_COMMIT_NOW
                ),
                S_OK
            );
            assert_eq!(render_frames(xa2, &mut out), 16);
            assert!(out[0].abs() < 1e-4);
            assert!((out[1] - 0.1).abs() < 1e-4);

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(submix).destroy_voice)(submix);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    /// Source voices created at 22.05, 44.1 and 96 kHz play for the right wall-clock time at the
    /// 48 kHz master rate, play mono as a centered stereo signal, and then go silent.
    #[test]
    fn xaudio2_source_rates_play_for_the_right_duration_mono_to_stereo() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            // (sample rate, float32 vs 16-bit PCM)
            for (rate, pcm16) in [
                (22_050u32, false),
                (22_050, true),
                (44_100, false),
                (44_100, true),
                (96_000, false),
                (96_000, true),
            ] {
                let fmt = if pcm16 {
                    make_wave_fmt(1, 1, rate, 16)
                } else {
                    make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, rate, 32)
                };
                let mut sv: *mut c_void = ptr::null_mut();
                assert_eq!(
                    (xa2_vtbl(xa2).create_source_voice)(
                        xa2,
                        &mut sv,
                        &fmt,
                        0,
                        4.0,
                        ptr::null_mut(),
                        ptr::null(),
                        ptr::null()
                    ),
                    S_OK,
                    "rate {rate} pcm16={pcm16}"
                );

                // 20 ms of a constant 0.5 signal.
                let src_frames = (rate / 50) as usize;
                let pcm: Vec<u8> = if pcm16 {
                    (0..src_frames)
                        .flat_map(|_| 16_384i16.to_le_bytes())
                        .collect()
                } else {
                    (0..src_frames).flat_map(|_| 0.5f32.to_le_bytes()).collect()
                };
                let buf = XAudio2Buffer {
                    audio_bytes: pcm.len() as u32,
                    p_audio_data: pcm.as_ptr(),
                    ..XAudio2Buffer::default()
                };
                assert_eq!(
                    (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                    S_OK
                );
                assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

                // 20 ms is 960 output frames at 48 kHz: still playing after 800, finished after 1100.
                let mut out = vec![0.0f32; 800 * 2];
                assert_eq!(render_frames(xa2, &mut out), 800);
                let mut st = XAudio2VoiceState::default();
                (voice_vtbl(sv).get_state)(sv, &mut st, 0);
                let queued = st.buffers_queued;
                assert_eq!(
                    queued, 1,
                    "rate {rate} pcm16={pcm16}: buffer retired too early"
                );
                // Mono plays at full level on both channels, away from the edges.
                for frame in [10usize, 400, 790] {
                    for ch in 0..2 {
                        assert!(
                            (out[frame * 2 + ch] - 0.5).abs() < 0.01,
                            "rate {rate} pcm16={pcm16} frame {frame} ch {ch}: {}",
                            out[frame * 2 + ch]
                        );
                    }
                }

                let mut tail = vec![0.0f32; 300 * 2];
                assert_eq!(render_frames(xa2, &mut tail), 300);
                (voice_vtbl(sv).get_state)(sv, &mut st, 0);
                let queued = st.buffers_queued;
                assert_eq!(
                    queued, 0,
                    "rate {rate} pcm16={pcm16}: buffer not retired after 1100 frames"
                );
                // Silence once the buffer has played out.
                assert!(
                    tail[2 * 250..].iter().all(|v| v.abs() < 1e-6),
                    "rate {rate} pcm16={pcm16}: signal after the end of the buffer"
                );
                (voice_vtbl(sv).destroy_voice)(sv);
            }
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    /// A mono 96 kHz source routed through a stereo 44.1 kHz submix still keeps its level and duration
    /// at the 48 kHz master, and the submix output matrix pans it.
    #[test]
    fn xaudio2_mixed_rate_submix_keeps_level_and_duration() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );
            let mut submix: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut submix,
                    2,
                    44_100,
                    0,
                    0,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            let send_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: submix,
            };
            let send_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &send_desc,
            };
            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 96_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    4.0,
                    ptr::null_mut(),
                    &send_list,
                    ptr::null()
                ),
                S_OK
            );
            // 20 ms at 96 kHz.
            let pcm: Vec<u8> = (0..1920).flat_map(|_| 0.5f32.to_le_bytes()).collect();
            let buf = XAudio2Buffer {
                audio_bytes: pcm.len() as u32,
                p_audio_data: pcm.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

            let mut out = vec![0.0f32; 800 * 2];
            assert_eq!(render_frames(xa2, &mut out), 800);
            for frame in [10usize, 400, 790] {
                for ch in 0..2 {
                    assert!(
                        (out[frame * 2 + ch] - 0.5).abs() < 0.01,
                        "frame {frame} ch {ch}: {}",
                        out[frame * 2 + ch]
                    );
                }
            }
            let mut st = XAudio2VoiceState::default();
            (voice_vtbl(sv).get_state)(sv, &mut st, 0);
            let queued = st.buffers_queued;
            assert_eq!(queued, 1, "buffer retired too early");

            // Pan hard right through the submix.
            let pan_right = [0.0f32, 1.0f32];
            assert_eq!(
                (voice_vtbl(sv).set_output_matrix)(
                    sv,
                    submix,
                    1,
                    2,
                    pan_right.as_ptr(),
                    XAUDIO2_COMMIT_NOW
                ),
                S_OK
            );
            let mut tail = vec![0.0f32; 100 * 2];
            assert_eq!(render_frames(xa2, &mut tail), 100);
            assert!(tail[20 * 2].abs() < 1e-4, "left leaked: {}", tail[20 * 2]);
            assert!((tail[20 * 2 + 1] - 0.5).abs() < 0.01);

            let mut rest = vec![0.0f32; 300 * 2];
            assert_eq!(render_frames(xa2, &mut rest), 300);
            (voice_vtbl(sv).get_state)(sv, &mut st, 0);
            let queued = st.buffers_queued;
            assert_eq!(queued, 0, "buffer not retired after 1200 frames");

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(submix).destroy_voice)(submix);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_resampling_loops_engine_toggle_and_lowpass_filter() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            // 1. Frequency ratio 2.0 halves duration of 200-sample buffer.
            let fmt48 = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt48,
                    0,
                    4.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            let pcm200: Vec<u8> = (0..200).flat_map(|_| 0.3f32.to_le_bytes()).collect();
            let buf = XAudio2Buffer {
                audio_bytes: pcm200.len() as u32,
                p_audio_data: pcm200.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(sv).set_frequency_ratio)(sv, 2.0, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);
            let mut out = [0.0f32; 120 * 2];
            assert_eq!(render_frames(xa2, &mut out), 120);
            let mut st = XAudio2VoiceState::default();
            (voice_vtbl(sv).get_state)(sv, &mut st, 0);
            let q = st.buffers_queued;
            assert_eq!(
                q, 0,
                "200 samples at 2.0x must finish within 120 output frames"
            );

            // 2. Sample-rate conversion 22050 -> 48000.
            assert_eq!((voice_vtbl(sv).set_source_sample_rate)(sv, 22_050), S_OK);
            assert_eq!(
                (voice_vtbl(sv).set_frequency_ratio)(sv, 1.0, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            let pcm22: Vec<u8> = (0..100)
                .flat_map(|i| (i as f32 / 100.0).to_le_bytes())
                .collect();
            let buf22 = XAudio2Buffer {
                audio_bytes: pcm22.len() as u32,
                p_audio_data: pcm22.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf22, ptr::null()),
                S_OK
            );
            let mut out_sr = [0.0f32; 200 * 2];
            assert_eq!(render_frames(xa2, &mut out_sr), 200);
            // Output should still be playing smoothly mid-ramp (~0.4 at frame 100 * 22050/48000 ≈ 46).
            assert!(
                out_sr[200] > 0.3 && out_sr[200] < 0.6,
                "got {}",
                out_sr[200]
            );
            assert_eq!((voice_vtbl(sv).flush_source_buffers)(sv), S_OK);
            (voice_vtbl(sv).destroy_voice)(sv);

            // 3. Finite loop (LoopCount = 2 => 3 plays total) & Infinite loop + ExitLoop().
            let cb = new_recording_cb();
            let cb_raw = (&*cb as *const RecordingCallback) as *mut c_void;
            let mut sv_loop: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv_loop,
                    &fmt48,
                    0,
                    2.0,
                    cb_raw,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            let pcm32: Vec<u8> = (0..32).flat_map(|_| 0.25f32.to_le_bytes()).collect();
            let buf_loop = XAudio2Buffer {
                audio_bytes: pcm32.len() as u32,
                p_audio_data: pcm32.as_ptr(),
                loop_begin: 0,
                loop_length: 32,
                loop_count: 2,
                p_context: 7usize as *mut c_void,
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv_loop).submit_source_buffer)(sv_loop, &buf_loop, ptr::null()),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(sv_loop).start)(sv_loop, 0, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            let mut out_l = [0.0f32; 128 * 2];
            render_frames(xa2, &mut out_l);
            let loop_ends = cb
                .events
                .borrow()
                .iter()
                .filter(|e| e.starts_with("LoopEnd"))
                .count();
            assert_eq!(loop_ends, 2, "LoopCount=2 fires 2 LoopEnds (3 plays total)");

            // Infinite loop + StopEngine / StartEngine + ExitLoop.
            let buf_inf = XAudio2Buffer {
                audio_bytes: pcm32.len() as u32,
                p_audio_data: pcm32.as_ptr(),
                loop_begin: 0,
                loop_length: 32,
                loop_count: XAUDIO2_LOOP_INFINITE,
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv_loop).submit_source_buffer)(sv_loop, &buf_inf, ptr::null()),
                S_OK
            );
            (xa2_vtbl(xa2).stop_engine)(xa2);
            assert_eq!(render_frames(xa2, &mut out_l), 0);
            assert_eq!((xa2_vtbl(xa2).start_engine)(xa2), S_OK);
            render_frames(xa2, &mut out_l);
            (voice_vtbl(sv_loop).get_state)(sv_loop, &mut st, 0);
            assert_eq!({ st.buffers_queued }, 1);
            assert_eq!(
                (voice_vtbl(sv_loop).exit_loop)(sv_loop, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            render_frames(xa2, &mut out_l);
            (voice_vtbl(sv_loop).get_state)(sv_loop, &mut st, 0);
            assert_eq!({ st.buffers_queued }, 0);
            (voice_vtbl(sv_loop).destroy_voice)(sv_loop);

            // 4. LowPassFilter attenuates 8000 Hz strongly vs 200 Hz.
            let measure_rms = |freq_hz: f32| -> f32 {
                let mut sv_f: *mut c_void = ptr::null_mut();
                assert_eq!(
                    (xa2_vtbl(xa2).create_source_voice)(
                        xa2,
                        &mut sv_f,
                        &fmt48,
                        XAUDIO2_VOICE_USEFILTER,
                        2.0,
                        ptr::null_mut(),
                        ptr::null(),
                        ptr::null()
                    ),
                    S_OK
                );
                let fp = XAudio2FilterParameters {
                    filter_type: XAUDIO2_FILTER_LOW_PASS,
                    frequency: 2.0 * (std::f32::consts::PI * 500.0 / 48_000.0).sin(),
                    one_over_q: 1.0,
                };
                assert_eq!(
                    (voice_vtbl(sv_f).set_filter_parameters)(sv_f, &fp, XAUDIO2_COMMIT_NOW),
                    S_OK
                );
                let n = 1024usize;
                let tone: Vec<u8> = (0..n)
                    .flat_map(|i| ((TAU * freq_hz * i as f32 / 48_000.0).sin() * 0.8).to_le_bytes())
                    .collect();
                let b = XAudio2Buffer {
                    audio_bytes: tone.len() as u32,
                    p_audio_data: tone.as_ptr(),
                    ..XAudio2Buffer::default()
                };
                assert_eq!(
                    (voice_vtbl(sv_f).submit_source_buffer)(sv_f, &b, ptr::null()),
                    S_OK
                );
                assert_eq!((voice_vtbl(sv_f).start)(sv_f, 0, XAUDIO2_COMMIT_NOW), S_OK);
                let mut buf_out = vec![0.0f32; n * 2];
                render_frames(xa2, &mut buf_out);
                (voice_vtbl(sv_f).destroy_voice)(sv_f);
                // Measure steady-state RMS over second half (left channel).
                let start = n / 2;
                let sum_sq: f32 = (start..n).map(|i| buf_out[i * 2] * buf_out[i * 2]).sum();
                (sum_sq / (n - start) as f32).sqrt()
            };
            let rms_low = measure_rms(200.0);
            let rms_high = measure_rms(8_000.0);
            assert!(rms_low > 0.4, "200 Hz should pass: rms={rms_low}");
            assert!(
                rms_high < rms_low * 0.1,
                "8 kHz should be strongly attenuated: low={rms_low}, high={rms_high}"
            );

            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_rejects_malformed_null_and_oversized_buffers() {
        unsafe {
            assert_eq!(hle_xaudio2_create(ptr::null_mut(), 0, 0), E_POINTER);
            let mut empty = [0.0f32; 16];
            assert_eq!(render_frames(ptr::null_mut(), &mut empty), 0);

            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );
            // Second mastering voice rejected.
            let mut master2: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master2,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                XAUDIO2_E_INVALID_CALL
            );

            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            // Null buffer struct.
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, ptr::null(), ptr::null()),
                E_POINTER
            );
            // Oversized buffer.
            let huge = XAudio2Buffer {
                audio_bytes: (XAUDIO2_MAX_OWNED_BUFFER_BYTES + 4) as u32,
                p_audio_data: 0x20000usize as *const u8,
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &huge, ptr::null()),
                XAUDIO2_E_INVALID_CALL
            );
            // Unaligned audio_bytes (not a multiple of block_align = 4).
            let dummy = [0u8; 16];
            let unaligned = XAudio2Buffer {
                audio_bytes: 5,
                p_audio_data: dummy.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &unaligned, ptr::null()),
                XAUDIO2_E_INVALID_CALL
            );
            // Zero bytes without END_OF_STREAM.
            let zero = XAudio2Buffer::default();
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &zero, ptr::null()),
                E_INVALIDARG
            );
            // Null audio pointer with non-zero bytes.
            let null_data = XAudio2Buffer {
                audio_bytes: 16,
                p_audio_data: ptr::null(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &null_data, ptr::null()),
                E_POINTER
            );
            // Invalid out-of-range loop.
            let bad_loop = XAudio2Buffer {
                audio_bytes: 16,
                p_audio_data: dummy.as_ptr(),
                loop_begin: 10,
                loop_length: 4,
                loop_count: 1,
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &bad_loop, ptr::null()),
                XAUDIO2_E_INVALID_CALL
            );
            // Bad frequency ratio.
            assert_eq!(
                (voice_vtbl(sv).set_frequency_ratio)(sv, f32::NAN, XAUDIO2_COMMIT_NOW),
                XAUDIO2_E_INVALID_CALL
            );
            assert_eq!(
                (voice_vtbl(sv).set_frequency_ratio)(sv, 99.0, XAUDIO2_COMMIT_NOW),
                XAUDIO2_E_INVALID_CALL
            );
            // Invalid submix stage >= 64.
            let mut sub: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub,
                    2,
                    48_000,
                    0,
                    XAUDIO2_MAX_PROCESSING_STAGES,
                    ptr::null(),
                    ptr::null()
                ),
                XAUDIO2_E_INVALID_CALL
            );

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn x3daudio_pan_attenuation_doppler_and_safety() {
        unsafe {
            let mut handle = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
            let stereo = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;

            // Null/invalid init arguments rejected cleanly.
            assert_eq!(
                hle_x3daudio_initialize(stereo, X3DAUDIO_SPEED_OF_SOUND, ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                hle_x3daudio_initialize(stereo, 0.0, handle.as_mut_ptr()),
                E_INVALIDARG
            );
            assert_eq!(
                hle_x3daudio_initialize(stereo, f32::NAN, handle.as_mut_ptr()),
                E_INVALIDARG
            );
            assert_eq!(
                hle_x3daudio_initialize(stereo, X3DAUDIO_SPEED_OF_SOUND, handle.as_mut_ptr()),
                S_OK
            );

            // Null calculate calls are no-ops.
            let listener = X3DAudioListener::default();
            let mut emitter = X3DAudioEmitter::default();
            let mut matrix = [0.0f32; 2];
            let mut dsp = X3DAudioDspSettings {
                p_matrix_coefficients: matrix.as_mut_ptr(),
                src_channel_count: 1,
                dst_channel_count: 2,
                ..X3DAudioDspSettings::default()
            };
            hle_x3daudio_calculate(
                ptr::null(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX,
                &mut dsp,
            );
            hle_x3daudio_calculate(
                handle.as_ptr(),
                ptr::null(),
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX,
                &mut dsp,
            );
            hle_x3daudio_calculate(
                handle.as_ptr(),
                &listener,
                ptr::null(),
                X3DAUDIO_CALCULATE_MATRIX,
                &mut dsp,
            );
            hle_x3daudio_calculate(
                handle.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX,
                ptr::null_mut(),
            );

            // 1. Emitter on the right (+X) pans right > left.
            emitter.position = X3DAudioVector {
                x: 5.0,
                y: 0.0,
                z: 1.0,
            };
            emitter.curve_distance_scaler = 5.0;
            let flags = X3DAUDIO_CALCULATE_MATRIX
                | X3DAUDIO_CALCULATE_DOPPLER
                | X3DAUDIO_CALCULATE_EMITTER_ANGLE
                | X3DAUDIO_CALCULATE_LPF_DIRECT;
            hle_x3daudio_calculate(handle.as_ptr(), &listener, &emitter, flags, &mut dsp);
            let near_right = matrix[1];
            let near_left = matrix[0];
            assert!(
                near_right > near_left,
                "expected right ({near_right}) > left ({near_left})"
            );
            assert!(({ dsp.emitter_to_listener_distance } - 26.0f32.sqrt()).abs() < 1e-4);

            // 2. Attenuation decreases with distance.
            emitter.position = X3DAudioVector {
                x: 25.0,
                y: 0.0,
                z: 5.0,
            };
            hle_x3daudio_calculate(handle.as_ptr(), &listener, &emitter, flags, &mut dsp);
            let far_right = matrix[1];
            let far_left = matrix[0];
            assert!(
                far_right < near_right,
                "expected attenuation to decrease with distance: far={far_right}, near={near_right}"
            );
            assert!(far_right > far_left);

            // 3. Approaching emitter raises Doppler factor > 1.0, receding lowers < 1.0.
            emitter.position = X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: 10.0,
            };
            emitter.velocity = X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: -50.0,
            };
            hle_x3daudio_calculate(handle.as_ptr(), &listener, &emitter, flags, &mut dsp);
            let doppler_approaching = dsp.doppler_factor;
            assert!(
                doppler_approaching > 1.0,
                "approaching emitter should raise doppler > 1.0, got {doppler_approaching}"
            );
            // Centered emitter gives equal L/R.
            assert!((matrix[0] - matrix[1]).abs() < 1e-4);

            emitter.velocity = X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: 50.0,
            };
            hle_x3daudio_calculate(handle.as_ptr(), &listener, &emitter, flags, &mut dsp);
            let doppler_receding = dsp.doppler_factor;
            assert!(
                doppler_receding < 1.0,
                "receding emitter should lower doppler < 1.0, got {doppler_receding}"
            );

            // 4. NaN inputs remain finite and safe.
            emitter.position = X3DAudioVector {
                x: f32::NAN,
                y: f32::INFINITY,
                z: f32::NEG_INFINITY,
            };
            emitter.velocity = X3DAudioVector {
                x: f32::NAN,
                y: 0.0,
                z: 0.0,
            };
            hle_x3daudio_calculate(handle.as_ptr(), &listener, &emitter, flags, &mut dsp);
            assert!(matrix[0].is_finite() && matrix[1].is_finite());
            assert!({ dsp.doppler_factor }.is_finite());
            assert!({ dsp.emitter_to_listener_distance }.is_finite());

            // 5. Multichannel (5.1) panning keeps right-side speakers louder than left.
            let mask_51 = SPEAKER_FRONT_LEFT
                | SPEAKER_FRONT_RIGHT
                | SPEAKER_FRONT_CENTER
                | SPEAKER_LOW_FREQUENCY
                | SPEAKER_BACK_LEFT
                | SPEAKER_BACK_RIGHT;
            let mut handle_51 = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
            assert_eq!(
                hle_x3daudio_initialize(mask_51, X3DAUDIO_SPEED_OF_SOUND, handle_51.as_mut_ptr()),
                S_OK
            );
            let mut matrix_51 = [0.0f32; 6];
            let mut dsp_51 = X3DAudioDspSettings {
                p_matrix_coefficients: matrix_51.as_mut_ptr(),
                src_channel_count: 1,
                dst_channel_count: 6,
                ..X3DAudioDspSettings::default()
            };
            emitter.position = X3DAudioVector {
                x: 8.0,
                y: 0.0,
                z: 2.0,
            };
            emitter.velocity = X3DAudioVector::default();
            hle_x3daudio_calculate(
                handle_51.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX | X3DAUDIO_CALCULATE_ZEROCENTER,
                &mut dsp_51,
            );
            assert!(matrix_51[1] > matrix_51[0], "FR should exceed FL");
            assert!(matrix_51[2].abs() < 1e-6, "ZEROCENTER keeps FC silent");
            assert!(
                matrix_51[3].abs() < 1e-6,
                "LFE silent without REDIRECT_TO_LFE"
            );
        }
    }

    #[test]
    fn x3daudio_inverse_square_curves_quad_71_elevation_doppler_and_fuzz() {
        unsafe {
            let listener = X3DAudioListener::default();

            // 1. Inverse-square default falloff matches 1 / (1 + (d/scaler)^2).
            let mut h_stereo = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
            assert_eq!(
                hle_x3daudio_initialize(
                    SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT,
                    X3DAUDIO_SPEED_OF_SOUND,
                    h_stereo.as_mut_ptr()
                ),
                S_OK
            );
            let mut emitter = X3DAudioEmitter {
                position: X3DAudioVector {
                    x: 0.0,
                    y: 0.0,
                    z: 2.0,
                },
                curve_distance_scaler: 1.0,
                ..X3DAudioEmitter::default()
            };
            let mut m1 = [0.0f32; 1];
            let mut dsp1 = X3DAudioDspSettings {
                p_matrix_coefficients: m1.as_mut_ptr(),
                src_channel_count: 1,
                dst_channel_count: 1,
                ..X3DAudioDspSettings::default()
            };
            hle_x3daudio_calculate(
                h_stereo.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX
                    | X3DAUDIO_CALCULATE_LPF_DIRECT
                    | X3DAUDIO_CALCULATE_LPF_REVERB,
                &mut dsp1,
            );
            assert!(
                (m1[0] - 0.2).abs() < 1e-4,
                "expected inverse-square 1/(1+2^2)=0.2, got {}",
                m1[0]
            );
            assert!(
                { dsp1.lpf_direct_coefficient } > 0.0 && { dsp1.lpf_direct_coefficient } <= 1.0
            );
            assert!(
                { dsp1.lpf_reverb_coefficient } > 0.0 && { dsp1.lpf_reverb_coefficient } <= 1.0
            );

            // 2. Custom volume, LFE, LPF direct, and LPF reverb curves are interpolated.
            let vol_pts = [
                X3DAudioDistanceCurvePoint {
                    distance: 0.0,
                    dsp_setting: 1.0,
                },
                X3DAudioDistanceCurvePoint {
                    distance: 1.0,
                    dsp_setting: 0.0,
                },
            ];
            let vol_curve = X3DAudioDistanceCurve {
                p_points: vol_pts.as_ptr(),
                point_count: 2,
            };
            let lpf_pts = [
                X3DAudioDistanceCurvePoint {
                    distance: 0.0,
                    dsp_setting: 0.8,
                },
                X3DAudioDistanceCurvePoint {
                    distance: 1.0,
                    dsp_setting: 0.2,
                },
            ];
            let lpf_curve = X3DAudioDistanceCurve {
                p_points: lpf_pts.as_ptr(),
                point_count: 2,
            };
            let rev_pts = [
                X3DAudioDistanceCurvePoint {
                    distance: 0.0,
                    dsp_setting: 0.1,
                },
                X3DAudioDistanceCurvePoint {
                    distance: 1.0,
                    dsp_setting: 0.9,
                },
            ];
            let rev_curve = X3DAudioDistanceCurve {
                p_points: rev_pts.as_ptr(),
                point_count: 2,
            };
            emitter.position = X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: 5.0,
            };
            emitter.curve_distance_scaler = 10.0;
            emitter.p_volume_curve = &vol_curve;
            emitter.p_lfe_curve = &vol_curve;
            emitter.p_lpf_direct_curve = &lpf_curve;
            emitter.p_lpf_reverb_curve = &lpf_curve;
            emitter.p_reverb_curve = &rev_curve;
            hle_x3daudio_calculate(
                h_stereo.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX
                    | X3DAUDIO_CALCULATE_LPF_DIRECT
                    | X3DAUDIO_CALCULATE_LPF_REVERB
                    | X3DAUDIO_CALCULATE_REVERB,
                &mut dsp1,
            );
            assert!((m1[0] - 0.5).abs() < 1e-4);
            assert!(({ dsp1.lpf_direct_coefficient } - 0.5).abs() < 1e-4);
            assert!(({ dsp1.lpf_reverb_coefficient } - 0.5).abs() < 1e-4);
            assert!(({ dsp1.reverb_level } - 0.5).abs() < 1e-4);

            // 3. Quad front/back/left/right panning + ITD delay times.
            let mask_quad =
                SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT | SPEAKER_BACK_LEFT | SPEAKER_BACK_RIGHT;
            let mut h_quad = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
            assert_eq!(
                hle_x3daudio_initialize(mask_quad, X3DAUDIO_SPEED_OF_SOUND, h_quad.as_mut_ptr()),
                S_OK
            );
            let mut m_quad = [0.0f32; 4];
            let mut d_quad = [0.0f32; 4];
            let mut dsp_quad = X3DAudioDspSettings {
                p_matrix_coefficients: m_quad.as_mut_ptr(),
                p_delay_times: d_quad.as_mut_ptr(),
                src_channel_count: 1,
                dst_channel_count: 4,
                ..X3DAudioDspSettings::default()
            };
            emitter = X3DAudioEmitter {
                position: X3DAudioVector {
                    x: 0.0,
                    y: 0.0,
                    z: -10.0,
                },
                curve_distance_scaler: 10.0,
                ..X3DAudioEmitter::default()
            };
            hle_x3daudio_calculate(
                h_quad.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX | X3DAUDIO_CALCULATE_DELAY,
                &mut dsp_quad,
            );
            assert!(
                m_quad[2] > m_quad[0] && m_quad[3] > m_quad[1],
                "back > front for -Z"
            );
            assert!(
                d_quad[2] < d_quad[0] && d_quad[3] < d_quad[1],
                "back delay < front delay"
            );

            // Overhead (+Y) emitter blends smoothly across all quad speakers.
            emitter.position = X3DAudioVector {
                x: 0.0,
                y: 10.0,
                z: 0.0,
            };
            hle_x3daudio_calculate(
                h_quad.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX,
                &mut dsp_quad,
            );
            assert!((m_quad[0] - m_quad[1]).abs() < 1e-4);
            assert!((m_quad[0] - m_quad[2]).abs() < 1e-4);
            assert!((m_quad[0] - m_quad[3]).abs() < 1e-4);

            // 4. 7.1 panning puts side-right loudest for +X emitter and populates LFE when requested.
            let mask_71 = SPEAKER_FRONT_LEFT
                | SPEAKER_FRONT_RIGHT
                | SPEAKER_FRONT_CENTER
                | SPEAKER_LOW_FREQUENCY
                | SPEAKER_BACK_LEFT
                | SPEAKER_BACK_RIGHT
                | SPEAKER_SIDE_LEFT
                | SPEAKER_SIDE_RIGHT;
            let mut h_71 = [0u8; X3DAUDIO_HANDLE_BYTESIZE];
            assert_eq!(
                hle_x3daudio_initialize(mask_71, X3DAUDIO_SPEED_OF_SOUND, h_71.as_mut_ptr()),
                S_OK
            );
            let mut m_71 = [0.0f32; 8];
            let mut d_71 = [0.0f32; 8];
            let mut dsp_71 = X3DAudioDspSettings {
                p_matrix_coefficients: m_71.as_mut_ptr(),
                p_delay_times: d_71.as_mut_ptr(),
                src_channel_count: 1,
                dst_channel_count: 8,
                ..X3DAudioDspSettings::default()
            };
            emitter.position = X3DAudioVector {
                x: 10.0,
                y: 0.0,
                z: 0.0,
            };
            hle_x3daudio_calculate(
                h_71.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_MATRIX
                    | X3DAUDIO_CALCULATE_DELAY
                    | X3DAUDIO_CALCULATE_REDIRECT_TO_LFE,
                &mut dsp_71,
            );
            assert!(
                m_71[7] > m_71[1] && m_71[7] > m_71[5],
                "SR should dominate FR/BR"
            );
            assert!(m_71[7] > m_71[6], "SR should dominate SL");
            assert!(m_71[3] > 0.0, "LFE populated with REDIRECT_TO_LFE");
            assert!(d_71.iter().all(|v| v.is_finite() && *v >= 0.0));

            // 5. Supersonic Doppler approaching/receding clamps safely without div-by-zero or NaN.
            emitter.position = X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: 10.0,
            };
            emitter.velocity = X3DAudioVector {
                x: 0.0,
                y: 0.0,
                z: -1000.0,
            };
            hle_x3daudio_calculate(
                h_stereo.as_ptr(),
                &listener,
                &emitter,
                X3DAUDIO_CALCULATE_DOPPLER,
                &mut dsp1,
            );
            assert!(
                { dsp1.doppler_factor }.is_finite() && { dsp1.doppler_factor } > 1.0 && {
                    dsp1.doppler_factor
                } <= 100.0
            );

            // 6. Zero-distance & fuzz safety across extreme/NaN vectors.
            let fuzz_vals = [
                0.0f32,
                1e-30,
                -1e30,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ];
            let mut m2 = [0.0f32; 2];
            let mut d2 = [0.0f32; 2];
            let mut dsp2 = X3DAudioDspSettings {
                p_matrix_coefficients: m2.as_mut_ptr(),
                p_delay_times: d2.as_mut_ptr(),
                src_channel_count: 1,
                dst_channel_count: 2,
                ..X3DAudioDspSettings::default()
            };
            let all_flags = X3DAUDIO_CALCULATE_MATRIX
                | X3DAUDIO_CALCULATE_DELAY
                | X3DAUDIO_CALCULATE_LPF_DIRECT
                | X3DAUDIO_CALCULATE_LPF_REVERB
                | X3DAUDIO_CALCULATE_REVERB
                | X3DAUDIO_CALCULATE_DOPPLER
                | X3DAUDIO_CALCULATE_EMITTER_ANGLE;
            for &fx in &fuzz_vals {
                for &fy in &fuzz_vals {
                    emitter.position = X3DAudioVector {
                        x: fx,
                        y: fy,
                        z: 0.0,
                    };
                    emitter.velocity = X3DAudioVector {
                        x: fy,
                        y: fx,
                        z: fx,
                    };
                    emitter.inner_radius = fx;
                    emitter.curve_distance_scaler = fy;
                    emitter.doppler_scaler = fx;
                    hle_x3daudio_calculate(
                        h_stereo.as_ptr(),
                        &listener,
                        &emitter,
                        all_flags,
                        &mut dsp2,
                    );
                    assert!(m2.iter().all(|v| v.is_finite() && *v >= 0.0));
                    assert!(d2.iter().all(|v| v.is_finite() && *v >= 0.0));
                    assert!({ dsp2.doppler_factor }.is_finite() && { dsp2.doppler_factor } >= 0.01);
                    assert!({ dsp2.lpf_direct_coefficient }.is_finite());
                    assert!({ dsp2.lpf_reverb_coefficient }.is_finite());
                    assert!({ dsp2.reverb_level }.is_finite());
                    assert!({ dsp2.emitter_to_listener_angle }.is_finite());
                    assert!({ dsp2.emitter_to_listener_distance }.is_finite());
                }
            }
        }
    }

    #[test]
    fn entry578_send_list_rejects_non_canonical_pointer() {
        let mut xa2: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let bad_sends = XAudio2VoiceSends {
                send_count: 1,
                p_sends: 0x645F_3FA8_0000_0000usize as *const XAudio2SendDescriptor,
            };
            let fmt = XAudio2WaveFormatEx {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: 2,
                n_samples_per_sec: 48_000,
                n_avg_bytes_per_sec: 48_000 * 4,
                n_block_align: 4,
                w_bits_per_sample: 16,
                cb_size: 0,
            };
            let vtbl = *(xa2 as *const *const *const c_void);
            let create_src: unsafe extern "win64" fn(
                *mut c_void,
                *mut *mut c_void,
                *const XAudio2WaveFormatEx,
                u32,
                f32,
                *mut c_void,
                *const XAudio2VoiceSends,
                *const XAudio2EffectChain,
            ) -> i32 = std::mem::transmute(*vtbl.add(5));
            let mut src: *mut c_void = ptr::null_mut();
            let hr = create_src(
                xa2,
                &mut src,
                &fmt,
                0,
                2.0,
                ptr::null_mut(),
                &bad_sends,
                ptr::null(),
            );
            assert_eq!(hr, E_POINTER);
            assert!(src.is_null());

            let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(release(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_send_graph_cycle_rejection_and_null_reset() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            // Second engine to verify cross-engine voice pointers are rejected.
            let mut xa2_other: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2_other, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master_other: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2_other).create_mastering_voice)(
                    xa2_other,
                    &mut master_other,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            let mut sub_a: *mut c_void = ptr::null_mut();
            let mut sub_b: *mut c_void = ptr::null_mut();
            let mut sub_c: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub_a,
                    2,
                    48_000,
                    0,
                    0,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub_b,
                    2,
                    48_000,
                    0,
                    1,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub_c,
                    2,
                    48_000,
                    0,
                    0,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            // Self-send rejected.
            let self_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_a,
            };
            let self_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &self_desc,
            };
            assert_eq!(
                (voice_vtbl(sub_a).set_output_voices)(sub_a, &self_list),
                XAUDIO2_E_INVALID_CALL
            );

            // Same-stage send rejected (stage 0 -> stage 0).
            let same_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_c,
            };
            let same_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &same_desc,
            };
            assert_eq!(
                (voice_vtbl(sub_a).set_output_voices)(sub_a, &same_list),
                XAUDIO2_E_INVALID_CALL
            );

            // Forward send sub_a (stage 0) -> sub_b (stage 1) succeeds.
            let fwd_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_b,
            };
            let fwd_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &fwd_desc,
            };
            assert_eq!(
                (voice_vtbl(sub_a).set_output_voices)(sub_a, &fwd_list),
                S_OK
            );

            // Backward/cycle send sub_b (stage 1) -> sub_a (stage 0) rejected.
            let back_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_a,
            };
            let back_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &back_desc,
            };
            assert_eq!(
                (voice_vtbl(sub_b).set_output_voices)(sub_b, &back_list),
                XAUDIO2_E_INVALID_CALL
            );

            // Cross-engine voice pointer rejected even with colliding voice_id.
            let cross_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: master_other,
            };
            let cross_list = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &cross_desc,
            };
            assert_eq!(
                (voice_vtbl(sub_a).set_output_voices)(sub_a, &cross_list),
                XAUDIO2_E_INVALID_CALL
            );

            // Mastering voice cannot have output voices set.
            assert_eq!(
                (voice_vtbl(master).set_output_voices)(master, ptr::null()),
                XAUDIO2_E_INVALID_CALL
            );

            // Empty send list (SendCount == 0) silences source voice; NULL resets to mastering.
            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            let pcm: Vec<u8> = (0..128).flat_map(|_| 0.5f32.to_le_bytes()).collect();
            let buf = XAudio2Buffer {
                audio_bytes: pcm.len() as u32,
                p_audio_data: pcm.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

            let empty_list = XAudio2VoiceSends {
                send_count: 0,
                p_sends: ptr::null(),
            };
            assert_eq!((voice_vtbl(sv).set_output_voices)(sv, &empty_list), S_OK);
            let mut out = [1.0f32; 16 * 2];
            assert_eq!(render_frames(xa2, &mut out), 16);
            assert!(out.iter().all(|&s| s.abs() < 1e-6));

            // NULL send list resets back to default mastering voice.
            assert_eq!((voice_vtbl(sv).set_output_voices)(sv, ptr::null()), S_OK);
            assert_eq!(render_frames(xa2, &mut out), 16);
            assert!((out[0] - 0.5).abs() < 1e-4 && (out[1] - 0.5).abs() < 1e-4);

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(sub_a).destroy_voice)(sub_a);
            (voice_vtbl(sub_b).destroy_voice)(sub_b);
            (voice_vtbl(sub_c).destroy_voice)(sub_c);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
            (voice_vtbl(master_other).destroy_voice)(master_other);
            assert_eq!((xa2_vtbl(xa2_other).release)(xa2_other), 0);
        }
    }

    #[test]
    fn xaudio2_output_matrix_upmix_and_bounds() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    6,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            // Stereo source -> 5.1 mastering voice.
            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 2, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            let mut sv2: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv2,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            // Routing matrix to a Source voice must be rejected.
            let dummy_mat = [1.0f32, 0.0, 0.0, 1.0];
            assert_eq!(
                (voice_vtbl(sv).set_output_matrix)(sv, sv2, 2, 2, dummy_mat.as_ptr(), 0),
                XAUDIO2_E_INVALID_CALL
            );

            // Stereo -> 5.1 matrix (row-major: 6 rows x 2 cols):
            // FL=L, FR=R, C=0.5*L+0.5*R, LFE=0.25*L, SL=0.5*L, SR=0.5*R.
            let mat_51: [f32; 12] = [
                1.0, 0.0, // FL
                0.0, 1.0, // FR
                0.5, 0.5, // C
                0.25, 0.0, // LFE
                0.5, 0.0, // SL
                0.0, 0.5, // SR
            ];
            assert_eq!(
                (voice_vtbl(sv).set_output_matrix)(
                    sv,
                    ptr::null_mut(),
                    2,
                    6,
                    mat_51.as_ptr(),
                    XAUDIO2_COMMIT_NOW
                ),
                S_OK
            );
            let mut readback = [0.0f32; 12];
            (voice_vtbl(sv).get_output_matrix)(sv, ptr::null_mut(), 2, 6, readback.as_mut_ptr());
            for i in 0..12 {
                assert!((readback[i] - mat_51[i]).abs() < 1e-6);
            }

            // Oversized bogus dimensions in GetOutputMatrix must not allocate or panic.
            let mut tiny = [0.0f32; 4];
            (voice_vtbl(sv).get_output_matrix)(
                sv,
                ptr::null_mut(),
                10_000,
                10_000,
                tiny.as_mut_ptr(),
            );

            let pcm: Vec<u8> = (0..16)
                .flat_map(|_| {
                    [0.8f32.to_le_bytes(), 0.4f32.to_le_bytes()]
                        .into_iter()
                        .flatten()
                })
                .collect();
            let buf = XAudio2Buffer {
                audio_bytes: pcm.len() as u32,
                p_audio_data: pcm.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);
            let mut out = [0.0f32; 8 * 6];
            assert_eq!(render_frames(xa2, &mut out), 8);
            assert!((out[0] - 0.8).abs() < 1e-4, "FL={}", out[0]);
            assert!((out[1] - 0.4).abs() < 1e-4, "FR={}", out[1]);
            assert!((out[2] - 0.6).abs() < 1e-4, "C={}", out[2]);
            assert!((out[3] - 0.2).abs() < 1e-4, "LFE={}", out[3]);
            assert!((out[4] - 0.4).abs() < 1e-4, "SL={}", out[4]);
            assert!((out[5] - 0.2).abs() < 1e-4, "SR={}", out[5]);

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(sv2).destroy_voice)(sv2);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_effect_chain_lifecycle_and_deferred_ops() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );
            let mut sub: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub,
                    2,
                    48_000,
                    0,
                    0,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            let descs = [
                XAudio2EffectDescriptor {
                    p_effect: ptr::null_mut(),
                    initial_state: 1,
                    output_channels: 2,
                },
                XAudio2EffectDescriptor {
                    p_effect: ptr::null_mut(),
                    initial_state: 0,
                    output_channels: 2,
                },
            ];
            let chain = XAudio2EffectChain {
                effect_count: 2,
                p_effect_descriptors: descs.as_ptr(),
            };
            assert_eq!((voice_vtbl(sub).set_effect_chain)(sub, &chain), S_OK);

            let mut enabled = 0i32;
            (voice_vtbl(sub).get_effect_state)(sub, 0, &mut enabled);
            assert_eq!(enabled, 1);
            (voice_vtbl(sub).get_effect_state)(sub, 1, &mut enabled);
            assert_eq!(enabled, 0);

            // Out-of-range effect index rejected.
            assert_eq!(
                (voice_vtbl(sub).enable_effect)(sub, 2, XAUDIO2_COMMIT_NOW),
                XAUDIO2_E_INVALID_CALL
            );

            // Deferred enable + parameter update.
            let params = [1.0f32, 2.0f32, 3.0f32];
            assert_eq!((voice_vtbl(sub).enable_effect)(sub, 1, 9), S_OK);
            assert_eq!(
                (voice_vtbl(sub).set_effect_parameters)(
                    sub,
                    1,
                    params.as_ptr().cast(),
                    std::mem::size_of_val(&params) as u32,
                    9
                ),
                S_OK
            );
            (voice_vtbl(sub).get_effect_state)(sub, 1, &mut enabled);
            assert_eq!(enabled, 0);

            assert_eq!((xa2_vtbl(xa2).commit_changes)(xa2, 9), S_OK);
            (voice_vtbl(sub).get_effect_state)(sub, 1, &mut enabled);
            assert_eq!(enabled, 1);

            let mut read_params = [0.0f32; 3];
            assert_eq!(
                (voice_vtbl(sub).get_effect_parameters)(sub, 1, read_params.as_mut_ptr().cast(), 4),
                E_INVALIDARG
            );
            assert_eq!(
                (voice_vtbl(sub).get_effect_parameters)(
                    sub,
                    1,
                    read_params.as_mut_ptr().cast(),
                    std::mem::size_of_val(&read_params) as u32
                ),
                S_OK
            );
            assert_eq!(read_params, params);

            // Disable immediately.
            assert_eq!(
                (voice_vtbl(sub).disable_effect)(sub, 0, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            (voice_vtbl(sub).get_effect_state)(sub, 0, &mut enabled);
            assert_eq!(enabled, 0);

            // Replace chain with NULL clears effects and stale deferred ops.
            assert_eq!((voice_vtbl(sub).enable_effect)(sub, 0, 12), S_OK);
            assert_eq!((voice_vtbl(sub).set_effect_chain)(sub, ptr::null()), S_OK);
            assert_eq!((xa2_vtbl(xa2).commit_changes)(xa2, 12), S_OK);
            (voice_vtbl(sub).get_effect_state)(sub, 0, &mut enabled);
            assert_eq!(enabled, 0);

            (voice_vtbl(sub).destroy_voice)(sub);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_streaming_loops_flush_and_callback_order() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            let cb = new_recording_cb();
            let cb_raw = (&*cb as *const RecordingCallback) as *mut c_void;
            let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    cb_raw,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            // Buffer 1: play frames 8..24 with loop 8..16 once (LoopCount=1), ctx=1.
            let pcm1: Vec<u8> = (0..32)
                .flat_map(|i| (i as f32 / 32.0).to_le_bytes())
                .collect();
            let b1 = XAudio2Buffer {
                audio_bytes: pcm1.len() as u32,
                p_audio_data: pcm1.as_ptr(),
                play_begin: 8,
                play_length: 16,
                loop_begin: 8,
                loop_length: 8,
                loop_count: 1,
                p_context: 1usize as *mut c_void,
                ..XAudio2Buffer::default()
            };
            // Buffer 2: 16 frames, ctx=2, marked EOS via Discontinuity().
            let pcm2: Vec<u8> = (0..16).flat_map(|_| 0.4f32.to_le_bytes()).collect();
            let b2 = XAudio2Buffer {
                audio_bytes: pcm2.len() as u32,
                p_audio_data: pcm2.as_ptr(),
                p_context: 2usize as *mut c_void,
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &b1, ptr::null()),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &b2, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).discontinuity)(sv), S_OK);
            assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

            let mut out = [0.0f32; 64 * 2];
            assert_eq!(render_frames(xa2, &mut out), 64);

            let ev = cb.events.borrow();
            let expected = [
                "PassStart",
                "BufferStart(1)",
                "LoopEnd(1)",
                "BufferEnd(1)",
                "BufferStart(2)",
                "BufferEnd(2)",
                "StreamEnd",
                "PassEnd",
            ];
            assert_eq!(ev.as_slice(), &expected);
            drop(ev);

            // Flush mid-playback clears queue and resets owned memory accounting.
            assert_eq!(
                (voice_vtbl(sv).submit_source_buffer)(sv, &b2, ptr::null()),
                S_OK
            );
            assert_eq!((voice_vtbl(sv).flush_source_buffers)(sv), S_OK);
            let mut st = XAudio2VoiceState::default();
            (voice_vtbl(sv).get_state)(sv, &mut st, 0);
            assert_eq!({ st.buffers_queued }, 0);
            let mut perf = XAudio2PerformanceData::default();
            (xa2_vtbl(xa2).get_performance_data)(xa2, &mut perf);
            assert_eq!({ perf.memory_usage_in_bytes }, 0);

            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_fuzz_1000_waveformat_and_buffer_no_panics() {
        let mut seed = 0x6780_A0D1_0F02_CAFEu64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );
            let valid_fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 2, 48_000, 32);
            let mut sv: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv,
                    &valid_fmt,
                    0,
                    4.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );

            let scratch = [0xABu8; 256];
            for i in 0..1000usize {
                let r = next_u64();
                let mut raw = [0u8; 40];
                for chunk in raw.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&next_u64().to_le_bytes());
                }
                if i % 5 == 0 {
                    raw[0..2].copy_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
                    raw[16..18].copy_from_slice(&(r as u16 % 32).to_le_bytes());
                }
                let mut tmp_sv: *mut c_void = ptr::null_mut();
                let hr = (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut tmp_sv,
                    raw.as_ptr().cast::<XAudio2WaveFormatEx>(),
                    (r >> 16) as u32,
                    f32::from_bits((r >> 32) as u32),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                );
                if hr == S_OK && !tmp_sv.is_null() {
                    (voice_vtbl(tmp_sv).destroy_voice)(tmp_sv);
                }

                let buf = XAudio2Buffer {
                    flags: if (r & 1) != 0 {
                        XAUDIO2_END_OF_STREAM
                    } else {
                        0
                    },
                    audio_bytes: (r as u32) % (scratch.len() as u32 + 32),
                    p_audio_data: if (r & 2) != 0 {
                        scratch.as_ptr()
                    } else {
                        ptr::null()
                    },
                    play_begin: ((r >> 8) as u32) % 64,
                    play_length: ((r >> 14) as u32) % 64,
                    loop_begin: ((r >> 20) as u32) % 64,
                    loop_length: ((r >> 26) as u32) % 64,
                    loop_count: ((r >> 32) as u32) % 260,
                    p_context: i as *mut c_void,
                };
                let _ = (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null());
                if i % 16 == 15 {
                    let _ = (voice_vtbl(sv).flush_source_buffers)(sv);
                }
            }

            let _ = (voice_vtbl(sv).flush_source_buffers)(sv);
            (voice_vtbl(sv).destroy_voice)(sv);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }

    #[test]
    fn xaudio2_non_48k_source_rates_resample_and_report_samples_played() {
        unsafe {
            for rate in [22_050u32, 44_100, 96_000] {
                let mut xa2: *mut c_void = ptr::null_mut();
                assert_eq!(
                    hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                    S_OK
                );
                let mut master: *mut c_void = ptr::null_mut();
                assert_eq!(
                    (xa2_vtbl(xa2).create_mastering_voice)(
                        xa2,
                        &mut master,
                        2,
                        48_000,
                        0,
                        ptr::null(),
                        ptr::null(),
                        0
                    ),
                    S_OK
                );
                let fmt = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, rate, 32);
                let mut sv: *mut c_void = ptr::null_mut();
                assert_eq!(
                    (xa2_vtbl(xa2).create_source_voice)(
                        xa2,
                        &mut sv,
                        &fmt,
                        0,
                        2.0,
                        ptr::null_mut(),
                        ptr::null(),
                        ptr::null()
                    ),
                    S_OK
                );

                // ~10.4 ms of constant 0.25 mono float at `rate`, enough to
                // cover 484 frames at 48 kHz even for the 22.05 kHz source.
                let src_frames = (u64::from(rate) * 500 / 48_000) as usize;
                let pcm: Vec<u8> = (0..src_frames)
                    .flat_map(|_| 0.25f32.to_le_bytes())
                    .collect();
                let buf = XAudio2Buffer {
                    audio_bytes: pcm.len() as u32,
                    p_audio_data: pcm.as_ptr(),
                    ..XAudio2Buffer::default()
                };
                assert_eq!(
                    (voice_vtbl(sv).submit_source_buffer)(sv, &buf, ptr::null()),
                    S_OK
                );
                assert_eq!((voice_vtbl(sv).start)(sv, 0, XAUDIO2_COMMIT_NOW), S_OK);

                let mut out = [0.0f32; 484 * 2];
                assert_eq!(render_frames(xa2, &mut out), 484);
                for (f, pair) in out.chunks_exact(2).enumerate() {
                    assert!(
                        (pair[0] - 0.25).abs() < 1e-4 && (pair[1] - 0.25).abs() < 1e-4,
                        "rate={rate} frame={f} L={} R={}",
                        pair[0],
                        pair[1]
                    );
                }
                let mut st = XAudio2VoiceState::default();
                (voice_vtbl(sv).get_state)(sv, &mut st, 0);
                let queued = st.buffers_queued;
                let played = st.samples_played;
                let expected_played = (484u64 * u64::from(rate)) / 48_000;
                assert!(queued <= 1, "rate={rate} queued={queued}");
                assert!(
                    played + 2 >= expected_played && played <= src_frames as u64,
                    "rate={rate} samples_played={played} expected~{expected_played}"
                );

                (voice_vtbl(sv).destroy_voice)(sv);
                (voice_vtbl(master).destroy_voice)(master);
                assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
            }
        }
    }

    #[test]
    fn xaudio2_non_48k_submix_rate_conversion_and_mono_stereo_routing() {
        unsafe {
            let mut xa2: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_xaudio2_create(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR),
                S_OK
            );
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_mastering_voice)(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                S_OK
            );

            // Two submix voices with distinct input rates:
            // sub_22k (1ch, 22.05 kHz, stage 0) -> sub_44k (2ch, 44.1 kHz, stage 1) -> master (2ch, 48 kHz).
            let mut sub_44k: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub_44k,
                    2,
                    44_100,
                    0,
                    1,
                    ptr::null(),
                    ptr::null()
                ),
                S_OK
            );
            let send_22_to_44 = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_44k,
            };
            let sends_22 = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &send_22_to_44,
            };
            let mut sub_22k: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_submix_voice)(
                    xa2,
                    &mut sub_22k,
                    1,
                    22_050,
                    0,
                    0,
                    &sends_22,
                    ptr::null()
                ),
                S_OK
            );

            // Mono 22.05 kHz source routed through both submixes (mono -> stereo upmix).
            let send_to_sub_22k = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_22k,
            };
            let sends_mono = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &send_to_sub_22k,
            };
            let fmt_22k_mono = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 1, 22_050, 32);
            let mut sv_mono: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv_mono,
                    &fmt_22k_mono,
                    0,
                    2.0,
                    ptr::null_mut(),
                    &sends_mono,
                    ptr::null()
                ),
                S_OK
            );

            // Stereo 96 kHz source routed directly into the 44.1 kHz submix.
            let send_to_sub_44k = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_44k,
            };
            let sends_96k = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &send_to_sub_44k,
            };
            let fmt_96k_stereo = make_wave_fmt(WAVE_FORMAT_IEEE_FLOAT, 2, 96_000, 32);
            let mut sv_96k: *mut c_void = ptr::null_mut();
            assert_eq!(
                (xa2_vtbl(xa2).create_source_voice)(
                    xa2,
                    &mut sv_96k,
                    &fmt_96k_stereo,
                    0,
                    2.0,
                    ptr::null_mut(),
                    &sends_96k,
                    ptr::null()
                ),
                S_OK
            );

            let mono_pcm: Vec<u8> = (0..2_205).flat_map(|_| 0.25f32.to_le_bytes()).collect();
            let buf_mono = XAudio2Buffer {
                audio_bytes: mono_pcm.len() as u32,
                p_audio_data: mono_pcm.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv_mono).submit_source_buffer)(sv_mono, &buf_mono, ptr::null()),
                S_OK
            );
            let stereo_pcm: Vec<u8> = (0..9_600)
                .flat_map(|_| {
                    [0.1f32.to_le_bytes(), (-0.1f32).to_le_bytes()]
                        .into_iter()
                        .flatten()
                })
                .collect();
            let buf_96k = XAudio2Buffer {
                audio_bytes: stereo_pcm.len() as u32,
                p_audio_data: stereo_pcm.as_ptr(),
                ..XAudio2Buffer::default()
            };
            assert_eq!(
                (voice_vtbl(sv_96k).submit_source_buffer)(sv_96k, &buf_96k, ptr::null()),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(sv_mono).start)(sv_mono, 0, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            assert_eq!(
                (voice_vtbl(sv_96k).start)(sv_96k, 0, XAUDIO2_COMMIT_NOW),
                S_OK
            );

            // L = 0.25 (mono upmix) + 0.1 = 0.35, R = 0.25 - 0.1 = 0.15.
            let mut out = [0.0f32; 128 * 2];
            assert_eq!(render_frames(xa2, &mut out), 128);
            for (f, pair) in out.chunks_exact(2).enumerate() {
                assert!(
                    (pair[0] - 0.35).abs() < 1e-4 && (pair[1] - 0.15).abs() < 1e-4,
                    "frame={f} L={} R={}",
                    pair[0],
                    pair[1]
                );
            }

            let mut perf = XAudio2PerformanceData::default();
            (xa2_vtbl(xa2).get_performance_data)(xa2, &mut perf);
            let active_source_voice_count = perf.active_source_voice_count;
            let active_submix_voice_count = perf.active_submix_voice_count;
            let active_resampler_count = perf.active_resampler_count;
            assert_eq!(active_source_voice_count, 2);
            assert_eq!(active_submix_voice_count, 2);
            assert!(
                active_resampler_count >= 3,
                "resamplers={active_resampler_count}"
            );

            // Submix gain applies after rate conversion and channel upmix.
            assert_eq!(
                (voice_vtbl(sub_44k).set_volume)(sub_44k, 0.5, XAUDIO2_COMMIT_NOW),
                S_OK
            );
            assert_eq!(render_frames(xa2, &mut out), 128);
            assert!((out[0] - 0.175).abs() < 1e-4, "L={}", out[0]);
            assert!((out[1] - 0.075).abs() < 1e-4, "R={}", out[1]);

            (voice_vtbl(sv_mono).destroy_voice)(sv_mono);
            (voice_vtbl(sv_96k).destroy_voice)(sv_96k);
            (voice_vtbl(sub_22k).destroy_voice)(sub_22k);
            (voice_vtbl(sub_44k).destroy_voice)(sub_44k);
            (voice_vtbl(master).destroy_voice)(master);
            assert_eq!((xa2_vtbl(xa2).release)(xa2), 0);
        }
    }
}
