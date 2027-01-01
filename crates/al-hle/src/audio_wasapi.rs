#![cfg_attr(not(target_os = "linux"), allow(dead_code))]
//! Cross-platform `AudioSink` trait, deterministic `CaptureAudioSink`, live
//! Windows `WASAPI` / Linux `ALSA` 48 kHz stereo `f32` audio output, guest COM
//! `IMMDeviceEnumerator` / `IAudioClient` / `IAudioRenderClient` bridge, and
//! pure-Rust `winmm` `waveOut*` playback engine.
// Spec: https://learn.microsoft.com/en-us/windows/win32/coreaudio/wasapi

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Canonical output sample rate (48 kHz) matching `AudioMixerEngine`.
pub const WASAPI_SAMPLE_RATE_HZ: u32 = 48_000;
/// Stereo channel count (`Left`, `Right`).
pub const WASAPI_CHANNELS: usize = 2;
/// Maximum stereo frame capacity accepted by [`CaptureAudioSink::new`] (anti-OOM cap).
pub const MAX_CAPTURE_SINK_FRAMES: usize = 262_144;
/// Maximum resampled 48 kHz stereo frames produced by a single [`mix_to_stereo_48k`] call.
pub const MAX_RESAMPLED_STEREO_FRAMES: usize = 1_048_576;

/// Cross-platform audio output sink interface driven by `AudioMixerEngine`.
pub trait AudioSink: Send {
    /// Configured output sample rate in Hz (48,000 Hz).
    fn sample_rate_hz(&self) -> u32;
    /// Output channel count (2 for interleaved stereo).
    fn channels(&self) -> usize;
    /// Writes interleaved stereo `f32` samples (`len % 2 == 0`) to the sink,
    /// returning the number of stereo frames accepted.
    fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String>;
    /// Total sink buffer underruns observed since creation.
    fn underrun_count(&self) -> u64;
    /// Total stereo frames accepted by the sink.
    fn frames_written(&self) -> u64;
    /// Active audio backend identifier (`"wasapi"`, `"alsa"` or `"capture_ring"`).
    fn backend_name(&self) -> &'static str {
        "capture_ring"
    }
}

/// Deterministic cross-platform ring sink used on Linux, headless CI, and unit tests.
#[derive(Debug, Clone)]
pub struct CaptureAudioSink {
    sample_rate_hz: u32,
    capacity_frames: usize,
    ring: VecDeque<f32>,
    frames_written: u64,
    underrun_count: u64,
    overrun_count: u64,
    peak_abs: f32,
}

impl CaptureAudioSink {
    /// Creates a bounded 48 kHz stereo `CaptureAudioSink` holding `capacity_frames` stereo frames
    /// (clamped to `[1, MAX_CAPTURE_SINK_FRAMES]`).
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        let cap = capacity_frames.clamp(1, MAX_CAPTURE_SINK_FRAMES);
        Self {
            sample_rate_hz: WASAPI_SAMPLE_RATE_HZ,
            capacity_frames: cap,
            ring: VecDeque::with_capacity(cap.saturating_mul(WASAPI_CHANNELS)),
            frames_written: 0,
            underrun_count: 0,
            overrun_count: 0,
            peak_abs: 0.0,
        }
    }

    /// Number of stereo frames currently buffered in the capture ring.
    #[must_use]
    pub fn available_frames(&self) -> usize {
        self.ring.len() / WASAPI_CHANNELS
    }

    /// Peak absolute sample amplitude seen across all accepted frames.
    #[must_use]
    pub fn peak_abs(&self) -> f32 {
        self.peak_abs
    }

    /// Total write overruns observed when writes exceeded `capacity_frames`.
    #[must_use]
    pub fn overrun_count(&self) -> u64 {
        self.overrun_count
    }

    /// Computes `(rms_left, rms_right)` across the currently buffered stereo frames.
    #[must_use]
    pub fn buffered_rms(&self) -> (f32, f32) {
        let frames = self.available_frames();
        if frames == 0 {
            return (0.0, 0.0);
        }
        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        for i in 0..frames {
            let l = f64::from(self.ring[i * 2]);
            let r = f64::from(self.ring[i * 2 + 1]);
            sum_l += l * l;
            sum_r += r * r;
        }
        let n = frames as f64;
        ((sum_l / n).sqrt() as f32, (sum_r / n).sqrt() as f32)
    }

    /// Drains up to `max_frames` interleaved stereo samples from the capture ring,
    /// recording an underrun if fewer than `max_frames` are available.
    pub fn drain_frames(&mut self, max_frames: usize) -> Vec<f32> {
        let avail = self.available_frames();
        let to_read = max_frames.min(avail);
        if to_read < max_frames {
            self.underrun_count = self.underrun_count.saturating_add(1);
        }
        let mut out = Vec::with_capacity(to_read * WASAPI_CHANNELS);
        for _ in 0..(to_read * WASAPI_CHANNELS) {
            if let Some(s) = self.ring.pop_front() {
                out.push(s);
            }
        }
        out
    }

    /// Explicitly clears all buffered frames without counting an underrun.
    pub fn clear(&mut self) {
        self.ring.clear();
    }
}

impl AudioSink for CaptureAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn channels(&self) -> usize {
        WASAPI_CHANNELS
    }

    fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String> {
        if samples.len() % WASAPI_CHANNELS != 0 {
            return Err(format!(
                "stereo sample slice length {} must be even",
                samples.len()
            ));
        }
        let requested_frames = samples.len() / WASAPI_CHANNELS;
        if requested_frames == 0 {
            return Ok(0);
        }
        let free_frames = self.capacity_frames.saturating_sub(self.available_frames());
        let to_write = requested_frames.min(free_frames);
        if to_write < requested_frames {
            self.overrun_count = self.overrun_count.saturating_add(1);
        }
        for frame in 0..to_write {
            let l = sanitize_and_clamp(samples[frame * 2]);
            let r = sanitize_and_clamp(samples[frame * 2 + 1]);
            self.peak_abs = self.peak_abs.max(l.abs()).max(r.abs());
            self.ring.push_back(l);
            self.ring.push_back(r);
        }
        self.frames_written = self.frames_written.saturating_add(to_write as u64);
        Ok(to_write)
    }

    fn underrun_count(&self) -> u64 {
        self.underrun_count
    }

    fn frames_written(&self) -> u64 {
        self.frames_written
    }
}

#[inline]
fn sanitize_and_clamp(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Shared handle to a deterministic [`CaptureAudioSink`] for verifying live
/// playback pumps in unit tests without depending on OS audio hardware.
#[derive(Debug, Clone)]
pub struct SharedCaptureSink {
    inner: Arc<Mutex<CaptureAudioSink>>,
}

impl SharedCaptureSink {
    /// Creates a new shared capture sink with the given stereo-frame capacity.
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CaptureAudioSink::new(capacity_frames))),
        }
    }

    /// Runs `f` with mutable access to the underlying [`CaptureAudioSink`].
    pub fn with_inner<R>(&self, f: impl FnOnce(&mut CaptureAudioSink) -> R) -> R {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }

    /// Total stereo frames accepted by the sink.
    #[must_use]
    pub fn frames_written(&self) -> u64 {
        self.with_inner(|s| s.frames_written())
    }

    /// Number of stereo frames currently buffered in the ring.
    #[must_use]
    pub fn available_frames(&self) -> usize {
        self.with_inner(|s| s.available_frames())
    }

    /// Peak absolute amplitude seen across accepted frames.
    #[must_use]
    pub fn peak_abs(&self) -> f32 {
        self.with_inner(|s| s.peak_abs())
    }

    /// Computes `(rms_left, rms_right)` over buffered stereo frames.
    #[must_use]
    pub fn buffered_rms(&self) -> (f32, f32) {
        self.with_inner(|s| s.buffered_rms())
    }

    /// Drains up to `max_frames` interleaved stereo samples.
    pub fn drain_frames(&self, max_frames: usize) -> Vec<f32> {
        self.with_inner(|s| s.drain_frames(max_frames))
    }
}

impl AudioSink for SharedCaptureSink {
    fn sample_rate_hz(&self) -> u32 {
        WASAPI_SAMPLE_RATE_HZ
    }

    fn channels(&self) -> usize {
        WASAPI_CHANNELS
    }

    fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String> {
        self.with_inner(|s| s.write_stereo_f32(samples))
    }

    fn underrun_count(&self) -> u64 {
        self.with_inner(|s| s.underrun_count())
    }

    fn frames_written(&self) -> u64 {
        self.with_inner(|s| s.frames_written())
    }

    fn backend_name(&self) -> &'static str {
        "capture_ring"
    }
}

/// Returns `true` if `sink` is a hardware/OS-paced backend (`"alsa"` or `"wasapi"`).
#[must_use]
pub fn is_realtime_audio_sink(sink: &dyn AudioSink) -> bool {
    matches!(sink.backend_name(), "alsa" | "wasapi")
}

/// Returns `true` if `sink` is the headless/null [`CaptureAudioSink`] backend.
#[must_use]
pub fn is_headless_audio_sink(sink: &dyn AudioSink) -> bool {
    sink.backend_name() == "capture_ring"
}

/// Opens an audio sink according to an `AL_AUDIO_SINK` mode selector:
/// - `"null"` / `"none"` / `"capture"` / `"capture_ring"`: deterministic headless ring sink.
/// - `"alsa"`: tries Linux ALSA (`libasound.so.2`), falling back to the ring sink.
/// - `"wasapi"`: tries Windows WASAPI, falling back to the ring sink.
/// - `None` / `""` / `"auto"` / `"default"`: tries the platform default live backend,
///   falling back to the ring sink when no audio daemon/device exists.
#[must_use]
pub fn open_audio_sink_for_mode(mode: Option<&str>) -> Box<dyn AudioSink> {
    let normalized = mode.map(|m| m.trim().to_ascii_lowercase());
    match normalized.as_deref() {
        Some("null" | "none" | "capture" | "capture_ring") => Box::new(CaptureAudioSink::new(4096)),
        Some("alsa") => {
            #[cfg(target_os = "linux")]
            {
                if let Ok(sink) = crate::audio_alsa::AlsaAudioSink::try_open_default() {
                    return Box::new(sink);
                }
            }
            Box::new(CaptureAudioSink::new(4096))
        }
        Some("wasapi") => {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            {
                if let Ok(sink) = WasapiAudioSink::try_open_default() {
                    return Box::new(sink);
                }
            }
            Box::new(CaptureAudioSink::new(4096))
        }
        None | Some("" | "auto" | "default") => {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            {
                if let Ok(sink) = WasapiAudioSink::try_open_default() {
                    return Box::new(sink);
                }
            }
            #[cfg(target_os = "linux")]
            {
                if let Ok(sink) = crate::audio_alsa::AlsaAudioSink::try_open_default() {
                    return Box::new(sink);
                }
            }
            Box::new(CaptureAudioSink::new(4096))
        }
        Some(_) => Box::new(CaptureAudioSink::new(4096)),
    }
}

/// Opens the default live OS audio sink when available (honoring `AL_AUDIO_SINK`),
/// gracefully falling back to [`CaptureAudioSink`] on headless CI machines with
/// no audio output endpoint.
#[must_use]
pub fn open_default_audio_sink() -> Box<dyn AudioSink> {
    let env_mode = std::env::var("AL_AUDIO_SINK").ok();
    open_audio_sink_for_mode(env_mode.as_deref())
}

// ---- Shared PCM decode, surround downmix, and 48 kHz linear resampler ----

const WAVE_FORMAT_PCM_TAG: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT_TAG: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE_TAG: u16 = 0xFFFE;
const MAX_SUPPORTED_AUDIO_CHANNELS: u16 = 8;
const MIN_SUPPORTED_SAMPLE_RATE_HZ: u32 = 100;
const MAX_SUPPORTED_SAMPLE_RATE_HZ: u32 = 384_000;

/// Validated audio stream format parsed from a Win32 `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedWaveFormat {
    /// Resolved format tag (`1` for PCM, `3` for IEEE float).
    pub format_tag: u16,
    /// Interleaved channel count (`1..=8`).
    pub channels: u16,
    /// Input sample rate in Hz (`100..=384_000`).
    pub sample_rate_hz: u32,
    /// Bytes per interleaved sample frame.
    pub block_align: u16,
    /// Bits per sample (`8`, `16`, `24`, `32`, or `64`).
    pub bits_per_sample: u16,
}

impl ParsedWaveFormat {
    /// Canonical 48 kHz stereo `f32` format.
    #[must_use]
    pub const fn stereo_48k_f32() -> Self {
        Self {
            format_tag: WAVE_FORMAT_IEEE_FLOAT_TAG,
            channels: WASAPI_CHANNELS as u16,
            sample_rate_hz: WASAPI_SAMPLE_RATE_HZ,
            block_align: (WASAPI_CHANNELS as u16) * 4,
            bits_per_sample: 32,
        }
    }

    /// Validates that a raw `format_tag`, `channels`, `sample_rate_hz`, and
    /// `bits_per_sample` combination is supported by our pure-Rust decoder.
    pub fn from_raw(
        format_tag: u16,
        channels: u16,
        sample_rate_hz: u32,
        bits_per_sample: u16,
    ) -> Result<Self, String> {
        if channels == 0 || channels > MAX_SUPPORTED_AUDIO_CHANNELS {
            return Err(format!("unsupported channel count {channels}"));
        }
        if !(MIN_SUPPORTED_SAMPLE_RATE_HZ..=MAX_SUPPORTED_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
        {
            return Err(format!("unsupported sample rate {sample_rate_hz} Hz"));
        }
        match (format_tag, bits_per_sample) {
            (WAVE_FORMAT_PCM_TAG, 8 | 16 | 24 | 32) | (WAVE_FORMAT_IEEE_FLOAT_TAG, 32 | 64) => {}
            _ => {
                return Err(format!(
                    "unsupported wave format tag={format_tag} bits={bits_per_sample}"
                ));
            }
        }
        let block_align = channels.saturating_mul(bits_per_sample / 8);
        if block_align == 0 {
            return Err("invalid zero block_align".to_owned());
        }
        Ok(Self {
            format_tag,
            channels,
            sample_rate_hz,
            block_align,
            bits_per_sample,
        })
    }
}

/// Parses a Win32 `WAVEFORMATEX` or `WAVEFORMATEXTENSIBLE` pointer.
///
/// # Safety
/// If `ptr` is non-null and >= `0x10000`, it must point to a readable `WAVEFORMATEX`
/// (and, when `wFormatTag == 0xFFFE` and `cbSize >= 22`, a readable `WAVEFORMATEXTENSIBLE`).
pub unsafe fn parse_wave_format_ex(ptr: *const c_void) -> Result<ParsedWaveFormat, String> {
    let addr = ptr as usize;
    #[cfg(target_arch = "x86_64")]
    const MAX_CANONICAL_USER_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
    #[cfg(not(target_arch = "x86_64"))]
    const MAX_CANONICAL_USER_PTR: usize = usize::MAX;
    if ptr.is_null() || !(0x10000..=MAX_CANONICAL_USER_PTR).contains(&addr) {
        return Err("null or invalid WAVEFORMATEX pointer".to_owned());
    }
    let bytes = ptr.cast::<u8>();
    let raw_tag = u16::from_le_bytes([bytes.read_unaligned(), bytes.add(1).read_unaligned()]);
    let channels =
        u16::from_le_bytes([bytes.add(2).read_unaligned(), bytes.add(3).read_unaligned()]);
    let sample_rate_hz = u32::from_le_bytes([
        bytes.add(4).read_unaligned(),
        bytes.add(5).read_unaligned(),
        bytes.add(6).read_unaligned(),
        bytes.add(7).read_unaligned(),
    ]);
    let raw_block_align = u16::from_le_bytes([
        bytes.add(12).read_unaligned(),
        bytes.add(13).read_unaligned(),
    ]);
    let bits_per_sample = u16::from_le_bytes([
        bytes.add(14).read_unaligned(),
        bytes.add(15).read_unaligned(),
    ]);
    let cb_size = u16::from_le_bytes([
        bytes.add(16).read_unaligned(),
        bytes.add(17).read_unaligned(),
    ]);

    let resolved_tag = if raw_tag == WAVE_FORMAT_EXTENSIBLE_TAG {
        if cb_size < 22 {
            return Err("WAVEFORMATEXTENSIBLE cbSize < 22".to_owned());
        }
        let valid_bits = u16::from_le_bytes([
            bytes.add(18).read_unaligned(),
            bytes.add(19).read_unaligned(),
        ]);
        if valid_bits > bits_per_sample {
            return Err(format!(
                "WAVEFORMATEXTENSIBLE validBits {valid_bits} > bitsPerSample {bits_per_sample}"
            ));
        }
        // Full 16-byte SubFormat GUID starts at offset 24 (18 bytes WAVEFORMATEX + 2 validBits + 4 channelMask).
        let mut sub_guid = [0u8; 16];
        for (i, slot) in sub_guid.iter_mut().enumerate() {
            *slot = bytes.add(24 + i).read_unaligned();
        }
        const KSDATAFORMAT_SUBTYPE_PCM_BYTES: [u8; 16] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT_BYTES: [u8; 16] = [
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        if sub_guid == KSDATAFORMAT_SUBTYPE_PCM_BYTES {
            WAVE_FORMAT_PCM_TAG
        } else if sub_guid == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT_BYTES {
            WAVE_FORMAT_IEEE_FLOAT_TAG
        } else {
            return Err("unsupported WAVEFORMATEXTENSIBLE SubFormat GUID".to_owned());
        }
    } else {
        raw_tag
    };

    let parsed =
        ParsedWaveFormat::from_raw(resolved_tag, channels, sample_rate_hz, bits_per_sample)?;
    if raw_block_align != 0 && raw_block_align != parsed.block_align {
        return Err(format!(
            "mismatched nBlockAlign {raw_block_align} (expected {})",
            parsed.block_align
        ));
    }
    Ok(parsed)
}

/// Decodes raw PCM or IEEE float sample bytes into normalized `f32` samples in `[-1.0, 1.0]`.
pub fn decode_pcm_to_f32(
    bytes: &[u8],
    format_tag: u16,
    bits_per_sample: u16,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    out.clear();
    match (format_tag, bits_per_sample) {
        (WAVE_FORMAT_PCM_TAG, 8) => {
            out.reserve(bytes.len());
            for &b in bytes {
                out.push(((i16::from(b) - 128) as f32) / 128.0);
            }
        }
        (WAVE_FORMAT_PCM_TAG, 16) => {
            let frames = bytes.len() / 2;
            out.reserve(frames);
            for chunk in bytes.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f32::from(s) / 32_768.0);
            }
        }
        (WAVE_FORMAT_PCM_TAG, 24) => {
            let frames = bytes.len() / 3;
            out.reserve(frames);
            for chunk in bytes.chunks_exact(3) {
                let raw = (i32::from(chunk[0]))
                    | (i32::from(chunk[1]) << 8)
                    | ((i32::from(chunk[2] as i8)) << 16);
                out.push((raw as f32) / 8_388_608.0);
            }
        }
        (WAVE_FORMAT_PCM_TAG, 32) => {
            let frames = bytes.len() / 4;
            out.reserve(frames);
            for chunk in bytes.chunks_exact(4) {
                let s = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(((s as f64) / 2_147_483_648.0) as f32);
            }
        }
        (WAVE_FORMAT_IEEE_FLOAT_TAG, 32) => {
            let frames = bytes.len() / 4;
            out.reserve(frames);
            for chunk in bytes.chunks_exact(4) {
                let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(sanitize_and_clamp(s));
            }
        }
        (WAVE_FORMAT_IEEE_FLOAT_TAG, 64) => {
            let frames = bytes.len() / 8;
            out.reserve(frames);
            for chunk in bytes.chunks_exact(8) {
                let s = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(sanitize_and_clamp(s as f32));
            }
        }
        _ => {
            return Err(format!(
                "unsupported decode format tag={format_tag} bits={bits_per_sample}"
            ));
        }
    }
    Ok(())
}

/// Downmixes interleaved `f32` audio (mono, stereo, quad, 5.1, 7.1, or generic multichannel)
/// to stereo and linearly resamples to 48 kHz (`WASAPI_SAMPLE_RATE_HZ`).
///
/// Centre and surround channels are folded in at -3 dB (`1 / sqrt(2)`).
pub fn mix_to_stereo_48k(input: &[f32], channels: usize, sample_rate_hz: u32, out: &mut Vec<f32>) {
    const MINUS_3_DB: f32 = std::f32::consts::FRAC_1_SQRT_2;
    out.clear();
    if channels == 0
        || channels > usize::from(MAX_SUPPORTED_AUDIO_CHANNELS)
        || !(MIN_SUPPORTED_SAMPLE_RATE_HZ..=MAX_SUPPORTED_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
        || input.is_empty()
    {
        return;
    }
    let clean = |s: f32| {
        if s.is_finite() {
            s.clamp(-1.0e6, 1.0e6)
        } else {
            0.0
        }
    };
    let stereo: Vec<[f32; 2]> = input
        .chunks_exact(channels)
        .map(|f| match f.len() {
            1 => {
                let m = clean(f[0]);
                [m, m]
            }
            2 => [clean(f[0]), clean(f[1])],
            3 => {
                let c = MINUS_3_DB * clean(f[2]);
                [clean(f[0]) + c, clean(f[1]) + c]
            }
            4 => [
                clean(f[0]) + MINUS_3_DB * clean(f[2]),
                clean(f[1]) + MINUS_3_DB * clean(f[3]),
            ],
            5 => {
                let c = MINUS_3_DB * clean(f[2]);
                [
                    clean(f[0]) + c + MINUS_3_DB * clean(f[3]),
                    clean(f[1]) + c + MINUS_3_DB * clean(f[4]),
                ]
            }
            6 => {
                let c = MINUS_3_DB * clean(f[2]);
                [
                    clean(f[0]) + c + MINUS_3_DB * clean(f[4]),
                    clean(f[1]) + c + MINUS_3_DB * clean(f[5]),
                ]
            }
            7 => {
                let c = MINUS_3_DB * (clean(f[2]) + clean(f[4]));
                [
                    clean(f[0]) + c + MINUS_3_DB * clean(f[5]),
                    clean(f[1]) + c + MINUS_3_DB * clean(f[6]),
                ]
            }
            _ => {
                let c = MINUS_3_DB * clean(f[2]);
                [
                    clean(f[0]) + c + MINUS_3_DB * (clean(f[4]) + clean(f[6])),
                    clean(f[1]) + c + MINUS_3_DB * (clean(f[5]) + clean(f[7])),
                ]
            }
        })
        .collect();
    if stereo.is_empty() {
        return;
    }
    if sample_rate_hz == WASAPI_SAMPLE_RATE_HZ {
        let frames = stereo.len().min(MAX_RESAMPLED_STEREO_FRAMES);
        out.reserve(frames * WASAPI_CHANNELS);
        for pair in &stereo[..frames] {
            out.push(pair[0]);
            out.push(pair[1]);
        }
        return;
    }
    let out_frames_u64 = (stereo.len() as u64).saturating_mul(u64::from(WASAPI_SAMPLE_RATE_HZ))
        / u64::from(sample_rate_hz);
    let out_frames = usize::try_from(out_frames_u64)
        .unwrap_or(MAX_RESAMPLED_STEREO_FRAMES)
        .min(MAX_RESAMPLED_STEREO_FRAMES);
    if out_frames == 0 {
        return;
    }
    let step = f64::from(sample_rate_hz) / f64::from(WASAPI_SAMPLE_RATE_HZ);
    out.reserve(out_frames * WASAPI_CHANNELS);
    let last = stereo.len() - 1;
    for i in 0..out_frames {
        let pos = i as f64 * step;
        let a = (pos as usize).min(last);
        let b = (a + 1).min(last);
        let t = (pos - a as f64) as f32;
        out.push(stereo[a][0] + (stereo[b][0] - stereo[a][0]) * t);
        out.push(stereo[a][1] + (stereo[b][1] - stereo[a][1]) * t);
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win32_wasapi {
    use super::{sanitize_and_clamp, AudioSink, WASAPI_CHANNELS, WASAPI_SAMPLE_RATE_HZ};
    use std::ffi::c_void;
    use std::ptr;

    type Hresult = i32;

    const S_OK: Hresult = 0;
    const S_FALSE: Hresult = 1;
    const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106u32 as i32;
    const COINIT_MULTITHREADED: u32 = 0x0;
    const CLSCTX_ALL: u32 = 23;
    const E_RENDER: u32 = 0;
    const E_CONSOLE: u32 = 0;
    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
    const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
    const AUDCLNT_E_BUFFER_ERROR: Hresult = 0x8889_0018u32 as i32;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const SPEAKER_FRONT_LEFT_RIGHT: u32 = 0x0000_0003;
    const HNS_PER_100MS: i64 = 1_000_000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid {
        data1: 0xBCDE_0395,
        data2: 0xE52F,
        data3: 0x467C,
        data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    };
    const IID_IMMDEVICE_ENUMERATOR: Guid = Guid {
        data1: 0xA956_64D2,
        data2: 0x9614,
        data3: 0x4F35,
        data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    };
    const IID_IAUDIO_CLIENT: Guid = Guid {
        data1: 0x1CB9_AD4C,
        data2: 0xDBFA,
        data3: 0x4C32,
        data4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    };
    const IID_IAUDIO_RENDER_CLIENT: Guid = Guid {
        data1: 0xF294_ACFC,
        data2: 0x3146,
        data3: 0x4483,
        data4: [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    };
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid {
        data1: 0x0000_0003,
        data2: 0x0000,
        data3: 0x0010,
        data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    };

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatExtensible {
        format: WaveFormatEx,
        w_valid_bits_per_sample: u16,
        dw_channel_mask: u32,
        sub_format: Guid,
    }

    #[repr(C)]
    struct ComObj {
        vtbl: *const *const c_void,
    }

    #[inline]
    unsafe fn vtbl_slot<T: Copy>(obj: *mut ComObj, index: usize) -> T {
        let slot_ptr = (*obj).vtbl.add(index);
        std::ptr::read(slot_ptr.cast::<T>())
    }

    #[inline]
    unsafe fn com_release(obj: *mut ComObj) {
        if !obj.is_null() {
            type FnRelease = unsafe extern "system" fn(*mut ComObj) -> u32;
            let f: FnRelease = vtbl_slot(obj, 2);
            let _ = f(obj);
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    type FnCoInitializeEx = unsafe extern "system" fn(*mut c_void, u32) -> Hresult;
    type FnCoUninitialize = unsafe extern "system" fn();
    type FnCoCreateInstance = unsafe extern "system" fn(
        *const Guid,
        *mut c_void,
        u32,
        *const Guid,
        *mut *mut ComObj,
    ) -> Hresult;

    /// Live Windows `WASAPI` shared-mode 48 kHz stereo `f32` audio output sink via
    /// pure-Rust COM vtable FFI against `ole32.dll`.
    pub struct WasapiAudioSink {
        ole32: *mut c_void,
        co_uninitialize: FnCoUninitialize,
        should_uninit_com: bool,
        enumerator: *mut ComObj,
        device: *mut ComObj,
        audio_client: *mut ComObj,
        render_client: *mut ComObj,
        buffer_frames: u32,
        started: bool,
        frames_written: u64,
        underrun_count: u64,
    }

    unsafe impl Send for WasapiAudioSink {}

    impl WasapiAudioSink {
        /// Attempts to open and start the default Windows audio playback device in
        /// shared-mode 48 kHz stereo IEEE `f32`.
        ///
        /// Returns an informative `Err` on headless machines with no audio device.
        pub fn try_open_default() -> Result<Self, String> {
            let ole32_wide: Vec<u16> = "ole32.dll\0".encode_utf16().collect();
            let ole32 = unsafe { LoadLibraryW(ole32_wide.as_ptr()) };
            if ole32.is_null() {
                return Err("LoadLibraryW(ole32.dll) failed".to_owned());
            }

            let f_init = unsafe { GetProcAddress(ole32, c"CoInitializeEx".as_ptr().cast()) };
            let f_uninit = unsafe { GetProcAddress(ole32, c"CoUninitialize".as_ptr().cast()) };
            let f_create = unsafe { GetProcAddress(ole32, c"CoCreateInstance".as_ptr().cast()) };
            if f_init.is_null() || f_uninit.is_null() || f_create.is_null() {
                unsafe { FreeLibrary(ole32) };
                return Err("ole32.dll missing COM entrypoints".to_owned());
            }

            let co_initialize_ex: FnCoInitializeEx = unsafe { std::mem::transmute(f_init) };
            let co_uninitialize: FnCoUninitialize = unsafe { std::mem::transmute(f_uninit) };
            let co_create_instance: FnCoCreateInstance = unsafe { std::mem::transmute(f_create) };

            let hr_init = unsafe { co_initialize_ex(ptr::null_mut(), COINIT_MULTITHREADED) };
            let should_uninit_com = if hr_init == S_OK || hr_init == S_FALSE {
                true
            } else if hr_init == RPC_E_CHANGED_MODE {
                false
            } else {
                unsafe { FreeLibrary(ole32) };
                return Err(format!("CoInitializeEx failed: 0x{hr_init:08x}"));
            };

            let mut sink = Self {
                ole32,
                co_uninitialize,
                should_uninit_com,
                enumerator: ptr::null_mut(),
                device: ptr::null_mut(),
                audio_client: ptr::null_mut(),
                render_client: ptr::null_mut(),
                buffer_frames: 0,
                started: false,
                frames_written: 0,
                underrun_count: 0,
            };

            let hr_enum = unsafe {
                co_create_instance(
                    &CLSID_MMDEVICE_ENUMERATOR,
                    ptr::null_mut(),
                    CLSCTX_ALL,
                    &IID_IMMDEVICE_ENUMERATOR,
                    &mut sink.enumerator,
                )
            };
            if hr_enum < 0 || sink.enumerator.is_null() {
                return Err(format!(
                    "CoCreateInstance(MMDeviceEnumerator) failed: 0x{hr_enum:08x}"
                ));
            }

            type FnGetDefaultAudioEndpoint =
                unsafe extern "system" fn(*mut ComObj, u32, u32, *mut *mut ComObj) -> Hresult;
            let get_default: FnGetDefaultAudioEndpoint = unsafe { vtbl_slot(sink.enumerator, 4) };
            let hr_dev =
                unsafe { get_default(sink.enumerator, E_RENDER, E_CONSOLE, &mut sink.device) };
            if hr_dev < 0 || sink.device.is_null() {
                return Err(format!(
                    "IMMDeviceEnumerator::GetDefaultAudioEndpoint failed: 0x{hr_dev:08x}"
                ));
            }

            type FnActivate = unsafe extern "system" fn(
                *mut ComObj,
                *const Guid,
                u32,
                *mut c_void,
                *mut *mut ComObj,
            ) -> Hresult;
            let activate: FnActivate = unsafe { vtbl_slot(sink.device, 3) };
            let hr_client = unsafe {
                activate(
                    sink.device,
                    &IID_IAUDIO_CLIENT,
                    CLSCTX_ALL,
                    ptr::null_mut(),
                    &mut sink.audio_client,
                )
            };
            if hr_client < 0 || sink.audio_client.is_null() {
                return Err(format!(
                    "IMMDevice::Activate(IAudioClient) failed: 0x{hr_client:08x}"
                ));
            }

            let format = WaveFormatExtensible {
                format: WaveFormatEx {
                    w_format_tag: WAVE_FORMAT_EXTENSIBLE,
                    n_channels: WASAPI_CHANNELS as u16,
                    n_samples_per_sec: WASAPI_SAMPLE_RATE_HZ,
                    n_avg_bytes_per_sec: WASAPI_SAMPLE_RATE_HZ * (WASAPI_CHANNELS as u32) * 4,
                    n_block_align: (WASAPI_CHANNELS as u16) * 4,
                    w_bits_per_sample: 32,
                    cb_size: 22,
                },
                w_valid_bits_per_sample: 32,
                dw_channel_mask: SPEAKER_FRONT_LEFT_RIGHT,
                sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };

            type FnInitialize = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                u32,
                i64,
                i64,
                *const WaveFormatExtensible,
                *const Guid,
            ) -> Hresult;
            let initialize: FnInitialize = unsafe { vtbl_slot(sink.audio_client, 3) };
            let hr_ac_init = unsafe {
                initialize(
                    sink.audio_client,
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                    HNS_PER_100MS,
                    0,
                    &format,
                    ptr::null(),
                )
            };
            if hr_ac_init < 0 {
                return Err(format!(
                    "IAudioClient::Initialize(48kHz stereo f32) failed: 0x{hr_ac_init:08x}"
                ));
            }

            type FnGetBufferSize = unsafe extern "system" fn(*mut ComObj, *mut u32) -> Hresult;
            let get_buf_size: FnGetBufferSize = unsafe { vtbl_slot(sink.audio_client, 4) };
            let hr_buf = unsafe { get_buf_size(sink.audio_client, &mut sink.buffer_frames) };
            if hr_buf < 0 || sink.buffer_frames == 0 {
                return Err(format!(
                    "IAudioClient::GetBufferSize failed: 0x{hr_buf:08x}"
                ));
            }

            type FnGetService =
                unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
            let get_service: FnGetService = unsafe { vtbl_slot(sink.audio_client, 14) };
            let hr_svc = unsafe {
                get_service(
                    sink.audio_client,
                    &IID_IAUDIO_RENDER_CLIENT,
                    &mut sink.render_client,
                )
            };
            if hr_svc < 0 || sink.render_client.is_null() {
                return Err(format!(
                    "IAudioClient::GetService(IAudioRenderClient) failed: 0x{hr_svc:08x}"
                ));
            }

            type FnStart = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            let start: FnStart = unsafe { vtbl_slot(sink.audio_client, 10) };
            let hr_start = unsafe { start(sink.audio_client) };
            if hr_start < 0 {
                return Err(format!("IAudioClient::Start failed: 0x{hr_start:08x}"));
            }
            sink.started = true;
            Ok(sink)
        }

        /// Total WASAPI shared-mode ring buffer capacity in stereo frames.
        #[must_use]
        pub fn buffer_frames(&self) -> u32 {
            self.buffer_frames
        }
    }

    impl AudioSink for WasapiAudioSink {
        fn sample_rate_hz(&self) -> u32 {
            WASAPI_SAMPLE_RATE_HZ
        }

        fn channels(&self) -> usize {
            WASAPI_CHANNELS
        }

        fn backend_name(&self) -> &'static str {
            "wasapi"
        }

        fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String> {
            if samples.len() % WASAPI_CHANNELS != 0 {
                return Err(format!(
                    "stereo sample slice length {} must be even",
                    samples.len()
                ));
            }
            let requested_frames = samples.len() / WASAPI_CHANNELS;
            if requested_frames == 0 {
                return Ok(0);
            }

            type FnGetCurrentPadding = unsafe extern "system" fn(*mut ComObj, *mut u32) -> Hresult;
            let get_padding: FnGetCurrentPadding = unsafe { vtbl_slot(self.audio_client, 6) };
            let mut padding_frames: u32 = 0;
            let hr_pad = unsafe { get_padding(self.audio_client, &mut padding_frames) };
            if hr_pad < 0 {
                return Err(format!(
                    "IAudioClient::GetCurrentPadding failed: 0x{hr_pad:08x}"
                ));
            }

            if self.frames_written > 0 && padding_frames == 0 {
                self.underrun_count = self.underrun_count.saturating_add(1);
            }

            let avail_frames = self.buffer_frames.saturating_sub(padding_frames) as usize;
            let to_write = requested_frames.min(avail_frames);
            if to_write == 0 {
                return Ok(0);
            }

            type FnGetBuffer = unsafe extern "system" fn(*mut ComObj, u32, *mut *mut u8) -> Hresult;
            type FnReleaseBuffer = unsafe extern "system" fn(*mut ComObj, u32, u32) -> Hresult;
            let get_buffer: FnGetBuffer = unsafe { vtbl_slot(self.render_client, 3) };
            let release_buffer: FnReleaseBuffer = unsafe { vtbl_slot(self.render_client, 4) };

            let mut dst_ptr: *mut u8 = ptr::null_mut();
            let hr_gb = unsafe { get_buffer(self.render_client, to_write as u32, &mut dst_ptr) };
            if hr_gb < 0 || dst_ptr.is_null() {
                if hr_gb == AUDCLNT_E_BUFFER_ERROR {
                    self.underrun_count = self.underrun_count.saturating_add(1);
                }
                return Err(format!(
                    "IAudioRenderClient::GetBuffer failed: 0x{hr_gb:08x}"
                ));
            }

            let dst_f32 = unsafe {
                std::slice::from_raw_parts_mut(dst_ptr.cast::<f32>(), to_write * WASAPI_CHANNELS)
            };
            for (dst, &src) in dst_f32
                .iter_mut()
                .zip(&samples[..to_write * WASAPI_CHANNELS])
            {
                *dst = sanitize_and_clamp(src);
            }

            let hr_rb = unsafe { release_buffer(self.render_client, to_write as u32, 0) };
            if hr_rb < 0 {
                return Err(format!(
                    "IAudioRenderClient::ReleaseBuffer failed: 0x{hr_rb:08x}"
                ));
            }

            self.frames_written = self.frames_written.saturating_add(to_write as u64);
            Ok(to_write)
        }

        fn underrun_count(&self) -> u64 {
            self.underrun_count
        }

        fn frames_written(&self) -> u64 {
            self.frames_written
        }
    }

    impl Drop for WasapiAudioSink {
        fn drop(&mut self) {
            unsafe {
                if self.started && !self.audio_client.is_null() {
                    type FnStop = unsafe extern "system" fn(*mut ComObj) -> Hresult;
                    let stop: FnStop = vtbl_slot(self.audio_client, 11);
                    let _ = stop(self.audio_client);
                }
                com_release(self.render_client);
                com_release(self.audio_client);
                com_release(self.device);
                com_release(self.enumerator);
                if self.should_uninit_com {
                    (self.co_uninitialize)();
                }
                if !self.ole32.is_null() {
                    let _ = FreeLibrary(self.ole32);
                }
            }
        }
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub use win32_wasapi::WasapiAudioSink;

// ============================================================================
// Guest COM WASAPI Bridge (IMMDeviceEnumerator / IAudioClient / IAudioRenderClient)
// ============================================================================

/// Pure-Rust guest COM bridge for Windows Core Audio (`MMDeviceEnumerator`,
/// `IMMDeviceCollection`, `IMMDevice`, `IAudioClient`, `IAudioRenderClient`,
/// and `IPropertyStore`) feeding the cross-platform [`AudioSink`] (live ALSA
/// via `libasound.so.2` on Linux, WASAPI on Windows, or deterministic
/// [`CaptureAudioSink`] under `AL_AUDIO_SINK=null` / headless CI).
pub mod guest_wasapi {
    use super::{
        decode_pcm_to_f32, is_realtime_audio_sink, mix_to_stereo_48k, open_default_audio_sink,
        parse_wave_format_ex, AudioSink, ParsedWaveFormat, WASAPI_CHANNELS, WASAPI_SAMPLE_RATE_HZ,
        WAVE_FORMAT_IEEE_FLOAT_TAG, WAVE_FORMAT_PCM_TAG,
    };
    use crate::d3d12_com::{
        Guid, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, IID_IUNKNOWN, S_OK,
    };
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;
    use std::time::Duration;

    const CLASS_E_NOAGGREGATION: i32 = 0x8004_0110u32 as i32;
    const AUDCLNT_E_NOT_INITIALIZED: i32 = 0x8889_0001u32 as i32;
    const AUDCLNT_E_ALREADY_INITIALIZED: i32 = 0x8889_0002u32 as i32;
    const AUDCLNT_E_NOT_STOPPED: i32 = 0x8889_0005u32 as i32;
    const AUDCLNT_E_BUFFER_TOO_LARGE: i32 = 0x8889_0006u32 as i32;
    const AUDCLNT_E_OUT_OF_ORDER: i32 = 0x8889_0007u32 as i32;
    const AUDCLNT_E_BUFFER_OPERATION_PENDING: i32 = 0x8889_000Bu32 as i32;
    const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008u32 as i32;
    const AUDCLNT_E_NO_SINGLE_PROCESS: i32 = 0x8889_0000u32 as i32;
    const AUDCLNT_E_INVALID_SIZE: i32 = 0x8889_0004u32 as i32;
    const AUDCLNT_S_BUFFER_EMPTY: i32 = 0x0889_0001;
    const S_FALSE: i32 = 1;
    const AUDIOCLOCK_CHARACTERISTIC_FIXED_FREQ: u32 = 0x0000_0001;

    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_SHAREMODE_EXCLUSIVE: u32 = 1;
    // Audiosessiontypes.h / AudioClient.h: AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000.
    const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
    const AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY: u32 = 0x0000_0001;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x0000_0002;
    const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;
    const E_RENDER: u32 = 0;
    const E_CAPTURE: u32 = 1;
    const E_ALL: u32 = 2;

    const HNS_PER_SECOND: i64 = 10_000_000;
    const DEFAULT_BUFFER_HNS: i64 = 1_000_000; // 100 ms
    const DEFAULT_PERIOD_HNS: i64 = 100_000; // 10 ms
    const MIN_PERIOD_HNS: i64 = 30_000; // 3 ms
    const MAX_BUFFER_FRAMES: usize = 192_000;
    const MIN_BUFFER_FRAMES: usize = 480;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const SPEAKER_FRONT_LEFT_RIGHT: u32 = 0x0000_0003;

    pub const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid::new(
        0xBCDE_0395,
        0xE52F,
        0x467C,
        [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    );
    pub const IID_IMMDEVICE_ENUMERATOR: Guid = Guid::new(
        0xA956_64D2,
        0x9614,
        0x4F35,
        [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    );
    pub const IID_IMMDEVICE_COLLECTION: Guid = Guid::new(
        0x0BD7_A1BE,
        0x7A1A,
        0x44DB,
        [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
    );
    pub const IID_IMMDEVICE: Guid = Guid::new(
        0xD666_063F,
        0x1587,
        0x4E43,
        [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
    );
    pub const IID_IMMENDPOINT: Guid = Guid::new(
        0x1BE0_9788,
        0x6894,
        0x4089,
        [0x85, 0x86, 0x9A, 0x2A, 0x6C, 0x26, 0x5A, 0xC5],
    );
    pub const IID_IAUDIO_CLIENT: Guid = Guid::new(
        0x1CB9_AD4C,
        0xDBFA,
        0x4C32,
        [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    );
    pub const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::new(
        0xF294_ACFC,
        0x3146,
        0x4483,
        [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    );
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nn-audioclient-iaudiocaptureclient
    pub const IID_IAUDIO_CAPTURE_CLIENT: Guid = Guid::new(
        0xC8AD_BD64,
        0xE71E,
        0x48A0,
        [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
    );
    pub const IID_IAUDIO_CLOCK: Guid = Guid::new(
        0xCD63_314F,
        0x3FBA,
        0x4A1B,
        [0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28, 0xE7],
    );
    pub const IID_ISIMPLE_AUDIO_VOLUME: Guid = Guid::new(
        0x87CE_5498,
        0x68D6,
        0x44E5,
        [0x92, 0x15, 0x6D, 0xA4, 0x7E, 0xF8, 0x83, 0xD8],
    );
    pub const IID_ICHANNEL_AUDIO_VOLUME: Guid = Guid::new(
        0x1C15_8861,
        0xB533,
        0x4B30,
        [0xB1, 0xCF, 0xE8, 0x53, 0xE5, 0x1C, 0x59, 0xB8],
    );
    pub const IID_IPROPERTY_STORE: Guid = Guid::new(
        0x886D_8EEB,
        0x8CF2,
        0x4446,
        [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
    );
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
        0x0000_0003,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    );

    const COM_MAGIC: u32 = 0x5741_5341; // "WASA"

    #[cfg(target_arch = "x86_64")]
    const MAX_VALID_USER_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
    #[cfg(not(target_arch = "x86_64"))]
    const MAX_VALID_USER_PTR: usize = usize::MAX;

    #[inline]
    fn valid_ptr<T>(p: *const T) -> bool {
        let addr = p as usize;
        !p.is_null() && (0x10000..=MAX_VALID_USER_PTR).contains(&addr)
    }

    #[inline]
    fn valid_mut_ptr<T>(p: *mut T) -> bool {
        let addr = p as usize;
        !p.is_null() && (0x10000..=MAX_VALID_USER_PTR).contains(&addr)
    }

    #[derive(Clone, Copy)]
    enum WasapiObjKind {
        Enumerator,
        Collection { count: u32 },
        Device,
        Endpoint,
        PropertyStore,
        AudioClient,
        RenderClient,
        CaptureClient,
        AudioClock,
        SimpleAudioVolume,
        ChannelAudioVolume,
    }

    struct PumpQueue {
        stereo_48k: VecDeque<f32>,
        capacity_frames_48k: usize,
        stop: bool,
        frames_submitted_native: u64,
        frames_rendered_48k: u64,
    }

    type EventSignalFn = fn(u64) -> bool;

    static EVENT_SIGNAL_HOOK: Mutex<Option<EventSignalFn>> = Mutex::new(None);

    /// Installs the runtime callback used to signal guest Win32 event handles registered
    /// through `IAudioClient::SetEventHandle`.
    pub fn set_event_signal_hook(hook: Option<EventSignalFn>) {
        *EVENT_SIGNAL_HOOK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
    }

    fn signal_guest_event(handle: usize) {
        if handle == 0 {
            return;
        }
        let hook = *EVENT_SIGNAL_HOOK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(f) = hook {
            let _ = f(handle as u64);
        }
    }

    /// One contiguous capture packet in the client's initialized stream format.
    struct CapturePacket {
        bytes: Vec<u8>,
        frames: u32,
        flags: u32,
        device_position: u64,
    }

    /// Maximum number of buffered capture packets before the oldest packets are
    /// dropped and `AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY` is raised.
    const CAPTURE_RING_MAX_PACKETS: usize = 32;

    struct AudioClientCore {
        initialized: AtomicBool,
        started: AtomicBool,
        format: Mutex<ParsedWaveFormat>,
        buffer_frames_native: AtomicU32,
        staging_buf: Mutex<Vec<u8>>,
        outstanding_frames: AtomicU32,
        queue: Arc<(Mutex<PumpQueue>, Condvar)>,
        injected_sink: Mutex<Option<Box<dyn AudioSink>>>,
        pump_thread: Mutex<Option<JoinHandle<()>>>,
        event_handle: Arc<AtomicUsize>,
        master_volume: Mutex<f32>,
        muted: AtomicBool,
        channel_volumes: Mutex<Vec<f32>>,
        last_clock_pos: AtomicU64,
        stream_flags: AtomicU32,
        capture_packets: Mutex<VecDeque<CapturePacket>>,
        capture_acquired: Mutex<Option<CapturePacket>>,
        capture_device_position: AtomicU64,
    }

    impl AudioClientCore {
        fn new(sink: Option<Box<dyn AudioSink>>) -> Arc<Self> {
            let queue = PumpQueue {
                stereo_48k: VecDeque::with_capacity(4800 * WASAPI_CHANNELS),
                capacity_frames_48k: 4800,
                stop: false,
                frames_submitted_native: 0,
                frames_rendered_48k: 0,
            };
            Arc::new(Self {
                initialized: AtomicBool::new(false),
                started: AtomicBool::new(false),
                format: Mutex::new(ParsedWaveFormat::stereo_48k_f32()),
                buffer_frames_native: AtomicU32::new(0),
                staging_buf: Mutex::new(Vec::new()),
                outstanding_frames: AtomicU32::new(0),
                queue: Arc::new((Mutex::new(queue), Condvar::new())),
                injected_sink: Mutex::new(sink),
                pump_thread: Mutex::new(None),
                event_handle: Arc::new(AtomicUsize::new(0)),
                master_volume: Mutex::new(1.0),
                muted: AtomicBool::new(false),
                channel_volumes: Mutex::new(vec![1.0; WASAPI_CHANNELS]),
                last_clock_pos: AtomicU64::new(0),
                stream_flags: AtomicU32::new(0),
                capture_packets: Mutex::new(VecDeque::new()),
                capture_acquired: Mutex::new(None),
                capture_device_position: AtomicU64::new(0),
            })
        }

        /// Converts canonical 48 kHz stereo `f32` frames into capture packets in
        /// the client's initialized stream format and enqueues them for
        /// `IAudioCaptureClient::GetBuffer`.
        fn capture_push_stereo_48k(&self, stereo_48k: &[f32], silent: bool) {
            let (fmt, max_frames) = (
                *self
                    .format
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                self.buffer_frames_native.load(Ordering::Acquire).max(1),
            );
            let in_frames = stereo_48k.len() / WASAPI_CHANNELS;
            if in_frames == 0
                || fmt.sample_rate_hz == 0
                || fmt.channels == 0
                || fmt.block_align == 0
            {
                return;
            }
            let out_frames_u128 = (in_frames as u128 * u128::from(fmt.sample_rate_hz)
                + u128::from(WASAPI_SAMPLE_RATE_HZ) / 2)
                / u128::from(WASAPI_SAMPLE_RATE_HZ);
            let out_frames = usize::try_from(out_frames_u128)
                .unwrap_or(super::MAX_RESAMPLED_STEREO_FRAMES)
                .min(super::MAX_RESAMPLED_STEREO_FRAMES);
            if out_frames == 0 {
                return;
            }
            let step = f64::from(WASAPI_SAMPLE_RATE_HZ) / f64::from(fmt.sample_rate_hz);
            if !step.is_finite() || step <= 0.0 {
                return;
            }
            let last = in_frames - 1;
            let Some(interleaved_cap) = out_frames.checked_mul(usize::from(fmt.channels)) else {
                return;
            };
            let mut interleaved = Vec::with_capacity(interleaved_cap);
            for i in 0..out_frames {
                let pos = i as f64 * step;
                let a = (pos as usize).min(last);
                let b = (a + 1).min(last);
                let t = (pos - a as f64) as f32;
                let l = stereo_48k[a * 2] + (stereo_48k[b * 2] - stereo_48k[a * 2]) * t;
                let r = stereo_48k[a * 2 + 1] + (stereo_48k[b * 2 + 1] - stereo_48k[a * 2 + 1]) * t;
                let (l, r) = if silent { (0.0, 0.0) } else { (l, r) };
                for ch in 0..usize::from(fmt.channels) {
                    interleaved.push(match ch {
                        // Downmix stereo to mono by averaging both channels.
                        0 if fmt.channels == 1 => (l + r) * 0.5,
                        0 => l,
                        1 => r,
                        _ => 0.0,
                    });
                }
            }
            let mut bytes = Vec::with_capacity(interleaved.len() * 4);
            for &s in &interleaved {
                let s = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                match (fmt.format_tag, fmt.bits_per_sample) {
                    (WAVE_FORMAT_PCM_TAG, 8) => {
                        bytes.push(((s * 127.0).round() as i16 + 128).clamp(0, 255) as u8);
                    }
                    (WAVE_FORMAT_PCM_TAG, 16) => {
                        bytes.extend_from_slice(&((s * 32_767.0).round() as i16).to_le_bytes());
                    }
                    (WAVE_FORMAT_PCM_TAG, 24) => {
                        let v = (s * 8_388_607.0).round() as i32;
                        bytes.extend_from_slice(&v.to_le_bytes()[..3]);
                    }
                    (WAVE_FORMAT_PCM_TAG, 32) => {
                        bytes.extend_from_slice(
                            &((s * 2_147_483_647.0).round() as i32).to_le_bytes(),
                        );
                    }
                    (WAVE_FORMAT_IEEE_FLOAT_TAG, 32) => {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    (WAVE_FORMAT_IEEE_FLOAT_TAG, 64) => {
                        bytes.extend_from_slice(&(f64::from(s)).to_le_bytes());
                    }
                    _ => {}
                }
            }
            let frame_bytes = usize::from(fmt.block_align);
            let Some(expected_bytes) = out_frames.checked_mul(frame_bytes) else {
                return;
            };
            if expected_bytes == 0 || bytes.len() < expected_bytes {
                return;
            }
            let mut new_packets = Vec::new();
            let mut pos = 0usize;
            while pos < out_frames {
                let frames = (out_frames - pos).min(max_frames as usize);
                let chunk = bytes[pos * frame_bytes..(pos + frames) * frame_bytes].to_vec();
                let flags = if silent {
                    AUDCLNT_BUFFERFLAGS_SILENT
                } else {
                    0
                };
                let device_position = self
                    .capture_device_position
                    .fetch_add(frames as u64, Ordering::AcqRel);
                new_packets.push(CapturePacket {
                    bytes: chunk,
                    frames: frames as u32,
                    flags,
                    device_position,
                });
                pos += frames;
            }
            let mut ring = self
                .capture_packets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let total = ring.len() + new_packets.len();
            let drop_n = total.saturating_sub(CAPTURE_RING_MAX_PACKETS);
            let drop_old = drop_n.min(ring.len());
            for _ in 0..drop_old {
                ring.pop_front();
            }
            let drop_new = drop_n - drop_old;
            if drop_new > 0 {
                new_packets.drain(0..drop_new);
            }
            if drop_n > 0 {
                // WASAPI reports a discontinuity on the first packet after the gap.
                if let Some(front) = ring.front_mut() {
                    front.flags |= AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY;
                } else if let Some(first) = new_packets.first_mut() {
                    first.flags |= AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY;
                }
            }
            ring.extend(new_packets);
            signal_guest_event(self.event_handle.load(Ordering::Acquire));
        }

        fn reset_capture(&self) {
            self.capture_packets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
            self.capture_acquired
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            self.capture_device_position.store(0, Ordering::Release);
        }

        fn start_pump(&self) -> i32 {
            if !self.initialized.load(Ordering::Acquire) {
                return AUDCLNT_E_NOT_INITIALIZED;
            }
            if self.started.swap(true, Ordering::AcqRel) {
                return S_OK;
            }
            let sink = self
                .injected_sink
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .unwrap_or_else(open_default_audio_sink);

            {
                let mut q = self
                    .queue
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.stop = false;
            }

            let queue_arc = Arc::clone(&self.queue);
            let event_arc = Arc::clone(&self.event_handle);
            let handle = std::thread::Builder::new()
                .name("al-wasapi-pump".to_owned())
                .spawn(move || run_wasapi_pump(queue_arc, event_arc, sink));
            match handle {
                Ok(h) => {
                    *self
                        .pump_thread
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(h);
                    signal_guest_event(self.event_handle.load(Ordering::Acquire));
                    S_OK
                }
                Err(_) => {
                    self.started.store(false, Ordering::Release);
                    E_FAIL
                }
            }
        }

        fn stop_pump(&self) -> i32 {
            if !self.initialized.load(Ordering::Acquire) {
                return AUDCLNT_E_NOT_INITIALIZED;
            }
            {
                let mut q = self
                    .queue
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.stop = true;
            }
            self.queue.1.notify_all();
            signal_guest_event(self.event_handle.load(Ordering::Acquire));
            let thread = self
                .pump_thread
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(h) = thread {
                let _ = h.join();
            }
            self.started.store(false, Ordering::Release);
            S_OK
        }

        fn current_padding_native(&self) -> u32 {
            let fmt = *self
                .format
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let max_frames = self.buffer_frames_native.load(Ordering::Acquire);
            let q = self
                .queue
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let frames_48k = q.stereo_48k.len() / WASAPI_CHANNELS;
            if frames_48k == 0 || fmt.sample_rate_hz == 0 {
                return 0;
            }
            let native = (frames_48k as u64 * u64::from(fmt.sample_rate_hz)
                / u64::from(WASAPI_SAMPLE_RATE_HZ)) as u32;
            native.min(max_frames)
        }
    }

    impl Drop for AudioClientCore {
        fn drop(&mut self) {
            if self.started.load(Ordering::Acquire) {
                let _ = self.stop_pump();
            }
        }
    }

    fn run_wasapi_pump(
        queue: Arc<(Mutex<PumpQueue>, Condvar)>,
        event_handle: Arc<AtomicUsize>,
        mut sink: Box<dyn AudioSink>,
    ) {
        let realtime = is_realtime_audio_sink(sink.as_ref());
        let period = Duration::from_millis(10);
        let mut chunk = Vec::with_capacity(960 * WASAPI_CHANNELS);
        loop {
            chunk.clear();
            let mut timed_out = false;
            let should_exit = {
                let (lock, cv) = &*queue;
                let mut q = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while q.stereo_48k.is_empty() && !q.stop {
                    let ev = event_handle.load(Ordering::Acquire);
                    if ev != 0 {
                        let (next_q, wait_res) = cv
                            .wait_timeout(q, period)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        q = next_q;
                        if wait_res.timed_out() && q.stereo_48k.is_empty() && !q.stop {
                            timed_out = true;
                            break;
                        }
                    } else {
                        q = cv
                            .wait(q)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                }
                if q.stereo_48k.is_empty() && q.stop {
                    true
                } else {
                    let take = q.stereo_48k.len().min(480 * WASAPI_CHANNELS);
                    for _ in 0..take {
                        if let Some(s) = q.stereo_48k.pop_front() {
                            chunk.push(s);
                        }
                    }
                    false
                }
            };
            if should_exit {
                signal_guest_event(event_handle.load(Ordering::Acquire));
                break;
            }
            if timed_out {
                signal_guest_event(event_handle.load(Ordering::Acquire));
                continue;
            }
            if chunk.is_empty() {
                continue;
            }
            let mut offset = 0usize;
            let mut retries = 0u32;
            while offset < chunk.len() {
                match sink.write_stereo_f32(&chunk[offset..]) {
                    Ok(0) => {
                        if !realtime {
                            // Capture ring is full: drop excess deterministically instead of hanging.
                            break;
                        }
                        let stop_now = queue
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .stop;
                        retries = retries.saturating_add(1);
                        if stop_now && retries > 25 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Ok(frames) => {
                        offset = offset.saturating_add(frames * WASAPI_CHANNELS);
                        let mut q = queue
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        q.frames_rendered_48k = q.frames_rendered_48k.saturating_add(frames as u64);
                    }
                    Err(_) => {
                        // Device lost: keep draining gracefully so guest never stalls.
                        if realtime {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        break;
                    }
                }
            }
            signal_guest_event(event_handle.load(Ordering::Acquire));
        }
    }

    #[repr(C)]
    struct WasapiComObj {
        vtbl: *const *const c_void,
        magic: u32,
        refs: AtomicU32,
        kind: WasapiObjKind,
        client: Option<Arc<AudioClientCore>>,
    }

    impl WasapiComObj {
        fn alloc(
            vtbl: *const *const c_void,
            kind: WasapiObjKind,
            client: Option<Arc<AudioClientCore>>,
        ) -> *mut Self {
            Box::into_raw(Box::new(Self {
                vtbl,
                magic: COM_MAGIC,
                refs: AtomicU32::new(1),
                kind,
                client,
            }))
        }

        unsafe fn from_ptr<'a>(this: *mut c_void) -> Option<&'a Self> {
            if !valid_mut_ptr(this) {
                return None;
            }
            let obj = &*this.cast::<Self>();
            if obj.magic == COM_MAGIC {
                Some(obj)
            } else {
                None
            }
        }
    }

    fn matches_iid(kind: WasapiObjKind, iid: &Guid) -> bool {
        if *iid == IID_IUNKNOWN {
            return true;
        }
        match kind {
            WasapiObjKind::Enumerator => *iid == IID_IMMDEVICE_ENUMERATOR,
            WasapiObjKind::Collection { .. } => *iid == IID_IMMDEVICE_COLLECTION,
            WasapiObjKind::Device => *iid == IID_IMMDEVICE,
            WasapiObjKind::Endpoint => *iid == IID_IMMENDPOINT,
            WasapiObjKind::PropertyStore => *iid == IID_IPROPERTY_STORE,
            WasapiObjKind::AudioClient => *iid == IID_IAUDIO_CLIENT,
            WasapiObjKind::RenderClient => *iid == IID_IAUDIO_RENDER_CLIENT,
            WasapiObjKind::CaptureClient => *iid == IID_IAUDIO_CAPTURE_CLIENT,
            WasapiObjKind::AudioClock => *iid == IID_IAUDIO_CLOCK,
            WasapiObjKind::SimpleAudioVolume => *iid == IID_ISIMPLE_AUDIO_VOLUME,
            WasapiObjKind::ChannelAudioVolume => *iid == IID_ICHANNEL_AUDIO_VOLUME,
        }
    }

    extern "win64" fn com_query_interface(
        this: *mut c_void,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(ppv) {
            return E_POINTER;
        }
        unsafe { *ppv = ptr::null_mut() };
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        if !valid_ptr(riid) {
            return E_POINTER;
        }
        let iid = unsafe { ptr::read_unaligned(riid) };
        if matches!(obj.kind, WasapiObjKind::Device) && iid == IID_IMMENDPOINT {
            let ep = WasapiComObj::alloc(ENDPOINT_VTBL.as_ptr(), WasapiObjKind::Endpoint, None);
            unsafe { *ppv = ep.cast() };
            return S_OK;
        }
        if matches_iid(obj.kind, &iid) {
            obj.refs.fetch_add(1, Ordering::AcqRel);
            unsafe { *ppv = this };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    extern "win64" fn com_add_ref(this: *mut c_void) -> u32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return 0;
        };
        obj.refs.fetch_add(1, Ordering::AcqRel) + 1
    }

    extern "win64" fn com_release(this: *mut c_void) -> u32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            unsafe {
                drop(Box::from_raw(this.cast::<WasapiComObj>()));
            }
            0
        } else {
            prev.saturating_sub(1)
        }
    }

    // ---- IMMDeviceEnumerator vtable (8 slots) ----
    extern "win64" fn enum_audio_endpoints(
        this: *mut c_void,
        data_flow: u32,
        _state_mask: u32,
        pp_devices: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(pp_devices) {
            return E_POINTER;
        }
        unsafe { *pp_devices = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        let count = match data_flow {
            E_RENDER => 1,
            E_CAPTURE => 1,
            E_ALL => 2,
            _ => return E_INVALIDARG,
        };
        let col = WasapiComObj::alloc(
            COLLECTION_VTBL.as_ptr(),
            WasapiObjKind::Collection { count },
            None,
        );
        unsafe { *pp_devices = col.cast() };
        S_OK
    }

    extern "win64" fn get_default_audio_endpoint(
        this: *mut c_void,
        data_flow: u32,
        role: u32,
        pp_endpoint: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(pp_endpoint) {
            return E_POINTER;
        }
        unsafe { *pp_endpoint = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        if role > 2 {
            return E_INVALIDARG;
        }
        match data_flow {
            E_RENDER | E_CAPTURE | E_ALL => {
                let dev = WasapiComObj::alloc(DEVICE_VTBL.as_ptr(), WasapiObjKind::Device, None);
                unsafe { *pp_endpoint = dev.cast() };
                S_OK
            }
            _ => E_INVALIDARG,
        }
    }

    extern "win64" fn enum_get_device(
        this: *mut c_void,
        pwstr_id: *const u16,
        pp_device: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(pp_device) {
            return E_POINTER;
        }
        unsafe { *pp_device = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() || !valid_ptr(pwstr_id) {
            return E_INVALIDARG;
        }
        let dev = WasapiComObj::alloc(DEVICE_VTBL.as_ptr(), WasapiObjKind::Device, None);
        unsafe { *pp_device = dev.cast() };
        S_OK
    }

    extern "win64" fn enum_register_callback(_this: *mut c_void, _cb: *mut c_void) -> i32 {
        S_OK
    }

    extern "win64" fn enum_unregister_callback(_this: *mut c_void, _cb: *mut c_void) -> i32 {
        S_OK
    }

    #[repr(transparent)]
    struct SyncVtbl<const N: usize>([*const c_void; N]);

    // SAFETY: vtable arrays store immutable function pointers and are never mutated.
    unsafe impl<const N: usize> Sync for SyncVtbl<N> {}

    impl<const N: usize> SyncVtbl<N> {
        const fn as_ptr(&self) -> *const *const c_void {
            self.0.as_ptr()
        }
    }

    static ENUMERATOR_VTBL: SyncVtbl<8> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        enum_audio_endpoints as *const () as *const c_void,
        get_default_audio_endpoint as *const () as *const c_void,
        enum_get_device as *const () as *const c_void,
        enum_register_callback as *const () as *const c_void,
        enum_unregister_callback as *const () as *const c_void,
    ]);

    // ---- IMMDeviceCollection vtable (5 slots) ----
    extern "win64" fn col_get_count(this: *mut c_void, pc_devices: *mut u32) -> i32 {
        if !valid_mut_ptr(pc_devices) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let count = match obj.kind {
            WasapiObjKind::Collection { count } => count,
            _ => return E_INVALIDARG,
        };
        unsafe { *pc_devices = count };
        S_OK
    }

    extern "win64" fn col_item(this: *mut c_void, index: u32, pp_device: *mut *mut c_void) -> i32 {
        if !valid_mut_ptr(pp_device) {
            return E_POINTER;
        }
        unsafe { *pp_device = ptr::null_mut() };
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let count = match obj.kind {
            WasapiObjKind::Collection { count } => count,
            _ => return E_INVALIDARG,
        };
        if index >= count {
            return E_INVALIDARG;
        }
        let dev = WasapiComObj::alloc(DEVICE_VTBL.as_ptr(), WasapiObjKind::Device, None);
        unsafe { *pp_device = dev.cast() };
        S_OK
    }

    static COLLECTION_VTBL: SyncVtbl<5> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        col_get_count as *const () as *const c_void,
        col_item as *const () as *const c_void,
    ]);

    // ---- IMMDevice vtable (7 slots) ----
    extern "win64" fn dev_activate(
        this: *mut c_void,
        riid: *const Guid,
        _cls_ctx: u32,
        _activation_params: *mut c_void,
        pp_interface: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(pp_interface) {
            return E_POINTER;
        }
        unsafe { *pp_interface = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() || !valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = unsafe { ptr::read_unaligned(riid) };
        if iid == IID_IAUDIO_CLIENT || iid == IID_IUNKNOWN {
            let core = AudioClientCore::new(None);
            let client = WasapiComObj::alloc(
                AUDIO_CLIENT_VTBL.as_ptr(),
                WasapiObjKind::AudioClient,
                Some(core),
            );
            unsafe { *pp_interface = client.cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    extern "win64" fn dev_open_property_store(
        this: *mut c_void,
        _stgm_access: u32,
        pp_properties: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(pp_properties) {
            return E_POINTER;
        }
        unsafe { *pp_properties = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        let store =
            WasapiComObj::alloc(PROP_STORE_VTBL.as_ptr(), WasapiObjKind::PropertyStore, None);
        unsafe { *pp_properties = store.cast() };
        S_OK
    }

    extern "win64" fn dev_get_id(this: *mut c_void, ppstr_id: *mut *mut u16) -> i32 {
        if !valid_mut_ptr(ppstr_id) {
            return E_POINTER;
        }
        unsafe { *ppstr_id = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        let ptr = crate::win64_os_ext::default_os_ext()
            .com
            .alloc_wide_string("al-default-render", None);
        if ptr.is_null() {
            return E_FAIL;
        }
        unsafe { *ppstr_id = ptr };
        S_OK
    }

    extern "win64" fn dev_get_state(this: *mut c_void, pdw_state: *mut u32) -> i32 {
        if !valid_mut_ptr(pdw_state) {
            return E_POINTER;
        }
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        unsafe { *pdw_state = DEVICE_STATE_ACTIVE };
        S_OK
    }

    static DEVICE_VTBL: SyncVtbl<7> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        dev_activate as *const () as *const c_void,
        dev_open_property_store as *const () as *const c_void,
        dev_get_id as *const () as *const c_void,
        dev_get_state as *const () as *const c_void,
    ]);

    // ---- IMMEndpoint vtable (4 slots) ----
    extern "win64" fn endpoint_get_data_flow(this: *mut c_void, p_data_flow: *mut u32) -> i32 {
        if !valid_mut_ptr(p_data_flow) {
            return E_POINTER;
        }
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        // eRender = 0
        unsafe { *p_data_flow = 0 };
        S_OK
    }

    static ENDPOINT_VTBL: SyncVtbl<4> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        endpoint_get_data_flow as *const () as *const c_void,
    ]);

    // ---- IPropertyStore minimal vtable (8 slots) ----
    extern "win64" fn ps_get_count(_this: *mut c_void, cprops: *mut u32) -> i32 {
        if !valid_mut_ptr(cprops) {
            return E_POINTER;
        }
        unsafe { *cprops = 0 };
        S_OK
    }

    extern "win64" fn ps_get_at(_this: *mut c_void, _iprop: u32, _pkey: *mut c_void) -> i32 {
        E_INVALIDARG
    }

    // `PKEY_Device_FriendlyName` / `PKEY_Device_DeviceDesc`: `{A45C254E-DF1C-4EFD-8020-67D146A850E0}` (pid 14 / 2)
    // `PKEY_DeviceInterface_FriendlyName`: `{026E516E-B814-414B-83CD-856D6FEF4822}` (pid 2)
    // `PKEY_AudioEngine_DeviceFormat`: `{F19F064D-082C-4E27-BC73-6882A1BB8E4C}` (pid 0)
    // `PKEY_AudioEngine_OEMFormat`: `{E4870E26-3CC5-4CD2-BA46-CA0A9A70ED04}` (pid 3)
    const PKEY_DEVICE_FMTID: Guid = Guid::new(
        0xA45C_254E,
        0xDF1C,
        0x4EFD,
        [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
    );
    const PKEY_DEV_IFACE_FMTID: Guid = Guid::new(
        0x026E_516E,
        0xB814,
        0x414B,
        [0x83, 0xCD, 0x85, 0x6D, 0x6F, 0xEF, 0x48, 0x22],
    );
    const PKEY_AUDIOENGINE_DEVICE_FMTID: Guid = Guid::new(
        0xF19F_064D,
        0x082C,
        0x4E27,
        [0xBC, 0x73, 0x68, 0x82, 0xA1, 0xBB, 0x8E, 0x4C],
    );
    const PKEY_AUDIOENGINE_OEM_FMTID: Guid = Guid::new(
        0xE487_0E26,
        0x3CC5,
        0x4CD2,
        [0xBA, 0x46, 0xCA, 0x0A, 0x9A, 0x70, 0xED, 0x04],
    );
    const VT_LPWSTR: u16 = 31;
    const VT_BLOB: u16 = 65;

    fn alloc_default_mix_format() -> *mut c_void {
        let ptr = crate::win64_os_ext::default_os_ext()
            .com
            .task_mem_alloc(40, None);
        if ptr.is_null() {
            return ptr::null_mut();
        }
        let b = ptr.cast::<u8>();
        unsafe {
            ptr::write_bytes(b, 0, 40);
            ptr::write_unaligned(b.cast::<u16>(), WAVE_FORMAT_EXTENSIBLE);
            ptr::write_unaligned(b.add(2).cast::<u16>(), WASAPI_CHANNELS as u16);
            ptr::write_unaligned(b.add(4).cast::<u32>(), WASAPI_SAMPLE_RATE_HZ);
            ptr::write_unaligned(
                b.add(8).cast::<u32>(),
                WASAPI_SAMPLE_RATE_HZ * (WASAPI_CHANNELS as u32) * 4,
            );
            ptr::write_unaligned(b.add(12).cast::<u16>(), (WASAPI_CHANNELS as u16) * 4);
            ptr::write_unaligned(b.add(14).cast::<u16>(), 32);
            ptr::write_unaligned(b.add(16).cast::<u16>(), 22);
            ptr::write_unaligned(b.add(18).cast::<u16>(), 32);
            ptr::write_unaligned(b.add(20).cast::<u32>(), SPEAKER_FRONT_LEFT_RIGHT);
            ptr::write_unaligned(b.add(24).cast::<Guid>(), KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);
        }
        ptr
    }

    extern "win64" fn ps_get_value(_this: *mut c_void, key: *const c_void, pv: *mut c_void) -> i32 {
        if !valid_mut_ptr(pv) {
            return E_POINTER;
        }
        unsafe { ptr::write_bytes(pv.cast::<u8>(), 0, 24) };
        if (key as usize) >= 0x10000 {
            let fmtid = unsafe { ptr::read_unaligned(key.cast::<Guid>()) };
            let pid = unsafe { ptr::read_unaligned(key.cast::<u8>().add(16).cast::<u32>()) };
            let wants_name = (fmtid == PKEY_DEVICE_FMTID && (pid == 14 || pid == 2))
                || (fmtid == PKEY_DEV_IFACE_FMTID && pid == 2);
            let wants_format = (fmtid == PKEY_AUDIOENGINE_DEVICE_FMTID && pid == 0)
                || (fmtid == PKEY_AUDIOENGINE_OEM_FMTID && pid == 3);
            if wants_name {
                let wstr = crate::win64_os_ext::default_os_ext()
                    .com
                    .alloc_wide_string("AnotherLayer Audio Output", None);
                if !wstr.is_null() {
                    unsafe {
                        let out = pv.cast::<u8>();
                        ptr::copy_nonoverlapping(VT_LPWSTR.to_le_bytes().as_ptr(), out, 2);
                        let ptr_bytes = (wstr as usize as u64).to_le_bytes();
                        ptr::copy_nonoverlapping(ptr_bytes.as_ptr(), out.add(8), 8);
                    }
                }
            } else if wants_format {
                let blob = alloc_default_mix_format();
                if blob.is_null() {
                    return E_FAIL;
                }
                unsafe {
                    let out = pv.cast::<u8>();
                    ptr::copy_nonoverlapping(VT_BLOB.to_le_bytes().as_ptr(), out, 2);
                    ptr::copy_nonoverlapping(40u32.to_le_bytes().as_ptr(), out.add(8), 4);
                    let ptr_bytes = (blob as usize as u64).to_le_bytes();
                    ptr::copy_nonoverlapping(ptr_bytes.as_ptr(), out.add(16), 8);
                }
            }
        }
        S_OK
    }

    extern "win64" fn ps_set_value(
        _this: *mut c_void,
        _key: *const c_void,
        _pv: *const c_void,
    ) -> i32 {
        E_NOTIMPL
    }

    extern "win64" fn ps_commit(_this: *mut c_void) -> i32 {
        S_OK
    }

    static PROP_STORE_VTBL: SyncVtbl<8> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        ps_get_count as *const () as *const c_void,
        ps_get_at as *const () as *const c_void,
        ps_get_value as *const () as *const c_void,
        ps_set_value as *const () as *const c_void,
        ps_commit as *const () as *const c_void,
    ]);

    // ---- IAudioClient vtable (15 slots) ----
    extern "win64" fn ac_initialize(
        this: *mut c_void,
        share_mode: u32,
        stream_flags: u32,
        hns_buffer_duration: i64,
        _hns_periodicity: i64,
        p_format: *const c_void,
        _audio_session_guid: *const Guid,
    ) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if share_mode != AUDCLNT_SHAREMODE_SHARED && share_mode != AUDCLNT_SHAREMODE_EXCLUSIVE {
            return E_INVALIDARG;
        }
        if core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_ALREADY_INITIALIZED;
        }
        let fmt = match unsafe { parse_wave_format_ex(p_format) } {
            Ok(f) => f,
            Err(_) => return AUDCLNT_E_UNSUPPORTED_FORMAT,
        };
        let duration = if hns_buffer_duration > 0 {
            hns_buffer_duration
        } else {
            DEFAULT_BUFFER_HNS
        };
        let raw_frames_i128 =
            (duration as i128) * i128::from(fmt.sample_rate_hz) / i128::from(HNS_PER_SECOND);
        let buffer_frames =
            raw_frames_i128.clamp(MIN_BUFFER_FRAMES as i128, MAX_BUFFER_FRAMES as i128) as usize;
        let cap_48k = ((buffer_frames as u64 * u64::from(WASAPI_SAMPLE_RATE_HZ)
            / u64::from(fmt.sample_rate_hz.max(1))) as usize)
            .clamp(MIN_BUFFER_FRAMES, MAX_BUFFER_FRAMES);

        *core
            .format
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = fmt;
        *core
            .master_volume
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = 1.0;
        core.muted.store(false, Ordering::Release);
        *core
            .channel_volumes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            vec![1.0; usize::from(fmt.channels)];
        core.last_clock_pos.store(0, Ordering::Release);
        core.buffer_frames_native
            .store(buffer_frames as u32, Ordering::Release);
        core.staging_buf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resize(buffer_frames * usize::from(fmt.block_align), 0);
        {
            let mut q = core
                .queue
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.stereo_48k.clear();
            q.capacity_frames_48k = cap_48k;
            q.stop = false;
        }
        core.outstanding_frames.store(0, Ordering::Release);
        core.reset_capture();
        core.stream_flags.store(stream_flags, Ordering::Release);
        core.initialized.store(true, Ordering::Release);
        S_OK
    }

    extern "win64" fn ac_get_buffer_size(this: *mut c_void, p_num_buffer_frames: *mut u32) -> i32 {
        if !valid_mut_ptr(p_num_buffer_frames) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        unsafe { *p_num_buffer_frames = core.buffer_frames_native.load(Ordering::Acquire) };
        S_OK
    }

    extern "win64" fn ac_get_stream_latency(this: *mut c_void, p_hns_latency: *mut i64) -> i32 {
        if !valid_mut_ptr(p_hns_latency) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        unsafe { *p_hns_latency = DEFAULT_PERIOD_HNS };
        S_OK
    }

    extern "win64" fn ac_get_current_padding(
        this: *mut c_void,
        p_num_padding_frames: *mut u32,
    ) -> i32 {
        if !valid_mut_ptr(p_num_padding_frames) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        unsafe { *p_num_padding_frames = core.current_padding_native() };
        S_OK
    }

    extern "win64" fn ac_is_format_supported(
        _this: *mut c_void,
        share_mode: u32,
        p_format: *const c_void,
        pp_closest_match: *mut *mut c_void,
    ) -> i32 {
        if valid_mut_ptr(pp_closest_match) {
            unsafe { *pp_closest_match = ptr::null_mut() };
        }
        if share_mode != AUDCLNT_SHAREMODE_SHARED && share_mode != AUDCLNT_SHAREMODE_EXCLUSIVE {
            return E_INVALIDARG;
        }
        if !valid_ptr(p_format) {
            return E_POINTER;
        }
        match unsafe { parse_wave_format_ex(p_format) } {
            Ok(_) => S_OK,
            Err(_) => {
                if share_mode == AUDCLNT_SHAREMODE_SHARED && valid_mut_ptr(pp_closest_match) {
                    let closest = alloc_default_mix_format();
                    if !closest.is_null() {
                        unsafe { *pp_closest_match = closest };
                        return S_FALSE;
                    }
                }
                AUDCLNT_E_UNSUPPORTED_FORMAT
            }
        }
    }

    extern "win64" fn ac_get_mix_format(
        this: *mut c_void,
        pp_device_format: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(pp_device_format) {
            return E_POINTER;
        }
        unsafe { *pp_device_format = ptr::null_mut() };
        if unsafe { WasapiComObj::from_ptr(this) }.is_none() {
            return E_INVALIDARG;
        }
        let ptr = alloc_default_mix_format();
        if ptr.is_null() {
            return E_FAIL;
        }
        unsafe {
            *pp_device_format = ptr;
        }
        S_OK
    }

    extern "win64" fn ac_get_device_period(
        _this: *mut c_void,
        p_default: *mut i64,
        p_min: *mut i64,
    ) -> i32 {
        if valid_mut_ptr(p_default) {
            unsafe { *p_default = DEFAULT_PERIOD_HNS };
        }
        if valid_mut_ptr(p_min) {
            unsafe { *p_min = MIN_PERIOD_HNS };
        }
        if !valid_mut_ptr(p_default) && !valid_mut_ptr(p_min) {
            return E_POINTER;
        }
        S_OK
    }

    extern "win64" fn ac_start(this: *mut c_void) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        core.start_pump()
    }

    extern "win64" fn ac_stop(this: *mut c_void) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        core.stop_pump()
    }

    extern "win64" fn ac_reset(this: *mut c_void) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        if core.started.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_STOPPED;
        }
        if core.outstanding_frames.load(Ordering::Acquire) != 0 {
            return AUDCLNT_E_BUFFER_OPERATION_PENDING;
        }
        if core
            .capture_acquired
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
        {
            return AUDCLNT_E_BUFFER_OPERATION_PENDING;
        }
        let mut q = core
            .queue
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.stereo_48k.clear();
        core.reset_capture();
        S_OK
    }

    extern "win64" fn ac_set_event_handle(this: *mut c_void, event_handle: *mut c_void) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        core.event_handle
            .store(event_handle as usize, Ordering::Release);
        S_OK
    }

    extern "win64" fn ac_get_service(
        this: *mut c_void,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        if !valid_mut_ptr(ppv) {
            return E_POINTER;
        }
        unsafe { *ppv = ptr::null_mut() };
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        if !valid_ptr(riid) {
            return E_POINTER;
        }
        let iid = unsafe { ptr::read_unaligned(riid) };
        if iid == IID_IAUDIO_RENDER_CLIENT || iid == IID_IUNKNOWN {
            let rc = WasapiComObj::alloc(
                RENDER_CLIENT_VTBL.as_ptr(),
                WasapiObjKind::RenderClient,
                Some(Arc::clone(core)),
            );
            unsafe { *ppv = rc.cast() };
            S_OK
        } else if iid == IID_IAUDIO_CAPTURE_CLIENT {
            let cc = WasapiComObj::alloc(
                CAPTURE_CLIENT_VTBL.as_ptr(),
                WasapiObjKind::CaptureClient,
                Some(Arc::clone(core)),
            );
            unsafe { *ppv = cc.cast() };
            S_OK
        } else if iid == IID_IAUDIO_CLOCK {
            let clk = WasapiComObj::alloc(
                AUDIO_CLOCK_VTBL.as_ptr(),
                WasapiObjKind::AudioClock,
                Some(Arc::clone(core)),
            );
            unsafe { *ppv = clk.cast() };
            S_OK
        } else if iid == IID_ISIMPLE_AUDIO_VOLUME {
            let vol = WasapiComObj::alloc(
                SIMPLE_AUDIO_VOLUME_VTBL.as_ptr(),
                WasapiObjKind::SimpleAudioVolume,
                Some(Arc::clone(core)),
            );
            unsafe { *ppv = vol.cast() };
            S_OK
        } else if iid == IID_ICHANNEL_AUDIO_VOLUME {
            let cvol = WasapiComObj::alloc(
                CHANNEL_AUDIO_VOLUME_VTBL.as_ptr(),
                WasapiObjKind::ChannelAudioVolume,
                Some(Arc::clone(core)),
            );
            unsafe { *ppv = cvol.cast() };
            S_OK
        } else {
            let _ = AUDCLNT_E_NO_SINGLE_PROCESS;
            E_NOINTERFACE
        }
    }

    static AUDIO_CLIENT_VTBL: SyncVtbl<15> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        ac_initialize as *const () as *const c_void,
        ac_get_buffer_size as *const () as *const c_void,
        ac_get_stream_latency as *const () as *const c_void,
        ac_get_current_padding as *const () as *const c_void,
        ac_is_format_supported as *const () as *const c_void,
        ac_get_mix_format as *const () as *const c_void,
        ac_get_device_period as *const () as *const c_void,
        ac_start as *const () as *const c_void,
        ac_stop as *const () as *const c_void,
        ac_reset as *const () as *const c_void,
        ac_set_event_handle as *const () as *const c_void,
        ac_get_service as *const () as *const c_void,
    ]);

    // ---- IAudioRenderClient vtable (5 slots) ----
    extern "win64" fn rc_get_buffer(
        this: *mut c_void,
        num_frames_requested: u32,
        pp_data: *mut *mut u8,
    ) -> i32 {
        if !valid_mut_ptr(pp_data) {
            return E_POINTER;
        }
        unsafe { *pp_data = ptr::null_mut() };
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        if core.outstanding_frames.load(Ordering::Acquire) != 0 {
            return AUDCLNT_E_OUT_OF_ORDER;
        }
        let max_frames = core.buffer_frames_native.load(Ordering::Acquire);
        let padding = core.current_padding_native();
        let avail = max_frames.saturating_sub(padding);
        if num_frames_requested > avail {
            return AUDCLNT_E_BUFFER_TOO_LARGE;
        }
        let fmt = *core
            .format
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(bytes_needed) =
            (num_frames_requested as usize).checked_mul(usize::from(fmt.block_align))
        else {
            return AUDCLNT_E_BUFFER_TOO_LARGE;
        };
        let mut staging = core
            .staging_buf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if staging.len() < bytes_needed {
            return AUDCLNT_E_BUFFER_TOO_LARGE;
        }
        staging[..bytes_needed].fill(0);
        core.outstanding_frames
            .store(num_frames_requested, Ordering::Release);
        // SAFETY: `staging_buf` is not resized until re-initialization (forbidden once initialized),
        // and the caller must call `ReleaseBuffer` before the next `GetBuffer` or `Release`.
        unsafe { *pp_data = staging.as_mut_ptr() };
        S_OK
    }

    extern "win64" fn rc_release_buffer(
        this: *mut c_void,
        num_frames_written: u32,
        dw_flags: u32,
    ) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        let outstanding = core.outstanding_frames.load(Ordering::Acquire);
        if num_frames_written > outstanding {
            return E_INVALIDARG;
        }
        let fmt = *core
            .format
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stereo_48k = Vec::new();
        if num_frames_written > 0 {
            if (dw_flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 {
                let out_frames_u64 = u64::from(num_frames_written)
                    .saturating_mul(u64::from(WASAPI_SAMPLE_RATE_HZ))
                    / u64::from(fmt.sample_rate_hz.max(1));
                let out_frames = usize::try_from(out_frames_u64)
                    .unwrap_or(MAX_BUFFER_FRAMES)
                    .min(MAX_BUFFER_FRAMES);
                stereo_48k.resize(out_frames * WASAPI_CHANNELS, 0.0);
            } else {
                let Some(byte_len) =
                    (num_frames_written as usize).checked_mul(usize::from(fmt.block_align))
                else {
                    core.outstanding_frames.store(0, Ordering::Release);
                    return E_INVALIDARG;
                };
                let staging = core
                    .staging_buf
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if byte_len > staging.len() {
                    core.outstanding_frames.store(0, Ordering::Release);
                    return E_INVALIDARG;
                }
                let mut decoded = Vec::new();
                if decode_pcm_to_f32(
                    &staging[..byte_len],
                    fmt.format_tag,
                    fmt.bits_per_sample,
                    &mut decoded,
                )
                .is_err()
                {
                    core.outstanding_frames.store(0, Ordering::Release);
                    return E_FAIL;
                }
                mix_to_stereo_48k(
                    &decoded,
                    usize::from(fmt.channels),
                    fmt.sample_rate_hz,
                    &mut stereo_48k,
                );
                let muted = core.muted.load(Ordering::Acquire);
                let master_vol = *core
                    .master_volume
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let ch_vols = core
                    .channel_volumes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let gain_l = if muted {
                    0.0
                } else {
                    master_vol * ch_vols.first().copied().unwrap_or(1.0)
                };
                let gain_r = if muted {
                    0.0
                } else {
                    master_vol
                        * ch_vols
                            .get(1)
                            .copied()
                            .unwrap_or_else(|| ch_vols.first().copied().unwrap_or(1.0))
                };
                if muted
                    || (gain_l - 1.0).abs() > f32::EPSILON
                    || (gain_r - 1.0).abs() > f32::EPSILON
                {
                    for pair in stereo_48k.chunks_exact_mut(WASAPI_CHANNELS) {
                        pair[0] *= gain_l;
                        pair[1] *= gain_r;
                    }
                }
            }
        }
        core.outstanding_frames.store(0, Ordering::Release);

        if !stereo_48k.is_empty() {
            let (lock, cv) = &*core.queue;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.frames_submitted_native = q
                .frames_submitted_native
                .saturating_add(u64::from(num_frames_written));
            let max_samples = q.capacity_frames_48k * WASAPI_CHANNELS;
            let free = max_samples.saturating_sub(q.stereo_48k.len());
            let push_n = stereo_48k.len().min(free);
            q.stereo_48k.extend(&stereo_48k[..push_n]);
            drop(q);
            cv.notify_one();
        }
        if (core.stream_flags.load(Ordering::Acquire) & AUDCLNT_STREAMFLAGS_LOOPBACK) != 0
            && !stereo_48k.is_empty()
        {
            core.capture_push_stereo_48k(&stereo_48k, (dw_flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0);
        }
        S_OK
    }

    static RENDER_CLIENT_VTBL: SyncVtbl<5> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        rc_get_buffer as *const () as *const c_void,
        rc_release_buffer as *const () as *const c_void,
    ]);

    // ---- IAudioCaptureClient vtable (6 slots) ----
    extern "win64" fn cc_get_buffer(
        this: *mut c_void,
        pp_data: *mut *mut u8,
        p_num_frames_to_read: *mut u32,
        pdw_flags: *mut u32,
        pu64_device_position: *mut u64,
        pu64_qpc_position: *mut u64,
    ) -> i32 {
        if !valid_mut_ptr(pp_data)
            || !valid_mut_ptr(p_num_frames_to_read)
            || !valid_mut_ptr(pdw_flags)
        {
            return E_POINTER;
        }
        unsafe {
            ptr::write_unaligned(pp_data, ptr::null_mut());
            ptr::write_unaligned(p_num_frames_to_read, 0);
            ptr::write_unaligned(pdw_flags, 0);
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        if !matches!(obj.kind, WasapiObjKind::CaptureClient) {
            return E_INVALIDARG;
        }
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        let mut acquired = core
            .capture_acquired
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if acquired.is_some() {
            return AUDCLNT_E_OUT_OF_ORDER;
        }
        let packet = core
            .capture_packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        let Some(mut packet) = packet else {
            return AUDCLNT_S_BUFFER_EMPTY;
        };
        let frames = packet.frames;
        let flags = packet.flags;
        let device_position = packet.device_position;
        unsafe {
            ptr::write_unaligned(pp_data, packet.bytes.as_mut_ptr());
            ptr::write_unaligned(p_num_frames_to_read, frames);
            ptr::write_unaligned(pdw_flags, flags);
            if valid_mut_ptr(pu64_device_position) {
                ptr::write_unaligned(pu64_device_position, device_position);
            }
            if valid_mut_ptr(pu64_qpc_position) {
                ptr::write_unaligned(pu64_qpc_position, 0);
            }
        }
        *acquired = Some(packet);
        S_OK
    }

    extern "win64" fn cc_release_buffer(this: *mut c_void, num_frames_read: u32) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        if !matches!(obj.kind, WasapiObjKind::CaptureClient) {
            return E_INVALIDARG;
        }
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        let mut acquired = core
            .capture_acquired
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(packet) = acquired.as_ref() else {
            return AUDCLNT_E_OUT_OF_ORDER;
        };
        if num_frames_read == 0 {
            // Per the WASAPI contract, 0 means the client did not consume the
            // packet; release the outstanding acquisition but keep the packet
            // at the front of the ring so the next GetBuffer returns it.
            let packet = acquired.take().expect("acquired packet checked above");
            core.capture_packets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push_front(packet);
            return S_OK;
        }
        if num_frames_read != packet.frames {
            return AUDCLNT_E_INVALID_SIZE;
        }
        acquired.take();
        S_OK
    }

    extern "win64" fn cc_get_next_packet_size(
        this: *mut c_void,
        p_num_frames_in_next_packet: *mut u32,
    ) -> i32 {
        if !valid_mut_ptr(p_num_frames_in_next_packet) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        if !matches!(obj.kind, WasapiObjKind::CaptureClient) {
            return E_INVALIDARG;
        }
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        let ring = core
            .capture_packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            ptr::write_unaligned(
                p_num_frames_in_next_packet,
                ring.front().map_or(0, |p| p.frames),
            );
        }
        S_OK
    }

    static CAPTURE_CLIENT_VTBL: SyncVtbl<6> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        cc_get_buffer as *const () as *const c_void,
        cc_release_buffer as *const () as *const c_void,
        cc_get_next_packet_size as *const () as *const c_void,
    ]);

    // ---- IAudioClock vtable (6 slots) ----
    extern "win64" fn clk_get_frequency(this: *mut c_void, pu64_freq: *mut u64) -> i32 {
        if !valid_mut_ptr(pu64_freq) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        let fmt = *core
            .format
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe { *pu64_freq = u64::from(fmt.sample_rate_hz) * u64::from(fmt.block_align) };
        S_OK
    }

    extern "win64" fn clk_get_position(
        this: *mut c_void,
        pu64_pos: *mut u64,
        pu64_qpc_pos: *mut u64,
    ) -> i32 {
        if !valid_mut_ptr(pu64_pos) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        let fmt = *core
            .format
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let frames_48k = core
            .queue
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .frames_rendered_48k;
        let native_frames = (frames_48k.saturating_mul(u64::from(fmt.sample_rate_hz)))
            / u64::from(WASAPI_SAMPLE_RATE_HZ);
        let computed = native_frames.saturating_mul(u64::from(fmt.block_align));
        let prev = core.last_clock_pos.load(Ordering::Acquire);
        let mono = computed.max(prev);
        core.last_clock_pos.store(mono, Ordering::Release);
        unsafe { *pu64_pos = mono };
        if valid_mut_ptr(pu64_qpc_pos) {
            let qpc_hns = (frames_48k.saturating_mul(HNS_PER_SECOND as u64))
                / u64::from(WASAPI_SAMPLE_RATE_HZ);
            unsafe { *pu64_qpc_pos = qpc_hns };
        }
        S_OK
    }

    extern "win64" fn clk_get_characteristics(
        this: *mut c_void,
        pdw_characteristics: *mut u32,
    ) -> i32 {
        if !valid_mut_ptr(pdw_characteristics) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        unsafe { *pdw_characteristics = AUDIOCLOCK_CHARACTERISTIC_FIXED_FREQ };
        S_OK
    }

    static AUDIO_CLOCK_VTBL: SyncVtbl<6> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        clk_get_frequency as *const () as *const c_void,
        clk_get_position as *const () as *const c_void,
        clk_get_characteristics as *const () as *const c_void,
    ]);

    // ---- ISimpleAudioVolume vtable (7 slots) ----
    extern "win64" fn sav_set_master_volume(
        this: *mut c_void,
        level: f32,
        _event_context: *const Guid,
    ) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !level.is_finite() || !(0.0..=1.0).contains(&level) {
            return E_INVALIDARG;
        }
        *core
            .master_volume
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = level;
        S_OK
    }

    extern "win64" fn sav_get_master_volume(this: *mut c_void, p_level: *mut f32) -> i32 {
        if !valid_mut_ptr(p_level) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        let level = *core
            .master_volume
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe { *p_level = level };
        S_OK
    }

    extern "win64" fn sav_set_mute(
        this: *mut c_void,
        mute: i32,
        _event_context: *const Guid,
    ) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        core.muted.store(mute != 0, Ordering::Release);
        S_OK
    }

    extern "win64" fn sav_get_mute(this: *mut c_void, p_mute: *mut i32) -> i32 {
        if !valid_mut_ptr(p_mute) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        unsafe { *p_mute = i32::from(core.muted.load(Ordering::Acquire)) };
        S_OK
    }

    static SIMPLE_AUDIO_VOLUME_VTBL: SyncVtbl<7> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        sav_set_master_volume as *const () as *const c_void,
        sav_get_master_volume as *const () as *const c_void,
        sav_set_mute as *const () as *const c_void,
        sav_get_mute as *const () as *const c_void,
    ]);

    // ---- IChannelAudioVolume vtable (8 slots) ----
    extern "win64" fn cav_get_channel_count(this: *mut c_void, p_count: *mut u32) -> i32 {
        if !valid_mut_ptr(p_count) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        let len = core
            .channel_volumes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        unsafe { *p_count = len as u32 };
        S_OK
    }

    extern "win64" fn cav_set_channel_volume(
        this: *mut c_void,
        index: u32,
        level: f32,
        _event_context: *const Guid,
    ) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !level.is_finite() || !(0.0..=1.0).contains(&level) {
            return E_INVALIDARG;
        }
        let mut vols = core
            .channel_volumes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot) = vols.get_mut(index as usize) else {
            return E_INVALIDARG;
        };
        *slot = level;
        S_OK
    }

    extern "win64" fn cav_get_channel_volume(
        this: *mut c_void,
        index: u32,
        p_level: *mut f32,
    ) -> i32 {
        if !valid_mut_ptr(p_level) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        let vols = core
            .channel_volumes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(&val) = vols.get(index as usize) else {
            return E_INVALIDARG;
        };
        unsafe { *p_level = val };
        S_OK
    }

    extern "win64" fn cav_set_all_volumes(
        this: *mut c_void,
        count: u32,
        p_levels: *const f32,
        _event_context: *const Guid,
    ) -> i32 {
        if !valid_ptr(p_levels) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        let mut vols = core
            .channel_volumes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if count as usize != vols.len() {
            return E_INVALIDARG;
        }
        let mut next = Vec::with_capacity(vols.len());
        for i in 0..vols.len() {
            let v = unsafe { ptr::read_unaligned(p_levels.add(i)) };
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return E_INVALIDARG;
            }
            next.push(v);
        }
        *vols = next;
        S_OK
    }

    extern "win64" fn cav_get_all_volumes(
        this: *mut c_void,
        count: u32,
        p_levels: *mut f32,
    ) -> i32 {
        if !valid_mut_ptr(p_levels) {
            return E_POINTER;
        }
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(this) }) else {
            return E_INVALIDARG;
        };
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        let vols = core
            .channel_volumes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if count as usize != vols.len() {
            return E_INVALIDARG;
        }
        for (i, &val) in vols.iter().enumerate() {
            unsafe { ptr::write_unaligned(p_levels.add(i), val) };
        }
        S_OK
    }

    static CHANNEL_AUDIO_VOLUME_VTBL: SyncVtbl<8> = SyncVtbl([
        com_query_interface as *const () as *const c_void,
        com_add_ref as *const () as *const c_void,
        com_release as *const () as *const c_void,
        cav_get_channel_count as *const () as *const c_void,
        cav_set_channel_volume as *const () as *const c_void,
        cav_get_channel_volume as *const () as *const c_void,
        cav_set_all_volumes as *const () as *const c_void,
        cav_get_all_volumes as *const () as *const c_void,
    ]);

    /// Hook called by `ole32.dll!CoCreateInstance` to instantiate `CLSID_MMDeviceEnumerator`.
    ///
    /// # Safety
    /// `ppv` must be a valid writable pointer when non-null.
    pub unsafe fn try_co_create_mmdevice_enumerator(
        clsid: &Guid,
        p_unk_outer: *mut c_void,
        iid: &Guid,
        ppv: *mut *mut c_void,
    ) -> Option<i32> {
        if *clsid != CLSID_MMDEVICE_ENUMERATOR {
            return None;
        }
        if !p_unk_outer.is_null() {
            return Some(CLASS_E_NOAGGREGATION);
        }
        if *iid != IID_IUNKNOWN && *iid != IID_IMMDEVICE_ENUMERATOR {
            return Some(E_NOINTERFACE);
        }
        let obj = WasapiComObj::alloc(ENUMERATOR_VTBL.as_ptr(), WasapiObjKind::Enumerator, None);
        *ppv = obj.cast();
        Some(S_OK)
    }

    /// Creates a refcounted guest COM `IAudioClient` bound directly to `sink`
    /// (used for deterministic unit testing with [`super::SharedCaptureSink`]).
    #[must_use]
    pub fn create_audio_client_with_sink(sink: Box<dyn AudioSink>) -> *mut c_void {
        let core = AudioClientCore::new(Some(sink));
        WasapiComObj::alloc(
            AUDIO_CLIENT_VTBL.as_ptr(),
            WasapiObjKind::AudioClient,
            Some(core),
        )
        .cast()
    }

    /// Enqueues deterministic 48 kHz stereo `f32` frames into a guest
    /// `IAudioClient`'s capture ring in the client's initialized stream format.
    ///
    /// Returns `E_INVALIDARG` for an unrecognized client pointer.
    ///
    /// # Safety
    /// `client` must be a valid pointer to a live `IAudioClient` COM object
    /// created by `create_audio_client_with_sink` or `IMMDevice::Activate`.
    pub unsafe fn push_capture_stereo_48k(
        client: *mut c_void,
        stereo_48k: &[f32],
        silent: bool,
    ) -> i32 {
        let Some(obj) = (unsafe { WasapiComObj::from_ptr(client) }) else {
            return E_INVALIDARG;
        };
        if !matches!(obj.kind, WasapiObjKind::AudioClient) {
            return E_INVALIDARG;
        }
        let Some(core) = obj.client.as_ref() else {
            return E_INVALIDARG;
        };
        if !core.initialized.load(Ordering::Acquire) {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        core.capture_push_stereo_48k(stereo_48k, silent);
        S_OK
    }
}

pub use guest_wasapi::{
    create_audio_client_with_sink, push_capture_stereo_48k, set_event_signal_hook,
    try_co_create_mmdevice_enumerator, CLSID_MMDEVICE_ENUMERATOR, IID_IAUDIO_CAPTURE_CLIENT,
    IID_IAUDIO_CLIENT, IID_IAUDIO_RENDER_CLIENT, IID_IMMDEVICE, IID_IMMDEVICE_COLLECTION,
    IID_IMMDEVICE_ENUMERATOR, IID_IPROPERTY_STORE,
};

// ============================================================================
// Pure-Rust winmm.dll waveOut* Playback Engine
// ============================================================================

/// Pure-Rust `winmm.dll!waveOut*` playback engine backed by [`AudioSink`]
/// (live ALSA on Linux, WASAPI on Windows, or deterministic [`CaptureAudioSink`]
/// under `AL_AUDIO_SINK=null` / headless CI).
pub mod winmm_waveout {
    use super::{
        decode_pcm_to_f32, is_realtime_audio_sink, mix_to_stereo_48k, open_default_audio_sink,
        parse_wave_format_ex, AudioSink, ParsedWaveFormat, WASAPI_CHANNELS,
    };
    use std::collections::{BTreeMap, VecDeque};
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::JoinHandle;
    use std::time::Duration;

    pub const MMSYSERR_NOERROR: u32 = 0;
    pub const MMSYSERR_BADDEVICEID: u32 = 2;
    pub const MMSYSERR_INVALHANDLE: u32 = 5;
    pub const MMSYSERR_INVALPARAM: u32 = 11;
    pub const WAVERR_BADFORMAT: u32 = 32;
    pub const WAVERR_STILLPLAYING: u32 = 33;
    pub const WAVERR_UNPREPARED: u32 = 34;

    pub const WAVE_MAPPER: u32 = u32::MAX;
    pub const WAVE_FORMAT_QUERY: u32 = 0x0000_0001;
    pub const CALLBACK_TYPEMASK: u32 = 0x0007_0000;
    pub const CALLBACK_NULL: u32 = 0x0000_0000;
    pub const CALLBACK_WINDOW: u32 = 0x0001_0000;
    pub const CALLBACK_THREAD: u32 = 0x0002_0000;
    pub const CALLBACK_FUNCTION: u32 = 0x0003_0000;
    pub const CALLBACK_EVENT: u32 = 0x0005_0000;

    pub const WHDR_DONE: u32 = 0x0000_0001;
    pub const WHDR_PREPARED: u32 = 0x0000_0002;
    pub const WHDR_INQUEUE: u32 = 0x0000_0010;

    pub const WOM_OPEN: u32 = 0x03BB;
    pub const WOM_CLOSE: u32 = 0x03BC;
    pub const WOM_DONE: u32 = 0x03BD;

    const WAVE_FORMAT_1M08: u32 = 0x0000_0001;
    const WAVE_FORMAT_1S08: u32 = 0x0000_0002;
    const WAVE_FORMAT_1M16: u32 = 0x0000_0004;
    const WAVE_FORMAT_1S16: u32 = 0x0000_0008;
    const WAVE_FORMAT_2M08: u32 = 0x0000_0010;
    const WAVE_FORMAT_2S08: u32 = 0x0000_0020;
    const WAVE_FORMAT_2M16: u32 = 0x0000_0040;
    const WAVE_FORMAT_2S16: u32 = 0x0000_0080;
    const WAVE_FORMAT_4M08: u32 = 0x0000_0100;
    const WAVE_FORMAT_4S08: u32 = 0x0000_0200;
    const WAVE_FORMAT_4M16: u32 = 0x0000_0400;
    const WAVE_FORMAT_4S16: u32 = 0x0000_0800;
    const WAVE_FORMAT_48M16: u32 = 0x0000_4000;
    const WAVE_FORMAT_48S16: u32 = 0x0000_8000;

    const WAVECAPS_VOLUME: u32 = 0x0004;
    const WAVECAPS_LRVOLUME: u32 = 0x0008;
    const MAX_WAVEOUT_BUFFER_BYTES: usize = 16 * 1024 * 1024;
    const MAX_WAVEOUT_QUEUE_SAMPLES: usize = 192_000 * WASAPI_CHANNELS;

    /// Win64 `WAVEHDR` layout (48 bytes on x86_64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct WaveHdr {
        pub lp_data: *mut u8,
        pub dw_buffer_length: u32,
        pub dw_bytes_recorded: u32,
        pub dw_user: usize,
        pub dw_flags: u32,
        pub dw_loops: u32,
        pub lp_next: *mut WaveHdr,
        pub reserved: usize,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<WaveHdr>() == 48);

    /// Win32 `WAVEOUTCAPSW` layout (84 bytes).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct WaveOutCapsW {
        pub w_mid: u16,
        pub w_pid: u16,
        pub v_driver_version: u32,
        pub sz_pname: [u16; 32],
        pub dw_formats: u32,
        pub w_channels: u16,
        pub w_reserved1: u16,
        pub dw_support: u32,
    }

    const _: () = assert!(std::mem::size_of::<WaveOutCapsW>() == 84);

    /// Win32 `WAVEOUTCAPSA` layout (52 bytes).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct WaveOutCapsA {
        pub w_mid: u16,
        pub w_pid: u16,
        pub v_driver_version: u32,
        pub sz_pname: [u8; 32],
        pub dw_formats: u32,
        pub w_channels: u16,
        pub w_reserved1: u16,
        pub dw_support: u32,
    }

    const _: () = assert!(std::mem::size_of::<WaveOutCapsA>() == 52);

    type WaveOutCallbackFn = unsafe extern "win64" fn(*mut c_void, u32, usize, usize, usize);

    struct WaveOutQueue {
        stereo_48k: VecDeque<f32>,
        stop: bool,
        frames_written: u64,
    }

    struct WaveOutDevice {
        handle: usize,
        format: ParsedWaveFormat,
        callback_kind: u32,
        callback: usize,
        instance: usize,
        volume_left: f32,
        volume_right: f32,
        queue: Arc<(Mutex<WaveOutQueue>, Condvar)>,
        pump_thread: Option<JoinHandle<()>>,
        frames_submitted: u64,
    }

    impl WaveOutDevice {
        fn invoke_callback(&self, msg: u32, param1: usize, param2: usize) {
            if self.callback_kind == CALLBACK_FUNCTION && self.callback >= 0x10000 {
                // SAFETY: caller supplied a Win64 `waveOutProc` callback pointer via `waveOutOpen`.
                let cb: WaveOutCallbackFn = unsafe { std::mem::transmute(self.callback) };
                unsafe {
                    cb(
                        self.handle as *mut c_void,
                        msg,
                        self.instance,
                        param1,
                        param2,
                    );
                }
            } else if self.callback_kind == CALLBACK_EVENT && self.callback != 0 {
                crate::win64_os_ext::default_os_ext().signal_guest_event(self.callback as u64);
            }
        }

        fn shutdown(&mut self) {
            {
                let mut q = self
                    .queue
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.stop = true;
            }
            self.queue.1.notify_all();
            if let Some(h) = self.pump_thread.take() {
                let _ = h.join();
            }
        }
    }

    impl Drop for WaveOutDevice {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    fn run_waveout_pump(queue: Arc<(Mutex<WaveOutQueue>, Condvar)>, mut sink: Box<dyn AudioSink>) {
        let realtime = is_realtime_audio_sink(sink.as_ref());
        let mut chunk = Vec::with_capacity(960 * WASAPI_CHANNELS);
        loop {
            chunk.clear();
            let exit = {
                let (lock, cv) = &*queue;
                let mut q = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while q.stereo_48k.is_empty() && !q.stop {
                    q = cv
                        .wait(q)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if q.stereo_48k.is_empty() && q.stop {
                    true
                } else {
                    let take = q.stereo_48k.len().min(480 * WASAPI_CHANNELS);
                    for _ in 0..take {
                        if let Some(s) = q.stereo_48k.pop_front() {
                            chunk.push(s);
                        }
                    }
                    false
                }
            };
            if exit {
                break;
            }
            let mut offset = 0usize;
            let mut retries = 0u32;
            while offset < chunk.len() {
                match sink.write_stereo_f32(&chunk[offset..]) {
                    Ok(0) => {
                        if !realtime {
                            break;
                        }
                        let stop_now = queue
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .stop;
                        retries = retries.saturating_add(1);
                        if stop_now && retries > 25 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Ok(frames) => {
                        offset = offset.saturating_add(frames * WASAPI_CHANNELS);
                        let mut q = queue
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        q.frames_written = q.frames_written.saturating_add(frames as u64);
                    }
                    Err(_) => {
                        if realtime {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        break;
                    }
                }
            }
        }
    }

    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x574F_0001);

    fn registry() -> &'static Mutex<BTreeMap<usize, WaveOutDevice>> {
        static REG: OnceLock<Mutex<BTreeMap<usize, WaveOutDevice>>> = OnceLock::new();
        REG.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    #[cfg(target_arch = "x86_64")]
    const MAX_VALID_USER_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
    #[cfg(not(target_arch = "x86_64"))]
    const MAX_VALID_USER_PTR: usize = usize::MAX;

    #[inline]
    fn valid_ptr<T>(p: *const T) -> bool {
        let addr = p as usize;
        !p.is_null() && (0x10000..=MAX_VALID_USER_PTR).contains(&addr)
    }

    #[inline]
    fn valid_mut_ptr<T>(p: *mut T) -> bool {
        let addr = p as usize;
        !p.is_null() && (0x10000..=MAX_VALID_USER_PTR).contains(&addr)
    }

    /// Returns the number of waveform-audio output devices (`1` default output device).
    #[must_use]
    pub fn wave_out_get_num_devs() -> u32 {
        1
    }

    /// Populates `WAVEOUTCAPSA` for device `0` (or `WAVE_MAPPER`).
    ///
    /// # Safety
    /// If `pwoc` is non-null, it must be writable for `cbwoc` bytes.
    pub unsafe fn wave_out_get_dev_caps_a(device_id: usize, pwoc: *mut c_void, cbwoc: u32) -> u32 {
        if device_id != 0 && device_id != WAVE_MAPPER as usize {
            return MMSYSERR_BADDEVICEID;
        }
        if !valid_mut_ptr(pwoc) || (cbwoc as usize) < std::mem::size_of::<WaveOutCapsA>() {
            return MMSYSERR_INVALPARAM;
        }
        let mut name = [0u8; 32];
        let src = b"AnotherLayer Audio Out";
        let n = src.len().min(31);
        name[..n].copy_from_slice(&src[..n]);
        let caps = WaveOutCapsA {
            w_mid: 1,
            w_pid: 1,
            v_driver_version: 0x0100,
            sz_pname: name,
            dw_formats: WAVE_FORMAT_1M08
                | WAVE_FORMAT_1S08
                | WAVE_FORMAT_1M16
                | WAVE_FORMAT_1S16
                | WAVE_FORMAT_2M08
                | WAVE_FORMAT_2S08
                | WAVE_FORMAT_2M16
                | WAVE_FORMAT_2S16
                | WAVE_FORMAT_4M08
                | WAVE_FORMAT_4S08
                | WAVE_FORMAT_4M16
                | WAVE_FORMAT_4S16
                | WAVE_FORMAT_48M16
                | WAVE_FORMAT_48S16,
            w_channels: 2,
            w_reserved1: 0,
            dw_support: WAVECAPS_VOLUME | WAVECAPS_LRVOLUME,
        };
        ptr::write_unaligned(pwoc.cast::<WaveOutCapsA>(), caps);
        MMSYSERR_NOERROR
    }

    /// Populates `WAVEOUTCAPSW` for device `0` (or `WAVE_MAPPER`).
    ///
    /// # Safety
    /// If `pwoc` is non-null, it must be writable for `cbwoc` bytes.
    pub unsafe fn wave_out_get_dev_caps_w(device_id: usize, pwoc: *mut c_void, cbwoc: u32) -> u32 {
        if device_id != 0 && device_id != WAVE_MAPPER as usize {
            return MMSYSERR_BADDEVICEID;
        }
        if !valid_mut_ptr(pwoc) || (cbwoc as usize) < std::mem::size_of::<WaveOutCapsW>() {
            return MMSYSERR_INVALPARAM;
        }
        let mut name = [0u16; 32];
        let units: Vec<u16> = "AnotherLayer Audio Out".encode_utf16().collect();
        let n = units.len().min(31);
        name[..n].copy_from_slice(&units[..n]);
        let caps = WaveOutCapsW {
            w_mid: 1,
            w_pid: 1,
            v_driver_version: 0x0100,
            sz_pname: name,
            dw_formats: WAVE_FORMAT_1M08
                | WAVE_FORMAT_1S08
                | WAVE_FORMAT_1M16
                | WAVE_FORMAT_1S16
                | WAVE_FORMAT_2M08
                | WAVE_FORMAT_2S08
                | WAVE_FORMAT_2M16
                | WAVE_FORMAT_2S16
                | WAVE_FORMAT_4M08
                | WAVE_FORMAT_4S08
                | WAVE_FORMAT_4M16
                | WAVE_FORMAT_4S16
                | WAVE_FORMAT_48M16
                | WAVE_FORMAT_48S16,
            w_channels: 2,
            w_reserved1: 0,
            dw_support: WAVECAPS_VOLUME | WAVECAPS_LRVOLUME,
        };
        ptr::write_unaligned(pwoc.cast::<WaveOutCapsW>(), caps);
        MMSYSERR_NOERROR
    }

    /// Opens a `waveOut` device backed by `sink`.
    ///
    /// # Safety
    /// Non-null `phwo` and `pwfx` must point to valid memory; `dw_callback` must be valid
    /// if `CALLBACK_FUNCTION` is specified in `fdw_open`.
    pub unsafe fn wave_out_open_with_sink(
        phwo: *mut *mut c_void,
        device_id: u32,
        pwfx: *const c_void,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
        sink: Option<Box<dyn AudioSink>>,
    ) -> u32 {
        if device_id != 0 && device_id != WAVE_MAPPER {
            if valid_mut_ptr(phwo) {
                ptr::write_unaligned(phwo, ptr::null_mut());
            }
            return MMSYSERR_BADDEVICEID;
        }
        let fmt = match parse_wave_format_ex(pwfx) {
            Ok(f) => f,
            Err(_) => {
                if valid_mut_ptr(phwo) {
                    ptr::write_unaligned(phwo, ptr::null_mut());
                }
                return if valid_ptr(pwfx) {
                    WAVERR_BADFORMAT
                } else {
                    MMSYSERR_INVALPARAM
                };
            }
        };
        if (fdw_open & WAVE_FORMAT_QUERY) != 0 {
            return MMSYSERR_NOERROR;
        }
        if !valid_mut_ptr(phwo) {
            return MMSYSERR_INVALPARAM;
        }
        let callback_kind = fdw_open & CALLBACK_TYPEMASK;
        if !matches!(
            callback_kind,
            CALLBACK_NULL | CALLBACK_FUNCTION | CALLBACK_EVENT | CALLBACK_WINDOW | CALLBACK_THREAD
        ) {
            return MMSYSERR_INVALPARAM;
        }

        let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        let chosen_sink = sink.unwrap_or_else(open_default_audio_sink);
        let queue = Arc::new((
            Mutex::new(WaveOutQueue {
                stereo_48k: VecDeque::with_capacity(4800 * WASAPI_CHANNELS),
                stop: false,
                frames_written: 0,
            }),
            Condvar::new(),
        ));
        let queue_for_thread = Arc::clone(&queue);
        let pump_thread = std::thread::Builder::new()
            .name("al-waveout-pump".to_owned())
            .spawn(move || run_waveout_pump(queue_for_thread, chosen_sink))
            .ok();

        let dev = WaveOutDevice {
            handle,
            format: fmt,
            callback_kind,
            callback: dw_callback,
            instance: dw_instance,
            volume_left: 1.0,
            volume_right: 1.0,
            queue,
            pump_thread,
            frames_submitted: 0,
        };
        dev.invoke_callback(WOM_OPEN, 0, 0);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, dev);
        ptr::write_unaligned(phwo, handle as *mut c_void);
        MMSYSERR_NOERROR
    }

    /// Opens the default `waveOut` device (`open_default_audio_sink()`).
    ///
    /// # Safety
    /// Same safety requirements as [`wave_out_open_with_sink`].
    pub unsafe fn wave_out_open(
        phwo: *mut *mut c_void,
        device_id: u32,
        pwfx: *const c_void,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> u32 {
        wave_out_open_with_sink(
            phwo,
            device_id,
            pwfx,
            dw_callback,
            dw_instance,
            fdw_open,
            None,
        )
    }

    /// Marks a `WAVEHDR` prepared for playback.
    ///
    /// # Safety
    /// `pwh` must point to a writable `WAVEHDR` when non-null.
    pub unsafe fn wave_out_prepare_header(hwo: *mut c_void, pwh: *mut c_void, cbwh: u32) -> u32 {
        if (cbwh as usize) < std::mem::size_of::<WaveHdr>() || !valid_mut_ptr(pwh) {
            return MMSYSERR_INVALPARAM;
        }
        let exists = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(hwo as usize));
        if !exists {
            return MMSYSERR_INVALHANDLE;
        }
        let hdr_ptr = pwh.cast::<WaveHdr>();
        let mut hdr = ptr::read_unaligned(hdr_ptr);
        hdr.dw_flags = (hdr.dw_flags | WHDR_PREPARED) & !(WHDR_DONE | WHDR_INQUEUE);
        ptr::write_unaligned(hdr_ptr, hdr);
        MMSYSERR_NOERROR
    }

    /// Clears `WHDR_PREPARED` on a `WAVEHDR` that is not currently queued.
    ///
    /// # Safety
    /// `pwh` must point to a writable `WAVEHDR` when non-null.
    pub unsafe fn wave_out_unprepare_header(hwo: *mut c_void, pwh: *mut c_void, cbwh: u32) -> u32 {
        if (cbwh as usize) < std::mem::size_of::<WaveHdr>() || !valid_mut_ptr(pwh) {
            return MMSYSERR_INVALPARAM;
        }
        let exists = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(hwo as usize));
        if !exists {
            return MMSYSERR_INVALHANDLE;
        }
        let hdr_ptr = pwh.cast::<WaveHdr>();
        let mut hdr = ptr::read_unaligned(hdr_ptr);
        if (hdr.dw_flags & WHDR_INQUEUE) != 0 {
            return WAVERR_STILLPLAYING;
        }
        hdr.dw_flags &= !WHDR_PREPARED;
        ptr::write_unaligned(hdr_ptr, hdr);
        MMSYSERR_NOERROR
    }

    /// Submits a prepared `WAVEHDR` PCM/float buffer for resampling, mixing, and playback.
    ///
    /// # Safety
    /// `pwh` must point to a writable `WAVEHDR` whose `lp_data` is readable for `dw_buffer_length` bytes.
    pub unsafe fn wave_out_write(hwo: *mut c_void, pwh: *mut c_void, cbwh: u32) -> u32 {
        if (cbwh as usize) < std::mem::size_of::<WaveHdr>() || !valid_mut_ptr(pwh) {
            return MMSYSERR_INVALPARAM;
        }
        let hdr_ptr = pwh.cast::<WaveHdr>();
        let mut hdr = ptr::read_unaligned(hdr_ptr);
        if (hdr.dw_flags & WHDR_PREPARED) == 0 {
            return WAVERR_UNPREPARED;
        }
        let (fmt, vol_l, vol_r, queue, cb_kind, cb_fn, cb_inst, handle) = {
            let mut reg = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(dev) = reg.get_mut(&(hwo as usize)) else {
                return MMSYSERR_INVALHANDLE;
            };
            let frames = if fmt_block_align(dev.format) > 0 {
                u64::from(hdr.dw_buffer_length) / u64::from(fmt_block_align(dev.format))
            } else {
                0
            };
            dev.frames_submitted = dev.frames_submitted.saturating_add(frames);
            (
                dev.format,
                dev.volume_left,
                dev.volume_right,
                Arc::clone(&dev.queue),
                dev.callback_kind,
                dev.callback,
                dev.instance,
                dev.handle,
            )
        };

        let len = hdr.dw_buffer_length as usize;
        if len > MAX_WAVEOUT_BUFFER_BYTES {
            return MMSYSERR_INVALPARAM;
        }
        if len > 0 && valid_ptr(hdr.lp_data) {
            let aligned = len - (len % usize::from(fmt.block_align));
            if aligned > 0 {
                let raw = std::slice::from_raw_parts(hdr.lp_data, aligned);
                let mut decoded = Vec::new();
                if decode_pcm_to_f32(raw, fmt.format_tag, fmt.bits_per_sample, &mut decoded).is_ok()
                {
                    let mut stereo_48k = Vec::new();
                    mix_to_stereo_48k(
                        &decoded,
                        usize::from(fmt.channels),
                        fmt.sample_rate_hz,
                        &mut stereo_48k,
                    );
                    if (vol_l - 1.0).abs() > 1e-6 || (vol_r - 1.0).abs() > 1e-6 {
                        for frame in stereo_48k.chunks_exact_mut(WASAPI_CHANNELS) {
                            frame[0] = (frame[0] * vol_l).clamp(-1.0, 1.0);
                            frame[1] = (frame[1] * vol_r).clamp(-1.0, 1.0);
                        }
                    }
                    if !stereo_48k.is_empty() {
                        let (lock, cv) = &*queue;
                        let mut q = lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let free = MAX_WAVEOUT_QUEUE_SAMPLES.saturating_sub(q.stereo_48k.len());
                        let push_n = stereo_48k.len().min(free);
                        q.stereo_48k.extend(&stereo_48k[..push_n]);
                        drop(q);
                        cv.notify_one();
                    }
                }
            }
        }

        hdr.dw_flags = (hdr.dw_flags | WHDR_DONE) & !WHDR_INQUEUE;
        ptr::write_unaligned(hdr_ptr, hdr);
        if cb_kind == CALLBACK_FUNCTION && cb_fn >= 0x10000 {
            // SAFETY: caller supplied a valid Win64 `waveOutProc` callback pointer.
            let cb: WaveOutCallbackFn = std::mem::transmute(cb_fn);
            cb(handle as *mut c_void, WOM_DONE, cb_inst, pwh as usize, 0);
        } else if cb_kind == CALLBACK_EVENT && cb_fn != 0 {
            crate::win64_os_ext::default_os_ext().signal_guest_event(cb_fn as u64);
        }
        MMSYSERR_NOERROR
    }

    #[inline]
    fn fmt_block_align(fmt: ParsedWaveFormat) -> u16 {
        fmt.block_align
    }

    /// Stops playback and drops queued samples for `hwo`.
    pub fn wave_out_reset(hwo: *mut c_void) -> u32 {
        let queue = {
            let reg = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(dev) = reg.get(&(hwo as usize)) else {
                return MMSYSERR_INVALHANDLE;
            };
            Arc::clone(&dev.queue)
        };
        let mut q = queue
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.stereo_48k.clear();
        MMSYSERR_NOERROR
    }

    /// Closes an open `waveOut` handle, joining its background pump thread cleanly.
    pub fn wave_out_close(hwo: *mut c_void) -> u32 {
        let dev = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(hwo as usize));
        let Some(mut dev) = dev else {
            return MMSYSERR_INVALHANDLE;
        };
        dev.shutdown();
        dev.invoke_callback(WOM_CLOSE, 0, 0);
        MMSYSERR_NOERROR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sink_accepts_silence_with_or_without_a_device() {
        let mut sink = open_default_audio_sink();
        assert_eq!((sink.sample_rate_hz(), sink.channels()), (48_000, 2));
        assert!(sink.write_stereo_f32(&[0.0; 960]).is_ok());
    }

    #[test]
    fn capture_audio_sink_tracks_frames_rms_overruns_and_underruns() {
        let mut sink = CaptureAudioSink::new(8);
        assert_eq!(sink.sample_rate_hz(), 48_000);
        assert_eq!(sink.channels(), 2);

        let samples = vec![0.5f32, -0.5, f32::NAN, 2.5, 0.25, -0.25, -0.25, 0.25];
        let written = sink.write_stereo_f32(&samples).expect("write 4 frames");
        assert_eq!(written, 4);
        assert_eq!(sink.frames_written(), 4);
        assert_eq!(sink.available_frames(), 4);
        assert!((sink.peak_abs() - 1.0).abs() < 1e-6);

        let (rms_l, rms_r) = sink.buffered_rms();
        assert!(rms_l > 0.2 && rms_r > 0.5);

        let drained = sink.drain_frames(4);
        assert_eq!(drained.len(), 8);
        assert_eq!(drained[2], 0.0); // NaN sanitized
        assert_eq!(drained[3], 1.0); // >1.0 clamped
        assert_eq!(sink.underrun_count(), 0);

        // Draining empty sink increments underrun_count cleanly.
        let empty = sink.drain_frames(2);
        assert!(empty.is_empty());
        assert_eq!(sink.underrun_count(), 1);
    }

    #[test]
    fn open_default_audio_sink_is_safe_with_or_without_audio_endpoint() {
        let mut sink = open_default_audio_sink();
        assert_eq!(sink.sample_rate_hz(), 48_000);
        assert_eq!(sink.channels(), 2);

        // Write 480 frames (10 ms) of quiet 48 kHz stereo sine (0.01 amplitude) cleanly.
        let frames = 480usize;
        let mut pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = 0.01 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin();
            pcm.push(s);
            pcm.push(s);
        }
        let written = sink.write_stereo_f32(&pcm).expect("write 10ms stereo");
        assert!(written > 0);
        assert_eq!(sink.frames_written(), written as u64);
    }

    #[test]
    fn audio_sink_mode_null_and_unknown_stay_headless() {
        for mode in [
            "null",
            "NULL",
            "none",
            "capture",
            "capture_ring",
            "bogus_backend",
        ] {
            let sink = open_audio_sink_for_mode(Some(mode));
            assert_eq!(sink.backend_name(), "capture_ring");
            assert!(is_headless_audio_sink(sink.as_ref()));
            assert!(!is_realtime_audio_sink(sink.as_ref()));
        }
    }

    #[test]
    fn decode_and_mix_to_stereo_48k_cover_pcm_float_and_surround() {
        let mut f32_out = Vec::new();
        // 8-bit unsigned PCM: 0 -> -1.0, 128 -> 0.0, 255 -> ~0.992
        decode_pcm_to_f32(&[0, 128, 255], WAVE_FORMAT_PCM_TAG, 8, &mut f32_out).unwrap();
        assert!((f32_out[0] + 1.0).abs() < 1e-4);
        assert!(f32_out[1].abs() < 1e-4);
        assert!(f32_out[2] > 0.99);

        // 16-bit LE PCM
        let pcm16: Vec<u8> = [0i16, 16_384, -16_384]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        decode_pcm_to_f32(&pcm16, WAVE_FORMAT_PCM_TAG, 16, &mut f32_out).unwrap();
        assert!((f32_out[1] - 0.5).abs() < 1e-4);
        assert!((f32_out[2] + 0.5).abs() < 1e-4);

        // 24-bit LE PCM
        let pcm24 = [0x00u8, 0x00, 0x40, 0x00, 0x00, 0xC0]; // +0.5, -0.5
        decode_pcm_to_f32(&pcm24, WAVE_FORMAT_PCM_TAG, 24, &mut f32_out).unwrap();
        assert!((f32_out[0] - 0.5).abs() < 1e-4);
        assert!((f32_out[1] + 0.5).abs() < 1e-4);

        // 32-bit float with NaN sanitization
        let mut flt32 = Vec::new();
        flt32.extend_from_slice(&0.25f32.to_le_bytes());
        flt32.extend_from_slice(&f32::NAN.to_le_bytes());
        flt32.extend_from_slice(&3.0f32.to_le_bytes());
        decode_pcm_to_f32(&flt32, WAVE_FORMAT_IEEE_FLOAT_TAG, 32, &mut f32_out).unwrap();
        assert_eq!(f32_out, vec![0.25, 0.0, 1.0]);

        // 44.1 kHz mono -> 48 kHz stereo resampling
        let mut stereo = Vec::new();
        mix_to_stereo_48k(&[0.5; 441], 1, 44_100, &mut stereo);
        assert_eq!(stereo.len(), 960);
        assert!(stereo.iter().all(|&s| (s - 0.5).abs() < 1e-6));

        // 96 kHz stereo -> 48 kHz stereo decimation
        let in_96k: Vec<f32> = (0..960).flat_map(|_| [0.25f32, -0.25f32]).collect();
        mix_to_stereo_48k(&in_96k, 2, 96_000, &mut stereo);
        assert_eq!(stereo.len(), 960);
        assert!((stereo[0] - 0.25).abs() < 1e-6 && (stereo[1] + 0.25).abs() < 1e-6);

        // Quad 4ch back-left/back-right fold in at -3 dB
        mix_to_stereo_48k(&[0.0, 0.0, 1.0, 0.5], 4, 48_000, &mut stereo);
        assert!((stereo[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((stereo[1] - 0.5 * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);

        // 7.1 side-left/side-right fold in at -3 dB
        mix_to_stereo_48k(
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            8,
            48_000,
            &mut stereo,
        );
        assert!((stereo[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!(stereo[1].abs() < 1e-6);
    }

    unsafe fn vtbl_entry<T: Copy>(obj: *mut c_void, slot: usize) -> T {
        let vtbl = *obj.cast::<*const *const c_void>();
        std::ptr::read(vtbl.add(slot).cast::<T>())
    }

    #[test]
    fn guest_wasapi_render_client_pump_resamples_into_capture_sink() {
        use crate::d3d12_com::{Guid, S_OK};
        let capture = SharedCaptureSink::new(4096);
        let client = create_audio_client_with_sink(Box::new(capture.clone()));

        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnGetBufSize = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnVoidHr = unsafe extern "win64" fn(*mut c_void) -> i32;
        type FnGetBuffer = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32;
        type FnReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;

        // 44.1 kHz mono 16-bit PCM WAVEFORMATEX (18 bytes)
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
        wfex[2..4].copy_from_slice(&1u16.to_le_bytes()); // mono
        wfex[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(44_100u32 * 2).to_le_bytes());
        wfex[12..14].copy_from_slice(&2u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let get_buf_size: FnGetBufSize = vtbl_entry(client, 4);
            let mut buf_frames = 0u32;
            assert_eq!(get_buf_size(client, &mut buf_frames), S_OK);
            assert!(buf_frames >= 4000);

            let get_service: FnGetService = vtbl_entry(client, 14);
            let mut render_client: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut render_client),
                S_OK
            );
            assert!(!render_client.is_null());

            let start: FnVoidHr = vtbl_entry(client, 10);
            assert_eq!(start(client), S_OK);

            // Submit 441 frames (10 ms @ 44.1 kHz) -> resampled to 480 stereo frames @ 48 kHz.
            let get_buffer: FnGetBuffer = vtbl_entry(render_client, 3);
            let release_buffer: FnReleaseBuffer = vtbl_entry(render_client, 4);
            let mut data_ptr: *mut u8 = std::ptr::null_mut();
            assert_eq!(get_buffer(render_client, 441, &mut data_ptr), S_OK);
            let dst = std::slice::from_raw_parts_mut(data_ptr.cast::<i16>(), 441);
            for (i, sample) in dst.iter_mut().enumerate() {
                let s = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 44_100.0).sin();
                *sample = (s * 16_000.0) as i16;
            }
            assert_eq!(release_buffer(render_client, 441, 0), S_OK);

            // Submit a second silent buffer via AUDCLNT_BUFFERFLAGS_SILENT.
            assert_eq!(get_buffer(render_client, 441, &mut data_ptr), S_OK);
            assert_eq!(release_buffer(render_client, 441, 0x2), S_OK);

            let stop: FnVoidHr = vtbl_entry(client, 11);
            assert_eq!(stop(client), S_OK);
            let reset: FnVoidHr = vtbl_entry(client, 12);
            assert_eq!(reset(client), S_OK);

            let release_rc: FnRelease = vtbl_entry(render_client, 2);
            let release_ac: FnRelease = vtbl_entry(client, 2);
            assert_eq!(release_rc(render_client), 0);
            assert_eq!(release_ac(client), 0);
        }

        assert_eq!(capture.frames_written(), 960);
        let (rms_l, rms_r) = capture.buffered_rms();
        assert!(rms_l > 0.1 && rms_r > 0.1);
        assert!((rms_l - rms_r).abs() < 1e-4);
    }

    #[test]
    fn guest_wasapi_signals_event_handle_on_start_period_and_stop() {
        use crate::d3d12_com::{Guid, S_OK};
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();

        static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
        static LAST_HANDLE: AtomicU64 = AtomicU64::new(0);
        fn record_signal(h: u64) -> bool {
            LAST_HANDLE.store(h, Ordering::Release);
            SIGNAL_COUNT.fetch_add(1, Ordering::AcqRel);
            true
        }

        SIGNAL_COUNT.store(0, Ordering::Release);
        LAST_HANDLE.store(0, Ordering::Release);
        set_event_signal_hook(Some(record_signal));

        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnSetEvent = unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32;
        type FnVoidHr = unsafe extern "win64" fn(*mut c_void) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;

        let capture = SharedCaptureSink::new(4096);
        let client = create_audio_client_with_sink(Box::new(capture));
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
        wfex[2..4].copy_from_slice(&1u16.to_le_bytes()); // mono
        wfex[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(44_100u32 * 2).to_le_bytes());
        wfex[12..14].copy_from_slice(&2u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());
        let fake_event = 0x1234_5678usize as *mut c_void;

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            assert_eq!(
                init(
                    client,
                    0,
                    0x0004_0000,
                    1_000_000,
                    100_000,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let set_event: FnSetEvent = vtbl_entry(client, 13);
            assert_eq!(set_event(client, fake_event), S_OK);
            let start: FnVoidHr = vtbl_entry(client, 10);
            assert_eq!(start(client), S_OK);
            std::thread::sleep(std::time::Duration::from_millis(35));
            let stop: FnVoidHr = vtbl_entry(client, 11);
            assert_eq!(stop(client), S_OK);
            let release: FnRelease = vtbl_entry(client, 2);
            assert_eq!(release(client), 0);
        }

        set_event_signal_hook(None);
        assert_eq!(LAST_HANDLE.load(Ordering::Acquire), 0x1234_5678);
        assert!(
            SIGNAL_COUNT.load(Ordering::Acquire) >= 2,
            "expected event signals on Start/period/Stop, got {}",
            SIGNAL_COUNT.load(Ordering::Acquire)
        );
    }

    #[test]
    fn guest_wasapi_mmdevice_enumerator_via_co_create_instance() {
        use crate::d3d12_com::{Guid, S_OK};
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();

        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnEnumEndpoints =
            unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
        type FnGetDefault =
            unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
        type FnColCount = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnDevActivate = unsafe extern "win64" fn(
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32;
        type FnGetMixFormat = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
        type FnDevState = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;

        let mut enumerator: *mut c_void = std::ptr::null_mut();
        unsafe {
            let hr = try_co_create_mmdevice_enumerator(
                &CLSID_MMDEVICE_ENUMERATOR,
                std::ptr::null_mut(),
                &IID_IMMDEVICE_ENUMERATOR,
                &mut enumerator,
            );
            assert_eq!(hr, Some(S_OK));
            assert!(!enumerator.is_null());

            let enum_ep: FnEnumEndpoints = vtbl_entry(enumerator, 3);
            let mut col: *mut c_void = std::ptr::null_mut();
            assert_eq!(enum_ep(enumerator, 0, 1, &mut col), S_OK);
            let get_count: FnColCount = vtbl_entry(col, 3);
            let mut count = 0u32;
            assert_eq!(get_count(col, &mut count), S_OK);
            assert_eq!(count, 1);

            let get_default: FnGetDefault = vtbl_entry(enumerator, 4);
            let mut dev: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_default(enumerator, 0, 0, &mut dev), S_OK);
            let mut cap_dev: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_default(enumerator, 1, 0, &mut cap_dev), S_OK);
            assert!(!cap_dev.is_null());

            let get_state: FnDevState = vtbl_entry(dev, 6);
            let mut state = 0u32;
            assert_eq!(get_state(dev, &mut state), S_OK);
            assert_eq!(state, 1);

            let activate: FnDevActivate = vtbl_entry(dev, 3);
            let mut client: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                activate(
                    dev,
                    &IID_IAUDIO_CLIENT,
                    23,
                    std::ptr::null_mut(),
                    &mut client
                ),
                S_OK
            );
            let get_mix_fmt: FnGetMixFormat = vtbl_entry(client, 8);
            let mut mix_fmt_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_mix_fmt(client, &mut mix_fmt_ptr), S_OK);
            let parsed = parse_wave_format_ex(mix_fmt_ptr).expect("valid mix format");
            assert_eq!(
                (
                    parsed.channels,
                    parsed.sample_rate_hz,
                    parsed.bits_per_sample
                ),
                (2, 48_000, 32)
            );
            crate::win64_os_ext::default_os_ext()
                .com
                .task_mem_free(mix_fmt_ptr, None);

            let rel_ac: FnRelease = vtbl_entry(client, 2);
            let rel_dev: FnRelease = vtbl_entry(dev, 2);
            let rel_col: FnRelease = vtbl_entry(col, 2);
            let rel_en: FnRelease = vtbl_entry(enumerator, 2);
            assert_eq!(rel_ac(client), 0);
            assert_eq!(rel_dev(dev), 0);
            assert_eq!(
                (vtbl_entry::<unsafe extern "win64" fn(*mut c_void) -> u32>(cap_dev, 2))(cap_dev),
                0
            );
            assert_eq!(rel_col(col), 0);
            assert_eq!(rel_en(enumerator), 0);
        }
    }

    #[test]
    fn winmm_waveout_mixes_pcm_resamples_and_delivers_callbacks() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use winmm_waveout::*;

        static CALLBACK_MSGS: AtomicU32 = AtomicU32::new(0);
        static OPEN_COUNT: AtomicU32 = AtomicU32::new(0);
        static DONE_COUNT: AtomicU32 = AtomicU32::new(0);
        static CLOSE_COUNT: AtomicU32 = AtomicU32::new(0);
        CALLBACK_MSGS.store(0, Ordering::SeqCst);
        OPEN_COUNT.store(0, Ordering::SeqCst);
        DONE_COUNT.store(0, Ordering::SeqCst);
        CLOSE_COUNT.store(0, Ordering::SeqCst);

        unsafe extern "win64" fn wave_cb(
            _hwo: *mut c_void,
            u_msg: u32,
            dw_instance: usize,
            _p1: usize,
            _p2: usize,
        ) {
            assert_eq!(dw_instance, 0xCAFE);
            CALLBACK_MSGS.fetch_add(1, Ordering::SeqCst);
            match u_msg {
                WOM_OPEN => {
                    OPEN_COUNT.fetch_add(1, Ordering::SeqCst);
                }
                WOM_DONE => {
                    DONE_COUNT.fetch_add(1, Ordering::SeqCst);
                }
                WOM_CLOSE => {
                    CLOSE_COUNT.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
        }

        assert_eq!(wave_out_get_num_devs(), 1);
        let mut caps = [0u8; std::mem::size_of::<WaveOutCapsW>()];
        assert_eq!(
            unsafe { wave_out_get_dev_caps_w(0, caps.as_mut_ptr().cast(), caps.len() as u32) },
            MMSYSERR_NOERROR
        );
        assert_eq!(
            unsafe { wave_out_get_dev_caps_w(7, caps.as_mut_ptr().cast(), caps.len() as u32) },
            MMSYSERR_BADDEVICEID
        );

        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
        wfex[2..4].copy_from_slice(&1u16.to_le_bytes()); // mono
        wfex[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(44_100u32 * 2).to_le_bytes());
        wfex[12..14].copy_from_slice(&2u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());

        // WAVE_FORMAT_QUERY validates format without opening a handle.
        assert_eq!(
            unsafe {
                wave_out_open(
                    std::ptr::null_mut(),
                    WAVE_MAPPER,
                    wfex.as_ptr().cast(),
                    0,
                    0,
                    WAVE_FORMAT_QUERY,
                )
            },
            MMSYSERR_NOERROR
        );

        let capture = SharedCaptureSink::new(4096);
        let mut hwo: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                wave_out_open_with_sink(
                    &mut hwo,
                    WAVE_MAPPER,
                    wfex.as_ptr().cast(),
                    wave_cb as *const () as usize,
                    0xCAFE,
                    CALLBACK_FUNCTION,
                    Some(Box::new(capture.clone())),
                ),
                MMSYSERR_NOERROR
            );
            assert!(!hwo.is_null());

            // 441 mono 16-bit PCM sine samples (10 ms @ 44.1 kHz).
            let mut pcm_bytes = Vec::with_capacity(441 * 2);
            for i in 0..441 {
                let s = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 44_100.0).sin();
                pcm_bytes.extend_from_slice(&((s * 16_000.0) as i16).to_le_bytes());
            }
            let mut hdr = WaveHdr {
                lp_data: pcm_bytes.as_mut_ptr(),
                dw_buffer_length: pcm_bytes.len() as u32,
                dw_bytes_recorded: 0,
                dw_user: 0,
                dw_flags: 0,
                dw_loops: 0,
                lp_next: std::ptr::null_mut(),
                reserved: 0,
            };
            let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;

            // Writing before PrepareHeader returns WAVERR_UNPREPARED.
            assert_eq!(
                wave_out_write(hwo, (&mut hdr as *mut WaveHdr).cast(), hdr_sz),
                WAVERR_UNPREPARED
            );
            assert_eq!(
                wave_out_prepare_header(hwo, (&mut hdr as *mut WaveHdr).cast(), hdr_sz),
                MMSYSERR_NOERROR
            );
            assert_ne!(hdr.dw_flags & WHDR_PREPARED, 0);

            assert_eq!(
                wave_out_write(hwo, (&mut hdr as *mut WaveHdr).cast(), hdr_sz),
                MMSYSERR_NOERROR
            );
            assert_ne!(hdr.dw_flags & WHDR_DONE, 0);

            assert_eq!(
                wave_out_unprepare_header(hwo, (&mut hdr as *mut WaveHdr).cast(), hdr_sz),
                MMSYSERR_NOERROR
            );
            assert_eq!(hdr.dw_flags & WHDR_PREPARED, 0);

            // Close drains queued frames into the capture sink and joins the pump thread.
            assert_eq!(wave_out_close(hwo), MMSYSERR_NOERROR);
            assert_eq!(wave_out_close(hwo), MMSYSERR_INVALHANDLE);

            // Reset clears any pending queued buffers cleanly on an open handle.
            let mut hwo2: *mut c_void = std::ptr::null_mut();
            let cap2 = SharedCaptureSink::new(4096);
            assert_eq!(
                wave_out_open_with_sink(
                    &mut hwo2,
                    WAVE_MAPPER,
                    wfex.as_ptr().cast(),
                    0,
                    0,
                    CALLBACK_NULL,
                    Some(Box::new(cap2)),
                ),
                MMSYSERR_NOERROR
            );
            assert_eq!(wave_out_reset(hwo2), MMSYSERR_NOERROR);
            assert_eq!(wave_out_close(hwo2), MMSYSERR_NOERROR);
        }

        assert_eq!(OPEN_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(DONE_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(CLOSE_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(CALLBACK_MSGS.load(Ordering::SeqCst), 3);
        assert_eq!(capture.frames_written(), 480);
        let (rms_l, rms_r) = capture.buffered_rms();
        assert!(rms_l > 0.1 && rms_r > 0.1);
        assert!((rms_l - rms_r).abs() < 1e-4);
    }

    #[test]
    fn entry295_imm_device_qi_imm_endpoint_returns_render() {
        let mut enum_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                try_co_create_mmdevice_enumerator(
                    &CLSID_MMDEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    &IID_IMMDEVICE_ENUMERATOR,
                    &mut enum_ptr,
                ),
                Some(0)
            );
            let e_vtbl = *enum_ptr.cast::<*const *const c_void>();
            let get_default: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute_copy(&*e_vtbl.add(4));
            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_default(enum_ptr, 0, 0, &mut dev_ptr), 0);
            let d_vtbl = *dev_ptr.cast::<*const *const c_void>();
            let d_qi: unsafe extern "win64" fn(
                *mut c_void,
                *const crate::Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute_copy(&*d_vtbl.add(0));
            let mut ep_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                d_qi(dev_ptr, &guest_wasapi::IID_IMMENDPOINT, &mut ep_ptr),
                0
            );
            assert!(!ep_ptr.is_null());
            let ep_vtbl = *ep_ptr.cast::<*const *const c_void>();
            let get_flow: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute_copy(&*ep_vtbl.add(3));
            let mut flow = 99u32;
            assert_eq!(get_flow(ep_ptr, &mut flow), 0);
            assert_eq!(flow, 0); // eRender
            let ep_rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute_copy(&*ep_vtbl.add(2));
            let d_rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute_copy(&*d_vtbl.add(2));
            let e_rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute_copy(&*e_vtbl.add(2));
            assert_eq!(ep_rel(ep_ptr), 0);
            assert_eq!(d_rel(dev_ptr), 0);
            assert_eq!(e_rel(enum_ptr), 0);
        }
    }

    #[test]
    fn waveout_caps_a_layout_and_query() {
        let mut caps = winmm_waveout::WaveOutCapsA {
            w_mid: 0,
            w_pid: 0,
            v_driver_version: 0,
            sz_pname: [0u8; 32],
            dw_formats: 0,
            w_channels: 0,
            w_reserved1: 0,
            dw_support: 0,
        };
        let rc = unsafe {
            winmm_waveout::wave_out_get_dev_caps_a(
                winmm_waveout::WAVE_MAPPER as usize,
                (&mut caps as *mut winmm_waveout::WaveOutCapsA).cast(),
                std::mem::size_of::<winmm_waveout::WaveOutCapsA>() as u32,
            )
        };
        assert_eq!(rc, winmm_waveout::MMSYSERR_NOERROR);
        assert_eq!(caps.w_channels, 2);
        assert!(caps.sz_pname.starts_with(b"AnotherLayer"));
        assert_eq!(
            unsafe {
                winmm_waveout::wave_out_get_dev_caps_a(
                    9,
                    (&mut caps as *mut winmm_waveout::WaveOutCapsA).cast(),
                    std::mem::size_of::<winmm_waveout::WaveOutCapsA>() as u32,
                )
            },
            winmm_waveout::MMSYSERR_BADDEVICEID
        );
    }

    #[test]
    fn wasapi_is_format_supported_shared_closest_match_and_extensible() {
        use crate::d3d12_com::{E_INVALIDARG, E_POINTER, S_OK};
        const S_FALSE: i32 = 1;
        const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008u32 as i32;

        type FnIsFormatSupported =
            unsafe extern "win64" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;

        let make_wfext = |channels: u16, sr: u32, bits: u16, valid_bits: u16, guid: [u8; 16]| {
            let mut b = [0u8; 40];
            let align = channels.saturating_mul(bits / 8);
            b[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
            b[2..4].copy_from_slice(&channels.to_le_bytes());
            b[4..8].copy_from_slice(&sr.to_le_bytes());
            b[8..12].copy_from_slice(&(sr.saturating_mul(u32::from(align))).to_le_bytes());
            b[12..14].copy_from_slice(&align.to_le_bytes());
            b[14..16].copy_from_slice(&bits.to_le_bytes());
            b[16..18].copy_from_slice(&22u16.to_le_bytes());
            b[18..20].copy_from_slice(&valid_bits.to_le_bytes());
            b[20..24].copy_from_slice(&3u32.to_le_bytes());
            b[24..40].copy_from_slice(&guid);
            b
        };

        let pcm_guid = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        let float_guid = [
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        let bogus_guid = [
            0x03, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];

        let client = create_audio_client_with_sink(Box::new(SharedCaptureSink::new(1024)));
        unsafe {
            let is_fmt: FnIsFormatSupported = vtbl_entry(client, 7);
            let mut closest: *mut c_void = std::ptr::null_mut();

            // Invalid share mode and null format pointer.
            let f32_48k = make_wfext(2, 48_000, 32, 32, float_guid);
            assert_eq!(
                is_fmt(client, 99, f32_48k.as_ptr().cast(), &mut closest),
                E_INVALIDARG
            );
            assert_eq!(is_fmt(client, 0, std::ptr::null(), &mut closest), E_POINTER);

            // Supported extensible float32, PCM16, PCM24.
            assert_eq!(
                is_fmt(client, 0, f32_48k.as_ptr().cast(), &mut closest),
                S_OK
            );
            assert!(closest.is_null());
            let pcm16_44k = make_wfext(2, 44_100, 16, 16, pcm_guid);
            assert_eq!(
                is_fmt(client, 0, pcm16_44k.as_ptr().cast(), &mut closest),
                S_OK
            );
            let pcm24_48k = make_wfext(2, 48_000, 24, 24, pcm_guid);
            assert_eq!(
                is_fmt(client, 0, pcm24_48k.as_ptr().cast(), &mut closest),
                S_OK
            );

            // Corrupt SubFormat GUID (Data1 matches float, Data2 differs) rejected.
            let bad_guid_fmt = make_wfext(2, 48_000, 32, 32, bogus_guid);
            assert_eq!(
                is_fmt(client, 1, bad_guid_fmt.as_ptr().cast(), &mut closest),
                AUDCLNT_E_UNSUPPORTED_FORMAT
            );
            assert!(closest.is_null());

            // In shared mode with non-null ppClosestMatch, unsupported channel/rate returns S_FALSE
            // and allocates a valid 48 kHz stereo float32 WAVEFORMATEXTENSIBLE closest match.
            let bad_ch_rate = make_wfext(99, 1_000_000, 32, 32, float_guid);
            assert_eq!(
                is_fmt(client, 0, bad_ch_rate.as_ptr().cast(), &mut closest),
                S_FALSE
            );
            assert!(!closest.is_null());
            let parsed = parse_wave_format_ex(closest).expect("closest match must parse");
            assert_eq!(parsed.channels, 2);
            assert_eq!(parsed.sample_rate_hz, 48_000);
            assert_eq!(parsed.bits_per_sample, 32);
            assert_eq!(parsed.format_tag, WAVE_FORMAT_IEEE_FLOAT_TAG);
            crate::win64_os_ext::default_os_ext()
                .com
                .task_mem_free(closest, None);

            // validBits > bitsPerSample rejected.
            let bad_valid = make_wfext(2, 48_000, 16, 24, pcm_guid);
            assert_eq!(
                is_fmt(client, 1, bad_valid.as_ptr().cast(), std::ptr::null_mut()),
                AUDCLNT_E_UNSUPPORTED_FORMAT
            );

            let release: FnRelease = vtbl_entry(client, 2);
            assert_eq!(release(client), 0);
        }
    }

    #[test]
    fn wasapi_audio_clock_and_volume_interfaces() {
        use crate::audio_wasapi::guest_wasapi::{
            IID_IAUDIO_CLOCK, IID_ICHANNEL_AUDIO_VOLUME, IID_ISIMPLE_AUDIO_VOLUME,
        };
        use crate::d3d12_com::{Guid, E_INVALIDARG, S_OK};
        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnVoidHr = unsafe extern "win64" fn(*mut c_void) -> i32;
        type FnGetBuffer = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32;
        type FnReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnGetFreq = unsafe extern "win64" fn(*mut c_void, *mut u64) -> i32;
        type FnGetPos = unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32;
        type FnGetChar = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnSetVol = unsafe extern "win64" fn(*mut c_void, f32, *const Guid) -> i32;
        type FnGetVol = unsafe extern "win64" fn(*mut c_void, *mut f32) -> i32;
        type FnSetMute = unsafe extern "win64" fn(*mut c_void, i32, *const Guid) -> i32;
        type FnGetMute = unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32;
        type FnGetChCount = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnSetChVol = unsafe extern "win64" fn(*mut c_void, u32, f32, *const Guid) -> i32;
        type FnGetChVol = unsafe extern "win64" fn(*mut c_void, u32, *mut f32) -> i32;
        type FnSetAllVols =
            unsafe extern "win64" fn(*mut c_void, u32, *const f32, *const Guid) -> i32;
        type FnGetAllVols = unsafe extern "win64" fn(*mut c_void, u32, *mut f32) -> i32;

        let capture = SharedCaptureSink::new(4096);
        let client = create_audio_client_with_sink(Box::new(capture.clone()));

        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
        wfex[2..4].copy_from_slice(&2u16.to_le_bytes()); // stereo
        wfex[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
        wfex[12..14].copy_from_slice(&4u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let get_service: FnGetService = vtbl_entry(client, 14);
            let mut rc: *mut c_void = std::ptr::null_mut();
            let mut clk: *mut c_void = std::ptr::null_mut();
            let mut sav: *mut c_void = std::ptr::null_mut();
            let mut cav: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc),
                S_OK
            );
            assert_eq!(get_service(client, &IID_IAUDIO_CLOCK, &mut clk), S_OK);
            assert_eq!(
                get_service(client, &IID_ISIMPLE_AUDIO_VOLUME, &mut sav),
                S_OK
            );
            assert_eq!(
                get_service(client, &IID_ICHANNEL_AUDIO_VOLUME, &mut cav),
                S_OK
            );

            // IAudioClock frequency & characteristics.
            let get_freq: FnGetFreq = vtbl_entry(clk, 3);
            let get_pos: FnGetPos = vtbl_entry(clk, 4);
            let get_char: FnGetChar = vtbl_entry(clk, 5);
            let mut freq = 0u64;
            let mut chars = 0u32;
            assert_eq!(get_freq(clk, &mut freq), S_OK);
            assert_eq!(freq, 48_000 * 4);
            assert_eq!(get_char(clk, &mut chars), S_OK);
            assert_eq!(chars, 1);

            // ISimpleAudioVolume validation & mute.
            let set_vol: FnSetVol = vtbl_entry(sav, 3);
            let get_vol: FnGetVol = vtbl_entry(sav, 4);
            let set_mute: FnSetMute = vtbl_entry(sav, 5);
            let get_mute: FnGetMute = vtbl_entry(sav, 6);
            assert_eq!(set_vol(sav, 1.5, std::ptr::null()), E_INVALIDARG);
            assert_eq!(set_vol(sav, -0.1, std::ptr::null()), E_INVALIDARG);
            assert_eq!(set_vol(sav, f32::NAN, std::ptr::null()), E_INVALIDARG);
            assert_eq!(set_vol(sav, 0.5, std::ptr::null()), S_OK);
            let mut v = 0.0f32;
            assert_eq!(get_vol(sav, &mut v), S_OK);
            assert!((v - 0.5).abs() < 1e-6);
            assert_eq!(set_mute(sav, 1, std::ptr::null()), S_OK);
            let mut m = 0i32;
            assert_eq!(get_mute(sav, &mut m), S_OK);
            assert_eq!(m, 1);
            assert_eq!(set_mute(sav, 0, std::ptr::null()), S_OK);

            // IChannelAudioVolume validation & round-trip.
            let get_ch_count: FnGetChCount = vtbl_entry(cav, 3);
            let set_ch_vol: FnSetChVol = vtbl_entry(cav, 4);
            let get_ch_vol: FnGetChVol = vtbl_entry(cav, 5);
            let set_all_vols: FnSetAllVols = vtbl_entry(cav, 6);
            let get_all_vols: FnGetAllVols = vtbl_entry(cav, 7);
            let mut count = 0u32;
            assert_eq!(get_ch_count(cav, &mut count), S_OK);
            assert_eq!(count, 2);
            assert_eq!(set_ch_vol(cav, 2, 0.5, std::ptr::null()), E_INVALIDARG);
            assert_eq!(set_ch_vol(cav, 0, 2.0, std::ptr::null()), E_INVALIDARG);
            let desired = [1.0f32, 0.0f32];
            assert_eq!(
                set_all_vols(cav, 2, desired.as_ptr(), std::ptr::null()),
                S_OK
            );
            let mut got = [0.0f32; 2];
            assert_eq!(get_all_vols(cav, 2, got.as_mut_ptr()), S_OK);
            assert_eq!(got, desired);
            let mut ch1 = 1.0f32;
            assert_eq!(get_ch_vol(cav, 1, &mut ch1), S_OK);
            assert!((ch1 - 0.0).abs() < 1e-6);

            // Render stereo full-scale buffer: L should be ~0.5 (master 0.5 * ch0 1.0), R should be 0.0.
            let start: FnVoidHr = vtbl_entry(client, 10);
            let stop: FnVoidHr = vtbl_entry(client, 11);
            let get_buf: FnGetBuffer = vtbl_entry(rc, 3);
            let rel_buf: FnReleaseBuffer = vtbl_entry(rc, 4);
            assert_eq!(start(client), S_OK);

            let mut pos0 = 0u64;
            let mut qpc0 = 0u64;
            assert_eq!(get_pos(clk, &mut pos0, &mut qpc0), S_OK);

            let mut ptr: *mut u8 = std::ptr::null_mut();
            assert_eq!(get_buf(rc, 480, &mut ptr), S_OK);
            let samples = std::slice::from_raw_parts_mut(ptr.cast::<i16>(), 480 * 2);
            for s in samples.iter_mut() {
                *s = 16_384; // ~0.5
            }
            assert_eq!(rel_buf(rc, 480, 0), S_OK);
            assert_eq!(stop(client), S_OK);

            let mut pos1 = 0u64;
            let mut qpc1 = 0u64;
            assert_eq!(get_pos(clk, &mut pos1, &mut qpc1), S_OK);
            assert!(pos1 >= pos0, "clock position must be monotonic");
            assert_eq!(pos1, 480 * 4);
            assert!(qpc1 >= qpc0);

            let (rms_l, rms_r) = capture.buffered_rms();
            assert!(rms_l > 0.2 && rms_l < 0.3, "expected ~0.25 L, got {rms_l}");
            assert!(rms_r < 1e-4, "expected muted R, got {rms_r}");

            let release: FnRelease = vtbl_entry(client, 2);
            assert_eq!(release(cav), 0);
            assert_eq!(release(sav), 0);
            assert_eq!(release(clk), 0);
            assert_eq!(release(rc), 0);
            assert_eq!(release(client), 0);
        }
    }

    #[test]
    fn wasapi_state_machine_validation() {
        use crate::d3d12_com::{Guid, E_INVALIDARG, S_OK};
        const AUDCLNT_E_NOT_INITIALIZED: i32 = 0x8889_0001u32 as i32;
        const AUDCLNT_E_ALREADY_INITIALIZED: i32 = 0x8889_0002u32 as i32;
        const AUDCLNT_E_NOT_STOPPED: i32 = 0x8889_0005u32 as i32;
        const AUDCLNT_E_BUFFER_TOO_LARGE: i32 = 0x8889_0006u32 as i32;
        const AUDCLNT_E_OUT_OF_ORDER: i32 = 0x8889_0007u32 as i32;
        const AUDCLNT_E_BUFFER_OPERATION_PENDING: i32 = 0x8889_000Bu32 as i32;

        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnVoidHr = unsafe extern "win64" fn(*mut c_void) -> i32;
        type FnGetBuffer = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32;
        type FnReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;

        let client = create_audio_client_with_sink(Box::new(SharedCaptureSink::new(1024)));
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes());
        wfex[2..4].copy_from_slice(&2u16.to_le_bytes());
        wfex[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
        wfex[12..14].copy_from_slice(&4u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            let start: FnVoidHr = vtbl_entry(client, 10);
            let stop: FnVoidHr = vtbl_entry(client, 11);
            let reset: FnVoidHr = vtbl_entry(client, 12);
            let get_service: FnGetService = vtbl_entry(client, 14);

            // Calls before Initialize fail with AUDCLNT_E_NOT_INITIALIZED.
            assert_eq!(start(client), AUDCLNT_E_NOT_INITIALIZED);
            assert_eq!(stop(client), AUDCLNT_E_NOT_INITIALIZED);
            assert_eq!(reset(client), AUDCLNT_E_NOT_INITIALIZED);
            let mut rc: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc),
                AUDCLNT_E_NOT_INITIALIZED
            );

            // Initialize once succeeds; second Initialize fails.
            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                AUDCLNT_E_ALREADY_INITIALIZED
            );

            assert_eq!(
                get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc),
                S_OK
            );
            let get_buf: FnGetBuffer = vtbl_entry(rc, 3);
            let rel_buf: FnReleaseBuffer = vtbl_entry(rc, 4);

            // Too-large GetBuffer rejected.
            let mut ptr: *mut u8 = std::ptr::null_mut();
            assert_eq!(get_buf(rc, 999_999, &mut ptr), AUDCLNT_E_BUFFER_TOO_LARGE);

            // Double GetBuffer rejected; Reset while buffer pending rejected.
            assert_eq!(get_buf(rc, 128, &mut ptr), S_OK);
            assert_eq!(get_buf(rc, 64, &mut ptr), AUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(reset(client), AUDCLNT_E_BUFFER_OPERATION_PENDING);
            assert_eq!(rel_buf(rc, 200, 0), E_INVALIDARG);
            assert_eq!(rel_buf(rc, 128, 0), S_OK);

            // Reset while started rejected; Stop then Reset succeeds.
            assert_eq!(start(client), S_OK);
            assert_eq!(reset(client), AUDCLNT_E_NOT_STOPPED);
            assert_eq!(stop(client), S_OK);
            assert_eq!(reset(client), S_OK);

            let release: FnRelease = vtbl_entry(client, 2);
            assert_eq!(release(rc), 0);
            assert_eq!(release(client), 0);
        }
    }

    #[test]
    fn wasapi_fuzz_1000_ring_wraparound_silence_and_formats() {
        use crate::d3d12_com::{Guid, S_OK};
        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnIsFormatSupported =
            unsafe extern "win64" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32;
        type FnGetBufSize = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnGetPadding = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnGetBuffer = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32;
        type FnReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
        type FnVoidHr = unsafe extern "win64" fn(*mut c_void) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;

        let mut seed = 0x6780_FA5A_1122_3344u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let capture = SharedCaptureSink::new(512);
        let client = create_audio_client_with_sink(Box::new(capture));
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes());
        wfex[2..4].copy_from_slice(&2u16.to_le_bytes());
        wfex[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
        wfex[12..14].copy_from_slice(&4u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            let get_buf_size: FnGetBufSize = vtbl_entry(client, 4);
            let get_padding: FnGetPadding = vtbl_entry(client, 6);
            let is_fmt: FnIsFormatSupported = vtbl_entry(client, 7);
            let start: FnVoidHr = vtbl_entry(client, 10);
            let stop: FnVoidHr = vtbl_entry(client, 11);
            let reset: FnVoidHr = vtbl_entry(client, 12);
            let get_service: FnGetService = vtbl_entry(client, 14);

            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    200_000, // 20 ms -> 960 frames @ 48 kHz
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let mut max_frames = 0u32;
            assert_eq!(get_buf_size(client, &mut max_frames), S_OK);
            let mut rc: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc),
                S_OK
            );
            let get_buf: FnGetBuffer = vtbl_entry(rc, 3);
            let rel_buf: FnReleaseBuffer = vtbl_entry(rc, 4);
            assert_eq!(start(client), S_OK);

            for i in 0..1000usize {
                let r = next_u64();

                // Fuzz IsFormatSupported with arbitrary WAVEFORMATEX / WAVEFORMATEXTENSIBLE bytes.
                let mut raw_fmt = [0u8; 40];
                for chunk in raw_fmt.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&next_u64().to_le_bytes());
                }
                let mut closest: *mut c_void = std::ptr::null_mut();
                let share = (r & 1) as u32;
                let hr = is_fmt(client, share, raw_fmt.as_ptr().cast(), &mut closest);
                if hr == 1 && !closest.is_null() {
                    crate::win64_os_ext::default_os_ext()
                        .com
                        .task_mem_free(closest, None);
                }

                // Drive ring buffer with alternating silent/non-silent packets.
                let mut padding = 0u32;
                assert_eq!(get_padding(client, &mut padding), S_OK);
                assert!(padding <= max_frames);
                let avail = max_frames.saturating_sub(padding);
                if avail > 0 {
                    let req = ((r >> 16) as u32 % avail.min(256)) + 1;
                    let mut ptr: *mut u8 = std::ptr::null_mut();
                    if get_buf(rc, req, &mut ptr) == S_OK {
                        let silent = (r & 2) != 0;
                        if !silent {
                            let s = std::slice::from_raw_parts_mut(
                                ptr.cast::<i16>(),
                                (req as usize) * 2,
                            );
                            for (j, sample) in s.iter_mut().enumerate() {
                                *sample = (((i + j) % 256) as i16 - 128) * 64;
                            }
                        }
                        assert_eq!(rel_buf(rc, req, if silent { 0x2 } else { 0 }), S_OK);
                    }
                }
            }

            assert_eq!(stop(client), S_OK);
            assert_eq!(reset(client), S_OK);
            let release: FnRelease = vtbl_entry(client, 2);
            assert_eq!(release(rc), 0);
            assert_eq!(release(client), 0);
        }
    }

    #[test]
    fn guest_wasapi_capture_client_ring_packets_silence_flags_and_ordering() {
        use super::guest_wasapi::{
            push_capture_stereo_48k, IID_IAUDIO_CAPTURE_CLIENT, IID_IAUDIO_RENDER_CLIENT,
        };
        use crate::d3d12_com::{Guid, E_NOINTERFACE, S_OK};

        const AUDCLNT_S_BUFFER_EMPTY: i32 = 0x0889_0001;
        const AUDCLNT_E_INVALID_SIZE: i32 = 0x8889_0004u32 as i32;
        const AUDCLNT_E_OUT_OF_ORDER: i32 = 0x8889_0007u32 as i32;
        const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;
        const AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY: u32 = 0x1;

        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnQueryInterface =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnGetBuffer = unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> i32;
        type FnReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
        type FnGetNextPacketSize = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
        type FnReset = unsafe extern "win64" fn(*mut c_void) -> i32;

        let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(4096)));
        // 48 kHz stereo IEEE-float WAVEFORMATEX (18 bytes).
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&3u16.to_le_bytes());
        wfex[2..4].copy_from_slice(&2u16.to_le_bytes());
        wfex[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(48_000u32 * 8).to_le_bytes());
        wfex[12..14].copy_from_slice(&8u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&32u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let get_service: FnGetService = vtbl_entry(client, 14);
            let mut cap: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
                S_OK
            );
            assert!(!cap.is_null());

            let qi: FnQueryInterface = vtbl_entry(cap, 0);
            let mut cap2: *mut c_void = std::ptr::null_mut();
            assert_eq!(qi(cap, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap2), S_OK);
            assert_eq!(cap2, cap);
            // QueryInterface_AddRef leaves one extra reference to release.
            assert_eq!((vtbl_entry::<FnRelease>(cap2, 2))(cap2), 1);
            let mut rc2: *mut c_void = std::ptr::null_mut();
            assert_eq!(qi(cap, &IID_IAUDIO_RENDER_CLIENT, &mut rc2), E_NOINTERFACE);

            let get_next: FnGetNextPacketSize = vtbl_entry(cap, 5);
            let get_buf: FnGetBuffer = vtbl_entry(cap, 3);
            let rel_buf: FnReleaseBuffer = vtbl_entry(cap, 4);
            let mut next = 99u32;
            assert_eq!(get_next(cap, &mut next), S_OK);
            assert_eq!(next, 0);

            let mut data: *mut u8 = std::ptr::null_mut();
            let mut frames = 99u32;
            let mut flags = 99u32;
            let mut dev_pos = 99u64;
            let mut qpc_pos = 99u64;
            assert_eq!(
                get_buf(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                AUDCLNT_S_BUFFER_EMPTY
            );
            assert_eq!(frames, 0);
            assert_eq!(rel_buf(cap, 0), AUDCLNT_E_OUT_OF_ORDER);

            assert_eq!(
                push_capture_stereo_48k(client, &vec![0.5f32; 480 * 2], false),
                S_OK
            );
            assert_eq!(
                push_capture_stereo_48k(client, &vec![0.9f32; 480 * 2], true),
                S_OK
            );

            assert_eq!(get_next(cap, &mut next), S_OK);
            assert_eq!(next, 480);
            assert_eq!(
                get_buf(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                S_OK
            );
            assert_eq!((frames, flags, dev_pos, qpc_pos), (480, 0, 0, 0));
            let samples = std::slice::from_raw_parts(data.cast::<f32>(), frames as usize * 2);
            assert!((samples[0] - 0.5).abs() < 1e-6);
            assert!((samples[1] - 0.5).abs() < 1e-6);

            // Invalid release size preserves the acquired packet for a retry.
            assert_eq!(rel_buf(cap, 479), AUDCLNT_E_INVALID_SIZE);
            assert_eq!(
                get_buf(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                AUDCLNT_E_OUT_OF_ORDER
            );
            // Releasing 0 frames keeps the same packet available.
            assert_eq!(rel_buf(cap, 0), S_OK);
            assert_eq!(
                get_buf(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                S_OK
            );
            assert_eq!((frames, flags, dev_pos), (480, 0, 0));
            let samples = std::slice::from_raw_parts(data.cast::<f32>(), frames as usize * 2);
            assert!((samples[0] - 0.5).abs() < 1e-6);
            assert_eq!(rel_buf(cap, frames), S_OK);

            // Second packet carries the silent flag, zeroed samples, and a
            // monotonically advancing device position.
            assert_eq!(get_next(cap, &mut next), S_OK);
            assert_eq!(next, 480);
            assert_eq!(
                get_buf(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                S_OK
            );
            assert_eq!(frames, 480);
            assert_ne!(flags & AUDCLNT_BUFFERFLAGS_SILENT, 0);
            assert_eq!(flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, 0);
            assert_eq!(dev_pos, 480);
            let samples = std::slice::from_raw_parts(data.cast::<f32>(), frames as usize * 2);
            assert!(samples.iter().all(|&s| s == 0.0));
            assert_eq!(rel_buf(cap, frames), S_OK);
            assert_eq!(
                get_buf(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                AUDCLNT_S_BUFFER_EMPTY
            );

            assert_eq!(
                push_capture_stereo_48k(client, &vec![0.25f32; 96], false),
                S_OK
            );
            let reset: FnReset = vtbl_entry(client, 12);
            assert_eq!(reset(client), S_OK);
            assert_eq!(get_next(cap, &mut next), S_OK);
            assert_eq!(next, 0);

            assert_eq!((vtbl_entry::<FnRelease>(cap, 2))(cap), 0);
            assert_eq!((vtbl_entry::<FnRelease>(client, 2))(client), 0);
        }
    }

    #[test]
    fn guest_wasapi_loopback_capture_resamples_and_marks_silent_packets() {
        use super::guest_wasapi::{IID_IAUDIO_CAPTURE_CLIENT, IID_IAUDIO_RENDER_CLIENT};
        use crate::d3d12_com::{Guid, S_OK};

        const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
        const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;

        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnRenderGetBuffer = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32;
        type FnRenderReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
        type FnCaptureGetBuffer = unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> i32;
        type FnCaptureReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
        type FnGetNextPacketSize = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;

        let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(4096)));
        // 44.1 kHz mono 16-bit PCM WAVEFORMATEX (18 bytes).
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&1u16.to_le_bytes());
        wfex[2..4].copy_from_slice(&1u16.to_le_bytes());
        wfex[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(44_100u32 * 2).to_le_bytes());
        wfex[12..14].copy_from_slice(&2u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&16u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            assert_eq!(
                init(
                    client,
                    0,
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let get_service: FnGetService = vtbl_entry(client, 14);
            let mut rc: *mut c_void = std::ptr::null_mut();
            let mut cap: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc),
                S_OK
            );
            assert_eq!(
                get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
                S_OK
            );

            let rc_get_buffer: FnRenderGetBuffer = vtbl_entry(rc, 3);
            let rc_release_buffer: FnRenderReleaseBuffer = vtbl_entry(rc, 4);
            let cap_get_buffer: FnCaptureGetBuffer = vtbl_entry(cap, 3);
            let cap_release_buffer: FnCaptureReleaseBuffer = vtbl_entry(cap, 4);
            let cap_next: FnGetNextPacketSize = vtbl_entry(cap, 5);

            // 441 frames @ 44.1 kHz -> 480 frames @ 48 kHz -> 441 frames back @ 44.1 kHz.
            let mut render_ptr: *mut u8 = std::ptr::null_mut();
            assert_eq!(rc_get_buffer(rc, 441, &mut render_ptr), S_OK);
            let dst = std::slice::from_raw_parts_mut(render_ptr.cast::<i16>(), 441);
            dst.fill(8_000);
            assert_eq!(rc_release_buffer(rc, 441, 0), S_OK);

            let mut next = 0u32;
            assert_eq!(cap_next(cap, &mut next), S_OK);
            assert_eq!(next, 441);

            let mut data: *mut u8 = std::ptr::null_mut();
            let mut frames = 0u32;
            let mut flags = 0u32;
            let mut dev_pos = 0u64;
            let mut qpc_pos = 0u64;
            assert_eq!(
                cap_get_buffer(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                S_OK
            );
            assert_eq!((frames, flags, dev_pos), (441, 0, 0));
            let samples = std::slice::from_raw_parts(data.cast::<i16>(), frames as usize);
            assert!((f32::from(samples[0]) / 32_768.0 - 8_000.0 / 32_768.0).abs() < 1e-4);
            assert_eq!(cap_release_buffer(cap, frames), S_OK);

            // Render silence flag propagates to the loopback capture packet.
            assert_eq!(rc_get_buffer(rc, 441, &mut render_ptr), S_OK);
            assert_eq!(rc_release_buffer(rc, 441, AUDCLNT_BUFFERFLAGS_SILENT), S_OK);
            assert_eq!(
                cap_get_buffer(
                    cap,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos
                ),
                S_OK
            );
            assert_eq!(frames, 441);
            assert_ne!(flags & AUDCLNT_BUFFERFLAGS_SILENT, 0);
            assert_eq!(dev_pos, 441);
            let samples = std::slice::from_raw_parts(data.cast::<i16>(), frames as usize);
            assert!(samples.iter().all(|&s| s == 0));
            assert_eq!(cap_release_buffer(cap, frames), S_OK);

            assert_eq!((vtbl_entry::<FnRelease>(cap, 2))(cap), 0);
            assert_eq!((vtbl_entry::<FnRelease>(rc, 2))(rc), 0);
            assert_eq!((vtbl_entry::<FnRelease>(client, 2))(client), 0);
        }
    }

    #[test]
    fn guest_wasapi_capture_ring_overflow_sets_discontinuity_flag() {
        use super::guest_wasapi::{push_capture_stereo_48k, IID_IAUDIO_CAPTURE_CLIENT};
        use crate::d3d12_com::{Guid, S_OK};

        const AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY: u32 = 0x1;
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnInit = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const c_void,
            *const Guid,
        ) -> i32;
        type FnGetService =
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        type FnGetBuffer = unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> i32;
        type FnReleaseBuffer = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
        type FnGetNextPacketSize = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;

        let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(4096)));
        let mut wfex = [0u8; 18];
        wfex[0..2].copy_from_slice(&3u16.to_le_bytes());
        wfex[2..4].copy_from_slice(&2u16.to_le_bytes());
        wfex[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        wfex[8..12].copy_from_slice(&(48_000u32 * 8).to_le_bytes());
        wfex[12..14].copy_from_slice(&8u16.to_le_bytes());
        wfex[14..16].copy_from_slice(&32u16.to_le_bytes());

        unsafe {
            let init: FnInit = vtbl_entry(client, 3);
            assert_eq!(
                init(
                    client,
                    0,
                    0,
                    1_000_000,
                    0,
                    wfex.as_ptr().cast(),
                    std::ptr::null()
                ),
                S_OK
            );
            let get_service: FnGetService = vtbl_entry(client, 14);
            let mut cap: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
                S_OK
            );
            let get_buf: FnGetBuffer = vtbl_entry(cap, 3);
            let rel_buf: FnReleaseBuffer = vtbl_entry(cap, 4);
            let get_next: FnGetNextPacketSize = vtbl_entry(cap, 5);

            let packet = vec![0.25f32; 48 * 2];
            for _ in 0..40 {
                assert_eq!(push_capture_stereo_48k(client, &packet, false), S_OK);
            }

            let mut discontinuity_packets = 0usize;
            // 40 packets were pushed into a 32-packet ring, so the first 8 were dropped.
            // WASAPI reports the discontinuity on the first surviving packet after the gap.
            let mut expected_pos = 8 * 48u64;
            for i in 0..32 {
                let mut next = 0u32;
                assert_eq!(get_next(cap, &mut next), S_OK);
                assert_eq!(next, 48);
                let mut data: *mut u8 = std::ptr::null_mut();
                let mut frames = 0u32;
                let mut flags = 0u32;
                let mut dev_pos = 0u64;
                let mut qpc_pos = 0u64;
                assert_eq!(
                    get_buf(
                        cap,
                        &mut data,
                        &mut frames,
                        &mut flags,
                        &mut dev_pos,
                        &mut qpc_pos
                    ),
                    S_OK
                );
                assert_eq!(frames, next);
                assert_eq!(dev_pos, expected_pos);
                expected_pos += u64::from(frames);
                let is_discontinuity = (flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0;
                if i == 0 {
                    assert!(
                        is_discontinuity,
                        "first surviving packet should report the discontinuity"
                    );
                } else {
                    assert!(
                        !is_discontinuity,
                        "only the first surviving packet should report the discontinuity"
                    );
                }
                if is_discontinuity {
                    discontinuity_packets += 1;
                }
                assert_eq!(rel_buf(cap, frames), S_OK);
            }
            assert_eq!(expected_pos, 40 * 48);
            assert_eq!(discontinuity_packets, 1);

            assert_eq!((vtbl_entry::<FnRelease>(cap, 2))(cap), 0);
            assert_eq!((vtbl_entry::<FnRelease>(client, 2))(client), 0);
        }
    }
}
