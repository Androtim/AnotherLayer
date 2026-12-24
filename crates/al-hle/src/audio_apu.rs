//! Xbox Audio Coprocessor (APU / ACP HAL / DSP) shims (`AcpHal.dll`, `xapu.dll`, `chad.dll`).
//!
//! Models:
//! - `AcpHal.dll`: APU virtual heap (`ApuCreateHeap`, `ApuAlloc`, `ApuFree`,
//!   `ApuIsVirtualAddressValid`, `ApuMapVirtualAddress`, `ApuMapApuAddress`)
//!   and ACP shape-context pools (`AcpHalCreate`, `AcpHalAllocateShapeContexts`,
//!   `AcpHalReleaseShapeContexts`).
//! - `xapu.dll`: APU command/result queues (`XApuConnect`, `XApuEnqueueCommand`,
//!   `XApuGetResultCount`, `XApuDequeueResult`, `XApuDisconnect`).
//! - `chad.dll`: Hardware DSP stream sessions (`XDspConnectWithMaximumStreamLimit`,
//!   `XDspActivate`, `XDspSubmitCommand`, `XDspDeactivate`, `XDspDisconnect`).
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/audio/overviews/audio-hardware-acceleration

use crate::audio_wasapi::AudioSink;
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryMemoryClass,
    TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

const ACPHAL_DLL: &str = "AcpHal.dll";
const XAPU_DLL: &str = "xapu.dll";
const CHAD_DLL: &str = "chad.dll";
const XAUDIO2_DLL: &str = "xaudio2_9.dll";

/// Canonical host/console audio output sample rate (48 kHz).
pub const AUDIO_MIXER_SAMPLE_RATE_HZ: u32 = 48_000;
/// Stereo interleaved channel count (Left, Right).
pub const AUDIO_MIXER_CHANNELS: usize = 2;
/// Default stereo ring buffer capacity in frames (~85.3 ms at 48 kHz).
pub const DEFAULT_MIXER_RING_FRAMES: usize = 4096;
/// Maximum stereo ring buffer capacity in frames (~5.46 s at 48 kHz, ~2 MiB).
pub const MAX_MIXER_RING_FRAMES: usize = 262_144;
/// Maximum frames mixed in a single `AudioMixerEngine::mix_frames` quantum.
pub const MAX_MIX_QUANTUM_FRAMES: usize = 65_536;
/// Maximum simultaneous active voices registered in `AudioMixerEngine`.
pub const MAX_MIXER_VOICES: usize = 256;
/// Maximum PCM samples allowed per registered mixer voice (~60 s stereo at 48 kHz).
pub const MAX_MIXER_VOICE_SAMPLES: usize = 48_000 * 60 * 2;
/// Maximum pending samples buffered before flushing to an `AudioSink`.
const MAX_PENDING_SINK_SAMPLES: usize = MAX_MIXER_RING_FRAMES * AUDIO_MIXER_CHANNELS;
/// Maximum APU heap alignment supported by `ApuAlloc` (16 MiB).
pub const MAX_APU_ALIGNMENT: u32 = 16 * 1024 * 1024;
/// Maximum simultaneous live allocations tracked in the APU virtual heap.
pub const MAX_APU_ALLOCATIONS: usize = 16_384;
/// Maximum shape context pools per ACP HAL instance.
pub const MAX_ACP_SHAPE_POOLS: usize = 1_024;
/// Maximum queued completion results per XAPU connection.
pub const MAX_XAPU_PENDING_RESULTS: usize = 4_096;
/// Maximum concurrent CHAD DSP sessions.
pub const MAX_XDSP_SESSIONS: usize = 256;
/// Maximum streams permitted per CHAD DSP session.
pub const MAX_XDSP_STREAMS: u32 = 1_024;
/// Linear headroom threshold before the C1 smooth soft-clipping knee engages.
pub const SOFT_LIMITER_KNEE: f32 = 0.85;

/// Opaque handle to an ACP HAL instance (`AcpHalCreate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AcpHalHandle(pub u64);

/// Opaque handle to an XAPU command-queue connection (`XApuConnect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XApuConnectionHandle(pub u64);

/// Opaque handle to a CHAD DSP connection (`XDspConnectWithMaximumStreamLimit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XDspConnectionHandle(pub u64);

/// APU virtual heap allocation mapping guest VA <-> APU address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApuAllocation {
    pub virtual_addr: u64,
    pub apu_addr: u32,
    pub size_bytes: u32,
    pub alignment: u32,
    pub flags: u32,
}

/// Shape context pool allocation (`AcpHalAllocateShapeContexts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcpShapeContextPool {
    pub pool_id: u64,
    pub count: u32,
    pub base_apu_addr: u32,
}

/// Command submitted to `XApuEnqueueCommand`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XApuCommand {
    pub opcode: u32,
    pub command_id: u64,
    pub payload_bytes: u32,
}

/// Completion result dequeued via `XApuDequeueResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XApuResult {
    pub command_id: u64,
    pub opcode: u32,
    pub status_code: i32,
}

#[derive(Debug, Clone, Default)]
struct ApuHeapState {
    initial_size: u32,
    max_size: u32,
    used_bytes: u32,
    next_va: u64,
    next_apu: u32,
    allocations: BTreeMap<u64, ApuAllocation>,
    apu_to_va: BTreeMap<u32, u64>,
}

#[derive(Debug, Clone)]
struct AcpHalInstance {
    next_pool_id: u64,
    shape_pools: BTreeMap<u64, AcpShapeContextPool>,
}

#[derive(Debug, Clone, Default)]
struct XApuConnectionState {
    results: VecDeque<XApuResult>,
    enqueued_total: u64,
}

#[derive(Debug, Clone)]
struct XDspSessionState {
    max_streams: u32,
    active_streams: BTreeMap<u32, u64>,
    submitted_commands: u64,
}

/// Opaque handle to a registered voice inside [`AudioMixerEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MixerVoiceHandle(pub u64);

/// Input PCM waveform buffer for a single mixer voice.
#[derive(Debug, Clone, PartialEq)]
pub enum MixerVoicePcm {
    Mono(Vec<f32>),
    StereoInterleaved(Vec<f32>),
}

/// Configuration for registering a voice into [`AudioMixerEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct MixerVoiceDesc {
    pub pcm: MixerVoicePcm,
    pub gain: f32,
    /// Stereo balance in `[-1.0, 1.0]` (`-1.0` = hard left, `0.0` = center unity, `+1.0` = hard right).
    pub pan: f32,
    pub looping: bool,
}

#[derive(Debug, Clone)]
struct ActiveMixerVoice {
    pcm: MixerVoicePcm,
    cursor_frame: usize,
    gain: f32,
    pan: f32,
    looping: bool,
}

/// Summary metrics produced by a single [`AudioMixerEngine::mix_frames`] quantum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixerRenderStats {
    pub frames_requested: usize,
    pub frames_written: usize,
    pub active_voices: usize,
    pub clipped_samples: u64,
    pub overrun_events: u64,
    pub peak_abs: f32,
    pub rms_left: f32,
    pub rms_right: f32,
}

/// Point-in-time status snapshot of [`AudioMixerEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioMixerStats {
    pub sample_rate_hz: u32,
    pub capacity_frames: usize,
    pub available_frames: usize,
    pub underrun_count: u64,
    pub overrun_count: u64,
    pub total_frames_mixed: u64,
    pub total_frames_consumed: u64,
    pub clipped_samples: u64,
    pub active_voices: usize,
}

/// Lock-free bounded 48 kHz stereo `f32` PCM SPSC ring buffer backed by atomic 32-bit slots
/// (zero `unsafe` code, zero NaN/Inf propagation).
#[derive(Debug)]
pub struct StereoPcmRingBuffer {
    capacity_frames: usize,
    slots: Box<[AtomicU32]>,
    write_frame: AtomicUsize,
    read_frame: AtomicUsize,
    underrun_count: AtomicU64,
    overrun_count: AtomicU64,
}

impl StereoPcmRingBuffer {
    /// Creates a bounded stereo `f32` ring buffer holding `capacity_frames` stereo frames
    /// (clamped to `[1, MAX_MIXER_RING_FRAMES]`).
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        let cap = capacity_frames.clamp(1, MAX_MIXER_RING_FRAMES);
        let total_samples = cap.saturating_mul(AUDIO_MIXER_CHANNELS);
        let zero_bits = 0.0f32.to_bits();
        let slots: Vec<AtomicU32> = (0..total_samples)
            .map(|_| AtomicU32::new(zero_bits))
            .collect();
        Self {
            capacity_frames: cap,
            slots: slots.into_boxed_slice(),
            write_frame: AtomicUsize::new(0),
            read_frame: AtomicUsize::new(0),
            underrun_count: AtomicU64::new(0),
            overrun_count: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn capacity_frames(&self) -> usize {
        self.capacity_frames
    }

    #[must_use]
    pub fn available_frames(&self) -> usize {
        let w = self.write_frame.load(Ordering::Acquire);
        let r = self.read_frame.load(Ordering::Acquire);
        w.wrapping_sub(r).min(self.capacity_frames)
    }

    #[must_use]
    pub fn free_frames(&self) -> usize {
        self.capacity_frames.saturating_sub(self.available_frames())
    }

    #[must_use]
    pub fn underrun_count(&self) -> u64 {
        self.underrun_count.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn overrun_count(&self) -> u64 {
        self.overrun_count.load(Ordering::Relaxed)
    }

    /// Pushes up to `interleaved_lr.len() / 2` stereo frames into the ring buffer.
    /// Excess frames beyond free capacity are dropped and counted in `overrun_count`.
    pub fn push_stereo_frames(&self, interleaved_lr: &[f32]) -> usize {
        let requested = interleaved_lr.len() / AUDIO_MIXER_CHANNELS;
        if requested == 0 {
            return 0;
        }
        let r = self.read_frame.load(Ordering::Acquire);
        let w = self.write_frame.load(Ordering::Relaxed);
        let used = w.wrapping_sub(r);
        let free = self.capacity_frames.saturating_sub(used);
        let to_write = requested.min(free);
        if to_write < requested {
            self.overrun_count.fetch_add(1, Ordering::Relaxed);
        }
        for i in 0..to_write {
            let slot_idx = (w.wrapping_add(i) % self.capacity_frames) * AUDIO_MIXER_CHANNELS;
            let l = sanitize_pcm(interleaved_lr[i * 2]);
            let r_sample = sanitize_pcm(interleaved_lr[i * 2 + 1]);
            self.slots[slot_idx].store(l.to_bits(), Ordering::Relaxed);
            self.slots[slot_idx + 1].store(r_sample.to_bits(), Ordering::Relaxed);
        }
        self.write_frame
            .store(w.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Pops up to `out_interleaved_lr.len() / 2` stereo frames from the ring buffer.
    /// Any remaining trailing frames when the ring runs empty are zero-filled and counted
    /// in `underrun_count`. Returns the number of live mixed frames read.
    pub fn pop_stereo_frames(&self, out_interleaved_lr: &mut [f32]) -> usize {
        let requested = out_interleaved_lr.len() / AUDIO_MIXER_CHANNELS;
        if requested == 0 {
            return 0;
        }
        let w = self.write_frame.load(Ordering::Acquire);
        let r = self.read_frame.load(Ordering::Relaxed);
        let avail = w.wrapping_sub(r).min(self.capacity_frames);
        let to_read = requested.min(avail);
        for i in 0..to_read {
            let slot_idx = (r.wrapping_add(i) % self.capacity_frames) * AUDIO_MIXER_CHANNELS;
            let l = f32::from_bits(self.slots[slot_idx].load(Ordering::Relaxed));
            let r_sample = f32::from_bits(self.slots[slot_idx + 1].load(Ordering::Relaxed));
            out_interleaved_lr[i * 2] = sanitize_pcm(l);
            out_interleaved_lr[i * 2 + 1] = sanitize_pcm(r_sample);
        }
        if to_read < requested {
            self.underrun_count.fetch_add(1, Ordering::Relaxed);
            out_interleaved_lr[to_read * 2..requested * 2].fill(0.0);
        }
        self.read_frame
            .store(r.wrapping_add(to_read), Ordering::Release);
        to_read
    }
}

/// Real-time `48 kHz` stereo float32 PCM multi-voice additive mixer with per-voice gain/panning,
/// C1 soft-clipping limiter (`[-1.0, 1.0]`), bounded ring buffer, and underrun/overrun tracking.
#[derive(Debug)]
pub struct AudioMixerEngine {
    sample_rate_hz: u32,
    next_voice_id: u64,
    voices: BTreeMap<MixerVoiceHandle, ActiveMixerVoice>,
    ring: StereoPcmRingBuffer,
    pending_sink_samples: VecDeque<f32>,
    total_frames_mixed: u64,
    total_frames_consumed: AtomicU64,
    clipped_samples: u64,
}

impl Default for AudioMixerEngine {
    fn default() -> Self {
        Self::new(DEFAULT_MIXER_RING_FRAMES)
    }
}

impl AudioMixerEngine {
    /// Creates a new `48 kHz` stereo `AudioMixerEngine` with `ring_capacity_frames` capacity.
    #[must_use]
    pub fn new(ring_capacity_frames: usize) -> Self {
        Self {
            sample_rate_hz: AUDIO_MIXER_SAMPLE_RATE_HZ,
            next_voice_id: 1,
            voices: BTreeMap::new(),
            ring: StereoPcmRingBuffer::new(ring_capacity_frames),
            pending_sink_samples: VecDeque::new(),
            total_frames_mixed: 0,
            total_frames_consumed: AtomicU64::new(0),
            clipped_samples: 0,
        }
    }

    /// Registers an audio voice for additive stereo mixing.
    pub fn submit_voice(&mut self, desc: MixerVoiceDesc) -> Result<MixerVoiceHandle, AlError> {
        if self.voices.len() >= MAX_MIXER_VOICES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_mixer",
                "active mixer voice limit reached",
            ));
        }
        match &desc.pcm {
            MixerVoicePcm::Mono(samples) if samples.is_empty() => {
                return Err(AlError::invalid_input(
                    "hle::audio_mixer",
                    "mono voice PCM buffer must not be empty",
                ));
            }
            MixerVoicePcm::Mono(samples) if samples.len() > MAX_MIXER_VOICE_SAMPLES => {
                return Err(AlError::invalid_input(
                    "hle::audio_mixer",
                    "mono voice PCM buffer exceeds maximum allowed sample count",
                ));
            }
            MixerVoicePcm::StereoInterleaved(samples)
                if samples.len() < 2 || samples.len() % 2 != 0 =>
            {
                return Err(AlError::invalid_input(
                    "hle::audio_mixer",
                    "stereo voice PCM buffer must be non-empty and even-length",
                ));
            }
            MixerVoicePcm::StereoInterleaved(samples)
                if samples.len() > MAX_MIXER_VOICE_SAMPLES =>
            {
                return Err(AlError::invalid_input(
                    "hle::audio_mixer",
                    "stereo voice PCM buffer exceeds maximum allowed sample count",
                ));
            }
            _ => {}
        }
        let handle = MixerVoiceHandle(self.next_voice_id);
        self.next_voice_id = self.next_voice_id.wrapping_add(1).max(1);
        let gain = if desc.gain.is_finite() {
            desc.gain.max(0.0)
        } else {
            0.0
        };
        let pan = if desc.pan.is_finite() {
            desc.pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.voices.insert(
            handle,
            ActiveMixerVoice {
                pcm: desc.pcm,
                cursor_frame: 0,
                gain,
                pan,
                looping: desc.looping,
            },
        );
        Ok(handle)
    }

    /// Updates gain and stereo pan (`[-1.0, 1.0]`) for an active voice.
    pub fn set_voice_gain_pan(
        &mut self,
        handle: MixerVoiceHandle,
        gain: f32,
        pan: f32,
    ) -> Result<(), AlError> {
        let voice = self.voices.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_mixer",
                format!("unknown MixerVoiceHandle {}", handle.0),
            )
        })?;
        voice.gain = if gain.is_finite() { gain.max(0.0) } else { 0.0 };
        voice.pan = if pan.is_finite() {
            pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        Ok(())
    }

    /// Removes a voice early from the active mixer set.
    pub fn remove_voice(&mut self, handle: MixerVoiceHandle) -> bool {
        self.voices.remove(&handle).is_some()
    }

    /// Mixes `frame_count` stereo `f32` frames at 48 kHz across all active voices, applies
    /// the `[-1.0, 1.0]` soft-clipping limiter, writes the result into the bounded ring buffer,
    /// and optionally emits lossless `FlightRecorder` telemetry.
    pub fn mix_frames(
        &mut self,
        frame_count: usize,
        recorder: Option<&FlightRecorder>,
    ) -> MixerRenderStats {
        let frame_count = frame_count.min(MAX_MIX_QUANTUM_FRAMES);
        let mut mix_buf = vec![0.0f32; frame_count * AUDIO_MIXER_CHANNELS];
        let active_voices_before = self.voices.len();

        let mut finished_handles = Vec::new();
        for (&handle, voice) in &mut self.voices {
            let left_gain = voice.gain * (1.0 - voice.pan).clamp(0.0, 1.0);
            let right_gain = voice.gain * (1.0 + voice.pan).clamp(0.0, 1.0);
            let total_voice_frames = match &voice.pcm {
                MixerVoicePcm::Mono(buf) => buf.len(),
                MixerVoicePcm::StereoInterleaved(buf) => buf.len() / 2,
            };
            if total_voice_frames == 0 {
                finished_handles.push(handle);
                continue;
            }
            for frame_idx in 0..frame_count {
                if voice.cursor_frame >= total_voice_frames {
                    if voice.looping {
                        voice.cursor_frame = 0;
                    } else {
                        finished_handles.push(handle);
                        break;
                    }
                }
                let (in_l, in_r) = match &voice.pcm {
                    MixerVoicePcm::Mono(buf) => {
                        let s = sanitize_pcm(buf[voice.cursor_frame]);
                        (s, s)
                    }
                    MixerVoicePcm::StereoInterleaved(buf) => {
                        let idx = voice.cursor_frame * 2;
                        (sanitize_pcm(buf[idx]), sanitize_pcm(buf[idx + 1]))
                    }
                };
                let dst = frame_idx * 2;
                mix_buf[dst] += in_l * left_gain;
                mix_buf[dst + 1] += in_r * right_gain;
                voice.cursor_frame += 1;
            }
            if !voice.looping && voice.cursor_frame >= total_voice_frames {
                finished_handles.push(handle);
            }
        }
        for handle in finished_handles {
            self.voices.remove(&handle);
        }

        let mut clipped_in_quantum = 0u64;
        let mut peak_abs = 0.0f32;
        let mut sum_sq_l = 0.0f64;
        let mut sum_sq_r = 0.0f64;

        for frame_idx in 0..frame_count {
            let idx = frame_idx * 2;
            let (lim_l, clip_l) = soft_limit_sample(mix_buf[idx]);
            let (lim_r, clip_r) = soft_limit_sample(mix_buf[idx + 1]);
            if clip_l {
                clipped_in_quantum += 1;
            }
            if clip_r {
                clipped_in_quantum += 1;
            }
            mix_buf[idx] = lim_l;
            mix_buf[idx + 1] = lim_r;
            peak_abs = peak_abs.max(lim_l.abs()).max(lim_r.abs());
            sum_sq_l += f64::from(lim_l) * f64::from(lim_l);
            sum_sq_r += f64::from(lim_r) * f64::from(lim_r);
        }

        let overrun_before = self.ring.overrun_count();
        let frames_written = self.ring.push_stereo_frames(&mix_buf);
        let overrun_after = self.ring.overrun_count();
        let overrun_events = overrun_after.saturating_sub(overrun_before);

        self.total_frames_mixed = self
            .total_frames_mixed
            .saturating_add(frames_written as u64);
        self.clipped_samples = self.clipped_samples.saturating_add(clipped_in_quantum);

        let denom = (frame_count.max(1)) as f64;
        let rms_left = (sum_sq_l / denom).sqrt() as f32;
        let rms_right = (sum_sq_r / denom).sqrt() as f32;

        if let Some(rec) = recorder {
            rec.record_hle_call(
                XAUDIO2_DLL,
                "XAudio2MixQuantum",
                HleCallDisposition::Handled,
            );
            let mut fields = BTreeMap::new();
            fields.insert(
                "sample_rate_hz".to_owned(),
                TelemetryValue::U64(u64::from(self.sample_rate_hz)),
            );
            fields.insert(
                "frames_requested".to_owned(),
                TelemetryValue::U64(frame_count as u64),
            );
            fields.insert(
                "frames_written".to_owned(),
                TelemetryValue::U64(frames_written as u64),
            );
            fields.insert(
                "active_voices".to_owned(),
                TelemetryValue::U64(active_voices_before as u64),
            );
            fields.insert(
                "clipped_samples".to_owned(),
                TelemetryValue::U64(clipped_in_quantum),
            );
            fields.insert(
                "overrun_events".to_owned(),
                TelemetryValue::U64(overrun_events),
            );
            fields.insert(
                "peak_abs".to_owned(),
                TelemetryValue::F64(f64::from(peak_abs)),
            );
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.audio_mix_quantum",
                None,
                format!(
                    "AudioMixerEngine 48kHz mixed {frames_written}/{frame_count} frames ({active_voices_before} voices, clipped={clipped_in_quantum}, overruns={overrun_events})"
                ),
                fields,
            );
        }

        MixerRenderStats {
            frames_requested: frame_count,
            frames_written,
            active_voices: active_voices_before,
            clipped_samples: clipped_in_quantum,
            overrun_events,
            peak_abs,
            rms_left,
            rms_right,
        }
    }

    /// Consumes up to `out_interleaved_lr.len() / 2` stereo frames from the ring buffer,
    /// zero-padding and tracking underruns if insufficient frames are buffered.
    pub fn read_output_frames(&self, out_interleaved_lr: &mut [f32]) -> usize {
        let read = self.ring.pop_stereo_frames(out_interleaved_lr);
        self.total_frames_consumed
            .fetch_add(read as u64, Ordering::Relaxed);
        read
    }

    /// Mixes `frame_count` stereo 48 kHz frames and pumps all available buffered frames
    /// directly into `sink` without dropping samples or triggering ring underruns.
    pub fn pump_to_sink(
        &mut self,
        frame_count: usize,
        sink: &mut dyn AudioSink,
        recorder: Option<&FlightRecorder>,
    ) -> Result<MixerRenderStats, AlError> {
        if sink.sample_rate_hz() != self.sample_rate_hz || sink.channels() != AUDIO_MIXER_CHANNELS {
            return Err(AlError::invalid_input(
                "hle::audio_mixer",
                format!(
                    "AudioSink format mismatch: expected {} Hz / {} ch, got {} Hz / {} ch",
                    self.sample_rate_hz,
                    AUDIO_MIXER_CHANNELS,
                    sink.sample_rate_hz(),
                    sink.channels()
                ),
            ));
        }
        let stats = self.mix_frames(frame_count, recorder);
        let _ = self.flush_ring_to_sink(sink)?;
        Ok(stats)
    }

    /// Flushes any pending and ring-buffered stereo frames into `sink`.
    pub fn flush_ring_to_sink(&mut self, sink: &mut dyn AudioSink) -> Result<usize, AlError> {
        let avail = self.ring.available_frames();
        if avail > 0 {
            let mut scratch = vec![0.0f32; avail * AUDIO_MIXER_CHANNELS];
            let popped = self.read_output_frames(&mut scratch);
            let popped_samples = popped.saturating_mul(AUDIO_MIXER_CHANNELS);
            let total_after = self
                .pending_sink_samples
                .len()
                .saturating_add(popped_samples);
            if total_after > MAX_PENDING_SINK_SAMPLES {
                let drop_samples = (total_after - MAX_PENDING_SINK_SAMPLES)
                    .min(self.pending_sink_samples.len())
                    & !1usize;
                self.pending_sink_samples.drain(..drop_samples);
            }
            let room =
                MAX_PENDING_SINK_SAMPLES.saturating_sub(self.pending_sink_samples.len()) & !1usize;
            let to_copy = popped_samples.min(room);
            self.pending_sink_samples.extend(&scratch[..to_copy]);
        }
        if self.pending_sink_samples.is_empty() {
            return Ok(0);
        }
        let slice = self.pending_sink_samples.make_contiguous();
        let accepted_frames = sink.write_stereo_f32(slice).map_err(|err| {
            AlError::new(
                ErrorKind::BackendFailure,
                "hle::audio_mixer",
                format!("AudioSink write failed: {err}"),
            )
        })?;
        let max_frames = self.pending_sink_samples.len() / AUDIO_MIXER_CHANNELS;
        let clamped_frames = accepted_frames.min(max_frames);
        let accepted_samples = clamped_frames * AUDIO_MIXER_CHANNELS;
        self.pending_sink_samples.drain(..accepted_samples);
        Ok(clamped_frames)
    }

    /// Returns a reference to the underlying lock-free `StereoPcmRingBuffer`.
    #[must_use]
    pub fn ring_buffer(&self) -> &StereoPcmRingBuffer {
        &self.ring
    }

    /// Returns a point-in-time mixer statistics snapshot.
    #[must_use]
    pub fn stats(&self) -> AudioMixerStats {
        AudioMixerStats {
            sample_rate_hz: self.sample_rate_hz,
            capacity_frames: self.ring.capacity_frames(),
            available_frames: self.ring.available_frames(),
            underrun_count: self.ring.underrun_count(),
            overrun_count: self.ring.overrun_count(),
            total_frames_mixed: self.total_frames_mixed,
            total_frames_consumed: self.total_frames_consumed.load(Ordering::Relaxed),
            clipped_samples: self.clipped_samples,
            active_voices: self.voices.len(),
        }
    }
}

#[inline]
fn sanitize_pcm(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// C1-continuous soft-clipping limiter: bit-exact identity within `[-0.85, 0.85]`
/// and smooth `tanh` compression into `[-1.0, 1.0]` above the knee.
#[must_use]
pub fn soft_limit_sample(x: f32) -> (f32, bool) {
    if !x.is_finite() {
        return (0.0, true);
    }
    let ax = x.abs();
    if ax <= SOFT_LIMITER_KNEE {
        return (x, false);
    }
    let headroom = 1.0 - SOFT_LIMITER_KNEE;
    let excess = (ax - SOFT_LIMITER_KNEE) / headroom;
    let limited = (SOFT_LIMITER_KNEE + headroom * excess.tanh()).min(1.0);
    (x.signum() * limited, true)
}

/// Unified pure-Rust Xbox audio coprocessor, DSP & 48 kHz stereo PCM mixer state machine.
#[derive(Debug)]
pub struct AudioApuRuntime {
    next_id: u64,
    heap: Option<ApuHeapState>,
    acp_hal_instances: BTreeMap<AcpHalHandle, AcpHalInstance>,
    xapu_connections: BTreeMap<XApuConnectionHandle, XApuConnectionState>,
    xdsp_sessions: BTreeMap<XDspConnectionHandle, XDspSessionState>,
    pub mixer: AudioMixerEngine,
}

impl Default for AudioApuRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioApuRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            heap: None,
            acp_hal_instances: BTreeMap::new(),
            xapu_connections: BTreeMap::new(),
            xdsp_sessions: BTreeMap::new(),
            mixer: AudioMixerEngine::default(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    // ---- AcpHal.dll: APU Virtual Heap ----

    /// Initializes the global APU virtual audio heap (`ApuCreateHeap`).
    pub fn apu_create_heap(
        &mut self,
        initial_size: u32,
        maximum_size: u32,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if maximum_size == 0 || initial_size > maximum_size {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                "ApuCreateHeap requires 0 < maximum_size and initial_size <= maximum_size",
            ));
        }
        self.heap = Some(ApuHeapState {
            initial_size,
            max_size: maximum_size,
            used_bytes: 0,
            next_va: 0x0000_0200_0000_0000,
            next_apu: 0x1000_0000,
            allocations: BTreeMap::new(),
            apu_to_va: BTreeMap::new(),
        });
        recorder.record_hle_call(ACPHAL_DLL, "ApuCreateHeap", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert(
            "initial_size".to_owned(),
            TelemetryValue::U64(u64::from(initial_size)),
        );
        fields.insert(
            "maximum_size".to_owned(),
            TelemetryValue::U64(u64::from(maximum_size)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.apu_create_heap",
            None,
            format!("ApuCreateHeap(init={initial_size} B, max={maximum_size} B)"),
            fields,
        );
        Ok(())
    }

    /// Allocates aligned memory in the APU virtual heap (`ApuAlloc`).
    pub fn apu_alloc(
        &mut self,
        size: u32,
        alignment: u32,
        flags: u32,
        recorder: &FlightRecorder,
    ) -> Result<ApuAllocation, AlError> {
        let heap = self.heap.as_mut().ok_or_else(|| {
            AlError::new(
                ErrorKind::InvalidInput,
                "hle::audio_apu",
                "ApuAlloc called before ApuCreateHeap",
            )
        })?;
        if size == 0 {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                "ApuAlloc size must be > 0",
            ));
        }
        if alignment > MAX_APU_ALIGNMENT {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                format!("ApuAlloc alignment {alignment} exceeds maximum {MAX_APU_ALIGNMENT}"),
            ));
        }
        if heap.allocations.len() >= MAX_APU_ALLOCATIONS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc live allocation table limit reached",
            ));
        }
        let align = alignment
            .max(64)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                AlError::invalid_input("hle::audio_apu", "ApuAlloc alignment overflow")
            })?;
        let aligned_size = checked_align_up_u32(size, align).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc aligned size overflow",
            )
        })?;
        if heap
            .used_bytes
            .checked_add(aligned_size)
            .map_or(true, |u| u > heap.max_size)
        {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc exceeds APU heap maximum_size",
            ));
        }

        let va = checked_align_up_u64(heap.next_va, u64::from(align)).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc virtual address space exhausted",
            )
        })?;
        let apu = checked_align_up_u32(heap.next_apu, align).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc APU address space exhausted",
            )
        })?;
        let advance = aligned_size.max(4096);
        let next_va = va.checked_add(u64::from(advance)).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc virtual address space exhausted",
            )
        })?;
        let next_apu = apu.checked_add(advance).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc APU address space exhausted",
            )
        })?;
        heap.next_va = next_va;
        heap.next_apu = next_apu;
        heap.used_bytes = heap.used_bytes.saturating_add(aligned_size);

        let alloc = ApuAllocation {
            virtual_addr: va,
            apu_addr: apu,
            size_bytes: aligned_size,
            alignment: align,
            flags,
        };
        heap.allocations.insert(va, alloc);
        heap.apu_to_va.insert(apu, va);

        recorder.record_memory_alloc(
            TelemetryMemoryClass::HostMappedDynamic,
            u64::from(aligned_size),
        );
        recorder.record_hle_call(ACPHAL_DLL, "ApuAlloc", HleCallDisposition::Handled);
        Ok(alloc)
    }

    /// Frees an APU heap allocation (`ApuFree`).
    pub fn apu_free(
        &mut self,
        virtual_addr: u64,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let heap = self.heap.as_mut().ok_or_else(|| {
            AlError::invalid_input("hle::audio_apu", "ApuFree called without active APU heap")
        })?;
        let entry = heap.allocations.remove(&virtual_addr).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown APU virtual address 0x{virtual_addr:012x}"),
            )
        })?;
        heap.apu_to_va.remove(&entry.apu_addr);
        heap.used_bytes = heap.used_bytes.saturating_sub(entry.size_bytes);
        recorder.record_memory_free(
            TelemetryMemoryClass::HostMappedDynamic,
            u64::from(entry.size_bytes),
        );
        recorder.record_hle_call(ACPHAL_DLL, "ApuFree", HleCallDisposition::Handled);
        Ok(())
    }

    /// Returns `true` if `virtual_addr` falls inside a live APU allocation (`ApuIsVirtualAddressValid`).
    #[must_use]
    pub fn apu_is_virtual_address_valid(
        &self,
        virtual_addr: u64,
        recorder: &FlightRecorder,
    ) -> bool {
        recorder.record_hle_call(
            ACPHAL_DLL,
            "ApuIsVirtualAddressValid",
            HleCallDisposition::Handled,
        );
        self.find_by_va(virtual_addr).is_some()
    }

    /// Maps a guest virtual address to its APU bus address (`ApuMapVirtualAddress`).
    pub fn apu_map_virtual_address(
        &self,
        virtual_addr: u64,
        recorder: &FlightRecorder,
    ) -> Result<u32, AlError> {
        let entry = self.find_by_va(virtual_addr).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("ApuMapVirtualAddress: unmapped VA 0x{virtual_addr:012x}"),
            )
        })?;
        let offset = (virtual_addr - entry.virtual_addr) as u32;
        recorder.record_hle_call(
            ACPHAL_DLL,
            "ApuMapVirtualAddress",
            HleCallDisposition::Handled,
        );
        Ok(entry.apu_addr.saturating_add(offset))
    }

    /// Maps an APU bus address back to its guest virtual address (`ApuMapApuAddress`).
    pub fn apu_map_apu_address(
        &self,
        apu_addr: u32,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let heap = self.heap.as_ref().ok_or_else(|| {
            AlError::invalid_input("hle::audio_apu", "ApuMapApuAddress without active APU heap")
        })?;
        let found = heap
            .allocations
            .values()
            .find(|a| apu_addr >= a.apu_addr && apu_addr < a.apu_addr.saturating_add(a.size_bytes));
        let entry = found.ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("ApuMapApuAddress: unmapped APU addr 0x{apu_addr:08x}"),
            )
        })?;
        let offset = u64::from(apu_addr - entry.apu_addr);
        recorder.record_hle_call(ACPHAL_DLL, "ApuMapApuAddress", HleCallDisposition::Handled);
        Ok(entry.virtual_addr.saturating_add(offset))
    }

    fn find_by_va(&self, va: u64) -> Option<&ApuAllocation> {
        let heap = self.heap.as_ref()?;
        heap.allocations.values().find(|a| {
            va >= a.virtual_addr && va < a.virtual_addr.saturating_add(u64::from(a.size_bytes))
        })
    }

    // ---- AcpHal.dll: Shape Contexts ----

    /// Creates an ACP HAL instance (`AcpHalCreate`).
    pub fn acp_hal_create(&mut self, recorder: &FlightRecorder) -> AcpHalHandle {
        let handle = AcpHalHandle(self.alloc_id());
        self.acp_hal_instances.insert(
            handle,
            AcpHalInstance {
                next_pool_id: 1,
                shape_pools: BTreeMap::new(),
            },
        );
        recorder.record_hle_call(ACPHAL_DLL, "AcpHalCreate", HleCallDisposition::Handled);
        handle
    }

    /// Allocates ACP shape contexts (`AcpHalAllocateShapeContexts`).
    pub fn acp_hal_allocate_shape_contexts(
        &mut self,
        handle: AcpHalHandle,
        count: u32,
        recorder: &FlightRecorder,
    ) -> Result<AcpShapeContextPool, AlError> {
        if count == 0 {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                "AcpHalAllocateShapeContexts count must be > 0",
            ));
        }
        let inst = self.acp_hal_instances.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown AcpHalHandle {}", handle.0),
            )
        })?;
        if inst.shape_pools.len() >= MAX_ACP_SHAPE_POOLS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "AcpHalAllocateShapeContexts pool limit reached",
            ));
        }
        let pool_id = inst.next_pool_id;
        inst.next_pool_id = inst.next_pool_id.wrapping_add(1).max(1);
        let pool_offset = (pool_id as u32).saturating_mul(0x10000);
        let pool = AcpShapeContextPool {
            pool_id,
            count,
            base_apu_addr: 0x2000_0000u32.saturating_add(pool_offset),
        };
        inst.shape_pools.insert(pool_id, pool);
        recorder.record_hle_call(
            ACPHAL_DLL,
            "AcpHalAllocateShapeContexts",
            HleCallDisposition::Handled,
        );
        Ok(pool)
    }

    /// Releases previously allocated ACP shape contexts (`AcpHalReleaseShapeContexts`).
    pub fn acp_hal_release_shape_contexts(
        &mut self,
        handle: AcpHalHandle,
        pool_id: u64,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let inst = self.acp_hal_instances.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown AcpHalHandle {}", handle.0),
            )
        })?;
        if inst.shape_pools.remove(&pool_id).is_none() {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown shape context pool {pool_id}"),
            ));
        }
        recorder.record_hle_call(
            ACPHAL_DLL,
            "AcpHalReleaseShapeContexts",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    // ---- xapu.dll: APU Command & Result Queue ----

    /// Opens an XAPU command queue connection (`XApuConnect`).
    pub fn xapu_connect(&mut self, recorder: &FlightRecorder) -> XApuConnectionHandle {
        let handle = XApuConnectionHandle(self.alloc_id());
        self.xapu_connections
            .insert(handle, XApuConnectionState::default());
        recorder.record_hle_call(XAPU_DLL, "XApuConnect", HleCallDisposition::Handled);
        handle
    }

    /// Enqueues an XAPU command and produces a deterministic completion result (`XApuEnqueueCommand`).
    pub fn xapu_enqueue_command(
        &mut self,
        handle: XApuConnectionHandle,
        cmd: XApuCommand,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let conn = self.xapu_connections.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            )
        })?;
        if conn.results.len() >= MAX_XAPU_PENDING_RESULTS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "XApu result queue is full",
            ));
        }
        conn.enqueued_total = conn.enqueued_total.saturating_add(1);
        conn.results.push_back(XApuResult {
            command_id: cmd.command_id,
            opcode: cmd.opcode,
            status_code: 0,
        });
        recorder.record_hle_call(XAPU_DLL, "XApuEnqueueCommand", HleCallDisposition::Handled);
        Ok(())
    }

    /// Queries the number of completed XAPU results ready to dequeue (`XApuGetResultCount`).
    pub fn xapu_get_result_count(
        &self,
        handle: XApuConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<usize, AlError> {
        let conn = self.xapu_connections.get(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            )
        })?;
        recorder.record_hle_call(XAPU_DLL, "XApuGetResultCount", HleCallDisposition::Handled);
        Ok(conn.results.len())
    }

    /// Dequeues the oldest completed XAPU result (`XApuDequeueResult`).
    pub fn xapu_dequeue_result(
        &mut self,
        handle: XApuConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<Option<XApuResult>, AlError> {
        let conn = self.xapu_connections.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            )
        })?;
        recorder.record_hle_call(XAPU_DLL, "XApuDequeueResult", HleCallDisposition::Handled);
        Ok(conn.results.pop_front())
    }

    /// Closes an XAPU connection (`XApuDisconnect`).
    pub fn xapu_disconnect(
        &mut self,
        handle: XApuConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if self.xapu_connections.remove(&handle).is_none() {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(XAPU_DLL, "XApuDisconnect", HleCallDisposition::Handled);
        Ok(())
    }

    // ---- chad.dll: Hardware DSP Stream Sessions ----

    /// Connects to the DSP engine with a stream limit (`XDspConnectWithMaximumStreamLimit`).
    pub fn xdsp_connect(
        &mut self,
        max_streams: u32,
        recorder: &FlightRecorder,
    ) -> Result<XDspConnectionHandle, AlError> {
        if max_streams == 0 || max_streams > MAX_XDSP_STREAMS {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                format!(
                    "XDspConnectWithMaximumStreamLimit requires 1..={MAX_XDSP_STREAMS} streams"
                ),
            ));
        }
        if self.xdsp_sessions.len() >= MAX_XDSP_SESSIONS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "XDsp session limit reached",
            ));
        }
        let handle = XDspConnectionHandle(self.alloc_id());
        self.xdsp_sessions.insert(
            handle,
            XDspSessionState {
                max_streams,
                active_streams: BTreeMap::new(),
                submitted_commands: 0,
            },
        );
        recorder.record_hle_call(
            CHAD_DLL,
            "XDspConnectWithMaximumStreamLimit",
            HleCallDisposition::Handled,
        );
        Ok(handle)
    }

    /// Activates a DSP stream index (`XDspActivate`).
    pub fn xdsp_activate(
        &mut self,
        handle: XDspConnectionHandle,
        stream_id: u32,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let sess = self.xdsp_sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            )
        })?;
        if stream_id >= sess.max_streams {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                format!(
                    "DSP stream_id {stream_id} exceeds max_streams {}",
                    sess.max_streams
                ),
            ));
        }
        sess.active_streams.entry(stream_id).or_insert(0);
        recorder.record_hle_call(CHAD_DLL, "XDspActivate", HleCallDisposition::Handled);
        Ok(())
    }

    /// Submits a command packet to an active DSP stream (`XDspSubmitCommand`).
    pub fn xdsp_submit_command(
        &mut self,
        handle: XDspConnectionHandle,
        stream_id: u32,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let sess = self.xdsp_sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            )
        })?;
        let count = sess.active_streams.get_mut(&stream_id).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("DSP stream {stream_id} is not active"),
            )
        })?;
        *count += 1;
        sess.submitted_commands += 1;
        recorder.record_hle_call(CHAD_DLL, "XDspSubmitCommand", HleCallDisposition::Handled);
        Ok(sess.submitted_commands)
    }

    /// Deactivates a DSP stream (`XDspDeactivate`).
    pub fn xdsp_deactivate(
        &mut self,
        handle: XDspConnectionHandle,
        stream_id: u32,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let sess = self.xdsp_sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            )
        })?;
        sess.active_streams.remove(&stream_id);
        recorder.record_hle_call(CHAD_DLL, "XDspDeactivate", HleCallDisposition::Handled);
        Ok(())
    }

    /// Disconnects a DSP session (`XDspDisconnect`).
    pub fn xdsp_disconnect(
        &mut self,
        handle: XDspConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if self.xdsp_sessions.remove(&handle).is_none() {
            return Err(AlError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(CHAD_DLL, "XDspDisconnect", HleCallDisposition::Handled);
        Ok(())
    }

    #[must_use]
    pub fn heap_used_bytes(&self) -> u32 {
        self.heap.as_ref().map_or(0, |h| h.used_bytes)
    }

    #[must_use]
    pub fn heap_initial_size(&self) -> u32 {
        self.heap.as_ref().map_or(0, |h| h.initial_size)
    }
}

#[must_use]
const fn checked_align_up_u32(val: u32, align: u32) -> Option<u32> {
    if align <= 1 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[must_use]
const fn checked_align_up_u64(val: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-audio-apu",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn apu_heap_acphal_xapu_and_chad_dsp_lifecycle() {
        let rec = test_recorder();
        let mut apu = AudioApuRuntime::new();

        apu.apu_create_heap(1024 * 1024, 16 * 1024 * 1024, &rec)
            .expect("create heap");
        assert_eq!(apu.heap_initial_size(), 1024 * 1024);

        let alloc = apu.apu_alloc(4096, 256, 0, &rec).expect("apu alloc");
        assert!(apu.apu_is_virtual_address_valid(alloc.virtual_addr + 128, &rec));
        let mapped_apu = apu
            .apu_map_virtual_address(alloc.virtual_addr + 128, &rec)
            .expect("map va");
        assert_eq!(mapped_apu, alloc.apu_addr + 128);
        let mapped_va = apu.apu_map_apu_address(mapped_apu, &rec).expect("map apu");
        assert_eq!(mapped_va, alloc.virtual_addr + 128);

        let hal = apu.acp_hal_create(&rec);
        let pool = apu
            .acp_hal_allocate_shape_contexts(hal, 8, &rec)
            .expect("shape pool");
        assert_eq!(pool.count, 8);
        apu.acp_hal_release_shape_contexts(hal, pool.pool_id, &rec)
            .expect("release shape pool");

        let xapu = apu.xapu_connect(&rec);
        apu.xapu_enqueue_command(
            xapu,
            XApuCommand {
                opcode: 1,
                command_id: 42,
                payload_bytes: 64,
            },
            &rec,
        )
        .expect("enqueue");
        assert_eq!(apu.xapu_get_result_count(xapu, &rec).unwrap(), 1);
        let res = apu.xapu_dequeue_result(xapu, &rec).unwrap().unwrap();
        assert_eq!(res.command_id, 42);
        assert_eq!(res.status_code, 0);
        apu.xapu_disconnect(xapu, &rec).expect("disconnect");

        let dsp = apu.xdsp_connect(16, &rec).expect("dsp connect");
        apu.xdsp_activate(dsp, 0, &rec).expect("dsp activate");
        let cmd_seq = apu.xdsp_submit_command(dsp, 0, &rec).expect("dsp submit");
        assert_eq!(cmd_seq, 1);
        apu.xdsp_deactivate(dsp, 0, &rec).expect("dsp deactivate");
        apu.xdsp_disconnect(dsp, &rec).expect("dsp disconnect");

        apu.apu_free(alloc.virtual_addr, &rec).expect("apu free");
        assert_eq!(apu.heap_used_bytes(), 0);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn mixer_48khz_sine_and_impulse_dsp_are_rms_and_bit_exact() {
        let rec = test_recorder();
        let mut mixer = AudioMixerEngine::new(2048);

        // 1) Bit-exact impulse with hard-left / hard-right panning
        let mut impulse_l = vec![0.0f32; 8];
        impulse_l[0] = 0.5;
        impulse_l[3] = -0.25;
        let mut impulse_r = vec![0.0f32; 8];
        impulse_r[0] = 0.25;
        impulse_r[3] = 0.75;

        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(impulse_l),
                gain: 1.0,
                pan: -1.0,
                looping: false,
            })
            .expect("submit left impulse");
        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(impulse_r),
                gain: 1.0,
                pan: 1.0,
                looping: false,
            })
            .expect("submit right impulse");

        let stats = mixer.mix_frames(8, Some(&rec));
        assert_eq!(stats.frames_written, 8);
        assert_eq!(stats.clipped_samples, 0);
        assert_eq!(stats.overrun_events, 0);

        let mut out = [0.0f32; 16];
        assert_eq!(mixer.read_output_frames(&mut out), 8);
        assert_eq!(out[0].to_bits(), 0.5f32.to_bits());
        assert_eq!(out[1].to_bits(), 0.25f32.to_bits());
        assert_eq!(out[6].to_bits(), (-0.25f32).to_bits());
        assert_eq!(out[7].to_bits(), 0.75f32.to_bits());

        // 2) Orthogonal 500 Hz + 1000 Hz sine additive mixing over 480 frames (5 & 10 exact cycles at 48 kHz)
        let n = 480usize;
        let sr = AUDIO_MIXER_SAMPLE_RATE_HZ as f32;
        let sine_a: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 500.0 * (i as f32) / sr).sin())
            .collect();
        let sine_b: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / sr).sin())
            .collect();

        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(sine_a),
                gain: 0.4,
                pan: 0.0,
                looping: false,
            })
            .expect("submit sine A");
        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(sine_b),
                gain: 0.3,
                pan: 0.0,
                looping: false,
            })
            .expect("submit sine B");

        let mix_stats = mixer.mix_frames(n, Some(&rec));
        assert_eq!(mix_stats.frames_written, n);
        assert_eq!(mix_stats.clipped_samples, 0);

        // Parseval / orthogonal RMS: sqrt((0.4^2 + 0.3^2) / 2) = sqrt(0.125) = 0.35355338
        let expected_rms = ((0.4f32 * 0.4 + 0.3 * 0.3) * 0.5).sqrt();
        assert!((mix_stats.rms_left - expected_rms).abs() < 1e-5);
        assert!((mix_stats.rms_right - expected_rms).abs() < 1e-5);

        let mut sine_out = vec![0.0f32; n * 2];
        assert_eq!(mixer.read_output_frames(&mut sine_out), n);
        assert!(sine_out.iter().all(|s| s.is_finite()));
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn mixer_soft_clipping_limiter_and_underrun_overrun_tracking() {
        let rec = test_recorder();
        let mut mixer = AudioMixerEngine::new(64);

        // Push 2 loud voices + NaN/Inf poison samples -> soft-limiter must clamp strictly in [-1.0, 1.0]
        let loud = vec![
            0.9f32,
            -0.9,
            1.5,
            -2.0,
            f32::NAN,
            f32::INFINITY,
            0.25,
            -0.25,
        ];
        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(loud.clone()),
                gain: 1.0,
                pan: 0.0,
                looping: true,
            })
            .expect("voice 1");
        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(loud),
                gain: 1.0,
                pan: 0.0,
                looping: true,
            })
            .expect("voice 2");

        let s1 = mixer.mix_frames(48, Some(&rec));
        assert_eq!(s1.frames_written, 48);
        assert!(s1.clipped_samples > 0);
        assert!(s1.peak_abs <= 1.0 && s1.peak_abs > SOFT_LIMITER_KNEE);

        // Mixing another 48 frames into a 64-frame ring with 48 occupied triggers bounded overrun
        let s2 = mixer.mix_frames(48, Some(&rec));
        assert_eq!(s2.frames_written, 16);
        assert_eq!(s2.overrun_events, 1);

        // Reading 80 frames when 64 are buffered triggers bounded underrun + zero-fill tail
        let mut out = vec![1.0f32; 80 * 2];
        let read = mixer.read_output_frames(&mut out);
        assert_eq!(read, 64);
        assert!(out.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0));
        assert!(out[64 * 2..].iter().all(|&s| s == 0.0));

        let final_stats = mixer.stats();
        assert_eq!(final_stats.sample_rate_hz, AUDIO_MIXER_SAMPLE_RATE_HZ);
        assert_eq!(final_stats.overrun_count, 1);
        assert_eq!(final_stats.underrun_count, 1);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn mixer_pumps_48khz_stereo_into_audio_sink_with_zero_underruns() {
        use crate::audio_wasapi::CaptureAudioSink;

        let rec = test_recorder();
        let mut mixer = AudioMixerEngine::new(4096);
        let mut sink = CaptureAudioSink::new(4096);

        let frames = 960usize; // 20 ms at 48 kHz
        let sr = AUDIO_MIXER_SAMPLE_RATE_HZ as f32;
        let tone: Vec<f32> = (0..frames)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / sr).sin())
            .collect();
        mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(tone),
                gain: 1.0,
                pan: 0.0,
                looping: true,
            })
            .expect("submit 1kHz tone");

        for _ in 0..4 {
            let st = mixer
                .pump_to_sink(480, &mut sink, Some(&rec))
                .expect("pump 10ms quantum");
            assert_eq!(st.frames_written, 480);
            assert_eq!(st.overrun_events, 0);
        }

        assert_eq!(sink.frames_written(), 1920);
        assert_eq!(sink.underrun_count(), 0);
        assert_eq!(mixer.stats().underrun_count, 0);
        assert_eq!(mixer.stats().overrun_count, 0);

        let (rms_l, rms_r) = sink.buffered_rms();
        let expected_rms = 0.35 / std::f32::consts::SQRT_2;
        assert!((rms_l - expected_rms).abs() < 1e-3);
        assert!((rms_r - expected_rms).abs() < 1e-3);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }
}
