//! Stage 8 (`M7`) 3D Spatialized Positional Audio Engine (`SpatialAudioEngine`).
//!
//! Extends the lock-free `48 kHz` stereo PCM engine (`StereoPcmRingBuffer` + `0.85` C1
//! soft-clipping master limiter) with genuine 3D positional audio:
//! - **3D Listener Pose & Velocity (`AudioListener3D`):** World position, orthonormal
//!   `(forward, up, right)` basis, velocity vector, and configurable speed of sound (`343 m/s`).
//! - **Inverse-Distance Attenuation:** Clamped OpenAL/X3DAudio inverse-distance rolloff curve
//!   `ref_distance / (ref_distance + rolloff_factor * (d_clamped - ref_distance))`.
//! - **Stereo Azimuth ILD + ITD Panning:** Constant-power azimuth panning with head-shadowing
//!   interaural level difference (`> 12 dB` off-axis separation) plus a fractional-sample
//!   interaural time difference (`ITD`, up to `0.65 ms` / `~31.2` samples at `48 kHz`) delay line.
//! - **Velocity-Based Doppler Pitch Shifting:** Radial line-of-sight acoustic Doppler ratio
//!   driving a fractional sample cursor with 4-point Catmull-Rom cubic interpolation.
//! - **Schroeder Stereo Reverb Send Bus:** 4 parallel damped feedback comb filters feeding 2
//!   series unity-gain allpass diffusers per channel, summed into the `0.85` C1 soft-clipping
//!   master limiter (`soft_limit_sample`) and lock-free `StereoPcmRingBuffer`.

use crate::audio_apu::{
    soft_limit_sample, StereoPcmRingBuffer, AUDIO_MIXER_CHANNELS, AUDIO_MIXER_SAMPLE_RATE_HZ,
    DEFAULT_MIXER_RING_FRAMES,
};
use crate::audio_wasapi::AudioSink;
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// Default speed of sound in air at ~20 C (`343.0 m/s`).
pub const DEFAULT_SPEED_OF_SOUND_MPS: f32 = 343.0;
/// Maximum interaural time difference across a human head (`0.65 ms`).
pub const MAX_ITD_SECONDS: f32 = 0.000_65;
/// Maximum simultaneous active 3D emitters in [`SpatialAudioEngine`].
pub const MAX_SPATIAL_EMITTERS: usize = 256;
/// Maximum mono PCM buffer length per spatial emitter (60 seconds at 48 kHz).
pub const MAX_EMITTER_PCM_SAMPLES: usize = 48_000 * 60;
/// Maximum frames mixed in a single `mix_frames` quantum.
pub const MAX_SPATIAL_MIX_QUANTUM_FRAMES: usize = 65_536;
/// Maximum pending interleaved stereo samples queued for an [`AudioSink`].
const MAX_PENDING_SINK_SAMPLES: usize = 262_144 * AUDIO_MIXER_CHANNELS;
/// Upper bound on linear emitter gain to prevent float overflow / NaN accumulation.
const MAX_EMITTER_GAIN: f32 = 1024.0;
/// Minimum clamped speed of sound (`m/s`).
const MIN_SPEED_OF_SOUND_MPS: f32 = 50.0;
/// Maximum clamped speed of sound (`m/s`).
const MAX_SPEED_OF_SOUND_MPS: f32 = 10_000.0;
/// Fractional ITD ring capacity per emitter in samples (must exceed `MAX_ITD_SECONDS * 48000`).
const ITD_DELAY_RING_LEN: usize = 64;

/// Opaque handle to a 3D positional emitter inside [`SpatialAudioEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpatialEmitterHandle(pub u64);

/// 3D listener pose and velocity in right-handed world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioListener3D {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub velocity: [f32; 3],
    pub speed_of_sound_mps: f32,
}

impl Default for AudioListener3D {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            speed_of_sound_mps: DEFAULT_SPEED_OF_SOUND_MPS,
        }
    }
}

impl AudioListener3D {
    /// Returns orthonormal `(forward, up, right)` basis vectors.
    #[must_use]
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let fwd = normalize_or(self.forward, [0.0, 0.0, -1.0]);
        let right = normalize_or(cross3(fwd, self.up), [1.0, 0.0, 0.0]);
        let up = normalize_or(cross3(right, fwd), [0.0, 1.0, 0.0]);
        (fwd, up, right)
    }
}

/// Configuration for registering a 3D positional emitter into [`SpatialAudioEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialEmitterDesc {
    pub pcm_mono: Vec<f32>,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub gain: f32,
    pub ref_distance: f32,
    pub max_distance: f32,
    pub rolloff_factor: f32,
    pub doppler_factor: f32,
    pub reverb_send: f32,
    pub looping: bool,
}

impl Default for SpatialEmitterDesc {
    fn default() -> Self {
        Self {
            pcm_mono: Vec::new(),
            position: [0.0, 0.0, -1.0],
            velocity: [0.0, 0.0, 0.0],
            gain: 1.0,
            ref_distance: 1.0,
            max_distance: 100.0,
            rolloff_factor: 1.0,
            doppler_factor: 1.0,
            reverb_send: 0.15,
            looping: false,
        }
    }
}

/// Mutable runtime parameters for an active 3D emitter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialEmitterParams {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub gain: f32,
    pub reverb_send: f32,
}

#[derive(Debug, Clone)]
struct ActiveSpatialEmitter {
    pcm_mono: Vec<f32>,
    cursor_frames: f64,
    position: [f32; 3],
    velocity: [f32; 3],
    gain: f32,
    ref_distance: f32,
    max_distance: f32,
    rolloff_factor: f32,
    doppler_factor: f32,
    reverb_send: f32,
    looping: bool,
    itd_ring: [f32; ITD_DELAY_RING_LEN],
    itd_write_idx: usize,
}

impl ActiveSpatialEmitter {
    fn push_itd_sample(&mut self, s: f32) {
        self.itd_ring[self.itd_write_idx] = s;
        self.itd_write_idx = (self.itd_write_idx + 1) % ITD_DELAY_RING_LEN;
    }

    fn read_itd_delayed(&self, delay_samples: f32) -> f32 {
        let clamped = sanitize(delay_samples).clamp(0.0, (ITD_DELAY_RING_LEN - 2) as f32);
        let d0 = (clamped.floor() as usize).min(ITD_DELAY_RING_LEN - 2);
        let frac = (clamped - (d0 as f32)).clamp(0.0, 1.0);
        // Most recent sample is at (itd_write_idx + len - 1) % len
        let latest = (self.itd_write_idx + ITD_DELAY_RING_LEN - 1) % ITD_DELAY_RING_LEN;
        let i0 = (latest + ITD_DELAY_RING_LEN - d0) % ITD_DELAY_RING_LEN;
        let i1 = (i0 + ITD_DELAY_RING_LEN - 1) % ITD_DELAY_RING_LEN;
        let s0 = sanitize(self.itd_ring[i0]);
        let s1 = sanitize(self.itd_ring[i1]);
        sanitize(s0 + (s1 - s0) * frac)
    }
}

/// Damped feedback comb filter for the Schroeder reverb send bus.
#[derive(Debug, Clone)]
struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    feedback: f32,
    damp: f32,
    lp_state: f32,
}

impl CombFilter {
    fn new(delay_samples: usize, feedback: f32, damp: f32) -> Self {
        Self {
            buf: vec![0.0; delay_samples.max(1)],
            idx: 0,
            feedback: sanitize(feedback).clamp(0.0, 0.96),
            damp: sanitize(damp).clamp(0.0, 0.95),
            lp_state: 0.0,
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        let out = sanitize(self.buf[self.idx]);
        self.lp_state = sanitize(out * (1.0 - self.damp) + self.lp_state * self.damp);
        self.buf[self.idx] = sanitize(sanitize(input) + self.lp_state * self.feedback);
        self.idx = (self.idx + 1) % self.buf.len();
        out
    }
}

/// Unity-gain Schroeder allpass filter (`|H(e^{jw})| = 1`).
#[derive(Debug, Clone)]
struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
    coeff: f32,
}

impl AllpassFilter {
    fn new(delay_samples: usize, coeff: f32) -> Self {
        Self {
            buf: vec![0.0; delay_samples.max(1)],
            idx: 0,
            coeff: sanitize(coeff).clamp(-0.9, 0.9),
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        let delayed = sanitize(self.buf[self.idx]);
        let v = sanitize(sanitize(input) + self.coeff * delayed);
        self.buf[self.idx] = v;
        self.idx = (self.idx + 1) % self.buf.len();
        sanitize(-self.coeff * v + delayed)
    }
}

/// Stereo 4-Comb + 2-Allpass Schroeder Reverb Bus operating at `48 kHz`.
#[derive(Debug, Clone)]
pub struct SchroederReverbBus {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    allpass_l: [AllpassFilter; 2],
    allpass_r: [AllpassFilter; 2],
    wet_level: f32,
}

impl Default for SchroederReverbBus {
    fn default() -> Self {
        Self::new(0.82, 0.25, 0.35)
    }
}

impl SchroederReverbBus {
    /// Creates a stereo 4-comb + 2-allpass Schroeder reverb bus at `48 kHz`.
    #[must_use]
    pub fn new(feedback: f32, damp: f32, wet_level: f32) -> Self {
        Self {
            combs_l: [
                CombFilter::new(1423, feedback, damp),
                CombFilter::new(1597, feedback, damp),
                CombFilter::new(1789, feedback, damp),
                CombFilter::new(1987, feedback, damp),
            ],
            combs_r: [
                CombFilter::new(1447, feedback, damp),
                CombFilter::new(1621, feedback, damp),
                CombFilter::new(1811, feedback, damp),
                CombFilter::new(2011, feedback, damp),
            ],
            allpass_l: [AllpassFilter::new(241, 0.5), AllpassFilter::new(83, 0.5)],
            allpass_r: [AllpassFilter::new(257, 0.5), AllpassFilter::new(97, 0.5)],
            wet_level: sanitize(wet_level).clamp(0.0, 2.0),
        }
    }

    /// Processes one stereo reverb-send input frame `(in_l, in_r)` and returns wet `(out_l, out_r)`.
    pub fn process_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let in_l = sanitize(in_l);
        let in_r = sanitize(in_r);
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        for c in &mut self.combs_l {
            sum_l += c.process(in_l);
        }
        for c in &mut self.combs_r {
            sum_r += c.process(in_r);
        }
        sum_l = sanitize(sum_l * 0.25);
        sum_r = sanitize(sum_r * 0.25);
        for ap in &mut self.allpass_l {
            sum_l = ap.process(sum_l);
        }
        for ap in &mut self.allpass_r {
            sum_r = ap.process(sum_r);
        }
        (
            sanitize(sum_l * self.wet_level),
            sanitize(sum_r * self.wet_level),
        )
    }
}

/// Metrics produced by a single [`SpatialAudioEngine::mix_frames`] quantum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialMixStats {
    pub frames_requested: usize,
    pub frames_written: usize,
    pub active_emitters: usize,
    pub clipped_samples: u64,
    pub overrun_events: u64,
    pub peak_abs: f32,
    pub rms_left: f32,
    pub rms_right: f32,
    pub reverb_rms_left: f32,
    pub reverb_rms_right: f32,
}

/// Lock-free `48 kHz` 3D spatialized stereo PCM audio engine with inverse-distance rolloff,
/// azimuth ILD + ITD panning, velocity Doppler pitch shifting, 4-comb + 2-allpass Schroeder
/// reverb send bus, and `0.85` C1 soft-clipping master limiter.
#[derive(Debug)]
pub struct SpatialAudioEngine {
    sample_rate_hz: u32,
    next_emitter_id: u64,
    listener: AudioListener3D,
    emitters: BTreeMap<SpatialEmitterHandle, ActiveSpatialEmitter>,
    pub reverb: SchroederReverbBus,
    ring: StereoPcmRingBuffer,
    pending_sink_samples: VecDeque<f32>,
    total_frames_mixed: u64,
    total_frames_consumed: AtomicU64,
    clipped_samples: u64,
}

impl Default for SpatialAudioEngine {
    fn default() -> Self {
        Self::new(DEFAULT_MIXER_RING_FRAMES)
    }
}

impl SpatialAudioEngine {
    /// Creates a new `48 kHz` 3D spatialized audio engine with `ring_capacity_frames` capacity.
    #[must_use]
    pub fn new(ring_capacity_frames: usize) -> Self {
        Self {
            sample_rate_hz: AUDIO_MIXER_SAMPLE_RATE_HZ,
            next_emitter_id: 1,
            listener: AudioListener3D::default(),
            emitters: BTreeMap::new(),
            reverb: SchroederReverbBus::default(),
            ring: StereoPcmRingBuffer::new(ring_capacity_frames),
            pending_sink_samples: VecDeque::new(),
            total_frames_mixed: 0,
            total_frames_consumed: AtomicU64::new(0),
            clipped_samples: 0,
        }
    }

    /// Updates the 3D listener pose and velocity.
    pub fn set_listener(&mut self, listener: AudioListener3D) {
        let speed = if listener.speed_of_sound_mps.is_finite() && listener.speed_of_sound_mps > 0.0
        {
            listener
                .speed_of_sound_mps
                .clamp(MIN_SPEED_OF_SOUND_MPS, MAX_SPEED_OF_SOUND_MPS)
        } else {
            DEFAULT_SPEED_OF_SOUND_MPS
        };
        self.listener = AudioListener3D {
            position: sanitize_vec3(listener.position),
            forward: sanitize_vec3(listener.forward),
            up: sanitize_vec3(listener.up),
            velocity: sanitize_vec3(listener.velocity),
            speed_of_sound_mps: speed,
        };
    }

    /// Returns the active 3D listener pose and velocity.
    #[must_use]
    pub const fn listener(&self) -> AudioListener3D {
        self.listener
    }

    /// Registers a 3D positional mono emitter into the spatial audio scene.
    pub fn submit_emitter(
        &mut self,
        desc: SpatialEmitterDesc,
    ) -> Result<SpatialEmitterHandle, AlError> {
        if desc.pcm_mono.is_empty() {
            return Err(AlError::invalid_input(
                "hle::spatial_audio",
                "spatial emitter mono PCM buffer must not be empty",
            ));
        }
        if desc.pcm_mono.len() > MAX_EMITTER_PCM_SAMPLES {
            return Err(AlError::invalid_input(
                "hle::spatial_audio",
                format!(
                    "spatial emitter PCM length {} exceeds max {MAX_EMITTER_PCM_SAMPLES}",
                    desc.pcm_mono.len()
                ),
            ));
        }
        if self.emitters.len() >= MAX_SPATIAL_EMITTERS {
            return Err(AlError::invalid_input(
                "hle::spatial_audio",
                format!("spatial emitter limit {MAX_SPATIAL_EMITTERS} reached"),
            ));
        }
        let mut id = self.next_emitter_id;
        if id == 0 {
            id = 1;
        }
        while self.emitters.contains_key(&SpatialEmitterHandle(id)) {
            id = id.wrapping_add(1);
            if id == 0 {
                id = 1;
            }
        }
        let handle = SpatialEmitterHandle(id);
        self.next_emitter_id = id.wrapping_add(1).max(1);
        let ref_d = if desc.ref_distance.is_finite() {
            desc.ref_distance.clamp(0.01, 1e6)
        } else {
            1.0
        };
        let max_d = if desc.max_distance.is_finite() {
            desc.max_distance.clamp(ref_d, 1e7)
        } else {
            ref_d.max(100.0)
        };
        self.emitters.insert(
            handle,
            ActiveSpatialEmitter {
                pcm_mono: desc.pcm_mono,
                cursor_frames: 0.0,
                position: sanitize_vec3(desc.position),
                velocity: sanitize_vec3(desc.velocity),
                gain: if desc.gain.is_finite() {
                    desc.gain.clamp(0.0, MAX_EMITTER_GAIN)
                } else {
                    0.0
                },
                ref_distance: ref_d,
                max_distance: max_d,
                rolloff_factor: if desc.rolloff_factor.is_finite() {
                    desc.rolloff_factor.clamp(0.0, 1000.0)
                } else {
                    1.0
                },
                doppler_factor: if desc.doppler_factor.is_finite() {
                    desc.doppler_factor.clamp(0.0, 2.0)
                } else {
                    1.0
                },
                reverb_send: if desc.reverb_send.is_finite() {
                    desc.reverb_send.clamp(0.0, 1.0)
                } else {
                    0.0
                },
                looping: desc.looping,
                itd_ring: [0.0; ITD_DELAY_RING_LEN],
                itd_write_idx: 0,
            },
        );
        Ok(handle)
    }

    /// Updates position, velocity, gain, and reverb send of an active emitter.
    pub fn update_emitter(
        &mut self,
        handle: SpatialEmitterHandle,
        params: SpatialEmitterParams,
    ) -> Result<(), AlError> {
        let em = self.emitters.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::spatial_audio",
                format!("unknown SpatialEmitterHandle {}", handle.0),
            )
        })?;
        em.position = sanitize_vec3(params.position);
        em.velocity = sanitize_vec3(params.velocity);
        em.gain = if params.gain.is_finite() {
            params.gain.clamp(0.0, MAX_EMITTER_GAIN)
        } else {
            0.0
        };
        em.reverb_send = if params.reverb_send.is_finite() {
            params.reverb_send.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Ok(())
    }

    /// Removes an active spatial emitter.
    pub fn remove_emitter(&mut self, handle: SpatialEmitterHandle) -> bool {
        self.emitters.remove(&handle).is_some()
    }

    /// Computes `(attenuation, pan_sin, gain_l, gain_r, itd_delay_samples, doppler_pitch_ratio)`
    /// for a given emitter against the active [`AudioListener3D`].
    #[must_use]
    fn evaluate_spatial_params(
        listener: &AudioListener3D,
        em: &ActiveSpatialEmitter,
    ) -> (f32, f32, f32, f32, f32, f32) {
        let (_, _, right) = listener.basis();
        let dx = f64::from(sanitize(em.position[0])) - f64::from(sanitize(listener.position[0]));
        let dy = f64::from(sanitize(em.position[1])) - f64::from(sanitize(listener.position[1]));
        let dz = f64::from(sanitize(em.position[2])) - f64::from(sanitize(listener.position[2]));
        let dist_f64 = (dx * dx + dy * dy + dz * dz).sqrt();
        let ref_d = em.ref_distance.max(0.01);
        let max_d = em.max_distance.max(ref_d);
        let dist = if dist_f64.is_finite() {
            dist_f64.min(f64::from(max_d)) as f32
        } else {
            max_d
        };
        let d_clamped = dist.clamp(ref_d, max_d);
        let denom = sanitize(ref_d + em.rolloff_factor * (d_clamped - ref_d)).max(1e-5);
        let attenuation = sanitize(ref_d / denom).clamp(0.0, 1.0);

        let dir = if dist_f64 > 1e-6 && dist_f64.is_finite() {
            [
                sanitize((dx / dist_f64) as f32),
                sanitize((dy / dist_f64) as f32),
                sanitize((dz / dist_f64) as f32),
            ]
        } else {
            [0.0, 0.0, -1.0]
        };
        let pan_sin = sanitize(dot3(dir, right)).clamp(-1.0, 1.0);

        // Equal-power azimuth pan + gentle head-shadowing ILD curve ensuring > 12 dB off-axis
        let theta = (pan_sin + 1.0) * std::f32::consts::FRAC_PI_4;
        let shadow_r = (0.5 - 0.5 * pan_sin).max(0.0).powf(0.45);
        let shadow_l = (0.5 + 0.5 * pan_sin).max(0.0).powf(0.45);
        let eff_gain = sanitize(em.gain * attenuation).clamp(0.0, MAX_EMITTER_GAIN);
        let gain_l = sanitize(eff_gain * theta.cos() * (1.0 - 0.35 * shadow_r));
        let gain_r = sanitize(eff_gain * theta.sin() * (1.0 - 0.35 * shadow_l));

        let itd_samples =
            sanitize(pan_sin.abs() * MAX_ITD_SECONDS * (AUDIO_MIXER_SAMPLE_RATE_HZ as f32))
                .clamp(0.0, (ITD_DELAY_RING_LEN - 2) as f32);

        let c = if listener.speed_of_sound_mps.is_finite() && listener.speed_of_sound_mps > 0.0 {
            listener
                .speed_of_sound_mps
                .clamp(MIN_SPEED_OF_SOUND_MPS, MAX_SPEED_OF_SOUND_MPS)
        } else {
            DEFAULT_SPEED_OF_SOUND_MPS
        };
        let max_v = 0.9 * c;
        let v_l_toward = sanitize(dot3(sanitize_vec3(listener.velocity), dir)).clamp(-max_v, max_v);
        let v_e_toward = sanitize(-dot3(sanitize_vec3(em.velocity), dir)).clamp(-max_v, max_v);
        let num = c + em.doppler_factor * v_l_toward;
        let den = (c - em.doppler_factor * v_e_toward).max(0.05 * c);
        let pitch_ratio = if num.is_finite() && den.is_finite() && den > 0.0 {
            (num / den).clamp(0.25, 4.0)
        } else {
            1.0
        };

        (
            attenuation,
            pan_sin,
            gain_l,
            gain_r,
            itd_samples,
            pitch_ratio,
        )
    }

    /// Mixes `frame_count` stereo `48 kHz` frames across all 3D emitters, feeds the 4-comb +
    /// 2-allpass Schroeder reverb send bus, applies the `0.85` C1 soft-clipping master limiter,
    /// and pushes the output into the lock-free [`StereoPcmRingBuffer`].
    pub fn mix_frames(
        &mut self,
        frame_count: usize,
        recorder: Option<&FlightRecorder>,
    ) -> SpatialMixStats {
        let frame_count = frame_count.min(MAX_SPATIAL_MIX_QUANTUM_FRAMES);
        let mut dry_buf = vec![0.0f32; frame_count * AUDIO_MIXER_CHANNELS];
        let mut send_buf = vec![0.0f32; frame_count * AUDIO_MIXER_CHANNELS];
        let active_emitters_before = self.emitters.len();

        let listener = self.listener;
        let mut finished = Vec::new();

        for (&handle, em) in &mut self.emitters {
            let total_frames = em.pcm_mono.len();
            if total_frames == 0 {
                finished.push(handle);
                continue;
            }
            if !em.cursor_frames.is_finite() || em.cursor_frames < 0.0 {
                em.cursor_frames = 0.0;
            }
            let (_, pan_sin, gain_l, gain_r, itd_samples, pitch_ratio) =
                Self::evaluate_spatial_params(&listener, em);
            let step = f64::from(pitch_ratio);
            let send_gain = em.reverb_send;

            for frame_idx in 0..frame_count {
                if !em.looping && em.cursor_frames >= (total_frames as f64) {
                    finished.push(handle);
                    break;
                }
                let mono = sample_cubic_catmull_rom(&em.pcm_mono, em.cursor_frames, em.looping);
                em.push_itd_sample(mono);
                let delayed = em.read_itd_delayed(itd_samples);
                // Delay the contralateral (far) ear by ITD
                let (s_l, s_r) = if pan_sin >= 0.0 {
                    (delayed, mono)
                } else {
                    (mono, delayed)
                };

                let dst = frame_idx * 2;
                let out_l = sanitize(s_l * gain_l);
                let out_r = sanitize(s_r * gain_r);
                dry_buf[dst] = sanitize(dry_buf[dst] + out_l);
                dry_buf[dst + 1] = sanitize(dry_buf[dst + 1] + out_r);
                send_buf[dst] = sanitize(send_buf[dst] + out_l * send_gain);
                send_buf[dst + 1] = sanitize(send_buf[dst + 1] + out_r * send_gain);

                em.cursor_frames += step;
                if em.looping && em.cursor_frames >= (total_frames as f64) {
                    em.cursor_frames %= total_frames as f64;
                }
            }
            if !em.looping && em.cursor_frames >= (total_frames as f64) {
                finished.push(handle);
            }
        }
        for h in finished {
            self.emitters.remove(&h);
        }

        let mut mix_buf = vec![0.0f32; frame_count * AUDIO_MIXER_CHANNELS];
        let mut clipped_in_quantum = 0u64;
        let mut peak_abs = 0.0f32;
        let mut sum_sq_l = 0.0f64;
        let mut sum_sq_r = 0.0f64;
        let mut rev_sq_l = 0.0f64;
        let mut rev_sq_r = 0.0f64;

        for frame_idx in 0..frame_count {
            let idx = frame_idx * 2;
            let (wet_l, wet_r) = self.reverb.process_frame(send_buf[idx], send_buf[idx + 1]);
            rev_sq_l += f64::from(wet_l) * f64::from(wet_l);
            rev_sq_r += f64::from(wet_r) * f64::from(wet_r);

            let (lim_l, clip_l) = soft_limit_sample(dry_buf[idx] + wet_l);
            let (lim_r, clip_r) = soft_limit_sample(dry_buf[idx + 1] + wet_r);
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
        let overrun_events = self.ring.overrun_count().saturating_sub(overrun_before);

        self.total_frames_mixed = self
            .total_frames_mixed
            .saturating_add(frames_written as u64);
        self.clipped_samples = self.clipped_samples.saturating_add(clipped_in_quantum);

        let denom = (frame_count.max(1)) as f64;
        let rms_left = (sum_sq_l / denom).sqrt() as f32;
        let rms_right = (sum_sq_r / denom).sqrt() as f32;
        let reverb_rms_left = (rev_sq_l / denom).sqrt() as f32;
        let reverb_rms_right = (rev_sq_r / denom).sqrt() as f32;

        if let Some(rec) = recorder {
            rec.record_hle_call(
                "xaudio2_9.dll",
                "X3DAudioSpatialMixQuantum",
                HleCallDisposition::Handled,
            );
            let mut fields = BTreeMap::new();
            fields.insert(
                "sample_rate_hz".to_owned(),
                TelemetryValue::U64(u64::from(self.sample_rate_hz)),
            );
            fields.insert(
                "frames_written".to_owned(),
                TelemetryValue::U64(frames_written as u64),
            );
            fields.insert(
                "active_emitters".to_owned(),
                TelemetryValue::U64(active_emitters_before as u64),
            );
            fields.insert(
                "peak_abs".to_owned(),
                TelemetryValue::F64(f64::from(peak_abs)),
            );
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.spatial_audio_mix",
                None,
                format!(
                    "SpatialAudioEngine 48kHz mixed {frames_written}/{frame_count} frames ({active_emitters_before} emitters, peak={peak_abs:.3})"
                ),
                fields,
            );
        }

        SpatialMixStats {
            frames_requested: frame_count,
            frames_written,
            active_emitters: active_emitters_before,
            clipped_samples: clipped_in_quantum,
            overrun_events,
            peak_abs,
            rms_left,
            rms_right,
            reverb_rms_left,
            reverb_rms_right,
        }
    }

    /// Reads up to `out_interleaved_lr.len() / 2` stereo frames from the ring buffer.
    pub fn read_output_frames(&self, out_interleaved_lr: &mut [f32]) -> usize {
        let read = self.ring.pop_stereo_frames(out_interleaved_lr);
        self.total_frames_consumed
            .fetch_add(read as u64, Ordering::Relaxed);
        read
    }

    /// Mixes `frame_count` stereo 48 kHz frames and flushes them directly into `sink`.
    pub fn pump_to_sink(
        &mut self,
        frame_count: usize,
        sink: &mut dyn AudioSink,
        recorder: Option<&FlightRecorder>,
    ) -> Result<SpatialMixStats, AlError> {
        if sink.sample_rate_hz() != self.sample_rate_hz || sink.channels() != AUDIO_MIXER_CHANNELS {
            return Err(AlError::invalid_input(
                "hle::spatial_audio",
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
        let avail = self.ring.available_frames();
        if avail > 0 {
            let mut scratch = vec![0.0f32; avail * AUDIO_MIXER_CHANNELS];
            let popped = self.read_output_frames(&mut scratch);
            let popped_samples = popped * AUDIO_MIXER_CHANNELS;
            if self
                .pending_sink_samples
                .len()
                .saturating_add(popped_samples)
                > MAX_PENDING_SINK_SAMPLES
            {
                let overflow = self
                    .pending_sink_samples
                    .len()
                    .saturating_add(popped_samples)
                    .saturating_sub(MAX_PENDING_SINK_SAMPLES);
                let drop_aligned = (overflow / AUDIO_MIXER_CHANNELS) * AUDIO_MIXER_CHANNELS;
                let drop_count = drop_aligned.min(self.pending_sink_samples.len());
                self.pending_sink_samples.drain(..drop_count);
            }
            self.pending_sink_samples.extend(&scratch[..popped_samples]);
        }
        if !self.pending_sink_samples.is_empty() {
            let slice = self.pending_sink_samples.make_contiguous();
            let accepted = sink.write_stereo_f32(slice).map_err(|err| {
                AlError::new(
                    ErrorKind::BackendFailure,
                    "hle::spatial_audio",
                    format!("AudioSink write failed: {err}"),
                )
            })?;
            let drain_samples = accepted
                .saturating_mul(AUDIO_MIXER_CHANNELS)
                .min(self.pending_sink_samples.len());
            self.pending_sink_samples.drain(..drain_samples);
        }
        Ok(stats)
    }

    /// Returns a reference to the underlying lock-free [`StereoPcmRingBuffer`].
    #[must_use]
    pub const fn ring_buffer(&self) -> &StereoPcmRingBuffer {
        &self.ring
    }

    #[must_use]
    pub fn active_emitter_count(&self) -> usize {
        self.emitters.len()
    }

    #[must_use]
    pub const fn total_frames_mixed(&self) -> u64 {
        self.total_frames_mixed
    }

    #[must_use]
    pub const fn clipped_samples(&self) -> u64 {
        self.clipped_samples
    }
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline]
fn sanitize_vec3(v: [f32; 3]) -> [f32; 3] {
    [sanitize(v[0]), sanitize(v[1]), sanitize(v[2])]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l2 = dot3(v, v);
    if l2 > 1e-12 && l2.is_finite() {
        let inv = 1.0 / l2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

/// 4-point Catmull-Rom cubic interpolation for artifact-free Doppler pitch shifting.
fn sample_cubic_catmull_rom(buf: &[f32], pos: f64, looping: bool) -> f32 {
    let n = buf.len();
    if n == 0 || !pos.is_finite() {
        return 0.0;
    }
    let pos = if looping {
        pos.rem_euclid(n as f64)
    } else if pos < -2.0 || pos > (n as f64) + 2.0 {
        return 0.0;
    } else {
        pos
    };
    let idx_f = pos.floor();
    let t = sanitize((pos - idx_f) as f32).clamp(0.0, 1.0);
    let i1 = idx_f as i64;
    let n_i64 = n as i64;
    let fetch = |idx: i64| -> f32 {
        if looping {
            let m = idx.rem_euclid(n_i64) as usize;
            sanitize(buf[m])
        } else if idx >= 0 && idx < n_i64 {
            sanitize(buf[idx as usize])
        } else {
            0.0
        }
    };
    let y0 = fetch(i1.saturating_sub(1));
    let y1 = fetch(i1);
    let y2 = fetch(i1.saturating_add(1));
    let y3 = fetch(i1.saturating_add(2));
    let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let a2 = -0.5 * y0 + 0.5 * y2;
    let a3 = y1;
    sanitize(((a0 * t + a1) * t + a2) * t + a3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_wasapi::CaptureAudioSink;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-spatial-audio",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn sine_wave(freq_hz: f32, frames: usize, amp: f32) -> Vec<f32> {
        let sr = AUDIO_MIXER_SAMPLE_RATE_HZ as f32;
        (0..frames)
            .map(|i| amp * (std::f32::consts::TAU * freq_hz * (i as f32) / sr).sin())
            .collect()
    }

    #[test]
    fn spatial_off_axis_panning_exceeds_12db_separation() {
        let rec = test_recorder();
        let mut engine = SpatialAudioEngine::new(4096);
        // Emitter hard to the right at +5.0 m on X axis, no reverb so direct ear separation is isolated
        engine
            .submit_emitter(SpatialEmitterDesc {
                pcm_mono: sine_wave(1000.0, 4800, 0.5),
                position: [5.0, 0.0, 0.0],
                ref_distance: 5.0,
                reverb_send: 0.0,
                looping: true,
                ..SpatialEmitterDesc::default()
            })
            .expect("submit right emitter");

        let st = engine.mix_frames(2400, Some(&rec));
        assert_eq!(st.frames_written, 2400);
        let sep_right_db = 20.0 * (st.rms_right / st.rms_left.max(1e-7)).log10();
        assert!(
            sep_right_db > 12.0,
            "expected > 12 dB R/L separation, got {sep_right_db:.2} dB"
        );

        // Now place emitter hard left at -5.0 m on X axis
        let mut engine_l = SpatialAudioEngine::new(4096);
        engine_l
            .submit_emitter(SpatialEmitterDesc {
                pcm_mono: sine_wave(1000.0, 4800, 0.5),
                position: [-5.0, 0.0, 0.0],
                ref_distance: 5.0,
                reverb_send: 0.0,
                looping: true,
                ..SpatialEmitterDesc::default()
            })
            .expect("submit left emitter");
        let st_l = engine_l.mix_frames(2400, Some(&rec));
        let sep_left_db = 20.0 * (st_l.rms_left / st_l.rms_right.max(1e-7)).log10();
        assert!(
            sep_left_db > 12.0,
            "expected > 12 dB L/R separation, got {sep_left_db:.2} dB"
        );
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn spatial_inverse_distance_attenuation_matches_curve() {
        let mut rms_by_dist = Vec::new();
        for &dist in &[1.0f32, 2.0, 4.0, 8.0] {
            let mut engine = SpatialAudioEngine::new(4096);
            engine
                .submit_emitter(SpatialEmitterDesc {
                    pcm_mono: sine_wave(500.0, 2400, 0.6),
                    position: [0.0, 0.0, -dist],
                    ref_distance: 1.0,
                    max_distance: 100.0,
                    rolloff_factor: 1.0,
                    reverb_send: 0.0,
                    looping: true,
                    ..SpatialEmitterDesc::default()
                })
                .expect("submit emitter");
            let st = engine.mix_frames(1920, None);
            rms_by_dist.push((dist, 0.5 * (st.rms_left + st.rms_right)));
        }
        let r1 = rms_by_dist[0].1;
        for &(dist, rms) in &rms_by_dist {
            let expected_ratio = 1.0 / dist;
            let actual_ratio = rms / r1;
            assert!(
                (actual_ratio - expected_ratio).abs() < 0.015,
                "distance {dist}m: expected ratio {expected_ratio:.4}, got {actual_ratio:.4}"
            );
        }
    }

    #[test]
    fn spatial_doppler_frequency_shift_within_1_percent() {
        let measure_freq_hz = |samples_lr: &[f32]| -> f32 {
            // Skip first 400 samples for ITD/startup transient, count upward zero-crossings on right ear
            let start = 400usize;
            let end = samples_lr.len() / 2 - 1;
            let mut crossings = Vec::new();
            for i in start..end {
                let a = samples_lr[i * 2 + 1];
                let b = samples_lr[(i + 1) * 2 + 1];
                if a <= 0.0 && b > 0.0 {
                    let frac = -a / (b - a);
                    crossings.push((i as f32) + frac);
                }
            }
            let span = crossings.last().unwrap() - crossings.first().unwrap();
            let cycles = (crossings.len() - 1) as f32;
            cycles * (AUDIO_MIXER_SAMPLE_RATE_HZ as f32) / span
        };

        // 1. Approaching emitter at 34.3 m/s (10% speed of sound -> expected f = 1000 * 343 / (343 - 34.3) = 1111.11 Hz)
        let mut eng_app = SpatialAudioEngine::new(8192);
        eng_app
            .submit_emitter(SpatialEmitterDesc {
                pcm_mono: sine_wave(1000.0, 12_000, 0.5),
                position: [0.0, 0.0, -50.0],
                velocity: [0.0, 0.0, 34.3],
                ref_distance: 50.0,
                reverb_send: 0.0,
                looping: true,
                ..SpatialEmitterDesc::default()
            })
            .expect("submit approaching");
        let _ = eng_app.mix_frames(4800, None);
        let mut buf_app = vec![0.0f32; 4800 * 2];
        assert_eq!(eng_app.read_output_frames(&mut buf_app), 4800);
        let f_app = measure_freq_hz(&buf_app);
        let exp_app = 1000.0 * 343.0 / (343.0 - 34.3);
        let err_app = (f_app - exp_app).abs() / exp_app;
        assert!(
            err_app < 0.01,
            "approaching Doppler freq {f_app:.2} Hz vs expected {exp_app:.2} Hz (err={:.4}%)",
            err_app * 100.0
        );

        // 2. Receding emitter at 34.3 m/s (expected f = 1000 * 343 / (343 + 34.3) = 909.09 Hz)
        let mut eng_rec = SpatialAudioEngine::new(8192);
        eng_rec
            .submit_emitter(SpatialEmitterDesc {
                pcm_mono: sine_wave(1000.0, 12_000, 0.5),
                position: [0.0, 0.0, -50.0],
                velocity: [0.0, 0.0, -34.3],
                ref_distance: 50.0,
                reverb_send: 0.0,
                looping: true,
                ..SpatialEmitterDesc::default()
            })
            .expect("submit receding");
        let _ = eng_rec.mix_frames(4800, None);
        let mut buf_rec = vec![0.0f32; 4800 * 2];
        assert_eq!(eng_rec.read_output_frames(&mut buf_rec), 4800);
        let f_rec = measure_freq_hz(&buf_rec);
        let exp_rec = 1000.0 * 343.0 / (343.0 + 34.3);
        let err_rec = (f_rec - exp_rec).abs() / exp_rec;
        assert!(
            err_rec < 0.01,
            "receding Doppler freq {f_rec:.2} Hz vs expected {exp_rec:.2} Hz (err={:.4}%)",
            err_rec * 100.0
        );
    }

    #[test]
    fn spatial_schroeder_reverb_produces_decaying_tail() {
        let mut engine = SpatialAudioEngine::new(8192);
        let mut burst = vec![0.0f32; 256];
        for (i, s) in burst.iter_mut().enumerate() {
            *s = if i < 64 { 0.8 } else { 0.0 };
        }
        engine
            .submit_emitter(SpatialEmitterDesc {
                pcm_mono: burst,
                position: [0.5, 0.0, -2.0],
                ref_distance: 2.0,
                reverb_send: 1.0,
                looping: false,
                ..SpatialEmitterDesc::default()
            })
            .expect("submit burst");

        // Quantum 0 contains dry burst; emitter finishes; quanta 1..6 measure pure reverb tail decay
        let _ = engine.mix_frames(2048, None);
        let mut tail_rms = Vec::new();
        for _ in 0..6 {
            let st = engine.mix_frames(4096, None);
            assert_eq!(st.active_emitters, 0);
            tail_rms.push(0.5 * (st.reverb_rms_left + st.reverb_rms_right));
        }
        assert!(
            tail_rms[0] > 0.01,
            "expected audible reverb tail in window 0, got {}",
            tail_rms[0]
        );
        for w in 1..tail_rms.len() {
            assert!(
                tail_rms[w] < tail_rms[w - 1],
                "reverb tail did not decay monotonically at window {w}: {} >= {}",
                tail_rms[w],
                tail_rms[w - 1]
            );
        }
        assert!(tail_rms[5] < tail_rms[0] * 0.35);
    }

    #[test]
    fn spatial_1sec_8emitter_stress_test_zero_underruns_and_bounded_peak() {
        let rec = test_recorder();
        let mut engine = SpatialAudioEngine::new(4096);
        let mut sink = CaptureAudioSink::new(65_536);

        for k in 0..8 {
            let angle = (k as f32) * std::f32::consts::FRAC_PI_4;
            let freq = 220.0 + (k as f32) * 110.0;
            engine
                .submit_emitter(SpatialEmitterDesc {
                    pcm_mono: sine_wave(freq, 4800, 0.45),
                    position: [angle.cos() * 3.0, 0.0, angle.sin() * 3.0],
                    velocity: [-angle.sin() * 12.0, 0.0, angle.cos() * 12.0],
                    ref_distance: 1.5,
                    reverb_send: 0.25,
                    looping: true,
                    ..SpatialEmitterDesc::default()
                })
                .expect("submit 8 emitters");
        }

        // 100 quanta x 480 frames = 48,000 frames (1 full second at 48 kHz)
        let mut global_peak = 0.0f32;
        for q in 0..100 {
            // Dynamically orbit listener slightly during stress test
            let t = (q as f32) * 0.01;
            engine.set_listener(AudioListener3D {
                position: [t.sin() * 0.5, 0.0, t.cos() * 0.5],
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
                velocity: [t.cos() * 5.0, 0.0, -t.sin() * 5.0],
                speed_of_sound_mps: DEFAULT_SPEED_OF_SOUND_MPS,
            });
            let st = engine
                .pump_to_sink(480, &mut sink, Some(&rec))
                .expect("pump 10ms quantum");
            assert_eq!(st.frames_written, 480);
            assert_eq!(st.overrun_events, 0);
            assert!(st.peak_abs.is_finite() && st.peak_abs <= 1.0);
            global_peak = global_peak.max(st.peak_abs);
        }

        assert_eq!(sink.frames_written(), 48_000);
        assert_eq!(sink.underrun_count(), 0);
        assert_eq!(sink.overrun_count(), 0);
        assert_eq!(engine.ring_buffer().underrun_count(), 0);
        assert_eq!(engine.ring_buffer().overrun_count(), 0);
        let (rms_l, rms_r) = sink.buffered_rms();
        assert!(rms_l.is_finite() && rms_r.is_finite() && rms_l > 0.01 && rms_r > 0.01);
        assert!(sink.peak_abs().is_finite() && sink.peak_abs() <= 1.0);
        assert!(global_peak > 0.1 && global_peak <= 1.0);
        assert_eq!(rec.snapshot(128).rows_lost, 0);
    }
}
