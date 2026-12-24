//! Live Linux audio output: 48 kHz stereo `f32` through ALSA's `default` device
//! (PipeWire and PulseAudio provide it). `libasound` is loaded at runtime.
// Spec: https://www.alsa-project.org/alsa-doc/alsa-lib/pcm.html

use crate::audio_wasapi::{AudioSink, WASAPI_CHANNELS, WASAPI_SAMPLE_RATE_HZ};
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};

const SND_PCM_STREAM_PLAYBACK: c_int = 0;
const SND_PCM_NONBLOCK: c_int = 1;
const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
const LATENCY_US: c_uint = 100_000;
const EAGAIN: c_long = 11;
const EPIPE: c_long = 32;
const RTLD_NOW: c_int = 2;

/// Hard upper bound on stereo frames accepted in a single ALSA write call.
pub const MAX_ALSA_WRITE_FRAMES: usize = 65_536;
/// Hard upper bound on interleaved stereo `f32` samples accepted in a single ALSA write call.
pub const MAX_ALSA_WRITE_SAMPLES: usize = MAX_ALSA_WRITE_FRAMES * WASAPI_CHANNELS;

/// Validates and sanitizes an interleaved stereo `f32` buffer for ALSA playback.
///
/// Rejects odd sample counts, bounds the per-call chunk to [`MAX_ALSA_WRITE_SAMPLES`],
/// replaces non-finite or `-0.0` samples with `+0.0`, and clamps finite values to `-1.0..=1.0`.
pub fn sanitize_stereo_f32_chunk(samples: &[f32]) -> Result<Vec<f32>, String> {
    if samples.len() % WASAPI_CHANNELS != 0 {
        return Err("stereo sample count must be even".to_owned());
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let capped_len = samples.len().min(MAX_ALSA_WRITE_SAMPLES);
    let mut clean = Vec::with_capacity(capped_len);
    for &s in &samples[..capped_len] {
        let v = if s.is_finite() {
            let clamped = s.clamp(-1.0, 1.0);
            if clamped == 0.0 {
                0.0
            } else {
                clamped
            }
        } else {
            0.0
        };
        clean.push(v);
    }
    Ok(clean)
}

/// Pure, hardware-independent ALSA write/recovery state machine used by [`AlsaAudioSink`].
pub fn execute_alsa_write_with<FWrite, FRecover>(
    samples: &[f32],
    frames_written: &mut u64,
    underrun_count: &mut u64,
    mut writei: FWrite,
    mut recover: FRecover,
) -> Result<usize, String>
where
    FWrite: FnMut(&[f32], c_ulong) -> c_long,
    FRecover: FnMut(c_int) -> c_int,
{
    let clean = sanitize_stereo_f32_chunk(samples)?;
    let frame_count = clean.len() / WASAPI_CHANNELS;
    if frame_count == 0 {
        return Ok(0);
    }
    let frames = frame_count as c_ulong;
    // One retry after recovering from an underrun or suspend.
    for _ in 0..2 {
        let rc = writei(&clean, frames);
        if rc >= 0 {
            let written = usize::try_from(rc).unwrap_or(frame_count).min(frame_count);
            *frames_written = frames_written.saturating_add(written as u64);
            return Ok(written);
        }
        if rc == -EAGAIN {
            return Ok(0);
        }
        if rc == -EPIPE {
            *underrun_count = underrun_count.saturating_add(1);
        }
        let err_code = rc.clamp(c_long::from(c_int::MIN), c_long::from(c_int::MAX)) as c_int;
        let recovered = recover(err_code);
        if recovered < 0 {
            return Err(format!("snd_pcm_writei failed: {rc}"));
        }
    }
    Ok(0)
}

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnOpen = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
type FnSetParams =
    unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
type FnWritei = unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long;
type FnRecover = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type FnNonblock = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnPcm = unsafe extern "C" fn(*mut c_void) -> c_int;

struct Library(*mut c_void);

impl Library {
    /// # Safety
    /// `T` must be the function pointer type of `symbol`.
    unsafe fn get<T>(&self, symbol: &std::ffi::CStr) -> Result<T, String> {
        let ptr = dlsym(self.0, symbol.as_ptr());
        if ptr.is_null() {
            return Err(format!("libasound is missing {symbol:?}"));
        }
        Ok(std::mem::transmute_copy(&ptr))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            let _ = dlclose(self.0);
        }
    }
}

/// Non-blocking ALSA playback sink. Queued audio is drained when it is dropped.
pub struct AlsaAudioSink {
    pcm: *mut c_void,
    writei: FnWritei,
    recover: FnRecover,
    nonblock: FnNonblock,
    drain: FnPcm,
    close: FnPcm,
    frames_written: u64,
    underrun_count: u64,
    // Declared last so the library outlives the calls made in `drop`.
    _library: Library,
}

// SAFETY: the PCM handle is only used through `&mut self`.
unsafe impl Send for AlsaAudioSink {}

impl AlsaAudioSink {
    /// Opens the `default` playback device; `Err` on machines without one.
    pub fn try_open_default() -> Result<Self, String> {
        let handle = unsafe { dlopen(c"libasound.so.2".as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err("libasound.so.2 not found".to_owned());
        }
        let library = Library(handle);
        unsafe {
            let open: FnOpen = library.get(c"snd_pcm_open")?;
            let set_params: FnSetParams = library.get(c"snd_pcm_set_params")?;
            let writei = library.get(c"snd_pcm_writei")?;
            let recover = library.get(c"snd_pcm_recover")?;
            let nonblock = library.get(c"snd_pcm_nonblock")?;
            let drain = library.get(c"snd_pcm_drain")?;
            let close: FnPcm = library.get(c"snd_pcm_close")?;

            let mut pcm = std::ptr::null_mut();
            let rc = open(
                &mut pcm,
                c"default".as_ptr(),
                SND_PCM_STREAM_PLAYBACK,
                SND_PCM_NONBLOCK,
            );
            if rc < 0 || pcm.is_null() {
                return Err(format!("snd_pcm_open(default) failed: {rc}"));
            }
            let rc = set_params(
                pcm,
                SND_PCM_FORMAT_FLOAT_LE,
                SND_PCM_ACCESS_RW_INTERLEAVED,
                WASAPI_CHANNELS as c_uint,
                WASAPI_SAMPLE_RATE_HZ,
                1,
                LATENCY_US,
            );
            if rc < 0 {
                let _ = close(pcm);
                return Err(format!("snd_pcm_set_params failed: {rc}"));
            }
            Ok(Self {
                pcm,
                writei,
                recover,
                nonblock,
                drain,
                close,
                frames_written: 0,
                underrun_count: 0,
                _library: library,
            })
        }
    }
}

impl AudioSink for AlsaAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        WASAPI_SAMPLE_RATE_HZ
    }

    fn channels(&self) -> usize {
        WASAPI_CHANNELS
    }

    fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String> {
        let pcm = self.pcm;
        let writei = self.writei;
        let recover = self.recover;
        execute_alsa_write_with(
            samples,
            &mut self.frames_written,
            &mut self.underrun_count,
            |clean, frames| unsafe { (writei)(pcm, clean.as_ptr().cast(), frames) },
            |err_code| unsafe { (recover)(pcm, err_code, 1) },
        )
    }

    fn underrun_count(&self) -> u64 {
        self.underrun_count
    }

    fn frames_written(&self) -> u64 {
        self.frames_written
    }

    fn backend_name(&self) -> &'static str {
        "alsa"
    }
}

impl Drop for AlsaAudioSink {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.nonblock)(self.pcm, 0);
            let _ = (self.drain)(self.pcm);
            let _ = (self.close)(self.pcm);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_rejects_odd_and_clamps_non_finite_and_oversized() {
        assert!(sanitize_stereo_f32_chunk(&[0.5]).is_err());
        assert!(sanitize_stereo_f32_chunk(&[]).unwrap().is_empty());

        let clean = sanitize_stereo_f32_chunk(&[
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            2.5,
            -3.5,
        ])
        .unwrap();
        assert_eq!(clean, vec![0.0, 0.0, 0.0, 0.0, 1.0, -1.0]);
        assert!(clean[3].is_sign_positive());

        let huge = vec![0.25f32; MAX_ALSA_WRITE_SAMPLES + 128];
        let capped = sanitize_stereo_f32_chunk(&huge).unwrap();
        assert_eq!(capped.len(), MAX_ALSA_WRITE_SAMPLES);
    }

    #[test]
    fn execute_alsa_write_handles_eagain_epipe_overflow_and_driver_bogus_rc() {
        let mut written = u64::MAX - 1;
        let mut underruns = u64::MAX;

        // Bogus driver returning rc > frames must be clamped to frame_count, and counters saturate.
        let got = execute_alsa_write_with(
            &[0.1, -0.1, 0.2, -0.2],
            &mut written,
            &mut underruns,
            |_buf, _frames| 999_999,
            |_| 0,
        )
        .unwrap();
        assert_eq!(got, 2);
        assert_eq!(written, u64::MAX);

        // -EAGAIN returns Ok(0) without triggering recovery.
        let mut recovered_calls = 0usize;
        let got = execute_alsa_write_with(
            &[0.0, 0.0],
            &mut written,
            &mut underruns,
            |_, _| -EAGAIN,
            |_| {
                recovered_calls += 1;
                0
            },
        )
        .unwrap();
        assert_eq!(got, 0);
        assert_eq!(recovered_calls, 0);

        // -EPIPE increments underrun_count (saturating) and retries once.
        let mut attempt = 0usize;
        let mut underrun_counter = 0u64;
        let mut frame_counter = 0u64;
        let got = execute_alsa_write_with(
            &[0.5, -0.5, 0.25, -0.25],
            &mut frame_counter,
            &mut underrun_counter,
            |_, frames| {
                attempt += 1;
                if attempt == 1 {
                    -EPIPE
                } else {
                    frames as c_long
                }
            },
            |code| {
                assert_eq!(code, -32);
                0
            },
        )
        .unwrap();
        assert_eq!(got, 2);
        assert_eq!(underrun_counter, 1);
        assert_eq!(frame_counter, 2);

        // Extreme negative c_long::MIN clamps cleanly to c_int::MIN for snd_pcm_recover.
        let mut seen_code = 0i32;
        let err = execute_alsa_write_with(
            &[0.1, 0.2],
            &mut frame_counter,
            &mut underrun_counter,
            |_, _| c_long::MIN,
            |code| {
                seen_code = code;
                -1
            },
        );
        assert!(err.is_err());
        assert_eq!(seen_code, c_int::MIN);
    }
}
