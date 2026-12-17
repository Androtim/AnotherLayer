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
            if rc < 0 {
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
        if samples.len() % WASAPI_CHANNELS != 0 {
            return Err("stereo sample count must be even".to_owned());
        }
        let clean: Vec<f32> = samples
            .iter()
            .map(|s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let frames = (clean.len() / WASAPI_CHANNELS) as c_ulong;
        if frames == 0 {
            return Ok(0);
        }
        // One retry after recovering from an underrun or suspend.
        for _ in 0..2 {
            let rc = unsafe { (self.writei)(self.pcm, clean.as_ptr().cast(), frames) };
            if rc >= 0 {
                self.frames_written = self.frames_written.saturating_add(rc as u64);
                return Ok(rc as usize);
            }
            if rc == -EAGAIN {
                return Ok(0);
            }
            if rc == -EPIPE {
                self.underrun_count = self.underrun_count.saturating_add(1);
            }
            let recovered = unsafe { (self.recover)(self.pcm, rc as c_int, 1) };
            if recovered < 0 {
                return Err(format!("snd_pcm_writei failed: {rc}"));
            }
        }
        Ok(0)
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
