//! Live playback for guest `IXAudio2` engines: pulls 10 ms quanta from [`super::render_frames`]
//! and writes them to the OS audio sink, so buffers retire and callbacks fire at playback rate.
//!
//! The runtime owns the thread, because voice callbacks are guest code and need a guest TEB.
// Spec: https://learn.microsoft.com/en-us/windows/win32/xaudio2/xaudio2-callbacks

use super::{lookup_engine, render_frames, EngineInner, VoiceKind};
use crate::audio_wasapi::{
    is_headless_audio_sink, open_default_audio_sink, AudioSink, WASAPI_SAMPLE_RATE_HZ,
};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

/// Runs a [`LivePump`] on a thread that may call into guest code.
pub type LivePumpHost = fn(LivePump);

static HOST: OnceLock<LivePumpHost> = OnceLock::new();

/// Turns on live playback for engines created afterwards.
pub fn set_live_pump_host(host: LivePumpHost) {
    let _ = HOST.set(host);
}

/// Playback of one engine, ready to run.
pub struct LivePump {
    engine: Weak<EngineInner>,
    key: usize,
    sink: Box<dyn AudioSink>,
}

/// Hands a new engine to the host. When no live OS audio device exists, the pump
/// still runs on the capture ring sink paced at 10 ms wall-clock quanta so guest
/// buffers retire and voice callbacks fire at normal rate.
pub(super) fn start(engine: &Arc<EngineInner>, key: usize) {
    let Some(host) = HOST.get() else {
        return;
    };
    let sink = open_default_audio_sink();
    host(LivePump {
        engine: Arc::downgrade(engine),
        key,
        sink,
    });
}

impl LivePump {
    /// Runs until the engine is released or `stop` returns true.
    /// Live sinks set the pace; the headless capture ring paces at 10 ms quanta.
    pub fn run(mut self, stop: &dyn Fn() -> bool) {
        let headless = is_headless_audio_sink(self.sink.as_ref());
        let quantum = Duration::from_millis(10);
        let mut next_tick = Instant::now() + quantum;
        let mut mix = Vec::new();
        let mut out = Vec::new();
        while !stop() {
            let Some(format) = self.master_format() else {
                return;
            };
            match format {
                Some((channels, rate)) => {
                    mix.clear();
                    mix.resize((rate / 100) as usize * channels, 0.0);
                    let _ = render_frames(self.key as *mut c_void, &mut mix);
                    to_stereo_48k(&mix, channels, rate, &mut out);
                }
                // No mastering voice yet: push silence.
                None => {
                    out.clear();
                    out.resize((WASAPI_SAMPLE_RATE_HZ / 100) as usize * 2, 0.0);
                }
            }
            let mut written = 0;
            while written < out.len() && !stop() {
                match self.sink.write_stereo_f32(&out[written..]) {
                    Ok(0) if headless => break,
                    Ok(0) => std::thread::sleep(Duration::from_millis(2)),
                    Ok(frames) => written += frames * 2,
                    Err(_) => {
                        // Device lost: keep retiring buffers so the guest runs on.
                        std::thread::sleep(quantum);
                        break;
                    }
                }
            }
            if headless && !stop() {
                let now = Instant::now();
                if next_tick > now {
                    std::thread::sleep(next_tick - now);
                } else if now.duration_since(next_tick) > Duration::from_millis(100) {
                    // Resync after a long pause instead of bursting stale quanta.
                    next_tick = now;
                }
                next_tick += quantum;
            }
        }
    }

    /// `None` once the engine is gone, `Some(None)` while it has no mastering voice.
    fn master_format(&self) -> Option<Option<(usize, u32)>> {
        let engine = self.engine.upgrade()?;
        if !lookup_engine(self.key).is_some_and(|live| Arc::ptr_eq(&live, &engine)) {
            return None;
        }
        let state = engine.lock();
        Some(
            state
                .voices
                .values()
                .find(|v| v.kind == VoiceKind::Mastering)
                .map(|v| (v.channels as usize, v.sample_rate))
                .filter(|&(channels, rate)| channels > 0 && rate >= 100),
        )
    }
}

/// Downmixes to stereo (centre and surround channels at -3 dB) and resamples linearly to 48 kHz.
fn to_stereo_48k(mix: &[f32], channels: usize, rate: u32, out: &mut Vec<f32>) {
    crate::audio_wasapi::mix_to_stereo_48k(mix, channels, rate, out);
}

#[cfg(test)]
mod tests {
    use super::to_stereo_48k;

    #[test]
    fn mixes_are_converted_to_48k_stereo() {
        let mut out = Vec::new();
        to_stereo_48k(&[0.5; 441], 1, 44_100, &mut out);
        assert_eq!(out.len(), 960);
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-6));

        // 5.1 with only the centre channel playing reaches both sides.
        to_stereo_48k(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 6, 48_000, &mut out);
        assert_eq!(out, vec![std::f32::consts::FRAC_1_SQRT_2; 2]);
    }

    #[test]
    fn headless_pump_advances_past_full_capture_ring() {
        use super::super::{
            hle_xaudio2_create, XAudio2Buffer, XAudio2VoiceState, XAudio2WaveFormatEx,
            XAUDIO2_COMMIT_NOW, XAUDIO2_END_OF_STREAM,
        };
        use super::{lookup_engine, LivePump};
        use crate::audio_wasapi::{is_headless_audio_sink, CaptureAudioSink};
        use std::ffi::c_void;
        use std::ptr;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        type CreateSourceFn = unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            *const XAudio2WaveFormatEx,
            u32,
            f32,
            *mut c_void,
            *const c_void,
            *const c_void,
        ) -> i32;
        type CreateMasterFn = unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            u32,
            u32,
            u32,
            *const u16,
            *const c_void,
            u32,
        ) -> i32;
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        type StartEngineFn = unsafe extern "win64" fn(*mut c_void) -> i32;
        type DestroyVoiceFn = unsafe extern "win64" fn(*mut c_void);
        type StartVoiceFn = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
        type SubmitBufFn =
            unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32;
        type GetStateFn = unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32);

        // Ring holds only 2 quanta (960 frames); test submits 10 quanta (4,800 frames).
        let sink = Box::new(CaptureAudioSink::new(960));
        assert!(is_headless_audio_sink(sink.as_ref()));

        let mut engine_ptr: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(hle_xaudio2_create(&mut engine_ptr, 0, 1), 0);
        }
        assert!(!engine_ptr.is_null());

        let mut master: *mut c_void = ptr::null_mut();
        let mut src: *mut c_void = ptr::null_mut();
        let fmt = XAudio2WaveFormatEx {
            w_format_tag: 1,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 0,
        };
        let pcm = vec![0u8; 4_800 * 4];
        let buf = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: pcm.len() as u32,
            p_audio_data: pcm.as_ptr(),
            ..XAudio2Buffer::default()
        };

        unsafe {
            let xa2_vtbl = *(engine_ptr as *const *const usize);
            let create_src: CreateSourceFn = std::mem::transmute(*xa2_vtbl.add(5));
            let create_master: CreateMasterFn = std::mem::transmute(*xa2_vtbl.add(7));
            let start_engine: StartEngineFn = std::mem::transmute(*xa2_vtbl.add(8));
            assert_eq!(
                create_master(
                    engine_ptr,
                    &mut master,
                    2,
                    48_000,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                0
            );
            assert_eq!(
                create_src(
                    engine_ptr,
                    &mut src,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                ),
                0
            );
            let src_vtbl = *(src as *const *const usize);
            let submit_buf: SubmitBufFn = std::mem::transmute(*src_vtbl.add(21));
            let start_voice: StartVoiceFn = std::mem::transmute(*src_vtbl.add(19));
            assert_eq!(start_engine(engine_ptr), 0);
            assert_eq!(submit_buf(src, &buf, ptr::null()), 0);
            assert_eq!(start_voice(src, 0, XAUDIO2_COMMIT_NOW), 0);
        }

        let key = engine_ptr as usize;
        let inner = lookup_engine(key).expect("engine registered");
        let pump = LivePump {
            engine: Arc::downgrade(&inner),
            key,
            sink,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            pump.run(&|| stop_flag.load(Ordering::Acquire));
        });

        let mut drained = false;
        let mut state = XAudio2VoiceState::default();
        for _ in 0..80 {
            std::thread::sleep(Duration::from_millis(10));
            unsafe {
                let src_vtbl = *(src as *const *const usize);
                let get_state: GetStateFn = std::mem::transmute(*src_vtbl.add(25));
                get_state(src, &mut state, 0);
            }
            if state.buffers_queued == 0 && state.samples_played >= 4_800 {
                drained = true;
                break;
            }
        }
        stop.store(true, Ordering::Release);
        thread.join().expect("pump stopped cleanly");

        unsafe {
            let src_vtbl = *(src as *const *const usize);
            let destroy_src: DestroyVoiceFn = std::mem::transmute(*src_vtbl.add(18));
            destroy_src(src);
            let master_vtbl = *(master as *const *const usize);
            let destroy_master: DestroyVoiceFn = std::mem::transmute(*master_vtbl.add(18));
            destroy_master(master);
            let xa2_vtbl = *(engine_ptr as *const *const usize);
            let release: ReleaseFn = std::mem::transmute(*xa2_vtbl.add(2));
            assert_eq!(release(engine_ptr), 0);
        }
        let final_queued = state.buffers_queued;
        let final_samples = state.samples_played;
        assert!(
            drained,
            "headless pump must retire buffers past ring capacity (got queued={final_queued} samples={final_samples})"
        );
    }
}
