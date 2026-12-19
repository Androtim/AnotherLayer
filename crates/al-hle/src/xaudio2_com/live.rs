//! Live playback for guest `IXAudio2` engines: pulls 10 ms quanta from [`super::render_frames`]
//! and writes them to the OS audio sink, so buffers retire and callbacks fire at playback rate.
//!
//! The runtime owns the thread, because voice callbacks are guest code and need a guest TEB.
// Spec: https://learn.microsoft.com/en-us/windows/win32/xaudio2/xaudio2-callbacks

use super::{lookup_engine, render_frames, EngineInner, VoiceKind};
use crate::audio_wasapi::{open_default_audio_sink, AudioSink, WASAPI_SAMPLE_RATE_HZ};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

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

/// Hands a new engine to the host. Without an audio device the engine stays pull-only.
pub(super) fn start(engine: &Arc<EngineInner>, key: usize) {
    let Some(host) = HOST.get() else {
        return;
    };
    let sink = open_default_audio_sink();
    if sink.backend_name() == "capture_ring" {
        return;
    }
    host(LivePump {
        engine: Arc::downgrade(engine),
        key,
        sink,
    });
}

impl LivePump {
    /// Plays until the engine is released or `stop` returns true. The sink sets the pace.
    pub fn run(mut self, stop: &dyn Fn() -> bool) {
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
                // No mastering voice yet: play silence.
                None => {
                    out.clear();
                    out.resize((WASAPI_SAMPLE_RATE_HZ / 100) as usize * 2, 0.0);
                }
            }
            let mut written = 0;
            while written < out.len() && !stop() {
                match self.sink.write_stereo_f32(&out[written..]) {
                    Ok(0) => std::thread::sleep(Duration::from_millis(2)),
                    Ok(frames) => written += frames * 2,
                    Err(_) => {
                        // Device lost: keep retiring buffers so the guest runs on.
                        std::thread::sleep(Duration::from_millis(10));
                        break;
                    }
                }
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

/// Downmixes to stereo (centre and rear channels of 5.1 and up at -3 dB) and resamples linearly.
fn to_stereo_48k(mix: &[f32], channels: usize, rate: u32, out: &mut Vec<f32>) {
    const MINUS_3_DB: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let stereo: Vec<[f32; 2]> = mix
        .chunks_exact(channels.max(1))
        .map(|f| match f.len() {
            1 => [f[0], f[0]],
            2..=5 => [f[0], f[1]],
            _ => [
                f[0] + MINUS_3_DB * (f[2] + f[4]),
                f[1] + MINUS_3_DB * (f[2] + f[5]),
            ],
        })
        .collect();
    out.clear();
    if stereo.is_empty() {
        return;
    }
    let out_frames =
        (stereo.len() as u64 * u64::from(WASAPI_SAMPLE_RATE_HZ) / u64::from(rate)) as usize;
    let step = f64::from(rate) / f64::from(WASAPI_SAMPLE_RATE_HZ);
    for i in 0..out_frames {
        let pos = i as f64 * step;
        let a = (pos as usize).min(stereo.len() - 1);
        let b = (a + 1).min(stereo.len() - 1);
        let t = (pos - a as f64) as f32;
        out.push(stereo[a][0] + (stereo[b][0] - stereo[a][0]) * t);
        out.push(stereo[a][1] + (stereo[b][1] - stereo[a][1]) * t);
    }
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
}
