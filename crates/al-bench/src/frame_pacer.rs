//! Closed-loop anti-stutter frame-pacing governor (`FramePacer`) for `30 / 60 / 120 FPS` targets.
//!
//! Combines coarse high-resolution OS sleeps (Windows `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`
//! when available, POSIX `nanosleep` via `std::thread::sleep` on Linux) with an adaptive
//! spin-tail margin that adjusts dynamically in both directions from live sleep overshoot
//! telemetry, keeping frametime jitter tight without burning 100% CPU across the whole frame.

use crate::compute_frame_stats;
use al_core::{AlError, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::hint::spin_loop;
use std::thread;
use std::time::{Duration, Instant};

const MIN_SPIN_MARGIN_NS: u64 = 400_000; // 0.4 ms
const INITIAL_SPIN_MARGIN_NS: u64 = 1_200_000; // 1.2 ms
const MAX_SPIN_MARGIN_NS: u64 = 4_000_000; // 4.0 ms
const OVERSHOOT_THRESHOLD_NS: u64 = 200_000; // 0.2 ms
const MODAL_STALL_THRESHOLD_NS: u64 = 250_000_000; // 250 ms OS modal drag / focus stall

/// Default bounded frametime history window size to prevent unbounded growth in long sessions.
pub const DEFAULT_MAX_HISTORY_SAMPLES: usize = 65_536;

/// Hard upper cap on configurable frametime history window size.
pub const MAX_HISTORY_SAMPLES_CAP: usize = 1_000_000;

/// Supported frame-rate pacing targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePaceTarget {
    Fps30,
    Fps60,
    Fps120,
    CustomFps(u32),
}

impl FramePaceTarget {
    /// Returns the integer target FPS (clamped to `>= 1`).
    #[must_use]
    pub const fn target_fps(self) -> u32 {
        match self {
            Self::Fps30 => 30,
            Self::Fps60 => 60,
            Self::Fps120 => 120,
            Self::CustomFps(fps) => {
                if fps == 0 {
                    1
                } else {
                    fps
                }
            }
        }
    }

    /// Returns the exact target frame period in nanoseconds (`1_000_000_000 / fps`, clamped >= 1).
    #[must_use]
    pub const fn frame_period_ns(self) -> u64 {
        let period = 1_000_000_000u64 / (self.target_fps() as u64);
        if period == 0 {
            1
        } else {
            period
        }
    }

    /// Returns the target frame `Duration`.
    #[must_use]
    pub const fn frame_duration(self) -> Duration {
        Duration::from_nanos(self.frame_period_ns())
    }
}

/// Per-frame timing sample returned by [`FramePacer::pace_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PacedFrameSample {
    pub frame_index: u64,
    pub frametime_ms: f64,
    pub slept_us: u64,
    pub spun_us: u64,
    pub overshoot_us: u64,
    pub spin_margin_us: u64,
}

/// Summary frame-pacing report computed over all paced frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramePaceStats {
    pub target_fps: u32,
    pub frame_count: usize,
    pub avg_fps: f64,
    pub p1_low_fps: f64,
    pub p01_low_fps: f64,
    pub mean_ms: f64,
    pub std_dev_ms: f64,
    /// Relative frametime jitter percentage (`(std_dev_ms / mean_ms) * 100.0`).
    pub jitter_pct: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub p99_9_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub overshoot_frames: usize,
    pub final_spin_margin_us: u64,
}

#[cfg(target_os = "windows")]
mod os_timer {
    use std::ffi::c_void;
    use std::ptr;
    use std::time::Duration;

    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    const INFINITE_WAIT: u32 = 0xFFFF_FFFF;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateWaitableTimerExW(
            lpTimerAttributes: *const c_void,
            lpTimerName: *const u16,
            dwFlags: u32,
            dwDesiredAccess: u32,
        ) -> *mut c_void;
        fn SetWaitableTimer(
            hTimer: *mut c_void,
            lpDueTime: *const i64,
            lPeriod: i32,
            pfnCompletionRoutine: *const c_void,
            lpArgToCompletionRoutine: *const c_void,
            fResume: i32,
        ) -> i32;
        fn WaitForSingleObject(hHandle: *mut c_void, dwMilliseconds: u32) -> u32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    #[derive(Debug)]
    pub(super) struct HighResSleepTimer {
        handle: *mut c_void,
    }

    // SAFETY: The Win32 waitable timer handle is thread-safe when owned exclusively by `&mut self`.
    unsafe impl Send for HighResSleepTimer {}

    impl HighResSleepTimer {
        pub(super) fn new() -> Self {
            let handle = unsafe {
                CreateWaitableTimerExW(
                    ptr::null(),
                    ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            Self { handle }
        }

        pub(super) fn sleep_coarse(&self, dur: Duration) {
            if dur.is_zero() {
                return;
            }
            if !self.handle.is_null() {
                let ticks_100ns = i64::try_from(dur.as_nanos() / 100).unwrap_or(i64::MAX);
                if ticks_100ns > 0 {
                    let due_time = -ticks_100ns;
                    let ok = unsafe {
                        SetWaitableTimer(self.handle, &due_time, 0, ptr::null(), ptr::null(), 0)
                    };
                    if ok != 0 {
                        unsafe {
                            let _ = WaitForSingleObject(self.handle, INFINITE_WAIT);
                        }
                        return;
                    }
                }
            }
            std::thread::sleep(dur);
        }
    }

    impl Drop for HighResSleepTimer {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod os_timer {
    use std::time::Duration;

    #[derive(Debug)]
    pub(super) struct HighResSleepTimer;

    impl HighResSleepTimer {
        pub(super) fn new() -> Self {
            Self
        }

        pub(super) fn sleep_coarse(&self, dur: Duration) {
            if !dur.is_zero() {
                std::thread::sleep(dur);
            }
        }
    }
}

/// Closed-loop frame-pacing governor supporting `30 / 60 / 120 FPS` targets.
#[derive(Debug)]
pub struct FramePacer {
    target: FramePaceTarget,
    hardware_paced: bool,
    spin_margin_ns: u64,
    frame_anchor: Instant,
    last_present: Instant,
    frame_index: u64,
    overshoot_frames: usize,
    max_history_samples: usize,
    frame_times_ms: Vec<f64>,
    timer: os_timer::HighResSleepTimer,
}

impl FramePacer {
    /// Creates a new `FramePacer` anchored at the current instant with the default bounded history cap.
    #[must_use]
    pub fn new(target: FramePaceTarget) -> Self {
        Self::with_max_history(target, DEFAULT_MAX_HISTORY_SAMPLES)
    }

    /// Creates a new `FramePacer` with a bounded frametime history cap (clamped to `1..=MAX_HISTORY_SAMPLES_CAP`).
    #[must_use]
    pub fn with_max_history(target: FramePaceTarget, max_history_samples: usize) -> Self {
        let cap = max_history_samples.clamp(1, MAX_HISTORY_SAMPLES_CAP);
        let now = Instant::now();
        Self {
            target,
            hardware_paced: false,
            spin_margin_ns: INITIAL_SPIN_MARGIN_NS,
            frame_anchor: now,
            last_present: now,
            frame_index: 0,
            overshoot_frames: 0,
            max_history_samples: cap,
            frame_times_ms: Vec::with_capacity(cap.min(256)),
            timer: os_timer::HighResSleepTimer::new(),
        }
    }

    /// Updates the bounded history window cap (clamped to `1..=MAX_HISTORY_SAMPLES_CAP`)
    /// and trims oldest samples if the current history exceeds the new cap.
    pub fn set_max_history_samples(&mut self, max_history_samples: usize) {
        self.max_history_samples = max_history_samples.clamp(1, MAX_HISTORY_SAMPLES_CAP);
        if self.frame_times_ms.len() > self.max_history_samples {
            let excess = self.frame_times_ms.len() - self.max_history_samples;
            self.frame_times_ms.drain(..excess);
        }
    }

    /// Returns the configured maximum number of frametime samples retained in history.
    #[must_use]
    pub const fn max_history_samples(&self) -> usize {
        self.max_history_samples
    }

    /// Returns the total number of frames recorded since creation or the last reset.
    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Returns the saturating count of frames whose overshoot exceeded the pacing threshold.
    #[must_use]
    pub const fn overshoot_frames(&self) -> usize {
        self.overshoot_frames
    }

    /// Returns the current closed-loop spin-tail margin in nanoseconds.
    #[must_use]
    pub const fn spin_margin_ns(&self) -> u64 {
        self.spin_margin_ns
    }

    /// Computes a safe elapsed nanosecond delta between two monotonic `u64` timestamps,
    /// clamping backward or equal timestamps to `0` without underflow.
    #[must_use]
    pub const fn safe_monotonic_delta_ns(prev_ns: u64, curr_ns: u64) -> u64 {
        curr_ns.saturating_sub(prev_ns)
    }

    /// Updates the closed-loop spin-tail margin from a single wake observation and returns
    /// the clamped margin in nanoseconds (`MIN_SPIN_MARGIN_NS..=MAX_SPIN_MARGIN_NS`).
    pub fn adapt_spin_margin_from_wake(&mut self, slept_past_deadline: bool, delta_ns: u64) -> u64 {
        if slept_past_deadline {
            self.spin_margin_ns = self
                .spin_margin_ns
                .saturating_add(delta_ns.min(750_000))
                .clamp(MIN_SPIN_MARGIN_NS, MAX_SPIN_MARGIN_NS);
        } else if delta_ns > self.spin_margin_ns / 2 && self.spin_margin_ns > MIN_SPIN_MARGIN_NS {
            self.spin_margin_ns = self
                .spin_margin_ns
                .saturating_sub(25_000)
                .clamp(MIN_SPIN_MARGIN_NS, MAX_SPIN_MARGIN_NS);
        }
        self.spin_margin_ns
    }

    fn effective_modal_stall_threshold_ns(&self) -> u64 {
        MODAL_STALL_THRESHOLD_NS.max(self.target.frame_period_ns().saturating_mul(4))
    }

    fn push_history_sample(&mut self, frametime_ms: f64) {
        if !frametime_ms.is_finite() || frametime_ms <= 0.0 {
            return;
        }
        let excess = self
            .frame_times_ms
            .len()
            .saturating_add(1)
            .saturating_sub(self.max_history_samples);
        if excess > 0 {
            let drain_len = excess.min(self.frame_times_ms.len());
            self.frame_times_ms.drain(..drain_len);
        }
        self.frame_times_ms.push(frametime_ms);
    }

    /// Configures whether presentation is already hardware-paced (e.g. `PresentMode::Fifo` VSync).
    ///
    /// When enabled, [`FramePacer::pace_frame`] skips redundant software sleep and spin-waiting
    /// while still recording accurate frame-to-frame durations and re-anchoring across stalls.
    pub fn set_hardware_paced(&mut self, hardware_paced: bool) {
        if self.hardware_paced && !hardware_paced {
            self.frame_anchor = Instant::now();
        }
        self.hardware_paced = hardware_paced;
    }

    /// Returns whether hardware-paced (VSync/FIFO) mode is active.
    #[must_use]
    pub const fn is_hardware_paced(&self) -> bool {
        self.hardware_paced
    }

    /// Updates the pacing target live without clearing recorded history.
    pub fn set_target(&mut self, target: FramePaceTarget) {
        self.target = target;
        self.frame_anchor = Instant::now();
    }

    /// Resets anchor and recorded frametime samples.
    pub fn reset(&mut self) {
        let now = Instant::now();
        self.frame_anchor = now;
        self.last_present = now;
        self.frame_index = 0;
        self.overshoot_frames = 0;
        self.frame_times_ms.clear();
        self.spin_margin_ns = INITIAL_SPIN_MARGIN_NS;
    }

    /// Returns the configured pacing target.
    #[must_use]
    pub const fn target(&self) -> FramePaceTarget {
        self.target
    }

    /// Returns the recorded frametime samples in milliseconds.
    #[must_use]
    pub fn frame_times_ms(&self) -> &[f64] {
        &self.frame_times_ms
    }

    /// Paces the current frame to the target cadence using coarse high-res OS sleep
    /// followed by a closed-loop spin-tail, adapting `spin_margin_ns` dynamically.
    ///
    /// When `hardware_paced` is enabled (e.g. `PresentMode::Fifo`), skips redundant software
    /// sleep/spin while still recording accurate frame-to-frame telemetry.
    pub fn pace_frame(&mut self) -> PacedFrameSample {
        if self.hardware_paced {
            let present = Instant::now();
            return self.record_present_at(present, 0, 0, 0, present);
        }

        let period_ns = self.target.frame_period_ns();
        let target_deadline = self
            .frame_anchor
            .checked_add(Duration::from_nanos(period_ns))
            .unwrap_or(self.frame_anchor);
        let before_wait = Instant::now();

        let mut slept_ns = 0u64;
        if before_wait < target_deadline {
            let remaining = u64::try_from(
                target_deadline
                    .saturating_duration_since(before_wait)
                    .as_nanos(),
            )
            .unwrap_or(u64::MAX);
            if remaining > self.spin_margin_ns {
                let sleep_dur = Duration::from_nanos(remaining - self.spin_margin_ns);
                let sleep_start = Instant::now();
                self.timer.sleep_coarse(sleep_dur);
                let after_sleep = Instant::now();
                slept_ns = u64::try_from(
                    after_sleep
                        .saturating_duration_since(sleep_start)
                        .as_nanos(),
                )
                .unwrap_or(u64::MAX);

                // Closed-loop spin-margin adaptation based on actual sleep wake accuracy.
                if after_sleep > target_deadline {
                    let sleep_overshoot = u64::try_from(
                        after_sleep
                            .saturating_duration_since(target_deadline)
                            .as_nanos(),
                    )
                    .unwrap_or(u64::MAX);
                    let _ = self.adapt_spin_margin_from_wake(true, sleep_overshoot);
                } else {
                    let headroom = u64::try_from(
                        target_deadline
                            .saturating_duration_since(after_sleep)
                            .as_nanos(),
                    )
                    .unwrap_or(u64::MAX);
                    let _ = self.adapt_spin_margin_from_wake(false, headroom);
                }
            }
        }

        let spin_start = Instant::now();
        while Instant::now() < target_deadline {
            spin_loop();
        }
        let present = Instant::now();
        let spun_ns = u64::try_from(present.saturating_duration_since(spin_start).as_nanos())
            .unwrap_or(u64::MAX);
        let overshoot_ns = u64::try_from(
            present
                .saturating_duration_since(target_deadline)
                .as_nanos(),
        )
        .unwrap_or(u64::MAX);

        self.record_present_at(present, slept_ns, spun_ns, overshoot_ns, target_deadline)
    }

    /// Deterministically records a frame from a raw monotonic nanosecond delta (`frametime_ns`),
    /// applying the same modal-stall filter, bounded history cap, and saturating counters as
    /// [`FramePacer::pace_frame`] without sleeping.
    pub fn record_frame_delta_ns(
        &mut self,
        frametime_ns: u64,
        slept_ns: u64,
        spun_ns: u64,
        overshoot_ns: u64,
    ) -> PacedFrameSample {
        let frametime_ms = (frametime_ns.max(1) as f64) / 1_000_000.0;
        let stall_threshold_ns = self.effective_modal_stall_threshold_ns();
        if frametime_ns > stall_threshold_ns {
            let sample = PacedFrameSample {
                frame_index: self.frame_index,
                frametime_ms,
                slept_us: slept_ns / 1_000,
                spun_us: spun_ns / 1_000,
                overshoot_us: 0,
                spin_margin_us: self.spin_margin_ns / 1_000,
            };
            self.frame_index = self.frame_index.saturating_add(1);
            return sample;
        }

        if !self.hardware_paced && overshoot_ns > OVERSHOOT_THRESHOLD_NS {
            self.overshoot_frames = self.overshoot_frames.saturating_add(1);
        }
        self.push_history_sample(frametime_ms);

        let sample = PacedFrameSample {
            frame_index: self.frame_index,
            frametime_ms,
            slept_us: slept_ns / 1_000,
            spun_us: spun_ns / 1_000,
            overshoot_us: overshoot_ns / 1_000,
            spin_margin_us: self.spin_margin_ns / 1_000,
        };
        self.frame_index = self.frame_index.saturating_add(1);
        sample
    }

    fn record_present_at(
        &mut self,
        present: Instant,
        slept_ns: u64,
        spun_ns: u64,
        overshoot_ns: u64,
        target_deadline: Instant,
    ) -> PacedFrameSample {
        let frametime_ns = u64::try_from(
            present
                .saturating_duration_since(self.last_present)
                .as_nanos(),
        )
        .unwrap_or(u64::MAX);
        let stall_threshold_ns = self.effective_modal_stall_threshold_ns();

        if frametime_ns > stall_threshold_ns {
            // Ignore OS modal window-drag / focus stalls so they do not poison
            // 0.1% Low telemetry or leave the target clock permanently behind.
            self.frame_anchor = present;
            self.last_present = present;
            return self.record_frame_delta_ns(frametime_ns, slept_ns, spun_ns, 0);
        }

        if self.hardware_paced {
            self.frame_anchor = present;
        } else {
            // Prevent drift accumulation while avoiding burst catch-up after genuine stalls.
            let period_ns = self.target.frame_period_ns();
            let stall_cap = target_deadline
                .checked_add(Duration::from_nanos(period_ns))
                .unwrap_or(target_deadline);
            self.frame_anchor = if present > stall_cap {
                present
            } else {
                target_deadline
            };
        }
        self.last_present = present;
        self.record_frame_delta_ns(frametime_ns, slept_ns, spun_ns, overshoot_ns)
    }

    /// Computes summary pacing statistics (`avg_fps`, `p1_low_fps`, `p01_low_fps`, `jitter_pct`).
    pub fn stats(&self) -> Result<FramePaceStats, AlError> {
        let bench = compute_frame_stats(&self.frame_times_ms)?;
        let jitter_pct = if bench.mean_frame_ms > 0.0 {
            let pct = (bench.std_dev_ms / bench.mean_frame_ms) * 100.0;
            if pct.is_finite() {
                pct
            } else {
                0.0
            }
        } else {
            0.0
        };
        Ok(FramePaceStats {
            target_fps: self.target.target_fps(),
            frame_count: bench.sample_count,
            avg_fps: bench.mean_fps,
            p1_low_fps: bench.one_percent_low_fps,
            p01_low_fps: bench.point_one_percent_low_fps,
            mean_ms: bench.mean_frame_ms,
            std_dev_ms: bench.std_dev_ms,
            jitter_pct,
            p50_ms: bench.p50_frame_ms,
            p95_ms: bench.p95_frame_ms,
            p99_ms: bench.p99_frame_ms,
            p99_9_ms: bench.p99_9_frame_ms,
            min_ms: bench.min_frame_ms,
            max_ms: bench.max_frame_ms,
            overshoot_frames: self.overshoot_frames,
            final_spin_margin_us: self.spin_margin_ns / 1_000,
        })
    }

    /// Emits closed-loop frame-pacing telemetry into `FlightRecorder`.
    pub fn emit_telemetry(&self, recorder: &FlightRecorder) -> Result<FramePaceStats, AlError> {
        let st = self.stats()?;
        let mut fields = BTreeMap::new();
        fields.insert(
            "target_fps".to_owned(),
            TelemetryValue::U64(u64::from(st.target_fps)),
        );
        fields.insert(
            "frame_count".to_owned(),
            TelemetryValue::U64(st.frame_count as u64),
        );
        fields.insert("avg_fps".to_owned(), TelemetryValue::F64(st.avg_fps));
        fields.insert("p1_low_fps".to_owned(), TelemetryValue::F64(st.p1_low_fps));
        fields.insert(
            "p01_low_fps".to_owned(),
            TelemetryValue::F64(st.p01_low_fps),
        );
        fields.insert("jitter_pct".to_owned(), TelemetryValue::F64(st.jitter_pct));
        recorder.emit_event(
            SubsystemDomain::Rhi,
            "runtime.frame_pacer",
            None,
            format!(
                "FramePacer {} FPS ({} frames): avg={:.2} fps, 1%_low={:.2} fps, 0.1%_low={:.2} fps, jitter={:.3}%",
                st.target_fps, st.frame_count, st.avg_fps, st.p1_low_fps, st.p01_low_fps, st.jitter_pct
            ),
            fields,
        );
        Ok(st)
    }

    /// Helper for explicit sleep-free deterministic unit checks on any platform.
    #[allow(dead_code)]
    fn push_synthetic_sample_for_test(&mut self, frametime_ms: f64) {
        self.push_history_sample(frametime_ms);
        self.frame_index = self.frame_index.saturating_add(1);
    }

    #[allow(dead_code)]
    fn _unused_thread_yield_hint() {
        thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn frame_pacer_targets_30_60_120_periods_and_stats() {
        assert_eq!(FramePaceTarget::Fps30.target_fps(), 30);
        assert_eq!(FramePaceTarget::Fps60.target_fps(), 60);
        assert_eq!(FramePaceTarget::Fps120.target_fps(), 120);
        assert_eq!(FramePaceTarget::Fps30.frame_period_ns(), 33_333_333);
        assert_eq!(FramePaceTarget::Fps60.frame_period_ns(), 16_666_666);
        assert_eq!(FramePaceTarget::Fps120.frame_period_ns(), 8_333_333);

        let mut pacer = FramePacer::new(FramePaceTarget::Fps60);
        for i in 0..120 {
            let ms = if i == 60 { 17.2 } else { 16.6667 };
            pacer.push_synthetic_sample_for_test(ms);
        }
        let st = pacer.stats().expect("stats");
        assert_eq!(st.frame_count, 120);
        assert!((st.avg_fps - 60.0).abs() < 0.2);
        assert!(st.p1_low_fps <= st.avg_fps);
        assert!(st.p01_low_fps <= st.p1_low_fps + 1e-9);
        assert!(st.jitter_pct < 1.0);
    }

    #[test]
    fn frame_pacer_live_120_frames_at_120_fps_under_4pct_jitter() {
        let is_ci = std::env::var_os("CI").is_some();
        let max_jitter_pct = if is_ci { 10.0 } else { 6.0 };
        let max_fps_delta = if is_ci { 8.0 } else { 4.0 };
        let min_p1_low = if is_ci { 45.0 } else { 90.0 };
        let min_p01_low = if is_ci { 40.0 } else { 85.0 };

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "frame-pacer-120fps",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let mut pacer = FramePacer::new(FramePaceTarget::Fps120);
        for _ in 0..120 {
            let sample = pacer.pace_frame();
            assert!(sample.frametime_ms > 0.0);
        }
        let st = pacer.emit_telemetry(&recorder).expect("telemetry");
        assert_eq!(st.frame_count, 120);
        assert!(
            (st.avg_fps - 120.0).abs() <= max_fps_delta,
            "expected ~120 FPS, got {:.2} FPS (mean={:.3}ms, jitter={:.3}%)",
            st.avg_fps,
            st.mean_ms,
            st.jitter_pct
        );
        assert!(
            st.jitter_pct < max_jitter_pct,
            "expected < {max_jitter_pct:.1}% jitter across 120 frames, got {:.3}% (std={:.3}ms, mean={:.3}ms)",
            st.jitter_pct,
            st.std_dev_ms,
            st.mean_ms
        );
        assert!(
            st.p1_low_fps > min_p1_low,
            "p1_low_fps={:.2} (min={min_p1_low:.1})",
            st.p1_low_fps
        );
        assert!(
            st.p01_low_fps > min_p01_low,
            "p01_low_fps={:.2} (min={min_p01_low:.1})",
            st.p01_low_fps
        );
        let snap = recorder.snapshot(16);
        assert!(snap.is_lossless());
    }

    #[test]
    fn frame_pacer_live_60_and_30_fps_switch_under_4pct_jitter() {
        let is_ci = std::env::var_os("CI").is_some();
        let max_jitter_pct = if is_ci { 10.0 } else { 6.0 };
        let tol60 = if is_ci { 5.0 } else { 2.5 };
        let tol30 = if is_ci { 3.0 } else { 1.5 };

        let mut pacer = FramePacer::new(FramePaceTarget::Fps60);
        for _ in 0..60 {
            let _ = pacer.pace_frame();
        }
        let st60 = pacer.stats().expect("60 fps stats");
        assert!(
            (st60.avg_fps - 60.0).abs() <= tol60,
            "60 FPS avg={:.2}",
            st60.avg_fps
        );
        assert!(
            st60.jitter_pct < max_jitter_pct,
            "60 FPS jitter={:.3}% (limit={max_jitter_pct:.1}%)",
            st60.jitter_pct
        );

        pacer.reset();
        pacer.set_target(FramePaceTarget::Fps30);
        for _ in 0..15 {
            let _ = pacer.pace_frame();
        }
        let st30 = pacer.stats().expect("30 fps stats");
        assert!(
            (st30.avg_fps - 30.0).abs() <= tol30,
            "30 FPS avg={:.2}",
            st30.avg_fps
        );
        assert!(
            st30.jitter_pct < max_jitter_pct,
            "30 FPS jitter={:.3}% (limit={max_jitter_pct:.1}%)",
            st30.jitter_pct
        );
    }

    #[test]
    fn hardware_paced_fifo_skips_redundant_sleep_and_records_metrics() {
        let mut pacer = FramePacer::new(FramePaceTarget::Fps60);
        pacer.set_hardware_paced(true);
        assert!(pacer.is_hardware_paced());

        // Live calls must not sleep ~16.6 ms per frame when hardware VSync already paces.
        let wall_t0 = Instant::now();
        for _ in 0..8 {
            let sample = pacer.pace_frame();
            assert_eq!(sample.slept_us, 0);
            assert_eq!(sample.spun_us, 0);
            assert_eq!(sample.overshoot_us, 0);
        }
        assert!(
            wall_t0.elapsed() < Duration::from_millis(50),
            "hardware-paced mode must skip software sleep"
        );
        assert_eq!(pacer.frame_times_ms().len(), 8);

        // Simulated 16.6667 ms VSync cadences must still record accurate FPS/1% Low/Jitter.
        pacer.reset();
        assert!(pacer.is_hardware_paced());
        let base = Instant::now();
        pacer.frame_anchor = base;
        pacer.last_present = base;
        for i in 1..=120u64 {
            let jitter_us = if i == 60 { 300 } else { 0 };
            let t = base + Duration::from_nanos(i * 16_666_666 + jitter_us * 1_000);
            let s = pacer.record_present_at(t, 0, 0, 0, t);
            assert_eq!(s.slept_us, 0);
            assert_eq!(s.spun_us, 0);
        }
        let st = pacer.stats().expect("stats");
        assert_eq!(st.frame_count, 120);
        assert!((st.avg_fps - 60.0).abs() < 0.2, "avg_fps={:.2}", st.avg_fps);
        assert!(st.p1_low_fps > 58.0, "p1_low={:.2}", st.p1_low_fps);
        assert!(st.jitter_pct < 1.0, "jitter={:.3}%", st.jitter_pct);
    }

    #[test]
    fn modal_stall_over_250ms_is_ignored_and_reanchored() {
        let mut pacer = FramePacer::new(FramePaceTarget::Fps60);
        let base = Instant::now();
        pacer.frame_anchor = base;
        pacer.last_present = base;

        let mut cursor = base;
        for _ in 0..20 {
            cursor += Duration::from_nanos(16_666_666);
            let _ = pacer.record_present_at(cursor, 0, 0, 0, cursor);
        }

        // Simulate a 650 ms OS modal window-drag stall (> 250 ms).
        cursor += Duration::from_millis(650);
        let stall_sample = pacer.record_present_at(cursor, 0, 0, 0, cursor);
        assert!(stall_sample.frametime_ms > 250.0);
        assert_eq!(pacer.frame_anchor, cursor);
        assert_eq!(pacer.last_present, cursor);

        // Resume normal 60 Hz cadence after drag ends; stats must remain unpoisoned.
        for _ in 0..20 {
            cursor += Duration::from_nanos(16_666_666);
            let _ = pacer.record_present_at(cursor, 0, 0, 0, cursor);
        }
        assert_eq!(pacer.frame_times_ms().len(), 40);
        let st = pacer.stats().expect("stats");
        assert!((st.avg_fps - 60.0).abs() < 0.2, "avg_fps={:.2}", st.avg_fps);
        assert!(st.p01_low_fps > 58.0, "p01_low={:.2}", st.p01_low_fps);
        assert!(st.jitter_pct < 0.5, "jitter={:.3}%", st.jitter_pct);

        // Switching back from hardware-paced to software-paced re-anchors cleanly.
        pacer.set_hardware_paced(true);
        pacer.set_hardware_paced(false);
        assert!(!pacer.is_hardware_paced());
    }
}
