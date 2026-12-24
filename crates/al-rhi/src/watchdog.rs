//! Rolling memory-growth & VRAM leak watchdog (`crates/al-rhi/src/watchdog.rs`).
//!
//! Tracks rolling VRAM, RAM working set, active allocations, and reuse cache size over time,
//! computes ordinary least-squares (OLS) drift slope in `MiB/min` across steady-state windows,
//! and emits `MemoryLeakAlert` (`memory.leak_alert`) into `FlightRecorder` if steady-state VRAM
//! climbs unexpectedly across consecutive intervals.

use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, VecDeque};

const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
const MS_PER_MINUTE: f64 = 60_000.0;

/// Single point-in-time memory telemetry sample ingested by `MemoryGrowthWatchdog`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemorySample {
    /// Monotonic sample timestamp in milliseconds.
    pub timestamp_ms: f64,
    /// Total device-local / process VRAM currently used (bytes).
    pub vram_used_bytes: u64,
    /// Active VRAM budget reported by `VK_EXT_memory_budget` / DXGI (bytes).
    pub vram_budget_bytes: u64,
    /// Host RAM working set / resident bytes.
    pub ram_working_set_bytes: u64,
    /// Count of live GPU/engine resource allocations.
    pub active_allocations: u64,
    /// Current bytes held in the placed-resource reuse cache.
    pub reuse_cache_bytes: u64,
}

/// Configuration for `MemoryGrowthWatchdog`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WatchdogConfig {
    /// Maximum samples retained in the rolling steady-state regression window.
    pub window_capacity: usize,
    /// Minimum samples required before evaluating drift slope.
    pub min_samples: usize,
    /// OLS drift slope threshold (`MiB/min`) above which steady-state climb is flagged.
    pub leak_slope_threshold_mib_per_min: f64,
    /// Minimum cumulative net VRAM growth (`MiB`) within the window before alerting.
    pub min_net_growth_mib: f64,
    /// Number of consecutive climbing intervals required to emit `LeakDetected`.
    pub required_consecutive_intervals: u32,
    /// Positive single-interval jump (`MiB`) treated as an external app launch / workload load step.
    pub max_steady_step_jump_mib: f64,
    /// Negative single-interval drop (`MiB`) treated as an external free / cache trim.
    pub min_free_reset_drop_mib: f64,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            window_capacity: 32,
            min_samples: 6,
            leak_slope_threshold_mib_per_min: 1.0,
            min_net_growth_mib: 12.0,
            required_consecutive_intervals: 4,
            max_steady_step_jump_mib: 64.0,
            min_free_reset_drop_mib: 16.0,
        }
    }
}

impl WatchdogConfig {
    /// Validates watchdog thresholds.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.window_capacity < 4
            || self.window_capacity > 1_000_000
            || self.min_samples < 3
            || self.min_samples > self.window_capacity
        {
            return Err(AlError::invalid_input(
                "rhi::watchdog",
                "window_capacity must be in [min_samples..=1_000_000] with min_samples >= 3",
            ));
        }
        if !self.leak_slope_threshold_mib_per_min.is_finite()
            || self.leak_slope_threshold_mib_per_min <= 0.0
            || !self.min_net_growth_mib.is_finite()
            || self.min_net_growth_mib < 0.0
            || !self.max_steady_step_jump_mib.is_finite()
            || self.max_steady_step_jump_mib < 0.0
            || !self.min_free_reset_drop_mib.is_finite()
            || self.min_free_reset_drop_mib < 0.0
            || self.required_consecutive_intervals == 0
        {
            return Err(AlError::invalid_input(
                "rhi::watchdog",
                "thresholds must be finite/non-negative and slope/consecutive intervals must be positive",
            ));
        }
        Ok(())
    }
}

/// Watchdog health verdict after evaluating a `MemorySample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogVerdict {
    Healthy,
    LeakDetected,
}

impl WatchdogVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "Healthy",
            Self::LeakDetected => "LeakDetected",
        }
    }
}

/// Evaluation snapshot returned on every `MemoryGrowthWatchdog::record_sample` call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WatchdogStatus {
    pub verdict: WatchdogVerdict,
    pub slope_mib_per_min: f64,
    pub net_growth_mib: f64,
    pub ram_slope_mib_per_min: f64,
    pub consecutive_climbing_intervals: u32,
    pub total_samples: u64,
    pub alerts_emitted: u64,
    pub latest_vram_mib: f64,
    pub latest_ram_mib: f64,
    pub latest_active_allocations: u64,
    pub latest_reuse_cache_mib: f64,
}

/// Rolling memory-growth watchdog using OLS drift regression over steady-state windows.
#[derive(Debug, Clone)]
pub struct MemoryGrowthWatchdog {
    config: WatchdogConfig,
    window: VecDeque<MemorySample>,
    last_sample: Option<MemorySample>,
    consecutive_climbing: u32,
    total_samples: u64,
    alerts_emitted: u64,
    last_status: WatchdogStatus,
}

impl MemoryGrowthWatchdog {
    /// Constructs a validated `MemoryGrowthWatchdog`.
    pub fn new(config: WatchdogConfig) -> Result<Self, AlError> {
        config.validate()?;
        Ok(Self {
            config,
            window: VecDeque::with_capacity(config.window_capacity),
            last_sample: None,
            consecutive_climbing: 0,
            total_samples: 0,
            alerts_emitted: 0,
            last_status: WatchdogStatus {
                verdict: WatchdogVerdict::Healthy,
                slope_mib_per_min: 0.0,
                net_growth_mib: 0.0,
                ram_slope_mib_per_min: 0.0,
                consecutive_climbing_intervals: 0,
                total_samples: 0,
                alerts_emitted: 0,
                latest_vram_mib: 0.0,
                latest_ram_mib: 0.0,
                latest_active_allocations: 0,
                latest_reuse_cache_mib: 0.0,
            },
        })
    }

    /// Returns the most recent `WatchdogStatus`.
    #[must_use]
    pub const fn status(&self) -> WatchdogStatus {
        self.last_status
    }

    /// Returns total `MemoryLeakAlert` events emitted during this session.
    #[must_use]
    pub const fn alerts_emitted(&self) -> u64 {
        self.alerts_emitted
    }

    /// Ingests a memory telemetry sample, updates the rolling steady-state OLS drift slope,
    /// and emits a `MemoryLeakAlert` into `FlightRecorder` if a steady-state leak is detected.
    pub fn record_sample(
        &mut self,
        sample: MemorySample,
        recorder: Option<&FlightRecorder>,
    ) -> Result<WatchdogStatus, AlError> {
        if !sample.timestamp_ms.is_finite() || sample.timestamp_ms < 0.0 {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "rhi::watchdog",
                "timestamp_ms must be finite and non-negative",
            ));
        }

        // Distinguish sudden external-app memory spikes / releases from steady-state leaks.
        if let Some(prev) = self.last_sample {
            if sample.timestamp_ms < prev.timestamp_ms {
                return Err(AlError::new(
                    ErrorKind::InvalidInput,
                    "rhi::watchdog",
                    "sample timestamp_ms must be monotonically non-decreasing",
                ));
            }
            let delta_mib =
                (sample.vram_used_bytes as f64 - prev.vram_used_bytes as f64) / BYTES_PER_MIB;
            if delta_mib > self.config.max_steady_step_jump_mib
                || delta_mib < -self.config.min_free_reset_drop_mib
            {
                self.window.clear();
                self.consecutive_climbing = 0;
            }
        }

        self.total_samples = self.total_samples.saturating_add(1);

        if self.window.len() == self.config.window_capacity {
            self.window.pop_front();
        }
        self.window.push_back(sample);

        let vram_slope = ols_slope_mib_per_min(&self.window, |s| s.vram_used_bytes);
        let ram_slope = ols_slope_mib_per_min(&self.window, |s| s.ram_working_set_bytes);
        let net_growth_mib = match (self.window.front(), self.window.back()) {
            (Some(first), Some(last)) => {
                (last.vram_used_bytes as f64 - first.vram_used_bytes as f64) / BYTES_PER_MIB
            }
            _ => 0.0,
        };

        let is_step_climbing = self
            .last_sample
            .is_some_and(|prev| sample.vram_used_bytes > prev.vram_used_bytes);

        if self.window.len() >= self.config.min_samples
            && vram_slope > self.config.leak_slope_threshold_mib_per_min
            && net_growth_mib >= self.config.min_net_growth_mib
            && is_step_climbing
        {
            self.consecutive_climbing = self.consecutive_climbing.saturating_add(1);
        } else if !is_step_climbing || vram_slope <= self.config.leak_slope_threshold_mib_per_min {
            self.consecutive_climbing = 0;
        }

        self.last_sample = Some(sample);

        let verdict = if self.consecutive_climbing >= self.config.required_consecutive_intervals {
            WatchdogVerdict::LeakDetected
        } else {
            WatchdogVerdict::Healthy
        };

        if verdict == WatchdogVerdict::LeakDetected {
            self.alerts_emitted = self.alerts_emitted.saturating_add(1);
            if let Some(rec) = recorder {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "alert_type".to_owned(),
                    TelemetryValue::Str("MemoryLeakAlert".to_owned()),
                );
                fields.insert(
                    "slope_mib_per_min".to_owned(),
                    TelemetryValue::F64(vram_slope),
                );
                fields.insert(
                    "net_growth_mib".to_owned(),
                    TelemetryValue::F64(net_growth_mib),
                );
                fields.insert(
                    "ram_slope_mib_per_min".to_owned(),
                    TelemetryValue::F64(ram_slope),
                );
                fields.insert(
                    "vram_used_bytes".to_owned(),
                    TelemetryValue::U64(sample.vram_used_bytes),
                );
                fields.insert(
                    "ram_working_set_bytes".to_owned(),
                    TelemetryValue::U64(sample.ram_working_set_bytes),
                );
                fields.insert(
                    "active_allocations".to_owned(),
                    TelemetryValue::U64(sample.active_allocations),
                );
                fields.insert(
                    "reuse_cache_bytes".to_owned(),
                    TelemetryValue::U64(sample.reuse_cache_bytes),
                );
                fields.insert(
                    "consecutive_intervals".to_owned(),
                    TelemetryValue::U64(u64::from(self.consecutive_climbing)),
                );
                rec.emit_event(
                    SubsystemDomain::Memory,
                    "memory.leak_alert",
                    None,
                    format!(
                        "MemoryLeakAlert: steady-state VRAM climbing at +{vram_slope:.2} MiB/min (+{net_growth_mib:.1} MiB over {} samples, allocs={})",
                        self.window.len(),
                        sample.active_allocations
                    ),
                    fields,
                );
            }
        }

        let status = WatchdogStatus {
            verdict,
            slope_mib_per_min: vram_slope,
            net_growth_mib,
            ram_slope_mib_per_min: ram_slope,
            consecutive_climbing_intervals: self.consecutive_climbing,
            total_samples: self.total_samples,
            alerts_emitted: self.alerts_emitted,
            latest_vram_mib: sample.vram_used_bytes as f64 / BYTES_PER_MIB,
            latest_ram_mib: sample.ram_working_set_bytes as f64 / BYTES_PER_MIB,
            latest_active_allocations: sample.active_allocations,
            latest_reuse_cache_mib: sample.reuse_cache_bytes as f64 / BYTES_PER_MIB,
        };
        self.last_status = status;
        Ok(status)
    }
}

fn ols_slope_mib_per_min<F>(samples: &VecDeque<MemorySample>, bytes_fn: F) -> f64
where
    F: Fn(&MemorySample) -> u64,
{
    if samples.len() < 2 {
        return 0.0;
    }
    let n = samples.len() as f64;
    let t0 = samples.front().map_or(0.0, |s| s.timestamp_ms);
    let mut sum_t = 0.0;
    let mut sum_y = 0.0;
    for s in samples {
        sum_t += (s.timestamp_ms - t0) / MS_PER_MINUTE;
        sum_y += bytes_fn(s) as f64 / BYTES_PER_MIB;
    }
    let mean_t = sum_t / n;
    let mean_y = sum_y / n;

    let mut num = 0.0;
    let mut den = 0.0;
    for s in samples {
        let dt = ((s.timestamp_ms - t0) / MS_PER_MINUTE) - mean_t;
        let dy = (bytes_fn(s) as f64 / BYTES_PER_MIB) - mean_y;
        num += dt * dy;
        den += dt * dt;
    }
    if !den.is_finite() || den <= 1e-12 || !num.is_finite() {
        0.0
    } else {
        let slope = num / den;
        if slope.is_finite() {
            slope
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    const MIB: u64 = 1024 * 1024;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "watchdog-unit",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn mk_sample(ts_ms: f64, vram_mib: u64, ram_mib: u64, allocs: u64) -> MemorySample {
        MemorySample {
            timestamp_ms: ts_ms,
            vram_used_bytes: vram_mib * MIB,
            vram_budget_bytes: 7181 * MIB,
            ram_working_set_bytes: ram_mib * MIB,
            active_allocations: allocs,
            reuse_cache_bytes: 32 * MIB,
        }
    }

    #[test]
    fn flat_workload_remains_healthy_near_zero_slope() {
        let rec = test_recorder();
        let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig::default()).unwrap();

        for i in 0..30u64 {
            // Minor +/- 2 MiB periodic variation around 2048 MiB
            let jitter = if i % 2 == 0 { 2 } else { 0 };
            let st = wd
                .record_sample(
                    mk_sample((i as f64) * 10_000.0, 2048 + jitter, 1024, 320),
                    Some(&rec),
                )
                .unwrap();
            assert_eq!(st.verdict, WatchdogVerdict::Healthy);
        }

        let final_st = wd.status();
        assert!(final_st.slope_mib_per_min.abs() < 0.2);
        assert_eq!(wd.alerts_emitted(), 0);
        let snap = rec.snapshot(64);
        assert!(snap
            .recent_events
            .iter()
            .all(|e| e.kind != "memory.leak_alert"));
    }

    #[test]
    fn synthetic_5mib_per_interval_leak_triggers_flight_recorder_alert() {
        let rec = test_recorder();
        let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig::default()).unwrap();

        let mut last = wd.status();
        for i in 0..16u64 {
            last = wd
                .record_sample(
                    mk_sample((i as f64) * 15_000.0, 2048 + i * 5, 1024 + i, 300 + i),
                    Some(&rec),
                )
                .unwrap();
        }

        assert_eq!(last.verdict, WatchdogVerdict::LeakDetected);
        assert!((last.slope_mib_per_min - 20.0).abs() < 0.1);
        assert!(wd.alerts_emitted() >= 1);

        let snap = rec.snapshot(64);
        assert_eq!(snap.rows_lost, 0);
        assert!(snap
            .recent_events
            .iter()
            .any(|e| { e.kind == "memory.leak_alert" && e.message.contains("MemoryLeakAlert") }));
    }

    #[test]
    fn temporary_external_app_spike_that_frees_is_not_false_positive() {
        let rec = test_recorder();
        let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig::default()).unwrap();

        // Phase 1: steady baseline (~2200 MiB)
        for i in 0..10u64 {
            let st = wd
                .record_sample(mk_sample((i as f64) * 5_000.0, 2200, 900, 200), Some(&rec))
                .unwrap();
            assert_eq!(st.verdict, WatchdogVerdict::Healthy);
        }

        // Phase 2: external app opens (+1800 MiB over 3 steps, holds flat, then closes back to 2200 MiB)
        let spike_mib = [
            2800, 3400, 4000, 4000, 4000, 4000, 4000, 4000, 2200, 2200, 2200, 2200,
        ];
        for (offset, vram) in spike_mib.iter().enumerate() {
            let i = 10 + offset as u64;
            let st = wd
                .record_sample(mk_sample((i as f64) * 5_000.0, *vram, 900, 200), Some(&rec))
                .unwrap();
            assert_eq!(
                st.verdict,
                WatchdogVerdict::Healthy,
                "temporary external spike at step {i} must not false-positive"
            );
        }

        assert_eq!(wd.alerts_emitted(), 0);
        assert!(wd.status().slope_mib_per_min.abs() < 0.05);
    }
}
