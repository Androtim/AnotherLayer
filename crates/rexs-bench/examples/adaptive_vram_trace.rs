//! Generates `progress/traces/m0-adaptive-vram-trace.json` from a deterministic 120-tick
//! synthetic unit-harness simulation of `rexs_rhi::AdaptiveVramController` and `rexs_bench::compute_frame_stats`.

use rexs_bench::{compute_frame_stats, FrameStats};
use rexs_rhi::{AdaptiveBudgetConfig, AdaptiveVramController, MemoryBudgetSnapshot, PressureLevel};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

pub const TOTAL_TICKS: usize = 120;
pub const BUDGET_MIB: f64 = 7680.0;
const MIB_BYTES: f64 = 1024.0 * 1024.0;

pub struct TraceSample {
    pub tick: usize,
    pub time_ms: f64,
    pub frame_ms: f64,
    pub budget_mib: f64,
    pub rexs_workload_mib: f64,
    pub external_load_mib: f64,
    pub used_mib: f64,
    pub headroom_mib: f64,
    pub raw_utilization: f64,
    pub smoothed_utilization: f64,
    pub pressure_0_1: f64,
    pub reported_budget_clamp_ratio: f64,
    pub tier: &'static str,
}

pub struct TraceRun {
    pub samples: Vec<TraceSample>,
    pub stats: FrameStats,
    pub peak_used_mib: f64,
    pub peak_external_mib: f64,
    pub peak_pressure: f64,
    pub min_headroom_mib: f64,
    pub recovery_tick: Option<usize>,
}

fn pressure_label(level: PressureLevel) -> &'static str {
    match level {
        PressureLevel::Nominal => "Nominal",
        PressureLevel::Elevated => "Elevated",
        PressureLevel::Critical => "Critical",
    }
}

fn external_load_profile_mib(tick: usize) -> f64 {
    match tick {
        0..=19 => 0.0,
        20..=27 => {
            let t = (tick - 19) as f64 / 8.0;
            1638.0 * t
        }
        28..=37 => {
            // Brief burst on top of the 1638 MiB (1.6 GiB) external video/app allocation.
            let phase = (tick - 28) as f64 / 9.0;
            1638.0 + 620.0 * (phase * std::f64::consts::PI).sin()
        }
        38..=71 => {
            // Sustained 1.6 GiB external load with small +/- 32 MiB jitter to verify zero cliff chatter.
            let jitter = ((tick as f64) * 0.7).sin() * 32.0;
            1638.0 + jitter
        }
        72..=77 => {
            let t = 1.0 - ((tick - 71) as f64 / 6.0);
            (1638.0 * t).max(0.0)
        }
        _ => 0.0,
    }
}

pub fn run_120_tick_scenario() -> TraceRun {
    let mut controller =
        AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("valid default config");

    let resident_core_mib = 3350.0_f64;
    let streaming_pool_base_mib = 2100.0_f64;
    let mut current_rexs_mib = resident_core_mib + streaming_pool_base_mib;
    let mut clamp_ratio = 1.0_f64;
    let mut time_ms = 0.0_f64;

    let mut samples = Vec::with_capacity(TOTAL_TICKS);
    let mut frame_times_ms = Vec::with_capacity(TOTAL_TICKS);

    for tick in 0..TOTAL_TICKS {
        // Closed-loop streaming pool target responds smoothly to clamp_ratio.
        let target_rexs_mib = resident_core_mib + streaming_pool_base_mib * clamp_ratio;
        current_rexs_mib += (target_rexs_mib - current_rexs_mib) * 0.18;

        let external_mib = external_load_profile_mib(tick);
        let used_mib = current_rexs_mib + external_mib;

        let snapshot = MemoryBudgetSnapshot {
            used_bytes: (used_mib * MIB_BYTES).round() as u64,
            budget_bytes: (BUDGET_MIB * MIB_BYTES).round() as u64,
            external_process_bytes: (external_mib * MIB_BYTES).round() as u64,
            timestamp_ns: (tick as u64) * 16_666_667,
        };

        let actuators = controller.update(&snapshot).expect("valid budget snapshot");
        clamp_ratio = f64::from(actuators.reported_budget_clamp_ratio);

        // Synthetic harness step timing (explicitly not real GPU or live workload frametime).
        let synthetic_step_ms = 8.20
            + f64::from(actuators.throttle_factor) * 1.40
            + ((tick as f64) * 0.45).sin() * 0.15;
        time_ms += synthetic_step_ms;
        frame_times_ms.push(synthetic_step_ms);

        let headroom_mib = (BUDGET_MIB - used_mib).max(0.0);
        samples.push(TraceSample {
            tick,
            time_ms,
            frame_ms: synthetic_step_ms,
            budget_mib: BUDGET_MIB,
            rexs_workload_mib: current_rexs_mib,
            external_load_mib: external_mib,
            used_mib,
            headroom_mib,
            raw_utilization: f64::from(snapshot.utilization_ratio()),
            smoothed_utilization: f64::from(actuators.smoothed_utilization),
            pressure_0_1: f64::from(actuators.throttle_factor),
            reported_budget_clamp_ratio: clamp_ratio,
            tier: pressure_label(actuators.pressure_level),
        });
    }

    let stats = compute_frame_stats(&frame_times_ms).expect("valid synthetic step timings");
    let peak_used_mib = samples.iter().map(|s| s.used_mib).fold(0.0_f64, f64::max);
    let peak_external_mib = samples
        .iter()
        .map(|s| s.external_load_mib)
        .fold(0.0_f64, f64::max);
    let peak_pressure = samples
        .iter()
        .map(|s| s.pressure_0_1)
        .fold(0.0_f64, f64::max);
    let min_headroom_mib = samples
        .iter()
        .map(|s| s.headroom_mib)
        .fold(f64::INFINITY, f64::min);
    let recovery_tick = samples
        .iter()
        .skip(72)
        .find(|s| s.tier == "Nominal" && s.pressure_0_1 == 0.0)
        .map(|s| s.tick);

    TraceRun {
        samples,
        stats,
        peak_used_mib,
        peak_external_mib,
        peak_pressure,
        min_headroom_mib,
        recovery_tick,
    }
}

pub fn serialize_trace_json(run: &TraceRun) -> String {
    let mut json = String::with_capacity(32_768);
    json.push_str("{\n");
    let _ = writeln!(json, "  \"schema_version\": 1,");
    let _ = writeln!(json, "  \"trace_id\": \"m0-adaptive-vram-trace\",");
    let _ = writeln!(json, "  \"source\": \"synthetic_unit_harness\",");
    let _ = writeln!(json, "  \"source_label\": \"Synthetic Harness (M0/M1)\",");
    let _ = writeln!(
        json,
        "  \"disclaimer\": \"Synthetic unit-harness trace generated by rexs-rhi AdaptiveVramController + rexs-bench FrameStats. Not real hardware or live runtime benchmarks.\","
    );
    let _ = writeln!(
        json,
        "  \"generator\": \"cargo run -p rexs-bench --example adaptive_vram_trace\","
    );
    let _ = writeln!(json, "  \"ticks\": {TOTAL_TICKS},");
    let _ = writeln!(json, "  \"units\": {{");
    let _ = writeln!(json, "    \"memory\": \"MiB\",");
    let _ = writeln!(json, "    \"time\": \"ms\",");
    let _ = writeln!(json, "    \"pressure\": \"pressure_0_1\",");
    let _ = writeln!(json, "    \"band\": \"tier\"");
    let _ = writeln!(json, "  }},");
    let _ = writeln!(json, "  \"summary\": {{");
    let _ = writeln!(json, "    \"simulated_budget_mib\": {BUDGET_MIB:.1},");
    let _ = writeln!(json, "    \"peak_vram_mib\": {:.2},", run.peak_used_mib);
    let _ = writeln!(
        json,
        "    \"peak_external_load_mib\": {:.2},",
        run.peak_external_mib
    );
    let _ = writeln!(
        json,
        "    \"min_headroom_mib\": {:.2},",
        run.min_headroom_mib
    );
    let _ = writeln!(json, "    \"peak_pressure_0_1\": {:.4},", run.peak_pressure);
    match run.recovery_tick {
        Some(t) => {
            let _ = writeln!(json, "    \"recovery_tick\": {t},");
        }
        None => {
            let _ = writeln!(json, "    \"recovery_tick\": null,");
        }
    }
    let _ = writeln!(
        json,
        "    \"synthetic_step_mean_ms\": {:.4},",
        run.stats.mean_frame_ms
    );
    let _ = writeln!(
        json,
        "    \"synthetic_step_p95_ms\": {:.4},",
        run.stats.p95_frame_ms
    );
    let _ = writeln!(
        json,
        "    \"synthetic_step_p99_ms\": {:.4}",
        run.stats.p99_frame_ms
    );
    let _ = writeln!(json, "  }},");

    // Metrics aligned with OrviaKnowledge knowledge-record.schema.json (metrics[])
    let _ = writeln!(json, "  \"orvia_knowledge_metrics\": [");
    let _ = writeln!(
        json,
        "    {{ \"name\": \"peak_vram_mib\", \"unit\": \"MiB\", \"value\": {:.2}, \"scope\": \"synthetic_unit_harness\" }},",
        run.peak_used_mib
    );
    let _ = writeln!(
        json,
        "    {{ \"name\": \"min_headroom_mib\", \"unit\": \"MiB\", \"value\": {:.2}, \"scope\": \"synthetic_unit_harness\" }},",
        run.min_headroom_mib
    );
    let _ = writeln!(
        json,
        "    {{ \"name\": \"peak_pressure_0_1\", \"unit\": \"pressure_0_1\", \"value\": {:.4}, \"scope\": \"synthetic_unit_harness\" }},",
        run.peak_pressure
    );
    let _ = writeln!(
        json,
        "    {{ \"name\": \"p95_frametime_ms\", \"unit\": \"ms\", \"value\": {:.4}, \"scope\": \"synthetic_unit_harness\" }},",
        run.stats.p95_frame_ms
    );
    let _ = writeln!(
        json,
        "    {{ \"name\": \"p99_frametime_ms\", \"unit\": \"ms\", \"value\": {:.4}, \"scope\": \"synthetic_unit_harness\" }}",
        run.stats.p99_frame_ms
    );
    let _ = writeln!(json, "  ],");

    let _ = writeln!(json, "  \"samples\": [");
    for (idx, s) in run.samples.iter().enumerate() {
        let comma = if idx + 1 < run.samples.len() { "," } else { "" };
        let _ = writeln!(
            json,
            "    {{\"tick\":{},\"time_ms\":{:.2},\"frame_ms\":{:.3},\"budget_mib\":{:.1},\"rexs_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"tier\":\"{}\"}}{}",
            s.tick,
            s.time_ms,
            s.frame_ms,
            s.budget_mib,
            s.rexs_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.tier,
            comma
        );
    }
    json.push_str("  ]\n");
    json.push_str("}\n");
    json
}

#[allow(dead_code)]
fn main() {
    let out_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("progress/traces/m0-adaptive-vram-trace.json"));

    let run = run_120_tick_scenario();
    let json = serialize_trace_json(&run);

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create trace parent directory");
    }
    fs::write(&out_path, json).expect("write trace json");
    println!(
        "Generated {} ({TOTAL_TICKS} ticks, peak_used={:.1} MiB, peak_pressure={:.3}, recovery_tick={:?})",
        out_path.display(),
        run.peak_used_mib,
        run.peak_pressure,
        run.recovery_tick
    );
}
