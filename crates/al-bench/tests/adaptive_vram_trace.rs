//! Integration test verifying the 120-tick synthetic adaptive VRAM scenario
//! reaches Elevated/Critical under external load and recovers smoothly to Nominal.

#[path = "../examples/adaptive_vram_trace.rs"]
mod trace_gen;

#[test]
fn synthetic_120_tick_dynamic_vram_trace_escalates_and_recovers() {
    let run = trace_gen::run_120_tick_scenario();
    assert_eq!(run.samples.len(), trace_gen::TOTAL_TICKS);

    let saw_elevated = run.samples.iter().any(|s| s.tier == "Elevated");
    let saw_critical = run.samples.iter().any(|s| s.tier == "Critical");
    assert!(saw_elevated, "controller should enter Elevated band");
    assert!(
        saw_critical,
        "controller should enter Critical band under burst"
    );

    let last = run.samples.last().expect("non-empty trace");
    assert_eq!(last.tier, "Nominal", "controller must recover to Nominal");
    assert_eq!(last.pressure_0_1, 0.0, "pressure_0_1 must recover to 0.0");
    assert!(
        (last.reported_budget_clamp_ratio - 1.0).abs() < 1e-6,
        "clamp ratio must recover to 1.0"
    );
    assert!(
        run.recovery_tick.is_some(),
        "expected recovery tick after external load exits"
    );

    assert_eq!(run.stats.sample_count, 120);
    assert!(run.stats.p99_frame_ms >= run.stats.p95_frame_ms);

    let json = trace_gen::serialize_trace_json(&run);
    assert!(json.contains("\"source\": \"synthetic_unit_harness\""));
}
