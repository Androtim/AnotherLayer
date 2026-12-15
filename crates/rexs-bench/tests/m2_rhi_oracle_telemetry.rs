//! Integration test verifying the M2 Part 1 synthetic RHI, GPU VA, allocator,
//! and deterministic draw-oracle FlightRecorder trace (`rows_lost == 0`).

#[path = "../examples/m2_rhi_oracle_telemetry.rs"]
mod m2_gen;

use rexs_bench::export_flight_bundle;

#[test]
fn synthetic_m2_rhi_oracle_telemetry_is_lossless_and_deterministic() {
    let (rec, report) = m2_gen::generate_m2_flight_recorder();
    let bundle = export_flight_bundle(&rec, 32).expect("valid flight bundle");

    assert_eq!(bundle.rows_lost, 0);
    assert!(report.pool_savings_pct > 75.0);
    assert_eq!(report.small_tex_saved_bytes, 5_529_600);
    assert!(report.small_tex_hits >= 100);
    assert_eq!(report.placed_reuse_hits, 1);
    assert_eq!(report.readback_cap_hits, 1);
    assert_eq!(report.oracle_outputs.len(), 3);
    assert_eq!(report.oracle_outputs[0].fnv1a_64_hex, "0x0ad3189f66eda325");
    assert_eq!(
        report.oracle_outputs[0].sha256_hex,
        "a5522897f42c2ff0f212db6535a682d059b24b15aabe39f54feab9be6ca53648"
    );
    assert_eq!(report.oracle_outputs[1].fnv1a_64_hex, "0x5159e169e239cf55");
    assert_eq!(
        report.oracle_outputs[1].sha256_hex,
        "786bc64fc3fde35b92ad473640619867d2e946149a1bb020b0b1111fa076b1a1"
    );
    assert_eq!(report.oracle_outputs[2].fnv1a_64_hex, "0x2c754b824efe2b25");
    assert_eq!(
        report.oracle_outputs[2].sha256_hex,
        "90eba54c5248fb1542bc238bd3b755afa6564c6909c00c9541061e03f035f0ef"
    );

    assert!(bundle
        .summary_json
        .contains("\"source\": \"synthetic_unit_harness\""));
    assert!(bundle.summary_json.contains("\"va_dirty_flushes\": 1"));
    assert!(bundle.summary_json.contains("\"readback_cap_hits\": 1"));
    assert!(bundle
        .summary_json
        .contains("\"label\": \"oracle_clear_color\""));
    assert!(bundle
        .summary_json
        .contains("\"label\": \"oracle_gradient_triangle\""));
    assert!(bundle
        .summary_json
        .contains("\"label\": \"oracle_textured_quad\""));
    assert!(bundle
        .orvia_knowledge_json
        .contains("\"schema_version\": \"0.1\""));
}
