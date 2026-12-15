//! Integration test verifying the M1 synthetic FlightRecorder trace
//! passes lossless invariants (`rows_lost == 0`), `.pdata` AMD-ISA counts,
//! and OrviaKnowledge v0.1 export validation.

#[path = "../examples/m1_flight_telemetry.rs"]
mod m1_gen;

use rexs_bench::export_flight_bundle;

#[test]
fn synthetic_m1_flight_telemetry_is_lossless_and_schema_valid() {
    let rec = m1_gen::generate_m1_flight_recorder();
    let bundle = export_flight_bundle(&rec, 24).expect("valid bundle");

    assert_eq!(bundle.rows_lost, 0);
    assert!(bundle.event_count >= 12);
    assert!(bundle
        .summary_json
        .contains("\"source\": \"synthetic_unit_harness\""));
    assert!(bundle
        .summary_json
        .contains("\"amd_isa_rewritten_total\": 7"));
    assert!(bundle.summary_json.contains("\"ud_traps_unhandled\": 0"));
    assert!(bundle
        .orvia_knowledge_json
        .contains("\"schema_version\": \"0.1\""));
}
