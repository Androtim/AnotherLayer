use al_runtime::{benchmark_frame_arena_zero_alloc, FRAME_ARENA_SLOTS};

#[test]
fn runtime_frame_arena_5000_frame_zero_realloc_benchmark() {
    let report =
        benchmark_frame_arena_zero_alloc(5_000, 500).expect("runtime frame arena benchmark ok");
    assert_eq!(report.warmup_frames, FRAME_ARENA_SLOTS);
    assert_eq!(report.measured_frames, 5_000);
    assert_eq!(report.draws_per_frame, 500);
    assert_eq!(report.total_draws_encoded, 2_500_000);
    assert_eq!(report.reallocations_during_steady_state, 0);
    assert_eq!(
        report.heap_capacity_before_bytes,
        report.heap_capacity_after_bytes
    );
    assert!(report.encode_us_per_frame.is_finite());
    assert!(report.encode_us_per_frame > 0.0);
}
