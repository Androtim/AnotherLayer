#![forbid(unsafe_code)]
//! Entry #727: Targeted edge-case regression tests and a deterministic 1,000-case fuzz harness
//! for `al-bench` statistics, percentile math, ABBA comparison, frame pacer, and JSON export.

use al_bench::{
    assert_valid_orvia_knowledge_json, compute_frame_stats, evaluate_abba_pairs,
    exact_median_and_quartiles, AbbaConfig, AbbaPairObservation, BenchmarkReport, FramePaceTarget,
    FramePacer,
};

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_adversarial_sample(&mut self) -> f64 {
        match self.next_usize(14) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => -16.667,
            6 => f64::MIN_POSITIVE,
            7 => 1e-320,
            8 => f64::MAX,
            9 => f64::MIN,
            10 => 1e306,
            11 => 1e-6,
            12 => 16.666_667,
            _ => 0.1 + ((self.next_u64() % 200_000) as f64) * 0.001,
        }
    }
}

#[test]
fn entry727_bench_targeted_edge_fixes() {
    // 1. All-f64::MAX samples produce ~5.56e-306 FPS (still finite and > 0.0 in IEEE 754 f64)
    //    and BenchmarkReport::from_frame_times -> to_json -> from_json round-trips cleanly.
    let max_stats = compute_frame_stats(&[f64::MAX]).expect("f64::MAX yields finite > 0 FPS");
    assert!(max_stats.mean_fps.is_finite() && max_stats.mean_fps > 0.0);
    let max_rep = BenchmarkReport::from_frame_times(
        "huge-ms",
        "rig",
        "cpu",
        1280,
        720,
        false,
        0,
        0.0,
        &[f64::MAX, f64::MAX],
    )
    .expect("f64::MAX report succeeds");
    let max_json = max_rep.to_json();
    assert!(!max_json.contains("NaN") && !max_json.contains("Infinity"));
    let max_decoded = BenchmarkReport::from_json(&max_json).expect("f64::MAX round-trip succeeds");
    assert_eq!(max_decoded.stats.sample_count, 2);

    // 2. Empty, zero, negative-zero, negative, NaN, +/-Inf, and subnormal samples are rejected cleanly.
    for bad in [
        &[][..],
        &[0.0][..],
        &[-0.0][..],
        &[-1.0][..],
        &[f64::NAN][..],
        &[f64::INFINITY][..],
        &[f64::NEG_INFINITY][..],
        &[1e-320][..],
        &[16.0, f64::NAN][..],
    ] {
        assert!(compute_frame_stats(bad).is_err(), "must reject {bad:?}");
    }

    // 3. Single valid sample computes exact finite stats and round-trips through JSON.
    let single = BenchmarkReport::from_frame_times(
        "single-sample",
        "rig-cpu",
        "vulkan",
        1920,
        1080,
        false,
        0,
        -0.0,
        &[16.5],
    )
    .expect("single valid sample succeeds");
    assert_eq!(single.stats.sample_count, 1);
    assert_eq!(single.stats.std_dev_ms, 0.0);
    assert_eq!(single.stats.stability_score, 1.0);
    assert!(!single.qpc_utc_drift_ms.is_sign_negative());
    let decoded = BenchmarkReport::from_json(&single.to_json()).expect("single round-trip");
    assert_eq!(decoded.stats.sample_count, 1);

    // 4. assert_valid_orvia_knowledge_json rejects non-numeric metric values.
    for bad_val in [r#""NaN""#, "true", "[]", "{}"] {
        let json = format!(
            r#"{{
                "schema_version": "0.1",
                "id": "al-test-1",
                "project": "shared",
                "kind": "benchmark",
                "title": "Test",
                "summary": "Summary",
                "provenance": [{{"reference": "al:test:1"}}],
                "conditions": {{}},
                "limitations": [],
                "metrics": [{{"name": "m", "unit": "ms", "value": {bad_val}}}]
            }}"#
        );
        assert!(
            assert_valid_orvia_knowledge_json(&json).is_err(),
            "must reject non-numeric metric value {bad_val}"
        );
    }

    // 5. FramePacer empty stats returns Err and extreme CustomFps targets never divide by zero.
    let empty_pacer = FramePacer::new(FramePaceTarget::CustomFps(0));
    assert_eq!(empty_pacer.target().target_fps(), 1);
    assert_eq!(empty_pacer.target().frame_period_ns(), 1_000_000_000);
    assert!(empty_pacer.stats().is_err());

    let max_fps = FramePaceTarget::CustomFps(u32::MAX);
    assert_eq!(max_fps.target_fps(), u32::MAX);
    assert_eq!(max_fps.frame_period_ns(), 1);
}

#[test]
fn entry727_bench_deterministic_1000_fuzz_cases() {
    let mut rng = SplitMix64::new(0x0727_B34C_F022_0002);

    for case_idx in 0..1_000usize {
        // Cover empty (0), single (1), small (2..=4), and medium (5..=64) distributions.
        let len = match case_idx % 10 {
            0 => 0,
            1 => 1,
            2 => 2 + rng.next_usize(3),
            _ => 1 + rng.next_usize(64),
        };
        let mut samples = Vec::with_capacity(len);
        for _ in 0..len {
            samples.push(rng.next_adversarial_sample());
        }

        // exact_median_and_quartiles must never panic on any f64 distribution.
        let (med, q1, q3, iqr) = exact_median_and_quartiles(&samples);
        if samples.iter().all(|v| v.is_finite()) && len > 0 {
            assert!(med.is_finite() || med.is_nan());
            assert!(q1.is_finite() || q1.is_nan());
            assert!(q3.is_finite() || q3.is_nan());
            assert!(iqr >= 0.0 || iqr.is_infinite());
        }

        // compute_frame_stats & BenchmarkReport round-trip invariant.
        if let Ok(stats) = compute_frame_stats(&samples) {
            assert_eq!(stats.sample_count, len);
            assert!(stats.mean_frame_ms.is_finite() && stats.mean_frame_ms > 0.0);
            assert!(stats.mean_fps.is_finite() && stats.mean_fps > 0.0);
            assert!(stats.one_percent_low_fps.is_finite() && stats.one_percent_low_fps > 0.0);
            assert!(
                stats.point_one_percent_low_fps.is_finite()
                    && stats.point_one_percent_low_fps > 0.0
            );
            assert!(stats.std_dev_ms.is_finite() && stats.std_dev_ms >= 0.0);
            assert!((0.0..=1.0).contains(&stats.stability_score));
            assert!(stats.min_frame_ms <= stats.p50_frame_ms);
            assert!(stats.p50_frame_ms <= stats.p95_frame_ms);
            assert!(stats.p95_frame_ms <= stats.p99_frame_ms);
            assert!(stats.p99_frame_ms <= stats.p99_9_frame_ms);
            assert!(stats.p99_9_frame_ms <= stats.max_frame_ms);

            let report = BenchmarkReport::from_frame_times(
                format!("e727-{case_idx}"),
                "rig-cpu",
                "vulkan",
                3840,
                2160,
                case_idx % 2 == 0,
                rng.next_u64(),
                0.5,
                &samples,
            )
            .expect("accepted samples must build valid BenchmarkReport");
            let json = report.to_json();
            assert!(!json.contains("NaN"));
            assert!(!json.contains("Infinity"));
            let roundtrip = BenchmarkReport::from_json(&json)
                .unwrap_or_else(|e| panic!("case {case_idx} failed round-trip: {e}\njson={json}"));
            assert_eq!(roundtrip.stats.sample_count, len);
        }

        // ABBA comparison fuzzing across adversarial observations.
        let pair_count = rng.next_usize(7);
        let pairs: Vec<AbbaPairObservation> = (0..pair_count)
            .map(|pair_index| AbbaPairObservation {
                pair_index,
                a1: rng.next_adversarial_sample(),
                b1: rng.next_adversarial_sample(),
                b2: rng.next_adversarial_sample(),
                a2: rng.next_adversarial_sample(),
            })
            .collect();
        let cfg = AbbaConfig {
            benchmark_id: format!("e727-abba-{case_idx}"),
            pairs_n: pair_count.max(3),
            lower_is_better: case_idx % 2 == 0,
            ..AbbaConfig::default()
        };
        if let Ok(report) = evaluate_abba_pairs(cfg, &pairs) {
            let json = report.to_json();
            assert!(!json.contains("NaN"));
            assert!(!json.contains("Infinity"));
            let orvia = report
                .to_orvia_knowledge_json("e727", "local", "windows", "x86_64", "CPU")
                .expect("valid ABBA OrviaKnowledge JSON");
            assert_valid_orvia_knowledge_json(&orvia).expect("schema passes");
        }
    }
}
