#![forbid(unsafe_code)]
//! Entry #344: Targeted `al-bench` edge-case regression tests plus 500 deterministic fuzz cases
//! across `BenchmarkReport` JSON roundtrips, `FrameStats` extreme dynamic ranges, and `AbbaReport`
//! Unicode slugs / NaN / Inf / overflow guards.

use al_bench::{
    assert_valid_orvia_knowledge_json, compute_frame_stats, evaluate_abba_pairs, AbbaConfig,
    AbbaPairObservation, BenchmarkReport,
};
use std::time::Instant;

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
}

#[test]
fn entry344_bench_mean_bounds_and_unicode_abba_slugs() {
    // Tampered JSON with mean_frame_ms outside [min_frame_ms, max_frame_ms] must fail.
    let report = BenchmarkReport::from_frame_times(
        "entry344-mean",
        "rig-cpu",
        "vulkan",
        1920,
        1080,
        false,
        0,
        0.1,
        &[10.0, 11.0, 12.0],
    )
    .expect("valid report");
    let json = report.to_json();
    let tampered = json.replace("\"mean_frame_ms\":11.000000", "\"mean_frame_ms\":50.000000");
    assert!(
        BenchmarkReport::from_json(&tampered).is_err(),
        "mean outside [min, max] must be rejected"
    );

    // Extreme dynamic range frame stats must remain finite and clamped to [0, 1].
    let extreme = compute_frame_stats(&[1e-6, 1e307]).expect("extreme positive range");
    assert!(extreme.mean_frame_ms.is_finite());
    assert!(extreme.std_dev_ms.is_finite());
    assert!((0.0..=1.0).contains(&extreme.stability_score));

    // Unicode-only run_id / benchmark_id must produce non-empty slug IDs (never "al-abba-").
    let cfg = AbbaConfig {
        benchmark_id: "🚀日本語テスト".to_owned(),
        ..AbbaConfig::default()
    };
    let pairs = vec![
        AbbaPairObservation {
            pair_index: 0,
            a1: 10.0,
            b1: 8.0,
            b2: 8.1,
            a2: 10.1,
        },
        AbbaPairObservation {
            pair_index: 1,
            a1: 10.2,
            b1: 8.0,
            b2: 7.9,
            a2: 9.9,
        },
        AbbaPairObservation {
            pair_index: 2,
            a1: 10.0,
            b1: 8.2,
            b2: 8.0,
            a2: 10.1,
        },
    ];
    let abba = evaluate_abba_pairs(cfg, &pairs).expect("unicode ABBA evaluates");
    let orvia = abba
        .to_orvia_knowledge_json("🔥🔥🔥", "local", "windows", "x86_64", "Mock CPU")
        .expect("unicode OrviaKnowledge JSON");
    assert_valid_orvia_knowledge_json(&orvia).expect("valid OrviaKnowledge JSON");
    assert!(!orvia.contains("\"id\": \"al-abba-\""));
    assert!(!orvia.contains("\"reference\": \"al:abba::\""));
}

#[test]
fn entry344_bench_deterministic_500_fuzz_cases() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0344_B34C_4F00_D001);

    for i in 0..500usize {
        let count = 1 + rng.next_usize(12);
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            let v = match rng.next_usize(10) {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => 0.0,
                4 => -1.5,
                5 => 1e307,
                6 => 1e-6,
                _ => 0.5 + ((rng.next_u64() % 50_000) as f64) * 0.001,
            };
            samples.push(v);
        }

        if let Ok(report) = BenchmarkReport::from_frame_times(
            format!("fuzz-{i}-日本語"),
            "rig-\u{2603}",
            "cpu",
            1280,
            720,
            i % 2 == 0,
            rng.next_u64() % 4,
            0.0,
            &samples,
        ) {
            let json = report.to_json();
            assert!(!json.contains("NaN"));
            assert!(!json.contains("inf"));
            let roundtrip = BenchmarkReport::from_json(&json).expect("valid JSON round-trip");
            assert_eq!(roundtrip.stats.sample_count, count);
        }

        if i % 2 == 0 {
            let pairs: Vec<AbbaPairObservation> = (0..3)
                .map(|pair_index| {
                    let base = 5.0 + ((rng.next_u64() % 200) as f64) * 0.1;
                    let delta = ((rng.next_u64() % 100) as f64) * 0.05;
                    AbbaPairObservation {
                        pair_index,
                        a1: base,
                        b1: base + delta,
                        b2: base + delta * 0.9,
                        a2: base + 0.05,
                    }
                })
                .collect();
            let abba = evaluate_abba_pairs(AbbaConfig::default(), &pairs).expect("valid ABBA");
            let j = abba.to_json();
            assert!(!j.contains("NaN"));
            assert!(!j.contains("inf"));
        }
    }

    assert!(start.elapsed().as_secs() < 15);
}
