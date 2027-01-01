//! Entry #920: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-bench` frame-time stats, ABBA paired evaluator, `FramePacer`, and JSON
//! report/schema parser bounds.

use al_bench::abba::MAX_ABBA_PAIRS;
use al_bench::{
    assert_valid_orvia_knowledge_json, compute_frame_stats, evaluate_abba_pairs,
    exact_median_and_quartiles, validate_json_syntax, AbbaConfig, AbbaPairObservation,
    BenchmarkReport, FramePaceTarget, FramePacer, MAX_HISTORY_SAMPLES_CAP, MIN_ABBA_PAIRS,
};

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

#[test]
fn frame_stats_and_json_parser_adversarial_bounds() {
    run_on_1mib_stack("entry920-bench-stats-json", || {
        // 1. Empty, zero, negative, NaN, Inf, and subnormal FPS-overflow slices rejected.
        assert!(compute_frame_stats(&[]).is_err());
        assert!(compute_frame_stats(&[0.0]).is_err());
        assert!(compute_frame_stats(&[-0.0]).is_err());
        assert!(compute_frame_stats(&[-16.6]).is_err());
        assert!(compute_frame_stats(&[f64::NAN]).is_err());
        assert!(compute_frame_stats(&[f64::INFINITY]).is_err());
        assert!(compute_frame_stats(&[f64::NEG_INFINITY]).is_err());
        assert!(compute_frame_stats(&[f64::MIN_POSITIVE]).is_err());

        // Extreme finite positive durations produce finite stats.
        let extreme = compute_frame_stats(&[1e100, 1e100, 2e100]).expect("extreme finite");
        assert!(extreme.mean_frame_ms.is_finite());
        assert!(extreme.mean_fps.is_finite());
        assert!(extreme.std_dev_ms.is_finite());
        assert!((0.0..=1.0).contains(&extreme.stability_score));

        // 2. BenchmarkReport rejects invalid metadata and drift.
        assert!(BenchmarkReport::from_frame_times(
            "",
            "rig",
            "vk",
            1920,
            1080,
            false,
            0,
            0.0,
            &[16.0]
        )
        .is_err());
        assert!(BenchmarkReport::from_frame_times(
            "id",
            "rig",
            "vk",
            0,
            1080,
            false,
            0,
            0.0,
            &[16.0]
        )
        .is_err());
        assert!(BenchmarkReport::from_frame_times(
            "id",
            "rig",
            "vk",
            1920,
            1080,
            false,
            0,
            f64::NAN,
            &[16.0]
        )
        .is_err());
        assert!(BenchmarkReport::from_frame_times(
            "id",
            "rig",
            "vk",
            1920,
            1080,
            false,
            0,
            -0.1,
            &[16.0]
        )
        .is_err());

        // 3. JSON parser enforces depth limit, duplicate keys, surrogates, and syntax.
        let deep_arr = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(validate_json_syntax(&deep_arr).is_err());
        assert!(validate_json_syntax(r#"{"a":1,"a":2}"#).is_err());
        assert!(validate_json_syntax(r#""\uD800""#).is_err());
        assert!(validate_json_syntax(r#""\uDC00""#).is_err());
        assert!(validate_json_syntax(r#"{"a":1e999}"#).is_err());
        assert!(validate_json_syntax(r#"{"a":1} trailing"#).is_err());
        assert!(BenchmarkReport::from_json("{}").is_err());
        assert!(assert_valid_orvia_knowledge_json("{}").is_err());
    });
}

#[test]
fn abba_median_quartiles_and_frame_pacer_bounds() {
    run_on_1mib_stack("entry920-bench-abba-pacer", || {
        // 1. exact_median_and_quartiles filters NaN/Inf and handles empty slices cleanly.
        assert_eq!(exact_median_and_quartiles(&[]), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(
            exact_median_and_quartiles(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
            (0.0, 0.0, 0.0, 0.0)
        );
        let (med, q1, q3, iqr) =
            exact_median_and_quartiles(&[f64::NAN, 10.0, f64::INFINITY, 20.0, 30.0]);
        assert!(med.is_finite() && q1.is_finite() && q3.is_finite() && iqr.is_finite());
        assert!((med - 20.0).abs() < 1e-9);
        assert!(q1 <= med && med <= q3);

        // 2. AbbaConfig rejects invalid pair counts, empty labels, and NaN/negative thresholds.
        assert!(AbbaConfig {
            pairs_n: MIN_ABBA_PAIRS - 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(AbbaConfig {
            pairs_n: MAX_ABBA_PAIRS + 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(AbbaConfig {
            min_effect_pct: f64::NAN,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(AbbaConfig {
            min_snr_over_iqr: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());

        // Non-finite or non-positive pair samples rejected cleanly.
        let bad_pairs = vec![
            AbbaPairObservation {
                pair_index: 0,
                a1: 10.0,
                b1: f64::NAN,
                b2: 10.0,
                a2: 10.0,
            },
            AbbaPairObservation {
                pair_index: 1,
                a1: 10.0,
                b1: 10.0,
                b2: 10.0,
                a2: 10.0,
            },
            AbbaPairObservation {
                pair_index: 2,
                a1: 10.0,
                b1: 10.0,
                b2: 10.0,
                a2: 10.0,
            },
        ];
        assert!(evaluate_abba_pairs(AbbaConfig::default(), &bad_pairs).is_err());

        // 3. FramePacer & FramePaceTarget clamp extreme FPS, history cap, and monotonic deltas.
        assert_eq!(FramePaceTarget::CustomFps(0).target_fps(), 1);
        assert_eq!(
            FramePaceTarget::CustomFps(0).frame_period_ns(),
            1_000_000_000
        );
        assert_eq!(FramePaceTarget::CustomFps(u32::MAX).frame_period_ns(), 1);
        assert_eq!(FramePacer::safe_monotonic_delta_ns(500, 100), 0);
        assert_eq!(FramePacer::safe_monotonic_delta_ns(100, 500), 400);

        let mut pacer = FramePacer::with_max_history(FramePaceTarget::Fps60, 0);
        assert_eq!(pacer.max_history_samples(), 1);
        pacer.set_max_history_samples(usize::MAX);
        assert_eq!(pacer.max_history_samples(), MAX_HISTORY_SAMPLES_CAP);
        pacer.set_max_history_samples(8);

        assert!(
            pacer.stats().is_err(),
            "empty history stats must return Err"
        );
        for _ in 0..32 {
            let _ = pacer.record_frame_delta_ns(0, 0, 0, 0);
            let _ = pacer.record_frame_delta_ns(u64::MAX, 0, 0, u64::MAX);
            let _ = pacer.record_frame_delta_ns(16_666_666, 10_000_000, 500_000, 50_000);
            let margin = pacer.adapt_spin_margin_from_wake(true, u64::MAX);
            assert!((400_000..=4_000_000).contains(&margin));
        }
        assert!(pacer.frame_times_ms().len() <= 8);
        let st = pacer.stats().expect("valid pacer stats");
        assert!(st.avg_fps.is_finite() && st.jitter_pct.is_finite());
    });
}

#[test]
fn fuzz_1000_cases_bench_stats_abba_pacer_json_on_1mib_stack() {
    run_on_1mib_stack("entry920-bench-fuzz-1000", || {
        let mut rng = XorShift64(0xE920_0920_B34C_0003);
        let mut pacer = FramePacer::with_max_history(FramePaceTarget::Fps60, 64);

        for case in 0..1_000u64 {
            // 1. compute_frame_stats & BenchmarkReport JSON round-trip fuzz
            let len = rng.next_usize(32);
            let mut samples = Vec::with_capacity(len);
            for _ in 0..len {
                let v = match rng.next_usize(10) {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    2 => -1.0,
                    3 => 0.0,
                    _ => ((rng.next_u32() % 100_000) as f64 + 1.0) * 0.001,
                };
                samples.push(v);
            }
            if let Ok(st) = compute_frame_stats(&samples) {
                assert!(st.mean_frame_ms.is_finite() && st.mean_frame_ms > 0.0);
                assert!(st.mean_fps.is_finite() && st.mean_fps > 0.0);
                assert!(st.min_frame_ms <= st.p50_frame_ms);
                assert!(st.p50_frame_ms <= st.p95_frame_ms);
                assert!(st.p95_frame_ms <= st.p99_frame_ms);
                assert!(st.p99_frame_ms <= st.p99_9_frame_ms);
                assert!(st.p99_9_frame_ms <= st.max_frame_ms);
                assert!((0.0..=1.0).contains(&st.stability_score));

                let report = BenchmarkReport::from_frame_times(
                    format!("fuzz-{case}"),
                    "rig-fuzz",
                    "vulkan",
                    1920,
                    1080,
                    (case & 1) == 0,
                    0,
                    0.25,
                    &samples,
                )
                .expect("valid report");
                let json = report.to_json();
                let decoded = BenchmarkReport::from_json(&json).expect("round-trip");
                assert_eq!(decoded.stats.sample_count, st.sample_count);
            }

            // 2. exact_median_and_quartiles always returns finite values
            let (med, q1, q3, iqr) = exact_median_and_quartiles(&samples);
            assert!(med.is_finite() && q1.is_finite() && q3.is_finite() && iqr.is_finite());
            assert!(iqr >= 0.0);

            // 3. ABBA paired evaluator fuzz
            let n_pairs = 3 + rng.next_usize(4);
            let mut pairs = Vec::with_capacity(n_pairs);
            for p_idx in 0..n_pairs {
                let mk = |r: &mut XorShift64| match r.next_usize(16) {
                    0 => f64::NAN,
                    1 => -5.0,
                    _ => ((r.next_u32() % 50_000) as f64 + 100.0) * 0.001,
                };
                pairs.push(AbbaPairObservation {
                    pair_index: p_idx,
                    a1: mk(&mut rng),
                    b1: mk(&mut rng),
                    b2: mk(&mut rng),
                    a2: mk(&mut rng),
                });
            }
            let cfg = AbbaConfig {
                pairs_n: n_pairs,
                lower_is_better: (case & 1) == 0,
                ..AbbaConfig::default()
            };
            if let Ok(rep) = evaluate_abba_pairs(cfg, &pairs) {
                let json = rep.to_json();
                validate_json_syntax(&json).expect("ABBA JSON must be valid RFC 8259");
            }

            // 4. Malformed JSON fuzz
            const JSON_CHARS: &[u8] = b"{}[],:\"\\0123456789.-+eEtruefalsn \t\n\x01uD800";
            let jlen = rng.next_usize(96);
            let mut jstr = String::with_capacity(jlen);
            for _ in 0..jlen {
                jstr.push(JSON_CHARS[rng.next_usize(JSON_CHARS.len())] as char);
            }
            let _ = validate_json_syntax(&jstr);
            let _ = BenchmarkReport::from_json(&jstr);
            let _ = assert_valid_orvia_knowledge_json(&jstr);

            // 5. FramePacer deterministic delta fuzz
            let dt = match rng.next_usize(8) {
                0 => 0,
                1 => u64::MAX,
                2 => 500_000_000,
                _ => (rng.next_u64() % 40_000_000).max(1),
            };
            let _ = pacer.record_frame_delta_ns(
                dt,
                rng.next_u64() % 10_000_000,
                rng.next_u64() % 2_000_000,
                rng.next_u64() % 1_000_000,
            );
            let _ = pacer
                .adapt_spin_margin_from_wake((rng.next_u32() & 1) != 0, rng.next_u64() % 5_000_000);
            assert!(pacer.frame_times_ms().len() <= 64);
        }
        let st = pacer.stats().expect("fuzz pacer stats");
        assert!(st.avg_fps.is_finite() && st.jitter_pct.is_finite());
    });
}
