#![forbid(unsafe_code)]
//! Entry #840: Targeted regression tests and 3x 1,000-case deterministic fuzz harnesses
//! completing M13 security & stability hardening for `al-bench` (`abba.rs`, `frame_pacer.rs`,
//! and `lib.rs`).

use al_bench::{
    assert_valid_orvia_knowledge_json, compute_frame_stats, evaluate_abba_pairs,
    exact_median_and_quartiles, export_flight_bundle, run_abba_benchmark, validate_json_syntax,
    AbbaConfig, AbbaGroupStats, AbbaPairObservation, AbbaReport, AbbaVerdict, BenchmarkReport,
    ConfidenceInterval95, FramePaceTarget, FramePacer, FrameStats, DEFAULT_MAX_HISTORY_SAMPLES,
    MAX_HISTORY_SAMPLES_CAP, SCHEMA_VERSION,
};
use al_core::{AlError, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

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

    fn next_adversarial_f64(&mut self) -> f64 {
        match self.next_usize(16) {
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
            11 => 1e-9,
            12 => 16.666_667,
            13 => 8.333_333,
            14 => 33.333_333,
            _ => 0.05 + ((self.next_u64() % 250_000) as f64) * 0.001,
        }
    }

    fn next_adversarial_string(&mut self, max_len: usize) -> String {
        const POOL: &[char] = &[
            'a', 'Z', '0', '_', '-', '"', '\\', '/', '\n', '\r', '\t', '\x00', '\x08', '\x0c',
            '\x1b', '\x7f', '\u{2028}', '\u{2029}', '\u{00e9}', '\u{65e5}',
        ];
        let len = self.next_usize(max_len + 1);
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            out.push(POOL[self.next_usize(POOL.len())]);
        }
        out
    }
}

#[test]
fn regression_abba_hardening_control_strings_zero_variance_and_large_n() {
    // 1. Control-only strings in AbbaConfig are rejected.
    for bad in ["", "   ", "\x00\x01\x1b", "\x7f\r\n"] {
        let cfg = AbbaConfig {
            benchmark_id: bad.to_owned(),
            ..AbbaConfig::default()
        };
        assert!(cfg.validate().is_err(), "must reject benchmark_id {bad:?}");
    }

    // 2. Huge pairs_n failing on iteration 0 does not panic or allocate 40 MB upfront.
    let huge_cfg = AbbaConfig {
        pairs_n: al_bench::abba::MAX_ABBA_PAIRS,
        ..AbbaConfig::default()
    };
    let err = run_abba_benchmark(
        huge_cfg,
        |_, _| Err(AlError::invalid_input("test", "early abort")),
        |_, _| Ok(10.0),
    )
    .expect_err("early abort returns Err");
    assert!(err.to_string().contains("early abort"));

    // 3. Zero-variance identical A and B samples produce finite stats, None t-stats, and valid JSON.
    let identical: Vec<AbbaPairObservation> = (0..5)
        .map(|pair_index| AbbaPairObservation {
            pair_index,
            a1: 16.0,
            b1: 16.0,
            b2: 16.0,
            a2: 16.0,
        })
        .collect();
    let rep = evaluate_abba_pairs(AbbaConfig::default(), &identical).expect("identical pairs ok");
    assert_eq!(rep.paired_t_stat, None);
    assert_eq!(rep.welch_t_stat, None);
    assert_eq!(rep.verdict, AbbaVerdict::NoisyInconclusive);
    let json = rep.to_json();
    validate_json_syntax(&json).expect("ABBA JSON valid");
    let orvia = rep
        .to_orvia_knowledge_json("e840", "local", "windows", "x86_64", "CPU")
        .expect("ABBA Orvia valid");
    assert_valid_orvia_knowledge_json(&orvia).expect("ABBA Orvia schema valid");

    // 4. Asymptotic order-statistic CI branch (pairs_n > 512) produces finite ordered bounds.
    let large_pairs: Vec<AbbaPairObservation> = (0..540)
        .map(|pair_index| AbbaPairObservation {
            pair_index,
            a1: 16.0 + ((pair_index % 5) as f64) * 0.02,
            b1: 14.0 + ((pair_index % 3) as f64) * 0.02,
            b2: 14.1 + ((pair_index % 4) as f64) * 0.02,
            a2: 16.1 + ((pair_index % 5) as f64) * 0.02,
        })
        .collect();
    let large_cfg = AbbaConfig {
        pairs_n: 540,
        ..AbbaConfig::default()
    };
    let large_rep = evaluate_abba_pairs(large_cfg, &large_pairs).expect("large ABBA ok");
    assert!(large_rep.bootstrap_median_ci95.low <= large_rep.bootstrap_median_ci95.high);
    assert_eq!(large_rep.verdict, AbbaVerdict::SignificantGain);
    validate_json_syntax(&large_rep.to_json()).expect("large ABBA JSON valid");
}

#[test]
fn regression_frame_pacer_history_caps_monotonic_delta_and_low_fps_stalls() {
    // 1. Default and clamped history caps.
    let default_pacer = FramePacer::new(FramePaceTarget::Fps60);
    assert_eq!(
        default_pacer.max_history_samples(),
        DEFAULT_MAX_HISTORY_SAMPLES
    );

    let mut capped = FramePacer::with_max_history(FramePaceTarget::Fps60, 0);
    assert_eq!(capped.max_history_samples(), 1);
    capped.set_max_history_samples(usize::MAX);
    assert_eq!(capped.max_history_samples(), MAX_HISTORY_SAMPLES_CAP);

    capped.set_max_history_samples(16);
    for i in 0..100u64 {
        let sample = capped.record_frame_delta_ns(16_666_666 + (i % 7) * 10_000, 10_000, 5_000, 0);
        assert_eq!(sample.frame_index, i);
        assert!(capped.frame_times_ms().len() <= 16);
    }
    assert_eq!(capped.frame_times_ms().len(), 16);
    assert_eq!(capped.frame_index(), 100);
    let st = capped.stats().expect("capped stats ok");
    assert_eq!(st.frame_count, 16);
    assert!(st.avg_fps.is_finite() && st.avg_fps > 0.0);

    // 2. Monotonic timestamp delta clamps backward clocks and handles u64::MAX without overflow.
    assert_eq!(FramePacer::safe_monotonic_delta_ns(100, 50), 0);
    assert_eq!(FramePacer::safe_monotonic_delta_ns(u64::MAX, 0), 0);
    assert_eq!(FramePacer::safe_monotonic_delta_ns(0, u64::MAX), u64::MAX);
    assert_eq!(FramePacer::safe_monotonic_delta_ns(42, 42), 0);

    // 3. Low FPS target (CustomFps(1) = 1000 ms) records normal 1s frames instead of filtering them.
    let mut low_fps = FramePacer::with_max_history(FramePaceTarget::CustomFps(1), 8);
    for _ in 0..4 {
        let _ = low_fps.record_frame_delta_ns(1_000_000_000, 0, 0, 0);
    }
    assert_eq!(low_fps.frame_times_ms().len(), 4);
    let low_st = low_fps.stats().expect("1 FPS stats ok");
    assert!((low_st.avg_fps - 1.0).abs() < 1e-6);

    // 4. Spin margin adaptation stays strictly within [400_000, 4_000_000] even on u64::MAX inputs.
    for _ in 0..20 {
        let m = low_fps.adapt_spin_margin_from_wake(true, u64::MAX);
        assert!((400_000..=4_000_000).contains(&m));
    }
    for _ in 0..200 {
        let m = low_fps.adapt_spin_margin_from_wake(false, u64::MAX);
        assert!((400_000..=4_000_000).contains(&m));
    }
    assert_eq!(low_fps.spin_margin_ns(), 400_000);
}

#[test]
fn regression_bench_json_escaping_del_line_sep_and_non_finite_safety() {
    // 1. DEL (\x7f), U+2028, U+2029, quotes, backslashes, and control chars escape cleanly and round-trip.
    let weird = "run-\"a\"\\b\n\r\t\x00\x1b\x7f\u{2028}\u{2029}";
    let report = BenchmarkReport::from_frame_times(
        weird,
        "rig-\x7f-\u{2028}",
        "vk-\u{2029}",
        1920,
        1080,
        true,
        0,
        0.0,
        &[16.0, 16.5],
    )
    .expect("weird labels valid");
    let json = report.to_json();
    assert!(!json.contains('\x7f'));
    assert!(!json.contains('\u{2028}'));
    assert!(!json.contains('\u{2029}'));
    assert!(json.contains("\\u007f"));
    assert!(json.contains("\\u2028"));
    assert!(json.contains("\\u2029"));
    validate_json_syntax(&json).expect("strict RFC 8259 JSON");
    let decoded = BenchmarkReport::from_json(&json).expect("round-trip decoded");
    assert_eq!(decoded.run_id, weird);
    assert_eq!(decoded.rig_label, "rig-\x7f-\u{2028}");
    assert_eq!(decoded.backend, "vk-\u{2029}");

    // 2. Manually constructed BenchmarkReport with NaN/Inf still serializes to valid JSON with zero NaN/Infinity.
    let poisoned = BenchmarkReport {
        schema_version: SCHEMA_VERSION,
        run_id: "poison".to_owned(),
        rig_label: "rig".to_owned(),
        backend: "cpu".to_owned(),
        width: 1280,
        height: 720,
        rt_enabled: false,
        rows_lost: 0,
        qpc_utc_drift_ms: f64::NAN,
        stats: FrameStats {
            sample_count: 1,
            mean_frame_ms: f64::INFINITY,
            mean_fps: f64::NEG_INFINITY,
            p50_frame_ms: f64::NAN,
            p95_frame_ms: -0.0,
            p99_frame_ms: f64::INFINITY,
            p99_9_frame_ms: f64::NAN,
            one_percent_low_fps: f64::NAN,
            point_one_percent_low_fps: f64::INFINITY,
            min_frame_ms: f64::NAN,
            max_frame_ms: f64::INFINITY,
            std_dev_ms: f64::NAN,
            stability_score: f64::NEG_INFINITY,
        },
    };
    let poisoned_json = poisoned.to_json();
    assert!(!poisoned_json.contains("NaN"));
    assert!(!poisoned_json.contains("Infinity"));
    validate_json_syntax(&poisoned_json).expect("poisoned report still valid JSON");

    // 3. Negative zero in JSON qpc_utc_drift_ms normalizes to +0.0.
    let neg_zero_json = json.replace("\"qpc_utc_drift_ms\":0.000000", "\"qpc_utc_drift_ms\":-0.0");
    let parsed = BenchmarkReport::from_json(&neg_zero_json).expect("-0.0 drift parses");
    assert!(!parsed.qpc_utc_drift_ms.is_sign_negative());
}

#[test]
fn fuzz_1000_abba_stats_and_json_orvia_reporting() {
    let mut rng = SplitMix64::new(0x0840_A88A_0000_0001);
    let mut valid_reports = 0usize;

    for case_idx in 0..1_000usize {
        // Fuzz exact_median_and_quartiles on arbitrary f64 arrays (0..=48).
        let qlen = rng.next_usize(49);
        let qvals: Vec<f64> = (0..qlen).map(|_| rng.next_adversarial_f64()).collect();
        let (_med, _q1, _q3, _iqr) = exact_median_and_quartiles(&qvals);

        // Fuzz evaluate_abba_pairs with adversarial configs, zero-variance, extreme, and mixed samples.
        let pair_count = match case_idx % 8 {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4 + rng.next_usize(8),
            5 => 12,
            _ => 3 + rng.next_usize(10),
        };
        let mut pairs = Vec::with_capacity(pair_count);
        for pair_index in 0..pair_count {
            let obs = if case_idx % 3 == 0 {
                // Zero-variance or slight-shift positive samples so valid reports are exercised heavily.
                let base = 1.0 + ((rng.next_u64() % 10_000) as f64) * 0.01;
                let shift = if case_idx % 6 == 0 { 0.0 } else { 0.5 };
                AbbaPairObservation {
                    pair_index,
                    a1: base,
                    b1: base + shift,
                    b2: base + shift,
                    a2: base,
                }
            } else {
                AbbaPairObservation {
                    pair_index,
                    a1: rng.next_adversarial_f64(),
                    b1: rng.next_adversarial_f64(),
                    b2: rng.next_adversarial_f64(),
                    a2: rng.next_adversarial_f64(),
                }
            };
            let _ = obs.pair_a_mean();
            let _ = obs.pair_b_mean();
            let _ = obs.pair_diff();
            pairs.push(obs);
        }

        let cfg = AbbaConfig {
            benchmark_id: format!("b{}-{}", case_idx, rng.next_adversarial_string(16)),
            metric_name: format!("m{}", rng.next_adversarial_string(12)),
            metric_unit: format!("u{}", rng.next_adversarial_string(8)),
            label_a: format!("a{}", rng.next_adversarial_string(10)),
            label_b: format!("b{}", rng.next_adversarial_string(10)),
            pairs_n: if case_idx % 7 == 0 {
                rng.next_usize(5)
            } else {
                pair_count.max(3)
            },
            lower_is_better: case_idx % 2 == 0,
            min_effect_pct: if case_idx % 11 == 0 {
                rng.next_adversarial_f64()
            } else {
                1.5
            },
            min_snr_over_iqr: if case_idx % 13 == 0 {
                rng.next_adversarial_f64()
            } else {
                1.25
            },
        };

        if let Ok(report) = evaluate_abba_pairs(cfg.clone(), &pairs) {
            valid_reports += 1;
            let json = report.to_json();
            assert!(!json.contains("NaN"));
            assert!(!json.contains("Infinity"));
            validate_json_syntax(&json)
                .unwrap_or_else(|e| panic!("case {case_idx} invalid ABBA JSON: {e}\n{json}"));

            let run_id = rng.next_adversarial_string(18);
            let commit = rng.next_adversarial_string(12);
            let hw = rng.next_adversarial_string(20);
            let orvia = report
                .to_orvia_knowledge_json(&run_id, &commit, "windows", "x86_64", &hw)
                .unwrap_or_else(|e| panic!("case {case_idx} Orvia export failed: {e}"));
            assert!(!orvia.contains("NaN"));
            assert!(!orvia.contains("Infinity"));
            assert_valid_orvia_knowledge_json(&orvia)
                .unwrap_or_else(|e| panic!("case {case_idx} Orvia invalid: {e}"));
        }

        // Also fuzz serialization of manually poisoned AbbaReport (NaN/Inf in all float fields).
        if case_idx % 10 == 0 {
            let poisoned_group = AbbaGroupStats {
                sample_count: case_idx,
                median: rng.next_adversarial_f64(),
                q1: rng.next_adversarial_f64(),
                q3: rng.next_adversarial_f64(),
                iqr: rng.next_adversarial_f64(),
                mad: rng.next_adversarial_f64(),
                mean: rng.next_adversarial_f64(),
                std_dev: rng.next_adversarial_f64(),
                min: rng.next_adversarial_f64(),
                max: rng.next_adversarial_f64(),
                one_percent_low: rng.next_adversarial_f64(),
            };
            let poisoned = AbbaReport {
                config: cfg,
                pairs_n: pair_count,
                pairs,
                baseline_a: poisoned_group,
                candidate_b: poisoned_group,
                median_delta: rng.next_adversarial_f64(),
                relative_delta_pct: rng.next_adversarial_f64(),
                improvement_pct: rng.next_adversarial_f64(),
                paired_diff_median: rng.next_adversarial_f64(),
                paired_diff_iqr: rng.next_adversarial_f64(),
                paired_diff_mad: rng.next_adversarial_f64(),
                paired_diff_mean: rng.next_adversarial_f64(),
                paired_diff_std_dev: rng.next_adversarial_f64(),
                paired_t_stat: Some(rng.next_adversarial_f64()),
                welch_t_stat: Some(rng.next_adversarial_f64()),
                welch_df: rng.next_adversarial_f64(),
                paired_mean_ci95: ConfidenceInterval95 {
                    low: rng.next_adversarial_f64(),
                    high: rng.next_adversarial_f64(),
                },
                bootstrap_median_ci95: ConfidenceInterval95 {
                    low: rng.next_adversarial_f64(),
                    high: rng.next_adversarial_f64(),
                },
                pair_direction_consistency: rng.next_adversarial_f64(),
                is_statistically_significant: false,
                verdict: AbbaVerdict::NoisyInconclusive,
            };
            let pjson = poisoned.to_json();
            assert!(!pjson.contains("NaN"));
            assert!(!pjson.contains("Infinity"));
            validate_json_syntax(&pjson).expect("poisoned ABBA JSON must stay RFC 8259 valid");
        }
    }
    assert!(valid_reports >= 150, "expected >=150 valid ABBA reports");
}

#[test]
fn fuzz_1000_frame_pacer_pacing_jitter_hitch_and_timestamps() {
    let mut rng = SplitMix64::new(0x0840_F4A3_0000_0002);

    for case_idx in 0..1_000usize {
        let target = match case_idx % 7 {
            0 => FramePaceTarget::Fps30,
            1 => FramePaceTarget::Fps60,
            2 => FramePaceTarget::Fps120,
            3 => FramePaceTarget::CustomFps(0),
            4 => FramePaceTarget::CustomFps(1),
            5 => FramePaceTarget::CustomFps(u32::MAX),
            _ => FramePaceTarget::CustomFps((rng.next_u64() as u32) % 1000),
        };
        assert!(target.target_fps() >= 1);
        assert!(target.frame_period_ns() >= 1);

        let raw_cap = match case_idx % 6 {
            0 => 0,
            1 => 1,
            2 => 8,
            3 => 32,
            4 => usize::MAX,
            _ => 1 + rng.next_usize(64),
        };
        let mut pacer = FramePacer::with_max_history(target, raw_cap);
        assert!((1..=MAX_HISTORY_SAMPLES_CAP).contains(&pacer.max_history_samples()));
        pacer.set_hardware_paced(case_idx % 3 == 0);

        let mut prev_ts = rng.next_u64();
        let steps = 1 + rng.next_usize(48);
        for step in 0..steps {
            let curr_ts = match (case_idx + step) % 8 {
                0 => 0,
                1 => u64::MAX,
                2 => prev_ts.saturating_sub(5_000_000),
                3 => prev_ts.saturating_add(16_666_666),
                4 => prev_ts.saturating_add(8_333_333),
                5 => prev_ts.saturating_add(500_000_000),
                _ => prev_ts.wrapping_add(rng.next_u64() % 40_000_000),
            };
            let delta_ns = FramePacer::safe_monotonic_delta_ns(prev_ts, curr_ts);
            prev_ts = curr_ts;

            let margin = pacer.adapt_spin_margin_from_wake(step % 2 == 0, rng.next_u64());
            assert!((400_000..=4_000_000).contains(&margin));

            let sample = pacer.record_frame_delta_ns(
                delta_ns,
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            );
            assert!(sample.frametime_ms.is_finite() && sample.frametime_ms > 0.0);
            assert!(pacer.frame_times_ms().len() <= pacer.max_history_samples());
        }

        if let Ok(st) = pacer.stats() {
            assert!(st.avg_fps.is_finite() && st.avg_fps > 0.0);
            assert!(st.p1_low_fps.is_finite() && st.p1_low_fps > 0.0);
            assert!(st.p01_low_fps.is_finite() && st.p01_low_fps > 0.0);
            assert!(st.mean_ms.is_finite() && st.mean_ms > 0.0);
            assert!(st.std_dev_ms.is_finite() && st.std_dev_ms >= 0.0);
            assert!(st.jitter_pct.is_finite() && st.jitter_pct >= 0.0);
            assert!(st.min_ms <= st.p50_ms && st.p50_ms <= st.p95_ms);
            assert!(st.p95_ms <= st.p99_ms && st.p99_ms <= st.p99_9_ms && st.p99_9_ms <= st.max_ms);
        }

        if case_idx % 20 == 0 && !pacer.frame_times_ms().is_empty() {
            let rec = FlightRecorder::new(ProvenanceMetadata::new(
                format!("pacer-fuzz-{case_idx}"),
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            ));
            let _ = pacer.emit_telemetry(&rec).expect("emit_telemetry ok");
            let bundle = export_flight_bundle(&rec, 16).expect("lossless export");
            validate_json_syntax(&bundle.summary_json).expect("summary JSON valid");
            assert_valid_orvia_knowledge_json(&bundle.orvia_knowledge_json)
                .expect("orvia JSON valid");
            for line in bundle.jsonl_stream.lines() {
                if !line.trim().is_empty() {
                    validate_json_syntax(line).expect("JSONL line valid");
                }
            }
        }
    }
}

#[test]
fn fuzz_1000_bench_telemetry_orvia_and_json_escaping() {
    let mut rng = SplitMix64::new(0x0840_B34C_0000_0003);

    for case_idx in 0..1_000usize {
        // 1. Adversarial BenchmarkReport strings + floats -> valid JSON, zero NaN/Inf.
        let run_id = format!("r{}-{}", case_idx, rng.next_adversarial_string(24));
        let rig = format!("g-{}", rng.next_adversarial_string(20));
        let backend = format!("k-{}", rng.next_adversarial_string(16));
        let sample_len = 1 + rng.next_usize(12);
        let samples: Vec<f64> = (0..sample_len)
            .map(|_| rng.next_adversarial_f64())
            .collect();

        if let Ok(stats) = compute_frame_stats(&samples) {
            let drift = rng.next_adversarial_f64();
            if let Ok(rep) = BenchmarkReport::from_frame_times(
                &run_id,
                &rig,
                &backend,
                1920,
                1080,
                case_idx % 2 == 0,
                rng.next_u64(),
                drift,
                &samples,
            ) {
                let json = rep.to_json();
                assert!(!json.contains("NaN") && !json.contains("Infinity"));
                assert!(!json.contains('\x7f'));
                assert!(!json.contains('\u{2028}'));
                assert!(!json.contains('\u{2029}'));
                validate_json_syntax(&json).expect("valid BenchmarkReport JSON");
                let decoded = BenchmarkReport::from_json(&json)
                    .unwrap_or_else(|e| panic!("case {case_idx} round-trip failed: {e}"));
                assert_eq!(decoded.run_id, run_id);
                assert_eq!(decoded.stats.sample_count, stats.sample_count);
            }
        } else {
            // Manually constructed report with non-finite floats must still emit valid JSON.
            let manual = BenchmarkReport {
                schema_version: SCHEMA_VERSION,
                run_id,
                rig_label: rig,
                backend,
                width: 1280,
                height: 720,
                rt_enabled: false,
                rows_lost: rng.next_u64(),
                qpc_utc_drift_ms: rng.next_adversarial_f64(),
                stats: FrameStats {
                    sample_count: sample_len,
                    mean_frame_ms: rng.next_adversarial_f64(),
                    mean_fps: rng.next_adversarial_f64(),
                    p50_frame_ms: rng.next_adversarial_f64(),
                    p95_frame_ms: rng.next_adversarial_f64(),
                    p99_frame_ms: rng.next_adversarial_f64(),
                    p99_9_frame_ms: rng.next_adversarial_f64(),
                    one_percent_low_fps: rng.next_adversarial_f64(),
                    point_one_percent_low_fps: rng.next_adversarial_f64(),
                    min_frame_ms: rng.next_adversarial_f64(),
                    max_frame_ms: rng.next_adversarial_f64(),
                    std_dev_ms: rng.next_adversarial_f64(),
                    stability_score: rng.next_adversarial_f64(),
                },
            };
            let json = manual.to_json();
            assert!(!json.contains("NaN") && !json.contains("Infinity"));
            validate_json_syntax(&json).expect("manual poisoned report emits valid JSON");
        }

        // 2. Malformed / adversarial JSON inputs to all parsers must never panic.
        let malformed = match case_idx % 8 {
            0 => format!("{}{}", "[".repeat(130 + (case_idx % 10)), "]".repeat(130)),
            1 => format!(
                r#"{{"a":"\uD800","b":"{}"}}"#,
                rng.next_adversarial_string(8)
            ),
            2 => r#"{"a":1e9999,"b":NaN,"c":Infinity}"#.to_owned(),
            3 => r#"{"a":1,"a":2}"#.to_owned(),
            4 => r#"{"schema_version":1,"run_id":"x"} trailing"#.to_owned(),
            5 => rng.next_adversarial_string(64),
            6 => format!(
                r#"{{"schema_version":"0.1","id":"{}","project":"shared","title":"t","summary":"s","provenance":[{{}}],"conditions":{{}},"limitations":[],"metrics":[{{"name":"m","unit":"u","value":1.0}}]}}"#,
                rng.next_adversarial_string(12)
            ),
            _ => format!(r#"{{"k":"\u{:04x}"}}"#, rng.next_u64() & 0xFFFF),
        };
        let _ = validate_json_syntax(&malformed);
        let _ = BenchmarkReport::from_json(&malformed);
        let _ = assert_valid_orvia_knowledge_json(&malformed);
    }
}
