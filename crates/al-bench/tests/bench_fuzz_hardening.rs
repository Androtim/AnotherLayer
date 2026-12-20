#![forbid(unsafe_code)]
//! Deterministic CPU-only mutation, malformed-JSON, numeric-boundary, and statistical
//! hardening suite for `al-bench`.
//!
//! Strictly CPU-only and offline. Uses a zero-dependency `splitmix64` PRNG to fuzz and verify:
//! - `compute_frame_stats` & `percentile_nearest_rank` under NaN, Inf, subnormal, and `f64::MAX` inputs
//! - `BenchmarkReport::from_frame_times`, `to_json`, `from_json`, and `JsonParser` recursion/escape/integer bounds
//! - `assert_valid_orvia_knowledge_json` and `export_flight_bundle` with `FlightRecorder`
//! - `abba` (`AbbaConfig`, `AbbaPairObservation`, `evaluate_abba_pairs`, `run_abba_benchmark`, `exact_median_and_quartiles`, `to_orvia_knowledge_json`)
//! - `FramePaceTarget` boundary targets

use al_bench::abba::MAX_ABBA_PAIRS;
use al_bench::{
    assert_valid_orvia_knowledge_json, compute_frame_stats, evaluate_abba_pairs,
    exact_median_and_quartiles, export_flight_bundle, run_abba_benchmark, AbbaConfig,
    AbbaPairObservation, BenchmarkReport, FramePaceTarget, FrameStats, SCHEMA_VERSION,
};
use al_core::{
    ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, SubsystemDomain,
    TelemetryValue,
};
use std::collections::BTreeMap;
use std::time::Instant;

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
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

    fn next_f64_pos(&mut self) -> f64 {
        let bits = self.next_u64();
        match self.next_usize(10) {
            0 => 1e-6 + ((bits % 1000) as f64) * 1e-6,
            1 => 1e290 + ((bits % 1000) as f64) * 1e280,
            2 => f64::MAX / 4.0,
            3 => 16.666_667,
            _ => 0.1 + ((bits % 100_000) as f64) * 0.001,
        }
    }

    fn next_f64_wild(&mut self) -> f64 {
        match self.next_usize(12) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => -16.6,
            6 => f64::MIN_POSITIVE,
            7 => f64::MAX,
            8 => f64::MIN,
            9 => 1e-308,
            _ => self.next_f64_pos(),
        }
    }

    fn random_adversarial_text(&mut self, frags: &[&str], max_len: usize) -> String {
        let count = 1 + self.next_usize(12);
        let mut out = String::new();
        for _ in 0..count {
            if out.len() >= max_len {
                break;
            }
            if self.next_usize(4) == 0 {
                let b = (self.next_u64() & 0x7F) as u8;
                out.push(b as char);
            } else {
                out.push_str(frags[self.next_usize(frags.len())]);
            }
        }
        let mut cut = out.len().min(max_len);
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out
    }

    fn mutate_json(&mut self, seed_json: &str) -> String {
        let mut bytes = seed_json.as_bytes().to_vec();
        if bytes.is_empty() {
            return String::new();
        }
        let ops = 1 + self.next_usize(4);
        for _ in 0..ops {
            if bytes.is_empty() {
                break;
            }
            match self.next_usize(5) {
                0 => {
                    let idx = self.next_usize(bytes.len());
                    bytes[idx] = (self.next_u64() & 0x7F) as u8;
                }
                1 => {
                    let new_len = self.next_usize(bytes.len());
                    bytes.truncate(new_len);
                }
                2 => {
                    let idx = self.next_usize(bytes.len());
                    let tokens: &[&[u8]] = &[
                        b"NaN",
                        b"Infinity",
                        b"1e500",
                        b"4294967297",
                        b"4294967296",
                        b"18446744073709551616",
                        b"-1",
                        b"\"\\uD800\"",
                        b"\"\\u001b\"",
                        b"[[[[[[",
                        b"}}}}}}",
                        b"null",
                        b"true",
                    ];
                    let tok = tokens[self.next_usize(tokens.len())];
                    bytes.splice(idx..idx, tok.iter().copied());
                }
                3 => {
                    let idx = self.next_usize(bytes.len());
                    bytes.remove(idx);
                }
                _ => {
                    let idx = self.next_usize(bytes.len());
                    bytes[idx] ^= 1u8 << self.next_usize(7);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn valid_sample_report() -> BenchmarkReport {
    BenchmarkReport::from_frame_times(
        "fuzz-run-001",
        "rig-cpu-0",
        "vulkan",
        1920,
        1080,
        false,
        0,
        0.5,
        &[8.0, 8.1, 8.2, 8.3, 12.0],
    )
    .expect("valid baseline report")
}

#[test]
fn bench_regressions_deep_json_truncation_overflow_and_escapes() {
    // 1. Deeply nested JSON arrays and objects must fail cleanly without stack overflow.
    let deep_arrays = format!("{}{}", "[".repeat(512), "]".repeat(512));
    assert!(BenchmarkReport::from_json(&deep_arrays).is_err());
    assert!(assert_valid_orvia_knowledge_json(&deep_arrays).is_err());

    let deep_objects = format!("{}\"x\":1{}", "{\"a\":".repeat(512), "}".repeat(512));
    assert!(BenchmarkReport::from_json(&deep_objects).is_err());
    assert!(assert_valid_orvia_knowledge_json(&deep_objects).is_err());

    // 2. Integer truncation & u64 saturation bugs in BenchmarkReport::from_json.
    let base_json = valid_sample_report().to_json();

    let u32_wrap_ver = base_json.replace("\"schema_version\":1", "\"schema_version\":4294967297");
    assert!(BenchmarkReport::from_json(&u32_wrap_ver).is_err());

    let u32_wrap_w = base_json.replace("\"width\":1920", "\"width\":4294967296");
    assert!(BenchmarkReport::from_json(&u32_wrap_w).is_err());

    let u32_wrap_h = base_json.replace("\"height\":1080", "\"height\":4294967296");
    assert!(BenchmarkReport::from_json(&u32_wrap_h).is_err());

    let u64_overflow_rows =
        base_json.replace("\"rows_lost\":0", "\"rows_lost\":18446744073709551616");
    assert!(BenchmarkReport::from_json(&u64_overflow_rows).is_err());

    let u64_sci_rows = base_json.replace("\"rows_lost\":0", "\"rows_lost\":1e30");
    assert!(BenchmarkReport::from_json(&u64_sci_rows).is_err());

    // Exact u64::MAX must still round-trip losslessly.
    let u64_max_rows = base_json.replace("\"rows_lost\":0", "\"rows_lost\":18446744073709551615");
    let parsed_max = BenchmarkReport::from_json(&u64_max_rows).expect("u64::MAX round-trips");
    assert_eq!(parsed_max.rows_lost, u64::MAX);

    // 3. Non-finite JSON numbers and invalid RFC 8259 number syntax must be rejected.
    let inf_num = base_json.replace(
        "\"qpc_utc_drift_ms\":0.500000",
        "\"qpc_utc_drift_ms\":1e500",
    );
    assert!(BenchmarkReport::from_json(&inf_num).is_err());
    for bad_num in [".5", "+1.0", "01", "1.", "--1"] {
        let mutated = base_json.replace("0.500000", bad_num);
        assert!(
            BenchmarkReport::from_json(&mutated).is_err(),
            "malformed JSON number `{bad_num}` should fail"
        );
    }

    // 4. Escape round-trip with control chars (< 0x20), quotes, backslashes, and 4-byte UTF-8.
    let report_ctrl = BenchmarkReport::from_frame_times(
        "run\x07\x08\x0c\x1b\n\t\"\\",
        "rig-\u{1F680}",
        "vulkan",
        1280,
        720,
        true,
        0,
        0.0,
        &[16.0, 16.5],
    )
    .expect("valid report with control chars");
    let ctrl_json = report_ctrl.to_json();
    let ctrl_parsed =
        BenchmarkReport::from_json(&ctrl_json).expect("control-char JSON round-trips");
    assert_eq!(ctrl_parsed.run_id, report_ctrl.run_id);
    assert_eq!(ctrl_parsed.rig_label, report_ctrl.rig_label);

    // UTF-16 surrogate pair escape in JSON must decode cleanly, while lone surrogates fail.
    let rocket_json = base_json.replace("fuzz-run-001", "run-\\uD83D\\uDE80");
    let rocket_parsed = BenchmarkReport::from_json(&rocket_json).expect("surrogate pair parses");
    assert_eq!(rocket_parsed.run_id, "run-\u{1F680}");

    for bad_esc in [
        "\\uD800",
        "\\uDC00",
        "\\uD83D\\u0041",
        "\\u12",
        "\\uZZZZ",
        "\\x41",
    ] {
        let bad_json = base_json.replace("fuzz-run-001", bad_esc);
        assert!(
            BenchmarkReport::from_json(&bad_json).is_err(),
            "bad escape `{bad_esc}` must fail"
        );
    }

    // 5. compute_frame_stats overflow and NaN/Inf regressions.
    let huge = compute_frame_stats(&[1e308, 1e308, 1e308]).expect("huge uniform frames succeed");
    assert!(huge.mean_frame_ms.is_finite());
    assert!(huge.std_dev_ms.is_finite());
    assert_eq!(huge.std_dev_ms, 0.0);
    assert_eq!(huge.stability_score, 1.0);

    let wide = compute_frame_stats(&[1e200, 1.0, 1e200]).expect("wide-range frames succeed");
    assert!(wide.mean_frame_ms.is_finite());
    assert!(wide.std_dev_ms.is_finite());
    assert!((0.0..=1.0).contains(&wide.stability_score));

    // Sub-picosecond duration that overflows 1000.0 / ms to Inf must error cleanly.
    let tiny_err = compute_frame_stats(&[1e-308]).expect_err("sub-1e-305 ms overflows FPS");
    assert_eq!(tiny_err.kind(), ErrorKind::InvalidInput);

    // Manually constructed non-finite BenchmarkReport must never emit invalid NaN/inf JSON.
    let poisoned = BenchmarkReport {
        schema_version: SCHEMA_VERSION,
        run_id: "poison".to_owned(),
        rig_label: "rig".to_owned(),
        backend: "vulkan".to_owned(),
        width: 640,
        height: 480,
        rt_enabled: false,
        rows_lost: 0,
        qpc_utc_drift_ms: f64::NAN,
        stats: FrameStats {
            sample_count: 1,
            mean_frame_ms: f64::INFINITY,
            mean_fps: 60.0,
            p50_frame_ms: 16.6,
            p95_frame_ms: 16.6,
            p99_frame_ms: 16.6,
            p99_9_frame_ms: 16.6,
            one_percent_low_fps: 60.0,
            point_one_percent_low_fps: 60.0,
            min_frame_ms: 16.6,
            max_frame_ms: 16.6,
            std_dev_ms: f64::NAN,
            stability_score: 1.0,
        },
    };
    let poisoned_json = poisoned.to_json();
    assert!(!poisoned_json.contains("NaN"));
    assert!(!poisoned_json.contains("inf"));

    // 6. ABBA regressions: pairs_n DoS cap, f64::MAX midpoint/mean overflow, extreme ratio.
    let huge_cfg = AbbaConfig {
        pairs_n: usize::MAX,
        ..Default::default()
    };
    assert!(huge_cfg.validate().is_err());
    assert!(run_abba_benchmark(huge_cfg, |_, _| Ok(10.0), |_, _| Ok(10.0)).is_err());
    const { assert!(MAX_ABBA_PAIRS >= 1_000) };

    let obs = AbbaPairObservation {
        pair_index: 0,
        a1: 1e308,
        b1: 1e308,
        b2: 1e308,
        a2: 1e308,
    };
    assert!(obs.pair_a_mean().is_finite());
    assert!(obs.pair_b_mean().is_finite());
    assert_eq!(obs.pair_diff(), 0.0);

    let (med, q1, q3, iqr) = exact_median_and_quartiles(&[1e308, 1e308, 1e308, 1e308]);
    assert!(med.is_finite() && q1.is_finite() && q3.is_finite() && iqr.is_finite());

    let huge_pairs = vec![obs; 3];
    let huge_abba = evaluate_abba_pairs(AbbaConfig::default(), &huge_pairs)
        .expect("uniform 1e308 ABBA pairs succeed cleanly");
    assert!(huge_abba.baseline_a.mean.is_finite());
    let huge_orvia = huge_abba
        .to_orvia_knowledge_json("huge", "commit", "linux", "x86_64", "cpu")
        .expect("huge ABBA OrviaKnowledge JSON is valid");
    assert_valid_orvia_knowledge_json(&huge_orvia).expect("valid JSON");

    let extreme_ratio_pairs = vec![
        AbbaPairObservation {
            pair_index: 0,
            a1: 1e-12,
            b1: 1e308,
            b2: 1e308,
            a2: 1e-12,
        };
        3
    ];
    assert!(evaluate_abba_pairs(AbbaConfig::default(), &extreme_ratio_pairs).is_err());

    // 7. FramePaceTarget boundaries.
    assert_eq!(FramePaceTarget::CustomFps(0).target_fps(), 1);
    assert!(FramePaceTarget::CustomFps(u32::MAX).frame_period_ns() >= 1);

    // 8. Negative zero rejected for unsigned integer fields.
    let neg_zero_rows = base_json.replace("\"rows_lost\":0", "\"rows_lost\":-0");
    assert!(BenchmarkReport::from_json(&neg_zero_rows).is_err());

    // 9. Inverted min_frame_ms > max_frame_ms rejected in BenchmarkReport::from_json.
    let inverted = base_json
        .replace("\"min_frame_ms\":8.000000", "\"min_frame_ms\":99.000000")
        .replace("\"max_frame_ms\":12.000000", "\"max_frame_ms\":1.000000");
    assert!(BenchmarkReport::from_json(&inverted).is_err());

    // 10. Flat JSON node bomb rejected cleanly.
    let node_bomb = format!("[{}]", "0,".repeat(500_005) + "0");
    assert!(BenchmarkReport::from_json(&node_bomb).is_err());
    assert!(assert_valid_orvia_knowledge_json(&node_bomb).is_err());

    // 11. Huge 1e308 ABBA OrviaKnowledge export stays compact (scientific notation).
    assert!(
        huge_orvia.len() < 4096,
        "huge ABBA OrviaKnowledge JSON expanded unexpectedly: {} bytes",
        huge_orvia.len()
    );

    // 12. Single-element and empty compute_frame_stats edge cases.
    assert!(compute_frame_stats(&[]).is_err());
    let single = compute_frame_stats(&[16.0]).expect("single sample succeeds");
    assert_eq!(single.sample_count, 1);
    assert_eq!(single.min_frame_ms, 16.0);
    assert_eq!(single.max_frame_ms, 16.0);
    assert_eq!(single.std_dev_ms, 0.0);
    assert_eq!(single.stability_score, 1.0);
}

#[test]
fn bench_json_and_stats_deterministic_fuzz_under_one_second() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0151_B34C_CAFE_0001);

    let base_report_json = valid_sample_report().to_json();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "fuzz-orvia-seed",
        "AnotherLayer",
        "fuzz",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    rec.record_frame_sample(16.5, 100, 1000, 1, 0);
    let base_bundle = export_flight_bundle(&rec, 8).expect("base bundle");
    assert_valid_orvia_knowledge_json(&base_bundle.orvia_knowledge_json).expect("valid base orvia");

    // 1. Fuzz BenchmarkReport::from_json and assert_valid_orvia_knowledge_json with mutated & wild JSON.
    let json_frags = [
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        "\"",
        "\\",
        "\\u0000",
        "\\uD800",
        "\\n",
        "true",
        "false",
        "null",
        "0",
        "-1",
        "1e500",
        "4294967297",
        "\"0.1\"",
        "\"shared\"",
        " ",
        "\t",
        "\r",
        "\n",
    ];
    for i in 0..2000 {
        let candidate = if (i & 1) == 0 {
            rng.mutate_json(&base_report_json)
        } else if (i % 3) == 0 {
            rng.mutate_json(&base_bundle.orvia_knowledge_json)
        } else {
            rng.random_adversarial_text(&json_frags, 256)
        };
        if let Ok(parsed) = BenchmarkReport::from_json(&candidate) {
            assert_eq!(parsed.schema_version, SCHEMA_VERSION);
            assert!(parsed.width > 0 && parsed.height > 0);
            assert!(parsed.qpc_utc_drift_ms.is_finite() && parsed.qpc_utc_drift_ms >= 0.0);
            assert!(parsed.stats.sample_count > 0);
            assert!(parsed.stats.mean_frame_ms.is_finite() && parsed.stats.mean_frame_ms > 0.0);
            assert!((0.0..=1.0).contains(&parsed.stats.stability_score));
        }
        let _ = assert_valid_orvia_knowledge_json(&candidate);
    }

    // 2. Fuzz compute_frame_stats & BenchmarkReport round-trips.
    let text_frags = ["\"", "\\", "\n", "\t", "\x1b", "run", "a", "\u{1F600}", "0"];
    for i in 0..1000 {
        let len = rng.next_usize(32);
        let mut samples = Vec::with_capacity(len);
        for _ in 0..len {
            let v = if (i % 4) == 0 {
                rng.next_f64_wild()
            } else {
                rng.next_f64_pos()
            };
            samples.push(v);
        }

        if let Ok(st) = compute_frame_stats(&samples) {
            assert_eq!(st.sample_count, len);
            assert!(st.mean_frame_ms.is_finite() && st.mean_frame_ms > 0.0);
            assert!(st.mean_fps.is_finite() && st.mean_fps > 0.0);
            assert!(st.one_percent_low_fps.is_finite() && st.one_percent_low_fps > 0.0);
            assert!(st.point_one_percent_low_fps.is_finite() && st.point_one_percent_low_fps > 0.0);
            assert!(st.std_dev_ms.is_finite() && st.std_dev_ms >= 0.0);
            assert!((0.0..=1.0).contains(&st.stability_score));
            assert!(st.min_frame_ms <= st.p50_frame_ms);
            assert!(st.p50_frame_ms <= st.p95_frame_ms);
            assert!(st.p95_frame_ms <= st.p99_frame_ms);
            assert!(st.p99_frame_ms <= st.p99_9_frame_ms);
            assert!(st.p99_9_frame_ms <= st.max_frame_ms);
            assert!(st.point_one_percent_low_fps <= st.one_percent_low_fps + 1e-9);
        }

        let run_id = rng.random_adversarial_text(&text_frags, 32);
        let rig = rng.random_adversarial_text(&text_frags, 32);
        let backend = rng.random_adversarial_text(&text_frags, 24);
        let w = (rng.next_u64() % 4096) as u32;
        let h = (rng.next_u64() % 2160) as u32;
        let drift = rng.next_f64_wild();
        if let Ok(rep) = BenchmarkReport::from_frame_times(
            run_id,
            rig,
            backend,
            w,
            h,
            (i & 1) == 0,
            rng.next_u64(),
            drift,
            &samples,
        ) {
            let json = rep.to_json();
            let decoded = BenchmarkReport::from_json(&json)
                .unwrap_or_else(|e| panic!("valid report failed round-trip: {e}\njson={json}"));
            assert_eq!(decoded.schema_version, SCHEMA_VERSION);
            assert_eq!(decoded.run_id, rep.run_id);
            assert_eq!(decoded.rig_label, rep.rig_label);
            assert_eq!(decoded.backend, rep.backend);
            assert_eq!(decoded.width, rep.width);
            assert_eq!(decoded.height, rep.height);
            assert_eq!(decoded.rows_lost, rep.rows_lost);
        }
    }

    // 3. Fuzz exact_median_and_quartiles, evaluate_abba_pairs, run_abba_benchmark, and FlightRecorder export.
    for i in 0..800 {
        let len = rng.next_usize(24);
        let vals: Vec<f64> = (0..len).map(|_| rng.next_f64_wild()).collect();
        let (med, q1, q3, iqr) = exact_median_and_quartiles(&vals);
        if vals.iter().all(|v| v.is_finite()) && len > 0 {
            assert!(med.is_finite());
            assert!(q1.is_finite());
            assert!(q3.is_finite());
            assert!(iqr >= 0.0 || iqr.is_infinite());
        }

        let pair_count = rng.next_usize(8);
        let pairs: Vec<AbbaPairObservation> = (0..pair_count)
            .map(|idx| AbbaPairObservation {
                pair_index: idx,
                a1: if (i % 5) == 0 {
                    rng.next_f64_wild()
                } else {
                    rng.next_f64_pos()
                },
                b1: if (i % 5) == 0 {
                    rng.next_f64_wild()
                } else {
                    rng.next_f64_pos()
                },
                b2: if (i % 5) == 0 {
                    rng.next_f64_wild()
                } else {
                    rng.next_f64_pos()
                },
                a2: if (i % 5) == 0 {
                    rng.next_f64_wild()
                } else {
                    rng.next_f64_pos()
                },
            })
            .collect();

        let cfg = AbbaConfig {
            benchmark_id: rng.random_adversarial_text(&text_frags, 24),
            metric_name: rng.random_adversarial_text(&text_frags, 24),
            metric_unit: rng.random_adversarial_text(&text_frags, 16),
            label_a: rng.random_adversarial_text(&text_frags, 16),
            label_b: rng.random_adversarial_text(&text_frags, 16),
            pairs_n: rng.next_usize(8),
            lower_is_better: (i & 1) == 0,
            min_effect_pct: if (i % 7) == 0 {
                rng.next_f64_wild()
            } else {
                1.5
            },
            min_snr_over_iqr: if (i % 9) == 0 {
                rng.next_f64_wild()
            } else {
                1.25
            },
        };

        if let Ok(abba_rep) = evaluate_abba_pairs(cfg.clone(), &pairs) {
            assert!(abba_rep.median_delta.is_finite());
            assert!(abba_rep.relative_delta_pct.is_finite());
            assert!(abba_rep.improvement_pct.is_finite());
            assert!(abba_rep.paired_diff_mad.is_finite() && abba_rep.paired_diff_mad >= 0.0);
            assert!(
                abba_rep.paired_diff_std_dev.is_finite() && abba_rep.paired_diff_std_dev >= 0.0
            );
            assert!(abba_rep.welch_df.is_finite() && abba_rep.welch_df >= 1.0);
            assert!(abba_rep.paired_mean_ci95.low.is_finite());
            assert!(abba_rep.paired_mean_ci95.high.is_finite());
            assert!(abba_rep.paired_mean_ci95.low <= abba_rep.paired_mean_ci95.high);
            assert!(abba_rep.bootstrap_median_ci95.low.is_finite());
            assert!(abba_rep.bootstrap_median_ci95.high.is_finite());
            assert!(abba_rep.bootstrap_median_ci95.low <= abba_rep.bootstrap_median_ci95.high);
            if let Some(t) = abba_rep.paired_t_stat {
                assert!(t.is_finite());
            }
            if let Some(t) = abba_rep.welch_t_stat {
                assert!(t.is_finite());
            }
            assert!((0.0..=1.0).contains(&abba_rep.pair_direction_consistency));
            let raw_json = abba_rep.to_json();
            assert!(!raw_json.contains("NaN"));
            assert!(!raw_json.contains("inf"));
            let orvia = abba_rep
                .to_orvia_knowledge_json(
                    &rng.random_adversarial_text(&text_frags, 16),
                    "fuzz-sha",
                    "linux",
                    "x86_64",
                    &rng.random_adversarial_text(&text_frags, 24),
                )
                .expect("evaluated ABBA report must export valid OrviaKnowledge JSON");
            assert_valid_orvia_knowledge_json(&orvia).expect("valid OrviaKnowledge JSON");
        }

        let mut rng_a = rng.clone();
        let mut rng_b = SplitMix64::new(rng.next_u64());
        let _ = run_abba_benchmark(
            cfg,
            |_, _| Ok(rng_a.next_f64_wild()),
            |_, _| Ok(rng_b.next_f64_wild()),
        );
    }

    // 4. FlightRecorder telemetry bundle fuzzing with adversarial event fields.
    let fuzz_rec = FlightRecorder::new(ProvenanceMetadata::new(
        "fuzz-flight-01",
        "AnotherLayer",
        "fuzz",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    for i in 0..64 {
        let mut fields = BTreeMap::new();
        fields.insert(
            rng.random_adversarial_text(&text_frags, 16),
            TelemetryValue::F64(rng.next_f64_wild()),
        );
        fuzz_rec.emit_event(
            SubsystemDomain::Rhi,
            "fuzz.bench",
            None,
            rng.random_adversarial_text(&text_frags, 48),
            fields,
        );
        if (i & 3) == 0 {
            fuzz_rec.record_frame_sample(rng.next_f64_wild(), 10, 20, 1, 0);
        }
    }
    let bundle = export_flight_bundle(&fuzz_rec, 32).expect("lossless fuzz bundle");
    assert_eq!(bundle.rows_lost, 0);
    assert_valid_orvia_knowledge_json(&bundle.orvia_knowledge_json).expect("valid flight orvia");

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "bench_fuzz_hardening exceeded 30.0s budget: {:?}",
        start.elapsed()
    );
}

#[test]
fn entry330_exact_percentiles_abba_confidence_and_2500_fuzz_cases() {
    // 1. Exact integer rational ranks eliminate binary float drift for p50/p95/p99/p99.9.
    for n in [58usize, 140, 290, 300, 700, 1000, 3000, 7000] {
        let samples: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let st = compute_frame_stats(&samples).expect("ascending frame sequence");
        let rank = |num: u128, den: u128| -> f64 {
            let idx = (n as u128).saturating_mul(num).div_ceil(den) as usize;
            idx.clamp(1, n) as f64
        };
        assert_eq!(st.p50_frame_ms, rank(500, 1000));
        assert_eq!(st.p95_frame_ms, rank(950, 1000));
        assert_eq!(st.p99_frame_ms, rank(990, 1000));
        assert_eq!(st.p99_9_frame_ms, rank(999, 1000));
        assert!(st.min_frame_ms <= st.p50_frame_ms);
        assert!(st.p50_frame_ms <= st.p95_frame_ms);
        assert!(st.p95_frame_ms <= st.p99_frame_ms);
        assert!(st.p99_frame_ms <= st.p99_9_frame_ms);
        assert!(st.p99_9_frame_ms <= st.max_frame_ms);
        assert!(st.point_one_percent_low_fps <= st.one_percent_low_fps + 1e-9);
    }

    // 2. Duplicate JSON keys and out-of-order percentile fields must be rejected cleanly.
    let base_json = valid_sample_report().to_json();
    let dup_key = base_json.replacen("\"width\":1920,", "\"width\":1920,\"width\":1920,", 1);
    assert!(BenchmarkReport::from_json(&dup_key).is_err());

    let bad_p99_9 = base_json.replace(
        "\"p99_9_frame_ms\":12.000000",
        "\"p99_9_frame_ms\":1.000000",
    );
    assert!(BenchmarkReport::from_json(&bad_p99_9).is_err());

    // Older schema_version 1 payload without p99_9_frame_ms still decodes safely.
    let legacy_json = base_json.replace(",\"p99_9_frame_ms\":12.000000", "");
    let legacy_decoded = BenchmarkReport::from_json(&legacy_json).expect("legacy JSON decodes");
    assert_eq!(
        legacy_decoded.stats.p99_9_frame_ms,
        legacy_decoded.stats.max_frame_ms
    );

    // 3. ABBA zero-variance constant diffs report None for t-stats and tight exact CIs.
    let const_pairs = vec![
        AbbaPairObservation {
            pair_index: 0,
            a1: 10.0,
            b1: 8.0,
            b2: 8.0,
            a2: 10.0,
        };
        4
    ];
    let const_rep = evaluate_abba_pairs(AbbaConfig::default(), &const_pairs).expect("const ABBA");
    assert_eq!(const_rep.paired_t_stat, None);
    assert_eq!(const_rep.welch_t_stat, None);
    assert_eq!(const_rep.baseline_a.mad, 0.0);
    assert_eq!(const_rep.candidate_b.mad, 0.0);
    assert_eq!(const_rep.paired_mean_ci95.low, -2.0);
    assert_eq!(const_rep.paired_mean_ci95.high, -2.0);
    assert_eq!(const_rep.bootstrap_median_ci95.low, -2.0);
    assert_eq!(const_rep.bootstrap_median_ci95.high, -2.0);
    assert!(const_rep.is_statistically_significant);
    assert_eq!(const_rep.verdict, al_bench::AbbaVerdict::SignificantGain);
    let const_json = const_rep.to_json();
    assert!(const_json.contains("\"paired_t_stat\":null"));
    assert!(const_json.contains("\"welch_t_stat\":null"));
    assert!(!const_json.contains("NaN"));
    assert!(!const_json.contains("inf"));

    // 4. High pair-count (> 512) triggers asymptotic binomial order-statistic 95% median CI.
    let large_pairs: Vec<AbbaPairObservation> = (0..600)
        .map(|i| {
            let drift = (i as f64) * 0.001;
            let jitter = ((i % 7) as f64) * 0.05;
            AbbaPairObservation {
                pair_index: i,
                a1: 10.0 + drift + jitter,
                b1: 12.0 + drift + jitter,
                b2: 12.02 + drift + jitter,
                a2: 10.02 + drift + jitter,
            }
        })
        .collect();
    let large_cfg = AbbaConfig {
        pairs_n: 600,
        ..Default::default()
    };
    let large_rep = evaluate_abba_pairs(large_cfg, &large_pairs).expect("600-pair ABBA");
    assert!(large_rep.paired_mean_ci95.low > 1.9);
    assert!(large_rep.bootstrap_median_ci95.low > 1.9);
    assert!(large_rep.is_statistically_significant);
    assert_eq!(
        large_rep.verdict,
        al_bench::AbbaVerdict::SignificantRegression
    );

    // 5. Small-N noisy spread where CI crosses zero must never trigger a false verdict.
    let ambiguous_pairs = vec![
        AbbaPairObservation {
            pair_index: 0,
            a1: 10.0,
            b1: 10.5,
            b2: 10.5,
            a2: 10.0,
        },
        AbbaPairObservation {
            pair_index: 1,
            a1: 10.0,
            b1: 11.5,
            b2: 11.5,
            a2: 10.0,
        },
        AbbaPairObservation {
            pair_index: 2,
            a1: 10.0,
            b1: 12.5,
            b2: 12.5,
            a2: 10.0,
        },
    ];
    let amb_rep = evaluate_abba_pairs(AbbaConfig::default(), &ambiguous_pairs).expect("ambiguous");
    assert!(amb_rep.paired_mean_ci95.low < 0.0 && amb_rep.paired_mean_ci95.high > 0.0);
    assert!(!amb_rep.is_statistically_significant);
    assert_eq!(amb_rep.verdict, al_bench::AbbaVerdict::NoisyInconclusive);

    // 6. 2,500 deterministic fuzz cases checking percentiles, ABBA CIs, and JSON determinism.
    let mut rng = SplitMix64::new(0x0330_BE4C_CAFE_2500);
    for case in 0..2_500usize {
        if case < 1_500 {
            let len = 1 + rng.next_usize(128);
            let mut frames = Vec::with_capacity(len);
            for _ in 0..len {
                let v = if (case % 5) == 0 {
                    rng.next_f64_wild()
                } else {
                    rng.next_f64_pos()
                };
                frames.push(v);
            }
            if let Ok(st) = compute_frame_stats(&frames) {
                assert!(st.min_frame_ms <= st.p50_frame_ms);
                assert!(st.p50_frame_ms <= st.p95_frame_ms);
                assert!(st.p95_frame_ms <= st.p99_frame_ms);
                assert!(st.p99_frame_ms <= st.p99_9_frame_ms);
                assert!(st.p99_9_frame_ms <= st.max_frame_ms);
                assert!(st.one_percent_low_fps.is_finite() && st.one_percent_low_fps > 0.0);
                assert!(
                    st.point_one_percent_low_fps.is_finite()
                        && st.point_one_percent_low_fps > 0.0
                        && st.point_one_percent_low_fps <= st.one_percent_low_fps + 1e-9
                );
            }
        } else {
            let pair_n = 3 + rng.next_usize(12);
            let pairs: Vec<AbbaPairObservation> = (0..pair_n)
                .map(|idx| AbbaPairObservation {
                    pair_index: idx,
                    a1: rng.next_f64_pos(),
                    b1: rng.next_f64_pos(),
                    b2: rng.next_f64_pos(),
                    a2: rng.next_f64_pos(),
                })
                .collect();
            let cfg = AbbaConfig {
                pairs_n: pair_n,
                lower_is_better: (case & 1) == 0,
                ..Default::default()
            };
            if let Ok(rep1) = evaluate_abba_pairs(cfg.clone(), &pairs) {
                let rep2 = evaluate_abba_pairs(cfg, &pairs).expect("deterministic replay");
                assert_eq!(rep1.bootstrap_median_ci95, rep2.bootstrap_median_ci95);
                assert_eq!(rep1.paired_mean_ci95, rep2.paired_mean_ci95);
                assert_eq!(rep1.verdict, rep2.verdict);
                assert!(rep1.paired_mean_ci95.low <= rep1.paired_mean_ci95.high);
                assert!(rep1.bootstrap_median_ci95.low <= rep1.bootstrap_median_ci95.high);
                if rep1.is_statistically_significant {
                    assert!(rep1.paired_mean_ci95.excludes_zero());
                    assert!(rep1.bootstrap_median_ci95.excludes_zero());
                }
                let j = rep1.to_json();
                assert!(!j.contains("NaN"));
                assert!(!j.contains("inf"));
            }
        }
    }
}
