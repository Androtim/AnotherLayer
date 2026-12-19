//! Paired `A-B-B-A` statistical benchmark runner & evaluator (`crates/al-bench/src/abba.rs`).
//!
//! Enforces `N >= 3` paired `A-B-B-A` execution order to cancel thermal drift and OS background
//! bias, computes exact median, IQR (interquartile range), mean, 1% low, relative delta %, and a
//! noise-aware verdict (`SignificantGain`, `SignificantRegression`, `NoisyInconclusive`), and
//! exports sanitized `OrviaKnowledge v0.1` benchmark records.

use crate::{
    assert_valid_orvia_knowledge_json, escape_json, finite_or_zero, format_json_f64_compact,
    write_json_f64,
};
use al_core::AlError;
use std::fmt::Write as _;

/// Minimum number of paired `A-B-B-A` blocks required for valid statistical evaluation.
pub const MIN_ABBA_PAIRS: usize = 3;

/// Safety cap on `pairs_n` to prevent unbounded allocation in [`run_abba_benchmark`].
pub const MAX_ABBA_PAIRS: usize = 1_000_000;

/// Configuration for a paired `A-B-B-A` benchmark comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct AbbaConfig {
    pub benchmark_id: String,
    pub metric_name: String,
    pub metric_unit: String,
    pub label_a: String,
    pub label_b: String,
    pub pairs_n: usize,
    /// `true` for latencies/VRAM bytes where smaller values are better; `false` for FPS/throughput.
    pub lower_is_better: bool,
    /// Minimum relative median change (%) required to overcome baseline noise floor.
    pub min_effect_pct: f64,
    /// Minimum signal-to-noise ratio `|b_median - a_median| / combined_iqr` required for significance.
    pub min_snr_over_iqr: f64,
}

impl Default for AbbaConfig {
    fn default() -> Self {
        Self {
            benchmark_id: "al-abba-bench".to_owned(),
            metric_name: "gpu_time_ms".to_owned(),
            metric_unit: "ms".to_owned(),
            label_a: "baseline".to_owned(),
            label_b: "candidate".to_owned(),
            pairs_n: MIN_ABBA_PAIRS,
            lower_is_better: true,
            min_effect_pct: 1.5,
            min_snr_over_iqr: 1.25,
        }
    }
}

impl AbbaConfig {
    /// Validates `N >= 3` and finite threshold parameters.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.pairs_n < MIN_ABBA_PAIRS || self.pairs_n > MAX_ABBA_PAIRS {
            return Err(AlError::invalid_input(
                "al-bench::abba",
                format!(
                    "paired ABBA requires {MIN_ABBA_PAIRS} <= pairs_n <= {MAX_ABBA_PAIRS}, got {}",
                    self.pairs_n
                ),
            ));
        }
        if self.benchmark_id.trim().is_empty()
            || self.metric_name.trim().is_empty()
            || self.metric_unit.trim().is_empty()
            || self.label_a.trim().is_empty()
            || self.label_b.trim().is_empty()
        {
            return Err(AlError::invalid_input(
                "al-bench::abba",
                "benchmark_id, metric_name, metric_unit, and labels must be non-empty",
            ));
        }
        if !self.min_effect_pct.is_finite()
            || self.min_effect_pct < 0.0
            || !self.min_snr_over_iqr.is_finite()
            || self.min_snr_over_iqr <= 0.0
        {
            return Err(AlError::invalid_input(
                "al-bench::abba",
                "min_effect_pct must be >= 0 and min_snr_over_iqr must be > 0",
            ));
        }
        Ok(())
    }
}

/// Single `A-B-B-A` paired block containing the four ordered run measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbbaPairObservation {
    pub pair_index: usize,
    pub a1: f64,
    pub b1: f64,
    pub b2: f64,
    pub a2: f64,
}

impl AbbaPairObservation {
    /// Per-pair mean of `A` runs (`(a1 + a2) / 2`) without intermediate sum overflow.
    #[must_use]
    pub fn pair_a_mean(&self) -> f64 {
        safe_midpoint(self.a1, self.a2)
    }

    /// Per-pair mean of `B` runs (`(b1 + b2) / 2`) without intermediate sum overflow.
    #[must_use]
    pub fn pair_b_mean(&self) -> f64 {
        safe_midpoint(self.b1, self.b2)
    }

    /// Per-pair delta `B - A`.
    #[must_use]
    pub fn pair_diff(&self) -> f64 {
        self.pair_b_mean() - self.pair_a_mean()
    }
}

/// Summary distribution metrics for one variant (`A` or `B`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbbaGroupStats {
    pub sample_count: usize,
    pub median: f64,
    pub q1: f64,
    pub q3: f64,
    pub iqr: f64,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    /// Worst 1% tail mean (largest 1% when `lower_is_better == true`; smallest 1% otherwise).
    pub one_percent_low: f64,
}

/// Noise-aware verdict comparing candidate `B` against baseline `A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbbaVerdict {
    SignificantGain,
    SignificantRegression,
    NoisyInconclusive,
}

impl AbbaVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SignificantGain => "SignificantGain",
            Self::SignificantRegression => "SignificantRegression",
            Self::NoisyInconclusive => "NoisyInconclusive",
        }
    }
}

/// Complete statistical evaluation of an `N >= 3` paired `A-B-B-A` benchmark.
#[derive(Debug, Clone, PartialEq)]
pub struct AbbaReport {
    pub config: AbbaConfig,
    pub pairs_n: usize,
    pub pairs: Vec<AbbaPairObservation>,
    pub baseline_a: AbbaGroupStats,
    pub candidate_b: AbbaGroupStats,
    /// `candidate_b.median - baseline_a.median`.
    pub median_delta: f64,
    /// Signed relative change `((b_median - a_median) / |a_median|) * 100.0`.
    pub relative_delta_pct: f64,
    /// Improvement percentage oriented so positive values mean `B` improved over `A`.
    pub improvement_pct: f64,
    pub paired_diff_median: f64,
    pub paired_diff_iqr: f64,
    /// Fraction `[0.0, 1.0]` of ABBA blocks agreeing on the direction of change.
    pub pair_direction_consistency: f64,
    pub verdict: AbbaVerdict,
}

impl AbbaReport {
    /// Exports a sanitized `OrviaKnowledge v0.1` benchmark record (`schema_version: "0.1"`).
    pub fn to_orvia_knowledge_json(
        &self,
        run_id: &str,
        build_commit: &str,
        target_os: &str,
        target_arch: &str,
        hardware_label: &str,
    ) -> Result<String, AlError> {
        let mut out = String::with_capacity(2048);
        let safe_id = format!(
            "al-abba-{}",
            sanitize_slug(&format!("{run_id}-{}", self.config.benchmark_id))
        );
        let summary = format!(
            "Paired ABBA (N={}) `{}` vs `{}` on {} ({}): median {} -> {} {} ({:+.2}%), IQR {} vs {}, verdict={}.",
            self.pairs_n,
            self.config.label_a,
            self.config.label_b,
            self.config.metric_name,
            hardware_label,
            format_json_f64_compact(self.baseline_a.median),
            format_json_f64_compact(self.candidate_b.median),
            self.config.metric_unit,
            finite_or_zero(self.relative_delta_pct),
            format_json_f64_compact(self.baseline_a.iqr),
            format_json_f64_compact(self.candidate_b.iqr),
            self.verdict.as_str()
        );

        out.push_str("{\n");
        out.push_str("  \"schema_version\": \"0.1\",\n");
        let _ = writeln!(out, "  \"id\": \"{}\",", escape_json(&safe_id));
        out.push_str("  \"project\": \"shared\",\n");
        out.push_str("  \"kind\": \"benchmark\",\n");
        let _ = writeln!(
            out,
            "  \"title\": \"AnotherLayer Paired ABBA: {} ({} vs {})\",",
            escape_json(&self.config.benchmark_id),
            escape_json(&self.config.label_a),
            escape_json(&self.config.label_b)
        );
        out.push_str("  \"status\": \"reproduced\",\n");
        let _ = writeln!(out, "  \"summary\": \"{}\",", escape_json(&summary));

        out.push_str("  \"provenance\": [\n");
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "      \"reference\": \"al:abba:{}:{}\",",
            escape_json(&sanitize_slug(run_id)),
            escape_json(&sanitize_slug(&self.config.benchmark_id))
        );
        let _ = writeln!(out, "      \"commit\": \"{}\",", escape_json(build_commit));
        out.push_str("      \"date\": null,\n");
        out.push_str("      \"sha256\": null\n");
        out.push_str("    }\n");
        out.push_str("  ],\n");

        out.push_str("  \"conditions\": {\n");
        let _ = writeln!(out, "    \"pairs_n\": {},", self.pairs_n);
        let _ = writeln!(
            out,
            "    \"label_a\": \"{}\",",
            escape_json(&self.config.label_a)
        );
        let _ = writeln!(
            out,
            "    \"label_b\": \"{}\",",
            escape_json(&self.config.label_b)
        );
        let _ = writeln!(
            out,
            "    \"lower_is_better\": {},",
            self.config.lower_is_better
        );
        let _ = writeln!(out, "    \"verdict\": \"{}\",", self.verdict.as_str());
        let _ = writeln!(out, "    \"target_os\": \"{}\",", escape_json(target_os));
        let _ = writeln!(
            out,
            "    \"target_arch\": \"{}\",",
            escape_json(target_arch)
        );
        let _ = writeln!(out, "    \"hardware\": \"{}\"", escape_json(hardware_label));
        out.push_str("  },\n");

        let unit = escape_json(&self.config.metric_unit);
        let metrics: Vec<(&str, &str, f64)> = vec![
            ("baseline_a_median", &unit, self.baseline_a.median),
            ("baseline_a_iqr", &unit, self.baseline_a.iqr),
            ("baseline_a_mean", &unit, self.baseline_a.mean),
            (
                "baseline_a_1pct_low",
                &unit,
                self.baseline_a.one_percent_low,
            ),
            ("candidate_b_median", &unit, self.candidate_b.median),
            ("candidate_b_iqr", &unit, self.candidate_b.iqr),
            ("candidate_b_mean", &unit, self.candidate_b.mean),
            (
                "candidate_b_1pct_low",
                &unit,
                self.candidate_b.one_percent_low,
            ),
            ("relative_delta_pct", "percent", self.relative_delta_pct),
            ("improvement_pct", "percent", self.improvement_pct),
            ("paired_diff_median", &unit, self.paired_diff_median),
            ("paired_diff_iqr", &unit, self.paired_diff_iqr),
            (
                "pair_direction_consistency",
                "ratio_0_1",
                self.pair_direction_consistency,
            ),
        ];

        out.push_str("  \"metrics\": [\n");
        for (idx, (name, m_unit, val)) in metrics.iter().enumerate() {
            let comma = if idx + 1 < metrics.len() { "," } else { "" };
            let _ = write!(
                out,
                "    {{ \"name\": \"{name}\", \"unit\": \"{m_unit}\", \"value\": "
            );
            write_json_f64(&mut out, *val);
            let _ = writeln!(out, " }}{comma}");
        }
        out.push_str("  ],\n");

        out.push_str("  \"limitations\": [\n");
        out.push_str("    \"Executed in paired A-B-B-A order on a single host configuration; absolute local paths omitted.\"\n");
        out.push_str("  ],\n");
        out.push_str("  \"confidence\": 1.0\n");
        out.push_str("}\n");

        assert_valid_orvia_knowledge_json(&out)?;
        Ok(out)
    }
}

/// Executes `config.pairs_n` (`>= 3`) paired `A -> B -> B -> A` runs and evaluates
/// median, IQR, mean, 1% low, relative delta %, and noise-aware verdict.
pub fn run_abba_benchmark<FA, FB>(
    config: AbbaConfig,
    mut run_a: FA,
    mut run_b: FB,
) -> Result<AbbaReport, AlError>
where
    FA: FnMut(usize, u8) -> Result<f64, AlError>,
    FB: FnMut(usize, u8) -> Result<f64, AlError>,
{
    config.validate()?;
    let mut pairs = Vec::with_capacity(config.pairs_n);
    for pair_idx in 0..config.pairs_n {
        let a1 = run_a(pair_idx, 0)?;
        let b1 = run_b(pair_idx, 0)?;
        let b2 = run_b(pair_idx, 1)?;
        let a2 = run_a(pair_idx, 1)?;
        pairs.push(AbbaPairObservation {
            pair_index: pair_idx,
            a1,
            b1,
            b2,
            a2,
        });
    }
    evaluate_abba_pairs(config, &pairs)
}

/// Evaluates pre-collected `A-B-B-A` paired observations.
pub fn evaluate_abba_pairs(
    config: AbbaConfig,
    pairs: &[AbbaPairObservation],
) -> Result<AbbaReport, AlError> {
    config.validate()?;
    if pairs.len() < config.pairs_n || pairs.len() > MAX_ABBA_PAIRS {
        return Err(AlError::invalid_input(
            "al-bench::abba",
            format!(
                "expected {} <= pairs.len() <= {MAX_ABBA_PAIRS}, got {}",
                config.pairs_n,
                pairs.len()
            ),
        ));
    }

    let sample_cap = pairs
        .len()
        .checked_mul(2)
        .ok_or_else(|| AlError::invalid_input("al-bench::abba", "pair sample count overflow"))?;
    let mut a_samples = Vec::with_capacity(sample_cap);
    let mut b_samples = Vec::with_capacity(sample_cap);
    let mut pair_diffs = Vec::with_capacity(pairs.len());

    for (idx, p) in pairs.iter().enumerate() {
        for v in [p.a1, p.b1, p.b2, p.a2] {
            if !v.is_finite() || v <= 0.0 {
                return Err(AlError::invalid_input(
                    "al-bench::abba",
                    format!("pair[{idx}] contains non-finite or non-positive sample {v}"),
                ));
            }
        }
        a_samples.push(p.a1);
        a_samples.push(p.a2);
        b_samples.push(p.b1);
        b_samples.push(p.b2);
        pair_diffs.push(p.pair_diff());
    }

    let baseline_a = compute_group_stats(&a_samples, config.lower_is_better);
    let candidate_b = compute_group_stats(&b_samples, config.lower_is_better);

    let median_delta = candidate_b.median - baseline_a.median;
    let relative_delta_pct = (median_delta / baseline_a.median.abs().max(1e-12)) * 100.0;
    let improvement_pct = if config.lower_is_better {
        -relative_delta_pct
    } else {
        relative_delta_pct
    };

    let (paired_diff_median, _q1, _q3, paired_diff_iqr) = exact_median_and_quartiles(&pair_diffs);
    if !median_delta.is_finite()
        || !relative_delta_pct.is_finite()
        || !improvement_pct.is_finite()
        || !paired_diff_median.is_finite()
        || !paired_diff_iqr.is_finite()
        || !baseline_a.mean.is_finite()
        || !candidate_b.mean.is_finite()
        || !baseline_a.one_percent_low.is_finite()
        || !candidate_b.one_percent_low.is_finite()
        || !baseline_a.iqr.is_finite()
        || !candidate_b.iqr.is_finite()
    {
        return Err(AlError::invalid_input(
            "al-bench::abba",
            "ABBA comparison derived statistics overflow f64",
        ));
    }

    let positive_diffs = pair_diffs.iter().filter(|&&d| d > 0.0).count();
    let negative_diffs = pair_diffs.iter().filter(|&&d| d < 0.0).count();
    let majority_dir = positive_diffs.max(negative_diffs);
    let pair_direction_consistency = (majority_dir as f64) / (pair_diffs.len() as f64);

    // Noise-aware significance test:
    // 1. Effect size must clear `min_effect_pct`.
    // 2. Median delta must exceed combined IQR noise floor (`max(a_iqr, b_iqr, paired_diff_iqr)` * SNR).
    // 3. At least 75% of paired ABBA blocks must agree in direction, and paired median must not
    //    be overwhelmed by paired-difference IQR.
    let combined_iqr = baseline_a.iqr.max(candidate_b.iqr).max(paired_diff_iqr);
    let abs_delta = median_delta.abs();
    let clears_effect = relative_delta_pct.abs() >= config.min_effect_pct;
    let clears_snr = if combined_iqr <= 1e-12 {
        abs_delta > 0.0
    } else {
        (abs_delta / combined_iqr) >= config.min_snr_over_iqr
    };
    let clears_consistency = pair_direction_consistency >= 0.75;

    let verdict = if !clears_effect || !clears_snr || !clears_consistency || median_delta == 0.0 {
        AbbaVerdict::NoisyInconclusive
    } else if (config.lower_is_better && median_delta < 0.0)
        || (!config.lower_is_better && median_delta > 0.0)
    {
        AbbaVerdict::SignificantGain
    } else {
        AbbaVerdict::SignificantRegression
    };

    Ok(AbbaReport {
        config,
        pairs_n: pairs.len(),
        pairs: pairs.to_vec(),
        baseline_a,
        candidate_b,
        median_delta,
        relative_delta_pct,
        improvement_pct,
        paired_diff_median,
        paired_diff_iqr,
        pair_direction_consistency,
        verdict,
    })
}

fn compute_group_stats(values: &[f64], lower_is_better: bool) -> AbbaGroupStats {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let mean = safe_mean(&sorted);
    let (median, q1, q3, iqr) = exact_median_and_quartiles(&sorted);

    let tail_count = (((n as f64) * 0.01).ceil().max(1.0) as usize).clamp(1, n);
    let one_percent_low = if lower_is_better {
        safe_mean(&sorted[n - tail_count..])
    } else {
        safe_mean(&sorted[..tail_count])
    };

    AbbaGroupStats {
        sample_count: n,
        median,
        q1,
        q3,
        iqr,
        mean,
        min: sorted[0],
        max: sorted[n - 1],
        one_percent_low,
    }
}

fn safe_midpoint(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    }
}

fn safe_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let max_abs = values.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return 0.0;
    }
    let scaled_sum: f64 = values.iter().map(|&x| x / max_abs).sum();
    (scaled_sum / (values.len() as f64)) * max_abs
}

/// Computes exact `(median, q1, q3, iqr)` using Tukey hinges (median of lower/upper halves).
#[must_use]
pub fn exact_median_and_quartiles(values: &[f64]) -> (f64, f64, f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = exact_median_sorted(&sorted);
    let (lower, upper) = if n % 2 == 0 {
        (&sorted[..n / 2], &sorted[n / 2..])
    } else {
        (&sorted[..n / 2], &sorted[n / 2 + 1..])
    };
    let q1 = if lower.is_empty() {
        median
    } else {
        exact_median_sorted(lower)
    };
    let q3 = if upper.is_empty() {
        median
    } else {
        exact_median_sorted(upper)
    };
    (median, q1, q3, (q3 - q1).max(0.0))
}

fn exact_median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        safe_midpoint(sorted[n / 2 - 1], sorted[n / 2])
    }
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    out.trim_matches('-').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_median_and_iqr_math_matches_tukey_quartiles() {
        // Sorted: [10, 12, 14, 16, 18, 20] -> median=15, lower=[10,12,14] q1=12, upper=[16,18,20] q3=18, iqr=6
        let (med, q1, q3, iqr) = exact_median_and_quartiles(&[20.0, 10.0, 18.0, 12.0, 16.0, 14.0]);
        assert!((med - 15.0).abs() < 1e-9);
        assert!((q1 - 12.0).abs() < 1e-9);
        assert!((q3 - 18.0).abs() < 1e-9);
        assert!((iqr - 6.0).abs() < 1e-9);
    }

    #[test]
    fn abba_runner_executes_exact_a_b_b_a_order_and_detects_gain() {
        let sequence = std::cell::RefCell::new(Vec::new());
        let cfg = AbbaConfig {
            benchmark_id: "small-tex-pool".to_owned(),
            metric_name: "vram_allocated_bytes".to_owned(),
            metric_unit: "bytes".to_owned(),
            label_a: "unpooled_64kib".to_owned(),
            label_b: "pooled_4kib".to_owned(),
            pairs_n: 3,
            lower_is_better: true,
            min_effect_pct: 5.0,
            min_snr_over_iqr: 1.25,
        };

        let report = run_abba_benchmark(
            cfg,
            |pair, slot| {
                sequence.borrow_mut().push(format!("A{pair}_{slot}"));
                Ok(65_536.0 + (pair as f64) * 64.0)
            },
            |pair, slot| {
                sequence.borrow_mut().push(format!("B{pair}_{slot}"));
                Ok(4_096.0 + (pair as f64) * 32.0)
            },
        )
        .expect("ABBA run succeeds");

        assert_eq!(
            *sequence.borrow(),
            vec![
                "A0_0", "B0_0", "B0_1", "A0_1", "A1_0", "B1_0", "B1_1", "A1_1", "A2_0", "B2_0",
                "B2_1", "A2_1",
            ]
        );
        assert_eq!(report.verdict, AbbaVerdict::SignificantGain);
        assert!(report.improvement_pct > 90.0);

        let orvia = report
            .to_orvia_knowledge_json("test-run", "local", "windows", "x86_64", "Mock GPU")
            .expect("valid OrviaKnowledge v0.1 export");
        assert!(orvia.contains("\"schema_version\": \"0.1\""));
        assert!(orvia.contains("\"verdict\": \"SignificantGain\""));
    }

    #[test]
    fn rejects_noisy_single_run_variance_and_detects_regression() {
        // Single huge spike in one A run + flip-flopping pairs -> NoisyInconclusive
        let noisy_pairs = vec![
            AbbaPairObservation {
                pair_index: 0,
                a1: 10.0,
                b1: 9.9,
                b2: 10.1,
                a2: 24.0, // single noisy OS spike
            },
            AbbaPairObservation {
                pair_index: 1,
                a1: 10.1,
                b1: 10.4,
                b2: 10.2,
                a2: 10.0,
            },
            AbbaPairObservation {
                pair_index: 2,
                a1: 9.8,
                b1: 9.9,
                b2: 10.0,
                a2: 10.1,
            },
        ];
        let noisy_report = evaluate_abba_pairs(AbbaConfig::default(), &noisy_pairs).unwrap();
        assert_eq!(noisy_report.verdict, AbbaVerdict::NoisyInconclusive);

        // Consistent regression (B slower than A across all 3 pairs)
        let reg_pairs = vec![
            AbbaPairObservation {
                pair_index: 0,
                a1: 10.0,
                b1: 12.1,
                b2: 12.2,
                a2: 10.1,
            },
            AbbaPairObservation {
                pair_index: 1,
                a1: 10.0,
                b1: 12.0,
                b2: 12.3,
                a2: 10.2,
            },
            AbbaPairObservation {
                pair_index: 2,
                a1: 9.9,
                b1: 12.1,
                b2: 12.0,
                a2: 10.0,
            },
        ];
        let reg_report = evaluate_abba_pairs(AbbaConfig::default(), &reg_pairs).unwrap();
        assert_eq!(reg_report.verdict, AbbaVerdict::SignificantRegression);
    }

    #[test]
    fn enforces_minimum_three_pairs() {
        let cfg = AbbaConfig {
            pairs_n: 2,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    }
}
