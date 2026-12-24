//! Independent JSON benchmark & telemetry report schema (`schema_version: 1`)
//! and deterministic frame-time statistical summary calculator.
// Spec: https://www.rfc-editor.org/rfc/rfc8259

pub mod abba;
pub mod frame_pacer;

pub use abba::{
    evaluate_abba_pairs, exact_median_and_quartiles, run_abba_benchmark, AbbaConfig,
    AbbaGroupStats, AbbaPairObservation, AbbaReport, AbbaVerdict, ConfidenceInterval95,
    MIN_ABBA_PAIRS,
};
use al_core::{AlError, FlightRecorder, TelemetrySnapshot};
pub use frame_pacer::{
    FramePaceStats, FramePaceTarget, FramePacer, PacedFrameSample, DEFAULT_MAX_HISTORY_SAMPLES,
    MAX_HISTORY_SAMPLES_CAP,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Current stable JSON telemetry schema version.
pub const SCHEMA_VERSION: u32 = 1;

/// Summary frame-time statistics derived from ordered frame samples in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameStats {
    pub sample_count: usize,
    pub mean_frame_ms: f64,
    pub mean_fps: f64,
    pub p50_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub p99_frame_ms: f64,
    pub p99_9_frame_ms: f64,
    pub one_percent_low_fps: f64,
    pub point_one_percent_low_fps: f64,
    pub min_frame_ms: f64,
    pub max_frame_ms: f64,
    pub std_dev_ms: f64,
    /// Normalized stability score in `[0.0, 1.0]`, defined as `1.0 - (std_dev_ms / mean_frame_ms)`.
    pub stability_score: f64,
}

/// Computes `FrameStats` from a slice of frame durations in milliseconds.
pub fn compute_frame_stats(frame_times_ms: &[f64]) -> Result<FrameStats, AlError> {
    if frame_times_ms.is_empty() {
        return Err(AlError::invalid_input(
            "al-bench",
            "frame_times_ms must contain at least one sample",
        ));
    }
    for (idx, &ms) in frame_times_ms.iter().enumerate() {
        if !ms.is_finite() || ms <= 0.0 {
            return Err(AlError::invalid_input(
                "al-bench",
                format!("sample[{idx}] must be finite and > 0.0 ms, got {ms}"),
            ));
        }
    }

    let n = frame_times_ms.len();
    let max_val = frame_times_ms.iter().copied().fold(0.0_f64, f64::max);
    let mean_frame_ms = safe_positive_mean(frame_times_ms);
    let mean_fps = 1000.0 / mean_frame_ms;

    let scaled_mean = mean_frame_ms / max_val;
    let scaled_variance = frame_times_ms
        .iter()
        .map(|&x| {
            let d = (x / max_val) - scaled_mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let std_dev_ms = scaled_variance.sqrt() * max_val;
    let stability_score = if mean_frame_ms > 0.0 && std_dev_ms.is_finite() {
        (1.0 - (std_dev_ms / mean_frame_ms)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut sorted = frame_times_ms.to_vec();
    sorted.sort_by(f64::total_cmp);

    let min_frame_ms = sorted[0];
    let max_frame_ms = sorted[n - 1];
    let p50_frame_ms = percentile_nearest_rank_ratio(&sorted, 500, 1000);
    let p95_frame_ms = percentile_nearest_rank_ratio(&sorted, 950, 1000);
    let p99_frame_ms = percentile_nearest_rank_ratio(&sorted, 990, 1000);
    let p99_9_frame_ms = percentile_nearest_rank_ratio(&sorted, 999, 1000);

    let one_pct_count = exact_rank_ceil(n, 1, 100);
    let point_one_pct_count = exact_rank_ceil(n, 1, 1000);

    let worst_1pct_mean_ms = safe_positive_mean(&sorted[n - one_pct_count..]);
    let worst_0_1pct_mean_ms = safe_positive_mean(&sorted[n - point_one_pct_count..]);
    let one_percent_low_fps = 1000.0 / worst_1pct_mean_ms;
    let point_one_percent_low_fps = 1000.0 / worst_0_1pct_mean_ms;

    if !mean_frame_ms.is_finite()
        || mean_frame_ms <= 0.0
        || !mean_fps.is_finite()
        || mean_fps <= 0.0
        || !one_percent_low_fps.is_finite()
        || one_percent_low_fps <= 0.0
        || !point_one_percent_low_fps.is_finite()
        || point_one_percent_low_fps <= 0.0
        || !std_dev_ms.is_finite()
        || std_dev_ms < 0.0
        || !stability_score.is_finite()
    {
        return Err(AlError::invalid_input(
            "al-bench",
            "frame_times_ms contains duration outside finite positive FPS range",
        ));
    }

    Ok(FrameStats {
        sample_count: n,
        mean_frame_ms,
        mean_fps,
        p50_frame_ms,
        p95_frame_ms,
        p99_frame_ms,
        p99_9_frame_ms,
        one_percent_low_fps,
        point_one_percent_low_fps,
        min_frame_ms,
        max_frame_ms,
        std_dev_ms,
        stability_score,
    })
}

fn safe_positive_mean(values: &[f64]) -> f64 {
    let max_val = values.iter().copied().fold(0.0_f64, f64::max);
    if max_val <= 0.0 || !max_val.is_finite() {
        return 0.0;
    }
    let scaled_sum: f64 = values.iter().map(|&x| x / max_val).sum();
    (scaled_sum / (values.len() as f64)) * max_val
}

pub(crate) fn finite_or_zero(value: f64) -> f64 {
    if value.is_finite() && value != 0.0 {
        value
    } else {
        0.0
    }
}

pub(crate) fn write_json_f64(out: &mut String, value: f64) {
    let clean = finite_or_zero(value);
    if clean == 0.0 || (clean.abs() >= 1e-4 && clean.abs() < 1e15) {
        let _ = write!(out, "{clean:.6}");
    } else {
        let _ = write!(out, "{clean:e}");
    }
}

pub(crate) fn format_json_f64_compact(value: f64) -> String {
    let mut s = String::new();
    write_json_f64(&mut s, value);
    s
}

pub(crate) fn exact_rank_ceil(n: usize, num: u128, den: u128) -> usize {
    if n == 0 || den == 0 {
        return 0;
    }
    let rank = (n as u128).saturating_mul(num).div_ceil(den);
    usize::try_from(rank).unwrap_or(n).clamp(1, n)
}

fn percentile_nearest_rank_ratio(sorted: &[f64], num: u128, den: u128) -> f64 {
    let n = sorted.len();
    let rank = exact_rank_ceil(n, num, den);
    if rank == 0 {
        return 0.0;
    }
    sorted[rank - 1]
}

/// Versioned benchmark report serialized as JSON (`schema_version: 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkReport {
    pub schema_version: u32,
    pub run_id: String,
    pub rig_label: String,
    pub backend: String,
    pub width: u32,
    pub height: u32,
    pub rt_enabled: bool,
    pub rows_lost: u64,
    pub qpc_utc_drift_ms: f64,
    pub stats: FrameStats,
}

impl BenchmarkReport {
    /// Builds a validated `schema_version: 1` report from raw frame durations.
    #[allow(clippy::too_many_arguments)]
    pub fn from_frame_times(
        run_id: impl Into<String>,
        rig_label: impl Into<String>,
        backend: impl Into<String>,
        width: u32,
        height: u32,
        rt_enabled: bool,
        rows_lost: u64,
        qpc_utc_drift_ms: f64,
        frame_times_ms: &[f64],
    ) -> Result<Self, AlError> {
        let run_id = run_id.into();
        let rig_label = rig_label.into();
        let backend = backend.into();
        if run_id.trim().is_empty() || rig_label.trim().is_empty() || backend.trim().is_empty() {
            return Err(AlError::invalid_input(
                "al-bench",
                "run_id, rig_label, and backend must be non-empty",
            ));
        }
        if width == 0 || height == 0 {
            return Err(AlError::invalid_input(
                "al-bench",
                "width and height must be > 0",
            ));
        }
        if !qpc_utc_drift_ms.is_finite() || qpc_utc_drift_ms < 0.0 {
            return Err(AlError::invalid_input(
                "al-bench",
                "qpc_utc_drift_ms must be finite and >= 0.0",
            ));
        }

        let qpc_utc_drift_ms = if qpc_utc_drift_ms == 0.0 {
            0.0
        } else {
            qpc_utc_drift_ms
        };
        let stats = compute_frame_stats(frame_times_ms)?;
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            run_id,
            rig_label,
            backend,
            width,
            height,
            rt_enabled,
            rows_lost,
            qpc_utc_drift_ms,
            stats,
        })
    }

    /// Serializes the report to deterministic JSON conforming to RFC 8259.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push('{');
        let _ = write!(out, "\"schema_version\":{},", self.schema_version);
        let _ = write!(out, "\"run_id\":\"{}\",", escape_json(&self.run_id));
        let _ = write!(out, "\"rig_label\":\"{}\",", escape_json(&self.rig_label));
        let _ = write!(out, "\"backend\":\"{}\",", escape_json(&self.backend));
        let _ = write!(out, "\"width\":{},", self.width);
        let _ = write!(out, "\"height\":{},", self.height);
        let _ = write!(out, "\"rt_enabled\":{},", self.rt_enabled);
        let _ = write!(out, "\"rows_lost\":{},", self.rows_lost);
        out.push_str("\"qpc_utc_drift_ms\":");
        write_json_f64(&mut out, self.qpc_utc_drift_ms);
        out.push_str(",\"stats\":{");
        let _ = write!(out, "\"sample_count\":{},", self.stats.sample_count);
        out.push_str("\"mean_frame_ms\":");
        write_json_f64(&mut out, self.stats.mean_frame_ms);
        out.push_str(",\"mean_fps\":");
        write_json_f64(&mut out, self.stats.mean_fps);
        out.push_str(",\"p50_frame_ms\":");
        write_json_f64(&mut out, self.stats.p50_frame_ms);
        out.push_str(",\"p95_frame_ms\":");
        write_json_f64(&mut out, self.stats.p95_frame_ms);
        out.push_str(",\"p99_frame_ms\":");
        write_json_f64(&mut out, self.stats.p99_frame_ms);
        out.push_str(",\"p99_9_frame_ms\":");
        write_json_f64(&mut out, self.stats.p99_9_frame_ms);
        out.push_str(",\"one_percent_low_fps\":");
        write_json_f64(&mut out, self.stats.one_percent_low_fps);
        out.push_str(",\"point_one_percent_low_fps\":");
        write_json_f64(&mut out, self.stats.point_one_percent_low_fps);
        out.push_str(",\"min_frame_ms\":");
        write_json_f64(&mut out, self.stats.min_frame_ms);
        out.push_str(",\"max_frame_ms\":");
        write_json_f64(&mut out, self.stats.max_frame_ms);
        out.push_str(",\"std_dev_ms\":");
        write_json_f64(&mut out, self.stats.std_dev_ms);
        out.push_str(",\"stability_score\":");
        write_json_f64(&mut out, self.stats.stability_score);
        out.push_str("}}");
        out
    }

    /// Parses and validates a `BenchmarkReport` from a JSON string.
    pub fn from_json(input: &str) -> Result<Self, AlError> {
        let mut parser = JsonParser::new(input);
        let root = parser.parse_value()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(AlError::parse("al-bench", "trailing characters after JSON"));
        }

        let obj = root.as_object()?;
        let schema_version = get_u32(obj, "schema_version")?;
        if schema_version != SCHEMA_VERSION {
            return Err(AlError::parse(
                "al-bench",
                format!("unsupported schema_version {schema_version}, expected {SCHEMA_VERSION}"),
            ));
        }

        let run_id = get_string(obj, "run_id")?.to_owned();
        let rig_label = get_string(obj, "rig_label")?.to_owned();
        let backend = get_string(obj, "backend")?.to_owned();
        if run_id.trim().is_empty() || rig_label.trim().is_empty() || backend.trim().is_empty() {
            return Err(AlError::parse(
                "al-bench",
                "run_id, rig_label, and backend must be non-empty",
            ));
        }
        let width = get_u32(obj, "width")?;
        let height = get_u32(obj, "height")?;
        if width == 0 || height == 0 {
            return Err(AlError::parse("al-bench", "width and height must be > 0"));
        }
        let raw_drift = get_f64(obj, "qpc_utc_drift_ms")?;
        if raw_drift < 0.0 {
            return Err(AlError::parse(
                "al-bench",
                "qpc_utc_drift_ms must be >= 0.0",
            ));
        }
        let qpc_utc_drift_ms = if raw_drift == 0.0 { 0.0 } else { raw_drift };

        let stats_obj = obj
            .get("stats")
            .ok_or_else(|| AlError::parse("al-bench", "missing stats object"))?
            .as_object()?;

        let sample_count = get_usize(stats_obj, "sample_count")?;
        if sample_count == 0 {
            return Err(AlError::parse("al-bench", "stats.sample_count must be > 0"));
        }

        let min_frame_ms = get_positive_f64(stats_obj, "min_frame_ms")?;
        let max_frame_ms = get_positive_f64(stats_obj, "max_frame_ms")?;
        let p50_frame_ms = get_positive_f64(stats_obj, "p50_frame_ms")?;
        let p95_frame_ms = get_positive_f64(stats_obj, "p95_frame_ms")?;
        let p99_frame_ms = get_positive_f64(stats_obj, "p99_frame_ms")?;
        let p99_9_frame_ms = if stats_obj.contains_key("p99_9_frame_ms") {
            get_positive_f64(stats_obj, "p99_9_frame_ms")?
        } else {
            max_frame_ms
        };
        let stats = FrameStats {
            sample_count,
            mean_frame_ms: get_positive_f64(stats_obj, "mean_frame_ms")?,
            mean_fps: get_positive_f64(stats_obj, "mean_fps")?,
            p50_frame_ms,
            p95_frame_ms,
            p99_frame_ms,
            p99_9_frame_ms,
            one_percent_low_fps: get_positive_f64(stats_obj, "one_percent_low_fps")?,
            point_one_percent_low_fps: get_positive_f64(stats_obj, "point_one_percent_low_fps")?,
            min_frame_ms,
            max_frame_ms,
            std_dev_ms: get_non_negative_f64(stats_obj, "std_dev_ms")?,
            stability_score: get_unit_interval_f64(stats_obj, "stability_score")?,
        };
        if stats.min_frame_ms > stats.max_frame_ms {
            return Err(AlError::parse(
                "al-bench",
                "stats.min_frame_ms must be <= stats.max_frame_ms",
            ));
        }
        if !(stats.min_frame_ms <= stats.p50_frame_ms
            && stats.p50_frame_ms <= stats.p95_frame_ms
            && stats.p95_frame_ms <= stats.p99_frame_ms
            && stats.p99_frame_ms <= stats.p99_9_frame_ms
            && stats.p99_9_frame_ms <= stats.max_frame_ms)
        {
            return Err(AlError::parse(
                "al-bench",
                "stats percentiles must satisfy min <= p50 <= p95 <= p99 <= p99_9 <= max",
            ));
        }
        let mean_lo = stats.min_frame_ms * (1.0 - 1e-6) - 1e-5;
        let mean_hi = stats.max_frame_ms * (1.0 + 1e-6) + 1e-5;
        if stats.mean_frame_ms < mean_lo || stats.mean_frame_ms > mean_hi {
            return Err(AlError::parse(
                "al-bench",
                "stats.mean_frame_ms must lie within [min_frame_ms, max_frame_ms]",
            ));
        }

        Ok(Self {
            schema_version,
            run_id,
            rig_label,
            backend,
            width,
            height,
            rt_enabled: get_bool(obj, "rt_enabled")?,
            rows_lost: get_u64(obj, "rows_lost")?,
            qpc_utc_drift_ms,
            stats,
        })
    }
}

/// Exports lossless `flight_log.jsonl`, compact telemetry summary JSON, and
/// sanitized OrviaKnowledge v0.1 JSON for a completed `FlightRecorder` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlightExportBundle {
    pub jsonl_stream: String,
    pub summary_json: String,
    pub orvia_knowledge_json: String,
    pub event_count: u64,
    pub rows_lost: u64,
}

/// Builds a validated export bundle from a `FlightRecorder`, enforcing `rows_lost == 0`.
pub fn export_flight_bundle(
    recorder: &FlightRecorder,
    max_recent_events: usize,
) -> Result<FlightExportBundle, AlError> {
    let snap: TelemetrySnapshot = recorder.snapshot(max_recent_events);
    if !snap.is_lossless() {
        return Err(AlError::new(
            al_core::ErrorKind::PolicyViolation,
            "al-bench",
            format!("flight recorder dropped {} rows", snap.rows_lost),
        ));
    }
    let orvia_knowledge_json = snap.to_orvia_knowledge_record_json();
    assert_valid_orvia_knowledge_json(&orvia_knowledge_json)?;
    Ok(FlightExportBundle {
        jsonl_stream: recorder.to_jsonl(),
        summary_json: snap.to_summary_json(),
        orvia_knowledge_json,
        event_count: snap.event_count,
        rows_lost: snap.rows_lost,
    })
}

/// Validates that a JSON string satisfies the required fields and enum constraints
/// of `OrviaKnowledge` `knowledge-record.schema.json` (`schema_version: "0.1"`).
pub fn assert_valid_orvia_knowledge_json(input: &str) -> Result<(), AlError> {
    let mut parser = JsonParser::new(input);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(AlError::parse(
            "al-bench",
            "trailing characters after OrviaKnowledge JSON",
        ));
    }
    let obj = root.as_object()?;
    let ver = get_string(obj, "schema_version")?;
    if ver != "0.1" {
        return Err(AlError::parse(
            "al-bench",
            format!("expected OrviaKnowledge schema_version 0.1, got {ver}"),
        ));
    }
    for req in ["id", "title", "summary"] {
        if get_string(obj, req)?.trim().is_empty() {
            return Err(AlError::parse(
                "al-bench",
                format!("empty required field `{req}`"),
            ));
        }
    }
    let project = get_string(obj, "project")?;
    if project != "shared" {
        return Err(AlError::parse(
            "al-bench",
            format!("independent OrviaKnowledge export must use project=\"shared\", got {project}"),
        ));
    }
    let prov = obj
        .get("provenance")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| AlError::parse("al-bench", "missing provenance array"))?;
    if prov.is_empty() {
        return Err(AlError::parse(
            "al-bench",
            "provenance array must contain at least 1 entry",
        ));
    }
    let _conditions = obj
        .get("conditions")
        .ok_or_else(|| AlError::parse("al-bench", "missing conditions object"))?
        .as_object()?;
    let _limitations = obj
        .get("limitations")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| AlError::parse("al-bench", "missing limitations array"))?;
    let metrics = obj
        .get("metrics")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| AlError::parse("al-bench", "missing metrics array"))?;
    for m in metrics {
        let m_obj = m.as_object()?;
        let _ = get_string(m_obj, "name")?;
        let _ = get_string(m_obj, "unit")?;
        match m_obj.get("value") {
            Some(JsonVal::Null) => {}
            Some(JsonVal::Number { val, .. }) if val.is_finite() => {}
            Some(_) => {
                return Err(AlError::parse(
                    "al-bench",
                    "metric `value` must be null or a finite number",
                ));
            }
            None => return Err(AlError::parse("al-bench", "metric missing `value`")),
        }
    }
    Ok(())
}

/// Validates that `input` is a single syntactically valid RFC 8259 JSON value
/// within bounded nesting depth, node count, and input size limits.
pub fn validate_json_syntax(input: &str) -> Result<(), AlError> {
    let mut parser = JsonParser::new(input);
    let _ = parser.parse_value()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(AlError::parse("al-bench", "trailing characters after JSON"));
    }
    Ok(())
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x7f' => out.push_str("\\u007f"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

const MAX_JSON_DEPTH: usize = 128;
const MAX_JSON_NODES: usize = 500_000;
const MAX_JSON_INPUT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Number { val: f64, exact_u64: Option<u64> },
    Str(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_object(&self) -> Result<&BTreeMap<String, JsonVal>, AlError> {
        match self {
            Self::Object(map) => Ok(map),
            _ => Err(AlError::parse("al-bench", "expected JSON object")),
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

fn get_string<'a>(obj: &'a BTreeMap<String, JsonVal>, key: &str) -> Result<&'a str, AlError> {
    match obj.get(key) {
        Some(JsonVal::Str(s)) => Ok(s.as_str()),
        _ => Err(AlError::parse(
            "al-bench",
            format!("missing or non-string field `{key}`"),
        )),
    }
}

fn get_bool(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<bool, AlError> {
    match obj.get(key) {
        Some(JsonVal::Bool(b)) => Ok(*b),
        _ => Err(AlError::parse(
            "al-bench",
            format!("missing or non-boolean field `{key}`"),
        )),
    }
}

fn get_f64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<f64, AlError> {
    match obj.get(key) {
        Some(JsonVal::Number { val, .. }) if val.is_finite() => Ok(*val),
        _ => Err(AlError::parse(
            "al-bench",
            format!("missing or non-numeric field `{key}`"),
        )),
    }
}

fn get_positive_f64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<f64, AlError> {
    let val = get_f64(obj, key)?;
    if val <= 0.0 {
        return Err(AlError::parse(
            "al-bench",
            format!("field `{key}` must be > 0.0"),
        ));
    }
    Ok(val)
}

fn get_non_negative_f64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<f64, AlError> {
    let val = get_f64(obj, key)?;
    if val < 0.0 {
        return Err(AlError::parse(
            "al-bench",
            format!("field `{key}` must be >= 0.0"),
        ));
    }
    Ok(val)
}

fn get_unit_interval_f64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<f64, AlError> {
    let val = get_f64(obj, key)?;
    if !(0.0..=1.0).contains(&val) {
        return Err(AlError::parse(
            "al-bench",
            format!("field `{key}` must be within [0.0, 1.0]"),
        ));
    }
    Ok(val)
}

fn get_u64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<u64, AlError> {
    match obj.get(key) {
        Some(JsonVal::Number {
            exact_u64: Some(u), ..
        }) => Ok(*u),
        Some(JsonVal::Number { val, .. })
            if val.is_finite()
                && *val >= 0.0
                && !val.is_sign_negative()
                && val.fract() == 0.0
                && *val < 18_446_744_073_709_551_616.0 =>
        {
            Ok(*val as u64)
        }
        _ => Err(AlError::parse(
            "al-bench",
            format!("field `{key}` must be a non-negative integer within u64 range"),
        )),
    }
}

fn get_u32(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<u32, AlError> {
    let raw = get_u64(obj, key)?;
    u32::try_from(raw).map_err(|_| {
        AlError::parse(
            "al-bench",
            format!("field `{key}` value {raw} exceeds u32 range"),
        )
    })
}

fn get_usize(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<usize, AlError> {
    let raw = get_u64(obj, key)?;
    usize::try_from(raw).map_err(|_| {
        AlError::parse(
            "al-bench",
            format!("field `{key}` value {raw} exceeds usize range"),
        )
    })
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    nodes: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
            nodes: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, AlError> {
        if self.bytes.len() > MAX_JSON_INPUT_BYTES {
            return Err(AlError::parse(
                "al-bench",
                "JSON input size exceeds maximum limit",
            ));
        }
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_JSON_NODES {
            return Err(AlError::parse(
                "al-bench",
                "JSON node count exceeds maximum limit",
            ));
        }
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_literal(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(AlError::parse(
                "al-bench",
                format!("unexpected JSON token '{}'", ch as char),
            )),
            None => Err(AlError::parse("al-bench", "unexpected end of JSON")),
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, AlError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(AlError::parse(
                "al-bench",
                "JSON nesting depth exceeds maximum limit",
            ));
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Array(items));
        }
        let res = loop {
            items.push(match self.parse_value() {
                Ok(v) => v,
                Err(e) => break Err(e),
            });
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break Ok(JsonVal::Array(items));
                }
                _ => {
                    break Err(AlError::parse(
                        "al-bench",
                        "expected ',' or ']' in JSON array",
                    ));
                }
            }
        };
        self.depth -= 1;
        res
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, AlError> {
        if self
            .bytes
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(lit))
        {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(AlError::parse("al-bench", "invalid JSON literal"))
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, AlError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(AlError::parse(
                "al-bench",
                "JSON nesting depth exceeds maximum limit",
            ));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Object(map));
        }
        let res = loop {
            if self.peek() != Some(b'"') {
                break Err(AlError::parse("al-bench", "expected string key"));
            }
            let key = match self.parse_string() {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            if self.peek() != Some(b':') {
                break Err(AlError::parse("al-bench", "expected ':' after key"));
            }
            self.pos += 1;
            let val = match self.parse_value() {
                Ok(v) => v,
                Err(e) => break Err(e),
            };
            if map.contains_key(&key) {
                break Err(AlError::parse(
                    "al-bench",
                    format!("duplicate JSON key `{key}`"),
                ));
            }
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break Ok(JsonVal::Object(map));
                }
                _ => {
                    break Err(AlError::parse(
                        "al-bench",
                        "expected ',' or '}' in JSON object",
                    ));
                }
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_hex4(&mut self) -> Result<u16, AlError> {
        let hex_bytes = self
            .bytes
            .get(self.pos..)
            .and_then(|rest| rest.get(..4))
            .ok_or_else(|| AlError::parse("al-bench", "truncated \\uXXXX escape"))?;
        self.pos += 4;
        let hex_str = std::str::from_utf8(hex_bytes)
            .map_err(|_| AlError::parse("al-bench", "invalid UTF-8 in \\uXXXX escape"))?;
        u16::from_str_radix(hex_str, 16)
            .map_err(|_| AlError::parse("al-bench", "invalid hex in \\uXXXX escape"))
    }

    fn parse_string(&mut self) -> Result<String, AlError> {
        self.pos += 1; // '"'
        let mut raw = Vec::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(raw)
                        .map_err(|_| AlError::parse("al-bench", "invalid UTF-8 in JSON string"));
                }
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| AlError::parse("al-bench", "unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => raw.push(b'"'),
                        b'\\' => raw.push(b'\\'),
                        b'/' => raw.push(b'/'),
                        b'b' => raw.push(0x08),
                        b'f' => raw.push(0x0C),
                        b'n' => raw.push(b'\n'),
                        b'r' => raw.push(b'\r'),
                        b't' => raw.push(b'\t'),
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&u1) {
                                if !self
                                    .bytes
                                    .get(self.pos..)
                                    .is_some_and(|rest| rest.starts_with(b"\\u"))
                                {
                                    return Err(AlError::parse(
                                        "al-bench",
                                        "unpaired high surrogate in JSON string",
                                    ));
                                }
                                self.pos += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(AlError::parse(
                                        "al-bench",
                                        "invalid low surrogate in JSON string",
                                    ));
                                }
                                let code = 0x10000
                                    + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                                char::from_u32(code).ok_or_else(|| {
                                    AlError::parse("al-bench", "invalid Unicode scalar value")
                                })?
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(AlError::parse(
                                    "al-bench",
                                    "unexpected low surrogate in JSON string",
                                ));
                            } else {
                                char::from_u32(u32::from(u1)).ok_or_else(|| {
                                    AlError::parse("al-bench", "invalid Unicode scalar value")
                                })?
                            };
                            let mut utf8_buf = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8_buf);
                            raw.extend_from_slice(encoded.as_bytes());
                        }
                        _ => {
                            return Err(AlError::parse(
                                "al-bench",
                                "unsupported JSON escape sequence",
                            ));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(AlError::parse(
                        "al-bench",
                        "unescaped control character in JSON string",
                    ));
                }
                _ => raw.push(b),
            }
        }
        Err(AlError::parse("al-bench", "unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<JsonVal, AlError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(AlError::parse("al-bench", "invalid JSON number"));
            }
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(AlError::parse("al-bench", "invalid JSON fraction"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(AlError::parse("al-bench", "invalid JSON exponent"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| AlError::parse("al-bench", "invalid UTF-8 in number"))?;
        let val = slice
            .parse::<f64>()
            .map_err(|_| AlError::parse("al-bench", format!("invalid number `{slice}`")))?;
        if !val.is_finite() {
            return Err(AlError::parse(
                "al-bench",
                format!("non-finite JSON number `{slice}`"),
            ));
        }
        let exact_u64 = if slice.bytes().all(|b| b.is_ascii_digit()) {
            slice.parse::<u64>().ok()
        } else {
            None
        };
        Ok(JsonVal::Number { val, exact_u64 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_exact_stats_and_lows_for_skewed_samples() {
        // 1000 frames: 990 frames at 10.0 ms, 9 frames at 20.0 ms, 1 frame at 50.0 ms.
        let mut samples = vec![10.0; 990];
        samples.extend(std::iter::repeat(20.0).take(9));
        samples.push(50.0);

        let stats = compute_frame_stats(&samples).expect("valid samples");
        assert_eq!(stats.sample_count, 1000);
        assert_eq!(stats.min_frame_ms, 10.0);
        assert_eq!(stats.max_frame_ms, 50.0);
        assert_eq!(stats.p50_frame_ms, 10.0);
        assert_eq!(stats.p95_frame_ms, 10.0);
        assert_eq!(stats.p99_frame_ms, 10.0);
        assert_eq!(stats.p99_9_frame_ms, 20.0);

        // Worst 1% (10 frames): 9 * 20.0 + 50.0 = 230.0 -> mean 23.0 ms -> 43.478 FPS
        assert!((stats.one_percent_low_fps - (1000.0 / 23.0)).abs() < 1e-6);
        // Worst 0.1% (1 frame): 50.0 ms -> 20.0 FPS
        assert!((stats.point_one_percent_low_fps - 20.0).abs() < 1e-6);
        assert!(stats.stability_score > 0.8 && stats.stability_score < 1.0);
    }

    #[test]
    fn uniform_frames_yield_perfect_stability() {
        let samples = vec![16.0; 120];
        let stats = compute_frame_stats(&samples).unwrap();
        assert!((stats.mean_fps - 62.5).abs() < 1e-6);
        assert_eq!(stats.std_dev_ms, 0.0);
        assert_eq!(stats.stability_score, 1.0);
    }

    #[test]
    fn json_round_trip_and_schema_validation() {
        let samples = vec![8.0, 8.2, 8.1, 12.5, 8.0];
        let report = BenchmarkReport::from_frame_times(
            "run-001",
            "rig1-win64",
            "vulkan",
            3840,
            2160,
            false,
            0,
            1.25,
            &samples,
        )
        .unwrap();

        let json = report.to_json();
        assert!(json.contains("\"schema_version\":1"));
        let decoded = BenchmarkReport::from_json(&json).expect("round-trip parse");
        assert_eq!(decoded.schema_version, 1);
        assert_eq!(decoded.run_id, "run-001");
        assert_eq!(decoded.width, 3840);
        assert_eq!(decoded.height, 2160);
        assert_eq!(decoded.rows_lost, 0);
        assert_eq!(decoded.stats.sample_count, 5);
        assert!(
            (decoded.stats.one_percent_low_fps - report.stats.one_percent_low_fps).abs() < 1e-4
        );

        let wrong_ver = json.replace("\"schema_version\":1", "\"schema_version\":2");
        assert!(BenchmarkReport::from_json(&wrong_ver).is_err());
    }

    #[test]
    fn validates_orvia_knowledge_export_fields_and_units() {
        use al_core::{
            AmdIsaInstruction, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
            TelemetryMemoryClass,
        };

        let prov = ProvenanceMetadata::new(
            "bench-orvia-check",
            "AnotherLayer",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        );
        let rec = FlightRecorder::new(prov);
        rec.record_pe_sections_mapped(3, 16_384);
        rec.record_amd_isa_site(AmdIsaInstruction::Clzero, 0x1000, 3, true, "short_jmp_stub");
        rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, 128 * 1024 * 1024);
        for ms in [8.1, 8.3, 8.0, 9.2] {
            rec.record_frame_sample(ms, 900, 6200, 2, 0);
        }
        rec.record_hle_call("KERNEL32.dll", "VirtualAlloc", HleCallDisposition::Handled);

        let snap = rec.snapshot(8);
        let summary = snap.to_summary_json();
        let orvia = snap.to_orvia_knowledge_record_json();

        assert_valid_orvia_knowledge_json(&orvia).expect("valid OrviaKnowledge v0.1 JSON");
        assert!(summary.contains("\"rows_lost\": 0"));
    }

    #[test]
    fn rejects_invalid_samples() {
        assert!(compute_frame_stats(&[]).is_err());
        assert!(compute_frame_stats(&[10.0, 0.0]).is_err());
        assert!(compute_frame_stats(&[10.0, f64::NAN]).is_err());
    }
}
