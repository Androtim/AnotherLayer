//! Independent JSON benchmark & telemetry report schema (`schema_version: 1`)
//! and deterministic frame-time statistical summary calculator.
// Spec: https://www.rfc-editor.org/rfc/rfc8259

pub mod abba;

pub use abba::{
    evaluate_abba_pairs, exact_median_and_quartiles, run_abba_benchmark, AbbaConfig,
    AbbaGroupStats, AbbaPairObservation, AbbaReport, AbbaVerdict, MIN_ABBA_PAIRS,
};
use rexs_core::{FlightRecorder, RexsError, TelemetrySnapshot};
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
    pub one_percent_low_fps: f64,
    pub point_one_percent_low_fps: f64,
    pub min_frame_ms: f64,
    pub max_frame_ms: f64,
    pub std_dev_ms: f64,
    /// Normalized stability score in `[0.0, 1.0]`, defined as `1.0 - (std_dev_ms / mean_frame_ms)`.
    pub stability_score: f64,
}

/// Computes `FrameStats` from a slice of frame durations in milliseconds.
pub fn compute_frame_stats(frame_times_ms: &[f64]) -> Result<FrameStats, RexsError> {
    if frame_times_ms.is_empty() {
        return Err(RexsError::invalid_input(
            "rexs-bench",
            "frame_times_ms must contain at least one sample",
        ));
    }
    for (idx, &ms) in frame_times_ms.iter().enumerate() {
        if !ms.is_finite() || ms <= 0.0 {
            return Err(RexsError::invalid_input(
                "rexs-bench",
                format!("sample[{idx}] must be finite and > 0.0 ms, got {ms}"),
            ));
        }
    }

    let n = frame_times_ms.len();
    let sum: f64 = frame_times_ms.iter().sum();
    let mean_frame_ms = sum / (n as f64);
    let mean_fps = 1000.0 / mean_frame_ms;

    let variance = frame_times_ms
        .iter()
        .map(|&x| {
            let d = x - mean_frame_ms;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let std_dev_ms = variance.sqrt();
    let stability_score = (1.0 - (std_dev_ms / mean_frame_ms)).clamp(0.0, 1.0);

    let mut sorted = frame_times_ms.to_vec();
    sorted.sort_by(f64::total_cmp);

    let min_frame_ms = sorted[0];
    let max_frame_ms = sorted[n - 1];
    let p50_frame_ms = percentile_nearest_rank(&sorted, 0.50);
    let p95_frame_ms = percentile_nearest_rank(&sorted, 0.95);
    let p99_frame_ms = percentile_nearest_rank(&sorted, 0.99);

    let one_pct_count = ((n as f64) * 0.01).ceil().max(1.0) as usize;
    let point_one_pct_count = ((n as f64) * 0.001).ceil().max(1.0) as usize;

    let worst_1pct_mean_ms =
        sorted[n - one_pct_count..].iter().sum::<f64>() / (one_pct_count as f64);
    let worst_0_1pct_mean_ms =
        sorted[n - point_one_pct_count..].iter().sum::<f64>() / (point_one_pct_count as f64);

    Ok(FrameStats {
        sample_count: n,
        mean_frame_ms,
        mean_fps,
        p50_frame_ms,
        p95_frame_ms,
        p99_frame_ms,
        one_percent_low_fps: 1000.0 / worst_1pct_mean_ms,
        point_one_percent_low_fps: 1000.0 / worst_0_1pct_mean_ms,
        min_frame_ms,
        max_frame_ms,
        std_dev_ms,
        stability_score,
    })
}

fn percentile_nearest_rank(sorted: &[f64], quantile: f64) -> f64 {
    let n = sorted.len();
    let rank = ((n as f64) * quantile).ceil().max(1.0) as usize;
    sorted[rank.min(n) - 1]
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
    ) -> Result<Self, RexsError> {
        let run_id = run_id.into();
        let rig_label = rig_label.into();
        let backend = backend.into();
        if run_id.trim().is_empty() || rig_label.trim().is_empty() || backend.trim().is_empty() {
            return Err(RexsError::invalid_input(
                "rexs-bench",
                "run_id, rig_label, and backend must be non-empty",
            ));
        }
        if width == 0 || height == 0 {
            return Err(RexsError::invalid_input(
                "rexs-bench",
                "width and height must be > 0",
            ));
        }
        if !qpc_utc_drift_ms.is_finite() || qpc_utc_drift_ms < 0.0 {
            return Err(RexsError::invalid_input(
                "rexs-bench",
                "qpc_utc_drift_ms must be finite and >= 0.0",
            ));
        }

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
        let _ = write!(out, "\"qpc_utc_drift_ms\":{:.6},", self.qpc_utc_drift_ms);
        out.push_str("\"stats\":{");
        let _ = write!(out, "\"sample_count\":{},", self.stats.sample_count);
        let _ = write!(out, "\"mean_frame_ms\":{:.6},", self.stats.mean_frame_ms);
        let _ = write!(out, "\"mean_fps\":{:.6},", self.stats.mean_fps);
        let _ = write!(out, "\"p50_frame_ms\":{:.6},", self.stats.p50_frame_ms);
        let _ = write!(out, "\"p95_frame_ms\":{:.6},", self.stats.p95_frame_ms);
        let _ = write!(out, "\"p99_frame_ms\":{:.6},", self.stats.p99_frame_ms);
        let _ = write!(
            out,
            "\"one_percent_low_fps\":{:.6},",
            self.stats.one_percent_low_fps
        );
        let _ = write!(
            out,
            "\"point_one_percent_low_fps\":{:.6},",
            self.stats.point_one_percent_low_fps
        );
        let _ = write!(out, "\"min_frame_ms\":{:.6},", self.stats.min_frame_ms);
        let _ = write!(out, "\"max_frame_ms\":{:.6},", self.stats.max_frame_ms);
        let _ = write!(out, "\"std_dev_ms\":{:.6},", self.stats.std_dev_ms);
        let _ = write!(out, "\"stability_score\":{:.6}", self.stats.stability_score);
        out.push_str("}}");
        out
    }

    /// Parses and validates a `BenchmarkReport` from a JSON string.
    pub fn from_json(input: &str) -> Result<Self, RexsError> {
        let mut parser = JsonParser::new(input);
        let root = parser.parse_value()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(RexsError::parse(
                "rexs-bench",
                "trailing characters after JSON",
            ));
        }

        let obj = root.as_object()?;
        let schema_version = get_u64(obj, "schema_version")? as u32;
        if schema_version != SCHEMA_VERSION {
            return Err(RexsError::parse(
                "rexs-bench",
                format!("unsupported schema_version {schema_version}, expected {SCHEMA_VERSION}"),
            ));
        }

        let stats_obj = obj
            .get("stats")
            .ok_or_else(|| RexsError::parse("rexs-bench", "missing stats object"))?
            .as_object()?;

        let stats = FrameStats {
            sample_count: get_u64(stats_obj, "sample_count")? as usize,
            mean_frame_ms: get_f64(stats_obj, "mean_frame_ms")?,
            mean_fps: get_f64(stats_obj, "mean_fps")?,
            p50_frame_ms: get_f64(stats_obj, "p50_frame_ms")?,
            p95_frame_ms: get_f64(stats_obj, "p95_frame_ms")?,
            p99_frame_ms: get_f64(stats_obj, "p99_frame_ms")?,
            one_percent_low_fps: get_f64(stats_obj, "one_percent_low_fps")?,
            point_one_percent_low_fps: get_f64(stats_obj, "point_one_percent_low_fps")?,
            min_frame_ms: get_f64(stats_obj, "min_frame_ms")?,
            max_frame_ms: get_f64(stats_obj, "max_frame_ms")?,
            std_dev_ms: get_f64(stats_obj, "std_dev_ms")?,
            stability_score: get_f64(stats_obj, "stability_score")?,
        };

        Ok(Self {
            schema_version,
            run_id: get_string(obj, "run_id")?.to_owned(),
            rig_label: get_string(obj, "rig_label")?.to_owned(),
            backend: get_string(obj, "backend")?.to_owned(),
            width: get_u64(obj, "width")? as u32,
            height: get_u64(obj, "height")? as u32,
            rt_enabled: get_bool(obj, "rt_enabled")?,
            rows_lost: get_u64(obj, "rows_lost")?,
            qpc_utc_drift_ms: get_f64(obj, "qpc_utc_drift_ms")?,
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
) -> Result<FlightExportBundle, RexsError> {
    let snap: TelemetrySnapshot = recorder.snapshot(max_recent_events);
    if !snap.is_lossless() {
        return Err(RexsError::new(
            rexs_core::ErrorKind::PolicyViolation,
            "rexs-bench",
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
pub fn assert_valid_orvia_knowledge_json(input: &str) -> Result<(), RexsError> {
    let mut parser = JsonParser::new(input);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(RexsError::parse(
            "rexs-bench",
            "trailing characters after OrviaKnowledge JSON",
        ));
    }
    let obj = root.as_object()?;
    let ver = get_string(obj, "schema_version")?;
    if ver != "0.1" {
        return Err(RexsError::parse(
            "rexs-bench",
            format!("expected OrviaKnowledge schema_version 0.1, got {ver}"),
        ));
    }
    for req in ["id", "title", "summary"] {
        if get_string(obj, req)?.trim().is_empty() {
            return Err(RexsError::parse(
                "rexs-bench",
                format!("empty required field `{req}`"),
            ));
        }
    }
    let project = get_string(obj, "project")?;
    if project != "shared" {
        return Err(RexsError::parse(
            "rexs-bench",
            format!("independent OrviaKnowledge export must use project=\"shared\", got {project}"),
        ));
    }
    let prov = obj
        .get("provenance")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| RexsError::parse("rexs-bench", "missing provenance array"))?;
    if prov.is_empty() {
        return Err(RexsError::parse(
            "rexs-bench",
            "provenance array must contain at least 1 entry",
        ));
    }
    let _conditions = obj
        .get("conditions")
        .ok_or_else(|| RexsError::parse("rexs-bench", "missing conditions object"))?
        .as_object()?;
    let _limitations = obj
        .get("limitations")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| RexsError::parse("rexs-bench", "missing limitations array"))?;
    let metrics = obj
        .get("metrics")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| RexsError::parse("rexs-bench", "missing metrics array"))?;
    for m in metrics {
        let m_obj = m.as_object()?;
        let _ = get_string(m_obj, "name")?;
        let _ = get_string(m_obj, "unit")?;
        if !m_obj.contains_key("value") {
            return Err(RexsError::parse("rexs-bench", "metric missing `value`"));
        }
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
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_object(&self) -> Result<&BTreeMap<String, JsonVal>, RexsError> {
        match self {
            Self::Object(map) => Ok(map),
            _ => Err(RexsError::parse("rexs-bench", "expected JSON object")),
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

fn get_string<'a>(obj: &'a BTreeMap<String, JsonVal>, key: &str) -> Result<&'a str, RexsError> {
    match obj.get(key) {
        Some(JsonVal::Str(s)) => Ok(s.as_str()),
        _ => Err(RexsError::parse(
            "rexs-bench",
            format!("missing or non-string field `{key}`"),
        )),
    }
}

fn get_bool(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<bool, RexsError> {
    match obj.get(key) {
        Some(JsonVal::Bool(b)) => Ok(*b),
        _ => Err(RexsError::parse(
            "rexs-bench",
            format!("missing or non-boolean field `{key}`"),
        )),
    }
}

fn get_f64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<f64, RexsError> {
    match obj.get(key) {
        Some(JsonVal::Number(n)) if n.is_finite() => Ok(*n),
        _ => Err(RexsError::parse(
            "rexs-bench",
            format!("missing or non-numeric field `{key}`"),
        )),
    }
}

fn get_u64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<u64, RexsError> {
    let n = get_f64(obj, key)?;
    if n < 0.0 || n.fract() != 0.0 {
        return Err(RexsError::parse(
            "rexs-bench",
            format!("field `{key}` must be a non-negative integer"),
        ));
    }
    Ok(n as u64)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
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

    fn parse_value(&mut self) -> Result<JsonVal, RexsError> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_literal(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(RexsError::parse(
                "rexs-bench",
                format!("unexpected JSON token '{}'", ch as char),
            )),
            None => Err(RexsError::parse("rexs-bench", "unexpected end of JSON")),
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, RexsError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(RexsError::parse(
                        "rexs-bench",
                        "expected ',' or ']' in JSON array",
                    ));
                }
            }
        }
        Ok(JsonVal::Array(items))
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, RexsError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(RexsError::parse("rexs-bench", "invalid JSON literal"))
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, RexsError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(RexsError::parse("rexs-bench", "expected string key"));
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(RexsError::parse("rexs-bench", "expected ':' after key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(RexsError::parse(
                        "rexs-bench",
                        "expected ',' or '}' in JSON object",
                    ));
                }
            }
        }
        Ok(JsonVal::Object(map))
    }

    fn parse_string(&mut self) -> Result<String, RexsError> {
        self.pos += 1; // '"'
        let mut raw = Vec::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(raw).map_err(|_| {
                        RexsError::parse("rexs-bench", "invalid UTF-8 in JSON string")
                    });
                }
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| RexsError::parse("rexs-bench", "unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => raw.push(b'"'),
                        b'\\' => raw.push(b'\\'),
                        b'/' => raw.push(b'/'),
                        b'n' => raw.push(b'\n'),
                        b'r' => raw.push(b'\r'),
                        b't' => raw.push(b'\t'),
                        _ => {
                            return Err(RexsError::parse(
                                "rexs-bench",
                                "unsupported JSON escape sequence",
                            ));
                        }
                    }
                }
                _ => raw.push(b),
            }
        }
        Err(RexsError::parse("rexs-bench", "unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<JsonVal, RexsError> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| RexsError::parse("rexs-bench", "invalid UTF-8 in number"))?;
        let val = slice
            .parse::<f64>()
            .map_err(|_| RexsError::parse("rexs-bench", format!("invalid number `{slice}`")))?;
        Ok(JsonVal::Number(val))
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
        use rexs_core::{
            AmdIsaInstruction, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
            TelemetryMemoryClass,
        };

        let prov = ProvenanceMetadata::new(
            "bench-orvia-check",
            "ReXS",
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
