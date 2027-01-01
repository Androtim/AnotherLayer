//! Privacy-safe structured crash & flight-recorder diagnostic bundle generator.
//!
//! Captures build metadata, active hardware probe info, recent lossless
//! [`FlightRecorder`](crate::FlightRecorder) events (`rows_lost`), 5-class memory peaks,
//! recently compiled shader hashes, and structured exception/fault context into a
//! clean JSON bundle with strict automatic path sanitization so users can attach reports
//! to GitHub issues without leaking private local host paths or usernames.

use crate::telemetry::{
    sanitize_label, ClassByteCounters, SubsystemDomain, TelemetryMemoryClass, TelemetrySnapshot,
    TelemetryValue,
};
use crate::{build_info, AlError, ErrorKind};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Schema version for exported [`CrashDiagnosticBundle`] JSON payloads.
pub const CRASH_BUNDLE_SCHEMA_VERSION: u32 = 1;

/// Default maximum number of recent flight-recorder events included in a crash bundle.
pub const DEFAULT_CRASH_BUNDLE_MAX_EVENTS: usize = 64;

/// Hard upper bound on recent flight-recorder events retained in a single crash bundle.
pub const MAX_CRASH_BUNDLE_EVENTS: usize = 1024;

/// Hard upper bound on compiled shader hash entries retained in a single crash bundle.
pub const MAX_CRASH_BUNDLE_SHADERS: usize = 256;

/// Hard upper bound on key/value fields retained per crash event.
pub const MAX_CRASH_EVENT_FIELDS: usize = 64;

/// Hard upper bound on byte length of sanitized free-form crash text fields.
pub const MAX_CRASH_TEXT_BYTES: usize = 4096;

/// Hard upper bound on byte length of sanitized path/label crash fields.
pub const MAX_CRASH_LABEL_BYTES: usize = 256;

/// Active GPU / backend probe metadata attached to a diagnostic bundle.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HardwareProbeSummary {
    pub backend: String,
    pub device_name: String,
    pub vendor_id: String,
    pub device_id: String,
    pub driver_version: String,
    pub api_version: String,
    pub wave_target: String,
    pub vram_budget_bytes: u64,
}

/// Metadata for a recently compiled or cached shader recorded before a fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledShaderHashEntry {
    pub shader_name: String,
    pub stage: String,
    pub key_sha256: String,
    pub spirv_sha256: String,
    pub cache_hit: bool,
    pub elapsed_us: u64,
}

/// Structured exception / fault context captured by the runtime trap handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultContext {
    pub code: u32,
    pub code_name: String,
    pub fault_addr: u64,
    pub module_rva: u64,
    pub instruction_pointer: u64,
    pub module_name: String,
    pub thread_id: u64,
    pub description: String,
}

impl FaultContext {
    /// Creates a structured fault descriptor from raw exception fields.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code: u32,
        code_name: impl Into<String>,
        fault_addr: u64,
        module_rva: u64,
        instruction_pointer: u64,
        module_name: impl Into<String>,
        thread_id: u64,
        description: impl Into<String>,
    ) -> Self {
        Self {
            code,
            code_name: code_name.into(),
            fault_addr,
            module_rva,
            instruction_pointer,
            module_name: module_name.into(),
            thread_id,
            description: description.into(),
        }
    }
}

/// Sanitized memory peak summary for one [`TelemetryMemoryClass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryClassPeakSummary {
    pub class: TelemetryMemoryClass,
    pub counters: ClassByteCounters,
}

/// Sanitized telemetry event retained inside a [`CrashDiagnosticBundle`].
#[derive(Debug, Clone, PartialEq)]
pub struct SanitizedCrashEvent {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub thread_id: u64,
    pub domain: SubsystemDomain,
    pub kind: String,
    pub duration_us: Option<u64>,
    pub message: String,
    pub fields: BTreeMap<String, TelemetryValue>,
}

/// Complete, privacy-safe crash & diagnostic bundle ready for JSON export.
#[derive(Debug, Clone, PartialEq)]
pub struct CrashDiagnosticBundle {
    pub schema_version: u32,
    pub bundle_kind: &'static str,
    pub brand: String,
    pub build_label: String,
    pub crate_name: String,
    pub crate_version: String,
    pub target_os: String,
    pub target_arch: String,
    pub profile: String,
    pub run_id: String,
    pub source_kind: String,
    pub rows_lost: u64,
    pub total_event_count: u64,
    pub hardware_probe: HardwareProbeSummary,
    pub fault: FaultContext,
    pub memory_peaks: [MemoryClassPeakSummary; 5],
    pub vram_budget_bytes: u64,
    pub vram_usage_bytes: u64,
    pub vram_headroom_bytes: u64,
    pub pressure_0_1: f64,
    pub last_compiled_shaders: Vec<CompiledShaderHashEntry>,
    pub recent_events: Vec<SanitizedCrashEvent>,
}

/// Fluent builder for [`CrashDiagnosticBundle`].
pub struct CrashDiagnosticBundleBuilder<'a> {
    snapshot: &'a TelemetrySnapshot,
    fault: FaultContext,
    build_label: String,
    hardware_probe: HardwareProbeSummary,
    shader_hashes: Vec<CompiledShaderHashEntry>,
    max_events: usize,
}

impl<'a> CrashDiagnosticBundleBuilder<'a> {
    /// Sets a human-readable build tag (e.g. `AnotherLayer Build 1` or git short SHA).
    #[must_use]
    pub fn with_build_label(mut self, label: impl Into<String>) -> Self {
        self.build_label = label.into();
        self
    }

    /// Attaches active GPU/backend probe metadata.
    #[must_use]
    pub fn with_hardware_probe(mut self, probe: HardwareProbeSummary) -> Self {
        self.hardware_probe = probe;
        self
    }

    /// Attaches the most recently compiled or cached shader entries.
    #[must_use]
    pub fn with_shader_hashes(mut self, entries: Vec<CompiledShaderHashEntry>) -> Self {
        self.shader_hashes = entries;
        self
    }

    /// Limits the retained flight-recorder tail to at most `max_events`.
    #[must_use]
    pub fn with_max_events(mut self, max_events: usize) -> Self {
        self.max_events = max_events;
        self
    }

    /// Finalizes and sanitizes all fields into a privacy-safe [`CrashDiagnosticBundle`].
    #[must_use]
    pub fn build(self) -> CrashDiagnosticBundle {
        let info = build_info();
        let snap = self.snapshot;

        let sanitized_fault = FaultContext {
            code: self.fault.code,
            code_name: sanitize_crash_text(&self.fault.code_name),
            fault_addr: self.fault.fault_addr,
            module_rva: self.fault.module_rva,
            instruction_pointer: self.fault.instruction_pointer,
            module_name: sanitize_path_or_label(&self.fault.module_name),
            thread_id: self.fault.thread_id,
            description: sanitize_crash_text(&self.fault.description),
        };

        let sanitized_probe = HardwareProbeSummary {
            backend: sanitize_crash_text(&self.hardware_probe.backend),
            device_name: sanitize_crash_text(&self.hardware_probe.device_name),
            vendor_id: sanitize_crash_text(&self.hardware_probe.vendor_id),
            device_id: sanitize_crash_text(&self.hardware_probe.device_id),
            driver_version: sanitize_crash_text(&self.hardware_probe.driver_version),
            api_version: sanitize_crash_text(&self.hardware_probe.api_version),
            wave_target: sanitize_crash_text(&self.hardware_probe.wave_target),
            vram_budget_bytes: self.hardware_probe.vram_budget_bytes,
        };

        let memory_peaks = [
            MemoryClassPeakSummary {
                class: TelemetryMemoryClass::DeviceLocal,
                counters: snap.memory.device_local,
            },
            MemoryClassPeakSummary {
                class: TelemetryMemoryClass::Upload,
                counters: snap.memory.upload,
            },
            MemoryClassPeakSummary {
                class: TelemetryMemoryClass::Readback,
                counters: snap.memory.readback,
            },
            MemoryClassPeakSummary {
                class: TelemetryMemoryClass::HostMappedDynamic,
                counters: snap.memory.host_mapped_dynamic,
            },
            MemoryClassPeakSummary {
                class: TelemetryMemoryClass::TransientAliased,
                counters: snap.memory.transient_aliased,
            },
        ];

        let shader_skip = self
            .shader_hashes
            .len()
            .saturating_sub(MAX_CRASH_BUNDLE_SHADERS);
        let sanitized_shaders = self
            .shader_hashes
            .into_iter()
            .skip(shader_skip)
            .map(|s| CompiledShaderHashEntry {
                shader_name: sanitize_path_or_label(&s.shader_name),
                stage: sanitize_crash_text(&s.stage),
                key_sha256: sanitize_crash_text(&s.key_sha256),
                spirv_sha256: sanitize_crash_text(&s.spirv_sha256),
                cache_hit: s.cache_hit,
                elapsed_us: s.elapsed_us,
            })
            .collect();

        let effective_max_events = self.max_events.min(MAX_CRASH_BUNDLE_EVENTS);
        let total_recent = snap.recent_events.len();
        let skip = total_recent.saturating_sub(effective_max_events);
        let recent_events = snap
            .recent_events
            .iter()
            .skip(skip)
            .map(|ev| {
                let mut fields = BTreeMap::new();
                for (k, v) in ev.fields.iter().take(MAX_CRASH_EVENT_FIELDS) {
                    let clean_key = sanitize_crash_text(k);
                    let clean_val = match v {
                        TelemetryValue::Str(s) => TelemetryValue::Str(sanitize_crash_text(s)),
                        other => other.clone(),
                    };
                    fields.insert(clean_key, clean_val);
                }
                SanitizedCrashEvent {
                    seq: ev.seq,
                    timestamp_ns: ev.timestamp_ns,
                    thread_id: ev.thread_tag,
                    domain: ev.domain,
                    kind: sanitize_crash_text(&ev.kind),
                    duration_us: ev.duration_us,
                    message: sanitize_crash_text(&ev.message),
                    fields,
                }
            })
            .collect();

        CrashDiagnosticBundle {
            schema_version: CRASH_BUNDLE_SCHEMA_VERSION,
            bundle_kind: "al_crash_diagnostic_v1",
            brand: sanitize_crash_text(&snap.provenance.brand),
            build_label: sanitize_crash_text(&self.build_label),
            crate_name: info.crate_name.to_owned(),
            crate_version: sanitize_crash_text(&snap.provenance.crate_version),
            target_os: sanitize_crash_text(&snap.provenance.target_os),
            target_arch: sanitize_crash_text(&snap.provenance.target_arch),
            profile: info.profile.to_owned(),
            run_id: sanitize_path_or_label(&snap.provenance.run_id),
            source_kind: snap.provenance.run_kind.as_str().to_owned(),
            rows_lost: snap.rows_lost,
            total_event_count: snap.event_count,
            hardware_probe: sanitized_probe,
            fault: sanitized_fault,
            memory_peaks,
            vram_budget_bytes: snap.memory.vram_budget_bytes,
            vram_usage_bytes: snap.memory.vram_usage_bytes,
            vram_headroom_bytes: snap.memory.vram_headroom_bytes,
            pressure_0_1: if snap.memory.pressure_0_1.is_finite() && snap.memory.pressure_0_1 != 0.0
            {
                snap.memory.pressure_0_1.clamp(0.0, 1.0)
            } else {
                0.0
            },
            last_compiled_shaders: sanitized_shaders,
            recent_events,
        }
    }
}

impl CrashDiagnosticBundle {
    /// Starts constructing a sanitized diagnostic bundle from a [`TelemetrySnapshot`]
    /// and a structured [`FaultContext`].
    #[must_use]
    pub fn builder<'a>(
        snapshot: &'a TelemetrySnapshot,
        fault: FaultContext,
    ) -> CrashDiagnosticBundleBuilder<'a> {
        CrashDiagnosticBundleBuilder {
            snapshot,
            fault,
            build_label: snapshot.provenance.build_commit.clone(),
            hardware_probe: HardwareProbeSummary::default(),
            shader_hashes: Vec::new(),
            max_events: DEFAULT_CRASH_BUNDLE_MAX_EVENTS,
        }
    }

    /// Serializes the diagnostic bundle to deterministic, pretty-printed JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"schema_version\": {},", self.schema_version);
        let _ = writeln!(
            out,
            "  \"bundle_kind\": \"{}\",",
            escape_json(self.bundle_kind)
        );
        out.push_str("  \"build\": {\n");
        let _ = writeln!(out, "    \"brand\": \"{}\",", escape_json(&self.brand));
        let _ = writeln!(
            out,
            "    \"build_label\": \"{}\",",
            escape_json(&self.build_label)
        );
        let _ = writeln!(
            out,
            "    \"crate_name\": \"{}\",",
            escape_json(&self.crate_name)
        );
        let _ = writeln!(
            out,
            "    \"crate_version\": \"{}\",",
            escape_json(&self.crate_version)
        );
        let _ = writeln!(
            out,
            "    \"target_os\": \"{}\",",
            escape_json(&self.target_os)
        );
        let _ = writeln!(
            out,
            "    \"target_arch\": \"{}\",",
            escape_json(&self.target_arch)
        );
        let _ = writeln!(out, "    \"profile\": \"{}\"", escape_json(&self.profile));
        out.push_str("  },\n");

        out.push_str("  \"hardware_probe\": {\n");
        let _ = writeln!(
            out,
            "    \"backend\": \"{}\",",
            escape_json(&self.hardware_probe.backend)
        );
        let _ = writeln!(
            out,
            "    \"device_name\": \"{}\",",
            escape_json(&self.hardware_probe.device_name)
        );
        let _ = writeln!(
            out,
            "    \"vendor_id\": \"{}\",",
            escape_json(&self.hardware_probe.vendor_id)
        );
        let _ = writeln!(
            out,
            "    \"device_id\": \"{}\",",
            escape_json(&self.hardware_probe.device_id)
        );
        let _ = writeln!(
            out,
            "    \"driver_version\": \"{}\",",
            escape_json(&self.hardware_probe.driver_version)
        );
        let _ = writeln!(
            out,
            "    \"api_version\": \"{}\",",
            escape_json(&self.hardware_probe.api_version)
        );
        let _ = writeln!(
            out,
            "    \"wave_target\": \"{}\",",
            escape_json(&self.hardware_probe.wave_target)
        );
        let _ = writeln!(
            out,
            "    \"vram_budget_bytes\": {}",
            self.hardware_probe.vram_budget_bytes
        );
        out.push_str("  },\n");

        out.push_str("  \"fault\": {\n");
        let _ = writeln!(out, "    \"code\": {},", self.fault.code);
        let _ = writeln!(out, "    \"code_hex\": \"0x{:08x}\",", self.fault.code);
        let _ = writeln!(
            out,
            "    \"code_name\": \"{}\",",
            escape_json(&self.fault.code_name)
        );
        let _ = writeln!(
            out,
            "    \"fault_addr\": \"0x{:016x}\",",
            self.fault.fault_addr
        );
        let _ = writeln!(
            out,
            "    \"module_rva\": \"0x{:08x}\",",
            self.fault.module_rva
        );
        let _ = writeln!(
            out,
            "    \"instruction_pointer\": \"0x{:016x}\",",
            self.fault.instruction_pointer
        );
        let _ = writeln!(
            out,
            "    \"module_name\": \"{}\",",
            escape_json(&self.fault.module_name)
        );
        let _ = writeln!(out, "    \"thread_id\": {},", self.fault.thread_id);
        let _ = writeln!(
            out,
            "    \"description\": \"{}\"",
            escape_json(&self.fault.description)
        );
        out.push_str("  },\n");

        out.push_str("  \"memory_peaks\": {\n");
        let _ = writeln!(
            out,
            "    \"vram_budget_bytes\": {},",
            self.vram_budget_bytes
        );
        let _ = writeln!(out, "    \"vram_usage_bytes\": {},", self.vram_usage_bytes);
        let _ = writeln!(
            out,
            "    \"vram_headroom_bytes\": {},",
            self.vram_headroom_bytes
        );
        let pressure = if self.pressure_0_1.is_finite() && self.pressure_0_1 != 0.0 {
            self.pressure_0_1.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if pressure == 0.0 || (pressure.abs() >= 1e-4 && pressure.abs() < 1e15) {
            let _ = writeln!(out, "    \"pressure_0_1\": {pressure:.4},");
        } else {
            let _ = writeln!(out, "    \"pressure_0_1\": {pressure:e},");
        }
        out.push_str("    \"classes\": {\n");
        for (idx, entry) in self.memory_peaks.iter().enumerate() {
            let comma = if idx + 1 == self.memory_peaks.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(
                out,
                "      \"{}\": {{\"live_bytes\": {}, \"peak_bytes\": {}, \"alloc_count\": {}, \"free_count\": {}}}{}",
                entry.class.as_str(),
                entry.counters.live_bytes,
                entry.counters.peak_bytes,
                entry.counters.alloc_count,
                entry.counters.free_count,
                comma
            );
        }
        out.push_str("    }\n");
        out.push_str("  },\n");

        out.push_str("  \"last_compiled_shaders\": [\n");
        for (idx, sh) in self.last_compiled_shaders.iter().enumerate() {
            let comma = if idx + 1 == self.last_compiled_shaders.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(
                out,
                "    {{\"shader_name\": \"{}\", \"stage\": \"{}\", \"key_sha256\": \"{}\", \"spirv_sha256\": \"{}\", \"cache_hit\": {}, \"elapsed_us\": {}}}{}",
                escape_json(&sh.shader_name),
                escape_json(&sh.stage),
                escape_json(&sh.key_sha256),
                escape_json(&sh.spirv_sha256),
                sh.cache_hit,
                sh.elapsed_us,
                comma
            );
        }
        out.push_str("  ],\n");

        out.push_str("  \"telemetry\": {\n");
        let _ = writeln!(out, "    \"run_id\": \"{}\",", escape_json(&self.run_id));
        let _ = writeln!(
            out,
            "    \"source\": \"{}\",",
            escape_json(&self.source_kind)
        );
        let _ = writeln!(out, "    \"rows_lost\": {},", self.rows_lost);
        let _ = writeln!(out, "    \"event_count\": {},", self.total_event_count);
        out.push_str("    \"recent_events\": [\n");
        for (idx, ev) in self.recent_events.iter().enumerate() {
            let comma = if idx + 1 == self.recent_events.len() {
                ""
            } else {
                ","
            };
            let dur_str = match ev.duration_us {
                Some(d) => d.to_string(),
                None => "null".to_owned(),
            };
            let mut fields_json = String::from("{");
            for (f_idx, (k, v)) in ev.fields.iter().enumerate() {
                if f_idx > 0 {
                    fields_json.push_str(", ");
                }
                let val_str = match v {
                    TelemetryValue::U64(n) => n.to_string(),
                    TelemetryValue::I64(n) => n.to_string(),
                    TelemetryValue::F64(n) => {
                        let mut buf = String::new();
                        crate::telemetry::write_json_f64(&mut buf, *n);
                        buf
                    }
                    TelemetryValue::Bool(b) => b.to_string(),
                    TelemetryValue::Str(s) => format!("\"{}\"", escape_json(s)),
                };
                let _ = write!(fields_json, "\"{}\": {}", escape_json(k), val_str);
            }
            fields_json.push('}');
            let _ = writeln!(
                out,
                "      {{\"seq\": {}, \"timestamp_ns\": {}, \"thread_id\": {}, \"domain\": \"{}\", \"kind\": \"{}\", \"duration_us\": {}, \"message\": \"{}\", \"fields\": {}}}{}",
                ev.seq,
                ev.timestamp_ns,
                ev.thread_id,
                ev.domain.as_str(),
                escape_json(&ev.kind),
                dur_str,
                escape_json(&ev.message),
                fields_json,
                comma
            );
        }
        out.push_str("    ]\n");
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Writes the sanitized JSON bundle atomically or directly to `path`.
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<(), AlError> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|err| {
                    AlError::new(
                        ErrorKind::Io,
                        "core::crash_report",
                        format!("failed creating parent dir: {err}"),
                    )
                })?;
            }
        }
        fs::write(p, self.to_json()).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "core::crash_report",
                format!("failed writing crash diagnostic bundle: {err}"),
            )
        })
    }
}

/// Scrubs directory prefixes from a single file/module path or label.
#[must_use]
pub fn sanitize_path_or_label(input: &str) -> String {
    let trimmed = input
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\''))
        .trim();
    if trimmed.is_empty() {
        return "unnamed".to_owned();
    }
    let clean = if looks_like_host_path(trimmed) {
        format!("<redacted>/{}", sanitize_label(trimmed))
    } else {
        trimmed.to_owned()
    };
    let stripped = strip_control_chars(&clean);
    if stripped.trim().is_empty() {
        return "unnamed".to_owned();
    }
    truncate_utf8_owned(stripped, MAX_CRASH_LABEL_BYTES)
}

/// Scrubs any embedded Windows drive paths, UNC paths, or POSIX home/absolute paths
/// from free-form text so private local directory names and usernames never leak.
#[must_use]
pub fn sanitize_crash_text(input: &str) -> String {
    let bounded = truncate_utf8_slice(input, MAX_CRASH_TEXT_BYTES.saturating_mul(2));
    let mut out = String::with_capacity(bounded.len().min(MAX_CRASH_TEXT_BYTES));
    let mut first = true;
    let mut rest = bounded;
    while !rest.is_empty() {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        // Check for quoted host paths that may contain spaces (e.g. "C:\Users\alice\My Docs\a.dll").
        let first_ch = rest.chars().next().unwrap_or(' ');
        if first_ch == '"' || first_ch == '\'' {
            if let Some(close_rel) = rest[1..].find(first_ch) {
                let inner = &rest[1..1 + close_rel];
                let after = &rest[1 + close_rel + 1..];
                if inner.contains(char::is_whitespace) && looks_like_host_path(inner) {
                    if !first {
                        out.push(' ');
                    }
                    out.push(first_ch);
                    out.push_str("<redacted>/");
                    out.push_str(&sanitize_label(inner));
                    out.push(first_ch);
                    // Sanitize any immediately attached suffix (punctuation or glued path token).
                    let punct_end = after
                        .find(|c: char| c.is_whitespace())
                        .unwrap_or(after.len());
                    if punct_end > 0 {
                        out.push_str(&sanitize_embedded_token(&after[..punct_end]));
                    }
                    rest = &after[punct_end..];
                    first = false;
                    if out.len() >= MAX_CRASH_TEXT_BYTES {
                        break;
                    }
                    continue;
                }
            }
        }
        let tok_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let raw_tok = &rest[..tok_end];
        if !first {
            out.push(' ');
        }
        out.push_str(&sanitize_embedded_token(raw_tok));
        first = false;
        rest = &rest[tok_end..];
        if out.len() >= MAX_CRASH_TEXT_BYTES {
            break;
        }
    }
    truncate_utf8_owned(strip_control_chars(&out), MAX_CRASH_TEXT_BYTES)
}

fn truncate_utf8_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn truncate_utf8_owned(mut s: String, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s
}

fn strip_control_chars(s: &str) -> String {
    if !s.chars().any(|c| (c as u32) < 0x20 || c == '\u{007f}') {
        return s.to_owned();
    }
    s.chars()
        .filter(|&c| (c as u32) >= 0x20 && c != '\u{007f}')
        .collect()
}

fn sanitize_embedded_token(tok: &str) -> String {
    let prefix_len = tok
        .find(|c: char| !matches!(c, '"' | '\'' | '(' | '[' | '{' | '<'))
        .unwrap_or(tok.len());
    let suffix_start = tok
        .rfind(|c: char| !matches!(c, '"' | '\'' | ')' | ']' | '}' | '>' | ',' | ';' | '.'))
        .map(|i| i + tok[i..].chars().next().map_or(1, char::len_utf8))
        .unwrap_or(prefix_len);

    if prefix_len >= suffix_start {
        return tok.to_owned();
    }

    let prefix = &tok[..prefix_len];
    let core = &tok[prefix_len..suffix_start];
    let suffix = &tok[suffix_start..];

    if let Some((key, val)) = core.split_once('=') {
        let key_is_path = looks_like_host_path(key);
        let val_is_path = looks_like_host_path(val.trim_matches(|c| matches!(c, '"' | '\'')));
        if key_is_path || val_is_path {
            let clean_key = if key_is_path {
                format!("<redacted>/{}", sanitize_label(key))
            } else {
                key.to_owned()
            };
            let clean_val = if val_is_path {
                sanitize_path_or_label(val)
            } else {
                val.to_owned()
            };
            return format!("{prefix}{clean_key}={clean_val}{suffix}");
        }
    }

    if looks_like_host_path(core) {
        let base = sanitize_label(core);
        return format!("{prefix}<redacted>/{base}{suffix}");
    }

    // Handle prefix-attached host paths such as `error:C:\Users\alice\a.dll`
    // without mis-splitting a Windows drive prefix (`C:\...`) or URI (`file://...`).
    if let Some((key, val)) = core.split_once(':') {
        let key_is_drive = key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic();
        let is_uri_scheme = val.starts_with("//");
        if !key_is_drive && !is_uri_scheme && !val.is_empty() {
            let val_trimmed = val.trim_matches(|c| matches!(c, '"' | '\''));
            if looks_like_host_path(val_trimmed) {
                return format!("{prefix}{key}:{}{suffix}", sanitize_path_or_label(val));
            }
        }
    }

    tok.to_owned()
}

fn looks_like_host_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    let has_windows_drive = bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/');
    if has_windows_drive || s.starts_with("\\\\") || s.starts_with("~/") || s.starts_with("~\\") {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    if lower.contains("file://")
        || lower.contains("/users/")
        || lower.contains("\\users\\")
        || lower.contains("/home/")
        || lower.contains("\\home\\")
        || lower.contains("appdata")
    {
        return true;
    }
    // Multi-segment POSIX absolute path (e.g. `/opt/anotherlayer/foo.spv` or `/var/tmp/x`)
    // or Windows root-relative path (`\secret\dir\file.dll`), leaving short identifiers intact.
    if (s.starts_with('/') && s[1..].contains('/'))
        || (s.starts_with('\\') && s[1..].contains('\\'))
    {
        return true;
    }
    false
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
            '\u{007f}' => out.push_str("\\u007f"),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn sanitizes_windows_and_posix_private_paths_everywhere() {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "C:\\Users\\alice\\Desktop\\secret_run",
            "AnotherLayer",
            "build-test",
            HostCpuFeatures::default(),
            false,
            RunKind::LiveHardware,
        ));
        let mut fields = BTreeMap::new();
        fields.insert(
            "cache_file".to_owned(),
            TelemetryValue::Str(
                "/home/bob/.local/share/anotherlayer/cache/deadbeef.alsc".to_owned(),
            ),
        );
        fields.insert(
            "host_dir".to_owned(),
            TelemetryValue::Str("D:\\Private\\Projects\\tools\\shader.spv".to_owned()),
        );
        recorder.emit_event(
            SubsystemDomain::Rhi,
            "shader.cache_miss",
            Some(120),
            "Failed reading 'C:\\Users\\alice\\AppData\\Local\\Temp\\bad_shader.alsc' and /Users/carol/Desktop/test.spv",
            fields,
        );

        let mut snap = recorder.snapshot(16);
        snap.recent_events.push(crate::TelemetryEvent {
            seq: 99,
            timestamp_ns: 1_000,
            thread_tag: 7,
            domain: SubsystemDomain::Rhi,
            kind: "shader.direct_probe".to_owned(),
            duration_us: Some(12),
            message: "Direct event path 'C:\\Users\\alice\\AppData\\Local\\Temp\\bad_shader.alsc' and /Users/carol/Desktop/test.spv".to_owned(),
            fields: BTreeMap::new(),
        });
        let fault = FaultContext::new(
            0xC000_0005,
            "EXCEPTION_ACCESS_VIOLATION",
            0x0000_7FF6_1234_5678,
            0x0004_5678,
            0x0000_7FF6_1234_0010,
            "C:\\Users\\alice\\Documents\\builds\\guest_mod.dll",
            42,
            "Write violation at path=/home/bob/work/secret_assets/mesh.bin inside D:\\Private\\vault\\bin.exe",
        );

        let bundle = CrashDiagnosticBundle::builder(&snap, fault)
            .with_build_label("AnotherLayer Build 1")
            .with_shader_hashes(vec![CompiledShaderHashEntry {
                shader_name: "/Users/carol/shaders/gbuffer_fs.alsc".to_owned(),
                stage: "Fragment".to_owned(),
                key_sha256: "abcd1234".to_owned(),
                spirv_sha256: "ef567890".to_owned(),
                cache_hit: false,
                elapsed_us: 95,
            }])
            .build();

        let json = bundle.to_json();
        for forbidden in [
            "alice",
            "bob",
            "carol",
            "C:\\Users",
            "C:\\\\Users",
            "D:\\Private",
            "D:\\\\Private",
            "/home/",
            "/Users/",
            "AppData",
            "secret_assets",
        ] {
            assert!(
                !json.contains(forbidden),
                "crash bundle leaked private path token `{forbidden}`:\n{json}"
            );
        }
        assert!(json.contains("<redacted>/guest_mod.dll"));
        assert!(json.contains("<redacted>/bad_shader.alsc"));
        assert!(json.contains("<redacted>/test.spv"));
        assert!(json.contains("<redacted>/deadbeef.alsc"));
        assert!(json.contains("<redacted>/gbuffer_fs.alsc"));
    }

    #[test]
    fn retains_exact_fault_context_memory_peaks_shader_hashes_and_telemetry() {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "m6-crash-selftest",
            "AnotherLayer",
            "abc1234",
            HostCpuFeatures::default(),
            false,
            RunKind::LiveHardware,
        ));
        recorder.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, 64 * 1024 * 1024);
        recorder.record_memory_alloc(TelemetryMemoryClass::Upload, 16 * 1024 * 1024);
        recorder.record_memory_free(TelemetryMemoryClass::DeviceLocal, 16 * 1024 * 1024);
        recorder.record_vram_budget_sample(8_000_000_000, 3_200_000_000, 0.25, 1.0);

        for i in 0..5u64 {
            recorder.emit_event(
                SubsystemDomain::Rhi,
                "rhi.frame",
                Some(180 + i),
                format!("frame {i} rendered"),
                BTreeMap::new(),
            );
        }

        let snap = recorder.snapshot(16);
        assert_eq!(snap.rows_lost, 0);

        let fault = FaultContext::new(
            0xC000_0005,
            "EXCEPTION_ACCESS_VIOLATION_SELF_TEST",
            0x0000_7FF6_0012_4890,
            0x0002_4890,
            0x0000_7FF6_0012_4800,
            "al_guest.dll",
            777,
            "Synthetic diagnostic self-test fault",
        );
        let probe = HardwareProbeSummary {
            backend: "Vulkan 1.4.357".to_owned(),
            device_name: "NVIDIA GeForce RTX 4060 Ti".to_owned(),
            vendor_id: "0x10de".to_owned(),
            device_id: "0x2803".to_owned(),
            driver_version: "566.0".to_owned(),
            api_version: "1.4.357".to_owned(),
            wave_target: "Wave32".to_owned(),
            vram_budget_bytes: 7_529_824_256,
        };
        let shaders = vec![CompiledShaderHashEntry {
            shader_name: "m6_gbuffer_fs_00".to_owned(),
            stage: "Fragment".to_owned(),
            key_sha256: "11112222".to_owned(),
            spirv_sha256: "33334444".to_owned(),
            cache_hit: true,
            elapsed_us: 41,
        }];

        let bundle = CrashDiagnosticBundle::builder(&snap, fault)
            .with_hardware_probe(probe)
            .with_shader_hashes(shaders)
            .with_max_events(3)
            .build();

        assert_eq!(bundle.rows_lost, 0);
        assert_eq!(bundle.recent_events.len(), 3);
        assert_eq!(bundle.memory_peaks[0].counters.peak_bytes, 64 * 1024 * 1024);
        assert_eq!(bundle.memory_peaks[0].counters.live_bytes, 48 * 1024 * 1024);
        assert_eq!(bundle.memory_peaks[1].counters.peak_bytes, 16 * 1024 * 1024);

        let json = bundle.to_json();
        assert!(json.contains("\"code_hex\": \"0xc0000005\""));
        assert!(json.contains("\"fault_addr\": \"0x00007ff600124890\""));
        assert!(json.contains("\"module_rva\": \"0x00024890\""));
        assert!(json.contains("\"thread_id\": 777"));
        assert!(json.contains("\"rows_lost\": 0"));
        assert!(json.contains("\"event_count\": 5"));
        assert!(json.contains("\"m6_gbuffer_fs_00\""));
        assert!(json.contains("\"NVIDIA GeForce RTX 4060 Ti\""));
        assert!(json.contains("\"peak_bytes\": 67108864"));
    }
}
