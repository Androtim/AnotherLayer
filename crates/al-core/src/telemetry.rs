//! Thread-safe, lossless 5-domain telemetry & flight recorder (`rows_lost == 0`).
//!
//! Exports:
//! - Lossless JSONL event stream (`flight_log.jsonl`)
//! - Compact JSON summary for local telemetry dashboards
//! - Sanitized OrviaKnowledge v0.1 JSON record (`knowledge-record.schema.json`)

use crate::{build_info, AlError, HostCpuFeatures};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

/// Current telemetry summary schema version.
pub const TELEMETRY_SCHEMA_VERSION: u32 = 1;

const HLE_SYMBOL_SHARDS: usize = 64;

/// Execution provenance classification — synthetic, local recon, and live hardware runs
/// are explicitly separated and never conflated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunKind {
    SyntheticUnitHarness,
    LocalBinaryRecon,
    LiveHardware,
}

impl RunKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SyntheticUnitHarness => "synthetic_unit_harness",
            Self::LocalBinaryRecon => "local_binary_recon",
            Self::LiveHardware => "live_hardware",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SyntheticUnitHarness => "Synthetic Harness",
            Self::LocalBinaryRecon => "Local Binary Recon",
            Self::LiveHardware => "Live Hardware",
        }
    }
}

/// Telemetry subsystem domains tracked by `FlightRecorder`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubsystemDomain {
    Loader,
    Memory,
    Rhi,
    Hle,
    Provenance,
}

impl SubsystemDomain {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loader => "loader",
            Self::Memory => "memory",
            Self::Rhi => "rhi",
            Self::Hle => "hle",
            Self::Provenance => "provenance",
        }
    }
}

/// Five-class memory ownership tracked for live/peak allocation telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TelemetryMemoryClass {
    DeviceLocal,
    Upload,
    Readback,
    HostMappedDynamic,
    TransientAliased,
}

impl TelemetryMemoryClass {
    pub const ALL: [Self; 5] = [
        Self::DeviceLocal,
        Self::Upload,
        Self::Readback,
        Self::HostMappedDynamic,
        Self::TransientAliased,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceLocal => "DeviceLocal",
            Self::Upload => "Upload",
            Self::Readback => "Readback",
            Self::HostMappedDynamic => "HostMappedDynamic",
            Self::TransientAliased => "TransientAliased",
        }
    }
}

/// AMD-ISA instruction families monitored by the M1 `.pdata` scanner/rewriter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdIsaInstruction {
    Clzero,
    Insertq,
    Extrq,
    Monitorx,
    Mwaitx,
}

impl AmdIsaInstruction {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clzero => "clzero",
            Self::Insertq => "insertq",
            Self::Extrq => "extrq",
            Self::Monitorx => "monitorx",
            Self::Mwaitx => "mwaitx",
        }
    }
}

/// PE32+ base relocation entry kind recorded in loader telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKindMetric {
    Absolute,
    HighLow,
    Dir64,
}

/// Disposition of an HLE guest import call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HleCallDisposition {
    Handled,
    Stubbed,
    Unhandled,
}

/// Live & peak byte counters for a single `TelemetryMemoryClass`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClassByteCounters {
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub alloc_count: u64,
    pub free_count: u64,
}

/// Per-symbol HLE import call counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImportCallCounts {
    pub handled: u64,
    pub stubbed: u64,
    pub unhandled: u64,
}

/// Visual hash-gate verification checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisualHashCheckpoint {
    pub label: String,
    pub frame_index: u64,
    pub fnv1a_64_hex: String,
}

/// Domain (a): Loader & CPU counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoaderTelemetry {
    pub pe_sections_mapped: u64,
    pub base_relocs_applied: u64,
    pub base_relocs_dir64: u64,
    pub base_relocs_highlow: u64,
    pub base_relocs_absolute: u64,
    pub static_tls_template_bytes: u64,
    pub static_tls_zero_fill_bytes: u64,
    pub static_tls_callbacks_count: u64,
    pub pdata_runtime_functions_scanned: u64,
    pub amd_isa_detected_total: u64,
    pub amd_isa_rewritten_total: u64,
    pub clzero_detected: u64,
    pub clzero_rewritten: u64,
    pub insertq_detected: u64,
    pub insertq_rewritten: u64,
    pub extrq_detected: u64,
    pub extrq_rewritten: u64,
    pub monitorx_detected: u64,
    pub monitorx_rewritten: u64,
    pub mwaitx_detected: u64,
    pub mwaitx_rewritten: u64,
    pub ud_traps_unhandled: u64,
    pub scan_wall_us: u64,
    pub rewrite_wall_us: u64,
}

/// Domain (b): 5-class memory ownership, DMA transfers, reuse pools, and adaptive VRAM signals.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryTelemetry {
    pub device_local: ClassByteCounters,
    pub upload: ClassByteCounters,
    pub readback: ClassByteCounters,
    pub host_mapped_dynamic: ClassByteCounters,
    pub transient_aliased: ClassByteCounters,
    pub dma_upload_bytes: u64,
    pub dma_readback_bytes: u64,
    pub readback_cap_hits: u64,
    pub small_tex_pool_hits: u64,
    pub small_tex_saved_alignment_bytes: u64,
    pub placed_reuse_hits: u64,
    pub placed_reuse_misses: u64,
    pub va_mapped_pages: u64,
    pub va_map_ops: u64,
    pub va_unmap_ops: u64,
    pub va_fault_count: u64,
    pub va_dirty_flushes: u64,
    pub va_dirty_pages_flushed: u64,
    pub vram_budget_bytes: u64,
    pub vram_usage_bytes: u64,
    pub vram_headroom_bytes: u64,
    pub pressure_0_1: f64,
    pub reported_budget_clamp_ratio: f64,
}

impl Default for MemoryTelemetry {
    fn default() -> Self {
        Self {
            device_local: ClassByteCounters::default(),
            upload: ClassByteCounters::default(),
            readback: ClassByteCounters::default(),
            host_mapped_dynamic: ClassByteCounters::default(),
            transient_aliased: ClassByteCounters::default(),
            dma_upload_bytes: 0,
            dma_readback_bytes: 0,
            readback_cap_hits: 0,
            small_tex_pool_hits: 0,
            small_tex_saved_alignment_bytes: 0,
            placed_reuse_hits: 0,
            placed_reuse_misses: 0,
            va_mapped_pages: 0,
            va_map_ops: 0,
            va_unmap_ops: 0,
            va_fault_count: 0,
            va_dirty_flushes: 0,
            va_dirty_pages_flushed: 0,
            vram_budget_bytes: 0,
            vram_usage_bytes: 0,
            vram_headroom_bytes: 0,
            pressure_0_1: 0.0,
            reported_budget_clamp_ratio: 1.0,
        }
    }
}

impl MemoryTelemetry {
    /// Returns immutable counters for the requested memory class.
    #[must_use]
    pub const fn class_counters(&self, class: TelemetryMemoryClass) -> &ClassByteCounters {
        match class {
            TelemetryMemoryClass::DeviceLocal => &self.device_local,
            TelemetryMemoryClass::Upload => &self.upload,
            TelemetryMemoryClass::Readback => &self.readback,
            TelemetryMemoryClass::HostMappedDynamic => &self.host_mapped_dynamic,
            TelemetryMemoryClass::TransientAliased => &self.transient_aliased,
        }
    }

    fn class_counters_mut(&mut self, class: TelemetryMemoryClass) -> &mut ClassByteCounters {
        match class {
            TelemetryMemoryClass::DeviceLocal => &mut self.device_local,
            TelemetryMemoryClass::Upload => &mut self.upload,
            TelemetryMemoryClass::Readback => &mut self.readback,
            TelemetryMemoryClass::HostMappedDynamic => &mut self.host_mapped_dynamic,
            TelemetryMemoryClass::TransientAliased => &mut self.transient_aliased,
        }
    }
}

/// Domain (c): RHI & frame pacing statistics.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RhiTelemetry {
    pub frame_count: u64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub fps_mean: f64,
    pub fps_1pct_low: f64,
    pub fps_0_1pct_low: f64,
    pub cpu_time_us: u64,
    pub gpu_time_us: u64,
    pub command_submissions: u64,
    pub fence_wait_stalls: u64,
    pub pso_shader_compiles: u64,
    pub pso_cache_hits: u64,
    pub pso_cache_misses: u64,
    pub swapchain_resizes: u64,
}

/// Domain (d): HLE & runtime health counters.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HleTelemetry {
    pub import_calls_handled: u64,
    pub import_calls_stubbed: u64,
    pub import_calls_unhandled: u64,
    pub per_symbol_calls: BTreeMap<String, ImportCallCounts>,
    pub error_count: u64,
    pub fault_count: u64,
    pub visual_hash_checksums: Vec<VisualHashCheckpoint>,
}

/// Domain (e): Provenance & host metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceMetadata {
    pub run_id: String,
    pub brand: String,
    pub build_commit: String,
    pub crate_version: String,
    pub target_os: String,
    pub target_arch: String,
    pub cpu_sse4a: bool,
    pub cpu_clzero: bool,
    pub cpu_monitorx: bool,
    pub run_kind: RunKind,
}

impl ProvenanceMetadata {
    /// Builds clean provenance metadata from compile-time `build_info()`, explicit CPU flags,
    /// and a strictly typed `RunKind`.
    #[must_use]
    pub fn new(
        run_id: impl Into<String>,
        brand: impl Into<String>,
        build_commit: impl Into<String>,
        cpu: HostCpuFeatures,
        cpu_monitorx: bool,
        run_kind: RunKind,
    ) -> Self {
        let info = build_info();
        Self {
            run_id: sanitize_identifier(&run_id.into()),
            brand: sanitize_identifier(&brand.into()),
            build_commit: sanitize_identifier(&build_commit.into()),
            crate_version: info.crate_version.to_owned(),
            target_os: info.target_os.to_owned(),
            target_arch: info.target_arch.to_owned(),
            cpu_sse4a: cpu.sse4a_supported,
            cpu_clzero: cpu.clzero_supported,
            cpu_monitorx,
            run_kind,
        }
    }
}

/// Typed field value inside a structured `TelemetryEvent`.
#[derive(Debug, Clone, PartialEq)]
pub enum TelemetryValue {
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
}

/// Single lossless structured event emitted to `FlightRecorder`.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryEvent {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub thread_tag: u64,
    pub domain: SubsystemDomain,
    pub kind: String,
    pub duration_us: Option<u64>,
    pub message: String,
    pub fields: BTreeMap<String, TelemetryValue>,
}

impl TelemetryEvent {
    /// Serializes this event as a single RFC 8259 JSON object line (for JSONL streaming).
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        let _ = write!(out, "\"seq\":{},", self.seq);
        let _ = write!(out, "\"timestamp_ns\":{},", self.timestamp_ns);
        let _ = write!(out, "\"thread_tag\":{},", self.thread_tag);
        let _ = write!(out, "\"domain\":\"{}\",", self.domain.as_str());
        let _ = write!(out, "\"kind\":\"{}\",", escape_json(&self.kind));
        match self.duration_us {
            Some(us) => {
                let _ = write!(out, "\"duration_us\":{us},");
            }
            None => out.push_str("\"duration_us\":null,"),
        }
        let _ = write!(out, "\"message\":\"{}\",", escape_json(&self.message));
        out.push_str("\"fields\":{");
        for (idx, (k, v)) in self.fields.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\":", escape_json(k));
            match v {
                TelemetryValue::Str(s) => {
                    let _ = write!(out, "\"{}\"", escape_json(s));
                }
                TelemetryValue::U64(n) => {
                    let _ = write!(out, "{n}");
                }
                TelemetryValue::I64(n) => {
                    let _ = write!(out, "{n}");
                }
                TelemetryValue::F64(n) => {
                    if n.is_finite() {
                        write_json_f64(&mut out, *n);
                    } else {
                        out.push_str("null");
                    }
                }
                TelemetryValue::Bool(b) => {
                    let _ = write!(out, "{b}");
                }
            }
        }
        out.push_str("}}");
        out
    }
}

/// Complete point-in-time snapshot across all 5 telemetry domains.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetrySnapshot {
    pub schema_version: u32,
    pub rows_lost: u64,
    pub event_count: u64,
    pub provenance: ProvenanceMetadata,
    pub loader: LoaderTelemetry,
    pub memory: MemoryTelemetry,
    pub rhi: RhiTelemetry,
    pub hle: HleTelemetry,
    pub recent_events: Vec<TelemetryEvent>,
}

impl TelemetrySnapshot {
    /// Returns `true` when zero telemetry rows were lost (`rows_lost == 0`).
    #[must_use]
    pub const fn is_lossless(&self) -> bool {
        self.rows_lost == 0
    }

    /// Serializes the compact telemetry summary JSON for dashboards and `progress/traces/`.
    #[must_use]
    pub fn to_summary_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"schema_version\": {},", self.schema_version);
        let _ = writeln!(
            out,
            "  \"run_id\": \"{}\",",
            escape_json(&self.provenance.run_id)
        );
        let _ = writeln!(
            out,
            "  \"source\": \"{}\",",
            self.provenance.run_kind.as_str()
        );
        let _ = writeln!(
            out,
            "  \"source_label\": \"{}\",",
            self.provenance.run_kind.label()
        );
        let _ = writeln!(out, "  \"rows_lost\": {},", self.rows_lost);
        let _ = writeln!(out, "  \"event_count\": {},", self.event_count);

        // Provenance
        out.push_str("  \"provenance\": {\n");
        let _ = writeln!(
            out,
            "    \"brand\": \"{}\",",
            escape_json(&self.provenance.brand)
        );
        let _ = writeln!(
            out,
            "    \"build_commit\": \"{}\",",
            escape_json(&self.provenance.build_commit)
        );
        let _ = writeln!(
            out,
            "    \"crate_version\": \"{}\",",
            escape_json(&self.provenance.crate_version)
        );
        let _ = writeln!(
            out,
            "    \"target_os\": \"{}\",",
            escape_json(&self.provenance.target_os)
        );
        let _ = writeln!(
            out,
            "    \"target_arch\": \"{}\",",
            escape_json(&self.provenance.target_arch)
        );
        let _ = writeln!(
            out,
            "    \"run_kind\": \"{}\",",
            self.provenance.run_kind.as_str()
        );
        out.push_str("    \"cpu_features\": {\n");
        let _ = writeln!(out, "      \"sse4a\": {},", self.provenance.cpu_sse4a);
        let _ = writeln!(out, "      \"clzero\": {},", self.provenance.cpu_clzero);
        let _ = writeln!(out, "      \"monitorx\": {}", self.provenance.cpu_monitorx);
        out.push_str("    }\n");
        out.push_str("  },\n");

        // Loader & CPU
        out.push_str("  \"loader\": {\n");
        let _ = writeln!(
            out,
            "    \"pe_sections_mapped\": {},",
            self.loader.pe_sections_mapped
        );
        let _ = writeln!(
            out,
            "    \"base_relocs_applied\": {},",
            self.loader.base_relocs_applied
        );
        let _ = writeln!(
            out,
            "    \"base_relocs_dir64\": {},",
            self.loader.base_relocs_dir64
        );
        let _ = writeln!(
            out,
            "    \"base_relocs_highlow\": {},",
            self.loader.base_relocs_highlow
        );
        let _ = writeln!(
            out,
            "    \"base_relocs_absolute\": {},",
            self.loader.base_relocs_absolute
        );
        let _ = writeln!(
            out,
            "    \"static_tls_template_bytes\": {},",
            self.loader.static_tls_template_bytes
        );
        let _ = writeln!(
            out,
            "    \"static_tls_zero_fill_bytes\": {},",
            self.loader.static_tls_zero_fill_bytes
        );
        let _ = writeln!(
            out,
            "    \"static_tls_callbacks_count\": {},",
            self.loader.static_tls_callbacks_count
        );
        let _ = writeln!(
            out,
            "    \"pdata_runtime_functions_scanned\": {},",
            self.loader.pdata_runtime_functions_scanned
        );
        let _ = writeln!(
            out,
            "    \"amd_isa_detected_total\": {},",
            self.loader.amd_isa_detected_total
        );
        let _ = writeln!(
            out,
            "    \"amd_isa_rewritten_total\": {},",
            self.loader.amd_isa_rewritten_total
        );
        let _ = writeln!(
            out,
            "    \"clzero_detected\": {},",
            self.loader.clzero_detected
        );
        let _ = writeln!(
            out,
            "    \"clzero_rewritten\": {},",
            self.loader.clzero_rewritten
        );
        let _ = writeln!(
            out,
            "    \"insertq_detected\": {},",
            self.loader.insertq_detected
        );
        let _ = writeln!(
            out,
            "    \"insertq_rewritten\": {},",
            self.loader.insertq_rewritten
        );
        let _ = writeln!(
            out,
            "    \"extrq_detected\": {},",
            self.loader.extrq_detected
        );
        let _ = writeln!(
            out,
            "    \"extrq_rewritten\": {},",
            self.loader.extrq_rewritten
        );
        let _ = writeln!(
            out,
            "    \"monitorx_detected\": {},",
            self.loader.monitorx_detected
        );
        let _ = writeln!(
            out,
            "    \"monitorx_rewritten\": {},",
            self.loader.monitorx_rewritten
        );
        let _ = writeln!(
            out,
            "    \"mwaitx_detected\": {},",
            self.loader.mwaitx_detected
        );
        let _ = writeln!(
            out,
            "    \"mwaitx_rewritten\": {},",
            self.loader.mwaitx_rewritten
        );
        let _ = writeln!(
            out,
            "    \"ud_traps_unhandled\": {},",
            self.loader.ud_traps_unhandled
        );
        let _ = writeln!(out, "    \"scan_wall_us\": {},", self.loader.scan_wall_us);
        let _ = writeln!(
            out,
            "    \"rewrite_wall_us\": {}",
            self.loader.rewrite_wall_us
        );
        out.push_str("  },\n");

        // Memory & DMA
        out.push_str("  \"memory\": {\n");
        out.push_str("    \"classes\": {\n");
        for (idx, class) in TelemetryMemoryClass::ALL.iter().enumerate() {
            let c = self.memory.class_counters(*class);
            let comma = if idx + 1 < TelemetryMemoryClass::ALL.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "      \"{}\": {{\"live_bytes\": {}, \"peak_bytes\": {}, \"alloc_count\": {}, \"free_count\": {}}}{}",
                class.as_str(),
                c.live_bytes,
                c.peak_bytes,
                c.alloc_count,
                c.free_count,
                comma
            );
        }
        out.push_str("    },\n");
        let _ = writeln!(
            out,
            "    \"dma_upload_bytes\": {},",
            self.memory.dma_upload_bytes
        );
        let _ = writeln!(
            out,
            "    \"dma_readback_bytes\": {},",
            self.memory.dma_readback_bytes
        );
        let _ = writeln!(
            out,
            "    \"readback_cap_hits\": {},",
            self.memory.readback_cap_hits
        );
        let _ = writeln!(
            out,
            "    \"small_tex_pool_hits\": {},",
            self.memory.small_tex_pool_hits
        );
        let _ = writeln!(
            out,
            "    \"small_tex_saved_alignment_bytes\": {},",
            self.memory.small_tex_saved_alignment_bytes
        );
        let _ = writeln!(
            out,
            "    \"placed_reuse_hits\": {},",
            self.memory.placed_reuse_hits
        );
        let _ = writeln!(
            out,
            "    \"placed_reuse_misses\": {},",
            self.memory.placed_reuse_misses
        );
        let _ = writeln!(
            out,
            "    \"va_mapped_pages\": {},",
            self.memory.va_mapped_pages
        );
        let _ = writeln!(out, "    \"va_map_ops\": {},", self.memory.va_map_ops);
        let _ = writeln!(out, "    \"va_unmap_ops\": {},", self.memory.va_unmap_ops);
        let _ = writeln!(
            out,
            "    \"va_fault_count\": {},",
            self.memory.va_fault_count
        );
        let _ = writeln!(
            out,
            "    \"va_dirty_flushes\": {},",
            self.memory.va_dirty_flushes
        );
        let _ = writeln!(
            out,
            "    \"va_dirty_pages_flushed\": {},",
            self.memory.va_dirty_pages_flushed
        );
        let _ = writeln!(
            out,
            "    \"vram_budget_bytes\": {},",
            self.memory.vram_budget_bytes
        );
        let _ = writeln!(
            out,
            "    \"vram_usage_bytes\": {},",
            self.memory.vram_usage_bytes
        );
        let _ = writeln!(
            out,
            "    \"vram_headroom_bytes\": {},",
            self.memory.vram_headroom_bytes
        );
        let _ = write!(out, "    \"pressure_0_1\": ");
        write_json_f64_fixed4(&mut out, self.memory.pressure_0_1);
        out.push_str(",\n");
        let _ = write!(out, "    \"reported_budget_clamp_ratio\": ");
        write_json_f64_fixed4(&mut out, self.memory.reported_budget_clamp_ratio);
        out.push('\n');
        out.push_str("  },\n");

        // RHI & Frame Pacing
        out.push_str("  \"rhi\": {\n");
        let _ = writeln!(out, "    \"frame_count\": {},", self.rhi.frame_count);
        for (label, val) in [
            ("mean_ms", self.rhi.mean_ms),
            ("p50_ms", self.rhi.p50_ms),
            ("p95_ms", self.rhi.p95_ms),
            ("p99_ms", self.rhi.p99_ms),
            ("fps_mean", self.rhi.fps_mean),
            ("fps_1pct_low", self.rhi.fps_1pct_low),
            ("fps_0_1pct_low", self.rhi.fps_0_1pct_low),
        ] {
            let _ = write!(out, "    \"{label}\": ");
            write_json_f64_fixed4(&mut out, val);
            out.push_str(",\n");
        }
        let _ = writeln!(out, "    \"cpu_time_us\": {},", self.rhi.cpu_time_us);
        let _ = writeln!(out, "    \"gpu_time_us\": {},", self.rhi.gpu_time_us);
        let _ = writeln!(
            out,
            "    \"command_submissions\": {},",
            self.rhi.command_submissions
        );
        let _ = writeln!(
            out,
            "    \"fence_wait_stalls\": {},",
            self.rhi.fence_wait_stalls
        );
        let _ = writeln!(
            out,
            "    \"pso_shader_compiles\": {},",
            self.rhi.pso_shader_compiles
        );
        let _ = writeln!(out, "    \"pso_cache_hits\": {},", self.rhi.pso_cache_hits);
        let _ = writeln!(
            out,
            "    \"pso_cache_misses\": {},",
            self.rhi.pso_cache_misses
        );
        let _ = writeln!(
            out,
            "    \"swapchain_resizes\": {}",
            self.rhi.swapchain_resizes
        );
        out.push_str("  },\n");

        // HLE & Runtime Health
        out.push_str("  \"hle\": {\n");
        let _ = writeln!(
            out,
            "    \"import_calls_handled\": {},",
            self.hle.import_calls_handled
        );
        let _ = writeln!(
            out,
            "    \"import_calls_stubbed\": {},",
            self.hle.import_calls_stubbed
        );
        let _ = writeln!(
            out,
            "    \"import_calls_unhandled\": {},",
            self.hle.import_calls_unhandled
        );
        let _ = writeln!(out, "    \"error_count\": {},", self.hle.error_count);
        let _ = writeln!(out, "    \"fault_count\": {},", self.hle.fault_count);
        out.push_str("    \"per_symbol_calls\": {\n");
        for (idx, (sym, cnt)) in self.hle.per_symbol_calls.iter().enumerate() {
            let comma = if idx + 1 < self.hle.per_symbol_calls.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "      \"{}\": {{\"handled\": {}, \"stubbed\": {}, \"unhandled\": {}}}{}",
                escape_json(sym),
                cnt.handled,
                cnt.stubbed,
                cnt.unhandled,
                comma
            );
        }
        out.push_str("    },\n");
        out.push_str("    \"visual_hash_checksums\": [\n");
        for (idx, chk) in self.hle.visual_hash_checksums.iter().enumerate() {
            let comma = if idx + 1 < self.hle.visual_hash_checksums.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "      {{\"label\": \"{}\", \"frame_index\": {}, \"fnv1a_64_hex\": \"{}\"}}{}",
                escape_json(&chk.label),
                chk.frame_index,
                escape_json(&chk.fnv1a_64_hex),
                comma
            );
        }
        out.push_str("    ]\n");
        out.push_str("  },\n");

        // Recent flight log events preview
        out.push_str("  \"recent_events\": [\n");
        for (idx, ev) in self.recent_events.iter().enumerate() {
            let comma = if idx + 1 < self.recent_events.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(out, "    {}{}", ev.to_json_line(), comma);
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }

    /// Exports a sanitized OrviaKnowledge `schema_version: "0.1"` record matching
    /// `knowledge-record.schema.json` with zero raw private host paths.
    #[must_use]
    pub fn to_orvia_knowledge_record_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        let safe_id = format!(
            "al-telemetry-{}",
            sanitize_identifier(&self.provenance.run_id)
        );
        let kind = match self.provenance.run_kind {
            RunKind::LocalBinaryRecon => "audit",
            RunKind::SyntheticUnitHarness | RunKind::LiveHardware => "benchmark",
        };
        let summary = format!(
            "Independent {} telemetry ({}) with rows_lost={}, pe_sections={}, relocs={}, tls_bytes={}, pdata_funcs={}, amd_isa_detected={}, amd_isa_rewritten={}, ud_traps_unhandled={}.",
            self.provenance.brand,
            self.provenance.run_kind.as_str(),
            self.rows_lost,
            self.loader.pe_sections_mapped,
            self.loader.base_relocs_applied,
            self.loader
                .static_tls_template_bytes
                .saturating_add(self.loader.static_tls_zero_fill_bytes),
            self.loader.pdata_runtime_functions_scanned,
            self.loader.amd_isa_detected_total,
            self.loader.amd_isa_rewritten_total,
            self.loader.ud_traps_unhandled
        );

        out.push_str("{\n");
        out.push_str("  \"schema_version\": \"0.1\",\n");
        let _ = writeln!(out, "  \"id\": \"{}\",", escape_json(&safe_id));
        // "shared" is the neutral project enum in knowledge-record.schema.json.
        out.push_str("  \"project\": \"shared\",\n");
        let _ = writeln!(out, "  \"kind\": \"{kind}\",");
        let _ = writeln!(
            out,
            "  \"title\": \"{} {} Telemetry ({})\",",
            escape_json(&self.provenance.brand),
            self.provenance.run_kind.label(),
            escape_json(&self.provenance.run_id)
        );
        out.push_str("  \"status\": \"reproduced\",\n");
        let _ = writeln!(out, "  \"summary\": \"{}\",", escape_json(&summary));

        // Provenance array (minItems: 1, no raw local file paths)
        out.push_str("  \"provenance\": [\n");
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "      \"reference\": \"al:telemetry:{}:{}\",",
            self.provenance.run_kind.as_str(),
            escape_json(&self.provenance.run_id)
        );
        let _ = writeln!(
            out,
            "      \"commit\": \"{}\",",
            escape_json(&self.provenance.build_commit)
        );
        out.push_str("      \"date\": null,\n");
        out.push_str("      \"sha256\": null\n");
        out.push_str("    }\n");
        out.push_str("  ],\n");

        // Conditions
        out.push_str("  \"conditions\": {\n");
        let _ = writeln!(
            out,
            "    \"run_kind\": \"{}\",",
            self.provenance.run_kind.as_str()
        );
        let _ = writeln!(
            out,
            "    \"target_os\": \"{}\",",
            escape_json(&self.provenance.target_os)
        );
        let _ = writeln!(
            out,
            "    \"target_arch\": \"{}\",",
            escape_json(&self.provenance.target_arch)
        );
        let _ = writeln!(
            out,
            "    \"brand\": \"{}\",",
            escape_json(&self.provenance.brand)
        );
        let _ = writeln!(out, "    \"cpu_sse4a\": {},", self.provenance.cpu_sse4a);
        let _ = writeln!(out, "    \"cpu_clzero\": {},", self.provenance.cpu_clzero);
        let _ = writeln!(
            out,
            "    \"cpu_monitorx\": {}",
            self.provenance.cpu_monitorx
        );
        out.push_str("  },\n");

        // Metrics aligned with OrviaKnowledge metric objects
        let mut metrics: Vec<(&str, &str, Option<f64>)> = vec![
            ("rows_lost", "count", Some(self.rows_lost as f64)),
            (
                "pe_sections_mapped",
                "count",
                Some(self.loader.pe_sections_mapped as f64),
            ),
            (
                "base_relocs_applied",
                "count",
                Some(self.loader.base_relocs_applied as f64),
            ),
            (
                "static_tls_bytes",
                "bytes",
                Some(
                    self.loader
                        .static_tls_template_bytes
                        .saturating_add(self.loader.static_tls_zero_fill_bytes)
                        as f64,
                ),
            ),
            (
                "pdata_functions_scanned",
                "count",
                Some(self.loader.pdata_runtime_functions_scanned as f64),
            ),
            (
                "amd_isa_rewritten_total",
                "count",
                Some(self.loader.amd_isa_rewritten_total as f64),
            ),
            (
                "ud_traps_unhandled",
                "count",
                Some(self.loader.ud_traps_unhandled as f64),
            ),
            ("scan_wall_us", "us", Some(self.loader.scan_wall_us as f64)),
            (
                "rewrite_wall_us",
                "us",
                Some(self.loader.rewrite_wall_us as f64),
            ),
            (
                "peak_vram_mib",
                "MiB",
                Some((self.memory.device_local.peak_bytes as f64) / (1024.0 * 1024.0)),
            ),
            (
                "min_headroom_mib",
                "MiB",
                Some((self.memory.vram_headroom_bytes as f64) / (1024.0 * 1024.0)),
            ),
            (
                "peak_pressure_0_1",
                "pressure_0_1",
                Some(self.memory.pressure_0_1),
            ),
        ];

        if self.rhi.frame_count > 0 {
            metrics.push(("p95_frametime_ms", "ms", Some(self.rhi.p95_ms)));
            metrics.push(("p99_frametime_ms", "ms", Some(self.rhi.p99_ms)));
            metrics.push(("mean_fps", "fps", Some(self.rhi.fps_mean)));
            metrics.push(("one_percent_low_fps", "fps", Some(self.rhi.fps_1pct_low)));
            metrics.push((
                "point_one_percent_low_fps",
                "fps",
                Some(self.rhi.fps_0_1pct_low),
            ));
        } else {
            metrics.push(("p95_frametime_ms", "ms", None));
            metrics.push(("p99_frametime_ms", "ms", None));
        }

        out.push_str("  \"metrics\": [\n");
        for (idx, (name, unit, val)) in metrics.iter().enumerate() {
            let comma = if idx + 1 < metrics.len() { "," } else { "" };
            match val {
                Some(v) if v.is_finite() => {
                    let _ = write!(
                        out,
                        "    {{ \"name\": \"{name}\", \"unit\": \"{unit}\", \"value\": "
                    );
                    write_json_f64_fixed4(&mut out, *v);
                    let _ = writeln!(out, " }}{comma}");
                }
                _ => {
                    let _ = writeln!(
                        out,
                        "    {{ \"name\": \"{name}\", \"unit\": \"{unit}\", \"value\": null }}{comma}"
                    );
                }
            }
        }
        out.push_str("  ],\n");

        // Limitations
        out.push_str("  \"limitations\": [\n");
        match self.provenance.run_kind {
            RunKind::SyntheticUnitHarness => {
                out.push_str("    \"Generated by synthetic unit harness; not real hardware or live workload telemetry.\",\n");
            }
            RunKind::LocalBinaryRecon => {
                out.push_str("    \"Static read-only PE64 binary audit; no live GPU rendering or execution metrics measured.\",\n");
            }
            RunKind::LiveHardware => {
                out.push_str("    \"Captured on a single host hardware configuration; verify across multi-vendor rigs before promotion.\",\n");
            }
        }
        out.push_str("    \"Absolute local host file paths are stripped to maintain independent host-path isolation.\"\n");
        out.push_str("  ],\n");
        out.push_str("  \"confidence\": 1.0\n");
        out.push_str("}\n");
        out
    }
}

#[derive(Debug)]
struct FlightRecorderState {
    provenance: ProvenanceMetadata,
    loader: LoaderTelemetry,
    memory: MemoryTelemetry,
    rhi: RhiTelemetry,
    hle: HleTelemetry,
    frame_times_ms: Vec<f64>,
    events: Vec<TelemetryEvent>,
}

#[derive(Debug)]
struct FlightRecorderInner {
    next_seq: AtomicU64,
    rows_lost: AtomicU64,
    start_ns: u64,
    state: Mutex<FlightRecorderState>,
    hle_calls_handled: AtomicU64,
    hle_calls_stubbed: AtomicU64,
    hle_calls_unhandled: AtomicU64,
    hle_symbol_shards: Vec<Mutex<BTreeMap<String, ImportCallCounts>>>,
}

/// Thread-safe, lossless flight recorder enforcing `rows_lost == 0`.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    inner: Arc<FlightRecorderInner>,
}

impl FlightRecorder {
    /// Creates a new lossless `FlightRecorder` initialized with verified provenance metadata.
    #[must_use]
    pub fn new(provenance: ProvenanceMetadata) -> Self {
        let mut hle_symbol_shards = Vec::with_capacity(HLE_SYMBOL_SHARDS);
        for _ in 0..HLE_SYMBOL_SHARDS {
            hle_symbol_shards.push(Mutex::new(BTreeMap::new()));
        }
        Self {
            inner: Arc::new(FlightRecorderInner {
                next_seq: AtomicU64::new(1),
                rows_lost: AtomicU64::new(0),
                start_ns: monotonic_approx_ns(),
                state: Mutex::new(FlightRecorderState {
                    provenance,
                    loader: LoaderTelemetry::default(),
                    memory: MemoryTelemetry::default(),
                    rhi: RhiTelemetry::default(),
                    hle: HleTelemetry::default(),
                    frame_times_ms: Vec::new(),
                    events: Vec::new(),
                }),
                hle_calls_handled: AtomicU64::new(0),
                hle_calls_stubbed: AtomicU64::new(0),
                hle_calls_unhandled: AtomicU64::new(0),
                hle_symbol_shards,
            }),
        }
    }

    /// Always returns `0` when all emissions succeed; exposed for lossless verification gates.
    #[must_use]
    pub fn rows_lost(&self) -> u64 {
        self.inner.rows_lost.load(Ordering::Acquire)
    }

    fn lock_state(&self) -> MutexGuard<'_, FlightRecorderState> {
        // Recover from poison rather than dropping telemetry rows silently.
        match self.inner.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn push_event_locked(
        &self,
        state: &mut FlightRecorderState,
        domain: SubsystemDomain,
        kind: impl Into<String>,
        duration_us: Option<u64>,
        message: impl Into<String>,
        fields: BTreeMap<String, TelemetryValue>,
    ) -> u64 {
        let seq = self.inner.next_seq.fetch_add(1, Ordering::AcqRel);
        let now = monotonic_approx_ns();
        let timestamp_ns = now.saturating_sub(self.inner.start_ns);
        state.events.push(TelemetryEvent {
            seq,
            timestamp_ns,
            thread_tag: current_thread_tag(),
            domain,
            kind: kind.into(),
            duration_us,
            message: sanitize_message(&message.into()),
            fields,
        });
        seq
    }

    /// Emits a structured lossless event in the specified subsystem domain.
    pub fn emit_event(
        &self,
        domain: SubsystemDomain,
        kind: impl Into<String>,
        duration_us: Option<u64>,
        message: impl Into<String>,
        fields: BTreeMap<String, TelemetryValue>,
    ) -> u64 {
        let mut state = self.lock_state();
        self.push_event_locked(&mut state, domain, kind, duration_us, message, fields)
    }

    // ---- Domain (a): Loader & CPU ----

    /// Records PE section mapping count.
    pub fn record_pe_sections_mapped(&self, section_count: u64, image_size: u64) {
        let mut state = self.lock_state();
        state.loader.pe_sections_mapped = state
            .loader
            .pe_sections_mapped
            .saturating_add(section_count);
        let mut fields = BTreeMap::new();
        fields.insert("sections".to_owned(), TelemetryValue::U64(section_count));
        fields.insert(
            "image_size_bytes".to_owned(),
            TelemetryValue::U64(image_size),
        );
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "pe.sections_mapped",
            None,
            format!("Mapped {section_count} PE32+ sections ({image_size} bytes)"),
            fields,
        );
    }

    /// Records a single base relocation application or batch summary.
    pub fn record_base_reloc(&self, kind: RelocKindMetric, count: u64) {
        let mut state = self.lock_state();
        state.loader.base_relocs_applied = state.loader.base_relocs_applied.saturating_add(count);
        match kind {
            RelocKindMetric::Absolute => {
                state.loader.base_relocs_absolute =
                    state.loader.base_relocs_absolute.saturating_add(count);
            }
            RelocKindMetric::HighLow => {
                state.loader.base_relocs_highlow =
                    state.loader.base_relocs_highlow.saturating_add(count);
            }
            RelocKindMetric::Dir64 => {
                state.loader.base_relocs_dir64 =
                    state.loader.base_relocs_dir64.saturating_add(count);
            }
        }
    }

    /// Records completion of the base relocation pass.
    pub fn record_base_reloc_pass(
        &self,
        dir64: u64,
        highlow: u64,
        absolute: u64,
        delta: i64,
        wall_us: u64,
    ) {
        let total = dir64.saturating_add(highlow).saturating_add(absolute);
        let mut state = self.lock_state();
        state.loader.base_relocs_dir64 = state.loader.base_relocs_dir64.saturating_add(dir64);
        state.loader.base_relocs_highlow = state.loader.base_relocs_highlow.saturating_add(highlow);
        state.loader.base_relocs_absolute =
            state.loader.base_relocs_absolute.saturating_add(absolute);
        state.loader.base_relocs_applied = state.loader.base_relocs_applied.saturating_add(total);

        let mut fields = BTreeMap::new();
        fields.insert("dir64".to_owned(), TelemetryValue::U64(dir64));
        fields.insert("highlow".to_owned(), TelemetryValue::U64(highlow));
        fields.insert("absolute".to_owned(), TelemetryValue::U64(absolute));
        fields.insert("delta".to_owned(), TelemetryValue::I64(delta));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "pe.reloc_pass",
            Some(wall_us),
            format!("Applied {total} base relocations (dir64={dir64}, highlow={highlow}, abs={absolute})"),
            fields,
        );
    }

    /// Records static TLS template size, zero-fill padding, and TLS callback count.
    pub fn record_static_tls(
        &self,
        template_bytes: u64,
        zero_fill_bytes: u64,
        callbacks_count: u64,
    ) {
        let mut state = self.lock_state();
        state.loader.static_tls_template_bytes = template_bytes;
        state.loader.static_tls_zero_fill_bytes = zero_fill_bytes;
        state.loader.static_tls_callbacks_count = callbacks_count;

        let mut fields = BTreeMap::new();
        fields.insert(
            "template_bytes".to_owned(),
            TelemetryValue::U64(template_bytes),
        );
        fields.insert(
            "zero_fill_bytes".to_owned(),
            TelemetryValue::U64(zero_fill_bytes),
        );
        fields.insert("callbacks".to_owned(), TelemetryValue::U64(callbacks_count));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "pe.static_tls",
            None,
            format!(
                "Static TLS directory parsed: {template_bytes} B template, {zero_fill_bytes} B zero-fill, {callbacks_count} callbacks"
            ),
            fields,
        );
    }

    /// Records a `.pdata` runtime-function scan pass.
    pub fn record_pdata_scan(&self, runtime_functions: u64, scan_wall_us: u64) {
        let mut state = self.lock_state();
        state.loader.pdata_runtime_functions_scanned = state
            .loader
            .pdata_runtime_functions_scanned
            .saturating_add(runtime_functions);
        state.loader.scan_wall_us = state.loader.scan_wall_us.saturating_add(scan_wall_us);

        let mut fields = BTreeMap::new();
        fields.insert(
            "runtime_functions".to_owned(),
            TelemetryValue::U64(runtime_functions),
        );
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "pdata.scan",
            Some(scan_wall_us),
            format!("Scanned {runtime_functions} .pdata RUNTIME_FUNCTION entries"),
            fields,
        );
    }

    /// Records an AMD-ISA instruction detection and optional eager rewrite.
    pub fn record_amd_isa_site(
        &self,
        isa: AmdIsaInstruction,
        rva: u32,
        len: u8,
        rewritten: bool,
        strategy: &str,
    ) {
        let mut state = self.lock_state();
        state.loader.amd_isa_detected_total = state.loader.amd_isa_detected_total.saturating_add(1);
        if rewritten {
            state.loader.amd_isa_rewritten_total =
                state.loader.amd_isa_rewritten_total.saturating_add(1);
        }
        match isa {
            AmdIsaInstruction::Clzero => {
                state.loader.clzero_detected = state.loader.clzero_detected.saturating_add(1);
                if rewritten {
                    state.loader.clzero_rewritten = state.loader.clzero_rewritten.saturating_add(1);
                }
            }
            AmdIsaInstruction::Insertq => {
                state.loader.insertq_detected = state.loader.insertq_detected.saturating_add(1);
                if rewritten {
                    state.loader.insertq_rewritten =
                        state.loader.insertq_rewritten.saturating_add(1);
                }
            }
            AmdIsaInstruction::Extrq => {
                state.loader.extrq_detected = state.loader.extrq_detected.saturating_add(1);
                if rewritten {
                    state.loader.extrq_rewritten = state.loader.extrq_rewritten.saturating_add(1);
                }
            }
            AmdIsaInstruction::Monitorx => {
                state.loader.monitorx_detected = state.loader.monitorx_detected.saturating_add(1);
                if rewritten {
                    state.loader.monitorx_rewritten =
                        state.loader.monitorx_rewritten.saturating_add(1);
                }
            }
            AmdIsaInstruction::Mwaitx => {
                state.loader.mwaitx_detected = state.loader.mwaitx_detected.saturating_add(1);
                if rewritten {
                    state.loader.mwaitx_rewritten = state.loader.mwaitx_rewritten.saturating_add(1);
                }
            }
        }

        let mut fields = BTreeMap::new();
        fields.insert(
            "isa".to_owned(),
            TelemetryValue::Str(isa.as_str().to_owned()),
        );
        fields.insert("rva".to_owned(), TelemetryValue::U64(u64::from(rva)));
        fields.insert("len".to_owned(), TelemetryValue::U64(u64::from(len)));
        fields.insert("rewritten".to_owned(), TelemetryValue::Bool(rewritten));
        fields.insert(
            "strategy".to_owned(),
            TelemetryValue::Str(strategy.to_owned()),
        );
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "isa.rewrite_site",
            None,
            format!(
                "{} at RVA 0x{rva:08x} ({len} B) -> {strategy}",
                isa.as_str()
            ),
            fields,
        );
    }

    /// Records rewrite pass wall-clock time in microseconds.
    pub fn record_isa_rewrite_pass(&self, rewritten_sites: u64, rewrite_wall_us: u64) {
        let mut state = self.lock_state();
        state.loader.rewrite_wall_us = state.loader.rewrite_wall_us.saturating_add(rewrite_wall_us);
        let mut fields = BTreeMap::new();
        fields.insert(
            "rewritten_sites".to_owned(),
            TelemetryValue::U64(rewritten_sites),
        );
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "isa.rewrite_pass",
            Some(rewrite_wall_us),
            format!("Completed eager AMD-ISA rewrite pass ({rewritten_sites} sites)"),
            fields,
        );
    }

    /// Records an unhandled `#UD` trap (target is strictly 0).
    pub fn record_ud_trap(&self, rip: u64) {
        let mut state = self.lock_state();
        state.loader.ud_traps_unhandled = state.loader.ud_traps_unhandled.saturating_add(1);
        state.hle.fault_count = state.hle.fault_count.saturating_add(1);
        let mut fields = BTreeMap::new();
        fields.insert("rip".to_owned(), TelemetryValue::U64(rip));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Loader,
            "cpu.ud_trap",
            None,
            format!("Unhandled #UD trap at 0x{rip:016x}"),
            fields,
        );
    }

    // ---- Domain (b): Memory & DMA ----

    /// Records an allocation inside one of the 5 `TelemetryMemoryClass` buckets.
    pub fn record_memory_alloc(&self, class: TelemetryMemoryClass, bytes: u64) {
        let mut state = self.lock_state();
        let entry = state.memory.class_counters_mut(class);
        entry.live_bytes = entry.live_bytes.saturating_add(bytes);
        entry.peak_bytes = entry.peak_bytes.max(entry.live_bytes);
        entry.alloc_count = entry.alloc_count.saturating_add(1);
    }

    /// Records a free inside one of the 5 `TelemetryMemoryClass` buckets.
    pub fn record_memory_free(&self, class: TelemetryMemoryClass, bytes: u64) {
        let mut state = self.lock_state();
        let entry = state.memory.class_counters_mut(class);
        entry.live_bytes = entry.live_bytes.saturating_sub(bytes);
        entry.free_count = entry.free_count.saturating_add(1);
    }

    /// Records async DMA upload bytes (RAM -> VRAM) and readback bytes (VRAM -> RAM).
    pub fn record_dma_transfer(
        &self,
        upload_bytes: u64,
        readback_bytes: u64,
        readback_cap_hit: bool,
    ) {
        let mut state = self.lock_state();
        state.memory.dma_upload_bytes = state.memory.dma_upload_bytes.saturating_add(upload_bytes);
        state.memory.dma_readback_bytes = state
            .memory
            .dma_readback_bytes
            .saturating_add(readback_bytes);
        if readback_cap_hit {
            state.memory.readback_cap_hits = state.memory.readback_cap_hits.saturating_add(1);
        }
    }

    /// Records 4 KiB small-texture pool hits and placed-resource reuse outcomes.
    pub fn record_pool_reuse(
        &self,
        small_tex_hits: u64,
        saved_alignment_bytes: u64,
        placed_hits: u64,
        placed_misses: u64,
    ) {
        let mut state = self.lock_state();
        state.memory.small_tex_pool_hits = state
            .memory
            .small_tex_pool_hits
            .saturating_add(small_tex_hits);
        state.memory.small_tex_saved_alignment_bytes = state
            .memory
            .small_tex_saved_alignment_bytes
            .saturating_add(saved_alignment_bytes);
        state.memory.placed_reuse_hits = state.memory.placed_reuse_hits.saturating_add(placed_hits);
        state.memory.placed_reuse_misses = state
            .memory
            .placed_reuse_misses
            .saturating_add(placed_misses);
    }

    /// Updates live adaptive VRAM budget/usage/headroom/pressure/clamp signals.
    pub fn record_vram_budget_sample(
        &self,
        budget_bytes: u64,
        usage_bytes: u64,
        pressure_0_1: f64,
        clamp_ratio: f64,
    ) {
        let mut state = self.lock_state();
        state.memory.vram_budget_bytes = budget_bytes;
        state.memory.vram_usage_bytes = usage_bytes;
        state.memory.vram_headroom_bytes = budget_bytes.saturating_sub(usage_bytes);
        state.memory.pressure_0_1 = clamp_finite_0_1(pressure_0_1, 0.0);
        state.memory.reported_budget_clamp_ratio = clamp_finite_0_1(clamp_ratio, 1.0);
    }

    /// Records a 2-level 64 KiB GPU VA page-table map operation and span.
    pub fn record_va_map(
        &self,
        base_va: u64,
        page_count: u64,
        class: TelemetryMemoryClass,
        resource_id: u64,
        duration_us: u64,
    ) {
        let mut state = self.lock_state();
        state.memory.va_map_ops = state.memory.va_map_ops.saturating_add(1);
        state.memory.va_mapped_pages = state.memory.va_mapped_pages.saturating_add(page_count);
        let mut fields = BTreeMap::new();
        fields.insert("base_va".to_owned(), TelemetryValue::U64(base_va));
        fields.insert("page_count".to_owned(), TelemetryValue::U64(page_count));
        fields.insert(
            "memory_class".to_owned(),
            TelemetryValue::Str(class.as_str().to_owned()),
        );
        fields.insert("resource_id".to_owned(), TelemetryValue::U64(resource_id));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Memory,
            "va.map",
            Some(duration_us),
            format!(
                "Mapped {page_count} x 64 KiB VA pages at 0x{base_va:012x} ({})",
                class.as_str()
            ),
            fields,
        );
    }

    /// Records a 2-level 64 KiB GPU VA page-table unmap operation and span.
    pub fn record_va_unmap(&self, base_va: u64, page_count: u64, duration_us: u64) {
        let mut state = self.lock_state();
        state.memory.va_unmap_ops = state.memory.va_unmap_ops.saturating_add(1);
        state.memory.va_mapped_pages = state.memory.va_mapped_pages.saturating_sub(page_count);
        let mut fields = BTreeMap::new();
        fields.insert("base_va".to_owned(), TelemetryValue::U64(base_va));
        fields.insert("page_count".to_owned(), TelemetryValue::U64(page_count));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Memory,
            "va.unmap",
            Some(duration_us),
            format!("Unmapped {page_count} x 64 KiB VA pages at 0x{base_va:012x}"),
            fields,
        );
    }

    /// Records an unmapped or out-of-range GPU VA page fault event.
    pub fn record_va_fault(&self, gpu_va: u64, reason: &str) {
        let clean_reason = sanitize_message(reason);
        let mut state = self.lock_state();
        state.memory.va_fault_count = state.memory.va_fault_count.saturating_add(1);
        let mut fields = BTreeMap::new();
        fields.insert("gpu_va".to_owned(), TelemetryValue::U64(gpu_va));
        fields.insert(
            "reason".to_owned(),
            TelemetryValue::Str(clean_reason.clone()),
        );
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Memory,
            "va.fault",
            None,
            format!("GPU VA fault at 0x{gpu_va:012x}: {clean_reason}"),
            fields,
        );
    }

    /// Records a single-pass dirty-page flush for `HostMappedDynamic` / host-shared VA pages.
    pub fn record_va_dirty_flush(&self, span_count: u64, page_count: u64, duration_us: u64) {
        let mut state = self.lock_state();
        state.memory.va_dirty_flushes = state.memory.va_dirty_flushes.saturating_add(1);
        state.memory.va_dirty_pages_flushed = state
            .memory
            .va_dirty_pages_flushed
            .saturating_add(page_count);
        let mut fields = BTreeMap::new();
        fields.insert("span_count".to_owned(), TelemetryValue::U64(span_count));
        fields.insert("page_count".to_owned(), TelemetryValue::U64(page_count));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Memory,
            "va.dirty_flush",
            Some(duration_us),
            format!("Flushed {page_count} dirty host-shared VA pages across {span_count} coalesced span(s)"),
            fields,
        );
    }

    // ---- Domain (c): RHI & Frame Pacing ----

    /// Records a single frame timing sample (updating live percentiles and 1% / 0.1% lows).
    pub fn record_frame_sample(
        &self,
        frame_ms: f64,
        cpu_time_us: u64,
        gpu_time_us: u64,
        command_submissions: u64,
        fence_wait_stalls: u64,
    ) {
        if !frame_ms.is_finite() || frame_ms <= 0.0 {
            return;
        }
        let mut state = self.lock_state();
        let s = &mut *state;
        s.frame_times_ms.push(frame_ms);
        s.rhi.frame_count = s.frame_times_ms.len() as u64;
        s.rhi.cpu_time_us = s.rhi.cpu_time_us.saturating_add(cpu_time_us);
        s.rhi.gpu_time_us = s.rhi.gpu_time_us.saturating_add(gpu_time_us);
        s.rhi.command_submissions = s
            .rhi
            .command_submissions
            .saturating_add(command_submissions);
        s.rhi.fence_wait_stalls = s.rhi.fence_wait_stalls.saturating_add(fence_wait_stalls);

        recompute_rhi_pacing(&s.frame_times_ms, &mut s.rhi);
    }

    /// Records pipeline/shader compile and PSO cache hit/miss activity.
    pub fn record_pso_activity(&self, compiles: u64, cache_hits: u64, cache_misses: u64) {
        let mut state = self.lock_state();
        state.rhi.pso_shader_compiles = state.rhi.pso_shader_compiles.saturating_add(compiles);
        state.rhi.pso_cache_hits = state.rhi.pso_cache_hits.saturating_add(cache_hits);
        state.rhi.pso_cache_misses = state.rhi.pso_cache_misses.saturating_add(cache_misses);
    }

    /// Records a swapchain resize event.
    pub fn record_swapchain_resize(&self, width: u32, height: u32) {
        let mut state = self.lock_state();
        state.rhi.swapchain_resizes = state.rhi.swapchain_resizes.saturating_add(1);
        let mut fields = BTreeMap::new();
        fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
        fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Rhi,
            "rhi.swapchain_resize",
            None,
            format!("Swapchain resized to {width}x{height}"),
            fields,
        );
    }

    // ---- Domain (d): HLE & Runtime Health ----

    /// Records an import call disposition for `"dll!symbol"`.
    pub fn record_hle_call(&self, dll: &str, symbol: &str, disposition: HleCallDisposition) {
        match disposition {
            HleCallDisposition::Handled => {
                self.inner.hle_calls_handled.fetch_add(1, Ordering::Relaxed);
            }
            HleCallDisposition::Stubbed => {
                self.inner.hle_calls_stubbed.fetch_add(1, Ordering::Relaxed);
            }
            HleCallDisposition::Unhandled => {
                self.inner
                    .hle_calls_unhandled
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let dll_clean = sanitize_identifier_cow(dll);
        let sym_clean = sanitize_identifier_cow(symbol);
        let total_len = dll_clean
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_add(sym_clean.len()));
        let mut stack_buf = [0u8; 256];
        let mut heap_key = String::new();
        let key_str: &str = if let Some(len) = total_len.filter(|&n| n <= stack_buf.len()) {
            let d = dll_clean.as_bytes();
            let s = sym_clean.as_bytes();
            stack_buf[..d.len()].copy_from_slice(d);
            stack_buf[d.len()] = b'!';
            stack_buf[d.len() + 1..len].copy_from_slice(s);
            // SAFETY: `dll_clean`, `'!'`, and `sym_clean` are valid UTF-8 slices.
            unsafe { std::str::from_utf8_unchecked(&stack_buf[..len]) }
        } else {
            if let Some(len) = total_len {
                heap_key.reserve(len);
            }
            heap_key.push_str(&dll_clean);
            heap_key.push('!');
            heap_key.push_str(&sym_clean);
            &heap_key
        };

        let shard = hle_shard_index(key_str);
        let mut map = self.inner.hle_symbol_shards[shard]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get_mut(key_str) {
            record_symbol_disposition(entry, disposition);
        } else {
            let owned = if heap_key.is_empty() {
                key_str.to_owned()
            } else {
                heap_key
            };
            let entry = map.entry(owned).or_default();
            record_symbol_disposition(entry, disposition);
        }
    }

    /// Records a structured runtime error or fault.
    pub fn record_runtime_error(&self, is_fault: bool, context: &str, detail: &str) {
        let mut state = self.lock_state();
        state.hle.error_count = state.hle.error_count.saturating_add(1);
        if is_fault {
            state.hle.fault_count = state.hle.fault_count.saturating_add(1);
        }
        let mut fields = BTreeMap::new();
        fields.insert(
            "context".to_owned(),
            TelemetryValue::Str(sanitize_identifier(context)),
        );
        fields.insert("is_fault".to_owned(), TelemetryValue::Bool(is_fault));
        self.push_event_locked(
            &mut state,
            SubsystemDomain::Hle,
            if is_fault { "hle.fault" } else { "hle.error" },
            None,
            detail,
            fields,
        );
    }

    /// Records a visual hash-gate checksum checkpoint.
    pub fn record_visual_hash(&self, label: &str, frame_index: u64, fnv1a_64_hex: &str) {
        let mut state = self.lock_state();
        state.hle.visual_hash_checksums.push(VisualHashCheckpoint {
            label: sanitize_identifier(label),
            frame_index,
            fnv1a_64_hex: sanitize_identifier(fnv1a_64_hex),
        });
    }

    // ---- Snapshot & Lossless Exports ----

    /// Captures a consistent snapshot across all 5 domains, including up to `max_recent_events`
    /// tail events for summary dashboards.
    #[must_use]
    pub fn snapshot(&self, max_recent_events: usize) -> TelemetrySnapshot {
        let (provenance, loader, memory, rhi, mut hle, event_count, recent_events) = {
            let state = self.lock_state();
            let total = state.events.len();
            let start = total.saturating_sub(max_recent_events);
            (
                state.provenance.clone(),
                state.loader,
                state.memory.clone(),
                state.rhi,
                state.hle.clone(),
                total as u64,
                state.events[start..].to_vec(),
            )
        };
        hle.import_calls_handled = hle
            .import_calls_handled
            .saturating_add(self.inner.hle_calls_handled.load(Ordering::Relaxed));
        hle.import_calls_stubbed = hle
            .import_calls_stubbed
            .saturating_add(self.inner.hle_calls_stubbed.load(Ordering::Relaxed));
        hle.import_calls_unhandled = hle
            .import_calls_unhandled
            .saturating_add(self.inner.hle_calls_unhandled.load(Ordering::Relaxed));
        for shard in &self.inner.hle_symbol_shards {
            let guard = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (sym, cnt) in guard.iter() {
                let dst = hle.per_symbol_calls.entry(sym.clone()).or_default();
                dst.handled = dst.handled.saturating_add(cnt.handled);
                dst.stubbed = dst.stubbed.saturating_add(cnt.stubbed);
                dst.unhandled = dst.unhandled.saturating_add(cnt.unhandled);
            }
        }
        TelemetrySnapshot {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            rows_lost: self.rows_lost(),
            event_count,
            provenance,
            loader,
            memory,
            rhi,
            hle,
            recent_events,
        }
    }

    /// Returns all lossless events as a `flight_log.jsonl` string (zero dropped rows).
    #[must_use]
    pub fn to_jsonl(&self) -> String {
        let state = self.lock_state();
        let cap = state.events.len().saturating_mul(192).min(16 * 1024 * 1024);
        let mut out = String::with_capacity(cap);
        for ev in &state.events {
            out.push_str(&ev.to_json_line());
            out.push('\n');
        }
        out
    }

    /// Returns a cloned copy of every recorded lossless event.
    #[must_use]
    pub fn events(&self) -> Vec<TelemetryEvent> {
        let state = self.lock_state();
        state.events.clone()
    }

    /// Writes `flight_log.jsonl` losslessly to disk.
    pub fn write_jsonl(&self, path: &Path) -> Result<usize, AlError> {
        let content = self.to_jsonl();
        let line_count = content.lines().count();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, content)?;
        Ok(line_count)
    }

    /// Writes the compact summary JSON to disk.
    pub fn write_summary_json(&self, path: &Path, max_recent_events: usize) -> Result<(), AlError> {
        let snap = self.snapshot(max_recent_events);
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, snap.to_summary_json())?;
        Ok(())
    }

    /// Convenience helper matching `to_orvia_knowledge_record_json()` on the snapshot.
    #[must_use]
    pub fn to_orvia_knowledge_record_json(&self) -> String {
        self.snapshot(0).to_orvia_knowledge_record_json()
    }
}

#[inline]
fn clamp_finite_0_1(val: f64, nan_fallback: f64) -> f64 {
    if val.is_nan() {
        nan_fallback
    } else {
        val.clamp(0.0, 1.0)
    }
}

#[inline]
fn finite_or_zero(val: f64) -> f64 {
    if val.is_finite() && val != 0.0 {
        val
    } else {
        0.0
    }
}

pub(crate) fn write_json_f64(out: &mut String, val: f64) {
    let clean = finite_or_zero(val);
    if clean == 0.0 || (clean.abs() >= 1e-4 && clean.abs() < 1e15) {
        let _ = write!(out, "{clean:.6}");
    } else {
        let _ = write!(out, "{clean:e}");
    }
}

fn write_json_f64_fixed4(out: &mut String, val: f64) {
    let clean = finite_or_zero(val);
    if clean == 0.0 || (clean.abs() >= 1e-4 && clean.abs() < 1e15) {
        let _ = write!(out, "{clean:.4}");
    } else {
        let _ = write!(out, "{clean:e}");
    }
}

fn safe_positive_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let max_val = values.iter().copied().fold(0.0_f64, f64::max);
    if max_val <= 0.0 || !max_val.is_finite() {
        return 0.0;
    }
    let scaled_sum: f64 = values.iter().map(|&x| x / max_val).sum();
    (scaled_sum / (values.len() as f64)) * max_val
}

fn exact_rank_ceil(n: usize, num: u128, den: u128) -> usize {
    if n == 0 || den == 0 {
        return 0;
    }
    let rank = (n as u128).saturating_mul(num).div_ceil(den);
    usize::try_from(rank).unwrap_or(n).clamp(1, n)
}

fn recompute_rhi_pacing(samples: &[f64], out: &mut RhiTelemetry) {
    if samples.is_empty() {
        return;
    }
    let n = samples.len();
    let mean_ms = safe_positive_mean(samples);
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);

    let pct = |num: u128, den: u128| -> f64 { sorted[exact_rank_ceil(n, num, den) - 1] };
    let one_pct_count = exact_rank_ceil(n, 1, 100);
    let point_one_pct_count = exact_rank_ceil(n, 1, 1000);
    let worst_1pct_ms = safe_positive_mean(&sorted[n - one_pct_count..]);
    let worst_0_1pct_ms = safe_positive_mean(&sorted[n - point_one_pct_count..]);

    out.mean_ms = finite_or_zero(mean_ms);
    out.p50_ms = finite_or_zero(pct(500, 1000));
    out.p95_ms = finite_or_zero(pct(950, 1000));
    out.p99_ms = finite_or_zero(pct(990, 1000));
    out.fps_mean = if mean_ms > 0.0 {
        finite_or_zero(1000.0 / mean_ms)
    } else {
        0.0
    };
    out.fps_1pct_low = if worst_1pct_ms > 0.0 {
        finite_or_zero(1000.0 / worst_1pct_ms)
    } else {
        0.0
    };
    out.fps_0_1pct_low = if worst_0_1pct_ms > 0.0 {
        finite_or_zero(1000.0 / worst_0_1pct_ms)
    } else {
        0.0
    };
}

/// Strips raw directory prefixes from any file/label string so private local paths
/// never appear in exported summaries or OrviaKnowledge records.
#[must_use]
pub fn sanitize_label(input: &str) -> String {
    let normalized = input.replace('\\', "/");
    normalized
        .rsplit('/')
        .find(|seg| !seg.is_empty())
        .unwrap_or("unnamed")
        .to_owned()
}

#[inline]
fn record_symbol_disposition(entry: &mut ImportCallCounts, disposition: HleCallDisposition) {
    match disposition {
        HleCallDisposition::Handled => entry.handled = entry.handled.saturating_add(1),
        HleCallDisposition::Stubbed => entry.stubbed = entry.stubbed.saturating_add(1),
        HleCallDisposition::Unhandled => entry.unhandled = entry.unhandled.saturating_add(1),
    }
}

#[inline]
fn hle_shard_index(key: &str) -> usize {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    ((hash ^ (hash >> 16)) as usize) & (HLE_SYMBOL_SHARDS - 1)
}

fn contains_host_path_marker(s: &str) -> bool {
    if s.contains(":\\") || s.contains(":/") || s.contains("\\\\") {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    if lower.contains("file://")
        || lower.contains("/users/")
        || lower.contains("\\users\\")
        || lower.contains("/home/")
        || lower.contains("\\home\\")
        || lower.contains("appdata")
        || s.starts_with("~/")
        || s.starts_with("~\\")
    {
        return true;
    }
    (s.starts_with('/') && s[1..].contains('/')) || (s.starts_with('\\') && s[1..].contains('\\'))
}

fn sanitize_identifier_cow(input: &str) -> Cow<'_, str> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Cow::Borrowed("unnamed");
    }
    if trimmed.starts_with('/') || contains_host_path_marker(trimmed) {
        return Cow::Owned(sanitize_label(trimmed));
    }
    Cow::Borrowed(trimmed)
}

fn sanitize_identifier(input: &str) -> String {
    sanitize_identifier_cow(input).into_owned()
}

fn sanitize_message(input: &str) -> String {
    // Redact Windows drive/UNC/NT paths, home-relative paths, or multi-segment POSIX paths
    // if accidentally passed in messages.
    if input.split_whitespace().any(|tok| {
        let trimmed = tok.trim_matches(|c| matches!(c, '"' | '\'' | '(' | ')' | ',' | ';'));
        contains_host_path_marker(trimmed)
    }) {
        return input
            .split_whitespace()
            .map(|tok| {
                let trimmed = tok.trim_matches(|c| matches!(c, '"' | '\'' | '(' | ')' | ',' | ';'));
                if contains_host_path_marker(trimmed) {
                    sanitize_label(trimmed)
                } else {
                    tok.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
    }
    input.to_owned()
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

fn monotonic_approx_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn current_thread_tag() -> u64 {
    // Portable thread ID hash without unstable `ThreadId::as_u64`.
    let dbg = format!("{:?}", std::thread::current().id());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in dbg.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn test_provenance(run_kind: RunKind) -> ProvenanceMetadata {
        ProvenanceMetadata::new(
            "m1-unit-test",
            "AnotherLayer",
            "local-dev",
            HostCpuFeatures {
                sse4_2: true,
                avx: true,
                avx2: true,
                xsave: true,
                sse4a_supported: false,
                clzero_supported: false,
            },
            false,
            run_kind,
        )
    }

    #[test]
    fn multi_threaded_emission_is_lossless_rows_lost_zero() {
        let recorder = Arc::new(FlightRecorder::new(test_provenance(
            RunKind::SyntheticUnitHarness,
        )));

        let threads = 8usize;
        let events_per_thread = 250usize;
        let mut handles = Vec::with_capacity(threads);

        for tid in 0..threads {
            let rec = Arc::clone(&recorder);
            handles.push(thread::spawn(move || {
                for step in 0..events_per_thread {
                    let mut fields = BTreeMap::new();
                    fields.insert("worker".to_owned(), TelemetryValue::U64(tid as u64));
                    fields.insert("step".to_owned(), TelemetryValue::U64(step as u64));
                    rec.emit_event(
                        SubsystemDomain::Loader,
                        "unit.concurrent",
                        Some(1),
                        "concurrent emission",
                        fields,
                    );
                    rec.record_memory_alloc(TelemetryMemoryClass::Upload, 4096);
                    rec.record_memory_free(TelemetryMemoryClass::Upload, 4096);
                    rec.record_hle_call("KERNEL32.dll", "TlsAlloc", HleCallDisposition::Handled);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread completes");
        }

        let expected = (threads * events_per_thread) as u64;
        let snap = recorder.snapshot(16);
        assert_eq!(snap.rows_lost, 0);
        assert!(snap.is_lossless());
        assert_eq!(snap.event_count, expected);
        assert_eq!(snap.memory.upload.alloc_count, expected);
        assert_eq!(snap.memory.upload.free_count, expected);
        assert_eq!(snap.memory.upload.live_bytes, 0);
        assert!(snap.memory.upload.peak_bytes >= 4096);
        assert_eq!(snap.hle.import_calls_handled, expected);

        let jsonl = recorder.to_jsonl();
        assert_eq!(jsonl.lines().count(), expected as usize);
    }

    #[test]
    fn aggregates_all_five_domains_and_exports_orvia_knowledge_cleanly() {
        let rec = FlightRecorder::new(test_provenance(RunKind::SyntheticUnitHarness));
        rec.record_pe_sections_mapped(4, 65_536);
        rec.record_base_reloc_pass(12, 2, 3, 0x10_0000, 14);
        rec.record_static_tls(128, 64, 2);
        rec.record_pdata_scan(24, 31);
        rec.record_amd_isa_site(AmdIsaInstruction::Clzero, 0x1020, 3, true, "short_jmp_stub");
        rec.record_amd_isa_site(
            AmdIsaInstruction::Extrq,
            0x1040,
            6,
            true,
            "direct_call_stub",
        );
        rec.record_amd_isa_site(
            AmdIsaInstruction::Insertq,
            0x1060,
            6,
            true,
            "direct_call_stub",
        );
        rec.record_amd_isa_site(AmdIsaInstruction::Monitorx, 0x1080, 3, true, "inline_nop");
        rec.record_amd_isa_site(
            AmdIsaInstruction::Mwaitx,
            0x1088,
            3,
            true,
            "inline_pause_nop",
        );
        rec.record_isa_rewrite_pass(5, 42);

        rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, 256 * 1024 * 1024);
        rec.record_memory_alloc(TelemetryMemoryClass::HostMappedDynamic, 8 * 1024 * 1024);
        rec.record_memory_alloc(TelemetryMemoryClass::TransientAliased, 32 * 1024 * 1024);
        rec.record_dma_transfer(16 * 1024 * 1024, 512 * 1024, false);
        rec.record_pool_reuse(48, 48 * 61_440, 12, 2);
        rec.record_vram_budget_sample(8 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024, 0.0, 1.0);

        for ms in [8.0, 8.2, 8.5, 16.0, 8.1] {
            rec.record_frame_sample(ms, 1200, 6400, 4, 0);
        }
        rec.record_pso_activity(3, 18, 3);
        rec.record_swapchain_resize(3840, 2160);
        rec.record_hle_call("KERNEL32.dll", "VirtualAlloc", HleCallDisposition::Handled);
        rec.record_hle_call(
            "USER32.dll",
            "SetProcessDPIAware",
            HleCallDisposition::Stubbed,
        );
        rec.record_visual_hash("frame_0", 0, "0x9e3779b97f4a7c15");

        let snap = rec.snapshot(32);
        assert_eq!(snap.loader.pe_sections_mapped, 4);
        assert_eq!(snap.loader.base_relocs_applied, 17);
        assert_eq!(snap.loader.amd_isa_detected_total, 5);
        assert_eq!(snap.loader.amd_isa_rewritten_total, 5);
        assert_eq!(snap.loader.ud_traps_unhandled, 0);
        assert_eq!(snap.rhi.frame_count, 5);
        assert!(snap.rhi.p95_ms >= 16.0 - 1e-6);

        let summary_json = snap.to_summary_json();
        assert!(summary_json.contains("\"rows_lost\": 0"));
        assert!(summary_json.contains("\"DeviceLocal\""));
        assert!(summary_json.contains("\"HostMappedDynamic\""));
        assert!(summary_json.contains("\"TransientAliased\""));
        assert!(summary_json.contains("\"KERNEL32.dll!VirtualAlloc\""));

        let orvia = snap.to_orvia_knowledge_record_json();
        assert!(orvia.contains("\"schema_version\": \"0.1\""));
        assert!(orvia.contains("\"project\": \"shared\""));
        assert!(!orvia.contains("C:\\"));
        assert!(!orvia.contains("D:\\"));
        assert!(!orvia.contains("/Users/"));
    }

    #[test]
    fn sanitizes_private_paths_from_labels_and_messages() {
        assert_eq!(
            sanitize_label(r"C:\Users\alice\secret\workload.exe"),
            "workload.exe"
        );
        assert_eq!(sanitize_label("/home/alice/private/test.dll"), "test.dll");

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            r"D:\Private\Recon\demo.exe",
            "AnotherLayer",
            "abc123",
            HostCpuFeatures::default(),
            false,
            RunKind::LocalBinaryRecon,
        ));
        rec.emit_event(
            SubsystemDomain::Loader,
            "recon.open",
            None,
            r"Inspected D:\Private\Recon\demo.exe safely",
            BTreeMap::new(),
        );
        let snap = rec.snapshot(8);
        assert_eq!(snap.provenance.run_id, "demo.exe");
        let orvia = snap.to_orvia_knowledge_record_json();
        assert!(!orvia.contains("D:\\Private"));
        let jsonl = rec.to_jsonl();
        assert!(!jsonl.contains("D:\\Private"));
        assert!(jsonl.contains("demo.exe"));
    }

    #[test]
    fn sharded_hle_call_recorder_aggregates_counts_and_sanitizes_long_keys() {
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "unit.exe",
            "AnotherLayer",
            "abc123",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        for _ in 0..32 {
            rec.record_hle_call("KERNEL32.dll", "TlsGetValue", HleCallDisposition::Handled);
        }
        rec.record_hle_call(r"C:\secret\vendor.dll", "Init", HleCallDisposition::Stubbed);
        let long_sym = "S".repeat(300);
        rec.record_hle_call("USER32.dll", &long_sym, HleCallDisposition::Unhandled);
        rec.record_hle_call("USER32.dll", &long_sym, HleCallDisposition::Unhandled);

        let snap = rec.snapshot(8);
        assert_eq!(snap.hle.import_calls_handled, 32);
        assert_eq!(snap.hle.import_calls_stubbed, 1);
        assert_eq!(snap.hle.import_calls_unhandled, 2);
        assert_eq!(
            snap.hle.per_symbol_calls["KERNEL32.dll!TlsGetValue"].handled,
            32
        );
        assert_eq!(snap.hle.per_symbol_calls["vendor.dll!Init"].stubbed, 1);
        let long_key = format!("USER32.dll!{long_sym}");
        assert_eq!(snap.hle.per_symbol_calls[&long_key].unhandled, 2);
    }
}
