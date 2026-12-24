//! Core shared types, build metadata, structured errors, and telemetry primitives for AnotherLayer.

pub mod crash_report;
pub mod hash;
pub mod plugin_abi;
pub mod plugins;
pub mod telemetry;

pub use crash_report::{
    sanitize_crash_text, sanitize_path_or_label, CompiledShaderHashEntry, CrashDiagnosticBundle,
    CrashDiagnosticBundleBuilder, FaultContext, HardwareProbeSummary, MemoryClassPeakSummary,
    SanitizedCrashEvent, CRASH_BUNDLE_SCHEMA_VERSION, DEFAULT_CRASH_BUNDLE_MAX_EVENTS,
    MAX_CRASH_BUNDLE_EVENTS, MAX_CRASH_BUNDLE_SHADERS, MAX_CRASH_EVENT_FIELDS,
    MAX_CRASH_LABEL_BYTES, MAX_CRASH_TEXT_BYTES,
};
pub use hash::{sha256, sha256_hex};
pub use telemetry::{
    sanitize_label, AmdIsaInstruction, ClassByteCounters, FlightRecorder, HleCallDisposition,
    HleTelemetry, ImportCallCounts, LoaderTelemetry, MemoryTelemetry, ProvenanceMetadata,
    RelocKindMetric, RhiTelemetry, RunKind, SubsystemDomain, TelemetryEvent, TelemetryMemoryClass,
    TelemetrySnapshot, TelemetryValue, VisualHashCheckpoint, TELEMETRY_SCHEMA_VERSION,
};

use std::fmt;

/// Static build metadata describing the compiled `al-core` artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildInfo {
    pub crate_name: &'static str,
    pub crate_version: &'static str,
    pub target_os: &'static str,
    pub target_arch: &'static str,
    pub profile: &'static str,
}

/// Returns compile-time build metadata for diagnostics and telemetry headers.
#[must_use]
pub const fn build_info() -> BuildInfo {
    BuildInfo {
        crate_name: env!("CARGO_PKG_NAME"),
        crate_version: env!("CARGO_PKG_VERSION"),
        target_os: std::env::consts::OS,
        target_arch: std::env::consts::ARCH,
        profile: if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    }
}

/// High-level error category shared across AnotherLayer workspace crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidInput,
    ParseError,
    Unsupported,
    BudgetExhausted,
    BackendFailure,
    PolicyViolation,
    Io,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::InvalidInput => "invalid input",
            Self::ParseError => "parse error",
            Self::Unsupported => "unsupported",
            Self::BudgetExhausted => "budget exhausted",
            Self::BackendFailure => "backend failure",
            Self::PolicyViolation => "policy violation",
            Self::Io => "i/o error",
        };
        f.write_str(label)
    }
}

/// Structured error type used across AnotherLayer subsystems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlError {
    kind: ErrorKind,
    context: &'static str,
    message: String,
}

impl AlError {
    /// Creates a new structured error with a static subsystem context and dynamic detail message.
    #[must_use]
    pub fn new(kind: ErrorKind, context: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            context,
            message: message.into(),
        }
    }

    /// Convenience constructor for invalid input errors.
    #[must_use]
    pub fn invalid_input(context: &'static str, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidInput, context, message)
    }

    /// Convenience constructor for binary/text parse errors.
    #[must_use]
    pub fn parse(context: &'static str, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::ParseError, context, message)
    }

    /// Returns the error category.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns the static subsystem context label.
    #[must_use]
    pub const fn context(&self) -> &'static str {
        self.context
    }

    /// Returns the human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for AlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}: {}] {}", self.kind, self.context, self.message)
    }
}

impl std::error::Error for AlError {}

impl From<std::io::Error> for AlError {
    fn from(err: std::io::Error) -> Self {
        Self::new(ErrorKind::Io, "std::io", err.to_string())
    }
}

/// Supported host execution platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetPlatform {
    WindowsX64,
    LinuxX64,
}

/// Host CPU ISA capabilities relevant to binary translation and loader lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostCpuFeatures {
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub xsave: bool,
    pub sse4a_supported: bool,
    pub clzero_supported: bool,
}

impl HostCpuFeatures {
    /// Returns `true` when load-time rewriting is required for guest instructions
    /// absent on the host CPU (e.g., `clzero` or `sse4a` bit-field ops).
    #[must_use]
    pub const fn needs_isa_rewrite(&self) -> bool {
        !self.clzero_supported || !self.sse4a_supported
    }
}

/// Neutral host capability summary emitted at session startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilitySummary {
    pub platform: TargetPlatform,
    pub cpu_features: HostCpuFeatures,
    pub supports_vulkan_1_3: bool,
    pub supports_d3d12: bool,
}

/// Single frame telemetry sample used by runtime diagnostics and out-of-process benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TelemetrySample {
    pub timestamp_ns: u64,
    pub frame_index: u64,
    pub frame_time_us: u64,
    pub cpu_prep_us: u64,
    pub gpu_idle_us: u64,
    pub device_local_used_bytes: u64,
    pub device_local_budget_bytes: u64,
    pub rows_lost: u64,
}

impl TelemetrySample {
    /// Returns `true` when telemetry ingestion dropped zero rows (`rows_lost == 0`).
    #[must_use]
    pub const fn is_lossless(&self) -> bool {
        self.rows_lost == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_info_reports_package_metadata() {
        let info = build_info();
        assert_eq!(info.crate_name, "al-core");
        assert!(!info.crate_version.is_empty());
        assert!(!info.target_os.is_empty());
        assert!(!info.target_arch.is_empty());
    }

    #[test]
    fn error_display_includes_kind_and_context() {
        let err = AlError::parse("pe64", "bad magic");
        assert_eq!(err.kind(), ErrorKind::ParseError);
        assert_eq!(err.context(), "pe64");
        assert_eq!(err.message(), "bad magic");
        assert_eq!(err.to_string(), "[parse error: pe64] bad magic");
    }

    #[test]
    fn cpu_features_detect_rewrite_requirement() {
        let intel_host = HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        };
        assert!(intel_host.needs_isa_rewrite());

        let zen_host = HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: true,
            clzero_supported: true,
        };
        assert!(!zen_host.needs_isa_rewrite());
    }

    #[test]
    fn telemetry_sample_lossless_invariant() {
        let clean = TelemetrySample {
            timestamp_ns: 1_000,
            frame_index: 1,
            frame_time_us: 16_667,
            cpu_prep_us: 1_200,
            gpu_idle_us: 400,
            device_local_used_bytes: 2_000_000_000,
            device_local_budget_bytes: 7_500_000_000,
            rows_lost: 0,
        };
        assert!(clean.is_lossless());

        let dropped = TelemetrySample {
            rows_lost: 3,
            ..clean
        };
        assert!(!dropped.is_lossless());
    }
}
