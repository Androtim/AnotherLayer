//! Opt-in plugin directory scanning and CPU-testable ALPW pipeline warm-up host.
//!
//! All out-of-tree plugins (upscalers, overlays, input, diagnostics) remain strictly
//! disabled by default via [`PluginPolicy::disabled`]. Enabling discovery via
//! [`PluginHostConfig::opt_in`] scans the target directory without executing any
//! dynamic library code unless explicitly opted in.

use al_core::plugins::{
    PluginCandidate, PluginCapability, PluginDescriptor, PluginHostApi, PluginMetadata,
    PluginPolicy, PluginRegistry, PluginScanReport, RejectedCandidate, RejectionReason,
    NATIVE_PLUGIN_EXTENSION,
};
use al_core::{AlError, ErrorKind};
use al_rhi::pso_prewarm::{
    PipelineKey, PrewarmConfig, PrewarmPriority, PrewarmStats, PrewarmSubmitOutcome, PsoCompiler,
    PsoPrewarmer, WarmupManifest, WarmupManifestEntry, PREWARM_MANIFEST_VERSION,
};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Default directory scanned when `--enable-plugins` is passed without `--plugins-dir`.
pub const DEFAULT_PLUGINS_DIR: &str = "./plugins";

const PREVIEW_KEY_LIMIT: usize = 5;

/// Configuration governing opt-in plugin discovery and loading in `al-runtime`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginHostConfig {
    /// Policy governing opt-in activation, file size limits, and allowed capabilities.
    pub policy: PluginPolicy,
    /// Directory scanned for direct native plugin candidates.
    pub plugins_dir: PathBuf,
    /// Explicit gate for loading dynamic libraries. Kept `false` by default so directory
    /// discovery never auto-executes untrusted binaries.
    pub auto_load_dynamic: bool,
}

impl PluginHostConfig {
    /// Returns the default disabled configuration (`PluginPolicy::disabled()`).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            policy: PluginPolicy::disabled(),
            plugins_dir: PathBuf::from(DEFAULT_PLUGINS_DIR),
            auto_load_dynamic: false,
        }
    }

    /// Creates an explicit opt-in configuration targeting `plugins_dir` with auto-load off.
    #[must_use]
    pub fn opt_in(plugins_dir: impl Into<PathBuf>) -> Self {
        Self {
            policy: PluginPolicy::opt_in_default(),
            plugins_dir: plugins_dir.into(),
            auto_load_dynamic: false,
        }
    }

    /// Creates an explicit opt-in configuration targeting [`DEFAULT_PLUGINS_DIR`].
    #[must_use]
    pub fn opt_in_default_dir() -> Self {
        Self::opt_in(DEFAULT_PLUGINS_DIR)
    }

    /// Overrides the target plugins directory.
    #[must_use]
    pub fn with_plugins_dir(mut self, plugins_dir: impl Into<PathBuf>) -> Self {
        self.plugins_dir = plugins_dir.into();
        self
    }

    /// Overrides the maximum permitted plugin binary file size in bytes.
    #[must_use]
    pub const fn with_max_file_bytes(mut self, max_file_bytes: u64) -> Self {
        self.policy = self.policy.with_max_file_bytes(max_file_bytes);
        self
    }

    /// Restricts which capability bits registered plugins may declare.
    #[must_use]
    pub const fn with_allowed_capabilities(
        mut self,
        allowed_capabilities: PluginCapability,
    ) -> Self {
        self.policy = self.policy.with_allowed_capabilities(allowed_capabilities);
        self
    }

    /// Sets whether dynamic loading of discovered libraries is permitted when explicitly requested.
    #[must_use]
    pub const fn with_auto_load_dynamic(mut self, auto_load_dynamic: bool) -> Self {
        self.auto_load_dynamic = auto_load_dynamic;
        self
    }

    /// Returns `true` when plugin discovery is enabled by policy.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.policy.enabled
    }
}

impl Default for PluginHostConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Summary produced after checking or scanning the plugin directory at startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginStartupSummary {
    pub enabled: bool,
    pub plugins_dir: PathBuf,
    pub dir_exists: bool,
    pub auto_load_dynamic: bool,
    pub report: PluginScanReport,
    pub active_count: usize,
}

impl PluginStartupSummary {
    /// Returns the number of accepted plugin candidates found during the scan.
    #[must_use]
    pub fn candidate_count(&self) -> usize {
        self.report.candidates.len()
    }

    /// Returns the number of directory entries rejected by policy or validation.
    #[must_use]
    pub fn rejected_count(&self) -> usize {
        self.report.rejected.len()
    }

    /// Formats a plain-text report suitable for CLI output.
    #[must_use]
    pub fn format_summary(&self) -> String {
        if !self.enabled {
            return "Plugins: disabled by default policy (pass --enable-plugins to scan)"
                .to_owned();
        }

        let dir_state = if self.dir_exists {
            String::new()
        } else {
            ", missing".to_owned()
        };
        let load_note = if self.auto_load_dynamic {
            "auto-load enabled"
        } else {
            "scan-only, auto-load disabled"
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "Plugins: enabled (dir={}{dir_state}; {} candidate(s), {} rejected, {} active; {load_note})",
            self.plugins_dir.display(),
            self.candidate_count(),
            self.rejected_count(),
            self.active_count
        );
        for candidate in &self.report.candidates {
            let _ = writeln!(
                out,
                "  candidate: {} ({} B)",
                candidate.file_name, candidate.size_bytes
            );
        }
        for rejected in &self.report.rejected {
            let _ = writeln!(
                out,
                "  rejected: {} ({})",
                rejected.file_name,
                format_rejection_reason(&rejected.reason)
            );
        }
        out.trim_end().to_owned()
    }
}

/// Converts a [`RejectionReason`] into a clear, human-readable phrase.
#[must_use]
pub fn format_rejection_reason(reason: &RejectionReason) -> String {
    match reason {
        RejectionReason::Symlink => "symlink or junction".to_owned(),
        RejectionReason::NotRegularFile => "not a regular file".to_owned(),
        RejectionReason::WrongExtension => {
            format!("wrong extension (expected .{NATIVE_PLUGIN_EXTENSION})")
        }
        RejectionReason::EmptyFile => "empty file (0 bytes)".to_owned(),
        RejectionReason::ExceedsSizeCap {
            size_bytes,
            max_bytes,
        } => format!("oversized ({size_bytes} B > {max_bytes} B limit)"),
        RejectionReason::InvalidFileName => "invalid filename".to_owned(),
        RejectionReason::OutsideDirectory => "resolves outside plugins directory".to_owned(),
    }
}

/// Runtime host wrapper around [`PluginRegistry`] enforcing opt-in scanning and safe lifecycle.
pub struct PluginHost {
    config: PluginHostConfig,
    registry: PluginRegistry,
    last_scan: Option<PluginScanReport>,
}

impl PluginHost {
    /// Creates a new [`PluginHost`] configured by `config`.
    #[must_use]
    pub fn new(config: PluginHostConfig) -> Self {
        let registry = PluginRegistry::new(config.policy.clone());
        Self {
            config,
            registry,
            last_scan: None,
        }
    }

    /// Creates a new [`PluginHost`] with a caller-supplied [`PluginHostApi`] table.
    #[must_use]
    pub fn with_host_api(config: PluginHostConfig, host_api: PluginHostApi) -> Self {
        let registry = PluginRegistry::with_host_api(config.policy.clone(), host_api);
        Self {
            config,
            registry,
            last_scan: None,
        }
    }

    /// Creates a disabled host enforcing [`PluginPolicy::disabled`].
    #[must_use]
    pub fn disabled() -> Self {
        Self::new(PluginHostConfig::disabled())
    }

    /// Returns `true` when plugins are enabled by policy.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.registry.policy().enabled
    }

    /// Returns the active host configuration.
    #[must_use]
    pub const fn config(&self) -> &PluginHostConfig {
        &self.config
    }

    /// Returns the active [`PluginPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &PluginPolicy {
        self.registry.policy()
    }

    /// Returns the target plugins directory.
    #[must_use]
    pub fn plugins_dir(&self) -> &Path {
        &self.config.plugins_dir
    }

    /// Returns an immutable reference to the underlying [`PluginRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &PluginRegistry {
        &self.registry
    }

    /// Returns a mutable reference to the underlying [`PluginRegistry`].
    pub fn registry_mut(&mut self) -> &mut PluginRegistry {
        &mut self.registry
    }

    /// Returns the most recent scan report if a scan has completed.
    #[must_use]
    pub const fn last_scan(&self) -> Option<&PluginScanReport> {
        self.last_scan.as_ref()
    }

    /// Scans the configured directory via [`PluginRegistry::scan_directory`] without loading
    /// or executing any binary code. Refuses with [`ErrorKind::PolicyViolation`] if disabled.
    pub fn scan(&mut self) -> Result<&PluginScanReport, AlError> {
        let report = self.registry.scan_directory(&self.config.plugins_dir)?;
        self.last_scan = Some(report);
        Ok(self
            .last_scan
            .as_ref()
            .expect("scan report was just stored"))
    }

    /// Performs startup plugin preparation: skips all filesystem access when disabled, or scans
    /// `plugins_dir` when opted in without auto-executing untrusted binaries.
    pub fn startup_scan(&mut self) -> Result<PluginStartupSummary, AlError> {
        if !self.is_enabled() {
            return Ok(PluginStartupSummary {
                enabled: false,
                plugins_dir: self.config.plugins_dir.clone(),
                dir_exists: false,
                auto_load_dynamic: false,
                report: PluginScanReport::default(),
                active_count: self.registry.len(),
            });
        }

        let report = self.registry.scan_directory(&self.config.plugins_dir)?;
        let dir_exists = fs::symlink_metadata(&self.config.plugins_dir).is_ok();
        self.last_scan = Some(report.clone());

        Ok(PluginStartupSummary {
            enabled: true,
            plugins_dir: self.config.plugins_dir.clone(),
            dir_exists,
            auto_load_dynamic: self.config.auto_load_dynamic,
            report,
            active_count: self.registry.len(),
        })
    }

    /// Registers an in-memory validated descriptor when plugins are enabled.
    pub fn register_descriptor(
        &mut self,
        desc: &PluginDescriptor,
    ) -> Result<&PluginMetadata, AlError> {
        self.registry.register_descriptor(desc)
    }

    /// Explicitly loads a single validated dynamic library candidate. Refuses unless both
    /// `policy.enabled` and `config.auto_load_dynamic` are `true`.
    pub fn load_candidate(&mut self, candidate_path: &Path) -> Result<&PluginMetadata, AlError> {
        if !self.is_enabled() {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::plugin_host",
                "plugin support is disabled by policy (pass --enable-plugins)",
            ));
        }
        if !self.config.auto_load_dynamic {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::plugin_host",
                "dynamic plugin execution requires explicit auto_load_dynamic opt-in",
            ));
        }
        self.registry
            .load_dynamic(&self.config.plugins_dir, candidate_path)
    }

    /// Returns discovered candidates from the most recent scan.
    #[must_use]
    pub fn discovered_candidates(&self) -> &[PluginCandidate] {
        self.last_scan
            .as_ref()
            .map_or(&[], |report| report.candidates.as_slice())
    }

    /// Returns rejected entries from the most recent scan.
    #[must_use]
    pub fn rejected_entries(&self) -> &[RejectedCandidate] {
        self.last_scan
            .as_ref()
            .map_or(&[], |report| report.rejected.as_slice())
    }

    /// Shuts down all active plugins in reverse registration order.
    pub fn shutdown(&mut self) {
        self.registry.shutdown_all();
    }
}

impl Default for PluginHost {
    fn default() -> Self {
        Self::disabled()
    }
}

#[derive(Debug, Clone, Copy)]
struct CpuManifestDesc;

struct CpuManifestCompiler;

impl PsoCompiler for CpuManifestCompiler {
    type Desc = CpuManifestDesc;
    type Output = PipelineKey;

    fn compile(&self, key: PipelineKey, _desc: &Self::Desc) -> Result<Self::Output, AlError> {
        Ok(key)
    }
}

/// Preview record of a single pipeline entry stored inside an `ALPW` warm-up manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrewarmEntryPreview {
    pub key: PipelineKey,
    pub hit_count: u64,
    pub last_used_frame: u64,
}

impl From<WarmupManifestEntry> for PrewarmEntryPreview {
    fn from(entry: WarmupManifestEntry) -> Self {
        Self {
            key: entry.key,
            hit_count: entry.hit_count,
            last_used_frame: entry.last_used_frame,
        }
    }
}

/// Read-only inspection summary for an `ALPW` warm-up manifest (`--prewarm-info <path>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrewarmManifestSummary {
    pub path: PathBuf,
    pub version: u32,
    pub snapshot_frame: u64,
    pub entry_count: usize,
    pub total_hits: u64,
    pub hottest_entries: Vec<PrewarmEntryPreview>,
}

impl PrewarmManifestSummary {
    /// Formats a plain-text inspection summary of the validated manifest.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "ALPW Warm-Up Manifest: {}", self.path.display());
        let _ = writeln!(
            out,
            "  Format: ALPW v{} (CRC-32 + SHA-256 verified)",
            self.version
        );
        let _ = writeln!(
            out,
            "  Snapshot Frame: {} | Cached Pipeline Keys: {} | Total Hits: {}",
            self.snapshot_frame, self.entry_count, self.total_hits
        );
        if !self.hottest_entries.is_empty() {
            let _ = writeln!(
                out,
                "  Top Hot Pipeline Keys (showing {} of {}):",
                self.hottest_entries.len(),
                self.entry_count
            );
            for (idx, entry) in self.hottest_entries.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "    [{}] key=0x{} hits={} last_frame={}",
                    idx + 1,
                    entry.key,
                    entry.hit_count,
                    entry.last_used_frame
                );
            }
        }
        out.trim_end().to_owned()
    }
}

/// Validates and inspects an `ALPW` warm-up manifest on disk without spawning worker threads.
pub fn inspect_prewarm_manifest(path: &Path) -> Result<PrewarmManifestSummary, AlError> {
    let manifest = WarmupManifest::load_from_file(path)?;
    let ranked = manifest.entries_by_hotness();
    let total_hits = manifest
        .entries()
        .iter()
        .fold(0u64, |acc, e| acc.saturating_add(e.hit_count));
    let hottest_entries = ranked
        .into_iter()
        .take(PREVIEW_KEY_LIMIT)
        .map(PrewarmEntryPreview::from)
        .collect();

    Ok(PrewarmManifestSummary {
        path: path.to_path_buf(),
        version: PREWARM_MANIFEST_VERSION,
        snapshot_frame: manifest.snapshot_frame,
        entry_count: manifest.entries().len(),
        total_hits,
        hottest_entries,
    })
}

/// Startup summary emitted when loading and queuing an `ALPW` manifest in [`PrewarmHost`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrewarmStartupReport {
    pub manifest_path: PathBuf,
    pub snapshot_frame: u64,
    pub manifest_entries: usize,
    pub queued_keys: usize,
    pub total_hits: u64,
    pub worker_threads: usize,
    pub hottest_entries: Vec<PrewarmEntryPreview>,
}

impl PrewarmStartupReport {
    /// Formats a plain-text startup summary reporting queued pipeline keys.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Prewarm: validated ALPW manifest ({}, frame={}) and queued {}/{} cached pipeline key(s) across {} worker(s)",
            self.manifest_path.display(),
            self.snapshot_frame,
            self.queued_keys,
            self.manifest_entries,
            self.worker_threads
        );
        for (idx, entry) in self.hottest_entries.iter().enumerate() {
            let _ = writeln!(
                out,
                "  hot[{}]: key=0x{} hits={} last_frame={}",
                idx + 1,
                entry.key,
                entry.hit_count,
                entry.last_used_frame
            );
        }
        out.trim_end().to_owned()
    }
}

/// CPU-testable pipeline warm-up session backed by [`PsoPrewarmer`].
pub struct PrewarmHost {
    manifest_path: Option<PathBuf>,
    prewarmer: PsoPrewarmer<CpuManifestCompiler>,
    startup_report: Option<PrewarmStartupReport>,
}

impl PrewarmHost {
    /// Creates an empty CPU warm-up session with default adaptive worker sizing.
    pub fn new_empty() -> Result<Self, AlError> {
        Self::with_config(PrewarmConfig::default())
    }

    /// Creates an empty CPU warm-up session using an explicit [`PrewarmConfig`].
    pub fn with_config(config: PrewarmConfig) -> Result<Self, AlError> {
        let prewarmer = PsoPrewarmer::new(Arc::new(CpuManifestCompiler), config)?;
        Ok(Self {
            manifest_path: None,
            prewarmer,
            startup_report: None,
        })
    }

    /// Loads and validates an `ALPW` warm-up manifest from `path` and queues its cached keys
    /// at background priority using CPU worker threads (zero GPU initialization required).
    pub fn from_manifest_file(path: &Path) -> Result<Self, AlError> {
        let manifest = WarmupManifest::load_from_file(path)?;
        let prewarmer = PsoPrewarmer::new(Arc::new(CpuManifestCompiler), PrewarmConfig::default())?;
        prewarmer.advance_frame(manifest.snapshot_frame);
        let queued_keys = prewarmer.warm_from_manifest(&manifest, None, |_| Some(CpuManifestDesc));
        let stats = prewarmer.stats();
        let total_hits = manifest
            .entries()
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.hit_count));
        let hottest_entries = manifest
            .entries_by_hotness()
            .into_iter()
            .take(PREVIEW_KEY_LIMIT)
            .map(PrewarmEntryPreview::from)
            .collect();

        let startup_report = PrewarmStartupReport {
            manifest_path: path.to_path_buf(),
            snapshot_frame: manifest.snapshot_frame,
            manifest_entries: manifest.entries().len(),
            queued_keys,
            total_hits,
            worker_threads: stats.worker_threads,
            hottest_entries,
        };

        Ok(Self {
            manifest_path: Some(path.to_path_buf()),
            prewarmer,
            startup_report: Some(startup_report),
        })
    }

    /// Returns the loaded manifest path, if initialized from disk.
    #[must_use]
    pub fn manifest_path(&self) -> Option<&Path> {
        self.manifest_path.as_deref()
    }

    /// Returns the startup report created by [`Self::from_manifest_file`].
    #[must_use]
    pub const fn startup_report(&self) -> Option<&PrewarmStartupReport> {
        self.startup_report.as_ref()
    }

    /// Returns the number of cached pipeline keys queued from the startup manifest (`0` if empty).
    #[must_use]
    pub fn queued_keys(&self) -> usize {
        self.startup_report.as_ref().map_or(0, |r| r.queued_keys)
    }

    /// Advances the active frame number recorded in exported warm-up manifests.
    pub fn advance_frame(&self, frame_index: u64) {
        self.prewarmer.advance_frame(frame_index);
    }

    /// Submits or records usage for `key` on the CPU pre-warm queue.
    pub fn record_pipeline(
        &self,
        key: PipelineKey,
        priority: PrewarmPriority,
    ) -> PrewarmSubmitOutcome {
        self.prewarmer.submit(key, CpuManifestDesc, priority)
    }

    /// Strictly non-blocking check for whether `key` has finished pre-warming.
    #[must_use]
    pub fn try_get_ready(&self, key: PipelineKey) -> Option<Result<PipelineKey, AlError>> {
        self.prewarmer.try_get(key)
    }

    /// Waits until all queued and active CPU pre-warm tasks finish.
    pub fn wait_idle(&self) {
        self.prewarmer.wait_idle();
    }

    /// Returns current queue and worker telemetry.
    #[must_use]
    pub fn stats(&self) -> PrewarmStats {
        self.prewarmer.stats()
    }

    /// Exports the current tracked pipeline usage into a deterministic [`WarmupManifest`].
    #[must_use]
    pub fn snapshot_manifest(&self) -> WarmupManifest {
        self.prewarmer.snapshot_manifest()
    }

    /// Atomically writes the current warm-up manifest to `path`.
    pub fn save_manifest(&self, path: &Path) -> Result<usize, AlError> {
        self.prewarmer.save_manifest(path)
    }

    /// Drains pending work, joins worker threads, and returns final [`PrewarmStats`].
    pub fn shutdown(self) -> PrewarmStats {
        self.prewarmer.wait_idle();
        let stats = self.prewarmer.stats();
        self.prewarmer.shutdown();
        stats
    }

    /// Drains pending work, atomically saves updated usage stats to `path`, and shuts down.
    pub fn shutdown_and_save(self, path: &Path) -> Result<(PrewarmStats, usize), AlError> {
        self.prewarmer.wait_idle();
        let saved_entries = self.prewarmer.save_manifest(path)?;
        let stats = self.prewarmer.stats();
        self.prewarmer.shutdown();
        Ok((stats, saved_entries))
    }
}

/// CLI-level startup flags controlling opt-in plugins and pipeline warm-up manifests.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RuntimeHostOptions {
    pub enable_plugins: bool,
    pub plugins_dir: Option<PathBuf>,
    pub prewarm_manifest: Option<PathBuf>,
    pub prewarm_save_on_shutdown: bool,
}

impl RuntimeHostOptions {
    /// Returns `true` when either opt-in plugins or manifest pre-warming is requested.
    #[must_use]
    pub const fn any_active(&self) -> bool {
        self.enable_plugins || self.prewarm_manifest.is_some()
    }

    /// Builds a [`PluginHostConfig`] strictly enforcing [`PluginPolicy::disabled`] unless
    /// `self.enable_plugins` is `true`.
    #[must_use]
    pub fn to_plugin_config(&self) -> PluginHostConfig {
        if !self.enable_plugins {
            return PluginHostConfig::disabled();
        }
        let dir = self
            .plugins_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_PLUGINS_DIR));
        PluginHostConfig::opt_in(dir)
    }
}

/// Shutdown summary produced by [`RuntimeHostSession::finish`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RuntimeHostShutdownSummary {
    pub prewarm_stats: Option<PrewarmStats>,
    pub saved_manifest_entries: Option<usize>,
}

impl RuntimeHostShutdownSummary {
    /// Formats a plain-text shutdown line when pre-warm statistics are present.
    #[must_use]
    pub fn format_summary(&self) -> Option<String> {
        let stats = self.prewarm_stats?;
        let saved_note = self
            .saved_manifest_entries
            .map_or_else(String::new, |count| format!(", saved_entries={count}"));
        Some(format!(
            "Prewarm: shutdown (completed={}, failed={}, workers={}, avg_compile_us={}{saved_note})",
            stats.completed, stats.failed, stats.worker_threads, stats.avg_compile_us
        ))
    }
}

/// Combined startup session coordinating [`PluginHost`] and optional [`PrewarmHost`].
pub struct RuntimeHostSession {
    pub plugin_host: PluginHost,
    pub plugin_summary: PluginStartupSummary,
    pub prewarm_host: Option<PrewarmHost>,
    pub prewarm_save_path: Option<PathBuf>,
}

impl RuntimeHostSession {
    /// Initializes plugin policy/scanning and optional `ALPW` manifest warm-up on CPU.
    pub fn start(options: &RuntimeHostOptions) -> Result<Self, AlError> {
        if !options.enable_plugins && options.plugins_dir.is_some() {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::plugin_host",
                "--plugins-dir requires --enable-plugins (plugins are disabled by default)",
            ));
        }

        let mut plugin_host = PluginHost::new(options.to_plugin_config());
        let plugin_summary = plugin_host.startup_scan()?;

        let prewarm_host = match options.prewarm_manifest.as_deref() {
            Some(path) => Some(PrewarmHost::from_manifest_file(path)?),
            None => None,
        };
        let prewarm_save_path = if options.prewarm_save_on_shutdown {
            options.prewarm_manifest.clone()
        } else {
            None
        };

        Ok(Self {
            plugin_host,
            plugin_summary,
            prewarm_host,
            prewarm_save_path,
        })
    }

    /// Formats startup diagnostic lines for active subsystems.
    #[must_use]
    pub fn format_startup_banner(&self) -> String {
        let mut sections = Vec::new();
        if self.plugin_summary.enabled {
            sections.push(self.plugin_summary.format_summary());
        }
        if let Some(ref prewarm) = self.prewarm_host {
            if let Some(report) = prewarm.startup_report() {
                sections.push(report.format_summary());
            }
        }
        sections.join("\n")
    }

    /// Shuts down active plugins and drains/joins the pre-warm worker pool cleanly.
    pub fn finish(mut self) -> Result<RuntimeHostShutdownSummary, AlError> {
        self.plugin_host.shutdown();
        let Some(prewarm) = self.prewarm_host.take() else {
            return Ok(RuntimeHostShutdownSummary::default());
        };
        if let Some(save_path) = self.prewarm_save_path.take() {
            let (stats, saved_entries) = prewarm.shutdown_and_save(&save_path)?;
            Ok(RuntimeHostShutdownSummary {
                prewarm_stats: Some(stats),
                saved_manifest_entries: Some(saved_entries),
            })
        } else {
            let stats = prewarm.shutdown();
            Ok(RuntimeHostShutdownSummary {
                prewarm_stats: Some(stats),
                saved_manifest_entries: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::plugins::{PluginDescriptor, AL_PLUGIN_ABI_V1, PLUGIN_LOG_INFO};
    use al_rhi::oracle::CullMode;
    use al_rhi::pso_cache::{BlendMode, PsoKey};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "al_runtime_plugin_host_{tag}_{}_{}",
                std::process::id(),
                n
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            #[cfg(windows)]
            {
                if let Ok(entries) = fs::read_dir(&self.path) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if let Ok(meta) = fs::symlink_metadata(&p) {
                            use std::os::windows::fs::MetadataExt as _;
                            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
                            if (meta.file_type().is_symlink()
                                || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
                                && p.is_dir()
                            {
                                let _ = fs::remove_dir(&p);
                            }
                        }
                    }
                }
            }
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn default_policy_is_strictly_disabled_and_refuses_scanning_and_autoload() {
        let dir = TempDir::new("default_disabled");
        let candidate = dir
            .path()
            .join(format!("upscaler.{NATIVE_PLUGIN_EXTENSION}"));
        fs::write(&candidate, [0x90u8; 64]).expect("write dummy plugin bytes");

        let default_cfg = PluginHostConfig::default();
        assert!(!default_cfg.is_enabled());
        assert_eq!(default_cfg.policy, PluginPolicy::disabled());
        assert_eq!(default_cfg.plugins_dir, Path::new(DEFAULT_PLUGINS_DIR));
        assert!(!default_cfg.auto_load_dynamic);

        let opts = RuntimeHostOptions {
            enable_plugins: false,
            plugins_dir: Some(dir.path().to_path_buf()),
            prewarm_manifest: None,
            prewarm_save_on_shutdown: false,
        };
        assert_eq!(opts.to_plugin_config().policy, PluginPolicy::disabled());
        let session_err = match RuntimeHostSession::start(&opts) {
            Ok(_) => panic!("--plugins-dir without --enable-plugins must be rejected"),
            Err(err) => err,
        };
        assert_eq!(session_err.kind(), ErrorKind::PolicyViolation);

        let mut host = PluginHost::new(PluginHostConfig::disabled().with_plugins_dir(dir.path()));
        assert!(!host.is_enabled());

        let scan_err = host
            .scan()
            .expect_err("disabled host must refuse direct scan");
        assert_eq!(scan_err.kind(), ErrorKind::PolicyViolation);

        let desc = PluginDescriptor::new_v1(
            "disabled-test",
            "1.0.0",
            "MIT",
            PluginCapability::UPSCALER,
            None,
            None,
        )
        .expect("valid descriptor");
        let reg_err = host
            .register_descriptor(&desc)
            .expect_err("disabled host must refuse descriptor registration");
        assert_eq!(reg_err.kind(), ErrorKind::PolicyViolation);

        let summary = host
            .startup_scan()
            .expect("startup_scan with disabled default succeeds without touching fs");
        assert!(!summary.enabled);
        assert_eq!(summary.candidate_count(), 0);
        assert_eq!(summary.rejected_count(), 0);
        assert!(summary.format_summary().contains("disabled"));

        // Even when opt-in discovery is enabled, dynamic execution stays blocked unless opted in.
        let mut scan_only_host = PluginHost::new(PluginHostConfig::opt_in(dir.path()));
        let err = scan_only_host
            .load_candidate(&candidate)
            .expect_err("scan-only opt-in must not execute binaries without auto_load_dynamic");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    #[test]
    fn enable_plugins_handles_missing_and_empty_directories_and_rejects_bad_roots() {
        let dir = TempDir::new("empty_missing");
        let missing = dir.path().join("missing_plugins");

        let mut missing_host = PluginHost::new(PluginHostConfig::opt_in(&missing));
        let missing_summary = missing_host
            .startup_scan()
            .expect("missing plugins dir returns empty report");
        assert!(missing_summary.enabled);
        assert!(!missing_summary.dir_exists);
        assert_eq!(missing_summary.candidate_count(), 0);
        assert_eq!(missing_summary.rejected_count(), 0);
        let text = missing_summary.format_summary();
        assert!(text.contains("missing"));
        assert!(text.contains("0 candidate(s)"));

        let empty_dir = dir.path().join("empty_plugins");
        fs::create_dir_all(&empty_dir).expect("create empty plugins dir");
        let mut empty_host = PluginHost::new(PluginHostConfig::opt_in(&empty_dir));
        let empty_summary = empty_host
            .startup_scan()
            .expect("empty plugins dir succeeds");
        assert!(empty_summary.enabled);
        assert!(empty_summary.dir_exists);
        assert_eq!(empty_summary.candidate_count(), 0);
        assert_eq!(empty_summary.rejected_count(), 0);

        let file_instead = dir.path().join("not_a_dir.txt");
        fs::write(&file_instead, b"hello").expect("write regular file");
        let mut file_host = PluginHost::new(PluginHostConfig::opt_in(&file_instead));
        let file_err = file_host
            .startup_scan()
            .expect_err("regular file must not be accepted as plugins dir");
        assert_eq!(file_err.kind(), ErrorKind::InvalidInput);

        let traversal = dir.path().join("..").join("escape");
        let mut trav_host = PluginHost::new(PluginHostConfig::opt_in(&traversal));
        let trav_err = trav_host
            .startup_scan()
            .expect_err("parent traversal path must be rejected");
        assert_eq!(trav_err.kind(), ErrorKind::PolicyViolation);
    }

    #[test]
    fn plugins_dir_discovers_candidates_and_reports_rejections_without_executing() {
        let dir = TempDir::new("discover");
        let valid_a = dir
            .path()
            .join(format!("alpha_upscaler.{NATIVE_PLUGIN_EXTENSION}"));
        let valid_b = dir
            .path()
            .join(format!("beta_overlay.{NATIVE_PLUGIN_EXTENSION}"));
        let empty = dir.path().join(format!("empty.{NATIVE_PLUGIN_EXTENSION}"));
        let huge = dir
            .path()
            .join(format!("oversized.{NATIVE_PLUGIN_EXTENSION}"));
        let invalid_ext = dir.path().join("notes.txt");
        let subdir = dir.path().join("nested");

        fs::write(&valid_a, vec![0xABu8; 128]).expect("write alpha");
        fs::write(&valid_b, vec![0xCDu8; 512]).expect("write beta");
        fs::write(&empty, []).expect("write empty");
        fs::write(&huge, vec![0xEFu8; 2048]).expect("write huge");
        fs::write(&invalid_ext, b"not a plugin").expect("write txt");
        fs::create_dir_all(&subdir).expect("create subdir");

        #[cfg(unix)]
        {
            let target_dir = TempDir::new("symlink_target");
            let outside = target_dir.path().join("linked.so");
            fs::write(&outside, vec![0x11u8; 64]).expect("write outside target");
            std::os::unix::fs::symlink(&outside, dir.path().join("linked.so"))
                .expect("create unix symlink");
        }
        #[cfg(windows)]
        {
            let target_dir = TempDir::new("junction_target");
            let status = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &dir.path().join("linked_dir").to_string_lossy(),
                    &target_dir.path().to_string_lossy(),
                ])
                .output()
                .expect("run mklink /J");
            assert!(status.status.success(), "mklink /J succeeds");
        }

        let cfg = PluginHostConfig::opt_in(dir.path()).with_max_file_bytes(1024);
        let mut host = PluginHost::new(cfg);
        let summary = host.startup_scan().expect("scan succeeds");

        assert_eq!(summary.candidate_count(), 2);
        let candidate_names: Vec<&str> = host
            .discovered_candidates()
            .iter()
            .map(|c| c.file_name.as_str())
            .collect();
        assert_eq!(
            candidate_names,
            vec![
                format!("alpha_upscaler.{NATIVE_PLUGIN_EXTENSION}"),
                format!("beta_overlay.{NATIVE_PLUGIN_EXTENSION}")
            ]
        );
        // Scanning must not auto-execute or register dynamic libraries.
        assert!(host.registry().is_empty());
        assert_eq!(summary.active_count, 0);

        assert!(host.rejected_entries().iter().any(|r| {
            r.file_name == format!("empty.{NATIVE_PLUGIN_EXTENSION}")
                && r.reason == RejectionReason::EmptyFile
        }));
        assert!(host.rejected_entries().iter().any(|r| {
            r.file_name == format!("oversized.{NATIVE_PLUGIN_EXTENSION}")
                && matches!(r.reason, RejectionReason::ExceedsSizeCap { .. })
        }));
        assert!(host
            .rejected_entries()
            .iter()
            .any(|r| r.file_name == "notes.txt" && r.reason == RejectionReason::WrongExtension));
        assert!(host
            .rejected_entries()
            .iter()
            .any(|r| r.file_name == "nested" && r.reason == RejectionReason::NotRegularFile));
        assert!(host
            .rejected_entries()
            .iter()
            .any(|r| r.reason == RejectionReason::Symlink));

        let formatted = summary.format_summary();
        assert!(formatted.contains("2 candidate(s)"));
        assert!(formatted.contains("alpha_upscaler"));
        assert!(formatted.contains("oversized"));
        assert!(formatted.contains("symlink or junction"));
    }

    #[test]
    fn opt_in_in_memory_descriptor_registers_across_neutral_capabilities() {
        static INIT_HITS: AtomicUsize = AtomicUsize::new(0);
        static SHUTDOWN_HITS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn test_init(host: *const PluginHostApi) -> i32 {
            // SAFETY: PluginRegistry passes a valid initialized v1 host API pointer.
            let api = unsafe { &*host };
            assert_eq!(api.abi_version, AL_PLUGIN_ABI_V1);
            if let Some(log_fn) = api.log_fn {
                let msg = b"cpu-test-init";
                // SAFETY: static byte slice pointer and length are valid.
                unsafe { log_fn(PLUGIN_LOG_INFO, msg.as_ptr(), msg.len()) };
            }
            INIT_HITS.fetch_add(1, Ordering::SeqCst);
            0
        }

        unsafe extern "C" fn test_shutdown() {
            SHUTDOWN_HITS.fetch_add(1, Ordering::SeqCst);
        }

        let mut host = PluginHost::new(PluginHostConfig::opt_in_default_dir());
        let caps = PluginCapability::UPSCALER
            | PluginCapability::OVERLAY
            | PluginCapability::INPUT
            | PluginCapability::DIAGNOSTICS;
        let desc = PluginDescriptor::new_v1(
            "neutral-suite",
            "0.1.0",
            "MIT",
            caps,
            Some(test_init),
            Some(test_shutdown),
        )
        .expect("construct valid descriptor");

        let meta = host
            .register_descriptor(&desc)
            .expect("register descriptor");
        assert_eq!(meta.name, "neutral-suite");
        assert_eq!(host.registry().len(), 1);
        assert_eq!(INIT_HITS.load(Ordering::SeqCst), 1);

        host.shutdown();
        assert!(host.registry().is_empty());
        assert_eq!(SHUTDOWN_HITS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn prewarm_manifest_roundtrip_inspection_and_corrupt_file_rejection() {
        let dir = TempDir::new("prewarm");
        let manifest_path = dir.path().join("pipelines.alpw");
        let updated_path = dir.path().join("pipelines_updated.alpw");

        let pso_key = PsoKey {
            vs_hash: 0x1122_3344_5566_7788,
            fs_hash: 0x8877_6655_4433_2211,
            cull_mode: CullMode::Back,
            depth_test: true,
            depth_write: true,
            blend_mode: BlendMode::Opaque,
            color_format: 28,
            depth_format: 40,
        };
        let key_hot = PipelineKey::from_pso_key(&pso_key);
        let key_warm = PipelineKey::from_u64(0xCAFE_BABE);
        let key_cold = PipelineKey::from_u128(7);

        let initial_host = PrewarmHost::new_empty().expect("create CPU prewarm host");
        initial_host.advance_frame(10);
        initial_host.record_pipeline(key_cold, PrewarmPriority::Normal);
        initial_host.record_pipeline(key_warm, PrewarmPriority::Normal);
        initial_host.record_pipeline(key_hot, PrewarmPriority::Normal);
        initial_host.wait_idle();

        initial_host.advance_frame(15);
        assert_eq!(initial_host.try_get_ready(key_hot), Some(Ok(key_hot)));
        assert_eq!(initial_host.try_get_ready(key_hot), Some(Ok(key_hot)));
        initial_host.advance_frame(16);
        assert_eq!(initial_host.try_get_ready(key_warm), Some(Ok(key_warm)));

        let (initial_stats, saved) = initial_host
            .shutdown_and_save(&manifest_path)
            .expect("save round-trip manifest");
        assert_eq!(saved, 3);
        assert_eq!(initial_stats.completed, 3);
        assert_eq!(initial_stats.failed, 0);

        // Read-only inspection helper validates checksums and ranks hottest entries first.
        let info = inspect_prewarm_manifest(&manifest_path).expect("inspect valid manifest");
        assert_eq!(info.version, PREWARM_MANIFEST_VERSION);
        assert_eq!(info.snapshot_frame, 16);
        assert_eq!(info.entry_count, 3);
        assert_eq!(info.total_hits, 6);
        assert_eq!(info.hottest_entries[0].key, key_hot);
        assert_eq!(info.hottest_entries[0].hit_count, 3);
        let info_text = info.format_summary();
        assert!(info_text.contains("ALPW v1"));
        assert!(info_text.contains("Cached Pipeline Keys: 3"));

        // Startup load queues all 3 keys on CPU workers and prints count.
        let relaunch_host = PrewarmHost::from_manifest_file(&manifest_path)
            .expect("load manifest into PrewarmHost");
        assert_eq!(relaunch_host.queued_keys(), 3);
        let startup_text = relaunch_host
            .startup_report()
            .expect("startup report exists")
            .format_summary();
        assert!(startup_text.contains("queued 3/3 cached pipeline key(s)"));
        relaunch_host.wait_idle();
        assert_eq!(relaunch_host.try_get_ready(key_hot), Some(Ok(key_hot)));
        relaunch_host.advance_frame(20);
        assert_eq!(relaunch_host.try_get_ready(key_cold), Some(Ok(key_cold)));

        let (relaunch_stats, saved_updated) = relaunch_host
            .shutdown_and_save(&updated_path)
            .expect("save updated manifest on shutdown");
        assert_eq!(saved_updated, 3);
        assert_eq!(relaunch_stats.completed, 3);
        assert_eq!(relaunch_stats.failed, 0);

        let updated_info = inspect_prewarm_manifest(&updated_path).expect("inspect updated");
        assert_eq!(updated_info.snapshot_frame, 20);
        assert_eq!(updated_info.total_hits, 8);

        // Corrupt and missing file handling.
        let missing_err = PrewarmHost::from_manifest_file(&dir.path().join("missing.alpw"))
            .err()
            .expect("missing manifest must fail");
        assert_eq!(missing_err.kind(), ErrorKind::Io);

        let raw = fs::read(&manifest_path).expect("read valid manifest bytes");
        let corrupt_magic_path = dir.path().join("bad_magic.alpw");
        let mut bad_magic = raw.clone();
        bad_magic[0] = b'Z';
        fs::write(&corrupt_magic_path, &bad_magic).expect("write bad magic");
        assert_eq!(
            PrewarmHost::from_manifest_file(&corrupt_magic_path)
                .err()
                .expect("corrupt magic rejected")
                .kind(),
            ErrorKind::ParseError
        );

        let bitflip_path = dir.path().join("bitflip.alpw");
        let mut bitflip = raw.clone();
        bitflip[25] ^= 0x40;
        fs::write(&bitflip_path, &bitflip).expect("write bitflip");
        assert_eq!(
            inspect_prewarm_manifest(&bitflip_path)
                .expect_err("checksum mismatch rejected")
                .kind(),
            ErrorKind::ParseError
        );

        let truncated_path = dir.path().join("truncated.alpw");
        fs::write(&truncated_path, &raw[..12]).expect("write truncated");
        assert_eq!(
            PrewarmHost::from_manifest_file(&truncated_path)
                .err()
                .expect("truncated file rejected")
                .kind(),
            ErrorKind::ParseError
        );
    }

    #[test]
    fn empty_prewarm_manifest_loads_cleanly_and_runtime_session_runs_cpu_only() {
        let dir = TempDir::new("session");
        let plugins_dir = dir.path().join("plugins");
        fs::create_dir_all(&plugins_dir).expect("create plugins dir");
        fs::write(
            plugins_dir.join(format!("diag.{NATIVE_PLUGIN_EXTENSION}")),
            vec![0xCCu8; 96],
        )
        .expect("write diag plugin candidate");

        let empty_manifest_path = dir.path().join("empty.alpw");
        WarmupManifest::new(42, [])
            .save_atomic(&empty_manifest_path)
            .expect("save empty ALPW manifest");

        let opts = RuntimeHostOptions {
            enable_plugins: true,
            plugins_dir: Some(plugins_dir),
            prewarm_manifest: Some(empty_manifest_path),
            prewarm_save_on_shutdown: false,
        };

        let session = RuntimeHostSession::start(&opts).expect("start CPU runtime session");
        assert!(session.plugin_summary.enabled);
        assert_eq!(session.plugin_summary.candidate_count(), 1);
        assert_eq!(
            session.prewarm_host.as_ref().map(PrewarmHost::queued_keys),
            Some(0)
        );
        let banner = session.format_startup_banner();
        assert!(banner.contains("1 candidate(s)"));
        assert!(banner.contains("queued 0/0 cached pipeline key(s)"));

        let shutdown = session.finish().expect("clean CPU session shutdown");
        let stats = shutdown.prewarm_stats.expect("prewarm stats returned");
        assert_eq!(stats.completed, 0);
        assert_eq!(stats.failed, 0);
        assert!(shutdown.saved_manifest_entries.is_none());
        let shutdown_line = shutdown.format_summary().expect("shutdown summary");
        assert!(shutdown_line.contains("completed=0"));
    }
}
