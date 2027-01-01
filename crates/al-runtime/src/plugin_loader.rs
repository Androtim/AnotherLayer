//! Opt-in dynamic `plugins/` loader enforcing manifest validation, SHA-256 checks,
//! canonical directory containment, and clean reverse-order C-ABI teardown.
//!
//! When [`PluginPolicy::enabled`] is `false` (the default), [`PluginRegistry::discover_and_load`]
//! and [`discover_manifests`] return empty results immediately without touching the filesystem.

use crate::diagnostics::redact_and_sanitize_diagnostic;
use al_core::plugin_abi::{
    validate_plugin_info_and_vtable, validate_plugin_info_and_vtable_v2, verify_bytes_sha256,
    AlHostServices, AlPluginCapabilities, AlPluginDescribeFn, AlPluginDescribeV2Fn, AlPluginInfo,
    AlPluginVtable, AlPluginVtableV2, PluginManifest, PluginPolicy, ValidatedPluginInfo,
    AL_PLUGIN_ABI_V1, AL_PLUGIN_ABI_V2, AL_PLUGIN_DESCRIBE_SYMBOL, AL_PLUGIN_DESCRIBE_V2_SYMBOL,
    MAX_PLUGIN_MANIFEST_BYTES, PLUGIN_MANIFEST_FILE_NAME,
};
use al_core::{AlError, ErrorKind};
use std::collections::BTreeSet;
use std::ffi::CStr;
use std::fmt::{self, Write as _};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Default directory inspected when `--enable-plugins` is passed without `--plugins-dir`.
pub const DEFAULT_PLUGINS_DIR: &str = "./plugins";

/// Maximum UTF-8 byte length accepted from a `VFS_OVERLAY` plugin redirect callback.
const MAX_VFS_OVERLAY_PATH_BYTES: usize = 32_768;

/// Maximum UTF-8 byte length accepted for the DLL name in `AlHostServices::resolve_builtin_import`.
const MAX_BUILTIN_IMPORT_DLL_BYTES: usize = 256;

/// Maximum UTF-8 byte length accepted for the symbol name in `AlHostServices::resolve_builtin_import`.
const MAX_BUILTIN_IMPORT_SYM_BYTES: usize = 512;

/// Active `PluginRegistry` reference count gating [`host_resolve_builtin_import`].
///
/// Incremented before any plugin's `init` runs and decremented only after all plugins owned by a
/// registry have been shut down and unloaded, so unloaded plugins never hit stale runtime state.
static ACTIVE_BUILTIN_RESOLVER_REGISTRIES: AtomicUsize = AtomicUsize::new(0);

/// Default C-ABI `AlHostServices::resolve_builtin_import` callback backed by AnotherLayer's
/// built-in HLE export table (strictly bypassing plugin `IMPORT_OVERRIDE` / `IMPORT_PROVIDER`).
///
/// # Safety
///
/// When non-null and non-zero length, `(dll_utf8, dll_len)` and `(sym_utf8, sym_len)` must
/// reference readable memory for the duration of the call. Null pointers, invalid UTF-8, or
/// oversized lengths (`dll_len > 256 || sym_len > 512`) safely return `null()` without panicking.
pub unsafe extern "C" fn host_resolve_builtin_import(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
) -> *const std::ffi::c_void {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ACTIVE_BUILTIN_RESOLVER_REGISTRIES.load(Ordering::Acquire) == 0 {
            return std::ptr::null();
        }
        if dll_utf8.is_null()
            || sym_utf8.is_null()
            || dll_len == 0
            || sym_len == 0
            || dll_len > MAX_BUILTIN_IMPORT_DLL_BYTES
            || sym_len > MAX_BUILTIN_IMPORT_SYM_BYTES
        {
            return std::ptr::null();
        }
        // SAFETY: Caller guarantees valid readable slices for non-null pointers and lengths.
        let dll_bytes = unsafe { std::slice::from_raw_parts(dll_utf8, dll_len) };
        // SAFETY: Same precondition as `dll_bytes`.
        let sym_bytes = unsafe { std::slice::from_raw_parts(sym_utf8, sym_len) };
        let Ok(dll_name) = std::str::from_utf8(dll_bytes) else {
            return std::ptr::null();
        };
        let Ok(sym_name) = std::str::from_utf8(sym_bytes) else {
            return std::ptr::null();
        };
        if dll_name.contains('\0')
            || sym_name.contains('\0')
            || dll_name.trim().is_empty()
            || sym_name.trim().is_empty()
        {
            return std::ptr::null();
        }
        match crate::external_exec::resolve_builtin_import_addr(dll_name, sym_name) {
            Some(addr) if addr != 0 => addr as usize as *const std::ffi::c_void,
            _ => std::ptr::null(),
        }
    }))
    .unwrap_or(std::ptr::null())
}

/// Configuration governing opt-in dynamic plugin discovery and loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLoadConfig {
    /// Policy governing opt-in activation, SHA-256 verification, size caps, and capabilities.
    pub policy: PluginPolicy,
    /// When `true`, ABI v2 plugins declaring both `IMPORT_PROVIDER` and `IMPORT_OVERRIDE`
    /// are queried BEFORE built-in HLE / host exports during PE64 static IAT patching and
    /// dynamic `GetProcAddress` forwarding. Strictly `false` by default for safety.
    pub allow_import_override: bool,
}

impl PluginLoadConfig {
    /// Default restrictive configuration with plugin loading and import overrides disabled.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            policy: PluginPolicy::disabled(),
            allow_import_override: false,
        }
    }

    /// Explicit opt-in configuration with import overrides still disabled by default.
    #[must_use]
    pub const fn opt_in_default() -> Self {
        Self {
            policy: PluginPolicy::opt_in_default(),
            allow_import_override: false,
        }
    }

    /// Wraps an existing [`PluginPolicy`] with `allow_import_override` set to `false`.
    #[must_use]
    pub const fn from_policy(policy: PluginPolicy) -> Self {
        Self {
            policy,
            allow_import_override: false,
        }
    }

    /// Enables or disables strict SHA-256 manifest enforcement.
    #[must_use]
    pub const fn with_require_sha256(mut self, require_sha256: bool) -> Self {
        self.policy = self.policy.with_require_sha256(require_sha256);
        self
    }

    /// Enables or disables opt-in `IMPORT_OVERRIDE` priority ahead of built-in HLE exports.
    #[must_use]
    pub const fn with_allow_import_override(mut self, allow_import_override: bool) -> Self {
        self.allow_import_override = allow_import_override;
        self
    }
}

impl Default for PluginLoadConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Validated `plugins/<plugin-id>/plugin.json` manifest and resolved library candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredPlugin {
    pub dir_name: String,
    pub plugin_dir: PathBuf,
    pub library_path: PathBuf,
    pub library_bytes: u64,
    pub manifest: PluginManifest,
}

/// Reason a subdirectory or plugin manifest was rejected during discovery or loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestRejectionReason {
    SymlinkOrReparse,
    NotADirectory,
    OutsidePluginsRoot,
    MissingManifest,
    InvalidManifest(String),
    DuplicateId(String),
    DisallowedCapabilities(AlPluginCapabilities),
    MissingLibrary,
    LibraryNotRegularFile,
    EmptyLibrary,
    LibraryExceedsSizeCap { size_bytes: u64, max_bytes: u64 },
    MissingRequiredSha256,
    Sha256Mismatch(String),
    LibraryLoadFailed(String),
    MissingDescribeSymbol(String),
    DescribeFailed(i32),
    AbiValidationFailed(String),
    InitFailed(i32),
}

impl fmt::Display for ManifestRejectionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SymlinkOrReparse => f.write_str("symlink or reparse point is disallowed"),
            Self::NotADirectory => f.write_str("entry is not a directory"),
            Self::OutsidePluginsRoot => f.write_str("resolves outside plugins root"),
            Self::MissingManifest => write!(f, "missing {PLUGIN_MANIFEST_FILE_NAME}"),
            Self::InvalidManifest(msg) => write!(f, "invalid {PLUGIN_MANIFEST_FILE_NAME}: {msg}"),
            Self::DuplicateId(id) => write!(f, "duplicate plugin id `{id}`"),
            Self::DisallowedCapabilities(caps) => {
                write!(f, "disallowed capabilities ({caps})")
            }
            Self::MissingLibrary => f.write_str("declared entry_library not found"),
            Self::LibraryNotRegularFile => f.write_str("entry_library is not a regular file"),
            Self::EmptyLibrary => f.write_str("entry_library is empty (0 bytes)"),
            Self::LibraryExceedsSizeCap {
                size_bytes,
                max_bytes,
            } => write!(
                f,
                "entry_library size {size_bytes} B exceeds {max_bytes} B cap"
            ),
            Self::MissingRequiredSha256 => f.write_str("policy requires sha256 in plugin.json"),
            Self::Sha256Mismatch(msg) => write!(f, "{msg}"),
            Self::LibraryLoadFailed(msg) => write!(f, "library load failed: {msg}"),
            Self::MissingDescribeSymbol(msg) => write!(f, "missing describe symbol: {msg}"),
            Self::DescribeFailed(code) => {
                write!(f, "plugin describe entry point returned status {code}")
            }
            Self::AbiValidationFailed(msg) => write!(f, "ABI validation failed: {msg}"),
            Self::InitFailed(code) => write!(f, "plugin init returned status {code}"),
        }
    }
}

/// Record of a plugin directory entry rejected during discovery or load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedPlugin {
    pub dir_name: String,
    pub path: PathBuf,
    pub reason: ManifestRejectionReason,
}

/// Report returned by [`discover_manifests`] without loading or executing any shared library.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PluginDiscoveryReport {
    pub enabled: bool,
    pub plugins_dir: PathBuf,
    pub dir_exists: bool,
    pub discovered: Vec<DiscoveredPlugin>,
    pub skipped_disabled: Vec<PluginManifest>,
    pub rejected: Vec<RejectedPlugin>,
}

impl PluginDiscoveryReport {
    /// Formats a concise CLI listing for `--list-plugins`.
    #[must_use]
    pub fn format_listing(&self) -> String {
        if !self.enabled {
            return "Plugins: disabled by default policy (pass --enable-plugins to inspect plugins/)"
                .to_owned();
        }
        let dir_note = if self.dir_exists { "" } else { ", missing" };
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Plugin manifests: enabled (dir={}{dir_note}; {} ready, {} disabled-in-manifest, {} rejected)",
            self.plugins_dir.display(),
            self.discovered.len(),
            self.skipped_disabled.len(),
            self.rejected.len(),
        );
        for item in &self.discovered {
            let sha_note = if item.manifest.sha256.is_some() {
                "sha256=declared"
            } else {
                "sha256=none"
            };
            let _ = writeln!(
                out,
                "  [ready] id={} name=\"{}\" version={} abi=v{} caps=[{}] lib={} ({} B, {})",
                item.manifest.id,
                item.manifest.name,
                item.manifest.version,
                item.manifest.abi_version,
                item.manifest.capabilities,
                item.manifest.entry_library,
                item.library_bytes,
                sha_note,
            );
        }
        for skipped in &self.skipped_disabled {
            let _ = writeln!(
                out,
                "  [disabled] id={} name=\"{}\" version={} (enabled=false in plugin.json)",
                skipped.id, skipped.name, skipped.version
            );
        }
        for rej in &self.rejected {
            let _ = writeln!(out, "  [rejected] {}: {}", rej.dir_name, rej.reason);
        }
        out.trim_end().to_owned()
    }
}

/// Summary of a [`PluginRegistry::discover_and_load`] run.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PluginLoadReport {
    pub enabled: bool,
    pub plugins_dir: PathBuf,
    pub dir_exists: bool,
    pub skipped_disabled: Vec<PluginManifest>,
    pub rejected: Vec<RejectedPlugin>,
}

impl PluginLoadReport {
    /// Formats a combined load summary including active, disabled, and rejected plugins.
    #[must_use]
    pub fn format_summary(&self, registry: &PluginRegistry) -> String {
        if !self.enabled {
            return "Plugins: disabled by default policy (pass --enable-plugins to inspect plugins/)"
                .to_owned();
        }
        let dir_note = if self.dir_exists { "" } else { ", missing" };
        let mut out = String::new();
        let ip_count = registry.import_provider_count();
        let vfs_count = registry.vfs_overlay_count();
        let ov_count = registry.import_override_count();
        let mut extra_notes = String::new();
        if ip_count > 0 {
            let _ = write!(extra_notes, ", {ip_count} import_provider");
        }
        if vfs_count > 0 {
            let _ = write!(extra_notes, ", {vfs_count} vfs_overlay");
        }
        if ov_count > 0 {
            let mode = if registry.allow_import_override() {
                "on"
            } else {
                "off"
            };
            let _ = write!(extra_notes, ", {ov_count} import_override({mode})");
        }
        let _ = writeln!(
            out,
            "Plugins: enabled (dir={}{dir_note}; {} active, {} disabled-in-manifest, {} rejected{extra_notes})",
            self.plugins_dir.display(),
            registry.len(),
            self.skipped_disabled.len(),
            self.rejected.len(),
        );
        for info in registry.iter() {
            let _ = writeln!(
                out,
                "  [active] id={} name=\"{}\" version={} abi=v{} caps=[{}]",
                info.id,
                info.abi_info.name,
                info.abi_info.version,
                info.abi_info.abi_version,
                info.effective_capabilities(),
            );
        }
        for skipped in &self.skipped_disabled {
            let _ = writeln!(
                out,
                "  [disabled] id={} name=\"{}\" version={} (enabled=false in plugin.json)",
                skipped.id, skipped.name, skipped.version
            );
        }
        for rej in &self.rejected {
            let _ = writeln!(out, "  [rejected] {}: {}", rej.dir_name, rej.reason);
        }
        out.trim_end().to_owned()
    }
}

/// Metadata for an actively initialized and loaded C-ABI plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPluginInfo {
    pub id: String,
    pub manifest: PluginManifest,
    pub abi_info: ValidatedPluginInfo,
    pub library_path: PathBuf,
}

impl LoadedPluginInfo {
    /// Returns the intersection of manifest-declared and C-ABI-declared capabilities.
    ///
    /// A compiled plugin binary can never escalate beyond the capabilities permitted by its
    /// `plugin.json` manifest.
    #[must_use]
    pub const fn effective_capabilities(&self) -> AlPluginCapabilities {
        self.manifest
            .capabilities
            .intersection(self.abi_info.capabilities)
    }
}

/// Discovers and validates `plugins/<plugin-id>/plugin.json` entries without executing code.
///
/// When `policy.enabled` is `false`, returns immediately without touching the filesystem.
pub fn discover_manifests(
    plugins_dir: &Path,
    policy: &PluginPolicy,
) -> Result<PluginDiscoveryReport, AlError> {
    if !policy.enabled {
        return Ok(PluginDiscoveryReport {
            enabled: false,
            plugins_dir: plugins_dir.to_path_buf(),
            dir_exists: false,
            discovered: Vec::new(),
            skipped_disabled: Vec::new(),
            rejected: Vec::new(),
        });
    }

    let Some(canon_root) = validate_plugins_root(plugins_dir)? else {
        return Ok(PluginDiscoveryReport {
            enabled: true,
            plugins_dir: plugins_dir.to_path_buf(),
            dir_exists: false,
            discovered: Vec::new(),
            skipped_disabled: Vec::new(),
            rejected: Vec::new(),
        });
    };

    let mut entries: Vec<PathBuf> = fs::read_dir(plugins_dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    entries.sort();

    let mut report = PluginDiscoveryReport {
        enabled: true,
        plugins_dir: plugins_dir.to_path_buf(),
        dir_exists: true,
        discovered: Vec::new(),
        skipped_disabled: Vec::new(),
        rejected: Vec::new(),
    };
    let mut seen_ids = BTreeSet::new();

    for entry_path in entries {
        let Some(dir_name_str) = entry_path.file_name().and_then(|n| n.to_str()) else {
            report.rejected.push(RejectedPlugin {
                dir_name: "<non-utf8>".to_owned(),
                path: entry_path,
                reason: ManifestRejectionReason::InvalidManifest(
                    "plugin directory name is not valid UTF-8".to_owned(),
                ),
            });
            continue;
        };
        let dir_name = dir_name_str.to_owned();

        let meta = match fs::symlink_metadata(&entry_path) {
            Ok(m) => m,
            Err(err) => {
                report.rejected.push(RejectedPlugin {
                    dir_name,
                    path: entry_path,
                    reason: ManifestRejectionReason::InvalidManifest(err.to_string()),
                });
                continue;
            }
        };
        if is_symlink_or_reparse(&meta) {
            report.rejected.push(RejectedPlugin {
                dir_name,
                path: entry_path,
                reason: ManifestRejectionReason::SymlinkOrReparse,
            });
            continue;
        }
        if !meta.is_dir() {
            continue;
        }

        let Ok(canon_plugin_dir) = fs::canonicalize(&entry_path) else {
            report.rejected.push(RejectedPlugin {
                dir_name,
                path: entry_path,
                reason: ManifestRejectionReason::OutsidePluginsRoot,
            });
            continue;
        };
        if canon_plugin_dir.parent() != Some(canon_root.as_path()) {
            report.rejected.push(RejectedPlugin {
                dir_name,
                path: entry_path,
                reason: ManifestRejectionReason::OutsidePluginsRoot,
            });
            continue;
        }

        match inspect_plugin_subdir(
            &canon_root,
            &canon_plugin_dir,
            &entry_path,
            policy,
            &mut seen_ids,
        ) {
            SubdirInspect::Ready(item) => report.discovered.push(item),
            SubdirInspect::Disabled(manifest) => report.skipped_disabled.push(manifest),
            SubdirInspect::Rejected(reason) => report.rejected.push(RejectedPlugin {
                dir_name,
                path: entry_path,
                reason,
            }),
        }
    }

    Ok(report)
}

enum SubdirInspect {
    Ready(DiscoveredPlugin),
    Disabled(PluginManifest),
    Rejected(ManifestRejectionReason),
}

fn inspect_plugin_subdir(
    canon_root: &Path,
    canon_plugin_dir: &Path,
    plugin_dir: &Path,
    policy: &PluginPolicy,
    seen_ids: &mut BTreeSet<String>,
) -> SubdirInspect {
    let manifest_path = plugin_dir.join(PLUGIN_MANIFEST_FILE_NAME);
    let manifest_meta = match fs::symlink_metadata(&manifest_path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return SubdirInspect::Rejected(ManifestRejectionReason::MissingManifest);
        }
        Err(err) => {
            return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(
                err.to_string(),
            ));
        }
    };
    if is_symlink_or_reparse(&manifest_meta) {
        return SubdirInspect::Rejected(ManifestRejectionReason::SymlinkOrReparse);
    }
    if !manifest_meta.is_file() {
        return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(
            "plugin.json is not a regular file".to_owned(),
        ));
    }
    let Ok(canon_manifest) = fs::canonicalize(&manifest_path) else {
        return SubdirInspect::Rejected(ManifestRejectionReason::OutsidePluginsRoot);
    };
    if canon_manifest.parent() != Some(canon_plugin_dir) {
        return SubdirInspect::Rejected(ManifestRejectionReason::OutsidePluginsRoot);
    }

    if manifest_meta.len() > MAX_PLUGIN_MANIFEST_BYTES {
        return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(format!(
            "{PLUGIN_MANIFEST_FILE_NAME} exceeds {MAX_PLUGIN_MANIFEST_BYTES} byte limit ({} B)",
            manifest_meta.len()
        )));
    }

    let manifest_bytes = match fs::read(&manifest_path) {
        Ok(bytes) => bytes,
        Err(err) => {
            return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(
                redact_and_sanitize_diagnostic(&err.to_string()),
            ));
        }
    };
    if (manifest_bytes.len() as u64) > MAX_PLUGIN_MANIFEST_BYTES {
        return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(format!(
            "{PLUGIN_MANIFEST_FILE_NAME} exceeds {MAX_PLUGIN_MANIFEST_BYTES} byte limit ({} B)",
            manifest_bytes.len()
        )));
    }
    let manifest_text = match std::str::from_utf8(&manifest_bytes) {
        Ok(text) => text,
        Err(_) => {
            return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(format!(
                "{PLUGIN_MANIFEST_FILE_NAME} is not valid UTF-8"
            )));
        }
    };
    if manifest_text.starts_with('\u{FEFF}') {
        return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(format!(
            "{PLUGIN_MANIFEST_FILE_NAME} must not start with a UTF-8 BOM"
        )));
    }
    if manifest_text.trim().is_empty() {
        return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(format!(
            "{PLUGIN_MANIFEST_FILE_NAME} is empty"
        )));
    }

    let manifest = match PluginManifest::parse_str(manifest_text) {
        Ok(m) => m,
        Err(err) => {
            return SubdirInspect::Rejected(ManifestRejectionReason::InvalidManifest(
                redact_and_sanitize_diagnostic(err.message()),
            ));
        }
    };

    if !seen_ids.insert(manifest.id.clone()) {
        return SubdirInspect::Rejected(ManifestRejectionReason::DuplicateId(manifest.id));
    }

    if !manifest.enabled {
        return SubdirInspect::Disabled(manifest);
    }

    if !policy.allowed_capabilities.contains(manifest.capabilities) {
        return SubdirInspect::Rejected(ManifestRejectionReason::DisallowedCapabilities(
            manifest.capabilities,
        ));
    }

    let entry_lib_path = Path::new(&manifest.entry_library);
    if manifest.entry_library.contains('\0')
        || manifest.entry_library.contains('\\')
        || manifest.entry_library.contains('/')
        || entry_lib_path.is_absolute()
        || has_parent_dir_traversal(entry_lib_path)
        || entry_lib_path.components().any(|c| {
            matches!(
                c,
                Component::Prefix(_) | Component::RootDir | Component::ParentDir
            )
        })
    {
        return SubdirInspect::Rejected(ManifestRejectionReason::OutsidePluginsRoot);
    }

    let lib_path = plugin_dir.join(entry_lib_path);
    let lib_meta = match fs::symlink_metadata(&lib_path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return SubdirInspect::Rejected(ManifestRejectionReason::MissingLibrary);
        }
        Err(err) => {
            return SubdirInspect::Rejected(ManifestRejectionReason::LibraryLoadFailed(
                err.to_string(),
            ));
        }
    };
    if is_symlink_or_reparse(&lib_meta) {
        return SubdirInspect::Rejected(ManifestRejectionReason::SymlinkOrReparse);
    }
    if !lib_meta.is_file() {
        return SubdirInspect::Rejected(ManifestRejectionReason::LibraryNotRegularFile);
    }
    let size_bytes = lib_meta.len();
    if size_bytes == 0 {
        return SubdirInspect::Rejected(ManifestRejectionReason::EmptyLibrary);
    }
    if size_bytes > policy.max_library_bytes {
        return SubdirInspect::Rejected(ManifestRejectionReason::LibraryExceedsSizeCap {
            size_bytes,
            max_bytes: policy.max_library_bytes,
        });
    }

    let Ok(canon_lib) = fs::canonicalize(&lib_path) else {
        return SubdirInspect::Rejected(ManifestRejectionReason::OutsidePluginsRoot);
    };
    if canon_lib.parent() != Some(canon_plugin_dir) || !canon_lib.starts_with(canon_root) {
        return SubdirInspect::Rejected(ManifestRejectionReason::OutsidePluginsRoot);
    }

    if policy.require_sha256 && manifest.sha256.is_none() {
        return SubdirInspect::Rejected(ManifestRejectionReason::MissingRequiredSha256);
    }

    if let Some(ref expected_sha) = manifest.sha256 {
        match fs::read(&canon_lib) {
            Ok(bytes) => {
                if let Err(err) = verify_bytes_sha256(&bytes, expected_sha) {
                    return SubdirInspect::Rejected(ManifestRejectionReason::Sha256Mismatch(
                        err.message().to_owned(),
                    ));
                }
            }
            Err(err) => {
                return SubdirInspect::Rejected(ManifestRejectionReason::Sha256Mismatch(
                    err.to_string(),
                ));
            }
        }
    }

    let dir_name = plugin_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_owned();

    SubdirInspect::Ready(DiscoveredPlugin {
        dir_name,
        plugin_dir: canon_plugin_dir.to_path_buf(),
        library_path: canon_lib,
        library_bytes: size_bytes,
        manifest,
    })
}

/// Registry owning active dynamic plugins, shutting them down in reverse load order on `Drop`.
pub struct PluginRegistry {
    host_services: AlHostServices,
    allow_import_override: bool,
    builtin_resolver_registered: bool,
    plugins: Vec<LoadedPlugin>,
}

// SAFETY: `AlHostServices.host_version` points to a `'static` NUL-terminated C string,
// `DynamicLibrary` holds an OS module handle (`NonZeroUsize`), and C-ABI vtable callbacks
// remain valid while the `PluginRegistry` owns the mapped `DynamicLibrary` handles.
unsafe impl Send for PluginRegistry {}
unsafe impl Sync for PluginRegistry {}

impl fmt::Debug for PluginRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ids: Vec<&str> = self.plugins.iter().map(|p| p.info.id.as_str()).collect();
        f.debug_struct("PluginRegistry")
            .field("active_count", &self.plugins.len())
            .field("import_providers", &self.import_provider_count())
            .field("vfs_overlays", &self.vfs_overlay_count())
            .field("allow_import_override", &self.allow_import_override)
            .field("ids", &ids)
            .finish()
    }
}

impl PluginRegistry {
    /// Creates an empty registry with default host services.
    #[must_use]
    pub fn empty() -> Self {
        Self::with_host_services(AlHostServices::default())
    }

    /// Creates an empty registry with explicit host services.
    ///
    /// When `host_services.resolve_builtin_import` is `None`, automatically wires it to
    /// [`host_resolve_builtin_import`] so ABI v2 plugins can resolve built-in HLE exports.
    #[must_use]
    pub const fn with_host_services(mut host_services: AlHostServices) -> Self {
        if host_services.resolve_builtin_import.is_none() {
            host_services.resolve_builtin_import = Some(host_resolve_builtin_import);
        }
        Self {
            host_services,
            allow_import_override: false,
            builtin_resolver_registered: false,
            plugins: Vec::new(),
        }
    }

    fn ensure_builtin_resolver_registered(&mut self) {
        if !self.builtin_resolver_registered {
            ACTIVE_BUILTIN_RESOLVER_REGISTRIES.fetch_add(1, Ordering::AcqRel);
            self.builtin_resolver_registered = true;
        }
    }

    fn release_builtin_resolver_registration(&mut self) {
        if self.builtin_resolver_registered {
            self.builtin_resolver_registered = false;
            ACTIVE_BUILTIN_RESOLVER_REGISTRIES.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Returns whether opt-in `IMPORT_OVERRIDE` priority ahead of built-in HLE exports is enabled.
    #[must_use]
    pub const fn allow_import_override(&self) -> bool {
        self.allow_import_override
    }

    /// Enables or disables opt-in `IMPORT_OVERRIDE` priority ahead of built-in HLE exports.
    pub fn set_allow_import_override(&mut self, allow: bool) {
        self.allow_import_override = allow;
    }

    /// Builder-style setter for `allow_import_override`.
    #[must_use]
    pub const fn with_allow_import_override(mut self, allow: bool) -> Self {
        self.allow_import_override = allow;
        self
    }

    /// Discovers manifests under `plugins_dir` and loads all valid plugins when `policy.enabled`
    /// is `true`.
    ///
    /// When `policy.enabled` is `false`, returns an empty [`PluginRegistry`] immediately without
    /// touching the filesystem.
    pub fn discover_and_load(
        plugins_dir: &Path,
        policy: &PluginPolicy,
        host_services: AlHostServices,
    ) -> Result<(Self, PluginLoadReport), AlError> {
        let config = PluginLoadConfig::from_policy(policy.clone());
        Self::discover_and_load_with_config(plugins_dir, &config, host_services)
    }

    /// Discovers manifests under `plugins_dir` and loads all valid plugins using `config`.
    ///
    /// Applies `config.allow_import_override` to the resulting [`PluginRegistry`].
    pub fn discover_and_load_with_config(
        plugins_dir: &Path,
        config: &PluginLoadConfig,
        host_services: AlHostServices,
    ) -> Result<(Self, PluginLoadReport), AlError> {
        let policy = &config.policy;
        if !policy.enabled {
            return Ok((
                Self::with_host_services(host_services)
                    .with_allow_import_override(config.allow_import_override),
                PluginLoadReport {
                    enabled: false,
                    plugins_dir: plugins_dir.to_path_buf(),
                    dir_exists: false,
                    skipped_disabled: Vec::new(),
                    rejected: Vec::new(),
                },
            ));
        }

        let discovery = discover_manifests(plugins_dir, policy)?;
        let mut registry = Self::with_host_services(host_services)
            .with_allow_import_override(config.allow_import_override);
        let mut rejected = discovery.rejected;

        for item in &discovery.discovered {
            if let Err(reason) = registry.load_discovered_internal(item, policy) {
                rejected.push(RejectedPlugin {
                    dir_name: item.dir_name.clone(),
                    path: item.plugin_dir.clone(),
                    reason,
                });
            }
        }

        let report = PluginLoadReport {
            enabled: true,
            plugins_dir: discovery.plugins_dir,
            dir_exists: discovery.dir_exists,
            skipped_disabled: discovery.skipped_disabled,
            rejected,
        };
        Ok((registry, report))
    }

    /// Loads a single already-discovered plugin after checking `policy.enabled`.
    pub fn load_discovered(
        &mut self,
        item: &DiscoveredPlugin,
        policy: &PluginPolicy,
    ) -> Result<&LoadedPluginInfo, AlError> {
        if !policy.enabled {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::plugin_loader",
                "plugin loading is disabled by default policy",
            ));
        }
        self.load_discovered_internal(item, policy)
            .map_err(|reason| {
                AlError::new(
                    ErrorKind::PolicyViolation,
                    "runtime::plugin_loader",
                    reason.to_string(),
                )
            })
    }

    fn load_discovered_internal(
        &mut self,
        item: &DiscoveredPlugin,
        policy: &PluginPolicy,
    ) -> Result<&LoadedPluginInfo, ManifestRejectionReason> {
        if self.plugins.iter().any(|p| p.info.id == item.manifest.id) {
            return Err(ManifestRejectionReason::DuplicateId(
                item.manifest.id.clone(),
            ));
        }

        if !policy
            .allowed_capabilities
            .contains(item.manifest.capabilities)
        {
            return Err(ManifestRejectionReason::DisallowedCapabilities(
                item.manifest.capabilities,
            ));
        }

        // Re-verify plugin directory and library containment, non-symlink status, and size cap
        // right before reading or dlopen/LoadLibraryW so crafted DiscoveredPlugin values or
        // TOCTOU swaps are blocked.
        let dir_raw = item.plugin_dir.to_string_lossy();
        if dir_raw.trim().is_empty()
            || dir_raw.contains('\0')
            || has_parent_dir_traversal(&item.plugin_dir)
        {
            return Err(ManifestRejectionReason::OutsidePluginsRoot);
        }
        let dir_meta = match fs::symlink_metadata(&item.plugin_dir) {
            Ok(m) => m,
            Err(_) => return Err(ManifestRejectionReason::OutsidePluginsRoot),
        };
        if is_symlink_or_reparse(&dir_meta) {
            return Err(ManifestRejectionReason::SymlinkOrReparse);
        }
        if !dir_meta.is_dir() {
            return Err(ManifestRejectionReason::NotADirectory);
        }
        let lib_raw = item.library_path.to_string_lossy();
        if lib_raw.contains('\0') || has_parent_dir_traversal(&item.library_path) {
            return Err(ManifestRejectionReason::OutsidePluginsRoot);
        }
        let lib_meta = match fs::symlink_metadata(&item.library_path) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(ManifestRejectionReason::MissingLibrary);
            }
            Err(err) => {
                return Err(ManifestRejectionReason::LibraryLoadFailed(
                    redact_and_sanitize_diagnostic(&err.to_string()),
                ));
            }
        };
        if is_symlink_or_reparse(&lib_meta) {
            return Err(ManifestRejectionReason::SymlinkOrReparse);
        }
        if !lib_meta.is_file() {
            return Err(ManifestRejectionReason::LibraryNotRegularFile);
        }
        let live_size = lib_meta.len();
        if live_size == 0 {
            return Err(ManifestRejectionReason::EmptyLibrary);
        }
        if live_size > policy.max_library_bytes {
            return Err(ManifestRejectionReason::LibraryExceedsSizeCap {
                size_bytes: live_size,
                max_bytes: policy.max_library_bytes,
            });
        }
        let Ok(canon_dir) = fs::canonicalize(&item.plugin_dir) else {
            return Err(ManifestRejectionReason::OutsidePluginsRoot);
        };
        let Ok(canon_lib) = fs::canonicalize(&item.library_path) else {
            return Err(ManifestRejectionReason::OutsidePluginsRoot);
        };
        if canon_lib.parent() != Some(canon_dir.as_path()) {
            return Err(ManifestRejectionReason::OutsidePluginsRoot);
        }

        if let Some(ref expected_sha) = item.manifest.sha256 {
            let bytes = fs::read(&canon_lib)
                .map_err(|err| ManifestRejectionReason::Sha256Mismatch(err.to_string()))?;
            if (bytes.len() as u64) > policy.max_library_bytes {
                return Err(ManifestRejectionReason::LibraryExceedsSizeCap {
                    size_bytes: bytes.len() as u64,
                    max_bytes: policy.max_library_bytes,
                });
            }
            verify_bytes_sha256(&bytes, expected_sha)
                .map_err(|err| ManifestRejectionReason::Sha256Mismatch(err.message().to_owned()))?;
        } else if policy.require_sha256 {
            return Err(ManifestRejectionReason::MissingRequiredSha256);
        }

        let library = DynamicLibrary::open(&canon_lib)
            .map_err(|err| ManifestRejectionReason::LibraryLoadFailed(err.message().to_owned()))?;

        let (abi_info, raw_vtable) = match item.manifest.abi_version {
            AL_PLUGIN_ABI_V1 => {
                let describe_ptr = library.symbol(AL_PLUGIN_DESCRIBE_SYMBOL).map_err(|err| {
                    ManifestRejectionReason::MissingDescribeSymbol(err.message().to_owned())
                })?;

                // SAFETY: `AL_PLUGIN_DESCRIBE_SYMBOL` matches `AlPluginDescribeFn` per ABI v1.
                let describe_fn: AlPluginDescribeFn =
                    unsafe { std::mem::transmute_copy(&describe_ptr) };

                let mut raw_info = AlPluginInfo::zeroed();
                let mut raw_vtable_v1 = AlPluginVtable::zeroed();
                // SAFETY: `raw_info` and `raw_vtable_v1` are valid, aligned writable buffers.
                let describe_status = unsafe { describe_fn(&mut raw_info, &mut raw_vtable_v1) };
                if describe_status != 0 {
                    return Err(ManifestRejectionReason::DescribeFailed(describe_status));
                }

                // SAFETY: `library` remains mapped while reading static C strings in `raw_info`.
                let abi_info =
                    unsafe { validate_plugin_info_and_vtable(&raw_info, &raw_vtable_v1) }.map_err(
                        |err| {
                            ManifestRejectionReason::AbiValidationFailed(err.message().to_owned())
                        },
                    )?;
                (abi_info, AlPluginVtableV2::from_v1(raw_vtable_v1))
            }
            AL_PLUGIN_ABI_V2 => {
                let describe_ptr = library
                    .symbol(AL_PLUGIN_DESCRIBE_V2_SYMBOL)
                    .map_err(|err| {
                        ManifestRejectionReason::MissingDescribeSymbol(err.message().to_owned())
                    })?;

                // SAFETY: `AL_PLUGIN_DESCRIBE_V2_SYMBOL` matches `AlPluginDescribeV2Fn` per ABI v2.
                let describe_fn: AlPluginDescribeV2Fn =
                    unsafe { std::mem::transmute_copy(&describe_ptr) };

                let mut raw_info = AlPluginInfo::zeroed();
                let mut raw_vtable_v2 = AlPluginVtableV2::zeroed();
                // SAFETY: `raw_info` and `raw_vtable_v2` are valid, aligned writable buffers.
                let describe_status = unsafe { describe_fn(&mut raw_info, &mut raw_vtable_v2) };
                if describe_status != 0 {
                    return Err(ManifestRejectionReason::DescribeFailed(describe_status));
                }

                // SAFETY: `library` remains mapped while reading static C strings in `raw_info`.
                let abi_info =
                    unsafe { validate_plugin_info_and_vtable_v2(&raw_info, &raw_vtable_v2) }
                        .map_err(|err| {
                            ManifestRejectionReason::AbiValidationFailed(err.message().to_owned())
                        })?;
                if (raw_vtable_v2.struct_size as usize) < std::mem::size_of::<AlPluginVtableV2>() {
                    raw_vtable_v2.resolve_vfs_path = None;
                }
                (abi_info, raw_vtable_v2)
            }
            other => {
                return Err(ManifestRejectionReason::AbiValidationFailed(format!(
                    "unsupported manifest abi_version {other}"
                )));
            }
        };

        if !policy.allowed_capabilities.contains(abi_info.capabilities) {
            return Err(ManifestRejectionReason::DisallowedCapabilities(
                abi_info.capabilities,
            ));
        }

        self.ensure_builtin_resolver_registered();

        if let Some(init_fn) = raw_vtable.init {
            let plugin_host_services = self.host_services.with_abi_version(abi_info.abi_version);
            // SAFETY: `plugin_host_services` is an initialized `#[repr(C)]` host services struct
            // matching the plugin's validated ABI version, and `library` remains mapped throughout.
            let status = unsafe { init_fn(&plugin_host_services) };
            if status != 0 {
                if self.plugins.is_empty() {
                    self.release_builtin_resolver_registration();
                }
                return Err(ManifestRejectionReason::InitFailed(status));
            }
        }

        self.plugins.push(LoadedPlugin {
            info: LoadedPluginInfo {
                id: item.manifest.id.clone(),
                manifest: item.manifest.clone(),
                abi_info,
                library_path: item.library_path.clone(),
            },
            vtable: raw_vtable,
            initialized: true,
            library: Some(library),
        });

        Ok(&self
            .plugins
            .last()
            .expect("plugin entry was just pushed")
            .info)
    }

    /// Returns the number of currently active plugins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    /// Returns `true` when zero plugins are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// Iterates over loaded plugins in load order.
    pub fn iter(&self) -> impl Iterator<Item = &LoadedPluginInfo> {
        self.plugins.iter().map(|p| &p.info)
    }

    /// Looks up an active plugin by its manifest `id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&LoadedPluginInfo> {
        self.plugins
            .iter()
            .find(|p| p.info.id == id)
            .map(|p| &p.info)
    }

    /// Formats a concise summary of currently loaded plugins in load order.
    #[must_use]
    pub fn log_summary(&self) -> String {
        if self.plugins.is_empty() {
            return "Plugins: 0 active".to_owned();
        }
        let mut out = String::new();
        let _ = writeln!(out, "Plugins: {} active", self.plugins.len());
        for plugin in &self.plugins {
            let info = &plugin.info;
            let _ = writeln!(
                out,
                "  [active] id={} name=\"{}\" version={} abi=v{} caps=[{}]",
                info.id,
                info.abi_info.name,
                info.abi_info.version,
                info.abi_info.abi_version,
                info.effective_capabilities(),
            );
        }
        out.trim_end().to_owned()
    }

    /// Invokes optional `on_frame_end` hooks on capability-eligible loaded plugins in load order.
    ///
    /// Only plugins declaring at least one frame-lifecycle capability (`UPSCALER`, `OVERLAY`, or
    /// `TELEMETRY`) in both their manifest and C-ABI descriptor receive `on_frame_end`.
    pub fn dispatch_frame_end(&self, frame_index: u64, delta_us: u64) {
        const FRAME_END_CAPS: AlPluginCapabilities = AlPluginCapabilities::UPSCALER
            .union(AlPluginCapabilities::OVERLAY)
            .union(AlPluginCapabilities::TELEMETRY);
        for plugin in &self.plugins {
            if !plugin
                .info
                .effective_capabilities()
                .intersects(FRAME_END_CAPS)
            {
                continue;
            }
            if let Some(on_frame_end) = plugin.vtable.on_frame_end {
                // SAFETY: `plugin.library` stays mapped while `&self` is borrowed.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                    on_frame_end(frame_index, delta_us);
                }));
            }
        }
    }

    /// Invokes optional `poll_input` hooks on `INPUT`-capable loaded plugins in load order.
    ///
    /// Only plugins declaring `INPUT` in both their manifest and C-ABI descriptor are polled.
    #[must_use]
    pub fn dispatch_poll_input(&self) -> Vec<(&str, i32)> {
        let mut results = Vec::new();
        for plugin in &self.plugins {
            if !plugin
                .info
                .effective_capabilities()
                .contains(AlPluginCapabilities::INPUT)
            {
                continue;
            }
            if let Some(poll_input) = plugin.vtable.poll_input {
                // SAFETY: `plugin.library` stays mapped while `&self` is borrowed.
                if let Ok(rc) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                    poll_input()
                })) {
                    results.push((plugin.info.id.as_str(), rc));
                }
            }
        }
        results
    }

    /// Alias for [`Self::dispatch_poll_input`].
    #[must_use]
    pub fn poll_inputs(&self) -> Vec<(&str, i32)> {
        self.dispatch_poll_input()
    }

    /// Returns the number of loaded plugins that provide `IMPORT_PROVIDER` resolution.
    #[must_use]
    pub fn import_provider_count(&self) -> usize {
        self.plugins
            .iter()
            .filter(|p| {
                p.info
                    .effective_capabilities()
                    .contains(AlPluginCapabilities::IMPORT_PROVIDER)
                    && p.vtable.resolve_import.is_some()
            })
            .count()
    }

    /// Returns `true` when at least one active plugin exports a live `IMPORT_PROVIDER` hook.
    #[must_use]
    pub fn has_import_providers(&self) -> bool {
        self.import_provider_count() > 0
    }

    /// Returns the number of loaded plugins that declare both `IMPORT_PROVIDER` and
    /// `IMPORT_OVERRIDE` with a non-null `resolve_import` callback.
    #[must_use]
    pub fn import_override_count(&self) -> usize {
        self.plugins
            .iter()
            .filter(|p| {
                let caps = p.info.effective_capabilities();
                caps.contains(AlPluginCapabilities::IMPORT_PROVIDER)
                    && caps.contains(AlPluginCapabilities::IMPORT_OVERRIDE)
                    && p.vtable.resolve_import.is_some()
            })
            .count()
    }

    /// Returns `true` when `allow_import_override` is enabled and at least one active plugin
    /// provides an `IMPORT_OVERRIDE` hook.
    #[must_use]
    pub fn has_import_overrides(&self) -> bool {
        self.allow_import_override && self.import_override_count() > 0
    }

    /// Returns the number of loaded plugins that provide a live `VFS_OVERLAY` callback.
    #[must_use]
    pub fn vfs_overlay_count(&self) -> usize {
        self.plugins
            .iter()
            .filter(|p| {
                p.info
                    .effective_capabilities()
                    .contains(AlPluginCapabilities::VFS_OVERLAY)
                    && p.vtable.resolve_vfs_path.is_some()
            })
            .count()
    }

    /// Returns `true` when at least one active plugin exports a live `VFS_OVERLAY` callback.
    #[must_use]
    pub fn has_vfs_overlays(&self) -> bool {
        self.vfs_overlay_count() > 0
    }

    /// Queries enabled `VFS_OVERLAY` plugins in load order to redirect a guest path to an
    /// alternate host file path.
    ///
    /// Returns `Some((redirected_host_path, plugin_id))` from the first plugin that returns a
    /// valid non-empty UTF-8 redirect path without `..` parent traversal or NUL bytes.
    #[must_use]
    pub fn resolve_vfs_path(&self, guest_path: &str) -> Option<(PathBuf, &str)> {
        if guest_path.is_empty() || guest_path.contains('\0') {
            return None;
        }
        let guest_bytes = guest_path.as_bytes();
        let mut buf = Vec::new();
        for plugin in &self.plugins {
            if !plugin
                .info
                .effective_capabilities()
                .contains(AlPluginCapabilities::VFS_OVERLAY)
            {
                continue;
            }
            let Some(resolve_fn) = plugin.vtable.resolve_vfs_path else {
                continue;
            };
            if buf.len() < 1024 {
                buf.resize(1024, 0u8);
            }
            // SAFETY: `plugin.library` stays mapped while `&self` is borrowed; `guest_bytes`
            // and `buf` remain valid for the duration of the synchronous FFI call.
            let mut written = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                resolve_fn(
                    guest_bytes.as_ptr(),
                    guest_bytes.len(),
                    buf.as_mut_ptr(),
                    buf.len(),
                )
            }))
            .unwrap_or(0);
            if written == 0 {
                continue;
            }
            if written > buf.len() {
                if written > MAX_VFS_OVERLAY_PATH_BYTES {
                    continue;
                }
                buf.resize(written, 0u8);
                written = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                    resolve_fn(
                        guest_bytes.as_ptr(),
                        guest_bytes.len(),
                        buf.as_mut_ptr(),
                        buf.len(),
                    )
                }))
                .unwrap_or(0);
                if written == 0 || written > buf.len() {
                    continue;
                }
            }
            let Ok(raw_str) = std::str::from_utf8(&buf[..written]) else {
                continue;
            };
            let cleaned = raw_str.trim_end_matches('\0');
            if cleaned.trim().is_empty() || cleaned.contains('\0') {
                continue;
            }
            let candidate = PathBuf::from(cleaned);
            if has_parent_dir_traversal(&candidate) {
                continue;
            }
            return Some((candidate, plugin.info.id.as_str()));
        }
        None
    }

    /// Builds an `al_hle::VfsOverlayResolver` backed by this registry when at least one
    /// `VFS_OVERLAY` plugin is active, or returns `None` (zero overhead) otherwise.
    #[must_use]
    pub fn vfs_overlay_resolver(self: &std::sync::Arc<Self>) -> Option<al_hle::VfsOverlayResolver> {
        if !self.has_vfs_overlays() {
            return None;
        }
        let reg = std::sync::Arc::clone(self);
        Some(std::sync::Arc::new(move |guest_path: &str| {
            reg.resolve_vfs_path(guest_path)
                .map(|(host_path, _)| host_path)
        }))
    }

    /// Queries opt-in `IMPORT_OVERRIDE` plugins in load order for a Win64-ABI function pointer
    /// matching `(dll_name, sym_name, ordinal)` BEFORE built-in HLE exports.
    ///
    /// Strictly returns `None` when `self.allow_import_override` is `false`.
    #[must_use]
    pub fn resolve_import_override(
        &self,
        dll_name: &str,
        sym_name: Option<&str>,
        ordinal: u16,
    ) -> Option<(*const std::ffi::c_void, &str)> {
        if !self.allow_import_override {
            return None;
        }
        let dll_bytes = dll_name.as_bytes();
        let (sym_ptr, sym_len) = match sym_name {
            Some(s) if !s.is_empty() => (s.as_bytes().as_ptr(), s.len()),
            _ => (std::ptr::null(), 0usize),
        };
        for plugin in &self.plugins {
            let caps = plugin.info.effective_capabilities();
            if !caps.contains(AlPluginCapabilities::IMPORT_PROVIDER)
                || !caps.contains(AlPluginCapabilities::IMPORT_OVERRIDE)
            {
                continue;
            }
            let Some(resolve_fn) = plugin.vtable.resolve_import else {
                continue;
            };
            // SAFETY: `plugin.library` stays mapped while `&self` is borrowed; `dll_bytes` and
            // `sym_ptr` remain valid for the duration of the synchronous FFI call.
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                resolve_fn(
                    dll_bytes.as_ptr(),
                    dll_bytes.len(),
                    sym_ptr,
                    sym_len,
                    ordinal,
                )
            }));
            if let Ok(ptr) = res {
                if !ptr.is_null() {
                    return Some((ptr, plugin.info.id.as_str()));
                }
            }
        }
        None
    }

    /// Queries enabled `IMPORT_PROVIDER` plugins in load order for a Win64-ABI function pointer
    /// matching `(dll_name, sym_name, ordinal)`.
    ///
    /// When resolving by ordinal only, pass `sym_name = None` (`sym_len = 0`) and `ordinal != 0`.
    /// Returns `Some((fn_ptr, plugin_id))` from the first plugin that returns a non-null pointer.
    #[must_use]
    pub fn resolve_import(
        &self,
        dll_name: &str,
        sym_name: Option<&str>,
        ordinal: u16,
    ) -> Option<(*const std::ffi::c_void, &str)> {
        let dll_bytes = dll_name.as_bytes();
        let (sym_ptr, sym_len) = match sym_name {
            Some(s) if !s.is_empty() => (s.as_bytes().as_ptr(), s.len()),
            _ => (std::ptr::null(), 0usize),
        };
        for plugin in &self.plugins {
            if !plugin
                .info
                .effective_capabilities()
                .contains(AlPluginCapabilities::IMPORT_PROVIDER)
            {
                continue;
            }
            let Some(resolve_fn) = plugin.vtable.resolve_import else {
                continue;
            };
            // SAFETY: `plugin.library` stays mapped while `&self` is borrowed; `dll_bytes` and
            // `sym_ptr` remain valid for the duration of the synchronous FFI call.
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                resolve_fn(
                    dll_bytes.as_ptr(),
                    dll_bytes.len(),
                    sym_ptr,
                    sym_len,
                    ordinal,
                )
            }));
            if let Ok(ptr) = res {
                if !ptr.is_null() {
                    return Some((ptr, plugin.info.id.as_str()));
                }
            }
        }
        None
    }

    /// Invokes optional ABI v2 `on_guest_start` hooks in load order before guest entry.
    ///
    /// Only plugins declaring `IMPORT_PROVIDER` or `RUNTIME_EXT` in both their manifest and
    /// C-ABI descriptor receive `on_guest_start`.
    #[must_use]
    pub fn dispatch_guest_start(&self, image_base: u64, image_size: u64) -> Vec<(&str, i32)> {
        const GUEST_LIFECYCLE_CAPS: AlPluginCapabilities = AlPluginCapabilities::IMPORT_PROVIDER
            .union(AlPluginCapabilities::RUNTIME_EXT)
            .union(AlPluginCapabilities::VFS_OVERLAY)
            .union(AlPluginCapabilities::IMPORT_OVERRIDE);
        let mut results = Vec::new();
        for plugin in &self.plugins {
            if !plugin
                .info
                .effective_capabilities()
                .intersects(GUEST_LIFECYCLE_CAPS)
            {
                continue;
            }
            let Some(on_guest_start) = plugin.vtable.on_guest_start else {
                continue;
            };
            // SAFETY: `plugin.library` stays mapped while `&self` is borrowed.
            let rc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                on_guest_start(image_base, image_size)
            }))
            .unwrap_or(-1);
            results.push((plugin.info.id.as_str(), rc));
        }
        results
    }

    /// Invokes optional ABI v2 `on_guest_exit` hooks in reverse load order when guest execution
    /// finishes.
    pub fn dispatch_guest_exit(&self, exit_code: i32) {
        const GUEST_LIFECYCLE_CAPS: AlPluginCapabilities = AlPluginCapabilities::IMPORT_PROVIDER
            .union(AlPluginCapabilities::RUNTIME_EXT)
            .union(AlPluginCapabilities::VFS_OVERLAY)
            .union(AlPluginCapabilities::IMPORT_OVERRIDE);
        for plugin in self.plugins.iter().rev() {
            if !plugin
                .info
                .effective_capabilities()
                .intersects(GUEST_LIFECYCLE_CAPS)
            {
                continue;
            }
            let Some(on_guest_exit) = plugin.vtable.on_guest_exit else {
                continue;
            };
            // SAFETY: `plugin.library` stays mapped while `&self` is borrowed.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                on_guest_exit(exit_code);
            }));
        }
    }

    /// Shuts down and unloads a single plugin by `id`, returning `true` if found.
    pub fn unload(&mut self, id: &str) -> bool {
        let Some(pos) = self.plugins.iter().position(|p| p.info.id == id) else {
            return false;
        };
        let mut plugin = self.plugins.remove(pos);
        plugin.shutdown_and_unload();
        if self.plugins.is_empty() {
            self.release_builtin_resolver_registration();
        }
        true
    }

    /// Shuts down and unloads all active plugins in reverse load order.
    pub fn shutdown_all(&mut self) {
        while let Some(mut plugin) = self.plugins.pop() {
            plugin.shutdown_and_unload();
        }
        self.release_builtin_resolver_registration();
    }
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::empty()
    }
}

impl Drop for PluginRegistry {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

struct LoadedPlugin {
    info: LoadedPluginInfo,
    vtable: AlPluginVtableV2,
    initialized: bool,
    library: Option<DynamicLibrary>,
}

impl LoadedPlugin {
    fn shutdown_and_unload(&mut self) {
        if self.initialized {
            self.initialized = false;
            if let Some(shutdown_fn) = self.vtable.shutdown {
                // SAFETY: `self.library` remains mapped until after `shutdown_fn` returns.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                    shutdown_fn();
                }));
            }
        }
        self.library = None;
    }
}

impl Drop for LoadedPlugin {
    fn drop(&mut self) {
        self.shutdown_and_unload();
    }
}

struct DynamicLibrary {
    handle: NonZeroUsize,
}

impl DynamicLibrary {
    #[cfg(windows)]
    fn open(canon_path: &Path) -> Result<Self, AlError> {
        use std::os::windows::ffi::OsStrExt as _;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut std::ffi::c_void;
        }

        let loader_path = strip_windows_verbatim_prefix(canon_path);
        let wide: Vec<u16> = loader_path.as_os_str().encode_wide().chain([0]).collect();

        // SAFETY: `wide` is a valid NUL-terminated UTF-16 canonical absolute path.
        let ptr = unsafe { LoadLibraryW(wide.as_ptr()) };
        let Some(handle) = NonZeroUsize::new(ptr as usize) else {
            let err = std::io::Error::last_os_error();
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::plugin_loader",
                format!("LoadLibraryW('{}') failed: {err}", loader_path.display()),
            ));
        };
        Ok(Self { handle })
    }

    #[cfg(unix)]
    fn open(canon_path: &Path) -> Result<Self, AlError> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;

        const RTLD_NOW: std::ffi::c_int = 2;

        #[cfg_attr(target_os = "linux", link(name = "dl"))]
        extern "C" {
            fn dlopen(
                filename: *const std::ffi::c_char,
                flags: std::ffi::c_int,
            ) -> *mut std::ffi::c_void;
            fn dlerror() -> *const std::ffi::c_char;
        }

        let c_path = CString::new(canon_path.as_os_str().as_bytes()).map_err(|_| {
            AlError::invalid_input(
                "runtime::plugin_loader",
                "plugin path contains interior NUL byte",
            )
        })?;

        // SAFETY: `c_path` is NUL-terminated; `RTLD_NOW` resolves eagerly (`RTLD_LOCAL` default).
        let ptr = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        let Some(handle) = NonZeroUsize::new(ptr as usize) else {
            // SAFETY: `dlerror()` returns null or a valid static/TLS NUL-terminated error string.
            let msg = unsafe {
                let err_ptr = dlerror();
                if err_ptr.is_null() {
                    "unknown dlopen error".to_owned()
                } else {
                    CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                }
            };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::plugin_loader",
                format!("dlopen('{}') failed: {msg}", canon_path.display()),
            ));
        };
        Ok(Self { handle })
    }

    #[cfg(windows)]
    fn symbol(&self, symbol: &CStr) -> Result<*const std::ffi::c_void, AlError> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(
                h_module: *mut std::ffi::c_void,
                lp_proc_name: *const u8,
            ) -> *const std::ffi::c_void;
        }

        // SAFETY: `self.handle` is a live `HMODULE` and `symbol` is NUL-terminated ASCII.
        let ptr = unsafe {
            GetProcAddress(
                self.handle.get() as *mut std::ffi::c_void,
                symbol.as_ptr().cast(),
            )
        };
        if ptr.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "runtime::plugin_loader",
                format!("missing required symbol {:?}: {err}", symbol),
            ));
        }
        Ok(ptr)
    }

    #[cfg(unix)]
    fn symbol(&self, symbol: &CStr) -> Result<*const std::ffi::c_void, AlError> {
        #[cfg_attr(target_os = "linux", link(name = "dl"))]
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
            fn dlerror() -> *const std::ffi::c_char;
        }

        // SAFETY: `dlerror` clears any prior error string.
        unsafe {
            let _ = dlerror();
        }
        // SAFETY: `self.handle` is a live `dlopen` handle and `symbol` is a valid C string.
        let ptr = unsafe { dlsym(self.handle.get() as *mut std::ffi::c_void, symbol.as_ptr()) };
        if ptr.is_null() {
            // SAFETY: `dlerror()` returns null or a valid C string.
            let msg = unsafe {
                let err_ptr = dlerror();
                if err_ptr.is_null() {
                    "symbol resolved to null".to_owned()
                } else {
                    CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                }
            };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "runtime::plugin_loader",
                format!("missing required symbol {:?}: {msg}", symbol),
            ));
        }
        Ok(ptr.cast_const())
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn FreeLibrary(h_lib_module: *mut std::ffi::c_void) -> i32;
            }
            // SAFETY: `self.handle` was returned by `LoadLibraryW` and is released once on drop.
            unsafe {
                let _ = FreeLibrary(self.handle.get() as *mut std::ffi::c_void);
            }
        }
        #[cfg(unix)]
        {
            #[cfg_attr(target_os = "linux", link(name = "dl"))]
            extern "C" {
                fn dlclose(handle: *mut std::ffi::c_void) -> std::ffi::c_int;
            }
            // SAFETY: `self.handle` was returned by `dlopen` and is released once on drop.
            unsafe {
                let _ = dlclose(self.handle.get() as *mut std::ffi::c_void);
            }
        }
    }
}

#[cfg(windows)]
fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.as_os_str().to_string_lossy();
    if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{unc}"));
    }
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

fn has_parent_dir_traversal(path: &Path) -> bool {
    path.components().any(|component| {
        matches!(component, Component::ParentDir)
            || matches!(component, Component::Normal(seg) if seg == "..")
    })
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

fn validate_plugins_root(plugins_dir: &Path) -> Result<Option<PathBuf>, AlError> {
    let raw = plugins_dir.to_string_lossy();
    if raw.trim().is_empty() {
        return Err(AlError::invalid_input(
            "runtime::plugin_loader",
            "plugins directory path must not be empty",
        ));
    }
    if raw.contains('\0') {
        return Err(AlError::invalid_input(
            "runtime::plugin_loader",
            "plugins directory path contains an invalid NUL byte",
        ));
    }
    if has_parent_dir_traversal(plugins_dir) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "runtime::plugin_loader",
            "plugins directory path contains '..' traversal",
        ));
    }

    let meta = match fs::symlink_metadata(plugins_dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };

    if is_symlink_or_reparse(&meta) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "runtime::plugin_loader",
            format!(
                "plugins directory '{}' must not be a symlink or reparse point",
                redact_and_sanitize_diagnostic(&plugins_dir.display().to_string())
            ),
        ));
    }
    if !meta.is_dir() {
        return Err(AlError::invalid_input(
            "runtime::plugin_loader",
            format!(
                "plugins path '{}' is not a directory",
                redact_and_sanitize_diagnostic(&plugins_dir.display().to_string())
            ),
        ));
    }

    Ok(Some(fs::canonicalize(plugins_dir)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::hash::sha256_hex;
    use al_core::plugin_abi::{AL_LOG_INFO, AL_PLUGIN_ABI_VERSION, AL_PLUGIN_MAGIC};
    use std::ffi::c_char;
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "al_runtime_plugin_loader_{tag}_{}_{}",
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

    fn lib_filename(stem: &str) -> String {
        if cfg!(windows) {
            format!("{stem}.dll")
        } else {
            format!("lib{stem}.so")
        }
    }

    fn rustc_program() -> String {
        if let Some(rustc) = std::env::var_os("RUSTC") {
            return rustc.to_string_lossy().into_owned();
        }
        "rustc".to_owned()
    }

    fn compile_test_cdylib(
        out_dir: &Path,
        stem: &str,
        tag: &str,
        poll_rc: i32,
        capabilities: u32,
    ) -> PathBuf {
        let src_path = out_dir.join(format!("{stem}_src.rs"));
        let lib_path = out_dir.join(lib_filename(stem));
        let src = format!(
            r#"
#![allow(improper_ctypes_definitions)]
use std::ffi::c_char;
use std::sync::atomic::{{AtomicPtr, Ordering}};

type LogFn = unsafe extern "C" fn(level: u32, msg: *const c_char);

#[repr(C)]
pub struct AlHostServices {{
    pub abi_version: u32,
    pub struct_size: u32,
    pub host_version: *const c_char,
    pub log_fn: Option<LogFn>,
    pub reserved: [usize; 4],
}}

#[repr(C)]
pub struct AlPluginInfo {{
    pub abi_version: u32,
    pub magic: u32,
    pub struct_size: u32,
    pub capabilities: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub author: *const c_char,
    pub license: *const c_char,
}}

#[repr(C)]
pub struct AlPluginVtable {{
    pub struct_size: u32,
    pub init: Option<unsafe extern "C" fn(*const AlHostServices) -> i32>,
    pub shutdown: Option<unsafe extern "C" fn()>,
    pub on_frame_end: Option<unsafe extern "C" fn(u64, u64)>,
    pub poll_input: Option<unsafe extern "C" fn() -> i32>,
}}

static LOG_PTR: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

unsafe fn emit_log(msg: &CStrLiteral) {{
    let raw = LOG_PTR.load(Ordering::SeqCst);
    if !raw.is_null() {{
        let f: LogFn = unsafe {{ std::mem::transmute(raw) }};
        unsafe {{ f({AL_LOG_INFO}, msg.as_ptr()) }};
    }}
}}

struct CStrLiteral(&'static [u8]);
impl CStrLiteral {{
    const fn as_ptr(&self) -> *const c_char {{
        self.0.as_ptr().cast()
    }}
}}

const INIT_MSG: CStrLiteral = CStrLiteral(b"init:{tag}\0");
const FRAME_MSG: CStrLiteral = CStrLiteral(b"frame_end:{tag}\0");
const INPUT_MSG: CStrLiteral = CStrLiteral(b"poll_input:{tag}\0");
const SHUTDOWN_MSG: CStrLiteral = CStrLiteral(b"shutdown:{tag}\0");

unsafe extern "C" fn plugin_init(host: *const AlHostServices) -> i32 {{
    if host.is_null() {{
        return -1;
    }}
    let host_ref = unsafe {{ &*host }};
    if host_ref.abi_version != {AL_PLUGIN_ABI_VERSION} {{
        return -2;
    }}
    if let Some(log_fn) = host_ref.log_fn {{
        LOG_PTR.store(log_fn as *mut (), Ordering::SeqCst);
    }}
    unsafe {{ emit_log(&INIT_MSG) }};
    0
}}

unsafe extern "C" fn plugin_shutdown() {{
    unsafe {{ emit_log(&SHUTDOWN_MSG) }};
}}

unsafe extern "C" fn plugin_on_frame_end(_frame: u64, _delta_us: u64) {{
    unsafe {{ emit_log(&FRAME_MSG) }};
}}

unsafe extern "C" fn plugin_poll_input() -> i32 {{
    unsafe {{ emit_log(&INPUT_MSG) }};
    {poll_rc}
}}

#[no_mangle]
pub unsafe extern "C" fn al_plugin_describe_v1(
    out_info: *mut AlPluginInfo,
    out_vtable: *mut AlPluginVtable,
) -> i32 {{
    if out_info.is_null() || out_vtable.is_null() {{
        return -1;
    }}
    unsafe {{
        *out_info = AlPluginInfo {{
            abi_version: {AL_PLUGIN_ABI_VERSION},
            magic: {AL_PLUGIN_MAGIC},
            struct_size: std::mem::size_of::<AlPluginInfo>() as u32,
            capabilities: {capabilities},
            name: b"Test Plugin {tag}\0".as_ptr().cast(),
            version: b"1.0.0\0".as_ptr().cast(),
            author: b"AnotherLayer Test\0".as_ptr().cast(),
            license: b"MIT\0".as_ptr().cast(),
        }};
        *out_vtable = AlPluginVtable {{
            struct_size: std::mem::size_of::<AlPluginVtable>() as u32,
            init: Some(plugin_init),
            shutdown: Some(plugin_shutdown),
            on_frame_end: Some(plugin_on_frame_end),
            poll_input: Some(plugin_poll_input),
        }};
    }}
    0
}}
"#
        );
        fs::write(&src_path, src).expect("write test plugin source");
        let output = Command::new(rustc_program())
            .arg("--edition")
            .arg("2021")
            .arg("--crate-type")
            .arg("cdylib")
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&lib_path)
            .output()
            .expect("invoke rustc for test cdylib");
        assert!(
            output.status.success(),
            "rustc failed compiling test cdylib:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let _ = fs::remove_file(&src_path);
        lib_path
    }

    static LOG_EVENTS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    static TEST_LOG_GUARD: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn capture_log(_level: u32, message_utf8: *const c_char) {
        if message_utf8.is_null() {
            return;
        }
        // SAFETY: Test plugin passes NUL-terminated static UTF-8 messages.
        let msg = unsafe { CStr::from_ptr(message_utf8) }
            .to_string_lossy()
            .into_owned();
        if let Ok(mut guard) = LOG_EVENTS.get_or_init(|| Mutex::new(Vec::new())).lock() {
            guard.push(msg);
        }
    }

    fn take_logs() -> Vec<String> {
        let mut guard = LOG_EVENTS
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .expect("lock log events");
        std::mem::take(&mut *guard)
    }

    #[test]
    fn disabled_by_default_never_loads_even_when_valid_plugin_exists() {
        let _lock = TEST_LOG_GUARD.lock().expect("lock test logs");
        take_logs();

        let root = TempDir::new("disabled_noop");
        let plugin_dir = root.path().join("alpha");
        fs::create_dir_all(&plugin_dir).unwrap();
        let lib_path = compile_test_cdylib(&plugin_dir, "alpha_plug", "alpha", 7, 0b1111);
        let sha = sha256_hex(&fs::read(&lib_path).unwrap());
        let manifest = format!(
            r#"{{
                "id": "alpha",
                "name": "Alpha Plugin",
                "version": "1.0.0",
                "abi_version": 1,
                "entry_library": "{}",
                "capabilities": ["upscaler", "telemetry"],
                "sha256": "{sha}"
            }}"#,
            lib_filename("alpha_plug")
        );
        fs::write(plugin_dir.join(PLUGIN_MANIFEST_FILE_NAME), manifest).unwrap();

        // Disabled policy (default) must return an empty registry and never call init.
        let host_services = AlHostServices::new(c"0.1.0", Some(capture_log));
        let (reg, report) =
            PluginRegistry::discover_and_load(root.path(), &PluginPolicy::default(), host_services)
                .expect("disabled discovery returns cleanly");
        assert!(!report.enabled);
        assert!(reg.is_empty());
        assert!(
            take_logs().is_empty(),
            "disabled policy must not execute plugin init"
        );

        // Discovery also stays off when disabled.
        let scan = discover_manifests(root.path(), &PluginPolicy::disabled()).unwrap();
        assert!(!scan.enabled);
        assert!(scan.discovered.is_empty());
        assert!(scan.format_listing().contains("disabled"));
    }

    #[test]
    fn discovers_rejects_bad_manifests_and_sha256_mismatch() {
        let root = TempDir::new("discovery_rejections");

        // 1. Valid plugin A (with sha256).
        let dir_a = root.path().join("01-good");
        fs::create_dir_all(&dir_a).unwrap();
        let lib_a = dir_a.join(lib_filename("good"));
        fs::write(&lib_a, b"fake-lib-a").unwrap();
        let sha_a = sha256_hex(b"fake-lib-a");
        fs::write(
            dir_a.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"good-a","name":"Good A","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["overlay"],"sha256":"{sha_a}"}}"#,
                lib_filename("good")
            ),
        )
        .unwrap();

        // 2. Duplicate ID plugin B.
        let dir_b = root.path().join("02-dup");
        fs::create_dir_all(&dir_b).unwrap();
        fs::write(dir_b.join(lib_filename("dup")), b"fake-lib-b").unwrap();
        fs::write(
            dir_b.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"good-a","name":"Dup","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["overlay"]}}"#,
                lib_filename("dup")
            ),
        )
        .unwrap();

        // 3. SHA-256 mismatch plugin C.
        let dir_c = root.path().join("03-badsha");
        fs::create_dir_all(&dir_c).unwrap();
        fs::write(dir_c.join(lib_filename("badsha")), b"tampered").unwrap();
        fs::write(
            dir_c.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"bad-sha","name":"BadSHA","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["input"],"sha256":"{}"}}"#,
                lib_filename("badsha"),
                "0".repeat(64)
            ),
        )
        .unwrap();

        // 4. Disabled-in-manifest plugin D.
        let dir_d = root.path().join("04-disabled");
        fs::create_dir_all(&dir_d).unwrap();
        fs::write(
            dir_d.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"off-d","name":"Off D","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["telemetry"],"enabled":false}}"#,
                lib_filename("off")
            ),
        )
        .unwrap();

        let report = discover_manifests(root.path(), &PluginPolicy::opt_in_default()).unwrap();
        assert!(report.enabled);
        assert!(report.dir_exists);
        assert_eq!(report.discovered.len(), 1);
        assert_eq!(report.discovered[0].manifest.id, "good-a");
        assert_eq!(report.skipped_disabled.len(), 1);
        assert_eq!(report.skipped_disabled[0].id, "off-d");
        assert_eq!(report.rejected.len(), 2);
        assert!(matches!(
            report.rejected[0].reason,
            ManifestRejectionReason::DuplicateId(_)
        ));
        assert!(matches!(
            report.rejected[1].reason,
            ManifestRejectionReason::Sha256Mismatch(_)
        ));
    }

    #[test]
    fn loads_compiled_cdylibs_invokes_hooks_and_shuts_down_in_reverse_order() {
        let _lock = TEST_LOG_GUARD.lock().expect("lock test logs");
        take_logs();

        let root = TempDir::new("live_cdylib");

        let dir_1 = root.path().join("01-first");
        fs::create_dir_all(&dir_1).unwrap();
        let lib_1 = compile_test_cdylib(&dir_1, "first_plug", "first", 11, 0b1111);
        let sha_1 = sha256_hex(&fs::read(&lib_1).unwrap());
        fs::write(
            dir_1.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"first","name":"First","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["upscaler","overlay","input","telemetry"],"sha256":"{sha_1}"}}"#,
                lib_filename("first_plug")
            ),
        )
        .unwrap();

        let dir_2 = root.path().join("02-second");
        fs::create_dir_all(&dir_2).unwrap();
        let lib_2 = compile_test_cdylib(&dir_2, "second_plug", "second", 22, 0b1111);
        let sha_2 = sha256_hex(&fs::read(&lib_2).unwrap());
        fs::write(
            dir_2.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"second","name":"Second","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["telemetry"],"sha256":"{sha_2}"}}"#,
                lib_filename("second_plug")
            ),
        )
        .unwrap();

        let host_services = AlHostServices::new(c"0.1.0", Some(capture_log));
        let policy = PluginPolicy::opt_in_default().with_require_sha256(true);
        let (registry, report) =
            PluginRegistry::discover_and_load(root.path(), &policy, host_services)
                .expect("opt-in load succeeds");
        assert!(
            report.rejected.is_empty(),
            "unexpected rejections: {:?}",
            report.rejected
        );
        assert_eq!(registry.len(), 2);
        assert!(registry.get("first").is_some());
        assert!(registry.get("second").is_some());

        let summary = registry.log_summary();
        assert!(summary.contains("Plugins: 2 active"));
        assert!(summary.contains("id=first"));
        assert!(summary.contains("id=second"));

        registry.dispatch_frame_end(42, 16_667);
        // `second` only declares `telemetry` in plugin.json, so `dispatch_poll_input` filters it out
        // even though its compiled binary returned `0b1111` in AlPluginInfo.capabilities.
        let inputs = registry.dispatch_poll_input();
        assert_eq!(inputs, vec![("first", 11)]);
        assert_eq!(registry.poll_inputs(), vec![("first", 11)]);

        drop(registry);

        let logs = take_logs();
        assert_eq!(
            logs,
            vec![
                "init:first",
                "init:second",
                "frame_end:first",
                "frame_end:second",
                "poll_input:first",
                "poll_input:first",
                "shutdown:second",
                "shutdown:first",
            ]
        );

        // On Windows, proving the DLL file can be removed confirms FreeLibrary unmapped it.
        fs::remove_file(&lib_1).expect("FreeLibrary/dlclose released first library");
        fs::remove_file(&lib_2).expect("FreeLibrary/dlclose released second library");
    }

    #[test]
    fn rejects_symlink_or_junction_escape_dirs() {
        let sandbox = TempDir::new("symlink_escape");
        let plugins_root = sandbox.path().join("plugins");
        let outside = sandbox.path().join("outside");
        fs::create_dir_all(&plugins_root).unwrap();
        fs::create_dir_all(&outside).unwrap();

        fs::write(outside.join(lib_filename("escaped")), b"escaped").unwrap();
        fs::write(
            outside.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"escaped","name":"Escaped","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["overlay"]}}"#,
                lib_filename("escaped")
            ),
        )
        .unwrap();

        let escape_link = plugins_root.join("escaped");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, &escape_link).expect("create unix symlink");
        }
        #[cfg(windows)]
        {
            let status = Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &escape_link.to_string_lossy(),
                    &outside.to_string_lossy(),
                ])
                .status()
                .expect("invoke mklink /J");
            assert!(status.success(), "mklink /J failed");
        }

        let report = discover_manifests(&plugins_root, &PluginPolicy::opt_in_default()).unwrap();
        assert!(report.discovered.is_empty());
        assert_eq!(report.rejected.len(), 1);
        assert_eq!(
            report.rejected[0].reason,
            ManifestRejectionReason::SymlinkOrReparse
        );
    }

    #[test]
    fn capability_filtering_gates_frame_end_and_poll_input_and_formats_log_summary() {
        let _lock = TEST_LOG_GUARD.lock().expect("lock test logs");
        take_logs();

        let empty = PluginRegistry::empty();
        assert_eq!(empty.log_summary(), "Plugins: 0 active");

        let root = TempDir::new("cap_filtering");

        // Plugin 1: input-only in both manifest and C-ABI (must receive poll_input, NOT on_frame_end).
        let dir_in = root.path().join("01-input");
        fs::create_dir_all(&dir_in).unwrap();
        let lib_in = compile_test_cdylib(
            &dir_in,
            "in_plug",
            "in_only",
            99,
            AlPluginCapabilities::INPUT.bits(),
        );
        let sha_in = sha256_hex(&fs::read(&lib_in).unwrap());
        fs::write(
            dir_in.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"in-only","name":"Input Only","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["input"],"sha256":"{sha_in}"}}"#,
                lib_filename("in_plug")
            ),
        )
        .unwrap();

        // Plugin 2: telemetry-only in both manifest and C-ABI (must receive on_frame_end, NOT poll_input).
        let dir_tel = root.path().join("02-telemetry");
        fs::create_dir_all(&dir_tel).unwrap();
        let lib_tel = compile_test_cdylib(
            &dir_tel,
            "tel_plug",
            "tel_only",
            77,
            AlPluginCapabilities::TELEMETRY.bits(),
        );
        let sha_tel = sha256_hex(&fs::read(&lib_tel).unwrap());
        fs::write(
            dir_tel.join(PLUGIN_MANIFEST_FILE_NAME),
            format!(
                r#"{{"id":"tel-only","name":"Telemetry Only","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["telemetry"],"sha256":"{sha_tel}"}}"#,
                lib_filename("tel_plug")
            ),
        )
        .unwrap();

        let host_services = AlHostServices::new(c"0.1.0", Some(capture_log));
        let (registry, report) = PluginRegistry::discover_and_load(
            root.path(),
            &PluginPolicy::opt_in_default(),
            host_services,
        )
        .unwrap();
        assert!(report.rejected.is_empty());
        assert_eq!(registry.len(), 2);

        let full_summary = report.format_summary(&registry);
        assert!(full_summary.contains("2 active, 0 disabled-in-manifest, 0 rejected"));
        assert!(full_summary.contains("id=in-only"));
        assert!(full_summary.contains("id=tel-only"));

        registry.dispatch_frame_end(1, 16_000);
        assert_eq!(registry.dispatch_poll_input(), vec![("in-only", 99)]);
        drop(registry);

        let logs = take_logs();
        assert_eq!(
            logs,
            vec![
                "init:in_only",
                "init:tel_only",
                "frame_end:tel_only",
                "poll_input:in_only",
                "shutdown:tel_only",
                "shutdown:in_only",
            ]
        );
    }
}
