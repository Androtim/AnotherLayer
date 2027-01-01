//! Opt-in C-ABI plugin contract, safe directory discovery, and lifecycle registry.
//!
//! All plugin loading is disabled by default via [`PluginPolicy::disabled`].
//! When explicitly opted in, out-of-tree modules communicate across a strict
//! `#[repr(C)]` boundary ([`PluginDescriptor`] and [`PluginHostApi`]) and
//! declare their license metadata in [`PluginDescriptor::license`].

use crate::{AlError, ErrorKind};
use std::ffi::CStr;
use std::fmt;
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::num::NonZeroUsize;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};
use std::path::{Component, Path, PathBuf};
use std::ptr;

/// Current major plugin ABI version.
pub const AL_PLUGIN_ABI_V1: u32 = 1;

/// Magic header (`"ALPG"`) required on every [`PluginDescriptor`].
pub const AL_PLUGIN_MAGIC: u32 = 0x414C_5047;

/// Maximum byte length of [`PluginDescriptor::name`].
pub const AL_PLUGIN_NAME_MAX: usize = 64;

/// Maximum byte length of [`PluginDescriptor::version`].
pub const AL_PLUGIN_VERSION_MAX: usize = 32;

/// Maximum byte length of [`PluginDescriptor::license`].
pub const AL_PLUGIN_LICENSE_MAX: usize = 32;

/// Default maximum size (64 MiB) accepted for a single plugin binary.
pub const DEFAULT_MAX_PLUGIN_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Exported entry symbol resolved from dynamic plugin libraries.
pub const AL_PLUGIN_ENTRY_SYMBOL_NAME: &str = "al_plugin_descriptor_v1";

/// Null-terminated entry symbol name passed to `GetProcAddress` / `dlsym`.
pub const AL_PLUGIN_ENTRY_SYMBOL: &CStr = c"al_plugin_descriptor_v1";

/// Expected shared-library filename extension on the host platform.
pub const NATIVE_PLUGIN_EXTENSION: &str = if cfg!(windows) { "dll" } else { "so" };

/// Log severity level for error messages sent to [`PluginHostApi::log_fn`].
pub const PLUGIN_LOG_ERROR: u32 = 1;
/// Log severity level for warning messages sent to [`PluginHostApi::log_fn`].
pub const PLUGIN_LOG_WARN: u32 = 2;
/// Log severity level for informational messages sent to [`PluginHostApi::log_fn`].
pub const PLUGIN_LOG_INFO: u32 = 3;
/// Log severity level for debug messages sent to [`PluginHostApi::log_fn`].
pub const PLUGIN_LOG_DEBUG: u32 = 4;

/// Host-provided logging callback invoked by plugins through [`PluginHostApi`].
pub type PluginLogFn =
    unsafe extern "C" fn(level: u32, message_utf8: *const u8, message_len: usize);

/// Plugin initialization callback invoked after descriptor validation succeeds.
///
/// Must return `0` on success; any non-zero status rejects registration.
pub type PluginInitFn = unsafe extern "C" fn(host: *const PluginHostApi) -> i32;

/// Plugin teardown callback invoked before unloading the plugin module.
pub type PluginShutdownFn = unsafe extern "C" fn();

/// Entry point exported by a dynamic plugin returning its static [`PluginDescriptor`].
pub type PluginEntryFn = unsafe extern "C" fn() -> *const PluginDescriptor;

/// Default no-op host log handler used when callers do not supply a custom callback.
///
/// # Safety
///
/// `_message_utf8` may be null or dangling because this handler ignores all arguments.
pub unsafe extern "C" fn noop_host_log(_level: u32, _message_utf8: *const u8, _message_len: usize) {
}

/// Bitflags describing the subsystem capabilities declared by a plugin.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PluginCapability(u32);

impl PluginCapability {
    /// Empty capability mask.
    pub const EMPTY: Self = Self(0);
    /// Image upscaling / post-process pass capability.
    pub const UPSCALER: Self = Self(1 << 0);
    /// On-screen diagnostic or HUD overlay capability.
    pub const OVERLAY: Self = Self(1 << 1);
    /// Controller / input device mapping capability.
    pub const INPUT: Self = Self(1 << 2);
    /// Runtime telemetry / diagnostics sink capability.
    pub const DIAGNOSTICS: Self = Self(1 << 3);
    /// Bitwise union of all known ABI v1 capabilities.
    pub const ALL: Self =
        Self(Self::UPSCALER.0 | Self::OVERLAY.0 | Self::INPUT.0 | Self::DIAGNOSTICS.0);

    /// Converts raw bits to [`PluginCapability`], returning `None` if unknown bits are set.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::ALL.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Converts raw bits to [`PluginCapability`], clearing any unknown bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns the underlying raw `u32` bitmask.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no capability bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when any bit in `other` is set in `self`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the bitwise union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the bitwise intersection of `self` and `other`.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns the known capability bits not set in `self`.
    #[must_use]
    pub const fn complement(self) -> Self {
        Self(Self::ALL.0 & !self.0)
    }
}

impl BitOr for PluginCapability {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for PluginCapability {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for PluginCapability {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for PluginCapability {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for PluginCapability {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for PluginCapability {
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for PluginCapability {
    type Output = Self;

    fn not(self) -> Self::Output {
        self.complement()
    }
}

impl fmt::Display for PluginCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("NONE");
        }
        let flags = [
            (Self::UPSCALER, "UPSCALER"),
            (Self::OVERLAY, "OVERLAY"),
            (Self::INPUT, "INPUT"),
            (Self::DIAGNOSTICS, "DIAGNOSTICS"),
        ];
        let mut first = true;
        for (flag, label) in flags {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(label)?;
                first = false;
            }
        }
        Ok(())
    }
}

/// C-ABI service table passed from the host into [`PluginInitFn`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PluginHostApi {
    pub abi_version: u32,
    pub struct_size: u32,
    pub log_fn: Option<PluginLogFn>,
    pub reserved: [usize; 4],
}

impl PluginHostApi {
    /// Builds a v1 host API struct with the given optional log callback.
    #[must_use]
    pub const fn new(log_fn: Option<PluginLogFn>) -> Self {
        Self {
            abi_version: AL_PLUGIN_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            log_fn,
            reserved: [0; 4],
        }
    }
}

impl Default for PluginHostApi {
    fn default() -> Self {
        Self::new(Some(noop_host_log))
    }
}

/// C-ABI handshake descriptor exported by each plugin library.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PluginDescriptor {
    pub magic: u32,
    pub abi_version: u32,
    pub struct_size: u32,
    pub capabilities: u32,
    pub name: [u8; AL_PLUGIN_NAME_MAX],
    pub version: [u8; AL_PLUGIN_VERSION_MAX],
    pub license: [u8; AL_PLUGIN_LICENSE_MAX],
    pub init: Option<PluginInitFn>,
    pub shutdown: Option<PluginShutdownFn>,
}

impl PluginDescriptor {
    /// Builds a valid v1 [`PluginDescriptor`] from UTF-8 metadata and lifecycle callbacks.
    ///
    /// Returns an error if any string is empty, contains control characters, or does not fit
    /// with a trailing NUL terminator inside its fixed-width buffer.
    pub fn new_v1(
        name: &str,
        version: &str,
        license: &str,
        capabilities: PluginCapability,
        init: Option<PluginInitFn>,
        shutdown: Option<PluginShutdownFn>,
    ) -> Result<Self, AlError> {
        Ok(Self {
            magic: AL_PLUGIN_MAGIC,
            abi_version: AL_PLUGIN_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            capabilities: capabilities.bits(),
            name: encode_fixed_str::<AL_PLUGIN_NAME_MAX>(name, "name")?,
            version: encode_fixed_str::<AL_PLUGIN_VERSION_MAX>(version, "version")?,
            license: encode_fixed_str::<AL_PLUGIN_LICENSE_MAX>(license, "license")?,
            init,
            shutdown,
        })
    }
}

// Compile-time C-ABI layout checks across all handshake structs.
const _: () = assert!(size_of::<PluginCapability>() == 4);
const _: () = assert!(align_of::<PluginCapability>() == 4);

const _: () = assert!(size_of::<PluginHostApi>() <= u32::MAX as usize);
const _: () = assert!(size_of::<PluginHostApi>() == 8 + 5 * size_of::<usize>());
const _: () = assert!(align_of::<PluginHostApi>() == align_of::<usize>());
const _: () = assert!(offset_of!(PluginHostApi, abi_version) == 0);
const _: () = assert!(offset_of!(PluginHostApi, struct_size) == 4);
const _: () = assert!(offset_of!(PluginHostApi, log_fn) == 8);
const _: () = assert!(offset_of!(PluginHostApi, reserved) == 8 + size_of::<usize>());

const _: () = assert!(size_of::<PluginDescriptor>() <= u32::MAX as usize);
const _: () = assert!(size_of::<PluginDescriptor>() == 144 + 2 * size_of::<usize>());
const _: () = assert!(align_of::<PluginDescriptor>() == align_of::<usize>());
const _: () = assert!(offset_of!(PluginDescriptor, magic) == 0);
const _: () = assert!(offset_of!(PluginDescriptor, abi_version) == 4);
const _: () = assert!(offset_of!(PluginDescriptor, struct_size) == 8);
const _: () = assert!(offset_of!(PluginDescriptor, capabilities) == 12);
const _: () = assert!(offset_of!(PluginDescriptor, name) == 16);
const _: () = assert!(offset_of!(PluginDescriptor, version) == 80);
const _: () = assert!(offset_of!(PluginDescriptor, license) == 112);
const _: () = assert!(offset_of!(PluginDescriptor, init) == 144);
const _: () = assert!(offset_of!(PluginDescriptor, shutdown) == 144 + size_of::<usize>());

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<PluginHostApi>() == 48);
    assert!(align_of::<PluginHostApi>() == 8);
    assert!(size_of::<PluginDescriptor>() == 160);
    assert!(align_of::<PluginDescriptor>() == 8);
};

/// Opt-in policy governing whether plugins may be discovered or loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginPolicy {
    /// Must be `true` before any directory scan, registration, or load is permitted.
    pub enabled: bool,
    /// Maximum allowed file size in bytes for any plugin shared library.
    pub max_file_bytes: u64,
    /// Bitmask of capabilities permitted under this policy.
    pub allowed_capabilities: PluginCapability,
}

impl PluginPolicy {
    /// Default restrictive policy that refuses all plugin discovery and loading.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            max_file_bytes: DEFAULT_MAX_PLUGIN_FILE_BYTES,
            allowed_capabilities: PluginCapability::ALL,
        }
    }

    /// Explicit opt-in policy with the default file size cap and all v1 capabilities enabled.
    #[must_use]
    pub const fn opt_in_default() -> Self {
        Self {
            enabled: true,
            max_file_bytes: DEFAULT_MAX_PLUGIN_FILE_BYTES,
            allowed_capabilities: PluginCapability::ALL,
        }
    }

    /// Overrides the maximum permitted plugin binary size in bytes.
    #[must_use]
    pub const fn with_max_file_bytes(mut self, max_file_bytes: u64) -> Self {
        self.max_file_bytes = max_file_bytes;
        self
    }

    /// Restricts which capability bits registered plugins may declare.
    #[must_use]
    pub const fn with_allowed_capabilities(
        mut self,
        allowed_capabilities: PluginCapability,
    ) -> Self {
        self.allowed_capabilities = allowed_capabilities;
        self
    }
}

impl Default for PluginPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Discovered dynamic library file inside a validated `plugins/` directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginCandidate {
    pub path: PathBuf,
    pub file_name: String,
    pub size_bytes: u64,
}

/// Reason a directory entry was excluded during [`scan_directory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RejectionReason {
    Symlink,
    NotRegularFile,
    WrongExtension,
    EmptyFile,
    ExceedsSizeCap { size_bytes: u64, max_bytes: u64 },
    InvalidFileName,
    OutsideDirectory,
}

/// Record of an entry skipped or rejected while scanning a `plugins/` directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedCandidate {
    pub path: PathBuf,
    pub file_name: String,
    pub reason: RejectionReason,
}

/// Full result returned by [`scan_directory`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PluginScanReport {
    pub candidates: Vec<PluginCandidate>,
    pub rejected: Vec<RejectedCandidate>,
}

/// Validated metadata for a plugin descriptor or active plugin instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginMetadata {
    pub name: String,
    pub version: String,
    pub license: String,
    pub capabilities: PluginCapability,
    pub source_path: Option<PathBuf>,
}

/// Descriptor that has passed [`validate_descriptor`] checks.
#[derive(Debug, Clone)]
pub struct ValidatedPluginDescriptor {
    metadata: PluginMetadata,
    init: Option<PluginInitFn>,
    shutdown: Option<PluginShutdownFn>,
}

impl ValidatedPluginDescriptor {
    /// Returns the decoded metadata for this validated descriptor.
    #[must_use]
    pub const fn metadata(&self) -> &PluginMetadata {
        &self.metadata
    }

    /// Returns the plugin's validated UTF-8 name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.metadata.name
    }

    /// Returns the plugin's validated UTF-8 version string.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.metadata.version
    }

    /// Returns the plugin's validated UTF-8 license identifier.
    #[must_use]
    pub fn license(&self) -> &str {
        &self.metadata.license
    }

    /// Returns the plugin's validated capability flags.
    #[must_use]
    pub const fn capabilities(&self) -> PluginCapability {
        self.metadata.capabilities
    }
}

/// Validates a raw C-ABI [`PluginDescriptor`] before registration or initialization.
pub fn validate_descriptor(desc: &PluginDescriptor) -> Result<ValidatedPluginDescriptor, AlError> {
    if desc.magic != AL_PLUGIN_MAGIC {
        return Err(AlError::parse(
            "core::plugins",
            format!(
                "invalid plugin descriptor magic 0x{:08X} (expected 0x{:08X})",
                desc.magic, AL_PLUGIN_MAGIC
            ),
        ));
    }

    if desc.abi_version != AL_PLUGIN_ABI_V1 {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "core::plugins",
            format!(
                "unsupported plugin ABI version {} (expected {})",
                desc.abi_version, AL_PLUGIN_ABI_V1
            ),
        ));
    }

    let expected_size = size_of::<PluginDescriptor>() as u32;
    if desc.struct_size != expected_size {
        return Err(AlError::parse(
            "core::plugins",
            format!(
                "invalid PluginDescriptor struct_size {} (expected {expected_size})",
                desc.struct_size
            ),
        ));
    }

    let capabilities = PluginCapability::from_bits(desc.capabilities).ok_or_else(|| {
        AlError::invalid_input(
            "core::plugins",
            format!(
                "plugin descriptor declares unknown capability bits 0x{:08X}",
                desc.capabilities
            ),
        )
    })?;

    let name = decode_fixed_utf8(&desc.name, "name")?;
    let version = decode_fixed_utf8(&desc.version, "version")?;
    let license = decode_fixed_utf8(&desc.license, "license")?;

    Ok(ValidatedPluginDescriptor {
        metadata: PluginMetadata {
            name,
            version,
            license,
            capabilities,
            source_path: None,
        },
        init: desc.init,
        shutdown: desc.shutdown,
    })
}

/// Scans `plugins_dir` for safe direct plugin files and returns accepted candidates.
///
/// Refuses immediately when `policy.enabled` is `false`, when `plugins_dir` contains
/// `..` traversal components, or when `plugins_dir` itself is a symlink/reparse point.
/// Missing directories return `Ok(Vec::new())` when opted in.
pub fn discover_candidates(
    plugins_dir: &Path,
    policy: &PluginPolicy,
) -> Result<Vec<PluginCandidate>, AlError> {
    scan_directory(plugins_dir, policy).map(|report| report.candidates)
}

/// Scans `plugins_dir` and returns both valid candidates and detailed rejection records.
pub fn scan_directory(
    plugins_dir: &Path,
    policy: &PluginPolicy,
) -> Result<PluginScanReport, AlError> {
    ensure_policy_enabled(policy)?;
    let Some(canon_dir) = validate_plugins_dir(plugins_dir)? else {
        return Ok(PluginScanReport::default());
    };

    let entries = fs::read_dir(plugins_dir)?;
    let mut report = PluginScanReport::default();

    for entry_res in entries {
        let entry = entry_res?;
        let entry_path = entry.path();
        let Some(file_name) = extract_direct_file_name(&entry_path) else {
            let fallback = entry.file_name().to_string_lossy().into_owned();
            report.rejected.push(RejectedCandidate {
                path: entry_path,
                file_name: fallback,
                reason: RejectionReason::InvalidFileName,
            });
            continue;
        };

        let meta = fs::symlink_metadata(&entry_path)?;

        if let Some(reason) = classify_entry(&entry_path, &meta, &canon_dir, policy) {
            report.rejected.push(RejectedCandidate {
                path: entry_path,
                file_name,
                reason,
            });
            continue;
        }

        report.candidates.push(PluginCandidate {
            path: entry_path,
            file_name,
            size_bytes: meta.len(),
        });
    }

    report
        .candidates
        .sort_by(|a, b| a.file_name.cmp(&b.file_name));
    report
        .rejected
        .sort_by(|a, b| a.file_name.cmp(&b.file_name));
    Ok(report)
}

/// Validates a single candidate file path against `plugins_dir` and `policy`.
///
/// Rejects disabled policies, `..` traversal, symlinks/reparse points, paths outside
/// `plugins_dir`, non-native extensions, empty files, and files exceeding `policy.max_file_bytes`.
pub fn validate_candidate(
    plugins_dir: &Path,
    candidate_path: &Path,
    policy: &PluginPolicy,
) -> Result<PluginCandidate, AlError> {
    ensure_policy_enabled(policy)?;
    if has_parent_dir_traversal(candidate_path) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            "candidate plugin path contains '..' traversal",
        ));
    }

    let Some(canon_dir) = validate_plugins_dir(plugins_dir)? else {
        return Err(AlError::new(
            ErrorKind::Io,
            "core::plugins",
            format!(
                "plugins directory '{}' does not exist",
                plugins_dir.display()
            ),
        ));
    };

    let resolved = resolve_direct_child_path(plugins_dir, candidate_path)?;
    let Some(file_name) = extract_direct_file_name(&resolved) else {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            "candidate plugin path has invalid filename",
        ));
    };

    let meta = fs::symlink_metadata(&resolved).map_err(|err| {
        AlError::new(
            ErrorKind::Io,
            "core::plugins",
            format!(
                "unable to inspect candidate '{}': {err}",
                resolved.display()
            ),
        )
    })?;

    if let Some(reason) = classify_entry(&resolved, &meta, &canon_dir, policy) {
        return Err(rejection_to_error(&file_name, &reason));
    }

    Ok(PluginCandidate {
        path: resolved,
        file_name,
        size_bytes: meta.len(),
    })
}

/// Registry managing validated and active plugins under an explicit [`PluginPolicy`].
///
/// Dropping the registry shuts down every initialized plugin in reverse load order before
/// releasing any underlying dynamic library handles.
pub struct PluginRegistry {
    policy: PluginPolicy,
    host_api: PluginHostApi,
    plugins: Vec<LoadedPlugin>,
}

impl PluginRegistry {
    /// Creates a new registry governed by `policy` and the default host API.
    #[must_use]
    pub fn new(policy: PluginPolicy) -> Self {
        Self::with_host_api(policy, PluginHostApi::default())
    }

    /// Creates a new registry governed by `policy` and a caller-supplied [`PluginHostApi`].
    #[must_use]
    pub fn with_host_api(policy: PluginPolicy, host_api: PluginHostApi) -> Self {
        Self {
            policy,
            host_api,
            plugins: Vec::new(),
        }
    }

    /// Creates a registry with [`PluginPolicy::disabled`] (refuses all scanning and loading).
    #[must_use]
    pub fn disabled() -> Self {
        Self::new(PluginPolicy::disabled())
    }

    /// Returns the active [`PluginPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &PluginPolicy {
        &self.policy
    }

    /// Returns the host API struct passed into plugin `init` callbacks.
    #[must_use]
    pub const fn host_api(&self) -> &PluginHostApi {
        &self.host_api
    }

    /// Returns the number of currently active plugins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    /// Returns `true` when zero plugins are active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// Iterates over active plugin metadata in registration order.
    pub fn iter(&self) -> impl Iterator<Item = &PluginMetadata> {
        self.plugins.iter().map(|plugin| &plugin.metadata)
    }

    /// Looks up an active plugin by exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&PluginMetadata> {
        self.plugins
            .iter()
            .find(|plugin| plugin.metadata.name == name)
            .map(|plugin| &plugin.metadata)
    }

    /// Returns `true` if a plugin with `name` is currently active.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Returns active plugins declaring all bits in `required`.
    #[must_use]
    pub fn query_capability(&self, required: PluginCapability) -> Vec<&PluginMetadata> {
        self.plugins
            .iter()
            .filter(|plugin| plugin.metadata.capabilities.contains(required))
            .map(|plugin| &plugin.metadata)
            .collect()
    }

    /// Returns active plugins declaring at least one bit in `mask`.
    #[must_use]
    pub fn query_any_capability(&self, mask: PluginCapability) -> Vec<&PluginMetadata> {
        self.plugins
            .iter()
            .filter(|plugin| plugin.metadata.capabilities.intersects(mask))
            .map(|plugin| &plugin.metadata)
            .collect()
    }

    /// Returns the bitwise union of capabilities across all active plugins.
    #[must_use]
    pub fn combined_capabilities(&self) -> PluginCapability {
        self.plugins
            .iter()
            .fold(PluginCapability::EMPTY, |acc, plugin| {
                acc | plugin.metadata.capabilities
            })
    }

    /// Scans `plugins_dir` using this registry's policy.
    pub fn discover_candidates(&self, plugins_dir: &Path) -> Result<Vec<PluginCandidate>, AlError> {
        discover_candidates(plugins_dir, &self.policy)
    }

    /// Scans `plugins_dir` using this registry's policy and returns accepted + rejected entries.
    pub fn scan_directory(&self, plugins_dir: &Path) -> Result<PluginScanReport, AlError> {
        scan_directory(plugins_dir, &self.policy)
    }

    /// Registers and initializes an in-memory validated descriptor without loading a DLL/SO.
    pub fn register_validated(
        &mut self,
        validated: ValidatedPluginDescriptor,
    ) -> Result<&PluginMetadata, AlError> {
        self.register_internal(validated, None, None)
    }

    /// Validates a raw [`PluginDescriptor`] and registers it in-memory.
    pub fn register_descriptor(
        &mut self,
        desc: &PluginDescriptor,
    ) -> Result<&PluginMetadata, AlError> {
        let validated = validate_descriptor(desc)?;
        self.register_validated(validated)
    }

    /// Safely validates `candidate_path` inside `plugins_dir`, loads the shared library,
    /// resolves [`AL_PLUGIN_ENTRY_SYMBOL`], validates its [`PluginDescriptor`], and runs `init`.
    ///
    /// If validation or `init` fails, the dynamic library is immediately closed without calling
    /// `shutdown` and no entry remains in the registry.
    pub fn load_dynamic(
        &mut self,
        plugins_dir: &Path,
        candidate_path: &Path,
    ) -> Result<&PluginMetadata, AlError> {
        let candidate = validate_candidate(plugins_dir, candidate_path, &self.policy)?;
        let canon_file = fs::canonicalize(&candidate.path)?;
        let library = DynamicLibrary::open(&canon_file)?;

        let entry_ptr = library.symbol(AL_PLUGIN_ENTRY_SYMBOL)?;
        // SAFETY: `AL_PLUGIN_ENTRY_SYMBOL` matches `PluginEntryFn` per ABI v1.
        let entry_fn: PluginEntryFn = unsafe { std::mem::transmute_copy(&entry_ptr) };

        // SAFETY: Calling the ABI v1 descriptor entry point returns a static pointer or null.
        let desc_ptr = unsafe { entry_fn() };
        if desc_ptr.is_null() {
            return Err(AlError::parse(
                "core::plugins",
                format!(
                    "plugin '{}' returned null PluginDescriptor pointer",
                    candidate.file_name
                ),
            ));
        }
        if (desc_ptr as usize) % align_of::<PluginDescriptor>() != 0 {
            return Err(AlError::parse(
                "core::plugins",
                format!(
                    "plugin '{}' returned unaligned PluginDescriptor pointer",
                    candidate.file_name
                ),
            ));
        }

        // SAFETY: `desc_ptr` is non-null, properly aligned, and points to a static C-ABI struct
        // residing inside `library`, which remains mapped for the read below.
        let desc = unsafe { ptr::read(desc_ptr) };
        let validated = validate_descriptor(&desc)?;
        self.register_internal(validated, Some(canon_file), Some(library))
    }

    /// Shuts down and unloads a single active plugin by name, returning `true` if found.
    pub fn unload(&mut self, name: &str) -> bool {
        let Some(pos) = self
            .plugins
            .iter()
            .position(|plugin| plugin.metadata.name == name)
        else {
            return false;
        };
        let mut plugin = self.plugins.remove(pos);
        plugin.shutdown_and_unload();
        true
    }

    /// Shuts down all active plugins in reverse registration order and clears the registry.
    pub fn shutdown_all(&mut self) {
        while let Some(mut plugin) = self.plugins.pop() {
            plugin.shutdown_and_unload();
        }
    }

    fn register_internal(
        &mut self,
        mut validated: ValidatedPluginDescriptor,
        source_path: Option<PathBuf>,
        library: Option<DynamicLibrary>,
    ) -> Result<&PluginMetadata, AlError> {
        ensure_policy_enabled(&self.policy)?;

        if !self
            .policy
            .allowed_capabilities
            .contains(validated.metadata.capabilities)
        {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugins",
                format!(
                    "plugin '{}' requests disallowed capabilities ({})",
                    validated.metadata.name, validated.metadata.capabilities
                ),
            ));
        }

        if self.contains(&validated.metadata.name) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugins",
                format!("plugin '{}' is already registered", validated.metadata.name),
            ));
        }

        if let Some(init_fn) = validated.init {
            // SAFETY: `self.host_api` is a valid initialized `#[repr(C)]` v1 host API struct
            // valid for the duration of `init_fn`, and `library` (if any) stays mapped.
            let status = unsafe { init_fn(&self.host_api) };
            if status != 0 {
                // `library` drops here cleanly without invoking `shutdown`.
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "core::plugins",
                    format!(
                        "plugin '{}' initialization failed with status {status}",
                        validated.metadata.name
                    ),
                ));
            }
        }

        validated.metadata.source_path = source_path;
        self.plugins.push(LoadedPlugin {
            metadata: validated.metadata,
            shutdown: validated.shutdown,
            initialized: true,
            library,
        });

        Ok(&self
            .plugins
            .last()
            .expect("plugin entry was just pushed")
            .metadata)
    }
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::disabled()
    }
}

impl Drop for PluginRegistry {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

struct LoadedPlugin {
    metadata: PluginMetadata,
    shutdown: Option<PluginShutdownFn>,
    initialized: bool,
    // Declared last so `library` stays mapped until `shutdown` finishes.
    library: Option<DynamicLibrary>,
}

impl LoadedPlugin {
    fn shutdown_and_unload(&mut self) {
        if self.initialized {
            self.initialized = false;
            if let Some(shutdown_fn) = self.shutdown {
                // SAFETY: `self.library` (if loaded) remains mapped until after `shutdown_fn`
                // returns, and `self.initialized` prevents duplicate teardown calls.
                unsafe { shutdown_fn() };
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

fn ensure_policy_enabled(policy: &PluginPolicy) -> Result<(), AlError> {
    if !policy.enabled {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            "plugin support is disabled by policy (explicit opt-in required)",
        ));
    }
    Ok(())
}

fn encode_fixed_str<const N: usize>(value: &str, field: &'static str) -> Result<[u8; N], AlError> {
    if value.trim().is_empty() {
        return Err(AlError::invalid_input(
            "core::plugins",
            format!("plugin descriptor field `{field}` must not be empty"),
        ));
    }
    if value.chars().any(|ch| ch.is_control()) {
        return Err(AlError::invalid_input(
            "core::plugins",
            format!("plugin descriptor field `{field}` must not contain control characters"),
        ));
    }
    if value.len() >= N {
        return Err(AlError::invalid_input(
            "core::plugins",
            format!(
                "plugin descriptor field `{field}` exceeds maximum length of {} bytes",
                N - 1
            ),
        ));
    }

    let mut buf = [0u8; N];
    buf[..value.len()].copy_from_slice(value.as_bytes());
    Ok(buf)
}

fn decode_fixed_utf8(bytes: &[u8], field: &'static str) -> Result<String, AlError> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = std::str::from_utf8(&bytes[..end]).map_err(|err| {
        AlError::parse(
            "core::plugins",
            format!("plugin descriptor field `{field}` is not valid UTF-8: {err}"),
        )
    })?;
    if text.trim().is_empty() {
        return Err(AlError::parse(
            "core::plugins",
            format!("plugin descriptor field `{field}` must not be empty"),
        ));
    }
    if text.chars().any(|ch| ch.is_control()) {
        return Err(AlError::parse(
            "core::plugins",
            format!("plugin descriptor field `{field}` contains control characters"),
        ));
    }
    Ok(text.to_owned())
}

fn has_parent_dir_traversal(path: &Path) -> bool {
    if path.components().any(|component| {
        matches!(component, Component::ParentDir)
            || matches!(component, Component::Normal(seg) if seg == "..")
    }) {
        return true;
    }
    // Also split on both `/` and `\` so Windows-style `..\` traversal is rejected on Unix hosts.
    path.to_string_lossy()
        .split(['/', '\\'])
        .any(|seg| seg == "..")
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

fn validate_plugins_dir(plugins_dir: &Path) -> Result<Option<PathBuf>, AlError> {
    if has_parent_dir_traversal(plugins_dir) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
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
            "core::plugins",
            format!(
                "plugins directory '{}' must not be a symlink or junction",
                plugins_dir.display()
            ),
        ));
    }
    if !meta.is_dir() {
        return Err(AlError::invalid_input(
            "core::plugins",
            format!(
                "plugins path '{}' is not a directory",
                plugins_dir.display()
            ),
        ));
    }

    let canon = fs::canonicalize(plugins_dir)?;
    Ok(Some(canon))
}

fn resolve_direct_child_path(
    plugins_dir: &Path,
    candidate_path: &Path,
) -> Result<PathBuf, AlError> {
    if candidate_path.is_absolute() {
        return Ok(candidate_path.to_path_buf());
    }
    if let Ok(stripped) = candidate_path.strip_prefix(plugins_dir) {
        if is_single_normal_component(stripped) {
            return Ok(plugins_dir.join(stripped));
        }
    }
    if is_single_normal_component(candidate_path) {
        return Ok(plugins_dir.join(candidate_path));
    }
    Err(AlError::new(
        ErrorKind::PolicyViolation,
        "core::plugins",
        format!(
            "candidate plugin path '{}' must be a direct child of plugins directory",
            candidate_path.display()
        ),
    ))
}

fn is_single_normal_component(path: &Path) -> bool {
    let mut comps = path.components();
    matches!(
        (comps.next(), comps.next()),
        (Some(Component::Normal(_)), None)
    )
}

fn extract_direct_file_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\']) {
        return None;
    }
    Some(name.to_owned())
}

fn has_native_plugin_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    #[cfg(windows)]
    {
        ext.eq_ignore_ascii_case("dll")
    }
    #[cfg(not(windows))]
    {
        ext == "so"
    }
}

fn classify_entry(
    entry_path: &Path,
    meta: &fs::Metadata,
    canon_dir: &Path,
    policy: &PluginPolicy,
) -> Option<RejectionReason> {
    if is_symlink_or_reparse(meta) {
        return Some(RejectionReason::Symlink);
    }
    if !meta.is_file() {
        return Some(RejectionReason::NotRegularFile);
    }
    if !has_native_plugin_extension(entry_path) {
        return Some(RejectionReason::WrongExtension);
    }
    let size_bytes = meta.len();
    if size_bytes == 0 {
        return Some(RejectionReason::EmptyFile);
    }
    if size_bytes > policy.max_file_bytes {
        return Some(RejectionReason::ExceedsSizeCap {
            size_bytes,
            max_bytes: policy.max_file_bytes,
        });
    }
    match fs::canonicalize(entry_path) {
        Ok(canon_file) if canon_file.parent() == Some(canon_dir) => None,
        _ => Some(RejectionReason::OutsideDirectory),
    }
}

fn rejection_to_error(file_name: &str, reason: &RejectionReason) -> AlError {
    match reason {
        RejectionReason::Symlink => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!("candidate plugin '{file_name}' rejected: symlinks and junctions are disallowed"),
        ),
        RejectionReason::NotRegularFile => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!("candidate plugin '{file_name}' rejected: not a regular file"),
        ),
        RejectionReason::WrongExtension => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!(
                "candidate plugin '{file_name}' rejected: expected .{NATIVE_PLUGIN_EXTENSION} extension"
            ),
        ),
        RejectionReason::EmptyFile => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!("candidate plugin '{file_name}' rejected: empty file"),
        ),
        RejectionReason::ExceedsSizeCap {
            size_bytes,
            max_bytes,
        } => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!(
                "candidate plugin '{file_name}' size {size_bytes} bytes exceeds cap of {max_bytes} bytes"
            ),
        ),
        RejectionReason::InvalidFileName => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!("candidate plugin '{file_name}' has invalid filename"),
        ),
        RejectionReason::OutsideDirectory => AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugins",
            format!("candidate plugin '{file_name}' resolves outside plugins directory"),
        ),
    }
}

/// Safe RAII wrapper around an OS dynamic library handle (`HMODULE` or `dlopen` handle).
struct DynamicLibrary {
    handle: NonZeroUsize,
}

impl DynamicLibrary {
    #[cfg(windows)]
    fn open(canon_path: &Path) -> Result<Self, AlError> {
        use std::os::windows::ffi::OsStrExt as _;

        const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryExW(
                lp_lib_file_name: *const u16,
                h_file: *mut std::ffi::c_void,
                dw_flags: u32,
            ) -> *mut std::ffi::c_void;
        }

        let loader_path = strip_windows_verbatim_prefix(canon_path);
        let wide: Vec<u16> = loader_path.as_os_str().encode_wide().chain([0]).collect();

        // SAFETY: `wide` is NUL-terminated UTF-16 pointing to a canonicalized absolute path,
        // and restricted search flags prevent CWD DLL hijacking.
        let ptr = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        let Some(handle) = NonZeroUsize::new(ptr as usize) else {
            let err = std::io::Error::last_os_error();
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "core::plugins",
                format!("LoadLibraryExW('{}') failed: {err}", loader_path.display()),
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
            AlError::invalid_input("core::plugins", "plugin path contains interior NUL byte")
        })?;

        // SAFETY: `c_path` is a valid NUL-terminated path; `RTLD_NOW` resolves eagerly
        // without exporting plugin symbols into the global namespace (`RTLD_LOCAL` default).
        let ptr = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        let Some(handle) = NonZeroUsize::new(ptr as usize) else {
            // SAFETY: `dlerror()` returns either null or a static/TLS NUL-terminated error string.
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
                "core::plugins",
                format!("dlopen('{}') failed: {msg}", canon_path.display()),
            ));
        };
        Ok(Self { handle })
    }

    #[cfg(windows)]
    fn symbol(&self, symbol: &CStr) -> Result<*mut std::ffi::c_void, AlError> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(
                h_module: *mut std::ffi::c_void,
                lp_proc_name: *const u8,
            ) -> *mut std::ffi::c_void;
        }

        // SAFETY: `self.handle` is a live `HMODULE` and `symbol` is a valid C string.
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
                "core::plugins",
                format!("missing required symbol {:?}: {err}", symbol),
            ));
        }
        Ok(ptr)
    }

    #[cfg(unix)]
    fn symbol(&self, symbol: &CStr) -> Result<*mut std::ffi::c_void, AlError> {
        #[cfg_attr(target_os = "linux", link(name = "dl"))]
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
            fn dlerror() -> *const std::ffi::c_char;
        }

        // Clear any prior error state before calling `dlsym`.
        // SAFETY: `dlerror` requires no preconditions.
        unsafe {
            let _ = dlerror();
        }
        // SAFETY: `self.handle` is an open `dlopen` handle and `symbol` is a valid C string.
        let ptr = unsafe { dlsym(self.handle.get() as *mut std::ffi::c_void, symbol.as_ptr()) };
        if ptr.is_null() {
            // SAFETY: `dlerror()` returns either null or a valid C string.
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
                "core::plugins",
                format!("missing required symbol {:?}: {msg}", symbol),
            ));
        }
        Ok(ptr)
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
            // SAFETY: `self.handle` was returned by `LoadLibraryExW` and is released once on drop.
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
    if let Some(raw) = path.to_str() {
        if let Some(stripped) = raw.strip_prefix(r"\\?\") {
            let bytes = stripped.as_bytes();
            if bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && (bytes[2] == b'\\' || bytes[2] == b'/')
            {
                return PathBuf::from(stripped);
            }
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("al_plugins_test_{tag}_{pid}_{seq}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create test temp dir");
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
                            if is_symlink_or_reparse(&meta) && p.is_dir() {
                                let _ = fs::remove_dir(&p);
                            }
                        }
                    }
                }
            }
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_bytes(path: &Path, len: usize) {
        fs::write(path, vec![0xAAu8; len]).expect("write test file");
    }

    fn make_valid_descriptor(
        name: &str,
        capabilities: PluginCapability,
        init: Option<PluginInitFn>,
        shutdown: Option<PluginShutdownFn>,
    ) -> PluginDescriptor {
        PluginDescriptor::new_v1(name, "1.0.0", "MIT", capabilities, init, shutdown)
            .expect("valid descriptor construction")
    }

    #[test]
    fn disabled_policy_refuses_discovery_registration_and_dynamic_load() {
        let dir = TempDir::new("disabled");
        let candidate = dir.path().join(format!("sample.{NATIVE_PLUGIN_EXTENSION}"));
        write_bytes(&candidate, 64);

        let policy = PluginPolicy::default();
        assert!(!policy.enabled);
        assert_eq!(policy, PluginPolicy::disabled());

        let err = discover_candidates(dir.path(), &policy).expect_err("must refuse scan");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let err = validate_candidate(dir.path(), &candidate, &policy)
            .expect_err("must refuse candidate validation");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let mut registry = PluginRegistry::disabled();
        assert!(registry.is_empty());

        let desc = make_valid_descriptor("sample", PluginCapability::DIAGNOSTICS, None, None);
        let validated = validate_descriptor(&desc).expect("structural descriptor is valid");

        let err = registry
            .register_validated(validated)
            .expect_err("must refuse registration when disabled");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let err = registry
            .load_dynamic(dir.path(), &candidate)
            .expect_err("must refuse dynamic load when disabled");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    #[test]
    fn discovery_filters_direct_native_files_and_enforces_size_cap() {
        let dir = TempDir::new("discover");
        let good_a = dir.path().join(format!("alpha.{NATIVE_PLUGIN_EXTENSION}"));
        let good_b = dir.path().join(format!("beta.{NATIVE_PLUGIN_EXTENSION}"));
        let empty = dir.path().join(format!("empty.{NATIVE_PLUGIN_EXTENSION}"));
        let huge = dir.path().join(format!("huge.{NATIVE_PLUGIN_EXTENSION}"));
        let notes = dir.path().join("README.txt");
        let subdir = dir.path().join("nested");
        fs::create_dir_all(&subdir).expect("create nested dir");
        let nested_plugin = subdir.join(format!("nested.{NATIVE_PLUGIN_EXTENSION}"));

        write_bytes(&good_a, 128);
        write_bytes(&good_b, 1024);
        write_bytes(&empty, 0);
        write_bytes(&huge, 2048);
        write_bytes(&notes, 32);
        write_bytes(&nested_plugin, 128);

        let policy = PluginPolicy::opt_in_default().with_max_file_bytes(1024);
        let report = scan_directory(dir.path(), &policy).expect("scan succeeds");

        let names: Vec<&str> = report
            .candidates
            .iter()
            .map(|c| c.file_name.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                format!("alpha.{NATIVE_PLUGIN_EXTENSION}"),
                format!("beta.{NATIVE_PLUGIN_EXTENSION}")
            ]
        );
        assert_eq!(report.candidates[0].size_bytes, 128);
        assert_eq!(report.candidates[1].size_bytes, 1024);

        assert!(report.rejected.iter().any(|r| {
            r.file_name == format!("empty.{NATIVE_PLUGIN_EXTENSION}")
                && r.reason == RejectionReason::EmptyFile
        }));
        assert!(report.rejected.iter().any(|r| {
            r.file_name == format!("huge.{NATIVE_PLUGIN_EXTENSION}")
                && r.reason
                    == RejectionReason::ExceedsSizeCap {
                        size_bytes: 2048,
                        max_bytes: 1024,
                    }
        }));
        assert!(report
            .rejected
            .iter()
            .any(|r| r.file_name == "README.txt" && r.reason == RejectionReason::WrongExtension));
        assert!(report
            .rejected
            .iter()
            .any(|r| r.file_name == "nested" && r.reason == RejectionReason::NotRegularFile));

        let err = validate_candidate(dir.path(), &huge, &policy)
            .expect_err("oversized candidate must fail validation");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let mut registry = PluginRegistry::new(policy);
        let err = registry
            .load_dynamic(dir.path(), &huge)
            .expect_err("oversized file must fail before dynamic load");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    #[test]
    fn missing_plugins_dir_returns_empty_but_file_as_dir_is_rejected() {
        let dir = TempDir::new("missing_dir");
        let missing = dir.path().join("does_not_exist");
        let file_path = dir.path().join("not_a_dir");
        write_bytes(&file_path, 16);

        let policy = PluginPolicy::opt_in_default();
        let candidates =
            discover_candidates(&missing, &policy).expect("missing plugins dir is empty");
        assert!(candidates.is_empty());

        let err = discover_candidates(&file_path, &policy).expect_err("regular file is not dir");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn rejects_path_traversal_and_outside_candidates() {
        let dir = TempDir::new("traversal");
        let outside_dir = TempDir::new("outside");
        let outside_file = outside_dir
            .path()
            .join(format!("escape.{NATIVE_PLUGIN_EXTENSION}"));
        write_bytes(&outside_file, 64);

        let nested = dir.path().join("sub");
        fs::create_dir_all(&nested).expect("create sub dir");
        let nested_file = nested.join(format!("inner.{NATIVE_PLUGIN_EXTENSION}"));
        write_bytes(&nested_file, 64);

        let policy = PluginPolicy::opt_in_default();
        let traversal_dir = dir.path().join("..").join("outside");
        let err =
            discover_candidates(&traversal_dir, &policy).expect_err("must reject '..' dir path");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let traversal_candidate = PathBuf::from(format!("../escape.{NATIVE_PLUGIN_EXTENSION}"));
        let err = validate_candidate(dir.path(), &traversal_candidate, &policy)
            .expect_err("must reject '..' candidate path");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let err = validate_candidate(dir.path(), &outside_file, &policy)
            .expect_err("must reject file outside plugins dir");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let err = validate_candidate(dir.path(), Path::new("sub/inner.dll"), &policy)
            .expect_err("must reject relative subdirectory candidate");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let mut registry = PluginRegistry::new(policy);
        let err = registry
            .load_dynamic(dir.path(), &outside_file)
            .expect_err("load_dynamic must reject outside file");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_on_unix() {
        let dir = TempDir::new("symlink_unix");
        let target_dir = TempDir::new("symlink_target_unix");
        let real_outside = target_dir.path().join("real.so");
        write_bytes(&real_outside, 64);

        let link_file = dir.path().join("evil.so");
        std::os::unix::fs::symlink(&real_outside, &link_file).expect("create file symlink");

        let link_dir = dir.path().join("linked_plugins");
        std::os::unix::fs::symlink(target_dir.path(), &link_dir).expect("create dir symlink");

        let policy = PluginPolicy::opt_in_default();
        let report = scan_directory(dir.path(), &policy).expect("scan reports symlink rejection");
        assert!(report.candidates.is_empty());
        assert!(report
            .rejected
            .iter()
            .any(|r| r.file_name == "evil.so" && r.reason == RejectionReason::Symlink));

        let err = validate_candidate(dir.path(), &link_file, &policy)
            .expect_err("symlink candidate must be rejected");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let err =
            discover_candidates(&link_dir, &policy).expect_err("symlinked plugins dir must fail");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    #[cfg(windows)]
    #[test]
    fn rejects_junctions_on_windows() {
        let dir = TempDir::new("junction_win");
        let target_dir = TempDir::new("junction_target_win");
        let real_outside = target_dir.path().join("real.dll");
        write_bytes(&real_outside, 64);

        let junction_dir = dir.path().join("linked_plugins");
        let out = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &junction_dir.to_string_lossy(),
                &target_dir.path().to_string_lossy(),
            ])
            .output()
            .expect("invoke mklink /J");
        assert!(out.status.success(), "mklink /J must succeed without admin");

        let policy = PluginPolicy::opt_in_default();
        let err = discover_candidates(&junction_dir, &policy)
            .expect_err("junction plugins dir must be rejected");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);

        let report = scan_directory(dir.path(), &policy).expect("parent scan skips junction");
        assert!(report.candidates.is_empty());
        assert!(report
            .rejected
            .iter()
            .any(|r| r.file_name == "linked_plugins" && r.reason == RejectionReason::Symlink));
    }

    #[test]
    fn validates_descriptor_fields_and_rejects_malformed_inputs() {
        let base = make_valid_descriptor("valid-upscaler", PluginCapability::UPSCALER, None, None);
        let validated = validate_descriptor(&base).expect("base descriptor is valid");
        assert_eq!(validated.name(), "valid-upscaler");
        assert_eq!(validated.version(), "1.0.0");
        assert_eq!(validated.license(), "MIT");
        assert_eq!(validated.capabilities(), PluginCapability::UPSCALER);

        let mut bad_magic = base;
        bad_magic.magic = 0xDEAD_BEEF;
        assert_eq!(
            validate_descriptor(&bad_magic).unwrap_err().kind(),
            ErrorKind::ParseError
        );

        let mut bad_abi_zero = base;
        bad_abi_zero.abi_version = 0;
        assert_eq!(
            validate_descriptor(&bad_abi_zero).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let mut bad_abi_two = base;
        bad_abi_two.abi_version = 2;
        assert_eq!(
            validate_descriptor(&bad_abi_two).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let mut bad_size = base;
        bad_size.struct_size -= 4;
        assert_eq!(
            validate_descriptor(&bad_size).unwrap_err().kind(),
            ErrorKind::ParseError
        );

        let mut bad_caps = base;
        bad_caps.capabilities = 1 << 7;
        assert_eq!(
            validate_descriptor(&bad_caps).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        let mut empty_name = base;
        empty_name.name = [0; AL_PLUGIN_NAME_MAX];
        assert_eq!(
            validate_descriptor(&empty_name).unwrap_err().kind(),
            ErrorKind::ParseError
        );

        let mut whitespace_version = base;
        whitespace_version.version = [b' '; AL_PLUGIN_VERSION_MAX];
        whitespace_version.version[31] = 0;
        assert_eq!(
            validate_descriptor(&whitespace_version).unwrap_err().kind(),
            ErrorKind::ParseError
        );

        let mut invalid_utf8_license = base;
        invalid_utf8_license.license[0] = 0xFF;
        invalid_utf8_license.license[1] = 0xFE;
        invalid_utf8_license.license[2] = 0;
        assert_eq!(
            validate_descriptor(&invalid_utf8_license)
                .unwrap_err()
                .kind(),
            ErrorKind::ParseError
        );

        let mut invalid_utf8_name = base;
        invalid_utf8_name.name[0] = 0xC3;
        invalid_utf8_name.name[1] = 0x28;
        invalid_utf8_name.name[2] = 0;
        assert_eq!(
            validate_descriptor(&invalid_utf8_name).unwrap_err().kind(),
            ErrorKind::ParseError
        );

        let mut ctrl_name = base;
        ctrl_name.name[0] = b'a';
        ctrl_name.name[1] = b'\n';
        ctrl_name.name[2] = 0;
        assert_eq!(
            validate_descriptor(&ctrl_name).unwrap_err().kind(),
            ErrorKind::ParseError
        );
    }

    #[test]
    fn capability_bitmask_filtering_and_policy_restrictions_work() {
        let policy = PluginPolicy::opt_in_default().with_allowed_capabilities(
            PluginCapability::UPSCALER | PluginCapability::OVERLAY | PluginCapability::DIAGNOSTICS,
        );
        let mut registry = PluginRegistry::new(policy);

        let d_up = make_valid_descriptor(
            "up-only",
            PluginCapability::UPSCALER | PluginCapability::DIAGNOSTICS,
            None,
            None,
        );
        let d_ov = make_valid_descriptor("ov-only", PluginCapability::OVERLAY, None, None);
        let d_in = make_valid_descriptor("input-blocked", PluginCapability::INPUT, None, None);

        registry
            .register_descriptor(&d_up)
            .expect("upscaler allowed");
        registry
            .register_descriptor(&d_ov)
            .expect("overlay allowed");

        let err = registry
            .register_descriptor(&d_in)
            .expect_err("input capability disallowed by policy");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
        assert!(!registry.contains("input-blocked"));

        assert_eq!(
            registry.combined_capabilities(),
            PluginCapability::UPSCALER | PluginCapability::OVERLAY | PluginCapability::DIAGNOSTICS
        );

        let upscalers = registry.query_capability(PluginCapability::UPSCALER);
        assert_eq!(upscalers.len(), 1);
        assert_eq!(upscalers[0].name, "up-only");

        let both =
            registry.query_capability(PluginCapability::UPSCALER | PluginCapability::DIAGNOSTICS);
        assert_eq!(both.len(), 1);
        assert_eq!(both[0].name, "up-only");

        let any =
            registry.query_any_capability(PluginCapability::OVERLAY | PluginCapability::INPUT);
        assert_eq!(any.len(), 1);
        assert_eq!(any[0].name, "ov-only");

        assert_eq!(
            (PluginCapability::UPSCALER | PluginCapability::OVERLAY).to_string(),
            "UPSCALER | OVERLAY"
        );
        assert_eq!(PluginCapability::EMPTY.to_string(), "NONE");
    }

    #[test]
    fn lifecycle_initializes_with_host_api_and_shuts_down_in_reverse_order() {
        static EVENTS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        static HOST_LOG_COUNT: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn test_log(level: u32, ptr: *const u8, len: usize) {
            assert_eq!(level, PLUGIN_LOG_INFO);
            // SAFETY: test passes static UTF-8 slice pointer and length.
            let msg =
                unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
            assert_eq!(msg, "plugin-ready");
            HOST_LOG_COUNT.fetch_add(1, Ordering::SeqCst);
        }

        unsafe extern "C" fn init_first(host: *const PluginHostApi) -> i32 {
            assert!(!host.is_null());
            // SAFETY: host is valid for duration of `init`.
            let api = unsafe { &*host };
            assert_eq!(api.abi_version, AL_PLUGIN_ABI_V1);
            assert_eq!(api.struct_size as usize, size_of::<PluginHostApi>());
            if let Some(log_fn) = api.log_fn {
                let msg = b"plugin-ready";
                // SAFETY: valid static UTF-8 slice.
                unsafe { log_fn(PLUGIN_LOG_INFO, msg.as_ptr(), msg.len()) };
            }
            EVENTS.lock().unwrap().push("init:first");
            0
        }

        unsafe extern "C" fn shutdown_first() {
            EVENTS.lock().unwrap().push("shutdown:first");
        }

        unsafe extern "C" fn init_second(_host: *const PluginHostApi) -> i32 {
            EVENTS.lock().unwrap().push("init:second");
            0
        }

        unsafe extern "C" fn shutdown_second() {
            EVENTS.lock().unwrap().push("shutdown:second");
        }

        unsafe extern "C" fn init_third(_host: *const PluginHostApi) -> i32 {
            EVENTS.lock().unwrap().push("init:third");
            0
        }

        unsafe extern "C" fn shutdown_third() {
            EVENTS.lock().unwrap().push("shutdown:third");
        }

        {
            let host_api = PluginHostApi::new(Some(test_log));
            let mut registry =
                PluginRegistry::with_host_api(PluginPolicy::opt_in_default(), host_api);

            let first = make_valid_descriptor(
                "first",
                PluginCapability::DIAGNOSTICS,
                Some(init_first),
                Some(shutdown_first),
            );
            let second = make_valid_descriptor(
                "second",
                PluginCapability::OVERLAY,
                Some(init_second),
                Some(shutdown_second),
            );
            let third = make_valid_descriptor(
                "third",
                PluginCapability::INPUT,
                Some(init_third),
                Some(shutdown_third),
            );

            registry.register_descriptor(&first).expect("init first");
            registry.register_descriptor(&second).expect("init second");
            registry.register_descriptor(&third).expect("init third");

            assert_eq!(registry.len(), 3);
            assert_eq!(HOST_LOG_COUNT.load(Ordering::SeqCst), 1);

            let active_names: Vec<&str> = registry.iter().map(|m| m.name.as_str()).collect();
            assert_eq!(active_names, vec!["first", "second", "third"]);
        }

        let recorded = EVENTS.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "init:first",
                "init:second",
                "init:third",
                "shutdown:third",
                "shutdown:second",
                "shutdown:first",
            ]
        );
    }

    #[test]
    fn failed_init_cleans_up_without_calling_shutdown_and_rejects_double_load() {
        static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SHUTDOWN_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SHOULD_FAIL: AtomicBool = AtomicBool::new(true);

        unsafe extern "C" fn flakey_init(_host: *const PluginHostApi) -> i32 {
            INIT_CALLS.fetch_add(1, Ordering::SeqCst);
            if SHOULD_FAIL.load(Ordering::SeqCst) {
                -42
            } else {
                0
            }
        }

        unsafe extern "C" fn flakey_shutdown() {
            SHUTDOWN_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        let mut registry = PluginRegistry::new(PluginPolicy::opt_in_default());
        let desc = make_valid_descriptor(
            "flakey",
            PluginCapability::UPSCALER,
            Some(flakey_init),
            Some(flakey_shutdown),
        );

        let err = registry
            .register_descriptor(&desc)
            .expect_err("non-zero init must reject registration");
        assert_eq!(err.kind(), ErrorKind::BackendFailure);
        assert!(registry.is_empty());
        assert!(!registry.contains("flakey"));
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(SHUTDOWN_CALLS.load(Ordering::SeqCst), 0);

        // Retry once init succeeds.
        SHOULD_FAIL.store(false, Ordering::SeqCst);
        registry
            .register_descriptor(&desc)
            .expect("retry succeeds once init returns 0");
        assert_eq!(registry.len(), 1);
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(SHUTDOWN_CALLS.load(Ordering::SeqCst), 0);

        // Double-registration by name must be rejected before calling `init` again.
        let err = registry
            .register_descriptor(&desc)
            .expect_err("duplicate plugin name must be rejected");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
        assert_eq!(registry.len(), 1);
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 2);

        // Explicit unload triggers shutdown once.
        assert!(registry.unload("flakey"));
        assert!(!registry.unload("flakey"));
        assert_eq!(SHUTDOWN_CALLS.load(Ordering::SeqCst), 1);
        assert!(registry.is_empty());

        // Drop does not call shutdown a second time.
        drop(registry);
        assert_eq!(SHUTDOWN_CALLS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn descriptor_encoder_and_capability_bitops_enforce_bounds() {
        let too_long_name = "a".repeat(AL_PLUGIN_NAME_MAX);
        let err = PluginDescriptor::new_v1(
            &too_long_name,
            "1.0.0",
            "MIT",
            PluginCapability::UPSCALER,
            None,
            None,
        )
        .expect_err("64-byte name leaves no room for NUL");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        let err = PluginDescriptor::new_v1(
            "ok",
            "1.0.0",
            "MIT\tbad",
            PluginCapability::UPSCALER,
            None,
            None,
        )
        .expect_err("control char in license rejected");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        let mut flags = PluginCapability::UPSCALER | PluginCapability::INPUT;
        assert!(flags.contains(PluginCapability::UPSCALER));
        assert!(!flags.contains(PluginCapability::OVERLAY));
        flags |= PluginCapability::OVERLAY;
        flags ^= PluginCapability::INPUT;
        assert_eq!(
            flags,
            PluginCapability::UPSCALER | PluginCapability::OVERLAY
        );
        assert_eq!(
            !flags,
            PluginCapability::INPUT | PluginCapability::DIAGNOSTICS
        );
        assert_eq!(
            PluginCapability::from_bits_truncate(0xFFFF_0001),
            PluginCapability::UPSCALER
        );

        let host_default = PluginHostApi::default();
        assert_eq!(host_default.abi_version, AL_PLUGIN_ABI_V1);
        assert_eq!(
            host_default.struct_size as usize,
            size_of::<PluginHostApi>()
        );
        if let Some(log_fn) = host_default.log_fn {
            // SAFETY: noop handler accepts null and zero length.
            unsafe { log_fn(PLUGIN_LOG_DEBUG, ptr::null(), 0) };
        }
    }

    #[test]
    fn validate_candidate_accepts_direct_name_and_joined_path() {
        let dir = TempDir::new("direct_child");
        let file_name = format!("valid.{NATIVE_PLUGIN_EXTENSION}");
        let full = dir.path().join(&file_name);
        write_bytes(&full, 256);

        let policy = PluginPolicy::opt_in_default();
        let by_name = validate_candidate(dir.path(), Path::new(&file_name), &policy)
            .expect("direct filename resolves inside plugins dir");
        let by_full = validate_candidate(dir.path(), &full, &policy)
            .expect("full path inside plugins dir succeeds");
        assert_eq!(by_name.file_name, file_name);
        assert_eq!(by_full.size_bytes, 256);
        assert_eq!(by_name.size_bytes, 256);
    }
}
