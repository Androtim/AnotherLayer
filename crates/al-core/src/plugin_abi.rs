//! Versioned C-ABI contract, JSON manifest parser, and opt-in policy for generic `plugins/`.
//!
//! All plugin discovery and loading is strictly **disabled by default** via
//! [`PluginPolicy::disabled`]. Out-of-tree modules (upscalers, overlays, input
//! adapters, telemetry sinks) are only inspected or loaded when the user
//! explicitly opts in (for example via `--enable-plugins`).

use crate::hash::sha256_hex;
use crate::{AlError, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CStr};
use std::fmt;
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};
use std::path::Path;

/// ABI v1 major version constant.
pub const AL_PLUGIN_ABI_V1: u32 = 1;

/// ABI v2 major version constant (adds `IMPORT_PROVIDER` and guest lifecycle hooks).
pub const AL_PLUGIN_ABI_V2: u32 = 2;

/// Default major plugin ABI version (kept at v1 for backward compatibility).
pub const AL_PLUGIN_ABI_VERSION: u32 = AL_PLUGIN_ABI_V1;

/// Magic header (`"ALPG"`) required on every [`AlPluginInfo`].
pub const AL_PLUGIN_MAGIC: u32 = 0x414C_5047;

/// Exported v1 entry symbol name resolved from dynamic plugin libraries.
pub const AL_PLUGIN_DESCRIBE_SYMBOL_NAME: &str = "al_plugin_describe_v1";

/// NUL-terminated v1 entry symbol name passed to `GetProcAddress` / `dlsym`.
pub const AL_PLUGIN_DESCRIBE_SYMBOL: &CStr = c"al_plugin_describe_v1";

/// Exported v2 entry symbol name resolved from ABI v2 dynamic plugin libraries.
pub const AL_PLUGIN_DESCRIBE_V2_SYMBOL_NAME: &str = "al_plugin_describe_v2";

/// NUL-terminated v2 entry symbol name passed to `GetProcAddress` / `dlsym`.
pub const AL_PLUGIN_DESCRIBE_V2_SYMBOL: &CStr = c"al_plugin_describe_v2";

/// Manifest filename required inside each `plugins/<plugin-id>/` subdirectory.
pub const PLUGIN_MANIFEST_FILE_NAME: &str = "plugin.json";

/// Default maximum size (64 MiB) accepted for a single plugin shared library.
pub const DEFAULT_MAX_PLUGIN_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum manifest file size (256 KiB) read from disk.
pub const MAX_PLUGIN_MANIFEST_BYTES: u64 = 256 * 1024;

/// Maximum byte length accepted when reading a NUL-terminated UTF-8 field from [`AlPluginInfo`].
pub const MAX_PLUGIN_INFO_STRING_BYTES: usize = 256;

/// Log severity level for error messages sent to [`AlHostServices::log_fn`].
pub const AL_LOG_ERROR: u32 = 1;
/// Log severity level for warning messages sent to [`AlHostServices::log_fn`].
pub const AL_LOG_WARN: u32 = 2;
/// Log severity level for informational messages sent to [`AlHostServices::log_fn`].
pub const AL_LOG_INFO: u32 = 3;
/// Log severity level for debug messages sent to [`AlHostServices::log_fn`].
pub const AL_LOG_DEBUG: u32 = 4;

/// Host-provided logging callback invoked by plugins through [`AlHostServices`].
pub type AlHostLogFn = unsafe extern "C" fn(level: u32, message_utf8: *const c_char);

/// Host-provided built-in HLE export lookup callback invoked by plugins through [`AlHostServices`].
///
/// Resolves the underlying built-in HLE (or standard host) export pointer for `(dll, sym)` while
/// strictly bypassing plugin `IMPORT_OVERRIDE` and `IMPORT_PROVIDER` hooks, so proxy/wrapper
/// plugins can chain to built-in implementations without recursing.
///
/// Returns `null()` when any pointer is null, lengths are zero or out of range, inputs are not
/// valid UTF-8, or no built-in export matches.
pub type AlHostResolveBuiltinImportFn = unsafe extern "C" fn(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
) -> *const c_void;

/// Plugin initialization callback invoked after descriptor and manifest validation succeed.
///
/// Must return `0` on success; any non-zero status rejects loading and skips `shutdown`.
pub type AlPluginInitFn = unsafe extern "C" fn(host: *const AlHostServices) -> i32;

/// Plugin teardown callback invoked before unloading the plugin shared library.
pub type AlPluginShutdownFn = unsafe extern "C" fn();

/// Optional per-frame completion hook invoked by the runtime host.
pub type AlPluginOnFrameEndFn = unsafe extern "C" fn(frame_index: u64, delta_us: u64);

/// Optional input polling hook invoked by the runtime host.
pub type AlPluginPollInputFn = unsafe extern "C" fn() -> i32;

/// Optional PE64 dynamic import provider callback (ABI v2).
///
/// Returns a non-null Win64-ABI (`extern "win64"`) function pointer when the plugin provides
/// `(dll, sym)` (or `(dll, ordinal)` when `sym_len == 0`), or `null()` when not provided.
pub type AlPluginResolveImportFn = unsafe extern "C" fn(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
    ordinal: u16,
) -> *const c_void;

/// Optional guest lifecycle start hook invoked before guest entry (ABI v2).
///
/// Must return `0` on success; a non-zero status aborts guest startup cleanly.
pub type AlPluginOnGuestStartFn = unsafe extern "C" fn(image_base: u64, image_size: u64) -> i32;

/// Optional guest lifecycle exit hook invoked when guest execution finishes (ABI v2).
pub type AlPluginOnGuestExitFn = unsafe extern "C" fn(exit_code: i32);

/// Optional VFS path redirect callback (ABI v2, `VFS_OVERLAY` capability).
///
/// Receives a UTF-8 guest path (`guest_path_utf8`, `guest_path_len`) and a caller-owned
/// output buffer (`out_host_path_utf8`, `out_capacity`) for a UTF-8 host path redirect.
///
/// Return value:
/// - `> 0` and `<= out_capacity`: number of UTF-8 bytes written to `out_host_path_utf8`.
/// - `0`: no redirect for this path (fall through to next plugin or built-in VFS).
/// - `> out_capacity`: required byte length hint for a single host buffer-resize retry.
pub type AlPluginResolveVfsPathFn = unsafe extern "C" fn(
    guest_path_utf8: *const u8,
    guest_path_len: usize,
    out_host_path_utf8: *mut u8,
    out_capacity: usize,
) -> usize;

/// Base byte size of [`AlPluginVtableV2`] before Entry #963 appended `resolve_vfs_path`.
///
/// Plugins compiled against the Entry #962 ABI v2 layout set `struct_size` to this value
/// (64 bytes on 64-bit targets) and remain 100% compatible with the extended v2 vtable.
pub const AL_PLUGIN_VTABLE_V2_BASE_SIZE: usize = offset_of!(AlPluginVtableV2, resolve_vfs_path);

/// Entry point exported by every v1 dynamic plugin library.
///
/// Must populate `*out_info` and `*out_vtable` and return `0` on success.
pub type AlPluginDescribeFn =
    unsafe extern "C" fn(out_info: *mut AlPluginInfo, out_vtable: *mut AlPluginVtable) -> i32;

/// Entry point exported by every v2 dynamic plugin library.
///
/// Must populate `*out_info` and `*out_vtable` and return `0` on success.
pub type AlPluginDescribeV2Fn =
    unsafe extern "C" fn(out_info: *mut AlPluginInfo, out_vtable: *mut AlPluginVtableV2) -> i32;

/// Default no-op host log handler used when callers do not supply a custom callback.
///
/// # Safety
///
/// `_message_utf8` may be null or dangling because this handler ignores all arguments.
pub unsafe extern "C" fn noop_host_log(_level: u32, _message_utf8: *const c_char) {}

/// Capability bitmask declared by a plugin across the C ABI and in `plugin.json`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AlPluginCapabilities(u32);

impl AlPluginCapabilities {
    /// Empty capability bitmask.
    pub const EMPTY: Self = Self(0);
    /// Image upscaling / frame-pacing adapter capability.
    pub const UPSCALER: Self = Self(1 << 0);
    /// On-screen HUD or diagnostic overlay capability.
    pub const OVERLAY: Self = Self(1 << 1);
    /// Controller / input device mapping capability.
    pub const INPUT: Self = Self(1 << 2);
    /// Frame telemetry / profiler sink capability.
    pub const TELEMETRY: Self = Self(1 << 3);
    /// Dynamic PE64 import provider capability (ABI v2).
    pub const IMPORT_PROVIDER: Self = Self(1 << 4);
    /// Generic runtime extension / guest lifecycle hook capability (ABI v2).
    pub const RUNTIME_EXT: Self = Self(1 << 5);
    /// Virtual filesystem path overlay / redirect capability (ABI v2).
    pub const VFS_OVERLAY: Self = Self(1 << 6);
    /// Opt-in import override capability allowing replacement of built-in HLE exports (ABI v2).
    pub const IMPORT_OVERRIDE: Self = Self(1 << 7);
    /// Bitwise union of all ABI v1 capabilities.
    pub const ALL_V1: Self =
        Self(Self::UPSCALER.0 | Self::OVERLAY.0 | Self::INPUT.0 | Self::TELEMETRY.0);
    /// Bitwise union of all known capabilities across ABI v1 and v2.
    pub const ALL: Self = Self(
        Self::ALL_V1.0
            | Self::IMPORT_PROVIDER.0
            | Self::RUNTIME_EXT.0
            | Self::VFS_OVERLAY.0
            | Self::IMPORT_OVERRIDE.0,
    );

    /// Converts raw bits to [`AlPluginCapabilities`], returning `None` if unknown bits are set.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::ALL.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Converts raw bits to [`AlPluginCapabilities`], clearing any unknown bits.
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

    /// Parses a single manifest capability name (case-insensitive).
    pub fn from_manifest_name(name: &str) -> Result<Self, AlError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "upscaler" => Ok(Self::UPSCALER),
            "overlay" => Ok(Self::OVERLAY),
            "input" => Ok(Self::INPUT),
            "telemetry" => Ok(Self::TELEMETRY),
            "import_provider" => Ok(Self::IMPORT_PROVIDER),
            "runtime_ext" => Ok(Self::RUNTIME_EXT),
            "vfs_overlay" => Ok(Self::VFS_OVERLAY),
            "import_override" => Ok(Self::IMPORT_OVERRIDE),
            other => Err(AlError::invalid_input(
                "core::plugin_abi",
                format!("unknown plugin capability `{other}`"),
            )),
        }
    }

    /// Formats active capability names as lowercase manifest tokens.
    #[must_use]
    pub fn to_manifest_names(self) -> Vec<&'static str> {
        let mut names = Vec::new();
        for (flag, label) in [
            (Self::UPSCALER, "upscaler"),
            (Self::OVERLAY, "overlay"),
            (Self::INPUT, "input"),
            (Self::TELEMETRY, "telemetry"),
            (Self::IMPORT_PROVIDER, "import_provider"),
            (Self::RUNTIME_EXT, "runtime_ext"),
            (Self::VFS_OVERLAY, "vfs_overlay"),
            (Self::IMPORT_OVERRIDE, "import_override"),
        ] {
            if self.contains(flag) {
                names.push(label);
            }
        }
        names
    }
}

impl BitOr for AlPluginCapabilities {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for AlPluginCapabilities {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for AlPluginCapabilities {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for AlPluginCapabilities {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for AlPluginCapabilities {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for AlPluginCapabilities {
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for AlPluginCapabilities {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self(Self::ALL.0 & !self.0)
    }
}

impl fmt::Display for AlPluginCapabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("NONE");
        }
        let flags = [
            (Self::UPSCALER, "UPSCALER"),
            (Self::OVERLAY, "OVERLAY"),
            (Self::INPUT, "INPUT"),
            (Self::TELEMETRY, "TELEMETRY"),
            (Self::IMPORT_PROVIDER, "IMPORT_PROVIDER"),
            (Self::RUNTIME_EXT, "RUNTIME_EXT"),
            (Self::VFS_OVERLAY, "VFS_OVERLAY"),
            (Self::IMPORT_OVERRIDE, "IMPORT_OVERRIDE"),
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

/// C-ABI host service table passed from AnotherLayer into [`AlPluginInitFn`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AlHostServices {
    pub abi_version: u32,
    pub struct_size: u32,
    pub host_version: *const c_char,
    pub log_fn: Option<AlHostLogFn>,
    pub resolve_builtin_import: Option<AlHostResolveBuiltinImportFn>,
    pub reserved: [usize; 3],
}

impl AlHostServices {
    /// Builds a v1 [`AlHostServices`] table using a static NUL-terminated host version string.
    #[must_use]
    pub const fn new(host_version: &'static CStr, log_fn: Option<AlHostLogFn>) -> Self {
        Self {
            abi_version: AL_PLUGIN_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            host_version: host_version.as_ptr(),
            log_fn,
            resolve_builtin_import: None,
            reserved: [0; 3],
        }
    }

    /// Builds a v2 [`AlHostServices`] table using a static NUL-terminated host version string.
    #[must_use]
    pub const fn new_v2(host_version: &'static CStr, log_fn: Option<AlHostLogFn>) -> Self {
        Self {
            abi_version: AL_PLUGIN_ABI_V2,
            struct_size: size_of::<Self>() as u32,
            host_version: host_version.as_ptr(),
            log_fn,
            resolve_builtin_import: None,
            reserved: [0; 3],
        }
    }

    /// Returns a copy of this host services table tagged with `abi_version`.
    #[must_use]
    pub const fn with_abi_version(mut self, abi_version: u32) -> Self {
        self.abi_version = abi_version;
        self
    }

    /// Returns a copy of this host services table with `resolve_builtin_import` set.
    #[must_use]
    pub const fn with_resolve_builtin_import(
        mut self,
        resolve_builtin_import: Option<AlHostResolveBuiltinImportFn>,
    ) -> Self {
        self.resolve_builtin_import = resolve_builtin_import;
        self
    }
}

impl Default for AlHostServices {
    fn default() -> Self {
        const HOST_VERSION: &CStr =
            match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
                Ok(s) => s,
                Err(_) => c"0.1.0",
            };
        Self::new(HOST_VERSION, Some(noop_host_log))
    }
}

/// C-ABI metadata descriptor populated by a plugin inside `al_plugin_describe_v1`.
///
/// String pointers (`name`, `version`, `author`, `license`) must point to static
/// NUL-terminated UTF-8 strings valid for the lifetime of the loaded library.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AlPluginInfo {
    pub abi_version: u32,
    pub magic: u32,
    pub struct_size: u32,
    pub capabilities: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub author: *const c_char,
    pub license: *const c_char,
}

impl AlPluginInfo {
    /// Returns a zero-initialized [`AlPluginInfo`] buffer ready for `al_plugin_describe_v1`.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            abi_version: 0,
            magic: 0,
            struct_size: 0,
            capabilities: 0,
            name: std::ptr::null(),
            version: std::ptr::null(),
            author: std::ptr::null(),
            license: std::ptr::null(),
        }
    }
}

/// C-ABI function pointer table populated by a plugin inside `al_plugin_describe_v1`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AlPluginVtable {
    pub struct_size: u32,
    pub init: Option<AlPluginInitFn>,
    pub shutdown: Option<AlPluginShutdownFn>,
    pub on_frame_end: Option<AlPluginOnFrameEndFn>,
    pub poll_input: Option<AlPluginPollInputFn>,
}

impl AlPluginVtable {
    /// Returns a zero-initialized [`AlPluginVtable`] buffer ready for `al_plugin_describe_v1`.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            struct_size: 0,
            init: None,
            shutdown: None,
            on_frame_end: None,
            poll_input: None,
        }
    }
}

/// C-ABI v2 function pointer table populated by a plugin inside `al_plugin_describe_v2`.
///
/// Strictly prefix-compatible with [`AlPluginVtable`] and with the Entry #962 base v2 layout
/// ([`AL_PLUGIN_VTABLE_V2_BASE_SIZE`]), appending `resolve_import`, `on_guest_start`,
/// `on_guest_exit`, and `resolve_vfs_path`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AlPluginVtableV2 {
    pub struct_size: u32,
    pub init: Option<AlPluginInitFn>,
    pub shutdown: Option<AlPluginShutdownFn>,
    pub on_frame_end: Option<AlPluginOnFrameEndFn>,
    pub poll_input: Option<AlPluginPollInputFn>,
    pub resolve_import: Option<AlPluginResolveImportFn>,
    pub on_guest_start: Option<AlPluginOnGuestStartFn>,
    pub on_guest_exit: Option<AlPluginOnGuestExitFn>,
    pub resolve_vfs_path: Option<AlPluginResolveVfsPathFn>,
}

impl AlPluginVtableV2 {
    /// Returns a zero-initialized [`AlPluginVtableV2`] buffer ready for `al_plugin_describe_v2`.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            struct_size: 0,
            init: None,
            shutdown: None,
            on_frame_end: None,
            poll_input: None,
            resolve_import: None,
            on_guest_start: None,
            on_guest_exit: None,
            resolve_vfs_path: None,
        }
    }

    /// Lifts a validated v1 [`AlPluginVtable`] into an [`AlPluginVtableV2`] with v2 hooks unset.
    #[must_use]
    pub const fn from_v1(v1: AlPluginVtable) -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            init: v1.init,
            shutdown: v1.shutdown,
            on_frame_end: v1.on_frame_end,
            poll_input: v1.poll_input,
            resolve_import: None,
            on_guest_start: None,
            on_guest_exit: None,
            resolve_vfs_path: None,
        }
    }
}

// Compile-time C-ABI layout checks for all handshake structs.
const _: () = assert!(size_of::<AlPluginCapabilities>() == 4);
const _: () = assert!(align_of::<AlPluginCapabilities>() == 4);

const _: () = assert!(size_of::<AlHostServices>() <= u32::MAX as usize);
const _: () = assert!(size_of::<AlHostServices>() == 8 + 6 * size_of::<usize>());
const _: () = assert!(align_of::<AlHostServices>() == align_of::<usize>());
const _: () = assert!(offset_of!(AlHostServices, abi_version) == 0);
const _: () = assert!(offset_of!(AlHostServices, struct_size) == 4);
const _: () = assert!(offset_of!(AlHostServices, host_version) == 8);
const _: () = assert!(offset_of!(AlHostServices, log_fn) == 8 + size_of::<usize>());
const _: () =
    assert!(offset_of!(AlHostServices, resolve_builtin_import) == 8 + 2 * size_of::<usize>());
const _: () = assert!(offset_of!(AlHostServices, reserved) == 8 + 3 * size_of::<usize>());

const _: () = assert!(size_of::<AlPluginInfo>() <= u32::MAX as usize);
const _: () = assert!(size_of::<AlPluginInfo>() == 16 + 4 * size_of::<usize>());
const _: () = assert!(align_of::<AlPluginInfo>() == align_of::<usize>());
const _: () = assert!(offset_of!(AlPluginInfo, abi_version) == 0);
const _: () = assert!(offset_of!(AlPluginInfo, magic) == 4);
const _: () = assert!(offset_of!(AlPluginInfo, struct_size) == 8);
const _: () = assert!(offset_of!(AlPluginInfo, capabilities) == 12);
const _: () = assert!(offset_of!(AlPluginInfo, name) == 16);
const _: () = assert!(offset_of!(AlPluginInfo, version) == 16 + size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginInfo, author) == 16 + 2 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginInfo, license) == 16 + 3 * size_of::<usize>());

const _: () = assert!(size_of::<AlPluginVtable>() <= u32::MAX as usize);
const _: () = assert!(align_of::<AlPluginVtable>() == align_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtable, struct_size) == 0);
const _: () = assert!(offset_of!(AlPluginVtable, init) == size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtable, shutdown) == 2 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtable, on_frame_end) == 3 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtable, poll_input) == 4 * size_of::<usize>());

const _: () = assert!(size_of::<AlPluginVtableV2>() <= u32::MAX as usize);
const _: () = assert!(align_of::<AlPluginVtableV2>() == align_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, struct_size) == 0);
const _: () = assert!(offset_of!(AlPluginVtableV2, init) == size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, shutdown) == 2 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, on_frame_end) == 3 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, poll_input) == 4 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, resolve_import) == 5 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, on_guest_start) == 6 * size_of::<usize>());
const _: () = assert!(offset_of!(AlPluginVtableV2, on_guest_exit) == 7 * size_of::<usize>());
const _: () = assert!(
    offset_of!(AlPluginVtableV2, resolve_vfs_path)
        == offset_of!(AlPluginVtableV2, on_guest_exit) + size_of::<usize>()
);
const _: () =
    assert!(AL_PLUGIN_VTABLE_V2_BASE_SIZE == offset_of!(AlPluginVtableV2, resolve_vfs_path));

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<AlHostServices>() == 56);
    assert!(align_of::<AlHostServices>() == 8);
    assert!(offset_of!(AlHostServices, resolve_builtin_import) == 24);
    assert!(offset_of!(AlHostServices, reserved) == 32);
    assert!(size_of::<AlPluginInfo>() == 48);
    assert!(align_of::<AlPluginInfo>() == 8);
    assert!(size_of::<AlPluginVtable>() == 40);
    assert!(align_of::<AlPluginVtable>() == 8);
    assert!(AL_PLUGIN_VTABLE_V2_BASE_SIZE == 64);
    assert!(size_of::<AlPluginVtableV2>() == 72);
    assert!(align_of::<AlPluginVtableV2>() == 8);
};

/// Owned, validated metadata decoded from a plugin's C-ABI [`AlPluginInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedPluginInfo {
    pub abi_version: u32,
    pub capabilities: AlPluginCapabilities,
    pub name: String,
    pub version: String,
    pub author: String,
    pub license: String,
}

/// Validates a raw C-ABI [`AlPluginInfo`] and [`AlPluginVtable`] pair before calling `init`.
///
/// # Safety
///
/// Any non-null `name`, `version`, `author`, or `license` pointer in `info` must point to a
/// readable NUL-terminated string valid for the duration of this call.
pub unsafe fn validate_plugin_info_and_vtable(
    info: &AlPluginInfo,
    vtable: &AlPluginVtable,
) -> Result<ValidatedPluginInfo, AlError> {
    if info.magic != AL_PLUGIN_MAGIC {
        return Err(AlError::parse(
            "core::plugin_abi",
            format!(
                "invalid plugin magic 0x{:08X} (expected 0x{:08X})",
                info.magic, AL_PLUGIN_MAGIC
            ),
        ));
    }

    if info.abi_version != AL_PLUGIN_ABI_VERSION {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "core::plugin_abi",
            format!(
                "unsupported plugin ABI version {} (expected {})",
                info.abi_version, AL_PLUGIN_ABI_VERSION
            ),
        ));
    }

    let expected_info_size = size_of::<AlPluginInfo>() as u32;
    if info.struct_size != expected_info_size {
        return Err(AlError::parse(
            "core::plugin_abi",
            format!(
                "invalid AlPluginInfo struct_size {} (expected {expected_info_size})",
                info.struct_size
            ),
        ));
    }

    let expected_vtable_size = size_of::<AlPluginVtable>() as u32;
    if vtable.struct_size != expected_vtable_size {
        return Err(AlError::parse(
            "core::plugin_abi",
            format!(
                "invalid AlPluginVtable struct_size {} (expected {expected_vtable_size})",
                vtable.struct_size
            ),
        ));
    }

    let capabilities = AlPluginCapabilities::from_bits(info.capabilities).ok_or_else(|| {
        AlError::invalid_input(
            "core::plugin_abi",
            format!(
                "plugin declares unknown capability bits 0x{:08X}",
                info.capabilities
            ),
        )
    })?;

    // SAFETY: Caller guarantees non-null pointers reference readable NUL-terminated strings.
    let name = unsafe { read_c_utf8(info.name, "name")? };
    // SAFETY: Same precondition as `info.name`.
    let version = unsafe { read_c_utf8(info.version, "version")? };
    // SAFETY: Same precondition as `info.name`.
    let author = unsafe { read_c_utf8(info.author, "author")? };
    // SAFETY: Same precondition as `info.name`.
    let license = unsafe { read_c_utf8(info.license, "license")? };

    Ok(ValidatedPluginInfo {
        abi_version: info.abi_version,
        capabilities,
        name,
        version,
        author,
        license,
    })
}

/// Validates a raw C-ABI v2 [`AlPluginInfo`] and [`AlPluginVtableV2`] pair before calling `init`.
///
/// # Safety
///
/// Any non-null `name`, `version`, `author`, or `license` pointer in `info` must point to a
/// readable NUL-terminated string valid for the duration of this call.
pub unsafe fn validate_plugin_info_and_vtable_v2(
    info: &AlPluginInfo,
    vtable: &AlPluginVtableV2,
) -> Result<ValidatedPluginInfo, AlError> {
    if info.magic != AL_PLUGIN_MAGIC {
        return Err(AlError::parse(
            "core::plugin_abi",
            format!(
                "invalid plugin magic 0x{:08X} (expected 0x{:08X})",
                info.magic, AL_PLUGIN_MAGIC
            ),
        ));
    }

    if info.abi_version != AL_PLUGIN_ABI_V2 {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "core::plugin_abi",
            format!(
                "unsupported plugin ABI version {} (expected {})",
                info.abi_version, AL_PLUGIN_ABI_V2
            ),
        ));
    }

    let expected_info_size = size_of::<AlPluginInfo>() as u32;
    if info.struct_size != expected_info_size {
        return Err(AlError::parse(
            "core::plugin_abi",
            format!(
                "invalid AlPluginInfo struct_size {} (expected {expected_info_size})",
                info.struct_size
            ),
        ));
    }

    let base_vtable_size = AL_PLUGIN_VTABLE_V2_BASE_SIZE as u32;
    let full_vtable_size = size_of::<AlPluginVtableV2>() as u32;
    if vtable.struct_size != base_vtable_size && vtable.struct_size != full_vtable_size {
        return Err(AlError::parse(
            "core::plugin_abi",
            format!(
                "invalid AlPluginVtableV2 struct_size {} (expected {base_vtable_size} or {full_vtable_size})",
                vtable.struct_size
            ),
        ));
    }

    let capabilities = AlPluginCapabilities::from_bits(info.capabilities).ok_or_else(|| {
        AlError::invalid_input(
            "core::plugin_abi",
            format!(
                "plugin declares unknown capability bits 0x{:08X}",
                info.capabilities
            ),
        )
    })?;

    // SAFETY: Caller guarantees non-null pointers reference readable NUL-terminated strings.
    let name = unsafe { read_c_utf8(info.name, "name")? };
    // SAFETY: Same precondition as `info.name`.
    let version = unsafe { read_c_utf8(info.version, "version")? };
    // SAFETY: Same precondition as `info.name`.
    let author = unsafe { read_c_utf8(info.author, "author")? };
    // SAFETY: Same precondition as `info.name`.
    let license = unsafe { read_c_utf8(info.license, "license")? };

    Ok(ValidatedPluginInfo {
        abi_version: info.abi_version,
        capabilities,
        name,
        version,
        author,
        license,
    })
}

unsafe fn read_c_utf8(ptr: *const c_char, field: &'static str) -> Result<String, AlError> {
    if ptr.is_null() {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            format!("AlPluginInfo field `{field}` must not be null"),
        ));
    }
    let mut bytes = Vec::new();
    for offset in 0..=MAX_PLUGIN_INFO_STRING_BYTES {
        // SAFETY: Caller guarantees `ptr` points to a readable NUL-terminated buffer.
        let byte = unsafe { *ptr.add(offset) } as u8;
        if byte == 0 {
            let text = std::str::from_utf8(&bytes).map_err(|err| {
                AlError::parse(
                    "core::plugin_abi",
                    format!("AlPluginInfo field `{field}` is not valid UTF-8: {err}"),
                )
            })?;
            return validate_nonempty_clean_text(text, field).map(str::to_owned);
        }
        if offset == MAX_PLUGIN_INFO_STRING_BYTES {
            break;
        }
        bytes.push(byte);
    }
    Err(AlError::parse(
        "core::plugin_abi",
        format!("AlPluginInfo field `{field}` exceeds {MAX_PLUGIN_INFO_STRING_BYTES} bytes"),
    ))
}

/// Opt-in policy governing whether `plugins/` discovery and loading may occur.
///
/// Defaults to strictly disabled (`enabled: false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginPolicy {
    /// Must be `true` before any `plugins/` filesystem inspection or library load happens.
    pub enabled: bool,
    /// When `true`, every `plugin.json` manifest must declare a valid `sha256` digest.
    /// When `false`, manifests that include `sha256` are still strictly verified.
    pub require_sha256: bool,
    /// Maximum allowed file size in bytes for any plugin shared library.
    pub max_library_bytes: u64,
    /// Bitmask of capabilities permitted under this policy.
    pub allowed_capabilities: AlPluginCapabilities,
}

impl PluginPolicy {
    /// Default restrictive policy that disables all plugin discovery and loading.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            require_sha256: false,
            max_library_bytes: DEFAULT_MAX_PLUGIN_FILE_BYTES,
            allowed_capabilities: AlPluginCapabilities::ALL,
        }
    }

    /// Explicit opt-in policy (e.g. when `--enable-plugins` is passed).
    #[must_use]
    pub const fn opt_in_default() -> Self {
        Self {
            enabled: true,
            require_sha256: false,
            max_library_bytes: DEFAULT_MAX_PLUGIN_FILE_BYTES,
            allowed_capabilities: AlPluginCapabilities::ALL,
        }
    }

    /// Requires every plugin manifest to declare a `sha256` checksum.
    #[must_use]
    pub const fn with_require_sha256(mut self, require_sha256: bool) -> Self {
        self.require_sha256 = require_sha256;
        self
    }

    /// Overrides the maximum allowed plugin shared library size in bytes.
    #[must_use]
    pub const fn with_max_library_bytes(mut self, max_library_bytes: u64) -> Self {
        self.max_library_bytes = max_library_bytes;
        self
    }

    /// Restricts which capability bits registered plugins may declare.
    #[must_use]
    pub const fn with_allowed_capabilities(
        mut self,
        allowed_capabilities: AlPluginCapabilities,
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

/// Validated representation of a `plugins/<plugin-id>/plugin.json` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub abi_version: u32,
    pub entry_library: String,
    pub capabilities: AlPluginCapabilities,
    pub sha256: Option<String>,
    pub enabled: bool,
}

impl PluginManifest {
    /// Parses and strictly validates a `plugin.json` string.
    pub fn parse_str(input: &str) -> Result<Self, AlError> {
        if (input.len() as u64) > MAX_PLUGIN_MANIFEST_BYTES {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugin_abi",
                format!("plugin.json exceeds {MAX_PLUGIN_MANIFEST_BYTES} byte limit"),
            ));
        }
        let root = parse_json(input).map_err(|err| AlError::parse("core::plugin_abi", err))?;
        let obj = root.as_obj().ok_or_else(|| {
            AlError::parse("core::plugin_abi", "plugin.json root must be a JSON object")
        })?;

        let id = require_clean_string(obj, "id")?;
        validate_plugin_id(&id)?;

        let name = require_clean_string(obj, "name")?;
        let version = require_clean_string(obj, "version")?;
        let abi_version = require_abi_version(obj)?;

        let entry_library = require_clean_string(obj, "entry_library")?;
        validate_entry_library(&entry_library)?;

        let capabilities = parse_capabilities_array(obj)?;
        let sha256 = parse_optional_sha256(obj)?;
        let enabled = parse_optional_bool(obj, "enabled", true)?;

        Ok(Self {
            id,
            name,
            version,
            abi_version,
            entry_library,
            capabilities,
            sha256,
            enabled,
        })
    }

    /// Reads and validates a `plugin.json` manifest file from disk.
    pub fn from_file(path: &Path) -> Result<Self, AlError> {
        use std::io::Read as _;

        let meta = fs::symlink_metadata(path)?;
        if is_manifest_symlink_or_reparse(&meta) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugin_abi",
                format!("manifest '{}' must not be a symlink", path.display()),
            ));
        }
        if !meta.is_file() {
            return Err(AlError::invalid_input(
                "core::plugin_abi",
                format!("manifest '{}' is not a regular file", path.display()),
            ));
        }
        if meta.len() > MAX_PLUGIN_MANIFEST_BYTES {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugin_abi",
                format!(
                    "manifest '{}' exceeds {} byte limit",
                    path.display(),
                    MAX_PLUGIN_MANIFEST_BYTES
                ),
            ));
        }
        let file = fs::File::open(path)?;
        let mut bytes = Vec::with_capacity(
            usize::try_from(meta.len().min(MAX_PLUGIN_MANIFEST_BYTES)).unwrap_or(0),
        );
        file.take(MAX_PLUGIN_MANIFEST_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if (bytes.len() as u64) > MAX_PLUGIN_MANIFEST_BYTES {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugin_abi",
                format!(
                    "manifest '{}' exceeds {} byte limit",
                    path.display(),
                    MAX_PLUGIN_MANIFEST_BYTES
                ),
            ));
        }
        let text = String::from_utf8(bytes).map_err(|err| {
            AlError::parse(
                "core::plugin_abi",
                format!("manifest '{}' is not valid UTF-8: {err}", path.display()),
            )
        })?;
        Self::parse_str(&text)
    }
}

fn is_manifest_symlink_or_reparse(meta: &fs::Metadata) -> bool {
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

/// Rejects duplicate plugin IDs across a set of parsed manifests.
pub fn validate_unique_manifest_ids<'a>(
    manifests: impl IntoIterator<Item = &'a PluginManifest>,
) -> Result<(), AlError> {
    let mut seen = BTreeSet::new();
    for manifest in manifests {
        if !seen.insert(manifest.id.as_str()) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "core::plugin_abi",
                format!("duplicate plugin id `{}`", manifest.id),
            ));
        }
    }
    Ok(())
}

/// Verifies that `bytes` matches `expected_hex` (64-character lowercase/uppercase SHA-256 hex).
pub fn verify_bytes_sha256(bytes: &[u8], expected_hex: &str) -> Result<String, AlError> {
    let normalized = normalize_sha256_hex(expected_hex)?;
    let actual = sha256_hex(bytes);
    if actual != normalized {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!("plugin SHA-256 mismatch: expected {normalized}, got {actual}"),
        ));
    }
    Ok(actual)
}

/// Reads `path` and verifies its SHA-256 digest matches `expected_hex`.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<String, AlError> {
    use std::io::Read as _;

    let meta = fs::symlink_metadata(path)?;
    if is_manifest_symlink_or_reparse(&meta) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!("plugin file '{}' must not be a symlink", path.display()),
        ));
    }
    if !meta.is_file() {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            format!("plugin file '{}' is not a regular file", path.display()),
        ));
    }
    if meta.len() > DEFAULT_MAX_PLUGIN_FILE_BYTES {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!(
                "plugin file '{}' exceeds {} byte limit",
                path.display(),
                DEFAULT_MAX_PLUGIN_FILE_BYTES
            ),
        ));
    }
    let file = fs::File::open(path)?;
    let mut bytes = Vec::with_capacity(
        usize::try_from(meta.len().min(DEFAULT_MAX_PLUGIN_FILE_BYTES)).unwrap_or(0),
    );
    file.take(DEFAULT_MAX_PLUGIN_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > DEFAULT_MAX_PLUGIN_FILE_BYTES {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!(
                "plugin file '{}' exceeds {} byte limit",
                path.display(),
                DEFAULT_MAX_PLUGIN_FILE_BYTES
            ),
        ));
    }
    verify_bytes_sha256(&bytes, expected_hex)
}

fn validate_nonempty_clean_text<'a>(value: &'a str, field: &str) -> Result<&'a str, AlError> {
    if value.trim().is_empty() {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            format!("plugin field `{field}` must not be empty"),
        ));
    }
    if value.len() > MAX_PLUGIN_INFO_STRING_BYTES {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            format!("plugin field `{field}` exceeds {MAX_PLUGIN_INFO_STRING_BYTES} bytes"),
        ));
    }
    if value.chars().any(|ch| ch.is_control()) {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            format!("plugin field `{field}` must not contain control characters"),
        ));
    }
    Ok(value)
}

fn validate_plugin_id(id: &str) -> Result<(), AlError> {
    if id.len() > 64 {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            "plugin `id` exceeds 64 bytes",
        ));
    }
    if id == "." || id == ".." || id.contains("..") || id.contains(['/', '\\', ':']) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!("plugin `id` `{id}` contains disallowed path characters"),
        ));
    }
    let valid_chars = id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if !valid_chars || id.starts_with('.') {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            format!(
                "plugin `id` `{id}` must use ASCII alphanumerics, '-', '_', or non-leading '.'"
            ),
        ));
    }
    Ok(())
}

fn validate_entry_library(entry: &str) -> Result<(), AlError> {
    if entry.trim() != entry {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            "plugin `entry_library` must not have leading or trailing whitespace",
        ));
    }
    if entry == "." || entry == ".." || entry.contains("..") {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!("plugin `entry_library` `{entry}` contains path traversal"),
        ));
    }
    if entry.starts_with('/') || entry.starts_with('\\') || entry.contains(['/', '\\', ':']) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "core::plugin_abi",
            format!("plugin `entry_library` `{entry}` must be a plain filename without paths"),
        ));
    }
    Ok(())
}

fn normalize_sha256_hex(raw: &str) -> Result<String, AlError> {
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(AlError::invalid_input(
            "core::plugin_abi",
            "plugin `sha256` must be a 64-character hexadecimal string",
        ));
    }
    Ok(raw.to_ascii_lowercase())
}

fn require_clean_string(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<String, AlError> {
    let val = obj.get(key).ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            format!("plugin.json missing required field `{key}`"),
        )
    })?;
    let s = val.as_str().ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            format!("plugin.json field `{key}` must be a string"),
        )
    })?;
    validate_nonempty_clean_text(s, key)?;
    Ok(s.to_owned())
}

fn require_abi_version(obj: &BTreeMap<String, JsonVal>) -> Result<u32, AlError> {
    let val = obj.get("abi_version").ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            "plugin.json missing required field `abi_version`",
        )
    })?;
    let version = val.as_u32().ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            "plugin.json field `abi_version` must be a non-negative integer",
        )
    })?;
    if version != AL_PLUGIN_ABI_V1 && version != AL_PLUGIN_ABI_V2 {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "core::plugin_abi",
            format!(
                "plugin.json abi_version {version} is unsupported (expected {AL_PLUGIN_ABI_V1} or {AL_PLUGIN_ABI_V2})"
            ),
        ));
    }
    Ok(version)
}

fn parse_capabilities_array(
    obj: &BTreeMap<String, JsonVal>,
) -> Result<AlPluginCapabilities, AlError> {
    let val = obj.get("capabilities").ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            "plugin.json missing required field `capabilities`",
        )
    })?;
    let arr = val.as_arr().ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            "plugin.json field `capabilities` must be an array of strings",
        )
    })?;
    let mut mask = AlPluginCapabilities::EMPTY;
    for item in arr {
        let name = item.as_str().ok_or_else(|| {
            AlError::parse(
                "core::plugin_abi",
                "plugin.json `capabilities` entries must be strings",
            )
        })?;
        mask |= AlPluginCapabilities::from_manifest_name(name)?;
    }
    Ok(mask)
}

fn parse_optional_sha256(obj: &BTreeMap<String, JsonVal>) -> Result<Option<String>, AlError> {
    let Some(val) = obj.get("sha256") else {
        return Ok(None);
    };
    if matches!(val, JsonVal::Null) {
        return Ok(None);
    }
    let raw = val.as_str().ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            "plugin.json field `sha256` must be a 64-character hex string",
        )
    })?;
    normalize_sha256_hex(raw).map(Some)
}

fn parse_optional_bool(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    default: bool,
) -> Result<bool, AlError> {
    let Some(val) = obj.get(key) else {
        return Ok(default);
    };
    val.as_bool().ok_or_else(|| {
        AlError::parse(
            "core::plugin_abi",
            format!("plugin.json field `{key}` must be a boolean"),
        )
    })
}

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(u64),
    Float,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Int(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(map) => Some(map),
            _ => None,
        }
    }
}

fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        nodes: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err("trailing characters after JSON".to_owned());
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    nodes: usize,
}

impl<'a> JsonParser<'a> {
    const MAX_DEPTH: usize = 32;
    const MAX_NODES: usize = 65_536;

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

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > Self::MAX_DEPTH {
            return Err("JSON nesting depth exceeded".to_owned());
        }
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > Self::MAX_NODES {
            return Err("JSON node count exceeded".to_owned());
        }
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(format!("unexpected JSON token '{}'", ch as char)),
            None => Err("unexpected EOF in JSON".to_owned()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], out: JsonVal) -> Result<JsonVal, String> {
        let Some(end) = self.pos.checked_add(lit.len()) else {
            return Err("invalid JSON literal".to_owned());
        };
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(out)
        } else {
            Err("invalid JSON literal".to_owned())
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']' in JSON array".to_owned()),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err("expected string key in JSON object".to_owned());
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err("expected ':' after JSON object key".to_owned());
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.contains_key(&key) {
                return Err(format!("duplicate JSON key `{key}`"));
            }
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}' in JSON object".to_owned()),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let start = self.pos;
        let mut has_escape = false;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let slice = &self.bytes[start..self.pos];
                self.pos += 1;
                if !has_escape {
                    let s =
                        std::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in JSON string")?;
                    return Ok(s.to_owned());
                }
                return unescape_json_bytes(slice);
            }
            if b < 0x20 {
                return Err("unescaped control character in JSON string".to_owned());
            }
            if b == b'\\' {
                has_escape = true;
                let Some(next_pos) = self.pos.checked_add(1) else {
                    return Err("incomplete escape sequence in JSON string".to_owned());
                };
                let Some(&next_b) = self.bytes.get(next_pos) else {
                    return Err("incomplete escape sequence in JSON string".to_owned());
                };
                if next_b < 0x20 {
                    return Err("unescaped control character in JSON string".to_owned());
                }
                let Some(after) = next_pos.checked_add(1) else {
                    return Err("incomplete escape sequence in JSON string".to_owned());
                };
                self.pos = after;
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        let negative = self.bytes.get(self.pos) == Some(&b'-');
        if negative {
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON number".to_owned()),
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err("invalid JSON fraction".to_owned());
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err("invalid JSON exponent".to_owned());
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number")?;
        if negative || is_float {
            let val: f64 = raw.parse().map_err(|_| "invalid JSON number".to_owned())?;
            if !val.is_finite() {
                return Err("non-finite JSON number".to_owned());
            }
            return Ok(JsonVal::Float);
        }
        let int_str = std::str::from_utf8(&self.bytes[int_start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON integer")?;
        match int_str.parse::<u64>() {
            Ok(v) => Ok(JsonVal::Int(v)),
            Err(_) => Ok(JsonVal::Float),
        }
    }
}

fn unescape_json_bytes(slice: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in JSON string")?;
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let esc = chars
            .next()
            .ok_or_else(|| "incomplete escape sequence in JSON string".to_owned())?;
        match esc {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            '/' => out.push('/'),
            'b' => out.push('\u{0008}'),
            'f' => out.push('\u{000C}'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'u' => {
                let code = parse_hex4(&mut chars)?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if chars.next() != Some('\\') || chars.next() != Some('u') {
                        return Err("unpaired UTF-16 surrogate in JSON string".to_owned());
                    }
                    let low = parse_hex4(&mut chars)?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err("invalid low UTF-16 surrogate in JSON string".to_owned());
                    }
                    let scalar = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                    let ch = char::from_u32(scalar)
                        .ok_or_else(|| "invalid Unicode scalar in JSON string".to_owned())?;
                    out.push(ch);
                } else {
                    let ch = char::from_u32(code)
                        .ok_or_else(|| "invalid Unicode codepoint in JSON string".to_owned())?;
                    out.push(ch);
                }
            }
            other => return Err(format!("invalid JSON escape '\\{other}'")),
        }
    }
    Ok(out)
}

fn parse_hex4(chars: &mut std::str::Chars<'_>) -> Result<u32, String> {
    let mut val = 0u32;
    for _ in 0..4 {
        let ch = chars
            .next()
            .ok_or_else(|| "truncated \\uXXXX escape in JSON string".to_owned())?;
        let digit = ch
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit in \\uXXXX escape".to_owned())?;
        val = (val << 4) | digit;
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_is_strictly_disabled() {
        let default_policy = PluginPolicy::default();
        assert!(!default_policy.enabled);
        assert_eq!(default_policy, PluginPolicy::disabled());
        assert!(!default_policy.require_sha256);
        assert_eq!(
            default_policy.max_library_bytes,
            DEFAULT_MAX_PLUGIN_FILE_BYTES
        );
        assert_eq!(
            default_policy.allowed_capabilities,
            AlPluginCapabilities::ALL
        );

        let opt_in = PluginPolicy::opt_in_default().with_require_sha256(true);
        assert!(opt_in.enabled);
        assert!(opt_in.require_sha256);
    }

    #[test]
    fn parses_valid_plugin_manifest_with_optional_fields() {
        let json = r#"{
            "id": "fsr3-adapter",
            "name": "FSR 3 Adapter",
            "version": "1.2.0",
            "abi_version": 1,
            "entry_library": "libfsr3_adapter.so",
            "capabilities": ["upscaler", "telemetry"],
            "sha256": "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855",
            "enabled": true
        }"#;
        let manifest = PluginManifest::parse_str(json).expect("valid manifest");
        assert_eq!(manifest.id, "fsr3-adapter");
        assert_eq!(manifest.name, "FSR 3 Adapter");
        assert_eq!(manifest.version, "1.2.0");
        assert_eq!(manifest.abi_version, AL_PLUGIN_ABI_VERSION);
        assert_eq!(manifest.entry_library, "libfsr3_adapter.so");
        assert_eq!(
            manifest.capabilities,
            AlPluginCapabilities::UPSCALER | AlPluginCapabilities::TELEMETRY
        );
        assert_eq!(
            manifest.sha256.as_deref(),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert!(manifest.enabled);

        // Minimal manifest defaults `enabled` to true and `sha256` to None.
        let minimal = r#"{
            "id": "hud_overlay",
            "name": "HUD Overlay",
            "version": "0.1.0",
            "abi_version": 1,
            "entry_library": "hud_overlay.dll",
            "capabilities": ["overlay", "input"]
        }"#;
        let m2 = PluginManifest::parse_str(minimal).expect("minimal manifest");
        assert!(m2.enabled);
        assert!(m2.sha256.is_none());
        assert_eq!(
            m2.capabilities,
            AlPluginCapabilities::OVERLAY | AlPluginCapabilities::INPUT
        );
    }

    #[test]
    fn rejects_invalid_manifests_traversal_abi_caps_duplicates_and_sha256() {
        // Missing required fields.
        let missing_id = r#"{"name":"X","version":"1.0","abi_version":1,"entry_library":"x.dll","capabilities":["overlay"]}"#;
        assert_eq!(
            PluginManifest::parse_str(missing_id).unwrap_err().kind(),
            ErrorKind::ParseError
        );

        // Major ABI version mismatch.
        let bad_abi = r#"{"id":"x","name":"X","version":"1.0","abi_version":99,"entry_library":"x.dll","capabilities":["overlay"]}"#;
        assert_eq!(
            PluginManifest::parse_str(bad_abi).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        // ABI v2 manifest with import_provider + runtime_ext + vfs_overlay + import_override parses cleanly.
        let v2_json = r#"{"id":"sample-ext","name":"Sample Ext","version":"2.0.0","abi_version":2,"entry_library":"sample_ext.dll","capabilities":["import_provider","runtime_ext","vfs_overlay","import_override"]}"#;
        let v2_manifest = PluginManifest::parse_str(v2_json).expect("valid v2 manifest");
        assert_eq!(v2_manifest.abi_version, AL_PLUGIN_ABI_V2);
        assert_eq!(
            v2_manifest.capabilities,
            AlPluginCapabilities::IMPORT_PROVIDER
                | AlPluginCapabilities::RUNTIME_EXT
                | AlPluginCapabilities::VFS_OVERLAY
                | AlPluginCapabilities::IMPORT_OVERRIDE
        );

        // Path traversal / absolute paths / slashes in entry_library.
        for bad_entry in [
            "../evil.dll",
            "..\\evil.dll",
            "/tmp/evil.so",
            "C:\\Windows\\evil.dll",
            "sub/evil.so",
            "sub\\evil.dll",
            ".",
            "..",
        ] {
            let json = format!(
                r#"{{"id":"x","name":"X","version":"1.0","abi_version":1,"entry_library":"{}","capabilities":["overlay"]}}"#,
                bad_entry.replace('\\', "\\\\")
            );
            let err = PluginManifest::parse_str(&json)
                .expect_err(&format!("must reject entry_library `{bad_entry}`"));
            assert_eq!(err.kind(), ErrorKind::PolicyViolation);
        }

        // Unknown capability.
        let bad_cap = r#"{"id":"x","name":"X","version":"1.0","abi_version":1,"entry_library":"x.dll","capabilities":["kernel_hook"]}"#;
        assert_eq!(
            PluginManifest::parse_str(bad_cap).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        // Invalid SHA-256 format.
        let bad_sha = r#"{"id":"x","name":"X","version":"1.0","abi_version":1,"entry_library":"x.dll","capabilities":["telemetry"],"sha256":"deadbeef"}"#;
        assert_eq!(
            PluginManifest::parse_str(bad_sha).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        // Duplicate ID rejection.
        let m1 = PluginManifest::parse_str(
            r#"{"id":"dup","name":"One","version":"1.0","abi_version":1,"entry_library":"one.dll","capabilities":["overlay"]}"#,
        )
        .unwrap();
        let m2 = PluginManifest::parse_str(
            r#"{"id":"dup","name":"Two","version":"1.0","abi_version":1,"entry_library":"two.dll","capabilities":["input"]}"#,
        )
        .unwrap();
        assert_eq!(
            validate_unique_manifest_ids([&m1, &m2]).unwrap_err().kind(),
            ErrorKind::PolicyViolation
        );

        // SHA-256 mismatch verification.
        let expected_empty = sha256_hex(b"hello");
        assert!(verify_bytes_sha256(b"hello", &expected_empty).is_ok());
        assert_eq!(
            verify_bytes_sha256(b"world", &expected_empty)
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );
    }

    #[test]
    fn validates_c_abi_info_and_vtable() {
        let info = AlPluginInfo {
            abi_version: AL_PLUGIN_ABI_VERSION,
            magic: AL_PLUGIN_MAGIC,
            struct_size: size_of::<AlPluginInfo>() as u32,
            capabilities: (AlPluginCapabilities::UPSCALER | AlPluginCapabilities::TELEMETRY).bits(),
            name: c"Sample Upscaler".as_ptr(),
            version: c"1.0.0".as_ptr(),
            author: c"AnotherLayer Contributors".as_ptr(),
            license: c"MIT".as_ptr(),
        };
        let vtable = AlPluginVtable {
            struct_size: size_of::<AlPluginVtable>() as u32,
            init: None,
            shutdown: None,
            on_frame_end: None,
            poll_input: None,
        };
        // SAFETY: All pointers in `info` point to static C strings.
        let validated = unsafe { validate_plugin_info_and_vtable(&info, &vtable) }
            .expect("valid C-ABI descriptor");
        assert_eq!(validated.name, "Sample Upscaler");
        assert_eq!(validated.version, "1.0.0");
        assert_eq!(validated.author, "AnotherLayer Contributors");
        assert_eq!(validated.license, "MIT");
        assert_eq!(
            validated.capabilities,
            AlPluginCapabilities::UPSCALER | AlPluginCapabilities::TELEMETRY
        );

        // Reject bad magic and ABI mismatch.
        let mut bad_magic = info;
        bad_magic.magic = 0xDEAD_BEEF;
        // SAFETY: Static C strings remain valid.
        assert_eq!(
            unsafe { validate_plugin_info_and_vtable(&bad_magic, &vtable) }
                .unwrap_err()
                .kind(),
            ErrorKind::ParseError
        );

        let mut bad_abi = info;
        bad_abi.abi_version = 99;
        // SAFETY: Static C strings remain valid.
        assert_eq!(
            unsafe { validate_plugin_info_and_vtable(&bad_abi, &vtable) }
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // Validate ABI v2 info + vtable.
        let info_v2 = AlPluginInfo {
            abi_version: AL_PLUGIN_ABI_V2,
            magic: AL_PLUGIN_MAGIC,
            struct_size: size_of::<AlPluginInfo>() as u32,
            capabilities: (AlPluginCapabilities::IMPORT_PROVIDER
                | AlPluginCapabilities::RUNTIME_EXT)
                .bits(),
            name: c"Sample Import Provider".as_ptr(),
            version: c"2.0.0".as_ptr(),
            author: c"AnotherLayer Contributors".as_ptr(),
            license: c"MIT".as_ptr(),
        };
        let vtable_v2 = AlPluginVtableV2 {
            struct_size: size_of::<AlPluginVtableV2>() as u32,
            init: None,
            shutdown: None,
            on_frame_end: None,
            poll_input: None,
            resolve_import: None,
            on_guest_start: None,
            on_guest_exit: None,
            resolve_vfs_path: None,
        };
        // SAFETY: All pointers in `info_v2` point to static C strings.
        let validated_v2 = unsafe { validate_plugin_info_and_vtable_v2(&info_v2, &vtable_v2) }
            .expect("valid v2 C-ABI descriptor");
        assert_eq!(validated_v2.abi_version, AL_PLUGIN_ABI_V2);
        assert_eq!(
            validated_v2.capabilities,
            AlPluginCapabilities::IMPORT_PROVIDER | AlPluginCapabilities::RUNTIME_EXT
        );

        // Backward compatibility: Entry #962 base v2 vtable size (64 bytes on 64-bit) still validates.
        let mut base_vtable_v2 = vtable_v2;
        base_vtable_v2.struct_size = AL_PLUGIN_VTABLE_V2_BASE_SIZE as u32;
        // SAFETY: All pointers in `info_v2` point to static C strings.
        let validated_base =
            unsafe { validate_plugin_info_and_vtable_v2(&info_v2, &base_vtable_v2) }
                .expect("base v2 struct_size must remain valid");
        assert_eq!(validated_base.abi_version, AL_PLUGIN_ABI_V2);
    }

    #[test]
    fn host_services_resolve_builtin_import_preserves_abi_layout() {
        unsafe extern "C" fn dummy_resolver(
            _dll_utf8: *const u8,
            _dll_len: usize,
            _sym_utf8: *const u8,
            _sym_len: usize,
        ) -> *const c_void {
            std::ptr::null()
        }

        let host = AlHostServices::new_v2(c"0.1.0", Some(noop_host_log))
            .with_resolve_builtin_import(Some(dummy_resolver));
        assert_eq!(host.abi_version, AL_PLUGIN_ABI_V2);
        assert_eq!(host.struct_size as usize, size_of::<AlHostServices>());
        assert!(host.resolve_builtin_import.is_some());
        assert_eq!(host.reserved, [0; 3]);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<AlHostServices>(), 56);
            assert_eq!(offset_of!(AlHostServices, resolve_builtin_import), 24);
            assert_eq!(offset_of!(AlHostServices, reserved), 32);
        }
    }
}
