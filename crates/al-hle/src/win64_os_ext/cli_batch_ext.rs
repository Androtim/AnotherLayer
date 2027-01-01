//! Sandboxed pure-Rust Win64 HLE extensions for CLI, console, security/SID,
//! locale, Restart Manager, and Winsock2 poll/socket imports (`glfw3.dll`,
//! `fd.exe`, `bat.exe`, `duckdb.exe`, and `uv.exe`).
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname reads, and zero GPU/Vulkan dependencies.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/aclapi/nf-aclapi-getnamedsecurityinfow
// Spec: https://learn.microsoft.com/en-us/windows/console/console-functions
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/restartmanager/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsock2/nf-winsock2-wsapoll

use super::api_set_ext::{
    build_sid_bytes, parse_guest_sid, synthetic_everyone_sid, synthetic_primary_group_sid,
    synthetic_user_sid,
};
use super::godot_kernel32_batch6::{ConsoleScreenBufferInfo, Coord, SmallRect};
use super::sdl3_raylib_wgpu::lc_map_string_w_impl;
use super::{
    default_os_ext, read_wstr_bounded, ERROR_ACCESS_DENIED, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use crate::winsock_sandbox::{WinsockSandbox, SOCKET_ERROR, WSAEINVAL};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const RSTRTMGR_DLL: &str = "rstrtmgr.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const WSAEFAULT: i32 = 10014;

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const CURRENT_PROCESS_PSEUDO: usize = usize::MAX;
const CURRENT_THREAD_PSEUDO: usize = usize::MAX - 1;

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_BAD_ARGUMENTS: u32 = 160;
const ERROR_NO_TOKEN: u32 = 1008;
const ERROR_INVALID_SID: u32 = 1337;

const CONSOLE_TEXTMODE_BUFFER: u32 = 1;
const SCREEN_BUFFER_HANDLE_BASE: usize = 0xC005_0001;
const SE_SELF_RELATIVE: u16 = 0x8000;
const SE_DACL_PRESENT: u16 = 0x0004;
const ACL_REVISION: u8 = 2;
const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const GENERIC_EXECUTE: u32 = 0x2000_0000;
const GENERIC_ALL: u32 = 0x1000_0000;
const MAXIMUM_ALLOWED: u32 = 0x0200_0000;

const FILE_READ_DATA: u32 = 0x0001;
const FILE_WRITE_DATA: u32 = 0x0002;
const FILE_APPEND_DATA: u32 = 0x0004;
const FILE_READ_EA: u32 = 0x0008;
const FILE_WRITE_EA: u32 = 0x0010;
const FILE_EXECUTE: u32 = 0x0020;
const FILE_READ_ATTRIBUTES: u32 = 0x0080;
const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
const STANDARD_RIGHTS_READ: u32 = 0x0002_0000;
const SYNCHRONIZE: u32 = 0x0010_0000;
const FILE_GENERIC_READ_MASK: u32 =
    STANDARD_RIGHTS_READ | FILE_READ_DATA | FILE_READ_EA | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
const FILE_GENERIC_WRITE_MASK: u32 = STANDARD_RIGHTS_READ
    | FILE_WRITE_DATA
    | FILE_APPEND_DATA
    | FILE_WRITE_EA
    | FILE_WRITE_ATTRIBUTES
    | SYNCHRONIZE;
const FILE_GENERIC_EXECUTE_MASK: u32 =
    STANDARD_RIGHTS_READ | FILE_EXECUTE | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
const FILE_ALL_ACCESS_MASK: u32 = 0x001F_01FF;

const SANDBOX_VOLUME_LABEL: &str = "AnotherLayer";
const SANDBOX_FS_NAME: &str = "NTFS";
const SANDBOX_VOLUME_SERIAL: u32 = 0x414C_0001;
const SANDBOX_FS_FLAGS: u32 = 0x0007_00FF;
const FALLBACK_PHYS_MEM_KB: u64 = 16 * 1024 * 1024;

#[cfg(target_arch = "x86_64")]
macro_rules! cli_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! cli_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type LocaleEnumProcW = unsafe extern "win64" fn(*const u16) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type LocaleEnumProcW = unsafe extern "system" fn(*const u16) -> i32;

/// Win32 `GENERIC_MAPPING` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenericMapping {
    pub generic_read: u32,
    pub generic_write: u32,
    pub generic_execute: u32,
    pub generic_all: u32,
}

/// Win32 `CONSOLE_CURSOR_INFO` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleCursorInfo {
    pub dw_size: u32,
    pub b_visible: i32,
}

/// Win32 `WSAPOLLFD` layout on Win64 (`16` bytes with tail padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WsaPollFd {
    pub fd: u64,
    pub events: i16,
    pub revents: i16,
}

const _: () = assert!(std::mem::size_of::<GenericMapping>() == 16);
const _: () = assert!(std::mem::size_of::<ConsoleCursorInfo>() == 8);
const _: () = assert!(std::mem::size_of::<WsaPollFd>() == 16);

/// Runtime hooks bridging `cli_batch_ext` to an active `al-runtime` process.
#[derive(Debug, Clone, Copy)]
pub struct CliBatchRuntimeHooks {
    pub alloc_local: fn(usize) -> *mut u8,
    pub exit_if_process_exiting: Option<fn()>,
}

#[derive(Debug, Clone)]
struct ConsoleBufferState {
    size: Coord,
    cursor_pos: Coord,
    cursor_info: ConsoleCursorInfo,
    window: SmallRect,
    attributes: u16,
    chars: BTreeMap<(i16, i16), u16>,
}

impl Default for ConsoleBufferState {
    fn default() -> Self {
        Self {
            size: Coord { x: 120, y: 9001 },
            cursor_pos: Coord { x: 0, y: 0 },
            cursor_info: ConsoleCursorInfo {
                dw_size: 25,
                b_visible: 1,
            },
            window: SmallRect {
                left: 0,
                top: 0,
                right: 119,
                bottom: 29,
            },
            attributes: 0x07,
            chars: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Default)]
struct RmSessionEntry {
    resources: Vec<String>,
}

#[derive(Debug)]
struct OwnedAlloc {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: Tracked allocations are owned exclusively by `CliBatchState` under a `Mutex`
// and freed when the state is reset or dropped.
unsafe impl Send for OwnedAlloc {}

/// Stateful sandboxed HLE store for `cli_batch_ext`.
#[derive(Debug)]
pub struct CliBatchState {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_winsock: RwLock<Option<Arc<WinsockSandbox>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    runtime_hooks: RwLock<Option<CliBatchRuntimeHooks>>,
    last_error_fallback: AtomicU32,
    next_screen_buffer: AtomicUsize,
    active_screen_buffer: AtomicUsize,
    screen_buffers: Mutex<BTreeMap<usize, ConsoleBufferState>>,
    next_rm_session: AtomicU32,
    rm_sessions: Mutex<BTreeMap<u32, RmSessionEntry>>,
    fallback_allocs: Mutex<Vec<OwnedAlloc>>,
    fallback_winsock: WinsockSandbox,
}

impl Default for CliBatchState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CliBatchState {
    fn drop(&mut self) {
        self.clear_fallback_allocs();
    }
}

impl CliBatchState {
    /// Creates a new isolated `CliBatchState`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            attached_winsock: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            runtime_hooks: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            next_screen_buffer: AtomicUsize::new(SCREEN_BUFFER_HANDLE_BASE),
            active_screen_buffer: AtomicUsize::new(0),
            screen_buffers: Mutex::new(BTreeMap::new()),
            next_rm_session: AtomicU32::new(1),
            rm_sessions: Mutex::new(BTreeMap::new()),
            fallback_allocs: Mutex::new(Vec::new()),
            fallback_winsock: WinsockSandbox::new(),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`] for sandboxed path checks.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional [`WinsockSandbox`] for `WSASocketW` / `WSAPoll`.
    pub fn attach_winsock(&self, winsock: Arc<WinsockSandbox>) {
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(winsock);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Attaches runtime hooks for `LocalAlloc`-compatible allocations.
    pub fn attach_runtime_hooks(&self, hooks: CliBatchRuntimeHooks) {
        *self
            .runtime_hooks
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(hooks);
    }

    /// Detaches runtime-scoped hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .runtime_hooks
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets transient console buffers, Restart Manager sessions, and fallback allocations.
    pub fn reset(&self) {
        self.active_screen_buffer.store(0, Ordering::Release);
        self.screen_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.rm_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.clear_fallback_allocs();
    }

    /// Returns the most recent Win32 error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Returns the count of currently open Restart Manager sessions.
    #[must_use]
    pub fn active_rm_session_count(&self) -> usize {
        self.rm_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the current active console screen buffer handle (`0` if default).
    #[must_use]
    pub fn active_console_buffer(&self) -> usize {
        self.active_screen_buffer.load(Ordering::Acquire)
    }

    pub(crate) fn set_console_buffer_size(&self, h: *mut c_void, x: i16, y: i16) -> bool {
        self.with_console_output_mut(h, |buf| {
            buf.size = Coord { x, y };
            buf.chars.retain(|&(cx, cy), _| cx < x && cy < y);
        })
        .is_some()
    }

    pub(crate) fn console_buffer_info(
        &self,
        h: *mut c_void,
    ) -> Option<(Coord, Coord, SmallRect, u16)> {
        let key = h as usize;
        if h.is_null() || key == INVALID_HANDLE_VAL {
            return None;
        }
        let buffers = self
            .screen_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        buffers
            .get(&key)
            .map(|b| (b.size, b.cursor_pos, b.window, b.attributes))
    }

    pub(crate) fn has_rm_session(&self, handle: u32) -> bool {
        self.rm_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
    }

    fn clear_fallback_allocs(&self) {
        let mut allocs = self
            .fallback_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for item in allocs.drain(..) {
            // SAFETY: Allocated with `alloc_zeroed(item.layout)`.
            unsafe { dealloc(item.ptr, item.layout) };
        }
    }

    pub(super) fn alloc_local_zeroed(&self, size: usize) -> *mut u8 {
        let bytes = size.max(1);
        if let Some(hooks) = *self
            .runtime_hooks
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return (hooks.alloc_local)(bytes);
        }
        let Ok(layout) = Layout::from_size_align(bytes, 8) else {
            return ptr::null_mut();
        };
        // SAFETY: `bytes >= 1` and alignment is a valid power of two.
        let p = unsafe { alloc_zeroed(layout) };
        if !p.is_null() {
            self.fallback_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(OwnedAlloc { ptr: p, layout });
        }
        p
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
        }
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn recorder_clone(&self) -> FlightRecorder {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            return (**rec).clone();
        }
        FlightRecorder::new(ProvenanceMetadata::new(
            "cli-batch-ext",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn with_console_output_mut<R>(
        &self,
        h: *mut c_void,
        f: impl FnOnce(&mut ConsoleBufferState) -> R,
    ) -> Option<R> {
        let key = h as usize;
        if h.is_null() || key == INVALID_HANDLE_VAL {
            return None;
        }
        let mut buffers = self
            .screen_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = buffers.get_mut(&key) {
            return Some(f(entry));
        }
        drop(buffers);
        if default_os_ext()
            .godot_kernel32_batch6
            .is_valid_console_output_handle(h)
        {
            let mut buffers = self
                .screen_buffers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = buffers.entry(key).or_insert_with(|| {
                let mut def = ConsoleBufferState::default();
                let mut info = ConsoleScreenBufferInfo {
                    dw_size: def.size,
                    dw_cursor_position: def.cursor_pos,
                    w_attributes: def.attributes,
                    sr_window: def.window,
                    dw_maximum_window_size: Coord { x: 120, y: 30 },
                };
                let _ = &mut info;
                def.attributes = default_os_ext().godot_kernel32_batch6.console_attributes();
                def
            });
            return Some(f(entry));
        }
        None
    }

    pub(crate) fn is_console_output_handle(&self, h: *mut c_void) -> bool {
        let key = h as usize;
        if h.is_null() || key == INVALID_HANDLE_VAL {
            return false;
        }
        if self
            .screen_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&key)
        {
            return true;
        }
        default_os_ext()
            .godot_kernel32_batch6
            .is_valid_console_output_handle(h)
    }

    fn is_valid_console_input(&self, h: *mut c_void) -> bool {
        default_os_ext()
            .godot_kernel32_batch6
            .is_valid_console_input_handle(h)
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn map_generic_rights(mask: u32, mapping: GenericMapping) -> u32 {
    let mut out = mask;
    if (out & GENERIC_READ) != 0 {
        out |= mapping.generic_read;
    }
    if (out & GENERIC_WRITE) != 0 {
        out |= mapping.generic_write;
    }
    if (out & GENERIC_EXECUTE) != 0 {
        out |= mapping.generic_execute;
    }
    if (out & GENERIC_ALL) != 0 {
        out |= mapping.generic_all;
    }
    out & !(GENERIC_READ | GENERIC_WRITE | GENERIC_EXECUTE | GENERIC_ALL)
}

fn resolve_sandbox_file_access(st: &CliBatchState, guest_path: &str) -> Result<u32, u32> {
    let resolved: Option<PathBuf> = {
        let vfs_guard = st
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        vfs_guard
            .as_ref()
            .and_then(|vfs| vfs.resolve_guest_path(guest_path).ok().map(|(_, p)| p))
    };
    let candidate = resolved.unwrap_or_else(|| PathBuf::from(guest_path));
    if let Ok(meta) = fs::metadata(&candidate) {
        let mut mask = FILE_GENERIC_READ_MASK;
        if !meta.permissions().readonly() {
            mask |= FILE_GENERIC_WRITE_MASK;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode();
            if meta.is_dir() || (mode & 0o111) != 0 {
                mask |= FILE_GENERIC_EXECUTE_MASK;
            }
            if (mode & 0o222) == 0 {
                mask &=
                    !(FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA | FILE_WRITE_ATTRIBUTES);
            }
            if (mode & 0o444) == 0 {
                mask &= !(FILE_READ_DATA | FILE_READ_EA | FILE_READ_ATTRIBUTES);
            }
        }
        #[cfg(not(unix))]
        {
            if meta.is_dir()
                || candidate
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| {
                        matches!(
                            ext.to_ascii_lowercase().as_str(),
                            "exe" | "dll" | "bat" | "cmd"
                        )
                    })
            {
                mask |= FILE_GENERIC_EXECUTE_MASK;
            }
        }
        return Ok(mask | 0x001F_0000);
    }
    if guest_path.is_empty() {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    // Virtual / non-host path inside the sandbox defaults to standard user access.
    Ok(FILE_ALL_ACCESS_MASK)
}

pub(super) fn well_known_sid_bytes(well_known_type: u32) -> Option<Vec<u8>> {
    match well_known_type {
        0 => Some(build_sid_bytes([0, 0, 0, 0, 0, 0], &[0])), // WinNullSid
        1 => Some(synthetic_everyone_sid()),                  // WinWorldSid
        2 => Some(build_sid_bytes([0, 0, 0, 0, 0, 2], &[0])), // WinLocalSid
        3 => Some(build_sid_bytes([0, 0, 0, 0, 0, 3], &[0])), // WinCreatorOwnerSid
        4 => Some(build_sid_bytes([0, 0, 0, 0, 0, 3], &[1])), // WinCreatorGroupSid
        7 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[])),  // WinNtAuthoritySid
        17 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[11])), // WinAuthenticatedUserSid
        22 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[18])), // WinLocalSystemSid
        23 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[19])), // WinLocalServiceSid
        24 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[20])), // WinNetworkServiceSid
        25 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[32])), // WinBuiltinDomainSid
        26 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[32, 544])), // WinBuiltinAdministratorsSid
        27 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[32, 545])), // WinBuiltinUsersSid
        28 => Some(build_sid_bytes([0, 0, 0, 0, 0, 5], &[32, 546])), // WinBuiltinGuestsSid
        65 => Some(build_sid_bytes([0, 0, 0, 0, 0, 16], &[0x1000])), // WinLowLabelSid
        66 => Some(build_sid_bytes([0, 0, 0, 0, 0, 16], &[0x2000])), // WinMediumLabelSid
        67 => Some(build_sid_bytes([0, 0, 0, 0, 0, 16], &[0x3000])), // WinHighLabelSid
        68 => Some(build_sid_bytes([0, 0, 0, 0, 0, 16], &[0x4000])), // WinSystemLabelSid
        _ => None,
    }
}

fn write_wide_str_checked(buf: *mut u16, cap_units: u32, text: &str) -> Result<(), u32> {
    if buf.is_null() {
        return Ok(());
    }
    if !is_valid_guest_mut_ptr(buf) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut units: Vec<u16> = text.encode_utf16().collect();
    units.push(0);
    if (cap_units as usize) < units.len() {
        return Err(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: Caller passed a writable buffer of at least `cap_units` `u16` elements.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len()) };
    Ok(())
}

// ---- 1. advapi32.dll Security / SID / AccessCheck (9 symbols) ----

cli_abi_fn!(pub hle_is_valid_sid(p_sid: *const c_void) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "IsValidSid", HleCallDisposition::Handled);
    if unsafe { parse_guest_sid(p_sid) }.is_some() {
        1
    } else {
        0
    }
});

cli_abi_fn!(pub hle_get_sid_identifier_authority(p_sid: *const c_void) -> *const [u8; 6] {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSidIdentifierAuthority",
        HleCallDisposition::Handled,
    );
    if unsafe { parse_guest_sid(p_sid) }.is_none() {
        st.set_last_error(ERROR_INVALID_SID);
        return ptr::null();
    }
    st.set_last_error(ERROR_SUCCESS);
    // SAFETY: Offset +2 inside a valid SID is the 6-byte `SID_IDENTIFIER_AUTHORITY`.
    unsafe { p_sid.cast::<u8>().add(2).cast::<[u8; 6]>() }
});

cli_abi_fn!(pub hle_equal_sid(p_sid1: *const c_void, p_sid2: *const c_void) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "EqualSid", HleCallDisposition::Handled);
    let (Some(a), Some(b)) = (unsafe { parse_guest_sid(p_sid1) }, unsafe {
        parse_guest_sid(p_sid2)
    }) else {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    };
    st.set_last_error(ERROR_SUCCESS);
    i32::from(a == b)
});

cli_abi_fn!(pub hle_is_well_known_sid(p_sid: *const c_void, well_known_sid_type: u32) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "IsWellKnownSid", HleCallDisposition::Handled);
    let Some((auth, subs)) = (unsafe { parse_guest_sid(p_sid) }) else {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    };
    let Some(expected) = well_known_sid_bytes(well_known_sid_type) else {
        return 0;
    };
    let actual = build_sid_bytes(auth, &subs);
    st.set_last_error(ERROR_SUCCESS);
    i32::from(actual == expected)
});

cli_abi_fn!(pub hle_impersonate_self(impersonation_level: u32) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "ImpersonateSelf", HleCallDisposition::Handled);
    if impersonation_level > 3 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    default_os_ext().alacritty_ext.set_impersonating(true);
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_open_thread_token(
    thread_handle: *mut c_void,
    desired_access: u32,
    _open_as_self: i32,
    token_handle: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "OpenThreadToken", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(token_handle) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(token_handle, ptr::null_mut()) };
    if thread_handle.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if desired_access == 0 {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    if !default_os_ext().alacritty_ext.is_impersonating() {
        st.set_last_error(ERROR_NO_TOKEN);
        return 0;
    }
    let handle = default_os_ext()
        .api_set_ext
        .alloc_synthetic_token(desired_access);
    // SAFETY: Validated writable output pointer above.
    unsafe { ptr::write_unaligned(token_handle, handle) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_map_generic_mask(
    access_mask: *mut u32,
    generic_mapping: *const GenericMapping,
) -> () {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "MapGenericMask", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(access_mask) || !is_valid_guest_ptr(generic_mapping) {
        return;
    }
    // SAFETY: Validated guest pointers for `u32` and `GenericMapping`.
    let mask = unsafe { ptr::read_unaligned(access_mask) };
    let mapping = unsafe { ptr::read_unaligned(generic_mapping) };
    let mapped = map_generic_rights(mask, mapping);
    unsafe { ptr::write_unaligned(access_mask, mapped) };
});

cli_abi_fn!(pub hle_get_named_security_info_w(
    p_object_name: *const u16,
    _object_type: u32,
    security_info: u32,
    ppsid_owner: *mut *mut c_void,
    ppsid_group: *mut *mut c_void,
    pp_dacl: *mut *mut c_void,
    pp_sacl: *mut *mut c_void,
    pp_security_descriptor: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetNamedSecurityInfoW",
        HleCallDisposition::Handled,
    );
    if !pp_security_descriptor.is_null() && !is_valid_guest_mut_ptr(pp_security_descriptor) {
        return ERROR_INVALID_PARAMETER;
    }
    if !pp_security_descriptor.is_null() {
        unsafe { ptr::write_unaligned(pp_security_descriptor, ptr::null_mut()) };
    }
    for out in [ppsid_owner, ppsid_group, pp_dacl, pp_sacl] {
        if !out.is_null() {
            if !is_valid_guest_mut_ptr(out) {
                return ERROR_INVALID_PARAMETER;
            }
            unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
        }
    }
    let Some(name) = (unsafe { read_wstr_bounded(p_object_name, 32_768) }) else {
        return ERROR_INVALID_PARAMETER;
    };
    let granted_mask = match resolve_sandbox_file_access(st, &name) {
        Ok(m) => m,
        Err(e) => return e,
    };

    let owner_sid = synthetic_user_sid();
    let group_sid = synthetic_primary_group_sid();
    let ace_size = (8usize + owner_sid.len()) as u16;
    let acl_size = (8usize + usize::from(ace_size)) as u16;

    // Self-relative SECURITY_DESCRIPTOR: 20-byte header + owner SID + group SID + DACL.
    let owner_off = 20usize;
    let group_off = owner_off + owner_sid.len();
    let dacl_off = group_off + group_sid.len();
    let total_bytes = dacl_off + usize::from(acl_size);

    let sd_ptr = st.alloc_local_zeroed(total_bytes);
    if sd_ptr.is_null() {
        return ERROR_INVALID_PARAMETER;
    }

    // SAFETY: `sd_ptr` points to `total_bytes` writable zeroed bytes.
    unsafe {
        let base = sd_ptr as usize;
        // SECURITY_DESCRIPTOR_RELATIVE header
        *sd_ptr = 1; // Revision
        *sd_ptr.add(1) = 0; // Sbz1
        let control = SE_SELF_RELATIVE | SE_DACL_PRESENT;
        ptr::write_unaligned(sd_ptr.add(2).cast::<u16>(), control);
        ptr::write_unaligned(sd_ptr.add(4).cast::<u32>(), owner_off as u32);
        ptr::write_unaligned(sd_ptr.add(8).cast::<u32>(), group_off as u32);
        ptr::write_unaligned(sd_ptr.add(12).cast::<u32>(), 0u32); // Sacl
        ptr::write_unaligned(sd_ptr.add(16).cast::<u32>(), dacl_off as u32);

        ptr::copy_nonoverlapping(owner_sid.as_ptr(), sd_ptr.add(owner_off), owner_sid.len());
        ptr::copy_nonoverlapping(group_sid.as_ptr(), sd_ptr.add(group_off), group_sid.len());

        // ACL header (8 bytes)
        let acl = sd_ptr.add(dacl_off);
        *acl = ACL_REVISION;
        *acl.add(1) = 0;
        ptr::write_unaligned(acl.add(2).cast::<u16>(), acl_size);
        ptr::write_unaligned(acl.add(4).cast::<u16>(), 1u16); // AceCount = 1
        ptr::write_unaligned(acl.add(6).cast::<u16>(), 0u16);

        // ACCESS_ALLOWED_ACE header (8 bytes) + SID
        let ace = acl.add(8);
        *ace = ACCESS_ALLOWED_ACE_TYPE;
        *ace.add(1) = 0;
        ptr::write_unaligned(ace.add(2).cast::<u16>(), ace_size);
        ptr::write_unaligned(ace.add(4).cast::<u32>(), granted_mask);
        ptr::copy_nonoverlapping(owner_sid.as_ptr(), ace.add(8), owner_sid.len());

        if !ppsid_owner.is_null() && (security_info & 0x1) != 0 {
            ptr::write_unaligned(ppsid_owner, (base + owner_off) as *mut c_void);
        }
        if !ppsid_group.is_null() && (security_info & 0x2) != 0 {
            ptr::write_unaligned(ppsid_group, (base + group_off) as *mut c_void);
        }
        if !pp_dacl.is_null() && (security_info & 0x4) != 0 {
            ptr::write_unaligned(pp_dacl, (base + dacl_off) as *mut c_void);
        }
        if !pp_security_descriptor.is_null() {
            ptr::write_unaligned(pp_security_descriptor, sd_ptr.cast::<c_void>());
        }
    }
    ERROR_SUCCESS
});

unsafe fn dacl_allowed_mask_for_sd(p_sd: *const c_void) -> u32 {
    let base = p_sd.cast::<u8>();
    // SAFETY: Caller validated `p_sd` as a readable guest pointer.
    let revision = unsafe { ptr::read_unaligned(base) };
    if revision != 1 {
        return FILE_ALL_ACCESS_MASK;
    }
    let control = unsafe { ptr::read_unaligned(base.add(2).cast::<u16>()) };
    if (control & SE_DACL_PRESENT) == 0 {
        return FILE_ALL_ACCESS_MASK;
    }
    let dacl_ptr: *const u8 = if (control & SE_SELF_RELATIVE) != 0 {
        let dacl_off = unsafe { ptr::read_unaligned(base.add(16).cast::<u32>()) } as usize;
        if dacl_off == 0 {
            return FILE_ALL_ACCESS_MASK;
        }
        unsafe { base.add(dacl_off) }
    } else {
        // Absolute SECURITY_DESCRIPTOR on Win64 has `Dacl` pointer at offset 32.
        let p = unsafe { ptr::read_unaligned(base.add(32).cast::<usize>()) };
        if p < MIN_VALID_GUEST_PTR {
            return FILE_ALL_ACCESS_MASK;
        }
        p as *const u8
    };
    let ace_count = unsafe { ptr::read_unaligned(dacl_ptr.add(4).cast::<u16>()) };
    if ace_count == 0 {
        return 0;
    }
    let first_ace = unsafe { dacl_ptr.add(8) };
    let ace_type = unsafe { *first_ace };
    if ace_type == ACCESS_ALLOWED_ACE_TYPE {
        return unsafe { ptr::read_unaligned(first_ace.add(4).cast::<u32>()) };
    }
    FILE_ALL_ACCESS_MASK
}

cli_abi_fn!(pub hle_access_check(
    p_security_descriptor: *const c_void,
    client_token: *mut c_void,
    desired_access: u32,
    generic_mapping: *const GenericMapping,
    privilege_set: *mut c_void,
    privilege_set_length: *mut u32,
    granted_access: *mut u32,
    access_status: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(ADVAPI32_DLL, "AccessCheck", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(p_security_descriptor)
        || !is_valid_guest_ptr(generic_mapping)
        || !is_valid_guest_mut_ptr(privilege_set_length)
        || !is_valid_guest_mut_ptr(granted_access)
        || !is_valid_guest_mut_ptr(access_status)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if client_token.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let priv_len = unsafe { ptr::read_unaligned(privilege_set_length) };
    if privilege_set.is_null() || !is_valid_guest_mut_ptr(privilege_set) || priv_len < 8 {
        unsafe { ptr::write_unaligned(privilege_set_length, 20) };
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }

    // Zero PRIVILEGE_SET header (PrivilegeCount = 0, Control = 0).
    unsafe {
        ptr::write_bytes(privilege_set.cast::<u8>(), 0, 8);
        ptr::write_unaligned(privilege_set_length, 8);
    }

    let mapping = unsafe { ptr::read_unaligned(generic_mapping) };
    let allowed_mask = unsafe { dacl_allowed_mask_for_sd(p_security_descriptor) };

    if (desired_access & MAXIMUM_ALLOWED) != 0 {
        let granted = allowed_mask;
        unsafe {
            ptr::write_unaligned(granted_access, granted);
            ptr::write_unaligned(access_status, i32::from(granted != 0));
        }
        st.set_last_error(if granted != 0 {
            ERROR_SUCCESS
        } else {
            ERROR_ACCESS_DENIED
        });
        return 1;
    }

    let requested = map_generic_rights(desired_access, mapping);
    if (allowed_mask & requested) == requested {
        unsafe {
            ptr::write_unaligned(granted_access, requested);
            ptr::write_unaligned(access_status, 1);
        }
        st.set_last_error(ERROR_SUCCESS);
    } else {
        unsafe {
            ptr::write_unaligned(granted_access, 0);
            ptr::write_unaligned(access_status, 0);
        }
        st.set_last_error(ERROR_ACCESS_DENIED);
    }
    1
});

// ---- 2. kernel32.dll Console & Handle Extensions (11 symbols) ----

cli_abi_fn!(pub hle_get_console_cp() -> u32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(KERNEL32_DLL, "GetConsoleCP", HleCallDisposition::Handled);
    default_os_ext()
        .godot_kernel32_batch6
        .console_input_cp()
});

cli_abi_fn!(pub hle_get_number_of_console_input_events(
    h_console_input: *mut c_void,
    lpc_number_of_events: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNumberOfConsoleInputEvents",
        HleCallDisposition::Handled,
    );
    if !st.is_valid_console_input(h_console_input) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lpc_number_of_events) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let count = default_os_ext().cli_batch6_ext.console_input_count();
    // SAFETY: The caller supplies a writable DWORD, which need not be aligned.
    unsafe { ptr::write_unaligned(lpc_number_of_events, count) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_read_console_input_w(
    h_console_input: *mut c_void,
    lp_buffer: *mut c_void,
    n_length: u32,
    lp_number_of_events_read: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "ReadConsoleInputW",
        HleCallDisposition::Handled,
    );
    if !st.is_valid_console_input(h_console_input) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_number_of_events_read)
        || (n_length > 0 && !is_valid_guest_mut_ptr(lp_buffer))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // The virtual console returns immediately even when no records are available.
    // SAFETY: The caller supplies space for n_length records and a writable DWORD.
    // The address checks above only reject null and low pointers.
    unsafe {
        let count = default_os_ext()
            .cli_batch6_ext
            .copy_console_input(lp_buffer.cast(), n_length, true);
        ptr::write_unaligned(lp_number_of_events_read, count);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_create_console_screen_buffer(
    _dw_desired_access: u32,
    _dw_share_mode: u32,
    _lp_security_attributes: *const c_void,
    dw_flags: u32,
    _lp_screen_buffer_data: *const c_void,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateConsoleScreenBuffer",
        HleCallDisposition::Handled,
    );
    if dw_flags != CONSOLE_TEXTMODE_BUFFER {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    }
    let handle = st.next_screen_buffer.fetch_add(1, Ordering::Relaxed);
    st.screen_buffers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, ConsoleBufferState::default());
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

cli_abi_fn!(pub hle_set_console_active_screen_buffer(h_console_output: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetConsoleActiveScreenBuffer",
        HleCallDisposition::Handled,
    );
    let ok = st
        .with_console_output_mut(h_console_output, |_| {})
        .is_some();
    if !ok {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.active_screen_buffer
        .store(h_console_output as usize, Ordering::Release);
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_set_console_cursor_position(
    h_console_output: *mut c_void,
    dw_cursor_position: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetConsoleCursorPosition",
        HleCallDisposition::Handled,
    );
    let x = (dw_cursor_position & 0xFFFF) as i16;
    let y = ((dw_cursor_position >> 16) & 0xFFFF) as i16;
    if x < 0 || y < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(()) = st.with_console_output_mut(h_console_output, |buf| {
        buf.cursor_pos = Coord { x, y };
    }) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_get_console_cursor_info(
    h_console_output: *mut c_void,
    lp_console_cursor_info: *mut ConsoleCursorInfo,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetConsoleCursorInfo",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_console_cursor_info) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(info) = st.with_console_output_mut(h_console_output, |buf| buf.cursor_info) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    unsafe { ptr::write_unaligned(lp_console_cursor_info, info) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_set_console_cursor_info(
    h_console_output: *mut c_void,
    lp_console_cursor_info: *const ConsoleCursorInfo,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetConsoleCursorInfo",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_console_cursor_info) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let info = unsafe { ptr::read_unaligned(lp_console_cursor_info) };
    if info.dw_size == 0 || info.dw_size > 100 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(()) = st.with_console_output_mut(h_console_output, |buf| {
        buf.cursor_info = info;
    }) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_set_console_window_info(
    h_console_output: *mut c_void,
    b_absolute: i32,
    lp_console_window: *const SmallRect,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetConsoleWindowInfo",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_console_window) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let rect = unsafe { ptr::read_unaligned(lp_console_window) };
    let mut invalid_rect = false;
    let Some(()) = st.with_console_output_mut(h_console_output, |buf| {
        let next = if b_absolute != 0 {
            rect
        } else {
            SmallRect {
                left: buf.window.left.saturating_add(rect.left),
                top: buf.window.top.saturating_add(rect.top),
                right: buf.window.right.saturating_add(rect.right),
                bottom: buf.window.bottom.saturating_add(rect.bottom),
            }
        };
        if next.left < 0 || next.top < 0 || next.left > next.right || next.top > next.bottom {
            invalid_rect = true;
        } else {
            buf.window = next;
        }
    }) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if invalid_rect {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

fn fill_console_output_common(
    st: &CliBatchState,
    sym: &str,
    h_console_output: *mut c_void,
    n_length: u32,
    lp_written: *mut u32,
) -> i32 {
    st.record_call(KERNEL32_DLL, sym, HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_written) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(()) = st.with_console_output_mut(h_console_output, |_| {}) else {
        unsafe { ptr::write_unaligned(lp_written, 0) };
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    unsafe { ptr::write_unaligned(lp_written, n_length) };
    st.set_last_error(ERROR_SUCCESS);
    1
}

cli_abi_fn!(pub hle_fill_console_output_character_a(
    h_console_output: *mut c_void,
    _c_character: u8,
    n_length: u32,
    _dw_write_coord: u32,
    lp_number_of_chars_written: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    fill_console_output_common(
        st,
        "FillConsoleOutputCharacterA",
        h_console_output,
        n_length,
        lp_number_of_chars_written,
    )
});

cli_abi_fn!(pub hle_fill_console_output_attribute(
    h_console_output: *mut c_void,
    _w_attribute: u16,
    n_length: u32,
    _dw_write_coord: u32,
    lp_number_of_attrs_written: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    fill_console_output_common(
        st,
        "FillConsoleOutputAttribute",
        h_console_output,
        n_length,
        lp_number_of_attrs_written,
    )
});

cli_abi_fn!(pub hle_write_console_output_character_w(
    h_console_output: *mut c_void,
    lp_character: *const u16,
    n_length: u32,
    dw_write_coord: u32,
    lp_number_of_chars_written: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "WriteConsoleOutputCharacterW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_number_of_chars_written) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if n_length > 0 && !is_valid_guest_ptr(lp_character) {
        unsafe { ptr::write_unaligned(lp_number_of_chars_written, 0) };
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let start_x = (dw_write_coord & 0xFFFF) as i16;
    let start_y = ((dw_write_coord >> 16) & 0xFFFF) as i16;
    if start_x < 0 || start_y < 0 {
        unsafe { ptr::write_unaligned(lp_number_of_chars_written, 0) };
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(written) = st.with_console_output_mut(h_console_output, |buf| {
        let width = buf.size.x.max(1) as usize;
        let height = buf.size.y.max(1) as usize;
        let max_cells = width.saturating_mul(height);
        let start_idx = (start_y as usize)
            .saturating_mul(width)
            .saturating_add(start_x as usize);
        let mut count = 0u32;
        for i in 0..n_length as usize {
            let idx = start_idx.saturating_add(i);
            if idx >= max_cells {
                break;
            }
            let cx = (idx % width) as i16;
            let cy = (idx / width) as i16;
            // SAFETY: `lp_character` validated readable for `n_length` UTF-16 code units.
            let ch = unsafe { ptr::read_unaligned(lp_character.add(i)) };
            buf.chars.insert((cx, cy), ch);
            count += 1;
        }
        count
    }) else {
        unsafe { ptr::write_unaligned(lp_number_of_chars_written, 0) };
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    unsafe { ptr::write_unaligned(lp_number_of_chars_written, written) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_read_console_output_character_w(
    h_console_output: *mut c_void,
    lp_character: *mut u16,
    n_length: u32,
    dw_read_coord: u32,
    lp_number_of_chars_read: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "ReadConsoleOutputCharacterW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_number_of_chars_read) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if n_length > 0 && !is_valid_guest_mut_ptr(lp_character) {
        unsafe { ptr::write_unaligned(lp_number_of_chars_read, 0) };
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let start_x = (dw_read_coord & 0xFFFF) as i16;
    let start_y = ((dw_read_coord >> 16) & 0xFFFF) as i16;
    if start_x < 0 || start_y < 0 {
        unsafe { ptr::write_unaligned(lp_number_of_chars_read, 0) };
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(read_count) = st.with_console_output_mut(h_console_output, |buf| {
        let width = buf.size.x.max(1) as usize;
        let height = buf.size.y.max(1) as usize;
        let max_cells = width.saturating_mul(height);
        let start_idx = (start_y as usize)
            .saturating_mul(width)
            .saturating_add(start_x as usize);
        let mut count = 0u32;
        for i in 0..n_length as usize {
            let idx = start_idx.saturating_add(i);
            if idx >= max_cells {
                break;
            }
            let cx = (idx % width) as i16;
            let cy = (idx / width) as i16;
            let ch = buf.chars.get(&(cx, cy)).copied().unwrap_or(u16::from(b' '));
            // SAFETY: `lp_character` validated writable for `n_length` UTF-16 code units.
            unsafe { ptr::write_unaligned(lp_character.add(i), ch) };
            count += 1;
        }
        count
    }) else {
        unsafe { ptr::write_unaligned(lp_number_of_chars_read, 0) };
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    unsafe { ptr::write_unaligned(lp_number_of_chars_read, read_count) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_compare_object_handles(
    h_first: *mut c_void,
    h_second: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "CompareObjectHandles",
        HleCallDisposition::Handled,
    );
    let a = h_first as usize;
    let b = h_second as usize;
    if h_first.is_null() || h_second.is_null() {
        return 0;
    }
    if a == b {
        return 1;
    }
    if (a == CURRENT_PROCESS_PSEUDO && b == CURRENT_PROCESS_PSEUDO)
        || (a == CURRENT_THREAD_PSEUDO && b == CURRENT_THREAD_PSEUDO)
    {
        return 1;
    }
    0
});

// ---- 3. kernel32.dll System / Memory / Volume / Locale (8 symbols) ----

fn read_phys_mem_kb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|num| num.parse::<u64>().ok())
                    {
                        if kb > 0 {
                            return kb;
                        }
                    }
                }
            }
        }
    }
    FALLBACK_PHYS_MEM_KB
}

cli_abi_fn!(pub hle_get_physically_installed_system_memory(
    total_memory_in_kilobytes: *mut u64,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetPhysicallyInstalledSystemMemory",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(total_memory_in_kilobytes) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(total_memory_in_kilobytes, read_phys_mem_kb()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_heap_query_information(
    heap_handle: *mut c_void,
    heap_information_class: u32,
    heap_information: *mut c_void,
    heap_information_length: usize,
    return_length: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "HeapQueryInformation",
        HleCallDisposition::Handled,
    );
    if heap_handle.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !return_length.is_null() && !is_valid_guest_mut_ptr(return_length) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if heap_information_class != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !return_length.is_null() {
        unsafe { ptr::write_unaligned(return_length, 4) };
    }
    if !is_valid_guest_mut_ptr(heap_information) || heap_information_length < 4 {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // HEAP_LFH = 2 (Low Fragmentation Heap).
    unsafe { ptr::write_unaligned(heap_information.cast::<u32>(), 2u32) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_virtual_lock(lp_address: *const c_void, dw_size: usize) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(KERNEL32_DLL, "VirtualLock", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_address) || dw_size == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_get_volume_information_by_handle_w(
    h_file: *mut c_void,
    lp_volume_name_buffer: *mut u16,
    n_volume_name_size: u32,
    lp_volume_serial_number: *mut u32,
    lp_maximum_component_length: *mut u32,
    lp_file_system_flags: *mut u32,
    lp_file_system_name_buffer: *mut u16,
    n_file_system_name_size: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetVolumeInformationByHandleW",
        HleCallDisposition::Handled,
    );
    if h_file.is_null() || (h_file as usize) == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if let Err(err) = write_wide_str_checked(
        lp_volume_name_buffer,
        n_volume_name_size,
        SANDBOX_VOLUME_LABEL,
    ) {
        st.set_last_error(err);
        return 0;
    }
    if let Err(err) = write_wide_str_checked(
        lp_file_system_name_buffer,
        n_file_system_name_size,
        SANDBOX_FS_NAME,
    ) {
        st.set_last_error(err);
        return 0;
    }
    if !lp_volume_serial_number.is_null() && is_valid_guest_mut_ptr(lp_volume_serial_number) {
        unsafe { ptr::write_unaligned(lp_volume_serial_number, SANDBOX_VOLUME_SERIAL) };
    }
    if !lp_maximum_component_length.is_null()
        && is_valid_guest_mut_ptr(lp_maximum_component_length)
    {
        unsafe { ptr::write_unaligned(lp_maximum_component_length, 255u32) };
    }
    if !lp_file_system_flags.is_null() && is_valid_guest_mut_ptr(lp_file_system_flags) {
        unsafe { ptr::write_unaligned(lp_file_system_flags, SANDBOX_FS_FLAGS) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_get_user_default_lcid() -> u32 {
    default_os_ext()
        .cli_batch_ext
        .record_call(KERNEL32_DLL, "GetUserDefaultLCID", HleCallDisposition::Handled);
    0x0409
});

cli_abi_fn!(pub hle_is_valid_locale(locale: u32, dw_flags: u32) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(KERNEL32_DLL, "IsValidLocale", HleCallDisposition::Handled);
    if (dw_flags & !0x03) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let lang = locale & 0xFFFF;
    let supported = matches!(
        lang,
        0x007F | 0x0400 | 0x0800 | 0x0409 | 0x0809 | 0x0C09 | 0x0407 | 0x040C | 0x0411
    );
    i32::from(supported)
});

cli_abi_fn!(pub hle_enum_system_locales_w(
    lp_locale_enum_proc: *const c_void,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        KERNEL32_DLL,
        "EnumSystemLocalesW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_locale_enum_proc) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller supplies a valid `LOCALE_ENUMPROCW` Win64 callback pointer.
    let cb: LocaleEnumProcW = unsafe { std::mem::transmute(lp_locale_enum_proc) };
    let locales: [&[u16]; 2] = [
        &[b'0' as u16, b'0' as u16, b'0' as u16, b'0' as u16, b'0' as u16, b'4' as u16, b'0' as u16, b'9' as u16, 0],
        &[b'0' as u16, b'0' as u16, b'0' as u16, b'0' as u16, b'0' as u16, b'0' as u16, b'7' as u16, b'f' as u16, 0],
    ];
    for loc in locales {
        if unsafe { cb(loc.as_ptr()) } == 0 {
            break;
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli_abi_fn!(pub hle_lc_map_string_ex(
    _lp_locale_name: *const u16,
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
    _lp_version_info: *const c_void,
    _lp_reserved: *const c_void,
    _sort_handle: usize,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(KERNEL32_DLL, "LCMapStringEx", HleCallDisposition::Handled);
    unsafe { lc_map_string_w_impl(dw_map_flags, lp_src_str, cch_src, lp_dest_str, cch_dest) }
});

// ---- 4. rstrtmgr.dll Restart Manager (4 symbols) ----

cli_abi_fn!(pub hle_rm_start_session(
    p_session_handle: *mut u32,
    dw_session_flags: u32,
    str_session_key: *mut u16,
) -> u32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(RSTRTMGR_DLL, "RmStartSession", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(p_session_handle) || !is_valid_guest_mut_ptr(str_session_key) {
        return ERROR_BAD_ARGUMENTS;
    }
    if dw_session_flags != 0 {
        return ERROR_BAD_ARGUMENTS;
    }
    let handle = st.next_rm_session.fetch_add(1, Ordering::Relaxed).max(1);
    st.rm_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, RmSessionEntry::default());
    let key = format!("{handle:032x}");
    let _ = write_wide_str_checked(str_session_key, 33, &key);
    unsafe { ptr::write_unaligned(p_session_handle, handle) };
    ERROR_SUCCESS
});

cli_abi_fn!(pub hle_rm_register_resources(
    dw_session_handle: u32,
    n_files: u32,
    rgs_file_names: *const *const u16,
    _n_applications: u32,
    _rg_applications: *const c_void,
    _n_services: u32,
    _rgs_service_names: *const *const u16,
) -> u32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(
        RSTRTMGR_DLL,
        "RmRegisterResources",
        HleCallDisposition::Handled,
    );
    let mut sessions = st
        .rm_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = sessions.get_mut(&dw_session_handle) else {
        return ERROR_INVALID_HANDLE;
    };
    if n_files > 0 && is_valid_guest_ptr(rgs_file_names) {
        for i in 0..usize::try_from(n_files).unwrap_or(0).min(256) {
            let p = unsafe { ptr::read_unaligned(rgs_file_names.add(i)) };
            if let Some(path) = unsafe { read_wstr_bounded(p, 4096) } {
                entry.resources.push(path);
            }
        }
    }
    ERROR_SUCCESS
});

cli_abi_fn!(pub hle_rm_get_list(
    dw_session_handle: u32,
    pn_proc_info_needed: *mut u32,
    pn_proc_info: *mut u32,
    _rg_affected_apps: *mut c_void,
    lpdw_reboot_reasons: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(RSTRTMGR_DLL, "RmGetList", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pn_proc_info_needed)
        || !is_valid_guest_mut_ptr(pn_proc_info)
        || !is_valid_guest_mut_ptr(lpdw_reboot_reasons)
    {
        return ERROR_INVALID_PARAMETER;
    }
    let exists = st
        .rm_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&dw_session_handle);
    if !exists {
        return ERROR_INVALID_HANDLE;
    }
    unsafe {
        ptr::write_unaligned(pn_proc_info_needed, 0);
        ptr::write_unaligned(pn_proc_info, 0);
        ptr::write_unaligned(lpdw_reboot_reasons, 0);
    }
    ERROR_SUCCESS
});

cli_abi_fn!(pub hle_rm_end_session(dw_session_handle: u32) -> u32 {
    let st = &default_os_ext().cli_batch_ext;
    st.record_call(RSTRTMGR_DLL, "RmEndSession", HleCallDisposition::Handled);
    let removed = st
        .rm_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&dw_session_handle)
        .is_some();
    if removed {
        ERROR_SUCCESS
    } else {
        ERROR_INVALID_HANDLE
    }
});

// ---- 5. ws2_32.dll WSASocketW / WSAPoll (2 symbols) ----

cli_abi_fn!(pub hle_ws2_wsa_socket_w(
    af: i32,
    ty: i32,
    protocol: i32,
    _lp_protocol_info: *const c_void,
    _g: u32,
    _dw_flags: u32,
) -> usize {
    let st = &default_os_ext().cli_batch_ext;
    let rec = st.recorder_clone();
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);
    ws.socket(af, ty, protocol, &rec) as usize
});

fn check_exit_if_process_exiting(st: &CliBatchState) {
    let hook = st
        .runtime_hooks
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .and_then(|h| h.exit_if_process_exiting);
    if let Some(f) = hook {
        f();
    }
}

cli_abi_fn!(pub hle_ws2_wsa_poll(
    fd_array: *mut WsaPollFd,
    fds: u32,
    timeout: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch_ext;
    check_exit_if_process_exiting(st);
    let (result, exited) = {
        let rec = st.recorder_clone();
        let attached_ws = st
            .attached_winsock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let ws = attached_ws.as_deref().unwrap_or(&st.fallback_winsock);
        if fds == 0 {
            let mut empty = [];
            let res = ws.poll(&mut empty, timeout, &rec);
            let exited = ws.is_process_exiting()
                || matches!(res, Err(crate::winsock_sandbox::WSAEINTR));
            (res.unwrap_or(SOCKET_ERROR), exited)
        } else if !is_valid_guest_mut_ptr(fd_array) {
            ws.set_last_error(WSAEFAULT);
            (SOCKET_ERROR, ws.is_process_exiting())
        } else {
            let count = usize::try_from(fds).unwrap_or(0);
            if count > 4096 {
                ws.set_last_error(WSAEINVAL);
                (SOCKET_ERROR, ws.is_process_exiting())
            } else {
                let mut entries = Vec::with_capacity(count);
                for i in 0..count {
                    let item = unsafe { ptr::read_unaligned(fd_array.add(i)) };
                    entries.push((item.fd, item.events, 0i16));
                }
                let res = ws.poll(&mut entries, timeout, &rec);
                let exited = ws.is_process_exiting()
                    || matches!(res, Err(crate::winsock_sandbox::WSAEINTR));
                let out = match res {
                    Ok(ready) => {
                        for (i, &(_, _, revents)) in entries.iter().enumerate() {
                            unsafe {
                                let slot = fd_array.add(i);
                                let mut item = ptr::read_unaligned(slot);
                                item.revents = revents;
                                ptr::write_unaligned(slot, item);
                            }
                        }
                        ready
                    }
                    Err(_) => SOCKET_ERROR,
                };
                (out, exited)
            }
        }
    };
    if exited {
        check_exit_if_process_exiting(st);
    }
    result
});

// ---- Classification & Export Lookup ----

/// Classifies Win64 OS imports implemented by `cli_batch_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        ("vcruntime140.dll", "strstr") => Some(ImportResolution::HleImplemented),
        (
            ADVAPI32_DLL,
            "IsValidSid"
            | "GetSidIdentifierAuthority"
            | "EqualSid"
            | "IsWellKnownSid"
            | "ImpersonateSelf"
            | "OpenThreadToken"
            | "MapGenericMask"
            | "GetNamedSecurityInfoW"
            | "AccessCheck",
        ) => Some(ImportResolution::HleImplemented),
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetConsoleCP"
            | "GetNumberOfConsoleInputEvents"
            | "ReadConsoleInputW"
            | "CreateConsoleScreenBuffer"
            | "SetConsoleActiveScreenBuffer"
            | "SetConsoleCursorPosition"
            | "GetConsoleCursorInfo"
            | "SetConsoleCursorInfo"
            | "SetConsoleWindowInfo"
            | "FillConsoleOutputCharacterA"
            | "FillConsoleOutputAttribute"
            | "WriteConsoleOutputCharacterW"
            | "ReadConsoleOutputCharacterW"
            | "CompareObjectHandles"
            | "GetPhysicallyInstalledSystemMemory"
            | "HeapQueryInformation"
            | "VirtualLock"
            | "GetVolumeInformationByHandleW"
            | "GetUserDefaultLCID"
            | "IsValidLocale"
            | "EnumSystemLocalesW"
            | "LCMapStringEx",
        ) => Some(ImportResolution::HleImplemented),
        (RSTRTMGR_DLL, "RmStartSession" | "RmRegisterResources" | "RmGetList" | "RmEndSession") => {
            Some(ImportResolution::HleImplemented)
        }
        (WS2_32_DLL | WSOCK32_DLL, "WSASocketW" | "WSAPoll") => {
            Some(ImportResolution::HleImplemented)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (ADVAPI32_DLL, "IsValidSid") => hle_is_valid_sid as *const () as usize,
        (ADVAPI32_DLL, "GetSidIdentifierAuthority") => {
            hle_get_sid_identifier_authority as *const () as usize
        }
        (ADVAPI32_DLL, "EqualSid") => hle_equal_sid as *const () as usize,
        (ADVAPI32_DLL, "IsWellKnownSid") => hle_is_well_known_sid as *const () as usize,
        (ADVAPI32_DLL, "ImpersonateSelf") => hle_impersonate_self as *const () as usize,
        (ADVAPI32_DLL, "OpenThreadToken") => hle_open_thread_token as *const () as usize,
        (ADVAPI32_DLL, "MapGenericMask") => hle_map_generic_mask as *const () as usize,
        (ADVAPI32_DLL, "GetNamedSecurityInfoW") => {
            hle_get_named_security_info_w as *const () as usize
        }
        (ADVAPI32_DLL, "AccessCheck") => hle_access_check as *const () as usize,

        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleCP") => hle_get_console_cp as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNumberOfConsoleInputEvents") => {
            hle_get_number_of_console_input_events as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadConsoleInputW") => {
            hle_read_console_input_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateConsoleScreenBuffer") => {
            hle_create_console_screen_buffer as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleActiveScreenBuffer") => {
            hle_set_console_active_screen_buffer as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleCursorPosition") => {
            hle_set_console_cursor_position as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleCursorInfo") => {
            hle_get_console_cursor_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleCursorInfo") => {
            hle_set_console_cursor_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleWindowInfo") => {
            hle_set_console_window_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FillConsoleOutputCharacterA") => {
            hle_fill_console_output_character_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FillConsoleOutputAttribute") => {
            hle_fill_console_output_attribute as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteConsoleOutputCharacterW") => {
            hle_write_console_output_character_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadConsoleOutputCharacterW") => {
            hle_read_console_output_character_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CompareObjectHandles") => {
            hle_compare_object_handles as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetPhysicallyInstalledSystemMemory") => {
            hle_get_physically_installed_system_memory as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "HeapQueryInformation") => {
            hle_heap_query_information as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VirtualLock") => hle_virtual_lock as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVolumeInformationByHandleW") => {
            hle_get_volume_information_by_handle_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetUserDefaultLCID") => {
            hle_get_user_default_lcid as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IsValidLocale") => {
            hle_is_valid_locale as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "EnumSystemLocalesW") => {
            hle_enum_system_locales_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LCMapStringEx") => {
            hle_lc_map_string_ex as *const () as usize
        }

        (RSTRTMGR_DLL, "RmStartSession") => hle_rm_start_session as *const () as usize,
        (RSTRTMGR_DLL, "RmRegisterResources") => hle_rm_register_resources as *const () as usize,
        (RSTRTMGR_DLL, "RmGetList") => hle_rm_get_list as *const () as usize,
        (RSTRTMGR_DLL, "RmEndSession") => hle_rm_end_session as *const () as usize,

        (WS2_32_DLL | WSOCK32_DLL, "WSASocketW") => hle_ws2_wsa_socket_w as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSAPoll") => hle_ws2_wsa_poll as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

// CLI tests share console input, fallback allocations and last error in default_os_ext().
#[cfg(test)]
pub(super) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::lookup_win64_os_export;
    use crate::winsock_sandbox::{
        AF_INET, INVALID_SOCKET, IPPROTO_TCP, POLLIN, POLLOUT, SOCK_STREAM, WINSOCK_VERSION_2_2,
    };
    use al_loader::ImportSymbol;
    use std::sync::atomic::AtomicUsize;

    static LOCALE_ENUM_HITS: AtomicUsize = AtomicUsize::new(0);

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn test_locale_enum_cb(_loc: *const u16) -> i32 {
        LOCALE_ENUM_HITS.fetch_add(1, Ordering::Relaxed);
        1
    }
    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn test_locale_enum_cb(_loc: *const u16) -> i32 {
        LOCALE_ENUM_HITS.fetch_add(1, Ordering::Relaxed);
        1
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch_exports_classify_and_resolve() {
        let cases = [
            ("VCRUNTIME140.dll", "strstr"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vsscanf"),
            ("api-ms-win-crt-math-l1-1-0.dll", "fmaxf"),
            ("api-ms-win-crt-math-l1-1-0.dll", "fminf"),
            ("msvcrt.dll", "strtok"),
            ("ntdll.dll", "RtlPcToFileHeader"),
            ("advapi32.dll", "IsValidSid"),
            ("advapi32.dll", "GetSidIdentifierAuthority"),
            ("advapi32.dll", "EqualSid"),
            ("advapi32.dll", "IsWellKnownSid"),
            ("advapi32.dll", "ImpersonateSelf"),
            ("advapi32.dll", "OpenThreadToken"),
            ("advapi32.dll", "MapGenericMask"),
            ("advapi32.dll", "GetNamedSecurityInfoW"),
            ("advapi32.dll", "AccessCheck"),
            ("kernel32.dll", "GetConsoleCP"),
            ("kernel32.dll", "GetNumberOfConsoleInputEvents"),
            ("kernel32.dll", "ReadConsoleInputW"),
            ("kernel32.dll", "CreateConsoleScreenBuffer"),
            ("kernel32.dll", "SetConsoleActiveScreenBuffer"),
            ("kernel32.dll", "SetConsoleCursorPosition"),
            ("kernel32.dll", "SetConsoleCursorInfo"),
            ("kernel32.dll", "SetConsoleWindowInfo"),
            ("kernel32.dll", "FillConsoleOutputCharacterA"),
            ("kernel32.dll", "FillConsoleOutputAttribute"),
            ("kernel32.dll", "WriteConsoleOutputCharacterW"),
            ("kernel32.dll", "ReadConsoleOutputCharacterW"),
            ("api-ms-win-core-handle-l1-1-0.dll", "CompareObjectHandles"),
            ("kernel32.dll", "GetPhysicallyInstalledSystemMemory"),
            ("kernel32.dll", "HeapQueryInformation"),
            ("kernel32.dll", "VirtualLock"),
            ("kernel32.dll", "GetVolumeInformationByHandleW"),
            ("kernel32.dll", "GetUserDefaultLCID"),
            ("kernel32.dll", "IsValidLocale"),
            ("kernel32.dll", "EnumSystemLocalesW"),
            ("kernel32.dll", "LCMapStringEx"),
            ("RstrtMgr.DLL", "RmStartSession"),
            ("RstrtMgr.DLL", "RmRegisterResources"),
            ("RstrtMgr.DLL", "RmGetList"),
            ("RstrtMgr.DLL", "RmEndSession"),
            ("WS2_32.dll", "WSASocketW"),
            ("WS2_32.dll", "WSAPoll"),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                ImportResolution::HleImplemented,
                "classify_import failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup_win64_os_export missing {dll}!{sym}"
            );
        }
    }

    #[test]
    fn sid_impersonation_and_access_check_flow() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch_ext.reset();
        os_ext.alacritty_ext.set_impersonating(false);

        let everyone = synthetic_everyone_sid();
        let user = synthetic_user_sid();
        unsafe {
            assert_eq!(hle_is_valid_sid(everyone.as_ptr().cast()), 1);
            assert_eq!(hle_is_valid_sid(ptr::null()), 0);
            let auth = hle_get_sid_identifier_authority(everyone.as_ptr().cast());
            assert!(!auth.is_null());
            assert_eq!(*auth, [0, 0, 0, 0, 0, 1]);
            assert_eq!(
                hle_equal_sid(everyone.as_ptr().cast(), everyone.as_ptr().cast()),
                1
            );
            assert_eq!(
                hle_equal_sid(everyone.as_ptr().cast(), user.as_ptr().cast()),
                0
            );
            assert_eq!(hle_is_well_known_sid(everyone.as_ptr().cast(), 1), 1);
            assert_eq!(hle_is_well_known_sid(user.as_ptr().cast(), 1), 0);

            // OpenThreadToken fails before ImpersonateSelf.
            let mut tok = ptr::null_mut();
            assert_eq!(
                hle_open_thread_token(CURRENT_THREAD_PSEUDO as *mut c_void, 0x0008, 1, &mut tok),
                0
            );
            assert_eq!(os_ext.cli_batch_ext.last_error(), ERROR_NO_TOKEN);

            assert_eq!(hle_impersonate_self(2), 1);
            assert_eq!(
                hle_open_thread_token(CURRENT_THREAD_PSEUDO as *mut c_void, 0x000F, 1, &mut tok),
                1
            );
            assert!(!tok.is_null());

            let path = wide_z("C:\\sandbox\\data.txt");
            let mut owner = ptr::null_mut();
            let mut sd = ptr::null_mut();
            assert_eq!(
                hle_get_named_security_info_w(
                    path.as_ptr(),
                    1,
                    0x7,
                    &mut owner,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut sd
                ),
                ERROR_SUCCESS
            );
            assert!(!sd.is_null());
            assert_eq!(hle_is_valid_sid(owner), 1);

            let mapping = GenericMapping {
                generic_read: FILE_GENERIC_READ_MASK,
                generic_write: FILE_GENERIC_WRITE_MASK,
                generic_execute: FILE_GENERIC_EXECUTE_MASK,
                generic_all: FILE_ALL_ACCESS_MASK,
            };
            let mut mask = GENERIC_READ;
            hle_map_generic_mask(&mut mask, &mapping);
            assert_eq!(mask, FILE_GENERIC_READ_MASK);

            let mut priv_buf = [0u8; 32];
            let mut priv_len = 32u32;
            let mut granted = 0u32;
            let mut status = 0i32;
            assert_eq!(
                hle_access_check(
                    sd,
                    tok,
                    GENERIC_READ,
                    &mapping,
                    priv_buf.as_mut_ptr().cast(),
                    &mut priv_len,
                    &mut granted,
                    &mut status
                ),
                1
            );
            assert_eq!(status, 1);
            assert_eq!(granted, FILE_GENERIC_READ_MASK);

            assert!(os_ext.api_set_ext.close_token_handle(tok as usize as u64));
            os_ext.alacritty_ext.set_impersonating(false);
        }
        os_ext.cli_batch_ext.reset();
    }

    #[test]
    fn console_handles_and_buffers_behave_consistently() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch_ext.reset();

        unsafe {
            assert_eq!(hle_get_console_cp(), 65001);
            // SAFETY: The virtual stdin handle needs no pointers. reset() only
            // clears this batch's state, while batch 6 owns the input queue.
            assert_eq!(
                crate::win64_os_ext::cli_batch6_ext::hle_flush_console_input_buffer(
                    0x10 as *mut c_void
                ),
                1
            );
            let mut events = 99u32;
            assert_eq!(
                hle_get_number_of_console_input_events(0x10 as *mut c_void, &mut events),
                1
            );
            assert_eq!(events, 0);

            let mut ev_buf = [0u8; 20];
            let mut read = 99u32;
            assert_eq!(
                hle_read_console_input_w(
                    0x10 as *mut c_void,
                    ev_buf.as_mut_ptr().cast(),
                    1,
                    &mut read
                ),
                1
            );
            assert_eq!(read, 0);

            let buf = hle_create_console_screen_buffer(0, 0, ptr::null(), 1, ptr::null());
            assert_ne!(buf as usize, INVALID_HANDLE_VAL);
            assert_eq!(hle_set_console_active_screen_buffer(buf), 1);
            assert_eq!(os_ext.cli_batch_ext.active_console_buffer(), buf as usize);
            assert_eq!(hle_set_console_cursor_position(buf, 0x0005_000A), 1);
            let cinfo = ConsoleCursorInfo {
                dw_size: 50,
                b_visible: 0,
            };
            assert_eq!(hle_set_console_cursor_info(buf, &cinfo), 1);
            let win = SmallRect {
                left: 0,
                top: 0,
                right: 79,
                bottom: 24,
            };
            assert_eq!(hle_set_console_window_info(buf, 1, &win), 1);

            let mut written = 0u32;
            assert_eq!(
                hle_fill_console_output_character_a(buf, b' ', 40, 0, &mut written),
                1
            );
            assert_eq!(written, 40);
            assert_eq!(
                hle_fill_console_output_attribute(buf, 0x07, 40, 0, &mut written),
                1
            );
            assert_eq!(written, 40);

            assert_eq!(hle_compare_object_handles(buf, buf), 1);
            assert_eq!(hle_compare_object_handles(buf, 0x10 as *mut c_void), 0);
        }
        os_ext.cli_batch_ext.reset();
    }

    #[test]
    fn memory_volume_locale_restart_manager_and_winsock_poll() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch_ext.reset();

        unsafe {
            let mut mem_kb = 0u64;
            assert_eq!(hle_get_physically_installed_system_memory(&mut mem_kb), 1);
            assert!(mem_kb > 0);

            let mut heap_lfh = 0u32;
            let mut ret_len = 0usize;
            assert_eq!(
                hle_heap_query_information(
                    0x1234_0000 as *mut c_void,
                    0,
                    (&raw mut heap_lfh).cast(),
                    4,
                    &mut ret_len
                ),
                1
            );
            assert_eq!(heap_lfh, 2);
            assert_eq!(ret_len, 4);

            let page = [0u8; 64];
            assert_eq!(hle_virtual_lock(page.as_ptr().cast(), page.len()), 1);

            let mut vol_name = [0u16; 32];
            let mut fs_name = [0u16; 16];
            let mut serial = 0u32;
            let mut max_comp = 0u32;
            let mut flags = 0u32;
            assert_eq!(
                hle_get_volume_information_by_handle_w(
                    0x1000 as *mut c_void,
                    vol_name.as_mut_ptr(),
                    32,
                    &mut serial,
                    &mut max_comp,
                    &mut flags,
                    fs_name.as_mut_ptr(),
                    16
                ),
                1
            );
            assert_eq!(serial, SANDBOX_VOLUME_SERIAL);
            assert_eq!(max_comp, 255);

            assert_eq!(hle_get_user_default_lcid(), 0x0409);
            assert_eq!(hle_is_valid_locale(0x0409, 1), 1);
            assert_eq!(hle_is_valid_locale(0xDEAD, 1), 0);

            LOCALE_ENUM_HITS.store(0, Ordering::Relaxed);
            assert_eq!(
                hle_enum_system_locales_w(test_locale_enum_cb as *const c_void, 0),
                1
            );
            assert_eq!(LOCALE_ENUM_HITS.load(Ordering::Relaxed), 2);

            let src = wide_z("DuckDb");
            let mut dst = [0u16; 16];
            let n = hle_lc_map_string_ex(
                ptr::null(),
                0x0000_0200, // LCMAP_UPPERCASE
                src.as_ptr(),
                -1,
                dst.as_mut_ptr(),
                16,
                ptr::null(),
                ptr::null(),
                0,
            );
            assert_eq!(n, 7);
            assert_eq!(&dst[..6], &wide_z("DUCKDB")[..6]);

            // Restart Manager session lifecycle.
            let mut rm_handle = 0u32;
            let mut rm_key = [0u16; 40];
            assert_eq!(
                hle_rm_start_session(&mut rm_handle, 0, rm_key.as_mut_ptr()),
                0
            );
            assert_eq!(os_ext.cli_batch_ext.active_rm_session_count(), 1);
            let res_path = wide_z("C:\\db\\test.duckdb");
            let res_ptrs = [res_path.as_ptr()];
            assert_eq!(
                hle_rm_register_resources(
                    rm_handle,
                    1,
                    res_ptrs.as_ptr(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null()
                ),
                0
            );
            let mut needed = 99u32;
            let mut count = 99u32;
            let mut reboot = 99u32;
            assert_eq!(
                hle_rm_get_list(
                    rm_handle,
                    &mut needed,
                    &mut count,
                    ptr::null_mut(),
                    &mut reboot
                ),
                0
            );
            assert_eq!((needed, count, reboot), (0, 0, 0));
            assert_eq!(hle_rm_end_session(rm_handle), 0);
            assert_eq!(os_ext.cli_batch_ext.active_rm_session_count(), 0);

            // Winsock2 WSASocketW + WSAPoll on attached sandbox.
            let ws = Arc::new(WinsockSandbox::new());
            let rec = os_ext.cli_batch_ext.recorder_clone();
            let _ = ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();
            os_ext.cli_batch_ext.attach_winsock(Arc::clone(&ws));
            let sock = hle_ws2_wsa_socket_w(AF_INET, SOCK_STREAM, IPPROTO_TCP, ptr::null(), 0, 0);
            assert_ne!(sock as u64, INVALID_SOCKET);
            let mut poll_fd = WsaPollFd {
                fd: sock as u64,
                events: POLLIN | POLLOUT,
                revents: 0,
            };
            assert_eq!(hle_ws2_wsa_poll(&mut poll_fd, 1, 0), 0);
            let _ = ws.closesocket(sock as u64, &rec);
            os_ext.cli_batch_ext.detach_runtime_hooks();
        }
        os_ext.cli_batch_ext.reset();
    }

    #[test]
    fn wsa_poll_wakes_on_process_exit_and_invokes_exit_hook_without_holding_locks() {
        static EXIT_SIGNALED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static EXIT_HOOK_CALLS: AtomicU32 = AtomicU32::new(0);
        fn dummy_alloc(_bytes: usize) -> *mut u8 {
            ptr::null_mut()
        }
        fn exit_hook() {
            if !EXIT_SIGNALED.load(Ordering::Acquire) {
                return;
            }
            EXIT_HOOK_CALLS.fetch_add(1, Ordering::Relaxed);
            // Must not deadlock against an active RwLock read guard held across WSAPoll.
            crate::win64_os_ext::default_os_ext()
                .cli_batch_ext
                .detach_runtime_hooks();
        }

        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os_ext = default_os_ext();
        os_ext.cli_batch_ext.reset();
        os_ext.cli_batch_ext.detach_runtime_hooks();
        EXIT_SIGNALED.store(false, Ordering::Release);
        EXIT_HOOK_CALLS.store(0, Ordering::Relaxed);

        let ws = Arc::new(WinsockSandbox::new());
        let rec = os_ext.cli_batch_ext.recorder_clone();
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();
        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(
                listener,
                crate::winsock_sandbox::SandboxSockAddr::ipv4([127, 0, 0, 1], 0),
                &rec
            ),
            0
        );
        assert_eq!(ws.listen(listener, 4, &rec), 0);

        os_ext.cli_batch_ext.attach_winsock(Arc::clone(&ws));
        os_ext
            .cli_batch_ext
            .attach_runtime_hooks(CliBatchRuntimeHooks {
                alloc_local: dummy_alloc,
                exit_if_process_exiting: Some(exit_hook),
            });

        let ws_sig = Arc::clone(&ws);
        let sig_thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(25));
            EXIT_SIGNALED.store(true, Ordering::Release);
            ws_sig.signal_process_exit();
        });

        let mut poll_fd = WsaPollFd {
            fd: listener,
            events: POLLIN,
            revents: 0,
        };
        let start = std::time::Instant::now();
        let rc = unsafe { hle_ws2_wsa_poll(&mut poll_fd, 1, -1) };
        sig_thread.join().unwrap();

        assert_eq!(rc, SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), crate::winsock_sandbox::WSAEINTR);
        assert_eq!(EXIT_HOOK_CALLS.load(Ordering::Relaxed), 1);
        assert!(start.elapsed() < std::time::Duration::from_millis(500));

        let _ = ws.closesocket(listener, &rec);
        os_ext.cli_batch_ext.detach_runtime_hooks();
        os_ext.cli_batch_ext.reset();
    }

    #[test]
    fn console_screen_buffer_write_read_and_size_roundtrip() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch_ext.reset();

        unsafe {
            let h = hle_create_console_screen_buffer(
                0xC000_0000,
                3,
                ptr::null(),
                CONSOLE_TEXTMODE_BUFFER,
                ptr::null(),
            );
            assert_ne!(h as usize, INVALID_HANDLE_VAL);
            assert!(os_ext.cli_batch_ext.set_console_buffer_size(h, 80, 25));

            let msg: Vec<u16> = "AL_W71_CONSOLE_OK".encode_utf16().collect();
            let coord: u32 = (2u32 << 16) | 4u32;
            let mut written = 0u32;
            assert_eq!(
                hle_write_console_output_character_w(
                    h,
                    msg.as_ptr(),
                    msg.len() as u32,
                    coord,
                    &mut written
                ),
                1
            );
            assert_eq!(written, msg.len() as u32);

            let mut out = vec![0u16; msg.len()];
            let mut read_count = 0u32;
            assert_eq!(
                hle_read_console_output_character_w(
                    h,
                    out.as_mut_ptr(),
                    msg.len() as u32,
                    coord,
                    &mut read_count
                ),
                1
            );
            assert_eq!(read_count, msg.len() as u32);
            assert_eq!(out, msg);

            let mut info = ConsoleScreenBufferInfo {
                dw_size: Coord { x: 0, y: 0 },
                dw_cursor_position: Coord { x: 0, y: 0 },
                w_attributes: 0,
                sr_window: SmallRect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                },
                dw_maximum_window_size: Coord { x: 0, y: 0 },
            };
            assert_eq!(
                os_ext
                    .godot_kernel32_batch6
                    .get_console_screen_buffer_info(h, &mut info),
                1
            );
            assert_eq!(info.dw_size.x, 80);
            assert_eq!(info.dw_size.y, 25);

            // Unwritten cell defaults to ASCII space.
            let mut space_out = [0u16; 1];
            assert_eq!(
                hle_read_console_output_character_w(
                    h,
                    space_out.as_mut_ptr(),
                    1,
                    0,
                    &mut read_count
                ),
                1
            );
            assert_eq!(space_out[0], u16::from(b' '));
        }

        os_ext.cli_batch_ext.reset();
    }
}
