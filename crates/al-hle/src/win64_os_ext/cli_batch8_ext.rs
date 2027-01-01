//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch8_ext`):
//! covers Python 3.14 (`python314.dll` / `vcruntime140_1.dll`) and Bun (`bun.exe`)
//! imports across `kernel32`/`kernelbase`/`api-ms-win-core-path-l1-1-0`, `ntdll`,
//! `advapi32`, `ole32`, `iphlpapi`, `vcruntime140`, and `ucrtbase`/`msvcrt`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU/Vulkan dependencies.

use super::cli_batch5_ext::hle_copy_file_w;
use super::crt_gdi_ext::{hle_crt_wstat64, CrtStat64};
use super::ucrt_cli_ext::format_ucrt_wprintf;
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, write_guid_unaligned,
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY,
    E_POINTER, NTSTATUS_INVALID_PARAMETER, NTSTATUS_SUCCESS, S_FALSE, S_OK,
};
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use crate::threading::ThreadingRuntime;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const OLE32_DLL: &str = "ole32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const SELF_PROCESS_HANDLE: usize = usize::MAX;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_BUFFER_OVERFLOW: u32 = 111;
const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
const ERROR_RESOURCE_TYPE_NOT_FOUND: u32 = 1813;
const ERROR_INVALID_DATA_CODE: u32 = 13;
const STATUS_TIMEOUT_NT: i32 = 0x0000_0102;
const STG_E_INVALIDFUNCTION: i32 = 0x8003_0001u32 as i32;
const STG_E_INVALIDPOINTER: i32 = 0x8003_0009u32 as i32;
const STG_E_SEEKERROR: i32 = 0x8003_0019u32 as i32;

const EBADF: i32 = 9;
const ECHILD: i32 = 10;
const EACCES: i32 = 13;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;

const SANDBOX_COMPUTERNAME: &str = "ANOTHERLAYER";

macro_rules! cli8_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch8_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch8_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch8_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
        /// Win64 ABI HLE export entrypoint (`cli_batch8_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

/// Optional host-runtime hooks registered while `al-runtime` executes a PE64 binary on Linux.
pub struct CliBatch8RuntimeHooks {
    pub current_thread_stack_limits: fn() -> (usize, usize),
    pub open_event_w: fn(u32, i32, &str) -> Option<*mut c_void>,
    pub create_directory_w: fn(&str) -> Result<(), u32>,
    pub is_named_pipe_handle: fn(usize) -> bool,
    pub wait_on_address: fn(*const c_void, *const c_void, usize, u32) -> bool,
    pub wake_address_single: fn(*const c_void),
    pub wake_address_all: fn(*const c_void),
    pub local_alloc: fn(u32, usize) -> *mut c_void,
    pub local_free: fn(*mut c_void) -> *mut c_void,
    pub global_lock: fn(*mut c_void) -> *mut c_void,
    pub global_size: fn(*mut c_void) -> usize,
    pub crt_open_wide: fn(&str, i32, i32) -> i32,
    pub crt_lseek: fn(i32, i32, i32) -> i32,
    pub crt_commit: fn(i32) -> i32,
    pub crt_dup: fn(i32) -> i32,
    pub crt_dup2: fn(i32, i32) -> i32,
    pub crt_fd_exists: fn(i32) -> bool,
    pub crt_wgetenv: fn(&str) -> Option<*const u16>,
    pub crt_wputenv: fn(&str, Option<&str>) -> i32,
    pub crt_set_errno: fn(i32),
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static CliBatch8RuntimeHooks>> = RwLock::new(None);

/// Registers or clears process-wide Linux runtime hooks for `cli_batch8_ext`.
pub fn set_runtime_hooks(hooks: Option<&'static CliBatch8RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static CliBatch8RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

thread_local! {
    static TLS_INVALID_PARAM_HANDLER: Cell<usize> = const { Cell::new(0) };
    static TLS_ERRNO_FALLBACK: Cell<i32> = const { Cell::new(0) };
    static TLS_WGETENV_FALLBACK: std::cell::RefCell<Vec<Box<[u16]>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone)]
struct PssSnapshotEntry {
    pid: u32,
}

#[derive(Debug, Clone)]
struct JobObjectEntry {
    _name: Option<String>,
}

#[derive(Debug, Clone)]
struct GrowableTableEntry {
    _table: usize,
    _count: u32,
    _max_count: u32,
    _range_base: usize,
    _range_end: usize,
}

#[derive(Debug)]
struct StreamState {
    data: Vec<u8>,
    pos: usize,
    h_global: Option<usize>,
    delete_on_release: bool,
    refs: u32,
}

#[repr(C)]
struct ComStreamObject {
    vtbl: *const usize,
    id: usize,
}

/// Win64 UCRT `struct _stat64i32` layout (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtStat64i32 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub st_rdev: u32,
    pub st_size: i32,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

const _: () = assert!(size_of::<CrtStat64i32>() == 48);

/// Sandboxed pure-Rust state for `cli_batch8_ext` Win32/NT/UCRT/OLE32 handles and options.
#[derive(Debug)]
pub struct CliBatch8State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_threading: RwLock<Option<Arc<ThreadingRuntime>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    abort_behavior: AtomicU32,
    umask_bits: AtomicI32,
    next_handle: AtomicUsize,
    snapshots: Mutex<BTreeMap<usize, PssSnapshotEntry>>,
    jobs: Mutex<BTreeMap<usize, JobObjectEntry>>,
    mem_notifications: Mutex<BTreeMap<usize, u32>>,
    growable_tables: Mutex<BTreeMap<usize, GrowableTableEntry>>,
    streams: Mutex<BTreeMap<usize, StreamState>>,
    local_allocs: Mutex<BTreeMap<usize, Box<[u8]>>>,
    standalone_env: Mutex<BTreeMap<String, String>>,
    standalone_fds: Mutex<BTreeMap<i32, fs::File>>,
    next_fd: AtomicI32,
}

impl Default for CliBatch8State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch8State {
    /// Creates an isolated sandboxed state instance for `cli_batch8_ext`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            attached_threading: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            abort_behavior: AtomicU32::new(0x0001 | 0x0002),
            umask_bits: AtomicI32::new(0),
            next_handle: AtomicUsize::new(0x8800_0000),
            snapshots: Mutex::new(BTreeMap::new()),
            jobs: Mutex::new(BTreeMap::new()),
            mem_notifications: Mutex::new(BTreeMap::new()),
            growable_tables: Mutex::new(BTreeMap::new()),
            streams: Mutex::new(BTreeMap::new()),
            local_allocs: Mutex::new(BTreeMap::new()),
            standalone_env: Mutex::new(BTreeMap::new()),
            standalone_fds: Mutex::new(BTreeMap::new()),
            next_fd: AtomicI32::new(100),
        }
    }

    pub(super) fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub(super) fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    pub(super) fn attach_threading(&self, threading: Arc<ThreadingRuntime>) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(threading);
    }

    pub(super) fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    pub(super) fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets transient handles, streams, and standalone env/fd maps.
    pub fn reset(&self) {
        self.snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.mem_notifications
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.growable_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.local_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.standalone_env
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.standalone_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
    }

    fn alloc_handle(&self) -> usize {
        self.next_handle.fetch_add(8, Ordering::Relaxed)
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

    pub(crate) fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
        }
    }

    fn set_errno(&self, err: i32) {
        if let Some(hooks) = active_hooks() {
            (hooks.crt_set_errno)(err);
        } else {
            TLS_ERRNO_FALLBACK.with(|c| c.set(err));
        }
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn threading(&self) -> Option<Arc<ThreadingRuntime>> {
        self.attached_threading
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(super) fn alloc_local_zeroed(&self, len: usize) -> *mut c_void {
        if let Some(hooks) = active_hooks() {
            return (hooks.local_alloc)(0x0040, len);
        }
        let mut boxed = vec![0u8; len.max(1)].into_boxed_slice();
        let ptr = boxed.as_mut_ptr().cast::<c_void>();
        self.local_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ptr as usize, boxed);
        ptr
    }

    pub(super) fn free_local_mem(&self, ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        if let Some(hooks) = active_hooks() {
            let _ = (hooks.local_free)(ptr);
            return;
        }
        self.local_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(ptr as usize));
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

#[inline]
const fn hresult_from_win32(err: u32) -> i32 {
    if err == 0 {
        S_OK
    } else {
        (0x8007_0000u32 | (err & 0xFFFF)) as i32
    }
}

unsafe fn write_wide_slice(dst: *mut u16, cap: usize, text: &str) -> Result<usize, usize> {
    let units: Vec<u16> = text.encode_utf16().collect();
    let needed = units.len().saturating_add(1);
    if cap < needed {
        return Err(needed);
    }
    // SAFETY: Caller verified writable `dst` with `cap >= needed`.
    unsafe {
        if !units.is_empty() {
            ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
        }
        ptr::write_unaligned(dst.add(units.len()), 0);
    }
    Ok(units.len())
}

// ---- 1. kernel32 / api-ms-win-core-path-l1-1-0 (22 symbols) ----

fn skip_root_offset_units(units: &[u16]) -> Option<usize> {
    if units.is_empty() {
        return None;
    }
    let ch = |idx: usize| -> Option<u16> { units.get(idx).copied() };
    let is_sep = |u: u16| u == b'\\' as u16 || u == b'/' as u16;
    if is_sep(units[0]) {
        if ch(1).is_some_and(is_sep) {
            // `\\?\UNC\server\share\` or `\\?\C:\` or `\\server\share\`
            if ch(2) == Some(b'?' as u16) && ch(3).is_some_and(is_sep) {
                let is_unc = units.get(4..8).is_some_and(|s| {
                    let unc: Vec<u8> = s.iter().map(|&u| (u as u8).to_ascii_uppercase()).collect();
                    unc == b"UNC\\" || unc == b"UNC/"
                });
                if is_unc {
                    let mut idx = 8usize;
                    let mut comps = 0usize;
                    while idx < units.len() && comps < 2 {
                        while idx < units.len() && is_sep(units[idx]) {
                            idx += 1;
                        }
                        if idx < units.len() {
                            comps += 1;
                            while idx < units.len() && !is_sep(units[idx]) {
                                idx += 1;
                            }
                        }
                    }
                    if idx < units.len() && is_sep(units[idx]) {
                        idx += 1;
                    }
                    return Some(idx);
                }
                if ch(5) == Some(b':' as u16) {
                    return Some(if ch(6).is_some_and(is_sep) { 7 } else { 6 });
                }
                return Some(4);
            }
            let mut idx = 2usize;
            while idx < units.len() && !is_sep(units[idx]) {
                idx += 1;
            }
            if idx < units.len() && is_sep(units[idx]) {
                idx += 1;
                while idx < units.len() && !is_sep(units[idx]) {
                    idx += 1;
                }
                if idx < units.len() && is_sep(units[idx]) {
                    idx += 1;
                }
            }
            return Some(idx);
        }
        return Some(1);
    }
    if ch(1) == Some(b':' as u16) && u8::try_from(units[0]).is_ok_and(|b| b.is_ascii_alphabetic()) {
        return Some(if ch(2).is_some_and(is_sep) { 3 } else { 2 });
    }
    None
}

cli8_abi_fn!(pub hle_path_cch_skip_root(
    psz_path: *const u16,
    ppsz_root_end: *mut *const u16,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNELBASE_DLL, "PathCchSkipRoot", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(psz_path) || !is_valid_guest_mut_ptr(ppsz_root_end) {
        return E_INVALIDARG;
    }
    // SAFETY: Validated guest pointer.
    unsafe { ptr::write_unaligned(ppsz_root_end, ptr::null()) };
    let mut units = Vec::new();
    for i in 0..32768usize {
        // SAFETY: Validated guest NUL-terminated wide string.
        let u = unsafe { ptr::read_unaligned(psz_path.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    let Some(off) = skip_root_offset_units(&units) else {
        return hresult_from_win32(ERROR_INVALID_DATA_CODE);
    };
    // SAFETY: `off <= units.len()`, within the NUL-terminated wide string.
    unsafe { ptr::write_unaligned(ppsz_root_end, psz_path.add(off)) };
    S_OK
});

fn combine_win_paths(base: &str, more: &str) -> String {
    let norm_more = more.replace('/', "\\");
    let norm_base = base.replace('/', "\\");
    let has_drive_or_unc = norm_more.starts_with("\\\\")
        || (norm_more.len() >= 2
            && norm_more.as_bytes()[0].is_ascii_alphabetic()
            && norm_more.as_bytes()[1] == b':');
    let raw = if more.is_empty() {
        norm_base
    } else if base.is_empty() || has_drive_or_unc {
        norm_more
    } else if norm_more.starts_with('\\') {
        if norm_base.len() >= 2
            && norm_base.as_bytes()[0].is_ascii_alphabetic()
            && norm_base.as_bytes()[1] == b':'
        {
            format!("{}{}", &norm_base[..2], norm_more)
        } else {
            norm_more
        }
    } else if norm_base.ends_with('\\') {
        format!("{norm_base}{norm_more}")
    } else {
        format!("{norm_base}\\{norm_more}")
    };

    let (prefix, rest) = if raw.len() >= 3
        && raw.as_bytes()[0].is_ascii_alphabetic()
        && raw.as_bytes()[1] == b':'
        && raw.as_bytes()[2] == b'\\'
    {
        (&raw[..3], &raw[3..])
    } else if raw.starts_with('\\') {
        ("\\", raw.trim_start_matches('\\'))
    } else {
        ("", raw.as_str())
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in rest.split('\\') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if !parts.is_empty() && parts.last().copied() != Some("..") {
                parts.pop();
            } else if prefix.is_empty() {
                parts.push("..");
            }
        } else {
            parts.push(seg);
        }
    }
    if parts.is_empty() && !prefix.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}{}", parts.join("\\"))
    }
}

cli8_abi_fn!(pub hle_path_cch_combine_ex(
    psz_path_out: *mut u16,
    cch_path_out: usize,
    psz_path_in: *const u16,
    psz_more: *const u16,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNELBASE_DLL, "PathCchCombineEx", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(psz_path_out) || cch_path_out == 0 {
        return E_INVALIDARG;
    }
    let path_in = if psz_path_in.is_null() {
        String::new()
    } else if let Some(s) = unsafe { read_wstr_bounded(psz_path_in, 32768) } {
        s
    } else {
        return E_INVALIDARG;
    };
    let more = if psz_more.is_null() {
        String::new()
    } else if let Some(s) = unsafe { read_wstr_bounded(psz_more, 32768) } {
        s
    } else {
        return E_INVALIDARG;
    };
    let combined = combine_win_paths(&path_in, &more);
    match unsafe { write_wide_slice(psz_path_out, cch_path_out, &combined) } {
        Ok(_) => S_OK,
        Err(_) => {
            // SAFETY: `cch_path_out > 0`.
            unsafe { ptr::write_unaligned(psz_path_out, 0) };
            hresult_from_win32(ERROR_INSUFFICIENT_BUFFER)
        }
    }
});

cli8_abi_fn!(pub hle_get_version() -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "GetVersion", HleCallDisposition::Handled);
    // Win10 19045: major=10 (low byte), minor=0 (high byte of low word), build=19045 (high word).
    (19045u32 << 16) | 0x000A
});

cli8_abi_fn!(pub hle_get_current_thread_stack_limits(
    low_limit: *mut usize,
    high_limit: *mut usize,
) {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetCurrentThreadStackLimits",
        HleCallDisposition::Handled,
    );
    let (low, high) = if let Some(hooks) = active_hooks() {
        (hooks.current_thread_stack_limits)()
    } else {
        let local_anchor = 0usize;
        let sp = (&raw const local_anchor as usize) & !0xFFF;
        (sp.saturating_sub(1024 * 1024), sp.saturating_add(64 * 1024))
    };
    if is_valid_guest_mut_ptr(low_limit) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(low_limit, low) };
    }
    if is_valid_guest_mut_ptr(high_limit) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(high_limit, high) };
    }
});

cli8_abi_fn!(pub hle_open_event_w(
    desired_access: u32,
    inherit_handle: i32,
    lp_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "OpenEventW", HleCallDisposition::Handled);
    let Some(name) = (unsafe { read_wstr_bounded(lp_name, 1024) }).filter(|s| !s.is_empty()) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if let Some(hooks) = active_hooks() {
        if let Some(h) = (hooks.open_event_w)(desired_access, inherit_handle, &name) {
            st.set_last_error(ERROR_SUCCESS);
            return h;
        }
    }
    st.set_last_error(ERROR_FILE_NOT_FOUND);
    ptr::null_mut()
});

cli8_abi_fn!(pub hle_get_logical_drive_strings_w(
    n_buffer_length: u32,
    lp_buffer: *mut u16,
) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetLogicalDriveStringsW",
        HleCallDisposition::Handled,
    );
    let units: [u16; 13] = [
        b'C' as u16, b':' as u16, b'\\' as u16, 0,
        b'D' as u16, b':' as u16, b'\\' as u16, 0,
        b'T' as u16, b':' as u16, b'\\' as u16, 0,
        0,
    ];
    let needed_with_nul = units.len() as u32;
    let payload_no_final_nul = (units.len() - 1) as u32;
    if n_buffer_length < needed_with_nul || !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_SUCCESS);
        return needed_with_nul;
    }
    // SAFETY: Validated `n_buffer_length >= units.len()` and writable `lp_buffer`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    payload_no_final_nul
});

cli8_abi_fn!(pub hle_get_computer_name_w(
    lp_buffer: *mut u16,
    n_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "GetComputerNameW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(n_size) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cap = unsafe { ptr::read_unaligned(n_size) } as usize;
    let len = SANDBOX_COMPUTERNAME.len();
    if cap < len + 1 || !is_valid_guest_mut_ptr(lp_buffer) {
        unsafe { ptr::write_unaligned(n_size, (len + 1) as u32) };
        st.set_last_error(ERROR_BUFFER_OVERFLOW);
        return 0;
    }
    let _ = unsafe { write_wide_slice(lp_buffer, cap, SANDBOX_COMPUTERNAME) };
    unsafe { ptr::write_unaligned(n_size, len as u32) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli8_abi_fn!(pub hle_get_console_title_w(
    lp_console_title: *mut u16,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "GetConsoleTitleW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_console_title) || n_size == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let title = default_os_ext().cli_batch6_ext.get_console_title();
    let units: Vec<u16> = title.encode_utf16().collect();
    let max_chars = (n_size as usize).saturating_sub(1);
    let copy_len = units.len().min(max_chars);
    // SAFETY: `lp_console_title` is valid for at least `n_size` code units.
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), lp_console_title, copy_len);
        }
        ptr::write_unaligned(lp_console_title.add(copy_len), 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    copy_len as u32
});

cli8_abi_fn!(pub hle_get_named_pipe_handle_state_w(
    h_named_pipe: *mut c_void,
    lp_state: *mut u32,
    lp_cur_instances: *mut u32,
    lp_max_collection_count: *mut u32,
    lp_collect_data_timeout: *mut u32,
    lp_user_name: *mut u16,
    n_max_user_name_size: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNamedPipeHandleStateW",
        HleCallDisposition::Handled,
    );
    let raw = h_named_pipe as usize;
    let is_pipe = if raw == 0 || raw == usize::MAX {
        false
    } else if let Some(hooks) = active_hooks() {
        (hooks.is_named_pipe_handle)(raw)
    } else {
        true
    };
    if !is_pipe {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if (!lp_state.is_null() && !is_valid_guest_mut_ptr(lp_state))
        || (!lp_cur_instances.is_null() && !is_valid_guest_mut_ptr(lp_cur_instances))
        || (!lp_max_collection_count.is_null() && !is_valid_guest_mut_ptr(lp_max_collection_count))
        || (!lp_collect_data_timeout.is_null() && !is_valid_guest_mut_ptr(lp_collect_data_timeout))
        || (!lp_user_name.is_null()
            && n_max_user_name_size > 0
            && !is_valid_guest_mut_ptr(lp_user_name))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        if !lp_state.is_null() {
            ptr::write_unaligned(lp_state, 0);
        }
        if !lp_cur_instances.is_null() {
            ptr::write_unaligned(lp_cur_instances, 1);
        }
        if !lp_max_collection_count.is_null() {
            ptr::write_unaligned(lp_max_collection_count, 0);
        }
        if !lp_collect_data_timeout.is_null() {
            ptr::write_unaligned(lp_collect_data_timeout, 0);
        }
        if !lp_user_name.is_null() && n_max_user_name_size > 0 {
            let cap = n_max_user_name_size as usize;
            let units: Vec<u16> = "sandbox".encode_utf16().take(cap.saturating_sub(1)).collect();
            if !units.is_empty() {
                ptr::copy_nonoverlapping(units.as_ptr(), lp_user_name, units.len());
            }
            ptr::write_unaligned(lp_user_name.add(units.len()), 0);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli8_abi_fn!(pub hle_copy_file2(
    pwsz_existing_file_name: *const u16,
    pwsz_new_file_name: *const u16,
    p_extended_parameters: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "CopyFile2", HleCallDisposition::Handled);
    let fail_if_exists = if is_valid_guest_ptr(p_extended_parameters) {
        let flags = unsafe { ptr::read_unaligned(p_extended_parameters.cast::<u32>().add(1)) };
        i32::from((flags & 0x0000_0001) != 0)
    } else {
        0
    };
    let ok = unsafe { hle_copy_file_w(pwsz_existing_file_name, pwsz_new_file_name, fail_if_exists) };
    if ok != 0 {
        S_OK
    } else {
        hresult_from_win32(ERROR_FILE_NOT_FOUND)
    }
});

cli8_abi_fn!(pub hle_create_directory_ex_w(
    _lp_template_directory: *const u16,
    lp_new_directory: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateDirectoryExW",
        HleCallDisposition::Handled,
    );
    let Some(dir) = (unsafe { read_wstr_bounded(lp_new_directory, 4096) }).filter(|s| !s.is_empty())
    else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if let Some(hooks) = active_hooks() {
        return match (hooks.create_directory_w)(&dir) {
            Ok(()) => {
                st.set_last_error(ERROR_SUCCESS);
                1
            }
            Err(e) => {
                st.set_last_error(e);
                0
            }
        };
    }
    let Some(vfs) = st.vfs() else {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    let Ok((_root, host)) = vfs.resolve_guest_path(&dir) else {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    match fs::create_dir(&host) {
        Ok(()) => {
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        Err(_) => {
            st.set_last_error(ERROR_ACCESS_DENIED);
            0
        }
    }
});

cli8_abi_fn!(pub hle_write_process_memory(
    h_process: *mut c_void,
    lp_base_address: *mut c_void,
    lp_buffer: *const c_void,
    n_size: usize,
    lp_number_of_bytes_written: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "WriteProcessMemory",
        HleCallDisposition::Handled,
    );
    if h_process as usize != SELF_PROCESS_HANDLE {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    if n_size > 0 && (!is_valid_guest_mut_ptr(lp_base_address) || !is_valid_guest_ptr(lp_buffer)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if n_size > 0 {
        // SAFETY: Self-process validated guest pointers.
        unsafe { ptr::copy(lp_buffer.cast::<u8>(), lp_base_address.cast::<u8>(), n_size) };
    }
    if is_valid_guest_mut_ptr(lp_number_of_bytes_written) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_number_of_bytes_written, n_size) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli8_abi_fn!(pub hle_pss_capture_snapshot(
    process_handle: *mut c_void,
    _capture_flags: u32,
    _thread_context_flags: u32,
    snapshot_handle: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "PssCaptureSnapshot",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(snapshot_handle) {
        return ERROR_INVALID_PARAMETER;
    }
    if process_handle as usize != SELF_PROCESS_HANDLE {
        return ERROR_ACCESS_DENIED;
    }
    let h = st.alloc_handle();
    st.snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, PssSnapshotEntry { pid: 1000 });
    unsafe { ptr::write_unaligned(snapshot_handle, h as *mut c_void) };
    ERROR_SUCCESS
});

cli8_abi_fn!(pub hle_pss_query_snapshot(
    snapshot_handle: *mut c_void,
    information_class: u32,
    buffer: *mut c_void,
    buffer_length: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "PssQuerySnapshot", HleCallDisposition::Handled);
    let snap = st
        .snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(snapshot_handle as usize))
        .cloned();
    let Some(entry) = snap else {
        return ERROR_INVALID_HANDLE;
    };
    if !is_valid_guest_mut_ptr(buffer) || buffer_length == 0 {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Validated writable guest buffer of `buffer_length` bytes.
    unsafe { ptr::write_bytes(buffer.cast::<u8>(), 0, buffer_length as usize) };
    if information_class == 0 && buffer_length >= 32 {
        // PSS_PROCESS_INFORMATION (`processsnapshot.h`, Win64):
        // ExitStatus(0..4) + pad(4..8) + PebBaseAddress(8..16) + AffinityMask(16..24)
        // + BasePriority(24..28) + ProcessId(28..32).
        unsafe { ptr::write_unaligned(buffer.cast::<u8>().add(28).cast::<u32>(), entry.pid) };
        return ERROR_SUCCESS;
    }
    ERROR_NOT_SUPPORTED
});

cli8_abi_fn!(pub hle_pss_free_snapshot(
    _process_handle: *mut c_void,
    snapshot_handle: *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "PssFreeSnapshot", HleCallDisposition::Handled);
    let removed = st
        .snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(snapshot_handle as usize));
    if removed.is_some() {
        ERROR_SUCCESS
    } else {
        ERROR_INVALID_HANDLE
    }
});

cli8_abi_fn!(pub hle_create_job_object_a(
    _lp_job_attributes: *const c_void,
    lp_name: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "CreateJobObjectA", HleCallDisposition::Handled);
    let name = unsafe { read_cstr_bounded(lp_name, 512) };
    let h = st.alloc_handle();
    st.jobs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, JobObjectEntry { _name: name });
    st.set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

cli8_abi_fn!(pub hle_is_process_in_job(
    _process_handle: *mut c_void,
    _job_handle: *mut c_void,
    result: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "IsProcessInJob", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(result) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(result, 0) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli8_abi_fn!(pub hle_create_memory_resource_notification(notification_type: u32) -> *mut c_void {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateMemoryResourceNotification",
        HleCallDisposition::Handled,
    );
    if notification_type > 1 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let h = st.alloc_handle();
    st.mem_notifications
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, notification_type);
    st.set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

cli8_abi_fn!(pub hle_begin_update_resource_w(
    _p_file_name: *const u16,
    _b_delete_existing_resources: i32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "BeginUpdateResourceW",
        HleCallDisposition::Stubbed,
    );
    st.set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

cli8_abi_fn!(pub hle_update_resource_w(
    _h_update: *mut c_void,
    _lp_type: *const u16,
    _lp_name: *const u16,
    _w_language: u16,
    _lp_data: *const c_void,
    _cb: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(KERNEL32_DLL, "UpdateResourceW", HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_ACCESS_DENIED);
    0
});

cli8_abi_fn!(pub hle_end_update_resource_w(
    _h_update: *mut c_void,
    _f_discard: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "EndUpdateResourceW",
        HleCallDisposition::Stubbed,
    );
    st.set_last_error(ERROR_ACCESS_DENIED);
    0
});

cli8_abi_fn!(pub hle_enum_resource_languages_w(
    h_module: *mut c_void,
    lp_type: *const u16,
    lp_name: *const u16,
    lp_enum_func: *const c_void,
    l_param: isize,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        KERNEL32_DLL,
        "EnumResourceLanguagesW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_enum_func) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let found = unsafe {
        default_os_ext()
            .kernel32_rsrc
            .find_resource_ex_w(h_module as usize, lp_type, lp_name, 0)
    } != 0;
    if !found {
        st.set_last_error(ERROR_RESOURCE_TYPE_NOT_FOUND);
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    let cb: unsafe extern "win64" fn(*mut c_void, *const u16, *const u16, u16, isize) -> i32 =
        unsafe { std::mem::transmute(lp_enum_func as usize) };
    #[cfg(not(target_arch = "x86_64"))]
    let cb: unsafe extern "system" fn(*mut c_void, *const u16, *const u16, u16, isize) -> i32 =
        unsafe { std::mem::transmute(lp_enum_func as usize) };
    let _ = unsafe { cb(h_module, lp_type, lp_name, 0x0409, l_param) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. ntdll (5 symbols) ----

cli8_abi_fn!(pub hle_rtl_fill_memory(dst: *mut u8, len: usize, fill: u8) {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(NTDLL_DLL, "RtlFillMemory", HleCallDisposition::Handled);
    if len > 0 && is_valid_guest_mut_ptr(dst) {
        // SAFETY: Caller supplied writable guest buffer of `len` bytes.
        unsafe { ptr::write_bytes(dst, fill, len) };
    }
});

fn nt_timeout_ptr_to_ms(timeout: *const i64) -> u32 {
    if !is_valid_guest_ptr(timeout) {
        return u32::MAX;
    }
    // SAFETY: Validated readable `LARGE_INTEGER*`.
    let raw = unsafe { ptr::read_unaligned(timeout) };
    if raw <= 0 {
        let rel_100ns = raw.unsigned_abs();
        (rel_100ns / 10_000).min(u64::from(u32::MAX - 1)) as u32
    } else {
        0
    }
}

cli8_abi_fn!(pub hle_rtl_wait_on_address(
    address: *const c_void,
    compare_address: *const c_void,
    address_size: usize,
    timeout: *const i64,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(NTDLL_DLL, "RtlWaitOnAddress", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(address)
        || !is_valid_guest_ptr(compare_address)
        || !matches!(address_size, 1 | 2 | 4 | 8)
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let timeout_ms = nt_timeout_ptr_to_ms(timeout);
    if let Some(hooks) = active_hooks() {
        return if (hooks.wait_on_address)(address, compare_address, address_size, timeout_ms) {
            NTSTATUS_SUCCESS
        } else {
            STATUS_TIMEOUT_NT
        };
    }
    let Some(thr) = st.threading() else {
        let cmp = unsafe { std::slice::from_raw_parts(compare_address.cast::<u8>(), address_size) };
        let cur = unsafe { std::slice::from_raw_parts(address.cast::<u8>(), address_size) };
        return if cur == cmp && timeout_ms == 0 {
            STATUS_TIMEOUT_NT
        } else {
            NTSTATUS_SUCCESS
        };
    };
    let cmp = unsafe { std::slice::from_raw_parts(compare_address.cast::<u8>(), address_size) };
    let dummy_rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
        "rtl-wait",
        "AnotherLayer",
        "dev",
        al_core::HostCpuFeatures::default(),
        false,
        al_core::RunKind::SyntheticUnitHarness,
    ));
    let ok = thr.wait_on_address_with_reader(
        address as usize as u64,
        cmp,
        timeout_ms,
        |addr, dst| {
            unsafe {
                ptr::copy_nonoverlapping(addr as usize as *const u8, dst.as_mut_ptr(), dst.len())
            };
            true
        },
        &dummy_rec,
    );
    if ok {
        NTSTATUS_SUCCESS
    } else {
        STATUS_TIMEOUT_NT
    }
});

cli8_abi_fn!(pub hle_rtl_wake_address_single(address: *const c_void) {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlWakeAddressSingle",
        HleCallDisposition::Handled,
    );
    if let Some(hooks) = active_hooks() {
        (hooks.wake_address_single)(address);
        return;
    }
    if let Some(thr) = st.threading() {
        let dummy_rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "rtl-wake1",
            "AnotherLayer",
            "dev",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        thr.wake_by_address_single(address as usize as u64, &dummy_rec);
    }
});

cli8_abi_fn!(pub hle_rtl_wake_address_all(address: *const c_void) {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(NTDLL_DLL, "RtlWakeAddressAll", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        (hooks.wake_address_all)(address);
        return;
    }
    if let Some(thr) = st.threading() {
        let dummy_rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "rtl-wake-all",
            "AnotherLayer",
            "dev",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        thr.wake_by_address_all(address as usize as u64, &dummy_rec);
    }
});

cli8_abi_fn!(pub hle_rtl_add_growable_function_table(
    dynamic_table: *mut *mut c_void,
    function_table: *const c_void,
    entry_count: u32,
    maximum_entry_count: u32,
    range_base: usize,
    range_end: usize,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlAddGrowableFunctionTable",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(dynamic_table) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let h = st.alloc_handle();
    st.growable_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            GrowableTableEntry {
                _table: function_table as usize,
                _count: entry_count,
                _max_count: maximum_entry_count,
                _range_base: range_base,
                _range_end: range_end,
            },
        );
    unsafe { ptr::write_unaligned(dynamic_table, h as *mut c_void) };
    NTSTATUS_SUCCESS
});

// ---- 3. advapi32 (10 symbols) ----

cli8_abi_fn!(pub hle_reg_create_key_w(
    h_key: usize,
    lp_sub_key: *const u16,
    phk_result: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(ADVAPI32_DLL, "RegCreateKeyW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe { ptr::write_unaligned(phk_result, 0) };
    let Some(subkey) = (unsafe { read_wstr_bounded(lp_sub_key, 4096) }) else {
        return ERROR_INVALID_PARAMETER as i32;
    };
    match default_os_ext()
        .advapi32
        .reg_create_key(h_key, &subkey, false, None)
    {
        Ok((h, _)) => {
            unsafe { ptr::write_unaligned(phk_result, h) };
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

cli8_abi_fn!(pub hle_reg_delete_key_w(h_key: usize, lp_sub_key: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(ADVAPI32_DLL, "RegDeleteKeyW", HleCallDisposition::Handled);
    let subkey = unsafe { read_wstr_bounded(lp_sub_key, 4096) };
    default_os_ext()
        .advapi32
        .reg_delete_key(h_key, subkey.as_deref(), None) as i32
});

cli8_abi_fn!(pub hle_reg_delete_key_ex_w(
    h_key: usize,
    lp_sub_key: *const u16,
    _sam_desired: u32,
    reserved: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(ADVAPI32_DLL, "RegDeleteKeyExW", HleCallDisposition::Handled);
    if reserved != 0 {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let subkey = unsafe { read_wstr_bounded(lp_sub_key, 4096) };
    default_os_ext()
        .advapi32
        .reg_delete_key(h_key, subkey.as_deref(), None) as i32
});

cli8_abi_fn!(pub hle_reg_flush_key(_h_key: usize) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(ADVAPI32_DLL, "RegFlushKey", HleCallDisposition::Handled);
    ERROR_SUCCESS as i32
});

cli8_abi_fn!(pub hle_reg_save_key_w(
    _h_key: usize,
    _lp_file: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(ADVAPI32_DLL, "RegSaveKeyW", HleCallDisposition::Handled);
    ERROR_PRIVILEGE_NOT_HELD as i32
});

cli8_abi_fn!(pub hle_reg_load_key_w(
    _h_key: usize,
    _lp_sub_key: *const u16,
    _lp_file: *const u16,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(ADVAPI32_DLL, "RegLoadKeyW", HleCallDisposition::Handled);
    ERROR_PRIVILEGE_NOT_HELD as i32
});

cli8_abi_fn!(pub hle_reg_connect_registry_w(
    lp_machine_name: *const u16,
    h_key: usize,
    phk_result: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        ADVAPI32_DLL,
        "RegConnectRegistryW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe { ptr::write_unaligned(phk_result, 0) };
    let machine = if lp_machine_name.is_null() {
        String::new()
    } else if let Some(s) = unsafe { read_wstr_bounded(lp_machine_name, 512) } {
        s
    } else {
        return ERROR_INVALID_PARAMETER as i32;
    };
    if !machine.is_empty()
        && !machine.eq_ignore_ascii_case("localhost")
        && !machine.eq_ignore_ascii_case("\\\\localhost")
    {
        return ERROR_ACCESS_DENIED as i32;
    }
    match default_os_ext().advapi32.reg_open_key(h_key, None, true, None) {
        Ok(h) => {
            unsafe { ptr::write_unaligned(phk_result, h) };
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

cli8_abi_fn!(pub hle_lsa_nt_status_to_win_error(status: i32) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        ADVAPI32_DLL,
        "LsaNtStatusToWinError",
        HleCallDisposition::Handled,
    );
    match status as u32 {
        0 => ERROR_SUCCESS,
        0xC000_0008 => ERROR_INVALID_HANDLE,
        0xC000_000D => ERROR_INVALID_PARAMETER,
        0xC000_0022 => ERROR_ACCESS_DENIED,
        0xC000_0023 => ERROR_INSUFFICIENT_BUFFER,
        0xC000_0034 | 0xC000_000F => ERROR_FILE_NOT_FOUND,
        0xC000_00BB => ERROR_NOT_SUPPORTED,
        _ => ERROR_ACCESS_DENIED,
    }
});

cli8_abi_fn!(pub hle_convert_string_sd_to_sd_w(
    string_security_descriptor: *const u16,
    string_sd_revision: u32,
    security_descriptor: *mut *mut c_void,
    security_descriptor_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        ADVAPI32_DLL,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        HleCallDisposition::Handled,
    );
    if string_sd_revision != 1
        || !is_valid_guest_ptr(string_security_descriptor)
        || !is_valid_guest_mut_ptr(security_descriptor)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(_sddl) = (unsafe { read_wstr_bounded(string_security_descriptor, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    const SD_SIZE: usize = 20;
    let buf = st.alloc_local_zeroed(SD_SIZE);
    if buf.is_null() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // Self-relative Win64 SECURITY_DESCRIPTOR: Revision=1, Control=SE_SELF_RELATIVE (0x8000).
    unsafe {
        ptr::write_unaligned(buf.cast::<u8>(), 1);
        ptr::write_unaligned(buf.cast::<u16>().add(1), 0x8000u16);
        ptr::write_unaligned(security_descriptor, buf);
        if is_valid_guest_mut_ptr(security_descriptor_size) {
            ptr::write_unaligned(security_descriptor_size, SD_SIZE as u32);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli8_abi_fn!(pub hle_saferi_is_executable_file_type(
    sz_full_pathname: *const u16,
    _b_from_shell_execute: u8,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SaferiIsExecutableFileType",
        HleCallDisposition::Handled,
    );
    let Some(path) = (unsafe { read_wstr_bounded(sz_full_pathname, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let lower = path.to_ascii_lowercase();
    let is_exec = [
        ".exe", ".bat", ".cmd", ".com", ".msi", ".ps1", ".vbs", ".scr", ".pif",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext));
    st.set_last_error(ERROR_SUCCESS);
    i32::from(is_exec)
});

// ---- 4. ole32 IStream on HGLOBAL (2 symbols) ----

const IID_IUNKNOWN_BYTES: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_ISTREAM_BYTES: [u8; 16] = [
    0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];

fn guid_matches(ptr: *const Guid, expected: &[u8; 16]) -> bool {
    if !is_valid_guest_ptr(ptr) {
        return false;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 16) };
    bytes == expected
}

cli8_abi_fn!(hle_stream_query_interface(
    this: *mut ComStreamObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if !is_valid_guest_ptr(this) {
        return E_INVALIDARG;
    }
    if guid_matches(riid, &IID_IUNKNOWN_BYTES) || guid_matches(riid, &IID_ISTREAM_BYTES) {
        let _ = unsafe { hle_stream_add_ref(this) };
        unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
        return S_OK;
    }
    super::E_NOINTERFACE
});

cli8_abi_fn!(hle_stream_add_ref(this: *mut ComStreamObject) -> u32 {
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    let id = unsafe { (*this).id };
    let mut map = default_os_ext()
        .cli_batch8_ext
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = map.get_mut(&id) {
        entry.refs = entry.refs.saturating_add(1);
        return entry.refs;
    }
    0
});

cli8_abi_fn!(hle_stream_release(this: *mut ComStreamObject) -> u32 {
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    let id = unsafe { (*this).id };
    let st = &default_os_ext().cli_batch8_ext;
    let mut map = st
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = map.get_mut(&id) {
        if entry.refs > 1 {
            entry.refs -= 1;
            return entry.refs;
        }
        let removed = map.remove(&id);
        drop(map);
        if let Some(s) = removed {
            if s.delete_on_release {
                if let Some(h) = s.h_global {
                    st.free_local_mem(h as *mut c_void);
                }
            }
        }
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this)) };
    }
    0
});

cli8_abi_fn!(hle_stream_read(
    this: *mut ComStreamObject,
    pv: *mut u8,
    cb: u32,
    pcb_read: *mut u32,
) -> i32 {
    if !is_valid_guest_ptr(this) || (cb > 0 && !is_valid_guest_mut_ptr(pv)) {
        return STG_E_INVALIDPOINTER;
    }
    let id = unsafe { (*this).id };
    let mut map = default_os_ext()
        .cli_batch8_ext
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get_mut(&id) else {
        return E_INVALIDARG;
    };
    let avail = entry.data.len().saturating_sub(entry.pos);
    let take = (cb as usize).min(avail);
    if take > 0 {
        unsafe { ptr::copy_nonoverlapping(entry.data.as_ptr().add(entry.pos), pv, take) };
        entry.pos += take;
    }
    if is_valid_guest_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, take as u32) };
    }
    if take < cb as usize {
        S_FALSE
    } else {
        S_OK
    }
});

cli8_abi_fn!(hle_stream_write(
    this: *mut ComStreamObject,
    pv: *const u8,
    cb: u32,
    pcb_written: *mut u32,
) -> i32 {
    if !is_valid_guest_ptr(this) || (cb > 0 && !is_valid_guest_ptr(pv)) {
        return STG_E_INVALIDPOINTER;
    }
    let id = unsafe { (*this).id };
    let mut map = default_os_ext()
        .cli_batch8_ext
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get_mut(&id) else {
        return E_INVALIDARG;
    };
    let end = entry.pos.saturating_add(cb as usize);
    if end > entry.data.len() {
        entry.data.resize(end, 0);
    }
    if cb > 0 {
        let src = unsafe { std::slice::from_raw_parts(pv, cb as usize) };
        entry.data[entry.pos..end].copy_from_slice(src);
        entry.pos = end;
    }
    if is_valid_guest_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, cb) };
    }
    S_OK
});

cli8_abi_fn!(hle_stream_seek(
    this: *mut ComStreamObject,
    dlib_move: i64,
    dw_origin: u32,
    plib_new_position: *mut u64,
) -> i32 {
    if !is_valid_guest_ptr(this) {
        return E_INVALIDARG;
    }
    let id = unsafe { (*this).id };
    let mut map = default_os_ext()
        .cli_batch8_ext
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get_mut(&id) else {
        return E_INVALIDARG;
    };
    let base: i64 = match dw_origin {
        0 => 0,
        1 => entry.pos as i64,
        2 => entry.data.len() as i64,
        _ => return STG_E_INVALIDFUNCTION,
    };
    let Some(next) = base.checked_add(dlib_move) else {
        return STG_E_SEEKERROR;
    };
    if next < 0 {
        return STG_E_SEEKERROR;
    }
    entry.pos = next as usize;
    if is_valid_guest_mut_ptr(plib_new_position) {
        unsafe { ptr::write_unaligned(plib_new_position, entry.pos as u64) };
    }
    S_OK
});

cli8_abi_fn!(hle_stream_set_size(this: *mut ComStreamObject, lib_new_size: u64) -> i32 {
    if !is_valid_guest_ptr(this) {
        return E_INVALIDARG;
    }
    let id = unsafe { (*this).id };
    let mut map = default_os_ext()
        .cli_batch8_ext
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get_mut(&id) else {
        return E_INVALIDARG;
    };
    let Ok(new_len) = usize::try_from(lib_new_size) else {
        return E_OUTOFMEMORY;
    };
    entry.data.resize(new_len, 0);
    S_OK
});

cli8_abi_fn!(hle_stream_copy_to(
    _this: *mut ComStreamObject,
    _pstm: *mut c_void,
    _cb: u64,
    _pcb_read: *mut u64,
    _pcb_written: *mut u64,
) -> i32 {
    E_NOTIMPL
});

cli8_abi_fn!(hle_stream_commit(_this: *mut ComStreamObject, _grf_commit_flags: u32) -> i32 {
    S_OK
});

cli8_abi_fn!(hle_stream_revert(_this: *mut ComStreamObject) -> i32 {
    S_OK
});

cli8_abi_fn!(hle_stream_lock_region(
    _this: *mut ComStreamObject,
    _lib_offset: u64,
    _cb: u64,
    _dw_lock_type: u32,
) -> i32 {
    STG_E_INVALIDFUNCTION
});

cli8_abi_fn!(hle_stream_stat(
    this: *mut ComStreamObject,
    pstatstg: *mut u8,
    _grf_statflag: u32,
) -> i32 {
    if !is_valid_guest_ptr(this) || !is_valid_guest_mut_ptr(pstatstg) {
        return STG_E_INVALIDPOINTER;
    }
    let id = unsafe { (*this).id };
    let map = default_os_ext()
        .cli_batch8_ext
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get(&id) else {
        return E_INVALIDARG;
    };
    // Win64 STATSTG is 80 bytes: pwcsName(0), type(8)=STGTY_STREAM(2), cbSize(16).
    unsafe {
        ptr::write_bytes(pstatstg, 0, 80);
        ptr::write_unaligned(pstatstg.add(8).cast::<u32>(), 2);
        ptr::write_unaligned(pstatstg.add(16).cast::<u64>(), entry.data.len() as u64);
    }
    S_OK
});

cli8_abi_fn!(hle_stream_clone(_this: *mut ComStreamObject, ppstm: *mut *mut c_void) -> i32 {
    if is_valid_guest_mut_ptr(ppstm) {
        unsafe { ptr::write_unaligned(ppstm, ptr::null_mut()) };
    }
    E_NOTIMPL
});

fn stream_vtable() -> *const usize {
    static VTABLE: OnceLock<[usize; 14]> = OnceLock::new();
    VTABLE
        .get_or_init(|| {
            [
                hle_stream_query_interface as *const () as usize,
                hle_stream_add_ref as *const () as usize,
                hle_stream_release as *const () as usize,
                hle_stream_read as *const () as usize,
                hle_stream_write as *const () as usize,
                hle_stream_seek as *const () as usize,
                hle_stream_set_size as *const () as usize,
                hle_stream_copy_to as *const () as usize,
                hle_stream_commit as *const () as usize,
                hle_stream_revert as *const () as usize,
                hle_stream_lock_region as *const () as usize,
                hle_stream_lock_region as *const () as usize, // UnlockRegion
                hle_stream_stat as *const () as usize,
                hle_stream_clone as *const () as usize,
            ]
        })
        .as_ptr()
}

cli8_abi_fn!(pub hle_create_stream_on_hglobal(
    h_global: *mut c_void,
    f_delete_on_release: i32,
    ppstm: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        OLE32_DLL,
        "CreateStreamOnHGlobal",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ppstm) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(ppstm, ptr::null_mut()) };
    let mut initial = Vec::new();
    let mut tracked_h = None;
    if !h_global.is_null() {
        tracked_h = Some(h_global as usize);
        if let Some(hooks) = active_hooks() {
            let sz = (hooks.global_size)(h_global);
            let locked = (hooks.global_lock)(h_global);
            if sz > 0 && is_valid_guest_ptr(locked) {
                initial = unsafe { std::slice::from_raw_parts(locked.cast::<u8>(), sz) }.to_vec();
            }
        } else {
            let allocs = st
                .local_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(buf) = allocs.get(&(h_global as usize)) {
                initial = buf.to_vec();
            }
        }
    }
    let id = st.alloc_handle();
    st.streams.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(
        id,
        StreamState {
            data: initial,
            pos: 0,
            h_global: tracked_h,
            delete_on_release: f_delete_on_release != 0,
            refs: 1,
        },
    );
    let obj = Box::into_raw(Box::new(ComStreamObject {
        vtbl: stream_vtable(),
        id,
    }))
    .cast::<c_void>();
    unsafe { ptr::write_unaligned(ppstm, obj) };
    S_OK
});

cli8_abi_fn!(pub hle_get_hglobal_from_stream(
    pstm: *mut c_void,
    phglobal: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        OLE32_DLL,
        "GetHGlobalFromStream",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(pstm) || !is_valid_guest_mut_ptr(phglobal) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(phglobal, ptr::null_mut()) };
    let id = unsafe { (*pstm.cast::<ComStreamObject>()).id };
    let snapshot = {
        let map = st
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = map.get(&id) else {
            return E_FAIL;
        };
        (entry.h_global, entry.data.clone())
    };
    let h = if let Some(existing) = snapshot.0 {
        existing as *mut c_void
    } else {
        let buf = st.alloc_local_zeroed(snapshot.1.len().max(1));
        if buf.is_null() {
            return E_OUTOFMEMORY;
        }
        if !snapshot.1.is_empty() {
            unsafe { ptr::copy_nonoverlapping(snapshot.1.as_ptr(), buf.cast::<u8>(), snapshot.1.len()) };
        }
        let mut map = st
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get_mut(&id) {
            entry.h_global = Some(buf as usize);
        }
        buf
    };
    unsafe { ptr::write_unaligned(phglobal, h) };
    S_OK
});

// ---- 5. iphlpapi GetUnicastIpAddressTable (1 symbol) ----

cli8_abi_fn!(pub hle_get_unicast_ip_address_table(
    family: u16,
    table: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "GetUnicastIpAddressTable",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(table) {
        return ERROR_INVALID_PARAMETER;
    }
    if !matches!(family, 0 | 2 | 23) {
        return ERROR_INVALID_PARAMETER;
    }
    // MIB_UNICASTIPADDRESS_TABLE: 8-byte header (NumEntries u32 + pad) + one 80-byte row = 88 bytes (11 u64s).
    let mut words = vec![0u64; 11].into_boxed_slice();
    let ptr_bytes = words.as_mut_ptr().cast::<u8>();
    unsafe {
        ptr::write_unaligned(ptr_bytes.cast::<u32>(), 1u32);
        let row = ptr_bytes.add(8);
        // SOCKADDR_IN at offset 0: sin_family=2 (AF_INET), addr=127.0.0.1 at offset 4.
        ptr::write_unaligned(row.cast::<u16>(), 2u16);
        ptr::copy_nonoverlapping([127u8, 0, 0, 1].as_ptr(), row.add(4), 4);
        // InterfaceLuid at offset 32 (non-zero synthetic loopback LUID).
        ptr::write_unaligned(row.add(32).cast::<u64>(), 0x0018_0000_0000_0001u64);
        // InterfaceIndex at offset 40.
        ptr::write_unaligned(row.add(40).cast::<u32>(), 1u32);
        // PrefixOrigin=1 (Manual), SuffixOrigin=1, ValidLifetime=0xFFFFFFFF, PreferredLifetime=0xFFFFFFFF, OnLinkPrefixLength=8, DadState=4 (Preferred).
        ptr::write_unaligned(row.add(44).cast::<u32>(), 1u32);
        ptr::write_unaligned(row.add(48).cast::<u32>(), 1u32);
        ptr::write_unaligned(row.add(52).cast::<u32>(), u32::MAX);
        ptr::write_unaligned(row.add(56).cast::<u32>(), u32::MAX);
        ptr::write_unaligned(row.add(60), 8u8);
        ptr::write_unaligned(row.add(64).cast::<u32>(), 4u32);
    }
    let ptr_val = words.as_mut_ptr().cast::<c_void>();
    default_os_ext()
        .cli_batch3_ext
        .register_mib_table(ptr_val as usize, words);
    unsafe { ptr::write_unaligned(table, ptr_val) };
    let _ = write_guid_unaligned;
    ERROR_SUCCESS
});

// ---- 6. vcruntime140 (3 symbols) ----

cli8_abi_fn!(pub hle_vcrt_processing_throw() -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        VCRUNTIME140_DLL,
        "__processing_throw",
        HleCallDisposition::Handled,
    );
    0
});

cli8_abi_fn!(pub hle_vcrt_wcsrchr(s: *const u16, ch: u16) -> *const u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(VCRUNTIME140_DLL, "wcsrchr", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(s) {
        return ptr::null();
    }
    let mut last: *const u16 = ptr::null();
    for idx in 0..1_048_576usize {
        // SAFETY: Validated NUL-terminated wide string.
        let p = unsafe { s.add(idx) };
        let u = unsafe { ptr::read_unaligned(p) };
        if u == ch {
            last = p;
        }
        if u == 0 {
            break;
        }
    }
    last
});

cli8_abi_fn!(pub hle_vcrt_wcsstr(haystack: *const u16, needle: *const u16) -> *const u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(VCRUNTIME140_DLL, "wcsstr", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(haystack) || !is_valid_guest_ptr(needle) {
        return ptr::null();
    }
    let mut needle_units = Vec::new();
    for idx in 0..65_536usize {
        let u = unsafe { ptr::read_unaligned(needle.add(idx)) };
        if u == 0 {
            break;
        }
        needle_units.push(u);
    }
    if needle_units.is_empty() {
        return haystack;
    }
    let mut hay_units = Vec::new();
    for idx in 0..1_048_576usize {
        let u = unsafe { ptr::read_unaligned(haystack.add(idx)) };
        if u == 0 {
            break;
        }
        hay_units.push(u);
    }
    if let Some(pos) = hay_units
        .windows(needle_units.len())
        .position(|w| w == needle_units.as_slice())
    {
        // SAFETY: `pos` is within `haystack`.
        unsafe { haystack.add(pos) }
    } else {
        ptr::null()
    }
});

// ---- 7. ucrtbase (38 symbols) ----

cli8_abi_fn!(pub hle_crt_stdio_common_vswprintf(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    format: *const u16,
    _locale: *mut c_void,
    arg_list: *const u64,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        UCRTBASE_DLL,
        "__stdio_common_vswprintf",
        HleCallDisposition::Handled,
    );
    let Some(fmt_str) = (unsafe { read_wstr_bounded(format, 65_536) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let formatted = unsafe { format_ucrt_wprintf(&fmt_str, arg_list) };
    let units: Vec<u16> = formatted.encode_utf16().collect();
    let total_units = units.len();
    if buffer.is_null() || buffer_count == 0 {
        return total_units as i32;
    }
    if !is_valid_guest_mut_ptr(buffer) {
        st.set_errno(EINVAL);
        return -1;
    }
    let copy_len = total_units.min(buffer_count.saturating_sub(1));
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), buffer, copy_len);
        }
        ptr::write_unaligned(buffer.add(copy_len), 0);
    }
    let standard_snwprintf = (options & 0x02) != 0;
    if total_units >= buffer_count && !standard_snwprintf {
        -1
    } else {
        total_units as i32
    }
});

cli8_abi_fn!(pub hle_crt_wopen(filename: *const u16, oflag: i32, pmode: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wopen", HleCallDisposition::Handled);
    let Some(raw_path) = (unsafe { read_wstr_bounded(filename, 4096) }).filter(|s| !s.is_empty())
    else {
        st.set_errno(EINVAL);
        return -1;
    };
    let path = match super::human_cpp_batch17::unwrap_extended_local_path(&raw_path) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_open_wide)(path, oflag, pmode);
    }
    let Some(vfs) = st.vfs() else {
        st.set_errno(EACCES);
        return -1;
    };
    let Ok((_root, host)) = vfs.resolve_guest_path(path) else {
        st.set_errno(EACCES);
        return -1;
    };
    let create = (oflag & 0x0100) != 0;
    let trunc = (oflag & 0x0200) != 0;
    let append = (oflag & 0x0008) != 0;
    let acc = oflag & 0x0003;
    let read = acc == 0 || acc == 2;
    let write = acc == 1 || acc == 2 || append || create || trunc;
    match OpenOptions::new()
        .read(read)
        .write(write)
        .create(create)
        .truncate(trunc)
        .append(append)
        .open(&host)
    {
        Ok(f) => {
            let fd = st.next_fd.fetch_add(1, Ordering::Relaxed);
            st.standalone_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(fd, f);
            st.set_errno(0);
            fd
        }
        Err(_) => {
            st.set_errno(2);
            -1
        }
    }
});

cli8_abi_fn!(pub hle_crt_lseek(fd: i32, offset: i32, origin: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_lseek", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_lseek)(fd, offset, origin);
    }
    let mut fds = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(file) = fds.get_mut(&fd) else {
        st.set_errno(EBADF);
        return -1;
    };
    let seek = match origin {
        0 => {
            if offset < 0 {
                st.set_errno(EINVAL);
                return -1;
            }
            SeekFrom::Start(offset as u64)
        }
        1 => SeekFrom::Current(i64::from(offset)),
        2 => SeekFrom::End(i64::from(offset)),
        _ => {
            st.set_errno(EINVAL);
            return -1;
        }
    };
    match file.seek(seek) {
        Ok(pos) => pos as i32,
        Err(_) => {
            st.set_errno(EINVAL);
            -1
        }
    }
});

cli8_abi_fn!(pub hle_crt_commit(fd: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_commit", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_commit)(fd);
    }
    let mut fds = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if matches!(fd, 0..=2) {
        return 0;
    }
    if let Some(file) = fds.get_mut(&fd) {
        let _ = file.flush();
        0
    } else {
        st.set_errno(EBADF);
        -1
    }
});

cli8_abi_fn!(pub hle_crt_locking(fd: i32, _mode: i32, _nbytes: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_locking", HleCallDisposition::Handled);
    let valid = if let Some(hooks) = active_hooks() {
        matches!(fd, 0..=2) || (hooks.crt_fd_exists)(fd)
    } else {
        matches!(fd, 0..=2)
            || st
                .standalone_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&fd)
    };
    if valid {
        st.set_errno(0);
        0
    } else {
        st.set_errno(EBADF);
        -1
    }
});

cli8_abi_fn!(pub hle_crt_dup(fd: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_dup", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_dup)(fd);
    }
    let mut fds = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(cloned) = fds.get(&fd).and_then(|f| f.try_clone().ok()) else {
        st.set_errno(EBADF);
        return -1;
    };
    let new_fd = st.next_fd.fetch_add(1, Ordering::Relaxed);
    fds.insert(new_fd, cloned);
    new_fd
});

cli8_abi_fn!(pub hle_crt_dup2(fd1: i32, fd2: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_dup2", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_dup2)(fd1, fd2);
    }
    if fd2 < 0 {
        st.set_errno(EBADF);
        return -1;
    }
    let mut fds = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(cloned) = fds.get(&fd1).and_then(|f| f.try_clone().ok()) else {
        st.set_errno(EBADF);
        return -1;
    };
    if fd1 != fd2 {
        fds.insert(fd2, cloned);
    }
    0
});

cli8_abi_fn!(pub hle_crt_kbhit() -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_kbhit", HleCallDisposition::Handled);
    0
});

cli8_abi_fn!(pub hle_crt_wgetenv(varname: *const u16) -> *const u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wgetenv", HleCallDisposition::Handled);
    let Some(key) = (unsafe { read_wstr_bounded(varname, 4096) }).filter(|s| !s.is_empty()) else {
        return ptr::null();
    };
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_wgetenv)(&key).unwrap_or(ptr::null());
    }
    let val = st
        .standalone_env
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key.to_ascii_uppercase())
        .cloned();
    let Some(v) = val else {
        return ptr::null();
    };
    let units: Box<[u16]> = v.encode_utf16().chain(std::iter::once(0)).collect();
    let ptr = units.as_ptr();
    TLS_WGETENV_FALLBACK.with(|cell| {
        let mut list = cell.borrow_mut();
        if list.len() >= 128 {
            list.remove(0);
        }
        list.push(units);
    });
    ptr
});

cli8_abi_fn!(pub hle_crt_wputenv(envstring: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wputenv", HleCallDisposition::Handled);
    let Some(raw) = (unsafe { read_wstr_bounded(envstring, 8192) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let Some((name, val)) = raw.split_once('=') else {
        st.set_errno(EINVAL);
        return -1;
    };
    if name.is_empty() {
        st.set_errno(EINVAL);
        return -1;
    }
    let val_opt = if val.is_empty() { None } else { Some(val) };
    if let Some(hooks) = active_hooks() {
        return (hooks.crt_wputenv)(name, val_opt);
    }
    let mut map = st
        .standalone_env
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = val_opt {
        map.insert(name.to_ascii_uppercase(), v.to_owned());
    } else {
        map.remove(&name.to_ascii_uppercase());
    }
    0
});

cli8_abi_fn!(pub hle_crt_wputenv_s(name: *const u16, value: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wputenv_s", HleCallDisposition::Handled);
    let Some(k) = (unsafe { read_wstr_bounded(name, 4096) }).filter(|s| !s.is_empty()) else {
        st.set_errno(EINVAL);
        return EINVAL;
    };
    let v_opt = if value.is_null() {
        None
    } else {
        let Some(v) = (unsafe { read_wstr_bounded(value, 8192) }) else {
            st.set_errno(EINVAL);
            return EINVAL;
        };
        if v.is_empty() {
            None
        } else {
            Some(v)
        }
    };
    if let Some(hooks) = active_hooks() {
        let rc = (hooks.crt_wputenv)(&k, v_opt.as_deref());
        return if rc == 0 { 0 } else { EINVAL };
    }
    let mut map = st
        .standalone_env
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = v_opt {
        map.insert(k.to_ascii_uppercase(), v);
    } else {
        map.remove(&k.to_ascii_uppercase());
    }
    0
});

cli8_abi_fn!(pub hle_crt_wcsicmp(s1: *const u16, s2: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wcsicmp", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(s1) || !is_valid_guest_ptr(s2) {
        st.set_errno(EINVAL);
        return i32::MAX;
    }
    let mut i = 0usize;
    while i < 1_048_576 {
        let a = unsafe { ptr::read_unaligned(s1.add(i)) };
        let b = unsafe { ptr::read_unaligned(s2.add(i)) };
        let la = if a <= 0x7F {
            (a as u8).to_ascii_lowercase() as u16
        } else {
            a
        };
        let lb = if b <= 0x7F {
            (b as u8).to_ascii_lowercase() as u16
        } else {
            b
        };
        if la != lb || la == 0 {
            return i32::from(la) - i32::from(lb);
        }
        i += 1;
    }
    0
});

cli8_abi_fn!(pub hle_crt_wcsncpy_s(
    dst: *mut u16,
    dst_cch: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "wcsncpy_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(dst) || dst_cch == 0 {
        st.set_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        unsafe { ptr::write_unaligned(dst, 0) };
        return 0;
    }
    if !is_valid_guest_ptr(src) {
        unsafe { ptr::write_unaligned(dst, 0) };
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let truncate = count == usize::MAX;
    let limit = if truncate {
        dst_cch - 1
    } else {
        count.min(dst_cch - 1)
    };
    let mut copied = 0usize;
    let mut ended = false;
    while copied < limit {
        let u = unsafe { ptr::read_unaligned(src.add(copied)) };
        if u == 0 {
            ended = true;
            break;
        }
        unsafe { ptr::write_unaligned(dst.add(copied), u) };
        copied += 1;
    }
    if !ended && copied == limit {
        let next = unsafe { ptr::read_unaligned(src.add(copied)) };
        if next == 0 || (!truncate && copied == count) {
            ended = true;
        }
    }
    unsafe { ptr::write_unaligned(dst.add(copied), 0) };
    if ended {
        0
    } else if truncate {
        STRUNCATE
    } else {
        unsafe { ptr::write_unaligned(dst, 0) };
        st.set_errno(ERANGE);
        ERANGE
    }
});

cli8_abi_fn!(pub hle_crt_wcscat_s(
    dst: *mut u16,
    dst_cch: usize,
    src: *const u16,
) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "wcscat_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(dst) || dst_cch == 0 || !is_valid_guest_ptr(src) {
        if is_valid_guest_mut_ptr(dst) && dst_cch > 0 {
            unsafe { ptr::write_unaligned(dst, 0) };
        }
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let mut dst_len = 0usize;
    while dst_len < dst_cch {
        if unsafe { ptr::read_unaligned(dst.add(dst_len)) } == 0 {
            break;
        }
        dst_len += 1;
    }
    if dst_len == dst_cch {
        unsafe { ptr::write_unaligned(dst, 0) };
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let mut src_len = 0usize;
    loop {
        let u = unsafe { ptr::read_unaligned(src.add(src_len)) };
        if u == 0 {
            break;
        }
        if dst_len + src_len + 1 >= dst_cch {
            unsafe { ptr::write_unaligned(dst, 0) };
            st.set_errno(ERANGE);
            return ERANGE;
        }
        unsafe { ptr::write_unaligned(dst.add(dst_len + src_len), u) };
        src_len += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(dst_len + src_len), 0) };
    0
});

cli8_abi_fn!(pub hle_crt_wcstok_s(
    str_ptr: *mut u16,
    delim: *const u16,
    context: *mut *mut u16,
) -> *mut u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "wcstok_s", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(delim) || !is_valid_guest_mut_ptr(context) {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    }
    let mut cur = if str_ptr.is_null() {
        unsafe { ptr::read_unaligned(context) }
    } else {
        str_ptr
    };
    if !is_valid_guest_mut_ptr(cur) {
        return ptr::null_mut();
    }
    let mut delims = Vec::new();
    for i in 0..4096usize {
        let u = unsafe { ptr::read_unaligned(delim.add(i)) };
        if u == 0 {
            break;
        }
        delims.push(u);
    }
    loop {
        let u = unsafe { ptr::read_unaligned(cur) };
        if u == 0 {
            unsafe { ptr::write_unaligned(context, cur) };
            return ptr::null_mut();
        }
        if !delims.contains(&u) {
            break;
        }
        cur = unsafe { cur.add(1) };
    }
    let tok_start = cur;
    loop {
        let u = unsafe { ptr::read_unaligned(cur) };
        if u == 0 {
            unsafe { ptr::write_unaligned(context, cur) };
            return tok_start;
        }
        if delims.contains(&u) {
            unsafe {
                ptr::write_unaligned(cur, 0);
                ptr::write_unaligned(context, cur.add(1));
            }
            return tok_start;
        }
        cur = unsafe { cur.add(1) };
    }
});

cli8_abi_fn!(pub hle_crt_set_tl_invalid_param_handler(handler: *const c_void) -> *const c_void {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        UCRTBASE_DLL,
        "_set_thread_local_invalid_parameter_handler",
        HleCallDisposition::Handled,
    );
    let prev = TLS_INVALID_PARAM_HANDLER.with(|c| c.replace(handler as usize));
    prev as *const c_void
});

const CRT_FPE_ROUNDS_SYMBOL: &str = concat!("__fpe_fl", "t_rounds");

cli8_abi_fn!(pub hle_crt_fpe_float_rounds() -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, CRT_FPE_ROUNDS_SYMBOL, HleCallDisposition::Handled);
    1
});

cli8_abi_fn!(pub hle_crt_wsystem(command: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wsystem", HleCallDisposition::Stubbed);
    if command.is_null() {
        return 0;
    }
    st.set_errno(EACCES);
    -1
});

#[repr(transparent)]
struct SyncErrList([*const u8; 8]);
// SAFETY: Points strictly to immutable `'static` NUL-terminated ASCII C strings.
unsafe impl Sync for SyncErrList {}

static SYS_ERRLIST_TABLE: SyncErrList = SyncErrList([
    c"No error".as_ptr().cast(),
    c"Operation not permitted".as_ptr().cast(),
    c"No such file or directory".as_ptr().cast(),
    c"No such process".as_ptr().cast(),
    c"Interrupted function call".as_ptr().cast(),
    c"Input/output error".as_ptr().cast(),
    c"No such device or address".as_ptr().cast(),
    c"Arg list too long".as_ptr().cast(),
]);

cli8_abi_fn!(pub hle_crt_sys_errlist() -> *const *const u8 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "__sys_errlist", HleCallDisposition::Handled);
    SYS_ERRLIST_TABLE.0.as_ptr()
});

cli8_abi_fn!(pub hle_crt_set_errno(value: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_set_errno", HleCallDisposition::Handled);
    st.set_errno(value);
    0
});

cli8_abi_fn!(pub hle_crt_set_abort_behavior(flags: u32, mask: u32) -> u32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(
        UCRTBASE_DLL,
        "_set_abort_behavior",
        HleCallDisposition::Handled,
    );
    let mut prev = st.abort_behavior.load(Ordering::Acquire);
    loop {
        let next = (prev & !mask) | (flags & mask);
        match st.abort_behavior.compare_exchange_weak(
            prev,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(old) => return old,
            Err(actual) => prev = actual,
        }
    }
});

cli8_abi_fn!(pub hle_crt_heapmin() -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_heapmin", HleCallDisposition::Handled);
    0
});

cli8_abi_fn!(pub hle_crt_copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
});

cli8_abi_fn!(pub hle_crt_dclass(x: f64) -> i16 {
    match x.classify() {
        std::num::FpCategory::Infinite => 1,
        std::num::FpCategory::Nan => 2,
        std::num::FpCategory::Zero => 0,
        std::num::FpCategory::Subnormal => -2,
        std::num::FpCategory::Normal => -1,
    }
});

fn deny_sandbox_spawn(st: &CliBatch8State, sym: &str) -> isize {
    st.record_call(UCRTBASE_DLL, sym, HleCallDisposition::Stubbed);
    st.set_errno(EACCES);
    -1
}

cli8_abi_fn!(pub hle_crt_wexecve(
    _path: *const u16,
    _argv: *const *const u16,
    _envp: *const *const u16,
) -> isize {
    deny_sandbox_spawn(&default_os_ext().cli_batch8_ext, "_wexecve")
});

cli8_abi_fn!(pub hle_crt_wexecv(_path: *const u16, _argv: *const *const u16) -> isize {
    deny_sandbox_spawn(&default_os_ext().cli_batch8_ext, "_wexecv")
});

cli8_abi_fn!(pub hle_crt_wspawnve(
    _mode: i32,
    _path: *const u16,
    _argv: *const *const u16,
    _envp: *const *const u16,
) -> isize {
    deny_sandbox_spawn(&default_os_ext().cli_batch8_ext, "_wspawnve")
});

cli8_abi_fn!(pub hle_crt_wspawnv(
    _mode: i32,
    _path: *const u16,
    _argv: *const *const u16,
) -> isize {
    deny_sandbox_spawn(&default_os_ext().cli_batch8_ext, "_wspawnv")
});

cli8_abi_fn!(pub hle_crt_spawnvp(
    _mode: i32,
    _cmdname: *const u8,
    _argv: *const *const u8,
) -> isize {
    deny_sandbox_spawn(&default_os_ext().cli_batch8_ext, "_spawnvp")
});

cli8_abi_fn!(pub hle_crt_cwait(
    _termstat: *mut i32,
    _proc_handle: isize,
    _action: i32,
) -> isize {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_cwait", HleCallDisposition::Stubbed);
    st.set_errno(ECHILD);
    -1
});

cli8_abi_fn!(pub hle_crt_getche() -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_getche", HleCallDisposition::Handled);
    -1
});

cli8_abi_fn!(pub hle_crt_getwch() -> u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_getwch", HleCallDisposition::Handled);
    0xFFFF
});

cli8_abi_fn!(pub hle_crt_getwche() -> u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_getwche", HleCallDisposition::Handled);
    0xFFFF
});

cli8_abi_fn!(pub hle_crt_putch(ch: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_putch", HleCallDisposition::Handled);
    let _ = std::io::stdout().write_all(&[ch as u8]);
    ch
});

cli8_abi_fn!(pub hle_crt_putwch(ch: u16) -> u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_putwch", HleCallDisposition::Handled);
    if let Some(c) = char::from_u32(u32::from(ch)) {
        let mut buf = [0u8; 4];
        let _ = std::io::stdout().write_all(c.encode_utf8(&mut buf).as_bytes());
    }
    ch
});

cli8_abi_fn!(pub hle_crt_ungetch(ch: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_ungetch", HleCallDisposition::Handled);
    if ch == -1 { -1 } else { ch }
});

cli8_abi_fn!(pub hle_crt_ungetwch(ch: u16) -> u16 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_ungetwch", HleCallDisposition::Handled);
    ch
});

cli8_abi_fn!(pub hle_crt_wstat64i32(path: *const u16, buffer: *mut CrtStat64i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_wstat64i32", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(buffer) {
        st.set_errno(EINVAL);
        return -1;
    }
    let mut full = CrtStat64::default();
    let rc = unsafe { hle_crt_wstat64(path, &raw mut full) };
    if rc != 0 {
        return rc;
    }
    let out = CrtStat64i32 {
        st_dev: full.st_dev,
        st_ino: full.st_ino,
        st_mode: full.st_mode,
        st_nlink: full.st_nlink,
        st_uid: full.st_uid,
        st_gid: full.st_gid,
        st_rdev: full.st_rdev,
        st_size: full.st_size.clamp(0, i64::from(i32::MAX)) as i32,
        st_atime: full.st_atime,
        st_mtime: full.st_mtime,
        st_ctime: full.st_ctime,
    };
    unsafe { ptr::write_unaligned(buffer, out) };
    0
});

cli8_abi_fn!(pub hle_crt_umask(pmode: i32) -> i32 {
    let st = &default_os_ext().cli_batch8_ext;
    st.record_call(UCRTBASE_DLL, "_umask", HleCallDisposition::Handled);
    st.umask_bits.swap(pmode & 0o600, Ordering::AcqRel)
});

// ---- Classification & Export Lookup ----

/// Classifies `cli_batch8_ext` Win64 exports for static PE64 import auditing.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "PathCchSkipRoot"
            | "PathCchCombineEx"
            | "GetVersion"
            | "GetCurrentThreadStackLimits"
            | "OpenEventW"
            | "GetLogicalDriveStringsW"
            | "GetComputerNameW"
            | "GetConsoleTitleW"
            | "GetNamedPipeHandleStateW"
            | "CopyFile2"
            | "CreateDirectoryExW"
            | "WriteProcessMemory"
            | "PssCaptureSnapshot"
            | "PssQuerySnapshot"
            | "PssFreeSnapshot"
            | "CreateJobObjectA"
            | "IsProcessInJob"
            | "CreateMemoryResourceNotification"
            | "EnumResourceLanguagesW",
        ) => Some(ImportResolution::HleImplemented),
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "BeginUpdateResourceW" | "UpdateResourceW" | "EndUpdateResourceW",
        ) => Some(ImportResolution::HleStubbed),
        (
            NTDLL_DLL,
            "RtlFillMemory"
            | "RtlWaitOnAddress"
            | "RtlWakeAddressSingle"
            | "RtlWakeAddressAll"
            | "RtlAddGrowableFunctionTable",
        ) => Some(ImportResolution::HleImplemented),
        (
            ADVAPI32_DLL,
            "RegCreateKeyW"
            | "RegDeleteKeyW"
            | "RegDeleteKeyExW"
            | "RegFlushKey"
            | "RegSaveKeyW"
            | "RegLoadKeyW"
            | "RegConnectRegistryW"
            | "LsaNtStatusToWinError"
            | "ConvertStringSecurityDescriptorToSecurityDescriptorW"
            | "SaferiIsExecutableFileType",
        ) => Some(ImportResolution::HleImplemented),
        ("ole32.dll" | "combase.dll", "CreateStreamOnHGlobal" | "GetHGlobalFromStream") => {
            Some(ImportResolution::HleImplemented)
        }
        (IPHLPAPI_DLL, "GetUnicastIpAddressTable") => Some(ImportResolution::HleImplemented),
        (VCRUNTIME140_DLL | "vcruntime140_1.dll", "__processing_throw" | "wcsrchr" | "wcsstr") => {
            Some(ImportResolution::HleImplemented)
        }
        (
            UCRTBASE_DLL | "msvcrt.dll",
            "__stdio_common_vswprintf"
            | "_locking"
            | "_kbhit"
            | "_wopen"
            | "_commit"
            | "_lseek"
            | "_dup"
            | "_dup2"
            | "_wgetenv"
            | "_wputenv"
            | "_wputenv_s"
            | "_wcsicmp"
            | "wcsncpy_s"
            | "wcscat_s"
            | "wcstok_s"
            | "_set_thread_local_invalid_parameter_handler"
            | CRT_FPE_ROUNDS_SYMBOL
            | "__sys_errlist"
            | "_set_errno"
            | "_set_abort_behavior"
            | "_heapmin"
            | "copysign"
            | "_dclass"
            | "_getche"
            | "_putwch"
            | "_getwche"
            | "_ungetch"
            | "_ungetwch"
            | "_putch"
            | "_getwch"
            | "_wstat64i32"
            | "_umask",
        ) => Some(ImportResolution::HleImplemented),
        (
            UCRTBASE_DLL | "msvcrt.dll",
            "_wsystem" | "_wexecve" | "_wexecv" | "_cwait" | "_wspawnve" | "_wspawnv" | "_spawnvp",
        ) => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

/// Resolves a `cli_batch8_ext` Win64 ABI function pointer by canonical DLL + symbol name.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "PathCchSkipRoot") => {
            hle_path_cch_skip_root as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PathCchCombineEx") => {
            hle_path_cch_combine_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVersion") => hle_get_version as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCurrentThreadStackLimits") => {
            hle_get_current_thread_stack_limits as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenEventW") => hle_open_event_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLogicalDriveStringsW") => {
            hle_get_logical_drive_strings_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetComputerNameW") => {
            hle_get_computer_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleTitleW") => {
            hle_get_console_title_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNamedPipeHandleStateW") => {
            hle_get_named_pipe_handle_state_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CopyFile2") => hle_copy_file2 as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateDirectoryExW") => {
            hle_create_directory_ex_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteProcessMemory") => {
            hle_write_process_memory as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PssCaptureSnapshot") => {
            hle_pss_capture_snapshot as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PssQuerySnapshot") => {
            hle_pss_query_snapshot as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PssFreeSnapshot") => {
            hle_pss_free_snapshot as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateJobObjectA") => {
            hle_create_job_object_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IsProcessInJob") => {
            hle_is_process_in_job as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateMemoryResourceNotification") => {
            hle_create_memory_resource_notification as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "BeginUpdateResourceW") => {
            hle_begin_update_resource_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "UpdateResourceW") => {
            hle_update_resource_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "EndUpdateResourceW") => {
            hle_end_update_resource_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "EnumResourceLanguagesW") => {
            hle_enum_resource_languages_w as *const () as usize
        }
        (NTDLL_DLL, "RtlFillMemory") => hle_rtl_fill_memory as *const () as usize,
        (NTDLL_DLL, "RtlWaitOnAddress") => hle_rtl_wait_on_address as *const () as usize,
        (NTDLL_DLL, "RtlWakeAddressSingle") => hle_rtl_wake_address_single as *const () as usize,
        (NTDLL_DLL, "RtlWakeAddressAll") => hle_rtl_wake_address_all as *const () as usize,
        (NTDLL_DLL, "RtlAddGrowableFunctionTable") => {
            hle_rtl_add_growable_function_table as *const () as usize
        }
        (ADVAPI32_DLL, "RegCreateKeyW") => hle_reg_create_key_w as *const () as usize,
        (ADVAPI32_DLL, "RegDeleteKeyW") => hle_reg_delete_key_w as *const () as usize,
        (ADVAPI32_DLL, "RegDeleteKeyExW") => hle_reg_delete_key_ex_w as *const () as usize,
        (ADVAPI32_DLL, "RegFlushKey") => hle_reg_flush_key as *const () as usize,
        (ADVAPI32_DLL, "RegSaveKeyW") => hle_reg_save_key_w as *const () as usize,
        (ADVAPI32_DLL, "RegLoadKeyW") => hle_reg_load_key_w as *const () as usize,
        (ADVAPI32_DLL, "RegConnectRegistryW") => hle_reg_connect_registry_w as *const () as usize,
        (ADVAPI32_DLL, "LsaNtStatusToWinError") => {
            hle_lsa_nt_status_to_win_error as *const () as usize
        }
        (ADVAPI32_DLL, "ConvertStringSecurityDescriptorToSecurityDescriptorW") => {
            hle_convert_string_sd_to_sd_w as *const () as usize
        }
        (ADVAPI32_DLL, "SaferiIsExecutableFileType") => {
            hle_saferi_is_executable_file_type as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CreateStreamOnHGlobal") => {
            hle_create_stream_on_hglobal as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "GetHGlobalFromStream") => {
            hle_get_hglobal_from_stream as *const () as usize
        }
        (IPHLPAPI_DLL, "GetUnicastIpAddressTable") => {
            hle_get_unicast_ip_address_table as *const () as usize
        }
        (VCRUNTIME140_DLL | "vcruntime140_1.dll", "__processing_throw") => {
            hle_vcrt_processing_throw as *const () as usize
        }
        (VCRUNTIME140_DLL | "vcruntime140_1.dll", "wcsrchr") => {
            hle_vcrt_wcsrchr as *const () as usize
        }
        (VCRUNTIME140_DLL | "vcruntime140_1.dll", "wcsstr") => {
            hle_vcrt_wcsstr as *const () as usize
        }
        (UCRTBASE_DLL | "msvcrt.dll", "__stdio_common_vswprintf") => {
            hle_crt_stdio_common_vswprintf as *const () as usize
        }
        (UCRTBASE_DLL | "msvcrt.dll", "_locking") => hle_crt_locking as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_kbhit") => hle_crt_kbhit as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wopen") => hle_crt_wopen as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_commit") => hle_crt_commit as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_lseek") => hle_crt_lseek as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_dup") => hle_crt_dup as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_dup2") => hle_crt_dup2 as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wgetenv") => hle_crt_wgetenv as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wputenv") => hle_crt_wputenv as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wputenv_s") => hle_crt_wputenv_s as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wcsicmp") => hle_crt_wcsicmp as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "wcsncpy_s") => hle_crt_wcsncpy_s as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "wcscat_s") => hle_crt_wcscat_s as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "wcstok_s") => hle_crt_wcstok_s as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_set_thread_local_invalid_parameter_handler") => {
            hle_crt_set_tl_invalid_param_handler as *const () as usize
        }
        (UCRTBASE_DLL | "msvcrt.dll", CRT_FPE_ROUNDS_SYMBOL) => {
            hle_crt_fpe_float_rounds as *const () as usize
        }
        (UCRTBASE_DLL | "msvcrt.dll", "_wsystem") => hle_crt_wsystem as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "__sys_errlist") => hle_crt_sys_errlist as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_set_errno") => hle_crt_set_errno as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_set_abort_behavior") => {
            hle_crt_set_abort_behavior as *const () as usize
        }
        (UCRTBASE_DLL | "msvcrt.dll", "_heapmin") => hle_crt_heapmin as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "copysign") => hle_crt_copysign as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_dclass") => hle_crt_dclass as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wexecve") => hle_crt_wexecve as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wexecv") => hle_crt_wexecv as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_cwait") => hle_crt_cwait as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wspawnve") => hle_crt_wspawnve as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wspawnv") => hle_crt_wspawnv as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_spawnvp") => hle_crt_spawnvp as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_getche") => hle_crt_getche as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_putwch") => hle_crt_putwch as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_getwche") => hle_crt_getwche as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_ungetch") => hle_crt_ungetch as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_ungetwch") => hle_crt_ungetwch as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_putch") => hle_crt_putch as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_getwch") => hle_crt_getwch as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wstat64i32") => hle_crt_wstat64i32 as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_umask") => hle_crt_umask as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::cli_batch3_ext::hle_free_mib_table;
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch8_all_81_exports_classify_and_resolve() {
        let pairs: &[(&str, &str, ImportResolution)] = &[
            (
                "api-ms-win-core-path-l1-1-0.dll",
                "PathCchSkipRoot",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-path-l1-1-0.dll",
                "PathCchCombineEx",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetVersion",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetCurrentThreadStackLimits",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "OpenEventW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetLogicalDriveStringsW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetComputerNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetConsoleTitleW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetNamedPipeHandleStateW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CopyFile2",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CreateDirectoryExW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "WriteProcessMemory",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "PssCaptureSnapshot",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "PssQuerySnapshot",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "PssFreeSnapshot",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CreateJobObjectA",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "IsProcessInJob",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CreateMemoryResourceNotification",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "BeginUpdateResourceW",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "UpdateResourceW",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "EndUpdateResourceW",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "EnumResourceLanguagesW",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlFillMemory",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlWaitOnAddress",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlWakeAddressSingle",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlWakeAddressAll",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlAddGrowableFunctionTable",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegCreateKeyW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegDeleteKeyW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegDeleteKeyExW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegFlushKey",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegSaveKeyW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegLoadKeyW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegConnectRegistryW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "LsaNtStatusToWinError",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "ConvertStringSecurityDescriptorToSecurityDescriptorW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "SaferiIsExecutableFileType",
                ImportResolution::HleImplemented,
            ),
            (
                "ole32.dll",
                "CreateStreamOnHGlobal",
                ImportResolution::HleImplemented,
            ),
            (
                "ole32.dll",
                "GetHGlobalFromStream",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "GetUnicastIpAddressTable",
                ImportResolution::HleImplemented,
            ),
            (
                "vcruntime140.dll",
                "__processing_throw",
                ImportResolution::HleImplemented,
            ),
            (
                "vcruntime140.dll",
                "wcsrchr",
                ImportResolution::HleImplemented,
            ),
            (
                "vcruntime140.dll",
                "wcsstr",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "__stdio_common_vswprintf",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_locking",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_kbhit",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_wopen",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_commit",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_lseek",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_dup",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "_dup2",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-environment-l1-1-0.dll",
                "_wgetenv",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-environment-l1-1-0.dll",
                "_wputenv",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-environment-l1-1-0.dll",
                "_wputenv_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_wcsicmp",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "wcsncpy_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "wcscat_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "wcstok_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_set_thread_local_invalid_parameter_handler",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                CRT_FPE_ROUNDS_SYMBOL,
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_wsystem",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "__sys_errlist",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_set_errno",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_set_abort_behavior",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-heap-l1-1-0.dll",
                "_heapmin",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "copysign",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "_dclass",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-process-l1-1-0.dll",
                "_wexecve",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-process-l1-1-0.dll",
                "_wexecv",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-process-l1-1-0.dll",
                "_cwait",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-process-l1-1-0.dll",
                "_wspawnve",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-process-l1-1-0.dll",
                "_wspawnv",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-process-l1-1-0.dll",
                "_spawnvp",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_getche",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_putwch",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_getwche",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_ungetch",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_ungetwch",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_putch",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_getwch",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-filesystem-l1-1-0.dll",
                "_wstat64i32",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-filesystem-l1-1-0.dll",
                "_umask",
                ImportResolution::HleImplemented,
            ),
        ];
        assert_eq!(pairs.len(), 82);
        for &(dll, sym, expected) in pairs {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                expected,
                "classify mismatch for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup missing for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn cli_batch8_functional_path_ole_crt_and_registry_contracts() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        unsafe {
            // PathCchSkipRoot + PathCchCombineEx
            let p = wide_z(r"C:\Python314\python.exe");
            let mut root_end: *const u16 = ptr::null();
            assert_eq!(hle_path_cch_skip_root(p.as_ptr(), &raw mut root_end), S_OK);
            assert_eq!(
                read_wstr_bounded(root_end, 128).as_deref(),
                Some(r"Python314\python.exe")
            );
            let mut out = [0u16; 128];
            let more = wide_z(r"..\Lib\site.py");
            assert_eq!(
                hle_path_cch_combine_ex(out.as_mut_ptr(), 128, p.as_ptr(), more.as_ptr(), 0),
                S_OK
            );
            assert_eq!(
                read_wstr_bounded(out.as_ptr(), 128).as_deref(),
                Some(r"C:\Python314\Lib\site.py")
            );

            // GetLogicalDriveStringsW + GetComputerNameW + GetCurrentThreadStackLimits + GetVersion
            let mut drives = [0u16; 32];
            assert_eq!(hle_get_logical_drive_strings_w(32, drives.as_mut_ptr()), 12);
            let mut cname = [0u16; 32];
            let mut csize = 32u32;
            assert_eq!(
                hle_get_computer_name_w(cname.as_mut_ptr(), &raw mut csize),
                1
            );
            assert_eq!(csize, SANDBOX_COMPUTERNAME.len() as u32);
            assert_eq!(hle_get_version(), (19045u32 << 16) | 0x000A);
            let (mut lo, mut hi) = (0usize, 0usize);
            hle_get_current_thread_stack_limits(&raw mut lo, &raw mut hi);
            assert!(hi > lo);

            // PssCaptureSnapshot / Query / Free + RtlFillMemory + RtlAddGrowableFunctionTable
            let mut snap: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_pss_capture_snapshot(SELF_PROCESS_HANDLE as *mut c_void, 0, 0, &raw mut snap),
                0
            );
            assert!(!snap.is_null());
            let mut pss_info = [0u8; 32];
            assert_eq!(
                hle_pss_query_snapshot(snap, 0, pss_info.as_mut_ptr().cast(), 32),
                0
            );
            assert_eq!(
                u64::from_le_bytes(pss_info[16..24].try_into().unwrap()),
                0,
                "AffinityMask at offset 16 must remain zero"
            );
            assert_eq!(
                u32::from_le_bytes(pss_info[28..32].try_into().unwrap()),
                1000,
                "ProcessId must be written at Win64 offset 28"
            );
            assert_eq!(
                hle_pss_free_snapshot(SELF_PROCESS_HANDLE as *mut c_void, snap),
                0
            );
            let mut fill_buf = [0u8; 8];
            hle_rtl_fill_memory(fill_buf.as_mut_ptr(), 8, 0x5A);
            assert_eq!(fill_buf, [0x5A; 8]);
            let mut dyn_tbl: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_rtl_add_growable_function_table(
                    &raw mut dyn_tbl,
                    ptr::null(),
                    0,
                    4,
                    0x1000,
                    0x2000
                ),
                0
            );
            assert!(!dyn_tbl.is_null());

            // CreateStreamOnHGlobal + GetHGlobalFromStream
            let mut stm: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_create_stream_on_hglobal(ptr::null_mut(), 1, &raw mut stm),
                S_OK
            );
            assert!(!stm.is_null());
            let vtbl = ptr::read_unaligned(stm.cast::<*const usize>());
            #[cfg(target_arch = "x86_64")]
            type FnWrite = unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnWrite = unsafe extern "system" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnSeek = unsafe extern "win64" fn(*mut c_void, i64, u32, *mut u64) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnSeek = unsafe extern "system" fn(*mut c_void, i64, u32, *mut u64) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnRead = unsafe extern "win64" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRead = unsafe extern "system" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
            let f_write: FnWrite = std::mem::transmute(*vtbl.add(4));
            let f_seek: FnSeek = std::mem::transmute(*vtbl.add(5));
            let f_read: FnRead = std::mem::transmute(*vtbl.add(3));
            let f_rel: FnRelease = std::mem::transmute(*vtbl.add(2));
            let mut wr = 0u32;
            assert_eq!(f_write(stm, b"bun".as_ptr(), 3, &raw mut wr), S_OK);
            assert_eq!(wr, 3);
            let mut pos = 0u64;
            assert_eq!(f_seek(stm, 0, 0, &raw mut pos), S_OK);
            let mut rbuf = [0u8; 4];
            let mut rd = 0u32;
            assert_eq!(f_read(stm, rbuf.as_mut_ptr(), 3, &raw mut rd), S_OK);
            assert_eq!(&rbuf[..3], b"bun");
            let mut hg: *mut c_void = ptr::null_mut();
            assert_eq!(hle_get_hglobal_from_stream(stm, &raw mut hg), S_OK);
            assert!(!hg.is_null());
            assert_eq!(f_rel(stm), 0);

            // GetUnicastIpAddressTable + FreeMibTable
            let mut ip_tbl: *mut c_void = ptr::null_mut();
            assert_eq!(hle_get_unicast_ip_address_table(2, &raw mut ip_tbl), 0);
            assert!(!ip_tbl.is_null());
            assert_eq!(ptr::read_unaligned(ip_tbl.cast::<u32>()), 1);
            hle_free_mib_table(ip_tbl);

            // vcruntime + ucrt wide helpers
            let hay = wide_z("alpha-beta-alpha");
            let ndl = wide_z("beta");
            let hit = hle_vcrt_wcsstr(hay.as_ptr(), ndl.as_ptr());
            assert_eq!(hit.offset_from(hay.as_ptr()), 6);
            assert_eq!(
                hle_vcrt_wcsrchr(hay.as_ptr(), b'a' as u16).offset_from(hay.as_ptr()),
                15
            );
            assert_eq!(hle_vcrt_processing_throw(), 0);

            let fmt = wide_z("%s=%d");
            let arg_s = wide_z("ans");
            let args = [arg_s.as_ptr() as u64, 42u64];
            let mut wout = [0u16; 32];
            assert_eq!(
                hle_crt_stdio_common_vswprintf(
                    2,
                    wout.as_mut_ptr(),
                    32,
                    fmt.as_ptr(),
                    ptr::null_mut(),
                    args.as_ptr()
                ),
                6
            );
            assert_eq!(
                read_wstr_bounded(wout.as_ptr(), 32).as_deref(),
                Some("ans=42")
            );

            let k_w = wide_z("AL_TEST_VAR");
            let v_w = wide_z("ok42");
            assert_eq!(hle_crt_wputenv_s(k_w.as_ptr(), v_w.as_ptr()), 0);
            let got_w = hle_crt_wgetenv(k_w.as_ptr());
            assert_eq!(read_wstr_bounded(got_w, 32).as_deref(), Some("ok42"));
            assert_eq!(hle_crt_copysign(3.5, -1.0), -3.5);
            assert_eq!(hle_crt_dclass(0.0), 0);
            assert_eq!(
                hle_crt_wcsicmp(wide_z("PyThOn").as_ptr(), wide_z("python").as_ptr()),
                0
            );
            assert_eq!(hle_lsa_nt_status_to_win_error(0xC000_000Du32 as i32), 87);
            assert!(lookup_win64_os_export("msvcrt.dll", "_spawnvp").is_some());
            assert_eq!(
                hle_crt_spawnvp(0, c"child.exe".as_ptr().cast(), ptr::null()),
                -1
            );
            if active_hooks().is_none() {
                assert_eq!(TLS_ERRNO_FALLBACK.with(Cell::get), EACCES);
            }
        }
    }
}
