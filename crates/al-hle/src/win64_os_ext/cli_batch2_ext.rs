//! Sandboxed pure-Rust Win64 HLE extensions for CLI, job-object, console,
//! WER/fail-fast, waitable-timer, and MSVC CRT filesystem/stdio imports
//! (`ruff.exe`, `zstd.exe`, `hyperfine.exe`, `yq`, and `esbuild.exe`).
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname reads, and zero GPU/Vulkan dependencies.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/werapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/
// Spec: https://learn.microsoft.com/en-us/windows/console/scrollconsolescreenbuffer
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/crt-alphabetical-function-reference

use super::godot_kernel32_batch6::SmallRect;
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA,
    ERROR_SUCCESS, E_INVALIDARG, S_OK,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs::{self, File, FileTimes, OpenOptions};
use std::io::ErrorKind;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const JOB_HANDLE_BASE: usize = 0xC500_0001;
const STANDALONE_TIMER_HANDLE_BASE: usize = 0xC510_0001;
const VCH_HANDLE_BASE: usize = 0xC520_0001;

const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_BAD_LENGTH: u32 = 24;
const ERROR_NO_MORE_FILES: u32 = 18;
const WSAEFAULT_ERR: u32 = 10014;
const WSAENOBUFS_ERR: u32 = 10055;
const E_HANDLE: i32 = 0x8007_0006u32 as i32;

const ENOENT: i32 = 2;
const EACCES: i32 = 13;
const EEXIST: i32 = 17;
const EINVAL: i32 = 22;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION: i32 = 1;
const JOB_OBJECT_BASIC_LIMIT_INFORMATION: i32 = 2;
const JOB_OBJECT_BASIC_PROCESS_ID_LIST: i32 = 3;
const JOB_OBJECT_BASIC_UI_RESTRICTIONS: i32 = 4;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
const JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION: i32 = 15;

const CRT_S_IWRITE: i32 = 0x0080;

#[cfg(target_arch = "x86_64")]
macro_rules! cli2_abi_fn {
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
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! cli2_abi_fn {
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
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

/// MSVC CRT `struct __utimbuf64` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrtUtimbuf64 {
    pub actime: i64,
    pub modtime: i64,
}

const _: () = assert!(std::mem::size_of::<CrtUtimbuf64>() == 16);

/// Runtime hooks bridging `cli_batch2_ext` to an active `al-runtime` guest process.
#[derive(Clone, Copy)]
pub struct CliBatch2RuntimeHooks {
    pub resolve_host_path: fn(&str) -> Option<PathBuf>,
    pub set_errno: fn(i32),
    pub set_last_error: fn(u32),
    pub create_waitable_timer_a: fn(manual_reset: bool) -> *mut c_void,
    pub exit_fail_fast: fn(code: u32) -> !,
    pub read_stdin_byte: fn() -> i32,
    pub get_current_peb: fn() -> *mut c_void,
    pub is_valid_toolhelp_snapshot: fn(usize) -> Option<String>,
}

#[cfg(test)]
thread_local! {
    static TLS_TEST_VFS: std::cell::RefCell<Option<Arc<VfsRouter>>> =
        const { std::cell::RefCell::new(None) };
}

static RUNTIME_HOOKS: AtomicPtr<CliBatch2RuntimeHooks> = AtomicPtr::new(ptr::null_mut());

/// Installs or clears active runtime hooks for `cli_batch2_ext`.
pub fn set_runtime_hooks(hooks: Option<&'static CliBatch2RuntimeHooks>) {
    let ptr = hooks.map_or(ptr::null_mut(), |h| ptr::from_ref(h).cast_mut());
    RUNTIME_HOOKS.store(ptr, Ordering::Release);
}

#[inline]
fn active_hooks() -> Option<&'static CliBatch2RuntimeHooks> {
    let ptr = RUNTIME_HOOKS.load(Ordering::Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Pointer is either null or `&'static CliBatch2RuntimeHooks`.
        Some(unsafe { &*ptr })
    }
}

#[derive(Debug, Clone)]
struct JobObjectEntry {
    assigned_pids: BTreeSet<usize>,
    basic_limit_info: [u8; 64],
    extended_limit_info: [u8; 144],
    ui_restrictions: u32,
    cpu_rate_control: [u8; 8],
}

impl Default for JobObjectEntry {
    fn default() -> Self {
        Self {
            assigned_pids: BTreeSet::new(),
            basic_limit_info: [0u8; 64],
            extended_limit_info: [0u8; 144],
            ui_restrictions: 0,
            cpu_rate_control: [0u8; 8],
        }
    }
}

/// Stateful sandboxed HLE store for `cli_batch2_ext`.
#[derive(Debug)]
pub struct CliBatch2State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    last_errno: AtomicI32,
    sandbox_cwd: Mutex<String>,
    wer_flags: AtomicU32,
    priority_boost_disabled: AtomicBool,
    last_fail_fast_code: AtomicU32,
    next_job_handle: AtomicUsize,
    job_objects: Mutex<BTreeMap<usize, JobObjectEntry>>,
    named_jobs: Mutex<BTreeMap<String, usize>>,
    next_vch_handle: AtomicUsize,
    vectored_continue_handlers: Mutex<Vec<(usize, usize)>>,
    next_standalone_timer: AtomicUsize,
    standalone_timers: Mutex<BTreeMap<usize, bool>>,
    toolhelp_process_cursors: Mutex<BTreeMap<usize, usize>>,
}

impl Default for CliBatch2State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch2State {
    /// Creates a new isolated `CliBatch2State`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            last_errno: AtomicI32::new(0),
            sandbox_cwd: Mutex::new("T:\\".to_owned()),
            wer_flags: AtomicU32::new(0),
            priority_boost_disabled: AtomicBool::new(false),
            last_fail_fast_code: AtomicU32::new(0),
            next_job_handle: AtomicUsize::new(JOB_HANDLE_BASE),
            job_objects: Mutex::new(BTreeMap::new()),
            named_jobs: Mutex::new(BTreeMap::new()),
            next_vch_handle: AtomicUsize::new(VCH_HANDLE_BASE),
            vectored_continue_handlers: Mutex::new(Vec::new()),
            next_standalone_timer: AtomicUsize::new(STANDALONE_TIMER_HANDLE_BASE),
            standalone_timers: Mutex::new(BTreeMap::new()),
            toolhelp_process_cursors: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`] for standalone sandboxed path resolution.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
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
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Clears per-run state between guest executions.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
        self.last_errno.store(0, Ordering::Release);
        *self
            .sandbox_cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = "T:\\".to_owned();
        self.wer_flags.store(0, Ordering::Release);
        self.priority_boost_disabled.store(false, Ordering::Release);
        self.last_fail_fast_code.store(0, Ordering::Release);
        self.next_job_handle
            .store(JOB_HANDLE_BASE, Ordering::Release);
        self.job_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.named_jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_vch_handle
            .store(VCH_HANDLE_BASE, Ordering::Release);
        self.vectored_continue_handlers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_standalone_timer
            .store(STANDALONE_TIMER_HANDLE_BASE, Ordering::Release);
        self.standalone_timers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.toolhelp_process_cursors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Closes a synthetic `CreateJobObjectW` handle when `CloseHandle` is called.
    #[must_use]
    pub fn close_job_handle(&self, handle: u64) -> bool {
        let key = handle as usize;
        let removed = self
            .job_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
            .is_some();
        if removed {
            self.named_jobs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|_, v| *v != key);
        }
        removed
    }

    /// Terminates a tracked `CreateJobObjectW` job object (`TerminateJobObject`).
    pub(super) fn terminate_job_object(&self, h_job: *mut c_void, _exit_code: u32) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "TerminateJobObject",
            HleCallDisposition::Handled,
        );
        if h_job.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let key = h_job as usize;
        let mut jobs = self
            .job_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = jobs.get_mut(&key) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        entry.assigned_pids.clear();
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// Sets the sandbox CWD used by standalone `_mkdir`/`_chmod`/`_utime64` tests.
    pub fn set_sandbox_cwd(&self, cwd: &str) {
        *self
            .sandbox_cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = cwd.to_owned();
    }

    /// Returns the most recent Win32 error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Returns the most recent CRT `errno` recorded in standalone mode.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.last_errno.load(Ordering::Acquire)
    }

    /// Returns the count of currently open job object handles.
    #[must_use]
    pub fn open_job_count(&self) -> usize {
        self.job_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of registered vectored continue handlers.
    #[must_use]
    pub fn vectored_continue_handler_count(&self) -> usize {
        self.vectored_continue_handlers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns whether process priority boost is disabled.
    #[must_use]
    pub fn is_priority_boost_disabled(&self) -> bool {
        self.priority_boost_disabled.load(Ordering::Acquire)
    }

    /// Returns the last fail-fast exception code recorded in standalone mode.
    #[must_use]
    pub fn last_fail_fast_code(&self) -> u32 {
        self.last_fail_fast_code.load(Ordering::Acquire)
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(hooks) = active_hooks() {
            (hooks.set_last_error)(err);
        } else if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
        }
    }

    pub(super) fn set_errno(&self, err: i32) {
        self.last_errno.store(err, Ordering::Release);
        if let Some(hooks) = active_hooks() {
            (hooks.set_errno)(err);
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

    pub(super) fn resolve_host_path(&self, raw_path: &str) -> Result<PathBuf, i32> {
        let mut trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(ENOENT);
        }
        // Unwrap Win32 extended-length path prefixes (`\\?\` / `//?/`) used by tools such as
        // `protoc.exe`, while continuing to reject `\\?\UNC\...`, plain UNC/device paths, and `..`.
        if let Some(rest) = trimmed
            .strip_prefix(r"\\?\")
            .or_else(|| trimmed.strip_prefix("//?/"))
        {
            if rest.is_empty()
                || rest.starts_with("\\\\")
                || rest.starts_with("//")
                || (rest.len() >= 4
                    && rest.as_bytes()[..3].eq_ignore_ascii_case(b"UNC")
                    && matches!(rest.as_bytes()[3], b'\\' | b'/'))
            {
                return Err(EACCES);
            }
            trimmed = rest;
        }
        if trimmed.starts_with("\\\\") || trimmed.starts_with("//") || trimmed.starts_with("\\??\\")
        {
            return Err(EACCES);
        }
        let norm = trimmed.replace('\\', "/");
        if norm.split('/').any(|seg| seg == "..") {
            return Err(EACCES);
        }
        if let Some(hooks) = active_hooks() {
            return (hooks.resolve_host_path)(trimmed).ok_or(EACCES);
        }
        let guest = if has_drive_prefix(&norm) || norm.starts_with('/') {
            trimmed.to_owned()
        } else {
            let cwd = self
                .sandbox_cwd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let base = cwd.trim_end_matches(['\\', '/']);
            format!("{base}\\{trimmed}")
        };
        #[cfg(test)]
        if let Some(vfs) = TLS_TEST_VFS.with(|cell| cell.borrow().clone()) {
            return vfs
                .resolve_guest_path(&guest)
                .map(|(_, host)| host)
                .map_err(|_| EACCES);
        }
        let vfs_guard = self
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(vfs) = vfs_guard.as_ref() else {
            return Err(EACCES);
        };
        vfs.resolve_guest_path(&guest)
            .map(|(_, host)| host)
            .map_err(|_| EACCES)
    }
}

#[inline]
fn has_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

pub(super) fn map_io_err_to_errno(err: &std::io::Error) -> i32 {
    match err.kind() {
        ErrorKind::NotFound => ENOENT,
        ErrorKind::AlreadyExists => EEXIST,
        ErrorKind::PermissionDenied => EACCES,
        _ => EINVAL,
    }
}

fn unix_secs_to_system_time(secs: i64) -> Option<SystemTime> {
    if secs < 0 {
        return None;
    }
    UNIX_EPOCH.checked_add(Duration::from_secs(secs as u64))
}

cli2_abi_fn!(pub hle_scroll_console_screen_buffer_w(
    h_console_output: *mut c_void,
    lp_scroll_rectangle: *const SmallRect,
    _lp_clip_rectangle: *const SmallRect,
    _dw_destination_origin: u32,
    lp_fill: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "ScrollConsoleScreenBufferW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_scroll_rectangle) || !is_valid_guest_ptr(lp_fill) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !default_os_ext()
        .cli_batch_ext
        .is_console_output_handle(h_console_output)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli2_abi_fn!(pub hle_create_job_object_w(
    _lp_job_attributes: *const c_void,
    lp_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateJobObjectW",
        HleCallDisposition::Handled,
    );
    let name = if lp_name.is_null() {
        None
    } else if !is_valid_guest_ptr(lp_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    } else {
        // SAFETY: Validated non-null guest pointer above.
        unsafe { read_wstr_bounded(lp_name, 512) }
    };

    let handle = st.next_job_handle.fetch_add(1, Ordering::Relaxed);
    let mut already_exists = false;
    let existing_pids = if let Some(ref job_name) = name {
        let mut named = st
            .named_jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&prev_handle) = named.get(job_name) {
            already_exists = true;
            st.job_objects
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&prev_handle)
                .map(|e| e.assigned_pids.clone())
                .unwrap_or_default()
        } else {
            named.insert(job_name.clone(), handle);
            BTreeSet::new()
        }
    } else {
        BTreeSet::new()
    };

    st.job_objects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            JobObjectEntry {
                assigned_pids: existing_pids,
                ..JobObjectEntry::default()
            },
        );
    st.set_last_error(if already_exists {
        ERROR_ALREADY_EXISTS
    } else {
        ERROR_SUCCESS
    });
    handle as *mut c_void
});

cli2_abi_fn!(pub hle_assign_process_to_job_object(
    h_job: *mut c_void,
    h_process: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "AssignProcessToJobObject",
        HleCallDisposition::Handled,
    );
    if h_job.is_null() || h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let job_key = h_job as usize;
    let pid = if h_process as usize == INVALID_HANDLE_VAL {
        1usize
    } else {
        h_process as usize
    };
    let mut jobs = st
        .job_objects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = jobs.get_mut(&job_key) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    entry.assigned_pids.insert(pid);
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli2_abi_fn!(pub hle_query_information_job_object(
    h_job: *mut c_void,
    job_object_information_class: i32,
    lp_job_object_information: *mut u8,
    cb_job_object_information_length: u32,
    lp_return_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "QueryInformationJobObject",
        HleCallDisposition::Handled,
    );

    let (pids, stored_basic, stored_ext, stored_ui, stored_cpu) = if h_job.is_null() {
        let jobs = st
            .job_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(first) = jobs.values().next() else {
            st.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        (
            first.assigned_pids.iter().copied().collect::<Vec<usize>>(),
            first.basic_limit_info,
            first.extended_limit_info,
            first.ui_restrictions,
            first.cpu_rate_control,
        )
    } else {
        let jobs = st
            .job_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = jobs.get(&(h_job as usize)) else {
            st.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        (
            entry.assigned_pids.iter().copied().collect::<Vec<usize>>(),
            entry.basic_limit_info,
            entry.extended_limit_info,
            entry.ui_restrictions,
            entry.cpu_rate_control,
        )
    };

    let required = match job_object_information_class {
        JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION => 48usize,
        JOB_OBJECT_BASIC_LIMIT_INFORMATION => 64usize,
        JOB_OBJECT_BASIC_PROCESS_ID_LIST => 8 + pids.len().max(1) * 8,
        JOB_OBJECT_BASIC_UI_RESTRICTIONS => 4usize,
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION => 144usize,
        JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION => 8usize,
        _ => {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };

    if !is_valid_guest_mut_ptr(lp_job_object_information) {
        if is_valid_guest_mut_ptr(lp_return_length) {
            // SAFETY: Validated non-null guest output pointer.
            unsafe { ptr::write_unaligned(lp_return_length, required as u32) };
        }
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let buf_len = cb_job_object_information_length as usize;
    if buf_len < required {
        if is_valid_guest_mut_ptr(lp_return_length) {
            // SAFETY: Validated non-null guest output pointer.
            unsafe { ptr::write_unaligned(lp_return_length, required as u32) };
        }
        let err = if job_object_information_class == JOB_OBJECT_BASIC_PROCESS_ID_LIST
            && buf_len >= 8
        {
            ERROR_MORE_DATA
        } else if buf_len == 0 {
            ERROR_INSUFFICIENT_BUFFER
        } else {
            ERROR_BAD_LENGTH
        };
        st.set_last_error(err);
        return 0;
    }

    // SAFETY: Caller guarantees `lp_job_object_information` is writable for `buf_len >= required` bytes.
    unsafe { ptr::write_bytes(lp_job_object_information, 0, required) };
    match job_object_information_class {
        JOB_OBJECT_BASIC_LIMIT_INFORMATION => unsafe {
            ptr::copy_nonoverlapping(stored_basic.as_ptr(), lp_job_object_information, 64);
        },
        JOB_OBJECT_BASIC_UI_RESTRICTIONS => unsafe {
            ptr::write_unaligned(lp_job_object_information.cast::<u32>(), stored_ui);
        },
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION => unsafe {
            ptr::copy_nonoverlapping(stored_ext.as_ptr(), lp_job_object_information, 144);
        },
        JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION => unsafe {
            ptr::copy_nonoverlapping(stored_cpu.as_ptr(), lp_job_object_information, 8);
        },
        JOB_OBJECT_BASIC_PROCESS_ID_LIST => {
            // SAFETY: `required >= 16` for `JOB_OBJECT_BASIC_PROCESS_ID_LIST`.
            unsafe {
                ptr::write_unaligned(lp_job_object_information.cast::<u32>(), pids.len() as u32);
                ptr::write_unaligned(
                    lp_job_object_information.add(4).cast::<u32>(),
                    pids.len() as u32,
                );
                for (idx, pid) in pids.iter().enumerate() {
                    ptr::write_unaligned(
                        lp_job_object_information.add(8 + idx * 8).cast::<usize>(),
                        *pid,
                    );
                }
            }
        }
        _ => {}
    }
    if is_valid_guest_mut_ptr(lp_return_length) {
        // SAFETY: Validated non-null guest output pointer.
        unsafe { ptr::write_unaligned(lp_return_length, required as u32) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli2_abi_fn!(pub hle_set_information_job_object(
    h_job: *mut c_void,
    job_object_information_class: i32,
    lp_job_object_information: *const u8,
    cb_job_object_information_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetInformationJobObject",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_job_object_information) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let min_len = match job_object_information_class {
        JOB_OBJECT_BASIC_LIMIT_INFORMATION => 64usize,
        JOB_OBJECT_BASIC_UI_RESTRICTIONS => 4usize,
        5 => 8usize, // JobObjectSecurityLimitInformation / EndOfJobTimeInformation
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION => 144usize,
        11 => 16usize, // JobObjectGroupInformation / NotificationLimitInformation
        JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION => 8usize,
        _ => 4usize,
    };
    if (cb_job_object_information_length as usize) < min_len {
        st.set_last_error(ERROR_BAD_LENGTH);
        return 0;
    }
    let mut jobs = st
        .job_objects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if h_job.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let Some(entry) = jobs.get_mut(&(h_job as usize)) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match job_object_information_class {
        JOB_OBJECT_BASIC_LIMIT_INFORMATION => {
            // SAFETY: `lp_job_object_information` validated and length >= 64.
            unsafe {
                ptr::copy_nonoverlapping(
                    lp_job_object_information,
                    entry.basic_limit_info.as_mut_ptr(),
                    64,
                );
            }
            entry.extended_limit_info[..64].copy_from_slice(&entry.basic_limit_info);
        }
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION => {
            // SAFETY: `lp_job_object_information` validated and length >= 144.
            unsafe {
                ptr::copy_nonoverlapping(
                    lp_job_object_information,
                    entry.extended_limit_info.as_mut_ptr(),
                    144,
                );
            }
            entry
                .basic_limit_info
                .copy_from_slice(&entry.extended_limit_info[..64]);
        }
        JOB_OBJECT_BASIC_UI_RESTRICTIONS => {
            // SAFETY: `lp_job_object_information` validated and length >= 4.
            entry.ui_restrictions =
                unsafe { ptr::read_unaligned(lp_job_object_information.cast::<u32>()) };
        }
        JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION => {
            // SAFETY: `lp_job_object_information` validated and length >= 8.
            unsafe {
                ptr::copy_nonoverlapping(
                    lp_job_object_information,
                    entry.cpu_rate_control.as_mut_ptr(),
                    8,
                );
            }
        }
        _ => {}
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli2_abi_fn!(pub hle_create_waitable_timer_a(
    _lp_timer_attributes: *mut c_void,
    b_manual_reset: i32,
    lp_timer_name: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateWaitableTimerA",
        HleCallDisposition::Handled,
    );
    if !lp_timer_name.is_null() {
        if !is_valid_guest_ptr(lp_timer_name) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        // SAFETY: Validated non-null guest pointer above.
        let _ = unsafe { read_cstr_bounded(lp_timer_name, 512) };
    }
    if let Some(hooks) = active_hooks() {
        let h = (hooks.create_waitable_timer_a)(b_manual_reset != 0);
        if !h.is_null() {
            st.set_last_error(ERROR_SUCCESS);
        }
        return h;
    }
    let h = st.next_standalone_timer.fetch_add(1, Ordering::Relaxed);
    st.standalone_timers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, b_manual_reset != 0);
    st.set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

cli2_abi_fn!(pub hle_get_error_mode() -> u32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(KERNEL32_DLL, "GetErrorMode", HleCallDisposition::Handled);
    default_os_ext().godot_kernel32_batch6.current_error_mode()
});

cli2_abi_fn!(pub hle_set_process_priority_boost(
    h_process: *mut c_void,
    b_disable_priority_boost: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetProcessPriorityBoost",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.priority_boost_disabled
        .store(b_disable_priority_boost != 0, Ordering::Release);
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli2_abi_fn!(pub hle_wer_set_flags(dw_flags: u32) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(KERNEL32_DLL, "WerSetFlags", HleCallDisposition::Handled);
    st.wer_flags.store(dw_flags, Ordering::Release);
    S_OK
});

cli2_abi_fn!(pub hle_wer_get_flags(
    h_process: *mut c_void,
    pdw_flags: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(KERNEL32_DLL, "WerGetFlags", HleCallDisposition::Handled);
    if h_process.is_null() {
        return E_HANDLE;
    }
    if !is_valid_guest_mut_ptr(pdw_flags) {
        return E_INVALIDARG;
    }
    let flags = st.wer_flags.load(Ordering::Acquire);
    // SAFETY: Validated non-null guest output pointer.
    unsafe { ptr::write_unaligned(pdw_flags, flags) };
    S_OK
});

cli2_abi_fn!(pub hle_add_vectored_continue_handler(
    first: u32,
    handler: *const c_void,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "AddVectoredContinueHandler",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(handler) {
        return ptr::null_mut();
    }
    let handle = st.next_vch_handle.fetch_add(1, Ordering::Relaxed);
    let mut handlers = st
        .vectored_continue_handlers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if first != 0 {
        handlers.insert(0, (handle, handler as usize));
    } else {
        handlers.push((handle, handler as usize));
    }
    handle as *mut c_void
});

cli2_abi_fn!(pub hle_remove_vectored_continue_handler(handle: *mut c_void) -> u32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "RemoveVectoredContinueHandler",
        HleCallDisposition::Handled,
    );
    if handle.is_null() {
        return 0;
    }
    let target = handle as usize;
    let mut handlers = st
        .vectored_continue_handlers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = handlers.len();
    handlers.retain(|&(h, _)| h != target);
    u32::from(handlers.len() < before)
});

cli2_abi_fn!(pub hle_raise_fail_fast_exception(
    p_exception_record: *const c_void,
    _p_context_record: *const c_void,
    _dw_flags: u32,
) {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(
        KERNEL32_DLL,
        "RaiseFailFastException",
        HleCallDisposition::Handled,
    );
    let code = if is_valid_guest_ptr(p_exception_record) {
        // SAFETY: Validated non-null `EXCEPTION_RECORD*`; first `u32` field is `ExceptionCode`.
        unsafe { ptr::read_unaligned(p_exception_record.cast::<u32>()) }
    } else {
        0xC000_0409
    };
    st.last_fail_fast_code.store(code, Ordering::Release);
    if let Some(hooks) = active_hooks() {
        (hooks.exit_fail_fast)(code);
    }
});

cli2_abi_fn!(pub hle_crt_xcpt_filter(
    _xcpt_num: u32,
    _p_xcpt_info_ptrs: *const c_void,
) -> i32 {
    default_os_ext().cli_batch2_ext.record_call(
        MSVCRT_DLL,
        "_XcptFilter",
        HleCallDisposition::Handled,
    );
    EXCEPTION_CONTINUE_SEARCH
});

cli2_abi_fn!(pub hle_crt_mkdir(dirname: *const u8) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(MSVCRT_DLL, "_mkdir", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(dirname) {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: Validated non-null guest pointer above.
    let Some(raw) = (unsafe { read_cstr_bounded(dirname, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let host_path = match st.resolve_host_path(&raw) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    match fs::create_dir(&host_path) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

cli2_abi_fn!(pub hle_crt_chmod(filename: *const u8, pmode: i32) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(MSVCRT_DLL, "_chmod", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(filename) {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: Validated non-null guest pointer above.
    let Some(raw) = (unsafe { read_cstr_bounded(filename, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let host_path = match st.resolve_host_path(&raw) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    let meta = match fs::metadata(&host_path) {
        Ok(m) => m,
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            return -1;
        }
    };
    let mut perms = meta.permissions();
    perms.set_readonly((pmode & CRT_S_IWRITE) == 0);
    match fs::set_permissions(&host_path, perms) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

cli2_abi_fn!(pub hle_crt_utime64(
    filename: *const u8,
    times: *const CrtUtimbuf64,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(MSVCRT_DLL, "_utime64", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(filename) {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: Validated non-null guest pointer above.
    let Some(raw) = (unsafe { read_cstr_bounded(filename, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let host_path = match st.resolve_host_path(&raw) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };

    let (atime, mtime) = if times.is_null() {
        let now = SystemTime::now();
        (now, now)
    } else if !is_valid_guest_ptr(times) {
        st.set_errno(EINVAL);
        return -1;
    } else {
        // SAFETY: Validated non-null guest `CrtUtimbuf64` pointer.
        let buf = unsafe { ptr::read_unaligned(times) };
        let (Some(a), Some(m)) = (
            unix_secs_to_system_time(buf.actime),
            unix_secs_to_system_time(buf.modtime),
        ) else {
            st.set_errno(EINVAL);
            return -1;
        };
        (a, m)
    };

    let file = match OpenOptions::new().write(true).open(&host_path) {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::PermissionDenied => match File::open(&host_path) {
            Ok(f) => f,
            Err(open_err) => {
                st.set_errno(map_io_err_to_errno(&open_err));
                return -1;
            }
        },
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            return -1;
        }
    };

    let ft = FileTimes::new().set_accessed(atime).set_modified(mtime);
    match file.set_times(ft) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

cli2_abi_fn!(pub hle_crt_getchar() -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(MSVCRT_DLL, "getchar", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        (hooks.read_stdin_byte)()
    } else {
        -1
    }
});

cli2_abi_fn!(pub hle_rtl_get_current_peb() -> *mut c_void {
    let st = &default_os_ext().cli_batch2_ext;
    st.record_call(NTDLL_DLL, "RtlGetCurrentPeb", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        (hooks.get_current_peb)()
    } else {
        ptr::null_mut()
    }
});

fn toolhelp_process_entries(guest_exe_name: &str) -> [(u32, u32, &str); 2] {
    let cur_pid = std::process::id().max(2);
    [(cur_pid, 1, guest_exe_name), (1, 0, "cmd.exe")]
}

fn write_process_entry32(
    lppe: *mut u8,
    wide: bool,
    pid: u32,
    ppid: u32,
    exe_name: &str,
) -> Result<(), u32> {
    let expected_sz = if wide { 568usize } else { 304usize };
    if !is_valid_guest_mut_ptr(lppe) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: Caller passes `PROCESSENTRY32[W]*` starting with `dwSize: u32`.
    let dw_size = unsafe { ptr::read_unaligned(lppe.cast::<u32>()) } as usize;
    if dw_size < expected_sz {
        return Err(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: Verified `dw_size >= expected_sz` and non-null guest pointer.
    let out = unsafe { std::slice::from_raw_parts_mut(lppe, expected_sz) };
    out.fill(0);
    out[0..4].copy_from_slice(&(expected_sz as u32).to_le_bytes());
    out[8..12].copy_from_slice(&pid.to_le_bytes());
    out[28..32].copy_from_slice(&1u32.to_le_bytes());
    out[32..36].copy_from_slice(&ppid.to_le_bytes());
    out[36..40].copy_from_slice(&8i32.to_le_bytes());
    if wide {
        for (i, u) in exe_name.encode_utf16().take(259).enumerate() {
            out[44 + i * 2..46 + i * 2].copy_from_slice(&u.to_le_bytes());
        }
    } else {
        let bytes = exe_name.as_bytes();
        let n = bytes.len().min(259);
        out[44..44 + n].copy_from_slice(&bytes[..n]);
    }
    Ok(())
}

fn process32_step(snapshot: *mut c_void, lppe: *mut u8, wide: bool, reset: bool) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    let sym = match (wide, reset) {
        (true, true) => "Process32FirstW",
        (true, false) => "Process32NextW",
        (false, true) => "Process32First",
        (false, false) => "Process32Next",
    };
    st.record_call(KERNEL32_DLL, sym, HleCallDisposition::Handled);
    if snapshot.is_null() || (snapshot as usize) == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let exe_name = if let Some(hooks) = active_hooks() {
        let Some(name) = (hooks.is_valid_toolhelp_snapshot)(snapshot as usize) else {
            st.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        name
    } else {
        "guest.exe".to_owned()
    };

    let entries = toolhelp_process_entries(&exe_name);
    let mut cursors = st
        .toolhelp_process_cursors
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cursor = cursors.entry(snapshot as usize).or_insert(0);
    if reset {
        *cursor = 0;
    }
    if *cursor >= entries.len() {
        st.set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let (pid, ppid, name) = entries[*cursor];
    match write_process_entry32(lppe, wide, pid, ppid, name) {
        Ok(()) => {
            *cursor += 1;
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        Err(err) => {
            st.set_last_error(err);
            0
        }
    }
}

cli2_abi_fn!(pub hle_process32_first_w(snapshot: *mut c_void, lppe: *mut u8) -> i32 {
    process32_step(snapshot, lppe, true, true)
});

cli2_abi_fn!(pub hle_process32_next_w(snapshot: *mut c_void, lppe: *mut u8) -> i32 {
    process32_step(snapshot, lppe, true, false)
});

cli2_abi_fn!(pub hle_process32_first(snapshot: *mut c_void, lppe: *mut u8) -> i32 {
    process32_step(snapshot, lppe, false, true)
});

cli2_abi_fn!(pub hle_process32_next(snapshot: *mut c_void, lppe: *mut u8) -> i32 {
    process32_step(snapshot, lppe, false, false)
});

fn wsa_enum_protocols_impl(
    lpi_protocols: *const i32,
    lp_protocol_buffer: *mut u8,
    lpdw_buffer_length: *mut u32,
    wide: bool,
) -> i32 {
    let st = &default_os_ext().cli_batch2_ext;
    let sym = if wide {
        "WSAEnumProtocolsW"
    } else {
        "WSAEnumProtocolsA"
    };
    st.record_call(WS2_32_DLL, sym, HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lpdw_buffer_length) {
        st.set_last_error(WSAEFAULT_ERR);
        return -1;
    }

    let mut wanted_tcp = true;
    let mut wanted_udp = true;
    if !lpi_protocols.is_null() {
        if !is_valid_guest_ptr(lpi_protocols) {
            st.set_last_error(WSAEFAULT_ERR);
            return -1;
        }
        wanted_tcp = false;
        wanted_udp = false;
        for i in 0..16usize {
            // SAFETY: Validated non-null `i32` array terminated by `0`.
            let proto = unsafe { ptr::read_unaligned(lpi_protocols.add(i)) };
            if proto == 0 {
                break;
            }
            if proto == 6 {
                wanted_tcp = true;
            } else if proto == 17 {
                wanted_udp = true;
            }
        }
    }

    let mut selected: Vec<(i32, i32, u32, &str)> = Vec::new();
    if wanted_tcp {
        selected.push((1, 6, 0x0002_0066, "MSAFD Tcpip [TCP/IP]"));
    }
    if wanted_udp {
        selected.push((2, 17, 0x0002_0209, "MSAFD Tcpip [UDP/IP]"));
    }

    let entry_size = if wide { 628usize } else { 372usize };
    let required = (selected.len() * entry_size) as u32;
    // SAFETY: Validated non-null `u32` pointer above.
    let avail = unsafe { ptr::read_unaligned(lpdw_buffer_length) };
    if lp_protocol_buffer.is_null() || avail < required {
        // SAFETY: Validated non-null `u32` pointer above.
        unsafe { ptr::write_unaligned(lpdw_buffer_length, required) };
        st.set_last_error(WSAENOBUFS_ERR);
        return -1;
    }
    if !is_valid_guest_mut_ptr(lp_protocol_buffer) {
        st.set_last_error(WSAEFAULT_ERR);
        return -1;
    }

    for (idx, (sock_type, proto, svc_flags, label)) in selected.iter().enumerate() {
        // SAFETY: `avail >= required`, so `idx * entry_size..` is within caller buffer.
        let slot = unsafe {
            std::slice::from_raw_parts_mut(lp_protocol_buffer.add(idx * entry_size), entry_size)
        };
        slot.fill(0);
        // dwServiceFlags1 (XP1_IFS_HANDLES = 0x20000)
        slot[0..4].copy_from_slice(&svc_flags.to_le_bytes());
        // dwCatalogEntryId
        slot[36..40].copy_from_slice(&((idx as u32) + 1001).to_le_bytes());
        // ProtocolChain.ChainLen = 1 (BASE_PROTOCOL)
        slot[40..44].copy_from_slice(&1i32.to_le_bytes());
        // iVersion = 2
        slot[72..76].copy_from_slice(&2i32.to_le_bytes());
        // iAddressFamily = AF_INET (2)
        slot[76..80].copy_from_slice(&2i32.to_le_bytes());
        // iMaxSockAddr = 16, iMinSockAddr = 16
        slot[80..84].copy_from_slice(&16i32.to_le_bytes());
        slot[84..88].copy_from_slice(&16i32.to_le_bytes());
        // iSocketType, iProtocol
        slot[88..92].copy_from_slice(&sock_type.to_le_bytes());
        slot[92..96].copy_from_slice(&proto.to_le_bytes());
        if wide {
            for (j, u) in label.encode_utf16().take(255).enumerate() {
                slot[116 + j * 2..118 + j * 2].copy_from_slice(&u.to_le_bytes());
            }
        } else {
            let b = label.as_bytes();
            let n = b.len().min(255);
            slot[116..116 + n].copy_from_slice(&b[..n]);
        }
    }
    // SAFETY: Validated non-null `u32` pointer above.
    unsafe { ptr::write_unaligned(lpdw_buffer_length, required) };
    st.set_last_error(ERROR_SUCCESS);
    selected.len() as i32
}

cli2_abi_fn!(pub hle_wsa_enum_protocols_w(
    lpi_protocols: *const i32,
    lp_protocol_buffer: *mut u8,
    lpdw_buffer_length: *mut u32,
) -> i32 {
    wsa_enum_protocols_impl(lpi_protocols, lp_protocol_buffer, lpdw_buffer_length, true)
});

cli2_abi_fn!(pub hle_wsa_enum_protocols_a(
    lpi_protocols: *const i32,
    lp_protocol_buffer: *mut u8,
    lpdw_buffer_length: *mut u32,
) -> i32 {
    wsa_enum_protocols_impl(lpi_protocols, lp_protocol_buffer, lpdw_buffer_length, false)
});

/// Classifies `cli_batch2_ext` exports for static import resolution.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "ScrollConsoleScreenBufferW"
            | "CreateJobObjectW"
            | "AssignProcessToJobObject"
            | "QueryInformationJobObject"
            | "SetInformationJobObject"
            | "CreateWaitableTimerA"
            | "GetErrorMode"
            | "SetProcessPriorityBoost"
            | "WerSetFlags"
            | "WerGetFlags"
            | "AddVectoredContinueHandler"
            | "RemoveVectoredContinueHandler"
            | "RaiseFailFastException"
            | "Process32FirstW"
            | "Process32NextW"
            | "Process32First"
            | "Process32Next",
        )
        | (
            NTDLL_DLL,
            "RtlAddVectoredContinueHandler"
            | "RtlRemoveVectoredContinueHandler"
            | "RtlGetCurrentPeb",
        )
        | (WS2_32_DLL | WSOCK32_DLL, "WSAEnumProtocolsW" | "WSAEnumProtocolsA")
        | (
            MSVCRT_DLL | UCRTBASE_DLL,
            "_XcptFilter" | "_chmod" | "_mkdir" | "_utime64" | "getchar",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, "ScrollConsoleScreenBufferW") => {
            hle_scroll_console_screen_buffer_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateJobObjectW") => {
            hle_create_job_object_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "AssignProcessToJobObject") => {
            hle_assign_process_to_job_object as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "QueryInformationJobObject") => {
            hle_query_information_job_object as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetInformationJobObject") => {
            hle_set_information_job_object as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateWaitableTimerA") => {
            hle_create_waitable_timer_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetErrorMode") => hle_get_error_mode as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetProcessPriorityBoost") => {
            hle_set_process_priority_boost as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WerSetFlags") => hle_wer_set_flags as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "WerGetFlags") => hle_wer_get_flags as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "AddVectoredContinueHandler")
        | (NTDLL_DLL, "RtlAddVectoredContinueHandler") => {
            hle_add_vectored_continue_handler as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "RemoveVectoredContinueHandler")
        | (NTDLL_DLL, "RtlRemoveVectoredContinueHandler") => {
            hle_remove_vectored_continue_handler as *const () as usize
        }
        (NTDLL_DLL, "RtlGetCurrentPeb") => hle_rtl_get_current_peb as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "RaiseFailFastException") => {
            hle_raise_fail_fast_exception as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Process32FirstW") => {
            hle_process32_first_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Process32NextW") => {
            hle_process32_next_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Process32First") => {
            hle_process32_first as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Process32Next") => {
            hle_process32_next as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "WSAEnumProtocolsW") => {
            hle_wsa_enum_protocols_w as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "WSAEnumProtocolsA") => {
            hle_wsa_enum_protocols_a as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, "_XcptFilter") => hle_crt_xcpt_filter as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_chmod") => hle_crt_chmod as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_mkdir") => hle_crt_mkdir as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_utime64") => hle_crt_utime64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "getchar") => hle_crt_getchar as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;
    use std::ffi::CString;
    use std::sync::atomic::AtomicU64;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn dummy_vch(_info: *mut c_void) -> i32 {
        0
    }
    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn dummy_vch(_info: *mut c_void) -> i32 {
        0
    }

    fn temp_sandbox_dir(label: &str) -> PathBuf {
        let mut dir = std::env::temp_dir();
        let pid = std::process::id();
        dir.push(format!("al_cli_batch2_{label}_{pid}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp sandbox dir");
        dir
    }

    #[test]
    fn cli_batch2_exports_classify_and_resolve() {
        let cases = [
            ("kernel32.dll", "ScrollConsoleScreenBufferW"),
            ("kernel32.dll", "CreateJobObjectW"),
            ("kernel32.dll", "AssignProcessToJobObject"),
            ("kernel32.dll", "QueryInformationJobObject"),
            ("kernel32.dll", "CreateWaitableTimerA"),
            ("kernel32.dll", "GetErrorMode"),
            ("kernel32.dll", "SetProcessPriorityBoost"),
            ("kernel32.dll", "WerSetFlags"),
            ("kernel32.dll", "WerGetFlags"),
            ("kernel32.dll", "AddVectoredContinueHandler"),
            ("kernel32.dll", "RemoveVectoredContinueHandler"),
            ("kernel32.dll", "RaiseFailFastException"),
            ("ntdll.dll", "RtlAddVectoredContinueHandler"),
            ("ntdll.dll", "RtlRemoveVectoredContinueHandler"),
            ("ntdll.dll", "RtlGetCurrentPeb"),
            ("kernel32.dll", "Process32FirstW"),
            ("kernel32.dll", "Process32NextW"),
            ("kernel32.dll", "Process32First"),
            ("kernel32.dll", "Process32Next"),
            ("ws2_32.dll", "WSAEnumProtocolsW"),
            ("ws2_32.dll", "WSAEnumProtocolsA"),
            ("msvcrt.dll", "_XcptFilter"),
            ("msvcrt.dll", "_chmod"),
            ("msvcrt.dll", "_mkdir"),
            ("msvcrt.dll", "_utime64"),
            ("msvcrt.dll", "getchar"),
            ("ucrtbase.dll", "_mkdir"),
            ("ucrtbase.dll", "getchar"),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn console_scroll_job_objects_wer_priority_and_vch_roundtrip() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch2_ext.reset();

        // ScrollConsoleScreenBufferW on default stdout handle
        let stdout_h = os_ext.godot_kernel32_batch6.get_std_handle(-11);
        let scroll_rect = SmallRect {
            left: 0,
            top: 0,
            right: 79,
            bottom: 24,
        };
        let fill = [0u32; 1];
        unsafe {
            assert_eq!(
                hle_scroll_console_screen_buffer_w(
                    stdout_h,
                    &scroll_rect,
                    ptr::null(),
                    0,
                    fill.as_ptr().cast(),
                ),
                1
            );
            assert_eq!(
                hle_scroll_console_screen_buffer_w(
                    ptr::null_mut(),
                    &scroll_rect,
                    ptr::null(),
                    0,
                    fill.as_ptr().cast(),
                ),
                0
            );
            assert_eq!(os_ext.cli_batch2_ext.last_error(), ERROR_INVALID_HANDLE);
        }

        // Job objects: create, assign, query extended limits + pid list, close
        let job_name: Vec<u16> = "al_test_job\0".encode_utf16().collect();
        unsafe {
            let h_job = hle_create_job_object_w(ptr::null(), job_name.as_ptr());
            assert!(!h_job.is_null());
            assert_eq!(os_ext.cli_batch2_ext.last_error(), ERROR_SUCCESS);
            assert_eq!(
                hle_assign_process_to_job_object(h_job, 0x1234 as *mut c_void),
                1
            );

            let mut ext_buf = [0xAAu8; 144];
            let mut ret_len = 0u32;
            assert_eq!(
                hle_query_information_job_object(
                    h_job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    ext_buf.as_mut_ptr(),
                    ext_buf.len() as u32,
                    &mut ret_len,
                ),
                1
            );
            assert_eq!(ret_len, 144);
            assert!(ext_buf.iter().all(|&b| b == 0));

            let mut pid_buf = [0u8; 32];
            assert_eq!(
                hle_query_information_job_object(
                    h_job,
                    JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                    pid_buf.as_mut_ptr(),
                    pid_buf.len() as u32,
                    &mut ret_len,
                ),
                1
            );
            assert_eq!(u32::from_le_bytes(pid_buf[0..4].try_into().unwrap()), 1);
            assert_eq!(
                usize::from_le_bytes(pid_buf[8..16].try_into().unwrap()),
                0x1234
            );

            assert!(os_ext
                .cli_batch2_ext
                .close_job_handle(h_job as usize as u64));
            assert_eq!(os_ext.cli_batch2_ext.open_job_count(), 0);
        }

        // GetErrorMode shares SetErrorMode state
        let set_err_mode = lookup_win64_os_export("kernel32.dll", "SetErrorMode").unwrap();
        #[cfg(target_arch = "x86_64")]
        let set_mode_fn: unsafe extern "win64" fn(u32) -> u32 =
            unsafe { std::mem::transmute(set_err_mode as usize) };
        #[cfg(not(target_arch = "x86_64"))]
        let set_mode_fn: unsafe extern "system" fn(u32) -> u32 =
            unsafe { std::mem::transmute(set_err_mode as usize) };
        unsafe {
            let _ = set_mode_fn(0x8003);
            assert_eq!(hle_get_error_mode(), 0x8003);
        }

        // WER flags + SetProcessPriorityBoost + VCH + CreateWaitableTimerA + RaiseFailFastException
        unsafe {
            assert_eq!(hle_wer_set_flags(0x21), S_OK);
            let mut got_flags = 0u32;
            assert_eq!(
                hle_wer_get_flags(INVALID_HANDLE_VAL as *mut c_void, &mut got_flags),
                S_OK
            );
            assert_eq!(got_flags, 0x21);
            assert_eq!(
                hle_set_process_priority_boost(INVALID_HANDLE_VAL as *mut c_void, 1),
                1
            );
            assert!(os_ext.cli_batch2_ext.is_priority_boost_disabled());

            let h_vch = hle_add_vectored_continue_handler(1, dummy_vch as *const c_void);
            assert!(!h_vch.is_null());
            assert_eq!(os_ext.cli_batch2_ext.vectored_continue_handler_count(), 1);
            assert_eq!(hle_remove_vectored_continue_handler(h_vch), 1);
            assert_eq!(os_ext.cli_batch2_ext.vectored_continue_handler_count(), 0);

            let h_timer = hle_create_waitable_timer_a(ptr::null_mut(), 1, c"t".as_ptr().cast());
            assert!(!h_timer.is_null());

            let exc_code = [0xC000_0409u32];
            hle_raise_fail_fast_exception(exc_code.as_ptr().cast(), ptr::null(), 0);
            assert_eq!(os_ext.cli_batch2_ext.last_fail_fast_code(), 0xC000_0409);
        }
        os_ext.cli_batch2_ext.reset();
    }

    #[test]
    fn crt_mkdir_chmod_utime64_xcpt_filter_and_getchar() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch2_ext.reset();

        let root = temp_sandbox_dir("crt");
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x7000))));
        vfs.mount_root("T:\\", &root).expect("mount T:\\");
        struct ScopedTestVfs;
        impl Drop for ScopedTestVfs {
            fn drop(&mut self) {
                TLS_TEST_VFS.with(|cell| {
                    *cell.borrow_mut() = None;
                });
            }
        }
        TLS_TEST_VFS.with(|cell| {
            *cell.borrow_mut() = Some(vfs);
        });
        let _vfs_guard = ScopedTestVfs;
        os_ext.cli_batch2_ext.set_sandbox_cwd("T:\\");

        let sub_c = CString::new("subdir").unwrap();
        let file_host = root.join("subdir").join("sample.bin");
        let file_c = CString::new("T:\\subdir\\sample.bin").unwrap();
        let escape_c = CString::new("..\\escape").unwrap();

        unsafe {
            assert_eq!(hle_crt_xcpt_filter(0xC000_0005, ptr::null()), 0);
            assert_eq!(hle_crt_getchar(), -1);

            assert_eq!(hle_crt_mkdir(sub_c.as_ptr().cast()), 0);
            assert!(root.join("subdir").is_dir());
            assert_eq!(hle_crt_mkdir(sub_c.as_ptr().cast()), -1);
            assert_eq!(os_ext.cli_batch2_ext.last_errno(), EEXIST);

            assert_eq!(hle_crt_mkdir(escape_c.as_ptr().cast()), -1);
            assert_eq!(os_ext.cli_batch2_ext.last_errno(), EACCES);

            fs::write(&file_host, b"hello zstd").expect("write sample.bin");
            let times = CrtUtimbuf64 {
                actime: 1_700_000_000,
                modtime: 1_700_000_123,
            };
            assert_eq!(hle_crt_utime64(file_c.as_ptr().cast(), &times), 0);
            let mtime = fs::metadata(&file_host)
                .unwrap()
                .modified()
                .unwrap()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            assert_eq!(mtime, 1_700_000_123);

            assert_eq!(hle_crt_chmod(file_c.as_ptr().cast(), 0x0100), 0);
            assert!(fs::metadata(&file_host).unwrap().permissions().readonly());
            assert_eq!(hle_crt_chmod(file_c.as_ptr().cast(), 0x0180), 0);
            assert!(!fs::metadata(&file_host).unwrap().permissions().readonly());
        }

        os_ext.cli_batch2_ext.reset();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn process32_snapshot_and_wsa_enum_protocols() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch2_ext.reset();

        unsafe {
            assert!(hle_rtl_get_current_peb().is_null());

            let snap = 0x5000_0001usize as *mut c_void;
            let mut pe_w = [0u8; 568];
            pe_w[0..4].copy_from_slice(&568u32.to_le_bytes());
            assert_eq!(hle_process32_first_w(snap, pe_w.as_mut_ptr()), 1);
            assert_eq!(u32::from_le_bytes(pe_w[32..36].try_into().unwrap()), 1);
            assert_eq!(hle_process32_next_w(snap, pe_w.as_mut_ptr()), 1);
            assert_eq!(hle_process32_next_w(snap, pe_w.as_mut_ptr()), 0);
            assert_eq!(os_ext.cli_batch2_ext.last_error(), ERROR_NO_MORE_FILES);

            let mut pe_a = [0u8; 304];
            pe_a[0..4].copy_from_slice(&304u32.to_le_bytes());
            assert_eq!(hle_process32_first(snap, pe_a.as_mut_ptr()), 1);
            assert_eq!(hle_process32_next(snap, pe_a.as_mut_ptr()), 1);
            assert_eq!(hle_process32_next(snap, pe_a.as_mut_ptr()), 0);

            let protos = [6i32, 17, 0];
            let mut buf_len = 0u32;
            assert_eq!(
                hle_wsa_enum_protocols_w(protos.as_ptr(), ptr::null_mut(), &mut buf_len),
                -1
            );
            assert_eq!(buf_len, 2 * 628);
            assert_eq!(os_ext.cli_batch2_ext.last_error(), WSAENOBUFS_ERR);

            let mut wbuf = vec![0u8; buf_len as usize];
            assert_eq!(
                hle_wsa_enum_protocols_w(protos.as_ptr(), wbuf.as_mut_ptr(), &mut buf_len),
                2
            );
            assert_eq!(
                u32::from_le_bytes(wbuf[0..4].try_into().unwrap()) & 0x0002_0000,
                0x0002_0000
            );
            assert_eq!(i32::from_le_bytes(wbuf[92..96].try_into().unwrap()), 6);
            assert_eq!(
                i32::from_le_bytes(wbuf[628 + 92..628 + 96].try_into().unwrap()),
                17
            );

            let mut abuf_len = 2 * 372u32;
            let mut abuf = vec![0u8; abuf_len as usize];
            assert_eq!(
                hle_wsa_enum_protocols_a(protos.as_ptr(), abuf.as_mut_ptr(), &mut abuf_len),
                2
            );
        }

        os_ext.cli_batch2_ext.reset();
    }

    #[test]
    fn job_object_extended_limit_roundtrips() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.cli_batch2_ext.reset();

        unsafe {
            let job = hle_create_job_object_w(ptr::null_mut(), ptr::null());
            assert!(!job.is_null());

            // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000 at offset 16 (LimitFlags)
            let mut set_buf = [0u8; 144];
            let kill_flag: u32 = 0x2000;
            set_buf[16..20].copy_from_slice(&kill_flag.to_le_bytes());
            assert_eq!(
                hle_set_information_job_object(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    set_buf.as_ptr(),
                    set_buf.len() as u32
                ),
                1
            );

            let mut get_buf = [0u8; 144];
            let mut ret_len = 0u32;
            assert_eq!(
                hle_query_information_job_object(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    get_buf.as_mut_ptr(),
                    get_buf.len() as u32,
                    &mut ret_len
                ),
                1
            );
            assert_eq!(ret_len, 144);
            assert_eq!(
                u32::from_le_bytes(get_buf[16..20].try_into().unwrap()),
                kill_flag
            );

            let mut basic_buf = [0u8; 64];
            assert_eq!(
                hle_query_information_job_object(
                    job,
                    JOB_OBJECT_BASIC_LIMIT_INFORMATION,
                    basic_buf.as_mut_ptr(),
                    basic_buf.len() as u32,
                    &mut ret_len
                ),
                1
            );
            assert_eq!(
                u32::from_le_bytes(basic_buf[16..20].try_into().unwrap()),
                kill_flag
            );

            assert!(os_ext.cli_batch2_ext.close_job_handle(job as u64));
        }

        os_ext.cli_batch2_ext.reset();
    }
}
