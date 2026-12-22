//! Sandboxed pure-Rust Win64 HLE extensions closing the final remaining 25
//! `kernel32.dll` / `kernelbase.dll` imports for `Godot 4.8` standalone Linux PE64
//! execution, built from public Windows SDK specifications with zero external
//! crates and zero host filesystem, process, hardware, or locale/region leaks.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/namedpipeapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ioapiset/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS,
};
use crate::threading::ThreadingRuntime;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `godot_kernel32_final` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";

const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_BUFFER_OVERFLOW: u32 = 111;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_DIRECTORY: u32 = 267;
const ERROR_PIPE_CONNECTED: u32 = 535;
const ERROR_PIPE_LISTENING: u32 = 536;
const ERROR_OPERATION_ABORTED: u32 = 995;
const ERROR_IO_PENDING: u32 = 997;
const ERROR_INVALID_FLAGS: u32 = 1004;
const ERROR_REQUEST_ABORTED: u32 = 1235;
const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
const ERROR_NOT_A_REPARSE_POINT: u32 = 4390;
const STATUS_PENDING_VAL: u64 = 0x0000_0103;

const PROCESS_OPEN_HANDLE_BASE: usize = 0x4000_0001;
const STANDALONE_DEFAULT_MODULE: usize = 0x0001_4000_0000;
const STANDALONE_DEFAULT_IMAGE_SIZE: u32 = 0x0020_0000;
const STANDALONE_DEFAULT_ENTRY: usize = 0x0001_4000_1000;
const STANDALONE_PIPE_BASE: usize = 0x5060_0001;
const STANDALONE_FILE_BASE: usize = 0x5070_0001;
const STANDALONE_THREAD_BASE: usize = 0x5080_0001;

const MAX_PATH_BYTES: usize = 260;

const COPY_FILE_FAIL_IF_EXISTS: u32 = 0x0000_0001;
const COPY_FILE_RESTARTABLE: u32 = 0x0000_0002;
const COPY_FILE_OPEN_SOURCE_FOR_WRITE: u32 = 0x0000_0004;
const COPY_FILE_ALLOW_DECRYPTED_DESTINATION: u32 = 0x0000_0008;
const COPY_FILE_COPY_SYMLINK: u32 = 0x0000_0800;
const COPY_FILE_NO_BUFFERING: u32 = 0x0000_1000;
const COPY_FILE_VALID_MASK: u32 = COPY_FILE_FAIL_IF_EXISTS
    | COPY_FILE_RESTARTABLE
    | COPY_FILE_OPEN_SOURCE_FOR_WRITE
    | COPY_FILE_ALLOW_DECRYPTED_DESTINATION
    | COPY_FILE_COPY_SYMLINK
    | COPY_FILE_NO_BUFFERING;

const PROGRESS_CONTINUE: u32 = 0;
const PROGRESS_CANCEL: u32 = 1;
const PROGRESS_STOP: u32 = 2;
const PROGRESS_QUIET: u32 = 3;
const CALLBACK_CHUNK_FINISHED: u32 = 0;

const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
const MOVEFILE_COPY_ALLOWED: u32 = 0x0000_0002;
const MOVEFILE_DELAY_UNTIL_REBOOT: u32 = 0x0000_0004;
const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
const MOVEFILE_CREATE_HARDLINK: u32 = 0x0000_0010;
const MOVEFILE_FAIL_IF_NOT_TRACKABLE: u32 = 0x0000_0020;
const MOVEFILE_VALID_MASK: u32 = MOVEFILE_REPLACE_EXISTING
    | MOVEFILE_COPY_ALLOWED
    | MOVEFILE_DELAY_UNTIL_REBOOT
    | MOVEFILE_WRITE_THROUGH
    | MOVEFILE_CREATE_HARDLINK
    | MOVEFILE_FAIL_IF_NOT_TRACKABLE;

const REPLACEFILE_VALID_MASK: u32 = 0x0000_0007;
const SYMBOLIC_LINK_FLAG_DIRECTORY: u32 = 0x0000_0001;
const SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE: u32 = 0x0000_0002;
const SYMBOLIC_LINK_VALID_MASK: u32 =
    SYMBOLIC_LINK_FLAG_DIRECTORY | SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE;

const PIPE_WAIT_FLAG_MASK: u32 = 0x0000_0003; // PIPE_NOWAIT (1) | PIPE_READMODE_MESSAGE (2)
const PIPE_NOWAIT: u32 = 0x0000_0001;
const PIPE_READMODE_MESSAGE: u32 = 0x0000_0002;

const FSCTL_GET_REPARSE_POINT: u32 = 0x0009_00A8;
const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;

const LOCALE_INVARIANT: u32 = 0x007F;
const LOCALE_USER_DEFAULT: u32 = 0x0400;
const LOCALE_SYSTEM_DEFAULT: u32 = 0x0800;
const LOCALE_CUSTOM_DEFAULT: u32 = 0x0C00;
const LOCALE_CUSTOM_UNSPECIFIED: u32 = 0x1000;
const LOCALE_CUSTOM_UI_DEFAULT: u32 = 0x1400;
const LOCALE_ALLOW_NEUTRAL_NAMES: u32 = 0x0800_0000;
const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;
const LOCALE_TYPE_MASK: u32 = 0x0FFF_FFFF;

const GEOCLASS_ALL: u32 = 0;
const GEOCLASS_REGION: u32 = 14;
const GEOCLASS_NATION: u32 = 16;
const GEOID_NOT_AVAILABLE: i32 = -1;
const DEFAULT_GEO_NATION_US: i32 = 244;
const DEFAULT_GEO_REGION_NORTHERN_AMERICA: i32 = 21;

const PROCESS_NAME_NATIVE: u32 = 0x0000_0001;

const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;
const IDLE_PRIORITY_CLASS: u32 = 0x0000_0040;
const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
const REALTIME_PRIORITY_CLASS: u32 = 0x0000_0100;
const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
const PROCESS_MODE_BACKGROUND_BEGIN: u32 = 0x0010_0000;
const PROCESS_MODE_BACKGROUND_END: u32 = 0x0020_0000;

const VIRTUAL_PAGE_SIZE: usize = 4096;
const TOTAL_PHYS_RAM_BYTES: usize = 16 * 1024 * 1024 * 1024;
const AVAIL_PHYS_RAM_BYTES: usize = 12 * 1024 * 1024 * 1024;
const TOTAL_PAGE_FILE_BYTES: usize = 32 * 1024 * 1024 * 1024;
const AVAIL_PAGE_FILE_BYTES: usize = 24 * 1024 * 1024 * 1024;

const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;
const TICKS_PER_SECOND: u64 = 10_000_000;

/// Win32 `FILETIME` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FileTime {
    pub dw_low_date_time: u32,
    pub dw_high_date_time: u32,
}

const _: () = assert!(std::mem::size_of::<FileTime>() == 8);

impl FileTime {
    #[inline]
    const fn from_u64(ticks: u64) -> Self {
        Self {
            dw_low_date_time: ticks as u32,
            dw_high_date_time: (ticks >> 32) as u32,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        ((self.dw_high_date_time as u64) << 32) | (self.dw_low_date_time as u64)
    }
}

/// Win64 `MODULEINFO` layout (24 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleInfo {
    pub lp_base_of_dll: *mut c_void,
    pub size_of_image: u32,
    pub entry_point: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<ModuleInfo>() == 24);

/// Win64 `PERFORMANCE_INFORMATION` layout (104 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerformanceInformation {
    pub cb: u32,
    pub commit_total: usize,
    pub commit_limit: usize,
    pub commit_peak: usize,
    pub physical_total: usize,
    pub physical_available: usize,
    pub system_cache: usize,
    pub kernel_total: usize,
    pub kernel_paged: usize,
    pub kernel_nonpaged: usize,
    pub page_size: usize,
    pub handle_count: u32,
    pub process_count: u32,
    pub thread_count: u32,
}

const _: () = assert!(std::mem::size_of::<PerformanceInformation>() == 104);

/// Optional runtime hooks registered by `al-runtime` so pipe, device, module,
/// thread, and search-path APIs integrate with live Linux PE64 execution state.
pub struct GodotKernel32FinalRuntimeHooks {
    pub is_open_pipe_handle: fn(handle: u64) -> bool,
    pub peek_pipe: fn(handle: u64, out: Option<&mut [u8]>) -> Option<usize>,
    pub is_open_file_or_device_handle: fn(handle: u64) -> bool,
    pub complete_overlapped: fn(file_handle: u64, overlapped: *mut c_void, status: u64, bytes: u32),
    pub module_file_name: fn(h_module: *mut c_void) -> Option<String>,
    pub module_info: fn(h_module: *mut c_void) -> Option<(usize, u32, usize)>,
    pub is_known_thread_handle: fn(handle: u64) -> bool,
    pub terminate_thread: fn(handle: u64, exit_code: u32) -> Result<bool, u32>,
    pub process_handle_thread_counts: fn() -> (u32, u32),
    pub search_exe_dir: fn() -> Option<String>,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotKernel32FinalRuntimeHooks>> =
    RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_kernel32_final`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotKernel32FinalRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotKernel32FinalRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[derive(Debug, Clone)]
struct StandalonePipeEntry {
    buffer: Arc<Mutex<VecDeque<u8>>>,
    connected: bool,
}

#[derive(Debug, Clone, Default)]
struct PipeConnectState {
    connected: bool,
    disconnect_epoch: u64,
    pipe_mode: u32,
}

#[derive(Debug, Clone, Default)]
struct PipeHandleConfig {
    mode: u32,
    max_collection_count: Option<u32>,
    collect_data_timeout: Option<u32>,
}

#[derive(Debug, Clone)]
struct StandaloneModuleEntry {
    guest_path: String,
    size_of_image: u32,
    entry_point: usize,
}

#[derive(Debug, Clone)]
struct StandaloneThreadEntry {
    created_at: Instant,
    created_filetime: u64,
    exited: bool,
    exit_code: u32,
    exit_filetime: u64,
}

/// Thread-safe state container for `godot_kernel32_final` Win64 HLE handlers.
#[derive(Debug)]
pub struct GodotKernel32FinalState {
    started_at: Instant,
    started_filetime: u64,
    process_priority_class: AtomicU32,
    next_temp_seq: AtomicU32,
    pipe_configs: Mutex<BTreeMap<u64, PipeHandleConfig>>,
    pipe_connect_states: Mutex<BTreeMap<u64, PipeConnectState>>,
    pipe_connect_cv: Condvar,
    standalone_pipes: Mutex<BTreeMap<u64, StandalonePipeEntry>>,
    next_pipe_handle: AtomicUsize,
    standalone_devices: Mutex<BTreeMap<u64, bool>>,
    next_device_handle: AtomicUsize,
    pending_reboot_deletes: Mutex<Vec<String>>,
    test_processes: Mutex<BTreeMap<usize, bool>>,
    test_modules: Mutex<BTreeMap<usize, StandaloneModuleEntry>>,
    test_threads: Mutex<BTreeMap<u64, StandaloneThreadEntry>>,
    next_thread_handle: AtomicUsize,
    pseudo_thread_terminated_code: Mutex<Option<u32>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_threading: RwLock<Option<Arc<ThreadingRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    fallback_recorder: FlightRecorder,
}

impl Default for GodotKernel32FinalState {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotKernel32FinalState {
    /// Creates an isolated, sandboxed state container for `godot_kernel32_final`.
    #[must_use]
    pub fn new() -> Self {
        let fallback_recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-godot-kernel32-final",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        Self {
            started_at: Instant::now(),
            started_filetime: current_utc_filetime_100ns(),
            process_priority_class: AtomicU32::new(NORMAL_PRIORITY_CLASS),
            next_temp_seq: AtomicU32::new(1),
            pipe_configs: Mutex::new(BTreeMap::new()),
            pipe_connect_states: Mutex::new(BTreeMap::new()),
            pipe_connect_cv: Condvar::new(),
            standalone_pipes: Mutex::new(BTreeMap::new()),
            next_pipe_handle: AtomicUsize::new(STANDALONE_PIPE_BASE),
            standalone_devices: Mutex::new(BTreeMap::new()),
            next_device_handle: AtomicUsize::new(STANDALONE_FILE_BASE),
            pending_reboot_deletes: Mutex::new(Vec::new()),
            test_processes: Mutex::new(BTreeMap::new()),
            test_modules: Mutex::new(BTreeMap::new()),
            test_threads: Mutex::new(BTreeMap::new()),
            next_thread_handle: AtomicUsize::new(STANDALONE_THREAD_BASE),
            pseudo_thread_terminated_code: Mutex::new(None),
            attached_vfs: RwLock::new(None),
            attached_threading: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            fallback_recorder,
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a sandboxed [`VfsRouter`] for file/path/temp/symlink operations.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches a [`ThreadingRuntime`] for `OVERLAPPED` event signaling and thread queries.
    pub fn attach_threading(&self, threading: Arc<ThreadingRuntime>) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(threading);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks and resets per-run sandbox state on guest exit.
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
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.process_priority_class
            .store(NORMAL_PRIORITY_CLASS, Ordering::Release);
        self.pipe_configs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pending_reboot_deletes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Detaches the attached `VfsRouter` (useful in unit test teardown).
    pub fn clear_vfs(&self) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Returns the sandboxed process priority class configured via `SetPriorityClass`.
    #[must_use]
    pub fn process_priority_class(&self) -> u32 {
        self.process_priority_class.load(Ordering::Acquire)
    }

    /// Registers a standalone pipe handle pre-seeded with bytes for unit testing.
    pub fn register_test_pipe(&self, initial_bytes: &[u8]) -> *mut c_void {
        let h = self.next_pipe_handle.fetch_add(1, Ordering::Relaxed) as u64;
        let buf = Arc::new(Mutex::new(VecDeque::from(initial_bytes.to_vec())));
        self.standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                h,
                StandalonePipeEntry {
                    buffer: buf,
                    connected: false,
                },
            );
        h as usize as *mut c_void
    }

    /// Writes bytes to a standalone pipe registered via `register_test_pipe`.
    pub fn write_test_pipe(&self, handle: *mut c_void, data: &[u8]) -> bool {
        let map = self
            .standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = map.get(&(handle as usize as u64)) else {
            return false;
        };
        entry
            .buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(data);
        self.pipe_connect_cv.notify_all();
        true
    }

    /// Records a newly created named pipe handle and its initial `dwPipeMode`.
    pub fn record_pipe_created(&self, handle: u64, pipe_mode: u32) {
        self.pipe_connect_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                PipeConnectState {
                    connected: false,
                    disconnect_epoch: 0,
                    pipe_mode,
                },
            );
        self.pipe_connect_cv.notify_all();
    }

    /// Marks a named pipe handle as connected and wakes any waiting `ConnectNamedPipe` call.
    pub fn mark_pipe_connected(&self, handle: u64) {
        if let Some(entry) = self
            .standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&handle)
        {
            entry.connected = true;
        }
        self.pipe_connect_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(handle)
            .or_default()
            .connected = true;
        self.pipe_connect_cv.notify_all();
    }

    /// Marks a named pipe handle as disconnected, advances its disconnect epoch,
    /// and wakes any thread blocked in synchronous `ConnectNamedPipe`.
    pub fn notify_pipe_disconnected(&self, handle: u64) {
        if let Some(entry) = self
            .standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&handle)
        {
            entry.connected = false;
        }
        let mut states = self
            .pipe_connect_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = states.entry(handle).or_default();
        entry.connected = false;
        entry.disconnect_epoch = entry.disconnect_epoch.wrapping_add(1);
        drop(states);
        self.pipe_connect_cv.notify_all();
    }

    /// Unregisters a standalone pipe handle created by `register_test_pipe`.
    pub fn unregister_test_pipe(&self, handle: *mut c_void) {
        let h = handle as usize as u64;
        self.standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h);
        self.pipe_configs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h);
        self.pipe_connect_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h);
        self.pipe_connect_cv.notify_all();
    }

    /// Returns stored `(mode, max_collection_count, collect_data_timeout)` for a pipe handle.
    #[must_use]
    pub fn pipe_config(&self, handle: *mut c_void) -> Option<(u32, Option<u32>, Option<u32>)> {
        self.pipe_configs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(handle as usize as u64))
            .map(|c| (c.mode, c.max_collection_count, c.collect_data_timeout))
    }

    /// Returns whether a standalone pipe handle has been marked connected by `ConnectNamedPipe`.
    #[must_use]
    pub fn is_test_pipe_connected(&self, handle: *mut c_void) -> bool {
        self.standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(handle as usize as u64))
            .is_some_and(|e| e.connected)
    }

    /// Registers a standalone device/file handle for `DeviceIoControl` testing.
    pub fn register_test_device(&self) -> *mut c_void {
        let h = self.next_device_handle.fetch_add(1, Ordering::Relaxed) as u64;
        self.standalone_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, false);
        h as usize as *mut c_void
    }

    /// Returns whether a standalone device handle was marked sparse by `FSCTL_SET_SPARSE`.
    #[must_use]
    pub fn is_test_device_sparse(&self, handle: *mut c_void) -> bool {
        self.standalone_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(handle as usize as u64))
            .copied()
            .unwrap_or(false)
    }

    /// Unregisters a standalone device handle.
    pub fn unregister_test_device(&self, handle: *mut c_void) {
        self.standalone_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(handle as usize as u64));
    }

    /// Registers a standalone module entry for `K32GetModule*` testing.
    pub fn register_test_module(
        &self,
        h_module: usize,
        guest_path: &str,
        size_of_image: u32,
        entry_point: usize,
    ) {
        self.test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                h_module,
                StandaloneModuleEntry {
                    guest_path: guest_path.to_owned(),
                    size_of_image,
                    entry_point,
                },
            );
    }

    /// Unregisters a standalone module entry.
    pub fn unregister_test_module(&self, h_module: usize) {
        self.test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h_module);
    }

    /// Registers a standalone thread handle for `GetThreadTimes` / `TerminateThread` testing.
    pub fn register_test_thread(&self) -> *mut c_void {
        let h = self.next_thread_handle.fetch_add(1, Ordering::Relaxed) as u64;
        self.test_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                h,
                StandaloneThreadEntry {
                    created_at: Instant::now(),
                    created_filetime: current_utc_filetime_100ns(),
                    exited: false,
                    exit_code: 0,
                    exit_filetime: 0,
                },
            );
        h as usize as *mut c_void
    }

    /// Returns `(exited, exit_code)` for a standalone thread handle.
    #[must_use]
    pub fn test_thread_status(&self, handle: *mut c_void) -> Option<(bool, u32)> {
        self.test_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(handle as usize as u64))
            .map(|e| (e.exited, e.exit_code))
    }

    /// Unregisters a standalone thread handle.
    pub fn unregister_test_thread(&self, handle: *mut c_void) {
        self.test_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(handle as usize as u64));
    }

    /// Returns paths queued by `MoveFileExA` with `MOVEFILE_DELAY_UNTIL_REBOOT`.
    #[must_use]
    pub fn pending_reboot_deletes(&self) -> Vec<String> {
        self.pending_reboot_deletes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        THREAD_LAST_ERROR.with(|c| c.set(code));
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn record_call(&self, dll: &str, symbol: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, symbol, disp);
            return;
        }
        self.fallback_recorder.record_hle_call(dll, symbol, disp);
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

    fn is_valid_process_handle(&self, h_process: *mut c_void) -> bool {
        if h_process.is_null() {
            return false;
        }
        let val = h_process as usize;
        val == usize::MAX
            || val == PROCESS_OPEN_HANDLE_BASE
            || self
                .test_processes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&val)
    }

    fn is_known_pipe(&self, handle: u64) -> bool {
        active_hooks().is_some_and(|hk| (hk.is_open_pipe_handle)(handle))
            || self
                .standalone_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&handle)
    }

    fn is_known_device_handle(&self, handle: u64) -> bool {
        active_hooks().is_some_and(|hk| (hk.is_open_file_or_device_handle)(handle))
            || self
                .standalone_devices
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&handle)
            || self.is_known_pipe(handle)
    }

    fn pipe_has_pending_data(&self, handle: u64) -> bool {
        if let Some(entry) = self
            .standalone_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
        {
            if !entry
                .buffer
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
            {
                return true;
            }
        }
        active_hooks()
            .and_then(|hk| (hk.peek_pipe)(handle, None))
            .is_some_and(|avail| avail > 0)
    }

    fn effective_pipe_mode(&self, handle: u64, created_mode: u32) -> u32 {
        self.pipe_configs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .map_or(created_mode, |c| c.mode)
    }

    // ---- 1. Named pipes & DeviceIoControl ----

    /// `ConnectNamedPipe` attaching or completing a guest connection on an open named pipe handle.
    ///
    /// For `OVERLAPPED` calls when no client is connected and no bytes are buffered, writes
    /// `STATUS_PENDING` to `OVERLAPPED.Internal`, leaves `hEvent` unsignaled, and returns `0`
    /// with `ERROR_IO_PENDING` instead of falsely completing the connection.
    /// For synchronous `PIPE_WAIT` calls when no client is connected and no bytes are buffered,
    /// waits cleanly on a `Condvar` until client data arrives, `mark_pipe_connected` is called,
    /// `DisconnectNamedPipe` wakes the waiter (`ERROR_OPERATION_ABORTED`), or the handle closes
    /// (`ERROR_INVALID_HANDLE`), preventing 100% CPU busy-spins.
    ///
    /// # Safety
    /// If `lp_overlapped` is non-null, it must point to a writable Win64 `OVERLAPPED` structure.
    pub unsafe fn connect_named_pipe(
        &self,
        h_named_pipe: *mut c_void,
        lp_overlapped: *mut c_void,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "ConnectNamedPipe",
            HleCallDisposition::Handled,
        );
        let h = h_named_pipe as usize as u64;
        if h_named_pipe.is_null() || h == u64::MAX || !self.is_known_pipe(h) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lp_overlapped) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let has_data = self.pipe_has_pending_data(h);
        if !lp_overlapped.is_null() {
            let already_connected = self
                .pipe_connect_states
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .is_some_and(|s| s.connected)
                || self.is_test_pipe_connected(h_named_pipe);
            if already_connected || has_data {
                self.mark_pipe_connected(h);
                // SAFETY: `lp_overlapped` was validated above as a writable `OVERLAPPED` pointer.
                unsafe { self.complete_overlapped_struct(h, lp_overlapped, 0, 0) };
                self.set_last_error(ERROR_PIPE_CONNECTED);
                return 0;
            }
            // No client connected yet: leave hEvent unsignaled and report ERROR_IO_PENDING.
            let ov_u64 = lp_overlapped.cast::<u64>();
            // SAFETY: `lp_overlapped` was validated above as a writable Win64 `OVERLAPPED` struct.
            unsafe {
                ptr::write_unaligned(ov_u64, STATUS_PENDING_VAL);
                ptr::write_unaligned(ov_u64.add(1), 0u64);
            }
            self.set_last_error(ERROR_IO_PENDING);
            return 0;
        }

        if has_data {
            self.mark_pipe_connected(h);
            self.set_last_error(ERROR_SUCCESS);
            return 1;
        }

        let (already_connected, start_epoch, created_mode) = {
            let states = self
                .pipe_connect_states
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            states.get(&h).map_or((false, 0, 0), |s| {
                (s.connected, s.disconnect_epoch, s.pipe_mode)
            })
        };
        if already_connected || self.is_test_pipe_connected(h_named_pipe) {
            self.set_last_error(ERROR_PIPE_CONNECTED);
            return 0;
        }
        if (self.effective_pipe_mode(h, created_mode) & PIPE_NOWAIT) != 0 {
            self.set_last_error(ERROR_PIPE_LISTENING);
            return 0;
        }

        // Wait cleanly without burning CPU until a client connects, data arrives,
        // DisconnectNamedPipe cancels the wait, or the pipe handle is closed.
        loop {
            let states = self
                .pipe_connect_states
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = states.get(&h);
            if let Some(s) = cur {
                if s.connected {
                    self.set_last_error(ERROR_SUCCESS);
                    return 1;
                }
                if s.disconnect_epoch != start_epoch {
                    self.set_last_error(ERROR_OPERATION_ABORTED);
                    return 0;
                }
            }
            let (states, _timeout) = self
                .pipe_connect_cv
                .wait_timeout(states, Duration::from_millis(50))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            drop(states);

            if !self.is_known_pipe(h) {
                self.set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
            if self.pipe_has_pending_data(h) {
                self.mark_pipe_connected(h);
                self.set_last_error(ERROR_SUCCESS);
                return 1;
            }
            let cur_mode = self
                .pipe_connect_states
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .map_or(created_mode, |s| s.pipe_mode);
            if (self.effective_pipe_mode(h, cur_mode) & PIPE_NOWAIT) != 0 {
                self.set_last_error(ERROR_PIPE_LISTENING);
                return 0;
            }
        }
    }

    /// `PeekNamedPipe` reading non-destructively from a live or standalone pipe handle.
    ///
    /// # Safety
    /// Non-null buffer and `LPDWORD` output pointers must point to writable guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn peek_named_pipe(
        &self,
        h_named_pipe: *mut c_void,
        lp_buffer: *mut c_void,
        n_buffer_size: u32,
        lp_bytes_read: *mut u32,
        lp_total_bytes_avail: *mut u32,
        lp_bytes_left_this_message: *mut u32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "PeekNamedPipe", HleCallDisposition::Handled);
        if (n_buffer_size > 0 && lp_buffer.is_null())
            || (!lp_buffer.is_null() && !is_valid_guest_mut_ptr(lp_buffer))
            || (!lp_bytes_read.is_null() && !is_valid_guest_mut_ptr(lp_bytes_read))
            || (!lp_total_bytes_avail.is_null() && !is_valid_guest_mut_ptr(lp_total_bytes_avail))
            || (!lp_bytes_left_this_message.is_null()
                && !is_valid_guest_mut_ptr(lp_bytes_left_this_message))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = h_named_pipe as usize as u64;
        if h_named_pipe.is_null() || h == u64::MAX {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }

        let cap = if lp_buffer.is_null() {
            0usize
        } else {
            n_buffer_size as usize
        };
        let mut temp = vec![0u8; cap];
        let total_avail = if let Some(hooks) = active_hooks() {
            let slice_opt = (cap > 0).then_some(temp.as_mut_slice());
            let Some(avail) = (hooks.peek_pipe)(h, slice_opt) else {
                self.set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            };
            avail
        } else {
            let map = self
                .standalone_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = map.get(&h) else {
                self.set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            };
            let buf = entry
                .buffer
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let avail = buf.len();
            for (slot, &b) in temp.iter_mut().zip(buf.iter()).take(cap) {
                *slot = b;
            }
            avail
        };

        let copied = total_avail.min(cap);
        if copied > 0 && !lp_buffer.is_null() {
            // SAFETY: `lp_buffer` has `n_buffer_size >= copied` writable bytes.
            unsafe { ptr::copy_nonoverlapping(temp.as_ptr(), lp_buffer.cast::<u8>(), copied) };
        }
        if !lp_bytes_read.is_null() {
            // SAFETY: `lp_bytes_read` was validated above.
            unsafe { ptr::write_unaligned(lp_bytes_read, copied.min(u32::MAX as usize) as u32) };
        }
        if !lp_total_bytes_avail.is_null() {
            // SAFETY: `lp_total_bytes_avail` was validated above.
            unsafe {
                ptr::write_unaligned(
                    lp_total_bytes_avail,
                    total_avail.min(u32::MAX as usize) as u32,
                );
            }
        }
        if !lp_bytes_left_this_message.is_null() {
            let is_msg = self
                .pipe_configs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .is_some_and(|c| (c.mode & PIPE_READMODE_MESSAGE) != 0);
            let left = if is_msg {
                total_avail.saturating_sub(copied).min(u32::MAX as usize) as u32
            } else {
                0
            };
            // SAFETY: `lp_bytes_left_this_message` was validated above.
            unsafe { ptr::write_unaligned(lp_bytes_left_this_message, left) };
        }
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `SetNamedPipeHandleState` configuring pipe blocking/read mode and collection settings.
    ///
    /// # Safety
    /// Non-null `LPDWORD` pointers must point to readable guest memory.
    pub unsafe fn set_named_pipe_handle_state(
        &self,
        h_named_pipe: *mut c_void,
        lp_mode: *const u32,
        lp_max_collection_count: *const u32,
        lp_collect_data_timeout: *const u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SetNamedPipeHandleState",
            HleCallDisposition::Handled,
        );
        let h = h_named_pipe as usize as u64;
        if h_named_pipe.is_null() || h == u64::MAX || !self.is_known_pipe(h) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if (!lp_mode.is_null() && !is_valid_guest_ptr(lp_mode))
            || (!lp_max_collection_count.is_null() && !is_valid_guest_ptr(lp_max_collection_count))
            || (!lp_collect_data_timeout.is_null() && !is_valid_guest_ptr(lp_collect_data_timeout))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let new_mode = if lp_mode.is_null() {
            None
        } else {
            // SAFETY: `lp_mode` was validated above.
            let m = unsafe { ptr::read_unaligned(lp_mode) };
            if (m & !PIPE_WAIT_FLAG_MASK) != 0 {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            Some(m)
        };
        let max_count = if lp_max_collection_count.is_null() {
            None
        } else {
            // SAFETY: `lp_max_collection_count` was validated above.
            Some(unsafe { ptr::read_unaligned(lp_max_collection_count) })
        };
        let timeout = if lp_collect_data_timeout.is_null() {
            None
        } else {
            // SAFETY: `lp_collect_data_timeout` was validated above.
            Some(unsafe { ptr::read_unaligned(lp_collect_data_timeout) })
        };

        let mut cfgs = self
            .pipe_configs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = cfgs.entry(h).or_default();
        if let Some(m) = new_mode {
            entry.mode = m;
        }
        if max_count.is_some() {
            entry.max_collection_count = max_count;
        }
        if timeout.is_some() {
            entry.collect_data_timeout = timeout;
        }
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `DeviceIoControl` with sandboxed `FSCTL_*` handling and strict hardware/device isolation.
    ///
    /// # Safety
    /// Non-null buffer, output byte count, and `OVERLAPPED` pointers must match their sizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn device_io_control(
        &self,
        h_device: *mut c_void,
        dw_io_control_code: u32,
        lp_in_buffer: *const c_void,
        n_in_buffer_size: u32,
        lp_out_buffer: *mut c_void,
        n_out_buffer_size: u32,
        lp_bytes_returned: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "DeviceIoControl", HleCallDisposition::Handled);
        if (n_in_buffer_size > 0 && !is_valid_guest_ptr(lp_in_buffer))
            || (!lp_in_buffer.is_null() && !is_valid_guest_ptr(lp_in_buffer))
            || (n_out_buffer_size > 0 && !is_valid_guest_mut_ptr(lp_out_buffer))
            || (!lp_out_buffer.is_null() && !is_valid_guest_mut_ptr(lp_out_buffer))
            || (lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lp_bytes_returned))
            || (!lp_bytes_returned.is_null() && !is_valid_guest_mut_ptr(lp_bytes_returned))
            || (!lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lp_overlapped))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !lp_bytes_returned.is_null() {
            // SAFETY: `lp_bytes_returned` was validated above.
            unsafe { ptr::write_unaligned(lp_bytes_returned, 0) };
        }
        let h = h_device as usize as u64;
        if h_device.is_null() || h == u64::MAX || !self.is_known_device_handle(h) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }

        match dw_io_control_code {
            FSCTL_SET_SPARSE => {
                if let Some(slot) = self
                    .standalone_devices
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_mut(&h)
                {
                    *slot = true;
                }
                if !lp_overlapped.is_null() {
                    // SAFETY: `lp_overlapped` was validated above.
                    unsafe { self.complete_overlapped_struct(h, lp_overlapped, 0, 0) };
                }
                self.set_last_error(ERROR_SUCCESS);
                1
            }
            FSCTL_GET_REPARSE_POINT => {
                self.set_last_error(ERROR_NOT_A_REPARSE_POINT);
                0
            }
            _ => {
                self.set_last_error(ERROR_NOT_SUPPORTED);
                0
            }
        }
    }

    // ---- 2. Sandboxed File, Directory, Move, Replace, Symlink, Temp & Search ----

    /// `CopyFileExW` copying a file strictly within mounted `VfsRouter` roots.
    ///
    /// # Safety
    /// Path pointers, optional `pb_cancel`, and optional progress callback must be valid guest addresses.
    pub unsafe fn copy_file_ex_w(
        &self,
        lp_existing_file_name: *const u16,
        lp_new_file_name: *const u16,
        lp_progress_routine: *const c_void,
        lp_data: *mut c_void,
        pb_cancel: *mut i32,
        dw_copy_flags: u32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "CopyFileExW", HleCallDisposition::Handled);
        if (dw_copy_flags & !COPY_FILE_VALID_MASK) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !lp_progress_routine.is_null() && !is_valid_guest_ptr(lp_progress_routine) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !pb_cancel.is_null() {
            if !is_valid_guest_ptr(pb_cancel) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `pb_cancel` was validated above.
            if unsafe { ptr::read_unaligned(pb_cancel) } != 0 {
                self.set_last_error(ERROR_REQUEST_ABORTED);
                return 0;
            }
        }

        let Some(src_raw) = (unsafe { read_wstr_bounded(lp_existing_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Some(dst_raw) = (unsafe { read_wstr_bounded(lp_new_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if src_raw.trim().is_empty() || dst_raw.trim().is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, src_host)) = resolve_guest_in_vfs(&vfs, &src_raw) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, dst_host)) = resolve_guest_in_vfs(&vfs, &dst_raw) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };

        let Ok(src_meta) = fs::metadata(&src_host) else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };
        if src_meta.is_dir() {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        if !dst_host.parent().is_some_and(Path::exists) {
            self.set_last_error(ERROR_PATH_NOT_FOUND);
            return 0;
        }
        if dst_host.exists() && (dw_copy_flags & COPY_FILE_FAIL_IF_EXISTS) != 0 {
            self.set_last_error(ERROR_FILE_EXISTS);
            return 0;
        }
        if let (Ok(cs), Ok(cd)) = (fs::canonicalize(&src_host), fs::canonicalize(&dst_host)) {
            if cs == cd {
                self.set_last_error(ERROR_SUCCESS);
                return 1;
            }
        }

        let mut reader = match File::open(&src_host) {
            Ok(f) => f,
            Err(err) => {
                self.set_last_error(io_err_to_win32(&err));
                return 0;
            }
        };
        let mut writer = match OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&dst_host)
        {
            Ok(f) => f,
            Err(err) => {
                self.set_last_error(io_err_to_win32(&err));
                return 0;
            }
        };

        let total_size = i64::try_from(src_meta.len()).unwrap_or(i64::MAX);
        let mut transferred = 0i64;
        let mut quiet = false;
        let mut buf = [0u8; 65536];
        loop {
            if !pb_cancel.is_null() {
                // SAFETY: `pb_cancel` was validated above.
                if unsafe { ptr::read_unaligned(pb_cancel) } != 0 {
                    drop(writer);
                    let _ = fs::remove_file(&dst_host);
                    self.set_last_error(ERROR_REQUEST_ABORTED);
                    return 0;
                }
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(err) = writer.write_all(&buf[..n]) {
                        drop(writer);
                        let _ = fs::remove_file(&dst_host);
                        self.set_last_error(io_err_to_win32(&err));
                        return 0;
                    }
                    transferred = transferred.saturating_add(n as i64);
                    if !quiet && !lp_progress_routine.is_null() {
                        // SAFETY: `lp_progress_routine` is a non-null validated guest callback pointer.
                        let action = unsafe {
                            invoke_copy_progress(
                                lp_progress_routine,
                                total_size,
                                transferred,
                                lp_data,
                            )
                        };
                        match action {
                            PROGRESS_CANCEL | PROGRESS_STOP => {
                                drop(writer);
                                let _ = fs::remove_file(&dst_host);
                                self.set_last_error(ERROR_REQUEST_ABORTED);
                                return 0;
                            }
                            PROGRESS_QUIET => quiet = true,
                            PROGRESS_CONTINUE => {}
                            _ => {}
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    drop(writer);
                    let _ = fs::remove_file(&dst_host);
                    self.set_last_error(io_err_to_win32(&err));
                    return 0;
                }
            }
        }
        let _ = writer.flush();
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `MoveFileW` moving or renaming a file/directory strictly within `VfsRouter` without replacing existing targets.
    ///
    /// # Safety
    /// Caller must provide valid NUL-terminated UTF-16LE pointers.
    pub unsafe fn move_file_w(
        &self,
        lp_existing_file_name: *const u16,
        lp_new_file_name: *const u16,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "MoveFileW", HleCallDisposition::Handled);
        let Some(src_raw) = (unsafe { read_wstr_bounded(lp_existing_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Some(dst_raw) = (unsafe { read_wstr_bounded(lp_new_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        match self.move_within_vfs(&src_raw, &dst_raw, false, true) {
            Ok(()) => {
                self.set_last_error(ERROR_SUCCESS);
                1
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    /// `MoveFileExA` moving/renaming files strictly inside `VfsRouter` or queueing reboot deletion.
    ///
    /// # Safety
    /// Caller must provide valid NUL-terminated ANSI pointers (`lp_new_file_name` may be null for reboot deletion).
    pub unsafe fn move_file_ex_a(
        &self,
        lp_existing_file_name: *const u8,
        lp_new_file_name: *const u8,
        dw_flags: u32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "MoveFileExA", HleCallDisposition::Handled);
        if (dw_flags & !MOVEFILE_VALID_MASK) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(src_raw) = (unsafe { read_cstr_bounded(lp_existing_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if src_raw.trim().is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, src_host)) = resolve_guest_in_vfs(&vfs, &src_raw) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };

        if lp_new_file_name.is_null() {
            if (dw_flags & MOVEFILE_DELAY_UNTIL_REBOOT) == 0 {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if !src_host.exists() {
                self.set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            self.pending_reboot_deletes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(src_raw);
            self.set_last_error(ERROR_SUCCESS);
            return 1;
        }

        let Some(dst_raw) = (unsafe { read_cstr_bounded(lp_new_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let replace = (dw_flags & MOVEFILE_REPLACE_EXISTING) != 0;
        let copy_allowed = (dw_flags & MOVEFILE_COPY_ALLOWED) != 0;
        match self.move_within_vfs(&src_raw, &dst_raw, replace, copy_allowed) {
            Ok(()) => {
                self.set_last_error(ERROR_SUCCESS);
                1
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    fn move_within_vfs(
        &self,
        src_raw: &str,
        dst_raw: &str,
        replace_existing: bool,
        copy_allowed: bool,
    ) -> Result<(), u32> {
        if src_raw.trim().is_empty() || dst_raw.trim().is_empty() {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let vfs = self.vfs().ok_or(ERROR_ACCESS_DENIED)?;
        let (_, src_host) = resolve_guest_in_vfs(&vfs, src_raw).map_err(|_| ERROR_ACCESS_DENIED)?;
        let (_, dst_host) = resolve_guest_in_vfs(&vfs, dst_raw).map_err(|_| ERROR_ACCESS_DENIED)?;
        if !src_host.exists() {
            return Err(ERROR_FILE_NOT_FOUND);
        }
        if !dst_host.parent().is_some_and(Path::exists) {
            return Err(ERROR_PATH_NOT_FOUND);
        }
        if dst_host.exists() && !replace_existing {
            return Err(ERROR_ALREADY_EXISTS);
        }
        if let Err(err) = fs::rename(&src_host, &dst_host) {
            if copy_allowed
                && src_host.is_file()
                && fs::copy(&src_host, &dst_host).is_ok()
                && fs::remove_file(&src_host).is_ok()
            {
                return Ok(());
            }
            return Err(io_err_to_win32(&err));
        }
        Ok(())
    }

    /// `ReplaceFileW` atomically replacing an existing VFS file and optionally writing a backup.
    ///
    /// # Safety
    /// Caller must provide valid NUL-terminated UTF-16LE pointers for required paths.
    pub unsafe fn replace_file_w(
        &self,
        lp_replaced_file_name: *const u16,
        lp_replacement_file_name: *const u16,
        lp_backup_file_name: *const u16,
        dw_replace_flags: u32,
        lp_exclude: *mut c_void,
        lp_reserved: *mut c_void,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "ReplaceFileW", HleCallDisposition::Handled);
        if (dw_replace_flags & !REPLACEFILE_VALID_MASK) != 0
            || !lp_exclude.is_null()
            || !lp_reserved.is_null()
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(replaced_raw) = (unsafe { read_wstr_bounded(lp_replaced_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Some(replacement_raw) = (unsafe { read_wstr_bounded(lp_replacement_file_name, 1024) })
        else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let backup_raw = if lp_backup_file_name.is_null() {
            None
        } else {
            let Some(b) = (unsafe { read_wstr_bounded(lp_backup_file_name, 1024) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if b.trim().is_empty() {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            Some(b)
        };
        if replaced_raw.trim().is_empty() || replacement_raw.trim().is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, replaced_host)) = resolve_guest_in_vfs(&vfs, &replaced_raw) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, replacement_host)) = resolve_guest_in_vfs(&vfs, &replacement_raw) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let backup_host = match backup_raw {
            Some(ref b) => match resolve_guest_in_vfs(&vfs, b) {
                Ok((_, h)) => Some(h),
                Err(()) => {
                    self.set_last_error(ERROR_ACCESS_DENIED);
                    return 0;
                }
            },
            None => None,
        };

        let Ok(replaced_meta) = fs::metadata(&replaced_host) else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };
        let Ok(replacement_meta) = fs::metadata(&replacement_host) else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };
        if replaced_meta.is_dir() || replacement_meta.is_dir() {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }

        if let Some(ref b_host) = backup_host {
            if !b_host.parent().is_some_and(Path::exists) {
                self.set_last_error(ERROR_PATH_NOT_FOUND);
                return 0;
            }
            if let Err(err) = fs::copy(&replaced_host, b_host) {
                self.set_last_error(io_err_to_win32(&err));
                return 0;
            }
        }

        if let Err(err) = fs::rename(&replacement_host, &replaced_host) {
            if fs::copy(&replacement_host, &replaced_host).is_ok()
                && fs::remove_file(&replacement_host).is_ok()
            {
                self.set_last_error(ERROR_SUCCESS);
                return 1;
            }
            self.set_last_error(io_err_to_win32(&err));
            return 0;
        }
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `CreateSymbolicLinkW` creating a sandbox-contained symlink inside mounted `VfsRouter` roots.
    ///
    /// # Safety
    /// Caller must provide valid NUL-terminated UTF-16LE pointers.
    pub unsafe fn create_symbolic_link_w(
        &self,
        lp_symlink_file_name: *const u16,
        lp_target_file_name: *const u16,
        dw_flags: u32,
    ) -> u8 {
        self.record_call(
            KERNEL32_DLL,
            "CreateSymbolicLinkW",
            HleCallDisposition::Handled,
        );
        if (dw_flags & !SYMBOLIC_LINK_VALID_MASK) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(link_raw) = (unsafe { read_wstr_bounded(lp_symlink_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Some(target_raw) = (unsafe { read_wstr_bounded(lp_target_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if link_raw.trim().is_empty() || target_raw.trim().is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((mount_root, link_host)) = resolve_guest_in_vfs(&vfs, &link_raw) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };

        let target_for_os =
            match validate_symlink_target(&vfs, &mount_root, &link_host, &target_raw) {
                Ok(p) => p,
                Err(code) => {
                    self.set_last_error(code);
                    return 0;
                }
            };

        if fs::symlink_metadata(&link_host).is_ok() {
            self.set_last_error(ERROR_ALREADY_EXISTS);
            return 0;
        }
        if !link_host.parent().is_some_and(Path::exists) {
            self.set_last_error(ERROR_PATH_NOT_FOUND);
            return 0;
        }

        #[cfg(unix)]
        let res = std::os::unix::fs::symlink(&target_for_os, &link_host);
        #[cfg(windows)]
        let res = if (dw_flags & SYMBOLIC_LINK_FLAG_DIRECTORY) != 0 {
            std::os::windows::fs::symlink_dir(&target_for_os, &link_host)
        } else {
            std::os::windows::fs::symlink_file(&target_for_os, &link_host)
        };

        match res {
            Ok(()) => {
                self.set_last_error(ERROR_SUCCESS);
                1
            }
            Err(err) => {
                self.set_last_error(io_err_to_win32(&err));
                0
            }
        }
    }

    /// `GetTempFileNameA` generating (and optionally creating) a unique file inside a VFS directory.
    ///
    /// # Safety
    /// Caller must provide valid guest string pointers and a `MAX_PATH` (260-byte) output buffer.
    pub unsafe fn get_temp_file_name_a(
        &self,
        lp_path_name: *const u8,
        lp_prefix_string: *const u8,
        u_unique: u32,
        lp_temp_file_name: *mut u8,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetTempFileNameA",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_path_name)
            || !is_valid_guest_ptr(lp_prefix_string)
            || !is_valid_guest_mut_ptr(lp_temp_file_name)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(dir_raw) = (unsafe { read_cstr_bounded(lp_path_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Some(prefix_raw) = (unsafe { read_cstr_bounded(lp_prefix_string, 64) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let dir_trimmed = dir_raw.trim();
        if dir_trimmed.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let lookup_dir = if dir_trimmed == "." {
            "T:\\"
        } else {
            dir_trimmed
        };
        let Ok((_, host_dir)) = resolve_guest_in_vfs(&vfs, lookup_dir) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        if !host_dir.is_dir() {
            self.set_last_error(if host_dir.exists() {
                ERROR_DIRECTORY
            } else {
                ERROR_PATH_NOT_FOUND
            });
            return 0;
        }

        let prefix: String = prefix_raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .take(3)
            .collect();
        let prefix = if prefix.is_empty() {
            "tmp".to_owned()
        } else {
            prefix
        };

        let sep = if dir_trimmed.contains('/') && !dir_trimmed.contains('\\') {
            '/'
        } else {
            '\\'
        };
        let dir_base = dir_trimmed.trim_end_matches(['\\', '/']);
        let fixed_id = u_unique & 0xFFFF;

        if fixed_id != 0 {
            let file_name = format!("{prefix}{fixed_id:04X}.TMP");
            let formatted = format!("{dir_base}{sep}{file_name}");
            if formatted.len() >= MAX_PATH_BYTES {
                self.set_last_error(ERROR_BUFFER_OVERFLOW);
                return 0;
            }
            // SAFETY: `lp_temp_file_name` is a validated `MAX_PATH` output buffer.
            unsafe { write_cstr_exact(lp_temp_file_name, &formatted) };
            self.set_last_error(ERROR_SUCCESS);
            return fixed_id;
        }

        for _ in 0..65535 {
            let seq = (self.next_temp_seq.fetch_add(1, Ordering::Relaxed) % 0xFFFF) + 1;
            let file_name = format!("{prefix}{seq:04X}.TMP");
            let formatted = format!("{dir_base}{sep}{file_name}");
            if formatted.len() >= MAX_PATH_BYTES {
                self.set_last_error(ERROR_BUFFER_OVERFLOW);
                return 0;
            }
            let host_file = host_dir.join(&file_name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&host_file)
            {
                Ok(_) => {
                    // SAFETY: `lp_temp_file_name` is a validated `MAX_PATH` output buffer.
                    unsafe { write_cstr_exact(lp_temp_file_name, &formatted) };
                    self.set_last_error(ERROR_SUCCESS);
                    return seq;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    self.set_last_error(io_err_to_win32(&err));
                    return 0;
                }
            }
        }
        self.set_last_error(ERROR_FILE_EXISTS);
        0
    }

    /// `SearchPathW` searching sandboxed VFS paths for a file and optionally returning `lp_file_part`.
    ///
    /// # Safety
    /// Caller must provide valid guest string pointers and writable `lp_buffer` when `n_buffer_length > 0`.
    pub unsafe fn search_path_w(
        &self,
        lp_path: *const u16,
        lp_file_name: *const u16,
        lp_extension: *const u16,
        n_buffer_length: u32,
        lp_buffer: *mut u16,
        lp_file_part: *mut *mut u16,
    ) -> u32 {
        self.record_call(KERNEL32_DLL, "SearchPathW", HleCallDisposition::Handled);
        if (n_buffer_length > 0 && !is_valid_guest_mut_ptr(lp_buffer))
            || (!lp_buffer.is_null() && !is_valid_guest_mut_ptr(lp_buffer))
            || (!lp_file_part.is_null() && !is_valid_guest_mut_ptr(lp_file_part))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(file_raw) = (unsafe { read_wstr_bounded(lp_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let file_trimmed = file_raw.trim();
        if file_trimmed.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let ext = if lp_extension.is_null() {
            None
        } else {
            let Some(e) = (unsafe { read_wstr_bounded(lp_extension, 128) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if !e.is_empty() && !e.starts_with('.') {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            (!e.is_empty()).then_some(e)
        };
        let search_dirs = if lp_path.is_null() {
            None
        } else {
            let Some(p) = (unsafe { read_wstr_bounded(lp_path, 4096) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            Some(p)
        };

        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };

        let leaf = file_trimmed
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(file_trimmed);
        let candidate_name = if !leaf.contains('.') {
            if let Some(ref e) = ext {
                format!("{file_trimmed}{e}")
            } else {
                file_trimmed.to_owned()
            }
        } else {
            file_trimmed.to_owned()
        };

        let found_guest: Option<String> =
            if file_trimmed.contains(['\\', '/']) || file_trimmed.contains(':') {
                resolve_guest_in_vfs(&vfs, &candidate_name)
                    .ok()
                    .filter(|(_, host)| host.is_file())
                    .map(|_| normalize_guest_win32_path(&candidate_name))
            } else {
                let dirs: Vec<String> = if let Some(ref raw_list) = search_dirs {
                    raw_list
                        .split(';')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect()
                } else {
                    let mut defaults = Vec::new();
                    if let Some(exe_dir) = active_hooks().and_then(|hk| (hk.search_exe_dir)()) {
                        defaults.push(exe_dir);
                    }
                    defaults.push("T:\\".to_owned());
                    defaults.push("C:\\Windows\\System32".to_owned());
                    defaults.push("C:\\Windows".to_owned());
                    defaults
                };
                let mut matched = None;
                for dir in dirs {
                    if let Ok((_, dir_host)) = resolve_guest_in_vfs(&vfs, &dir) {
                        if dir_host.join(&candidate_name).is_file() {
                            let sep = if dir.ends_with(['\\', '/']) { "" } else { "\\" };
                            matched = Some(normalize_guest_win32_path(&format!(
                                "{dir}{sep}{candidate_name}"
                            )));
                            break;
                        }
                    }
                }
                matched
            };

        let Some(found) = found_guest else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };

        let units: Vec<u16> = found.encode_utf16().collect();
        let len_no_nul = units.len();
        if n_buffer_length == 0 || lp_buffer.is_null() || (n_buffer_length as usize) <= len_no_nul {
            self.set_last_error(ERROR_SUCCESS);
            return (len_no_nul + 1) as u32;
        }
        // SAFETY: `lp_buffer` has at least `len_no_nul + 1` writable `u16` elements.
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, len_no_nul);
            *lp_buffer.add(len_no_nul) = 0;
        }
        if !lp_file_part.is_null() {
            let file_idx = units
                .iter()
                .rposition(|&c| c == b'\\' as u16 || c == b'/' as u16)
                .map_or(0, |i| i + 1);
            // SAFETY: `lp_file_part` is a validated writable pointer and `file_idx <= len_no_nul`.
            unsafe { ptr::write_unaligned(lp_file_part, lp_buffer.add(file_idx)) };
        }
        self.set_last_error(ERROR_SUCCESS);
        len_no_nul as u32
    }

    // ---- 3. NLS Locale & Geo APIs ----

    /// `GetLocaleInfoW` querying deterministic sandboxed NLS locale fields.
    ///
    /// # Safety
    /// Caller must provide a valid writable buffer when `cch_data > 0`.
    pub unsafe fn get_locale_info_w(
        &self,
        locale: u32,
        lc_type: u32,
        lp_lc_data: *mut u16,
        cch_data: i32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "GetLocaleInfoW", HleCallDisposition::Handled);
        if cch_data < 0 || (cch_data > 0 && !is_valid_guest_mut_ptr(lp_lc_data)) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(spec) = lookup_locale_by_lcid(locale, true) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let base_type = lc_type & LOCALE_TYPE_MASK;
        if (lc_type & LOCALE_RETURN_NUMBER) != 0 {
            let Some(val) = locale_number_value(spec, base_type) else {
                self.set_last_error(ERROR_INVALID_FLAGS);
                return 0;
            };
            if cch_data == 0 {
                self.set_last_error(ERROR_SUCCESS);
                return 2;
            }
            if cch_data < 2 {
                self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: `lp_lc_data` holds at least 2 `u16` units (4 bytes).
            unsafe { ptr::write_unaligned(lp_lc_data.cast::<u32>(), val) };
            self.set_last_error(ERROR_SUCCESS);
            return 2;
        }

        let Some(text) = locale_string_value(spec, base_type) else {
            self.set_last_error(ERROR_INVALID_FLAGS);
            return 0;
        };
        // SAFETY: `lp_lc_data` is checked against `cch_data`.
        match unsafe { write_wide_nul_query(&text, lp_lc_data, cch_data) } {
            Ok(n) => {
                self.set_last_error(ERROR_SUCCESS);
                n
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    /// `LCIDToLocaleName` converting a Win32 `LCID` into its BCP-47 locale name.
    ///
    /// # Safety
    /// Caller must provide a valid writable buffer when `cch_name > 0`.
    pub unsafe fn lcid_to_locale_name(
        &self,
        locale: u32,
        lp_name: *mut u16,
        cch_name: i32,
        dw_flags: u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "LCIDToLocaleName",
            HleCallDisposition::Handled,
        );
        if (dw_flags & !LOCALE_ALLOW_NEUTRAL_NAMES) != 0
            || cch_name < 0
            || (cch_name > 0 && !is_valid_guest_mut_ptr(lp_name))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let allow_neutral = (dw_flags & LOCALE_ALLOW_NEUTRAL_NAMES) != 0;
        let Some(spec) = lookup_locale_by_lcid(locale, allow_neutral) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `lp_name` is checked against `cch_name`.
        match unsafe { write_wide_nul_query(spec.tag, lp_name, cch_name) } {
            Ok(n) => {
                self.set_last_error(ERROR_SUCCESS);
                n
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    /// `LocaleNameToLCID` converting a BCP-47 locale tag into a Win32 `LCID`.
    ///
    /// # Safety
    /// If non-null, `lp_name` must point to a valid NUL-terminated UTF-16LE string.
    pub unsafe fn locale_name_to_lcid(&self, lp_name: *const u16, dw_flags: u32) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "LocaleNameToLCID",
            HleCallDisposition::Handled,
        );
        if (dw_flags & !LOCALE_ALLOW_NEUTRAL_NAMES) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if lp_name.is_null() {
            self.set_last_error(ERROR_SUCCESS);
            return 0x0409;
        }
        let Some(tag) = (unsafe { read_wstr_bounded(lp_name, 128) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if tag.is_empty() {
            self.set_last_error(ERROR_SUCCESS);
            return LOCALE_INVARIANT;
        }
        if tag.eq_ignore_ascii_case("!x-sys-default-locale") {
            self.set_last_error(ERROR_SUCCESS);
            return LOCALE_SYSTEM_DEFAULT;
        }
        let allow_neutral = (dw_flags & LOCALE_ALLOW_NEUTRAL_NAMES) != 0;
        if let Some(spec) = LOCALE_TABLE
            .iter()
            .find(|s| !s.tag.is_empty() && s.tag.eq_ignore_ascii_case(&tag))
        {
            if spec.is_neutral && !allow_neutral {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            self.set_last_error(ERROR_SUCCESS);
            return spec.lcid;
        }
        if !is_valid_bcp47_tag(&tag) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !tag.contains('-') && !allow_neutral {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.set_last_error(ERROR_SUCCESS);
        LOCALE_CUSTOM_UNSPECIFIED
    }

    /// `GetUserGeoID` returning the deterministic sandboxed geographical ID (zero host leak).
    pub fn get_user_geo_id(&self, geo_class: u32) -> i32 {
        self.record_call(KERNEL32_DLL, "GetUserGeoID", HleCallDisposition::Handled);
        match geo_class {
            GEOCLASS_NATION | GEOCLASS_ALL => {
                self.set_last_error(ERROR_SUCCESS);
                DEFAULT_GEO_NATION_US
            }
            GEOCLASS_REGION => {
                self.set_last_error(ERROR_SUCCESS);
                DEFAULT_GEO_REGION_NORTHERN_AMERICA
            }
            _ => {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                GEOID_NOT_AVAILABLE
            }
        }
    }

    /// `GetGeoInfoW` returning deterministic geographical metadata for known `GEOID`s.
    ///
    /// # Safety
    /// Caller must provide a valid writable buffer when `cch_data > 0`.
    pub unsafe fn get_geo_info_w(
        &self,
        location: i32,
        geo_type: u32,
        lp_geo_data: *mut u16,
        cch_data: i32,
        _lang_id: u16,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "GetGeoInfoW", HleCallDisposition::Handled);
        if location == GEOID_NOT_AVAILABLE
            || cch_data < 0
            || (cch_data > 0 && !is_valid_guest_mut_ptr(lp_geo_data))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(val) = lookup_geo_field(location, geo_type) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `lp_geo_data` is checked against `cch_data`.
        match unsafe { write_wide_nul_query(&val, lp_geo_data, cch_data) } {
            Ok(n) => {
                self.set_last_error(ERROR_SUCCESS);
                n
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    // ---- 4. PSAPI / Process / Thread / Performance APIs ----

    fn resolve_module_path(&self, h_module: *mut c_void) -> Option<String> {
        if let Some(hooks) = active_hooks() {
            return (hooks.module_file_name)(h_module);
        }
        let mods = self
            .test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if h_module.is_null() {
            mods.get(&STANDALONE_DEFAULT_MODULE)
                .map(|m| m.guest_path.clone())
                .or_else(|| Some("T:\\guest.exe".to_owned()))
        } else {
            mods.get(&(h_module as usize)).map(|m| m.guest_path.clone())
        }
    }

    /// `K32GetModuleFileNameExA` retrieving a guest module path as truncated ANSI.
    ///
    /// # Safety
    /// Caller must pass a writable guest buffer of at least `n_size` bytes.
    pub unsafe fn k32_get_module_file_name_ex_a(
        &self,
        h_process: *mut c_void,
        h_module: *mut c_void,
        lp_filename: *mut u8,
        n_size: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "K32GetModuleFileNameExA",
            HleCallDisposition::Handled,
        );
        if !self.is_valid_process_handle(h_process) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if n_size == 0 {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        if !is_valid_guest_mut_ptr(lp_filename) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(path) = self.resolve_module_path(h_module) else {
            self.set_last_error(ERROR_MOD_NOT_FOUND);
            return 0;
        };
        // SAFETY: `lp_filename` is valid for `n_size` bytes.
        let (written, truncated) =
            unsafe { write_cstr_truncated(lp_filename, n_size as usize, &path) };
        self.set_last_error(if truncated {
            ERROR_INSUFFICIENT_BUFFER
        } else {
            ERROR_SUCCESS
        });
        written
    }

    /// `K32GetModuleFileNameExW` retrieving a guest module path as truncated UTF-16LE.
    ///
    /// # Safety
    /// Caller must pass a writable guest buffer of at least `n_size` `u16` elements.
    pub unsafe fn k32_get_module_file_name_ex_w(
        &self,
        h_process: *mut c_void,
        h_module: *mut c_void,
        lp_filename: *mut u16,
        n_size: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "K32GetModuleFileNameExW",
            HleCallDisposition::Handled,
        );
        if !self.is_valid_process_handle(h_process) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if n_size == 0 {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        if !is_valid_guest_mut_ptr(lp_filename) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(path) = self.resolve_module_path(h_module) else {
            self.set_last_error(ERROR_MOD_NOT_FOUND);
            return 0;
        };
        // SAFETY: `lp_filename` is valid for `n_size` `u16` elements.
        let (written, truncated) =
            unsafe { write_wstr_truncated(lp_filename, n_size as usize, &path) };
        self.set_last_error(if truncated {
            ERROR_INSUFFICIENT_BUFFER
        } else {
            ERROR_SUCCESS
        });
        written
    }

    /// `K32GetModuleInformation` populating Win64 `MODULEINFO`.
    ///
    /// # Safety
    /// `lpmodinfo` must point to at least `cb` writable bytes.
    pub unsafe fn k32_get_module_information(
        &self,
        h_process: *mut c_void,
        h_module: *mut c_void,
        lpmodinfo: *mut ModuleInfo,
        cb: u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "K32GetModuleInformation",
            HleCallDisposition::Handled,
        );
        if !self.is_valid_process_handle(h_process) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !is_valid_guest_mut_ptr(lpmodinfo) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if (cb as usize) < std::mem::size_of::<ModuleInfo>() {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        let info = if let Some(hooks) = active_hooks() {
            (hooks.module_info)(h_module)
        } else {
            let mods = self
                .test_modules
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if h_module.is_null() {
                mods.get(&STANDALONE_DEFAULT_MODULE)
                    .map(|m| (STANDALONE_DEFAULT_MODULE, m.size_of_image, m.entry_point))
                    .or(Some((
                        STANDALONE_DEFAULT_MODULE,
                        STANDALONE_DEFAULT_IMAGE_SIZE,
                        STANDALONE_DEFAULT_ENTRY,
                    )))
            } else {
                mods.get(&(h_module as usize))
                    .map(|m| (h_module as usize, m.size_of_image, m.entry_point))
            }
        };
        let Some((base, size, entry)) = info else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        let out = ModuleInfo {
            lp_base_of_dll: base as *mut c_void,
            size_of_image: size,
            entry_point: entry as *mut c_void,
        };
        // SAFETY: `lpmodinfo` has at least `size_of::<ModuleInfo>()` writable bytes.
        unsafe { ptr::write_unaligned(lpmodinfo, out) };
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `K32GetPerformanceInfo` writing deterministic sandboxed `PERFORMANCE_INFORMATION`.
    ///
    /// # Safety
    /// `p_performance_information` must point to at least `cb` writable bytes.
    pub unsafe fn k32_get_performance_info(
        &self,
        p_performance_information: *mut PerformanceInformation,
        cb: u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "K32GetPerformanceInfo",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_mut_ptr(p_performance_information) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let min_cb = std::mem::size_of::<PerformanceInformation>() as u32;
        if cb < min_cb {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        let (handles, threads) =
            active_hooks().map_or((64, 1), |hk| (hk.process_handle_thread_counts)());
        let commit_total = (TOTAL_PAGE_FILE_BYTES - AVAIL_PAGE_FILE_BYTES) / VIRTUAL_PAGE_SIZE;
        let info = PerformanceInformation {
            cb: min_cb,
            commit_total,
            commit_limit: TOTAL_PAGE_FILE_BYTES / VIRTUAL_PAGE_SIZE,
            commit_peak: commit_total,
            physical_total: TOTAL_PHYS_RAM_BYTES / VIRTUAL_PAGE_SIZE,
            physical_available: AVAIL_PHYS_RAM_BYTES / VIRTUAL_PAGE_SIZE,
            system_cache: (2 * 1024 * 1024 * 1024) / VIRTUAL_PAGE_SIZE,
            kernel_total: 131_072,
            kernel_paged: 98_304,
            kernel_nonpaged: 32_768,
            page_size: VIRTUAL_PAGE_SIZE,
            handle_count: handles.max(1),
            process_count: 1,
            thread_count: threads.max(1),
        };
        // SAFETY: `p_performance_information` has at least `size_of::<PerformanceInformation>()` writable bytes.
        unsafe { ptr::write_unaligned(p_performance_information, info) };
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `QueryFullProcessImageNameW` retrieving the Win32 or NT device image path for a process handle.
    ///
    /// # Safety
    /// `lp_exe_name` and `lpdw_size` must point to valid writable guest buffers.
    pub unsafe fn query_full_process_image_name_w(
        &self,
        h_process: *mut c_void,
        dw_flags: u32,
        lp_exe_name: *mut u16,
        lpdw_size: *mut u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "QueryFullProcessImageNameW",
            HleCallDisposition::Handled,
        );
        if !self.is_valid_process_handle(h_process) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if (dw_flags & !PROCESS_NAME_NATIVE) != 0
            || !is_valid_guest_mut_ptr(lpdw_size)
            || !is_valid_guest_mut_ptr(lp_exe_name)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(raw_path) = self.resolve_module_path(ptr::null_mut()) else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };
        let path = if (dw_flags & PROCESS_NAME_NATIVE) != 0 {
            guest_path_to_nt_device_path(&raw_path)
        } else {
            raw_path
        };
        let units: Vec<u16> = path.encode_utf16().collect();
        // SAFETY: `lpdw_size` was validated above.
        let cap = unsafe { ptr::read_unaligned(lpdw_size) } as usize;
        if cap <= units.len() {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: `lp_exe_name` holds at least `cap > units.len()` writable `u16` elements.
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), lp_exe_name, units.len());
            *lp_exe_name.add(units.len()) = 0;
            ptr::write_unaligned(lpdw_size, units.len() as u32);
        }
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `GetProcessTimes` returning deterministic sandboxed process creation and CPU times.
    ///
    /// # Safety
    /// All four `LPFILETIME` pointers must point to writable 8-byte `FILETIME` values.
    pub unsafe fn get_process_times(
        &self,
        h_process: *mut c_void,
        lp_creation_time: *mut FileTime,
        lp_exit_time: *mut FileTime,
        lp_kernel_time: *mut FileTime,
        lp_user_time: *mut FileTime,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "GetProcessTimes", HleCallDisposition::Handled);
        if !self.is_valid_process_handle(h_process) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !valid_four_filetimes(lp_creation_time, lp_exit_time, lp_kernel_time, lp_user_time) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: All four `FileTime` pointers were validated above.
        unsafe {
            write_sandbox_times(
                self.started_at,
                self.started_filetime,
                0,
                lp_creation_time,
                lp_exit_time,
                lp_kernel_time,
                lp_user_time,
            );
        }
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `GetThreadTimes` returning deterministic sandboxed thread creation and CPU times.
    ///
    /// # Safety
    /// All four `LPFILETIME` pointers must point to writable 8-byte `FILETIME` values.
    pub unsafe fn get_thread_times(
        &self,
        h_thread: *mut c_void,
        lp_creation_time: *mut FileTime,
        lp_exit_time: *mut FileTime,
        lp_kernel_time: *mut FileTime,
        lp_user_time: *mut FileTime,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "GetThreadTimes", HleCallDisposition::Handled);
        let h = h_thread as usize as u64;
        if h_thread.is_null() || h == u64::MAX {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let is_current_pseudo = h == ((!1usize) as u64);
        let tracked = if is_current_pseudo {
            Some((self.started_at, self.started_filetime, 0u64))
        } else if let Some(entry) = self
            .test_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
        {
            Some((
                entry.created_at,
                entry.created_filetime,
                entry.exit_filetime,
            ))
        } else if active_hooks().is_some_and(|hk| (hk.is_known_thread_handle)(h))
            || self
                .threading()
                .is_some_and(|th| th.thread_win_tid(h).is_some())
        {
            Some((self.started_at, self.started_filetime, 0u64))
        } else {
            None
        };
        let Some((created_at, created_ft, exit_ft)) = tracked else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        if !valid_four_filetimes(lp_creation_time, lp_exit_time, lp_kernel_time, lp_user_time) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: All four `FileTime` pointers were validated above.
        unsafe {
            write_sandbox_times(
                created_at,
                created_ft,
                exit_ft,
                lp_creation_time,
                lp_exit_time,
                lp_kernel_time,
                lp_user_time,
            );
        }
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `SetPriorityClass` recording the sandboxed process priority class without altering the host OS process.
    pub fn set_priority_class(&self, h_process: *mut c_void, dw_priority_class: u32) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SetPriorityClass",
            HleCallDisposition::Handled,
        );
        if !self.is_valid_process_handle(h_process) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !matches!(
            dw_priority_class,
            NORMAL_PRIORITY_CLASS
                | IDLE_PRIORITY_CLASS
                | HIGH_PRIORITY_CLASS
                | REALTIME_PRIORITY_CLASS
                | BELOW_NORMAL_PRIORITY_CLASS
                | ABOVE_NORMAL_PRIORITY_CLASS
                | PROCESS_MODE_BACKGROUND_BEGIN
                | PROCESS_MODE_BACKGROUND_END
        ) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.process_priority_class
            .store(dw_priority_class, Ordering::Release);
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `TerminateThread` marking a tracked thread handle terminated with `dw_exit_code` (or exiting the active guest thread).
    pub fn terminate_thread(&self, h_thread: *mut c_void, dw_exit_code: u32) -> i32 {
        self.record_call(KERNEL32_DLL, "TerminateThread", HleCallDisposition::Handled);
        let h = h_thread as usize as u64;
        if h_thread.is_null() || h == u64::MAX {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if let Some(hooks) = active_hooks() {
            match (hooks.terminate_thread)(h, dw_exit_code) {
                Ok(true) => {
                    self.set_last_error(ERROR_SUCCESS);
                    return 1;
                }
                Ok(false) => {}
                Err(code) => {
                    self.set_last_error(code);
                    return 0;
                }
            }
        }
        if h == ((!1usize) as u64) {
            *self
                .pseudo_thread_terminated_code
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(dw_exit_code);
            self.set_last_error(ERROR_SUCCESS);
            return 1;
        }
        let mut threads = self
            .test_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = threads.get_mut(&h) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        entry.exited = true;
        entry.exit_code = dw_exit_code;
        entry.exit_filetime = current_utc_filetime_100ns();
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    unsafe fn complete_overlapped_struct(
        &self,
        handle: u64,
        overlapped: *mut c_void,
        status: u64,
        bytes: u32,
    ) {
        if let Some(hooks) = active_hooks() {
            (hooks.complete_overlapped)(handle, overlapped, status, bytes);
            return;
        }
        let ov_u64 = overlapped.cast::<u64>();
        // SAFETY: `overlapped` points to a 32-byte Win64 `OVERLAPPED` structure.
        unsafe {
            ptr::write_unaligned(ov_u64, status);
            ptr::write_unaligned(ov_u64.add(1), u64::from(bytes));
            let h_ev = ptr::read_unaligned(ov_u64.add(3)) & !1u64;
            if h_ev != 0 {
                if let Some(th) = self.threading() {
                    let rec = &self.fallback_recorder;
                    let _ = th.set_event(h_ev, rec);
                }
            }
        }
    }
}

// ---- Pure-Rust Helpers ----

#[must_use]
pub fn strip_dos_device_prefix(raw: &str) -> &str {
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return rest;
        }
    } else if let Some(rest) = raw.strip_prefix(r"\??\") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return rest;
        }
    }
    raw
}

fn resolve_guest_in_vfs(vfs: &VfsRouter, raw: &str) -> Result<(PathBuf, PathBuf), ()> {
    let stripped = strip_dos_device_prefix(raw.trim());
    vfs.resolve_guest_path(stripped).map_err(|_| ())
}

fn validate_symlink_target(
    vfs: &VfsRouter,
    mount_root: &Path,
    link_host: &Path,
    target_raw: &str,
) -> Result<PathBuf, u32> {
    let trimmed = target_raw.trim();
    if trimmed.contains('\0') {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
        return Err(ERROR_ACCESS_DENIED);
    }
    let norm = trimmed.replace('\\', "/");
    let looks_drive_abs =
        norm.len() >= 2 && norm.as_bytes()[0].is_ascii_alphabetic() && norm.as_bytes()[1] == b':';
    if looks_drive_abs || norm.starts_with('/') {
        let Ok((_, target_host)) = resolve_guest_in_vfs(vfs, trimmed) else {
            return Err(ERROR_ACCESS_DENIED);
        };
        return Ok(target_host);
    }
    let base_dir = link_host.parent().unwrap_or(mount_root);
    let mut depth = base_dir
        .strip_prefix(mount_root)
        .map_err(|_| ERROR_ACCESS_DENIED)?
        .components()
        .count();
    for comp in Path::new(&norm).components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if depth == 0 {
                    return Err(ERROR_ACCESS_DENIED);
                }
                depth -= 1;
            }
            Component::Normal(_) => depth += 1,
            Component::RootDir | Component::Prefix(_) => return Err(ERROR_ACCESS_DENIED),
        }
    }
    Ok(PathBuf::from(norm))
}

#[must_use]
pub fn normalize_guest_win32_path(raw: &str) -> String {
    let slash = raw.replace('/', "\\");
    let mut out = String::with_capacity(slash.len());
    let mut prev_sep = false;
    for (idx, ch) in slash.chars().enumerate() {
        if ch == '\\' {
            if prev_sep && idx > 1 {
                continue;
            }
            prev_sep = true;
            out.push('\\');
        } else {
            prev_sep = false;
            out.push(ch);
        }
    }
    out
}

fn io_err_to_win32(err: &std::io::Error) -> u32 {
    if let Some(raw) = err.raw_os_error() {
        if raw as u32 == ERROR_PRIVILEGE_NOT_HELD {
            return ERROR_PRIVILEGE_NOT_HELD;
        }
    }
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        _ => ERROR_INVALID_PARAMETER,
    }
}

unsafe fn invoke_copy_progress(
    routine: *const c_void,
    total_size: i64,
    transferred: i64,
    lp_data: *mut c_void,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    type ProgressFn = unsafe extern "win64" fn(
        i64,
        i64,
        i64,
        i64,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type ProgressFn = unsafe extern "system" fn(
        i64,
        i64,
        i64,
        i64,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> u32;

    // SAFETY: `routine` is a guest-supplied `LPPROGRESS_ROUTINE` pointer validated by caller.
    let func: ProgressFn = unsafe { std::mem::transmute(routine as usize) };
    // SAFETY: Win64 ABI arguments match `CopyProgressRoutine`.
    unsafe {
        func(
            total_size,
            transferred,
            total_size,
            transferred,
            1,
            CALLBACK_CHUNK_FINISHED,
            usize::MAX as *mut c_void,
            usize::MAX as *mut c_void,
            lp_data,
        )
    }
}

unsafe fn write_cstr_exact(dst: *mut u8, text: &str) {
    let bytes = text.as_bytes();
    // SAFETY: Caller verified `dst` has capacity for `bytes.len() + 1` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        *dst.add(bytes.len()) = 0;
    }
}

unsafe fn write_cstr_truncated(dst: *mut u8, cap: usize, text: &str) -> (u32, bool) {
    if cap == 0 {
        return (0, true);
    }
    let bytes = text.as_bytes();
    let max_copy = cap - 1;
    let truncated = bytes.len() > max_copy;
    let n = bytes.len().min(max_copy);
    // SAFETY: `dst` has `cap` writable bytes.
    unsafe {
        if n > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, n);
        }
        *dst.add(n) = 0;
    }
    (n as u32, truncated)
}

unsafe fn write_wstr_truncated(dst: *mut u16, cap: usize, text: &str) -> (u32, bool) {
    if cap == 0 {
        return (0, true);
    }
    let units: Vec<u16> = text.encode_utf16().collect();
    let max_copy = cap - 1;
    let truncated = units.len() > max_copy;
    let n = units.len().min(max_copy);
    // SAFETY: `dst` has `cap` writable `u16` elements.
    unsafe {
        if n > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), dst, n);
        }
        *dst.add(n) = 0;
    }
    (n as u32, truncated)
}

unsafe fn write_wide_nul_query(text: &str, buf: *mut u16, cch: i32) -> Result<i32, u32> {
    let units: Vec<u16> = text.encode_utf16().collect();
    let needed_with_nul = (units.len() + 1) as i32;
    if cch == 0 {
        return Ok(needed_with_nul);
    }
    if cch < needed_with_nul {
        return Err(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: `buf` holds at least `needed_with_nul` writable `u16` elements.
    unsafe {
        if !units.is_empty() {
            ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        }
        *buf.add(units.len()) = 0;
    }
    Ok(needed_with_nul)
}

#[must_use]
pub fn guest_path_to_nt_device_path(guest_path: &str) -> String {
    let trimmed = strip_dos_device_prefix(guest_path.trim());
    let win_slashes = trimmed.replace('/', "\\");
    let bytes = win_slashes.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let vol = match bytes[0].to_ascii_uppercase() {
            b'C' => r"\Device\HarddiskVolume1",
            b'D' => r"\Device\HarddiskVolume2",
            b'T' => r"\Device\HarddiskVolume3",
            _ => r"\Device\HarddiskVolume4",
        };
        let rest = &win_slashes[2..];
        if rest.starts_with('\\') {
            format!("{vol}{rest}")
        } else {
            format!("{vol}\\{rest}")
        }
    } else {
        format!(
            r"\Device\HarddiskVolume3\{}",
            win_slashes.trim_start_matches('\\')
        )
    }
}

fn current_utc_filetime_100ns() -> u64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = dur
        .as_secs()
        .saturating_mul(TICKS_PER_SECOND)
        .saturating_add(u64::from(dur.subsec_nanos() / 100));
    WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add(ticks)
}

fn valid_four_filetimes(
    a: *mut FileTime,
    b: *mut FileTime,
    c: *mut FileTime,
    d: *mut FileTime,
) -> bool {
    is_valid_guest_mut_ptr(a)
        && is_valid_guest_mut_ptr(b)
        && is_valid_guest_mut_ptr(c)
        && is_valid_guest_mut_ptr(d)
}

unsafe fn write_sandbox_times(
    started_at: Instant,
    created_ft: u64,
    exit_ft: u64,
    lp_creation: *mut FileTime,
    lp_exit: *mut FileTime,
    lp_kernel: *mut FileTime,
    lp_user: *mut FileTime,
) {
    let elapsed_100ns = u64::try_from(started_at.elapsed().as_nanos() / 100).unwrap_or(u64::MAX);
    let kernel_ticks = (elapsed_100ns / 5).max(1);
    let user_ticks = elapsed_100ns.saturating_sub(kernel_ticks).max(1);
    // SAFETY: Caller validated all four `FileTime` pointers.
    unsafe {
        ptr::write_unaligned(lp_creation, FileTime::from_u64(created_ft));
        ptr::write_unaligned(lp_exit, FileTime::from_u64(exit_ft));
        ptr::write_unaligned(lp_kernel, FileTime::from_u64(kernel_ticks));
        ptr::write_unaligned(lp_user, FileTime::from_u64(user_ticks));
    }
}

// ---- NLS & Geo Tables ----

struct LocaleSpec {
    lcid: u32,
    tag: &'static str,
    lang_iso: &'static str,
    ctry_iso: &'static str,
    eng_lang: &'static str,
    eng_ctry: &'static str,
    disp_name: &'static str,
    acp: u32,
    oemcp: u32,
    decimal: &'static str,
    thousand: &'static str,
    currency: &'static str,
    short_date: &'static str,
    imeasure: u32,
    first_dow: u32,
    is_neutral: bool,
}

const LOCALE_TABLE: &[LocaleSpec] = &[
    LocaleSpec {
        lcid: LOCALE_INVARIANT,
        tag: "",
        lang_iso: "iv",
        ctry_iso: "",
        eng_lang: "Invariant Language",
        eng_ctry: "Invariant Country",
        disp_name: "Invariant Language (Invariant Country)",
        acp: 1252,
        oemcp: 437,
        decimal: ".",
        thousand: ",",
        currency: "\u{00A4}",
        short_date: "MM/dd/yyyy",
        imeasure: 0,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0409,
        tag: "en-US",
        lang_iso: "en",
        ctry_iso: "US",
        eng_lang: "English",
        eng_ctry: "United States",
        disp_name: "English (United States)",
        acp: 1252,
        oemcp: 437,
        decimal: ".",
        thousand: ",",
        currency: "$",
        short_date: "M/d/yyyy",
        imeasure: 1,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0809,
        tag: "en-GB",
        lang_iso: "en",
        ctry_iso: "GB",
        eng_lang: "English",
        eng_ctry: "United Kingdom",
        disp_name: "English (United Kingdom)",
        acp: 1252,
        oemcp: 850,
        decimal: ".",
        thousand: ",",
        currency: "\u{00A3}",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0C09,
        tag: "en-AU",
        lang_iso: "en",
        ctry_iso: "AU",
        eng_lang: "English",
        eng_ctry: "Australia",
        disp_name: "English (Australia)",
        acp: 1252,
        oemcp: 850,
        decimal: ".",
        thousand: ",",
        currency: "$",
        short_date: "d/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x1009,
        tag: "en-CA",
        lang_iso: "en",
        ctry_iso: "CA",
        eng_lang: "English",
        eng_ctry: "Canada",
        disp_name: "English (Canada)",
        acp: 1252,
        oemcp: 850,
        decimal: ".",
        thousand: ",",
        currency: "$",
        short_date: "yyyy-MM-dd",
        imeasure: 0,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x040C,
        tag: "fr-FR",
        lang_iso: "fr",
        ctry_iso: "FR",
        eng_lang: "French",
        eng_ctry: "France",
        disp_name: "French (France)",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: "\u{00A0}",
        currency: "\u{20AC}",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0407,
        tag: "de-DE",
        lang_iso: "de",
        ctry_iso: "DE",
        eng_lang: "German",
        eng_ctry: "Germany",
        disp_name: "German (Germany)",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: ".",
        currency: "\u{20AC}",
        short_date: "dd.MM.yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0C0A,
        tag: "es-ES",
        lang_iso: "es",
        ctry_iso: "ES",
        eng_lang: "Spanish",
        eng_ctry: "Spain",
        disp_name: "Spanish (Spain)",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: ".",
        currency: "\u{20AC}",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0410,
        tag: "it-IT",
        lang_iso: "it",
        ctry_iso: "IT",
        eng_lang: "Italian",
        eng_ctry: "Italy",
        disp_name: "Italian (Italy)",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: ".",
        currency: "\u{20AC}",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0416,
        tag: "pt-BR",
        lang_iso: "pt",
        ctry_iso: "BR",
        eng_lang: "Portuguese",
        eng_ctry: "Brazil",
        disp_name: "Portuguese (Brazil)",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: ".",
        currency: "R$",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0411,
        tag: "ja-JP",
        lang_iso: "ja",
        ctry_iso: "JP",
        eng_lang: "Japanese",
        eng_ctry: "Japan",
        disp_name: "Japanese (Japan)",
        acp: 932,
        oemcp: 932,
        decimal: ".",
        thousand: ",",
        currency: "\u{00A5}",
        short_date: "yyyy/MM/dd",
        imeasure: 0,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0412,
        tag: "ko-KR",
        lang_iso: "ko",
        ctry_iso: "KR",
        eng_lang: "Korean",
        eng_ctry: "Korea",
        disp_name: "Korean (Korea)",
        acp: 949,
        oemcp: 949,
        decimal: ".",
        thousand: ",",
        currency: "\u{20A9}",
        short_date: "yyyy-MM-dd",
        imeasure: 0,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0804,
        tag: "zh-CN",
        lang_iso: "zh",
        ctry_iso: "CN",
        eng_lang: "Chinese",
        eng_ctry: "People's Republic of China",
        disp_name: "Chinese (Simplified, China)",
        acp: 936,
        oemcp: 936,
        decimal: ".",
        thousand: ",",
        currency: "\u{00A5}",
        short_date: "yyyy/M/d",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0404,
        tag: "zh-TW",
        lang_iso: "zh",
        ctry_iso: "TW",
        eng_lang: "Chinese",
        eng_ctry: "Taiwan",
        disp_name: "Chinese (Traditional, Taiwan)",
        acp: 950,
        oemcp: 950,
        decimal: ".",
        thousand: ",",
        currency: "NT$",
        short_date: "yyyy/M/d",
        imeasure: 0,
        first_dow: 6,
        is_neutral: false,
    },
    LocaleSpec {
        lcid: 0x0419,
        tag: "ru-RU",
        lang_iso: "ru",
        ctry_iso: "RU",
        eng_lang: "Russian",
        eng_ctry: "Russia",
        disp_name: "Russian (Russia)",
        acp: 1251,
        oemcp: 866,
        decimal: ",",
        thousand: "\u{00A0}",
        currency: "\u{20BD}",
        short_date: "dd.MM.yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: false,
    },
    // Neutral language locales
    LocaleSpec {
        lcid: 0x0009,
        tag: "en",
        lang_iso: "en",
        ctry_iso: "",
        eng_lang: "English",
        eng_ctry: "",
        disp_name: "English",
        acp: 1252,
        oemcp: 437,
        decimal: ".",
        thousand: ",",
        currency: "$",
        short_date: "M/d/yyyy",
        imeasure: 1,
        first_dow: 6,
        is_neutral: true,
    },
    LocaleSpec {
        lcid: 0x000C,
        tag: "fr",
        lang_iso: "fr",
        ctry_iso: "",
        eng_lang: "French",
        eng_ctry: "",
        disp_name: "French",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: "\u{00A0}",
        currency: "\u{20AC}",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: true,
    },
    LocaleSpec {
        lcid: 0x0007,
        tag: "de",
        lang_iso: "de",
        ctry_iso: "",
        eng_lang: "German",
        eng_ctry: "",
        disp_name: "German",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: ".",
        currency: "\u{20AC}",
        short_date: "dd.MM.yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: true,
    },
    LocaleSpec {
        lcid: 0x000A,
        tag: "es",
        lang_iso: "es",
        ctry_iso: "",
        eng_lang: "Spanish",
        eng_ctry: "",
        disp_name: "Spanish",
        acp: 1252,
        oemcp: 850,
        decimal: ",",
        thousand: ".",
        currency: "\u{20AC}",
        short_date: "dd/MM/yyyy",
        imeasure: 0,
        first_dow: 0,
        is_neutral: true,
    },
    LocaleSpec {
        lcid: 0x0011,
        tag: "ja",
        lang_iso: "ja",
        ctry_iso: "",
        eng_lang: "Japanese",
        eng_ctry: "",
        disp_name: "Japanese",
        acp: 932,
        oemcp: 932,
        decimal: ".",
        thousand: ",",
        currency: "\u{00A5}",
        short_date: "yyyy/MM/dd",
        imeasure: 0,
        first_dow: 6,
        is_neutral: true,
    },
];

fn lookup_locale_by_lcid(lcid: u32, allow_neutral: bool) -> Option<&'static LocaleSpec> {
    let base = lcid & 0xFFFF;
    let effective = match base {
        LOCALE_USER_DEFAULT
        | LOCALE_SYSTEM_DEFAULT
        | LOCALE_CUSTOM_DEFAULT
        | LOCALE_CUSTOM_UNSPECIFIED
        | LOCALE_CUSTOM_UI_DEFAULT => 0x0409,
        0x040A => 0x0C0A,
        other => other,
    };
    let spec = LOCALE_TABLE.iter().find(|s| s.lcid == effective)?;
    if spec.is_neutral && !allow_neutral {
        return None;
    }
    Some(spec)
}

#[must_use]
pub fn is_valid_bcp47_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 85
        && tag.split('-').all(|seg| {
            !seg.is_empty() && seg.len() <= 8 && seg.bytes().all(|b| b.is_ascii_alphanumeric())
        })
}

fn locale_number_value(spec: &LocaleSpec, base_type: u32) -> Option<u32> {
    match base_type {
        0x0001 => Some(spec.lcid),      // LOCALE_ILANGUAGE
        0x000B => Some(spec.oemcp),     // LOCALE_IDEFAULTCODEPAGE
        0x1004 => Some(spec.acp),       // LOCALE_IDEFAULTANSICODEPAGE
        0x100C => Some(spec.first_dow), // LOCALE_IFIRSTDAYOFWEEK
        0x000D => Some(spec.imeasure),  // LOCALE_IMEASURE
        0x0070 => Some(0),              // LOCALE_IREADINGLAYOUT
        0x100B => Some(2),              // LOCALE_IDIGITS
        0x0011 => Some(1),              // LOCALE_INEGNUMBER
        _ => None,
    }
}

fn locale_string_value(spec: &LocaleSpec, base_type: u32) -> Option<String> {
    const DAYS: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    const ABBREV_DAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const ABBREV_MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];

    let out = match base_type {
        0x0001 => format!("{:04X}", spec.lcid),
        0x0002 | 0x005E => spec.disp_name.to_owned(),
        0x0004 | 0x1001 => spec.eng_lang.to_owned(),
        0x0008 | 0x1002 => spec.eng_ctry.to_owned(),
        0x000B => spec.oemcp.to_string(),
        0x1004 => spec.acp.to_string(),
        0x000C => ",".to_owned(),
        0x000D => spec.imeasure.to_string(),
        0x000E => spec.decimal.to_owned(),
        0x000F => spec.thousand.to_owned(),
        0x0014 => spec.currency.to_owned(),
        0x001D => "/".to_owned(),
        0x001E => ":".to_owned(),
        0x001F => spec.short_date.to_owned(),
        0x0020 => "dddd, MMMM d, yyyy".to_owned(),
        0x0059 => spec.lang_iso.to_owned(),
        0x005A => spec.ctry_iso.to_owned(),
        0x005C => spec.tag.to_owned(),
        0x0070 => "0".to_owned(),
        0x0079 => "HH:mm".to_owned(),
        0x1003 => "HH:mm:ss".to_owned(),
        0x100B => "2".to_owned(),
        0x100C => spec.first_dow.to_string(),
        0x0011 => "1".to_owned(),
        0x002A..=0x0030 => DAYS[(base_type - 0x002A) as usize].to_owned(),
        0x0031..=0x0037 => ABBREV_DAYS[(base_type - 0x0031) as usize].to_owned(),
        0x0038..=0x0043 => MONTHS[(base_type - 0x0038) as usize].to_owned(),
        0x0044..=0x004F => ABBREV_MONTHS[(base_type - 0x0044) as usize].to_owned(),
        _ => return None,
    };
    Some(out)
}

struct GeoSpec {
    geoid: i32,
    iso2: &'static str,
    iso3: &'static str,
    rfc1766: &'static str,
    lcid_hex: &'static str,
    friendly: &'static str,
    official: &'static str,
    langs: &'static str,
    iso_num: &'static str,
    parent: &'static str,
    dial: &'static str,
    curr_code: &'static str,
    curr_sym: &'static str,
    lat: &'static str,
    lon: &'static str,
}

const GEO_TABLE: &[GeoSpec] = &[
    GeoSpec {
        geoid: DEFAULT_GEO_NATION_US,
        iso2: "US",
        iso3: "USA",
        rfc1766: "en-US",
        lcid_hex: "0409",
        friendly: "United States",
        official: "United States of America",
        langs: "en",
        iso_num: "840",
        parent: "21",
        dial: "1",
        curr_code: "USD",
        curr_sym: "$",
        lat: "39.496",
        lon: "-98.99",
    },
    GeoSpec {
        geoid: 242,
        iso2: "GB",
        iso3: "GBR",
        rfc1766: "en-GB",
        lcid_hex: "0809",
        friendly: "United Kingdom",
        official: "United Kingdom of Great Britain and Northern Ireland",
        langs: "en",
        iso_num: "826",
        parent: "10025926",
        dial: "44",
        curr_code: "GBP",
        curr_sym: "\u{00A3}",
        lat: "54.003",
        lon: "-2.548",
    },
    GeoSpec {
        geoid: 39,
        iso2: "CA",
        iso3: "CAN",
        rfc1766: "en-CA",
        lcid_hex: "1009",
        friendly: "Canada",
        official: "Canada",
        langs: "en;fr",
        iso_num: "124",
        parent: "21",
        dial: "1",
        curr_code: "CAD",
        curr_sym: "$",
        lat: "56.13",
        lon: "-106.34",
    },
    GeoSpec {
        geoid: 84,
        iso2: "FR",
        iso3: "FRA",
        rfc1766: "fr-FR",
        lcid_hex: "040C",
        friendly: "France",
        official: "French Republic",
        langs: "fr",
        iso_num: "250",
        parent: "10025924",
        dial: "33",
        curr_code: "EUR",
        curr_sym: "\u{20AC}",
        lat: "46.228",
        lon: "2.214",
    },
    GeoSpec {
        geoid: 94,
        iso2: "DE",
        iso3: "DEU",
        rfc1766: "de-DE",
        lcid_hex: "0407",
        friendly: "Germany",
        official: "Federal Republic of Germany",
        langs: "de",
        iso_num: "276",
        parent: "10025924",
        dial: "49",
        curr_code: "EUR",
        curr_sym: "\u{20AC}",
        lat: "51.165",
        lon: "10.451",
    },
    GeoSpec {
        geoid: 122,
        iso2: "JP",
        iso3: "JPN",
        rfc1766: "ja-JP",
        lcid_hex: "0411",
        friendly: "Japan",
        official: "Japan",
        langs: "ja",
        iso_num: "392",
        parent: "10025909",
        dial: "81",
        curr_code: "JPY",
        curr_sym: "\u{00A5}",
        lat: "36.205",
        lon: "138.253",
    },
    GeoSpec {
        geoid: 45,
        iso2: "CN",
        iso3: "CHN",
        rfc1766: "zh-CN",
        lcid_hex: "0804",
        friendly: "China",
        official: "People's Republic of China",
        langs: "zh-Hans",
        iso_num: "156",
        parent: "10025909",
        dial: "86",
        curr_code: "CNY",
        curr_sym: "\u{00A5}",
        lat: "35.862",
        lon: "104.195",
    },
    GeoSpec {
        geoid: 32,
        iso2: "BR",
        iso3: "BRA",
        rfc1766: "pt-BR",
        lcid_hex: "0416",
        friendly: "Brazil",
        official: "Federative Republic of Brazil",
        langs: "pt",
        iso_num: "076",
        parent: "10025894",
        dial: "55",
        curr_code: "BRL",
        curr_sym: "R$",
        lat: "-14.235",
        lon: "-51.925",
    },
    GeoSpec {
        geoid: 12,
        iso2: "AU",
        iso3: "AUS",
        rfc1766: "en-AU",
        lcid_hex: "0C09",
        friendly: "Australia",
        official: "Commonwealth of Australia",
        langs: "en",
        iso_num: "036",
        parent: "10025930",
        dial: "61",
        curr_code: "AUD",
        curr_sym: "$",
        lat: "-25.274",
        lon: "133.775",
    },
    GeoSpec {
        geoid: DEFAULT_GEO_REGION_NORTHERN_AMERICA,
        iso2: "",
        iso3: "",
        rfc1766: "en-US",
        lcid_hex: "0409",
        friendly: "Northern America",
        official: "Northern America",
        langs: "en",
        iso_num: "021",
        parent: "10025884",
        dial: "1",
        curr_code: "USD",
        curr_sym: "$",
        lat: "46.0",
        lon: "-100.0",
    },
];

fn lookup_geo_field(location: i32, geo_type: u32) -> Option<String> {
    let spec = GEO_TABLE.iter().find(|g| g.geoid == location)?;
    let s = match geo_type {
        1 => spec.geoid.to_string(),     // GEO_NATION
        2 => spec.lat.to_owned(),        // GEO_LATITUDE
        3 => spec.lon.to_owned(),        // GEO_LONGITUDE
        4 | 17 => spec.iso2.to_owned(),  // GEO_ISO2 | GEO_NAME
        5 => spec.iso3.to_owned(),       // GEO_ISO3
        6 => spec.rfc1766.to_owned(),    // GEO_RFC1766
        7 => spec.lcid_hex.to_owned(),   // GEO_LCID
        8 => spec.friendly.to_owned(),   // GEO_FRIENDLYNAME
        9 => spec.official.to_owned(),   // GEO_OFFICIALNAME
        10 => "UTC".to_owned(),          // GEO_TIMEZONES
        11 => spec.langs.to_owned(),     // GEO_OFFICIALLANGUAGES
        12 => spec.iso_num.to_owned(),   // GEO_ISO_UN_NUMBER
        13 => spec.parent.to_owned(),    // GEO_PARENT
        14 => spec.dial.to_owned(),      // GEO_DIALINGCODE
        15 => spec.curr_code.to_owned(), // GEO_CURRENCYCODE
        16 => spec.curr_sym.to_owned(),  // GEO_CURRENCYSYMBOL
        _ => return None,
    };
    Some(s)
}

// ---- Win64 ABI Exports (25 symbols) ----

win64_abi_fn!(hle_connect_named_pipe(
    h_named_pipe: *mut c_void,
    lp_overlapped: *mut c_void,
) -> i32 {
    // SAFETY: Guest pointer checks run inside `connect_named_pipe`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .connect_named_pipe(h_named_pipe, lp_overlapped)
    }
});

win64_abi_fn!(hle_peek_named_pipe(
    h_named_pipe: *mut c_void,
    lp_buffer: *mut c_void,
    n_buffer_size: u32,
    lp_bytes_read: *mut u32,
    lp_total_bytes_avail: *mut u32,
    lp_bytes_left_this_message: *mut u32,
) -> i32 {
    // SAFETY: Guest pointer checks run inside `peek_named_pipe`.
    unsafe {
        default_os_ext().godot_kernel32_final.peek_named_pipe(
            h_named_pipe,
            lp_buffer,
            n_buffer_size,
            lp_bytes_read,
            lp_total_bytes_avail,
            lp_bytes_left_this_message,
        )
    }
});

win64_abi_fn!(hle_set_named_pipe_handle_state(
    h_named_pipe: *mut c_void,
    lp_mode: *const u32,
    lp_max_collection_count: *const u32,
    lp_collect_data_timeout: *const u32,
) -> i32 {
    // SAFETY: Guest pointer checks run inside `set_named_pipe_handle_state`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .set_named_pipe_handle_state(
                h_named_pipe,
                lp_mode,
                lp_max_collection_count,
                lp_collect_data_timeout,
            )
    }
});

win64_abi_fn!(hle_device_io_control(
    h_device: *mut c_void,
    dw_io_control_code: u32,
    lp_in_buffer: *const c_void,
    n_in_buffer_size: u32,
    lp_out_buffer: *mut c_void,
    n_out_buffer_size: u32,
    lp_bytes_returned: *mut u32,
    lp_overlapped: *mut c_void,
) -> i32 {
    // SAFETY: Guest pointer checks run inside `device_io_control`.
    unsafe {
        default_os_ext().godot_kernel32_final.device_io_control(
            h_device,
            dw_io_control_code,
            lp_in_buffer,
            n_in_buffer_size,
            lp_out_buffer,
            n_out_buffer_size,
            lp_bytes_returned,
            lp_overlapped,
        )
    }
});

win64_abi_fn!(hle_copy_file_ex_w(
    lp_existing_file_name: *const u16,
    lp_new_file_name: *const u16,
    lp_progress_routine: *const c_void,
    lp_data: *mut c_void,
    pb_cancel: *mut i32,
    dw_copy_flags: u32,
) -> i32 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `copy_file_ex_w`.
    unsafe {
        default_os_ext().godot_kernel32_final.copy_file_ex_w(
            lp_existing_file_name,
            lp_new_file_name,
            lp_progress_routine,
            lp_data,
            pb_cancel,
            dw_copy_flags,
        )
    }
});

win64_abi_fn!(hle_move_file_w(
    lp_existing_file_name: *const u16,
    lp_new_file_name: *const u16,
) -> i32 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `move_file_w`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .move_file_w(lp_existing_file_name, lp_new_file_name)
    }
});

win64_abi_fn!(hle_move_file_ex_a(
    lp_existing_file_name: *const u8,
    lp_new_file_name: *const u8,
    dw_flags: u32,
) -> i32 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `move_file_ex_a`.
    unsafe {
        default_os_ext().godot_kernel32_final.move_file_ex_a(
            lp_existing_file_name,
            lp_new_file_name,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_replace_file_w(
    lp_replaced_file_name: *const u16,
    lp_replacement_file_name: *const u16,
    lp_backup_file_name: *const u16,
    dw_replace_flags: u32,
    lp_exclude: *mut c_void,
    lp_reserved: *mut c_void,
) -> i32 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `replace_file_w`.
    unsafe {
        default_os_ext().godot_kernel32_final.replace_file_w(
            lp_replaced_file_name,
            lp_replacement_file_name,
            lp_backup_file_name,
            dw_replace_flags,
            lp_exclude,
            lp_reserved,
        )
    }
});

win64_abi_fn!(hle_create_symbolic_link_w(
    lp_symlink_file_name: *const u16,
    lp_target_file_name: *const u16,
    dw_flags: u32,
) -> u8 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `create_symbolic_link_w`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .create_symbolic_link_w(lp_symlink_file_name, lp_target_file_name, dw_flags)
    }
});

win64_abi_fn!(hle_get_temp_file_name_a(
    lp_path_name: *const u8,
    lp_prefix_string: *const u8,
    u_unique: u32,
    lp_temp_file_name: *mut u8,
) -> u32 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `get_temp_file_name_a`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .get_temp_file_name_a(lp_path_name, lp_prefix_string, u_unique, lp_temp_file_name)
    }
});

win64_abi_fn!(hle_search_path_w(
    lp_path: *const u16,
    lp_file_name: *const u16,
    lp_extension: *const u16,
    n_buffer_length: u32,
    lp_buffer: *mut u16,
    lp_file_part: *mut *mut u16,
) -> u32 {
    // SAFETY: Guest pointer and VFS sandbox checks run inside `search_path_w`.
    unsafe {
        default_os_ext().godot_kernel32_final.search_path_w(
            lp_path,
            lp_file_name,
            lp_extension,
            n_buffer_length,
            lp_buffer,
            lp_file_part,
        )
    }
});

win64_abi_fn!(hle_get_locale_info_w(
    locale: u32,
    lc_type: u32,
    lp_lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    // SAFETY: Buffer validation runs inside `get_locale_info_w`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .get_locale_info_w(locale, lc_type, lp_lc_data, cch_data)
    }
});

win64_abi_fn!(hle_lcid_to_locale_name(
    locale: u32,
    lp_name: *mut u16,
    cch_name: i32,
    dw_flags: u32,
) -> i32 {
    // SAFETY: Buffer validation runs inside `lcid_to_locale_name`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .lcid_to_locale_name(locale, lp_name, cch_name, dw_flags)
    }
});

win64_abi_fn!(hle_locale_name_to_lcid(lp_name: *const u16, dw_flags: u32) -> u32 {
    // SAFETY: Guest pointer validation runs inside `locale_name_to_lcid`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .locale_name_to_lcid(lp_name, dw_flags)
    }
});

win64_abi_fn!(hle_get_user_geo_id(geo_class: u32) -> i32 {
    default_os_ext()
        .godot_kernel32_final
        .get_user_geo_id(geo_class)
});

win64_abi_fn!(hle_get_geo_info_w(
    location: i32,
    geo_type: u32,
    lp_geo_data: *mut u16,
    cch_data: i32,
    lang_id: u16,
) -> i32 {
    // SAFETY: Buffer validation runs inside `get_geo_info_w`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .get_geo_info_w(location, geo_type, lp_geo_data, cch_data, lang_id)
    }
});

win64_abi_fn!(hle_k32_get_module_file_name_ex_a(
    h_process: *mut c_void,
    h_module: *mut c_void,
    lp_filename: *mut u8,
    n_size: u32,
) -> u32 {
    // SAFETY: Buffer validation runs inside `k32_get_module_file_name_ex_a`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .k32_get_module_file_name_ex_a(h_process, h_module, lp_filename, n_size)
    }
});

win64_abi_fn!(hle_k32_get_module_file_name_ex_w(
    h_process: *mut c_void,
    h_module: *mut c_void,
    lp_filename: *mut u16,
    n_size: u32,
) -> u32 {
    // SAFETY: Buffer validation runs inside `k32_get_module_file_name_ex_w`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .k32_get_module_file_name_ex_w(h_process, h_module, lp_filename, n_size)
    }
});

win64_abi_fn!(hle_k32_get_module_information(
    h_process: *mut c_void,
    h_module: *mut c_void,
    lpmodinfo: *mut ModuleInfo,
    cb: u32,
) -> i32 {
    // SAFETY: Pointer and `cb` checks run inside `k32_get_module_information`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .k32_get_module_information(h_process, h_module, lpmodinfo, cb)
    }
});

win64_abi_fn!(hle_k32_get_performance_info(
    p_performance_information: *mut PerformanceInformation,
    cb: u32,
) -> i32 {
    // SAFETY: Pointer and `cb` checks run inside `k32_get_performance_info`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .k32_get_performance_info(p_performance_information, cb)
    }
});

win64_abi_fn!(hle_query_full_process_image_name_w(
    h_process: *mut c_void,
    dw_flags: u32,
    lp_exe_name: *mut u16,
    lpdw_size: *mut u32,
) -> i32 {
    // SAFETY: Buffer checks run inside `query_full_process_image_name_w`.
    unsafe {
        default_os_ext()
            .godot_kernel32_final
            .query_full_process_image_name_w(h_process, dw_flags, lp_exe_name, lpdw_size)
    }
});

win64_abi_fn!(hle_get_process_times(
    h_process: *mut c_void,
    lp_creation_time: *mut FileTime,
    lp_exit_time: *mut FileTime,
    lp_kernel_time: *mut FileTime,
    lp_user_time: *mut FileTime,
) -> i32 {
    // SAFETY: Output pointer checks run inside `get_process_times`.
    unsafe {
        default_os_ext().godot_kernel32_final.get_process_times(
            h_process,
            lp_creation_time,
            lp_exit_time,
            lp_kernel_time,
            lp_user_time,
        )
    }
});

win64_abi_fn!(hle_get_thread_times(
    h_thread: *mut c_void,
    lp_creation_time: *mut FileTime,
    lp_exit_time: *mut FileTime,
    lp_kernel_time: *mut FileTime,
    lp_user_time: *mut FileTime,
) -> i32 {
    // SAFETY: Output pointer checks run inside `get_thread_times`.
    unsafe {
        default_os_ext().godot_kernel32_final.get_thread_times(
            h_thread,
            lp_creation_time,
            lp_exit_time,
            lp_kernel_time,
            lp_user_time,
        )
    }
});

win64_abi_fn!(hle_set_priority_class(
    h_process: *mut c_void,
    dw_priority_class: u32,
) -> i32 {
    default_os_ext()
        .godot_kernel32_final
        .set_priority_class(h_process, dw_priority_class)
});

win64_abi_fn!(hle_terminate_thread(
    h_thread: *mut c_void,
    dw_exit_code: u32,
) -> i32 {
    default_os_ext()
        .godot_kernel32_final
        .terminate_thread(h_thread, dw_exit_code)
});

/// Resolves Win64 ABI export function addresses for `godot_kernel32_final` symbols.
#[must_use]
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "ConnectNamedPipe") => {
            hle_connect_named_pipe as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PeekNamedPipe") => {
            hle_peek_named_pipe as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetNamedPipeHandleState") => {
            hle_set_named_pipe_handle_state as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DeviceIoControl") => {
            hle_device_io_control as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CopyFileExW") => hle_copy_file_ex_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "MoveFileW") => hle_move_file_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "MoveFileExA") => hle_move_file_ex_a as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "ReplaceFileW") => hle_replace_file_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateSymbolicLinkW") => {
            hle_create_symbolic_link_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTempFileNameA") => {
            hle_get_temp_file_name_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SearchPathW") => hle_search_path_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLocaleInfoW") => {
            hle_get_locale_info_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LCIDToLocaleName") => {
            hle_lcid_to_locale_name as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LocaleNameToLCID") => {
            hle_locale_name_to_lcid as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetUserGeoID") => {
            hle_get_user_geo_id as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetGeoInfoW") => hle_get_geo_info_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetModuleFileNameExA") => {
            hle_k32_get_module_file_name_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetModuleFileNameExW") => {
            hle_k32_get_module_file_name_ex_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetModuleInformation") => {
            hle_k32_get_module_information as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetPerformanceInfo") => {
            hle_k32_get_performance_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "QueryFullProcessImageNameW") => {
            hle_query_full_process_image_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProcessTimes") => {
            hle_get_process_times as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetThreadTimes") => {
            hle_get_thread_times as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetPriorityClass") => {
            hle_set_priority_class as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "TerminateThread") => {
            hle_terminate_thread as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;
    use std::sync::atomic::AtomicU64;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    struct ScopedSandboxVfs {
        root: PathBuf,
    }

    impl ScopedSandboxVfs {
        fn new(tag: &str) -> Self {
            let root = std::env::temp_dir().join(format!(
                "al-k32-final-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap();
            let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x9000))));
            vfs.mount_root("T:\\", &root).unwrap();
            default_os_ext().godot_kernel32_final.attach_vfs(vfs);
            Self { root }
        }
    }

    impl Drop for ScopedSandboxVfs {
        fn drop(&mut self) {
            default_os_ext().godot_kernel32_final.clear_vfs();
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn godot_kernel32_final_resolver_and_export_lookup_cover_all_25_symbols() {
        let symbols = [
            "ConnectNamedPipe",
            "PeekNamedPipe",
            "SetNamedPipeHandleState",
            "DeviceIoControl",
            "CopyFileExW",
            "MoveFileW",
            "MoveFileExA",
            "ReplaceFileW",
            "CreateSymbolicLinkW",
            "GetTempFileNameA",
            "SearchPathW",
            "GetLocaleInfoW",
            "LCIDToLocaleName",
            "LocaleNameToLCID",
            "GetUserGeoID",
            "GetGeoInfoW",
            "K32GetModuleFileNameExA",
            "K32GetModuleFileNameExW",
            "K32GetModuleInformation",
            "K32GetPerformanceInfo",
            "QueryFullProcessImageNameW",
            "GetProcessTimes",
            "GetThreadTimes",
            "SetPriorityClass",
            "TerminateThread",
        ];
        assert_eq!(symbols.len(), 25);
        for dll in ["kernel32.dll", "kernelbase.dll"] {
            for sym in symbols {
                assert_eq!(
                    classify_import(
                        dll,
                        &ImportSymbol::ByName {
                            hint: 0,
                            name: sym.to_owned(),
                        },
                    ),
                    ImportResolution::HleImplemented,
                    "classification mismatch for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing export lookup for {dll}!{sym}"
                );
            }
        }
    }

    #[test]
    fn godot_kernel32_final_named_pipes_and_device_io_control() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().godot_kernel32_final;

        let f_connect: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "ConnectNamedPipe").unwrap() as usize,
            )
        };
        let f_peek: abi_fn!(
            fn(*mut c_void, *mut c_void, u32, *mut u32, *mut u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "PeekNamedPipe").unwrap() as usize,
            )
        };
        let f_set_state: abi_fn!(fn(*mut c_void, *const u32, *const u32, *const u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetNamedPipeHandleState").unwrap() as usize,
            )
        };
        let f_ioctl: abi_fn!(
            fn(
                *mut c_void,
                u32,
                *const c_void,
                u32,
                *mut c_void,
                u32,
                *mut u32,
                *mut c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "DeviceIoControl").unwrap() as usize,
            )
        };

        let pipe = st.register_test_pipe(b"godot-pipe");
        let dev = st.register_test_device();
        unsafe {
            // Invalid handles fail cleanly
            assert_eq!(f_connect(ptr::null_mut(), ptr::null_mut()), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(
                f_peek(
                    usize::MAX as *mut c_void,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);

            // ConnectNamedPipe sync & overlapped
            assert_eq!(f_connect(pipe, ptr::null_mut()), 1);
            assert_eq!(thread_last_error(), ERROR_SUCCESS);
            assert!(st.is_test_pipe_connected(pipe));

            let mut ov = [0xAAu64; 4];
            assert_eq!(f_connect(pipe, ov.as_mut_ptr().cast()), 0);
            assert_eq!(thread_last_error(), ERROR_PIPE_CONNECTED);
            assert_eq!(ov[0], 0);
            assert_eq!(ov[1], 0);

            // PeekNamedPipe (size query without buffer + partial read without consuming)
            let mut avail = 0u32;
            let mut read = 99u32;
            let mut left = 99u32;
            assert_eq!(
                f_peek(pipe, ptr::null_mut(), 0, &mut read, &mut avail, &mut left),
                1
            );
            assert_eq!(read, 0);
            assert_eq!(avail, 10);
            assert_eq!(left, 0);

            // Invalid null buffer with non-zero size fails
            assert_eq!(
                f_peek(pipe, ptr::null_mut(), 4, &mut read, &mut avail, &mut left),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // Switch to message mode via SetNamedPipeHandleState and peek 5 bytes
            let mode = PIPE_READMODE_MESSAGE | 0x1;
            let max_col = 256u32;
            let timeout = 50u32;
            assert_eq!(f_set_state(pipe, &mode, &max_col, &timeout), 1);
            assert_eq!(st.pipe_config(pipe), Some((mode, Some(256), Some(50))));
            let bad_mode = 0x8000u32;
            assert_eq!(f_set_state(pipe, &bad_mode, ptr::null(), ptr::null()), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            let mut buf = [0u8; 5];
            assert_eq!(
                f_peek(
                    pipe,
                    buf.as_mut_ptr().cast(),
                    5,
                    &mut read,
                    &mut avail,
                    &mut left
                ),
                1
            );
            assert_eq!(&buf, b"godot");
            assert_eq!(read, 5);
            assert_eq!(avail, 10);
            assert_eq!(left, 5);

            // Peek again confirms data was not consumed
            let mut full = [0u8; 16];
            assert_eq!(
                f_peek(
                    pipe,
                    full.as_mut_ptr().cast(),
                    16,
                    &mut read,
                    &mut avail,
                    &mut left
                ),
                1
            );
            assert_eq!(&full[..10], b"godot-pipe");
            assert_eq!(read, 10);
            assert_eq!(left, 0);

            // DeviceIoControl
            let mut ret_bytes = 99u32;
            assert_eq!(
                f_ioctl(
                    ptr::null_mut(),
                    FSCTL_SET_SPARSE,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut ret_bytes,
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(
                f_ioctl(
                    dev,
                    FSCTL_SET_SPARSE,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                f_ioctl(
                    dev,
                    FSCTL_SET_SPARSE,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut ret_bytes,
                    ptr::null_mut()
                ),
                1
            );
            assert_eq!(ret_bytes, 0);
            assert!(st.is_test_device_sparse(dev));

            assert_eq!(
                f_ioctl(
                    dev,
                    FSCTL_GET_REPARSE_POINT,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut ret_bytes,
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_NOT_A_REPARSE_POINT);

            assert_eq!(
                f_ioctl(
                    dev,
                    0x0007_0000,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut ret_bytes,
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_NOT_SUPPORTED);
        }
        st.unregister_test_pipe(pipe);
        st.unregister_test_device(dev);
    }

    #[test]
    fn godot_kernel32_final_file_copy_move_replace_symlink_temp_and_search() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sb = ScopedSandboxVfs::new("fs");
        fs::create_dir_all(sb.root.join("sub")).unwrap();
        fs::write(sb.root.join("src.txt"), b"hello-godot").unwrap();
        fs::write(sb.root.join("existing.txt"), b"old-content").unwrap();
        fs::write(sb.root.join("replacement.txt"), b"new-content").unwrap();
        fs::write(sb.root.join("sub").join("helper.dll"), b"dll").unwrap();

        let f_copy: abi_fn!(
            fn(*const u16, *const u16, *const c_void, *mut c_void, *mut i32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CopyFileExW").unwrap() as usize,
            )
        };
        let f_move_w: abi_fn!(fn(*const u16, *const u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "MoveFileW").unwrap() as usize
            )
        };
        let f_move_ex_a: abi_fn!(fn(*const u8, *const u8, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "MoveFileExA").unwrap() as usize,
            )
        };
        let f_replace: abi_fn!(
            fn(*const u16, *const u16, *const u16, u32, *mut c_void, *mut c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "ReplaceFileW").unwrap() as usize,
            )
        };
        let f_symlink: abi_fn!(fn(*const u16, *const u16, u32) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CreateSymbolicLinkW").unwrap() as usize,
            )
        };
        let f_temp_a: abi_fn!(fn(*const u8, *const u8, u32, *mut u8) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetTempFileNameA").unwrap() as usize,
            )
        };
        let f_search: abi_fn!(
            fn(*const u16, *const u16, *const u16, u32, *mut u16, *mut *mut u16) -> u32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SearchPathW").unwrap() as usize,
            )
        };

        unsafe extern "win64" fn cancel_cb(
            _total: i64,
            _xfer: i64,
            _ssize: i64,
            _sxfer: i64,
            _stream: u32,
            _reason: u32,
            _hs: *mut c_void,
            _hd: *mut c_void,
            _data: *mut c_void,
        ) -> u32 {
            PROGRESS_CANCEL
        }

        unsafe {
            // CopyFileExW round-trip, COPY_FILE_FAIL_IF_EXISTS, cancel callback, sandbox escape
            let src = wide_z("T:\\src.txt");
            let dst = wide_z("T:\\copied.txt");
            let escape = wide_z("T:\\..\\outside.txt");
            assert_eq!(
                f_copy(
                    src.as_ptr(),
                    dst.as_ptr(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                1
            );
            assert_eq!(
                fs::read(sb.root.join("copied.txt")).unwrap(),
                b"hello-godot"
            );
            assert_eq!(
                f_copy(
                    src.as_ptr(),
                    dst.as_ptr(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    COPY_FILE_FAIL_IF_EXISTS
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_FILE_EXISTS);
            let dst2 = wide_z("T:\\cancelled.txt");
            assert_eq!(
                f_copy(
                    src.as_ptr(),
                    dst2.as_ptr(),
                    cancel_cb as *const c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_REQUEST_ABORTED);
            assert!(!sb.root.join("cancelled.txt").exists());
            assert_eq!(
                f_copy(
                    src.as_ptr(),
                    escape.as_ptr(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);

            // MoveFileW refuses overwrite, allows rename
            let moved_w = wide_z("T:\\moved.txt");
            assert_eq!(f_move_w(dst.as_ptr(), src.as_ptr()), 0);
            assert_eq!(thread_last_error(), ERROR_ALREADY_EXISTS);
            assert_eq!(f_move_w(dst.as_ptr(), moved_w.as_ptr()), 1);
            assert!(!sb.root.join("copied.txt").exists());
            assert_eq!(fs::read(sb.root.join("moved.txt")).unwrap(), b"hello-godot");

            // MoveFileExA replace + reboot deletion + sandbox rejection
            assert_eq!(
                f_move_ex_a(
                    c"T:\\moved.txt".as_ptr().cast(),
                    c"T:\\renamed_a.txt".as_ptr().cast(),
                    MOVEFILE_REPLACE_EXISTING
                ),
                1
            );
            assert!(sb.root.join("renamed_a.txt").exists());
            assert_eq!(
                f_move_ex_a(
                    c"T:\\renamed_a.txt".as_ptr().cast(),
                    ptr::null(),
                    MOVEFILE_DELAY_UNTIL_REBOOT
                ),
                1
            );
            assert!(default_os_ext()
                .godot_kernel32_final
                .pending_reboot_deletes()
                .iter()
                .any(|p| p == "T:\\renamed_a.txt"));
            assert_eq!(
                f_move_ex_a(
                    c"T:\\renamed_a.txt".as_ptr().cast(),
                    c"C:\\Windows\\evil.txt".as_ptr().cast(),
                    0
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);

            // ReplaceFileW with backup
            let replaced = wide_z("T:\\existing.txt");
            let replacement = wide_z("T:\\replacement.txt");
            let backup = wide_z("T:\\backup.txt");
            assert_eq!(
                f_replace(
                    replaced.as_ptr(),
                    replacement.as_ptr(),
                    backup.as_ptr(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                1
            );
            assert_eq!(
                fs::read(sb.root.join("existing.txt")).unwrap(),
                b"new-content"
            );
            assert_eq!(
                fs::read(sb.root.join("backup.txt")).unwrap(),
                b"old-content"
            );
            assert!(!sb.root.join("replacement.txt").exists());
            assert_eq!(
                f_replace(
                    replaced.as_ptr(),
                    replacement.as_ptr(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_FILE_NOT_FOUND);

            // CreateSymbolicLinkW rejects traversal / bad flags; creates symlink on Unix (or checks Windows privilege)
            let bad_target = wide_z("..\\..\\etc\\passwd");
            let link_w = wide_z("T:\\sub\\link.txt");
            assert_eq!(
                f_symlink(
                    link_w.as_ptr(),
                    bad_target.as_ptr(),
                    SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(
                f_symlink(link_w.as_ptr(), wide_z("..\\src.txt").as_ptr(), 0x80),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            let rel_ok = wide_z("..\\src.txt");
            let sym_ret = f_symlink(
                link_w.as_ptr(),
                rel_ok.as_ptr(),
                SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE,
            );
            if cfg!(unix) {
                assert_eq!(sym_ret, 1);
                assert!(fs::symlink_metadata(sb.root.join("sub").join("link.txt"))
                    .unwrap()
                    .file_type()
                    .is_symlink());
            } else {
                assert!(sym_ret == 1 || thread_last_error() == ERROR_PRIVILEGE_NOT_HELD);
            }

            // GetTempFileNameA fixed uUnique + auto-unique creation + sandbox escape block
            let mut tmp_buf = [0u8; MAX_PATH_BYTES];
            let fixed_ret = f_temp_a(
                c"T:\\sub".as_ptr().cast(),
                c"gdt".as_ptr().cast(),
                0x1A2B,
                tmp_buf.as_mut_ptr(),
            );
            assert_eq!(fixed_ret, 0x1A2B);
            let fixed_len = tmp_buf.iter().position(|&b| b == 0).unwrap();
            assert_eq!(
                std::str::from_utf8(&tmp_buf[..fixed_len]).unwrap(),
                "T:\\sub\\gdt1A2B.TMP"
            );

            tmp_buf.fill(0);
            let uniq_ret = f_temp_a(
                c"T:\\sub".as_ptr().cast(),
                c"gdt".as_ptr().cast(),
                0,
                tmp_buf.as_mut_ptr(),
            );
            assert_ne!(uniq_ret, 0);
            let uniq_len = tmp_buf.iter().position(|&b| b == 0).unwrap();
            let uniq_str = std::str::from_utf8(&tmp_buf[..uniq_len]).unwrap();
            let uniq_leaf = uniq_str.rsplit('\\').next().unwrap();
            assert!(sb.root.join("sub").join(uniq_leaf).exists());

            assert_eq!(
                f_temp_a(
                    c"C:\\Windows".as_ptr().cast(),
                    c"gdt".as_ptr().cast(),
                    0,
                    tmp_buf.as_mut_ptr()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);

            // SearchPathW query size, find with extension, lp_file_part, and missing file
            let sp = wide_z("T:\\;T:\\sub");
            let fname = wide_z("helper");
            let ext = wide_z(".dll");
            let needed = f_search(
                sp.as_ptr(),
                fname.as_ptr(),
                ext.as_ptr(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert_eq!(needed, "T:\\sub\\helper.dll".len() as u32 + 1);

            let mut out_w = [0u16; 64];
            let mut file_part: *mut u16 = ptr::null_mut();
            let written = f_search(
                sp.as_ptr(),
                fname.as_ptr(),
                ext.as_ptr(),
                64,
                out_w.as_mut_ptr(),
                &mut file_part,
            );
            assert_eq!(written, "T:\\sub\\helper.dll".len() as u32);
            assert_eq!(
                String::from_utf16_lossy(&out_w[..written as usize]),
                "T:\\sub\\helper.dll"
            );
            assert_eq!(
                file_part.offset_from(out_w.as_ptr()),
                "T:\\sub\\".len() as isize
            );

            assert_eq!(
                f_search(
                    sp.as_ptr(),
                    wide_z("does_not_exist").as_ptr(),
                    ext.as_ptr(),
                    64,
                    out_w.as_mut_ptr(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_FILE_NOT_FOUND);
        }
    }

    #[test]
    fn godot_kernel32_final_nls_locale_and_geo_roundtrips() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let f_loc_info: abi_fn!(fn(u32, u32, *mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLocaleInfoW").unwrap() as usize,
            )
        };
        let f_lcid_to_name: abi_fn!(fn(u32, *mut u16, i32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "LCIDToLocaleName").unwrap() as usize,
            )
        };
        let f_name_to_lcid: abi_fn!(fn(*const u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "LocaleNameToLCID").unwrap() as usize,
            )
        };
        let f_user_geo: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetUserGeoID").unwrap() as usize,
            )
        };
        let f_geo_info: abi_fn!(fn(i32, u32, *mut u16, i32, u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetGeoInfoW").unwrap() as usize,
            )
        };

        unsafe {
            // GetLocaleInfoW string + number + size query + insufficient buffer
            let mut buf = [0u16; 64];
            let qlen = f_loc_info(LOCALE_USER_DEFAULT, 0x005C, ptr::null_mut(), 0);
            assert_eq!(qlen, 6); // "en-US\0"
            assert_eq!(
                f_loc_info(LOCALE_USER_DEFAULT, 0x005C, buf.as_mut_ptr(), 3),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(f_loc_info(0x0409, 0x005C, buf.as_mut_ptr(), 64), 6);
            assert_eq!(String::from_utf16_lossy(&buf[..5]), "en-US");

            let mut num_buf = [0u16; 2];
            assert_eq!(
                f_loc_info(
                    0x0409,
                    0x1004 | LOCALE_RETURN_NUMBER,
                    num_buf.as_mut_ptr(),
                    2
                ),
                2
            );
            assert_eq!(ptr::read_unaligned(num_buf.as_ptr().cast::<u32>()), 1252);
            assert_eq!(f_loc_info(0xFFFF_DEAD, 0x005C, buf.as_mut_ptr(), 64), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // LCIDToLocaleName <-> LocaleNameToLCID round-trip
            assert_eq!(f_lcid_to_name(0x040C, buf.as_mut_ptr(), 64, 0), 6);
            assert_eq!(String::from_utf16_lossy(&buf[..5]), "fr-FR");
            assert_eq!(f_name_to_lcid(wide_z("FR-fr").as_ptr(), 0), 0x040C);
            assert_eq!(f_name_to_lcid(ptr::null(), 0), 0x0409);
            assert_eq!(f_name_to_lcid(wide_z("").as_ptr(), 0), LOCALE_INVARIANT);

            // Neutral names require LOCALE_ALLOW_NEUTRAL_NAMES
            assert_eq!(f_lcid_to_name(0x0009, buf.as_mut_ptr(), 64, 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(
                f_lcid_to_name(0x0009, buf.as_mut_ptr(), 64, LOCALE_ALLOW_NEUTRAL_NAMES),
                3
            );
            assert_eq!(String::from_utf16_lossy(&buf[..2]), "en");
            assert_eq!(
                f_name_to_lcid(wide_z("en").as_ptr(), LOCALE_ALLOW_NEUTRAL_NAMES),
                0x0009
            );

            // GetUserGeoID + GetGeoInfoW
            let nation = f_user_geo(GEOCLASS_NATION);
            assert_eq!(nation, DEFAULT_GEO_NATION_US);
            assert_eq!(
                f_user_geo(GEOCLASS_REGION),
                DEFAULT_GEO_REGION_NORTHERN_AMERICA
            );
            assert_eq!(f_user_geo(999), GEOID_NOT_AVAILABLE);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            let glen = f_geo_info(nation, 4, buf.as_mut_ptr(), 64, 0x0409);
            assert_eq!(glen, 3);
            assert_eq!(String::from_utf16_lossy(&buf[..2]), "US");
            let flen = f_geo_info(nation, 8, buf.as_mut_ptr(), 64, 0x0409);
            assert_eq!(
                String::from_utf16_lossy(&buf[..(flen as usize) - 1]),
                "United States"
            );
            assert_eq!(
                f_geo_info(GEOID_NOT_AVAILABLE, 4, buf.as_mut_ptr(), 64, 0),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn godot_kernel32_final_process_thread_psapi_and_termination() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().godot_kernel32_final;

        let f_mod_a: abi_fn!(fn(*mut c_void, *mut c_void, *mut u8, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetModuleFileNameExA").unwrap() as usize,
            )
        };
        let f_mod_w: abi_fn!(fn(*mut c_void, *mut c_void, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetModuleFileNameExW").unwrap() as usize,
            )
        };
        let f_mod_info: abi_fn!(fn(*mut c_void, *mut c_void, *mut ModuleInfo, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetModuleInformation").unwrap() as usize,
            )
        };
        let f_perf: abi_fn!(fn(*mut PerformanceInformation, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetPerformanceInfo").unwrap() as usize,
            )
        };
        let f_qname: abi_fn!(fn(*mut c_void, u32, *mut u16, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "QueryFullProcessImageNameW").unwrap()
                    as usize,
            )
        };
        let f_proc_times: abi_fn!(
            fn(*mut c_void, *mut FileTime, *mut FileTime, *mut FileTime, *mut FileTime) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetProcessTimes").unwrap() as usize,
            )
        };
        let f_thr_times: abi_fn!(
            fn(*mut c_void, *mut FileTime, *mut FileTime, *mut FileTime, *mut FileTime) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetThreadTimes").unwrap() as usize,
            )
        };
        let f_set_prio: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetPriorityClass").unwrap() as usize,
            )
        };
        let f_term_thr: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "TerminateThread").unwrap() as usize,
            )
        };

        let cur_proc = usize::MAX as *mut c_void;
        let cur_thr = (!1usize) as *mut c_void;
        st.register_test_module(
            0x7100_0000,
            "T:\\Godot_v4.8-stable_win64.exe",
            0x0200_0000,
            0x7100_1234,
        );
        let worker_thr = st.register_test_thread();

        unsafe {
            // K32GetModuleFileNameExA / W + truncation + invalid handle
            let mut a_buf = [0u8; 64];
            let alen = f_mod_a(
                cur_proc,
                0x7100_0000usize as *mut c_void,
                a_buf.as_mut_ptr(),
                64,
            );
            assert_eq!(
                std::str::from_utf8(&a_buf[..alen as usize]).unwrap(),
                "T:\\Godot_v4.8-stable_win64.exe"
            );
            let mut short_a = [0u8; 6];
            let slen = f_mod_a(
                cur_proc,
                0x7100_0000usize as *mut c_void,
                short_a.as_mut_ptr(),
                6,
            );
            assert_eq!(slen, 5);
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(short_a[5], 0);

            let mut w_buf = [0u16; 64];
            let wlen = f_mod_w(
                cur_proc,
                0x7100_0000usize as *mut c_void,
                w_buf.as_mut_ptr(),
                64,
            );
            assert_eq!(
                String::from_utf16_lossy(&w_buf[..wlen as usize]),
                "T:\\Godot_v4.8-stable_win64.exe"
            );
            assert_eq!(
                f_mod_w(ptr::null_mut(), ptr::null_mut(), w_buf.as_mut_ptr(), 64),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);

            // K32GetModuleInformation
            let mut mi = ModuleInfo {
                lp_base_of_dll: ptr::null_mut(),
                size_of_image: 0,
                entry_point: ptr::null_mut(),
            };
            assert_eq!(
                f_mod_info(cur_proc, 0x7100_0000usize as *mut c_void, &mut mi, 8),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(
                f_mod_info(
                    cur_proc,
                    0x7100_0000usize as *mut c_void,
                    &mut mi,
                    std::mem::size_of::<ModuleInfo>() as u32
                ),
                1
            );
            assert_eq!(mi.lp_base_of_dll as usize, 0x7100_0000);
            assert_eq!(mi.size_of_image, 0x0200_0000);
            assert_eq!(mi.entry_point as usize, 0x7100_1234);

            // K32GetPerformanceInfo
            let mut perf = PerformanceInformation::default();
            assert_eq!(f_perf(&mut perf, 16), 0);
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(
                f_perf(
                    &mut perf,
                    std::mem::size_of::<PerformanceInformation>() as u32
                ),
                1
            );
            assert_eq!(perf.page_size, VIRTUAL_PAGE_SIZE);
            assert_eq!(
                perf.physical_total,
                TOTAL_PHYS_RAM_BYTES / VIRTUAL_PAGE_SIZE
            );
            assert_eq!(perf.process_count, 1);

            // QueryFullProcessImageNameW (Win32 & PROCESS_NAME_NATIVE)
            let mut qsz = 4u32;
            assert_eq!(f_qname(cur_proc, 0, w_buf.as_mut_ptr(), &mut qsz), 0);
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);
            qsz = 64;
            assert_eq!(f_qname(cur_proc, 0, w_buf.as_mut_ptr(), &mut qsz), 1);
            assert_eq!(
                String::from_utf16_lossy(&w_buf[..qsz as usize]),
                "T:\\guest.exe"
            );
            qsz = 64;
            assert_eq!(
                f_qname(cur_proc, PROCESS_NAME_NATIVE, w_buf.as_mut_ptr(), &mut qsz),
                1
            );
            assert_eq!(
                String::from_utf16_lossy(&w_buf[..qsz as usize]),
                r"\Device\HarddiskVolume3\guest.exe"
            );

            // GetProcessTimes & GetThreadTimes
            let (mut ct, mut et, mut kt, mut ut) = (
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
            );
            assert_eq!(
                f_proc_times(ptr::null_mut(), &mut ct, &mut et, &mut kt, &mut ut),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(
                f_proc_times(cur_proc, &mut ct, &mut et, &mut kt, &mut ut),
                1
            );
            assert!(ct.to_u64() >= WINDOWS_TO_UNIX_EPOCH_100NS);
            assert_eq!(et.to_u64(), 0);
            assert!(kt.to_u64() > 0 && ut.to_u64() > 0);

            assert_eq!(f_thr_times(cur_thr, &mut ct, &mut et, &mut kt, &mut ut), 1);
            assert!(ct.to_u64() >= WINDOWS_TO_UNIX_EPOCH_100NS);
            assert_eq!(
                f_thr_times(ptr::null_mut(), &mut ct, &mut et, &mut kt, &mut ut),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);

            // SetPriorityClass
            assert_eq!(f_set_prio(cur_proc, ABOVE_NORMAL_PRIORITY_CLASS), 1);
            assert_eq!(st.process_priority_class(), ABOVE_NORMAL_PRIORITY_CLASS);
            assert_eq!(f_set_prio(cur_proc, 0xDEAD_BEEF), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(f_set_prio(cur_proc, NORMAL_PRIORITY_CLASS), 1);

            // TerminateThread
            assert_eq!(f_term_thr(ptr::null_mut(), 9), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(f_term_thr(worker_thr, 77), 1);
            assert_eq!(st.test_thread_status(worker_thr), Some((true, 77)));
            assert_eq!(
                f_thr_times(worker_thr, &mut ct, &mut et, &mut kt, &mut ut),
                1
            );
            assert!(et.to_u64() >= WINDOWS_TO_UNIX_EPOCH_100NS);
        }
        st.unregister_test_thread(worker_thr);
        st.unregister_test_module(0x7100_0000);
    }

    #[test]
    fn entry346_connect_named_pipe_no_spin_and_overlapped_pending() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().godot_kernel32_final;

        // 1. Overlapped ConnectNamedPipe on empty unconnected pipe returns ERROR_IO_PENDING.
        let pipe = st.register_test_pipe(&[]);
        let mut ov = [0xAAu64; 4];
        unsafe {
            assert_eq!(st.connect_named_pipe(pipe, ov.as_mut_ptr().cast()), 0);
        }
        assert_eq!(thread_last_error(), ERROR_IO_PENDING);
        assert_eq!(ov[0], STATUS_PENDING_VAL);
        assert_eq!(ov[1], 0);
        assert!(!st.is_test_pipe_connected(pipe));

        // 2. PIPE_NOWAIT synchronous call returns ERROR_PIPE_LISTENING immediately.
        st.record_pipe_created(pipe as usize as u64, PIPE_NOWAIT);
        let t_nowait = Instant::now();
        unsafe {
            assert_eq!(st.connect_named_pipe(pipe, ptr::null_mut()), 0);
        }
        assert_eq!(thread_last_error(), ERROR_PIPE_LISTENING);
        assert!(t_nowait.elapsed() < Duration::from_millis(200));

        // 3. Blocking synchronous ConnectNamedPipe waits cleanly and wakes on client data.
        st.record_pipe_created(pipe as usize as u64, 0);
        let pipe_addr = pipe as usize;
        let waiter = std::thread::spawn(move || {
            let t0 = Instant::now();
            let ret = unsafe {
                default_os_ext()
                    .godot_kernel32_final
                    .connect_named_pipe(pipe_addr as *mut c_void, ptr::null_mut())
            };
            (ret, thread_last_error(), t0.elapsed())
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(
            !waiter.is_finished(),
            "synchronous ConnectNamedPipe must wait instead of busy-spinning"
        );
        assert!(st.write_test_pipe(pipe, b"hi"));
        let (ret, err, elapsed) = waiter.join().expect("waiter join");
        assert_eq!(ret, 1);
        assert_eq!(err, ERROR_SUCCESS);
        assert!(elapsed >= Duration::from_millis(30));
        assert!(st.is_test_pipe_connected(pipe));

        // 4. Overlapped call on already-connected pipe completes with ERROR_PIPE_CONNECTED.
        let mut ov2 = [0xBBu64; 4];
        unsafe {
            assert_eq!(st.connect_named_pipe(pipe, ov2.as_mut_ptr().cast()), 0);
        }
        assert_eq!(thread_last_error(), ERROR_PIPE_CONNECTED);
        assert_eq!(ov2[0], 0);
        assert_eq!(ov2[1], 0);

        // 5. DisconnectNamedPipe clears connected state and wakes blocked waiters with ERROR_OPERATION_ABORTED.
        st.notify_pipe_disconnected(pipe as usize as u64);
        assert!(!st.is_test_pipe_connected(pipe));
        let empty_pipe = st.register_test_pipe(&[]);
        let empty_addr = empty_pipe as usize;
        let waiter_disc = std::thread::spawn(move || {
            let ret = unsafe {
                default_os_ext()
                    .godot_kernel32_final
                    .connect_named_pipe(empty_addr as *mut c_void, ptr::null_mut())
            };
            (ret, thread_last_error())
        });
        std::thread::sleep(Duration::from_millis(35));
        assert!(!waiter_disc.is_finished());
        st.notify_pipe_disconnected(empty_pipe as usize as u64);
        let (ret, err) = waiter_disc.join().expect("waiter_disc join");
        assert_eq!(ret, 0);
        assert_eq!(err, ERROR_OPERATION_ABORTED);

        // 6. Closing/unregistering the pipe wakes a blocked waiter with ERROR_INVALID_HANDLE.
        let close_pipe = st.register_test_pipe(&[]);
        let close_addr = close_pipe as usize;
        let waiter_close = std::thread::spawn(move || {
            let ret = unsafe {
                default_os_ext()
                    .godot_kernel32_final
                    .connect_named_pipe(close_addr as *mut c_void, ptr::null_mut())
            };
            (ret, thread_last_error())
        });
        std::thread::sleep(Duration::from_millis(35));
        assert!(!waiter_close.is_finished());
        st.unregister_test_pipe(close_pipe);
        let (ret, err) = waiter_close.join().expect("waiter_close join");
        assert_eq!(ret, 0);
        assert_eq!(err, ERROR_INVALID_HANDLE);

        st.unregister_test_pipe(empty_pipe);
        st.unregister_test_pipe(pipe);
    }
}
