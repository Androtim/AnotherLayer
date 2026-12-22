//! Sandboxed pure-Rust Win64 HLE extensions for `kernel32.dll` / `kernelbase.dll`
//! batch 6 targeting Godot 4.8 standalone Linux PE64 runtime requirements.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/stringapiset/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/consoleapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processenv/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/

use super::{
    default_os_ext, read_wstr_bounded, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
};
use crate::sys_services::GuestSystemInfo;
use crate::vfs::{VfsHandle, VfsRouter};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU16, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `godot_kernel32_batch6` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";

const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_BAD_LENGTH: u32 = 24;

const CSTR_LESS_THAN: i32 = 1;
const CSTR_EQUAL: i32 = 2;
const CSTR_GREATER_THAN: i32 = 3;

const DRIVE_UNKNOWN: u32 = 0;
const DRIVE_NO_ROOT_DIR: u32 = 1;
const DRIVE_FIXED: u32 = 3;

const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
const STD_ERROR_HANDLE: u32 = (-12i32) as u32;

const DEFAULT_STD_INPUT_HANDLE: usize = 0x10;
const DEFAULT_STD_OUTPUT_HANDLE: usize = 0x11;
const DEFAULT_STD_ERROR_HANDLE: usize = 0x12;

const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
const MAXIMUM_PROCESSORS: u32 = 64;

const DEFAULT_CONSOLE_CP: u32 = 65001;
const DEFAULT_CONSOLE_ATTRIBUTES: u16 = 0x0007;
const DEFAULT_UI_LANGUAGE_EN_US: u16 = 0x0409;
const DEFAULT_VIRTUAL_PID: u32 = 1000;

/// Virtual drives exposed in sandbox (`C:`, `D:`, `T:`).
const DEFAULT_LOGICAL_DRIVE_MASK: u32 = (1 << 2) | (1 << 3) | (1 << 19);
const SANDBOX_VOLUME_NAME: &str = "AnotherLayer";
const SANDBOX_FILESYSTEM_NAME: &str = "NTFS";
const SANDBOX_VOLUME_SERIAL: u32 = 0x414C_4653; // "ALFS"
const SANDBOX_MAX_COMPONENT_LEN: u32 = 255;
// FILE_CASE_PRESERVED_NAMES | FILE_UNICODE_ON_DISK
const SANDBOX_FILESYSTEM_FLAGS: u32 = 0x0000_0006;

const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;
const DAYS_1601_TO_1970: i64 = 134_774;
const TICKS_PER_MILLISECOND: u64 = 10_000;
const TICKS_PER_SECOND: u64 = 10_000_000;
const TICKS_PER_DAY: u64 = 86_400 * TICKS_PER_SECOND;
const TICKS_PER_MINUTE: i64 = 60 * TICKS_PER_SECOND as i64;
const MAX_SYSTEM_YEAR: u16 = 30827;

/// Win32 `FILETIME` layout (8 bytes, little-endian low/high 32-bit parts).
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
    const fn to_u64(self) -> u64 {
        ((self.dw_high_date_time as u64) << 32) | (self.dw_low_date_time as u64)
    }
}

/// Win32 `SYSTEMTIME` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SystemTimeWin32 {
    pub w_year: u16,
    pub w_month: u16,
    pub w_day_of_week: u16,
    pub w_day: u16,
    pub w_hour: u16,
    pub w_minute: u16,
    pub w_second: u16,
    pub w_milliseconds: u16,
}

const _: () = assert!(std::mem::size_of::<SystemTimeWin32>() == 16);

/// Win32 `COORD` layout (4 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Coord {
    pub x: i16,
    pub y: i16,
}

const _: () = assert!(std::mem::size_of::<Coord>() == 4);

/// Win32 `SMALL_RECT` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SmallRect {
    pub left: i16,
    pub top: i16,
    pub right: i16,
    pub bottom: i16,
}

const _: () = assert!(std::mem::size_of::<SmallRect>() == 8);

/// Win32 `CONSOLE_SCREEN_BUFFER_INFO` layout (22 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ConsoleScreenBufferInfo {
    pub dw_size: Coord,
    pub dw_cursor_position: Coord,
    pub w_attributes: u16,
    pub sr_window: SmallRect,
    pub dw_maximum_window_size: Coord,
}

const _: () = assert!(std::mem::size_of::<ConsoleScreenBufferInfo>() == 22);

/// Optional runtime hooks registered by `al-runtime` so `GetFileTime`, `GlobalSize`,
/// `GetCurrentProcessorNumber`, and `GetConsoleProcessList` inspect live runtime handles.
pub struct GodotKernel32Batch6RuntimeHooks {
    pub query_file_times: fn(handle: u64) -> Option<(u64, u64, u64)>,
    pub heap_alloc_size: fn(ptr: *const c_void) -> Option<usize>,
    pub current_thread_id: fn() -> u32,
    pub current_process_id: fn() -> u32,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotKernel32Batch6RuntimeHooks>> =
    RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_kernel32_batch6`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotKernel32Batch6RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotKernel32Batch6RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[derive(Debug, Default)]
struct PathAliasTable {
    long_to_short: BTreeMap<String, String>,
    short_to_long: BTreeMap<String, String>,
    used_short_segments: BTreeMap<String, u32>,
}

/// Thread-safe state for `godot_kernel32_batch6` standalone Win64 HLE handlers.
#[derive(Debug)]
pub struct GodotKernel32Batch6State {
    error_mode: AtomicU32,
    local_bias_minutes: AtomicI32,
    fixed_clock_100ns: Mutex<Option<u64>>,
    logical_drive_mask: AtomicU32,
    std_input: AtomicUsize,
    std_output: AtomicUsize,
    std_error: AtomicUsize,
    console_attached: AtomicBool,
    console_attributes: AtomicU16,
    console_input_cp: AtomicU32,
    console_output_cp: AtomicU32,
    ignore_ctrl_c: AtomicBool,
    ctrl_handlers: Mutex<Vec<usize>>,
    thread_affinity_masks: Mutex<BTreeMap<usize, usize>>,
    thread_ideal_processors: Mutex<BTreeMap<usize, u32>>,
    path_aliases: Mutex<PathAliasTable>,
    file_attribute_overrides: Mutex<BTreeMap<String, u32>>,
    test_file_times: Mutex<BTreeMap<u64, (u64, u64, u64)>>,
    test_global_sizes: Mutex<BTreeMap<usize, usize>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    fallback_recorder: FlightRecorder,
}

impl Default for GodotKernel32Batch6State {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotKernel32Batch6State {
    /// Creates an isolated, sandboxed state container for `godot_kernel32_batch6`.
    #[must_use]
    pub fn new() -> Self {
        let fallback_recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-godot-kernel32-batch6",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        Self {
            error_mode: AtomicU32::new(0),
            local_bias_minutes: AtomicI32::new(0),
            fixed_clock_100ns: Mutex::new(None),
            logical_drive_mask: AtomicU32::new(DEFAULT_LOGICAL_DRIVE_MASK),
            std_input: AtomicUsize::new(DEFAULT_STD_INPUT_HANDLE),
            std_output: AtomicUsize::new(DEFAULT_STD_OUTPUT_HANDLE),
            std_error: AtomicUsize::new(DEFAULT_STD_ERROR_HANDLE),
            console_attached: AtomicBool::new(false),
            console_attributes: AtomicU16::new(DEFAULT_CONSOLE_ATTRIBUTES),
            console_input_cp: AtomicU32::new(DEFAULT_CONSOLE_CP),
            console_output_cp: AtomicU32::new(DEFAULT_CONSOLE_CP),
            ignore_ctrl_c: AtomicBool::new(false),
            ctrl_handlers: Mutex::new(Vec::new()),
            thread_affinity_masks: Mutex::new(BTreeMap::new()),
            thread_ideal_processors: Mutex::new(BTreeMap::new()),
            path_aliases: Mutex::new(PathAliasTable::default()),
            file_attribute_overrides: Mutex::new(BTreeMap::new()),
            test_file_times: Mutex::new(BTreeMap::new()),
            test_global_sizes: Mutex::new(BTreeMap::new()),
            attached_vfs: RwLock::new(None),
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

    /// Attaches a sandboxed [`VfsRouter`] for path validation, `GetFileTime`, and `SetFileAttributesW`.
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

    /// Detaches runtime-scoped hooks and resets per-run stdio/console overrides on exit.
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
        self.std_input
            .store(DEFAULT_STD_INPUT_HANDLE, Ordering::Release);
        self.std_output
            .store(DEFAULT_STD_OUTPUT_HANDLE, Ordering::Release);
        self.std_error
            .store(DEFAULT_STD_ERROR_HANDLE, Ordering::Release);
        self.console_attached.store(false, Ordering::Release);
        self.console_attributes
            .store(DEFAULT_CONSOLE_ATTRIBUTES, Ordering::Release);
        self.console_input_cp
            .store(DEFAULT_CONSOLE_CP, Ordering::Release);
        self.console_output_cp
            .store(DEFAULT_CONSOLE_CP, Ordering::Release);
    }

    /// Returns the currently active `STD_INPUT_HANDLE` / `STD_OUTPUT_HANDLE` / `STD_ERROR_HANDLE`.
    #[must_use]
    pub fn get_std_handle(&self, std_id: i32) -> *mut c_void {
        match std_id {
            -10 => self.std_input.load(Ordering::Acquire) as *mut c_void,
            -11 => self.std_output.load(Ordering::Acquire) as *mut c_void,
            -12 => self.std_error.load(Ordering::Acquire) as *mut c_void,
            _ => usize::MAX as *mut c_void,
        }
    }

    /// Returns the process error mode configured by `SetErrorMode`.
    #[must_use]
    pub fn current_error_mode(&self) -> u32 {
        self.error_mode.load(Ordering::Acquire)
    }

    /// Returns the console output code page configured by `SetConsoleOutputCP`.
    #[must_use]
    pub fn console_output_cp(&self) -> u32 {
        self.console_output_cp.load(Ordering::Acquire)
    }

    /// Returns the console input code page configured by `SetConsoleCP`.
    #[must_use]
    pub fn console_input_cp(&self) -> u32 {
        self.console_input_cp.load(Ordering::Acquire)
    }

    /// Returns the current console text attribute word configured by `SetConsoleTextAttribute`.
    #[must_use]
    pub fn console_attributes(&self) -> u16 {
        self.console_attributes.load(Ordering::Acquire)
    }

    /// Returns whether a console is currently marked attached.
    #[must_use]
    pub fn is_console_attached(&self) -> bool {
        self.console_attached.load(Ordering::Acquire)
    }

    /// Sets or clears whether a console is attached (used by tests and console setup).
    pub fn set_console_attached(&self, attached: bool) {
        self.console_attached.store(attached, Ordering::Release);
    }

    /// Returns the count of registered console control handler callbacks.
    #[must_use]
    pub fn ctrl_handler_count(&self) -> usize {
        self.ctrl_handlers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns whether `SetConsoleCtrlHandler(NULL, TRUE)` is currently ignoring Ctrl-C.
    #[must_use]
    pub fn ignores_ctrl_c(&self) -> bool {
        self.ignore_ctrl_c.load(Ordering::Acquire)
    }

    /// Overrides the UTC-to-local bias in minutes (`0` = UTC default) for deterministic tests.
    pub fn set_local_bias_minutes(&self, bias_minutes: i32) {
        self.local_bias_minutes
            .store(bias_minutes, Ordering::Release);
    }

    /// Pins the virtual wall clock to a fixed 100-ns `FILETIME` value (`None` uses live UTC clock).
    pub fn set_fixed_clock_100ns(&self, filetime: Option<u64>) {
        *self
            .fixed_clock_100ns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = filetime;
    }

    /// Registers synthetic `(created, accessed, modified)` file timestamps for standalone testing.
    pub fn register_test_file_times(
        &self,
        handle: u64,
        created: u64,
        accessed: u64,
        modified: u64,
    ) {
        self.test_file_times
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, (created, accessed, modified));
    }

    /// Registers a synthetic `GlobalSize` allocation entry for standalone testing.
    pub fn register_test_global_size(&self, ptr: *const c_void, size: usize) {
        self.test_global_sizes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ptr as usize, size);
    }

    /// Returns the sandboxed file attributes stored by `SetFileAttributesW`, if recorded.
    #[must_use]
    pub fn recorded_file_attributes(&self, guest_path: &str) -> Option<u32> {
        let key = normalize_guest_key(guest_path);
        self.file_attribute_overrides
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .copied()
    }

    fn set_last_error(&self, code: u32) {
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

    fn current_pid(&self) -> u32 {
        active_hooks().map_or(DEFAULT_VIRTUAL_PID, |hk| (hk.current_process_id)())
    }

    fn current_utc_filetime_100ns(&self) -> u64 {
        if let Some(fixed) = *self
            .fixed_clock_100ns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return fixed;
        }
        system_time_to_filetime_100ns(Some(SystemTime::now()))
    }

    // ---- Error mode & string compare ----

    /// `SetErrorMode` updating the sandboxed process error-mode bitmask and returning the prior mode.
    pub fn set_error_mode(&self, u_mode: u32) -> u32 {
        self.record_call(KERNEL32_DLL, "SetErrorMode", HleCallDisposition::Handled);
        self.error_mode.swap(u_mode, Ordering::AcqRel)
    }

    /// `CompareStringOrdinal` performing binary (or 1-to-1 invariant uppercase) UTF-16 comparisons.
    ///
    /// # Safety
    /// Caller must provide valid guest string pointers for the requested lengths or `-1` NUL-terminated.
    pub unsafe fn compare_string_ordinal(
        &self,
        lp_string1: *const u16,
        cch_count1: i32,
        lp_string2: *const u16,
        cch_count2: i32,
        b_ignore_case: i32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "CompareStringOrdinal",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_string1)
            || !is_valid_guest_ptr(lp_string2)
            || cch_count1 < -1
            || cch_count2 < -1
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let s1 = unsafe { read_ordinal_units(lp_string1, cch_count1) };
        let s2 = unsafe { read_ordinal_units(lp_string2, cch_count2) };
        let ignore_case = b_ignore_case != 0;

        let common = s1.len().min(s2.len());
        for i in 0..common {
            let a = if ignore_case {
                ordinal_upper_u16(s1[i])
            } else {
                s1[i]
            };
            let b = if ignore_case {
                ordinal_upper_u16(s2[i])
            } else {
                s2[i]
            };
            match a.cmp(&b) {
                std::cmp::Ordering::Less => {
                    self.set_last_error(0);
                    return CSTR_LESS_THAN;
                }
                std::cmp::Ordering::Greater => {
                    self.set_last_error(0);
                    return CSTR_GREATER_THAN;
                }
                std::cmp::Ordering::Equal => {}
            }
        }
        self.set_last_error(0);
        match s1.len().cmp(&s2.len()) {
            std::cmp::Ordering::Less => CSTR_LESS_THAN,
            std::cmp::Ordering::Equal => CSTR_EQUAL,
            std::cmp::Ordering::Greater => CSTR_GREATER_THAN,
        }
    }

    // ---- File & system time ----

    /// `GetFileTime` querying created/accessed/modified timestamps for an open file handle.
    ///
    /// # Safety
    /// Non-null `FileTime` output pointers must point to writable 8-byte guest buffers.
    pub unsafe fn get_file_time(
        &self,
        h_file: *mut c_void,
        lp_creation_time: *mut FileTime,
        lp_last_access_time: *mut FileTime,
        lp_last_write_time: *mut FileTime,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "GetFileTime", HleCallDisposition::Handled);
        for out in [lp_creation_time, lp_last_access_time, lp_last_write_time] {
            if !out.is_null() && !is_valid_guest_ptr(out) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        }
        let h = h_file as usize as u64;
        if h_file.is_null()
            || (h_file as usize) == usize::MAX
            || matches!(
                h as usize,
                DEFAULT_STD_INPUT_HANDLE | DEFAULT_STD_OUTPUT_HANDLE | DEFAULT_STD_ERROR_HANDLE
            )
        {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let times = active_hooks()
            .and_then(|hk| (hk.query_file_times)(h))
            .or_else(|| {
                self.vfs().and_then(|vfs| {
                    vfs.resolve_open_handle(VfsHandle(h))
                        .ok()
                        .and_then(|(host, _)| query_host_file_times(&host))
                })
            })
            .or_else(|| {
                self.test_file_times
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&h)
                    .copied()
            });
        let Some((ct, at, wt)) = times else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        if !lp_creation_time.is_null() {
            unsafe { ptr::write_unaligned(lp_creation_time, FileTime::from_u64(ct)) };
        }
        if !lp_last_access_time.is_null() {
            unsafe { ptr::write_unaligned(lp_last_access_time, FileTime::from_u64(at)) };
        }
        if !lp_last_write_time.is_null() {
            unsafe { ptr::write_unaligned(lp_last_write_time, FileTime::from_u64(wt)) };
        }
        self.set_last_error(0);
        1
    }

    /// `SystemTimeToFileTime` converting a Gregorian `SYSTEMTIME` to a 64-bit `FILETIME`.
    ///
    /// # Safety
    /// Caller must provide valid guest pointers for both arguments.
    pub unsafe fn system_time_to_file_time(
        &self,
        lp_system_time: *const SystemTimeWin32,
        lp_file_time: *mut FileTime,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SystemTimeToFileTime",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_system_time) || !is_valid_guest_ptr(lp_file_time) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let st = unsafe { ptr::read_unaligned(lp_system_time) };
        let Some(ticks) = systemtime_to_filetime_ticks(st) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        unsafe { ptr::write_unaligned(lp_file_time, FileTime::from_u64(ticks)) };
        self.set_last_error(0);
        1
    }

    /// `FileTimeToSystemTime` converting a 64-bit `FILETIME` to Gregorian `SYSTEMTIME`.
    ///
    /// # Safety
    /// Caller must provide valid guest pointers for both arguments.
    pub unsafe fn file_time_to_system_time(
        &self,
        lp_file_time: *const FileTime,
        lp_system_time: *mut SystemTimeWin32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "FileTimeToSystemTime",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_file_time) || !is_valid_guest_ptr(lp_system_time) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let ft = unsafe { ptr::read_unaligned(lp_file_time) };
        let Some(st) = filetime_ticks_to_systemtime(ft.to_u64()) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        unsafe { ptr::write_unaligned(lp_system_time, st) };
        self.set_last_error(0);
        1
    }

    /// `FileTimeToLocalFileTime` applying the sandboxed timezone bias (UTC by default).
    ///
    /// # Safety
    /// Caller must provide valid guest pointers for both arguments.
    pub unsafe fn file_time_to_local_file_time(
        &self,
        lp_file_time: *const FileTime,
        lp_local_file_time: *mut FileTime,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "FileTimeToLocalFileTime",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_file_time) || !is_valid_guest_ptr(lp_local_file_time) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let utc = unsafe { ptr::read_unaligned(lp_file_time) }.to_u64();
        let bias = i64::from(self.local_bias_minutes.load(Ordering::Acquire));
        let delta = bias.saturating_mul(TICKS_PER_MINUTE);
        let local = (utc as i128).checked_sub(i128::from(delta));
        let Some(local_ticks) = local.and_then(|v| u64::try_from(v).ok()) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        unsafe { ptr::write_unaligned(lp_local_file_time, FileTime::from_u64(local_ticks)) };
        self.set_last_error(0);
        1
    }

    /// `CompareFileTime` comparing two 64-bit `FILETIME` values (`-1`, `0`, `1`).
    ///
    /// # Safety
    /// Caller must provide valid guest `FILETIME` pointers.
    pub unsafe fn compare_file_time(
        &self,
        lp_file_time1: *const FileTime,
        lp_file_time2: *const FileTime,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "CompareFileTime", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_file_time1) || !is_valid_guest_ptr(lp_file_time2) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let t1 = unsafe { ptr::read_unaligned(lp_file_time1) }.to_u64();
        let t2 = unsafe { ptr::read_unaligned(lp_file_time2) }.to_u64();
        match t1.cmp(&t2) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }

    /// `GetSystemTime` writing the current UTC calendar date and time.
    ///
    /// # Safety
    /// Caller must provide a valid writable `SystemTimeWin32` pointer.
    pub unsafe fn get_system_time(&self, lp_system_time: *mut SystemTimeWin32) {
        self.record_call(KERNEL32_DLL, "GetSystemTime", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_system_time) {
            return;
        }
        let ticks = self.current_utc_filetime_100ns();
        if let Some(st) = filetime_ticks_to_systemtime(ticks) {
            unsafe { ptr::write_unaligned(lp_system_time, st) };
        }
    }

    /// `GetLocalTime` writing the current sandboxed local calendar date and time (UTC default).
    ///
    /// # Safety
    /// Caller must provide a valid writable `SystemTimeWin32` pointer.
    pub unsafe fn get_local_time(&self, lp_system_time: *mut SystemTimeWin32) {
        self.record_call(KERNEL32_DLL, "GetLocalTime", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_system_time) {
            return;
        }
        let utc = self.current_utc_filetime_100ns();
        let bias = i64::from(self.local_bias_minutes.load(Ordering::Acquire));
        let delta = bias.saturating_mul(TICKS_PER_MINUTE);
        let local = (utc as i128).saturating_sub(i128::from(delta));
        let ticks = u64::try_from(local).unwrap_or(utc);
        if let Some(st) = filetime_ticks_to_systemtime(ticks) {
            unsafe { ptr::write_unaligned(lp_system_time, st) };
        }
    }

    // ---- Path, drive, and volume APIs ----

    /// `GetLogicalDrives` returning the sandboxed drive bitmask (`C:`, `D:`, `T:`).
    pub fn get_logical_drives(&self) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetLogicalDrives",
            HleCallDisposition::Handled,
        );
        self.set_last_error(0);
        self.logical_drive_mask.load(Ordering::Acquire)
    }

    /// `GetDriveTypeW` returning `DRIVE_FIXED` for sandboxed drives and rejecting unknown/UNC roots.
    ///
    /// # Safety
    /// Non-null `lp_root_path_name` must point to a NUL-terminated UTF-16LE string.
    pub unsafe fn get_drive_type_w(&self, lp_root_path_name: *const u16) -> u32 {
        self.record_call(KERNEL32_DLL, "GetDriveTypeW", HleCallDisposition::Handled);
        if lp_root_path_name.is_null() {
            return DRIVE_FIXED;
        }
        if !is_valid_guest_ptr(lp_root_path_name) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return DRIVE_UNKNOWN;
        }
        let Some(raw) = (unsafe { read_wstr_bounded(lp_root_path_name, 512) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return DRIVE_UNKNOWN;
        };
        let mask = self.logical_drive_mask.load(Ordering::Acquire);
        match parse_sandbox_drive_root(&raw, mask) {
            Some(_) => DRIVE_FIXED,
            None => DRIVE_NO_ROOT_DIR,
        }
    }

    /// `GetVolumeInformationW` returning deterministic sandbox volume metadata (zero host serial leak).
    ///
    /// # Safety
    /// Non-null input/output pointers must be valid guest buffers sized per `n_*_size` arguments.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn get_volume_information_w(
        &self,
        lp_root_path_name: *const u16,
        lp_volume_name_buffer: *mut u16,
        n_volume_name_size: u32,
        lp_volume_serial_number: *mut u32,
        lp_maximum_component_length: *mut u32,
        lp_file_system_flags: *mut u32,
        lp_file_system_name_buffer: *mut u16,
        n_file_system_name_size: u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "GetVolumeInformationW",
            HleCallDisposition::Handled,
        );
        let mask = self.logical_drive_mask.load(Ordering::Acquire);
        if lp_root_path_name.is_null() {
            // Current sandbox drive (`T:\`) is always mounted.
        } else {
            if !is_valid_guest_ptr(lp_root_path_name) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let Some(raw) = (unsafe { read_wstr_bounded(lp_root_path_name, 512) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if has_traversal_or_unc(&raw) {
                self.set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
            if parse_sandbox_drive_root(&raw, mask).is_none() {
                self.set_last_error(ERROR_PATH_NOT_FOUND);
                return 0;
            }
        }

        for ptr in [
            lp_volume_serial_number,
            lp_maximum_component_length,
            lp_file_system_flags,
        ] {
            if !ptr.is_null() && !is_valid_guest_ptr(ptr) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        }

        let vol_units: Vec<u16> = SANDBOX_VOLUME_NAME.encode_utf16().collect();
        if !lp_volume_name_buffer.is_null() {
            if !is_valid_guest_ptr(lp_volume_name_buffer) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if (n_volume_name_size as usize) < vol_units.len() + 1 {
                self.set_last_error(ERROR_BAD_LENGTH);
                return 0;
            }
        }

        let fs_units: Vec<u16> = SANDBOX_FILESYSTEM_NAME.encode_utf16().collect();
        if !lp_file_system_name_buffer.is_null() {
            if !is_valid_guest_ptr(lp_file_system_name_buffer) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if (n_file_system_name_size as usize) < fs_units.len() + 1 {
                self.set_last_error(ERROR_BAD_LENGTH);
                return 0;
            }
        }

        if !lp_volume_name_buffer.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(
                    vol_units.as_ptr(),
                    lp_volume_name_buffer,
                    vol_units.len(),
                );
                *lp_volume_name_buffer.add(vol_units.len()) = 0;
            }
        }
        if !lp_volume_serial_number.is_null() {
            unsafe { ptr::write_unaligned(lp_volume_serial_number, SANDBOX_VOLUME_SERIAL) };
        }
        if !lp_maximum_component_length.is_null() {
            unsafe { ptr::write_unaligned(lp_maximum_component_length, SANDBOX_MAX_COMPONENT_LEN) };
        }
        if !lp_file_system_flags.is_null() {
            unsafe { ptr::write_unaligned(lp_file_system_flags, SANDBOX_FILESYSTEM_FLAGS) };
        }
        if !lp_file_system_name_buffer.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(
                    fs_units.as_ptr(),
                    lp_file_system_name_buffer,
                    fs_units.len(),
                );
                *lp_file_system_name_buffer.add(fs_units.len()) = 0;
            }
        }
        self.set_last_error(0);
        1
    }

    /// `GetShortPathNameW` normalizing sandboxed paths into deterministic 8.3 short forms.
    ///
    /// # Safety
    /// Caller must provide valid guest UTF-16LE pointers (`lpsz_short_path` may be null when probing size).
    pub unsafe fn get_short_path_name_w(
        &self,
        lpsz_long_path: *const u16,
        lpsz_short_path: *mut u16,
        cch_buffer: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetShortPathNameW",
            HleCallDisposition::Handled,
        );
        let Some(norm_long) = (unsafe { self.validate_and_normalize_path(lpsz_long_path) }) else {
            return 0;
        };
        let key = norm_long.to_ascii_lowercase();
        let short_path = {
            let mut table = self
                .path_aliases
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = table.long_to_short.get(&key) {
                existing.clone()
            } else {
                let generated = build_short_path(&norm_long, &mut table.used_short_segments);
                let short_key = generated.to_ascii_lowercase();
                table.long_to_short.insert(key, generated.clone());
                table.short_to_long.insert(short_key, norm_long);
                generated
            }
        };
        unsafe { self.write_path_result_w(&short_path, lpsz_short_path, cch_buffer) }
    }

    /// `GetLongPathNameW` expanding sandboxed 8.3 short paths back into normalized long paths.
    ///
    /// # Safety
    /// Caller must provide valid guest UTF-16LE pointers (`lpsz_long_path` may be null when probing size).
    pub unsafe fn get_long_path_name_w(
        &self,
        lpsz_short_path: *const u16,
        lpsz_long_path: *mut u16,
        cch_buffer: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetLongPathNameW",
            HleCallDisposition::Handled,
        );
        let Some(norm_input) = (unsafe { self.validate_and_normalize_path(lpsz_short_path) })
        else {
            return 0;
        };
        let key = norm_input.to_ascii_lowercase();
        let long_path = {
            let table = self
                .path_aliases
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            table.short_to_long.get(&key).cloned().unwrap_or(norm_input)
        };
        unsafe { self.write_path_result_w(&long_path, lpsz_long_path, cch_buffer) }
    }

    unsafe fn validate_and_normalize_path(&self, ptr: *const u16) -> Option<String> {
        if !is_valid_guest_ptr(ptr) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return None;
        }
        let Some(raw) = (unsafe { read_wstr_bounded(ptr, 2048) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return None;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return None;
        }
        if has_traversal_or_unc(trimmed) {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return None;
        }

        let (prefix_extended, body) = if let Some(rest) = trimmed
            .strip_prefix(r"\\?\")
            .or_else(|| trimmed.strip_prefix("//?/"))
        {
            (true, rest)
        } else {
            (false, trimmed)
        };
        let normalized = normalize_slashes(body);

        let drive_mask = self.logical_drive_mask.load(Ordering::Acquire);
        if let Some(drive_letter) = extract_drive_letter(&normalized) {
            let bit = 1u32 << (drive_letter - b'A');
            if (drive_mask & bit) == 0 {
                self.set_last_error(ERROR_PATH_NOT_FOUND);
                return None;
            }
            if let Some(vfs) = self.vfs() {
                let probe_root = format!("{}:\\", drive_letter as char);
                if vfs.resolve_guest_path(&probe_root).is_ok() {
                    let key = normalized.to_ascii_lowercase();
                    let alias_known = {
                        let table = self
                            .path_aliases
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        table.short_to_long.contains_key(&key)
                            || table.long_to_short.contains_key(&key)
                    };
                    if !alias_known {
                        match vfs.resolve_guest_path(&normalized) {
                            Ok((_, host)) if host.exists() => {}
                            Ok(_) => {
                                self.set_last_error(ERROR_FILE_NOT_FOUND);
                                return None;
                            }
                            Err(_) => {
                                self.set_last_error(ERROR_ACCESS_DENIED);
                                return None;
                            }
                        }
                    }
                }
            }
        }

        if prefix_extended {
            Some(format!(r"\\?\{normalized}"))
        } else {
            Some(normalized)
        }
    }

    unsafe fn write_path_result_w(&self, path: &str, out_buf: *mut u16, cch_buffer: u32) -> u32 {
        let units: Vec<u16> = path.encode_utf16().collect();
        let needed_with_nul = units.len().saturating_add(1);
        if out_buf.is_null() || cch_buffer == 0 {
            self.set_last_error(0);
            return needed_with_nul as u32;
        }
        if !is_valid_guest_ptr(out_buf) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if (cch_buffer as usize) < needed_with_nul {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return needed_with_nul as u32;
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), out_buf, units.len());
            *out_buf.add(units.len()) = 0;
        }
        self.set_last_error(0);
        units.len() as u32
    }

    // ---- Console APIs ----

    /// `SetStdHandle` updating `STD_INPUT_HANDLE`, `STD_OUTPUT_HANDLE`, or `STD_ERROR_HANDLE`.
    pub fn set_std_handle(&self, n_std_handle: u32, h_handle: *mut c_void) -> i32 {
        self.record_call(KERNEL32_DLL, "SetStdHandle", HleCallDisposition::Handled);
        let target = match n_std_handle {
            STD_INPUT_HANDLE => &self.std_input,
            STD_OUTPUT_HANDLE => &self.std_output,
            STD_ERROR_HANDLE => &self.std_error,
            _ => {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };
        target.store(h_handle as usize, Ordering::Release);
        self.set_last_error(0);
        1
    }

    /// `AttachConsole` attaching to the virtual parent console or matching sandbox PID.
    pub fn attach_console(&self, dw_process_id: u32) -> i32 {
        self.record_call(KERNEL32_DLL, "AttachConsole", HleCallDisposition::Handled);
        if dw_process_id == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let pid = self.current_pid();
        if dw_process_id != ATTACH_PARENT_PROCESS && dw_process_id != pid {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if self
            .console_attached
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        self.set_last_error(0);
        1
    }

    pub(crate) fn is_valid_console_output_handle(&self, h: *mut c_void) -> bool {
        let val = h as usize;
        if h.is_null() || val == usize::MAX {
            return false;
        }
        let cur_in = self.std_input.load(Ordering::Acquire);
        if val == DEFAULT_STD_INPUT_HANDLE || (val == cur_in && cur_in != DEFAULT_STD_OUTPUT_HANDLE)
        {
            return false;
        }
        val == DEFAULT_STD_OUTPUT_HANDLE
            || val == DEFAULT_STD_ERROR_HANDLE
            || val == self.std_output.load(Ordering::Acquire)
            || val == self.std_error.load(Ordering::Acquire)
    }

    pub(crate) fn is_valid_console_input_handle(&self, h: *mut c_void) -> bool {
        let val = h as usize;
        if h.is_null() || val == usize::MAX {
            return false;
        }
        val == DEFAULT_STD_INPUT_HANDLE || val == self.std_input.load(Ordering::Acquire)
    }

    /// `GetConsoleScreenBufferInfo` returning virtual console buffer dimensions and text attributes.
    ///
    /// # Safety
    /// `lp_console_screen_buffer_info` must point to a writable 22-byte `ConsoleScreenBufferInfo`.
    pub unsafe fn get_console_screen_buffer_info(
        &self,
        h_console_output: *mut c_void,
        lp_console_screen_buffer_info: *mut ConsoleScreenBufferInfo,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "GetConsoleScreenBufferInfo",
            HleCallDisposition::Handled,
        );
        if let Some((size, cursor_pos, window, attrs)) = default_os_ext()
            .cli_batch_ext
            .console_buffer_info(h_console_output)
        {
            if !is_valid_guest_ptr(lp_console_screen_buffer_info) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let info = ConsoleScreenBufferInfo {
                dw_size: size,
                dw_cursor_position: cursor_pos,
                w_attributes: attrs,
                sr_window: window,
                dw_maximum_window_size: size,
            };
            unsafe { ptr::write_unaligned(lp_console_screen_buffer_info, info) };
            self.set_last_error(0);
            return 1;
        }
        if !self.is_valid_console_output_handle(h_console_output) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !is_valid_guest_ptr(lp_console_screen_buffer_info) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let info = ConsoleScreenBufferInfo {
            dw_size: Coord { x: 120, y: 9001 },
            dw_cursor_position: Coord { x: 0, y: 0 },
            w_attributes: self.console_attributes.load(Ordering::Acquire),
            sr_window: SmallRect {
                left: 0,
                top: 0,
                right: 119,
                bottom: 29,
            },
            dw_maximum_window_size: Coord { x: 120, y: 30 },
        };
        unsafe { ptr::write_unaligned(lp_console_screen_buffer_info, info) };
        self.set_last_error(0);
        1
    }

    /// `SetConsoleTextAttribute` updating the active virtual console foreground/background attribute.
    pub fn set_console_text_attribute(
        &self,
        h_console_output: *mut c_void,
        w_attributes: u16,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SetConsoleTextAttribute",
            HleCallDisposition::Handled,
        );
        if !self.is_valid_console_output_handle(h_console_output) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        self.console_attributes
            .store(w_attributes, Ordering::Release);
        self.set_last_error(0);
        1
    }

    /// `SetConsoleCP` updating the virtual console input code page.
    pub fn set_console_cp(&self, w_code_page_id: u32) -> i32 {
        self.record_call(KERNEL32_DLL, "SetConsoleCP", HleCallDisposition::Handled);
        if w_code_page_id == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.console_input_cp
            .store(w_code_page_id, Ordering::Release);
        self.set_last_error(0);
        1
    }

    /// `SetConsoleOutputCP` updating the virtual console output code page.
    pub fn set_console_output_cp(&self, w_code_page_id: u32) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SetConsoleOutputCP",
            HleCallDisposition::Handled,
        );
        if w_code_page_id == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.console_output_cp
            .store(w_code_page_id, Ordering::Release);
        self.set_last_error(0);
        1
    }

    /// `SetConsoleCtrlHandler` adding or removing a Ctrl handler callback or toggling Ctrl-C ignore.
    pub fn set_console_ctrl_handler(&self, handler_routine: *const c_void, add: i32) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SetConsoleCtrlHandler",
            HleCallDisposition::Handled,
        );
        if handler_routine.is_null() {
            self.ignore_ctrl_c.store(add != 0, Ordering::Release);
            self.set_last_error(0);
            return 1;
        }
        if !is_valid_guest_ptr(handler_routine) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let addr = handler_routine as usize;
        let mut handlers = self
            .ctrl_handlers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if add != 0 {
            handlers.push(addr);
            self.set_last_error(0);
            1
        } else if let Some(pos) = handlers.iter().rposition(|&h| h == addr) {
            handlers.remove(pos);
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }

    /// `GetConsoleProcessList` returning the single sandboxed process attached to the console.
    ///
    /// # Safety
    /// `lpdw_process_list` must be writable for at least `dw_process_count` `u32` elements.
    pub unsafe fn get_console_process_list(
        &self,
        lpdw_process_list: *mut u32,
        dw_process_count: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetConsoleProcessList",
            HleCallDisposition::Handled,
        );
        if dw_process_count == 0 || !is_valid_guest_ptr(lpdw_process_list) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let pid = self.current_pid();
        unsafe { ptr::write_unaligned(lpdw_process_list, pid) };
        self.set_last_error(0);
        1
    }

    // ---- CPU topology & thread affinity ----

    /// `GetCurrentProcessorNumber` returning a deterministic logical CPU index in `[0, cpus)`.
    pub fn get_current_processor_number(&self) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetCurrentProcessorNumber",
            HleCallDisposition::Handled,
        );
        let cpu_count = GuestSystemInfo::host_default()
            .number_of_processors
            .clamp(1, MAXIMUM_PROCESSORS);
        let tid = active_hooks().map_or(1, |hk| (hk.current_thread_id)());
        tid.saturating_sub(1) % cpu_count
    }

    /// `SetThreadAffinityMask` validating and storing a virtual per-thread CPU affinity mask.
    pub fn set_thread_affinity_mask(
        &self,
        h_thread: *mut c_void,
        dw_thread_affinity_mask: usize,
    ) -> usize {
        self.record_call(
            KERNEL32_DLL,
            "SetThreadAffinityMask",
            HleCallDisposition::Handled,
        );
        let h = h_thread as usize;
        if h_thread.is_null() || h == usize::MAX {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let proc_mask = GuestSystemInfo::host_default().active_processor_mask as usize;
        if dw_thread_affinity_mask == 0 || (dw_thread_affinity_mask & !proc_mask) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut map = self
            .thread_affinity_masks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = map.insert(h, dw_thread_affinity_mask).unwrap_or(proc_mask);
        self.set_last_error(0);
        prev
    }

    /// `SetThreadIdealProcessor` validating and storing a virtual per-thread ideal CPU index.
    pub fn set_thread_ideal_processor(
        &self,
        h_thread: *mut c_void,
        dw_ideal_processor: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "SetThreadIdealProcessor",
            HleCallDisposition::Handled,
        );
        let h = h_thread as usize;
        if h_thread.is_null() || h == usize::MAX {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return u32::MAX;
        }
        let cpu_count = GuestSystemInfo::host_default()
            .number_of_processors
            .clamp(1, MAXIMUM_PROCESSORS);
        if dw_ideal_processor > MAXIMUM_PROCESSORS
            || (dw_ideal_processor < MAXIMUM_PROCESSORS && dw_ideal_processor >= cpu_count)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let mut map = self
            .thread_ideal_processors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = *map.get(&h).unwrap_or(&0);
        if dw_ideal_processor < MAXIMUM_PROCESSORS {
            map.insert(h, dw_ideal_processor);
        }
        self.set_last_error(0);
        prev
    }

    // ---- File API mode, GlobalSize, SetFileAttributesW, UI language ----

    /// `AreFileApisANSI` reporting ANSI 8-bit file API mode (`TRUE`).
    pub fn are_file_apis_ansi(&self) -> i32 {
        self.record_call(KERNEL32_DLL, "AreFileApisANSI", HleCallDisposition::Handled);
        1
    }

    /// `GlobalSize` querying the byte size of an allocated `GlobalAlloc` / `HeapAlloc` block.
    pub fn global_size(&self, h_mem: *const c_void) -> usize {
        self.record_call(KERNEL32_DLL, "GlobalSize", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(h_mem) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let size = active_hooks()
            .and_then(|hk| (hk.heap_alloc_size)(h_mem))
            .or_else(|| {
                self.test_global_sizes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&(h_mem as usize))
                    .copied()
            });
        if let Some(bytes) = size {
            self.set_last_error(0);
            bytes
        } else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }

    /// `SetFileAttributesW` updating sandboxed file attributes strictly inside mounted `VfsRouter`.
    ///
    /// # Safety
    /// `lp_file_name` must point to a NUL-terminated UTF-16LE guest string.
    pub unsafe fn set_file_attributes_w(
        &self,
        lp_file_name: *const u16,
        dw_file_attributes: u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "SetFileAttributesW",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_file_name) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(raw) = (unsafe { read_wstr_bounded(lp_file_name, 2048) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if has_traversal_or_unc(trimmed) {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let stripped = strip_dos_device_prefix(trimmed);
        let Ok((_, host_path)) = vfs.resolve_guest_path(stripped) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok(meta) = fs::metadata(&host_path) else {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };
        let mut perms = meta.permissions();
        let want_readonly = (dw_file_attributes & FILE_ATTRIBUTE_READONLY) != 0;
        if perms.readonly() != want_readonly {
            perms.set_readonly(want_readonly);
            if let Err(err) = fs::set_permissions(&host_path, perms) {
                self.set_last_error(io_err_to_win32(&err));
                return 0;
            }
        }
        let effective = if meta.is_dir() {
            (dw_file_attributes & !FILE_ATTRIBUTE_NORMAL) | FILE_ATTRIBUTE_DIRECTORY
        } else if dw_file_attributes == 0 {
            FILE_ATTRIBUTE_NORMAL
        } else {
            dw_file_attributes & !FILE_ATTRIBUTE_DIRECTORY
        };
        self.file_attribute_overrides
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(normalize_guest_key(stripped), effective);
        self.set_last_error(0);
        1
    }

    /// `GetUserDefaultUILanguage` returning deterministic `en-US` (`0x0409`).
    pub fn get_user_default_ui_language(&self) -> u16 {
        self.record_call(
            KERNEL32_DLL,
            "GetUserDefaultUILanguage",
            HleCallDisposition::Handled,
        );
        DEFAULT_UI_LANGUAGE_EN_US
    }
}

// ---- Pure-Rust helpers ----

unsafe fn read_ordinal_units(ptr: *const u16, cch: i32) -> Vec<u16> {
    if cch >= 0 {
        let len = (cch as usize).min(1_048_576);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            // SAFETY: Caller passed a guest UTF-16 buffer of `cch` code units.
            out.push(unsafe { ptr::read_unaligned(ptr.add(i)) });
        }
        out
    } else {
        let mut out = Vec::new();
        for i in 0..1_048_576 {
            // SAFETY: Caller passed a NUL-terminated UTF-16 string (`cch == -1`).
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            out.push(u);
        }
        out
    }
}

fn ordinal_upper_u16(unit: u16) -> u16 {
    if unit <= 0x7F {
        let b = unit as u8;
        if b.is_ascii_lowercase() {
            u16::from(b - 32)
        } else {
            unit
        }
    } else if let Some(ch) = char::from_u32(u32::from(unit)) {
        let mut up = ch.to_uppercase();
        match (up.next(), up.next()) {
            (Some(c1), None) if (c1 as u32) <= 0xFFFF => c1 as u16,
            _ => unit,
        }
    } else {
        unit
    }
}

fn is_leap_year(year: u16) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: u16, month: u16) -> u16 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Converts Gregorian `(year, month, day)` to days since `1970-01-01` (Howard Hinnant civil algorithm).
fn days_from_civil(year: i64, month: u16, day: u16) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Converts days since `1970-01-01` to Gregorian `(year, month, day)`.
fn civil_from_days(days_since_1970: i64) -> (i64, u16, u16) {
    let z = days_since_1970 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u16, d as u16)
}

#[must_use]
pub fn systemtime_to_filetime_ticks(st: SystemTimeWin32) -> Option<u64> {
    if !(1601..=MAX_SYSTEM_YEAR).contains(&st.w_year) || !(1..=12).contains(&st.w_month) {
        return None;
    }
    let dim = days_in_month(st.w_year, st.w_month);
    if !(1..=dim).contains(&st.w_day)
        || st.w_hour > 23
        || st.w_minute > 59
        || st.w_second > 59
        || st.w_milliseconds > 999
    {
        return None;
    }
    let days_1970 = days_from_civil(i64::from(st.w_year), st.w_month, st.w_day);
    let days_1601 = u64::try_from(days_1970 + DAYS_1601_TO_1970).ok()?;
    let day_secs =
        u64::from(st.w_hour) * 3600 + u64::from(st.w_minute) * 60 + u64::from(st.w_second);
    let ticks = days_1601
        .checked_mul(TICKS_PER_DAY)?
        .checked_add(day_secs * TICKS_PER_SECOND)?
        .checked_add(u64::from(st.w_milliseconds) * TICKS_PER_MILLISECOND)?;
    (ticks <= i64::MAX as u64).then_some(ticks)
}

#[must_use]
pub fn filetime_ticks_to_systemtime(ticks: u64) -> Option<SystemTimeWin32> {
    if ticks > i64::MAX as u64 {
        return None;
    }
    let days_1601 = ticks / TICKS_PER_DAY;
    let rem_ticks = ticks % TICKS_PER_DAY;
    let total_ms = rem_ticks / TICKS_PER_MILLISECOND;
    let ms = (total_ms % 1000) as u16;
    let total_secs = total_ms / 1000;
    let sec = (total_secs % 60) as u16;
    let min = ((total_secs / 60) % 60) as u16;
    let hour = (total_secs / 3600) as u16;

    let days_1970 = (days_1601 as i64) - DAYS_1601_TO_1970;
    let (year, month, day) = civil_from_days(days_1970);
    if !(1601..=i64::from(MAX_SYSTEM_YEAR)).contains(&year) {
        return None;
    }
    // 1601-01-01 was Monday (1 in 0=Sun..6=Sat).
    let dow = ((days_1601 + 1) % 7) as u16;
    Some(SystemTimeWin32 {
        w_year: year as u16,
        w_month: month,
        w_day_of_week: dow,
        w_day: day,
        w_hour: hour,
        w_minute: min,
        w_second: sec,
        w_milliseconds: ms,
    })
}

fn system_time_to_filetime_100ns(ts: Option<SystemTime>) -> u64 {
    let dur = ts
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    let ticks = (dur.as_secs().saturating_mul(TICKS_PER_SECOND))
        .saturating_add(u64::from(dur.subsec_nanos() / 100));
    WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add(ticks)
}

fn query_host_file_times(host_path: &Path) -> Option<(u64, u64, u64)> {
    let meta = fs::metadata(host_path).ok()?;
    let ct = system_time_to_filetime_100ns(meta.created().ok());
    let at = system_time_to_filetime_100ns(meta.accessed().ok());
    let wt = system_time_to_filetime_100ns(meta.modified().ok());
    Some((ct, at, wt))
}

#[must_use]
pub fn has_traversal_or_unc(raw: &str) -> bool {
    let norm = raw.replace('\\', "/");
    if let Some(after) = norm.strip_prefix("//") {
        if !after.starts_with("?/") {
            return true;
        }
    }
    norm.split('/').any(|seg| seg == "..")
}

fn strip_dos_device_prefix(raw: &str) -> &str {
    raw.strip_prefix(r"\\?\")
        .or_else(|| raw.strip_prefix("//?/"))
        .or_else(|| raw.strip_prefix(r"\??\"))
        .unwrap_or(raw)
}

#[must_use]
pub fn normalize_slashes(raw: &str) -> String {
    let replaced = raw.replace('/', "\\");
    let mut out = String::with_capacity(replaced.len());
    let mut prev_sep = false;
    for ch in replaced.chars() {
        if ch == '\\' {
            if !prev_sep {
                out.push('\\');
                prev_sep = true;
            }
        } else {
            out.push(ch);
            prev_sep = false;
        }
    }
    let bytes = out.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let upper = bytes[0].to_ascii_uppercase() as char;
        format!("{upper}{}", &out[1..])
    } else {
        out
    }
}

fn normalize_guest_key(raw: &str) -> String {
    normalize_slashes(strip_dos_device_prefix(raw.trim())).to_ascii_lowercase()
}

fn extract_drive_letter(norm: &str) -> Option<u8> {
    let b = norm.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        Some(b[0].to_ascii_uppercase())
    } else {
        None
    }
}

#[must_use]
pub fn parse_sandbox_drive_root(raw: &str, drive_mask: u32) -> Option<u8> {
    if has_traversal_or_unc(raw) {
        return None;
    }
    let stripped = strip_dos_device_prefix(raw.trim());
    let norm = normalize_slashes(stripped);
    if norm == "\\" {
        return Some(b'T');
    }
    let b = norm.as_bytes();
    if b.len() >= 2
        && b[0].is_ascii_alphabetic()
        && b[1] == b':'
        && (b.len() == 2 || norm.ends_with(":\\"))
    {
        let letter = b[0].to_ascii_uppercase();
        let bit = 1u32 << (letter - b'A');
        if (drive_mask & bit) != 0 {
            return Some(letter);
        }
    }
    None
}

#[must_use]
pub fn is_valid_83_segment(seg: &str) -> bool {
    if seg.is_empty() || seg == "." || seg == ".." {
        return true;
    }
    if seg.contains(' ') || !seg.is_ascii() {
        return false;
    }
    let mut parts = seg.split('.');
    let Some(stem) = parts.next() else {
        return false;
    };
    let ext = parts.next();
    if parts.next().is_some() || stem.is_empty() || stem.len() > 8 {
        return false;
    }
    if let Some(e) = ext {
        if e.len() > 3 {
            return false;
        }
    }
    true
}

fn shorten_segment(dir_key: &str, seg: &str, used: &mut BTreeMap<String, u32>) -> String {
    if is_valid_83_segment(seg) {
        return seg.to_owned();
    }
    let (raw_stem, raw_ext) = match seg.rfind('.') {
        Some(idx) if idx > 0 => (&seg[..idx], Some(&seg[idx + 1..])),
        _ => (seg, None),
    };
    let clean_stem: String = raw_stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .map(|c| c.to_ascii_uppercase())
        .collect();
    let base_stem = if clean_stem.is_empty() {
        "ITEM".to_owned()
    } else {
        clean_stem.chars().take(6).collect()
    };
    let clean_ext: String = raw_ext
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .map(|c| c.to_ascii_uppercase())
        .take(3)
        .collect();

    let counter_key = if clean_ext.is_empty() {
        format!("{dir_key}\\{base_stem}")
    } else {
        format!("{dir_key}\\{base_stem}.{clean_ext}")
    };
    let ordinal = used.entry(counter_key).or_insert(0);
    *ordinal += 1;
    let suffix = *ordinal;
    let stem_budget = if suffix >= 10 { 5 } else { 6 };
    let trunc_stem: String = base_stem.chars().take(stem_budget).collect();
    if clean_ext.is_empty() {
        format!("{trunc_stem}~{suffix}")
    } else {
        format!("{trunc_stem}~{suffix}.{clean_ext}")
    }
}

pub fn build_short_path(norm_long: &str, used: &mut BTreeMap<String, u32>) -> String {
    let (prefix, body) = if let Some(rest) = norm_long.strip_prefix(r"\\?\") {
        (r"\\?\", rest)
    } else {
        ("", norm_long)
    };
    let trailing_slash = body.ends_with('\\') && body.len() > 3;
    let mut parts: Vec<&str> = body.split('\\').collect();
    let mut out_parts: Vec<String> = Vec::with_capacity(parts.len());
    let mut dir_key = String::new();
    for (idx, seg) in parts.drain(..).enumerate() {
        if idx == 0 && seg.len() == 2 && seg.as_bytes()[1] == b':' {
            dir_key.push_str(&seg.to_ascii_lowercase());
            out_parts.push(seg.to_owned());
            continue;
        }
        if seg.is_empty() {
            out_parts.push(String::new());
            continue;
        }
        let short_seg = shorten_segment(&dir_key, seg, used);
        dir_key.push('\\');
        dir_key.push_str(&seg.to_ascii_lowercase());
        out_parts.push(short_seg);
    }
    let mut joined = out_parts.join("\\");
    if trailing_slash && !joined.ends_with('\\') {
        joined.push('\\');
    }
    format!("{prefix}{joined}")
}

fn io_err_to_win32(err: &std::io::Error) -> u32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        _ => ERROR_INVALID_PARAMETER,
    }
}

// ---- Win64 ABI Exports (`kernel32.dll` / `kernelbase.dll`) ----

win64_abi_fn!(hle_set_error_mode(u_mode: u32) -> u32 {
    default_os_ext().godot_kernel32_batch6.set_error_mode(u_mode)
});

win64_abi_fn!(hle_compare_string_ordinal(
    lp_string1: *const u16,
    cch_count1: i32,
    lp_string2: *const u16,
    cch_count2: i32,
    b_ignore_case: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .compare_string_ordinal(lp_string1, cch_count1, lp_string2, cch_count2, b_ignore_case)
    }
});

win64_abi_fn!(hle_get_file_time(
    h_file: *mut c_void,
    lp_creation_time: *mut FileTime,
    lp_last_access_time: *mut FileTime,
    lp_last_write_time: *mut FileTime,
) -> i32 {
    unsafe {
        default_os_ext().godot_kernel32_batch6.get_file_time(
            h_file,
            lp_creation_time,
            lp_last_access_time,
            lp_last_write_time,
        )
    }
});

win64_abi_fn!(hle_system_time_to_file_time(
    lp_system_time: *const SystemTimeWin32,
    lp_file_time: *mut FileTime,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .system_time_to_file_time(lp_system_time, lp_file_time)
    }
});

win64_abi_fn!(hle_file_time_to_system_time(
    lp_file_time: *const FileTime,
    lp_system_time: *mut SystemTimeWin32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .file_time_to_system_time(lp_file_time, lp_system_time)
    }
});

win64_abi_fn!(hle_file_time_to_local_file_time(
    lp_file_time: *const FileTime,
    lp_local_file_time: *mut FileTime,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .file_time_to_local_file_time(lp_file_time, lp_local_file_time)
    }
});

win64_abi_fn!(hle_compare_file_time(
    lp_file_time1: *const FileTime,
    lp_file_time2: *const FileTime,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .compare_file_time(lp_file_time1, lp_file_time2)
    }
});

win64_abi_fn!(hle_get_system_time(lp_system_time: *mut SystemTimeWin32) -> () {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_system_time(lp_system_time);
    }
});

win64_abi_fn!(hle_get_local_time(lp_system_time: *mut SystemTimeWin32) -> () {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_local_time(lp_system_time);
    }
});

win64_abi_fn!(hle_get_long_path_name_w(
    lpsz_short_path: *const u16,
    lpsz_long_path: *mut u16,
    cch_buffer: u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_long_path_name_w(lpsz_short_path, lpsz_long_path, cch_buffer)
    }
});

win64_abi_fn!(hle_get_short_path_name_w(
    lpsz_long_path: *const u16,
    lpsz_short_path: *mut u16,
    cch_buffer: u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_short_path_name_w(lpsz_long_path, lpsz_short_path, cch_buffer)
    }
});

win64_abi_fn!(hle_get_drive_type_w(lp_root_path_name: *const u16) -> u32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_drive_type_w(lp_root_path_name)
    }
});

win64_abi_fn!(hle_get_logical_drives() -> u32 {
    default_os_ext()
        .godot_kernel32_batch6
        .get_logical_drives()
});

win64_abi_fn!(hle_get_volume_information_w(
    lp_root_path_name: *const u16,
    lp_volume_name_buffer: *mut u16,
    n_volume_name_size: u32,
    lp_volume_serial_number: *mut u32,
    lp_maximum_component_length: *mut u32,
    lp_file_system_flags: *mut u32,
    lp_file_system_name_buffer: *mut u16,
    n_file_system_name_size: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_volume_information_w(
                lp_root_path_name,
                lp_volume_name_buffer,
                n_volume_name_size,
                lp_volume_serial_number,
                lp_maximum_component_length,
                lp_file_system_flags,
                lp_file_system_name_buffer,
                n_file_system_name_size,
            )
    }
});

win64_abi_fn!(hle_set_std_handle(n_std_handle: u32, h_handle: *mut c_void) -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .set_std_handle(n_std_handle, h_handle)
});

win64_abi_fn!(hle_attach_console(dw_process_id: u32) -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .attach_console(dw_process_id)
});

win64_abi_fn!(hle_get_console_screen_buffer_info(
    h_console_output: *mut c_void,
    lp_console_screen_buffer_info: *mut ConsoleScreenBufferInfo,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_console_screen_buffer_info(h_console_output, lp_console_screen_buffer_info)
    }
});

win64_abi_fn!(hle_set_console_text_attribute(
    h_console_output: *mut c_void,
    w_attributes: u16,
) -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .set_console_text_attribute(h_console_output, w_attributes)
});

win64_abi_fn!(hle_set_console_cp(w_code_page_id: u32) -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .set_console_cp(w_code_page_id)
});

win64_abi_fn!(hle_set_console_output_cp(w_code_page_id: u32) -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .set_console_output_cp(w_code_page_id)
});

win64_abi_fn!(hle_set_console_ctrl_handler(
    handler_routine: *const c_void,
    add: i32,
) -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .set_console_ctrl_handler(handler_routine, add)
});

win64_abi_fn!(hle_get_console_process_list(
    lpdw_process_list: *mut u32,
    dw_process_count: u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_console_process_list(lpdw_process_list, dw_process_count)
    }
});

win64_abi_fn!(hle_get_current_processor_number() -> u32 {
    default_os_ext()
        .godot_kernel32_batch6
        .get_current_processor_number()
});

win64_abi_fn!(hle_set_thread_affinity_mask(
    h_thread: *mut c_void,
    dw_thread_affinity_mask: usize,
) -> usize {
    default_os_ext()
        .godot_kernel32_batch6
        .set_thread_affinity_mask(h_thread, dw_thread_affinity_mask)
});

win64_abi_fn!(hle_set_thread_ideal_processor(
    h_thread: *mut c_void,
    dw_ideal_processor: u32,
) -> u32 {
    default_os_ext()
        .godot_kernel32_batch6
        .set_thread_ideal_processor(h_thread, dw_ideal_processor)
});

win64_abi_fn!(hle_are_file_apis_ansi() -> i32 {
    default_os_ext()
        .godot_kernel32_batch6
        .are_file_apis_ansi()
});

win64_abi_fn!(hle_global_size(h_mem: *const c_void) -> usize {
    default_os_ext()
        .godot_kernel32_batch6
        .global_size(h_mem)
});

win64_abi_fn!(hle_set_file_attributes_w(
    lp_file_name: *const u16,
    dw_file_attributes: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .set_file_attributes_w(lp_file_name, dw_file_attributes)
    }
});

win64_abi_fn!(hle_get_user_default_ui_language() -> u16 {
    default_os_ext()
        .godot_kernel32_batch6
        .get_user_default_ui_language()
});

pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "SetErrorMode") => hle_set_error_mode as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CompareStringOrdinal") => {
            hle_compare_string_ordinal as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetFileTime") => hle_get_file_time as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SystemTimeToFileTime") => {
            hle_system_time_to_file_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FileTimeToSystemTime") => {
            hle_file_time_to_system_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FileTimeToLocalFileTime") => {
            hle_file_time_to_local_file_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CompareFileTime") => {
            hle_compare_file_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetSystemTime") => {
            hle_get_system_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLocalTime") => hle_get_local_time as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLongPathNameW") => {
            hle_get_long_path_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetShortPathNameW") => {
            hle_get_short_path_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDriveTypeW") => {
            hle_get_drive_type_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLogicalDrives") => {
            hle_get_logical_drives as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVolumeInformationW") => {
            hle_get_volume_information_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetStdHandle") => hle_set_std_handle as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "AttachConsole") => {
            hle_attach_console as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleScreenBufferInfo") => {
            hle_get_console_screen_buffer_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleTextAttribute") => {
            hle_set_console_text_attribute as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleCP") => hle_set_console_cp as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleOutputCP") => {
            hle_set_console_output_cp as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleCtrlHandler") => {
            hle_set_console_ctrl_handler as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleProcessList") => {
            hle_get_console_process_list as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCurrentProcessorNumber") => {
            hle_get_current_processor_number as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetThreadAffinityMask") => {
            hle_set_thread_affinity_mask as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetThreadIdealProcessor") => {
            hle_set_thread_ideal_processor as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "AreFileApisANSI") => {
            hle_are_file_apis_ansi as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GlobalSize") => hle_global_size as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetFileAttributesW") => {
            hle_set_file_attributes_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetUserDefaultUILanguage") => {
            hle_get_user_default_ui_language as *const () as usize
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

    static ABI_TEST_LOCK: Mutex<()> = Mutex::new(());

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

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn read_wide_z_slice(buf: &[u16]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    }

    fn make_temp_sandbox_dir(tag: &str) -> std::path::PathBuf {
        let unique = format!(
            "al_k32_b6_{tag}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(1)
        );
        let dir = std::env::temp_dir().join(unique);
        fs::create_dir_all(&dir).expect("create temp sandbox dir");
        dir
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_29_kernel32_batch6_symbols() {
        let _os_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let expected: &[&str] = &[
            "SetErrorMode",
            "CompareStringOrdinal",
            "GetFileTime",
            "SystemTimeToFileTime",
            "FileTimeToSystemTime",
            "FileTimeToLocalFileTime",
            "CompareFileTime",
            "GetSystemTime",
            "GetLocalTime",
            "GetLongPathNameW",
            "GetShortPathNameW",
            "GetDriveTypeW",
            "GetLogicalDrives",
            "GetVolumeInformationW",
            "SetStdHandle",
            "AttachConsole",
            "GetConsoleScreenBufferInfo",
            "SetConsoleTextAttribute",
            "SetConsoleCP",
            "SetConsoleOutputCP",
            "SetConsoleCtrlHandler",
            "GetConsoleProcessList",
            "GetCurrentProcessorNumber",
            "SetThreadAffinityMask",
            "SetThreadIdealProcessor",
            "AreFileApisANSI",
            "GlobalSize",
            "SetFileAttributesW",
            "GetUserDefaultUILanguage",
        ];
        assert_eq!(expected.len(), 29);

        for &sym in expected {
            for dll in [
                "kernel32.dll",
                "kernelbase.dll",
                "api-ms-win-core-file-l1-1-0.dll",
            ] {
                let res = classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                );
                assert_eq!(res, ImportResolution::HleImplemented, "{dll}!{sym}");
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing lookup_win64_os_export for {dll}!{sym}"
                );
            }
        }
    }

    #[test]
    fn error_mode_and_compare_string_ordinal_edge_cases() {
        let st = GodotKernel32Batch6State::new();
        assert_eq!(st.set_error_mode(0x0001 | 0x8000), 0);
        assert_eq!(st.current_error_mode(), 0x8001);
        assert_eq!(st.set_error_mode(0x0002), 0x8001);
        assert_eq!(st.current_error_mode(), 0x0002);

        let a = wide_z("ShaderCache");
        let b = wide_z("shadercache");
        let c = wide_z("ShaderCache2");
        let empty = wide_z("");

        unsafe {
            // Null / bad pointer / invalid count handling.
            assert_eq!(
                st.compare_string_ordinal(ptr::null(), -1, a.as_ptr(), -1, 0),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(
                st.compare_string_ordinal(a.as_ptr(), -2, b.as_ptr(), -1, 0),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // Case-sensitive vs case-insensitive.
            assert_eq!(
                st.compare_string_ordinal(a.as_ptr(), -1, b.as_ptr(), -1, 0),
                CSTR_LESS_THAN
            );
            assert_eq!(
                st.compare_string_ordinal(a.as_ptr(), -1, b.as_ptr(), -1, 1),
                CSTR_EQUAL
            );
            assert_eq!(
                st.compare_string_ordinal(c.as_ptr(), -1, a.as_ptr(), -1, 1),
                CSTR_GREATER_THAN
            );
            // Explicit prefix lengths and empty strings.
            assert_eq!(
                st.compare_string_ordinal(a.as_ptr(), 6, c.as_ptr(), 6, 0),
                CSTR_EQUAL
            );
            assert_eq!(
                st.compare_string_ordinal(empty.as_ptr(), 0, empty.as_ptr(), -1, 1),
                CSTR_EQUAL
            );

            // Non-ASCII BMP 1-to-1 ordinal case-folding (`é` <-> `É`, `ß` stays distinct from `SS`).
            let cafe_lower = wide_z("café");
            let cafe_upper = wide_z("CAFÉ");
            assert_eq!(
                st.compare_string_ordinal(cafe_lower.as_ptr(), -1, cafe_upper.as_ptr(), -1, 1),
                CSTR_EQUAL
            );
            let eszett = wide_z("straße");
            let ss = wide_z("STRASSE");
            assert_ne!(
                st.compare_string_ordinal(eszett.as_ptr(), -1, ss.as_ptr(), -1, 1),
                CSTR_EQUAL
            );
        }
    }

    #[test]
    fn file_and_system_time_roundtrips_bias_and_handle_queries() {
        let st = GodotKernel32Batch6State::new();
        let samples = [
            // 1601-01-01 00:00:00.000 (Monday = 1)
            (
                SystemTimeWin32 {
                    w_year: 1601,
                    w_month: 1,
                    w_day_of_week: 99, // ignored on input
                    w_day: 1,
                    w_hour: 0,
                    w_minute: 0,
                    w_second: 0,
                    w_milliseconds: 0,
                },
                1u16,
                0u64,
            ),
            // 1970-01-01 00:00:00.000 (Thursday = 4)
            (
                SystemTimeWin32 {
                    w_year: 1970,
                    w_month: 1,
                    w_day_of_week: 0,
                    w_day: 1,
                    w_hour: 0,
                    w_minute: 0,
                    w_second: 0,
                    w_milliseconds: 0,
                },
                4u16,
                WINDOWS_TO_UNIX_EPOCH_100NS,
            ),
            // 2024-02-29 23:59:59.500 (leap day Thursday = 4)
            (
                SystemTimeWin32 {
                    w_year: 2024,
                    w_month: 2,
                    w_day_of_week: 0,
                    w_day: 29,
                    w_hour: 23,
                    w_minute: 59,
                    w_second: 59,
                    w_milliseconds: 500,
                },
                4u16,
                systemtime_to_filetime_ticks(SystemTimeWin32 {
                    w_year: 2024,
                    w_month: 2,
                    w_day_of_week: 0,
                    w_day: 29,
                    w_hour: 23,
                    w_minute: 59,
                    w_second: 59,
                    w_milliseconds: 500,
                })
                .unwrap(),
            ),
            // 2026-12-17 14:30:45.125 (Thursday = 4)
            (
                SystemTimeWin32 {
                    w_year: 2026,
                    w_month: 12,
                    w_day_of_week: 0,
                    w_day: 17,
                    w_hour: 14,
                    w_minute: 30,
                    w_second: 45,
                    w_milliseconds: 125,
                },
                4u16,
                systemtime_to_filetime_ticks(SystemTimeWin32 {
                    w_year: 2026,
                    w_month: 12,
                    w_day_of_week: 0,
                    w_day: 17,
                    w_hour: 14,
                    w_minute: 30,
                    w_second: 45,
                    w_milliseconds: 125,
                })
                .unwrap(),
            ),
        ];

        unsafe {
            for (input_st, expected_dow, expected_ft) in samples {
                let mut ft = FileTime::default();
                assert_eq!(st.system_time_to_file_time(&input_st, &mut ft), 1);
                assert_eq!(ft.to_u64(), expected_ft);
                let mut back = SystemTimeWin32::default();
                assert_eq!(st.file_time_to_system_time(&ft, &mut back), 1);
                assert_eq!(back.w_year, input_st.w_year);
                assert_eq!(back.w_month, input_st.w_month);
                assert_eq!(back.w_day, input_st.w_day);
                assert_eq!(back.w_hour, input_st.w_hour);
                assert_eq!(back.w_minute, input_st.w_minute);
                assert_eq!(back.w_second, input_st.w_second);
                assert_eq!(back.w_milliseconds, input_st.w_milliseconds);
                assert_eq!(back.w_day_of_week, expected_dow);
            }

            // Invalid calendar dates & non-leap Feb 29 must fail cleanly.
            let bad_feb29 = SystemTimeWin32 {
                w_year: 2025,
                w_month: 2,
                w_day_of_week: 0,
                w_day: 29,
                w_hour: 0,
                w_minute: 0,
                w_second: 0,
                w_milliseconds: 0,
            };
            let mut ft_out = FileTime::default();
            assert_eq!(st.system_time_to_file_time(&bad_feb29, &mut ft_out), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.system_time_to_file_time(ptr::null(), &mut ft_out), 0);
            let huge_ft = FileTime::from_u64(u64::MAX);
            let mut st_out = SystemTimeWin32::default();
            assert_eq!(st.file_time_to_system_time(&huge_ft, &mut st_out), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // CompareFileTime
            let ft_a = FileTime::from_u64(1_000);
            let ft_b = FileTime::from_u64(2_000);
            assert_eq!(st.compare_file_time(&ft_a, &ft_b), -1);
            assert_eq!(st.compare_file_time(&ft_a, &ft_a), 0);
            assert_eq!(st.compare_file_time(&ft_b, &ft_a), 1);

            // FileTimeToLocalFileTime + GetSystemTime + GetLocalTime with deterministic clock
            let pinned_utc = samples[3].2;
            st.set_fixed_clock_100ns(Some(pinned_utc));
            let mut sys_now = SystemTimeWin32::default();
            let mut loc_now = SystemTimeWin32::default();
            st.get_system_time(&mut sys_now);
            st.get_local_time(&mut loc_now);
            assert_eq!(sys_now, loc_now); // Default UTC bias = 0 matching GetTimeZoneInformation
            assert_eq!(sys_now.w_year, 2026);
            assert_eq!(sys_now.w_month, 12);
            assert_eq!(sys_now.w_day, 17);

            // Non-zero bias test (UTC-5 => +300 minutes bias in Windows TIME_ZONE_INFORMATION)
            st.set_local_bias_minutes(300);
            let mut local_ft = FileTime::default();
            let utc_ft = FileTime::from_u64(pinned_utc);
            assert_eq!(st.file_time_to_local_file_time(&utc_ft, &mut local_ft), 1);
            assert_eq!(local_ft.to_u64(), pinned_utc - 300 * 60 * TICKS_PER_SECOND);
            st.get_local_time(&mut loc_now);
            assert_eq!(loc_now.w_hour, 9);
            // Underflow below 1601 fails cleanly
            let zero_ft = FileTime::from_u64(0);
            assert_eq!(st.file_time_to_local_file_time(&zero_ft, &mut local_ft), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            st.set_local_bias_minutes(0);
            st.set_fixed_clock_100ns(None);

            // GetFileTime with VfsRouter open handle + invalid handles + optional NULL pointers
            let dir = make_temp_sandbox_dir("filetime");
            fs::write(dir.join("stamp.bin"), b"timestamp").unwrap();
            let vfs = Arc::new(VfsRouter::default());
            vfs.mount_root("T:\\", &dir).unwrap();
            st.attach_vfs(Arc::clone(&vfs));
            let rec = FlightRecorder::new(ProvenanceMetadata::new(
                "filetime-unit",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            ));
            let vh = vfs.create_file("T:\\stamp.bin", true, &rec).unwrap();
            let h_ptr = vh.0 as usize as *mut c_void;
            let (mut ct, mut at, mut wt) = (
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
            );
            assert_eq!(st.get_file_time(h_ptr, &mut ct, &mut at, &mut wt), 1);
            assert!(wt.to_u64() >= WINDOWS_TO_UNIX_EPOCH_100NS);
            assert_eq!(
                st.get_file_time(h_ptr, ptr::null_mut(), ptr::null_mut(), &mut wt),
                1
            );
            assert_eq!(
                st.get_file_time(ptr::null_mut(), &mut ct, ptr::null_mut(), ptr::null_mut()),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(
                st.get_file_time(
                    DEFAULT_STD_OUTPUT_HANDLE as *mut c_void,
                    &mut ct,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            vfs.close_handle(vh, &rec);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn path_drive_volume_and_file_attributes_are_sandboxed() {
        let st = GodotKernel32Batch6State::new();
        let dir = make_temp_sandbox_dir("paths");
        let sub = dir.join("My Long Folder");
        fs::create_dir_all(&sub).unwrap();
        let fpath = sub.join("Godot Shader File.gdshader");
        fs::write(&fpath, b"shader_type spatial;").unwrap();

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("T:\\", &dir).unwrap();
        st.attach_vfs(Arc::clone(&vfs));

        unsafe {
            // GetLogicalDrives & GetDriveTypeW
            assert_eq!(st.get_logical_drives(), DEFAULT_LOGICAL_DRIVE_MASK);
            let c_root = wide_z("C:\\");
            let t_root = wide_z("T:\\");
            let z_root = wide_z("Z:\\");
            let unc_root = wide_z(r"\\server\share\");
            assert_eq!(st.get_drive_type_w(ptr::null()), DRIVE_FIXED);
            assert_eq!(st.get_drive_type_w(c_root.as_ptr()), DRIVE_FIXED);
            assert_eq!(st.get_drive_type_w(t_root.as_ptr()), DRIVE_FIXED);
            assert_eq!(st.get_drive_type_w(z_root.as_ptr()), DRIVE_NO_ROOT_DIR);
            assert_eq!(st.get_drive_type_w(unc_root.as_ptr()), DRIVE_NO_ROOT_DIR);

            // GetVolumeInformationW (deterministic sandbox serial, never leaks host serial)
            let mut vol_name = [0u16; 32];
            let mut fs_name = [0u16; 16];
            let mut serial = 0u32;
            let mut max_comp = 0u32;
            let mut fs_flags = 0u32;
            assert_eq!(
                st.get_volume_information_w(
                    t_root.as_ptr(),
                    vol_name.as_mut_ptr(),
                    vol_name.len() as u32,
                    &mut serial,
                    &mut max_comp,
                    &mut fs_flags,
                    fs_name.as_mut_ptr(),
                    fs_name.len() as u32,
                ),
                1
            );
            assert_eq!(read_wide_z_slice(&vol_name), SANDBOX_VOLUME_NAME);
            assert_eq!(read_wide_z_slice(&fs_name), SANDBOX_FILESYSTEM_NAME);
            assert_eq!(serial, SANDBOX_VOLUME_SERIAL);
            assert_eq!(max_comp, SANDBOX_MAX_COMPONENT_LEN);
            assert_eq!(fs_flags, SANDBOX_FILESYSTEM_FLAGS);

            // All optional outputs null succeeds; small buffer / unknown drive fail cleanly.
            assert_eq!(
                st.get_volume_information_w(
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                ),
                1
            );
            let mut tiny = [0u16; 4];
            assert_eq!(
                st.get_volume_information_w(
                    c_root.as_ptr(),
                    tiny.as_mut_ptr(),
                    4,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_BAD_LENGTH);
            assert_eq!(
                st.get_volume_information_w(
                    z_root.as_ptr(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_PATH_NOT_FOUND);

            // GetShortPathNameW <-> GetLongPathNameW roundtrip + buffer length probe
            let long_in = wide_z("T:/My Long Folder/Godot Shader File.gdshader");
            let needed_short = st.get_short_path_name_w(long_in.as_ptr(), ptr::null_mut(), 0);
            assert!(needed_short > 1);
            let mut small_buf = [0u16; 4];
            assert_eq!(
                st.get_short_path_name_w(long_in.as_ptr(), small_buf.as_mut_ptr(), 4),
                needed_short
            );
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);

            let mut short_buf = vec![0u16; needed_short as usize];
            let written_short =
                st.get_short_path_name_w(long_in.as_ptr(), short_buf.as_mut_ptr(), needed_short);
            assert_eq!(written_short + 1, needed_short);
            let short_str = read_wide_z_slice(&short_buf);
            assert!(short_str.starts_with("T:\\MYLONG~1\\GODOTS~1.GDS"));

            let needed_long = st.get_long_path_name_w(short_buf.as_ptr(), ptr::null_mut(), 0);
            let mut long_buf = vec![0u16; needed_long as usize];
            let written_long =
                st.get_long_path_name_w(short_buf.as_ptr(), long_buf.as_mut_ptr(), needed_long);
            assert_eq!(written_long + 1, needed_long);
            assert_eq!(
                read_wide_z_slice(&long_buf),
                r"T:\My Long Folder\Godot Shader File.gdshader"
            );

            // Traversal / UNC rejection in path APIs & SetFileAttributesW
            let esc = wide_z(r"T:\..\escape.txt");
            assert_eq!(
                st.get_long_path_name_w(esc.as_ptr(), long_buf.as_mut_ptr(), 64),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(
                st.set_file_attributes_w(esc.as_ptr(), FILE_ATTRIBUTE_READONLY),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);

            let outside = wide_z(r"C:\Windows\System32\notepad.exe");
            assert_eq!(
                st.set_file_attributes_w(outside.as_ptr(), FILE_ATTRIBUTE_READONLY),
                0
            );
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);

            // SetFileAttributesW inside mounted VFS toggles readonly cleanly
            assert_eq!(
                st.set_file_attributes_w(long_in.as_ptr(), FILE_ATTRIBUTE_READONLY),
                1
            );
            assert_eq!(
                st.recorded_file_attributes(r"T:\My Long Folder\Godot Shader File.gdshader"),
                Some(FILE_ATTRIBUTE_READONLY)
            );
            assert!(fs::metadata(&fpath).unwrap().permissions().readonly());
            assert_eq!(
                st.set_file_attributes_w(long_in.as_ptr(), FILE_ATTRIBUTE_NORMAL),
                1
            );
            assert!(!fs::metadata(&fpath).unwrap().permissions().readonly());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn console_cpu_topology_and_misc_kernel32_helpers() {
        let st = GodotKernel32Batch6State::new();
        let cpus = GuestSystemInfo::host_default().number_of_processors;
        let proc_mask = GuestSystemInfo::host_default().active_processor_mask as usize;

        unsafe {
            // SetStdHandle + GetConsoleScreenBufferInfo + SetConsoleTextAttribute
            assert_eq!(st.get_std_handle(-11) as usize, DEFAULT_STD_OUTPUT_HANDLE);
            let mut csbi = ConsoleScreenBufferInfo::default();
            assert_eq!(
                st.get_console_screen_buffer_info(
                    DEFAULT_STD_OUTPUT_HANDLE as *mut c_void,
                    &mut csbi
                ),
                1
            );
            assert_eq!(csbi.w_attributes, DEFAULT_CONSOLE_ATTRIBUTES);
            assert_eq!(
                st.set_console_text_attribute(DEFAULT_STD_OUTPUT_HANDLE as *mut c_void, 0x000E),
                1
            );
            assert_eq!(
                st.get_console_screen_buffer_info(
                    DEFAULT_STD_OUTPUT_HANDLE as *mut c_void,
                    &mut csbi
                ),
                1
            );
            assert_eq!(csbi.w_attributes, 0x000E);
            assert_eq!(
                st.get_console_screen_buffer_info(
                    DEFAULT_STD_INPUT_HANDLE as *mut c_void,
                    &mut csbi
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);

            let custom_out = 0x5555usize as *mut c_void;
            assert_eq!(st.set_std_handle(STD_OUTPUT_HANDLE, custom_out), 1);
            assert_eq!(st.get_std_handle(-11), custom_out);
            assert_eq!(st.set_std_handle(999, custom_out), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // AttachConsole, SetConsoleCP, SetConsoleOutputCP, SetConsoleCtrlHandler, GetConsoleProcessList
            assert!(!st.is_console_attached());
            assert_eq!(st.attach_console(0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.attach_console(ATTACH_PARENT_PROCESS), 1);
            assert!(st.is_console_attached());
            assert_eq!(st.attach_console(ATTACH_PARENT_PROCESS), 0);
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);

            assert_eq!(st.set_console_cp(0), 0);
            assert_eq!(st.set_console_cp(1252), 1);
            assert_eq!(st.console_input_cp(), 1252);
            assert_eq!(st.set_console_output_cp(0), 0);
            assert_eq!(st.set_console_output_cp(65001), 1);
            assert_eq!(st.console_output_cp(), 65001);

            let cb = 0x0001_2000usize as *const c_void;
            assert_eq!(st.set_console_ctrl_handler(ptr::null(), 1), 1);
            assert!(st.ignores_ctrl_c());
            assert_eq!(st.set_console_ctrl_handler(cb, 1), 1);
            assert_eq!(st.ctrl_handler_count(), 1);
            assert_eq!(st.set_console_ctrl_handler(cb, 0), 1);
            assert_eq!(st.ctrl_handler_count(), 0);
            assert_eq!(st.set_console_ctrl_handler(cb, 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            let mut pids = [0u32; 4];
            assert_eq!(st.get_console_process_list(pids.as_mut_ptr(), 4), 1);
            assert_eq!(pids[0], DEFAULT_VIRTUAL_PID);
            assert_eq!(st.get_console_process_list(pids.as_mut_ptr(), 0), 0);

            // CPU topology / affinity
            assert!(st.get_current_processor_number() < cpus);
            let cur_thread = (!1usize) as *mut c_void;
            assert_eq!(st.set_thread_affinity_mask(ptr::null_mut(), 1), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(st.set_thread_affinity_mask(cur_thread, 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.set_thread_affinity_mask(cur_thread, 1), proc_mask);
            assert_eq!(st.set_thread_affinity_mask(cur_thread, proc_mask), 1);

            assert_eq!(st.set_thread_ideal_processor(ptr::null_mut(), 0), u32::MAX);
            assert_eq!(st.set_thread_ideal_processor(cur_thread, 999), u32::MAX);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.set_thread_ideal_processor(cur_thread, 0), 0);
            assert_eq!(
                st.set_thread_ideal_processor(cur_thread, MAXIMUM_PROCESSORS),
                0
            );

            // AreFileApisANSI, GlobalSize, GetUserDefaultUILanguage
            assert_eq!(st.are_file_apis_ansi(), 1);
            let fake_blk = 0x20_0000usize as *const c_void;
            assert_eq!(st.global_size(fake_blk), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            st.register_test_global_size(fake_blk, 4096);
            assert_eq!(st.global_size(fake_blk), 4096);
            assert_eq!(st.get_user_default_ui_language(), DEFAULT_UI_LANGUAGE_EN_US);
        }
    }

    #[test]
    fn win64_abi_dispatch_roundtrip_via_lookup_export() {
        let _os_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        default_os_ext()
            .godot_kernel32_batch6
            .detach_runtime_hooks();

        let f_set_err_mode: abi_fn!(fn(u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetErrorMode").unwrap() as usize,
            )
        };
        let f_cmp_ord: abi_fn!(fn(*const u16, i32, *const u16, i32, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CompareStringOrdinal").unwrap() as usize,
            )
        };
        let f_st_to_ft: abi_fn!(fn(*const SystemTimeWin32, *mut FileTime) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SystemTimeToFileTime").unwrap() as usize,
            )
        };
        let f_ft_to_st: abi_fn!(fn(*const FileTime, *mut SystemTimeWin32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "FileTimeToSystemTime").unwrap() as usize,
            )
        };
        let f_ft_to_loc: abi_fn!(fn(*const FileTime, *mut FileTime) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "FileTimeToLocalFileTime").unwrap() as usize,
            )
        };
        let f_cmp_ft: abi_fn!(fn(*const FileTime, *const FileTime) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CompareFileTime").unwrap() as usize,
            )
        };
        let f_get_sys_time: abi_fn!(fn(*mut SystemTimeWin32)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetSystemTime").unwrap() as usize,
            )
        };
        let f_get_loc_time: abi_fn!(fn(*mut SystemTimeWin32)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLocalTime").unwrap() as usize,
            )
        };
        let f_get_file_time: abi_fn!(
            fn(*mut c_void, *mut FileTime, *mut FileTime, *mut FileTime) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetFileTime").unwrap() as usize,
            )
        };
        let f_get_drives: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLogicalDrives").unwrap() as usize,
            )
        };
        let f_get_drive_type: abi_fn!(fn(*const u16) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetDriveTypeW").unwrap() as usize,
            )
        };
        let f_get_vol_info: abi_fn!(
            fn(*const u16, *mut u16, u32, *mut u32, *mut u32, *mut u32, *mut u16, u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetVolumeInformationW").unwrap() as usize,
            )
        };
        let f_get_short: abi_fn!(fn(*const u16, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetShortPathNameW").unwrap() as usize,
            )
        };
        let f_get_long: abi_fn!(fn(*const u16, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLongPathNameW").unwrap() as usize,
            )
        };
        let f_set_std: abi_fn!(fn(u32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetStdHandle").unwrap() as usize,
            )
        };
        let f_attach_con: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "AttachConsole").unwrap() as usize,
            )
        };
        let f_get_csbi: abi_fn!(fn(*mut c_void, *mut ConsoleScreenBufferInfo) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetConsoleScreenBufferInfo").unwrap()
                    as usize,
            )
        };
        let f_set_text_attr: abi_fn!(fn(*mut c_void, u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetConsoleTextAttribute").unwrap() as usize,
            )
        };
        let f_set_con_cp: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetConsoleCP").unwrap() as usize,
            )
        };
        let f_set_con_out_cp: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetConsoleOutputCP").unwrap() as usize,
            )
        };
        let f_set_ctrl: abi_fn!(fn(*const c_void, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetConsoleCtrlHandler").unwrap() as usize,
            )
        };
        let f_get_con_pids: abi_fn!(fn(*mut u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetConsoleProcessList").unwrap() as usize,
            )
        };
        let f_are_ansi: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "AreFileApisANSI").unwrap() as usize,
            )
        };
        let f_ui_lang: abi_fn!(fn() -> u16) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetUserDefaultUILanguage").unwrap()
                    as usize,
            )
        };
        let f_proc_num: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetCurrentProcessorNumber").unwrap()
                    as usize,
            )
        };
        let f_set_aff: abi_fn!(fn(*mut c_void, usize) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetThreadAffinityMask").unwrap() as usize,
            )
        };
        let f_set_ideal: abi_fn!(fn(*mut c_void, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetThreadIdealProcessor").unwrap() as usize,
            )
        };
        let f_global_size: abi_fn!(fn(*const c_void) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GlobalSize").unwrap() as usize,
            )
        };
        let f_set_attr: abi_fn!(fn(*const u16, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetFileAttributesW").unwrap() as usize,
            )
        };

        let dir = make_temp_sandbox_dir("abi");
        fs::write(dir.join("Abi Long Name.dat"), b"abi").unwrap();
        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("T:\\", &dir).unwrap();
        default_os_ext()
            .godot_kernel32_batch6
            .attach_vfs(Arc::clone(&vfs));
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "abi-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let vh = vfs
            .create_file("T:\\Abi Long Name.dat", true, &rec)
            .unwrap();
        let global_blk = 0x33_0000usize as *const c_void;
        default_os_ext()
            .godot_kernel32_batch6
            .register_test_global_size(global_blk, 512);

        unsafe {
            let prev = f_set_err_mode(0x0001);
            assert_eq!(f_set_err_mode(prev), 0x0001);

            let x = wide_z("Godot");
            let y = wide_z("GODOT");
            assert_eq!(f_cmp_ord(x.as_ptr(), -1, y.as_ptr(), -1, 1), CSTR_EQUAL);

            let st_in = SystemTimeWin32 {
                w_year: 2026,
                w_month: 6,
                w_day_of_week: 0,
                w_day: 15,
                w_hour: 12,
                w_minute: 0,
                w_second: 0,
                w_milliseconds: 0,
            };
            let mut ft = FileTime::default();
            let mut ft_loc = FileTime::default();
            let mut st_back = SystemTimeWin32::default();
            assert_eq!(f_st_to_ft(&st_in, &mut ft), 1);
            assert_eq!(f_ft_to_st(&ft, &mut st_back), 1);
            assert_eq!(f_ft_to_loc(&ft, &mut ft_loc), 1);
            assert_eq!(f_cmp_ft(&ft, &ft_loc), 0);
            assert_eq!(st_back.w_year, 2026);
            assert_eq!(st_back.w_month, 6);
            assert_eq!(st_back.w_day, 15);

            let mut now_sys = SystemTimeWin32::default();
            let mut now_loc = SystemTimeWin32::default();
            f_get_sys_time(&mut now_sys);
            f_get_loc_time(&mut now_loc);
            assert!(now_sys.w_year >= 2024);
            assert!(now_loc.w_year >= 2024);

            let mut wt = FileTime::default();
            assert_eq!(
                f_get_file_time(
                    vh.0 as usize as *mut c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut wt
                ),
                1
            );
            assert!(wt.to_u64() >= WINDOWS_TO_UNIX_EPOCH_100NS);

            let t_root = wide_z("T:\\");
            assert_ne!(f_get_drives() & (1 << 19), 0);
            assert_eq!(f_get_drive_type(t_root.as_ptr()), DRIVE_FIXED);
            let mut ser = 0u32;
            assert_eq!(
                f_get_vol_info(
                    t_root.as_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut ser,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                1
            );
            assert_eq!(ser, SANDBOX_VOLUME_SERIAL);

            let long_p = wide_z("T:\\Abi Long Name.dat");
            let mut short_buf = [0u16; 64];
            let mut long_buf = [0u16; 64];
            assert!(f_get_short(long_p.as_ptr(), short_buf.as_mut_ptr(), 64) > 0);
            assert!(f_get_long(short_buf.as_ptr(), long_buf.as_mut_ptr(), 64) > 0);
            assert_eq!(read_wide_z_slice(&long_buf), "T:\\Abi Long Name.dat");

            assert_eq!(f_set_attr(long_p.as_ptr(), FILE_ATTRIBUTE_NORMAL), 1);

            let out_h = DEFAULT_STD_OUTPUT_HANDLE as *mut c_void;
            assert_eq!(f_set_std(STD_OUTPUT_HANDLE, out_h), 1);
            assert_eq!(f_attach_con(ATTACH_PARENT_PROCESS), 1);
            assert_eq!(f_set_text_attr(out_h, 0x000A), 1);
            let mut csbi = ConsoleScreenBufferInfo::default();
            assert_eq!(f_get_csbi(out_h, &mut csbi), 1);
            assert_eq!(csbi.w_attributes, 0x000A);
            assert_eq!(f_set_con_cp(65001), 1);
            assert_eq!(f_set_con_out_cp(65001), 1);
            assert_eq!(f_set_ctrl(ptr::null(), 1), 1);
            assert_eq!(f_set_ctrl(ptr::null(), 0), 1);
            let mut pids = [0u32; 2];
            assert_eq!(f_get_con_pids(pids.as_mut_ptr(), 2), 1);

            assert_eq!(f_are_ansi(), 1);
            assert_eq!(f_ui_lang(), DEFAULT_UI_LANGUAGE_EN_US);
            assert!(f_proc_num() < GuestSystemInfo::host_default().number_of_processors);
            let cur_thread = (!1usize) as *mut c_void;
            assert_ne!(f_set_aff(cur_thread, 1), 0);
            assert_eq!(f_set_ideal(cur_thread, 0), 0);
            assert_eq!(f_global_size(global_blk), 512);
        }

        vfs.close_handle(vh, &rec);
        default_os_ext()
            .godot_kernel32_batch6
            .detach_runtime_hooks();
        let _ = fs::remove_dir_all(&dir);
    }
}
