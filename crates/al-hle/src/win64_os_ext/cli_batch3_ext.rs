//! Sandboxed pure-Rust Win64 HLE extensions for `typst.exe`, `starship.exe`,
//! `delta.exe`, and `lazygit.exe` (`pdh`, `psapi`, `powrprof`, `iphlpapi`,
//! `setupapi`, `shlwapi`, `ole32`, `ntdll`, `kernel32`, `advapi32`,
//! `vcruntime140`, and `ucrtbase` exports).
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU/Vulkan dependencies.

use super::api_set_ext::{build_sid_bytes, parse_guest_sid, synthetic_user_sid};
use super::cli_batch2_ext::map_io_err_to_errno;
use super::ucrt_cli_ext::{format_ucrt_printf, CRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR};
use super::userenv_net_ext::{SANDBOX_COMPUTER_NAME, SANDBOX_ENV_VARS, SANDBOX_USERNAME};
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, NTSTATUS_BUFFER_TOO_SMALL, NTSTATUS_NOT_IMPLEMENTED,
    NTSTATUS_SUCCESS, S_OK,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const PDH_DLL: &str = "pdh.dll";
const PSAPI_DLL: &str = "psapi.dll";
const POWRPROF_DLL: &str = "powrprof.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const OLE32_DLL: &str = "ole32.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const PDH_QUERY_BASE: usize = 0xC600_0001;
const PDH_COUNTER_BASE: usize = 0xC610_0001;
const PDH_INVALID_ARGUMENT: i32 = 0xC000_0BBBu32 as i32;
const PDH_INVALID_HANDLE: i32 = 0xC000_0BBCu32 as i32;
const PDH_MORE_DATA: i32 = 0x8000_07D2u32 as i32;
const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_INVALID_SID: u32 = 1337;
const EINVAL: i32 = 22;

#[cfg(target_arch = "x86_64")]
macro_rules! cli3_abi_fn {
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
macro_rules! cli3_abi_fn {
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

/// Stateful sandboxed HLE store for `cli_batch3_ext`.
#[derive(Debug)]
pub struct CliBatch3State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    next_pdh_query: AtomicUsize,
    next_pdh_counter: AtomicUsize,
    pdh_queries: Mutex<BTreeSet<usize>>,
    pdh_counters: Mutex<BTreeMap<usize, usize>>,
    mib_tables: Mutex<BTreeMap<usize, Box<[u64]>>>,
}

impl Default for CliBatch3State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch3State {
    /// Creates an isolated `CliBatch3State`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            next_pdh_query: AtomicUsize::new(PDH_QUERY_BASE),
            next_pdh_counter: AtomicUsize::new(PDH_COUNTER_BASE),
            pdh_queries: Mutex::new(BTreeSet::new()),
            pdh_counters: Mutex::new(BTreeMap::new()),
            mib_tables: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`] for sandboxed path resolution.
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

    /// Resets per-run state between executions.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
        self.next_pdh_query.store(PDH_QUERY_BASE, Ordering::Release);
        self.next_pdh_counter
            .store(PDH_COUNTER_BASE, Ordering::Release);
        self.pdh_queries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pdh_counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.mib_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    pub(super) fn register_mib_table(&self, addr: usize, buf: Box<[u64]>) {
        self.mib_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(addr, buf);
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
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn write_wstr_with_cap(buf: *mut u16, cap: u32, s: &str) -> Result<u32, u32> {
    let units: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
    if buf.is_null() || (cap as usize) < units.len() {
        return Err(units.len() as u32);
    }
    if !is_valid_guest_mut_ptr(buf) {
        return Err(0);
    }
    // SAFETY: Caller supplies a writable buffer of at least `cap >= units.len()` `u16` elements.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len()) };
    Ok((units.len() - 1) as u32)
}

fn sandbox_env_lookup(name: &str) -> Option<&'static str> {
    SANDBOX_ENV_VARS
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| *v)
}

// ---- 1. pdh.dll (8 symbols) ----

cli3_abi_fn!(pub hle_pdh_open_query_a(
    sz_data_source: *const u8,
    _dw_user_data: usize,
    ph_query: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhOpenQueryA", HleCallDisposition::Handled);
    if !sz_data_source.is_null() && !is_valid_guest_ptr(sz_data_source) {
        return PDH_INVALID_ARGUMENT;
    }
    if !is_valid_guest_mut_ptr(ph_query) {
        return PDH_INVALID_ARGUMENT;
    }
    let h = st.next_pdh_query.fetch_add(1, Ordering::Relaxed);
    st.pdh_queries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    // SAFETY: `ph_query` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_query, h as *mut c_void) };
    0
});

cli3_abi_fn!(pub hle_pdh_open_query_w(
    sz_data_source: *const u16,
    _dw_user_data: usize,
    ph_query: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhOpenQueryW", HleCallDisposition::Handled);
    if !sz_data_source.is_null() && !is_valid_guest_ptr(sz_data_source) {
        return PDH_INVALID_ARGUMENT;
    }
    if !is_valid_guest_mut_ptr(ph_query) {
        return PDH_INVALID_ARGUMENT;
    }
    let h = st.next_pdh_query.fetch_add(1, Ordering::Relaxed);
    st.pdh_queries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    // SAFETY: `ph_query` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_query, h as *mut c_void) };
    0
});

cli3_abi_fn!(pub hle_pdh_close_query(h_query: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhCloseQuery", HleCallDisposition::Handled);
    let q = h_query as usize;
    let removed = st
        .pdh_queries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&q);
    if !removed {
        return PDH_INVALID_HANDLE;
    }
    st.pdh_counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|_, owner| *owner != q);
    0
});

cli3_abi_fn!(pub hle_pdh_add_english_counter_w(
    h_query: *mut c_void,
    sz_full_counter_path: *const u16,
    _dw_user_data: usize,
    ph_counter: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhAddEnglishCounterW", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(sz_full_counter_path) || !is_valid_guest_mut_ptr(ph_counter) {
        return PDH_INVALID_ARGUMENT;
    }
    let q = h_query as usize;
    if !st
        .pdh_queries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&q)
    {
        return PDH_INVALID_HANDLE;
    }
    let c = st.next_pdh_counter.fetch_add(1, Ordering::Relaxed);
    st.pdh_counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(c, q);
    // SAFETY: `ph_counter` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_counter, c as *mut c_void) };
    0
});

cli3_abi_fn!(pub hle_pdh_remove_counter(h_counter: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhRemoveCounter", HleCallDisposition::Handled);
    let removed = st
        .pdh_counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_counter as usize))
        .is_some();
    if removed {
        0
    } else {
        PDH_INVALID_HANDLE
    }
});

cli3_abi_fn!(pub hle_pdh_collect_query_data(h_query: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhCollectQueryData", HleCallDisposition::Handled);
    let known = st
        .pdh_queries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(h_query as usize));
    if known {
        0
    } else {
        PDH_INVALID_HANDLE
    }
});

cli3_abi_fn!(pub hle_pdh_collect_query_data_ex(
    h_query: *mut c_void,
    _dw_interval_time: u32,
    _h_new_data_event: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        PDH_DLL,
        "PdhCollectQueryDataEx",
        HleCallDisposition::Handled,
    );
    let known = st
        .pdh_queries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(h_query as usize));
    if known {
        0
    } else {
        PDH_INVALID_HANDLE
    }
});

cli3_abi_fn!(pub hle_pdh_get_formatted_counter_value(
    h_counter: *mut c_void,
    _dw_format: u32,
    lpdw_type: *mut u32,
    p_value: *mut u8,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        PDH_DLL,
        "PdhGetFormattedCounterValue",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(p_value) {
        return PDH_INVALID_ARGUMENT;
    }
    let known = st
        .pdh_counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(h_counter as usize));
    if !known {
        return PDH_INVALID_HANDLE;
    }
    if is_valid_guest_mut_ptr(lpdw_type) {
        // SAFETY: Validated non-null writable pointer.
        unsafe { ptr::write_unaligned(lpdw_type, 0) };
    }
    // PDH_FMT_COUNTERVALUE is 16 bytes: CStatus(u32), pad(u32), value(8 bytes = 0).
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_bytes(p_value, 0, 16) };
    0
});

cli3_abi_fn!(pub hle_pdh_enum_objects_w(
    _sz_data_source: *const u16,
    _sz_machine_name: *const u16,
    msz_object_list: *mut u16,
    pcch_buffer_size: *mut u32,
    _dw_detail_level: u32,
    _b_refresh: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PDH_DLL, "PdhEnumObjectsW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pcch_buffer_size) {
        return PDH_INVALID_ARGUMENT;
    }
    // SAFETY: `pcch_buffer_size` passed `is_valid_guest_mut_ptr`.
    let cap = unsafe { ptr::read_unaligned(pcch_buffer_size) };
    if msz_object_list.is_null() || cap < 2 {
        unsafe { ptr::write_unaligned(pcch_buffer_size, 2) };
        return PDH_MORE_DATA;
    }
    if !is_valid_guest_mut_ptr(msz_object_list) {
        return PDH_INVALID_ARGUMENT;
    }
    unsafe {
        ptr::write_unaligned(msz_object_list, 0);
        ptr::write_unaligned(msz_object_list.add(1), 0);
        ptr::write_unaligned(pcch_buffer_size, 2);
    }
    0
});

// ---- 2. psapi.dll (3 symbols) ----

cli3_abi_fn!(pub hle_get_module_file_name_ex_w(
    _h_process: *mut c_void,
    _h_module: *mut c_void,
    lp_filename: *mut u16,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        PSAPI_DLL,
        "GetModuleFileNameExW",
        HleCallDisposition::Handled,
    );
    if n_size == 0 || !is_valid_guest_mut_ptr(lp_filename) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    const PATH: &str = "C:\\app\\target.exe";
    let units: Vec<u16> = PATH.encode_utf16().collect();
    let copy_len = units.len().min((n_size as usize).saturating_sub(1));
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), lp_filename, copy_len);
        ptr::write_unaligned(lp_filename.add(copy_len), 0);
    }
    st.set_last_error(if copy_len < units.len() {
        ERROR_INSUFFICIENT_BUFFER
    } else {
        ERROR_SUCCESS
    });
    copy_len as u32
});

cli3_abi_fn!(pub hle_get_process_memory_info(
    _process: *mut c_void,
    ppsmem_counters: *mut u8,
    cb: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        PSAPI_DLL,
        "GetProcessMemoryInfo",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ppsmem_counters) || cb < 72 {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // PROCESS_MEMORY_COUNTERS (72 bytes on Win64).
    unsafe {
        ptr::write_bytes(ppsmem_counters, 0, cb.min(80) as usize);
        ptr::write_unaligned(ppsmem_counters.cast::<u32>(), cb.min(80));
        ptr::write_unaligned(ppsmem_counters.add(12).cast::<usize>(), 16 * 1024 * 1024); // PeakWorkingSetSize
        ptr::write_unaligned(ppsmem_counters.add(16).cast::<usize>(), 16 * 1024 * 1024); // WorkingSetSize
        ptr::write_unaligned(ppsmem_counters.add(56).cast::<usize>(), 16 * 1024 * 1024); // PagefileUsage
        ptr::write_unaligned(ppsmem_counters.add(64).cast::<usize>(), 16 * 1024 * 1024); // PeakPagefileUsage
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_get_performance_info(
    p_performance_information: *mut u8,
    cb: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(PSAPI_DLL, "GetPerformanceInfo", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(p_performance_information) || cb < 104 {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // PERFORMANCE_INFORMATION (104 bytes on Win64).
    unsafe {
        ptr::write_bytes(p_performance_information, 0, 104);
        ptr::write_unaligned(p_performance_information.cast::<u32>(), 104);
        ptr::write_unaligned(p_performance_information.add(8).cast::<usize>(), 1_048_576); // CommitTotal
        ptr::write_unaligned(p_performance_information.add(16).cast::<usize>(), 4_194_304); // CommitLimit
        ptr::write_unaligned(p_performance_information.add(24).cast::<usize>(), 1_048_576); // CommitPeak
        ptr::write_unaligned(p_performance_information.add(32).cast::<usize>(), 4_194_304); // PhysicalTotal
        ptr::write_unaligned(p_performance_information.add(40).cast::<usize>(), 2_097_152); // PhysicalAvailable
        ptr::write_unaligned(p_performance_information.add(48).cast::<usize>(), 262_144); // SystemCache
        ptr::write_unaligned(p_performance_information.add(72).cast::<usize>(), 4096); // PageSize
        ptr::write_unaligned(p_performance_information.add(80).cast::<u32>(), 1024); // HandleCount
        ptr::write_unaligned(p_performance_information.add(84).cast::<u32>(), 32); // ProcessCount
        ptr::write_unaligned(p_performance_information.add(88).cast::<u32>(), 128); // ThreadCount
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. powrprof.dll (1 symbol) ----

cli3_abi_fn!(pub hle_call_nt_power_information(
    information_level: i32,
    _input_buffer: *const c_void,
    _input_buffer_length: u32,
    output_buffer: *mut u8,
    output_buffer_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        POWRPROF_DLL,
        "CallNtPowerInformation",
        HleCallDisposition::Handled,
    );
    const PROCESSOR_INFORMATION: i32 = 11;
    if information_level == PROCESSOR_INFORMATION {
        if !is_valid_guest_mut_ptr(output_buffer) || output_buffer_length < 24 {
            return NTSTATUS_BUFFER_TOO_SMALL;
        }
        let count = (output_buffer_length as usize) / 24;
        for i in 0..count {
            let entry = unsafe { output_buffer.add(i * 24).cast::<u32>() };
            // SAFETY: Validated `output_buffer_length >= (i + 1) * 24`.
            unsafe {
                ptr::write_unaligned(entry, i as u32);
                ptr::write_unaligned(entry.add(1), 3600);
                ptr::write_unaligned(entry.add(2), 3600);
                ptr::write_unaligned(entry.add(3), 3600);
                ptr::write_unaligned(entry.add(4), 2);
                ptr::write_unaligned(entry.add(5), 2);
            }
        }
        return NTSTATUS_SUCCESS;
    }
    if !output_buffer.is_null() && is_valid_guest_mut_ptr(output_buffer) && output_buffer_length > 0
    {
        unsafe { ptr::write_bytes(output_buffer, 0, output_buffer_length as usize) };
        return NTSTATUS_SUCCESS;
    }
    NTSTATUS_NOT_IMPLEMENTED
});

// ---- 4. iphlpapi.dll (3 symbols) ----

cli3_abi_fn!(pub hle_get_if_table2(table: *mut *mut c_void) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(IPHLPAPI_DLL, "GetIfTable2", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(table) {
        return ERROR_INVALID_PARAMETER;
    }
    // MIB_IF_TABLE2 header (16 bytes: NumEntries = 0, padding = 0).
    let mut buf = vec![0u64; 2].into_boxed_slice();
    let ptr_val = buf.as_mut_ptr().cast::<c_void>();
    st.mib_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr_val as usize, buf);
    // SAFETY: `table` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(table, ptr_val) };
    ERROR_SUCCESS
});

cli3_abi_fn!(pub hle_get_if_table2_ex(level: u32, table: *mut *mut c_void) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(IPHLPAPI_DLL, "GetIfTable2Ex", HleCallDisposition::Handled);
    // MIB_IF_TABLE_LEVEL: 0 = Normal, 1 = Raw, 2 = NormalWithoutStatistics.
    if level > 2 || !is_valid_guest_mut_ptr(table) {
        return ERROR_INVALID_PARAMETER;
    }
    // MIB_IF_TABLE2 header (16 bytes: NumEntries = 0, padding = 0).
    let mut buf = vec![0u64; 2].into_boxed_slice();
    let ptr_val = buf.as_mut_ptr().cast::<c_void>();
    st.mib_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr_val as usize, buf);
    // SAFETY: `table` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(table, ptr_val) };
    ERROR_SUCCESS
});

cli3_abi_fn!(pub hle_get_if_entry2(row: *mut c_void) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(IPHLPAPI_DLL, "GetIfEntry2", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(row) {
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_NOT_FOUND
});

cli3_abi_fn!(pub hle_free_mib_table(memory: *mut c_void) {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(IPHLPAPI_DLL, "FreeMibTable", HleCallDisposition::Handled);
    if !memory.is_null() {
        st.mib_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(memory as usize));
    }
});

// ---- 5. setupapi.dll (2 symbols) ----

cli3_abi_fn!(pub hle_setup_di_enum_device_interfaces(
    _device_info_set: *mut c_void,
    _device_info_data: *const c_void,
    _interface_class_guid: *const c_void,
    _member_index: u32,
    device_interface_data: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiEnumDeviceInterfaces",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(device_interface_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

cli3_abi_fn!(pub hle_setup_di_get_device_interface_detail_w(
    _device_info_set: *mut c_void,
    _device_interface_data: *const c_void,
    _device_interface_detail_data: *mut c_void,
    _device_interface_detail_data_size: u32,
    required_size: *mut u32,
    _device_info_data: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiGetDeviceInterfaceDetailW",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    st.set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

// ---- 6. shlwapi.dll (1 symbol) ----

cli3_abi_fn!(pub hle_path_is_network_path_w(psz_path: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(SHLWAPI_DLL, "PathIsNetworkPathW", HleCallDisposition::Handled);
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    let is_unc = path.starts_with("\\\\")
        && !path.starts_with("\\\\?\\")
        && !path.starts_with("\\\\.\\");
    i32::from(is_unc)
});

// ---- 7. ole32.dll (2 symbols) ----

cli3_abi_fn!(pub hle_co_initialize_security(
    _p_sec_desc: *mut c_void,
    _c_auth_svc: i32,
    _as_auth_svc: *mut c_void,
    _p_reserved1: *mut c_void,
    _dw_authn_level: u32,
    _dw_imp_level: u32,
    _p_auth_list: *mut c_void,
    _dw_capabilities: u32,
    _p_reserved3: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(OLE32_DLL, "CoInitializeSecurity", HleCallDisposition::Handled);
    S_OK
});

cli3_abi_fn!(pub hle_co_set_proxy_blanket(
    _p_proxy: *mut c_void,
    _dw_authn_svc: u32,
    _dw_authz_svc: u32,
    _p_server_princ_name: *mut u16,
    _dw_authn_level: u32,
    _dw_imp_level: u32,
    _p_auth_info: *mut c_void,
    _dw_capabilities: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(OLE32_DLL, "CoSetProxyBlanket", HleCallDisposition::Handled);
    S_OK
});

// ---- 8. ntdll.dll (3 symbols) ----

cli3_abi_fn!(pub hle_rtl_get_nt_version_numbers(
    major: *mut u32,
    minor: *mut u32,
    build: *mut u32,
) {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlGetNtVersionNumbers",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(major) {
        unsafe { ptr::write_unaligned(major, 10) };
    }
    if is_valid_guest_mut_ptr(minor) {
        unsafe { ptr::write_unaligned(minor, 0) };
    }
    if is_valid_guest_mut_ptr(build) {
        unsafe { ptr::write_unaligned(build, 0xF000_0000 | 19045) };
    }
});

cli3_abi_fn!(pub hle_nt_query_system_information(
    system_information_class: u32,
    system_information: *mut u8,
    system_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        NTDLL_DLL,
        "NtQuerySystemInformation",
        HleCallDisposition::Handled,
    );
    let write_ret = |needed: u32| {
        if is_valid_guest_mut_ptr(return_length) {
            unsafe { ptr::write_unaligned(return_length, needed) };
        }
    };
    match system_information_class {
        // SystemBasicInformation (64 bytes on Win64)
        0 => {
            const REQ: usize = 64;
            let live_cpus = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 64))
                .unwrap_or(4);
            let active_mask = if live_cpus >= 64 {
                usize::MAX
            } else {
                (1usize << live_cpus) - 1
            };
            write_ret(REQ as u32);
            if !is_valid_guest_mut_ptr(system_information)
                || (system_information_length as usize) < REQ
            {
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            unsafe {
                ptr::write_bytes(system_information, 0, REQ);
                ptr::write_unaligned(system_information.add(4).cast::<u32>(), 156_250); // TimerResolution
                ptr::write_unaligned(system_information.add(8).cast::<u32>(), 4096); // PageSize
                ptr::write_unaligned(system_information.add(12).cast::<u32>(), 4_194_304); // PhysicalPages
                ptr::write_unaligned(system_information.add(16).cast::<u32>(), 1); // LowestPage
                ptr::write_unaligned(system_information.add(20).cast::<u32>(), 4_194_304); // HighestPage
                ptr::write_unaligned(system_information.add(24).cast::<u32>(), 65536); // AllocationGranularity
                ptr::write_unaligned(system_information.add(32).cast::<usize>(), 0x10000);
                ptr::write_unaligned(system_information.add(40).cast::<usize>(), 0x7FFF_FFFE_FFFF);
                ptr::write_unaligned(system_information.add(48).cast::<usize>(), active_mask);
                *system_information.add(56) = live_cpus as u8; // NumberOfProcessors
            }
            NTSTATUS_SUCCESS
        }
        // SystemTimeOfDayInformation (48 bytes)
        3 => {
            const REQ: usize = 48;
            write_ret(REQ as u32);
            if !is_valid_guest_mut_ptr(system_information)
                || (system_information_length as usize) < REQ
            {
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let now_ft = current_filetime() as i64;
            unsafe {
                ptr::write_bytes(system_information, 0, REQ);
                ptr::write_unaligned(system_information.cast::<i64>(), now_ft - 600_000_000);
                ptr::write_unaligned(system_information.add(8).cast::<i64>(), now_ft);
            }
            NTSTATUS_SUCCESS
        }
        // SystemProcessInformation (single entry >= 256 bytes)
        5 => {
            const REQ: usize = 256;
            write_ret(REQ as u32);
            if !is_valid_guest_mut_ptr(system_information)
                || (system_information_length as usize) < REQ
            {
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            unsafe {
                ptr::write_bytes(system_information, 0, REQ);
                ptr::write_unaligned(system_information.add(4).cast::<u32>(), 1); // NumberOfThreads
                ptr::write_unaligned(
                    system_information.add(80).cast::<usize>(),
                    std::process::id() as usize,
                ); // UniqueProcessId
                ptr::write_unaligned(
                    system_information.add(144).cast::<usize>(),
                    16 * 1024 * 1024,
                ); // WorkingSetSize
            }
            NTSTATUS_SUCCESS
        }
        // SystemProcessorPerformanceInformation (48 bytes per CPU)
        8 => {
            const REQ: usize = 48;
            let live_cpus = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 64))
                .unwrap_or(4);
            let total_needed = (live_cpus * REQ) as u32;
            if !is_valid_guest_mut_ptr(system_information)
                || (system_information_length as usize) < REQ
            {
                write_ret(total_needed);
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let count = ((system_information_length as usize) / REQ).min(live_cpus);
            for i in 0..count {
                let p = unsafe { system_information.add(i * REQ) };
                unsafe {
                    ptr::write_bytes(p, 0, REQ);
                    ptr::write_unaligned(p.cast::<i64>(), 50_000_000); // IdleTime
                    ptr::write_unaligned(p.add(8).cast::<i64>(), 10_000_000); // KernelTime
                    ptr::write_unaligned(p.add(16).cast::<i64>(), 20_000_000); // UserTime
                }
            }
            write_ret((count * REQ) as u32);
            NTSTATUS_SUCCESS
        }
        _ => NTSTATUS_NOT_IMPLEMENTED,
    }
});

cli3_abi_fn!(pub hle_nt_query_information_process(
    _process_handle: *mut c_void,
    process_information_class: u32,
    process_information: *mut u8,
    process_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        NTDLL_DLL,
        "NtQueryInformationProcess",
        HleCallDisposition::Handled,
    );
    let write_ret = |needed: u32| {
        if is_valid_guest_mut_ptr(return_length) {
            unsafe { ptr::write_unaligned(return_length, needed) };
        }
    };
    match process_information_class {
        // ProcessBasicInformation (48 bytes)
        0 => {
            const REQ: usize = 48;
            write_ret(REQ as u32);
            if !is_valid_guest_mut_ptr(process_information)
                || (process_information_length as usize) < REQ
            {
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            unsafe {
                ptr::write_bytes(process_information, 0, REQ);
                ptr::write_unaligned(process_information.cast::<i32>(), 0x103); // STATUS_PENDING
                ptr::write_unaligned(
                    process_information.add(32).cast::<usize>(),
                    std::process::id() as usize,
                );
            }
            NTSTATUS_SUCCESS
        }
        // ProcessWow64Information (8 bytes = 0 for native Win64)
        26 => {
            const REQ: usize = 8;
            write_ret(REQ as u32);
            if !is_valid_guest_mut_ptr(process_information)
                || (process_information_length as usize) < REQ
            {
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            unsafe { ptr::write_unaligned(process_information.cast::<usize>(), 0) };
            NTSTATUS_SUCCESS
        }
        // ProcessImageFileName (27) / ProcessImageFileNameWin32 (43)
        27 | 43 => {
            let path = if process_information_class == 43 {
                "C:\\app\\target.exe"
            } else {
                "\\Device\\HarddiskVolume1\\app\\target.exe"
            };
            let units: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
            let byte_len = (units.len() - 1) * 2;
            let max_len = units.len() * 2;
            let req = 16 + max_len;
            write_ret(req as u32);
            if !is_valid_guest_mut_ptr(process_information)
                || (process_information_length as usize) < req
            {
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            unsafe {
                let str_ptr = process_information.add(16).cast::<u16>();
                ptr::write_unaligned(process_information.cast::<u16>(), byte_len as u16);
                ptr::write_unaligned(process_information.add(2).cast::<u16>(), max_len as u16);
                ptr::write_unaligned(process_information.add(8).cast::<usize>(), str_ptr as usize);
                ptr::copy_nonoverlapping(units.as_ptr(), str_ptr, units.len());
            }
            NTSTATUS_SUCCESS
        }
        _ => NTSTATUS_NOT_IMPLEMENTED,
    }
});

// ---- 9. kernel32.dll (6 symbols) ----

/// Expands `%VAR%` sequences using a caller-provided lookup function.
pub fn expand_env_vars_with<F>(input: &str, mut lookup: F) -> String
where
    F: FnMut(&str) -> Option<String>,
{
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find('%') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let Some(end) = after.find('%') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let key = &after[..end];
        if !key.is_empty() {
            if let Some(val) = lookup(key) {
                out.push_str(&val);
                rest = &after[end + 1..];
                continue;
            }
        }
        out.push('%');
        out.push_str(key);
        out.push('%');
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

cli3_abi_fn!(pub hle_expand_environment_strings_w(
    lp_src: *const u16,
    lp_dst: *mut u16,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        KERNEL32_DLL,
        "ExpandEnvironmentStringsW",
        HleCallDisposition::Handled,
    );
    let Some(src) = (unsafe { read_wstr_bounded(lp_src, 32768) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let expanded = expand_env_vars_with(&src, |k| sandbox_env_lookup(k).map(str::to_owned));
    let units: Vec<u16> = expanded.encode_utf16().chain(std::iter::once(0)).collect();
    let needed = units.len() as u32;
    if lp_dst.is_null() || n_size < needed {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(lp_dst) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller supplies a writable buffer of at least `n_size >= units.len()` `u16` elements.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), lp_dst, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    needed
});

cli3_abi_fn!(pub hle_virtual_query_ex(
    h_process: *mut c_void,
    lp_address: *const c_void,
    lp_buffer: *mut u8,
    dw_length: usize,
) -> usize {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(KERNEL32_DLL, "VirtualQueryEx", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_buffer) || dw_length < 48 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = h_process as usize;
    if h != usize::MAX && h != 0xFFFF_FFFF && h != (std::process::id() as usize) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let base = (lp_address as usize) & !0xFFF;
    // MEMORY_BASIC_INFORMATION (48 bytes on Win64).
    unsafe {
        ptr::write_bytes(lp_buffer, 0, 48);
        ptr::write_unaligned(lp_buffer.cast::<usize>(), base);
        ptr::write_unaligned(lp_buffer.add(8).cast::<usize>(), base);
        ptr::write_unaligned(lp_buffer.add(16).cast::<u32>(), 0x04); // PAGE_READWRITE
        ptr::write_unaligned(lp_buffer.add(24).cast::<usize>(), 4096); // RegionSize
        ptr::write_unaligned(lp_buffer.add(32).cast::<u32>(), 0x1000); // MEM_COMMIT
        ptr::write_unaligned(lp_buffer.add(36).cast::<u32>(), 0x04); // PAGE_READWRITE
        ptr::write_unaligned(lp_buffer.add(40).cast::<u32>(), 0x20000); // MEM_PRIVATE
    }
    st.set_last_error(ERROR_SUCCESS);
    48
});

cli3_abi_fn!(pub hle_heap_compact(h_heap: *mut c_void, _dw_flags: u32) -> usize {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(KERNEL32_DLL, "HeapCompact", HleCallDisposition::Handled);
    if h_heap.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    4096
});

fn write_filetime(dst: *mut u64, ticks: u64) {
    if is_valid_guest_mut_ptr(dst) {
        // SAFETY: Validated writable `FILETIME` (8 bytes).
        unsafe { ptr::write_unaligned(dst, ticks) };
    }
}

fn current_filetime() -> u64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    (secs + 11_644_473_600) * 10_000_000
}

cli3_abi_fn!(pub hle_get_system_times(
    lp_idle_time: *mut u64,
    lp_kernel_time: *mut u64,
    lp_user_time: *mut u64,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(KERNEL32_DLL, "GetSystemTimes", HleCallDisposition::Handled);
    write_filetime(lp_idle_time, 50_000_000);
    write_filetime(lp_kernel_time, 10_000_000);
    write_filetime(lp_user_time, 20_000_000);
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_get_process_io_counters(
    h_process: *mut c_void,
    lp_io_counters: *mut u8,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetProcessIoCounters",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() || !is_valid_guest_mut_ptr(lp_io_counters) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // IO_COUNTERS is 48 bytes (6 * u64).
    unsafe { ptr::write_bytes(lp_io_counters, 0, 48) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_read_process_memory(
    _h_process: *mut c_void,
    _lp_base_address: *const c_void,
    _lp_buffer: *mut u8,
    _n_size: usize,
    lp_number_of_bytes_read: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        KERNEL32_DLL,
        "ReadProcessMemory",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_mut_ptr(lp_number_of_bytes_read) {
        unsafe { ptr::write_unaligned(lp_number_of_bytes_read, 0) };
    }
    st.set_last_error(ERROR_ACCESS_DENIED);
    0
});

// ---- 10. advapi32.dll (9 symbols) ----

cli3_abi_fn!(pub hle_get_user_name_w(
    lp_buffer: *mut u16,
    pcb_buffer: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "GetUserNameW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pcb_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let units: Vec<u16> = SANDBOX_USERNAME
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let needed = units.len() as u32;
    let cap = unsafe { ptr::read_unaligned(pcb_buffer) };
    unsafe { ptr::write_unaligned(pcb_buffer, needed) };
    if lp_buffer.is_null() || cap < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable buffer of length `cap >= needed`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_create_well_known_sid(
    well_known_sid_type: u32,
    _domain_sid: *const c_void,
    p_sid: *mut u8,
    cb_sid: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        ADVAPI32_DLL,
        "CreateWellKnownSid",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(cb_sid) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(bytes) = super::cli_batch_ext::well_known_sid_bytes(well_known_sid_type) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let cap = unsafe { ptr::read_unaligned(cb_sid) };
    unsafe { ptr::write_unaligned(cb_sid, bytes.len() as u32) };
    if p_sid.is_null() || (cap as usize) < bytes.len() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(p_sid) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), p_sid, bytes.len()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_get_length_sid(p_sid: *const c_void) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "GetLengthSid", HleCallDisposition::Handled);
    let Some((_, subs)) = (unsafe { parse_guest_sid(p_sid) }) else {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    };
    st.set_last_error(ERROR_SUCCESS);
    (8 + subs.len() * 4) as u32
});

cli3_abi_fn!(pub hle_copy_sid(
    n_destination_sid_length: u32,
    p_destination_sid: *mut u8,
    p_source_sid: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "CopySid", HleCallDisposition::Handled);
    let Some((auth, subs)) = (unsafe { parse_guest_sid(p_source_sid) }) else {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    };
    let bytes = build_sid_bytes(auth, &subs);
    if !is_valid_guest_mut_ptr(p_destination_sid) || (n_destination_sid_length as usize) < bytes.len()
    {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), p_destination_sid, bytes.len()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_lookup_account_sid_w(
    _lp_system_name: *const u16,
    sid: *const c_void,
    name: *mut u16,
    cch_name: *mut u32,
    referenced_domain_name: *mut u16,
    cch_referenced_domain_name: *mut u32,
    pe_use: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(
        ADVAPI32_DLL,
        "LookupAccountSidW",
        HleCallDisposition::Handled,
    );
    if unsafe { parse_guest_sid(sid) }.is_none() {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    }
    if !is_valid_guest_mut_ptr(cch_name)
        || !is_valid_guest_mut_ptr(cch_referenced_domain_name)
        || !is_valid_guest_mut_ptr(pe_use)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let name_cap = unsafe { ptr::read_unaligned(cch_name) };
    let dom_cap = unsafe { ptr::read_unaligned(cch_referenced_domain_name) };
    let name_res = write_wstr_with_cap(name, name_cap, SANDBOX_USERNAME);
    let dom_res = write_wstr_with_cap(referenced_domain_name, dom_cap, SANDBOX_COMPUTER_NAME);
    match (name_res, dom_res) {
        (Ok(n_len), Ok(d_len)) => {
            unsafe {
                ptr::write_unaligned(cch_name, n_len);
                ptr::write_unaligned(cch_referenced_domain_name, d_len);
                ptr::write_unaligned(pe_use, 1); // SidTypeUser
            }
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        (n_r, d_r) => {
            if let Err(need) = n_r {
                unsafe { ptr::write_unaligned(cch_name, need) };
            }
            if let Err(need) = d_r {
                unsafe { ptr::write_unaligned(cch_referenced_domain_name, need) };
            }
            st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            0
        }
    }
});

cli3_abi_fn!(pub hle_duplicate_token(
    existing_token_handle: *mut c_void,
    impersonation_level: u32,
    duplicate_token_handle: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "DuplicateToken", HleCallDisposition::Handled);
    if impersonation_level > 3 || !is_valid_guest_mut_ptr(duplicate_token_handle) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if existing_token_handle.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let handle = default_os_ext().api_set_ext.alloc_synthetic_token(0x000F_01FF);
    unsafe { ptr::write_unaligned(duplicate_token_handle, handle) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_duplicate_token_ex(
    h_existing_token: *mut c_void,
    dw_desired_access: u32,
    _lp_token_attributes: *const c_void,
    impersonation_level: u32,
    _token_type: u32,
    ph_new_token: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "DuplicateTokenEx", HleCallDisposition::Handled);
    if impersonation_level > 3 || !is_valid_guest_mut_ptr(ph_new_token) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if h_existing_token.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let access = if dw_desired_access == 0 {
        0x000F_01FF
    } else {
        dw_desired_access
    };
    let handle = default_os_ext().api_set_ext.alloc_synthetic_token(access);
    unsafe { ptr::write_unaligned(ph_new_token, handle) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_get_file_security_w(
    lp_file_name: *const u16,
    _requested_information: u32,
    p_security_descriptor: *mut u8,
    n_length: u32,
    lpn_length_needed: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "GetFileSecurityW", HleCallDisposition::Handled);
    let Some(path) = (unsafe { read_wstr_bounded(lp_file_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !is_valid_guest_mut_ptr(lpn_length_needed) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let exists_via_vfs = st
        .attached_vfs
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|vfs| vfs.resolve_guest_path(&path).ok())
        .is_some_and(|(host_p, _)| host_p.exists());
    let path_ok = !path.is_empty() && (exists_via_vfs || default_os_ext().cli_batch2_ext.resolve_host_path(&path).is_ok_and(|p| p.exists()));
    if !path_ok && path.trim().is_empty() {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    }
    let user_sid = synthetic_user_sid();
    let sd_len = 20 + user_sid.len();
    unsafe { ptr::write_unaligned(lpn_length_needed, sd_len as u32) };
    if p_security_descriptor.is_null() || (n_length as usize) < sd_len {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(p_security_descriptor) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Self-relative SECURITY_DESCRIPTOR_RELATIVE (20 bytes) + embedded owner SID.
    unsafe {
        ptr::write_bytes(p_security_descriptor, 0, sd_len);
        *p_security_descriptor = 1; // Revision = 1
        ptr::write_unaligned(p_security_descriptor.add(2).cast::<u16>(), 0x8004); // SE_SELF_RELATIVE | SE_DACL_PRESENT
        ptr::write_unaligned(p_security_descriptor.add(4).cast::<u32>(), 20); // OffsetOwner = 20
        ptr::copy_nonoverlapping(user_sid.as_ptr(), p_security_descriptor.add(20), user_sid.len());
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli3_abi_fn!(pub hle_get_security_info(
    handle: *mut c_void,
    _object_type: u32,
    _security_info: u32,
    ppsid_owner: *mut *mut c_void,
    ppsid_group: *mut *mut c_void,
    pp_dacl: *mut *mut c_void,
    pp_sacl: *mut *mut c_void,
    pp_security_descriptor: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch3_ext;
    st.record_call(ADVAPI32_DLL, "GetSecurityInfo", HleCallDisposition::Handled);
    if handle.is_null() {
        return ERROR_INVALID_HANDLE;
    }
    let user_sid = synthetic_user_sid();
    let sd_len = 20 + user_sid.len();
    let sd_ptr = default_os_ext().cli_batch_ext.alloc_local_zeroed(sd_len);
    if sd_ptr.is_null() {
        return ERROR_INSUFFICIENT_BUFFER;
    }
    unsafe {
        *sd_ptr = 1; // Revision = 1
        ptr::write_unaligned(sd_ptr.add(2).cast::<u16>(), 0x8004); // SE_SELF_RELATIVE | SE_DACL_PRESENT
        ptr::write_unaligned(sd_ptr.add(4).cast::<u32>(), 20); // OffsetOwner
        ptr::copy_nonoverlapping(user_sid.as_ptr(), sd_ptr.add(20), user_sid.len());
    }
    let owner_ptr = unsafe { sd_ptr.add(20).cast::<c_void>() };
    if is_valid_guest_mut_ptr(ppsid_owner) {
        unsafe { ptr::write_unaligned(ppsid_owner, owner_ptr) };
    }
    if is_valid_guest_mut_ptr(ppsid_group) {
        unsafe { ptr::write_unaligned(ppsid_group, owner_ptr) };
    }
    if is_valid_guest_mut_ptr(pp_dacl) {
        unsafe { ptr::write_unaligned(pp_dacl, ptr::null_mut()) };
    }
    if is_valid_guest_mut_ptr(pp_sacl) {
        unsafe { ptr::write_unaligned(pp_sacl, ptr::null_mut()) };
    }
    if is_valid_guest_mut_ptr(pp_security_descriptor) {
        unsafe { ptr::write_unaligned(pp_security_descriptor, sd_ptr.cast::<c_void>()) };
    }
    ERROR_SUCCESS
});

// ---- 11. vcruntime140.dll (4 symbols) ----

cli3_abi_fn!(pub hle_vcrt_wcschr(s: *const u16, c: u16) -> *mut u16 {
    if !is_valid_guest_ptr(s) {
        return ptr::null_mut();
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Caller provides a NUL-terminated UTF-16 string.
        let ch = unsafe { ptr::read_unaligned(s.add(i)) };
        if ch == c {
            return unsafe { s.add(i).cast_mut() };
        }
        if ch == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
});

cli3_abi_fn!(pub hle_vcrt_memchr(s: *const u8, c: i32, n: usize) -> *mut u8 {
    if n == 0 || !is_valid_guest_ptr(s) {
        return ptr::null_mut();
    }
    let needle = c as u8;
    // SAFETY: Caller guarantees `s` is readable for `n` bytes.
    let slice = unsafe { std::slice::from_raw_parts(s, n) };
    match slice.iter().position(|&b| b == needle) {
        Some(idx) => unsafe { s.add(idx).cast_mut() },
        None => ptr::null_mut(),
    }
});

cli3_abi_fn!(pub hle_vcrt_strchr(s: *const u8, c: i32) -> *mut u8 {
    if !is_valid_guest_ptr(s) {
        return ptr::null_mut();
    }
    let needle = c as u8;
    let mut i = 0usize;
    loop {
        // SAFETY: Caller provides a NUL-terminated string.
        let b = unsafe { *s.add(i) };
        if b == needle {
            return unsafe { s.add(i).cast_mut() };
        }
        if b == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
});

cli3_abi_fn!(pub hle_vcrt_strrchr(s: *const u8, c: i32) -> *mut u8 {
    if !is_valid_guest_ptr(s) {
        return ptr::null_mut();
    }
    let needle = c as u8;
    let mut i = 0usize;
    let mut last: *mut u8 = ptr::null_mut();
    loop {
        // SAFETY: Caller provides a NUL-terminated string.
        let b = unsafe { *s.add(i) };
        if b == needle {
            last = unsafe { s.add(i).cast_mut() };
        }
        if b == 0 {
            return last;
        }
        i += 1;
    }
});

// ---- 12. ucrtbase.dll (15 symbols) ----

cli3_abi_fn!(pub hle_crt_wtoi64(s: *const u16) -> i64 {
    let Some(raw) = (unsafe { read_wstr_bounded(s, 128) }) else {
        return 0;
    };
    let trimmed = raw.trim_start();
    let (neg, digits) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    if end == 0 {
        return 0;
    }
    let Ok(val) = digits[..end].parse::<u64>() else {
        return if neg { i64::MIN } else { i64::MAX };
    };
    if neg {
        (val as i64).wrapping_neg()
    } else {
        val.min(i64::MAX as u64) as i64
    }
});

cli3_abi_fn!(pub hle_crt_wtoi(s: *const u16) -> i32 {
    let v = unsafe { hle_crt_wtoi64(s) };
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
});

cli3_abi_fn!(pub hle_crt_wtof(s: *const u16) -> f64 {
    let Some(raw) = (unsafe { read_wstr_bounded(s, 128) }) else {
        return 0.0;
    };
    let trimmed = raw.trim_start();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return 0.0;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let exp_start = i;
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            exp_digits = true;
            i += 1;
        }
        if !exp_digits {
            i = exp_start;
        }
    }
    trimmed[..i].parse::<f64>().unwrap_or(0.0)
});

cli3_abi_fn!(pub hle_crt_dsign(x: f64) -> i32 {
    i32::from((x.to_bits() >> 63) != 0)
});

cli3_abi_fn!(pub hle_crt_isupper(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_uppercase())
});

cli3_abi_fn!(pub hle_crt_islower(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_lowercase())
});

cli3_abi_fn!(pub hle_crt_ispunct(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_punctuation())
});

cli3_abi_fn!(pub hle_crt_iscntrl(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_control())
});

cli3_abi_fn!(pub hle_crt_wcsncmp(s1: *const u16, s2: *const u16, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if !is_valid_guest_ptr(s1) || !is_valid_guest_ptr(s2) {
        return 0;
    }
    for i in 0..n {
        let a = unsafe { ptr::read_unaligned(s1.add(i)) };
        let b = unsafe { ptr::read_unaligned(s2.add(i)) };
        if a != b {
            return if a < b { -1 } else { 1 };
        }
        if a == 0 {
            return 0;
        }
    }
    0
});

cli3_abi_fn!(pub hle_crt_msize(memblock: *mut c_void) -> usize {
    if memblock.is_null() {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return usize::MAX;
    }
    0
});

cli3_abi_fn!(pub hle_crt_difftime64(time1: i64, time0: i64) -> f64 {
    (time1 - time0) as f64
});

cli3_abi_fn!(pub hle_crt_getdrive() -> i32 {
    3 // C:
});

cli3_abi_fn!(pub hle_crt_wchmod(filename: *const u16, pmode: i32) -> i32 {
    let st2 = &default_os_ext().cli_batch2_ext;
    let st3 = &default_os_ext().cli_batch3_ext;
    st3.record_call(UCRTBASE_DLL, "_wchmod", HleCallDisposition::Handled);
    let Some(raw) = (unsafe { read_wstr_bounded(filename, 4096) }) else {
        st2.set_errno(EINVAL);
        return -1;
    };
    let host_path = match st2.resolve_host_path(&raw) {
        Ok(p) => p,
        Err(err) => {
            st2.set_errno(err);
            return -1;
        }
    };
    let meta = match fs::metadata(&host_path) {
        Ok(m) => m,
        Err(err) => {
            st2.set_errno(map_io_err_to_errno(&err));
            return -1;
        }
    };
    let mut perms = meta.permissions();
    perms.set_readonly((pmode & 0x0080) == 0);
    match fs::set_permissions(&host_path, perms) {
        Ok(()) => {
            st2.set_errno(0);
            0
        }
        Err(err) => {
            st2.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

cli3_abi_fn!(pub hle_crt_waccess(path: *const u16, mode: i32) -> i32 {
    let st2 = &default_os_ext().cli_batch2_ext;
    let st3 = &default_os_ext().cli_batch3_ext;
    st3.record_call(UCRTBASE_DLL, "_waccess", HleCallDisposition::Handled);
    let Some(raw) = (unsafe { read_wstr_bounded(path, 4096) }) else {
        st2.set_errno(EINVAL);
        return -1;
    };
    let host_path = match st2.resolve_host_path(&raw) {
        Ok(p) => p,
        Err(err) => {
            st2.set_errno(err);
            return -1;
        }
    };
    let meta = match fs::metadata(&host_path) {
        Ok(m) => m,
        Err(err) => {
            st2.set_errno(map_io_err_to_errno(&err));
            return -1;
        }
    };
    if (mode & 2) != 0 && meta.permissions().readonly() {
        st2.set_errno(13); // EACCES
        return -1;
    }
    st2.set_errno(0);
    0
});

cli3_abi_fn!(pub hle_crt_chsize_s(fd: i32, size: i64) -> i32 {
    let st3 = &default_os_ext().cli_batch3_ext;
    st3.record_call(UCRTBASE_DLL, "_chsize_s", HleCallDisposition::Handled);
    if !(0..=i64::from(i32::MAX)).contains(&size) {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return EINVAL;
    }
    let rc = unsafe { super::godot_msvcrt_gdi_final::hle_crt_chsize(fd, size as i32) };
    if rc == 0 {
        0
    } else {
        let err = default_os_ext().godot_msvcrt_gdi_final.last_errno();
        if err == 0 {
            EINVAL
        } else {
            err
        }
    }
});

unsafe fn vsnprintf_s_common(
    sym: &str,
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    max_count: usize,
    format: *const u8,
    arglist: *const u64,
) -> i32 {
    default_os_ext()
        .cli_batch3_ext
        .record_call(UCRTBASE_DLL, sym, HleCallDisposition::Handled);
    let Some(fmt) = (unsafe { read_cstr_bounded(format, 65536) }) else {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return -1;
    };
    let formatted = unsafe { format_ucrt_printf(&fmt, arglist) };
    let bytes = formatted.as_bytes();
    let standard_snprintf = (options & CRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR) != 0;
    if buffer.is_null() {
        if buffer_count == 0 {
            return bytes.len() as i32;
        }
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return -1;
    }
    if !is_valid_guest_mut_ptr(buffer) || buffer_count == 0 {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return -1;
    }
    let cap = buffer_count.min(max_count.saturating_add(1)).max(1);
    let copy_len = bytes.len().min(cap - 1);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_len);
        *buffer.add(copy_len) = 0;
    }
    if bytes.len() < cap || (standard_snprintf && max_count == usize::MAX) {
        bytes.len() as i32
    } else if max_count != usize::MAX && copy_len == max_count {
        copy_len as i32
    } else {
        -1
    }
}

cli3_abi_fn!(pub hle_stdio_common_vsprintf_s(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    unsafe {
        vsnprintf_s_common(
            "__stdio_common_vsprintf_s",
            options,
            buffer,
            buffer_count,
            usize::MAX,
            format,
            arglist,
        )
    }
});

cli3_abi_fn!(pub hle_stdio_common_vsnprintf_s(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    max_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    unsafe {
        vsnprintf_s_common(
            "__stdio_common_vsnprintf_s",
            options,
            buffer,
            buffer_count,
            max_count,
            format,
            arglist,
        )
    }
});

// ---- Classification & Export Lookup ----

/// Classifies Win64 OS imports implemented by `cli_batch3_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            PDH_DLL,
            "PdhOpenQueryA"
            | "PdhOpenQueryW"
            | "PdhCloseQuery"
            | "PdhAddEnglishCounterW"
            | "PdhRemoveCounter"
            | "PdhCollectQueryData"
            | "PdhCollectQueryDataEx"
            | "PdhGetFormattedCounterValue"
            | "PdhEnumObjectsW",
        )
        | (PSAPI_DLL, "GetModuleFileNameExW" | "GetProcessMemoryInfo" | "GetPerformanceInfo")
        | (POWRPROF_DLL, "CallNtPowerInformation")
        | (IPHLPAPI_DLL, "GetIfTable2" | "GetIfTable2Ex" | "GetIfEntry2" | "FreeMibTable")
        | (SETUPAPI_DLL, "SetupDiEnumDeviceInterfaces" | "SetupDiGetDeviceInterfaceDetailW")
        | (SHLWAPI_DLL, "PathIsNetworkPathW")
        | (OLE32_DLL, "CoInitializeSecurity" | "CoSetProxyBlanket")
        | (
            NTDLL_DLL,
            "RtlGetNtVersionNumbers" | "NtQuerySystemInformation" | "NtQueryInformationProcess",
        )
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "ExpandEnvironmentStringsW"
            | "VirtualQueryEx"
            | "HeapCompact"
            | "GetSystemTimes"
            | "GetProcessIoCounters"
            | "ReadProcessMemory",
        )
        | (
            ADVAPI32_DLL,
            "GetUserNameW" | "CreateWellKnownSid" | "GetLengthSid" | "CopySid"
            | "LookupAccountSidW" | "DuplicateToken" | "DuplicateTokenEx" | "GetFileSecurityW"
            | "GetSecurityInfo",
        )
        | (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "wcschr" | "memchr" | "strchr" | "strrchr")
        | (
            MSVCRT_DLL | UCRTBASE_DLL,
            "_wtoi"
            | "_wtoi64"
            | "_wtof"
            | "_dsign"
            | "isupper"
            | "islower"
            | "ispunct"
            | "iscntrl"
            | "wcsncmp"
            | "_msize"
            | "_difftime64"
            | "_getdrive"
            | "_wchmod"
            | "_waccess"
            | "_chsize_s"
            | "__stdio_common_vsprintf_s"
            | "__stdio_common_vsnprintf_s",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (PDH_DLL, "PdhOpenQueryA") => hle_pdh_open_query_a as *const () as usize,
        (PDH_DLL, "PdhOpenQueryW") => hle_pdh_open_query_w as *const () as usize,
        (PDH_DLL, "PdhCloseQuery") => hle_pdh_close_query as *const () as usize,
        (PDH_DLL, "PdhAddEnglishCounterW") => hle_pdh_add_english_counter_w as *const () as usize,
        (PDH_DLL, "PdhRemoveCounter") => hle_pdh_remove_counter as *const () as usize,
        (PDH_DLL, "PdhCollectQueryData") => hle_pdh_collect_query_data as *const () as usize,
        (PDH_DLL, "PdhCollectQueryDataEx") => hle_pdh_collect_query_data_ex as *const () as usize,
        (PDH_DLL, "PdhGetFormattedCounterValue") => {
            hle_pdh_get_formatted_counter_value as *const () as usize
        }
        (PDH_DLL, "PdhEnumObjectsW") => hle_pdh_enum_objects_w as *const () as usize,

        (PSAPI_DLL, "GetModuleFileNameExW") => hle_get_module_file_name_ex_w as *const () as usize,
        (PSAPI_DLL, "GetProcessMemoryInfo") => hle_get_process_memory_info as *const () as usize,
        (PSAPI_DLL, "GetPerformanceInfo") => hle_get_performance_info as *const () as usize,

        (POWRPROF_DLL, "CallNtPowerInformation") => {
            hle_call_nt_power_information as *const () as usize
        }

        (IPHLPAPI_DLL, "GetIfTable2") => hle_get_if_table2 as *const () as usize,
        (IPHLPAPI_DLL, "GetIfTable2Ex") => hle_get_if_table2_ex as *const () as usize,
        (IPHLPAPI_DLL, "GetIfEntry2") => hle_get_if_entry2 as *const () as usize,
        (IPHLPAPI_DLL, "FreeMibTable") => hle_free_mib_table as *const () as usize,

        (SETUPAPI_DLL, "SetupDiEnumDeviceInterfaces") => {
            hle_setup_di_enum_device_interfaces as *const () as usize
        }
        (SETUPAPI_DLL, "SetupDiGetDeviceInterfaceDetailW") => {
            hle_setup_di_get_device_interface_detail_w as *const () as usize
        }

        (SHLWAPI_DLL, "PathIsNetworkPathW") => hle_path_is_network_path_w as *const () as usize,

        (OLE32_DLL, "CoInitializeSecurity") => hle_co_initialize_security as *const () as usize,
        (OLE32_DLL, "CoSetProxyBlanket") => hle_co_set_proxy_blanket as *const () as usize,

        (NTDLL_DLL, "RtlGetNtVersionNumbers") => {
            hle_rtl_get_nt_version_numbers as *const () as usize
        }
        (NTDLL_DLL, "NtQuerySystemInformation") => {
            hle_nt_query_system_information as *const () as usize
        }
        (NTDLL_DLL, "NtQueryInformationProcess") => {
            hle_nt_query_information_process as *const () as usize
        }

        (KERNEL32_DLL | KERNELBASE_DLL, "ExpandEnvironmentStringsW") => {
            hle_expand_environment_strings_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VirtualQueryEx") => {
            hle_virtual_query_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "HeapCompact") => hle_heap_compact as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetSystemTimes") => {
            hle_get_system_times as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProcessIoCounters") => {
            hle_get_process_io_counters as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadProcessMemory") => {
            hle_read_process_memory as *const () as usize
        }

        (ADVAPI32_DLL, "GetUserNameW") => hle_get_user_name_w as *const () as usize,
        (ADVAPI32_DLL, "CreateWellKnownSid") => hle_create_well_known_sid as *const () as usize,
        (ADVAPI32_DLL, "GetLengthSid") => hle_get_length_sid as *const () as usize,
        (ADVAPI32_DLL, "CopySid") => hle_copy_sid as *const () as usize,
        (ADVAPI32_DLL, "LookupAccountSidW") => hle_lookup_account_sid_w as *const () as usize,
        (ADVAPI32_DLL, "DuplicateToken") => hle_duplicate_token as *const () as usize,
        (ADVAPI32_DLL, "DuplicateTokenEx") => hle_duplicate_token_ex as *const () as usize,
        (ADVAPI32_DLL, "GetFileSecurityW") => hle_get_file_security_w as *const () as usize,
        (ADVAPI32_DLL, "GetSecurityInfo") => hle_get_security_info as *const () as usize,

        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "wcschr") => hle_vcrt_wcschr as *const () as usize,
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "memchr") => hle_vcrt_memchr as *const () as usize,
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "strchr") => hle_vcrt_strchr as *const () as usize,
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "strrchr") => {
            hle_vcrt_strrchr as *const () as usize
        }

        (MSVCRT_DLL | UCRTBASE_DLL, "_wtoi") => hle_crt_wtoi as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wtoi64") => hle_crt_wtoi64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wtof") => hle_crt_wtof as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_dsign") => hle_crt_dsign as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isupper") => hle_crt_isupper as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "islower") => hle_crt_islower as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "ispunct") => hle_crt_ispunct as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "iscntrl") => hle_crt_iscntrl as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "wcsncmp") => hle_crt_wcsncmp as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_msize") => hle_crt_msize as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_difftime64") => hle_crt_difftime64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_getdrive") => hle_crt_getdrive as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wchmod") => hle_crt_wchmod as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_waccess") => hle_crt_waccess as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_chsize_s") => hle_crt_chsize_s as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "__stdio_common_vsprintf_s") => {
            hle_stdio_common_vsprintf_s as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, "__stdio_common_vsnprintf_s") => {
            hle_stdio_common_vsnprintf_s as *const () as usize
        }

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

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch3_all_exports_classify_and_resolve() {
        let pairs = [
            ("pdh.dll", "PdhOpenQueryA"),
            ("pdh.dll", "PdhOpenQueryW"),
            ("pdh.dll", "PdhCloseQuery"),
            ("pdh.dll", "PdhAddEnglishCounterW"),
            ("pdh.dll", "PdhRemoveCounter"),
            ("pdh.dll", "PdhCollectQueryData"),
            ("pdh.dll", "PdhCollectQueryDataEx"),
            ("pdh.dll", "PdhGetFormattedCounterValue"),
            ("pdh.dll", "PdhEnumObjectsW"),
            ("psapi.dll", "GetModuleFileNameExW"),
            ("psapi.dll", "GetProcessMemoryInfo"),
            ("psapi.dll", "GetPerformanceInfo"),
            ("powrprof.dll", "CallNtPowerInformation"),
            ("iphlpapi.dll", "GetIfTable2"),
            ("iphlpapi.dll", "GetIfTable2Ex"),
            ("iphlpapi.dll", "GetIfEntry2"),
            ("iphlpapi.dll", "FreeMibTable"),
            ("setupapi.dll", "SetupDiEnumDeviceInterfaces"),
            ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailW"),
            ("shlwapi.dll", "PathIsNetworkPathW"),
            ("ole32.dll", "CoInitializeSecurity"),
            ("ole32.dll", "CoSetProxyBlanket"),
            ("ntdll.dll", "RtlGetNtVersionNumbers"),
            ("ntdll.dll", "NtQuerySystemInformation"),
            ("ntdll.dll", "NtQueryInformationProcess"),
            ("kernel32.dll", "ExpandEnvironmentStringsW"),
            ("kernel32.dll", "VirtualQueryEx"),
            ("kernel32.dll", "HeapCompact"),
            ("kernel32.dll", "GetSystemTimes"),
            ("kernel32.dll", "GetProcessIoCounters"),
            ("kernel32.dll", "ReadProcessMemory"),
            ("advapi32.dll", "GetUserNameW"),
            ("advapi32.dll", "CreateWellKnownSid"),
            ("advapi32.dll", "GetLengthSid"),
            ("advapi32.dll", "CopySid"),
            ("advapi32.dll", "LookupAccountSidW"),
            ("advapi32.dll", "DuplicateToken"),
            ("advapi32.dll", "DuplicateTokenEx"),
            ("advapi32.dll", "GetFileSecurityW"),
            ("advapi32.dll", "GetSecurityInfo"),
            ("vcruntime140.dll", "wcschr"),
            ("vcruntime140.dll", "memchr"),
            ("vcruntime140.dll", "strchr"),
            ("vcruntime140.dll", "strrchr"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "_wtoi64"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_dsign"),
            ("api-ms-win-crt-string-l1-1-0.dll", "isupper"),
            ("api-ms-win-crt-string-l1-1-0.dll", "islower"),
            ("api-ms-win-crt-string-l1-1-0.dll", "ispunct"),
            ("api-ms-win-crt-string-l1-1-0.dll", "iscntrl"),
            ("api-ms-win-crt-string-l1-1-0.dll", "wcsncmp"),
            ("api-ms-win-crt-heap-l1-1-0.dll", "_msize"),
            ("api-ms-win-crt-time-l1-1-0.dll", "_difftime64"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_getdrive"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wchmod"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_waccess"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "_chsize_s"),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "__stdio_common_vsprintf_s",
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "__stdio_common_vsnprintf_s",
            ),
        ];
        for (dll, sym) in pairs {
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
    fn cli_batch3_pdh_sid_env_and_crt_behavior() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        default_os_ext().cli_batch3_ext.reset();

        unsafe {
            // PDH query/counter lifecycle
            let mut q: *mut c_void = ptr::null_mut();
            let mut c: *mut c_void = ptr::null_mut();
            let counter_path = wide_z("\\Processor(_Total)\\% Processor Time");
            assert_eq!(hle_pdh_open_query_w(ptr::null(), 0, &mut q), 0);
            assert_eq!(
                hle_pdh_add_english_counter_w(q, counter_path.as_ptr(), 0, &mut c),
                0
            );
            assert_eq!(hle_pdh_collect_query_data(q), 0);
            let mut val_type = 99u32;
            let mut val_buf = [0xFFu8; 16];
            assert_eq!(
                hle_pdh_get_formatted_counter_value(c, 0x200, &mut val_type, val_buf.as_mut_ptr()),
                0
            );
            assert_eq!(&val_buf[..4], &[0, 0, 0, 0]);
            assert_eq!(hle_pdh_remove_counter(c), 0);
            assert_eq!(hle_pdh_close_query(q), 0);

            // Privacy-safe GetUserNameW + ExpandEnvironmentStringsW
            let mut uname = [0u16; 64];
            let mut ulen = 64u32;
            assert_eq!(hle_get_user_name_w(uname.as_mut_ptr(), &mut ulen), 1);
            assert_eq!(
                String::from_utf16_lossy(&uname[..(ulen as usize - 1)]),
                SANDBOX_USERNAME
            );

            let src = wide_z("%USERNAME%\\bin");
            let mut dst = [0u16; 64];
            let n = hle_expand_environment_strings_w(src.as_ptr(), dst.as_mut_ptr(), 64);
            assert!(n > 1);
            assert_eq!(
                String::from_utf16_lossy(&dst[..(n as usize - 1)]),
                format!("{SANDBOX_USERNAME}\\bin")
            );

            // SID creation + lookup + copy
            let mut sid_buf = [0u8; 64];
            let mut sid_len = 64u32;
            assert_eq!(
                hle_create_well_known_sid(1, ptr::null(), sid_buf.as_mut_ptr(), &mut sid_len),
                1
            );
            assert_eq!(hle_get_length_sid(sid_buf.as_ptr().cast()), sid_len);

            // NT version + CRT helpers
            let (mut maj, mut min, mut bld) = (0u32, 0u32, 0u32);
            hle_rtl_get_nt_version_numbers(&mut maj, &mut min, &mut bld);
            assert_eq!((maj, min, bld & 0xFFFF), (10, 0, 19045));

            let num_w = wide_z("  -420019xyz");
            assert_eq!(hle_crt_wtoi64(num_w.as_ptr()), -420019);
            assert_eq!(hle_crt_wtoi(num_w.as_ptr()), -420019);
            let big_pos = wide_z("999999999999");
            let big_neg = wide_z("-999999999999");
            assert_eq!(hle_crt_wtoi(big_pos.as_ptr()), i32::MAX);
            assert_eq!(hle_crt_wtoi(big_neg.as_ptr()), i32::MIN);
            assert_eq!(hle_crt_wtoi(ptr::null()), 0);
            let f_w = wide_z("  -12.5e1abc");
            assert!((hle_crt_wtof(f_w.as_ptr()) - (-125.0)).abs() < 1e-9);
            assert_eq!(hle_crt_wtof(ptr::null()), 0.0);
            assert_eq!(
                lookup_win64_os_export("ucrtbase.dll", "_wtof"),
                Some(hle_crt_wtof as *const () as usize as u64)
            );
            assert_eq!(
                lookup_win64_os_export("msvcrt.dll", "_wtoi"),
                Some(hle_crt_wtoi as *const () as usize as u64)
            );
            assert_eq!(
                lookup_win64_os_export("ucrtbase.dll", "_wtoi"),
                Some(hle_crt_wtoi as *const () as usize as u64)
            );
            assert_eq!(hle_crt_dsign(-3.5), 1);
            assert_eq!(hle_crt_dsign(3.5), 0);
            assert_eq!(hle_crt_getdrive(), 3);
            assert_eq!(hle_crt_difftime64(1000, 250), 750.0);

            // PathIsNetworkPathW
            let unc = wide_z("\\\\server\\share\\file");
            let local = wide_z("C:\\app\\file");
            assert_eq!(hle_path_is_network_path_w(unc.as_ptr()), 1);
            assert_eq!(hle_path_is_network_path_w(local.as_ptr()), 0);
        }
    }

    #[test]
    fn entry147_extended_module_exports_classify_resolve_and_behave() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let extra_pairs = [
            ("kernel32.dll", "GetTimeZoneInformationForYear"),
            ("kernel32.dll", "SetInformationJobObject"),
            ("kernel32.dll", "VerifyVersionInfoA"),
            ("kernel32.dll", "UnlockFileEx"),
            ("crypt32.dll", "CertAddCertificateContextToStore"),
            ("crypt32.dll", "CertDuplicateStore"),
            ("crypt32.dll", "CertDuplicateCertificateChain"),
            ("secur32.dll", "AcceptSecurityContext"),
            ("secur32.dll", "EncryptMessage"),
            ("secur32.dll", "DecryptMessage"),
            ("secur32.dll", "CompleteAuthToken"),
            ("secur32.dll", "LsaEnumerateLogonSessions"),
            ("secur32.dll", "LsaGetLogonSessionData"),
            ("secur32.dll", "LsaFreeReturnBuffer"),
            ("ws2_32.dll", "WSARecv"),
            ("ws2_32.dll", "WSADuplicateSocketW"),
            ("advapi32.dll", "CryptAcquireContextA"),
            ("netapi32.dll", "NetUserEnum"),
            ("netapi32.dll", "NetUserGetLocalGroups"),
        ];
        for (dll, sym) in extra_pairs {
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

        // Exercise GetTimeZoneInformationForYear, LSA session enumeration, and NetUserEnum
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let tz_fn: unsafe extern "win64" fn(u16, *const c_void, *mut c_void) -> i32 =
                std::mem::transmute(
                    lookup_win64_os_export("kernel32.dll", "GetTimeZoneInformationForYear").unwrap()
                        as usize,
                );
            let mut tzi = [0u8; 172];
            assert_eq!(tz_fn(2026, ptr::null(), tzi.as_mut_ptr().cast()), 1);

            let lsa_enum: unsafe extern "win64" fn(*mut u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(
                    lookup_win64_os_export("secur32.dll", "LsaEnumerateLogonSessions").unwrap()
                        as usize,
                );
            let lsa_data: unsafe extern "win64" fn(*const u64, *mut *mut c_void) -> i32 =
                std::mem::transmute(
                    lookup_win64_os_export("secur32.dll", "LsaGetLogonSessionData").unwrap()
                        as usize,
                );
            let lsa_free: unsafe extern "win64" fn(*mut c_void) -> i32 = std::mem::transmute(
                lookup_win64_os_export("secur32.dll", "LsaFreeReturnBuffer").unwrap() as usize,
            );
            let mut count = 0u32;
            let mut luids: *mut c_void = ptr::null_mut();
            assert_eq!(lsa_enum(&mut count, &mut luids), 0);
            assert_eq!(count, 1);
            assert!(!luids.is_null());
            let mut sdata: *mut c_void = ptr::null_mut();
            assert_eq!(lsa_data(luids.cast::<u64>(), &mut sdata), 0);
            assert!(!sdata.is_null());
            assert_eq!(lsa_free(sdata), 0);
            assert_eq!(lsa_free(luids), 0);

            let net_enum: unsafe extern "win64" fn(
                *const u16,
                u32,
                u32,
                *mut *mut u8,
                u32,
                *mut u32,
                *mut u32,
                *mut u32,
            ) -> u32 = std::mem::transmute(
                lookup_win64_os_export("netapi32.dll", "NetUserEnum").unwrap() as usize,
            );
            let mut buf = ptr::NonNull::<u8>::dangling().as_ptr();
            let (mut read, mut total, mut resume) = (99u32, 99u32, 99u32);
            assert_eq!(
                net_enum(
                    ptr::null(),
                    0,
                    0,
                    &mut buf,
                    u32::MAX,
                    &mut read,
                    &mut total,
                    &mut resume
                ),
                0
            );
            assert!(buf.is_null());
            assert_eq!((read, total, resume), (0, 0, 0));

            // Entry #744: GetIfTable2Ex + FreeMibTable
            let mut if_table: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_get_if_table2_ex(99, &mut if_table),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(hle_get_if_table2_ex(0, &mut if_table), ERROR_SUCCESS);
            assert!(!if_table.is_null());
            assert_eq!(ptr::read_unaligned(if_table.cast::<u64>()), 0);
            hle_free_mib_table(if_table);

            // Entry #744: NtQuerySystemInformation matches live host CPU count
            let live_cpus = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 64))
                .unwrap_or(4);
            let mut basic = [0u8; 64];
            let mut ret_len = 0u32;
            assert_eq!(
                hle_nt_query_system_information(0, basic.as_mut_ptr(), 64, &mut ret_len),
                NTSTATUS_SUCCESS
            );
            assert_eq!(ret_len, 64);
            assert_eq!(basic[56] as usize, live_cpus);

            let sppi_bytes = live_cpus * 48;
            let mut sppi = vec![0u8; sppi_bytes];
            ret_len = 0;
            assert_eq!(
                hle_nt_query_system_information(
                    8,
                    sppi.as_mut_ptr(),
                    sppi_bytes as u32,
                    &mut ret_len
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(ret_len as usize, sppi_bytes);
            // Last slot must be populated too (not capped at 4 CPUs).
            let last_idle =
                ptr::read_unaligned(sppi.as_ptr().add((live_cpus - 1) * 48).cast::<i64>());
            assert_eq!(last_idle, 50_000_000);
        }
    }
}
