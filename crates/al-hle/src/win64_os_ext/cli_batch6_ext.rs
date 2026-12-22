//! Sandboxed pure-Rust Win64 HLE extensions for `deno.exe` (`cli_batch6_ext`):
//! `kernel32` thread/pipe/console/locale/disk/lock/mapping helpers,
//! `ws2_32` `GetNameInfoW` / `WSASendMsg` / `GetHostNameW`,
//! `crypt32` `CertVerifyTimeValidity` / `CertGetEnhancedKeyUsage`,
//! `advapi32` `EventWriteTransfer` / `EventSetInformation`,
//! `dbghelp` `SymGetSearchPathW` / `SymSetSearchPathW` / `SymFunctionTableAccess64`,
//! and `psapi` `GetModuleBaseNameW`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU/Vulkan dependencies.

use super::cli_batch4_ext::write_disk_free_space_defaults;
use super::cli_batch5_ext::{format_date_common, format_time_common, SystemTime};
use super::crypt32_ext::CertContext;
use super::godot_batch4::{parse_guest_sockaddr, resolve_sockaddr_nameinfo_strings};
use super::{
    default_os_ext, read_wstr_bounded, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;
use crate::threading::ThreadingRuntime;
use crate::winsock_sandbox::WinsockSandbox;
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime as StdSystemTime, UNIX_EPOCH};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const PSAPI_DLL: &str = "psapi.dll";
const NCRYPT_DLL: &str = "ncrypt.dll";
const NTE_NOT_SUPPORTED: u32 = 0x8009_0029;

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
// Spec: https://learn.microsoft.com/en-us/windows/console/input-record-str
pub(super) const INPUT_RECORD_BYTES: usize = 20;
const MAX_CONSOLE_INPUT_EVENTS: usize = 4096;
const SANDBOX_HOSTNAME: &str = "anotherlayer-sandbox";
const SOCKET_ERROR: i32 = -1;
const WSAEFAULT: i32 = 10014;
const WSAEINVAL: i32 = 10022;
const WSAENOTSOCK: i32 = 10038;
const PIPE_TYPE_BYTE: u32 = 0;

#[cfg(target_arch = "x86_64")]
macro_rules! cli6_abi_fn {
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
macro_rules! cli6_abi_fn {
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

/// Optional runtime hooks bridging `cli_batch6_ext` with live `al-runtime` Linux execution state.
pub struct CliBatch6RuntimeHooks {
    pub wait_named_pipe: fn(pipe_name: &str) -> bool,
    pub is_named_pipe_handle: fn(handle: u64) -> bool,
    pub map_view_of_file_ex: fn(
        mapping: *mut c_void,
        desired_access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes_to_map: usize,
        base_addr: *mut c_void,
    ) -> *mut c_void,
    pub lookup_function_table_entry: fn(addr_base: u64) -> *mut c_void,
    pub get_module_base_name: fn(module_handle: u64) -> Option<String>,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static CliBatch6RuntimeHooks>> = RwLock::new(None);

/// Installs or clears active runtime hooks for `cli_batch6_ext`.
pub fn set_runtime_hooks(hooks: Option<&'static CliBatch6RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static CliBatch6RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
struct NumberFmtW {
    NumDigits: u32,
    LeadingZero: u32,
    Grouping: u32,
    lpDecimalSep: *const u16,
    lpThousandSep: *const u16,
    NegativeOrder: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
struct CurrencyFmtW {
    NumDigits: u32,
    LeadingZero: u32,
    Grouping: u32,
    lpDecimalSep: *const u16,
    lpThousandSep: *const u16,
    NegativeOrder: u32,
    PositiveOrder: u32,
    lpCurrencySymbol: *const u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WsaBufWin64 {
    len: u32,
    _pad: u32,
    buf: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
struct WsaMsgWin64 {
    name: *mut u8,
    namelen: i32,
    _pad0: u32,
    lpBuffers: *const WsaBufWin64,
    dwBufferCount: u32,
    _pad1: u32,
    Control: WsaBufWin64,
    dwFlags: u32,
    _pad2: u32,
}

const _: () = assert!(std::mem::size_of::<WsaBufWin64>() == 16);
const _: () = assert!(std::mem::size_of::<WsaMsgWin64>() == 56);

/// Stateful sandboxed HLE store for `cli_batch6_ext`.
#[derive(Debug)]
pub struct CliBatch6State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_threading: RwLock<Option<Arc<ThreadingRuntime>>>,
    attached_winsock: RwLock<Option<Arc<WinsockSandbox>>>,
    fallback_threading: ThreadingRuntime,
    fallback_winsock: WinsockSandbox,
    fallback_recorder: Arc<FlightRecorder>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    console_title: Mutex<String>,
    console_input_queue: Mutex<VecDeque<[u8; INPUT_RECORD_BYTES]>>,
    sym_search_path: Mutex<String>,
}

impl Default for CliBatch6State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch6State {
    /// Creates a new isolated `cli_batch6_ext` state instance.
    #[must_use]
    pub fn new() -> Self {
        let next_handle = Arc::new(AtomicU64::new(0xC900_0000));
        let fallback_recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-cli-batch6",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        Self {
            attached_recorder: RwLock::new(None),
            attached_threading: RwLock::new(None),
            attached_winsock: RwLock::new(None),
            fallback_threading: ThreadingRuntime::new(next_handle),
            fallback_winsock: WinsockSandbox::new(),
            fallback_recorder,
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            console_title: Mutex::new(String::from("AnotherLayer")),
            console_input_queue: Mutex::new(VecDeque::new()),
            sym_search_path: Mutex::new(String::from(".")),
        }
    }

    pub(super) fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub(super) fn attach_threading(&self, threading: Arc<ThreadingRuntime>) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(threading);
    }

    pub(super) fn attach_winsock(&self, winsock: Arc<WinsockSandbox>) {
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(winsock);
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
            .attached_threading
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
        self.console_input_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        *self
            .console_title
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = String::from("AnotherLayer");
        *self
            .sym_search_path
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = String::from(".");
    }

    /// Returns the current sandboxed console title set via `SetConsoleTitleW`.
    pub(super) fn get_console_title(&self) -> String {
        self.console_title
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Pushes raw 20-byte `INPUT_RECORD` slices into the virtual console input buffer.
    pub fn push_console_input_records(&self, bytes: &[u8]) {
        let mut q = self
            .console_input_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for chunk in bytes.chunks_exact(INPUT_RECORD_BYTES) {
            if q.len() >= MAX_CONSOLE_INPUT_EVENTS {
                let _ = q.pop_front();
            }
            let mut rec = [0u8; INPUT_RECORD_BYTES];
            rec.copy_from_slice(chunk);
            q.push_back(rec);
        }
    }

    // Spec: https://learn.microsoft.com/en-us/windows/console/getnumberofconsoleinputevents
    pub(super) fn console_input_count(&self) -> u32 {
        self.console_input_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len() as u32
    }

    // Spec: https://learn.microsoft.com/en-us/windows/console/peekconsoleinput
    // Spec: https://learn.microsoft.com/en-us/windows/console/readconsoleinput
    /// # Safety
    /// For nonzero length, the caller must provide writable guest storage for
    /// `length` records, disjoint from the private queue.
    pub(super) unsafe fn copy_console_input(
        &self,
        buffer: *mut u8,
        length: u32,
        consume: bool,
    ) -> u32 {
        let mut queue = self
            .console_input_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = queue.len().min(length as usize);
        for (index, record) in queue.iter().take(count).enumerate() {
            // SAFETY: Each record fits in one slot of the caller's separate buffer.
            // The queue bounds the byte offset and zero length skips the loop.
            unsafe {
                ptr::copy_nonoverlapping(
                    record.as_ptr(),
                    buffer.add(index * INPUT_RECORD_BYTES),
                    INPUT_RECORD_BYTES,
                );
            }
        }
        if consume {
            queue.drain(..count);
        }
        count as u32
    }

    fn recorder(&self) -> Arc<FlightRecorder> {
        self.attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| Arc::clone(&self.fallback_recorder))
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

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Relaxed);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    /// Returns the last error recorded in standalone unit-test mode.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Relaxed)
    }

    fn with_threading<R>(&self, f: impl FnOnce(&ThreadingRuntime) -> R) -> R {
        let guard = self
            .attached_threading
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tr = guard.as_deref().unwrap_or(&self.fallback_threading);
        f(tr)
    }

    fn with_winsock<R>(&self, f: impl FnOnce(&WinsockSandbox) -> R) -> R {
        let guard = self
            .attached_winsock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ws = guard.as_deref().unwrap_or(&self.fallback_winsock);
        f(ws)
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

unsafe fn write_wide_out(st: &CliBatch6State, text: &str, out_buf: *mut u16, cch_cap: i32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let needed = units.len() as i32;
    if cch_cap < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cch_cap == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(out_buf) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cch_cap < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `out_buf` is validated and has capacity >= `needed`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), out_buf, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    needed
}

fn parse_win32_decimal(raw: &str) -> Option<(bool, String, String)> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (int_raw, frac_raw) = match rest.split_once('.') {
        Some((i, f)) => (i, f),
        None => (rest, ""),
    };
    if int_raw.is_empty() && frac_raw.is_empty() {
        return None;
    }
    if !int_raw.bytes().all(|b| b.is_ascii_digit()) || !frac_raw.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let int_trimmed = int_raw.trim_start_matches('0');
    let int_part = if int_trimmed.is_empty() {
        String::new()
    } else {
        int_trimmed.to_owned()
    };
    Some((neg, int_part, frac_raw.to_owned()))
}

fn group_digits(int_digits: &str, grouping: u32, sep: &str, leading_zero: bool) -> String {
    if int_digits.is_empty() {
        return if leading_zero {
            "0".to_owned()
        } else {
            String::new()
        };
    }
    let grp = match grouping {
        0 => return int_digits.to_owned(),
        g if g <= 9 => g as usize,
        _ => 3usize,
    };
    if sep.is_empty() || int_digits.len() <= grp {
        return int_digits.to_owned();
    }
    let bytes = int_digits.as_bytes();
    let mut parts = Vec::new();
    let mut idx = bytes.len();
    while idx > grp {
        let start = idx - grp;
        parts.push(std::str::from_utf8(&bytes[start..idx]).unwrap_or(""));
        idx = start;
    }
    parts.push(std::str::from_utf8(&bytes[..idx]).unwrap_or(""));
    parts.reverse();
    parts.join(sep)
}

fn format_fraction(frac_raw: &str, num_digits: u32) -> String {
    let nd = num_digits.min(32) as usize;
    if nd == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(nd);
    for (i, ch) in frac_raw.chars().enumerate() {
        if i >= nd {
            break;
        }
        out.push(ch);
    }
    while out.len() < nd {
        out.push('0');
    }
    out
}

fn current_utc_filetime_100ns() -> u64 {
    let secs_1601_to_1970 = 11_644_473_600u64;
    let unix_100ns = StdSystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| (d.as_nanos() / 100) as u64);
    secs_1601_to_1970
        .saturating_mul(10_000_000)
        .saturating_add(unix_100ns)
}

// ---- 1. kernel32.dll Exports (15) ----

cli6_abi_fn!(pub hle_open_thread(
    _dw_desired_access: u32,
    _b_inherit_handle: i32,
    dw_thread_id: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch6_ext;
    let rec = st.recorder();
    let opened = st.with_threading(|threading| {
        threading.open_thread(dw_thread_id, &rec).or_else(|| {
            if is_live_host_thread_in_process(dw_thread_id) {
                let cur_tid = threading.get_current_thread_id(&rec);
                threading.open_thread(cur_tid, &rec)
            } else {
                None
            }
        })
    });
    if let Some(handle) = opened {
        st.set_last_error(ERROR_SUCCESS);
        handle as usize as *mut c_void
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        ptr::null_mut()
    }
});

#[cfg(target_os = "linux")]
fn is_live_host_thread_in_process(tid: u32) -> bool {
    if tid == 0 {
        return false;
    }
    std::path::Path::new(&format!("/proc/self/task/{tid}")).exists()
}

#[cfg(not(target_os = "linux"))]
fn is_live_host_thread_in_process(_tid: u32) -> bool {
    false
}

cli6_abi_fn!(pub hle_wait_named_pipe_w(
    lp_named_pipe_name: *const u16,
    _n_time_out: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "WaitNamedPipeW", HleCallDisposition::Handled);
    let Some(name) = (unsafe { read_wstr_bounded(lp_named_pipe_name, 512) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let exists = active_hooks().is_some_and(|hk| (hk.wait_named_pipe)(&name));
    if exists {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        0
    }
});

cli6_abi_fn!(pub hle_get_named_pipe_info(
    h_named_pipe: *mut c_void,
    lp_flags: *mut u32,
    lp_out_buffer_size: *mut u32,
    lp_in_buffer_size: *mut u32,
    lp_max_instances: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "GetNamedPipeInfo", HleCallDisposition::Handled);
    let h = h_named_pipe as usize as u64;
    if h == 0 || h == u64::MAX {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let valid = active_hooks().map_or(true, |hk| (hk.is_named_pipe_handle)(h));
    if !valid {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !lp_flags.is_null() {
        if !is_valid_guest_mut_ptr(lp_flags) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_flags, PIPE_TYPE_BYTE) };
    }
    if !lp_out_buffer_size.is_null() {
        if !is_valid_guest_mut_ptr(lp_out_buffer_size) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_out_buffer_size, 65_536) };
    }
    if !lp_in_buffer_size.is_null() {
        if !is_valid_guest_mut_ptr(lp_in_buffer_size) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_in_buffer_size, 65_536) };
    }
    if !lp_max_instances.is_null() {
        if !is_valid_guest_mut_ptr(lp_max_instances) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_max_instances, 1) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_get_number_format_ex(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_value: *const u16,
    lp_format: *const c_void,
    lp_number_str: *mut u16,
    cch_number: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "GetNumberFormatEx", HleCallDisposition::Handled);
    let Some(raw_val) = (unsafe { read_wstr_bounded(lp_value, 256) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some((neg, int_digits, frac_raw)) = parse_win32_decimal(&raw_val) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };

    let (num_digits, leading_zero, grouping, dec_sep, thou_sep, neg_order) = if lp_format.is_null() {
        (2u32, true, 3u32, ".".to_owned(), ",".to_owned(), 1u32)
    } else if !is_valid_guest_ptr(lp_format) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    } else {
        // SAFETY: Validated non-null `NumberFmtW` pointer.
        let fmt = unsafe { ptr::read_unaligned(lp_format.cast::<NumberFmtW>()) };
        let ds = if fmt.lpDecimalSep.is_null() {
            ".".to_owned()
        } else {
            (unsafe { read_wstr_bounded(fmt.lpDecimalSep, 16) }).unwrap_or_else(|| ".".to_owned())
        };
        let ts = if fmt.lpThousandSep.is_null() {
            ",".to_owned()
        } else {
            (unsafe { read_wstr_bounded(fmt.lpThousandSep, 16) }).unwrap_or_else(|| ",".to_owned())
        };
        (
            fmt.NumDigits,
            fmt.LeadingZero != 0,
            fmt.Grouping,
            ds,
            ts,
            fmt.NegativeOrder,
        )
    };

    let mut body = group_digits(&int_digits, grouping, &thou_sep, leading_zero);
    let frac = format_fraction(&frac_raw, num_digits);
    if !frac.is_empty() {
        body.push_str(&dec_sep);
        body.push_str(&frac);
    }
    let formatted = if neg {
        match neg_order {
            0 => format!("({body})"),
            2 => format!("- {body}"),
            3 => format!("{body}-"),
            4 => format!("{body} -"),
            _ => format!("-{body}"),
        }
    } else {
        body
    };
    unsafe { write_wide_out(st, &formatted, lp_number_str, cch_number) }
});

cli6_abi_fn!(pub hle_get_currency_format_ex(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_value: *const u16,
    lp_format: *const c_void,
    lp_currency_str: *mut u16,
    cch_currency: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetCurrencyFormatEx",
        HleCallDisposition::Handled,
    );
    let Some(raw_val) = (unsafe { read_wstr_bounded(lp_value, 256) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some((neg, int_digits, frac_raw)) = parse_win32_decimal(&raw_val) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };

    let (num_digits, leading_zero, grouping, dec_sep, thou_sep, neg_order, pos_order, sym) =
        if lp_format.is_null() {
            (
                2u32,
                true,
                3u32,
                ".".to_owned(),
                ",".to_owned(),
                0u32,
                0u32,
                "$".to_owned(),
            )
        } else if !is_valid_guest_ptr(lp_format) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        } else {
            // SAFETY: Validated non-null `CurrencyFmtW` pointer.
            let fmt = unsafe { ptr::read_unaligned(lp_format.cast::<CurrencyFmtW>()) };
            let ds = if fmt.lpDecimalSep.is_null() {
                ".".to_owned()
            } else {
                (unsafe { read_wstr_bounded(fmt.lpDecimalSep, 16) })
                    .unwrap_or_else(|| ".".to_owned())
            };
            let ts = if fmt.lpThousandSep.is_null() {
                ",".to_owned()
            } else {
                (unsafe { read_wstr_bounded(fmt.lpThousandSep, 16) })
                    .unwrap_or_else(|| ",".to_owned())
            };
            let cs = if fmt.lpCurrencySymbol.is_null() {
                "$".to_owned()
            } else {
                (unsafe { read_wstr_bounded(fmt.lpCurrencySymbol, 16) })
                    .unwrap_or_else(|| "$".to_owned())
            };
            (
                fmt.NumDigits,
                fmt.LeadingZero != 0,
                fmt.Grouping,
                ds,
                ts,
                fmt.NegativeOrder,
                fmt.PositiveOrder,
                cs,
            )
        };

    let mut body = group_digits(&int_digits, grouping, &thou_sep, leading_zero);
    let frac = format_fraction(&frac_raw, num_digits);
    if !frac.is_empty() {
        body.push_str(&dec_sep);
        body.push_str(&frac);
    }
    let formatted = if neg {
        match neg_order {
            0 => format!("({sym}{body})"),
            2 => format!("{sym}-{body}"),
            3 => format!("{sym}{body}-"),
            _ => format!("-{sym}{body}"),
        }
    } else {
        match pos_order {
            1 => format!("{body}{sym}"),
            2 => format!("{sym} {body}"),
            3 => format!("{body} {sym}"),
            _ => format!("{sym}{body}"),
        }
    };
    unsafe { write_wide_out(st, &formatted, lp_currency_str, cch_currency) }
});

cli6_abi_fn!(pub hle_set_console_title_w(lp_console_title: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "SetConsoleTitleW", HleCallDisposition::Handled);
    let Some(title) = (unsafe { read_wstr_bounded(lp_console_title, 1024) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    *st.console_title
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = title;
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_get_date_format_ex(
    _lp_locale_name: *const u16,
    dw_flags: u32,
    lp_date: *const SystemTime,
    lp_format: *const u16,
    lp_date_str: *mut u16,
    cch_date: i32,
    _lp_calendar: *const u16,
) -> i32 {
    let st5 = &default_os_ext().cli_batch5_ext;
    default_os_ext().cli_batch6_ext.record_call(
        KERNEL32_DLL,
        "GetDateFormatEx",
        HleCallDisposition::Handled,
    );
    // SAFETY: Delegates to validated `cli_batch5_ext::format_date_common`.
    unsafe { format_date_common(st5, dw_flags, lp_date, lp_format, lp_date_str, cch_date) }
});

cli6_abi_fn!(pub hle_get_time_format_ex(
    _lp_locale_name: *const u16,
    dw_flags: u32,
    lp_time: *const SystemTime,
    lp_format: *const u16,
    lp_time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let st5 = &default_os_ext().cli_batch5_ext;
    default_os_ext().cli_batch6_ext.record_call(
        KERNEL32_DLL,
        "GetTimeFormatEx",
        HleCallDisposition::Handled,
    );
    // SAFETY: Delegates to validated `cli_batch5_ext::format_time_common`.
    unsafe { format_time_common(st5, dw_flags, lp_time, lp_format, lp_time_str, cch_time) }
});

cli6_abi_fn!(pub hle_peek_console_input_w(
    h_console_input: *mut c_void,
    lp_buffer: *mut u8,
    n_length: u32,
    lp_number_of_events_read: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "PeekConsoleInputW", HleCallDisposition::Handled);
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_input_handle(h_console_input)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_number_of_events_read)
        || (n_length > 0 && !is_valid_guest_mut_ptr(lp_buffer))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: The caller supplies space for n_length records and a writable DWORD.
    // The address checks above only reject null and low pointers.
    unsafe {
        let count = st.copy_console_input(lp_buffer, n_length, false);
        ptr::write_unaligned(lp_number_of_events_read, count);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_flush_console_input_buffer(h_console_input: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(
        KERNEL32_DLL,
        "FlushConsoleInputBuffer",
        HleCallDisposition::Handled,
    );
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_input_handle(h_console_input)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.console_input_queue
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_resolve_locale_name(
    lp_name_to_resolve: *const u16,
    lp_locale_name: *mut u16,
    cch_locale_name: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "ResolveLocaleName", HleCallDisposition::Handled);
    let resolved = if lp_name_to_resolve.is_null() {
        "en-US".to_owned()
    } else if let Some(raw) = unsafe { read_wstr_bounded(lp_name_to_resolve, 128) } {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("!x-sys-default-locale")
            || trimmed.eq_ignore_ascii_case("en")
            || trimmed.eq_ignore_ascii_case("c")
            || trimmed.eq_ignore_ascii_case("posix")
        {
            "en-US".to_owned()
        } else {
            let norm = trimmed.replace('_', "-");
            norm.chars().take(84).collect()
        }
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    unsafe { write_wide_out(st, &resolved, lp_locale_name, cch_locale_name) }
});

cli6_abi_fn!(pub hle_get_disk_free_space_a(
    _lp_root_path_name: *const u8,
    lp_sectors_per_cluster: *mut u32,
    lp_bytes_per_sector: *mut u32,
    lp_number_of_free_clusters: *mut u32,
    lp_total_number_of_clusters: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "GetDiskFreeSpaceA", HleCallDisposition::Handled);
    // SAFETY: Helper validates each non-null pointer before writing.
    unsafe {
        write_disk_free_space_defaults(
            lp_sectors_per_cluster,
            lp_bytes_per_sector,
            lp_number_of_free_clusters,
            lp_total_number_of_clusters,
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_lock_file(
    h_file: *mut c_void,
    dw_file_offset_low: u32,
    dw_file_offset_high: u32,
    n_number_of_bytes_to_lock_low: u32,
    n_number_of_bytes_to_lock_high: u32,
) -> i32 {
    default_os_ext().cli_batch6_ext.record_call(
        KERNEL32_DLL,
        "LockFile",
        HleCallDisposition::Handled,
    );
    let start = (u64::from(dw_file_offset_high) << 32) | u64::from(dw_file_offset_low);
    let len =
        (u64::from(n_number_of_bytes_to_lock_high) << 32) | u64::from(n_number_of_bytes_to_lock_low);
    i32::from(
        default_os_ext()
            .uv_ext
            .lock_file_range(h_file, start, len, true),
    )
});

cli6_abi_fn!(pub hle_map_view_of_file_ex(
    h_file_mapping_object: *mut c_void,
    dw_desired_access: u32,
    dw_file_offset_high: u32,
    dw_file_offset_low: u32,
    dw_number_of_bytes_to_map: usize,
    lp_base_address: *mut c_void,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(KERNEL32_DLL, "MapViewOfFileEx", HleCallDisposition::Handled);
    if let Some(hk) = active_hooks() {
        return (hk.map_view_of_file_ex)(
            h_file_mapping_object,
            dw_desired_access,
            dw_file_offset_high,
            dw_file_offset_low,
            dw_number_of_bytes_to_map,
            lp_base_address,
        );
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    ptr::null_mut()
});

cli6_abi_fn!(pub hle_get_system_default_lang_id() -> u16 {
    default_os_ext().cli_batch6_ext.record_call(
        KERNEL32_DLL,
        "GetSystemDefaultLangID",
        HleCallDisposition::Handled,
    );
    0x0409
});

// ---- 2. ws2_32.dll Exports (3) ----

cli6_abi_fn!(pub hle_ws2_get_name_info_w(
    p_sockaddr: *const u8,
    sockaddr_length: i32,
    p_node_buffer: *mut u16,
    node_buffer_size: u32,
    p_service_buffer: *mut u16,
    service_buffer_size: u32,
    flags: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(WS2_32_DLL, "GetNameInfoW", HleCallDisposition::Handled);
    let st4 = &default_os_ext().godot_batch4;
    let (host_str, svc_str) =
        match unsafe { resolve_sockaddr_nameinfo_strings(st4, p_sockaddr, sockaddr_length, flags) } {
            Ok(pair) => pair,
            Err(err) => return err,
        };
    if !p_node_buffer.is_null() {
        if !is_valid_guest_mut_ptr(p_node_buffer) {
            return WSAEFAULT;
        }
        let units: Vec<u16> = host_str.encode_utf16().chain(std::iter::once(0)).collect();
        if (node_buffer_size as usize) < units.len() {
            return WSAEFAULT;
        }
        // SAFETY: `p_node_buffer` is validated and has capacity >= `units.len()`.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), p_node_buffer, units.len()) };
    }
    if !p_service_buffer.is_null() {
        if !is_valid_guest_mut_ptr(p_service_buffer) {
            return WSAEFAULT;
        }
        let units: Vec<u16> = svc_str.encode_utf16().chain(std::iter::once(0)).collect();
        if (service_buffer_size as usize) < units.len() {
            return WSAEFAULT;
        }
        // SAFETY: `p_service_buffer` is validated and has capacity >= `units.len()`.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), p_service_buffer, units.len()) };
    }
    0
});

cli6_abi_fn!(pub hle_ws2_send_msg(
    s: usize,
    lp_msg: *const c_void,
    _dw_flags: u32,
    lp_number_of_bytes_sent: *mut u32,
    _lp_overlapped: *mut c_void,
    _lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    let rec = st.recorder();
    rec.record_hle_call(WS2_32_DLL, "WSASendMsg", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_msg) {
        st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
        return SOCKET_ERROR;
    }
    if s == 0 || s == INVALID_HANDLE_VAL {
        st.with_winsock(|ws| ws.set_last_error(WSAENOTSOCK));
        return SOCKET_ERROR;
    }
    // SAFETY: `lp_msg` passed `is_valid_guest_ptr`.
    let msg = unsafe { ptr::read_unaligned(lp_msg.cast::<WsaMsgWin64>()) };
    if msg.dwBufferCount > 1024 || (msg.dwBufferCount > 0 && !is_valid_guest_ptr(msg.lpBuffers)) {
        st.with_winsock(|ws| ws.set_last_error(WSAEINVAL));
        return SOCKET_ERROR;
    }
    let mut payload = Vec::new();
    for idx in 0..(msg.dwBufferCount as usize) {
        // SAFETY: `msg.lpBuffers` is validated for `dwBufferCount` entries.
        let buf = unsafe { ptr::read_unaligned(msg.lpBuffers.add(idx)) };
        if buf.len > 0 {
            if !is_valid_guest_ptr(buf.buf) {
                st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
                return SOCKET_ERROR;
            }
            // SAFETY: `buf.buf` validated for `buf.len` readable bytes.
            let slice = unsafe { std::slice::from_raw_parts(buf.buf, buf.len as usize) };
            payload.extend_from_slice(slice);
        }
    }
    let sent = if !msg.name.is_null() && msg.namelen > 0 {
        let sa = match unsafe { parse_guest_sockaddr(msg.name, msg.namelen) } {
            Ok(sa) => sa,
            Err(err) => {
                st.with_winsock(|ws| ws.set_last_error(err));
                return SOCKET_ERROR;
            }
        };
        st.with_winsock(|ws| ws.sendto(s as u64, &payload, sa, &rec))
    } else {
        st.with_winsock(|ws| ws.send(s as u64, &payload, &rec))
    };
    if sent < 0 {
        return SOCKET_ERROR;
    }
    if is_valid_guest_mut_ptr(lp_number_of_bytes_sent) {
        // SAFETY: `lp_number_of_bytes_sent` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(lp_number_of_bytes_sent, sent as u32) };
    }
    0
});

cli6_abi_fn!(pub hle_ws2_get_host_name_w(name: *mut u16, namelen: i32) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(WS2_32_DLL, "GetHostNameW", HleCallDisposition::Handled);
    if namelen <= 0 || !is_valid_guest_mut_ptr(name) {
        st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
        return SOCKET_ERROR;
    }
    let units: Vec<u16> = SANDBOX_HOSTNAME
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    if (namelen as usize) < units.len() {
        st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
        return SOCKET_ERROR;
    }
    // SAFETY: `name` validated and has capacity >= `units.len()`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), name, units.len()) };
    0
});

// ---- 3. crypt32.dll Exports (2) ----

cli6_abi_fn!(pub hle_cert_verify_time_validity(
    p_time_to_verify: *const u64,
    p_cert_info: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(
        CRYPT32_DLL,
        "CertVerifyTimeValidity",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_cert_info) {
        return 0;
    }
    let verify_ft = if !p_time_to_verify.is_null() && is_valid_guest_ptr(p_time_to_verify) {
        // SAFETY: Validated non-null `FILETIME` (`u64`) pointer.
        unsafe { ptr::read_unaligned(p_time_to_verify) }
    } else {
        current_utc_filetime_100ns()
    };
    // Win64 `CERT_INFO` layout: `NotBefore` at offset 64, `NotAfter` at offset 72.
    // SAFETY: Caller passes a valid `CERT_INFO` pointer when non-null.
    let (not_before, not_after) = unsafe {
        let base = p_cert_info.cast::<u8>();
        let nb = ptr::read_unaligned(base.add(64).cast::<u64>());
        let na = ptr::read_unaligned(base.add(72).cast::<u64>());
        (nb, na)
    };
    if not_before == 0 && not_after == 0 {
        return 0;
    }
    if verify_ft < not_before {
        -1
    } else if not_after != 0 && verify_ft > not_after {
        1
    } else {
        0
    }
});

cli6_abi_fn!(pub hle_cert_get_enhanced_key_usage(
    p_cert_context: *const c_void,
    _dw_flags: u32,
    p_usage: *mut u8,
    pcb_usage: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(
        CRYPT32_DLL,
        "CertGetEnhancedKeyUsage",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_cert_context.cast::<CertContext>()) || !is_valid_guest_mut_ptr(pcb_usage)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    const NEEDED: u32 = 16; // sizeof(CERT_ENHKEY_USAGE) on Win64
    if p_usage.is_null() {
        // SAFETY: `pcb_usage` is validated.
        unsafe { ptr::write_unaligned(pcb_usage, NEEDED) };
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_guest_mut_ptr(p_usage) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `pcb_usage` is validated.
    let provided = unsafe { ptr::read_unaligned(pcb_usage) };
    // SAFETY: `pcb_usage` is validated.
    unsafe { ptr::write_unaligned(pcb_usage, NEEDED) };
    if provided < NEEDED {
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    // SAFETY: `p_usage` has at least `NEEDED` writable bytes.
    unsafe { ptr::write_bytes(p_usage, 0, NEEDED as usize) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 4. advapi32.dll ETW Exports (2) ----

cli6_abi_fn!(pub hle_event_write_transfer(
    _reg_handle: u64,
    _event_descriptor: *const c_void,
    _activity_id: *const c_void,
    _related_activity_id: *const c_void,
    _user_data_count: u32,
    _user_data: *const c_void,
) -> u32 {
    default_os_ext().cli_batch6_ext.record_call(
        ADVAPI32_DLL,
        "EventWriteTransfer",
        HleCallDisposition::Handled,
    );
    ERROR_SUCCESS
});

cli6_abi_fn!(pub hle_event_set_information(
    _reg_handle: u64,
    _information_class: u32,
    _event_information: *const c_void,
    _information_length: u32,
) -> u32 {
    default_os_ext().cli_batch6_ext.record_call(
        ADVAPI32_DLL,
        "EventSetInformation",
        HleCallDisposition::Handled,
    );
    ERROR_SUCCESS
});

// ---- 5. dbghelp.dll Exports (3) ----

cli6_abi_fn!(pub hle_sym_get_search_path_w(
    _h_process: *mut c_void,
    search_path: *mut u16,
    search_path_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(
        DBGHELP_DLL,
        "SymGetSearchPathW",
        HleCallDisposition::Handled,
    );
    if search_path_length == 0 || !is_valid_guest_mut_ptr(search_path) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let path_str = st
        .sym_search_path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let units: Vec<u16> = path_str.encode_utf16().chain(std::iter::once(0)).collect();
    if (search_path_length as usize) < units.len() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `search_path` validated and has capacity >= `units.len()`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), search_path, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_sym_set_search_path_w(
    _h_process: *mut c_void,
    search_path: *const u16,
) -> i32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(
        DBGHELP_DLL,
        "SymSetSearchPathW",
        HleCallDisposition::Handled,
    );
    let next = if search_path.is_null() {
        String::from(".")
    } else if let Some(s) = unsafe { read_wstr_bounded(search_path, 4096) } {
        s
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    *st.sym_search_path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = next;
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli6_abi_fn!(pub hle_sym_function_table_access_64(
    _h_process: *mut c_void,
    addr_base: u64,
) -> *mut c_void {
    default_os_ext().cli_batch6_ext.record_call(
        DBGHELP_DLL,
        "SymFunctionTableAccess64",
        HleCallDisposition::Handled,
    );
    if let Some(hk) = active_hooks() {
        return (hk.lookup_function_table_entry)(addr_base);
    }
    ptr::null_mut()
});

// ---- 6. psapi.dll Export (1) ----

cli6_abi_fn!(pub hle_get_module_base_name_w(
    _h_process: *mut c_void,
    h_module: *mut c_void,
    lp_base_name: *mut u16,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(PSAPI_DLL, "GetModuleBaseNameW", HleCallDisposition::Handled);
    if n_size == 0 || !is_valid_guest_mut_ptr(lp_base_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mod_name = active_hooks()
        .and_then(|hk| (hk.get_module_base_name)(h_module as usize as u64))
        .unwrap_or_else(|| String::from("guest.exe"));
    let units: Vec<u16> = mod_name.encode_utf16().collect();
    let cap = n_size as usize;
    let copy_len = units.len().min(cap.saturating_sub(1));
    // SAFETY: `lp_base_name` is validated for `n_size` `u16` elements.
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), lp_base_name, copy_len);
        }
        *lp_base_name.add(copy_len) = 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    copy_len as u32
});

fn ncrypt_unsupported(sym: &str) -> u32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(NCRYPT_DLL, sym, HleCallDisposition::Stubbed);
    st.set_last_error(NTE_NOT_SUPPORTED);
    NTE_NOT_SUPPORTED
}

cli6_abi_fn!(pub hle_ncrypt_open_storage_provider(
    ph_provider: *mut usize,
    _psz_provider_name: *const u16,
    _dw_flags: u32,
) -> u32 {
    if is_valid_guest_mut_ptr(ph_provider) {
        // SAFETY: Output pointer passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(ph_provider, 0) };
    }
    ncrypt_unsupported("NCryptOpenStorageProvider")
});

cli6_abi_fn!(pub hle_ncrypt_free_object(_h_object: usize) -> u32 {
    let st = &default_os_ext().cli_batch6_ext;
    st.record_call(NCRYPT_DLL, "NCryptFreeObject", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    ERROR_SUCCESS
});

cli6_abi_fn!(pub hle_ncrypt_open_key(
    _h_provider: usize,
    ph_key: *mut usize,
    _psz_key_name: *const u16,
    _dw_legacy_key_spec: u32,
    _dw_flags: u32,
) -> u32 {
    if is_valid_guest_mut_ptr(ph_key) {
        // SAFETY: Output pointer passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(ph_key, 0) };
    }
    ncrypt_unsupported("NCryptOpenKey")
});

cli6_abi_fn!(pub hle_ncrypt_get_property(
    _h_object: usize,
    _psz_property: *const u16,
    _pb_output: *mut u8,
    _cb_output: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> u32 {
    if is_valid_guest_mut_ptr(pcb_result) {
        // SAFETY: Output pointer passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(pcb_result, 0) };
    }
    ncrypt_unsupported("NCryptGetProperty")
});

cli6_abi_fn!(pub hle_ncrypt_set_property(
    _h_object: usize,
    _psz_property: *const u16,
    _pb_input: *const u8,
    _cb_input: u32,
    _dw_flags: u32,
) -> u32 {
    ncrypt_unsupported("NCryptSetProperty")
});

cli6_abi_fn!(pub hle_ncrypt_create_persisted_key(
    _h_provider: usize,
    ph_key: *mut usize,
    _psz_alg_id: *const u16,
    _psz_key_name: *const u16,
    _dw_legacy_key_spec: u32,
    _dw_flags: u32,
) -> u32 {
    if is_valid_guest_mut_ptr(ph_key) {
        // SAFETY: Output pointer passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(ph_key, 0) };
    }
    ncrypt_unsupported("NCryptCreatePersistedKey")
});

cli6_abi_fn!(pub hle_ncrypt_finalize_key(_h_key: usize, _dw_flags: u32) -> u32 {
    ncrypt_unsupported("NCryptFinalizeKey")
});

cli6_abi_fn!(pub hle_ncrypt_delete_key(_h_key: usize, _dw_flags: u32) -> u32 {
    ncrypt_unsupported("NCryptDeleteKey")
});

cli6_abi_fn!(pub hle_ncrypt_export_key(
    _h_key: usize,
    _h_export_key: usize,
    _psz_blob_type: *const u16,
    _p_parameter_list: *const c_void,
    _pb_output: *mut u8,
    _cb_output: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> u32 {
    if is_valid_guest_mut_ptr(pcb_result) {
        // SAFETY: Output pointer passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(pcb_result, 0) };
    }
    ncrypt_unsupported("NCryptExportKey")
});

// ---- Classification & Export Lookup ----

/// Classifies Win64 OS imports implemented by `cli_batch6_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "OpenThread"
            | "WaitNamedPipeW"
            | "GetNamedPipeInfo"
            | "GetNumberFormatEx"
            | "GetCurrencyFormatEx"
            | "SetConsoleTitleW"
            | "GetTimeFormatEx"
            | "PeekConsoleInputW"
            | "FlushConsoleInputBuffer"
            | "GetDateFormatEx"
            | "ResolveLocaleName"
            | "GetDiskFreeSpaceA"
            | "LockFile"
            | "MapViewOfFileEx"
            | "GetSystemDefaultLangID",
        )
        | (WS2_32_DLL | WSOCK32_DLL, "GetNameInfoW" | "WSASendMsg" | "GetHostNameW")
        | (CRYPT32_DLL, "CertVerifyTimeValidity" | "CertGetEnhancedKeyUsage")
        | (ADVAPI32_DLL, "EventWriteTransfer" | "EventSetInformation")
        | (DBGHELP_DLL, "SymGetSearchPathW" | "SymSetSearchPathW" | "SymFunctionTableAccess64")
        | (PSAPI_DLL, "GetModuleBaseNameW") => Some(ImportResolution::HleImplemented),
        (NCRYPT_DLL, "NCryptFreeObject") => Some(ImportResolution::HleImplemented),
        (
            NCRYPT_DLL,
            "NCryptOpenStorageProvider"
            | "NCryptOpenKey"
            | "NCryptGetProperty"
            | "NCryptSetProperty"
            | "NCryptCreatePersistedKey"
            | "NCryptFinalizeKey"
            | "NCryptDeleteKey"
            | "NCryptExportKey",
        ) => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenThread") => hle_open_thread as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "WaitNamedPipeW") => {
            hle_wait_named_pipe_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNamedPipeInfo") => {
            hle_get_named_pipe_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNumberFormatEx") => {
            hle_get_number_format_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCurrencyFormatEx") => {
            hle_get_currency_format_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleTitleW") => {
            hle_set_console_title_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTimeFormatEx") => {
            hle_get_time_format_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PeekConsoleInputW") => {
            hle_peek_console_input_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FlushConsoleInputBuffer") => {
            hle_flush_console_input_buffer as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDateFormatEx") => {
            hle_get_date_format_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ResolveLocaleName") => {
            hle_resolve_locale_name as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDiskFreeSpaceA") => {
            hle_get_disk_free_space_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LockFile") => hle_lock_file as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "MapViewOfFileEx") => {
            hle_map_view_of_file_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetSystemDefaultLangID") => {
            hle_get_system_default_lang_id as *const () as usize
        }

        (WS2_32_DLL | WSOCK32_DLL, "GetNameInfoW") => hle_ws2_get_name_info_w as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSASendMsg") => hle_ws2_send_msg as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "GetHostNameW") => hle_ws2_get_host_name_w as *const () as usize,

        (CRYPT32_DLL, "CertVerifyTimeValidity") => {
            hle_cert_verify_time_validity as *const () as usize
        }
        (CRYPT32_DLL, "CertGetEnhancedKeyUsage") => {
            hle_cert_get_enhanced_key_usage as *const () as usize
        }

        (ADVAPI32_DLL, "EventWriteTransfer") => hle_event_write_transfer as *const () as usize,
        (ADVAPI32_DLL, "EventSetInformation") => hle_event_set_information as *const () as usize,

        (DBGHELP_DLL, "SymGetSearchPathW") => hle_sym_get_search_path_w as *const () as usize,
        (DBGHELP_DLL, "SymSetSearchPathW") => hle_sym_set_search_path_w as *const () as usize,
        (DBGHELP_DLL, "SymFunctionTableAccess64") => {
            hle_sym_function_table_access_64 as *const () as usize
        }

        (PSAPI_DLL, "GetModuleBaseNameW") => hle_get_module_base_name_w as *const () as usize,

        (NCRYPT_DLL, "NCryptOpenStorageProvider") => {
            hle_ncrypt_open_storage_provider as *const () as usize
        }
        (NCRYPT_DLL, "NCryptFreeObject") => hle_ncrypt_free_object as *const () as usize,
        (NCRYPT_DLL, "NCryptOpenKey") => hle_ncrypt_open_key as *const () as usize,
        (NCRYPT_DLL, "NCryptGetProperty") => hle_ncrypt_get_property as *const () as usize,
        (NCRYPT_DLL, "NCryptSetProperty") => hle_ncrypt_set_property as *const () as usize,
        (NCRYPT_DLL, "NCryptCreatePersistedKey") => {
            hle_ncrypt_create_persisted_key as *const () as usize
        }
        (NCRYPT_DLL, "NCryptFinalizeKey") => hle_ncrypt_finalize_key as *const () as usize,
        (NCRYPT_DLL, "NCryptDeleteKey") => hle_ncrypt_delete_key as *const () as usize,
        (NCRYPT_DLL, "NCryptExportKey") => hle_ncrypt_export_key as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::cli_batch5_ext::hle_write_console_input_w;
    use crate::win64_os_ext::cli_batch_ext::{
        hle_get_number_of_console_input_events, hle_read_console_input_w, TEST_LOCK,
    };
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch6_all_26_exports_classify_and_resolve() {
        let pairs = [
            ("kernel32.dll", "OpenThread"),
            ("kernel32.dll", "WaitNamedPipeW"),
            ("kernel32.dll", "GetNamedPipeInfo"),
            ("kernel32.dll", "GetNumberFormatEx"),
            ("kernel32.dll", "GetCurrencyFormatEx"),
            ("kernel32.dll", "SetConsoleTitleW"),
            ("kernel32.dll", "GetTimeFormatEx"),
            ("kernel32.dll", "PeekConsoleInputW"),
            ("kernel32.dll", "FlushConsoleInputBuffer"),
            ("kernel32.dll", "GetDateFormatEx"),
            ("kernel32.dll", "ResolveLocaleName"),
            ("kernel32.dll", "GetDiskFreeSpaceA"),
            ("kernel32.dll", "LockFile"),
            ("kernel32.dll", "MapViewOfFileEx"),
            ("kernel32.dll", "GetSystemDefaultLangID"),
            ("ws2_32.dll", "GetNameInfoW"),
            ("ws2_32.dll", "WSASendMsg"),
            ("ws2_32.dll", "GetHostNameW"),
            ("crypt32.dll", "CertVerifyTimeValidity"),
            ("crypt32.dll", "CertGetEnhancedKeyUsage"),
            ("advapi32.dll", "EventWriteTransfer"),
            ("advapi32.dll", "EventSetInformation"),
            ("dbghelp.dll", "SymGetSearchPathW"),
            ("dbghelp.dll", "SymSetSearchPathW"),
            ("dbghelp.dll", "SymFunctionTableAccess64"),
            ("psapi.dll", "GetModuleBaseNameW"),
        ];
        assert_eq!(pairs.len(), 26);
        for (dll, sym) in pairs {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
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

    const STDIN: *mut c_void = 0x10 as *mut c_void;

    // Spec: https://learn.microsoft.com/en-us/windows/console/input-record-str
    // Spec: https://learn.microsoft.com/en-us/windows/console/key-event-record-str
    fn key_event(down: bool) -> [u8; INPUT_RECORD_BYTES] {
        let mut record = [0; INPUT_RECORD_BYTES];
        record[0] = 1; // KEY_EVENT
        record[4] = u8::from(down);
        record[8] = 1; // repeat count
        record[10] = b'A';
        record[12] = 0x1e;
        record[14] = b'a';
        record
    }

    fn empty_console() -> (
        std::sync::MutexGuard<'static, ()>,
        std::sync::MutexGuard<'static, ()>,
    ) {
        let os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: The virtual stdin handle needs no guest pointers.
        assert_eq!(unsafe { hle_flush_console_input_buffer(STDIN) }, 1);
        (os_ext_guard, guard)
    }

    #[test]
    fn console_input_counts_and_consumes_only_the_read_prefix() {
        let _guard = empty_console();
        let records = [key_event(true), key_event(false)];
        let untouched = [0xccu8; INPUT_RECORD_BYTES];
        let mut peek = [untouched; 2];
        let mut first = untouched;
        let mut rest = [untouched; 2];
        let mut counts = [u32::MAX; 5];
        // SAFETY: Each buffer holds the requested number of complete records and each
        // count points to its own writable DWORD. Run all calls before any assertion.
        let results = unsafe {
            [
                hle_write_console_input_w(STDIN, records.as_ptr().cast(), 2, &mut counts[0]),
                hle_peek_console_input_w(STDIN, peek.as_mut_ptr().cast(), 2, &mut counts[1]),
                hle_get_number_of_console_input_events(STDIN, &mut counts[2]),
                hle_read_console_input_w(STDIN, first.as_mut_ptr().cast(), 1, &mut counts[3]),
                hle_peek_console_input_w(STDIN, rest.as_mut_ptr().cast(), 2, &mut counts[4]),
            ]
        };
        assert_eq!(results, [1; 5]);
        assert_eq!(counts, [2, 2, 2, 1, 1]);
        assert_eq!(peek, records);
        assert_eq!(first, records[0]);
        assert_eq!(rest, [records[1], untouched]);
        // SAFETY: The two-record buffer and count remain writable.
        unsafe {
            assert_eq!(
                hle_get_number_of_console_input_events(STDIN, &mut counts[0]),
                1
            );
            assert_eq!(counts[0], 1);
            rest.fill(untouched);
            assert_eq!(
                hle_read_console_input_w(STDIN, rest.as_mut_ptr().cast(), 2, &mut counts[0]),
                1
            );
            assert_eq!(counts[0], 1);
            assert_eq!(rest, [records[1], untouched]);
            assert_eq!(
                hle_get_number_of_console_input_events(STDIN, &mut counts[0]),
                1
            );
            assert_eq!(counts[0], 0);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn console_input_exports_share_mixed_records_across_dlls() {
        let _guard = empty_console();
        let export = |dll, name| lookup_win64_os_export(dll, name).unwrap() as usize;
        // Spec: https://learn.microsoft.com/en-us/windows/console/input-record-str
        let mut mouse = [0u8; INPUT_RECORD_BYTES];
        mouse[0] = 2; // MOUSE_EVENT
        mouse[4] = 17;
        mouse[16] = 1;
        let mut resize = [0u8; INPUT_RECORD_BYTES];
        resize[0] = 4; // WINDOW_BUFFER_SIZE_EVENT
        resize[4] = 80;
        resize[6] = 25;
        let records = [mouse, resize, key_event(true)];
        let mut out = [[0u8; INPUT_RECORD_BYTES]; 2];
        let mut n = u32::MAX;
        // SAFETY: Each resolved address uses the Win64 signature of the named export.
        // The input holds three records, the output holds two and n is writable.
        unsafe {
            let write: unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32 =
                std::mem::transmute(export(KERNEL32_DLL, "WriteConsoleInputW"));
            let peek: unsafe extern "win64" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32 =
                std::mem::transmute(export(KERNELBASE_DLL, "PeekConsoleInputW"));
            let read: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> i32 =
                std::mem::transmute(export(KERNELBASE_DLL, "ReadConsoleInputW"));
            let count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(export(KERNEL32_DLL, "GetNumberOfConsoleInputEvents"));
            let flush: unsafe extern "win64" fn(*mut c_void) -> i32 =
                std::mem::transmute(export(KERNELBASE_DLL, "FlushConsoleInputBuffer"));

            assert_eq!(write(STDIN, records.as_ptr().cast(), 3, &mut n), 1);
            assert_eq!(n, 3);
            for _ in 0..2 {
                out.fill([0; INPUT_RECORD_BYTES]);
                assert_eq!(peek(STDIN, out.as_mut_ptr().cast(), 2, &mut n), 1);
                assert_eq!(n, 2);
                assert_eq!(out, [mouse, resize]);
            }
            let mut pending = u32::MAX;
            assert_eq!(count(STDIN, &mut pending), 1);
            out.fill([0; INPUT_RECORD_BYTES]);
            assert_eq!(read(STDIN, out.as_mut_ptr().cast(), 2, &mut n), 1);
            assert_eq!(n, 2);
            assert_eq!(out, [mouse, resize]);
            assert_eq!(pending, 3);
            assert_eq!(count(STDIN, &mut n), 1);
            assert_eq!(n, 1);
            assert_eq!(flush(STDIN), 1);
            assert_eq!(count(STDIN, &mut n), 1);
            assert_eq!(n, 0);
        }
    }

    #[test]
    fn console_input_validates_before_reading_and_accepts_unaligned_outputs() {
        let _guard = empty_console();
        let cli = &default_os_ext().cli_batch_ext;
        let record = key_event(true);
        let mut data = [u32::MAX; 6];
        let mut count = [u32::MAX; 2];
        // SAFETY: Each output starts one byte into a DWORD-aligned array with
        // room for the entire value. Null arguments exercise early returns only.
        unsafe {
            let buffer = data.as_mut_ptr().cast::<u8>().add(1);
            let n = count.as_mut_ptr().cast::<u8>().add(1).cast::<u32>();
            assert_eq!(hle_write_console_input_w(STDIN, record.as_ptr(), 1, n), 1);
            assert_eq!(n.read_unaligned(), 1);
            assert_eq!(
                hle_get_number_of_console_input_events(ptr::null_mut(), n),
                0
            );
            assert_eq!(cli.last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(
                hle_get_number_of_console_input_events(STDIN, ptr::null_mut()),
                0
            );
            assert_eq!(cli.last_error(), ERROR_INVALID_PARAMETER);

            let read = hle_read_console_input_w;
            n.write_unaligned(u32::MAX);
            assert_eq!(read(ptr::null_mut(), buffer.cast(), 1, n), 0);
            assert_eq!(cli.last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(read(STDIN, ptr::null_mut(), 1, n), 0);
            assert_eq!(cli.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(read(STDIN, buffer.cast(), 1, ptr::null_mut()), 0);
            assert_eq!(cli.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(read(STDIN, ptr::null_mut(), 0, ptr::null_mut()), 0);
            assert_eq!(cli.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(n.read_unaligned(), u32::MAX);
            assert_eq!(data, [u32::MAX; 6]);

            assert_eq!(read(STDIN, ptr::null_mut(), 0, n), 1);
            assert_eq!(n.read_unaligned(), 0);
            assert_eq!(cli.last_error(), ERROR_SUCCESS);
            assert_eq!(hle_get_number_of_console_input_events(STDIN, n), 1);
            assert_eq!(n.read_unaligned(), 1);
            assert_eq!(cli.last_error(), ERROR_SUCCESS);
            n.write_unaligned(u32::MAX);
            assert_eq!(read(STDIN, buffer.cast(), 1, n), 1);
            assert_eq!(n.read_unaligned(), 1);
            assert_eq!(
                std::slice::from_raw_parts(buffer, INPUT_RECORD_BYTES),
                record
            );
            let saved = data;
            assert_eq!(read(STDIN, buffer.cast(), 1, n), 1);
            assert_eq!(n.read_unaligned(), 0);
            assert_eq!(data, saved);
        }
    }

    #[test]
    fn console_input_overflow_and_concurrent_reads_preserve_fifo_order() {
        let _guard = empty_console();
        // Give each key event a distinct repeat count, including the oldest one.
        let records: Vec<_> = (1..=4097u16)
            .map(|id| {
                let mut record = key_event(true);
                record[8..10].copy_from_slice(&id.to_le_bytes());
                record
            })
            .collect();
        let mut written = 0;
        // SAFETY: The vector holds 4,097 contiguous records and written is writable.
        unsafe {
            assert_eq!(
                hle_write_console_input_w(STDIN, records.as_ptr().cast(), 4097, &mut written),
                1
            );
        }
        assert_eq!(written, 4097);
        let console = &default_os_ext().cli_batch6_ext;
        assert_eq!(console.console_input_count(), 4096);

        let start = std::sync::Barrier::new(2);
        let read_half = || {
            let mut out = vec![[0u8; INPUT_RECORD_BYTES]; 2048];
            let mut n = 0;
            start.wait();
            // SAFETY: Each reader owns its 2,048 output records and count.
            unsafe {
                assert_eq!(
                    hle_read_console_input_w(STDIN, out.as_mut_ptr().cast(), 2048, &mut n),
                    1
                );
            }
            assert_eq!(n, 2048);
            out
        };
        let (mut a, mut b) = std::thread::scope(|scope| {
            let other = scope.spawn(read_half);
            (read_half(), other.join().unwrap())
        });
        if b[0] == records[1] {
            std::mem::swap(&mut a, &mut b);
        }
        assert_eq!(a, records[1..2049]);
        assert_eq!(b, records[2049..]);
        assert_eq!(console.console_input_count(), 0);
    }

    #[test]
    fn console_input_does_not_survive_runtime_detach() {
        // Detach only this session. Other tests use the process-wide hooks.
        let state = CliBatch6State::new();
        state.push_console_input_records(&key_event(true));
        assert_eq!(state.console_input_count(), 1);
        state.detach_runtime_hooks();
        assert_eq!(state.console_input_count(), 0);
        let next = key_event(false);
        state.push_console_input_records(&next);
        let mut out = [0u8; INPUT_RECORD_BYTES];
        // SAFETY: out holds one complete record and is separate from the queue.
        assert_eq!(
            unsafe { state.copy_console_input(out.as_mut_ptr(), 1, true) },
            1
        );
        assert_eq!(out, next);
    }

    #[test]
    fn cli_batch6_functional_helpers_and_sandbox_contracts() {
        let _guard = empty_console();
        unsafe {
            let st = &default_os_ext().cli_batch6_ext;

            // Number / Currency / Locale / Date / Time
            let val = wide_z("-12345.6");
            let mut out = [0u16; 64];
            let n_len = hle_get_number_format_ex(
                ptr::null(),
                0,
                val.as_ptr(),
                ptr::null(),
                out.as_mut_ptr(),
                out.len() as i32,
            );
            assert!(n_len > 0);
            assert_eq!(
                String::from_utf16_lossy(&out[..(n_len as usize - 1)]),
                "-12,345.60"
            );

            let c_len = hle_get_currency_format_ex(
                ptr::null(),
                0,
                val.as_ptr(),
                ptr::null(),
                out.as_mut_ptr(),
                out.len() as i32,
            );
            assert!(c_len > 0);
            assert_eq!(
                String::from_utf16_lossy(&out[..(c_len as usize - 1)]),
                "($12,345.60)"
            );

            let loc_in = wide_z("en_US");
            let l_len =
                hle_resolve_locale_name(loc_in.as_ptr(), out.as_mut_ptr(), out.len() as i32);
            assert_eq!(
                String::from_utf16_lossy(&out[..(l_len as usize - 1)]),
                "en-US"
            );
            assert_eq!(hle_get_system_default_lang_id(), 0x0409);

            let sys_date = SystemTime {
                w_year: 2026,
                w_month: 12,
                w_day_of_week: 5,
                w_day: 18,
                w_hour: 9,
                w_minute: 5,
                w_second: 3,
                w_milliseconds: 0,
            };
            let d_len = hle_get_date_format_ex(
                ptr::null(),
                0,
                &sys_date,
                ptr::null(),
                out.as_mut_ptr(),
                out.len() as i32,
                ptr::null(),
            );
            assert_eq!(
                String::from_utf16_lossy(&out[..(d_len as usize - 1)]),
                "12/18/2026"
            );

            let t_len = hle_get_time_format_ex(
                ptr::null(),
                0x0000_0008,
                &sys_date,
                ptr::null(),
                out.as_mut_ptr(),
                out.len() as i32,
            );
            assert_eq!(
                String::from_utf16_lossy(&out[..(t_len as usize - 1)]),
                "09:05:03"
            );

            // Console input write -> peek -> flush
            let stdin_h = default_os_ext().godot_kernel32_batch6.get_std_handle(-10);
            let title = wide_z("deno-sandbox");
            assert_eq!(hle_set_console_title_w(title.as_ptr()), 1);
            let mut in_rec = [0u8; INPUT_RECORD_BYTES];
            in_rec[0..2].copy_from_slice(&1u16.to_le_bytes()); // KEY_EVENT
            let mut written = 0u32;
            assert_eq!(
                hle_write_console_input_w(stdin_h, in_rec.as_ptr(), 1, &mut written),
                1
            );
            let mut peeked = [0u8; INPUT_RECORD_BYTES];
            let mut n_read = 0u32;
            assert_eq!(
                hle_peek_console_input_w(stdin_h, peeked.as_mut_ptr(), 1, &mut n_read),
                1
            );
            assert_eq!(n_read, 1);
            assert_eq!(peeked[0], 1);
            assert_eq!(hle_flush_console_input_buffer(stdin_h), 1);
            assert_eq!(
                hle_peek_console_input_w(stdin_h, peeked.as_mut_ptr(), 1, &mut n_read),
                1
            );
            assert_eq!(n_read, 0);

            // Disk + NamedPipe + OpenThread
            let mut spc = 0u32;
            let mut bps = 0u32;
            let mut fc = 0u32;
            let mut tc = 0u32;
            assert_eq!(
                hle_get_disk_free_space_a(
                    c"C:\\".as_ptr().cast(),
                    &mut spc,
                    &mut bps,
                    &mut fc,
                    &mut tc
                ),
                1
            );
            assert_eq!((spc, bps), (8, 512));

            let mut np_flags = 99u32;
            let mut np_out = 0u32;
            let mut np_in = 0u32;
            let mut np_max = 0u32;
            assert_eq!(
                hle_get_named_pipe_info(
                    0x1234_5000usize as *mut c_void,
                    &mut np_flags,
                    &mut np_out,
                    &mut np_in,
                    &mut np_max,
                ),
                1
            );
            assert_eq!((np_flags, np_out, np_in, np_max), (0, 65_536, 65_536, 1));

            let tid = st.with_threading(|tr| tr.get_current_thread_id(&st.recorder()));
            let th = hle_open_thread(0x001F_03FF, 0, tid);
            assert!(!th.is_null());
            assert!(st.with_threading(|tr| tr.close_handle(th as usize as u64, &st.recorder())));
            assert!(hle_open_thread(0x001F_03FF, 0, 0).is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            assert!(hle_open_thread(0x001F_03FF, 0, 0xDEAD_BEEF).is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            #[cfg(target_os = "linux")]
            {
                let live_tid = std::fs::read_dir("/proc/self/task")
                    .ok()
                    .and_then(|mut it| it.next())
                    .and_then(|e| e.ok())
                    .and_then(|e| e.file_name().to_str()?.parse::<u32>().ok())
                    .unwrap();
                let th_live = hle_open_thread(0x0000_0400, 0, live_tid);
                assert!(!th_live.is_null());
                assert!(st
                    .with_threading(|tr| tr.close_handle(th_live as usize as u64, &st.recorder())));
            }

            // Winsock GetHostNameW + GetNameInfoW (loopback allowed, external blocked)
            let mut host_w = [0u16; 64];
            assert_eq!(hle_ws2_get_host_name_w(host_w.as_mut_ptr(), 64), 0);
            let nul = host_w.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&host_w[..nul]), SANDBOX_HOSTNAME);

            let mut sa4_loop = [0u8; 16];
            sa4_loop[0..2].copy_from_slice(&2u16.to_le_bytes());
            sa4_loop[2..4].copy_from_slice(&8080u16.to_be_bytes());
            sa4_loop[4..8].copy_from_slice(&[127, 0, 0, 1]);
            let mut node_w = [0u16; 64];
            let mut svc_w = [0u16; 32];
            assert_eq!(
                hle_ws2_get_name_info_w(
                    sa4_loop.as_ptr(),
                    16,
                    node_w.as_mut_ptr(),
                    64,
                    svc_w.as_mut_ptr(),
                    32,
                    0x02 | 0x08,
                ),
                0
            );
            let n_nul = node_w.iter().position(|&c| c == 0).unwrap();
            let s_nul = svc_w.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&node_w[..n_nul]), "127.0.0.1");
            assert_eq!(String::from_utf16_lossy(&svc_w[..s_nul]), "8080");

            // Crypt32 + Advapi32 ETW + Dbghelp + Psapi
            let mut cert_info = [0u8; 96];
            cert_info[64..72].copy_from_slice(&100u64.to_le_bytes());
            cert_info[72..80].copy_from_slice(&200u64.to_le_bytes());
            let ft_before = 50u64;
            let ft_mid = 150u64;
            let ft_after = 250u64;
            assert_eq!(
                hle_cert_verify_time_validity(&ft_before, cert_info.as_ptr().cast()),
                -1
            );
            assert_eq!(
                hle_cert_verify_time_validity(&ft_mid, cert_info.as_ptr().cast()),
                0
            );
            assert_eq!(
                hle_cert_verify_time_validity(&ft_after, cert_info.as_ptr().cast()),
                1
            );

            let dummy_cert = CertContext {
                dwCertEncodingType: 1,
                pbCertEncoded: ptr::null_mut(),
                cbCertEncoded: 0,
                pCertInfo: ptr::null_mut(),
                hCertStore: ptr::null_mut(),
            };
            let mut usage_sz = 0u32;
            assert_eq!(
                hle_cert_get_enhanced_key_usage(
                    (&raw const dummy_cert).cast(),
                    0,
                    ptr::null_mut(),
                    &mut usage_sz,
                ),
                1
            );
            assert_eq!(usage_sz, 16);
            let mut usage_buf = [0xAAu8; 16];
            assert_eq!(
                hle_cert_get_enhanced_key_usage(
                    (&raw const dummy_cert).cast(),
                    0,
                    usage_buf.as_mut_ptr(),
                    &mut usage_sz,
                ),
                1
            );
            assert_eq!(usage_buf, [0u8; 16]);

            assert_eq!(
                hle_event_write_transfer(1, ptr::null(), ptr::null(), ptr::null(), 0, ptr::null()),
                0
            );
            assert_eq!(hle_event_set_information(1, 0, ptr::null(), 0), 0);

            let sym_p = wide_z("C:\\symbols");
            assert_eq!(
                hle_sym_set_search_path_w(ptr::null_mut(), sym_p.as_ptr()),
                1
            );
            assert_eq!(
                hle_sym_get_search_path_w(ptr::null_mut(), out.as_mut_ptr(), out.len() as u32),
                1
            );
            let sp_nul = out.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&out[..sp_nul]), "C:\\symbols");
            assert!(hle_sym_function_table_access_64(ptr::null_mut(), 0x140001000).is_null());

            let bn_len = hle_get_module_base_name_w(
                ptr::null_mut(),
                ptr::null_mut(),
                out.as_mut_ptr(),
                out.len() as u32,
            );
            assert_eq!(
                String::from_utf16_lossy(&out[..(bn_len as usize)]),
                "guest.exe"
            );
        }
    }
}
