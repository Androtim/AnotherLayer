//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch15_ext`):
//! closes missing Win64 OS, SCM, PathCch, RTTI, and UCRT math/string exports
//! encountered alongside CLI Batch 15 (`actionlint.exe`, `cargo-deny.exe`,
//! `cargo-nextest.exe`, `chezmoi.exe`, `cue.exe`, `dbmate.exe`, `fend.exe`,
//! `git-cliff.exe`, `grpcurl.exe`, `lefthook.exe`, `lf.exe`, `opa.exe`,
//! `oxlint.exe`, `shfmt.exe`, `stern.exe`, `usql.exe`, `vale.exe`,
//! `wasm-tools.exe`, `yj.exe`) across `kernel32`/`kernelbase`, `advapi32`,
//! `shell32`, `vcruntime140`, and `ucrtbase`/`msvcrt`.
//!
//! Built with Rust `std` only: zero external crates, zero host SCM/filesystem
//! leaks, and zero GPU dependencies.

use super::ole32::hle_co_task_mem_alloc;
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, E_FAIL, E_INVALIDARG,
    S_FALSE, S_OK,
};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const SHELL32_DLL: &str = "shell32.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;
const SCM_HANDLE_BASE: usize = 0x0001_F000;
const MAX_PATH_CCH: usize = 32_768;

const FP_INFINITE: i16 = 1;
const FP_NAN: i16 = 2;
const FP_NORMAL: i16 = -1;
const FP_SUBNORMAL: i16 = -2;
const FP_ZERO: i16 = 0;

const FP_ILOGB0: i32 = i32::MIN;
const FP_ILOGBNAN: i32 = i32::MIN;

macro_rules! cli15_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch15_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch15_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch15_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
        /// Win64 ABI HLE export entrypoint (`cli_batch15_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

/// Thread-safe sandboxed state for `cli_batch15_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch15State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    dos_errno: AtomicU32,
    crt_errno: AtomicI32,
    next_scm_handle: AtomicUsize,
    scm_handles: Mutex<BTreeSet<usize>>,
}

impl Default for CliBatch15State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch15State {
    /// Creates an isolated `CliBatch15State`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            dos_errno: AtomicU32::new(0),
            crt_errno: AtomicI32::new(0),
            next_scm_handle: AtomicUsize::new(SCM_HANDLE_BASE),
            scm_handles: Mutex::new(BTreeSet::new()),
        }
    }

    /// Attaches a [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime hooks when tearing down a guest session.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets tracked SCM handles and error slots for a clean guest session.
    pub fn reset(&self) {
        self.last_error_fallback.store(0, Ordering::Release);
        self.dos_errno.store(0, Ordering::Release);
        self.crt_errno.store(0, Ordering::Release);
        self.next_scm_handle
            .store(SCM_HANDLE_BASE, Ordering::Release);
        self.scm_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns the most recent Win32 error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Returns the most recent `_doserrno` value recorded on this state.
    #[must_use]
    pub fn dos_errno(&self) -> u32 {
        self.dos_errno.load(Ordering::Acquire)
    }

    /// Returns the most recent CRT `errno` recorded on this state.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.crt_errno.load(Ordering::Acquire)
    }

    /// Returns the count of currently open sandboxed SCM handles.
    #[must_use]
    pub fn active_scm_handle_count(&self) -> usize {
        self.scm_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(setter) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(err);
        }
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }
}

fn read_wide_buf(ptr: *mut u16, cch_cap: usize) -> Option<Vec<u16>> {
    if !is_valid_guest_mut_ptr(ptr) || cch_cap == 0 || cch_cap > MAX_PATH_CCH {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..cch_cap {
        // SAFETY: `ptr` is a validated guest pointer within `cch_cap`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == 0 {
            return Some(units);
        }
        units.push(u);
    }
    None
}

unsafe fn write_wide_units_z(ptr: *mut u16, units: &[u16]) {
    for (i, &u) in units.iter().enumerate() {
        // SAFETY: Caller guarantees `ptr` has space for `units.len() + 1` units.
        unsafe { ptr::write_unaligned(ptr.add(i), u) };
    }
    // SAFETY: Caller guarantees NUL terminator fits within `cch_cap`.
    unsafe { ptr::write_unaligned(ptr.add(units.len()), 0) };
}

fn is_win_root_len(units: &[u16]) -> usize {
    if units.is_empty() {
        return 0;
    }
    let bs = b'\\' as u16;
    if units.len() >= 3
        && u8::try_from(units[0]).is_ok_and(|b| b.is_ascii_alphabetic())
        && units[1] == b':' as u16
        && units[2] == bs
    {
        return 3;
    }
    if units.len() >= 2
        && u8::try_from(units[0]).is_ok_and(|b| b.is_ascii_alphabetic())
        && units[1] == b':' as u16
    {
        return 2;
    }
    if units[0] == bs {
        return 1;
    }
    0
}

// ---- kernel32 / kernelbase exports ----

cli15_abi_fn!(pub hle_get_maximum_processor_count(group_number: u16) -> u32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(KERNEL32_DLL, "GetMaximumProcessorCount", HleCallDisposition::Handled);
    if group_number == 0 || group_number == ALL_PROCESSOR_GROUPS {
        let count = std::thread::available_parallelism()
            .map(|n| n.get().min(u32::MAX as usize) as u32)
            .unwrap_or(1)
            .max(1);
        st.set_last_error(0);
        count
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        0
    }
});

cli15_abi_fn!(pub hle_get_maximum_processor_group_count() -> u16 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetMaximumProcessorGroupCount",
        HleCallDisposition::Handled,
    );
    1
});

cli15_abi_fn!(pub hle_open_semaphore_w(
    _desired_access: u32,
    _inherit_handle: i32,
    lp_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(KERNEL32_DLL, "OpenSemaphoreW", HleCallDisposition::Handled);
    // SAFETY: Bounded read up to 4096 UTF-16 code units.
    let Some(name) = (unsafe { read_wstr_bounded(lp_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if name.trim().is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
    }
    ptr::null_mut()
});

cli15_abi_fn!(pub hle_path_cch_remove_backslash(
    psz_path: *mut u16,
    cch_path: usize,
) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        KERNELBASE_DLL,
        "PathCchRemoveBackslash",
        HleCallDisposition::Handled,
    );
    let Some(mut units) = read_wide_buf(psz_path, cch_path) else {
        return E_INVALIDARG;
    };
    let root_len = is_win_root_len(&units);
    if units.len() > root_len && units.last().copied() == Some(b'\\' as u16) {
        units.pop();
        // SAFETY: `units.len()` shrank by 1 inside validated `psz_path` buffer.
        unsafe { write_wide_units_z(psz_path, &units) };
        S_OK
    } else {
        S_FALSE
    }
});

cli15_abi_fn!(pub hle_path_cch_remove_file_spec(
    psz_path: *mut u16,
    cch_path: usize,
) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        KERNELBASE_DLL,
        "PathCchRemoveFileSpec",
        HleCallDisposition::Handled,
    );
    let Some(mut units) = read_wide_buf(psz_path, cch_path) else {
        return E_INVALIDARG;
    };
    let root_len = is_win_root_len(&units);
    if units.len() <= root_len {
        return S_FALSE;
    }
    let bs = b'\\' as u16;
    if let Some(pos) = units.iter().rposition(|&u| u == bs) {
        let new_len = if pos < root_len {
            root_len
        } else if pos == 2 && root_len == 3 {
            3
        } else if pos == 0 {
            1
        } else {
            pos
        };
        if new_len == units.len() {
            return S_FALSE;
        }
        units.truncate(new_len);
    } else {
        units.truncate(root_len);
    }
    // SAFETY: `units.len()` shrank within validated `psz_path` buffer.
    unsafe { write_wide_units_z(psz_path, &units) };
    S_OK
});

// ---- advapi32 sandboxed Service Control Manager ----

cli15_abi_fn!(pub hle_open_sc_manager_w(
    lp_machine_name: *const u16,
    _lp_database_name: *const u16,
    _dw_desired_access: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(ADVAPI32_DLL, "OpenSCManagerW", HleCallDisposition::Handled);
    if !lp_machine_name.is_null() {
        // SAFETY: Bounded read of optional machine name.
        let Some(machine) = (unsafe { read_wstr_bounded(lp_machine_name, 512) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        };
        let trimmed = machine.trim();
        if !trimmed.is_empty() && trimmed != "." && !trimmed.eq_ignore_ascii_case("localhost") {
            st.set_last_error(ERROR_ACCESS_DENIED);
            return ptr::null_mut();
        }
    }
    let handle = st.next_scm_handle.fetch_add(1, Ordering::AcqRel);
    st.scm_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle);
    st.set_last_error(0);
    handle as *mut c_void
});

cli15_abi_fn!(pub hle_enum_services_status_ex_w(
    h_sc_manager: *mut c_void,
    _info_level: u32,
    _dw_service_type: u32,
    _dw_service_state: u32,
    _lp_services: *mut u8,
    _cb_buf_size: u32,
    pcb_bytes_needed: *mut u32,
    lp_services_returned: *mut u32,
    lp_resume_handle: *mut u32,
    _psz_group_name: *const u16,
) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        ADVAPI32_DLL,
        "EnumServicesStatusExW",
        HleCallDisposition::Handled,
    );
    let key = h_sc_manager as usize;
    let valid = !h_sc_manager.is_null()
        && st
            .scm_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&key);
    if !valid {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(pcb_bytes_needed) || !is_valid_guest_mut_ptr(lp_services_returned) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated guest output pointers.
    unsafe {
        ptr::write_unaligned(pcb_bytes_needed, 0);
        ptr::write_unaligned(lp_services_returned, 0);
        if is_valid_guest_mut_ptr(lp_resume_handle) {
            ptr::write_unaligned(lp_resume_handle, 0);
        }
    }
    st.set_last_error(0);
    1
});

cli15_abi_fn!(pub hle_close_service_handle(h_sc_object: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(ADVAPI32_DLL, "CloseServiceHandle", HleCallDisposition::Handled);
    if h_sc_object.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let removed = st
        .scm_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_sc_object as usize));
    if removed {
        st.set_last_error(0);
        1
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        0
    }
});

// ---- shell32 command-template evaluator ----

unsafe fn alloc_co_task_wstr(s: &str) -> *mut u16 {
    let mut units: Vec<u16> = s.encode_utf16().collect();
    units.push(0);
    let bytes = units.len().saturating_mul(2);
    // SAFETY: `hle_co_task_mem_alloc` returns an aligned tracked guest buffer.
    let buf = unsafe { hle_co_task_mem_alloc(bytes) }.cast::<u16>();
    if buf.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Buffer was allocated with `units.len() * 2` bytes.
    unsafe { write_wide_units_z(buf, &units) };
    buf
}

fn split_cmd_template(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(after_open) = trimmed.strip_prefix('"') {
        let close = after_open.find('"')?;
        let app = after_open[..close].trim().to_owned();
        if app.is_empty() {
            return None;
        }
        let params = after_open[close + 1..].trim_start().to_owned();
        Some((app, params))
    } else {
        match trimmed.find(char::is_whitespace) {
            Some(idx) => {
                let app = trimmed[..idx].to_owned();
                let params = trimmed[idx..].trim_start().to_owned();
                Some((app, params))
            }
            None => Some((trimmed.to_owned(), String::new())),
        }
    }
}

cli15_abi_fn!(pub hle_sh_evaluate_system_command_template(
    psz_cmd_template: *const u16,
    ppsz_application: *mut *mut u16,
    ppsz_command_line: *mut *mut u16,
    ppsz_parameters: *mut *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        SHELL32_DLL,
        "SHEvaluateSystemCommandTemplate",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(psz_cmd_template) || !is_valid_guest_mut_ptr(ppsz_application) {
        return E_INVALIDARG;
    }
    // SAFETY: Bounded read of command template string.
    let Some(template) = (unsafe { read_wstr_bounded(psz_cmd_template, MAX_PATH_CCH) }) else {
        return E_INVALIDARG;
    };
    let Some((app, params)) = split_cmd_template(&template) else {
        return E_FAIL;
    };
    let full_cmd = if params.is_empty() {
        format!("\"{app}\"")
    } else {
        format!("\"{app}\" {params}")
    };
    // SAFETY: Writes CoTaskMemAlloc strings into validated guest out pointers.
    unsafe {
        let app_ptr = alloc_co_task_wstr(&app);
        ptr::write_unaligned(ppsz_application, app_ptr);
        if is_valid_guest_mut_ptr(ppsz_command_line) {
            ptr::write_unaligned(ppsz_command_line, alloc_co_task_wstr(&full_cmd));
        }
        if is_valid_guest_mut_ptr(ppsz_parameters) {
            ptr::write_unaligned(ppsz_parameters, alloc_co_task_wstr(&params));
        }
    }
    S_OK
});

// ---- vcruntime140 RTTI compare ----

cli15_abi_fn!(pub hle_std_type_info_compare(lhs: *const u8, rhs: *const u8) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        VCRUNTIME140_DLL,
        "__std_type_info_compare",
        HleCallDisposition::Handled,
    );
    if lhs == rhs {
        return 0;
    }
    if !is_valid_guest_ptr(lhs) || !is_valid_guest_ptr(rhs) {
        return (lhs as usize).cmp(&(rhs as usize)) as i32;
    }
    // SAFETY: MSVC `__std_type_info_data` stores `_DecoratedName[]` at byte offset 8.
    let (lhs_name, rhs_name) = unsafe {
        (
            read_cstr_bounded(lhs.add(8), 4096),
            read_cstr_bounded(rhs.add(8), 4096),
        )
    };
    match (lhs_name, rhs_name) {
        (Some(a), Some(b)) => match a.as_bytes().cmp(b.as_bytes()) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        },
        _ => (lhs as usize).cmp(&(rhs as usize)) as i32,
    }
});

// ---- ucrtbase / msvcrt CRT & math exports ----

cli15_abi_fn!(pub hle_crt_invalid_parameter_noinfo() {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(
        UCRTBASE_DLL,
        "_invalid_parameter_noinfo",
        HleCallDisposition::Handled,
    );
});

cli15_abi_fn!(pub hle_crt_set_doserrno(value: u32) -> i32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(UCRTBASE_DLL, "_set_doserrno", HleCallDisposition::Handled);
    st.dos_errno.store(value, Ordering::Release);
    0
});

cli15_abi_fn!(pub hle_crt_wcstoul(
    nptr: *const u16,
    endptr: *mut *mut u16,
    base: i32,
) -> u32 {
    let st = &default_os_ext().cli_batch15_ext;
    st.record_call(UCRTBASE_DLL, "wcstoul", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(nptr) {
        st.crt_errno.store(22, Ordering::Release);
        return 0;
    }
    if base != 0 && !(2..=36).contains(&base) {
        if is_valid_guest_mut_ptr(endptr) {
            // SAFETY: Validated guest out pointer.
            unsafe { ptr::write_unaligned(endptr, nptr.cast_mut()) };
        }
        st.crt_errno.store(22, Ordering::Release);
        return 0;
    }
    let mut idx = 0usize;
    let read_u16 = |offset: usize| -> u16 {
        // SAFETY: `nptr` points to a NUL-terminated UTF-16 string.
        unsafe { ptr::read_unaligned(nptr.add(offset)) }
    };
    while idx < 4096 {
        let u = read_u16(idx);
        if u == 0 || !char::from_u32(u as u32).is_some_and(char::is_whitespace) {
            break;
        }
        idx += 1;
    }
    let mut negative = false;
    let first = read_u16(idx);
    if first == b'-' as u16 {
        negative = true;
        idx += 1;
    } else if first == b'+' as u16 {
        idx += 1;
    }
    let mut radix = base as u32;
    if radix == 0 {
        if read_u16(idx) == b'0' as u16 {
            let next = read_u16(idx + 1);
            if next == b'x' as u16 || next == b'X' as u16 {
                radix = 16;
                idx += 2;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16
        && read_u16(idx) == b'0' as u16
        && (read_u16(idx + 1) == b'x' as u16 || read_u16(idx + 1) == b'X' as u16)
    {
        idx += 2;
    }

    let mut acc: u64 = 0;
    let mut any_digit = false;
    let mut overflow = false;
    while idx < 4096 {
        let u = read_u16(idx);
        let Some(ch) = u8::try_from(u).ok().map(char::from) else {
            break;
        };
        let Some(d) = ch.to_digit(radix) else {
            break;
        };
        any_digit = true;
        let next_acc = acc
            .saturating_mul(radix as u64)
            .saturating_add(d as u64);
        if next_acc > u32::MAX as u64 {
            overflow = true;
        } else {
            acc = next_acc;
        }
        idx += 1;
    }

    if is_valid_guest_mut_ptr(endptr) {
        let end = if any_digit {
            // SAFETY: `idx` is within the NUL-terminated string.
            unsafe { nptr.add(idx) }.cast_mut()
        } else {
            nptr.cast_mut()
        };
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(endptr, end) };
    }
    if overflow {
        st.crt_errno.store(34, Ordering::Release); // ERANGE
        return u32::MAX;
    }
    if !any_digit {
        return 0;
    }
    let val = acc as u32;
    if negative {
        val.wrapping_neg()
    } else {
        val
    }
});

cli15_abi_fn!(pub hle_crt_nearbyintf(x: f32) -> f32 {
    x.round_ties_even()
});

cli15_abi_fn!(pub hle_crt_rintf(x: f32) -> f32 {
    x.round_ties_even()
});

cli15_abi_fn!(pub hle_crt_remainderf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() || x.is_infinite() || y == 0.0 {
        return f32::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let q = (x / y).round_ties_even();
    x - q * y
});

cli15_abi_fn!(pub hle_crt_scalbnf(x: f32, n: i32) -> f32 {
    let mut n = n;
    if x == 0.0 || !x.is_finite() || n == 0 {
        return x;
    }
    let mut val = x;
    while n > 127 {
        val *= f32::from_bits(0x7F00_0000); // 2^127
        n -= 127;
        if !val.is_finite() {
            return val;
        }
    }
    while n < -126 {
        val *= f32::from_bits(0x0080_0000); // 2^-126
        n += 126;
        if val == 0.0 {
            return val;
        }
    }
    val * f32::from_bits(((127 + n) as u32) << 23)
});

cli15_abi_fn!(pub hle_crt_ilogbf(x: f32) -> i32 {
    if x == 0.0 {
        return FP_ILOGB0;
    }
    if x.is_nan() {
        return FP_ILOGBNAN;
    }
    if x.is_infinite() {
        return i32::MAX;
    }
    let bits = x.abs().to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    if exp == 0 {
        let mant = bits & 0x007F_FFFF;
        -126 - (mant.leading_zeros() as i32 - 9)
    } else {
        exp - 127
    }
});

cli15_abi_fn!(pub hle_crt_ilogb(x: f64) -> i32 {
    if x == 0.0 {
        return FP_ILOGB0;
    }
    if x.is_nan() {
        return FP_ILOGBNAN;
    }
    if x.is_infinite() {
        return i32::MAX;
    }
    let bits = x.abs().to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32;
    if exp == 0 {
        let mant = bits & 0x000F_FFFF_FFFF_FFFF;
        -1022 - (mant.leading_zeros() as i32 - 12)
    } else {
        exp - 1023
    }
});

cli15_abi_fn!(pub hle_crt_asinhf(x: f32) -> f32 {
    x.asinh()
});

cli15_abi_fn!(pub hle_crt_acoshf(x: f32) -> f32 {
    x.acosh()
});

cli15_abi_fn!(pub hle_crt_atanhf(x: f32) -> f32 {
    x.atanh()
});

cli15_abi_fn!(pub hle_crt_llroundl(x: f64) -> i64 {
    if x.is_nan() {
        0
    } else {
        x.round() as i64
    }
});

fn classify_fp_category(cat: std::num::FpCategory) -> i16 {
    match cat {
        std::num::FpCategory::Nan => FP_NAN,
        std::num::FpCategory::Infinite => FP_INFINITE,
        std::num::FpCategory::Zero => FP_ZERO,
        std::num::FpCategory::Subnormal => FP_SUBNORMAL,
        std::num::FpCategory::Normal => FP_NORMAL,
    }
}

cli15_abi_fn!(pub hle_crt_fdclass(x: f32) -> i16 {
    classify_fp_category(x.classify())
});

cli15_abi_fn!(pub hle_crt_ldclass(x: f64) -> i16 {
    classify_fp_category(x.classify())
});

cli15_abi_fn!(pub hle_crt_fdsign(x: f32) -> i32 {
    if (x.to_bits() & 0x8000_0000) != 0 {
        0x8000
    } else {
        0
    }
});

cli15_abi_fn!(pub hle_crt_ldsign(x: f64) -> i32 {
    if (x.to_bits() & (1u64 << 63)) != 0 {
        0x8000
    } else {
        0
    }
});

/// Classifies `cli_batch15_ext` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetMaximumProcessorCount"
            | "GetMaximumProcessorGroupCount"
            | "OpenSemaphoreW"
            | "PathCchRemoveBackslash"
            | "PathCchRemoveFileSpec",
        )
        | (ADVAPI32_DLL, "OpenSCManagerW" | "EnumServicesStatusExW" | "CloseServiceHandle")
        | (SHELL32_DLL, "SHEvaluateSystemCommandTemplate")
        | (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_type_info_compare")
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "_invalid_parameter_noinfo"
            | "_set_doserrno"
            | "wcstoul"
            | "nearbyintf"
            | "rintf"
            | "remainderf"
            | "scalbnf"
            | "ilogbf"
            | "ilogb"
            | "asinhf"
            | "acoshf"
            | "atanhf"
            | "llroundl"
            | "_fdclass"
            | "_ldclass"
            | "_fdsign"
            | "_ldsign",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves `cli_batch15_ext` `extern "win64"` entrypoint addresses.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, "GetMaximumProcessorCount") => {
            hle_get_maximum_processor_count as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetMaximumProcessorGroupCount") => {
            hle_get_maximum_processor_group_count as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenSemaphoreW") => {
            hle_open_semaphore_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PathCchRemoveBackslash") => {
            hle_path_cch_remove_backslash as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PathCchRemoveFileSpec") => {
            hle_path_cch_remove_file_spec as *const () as usize
        }
        (ADVAPI32_DLL, "OpenSCManagerW") => hle_open_sc_manager_w as *const () as usize,
        (ADVAPI32_DLL, "EnumServicesStatusExW") => {
            hle_enum_services_status_ex_w as *const () as usize
        }
        (ADVAPI32_DLL, "CloseServiceHandle") => hle_close_service_handle as *const () as usize,
        (SHELL32_DLL, "SHEvaluateSystemCommandTemplate") => {
            hle_sh_evaluate_system_command_template as *const () as usize
        }
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_type_info_compare") => {
            hle_std_type_info_compare as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_invalid_parameter_noinfo") => {
            hle_crt_invalid_parameter_noinfo as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_set_doserrno") => hle_crt_set_doserrno as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcstoul") => hle_crt_wcstoul as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "nearbyintf") => hle_crt_nearbyintf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "rintf") => hle_crt_rintf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "remainderf") => hle_crt_remainderf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "scalbnf") => hle_crt_scalbnf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "ilogbf") => hle_crt_ilogbf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "ilogb") => hle_crt_ilogb as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "asinhf") => hle_crt_asinhf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "acoshf") => hle_crt_acoshf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "atanhf") => hle_crt_atanhf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "llroundl") => hle_crt_llroundl as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fdclass") => hle_crt_fdclass as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_ldclass") => hle_crt_ldclass as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fdsign") => hle_crt_fdsign as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_ldsign") => hle_crt_ldsign as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::ole32::hle_co_task_mem_free;

    fn wide_z_buf(s: &str, cap: usize) -> Vec<u16> {
        let mut out: Vec<u16> = s.encode_utf16().collect();
        out.push(0);
        if out.len() < cap {
            out.resize(cap, 0);
        }
        out
    }

    fn read_wide_slice(ptr: *const u16) -> String {
        let mut out = Vec::new();
        for i in 0..1024 {
            // SAFETY: Test-owned NUL-terminated buffer.
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            out.push(u);
        }
        String::from_utf16_lossy(&out)
    }

    #[test]
    fn cli_batch15_exports_classify_and_resolve() {
        let expected = [
            ("kernel32.dll", "GetMaximumProcessorCount"),
            ("kernel32.dll", "GetMaximumProcessorGroupCount"),
            ("kernel32.dll", "OpenSemaphoreW"),
            ("kernelbase.dll", "PathCchRemoveBackslash"),
            ("kernelbase.dll", "PathCchRemoveFileSpec"),
            ("advapi32.dll", "OpenSCManagerW"),
            ("advapi32.dll", "EnumServicesStatusExW"),
            ("advapi32.dll", "CloseServiceHandle"),
            ("shell32.dll", "SHEvaluateSystemCommandTemplate"),
            ("vcruntime140.dll", "__std_type_info_compare"),
            ("ucrtbase.dll", "_invalid_parameter_noinfo"),
            ("ucrtbase.dll", "_set_doserrno"),
            ("ucrtbase.dll", "wcstoul"),
            ("ucrtbase.dll", "nearbyintf"),
            ("ucrtbase.dll", "rintf"),
            ("ucrtbase.dll", "remainderf"),
            ("ucrtbase.dll", "scalbnf"),
            ("ucrtbase.dll", "ilogbf"),
            ("ucrtbase.dll", "ilogb"),
            ("ucrtbase.dll", "asinhf"),
            ("ucrtbase.dll", "acoshf"),
            ("ucrtbase.dll", "atanhf"),
            ("ucrtbase.dll", "llroundl"),
            ("ucrtbase.dll", "_fdclass"),
            ("ucrtbase.dll", "_ldclass"),
            ("ucrtbase.dll", "_fdsign"),
            ("ucrtbase.dll", "_ldsign"),
        ];
        for (dll, sym) in expected {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify {dll}!{sym}"
            );
            assert!(lookup_export(dll, sym).is_some(), "lookup {dll}!{sym}");
        }
    }

    #[test]
    fn cli_batch15_functional_contracts_and_zero_leaks() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch15_ext.reset();

        unsafe {
            // 1. Processor counts + OpenSemaphoreW
            assert_eq!(hle_get_maximum_processor_group_count(), 1);
            assert!(hle_get_maximum_processor_count(0) >= 1);
            assert!(hle_get_maximum_processor_count(ALL_PROCESSOR_GROUPS) >= 1);
            assert_eq!(hle_get_maximum_processor_count(2), 0);
            assert_eq!(os.cli_batch15_ext.last_error(), ERROR_INVALID_PARAMETER);

            let sem_name = wide_z_buf("Global\\AlBatch15Test", 32);
            assert!(hle_open_semaphore_w(0, 0, sem_name.as_ptr()).is_null());
            assert_eq!(os.cli_batch15_ext.last_error(), ERROR_FILE_NOT_FOUND);
            assert!(hle_open_semaphore_w(0, 0, ptr::null()).is_null());
            assert_eq!(os.cli_batch15_ext.last_error(), ERROR_INVALID_PARAMETER);

            // 2. PathCchRemoveBackslash / PathCchRemoveFileSpec
            let mut p1 = wide_z_buf("C:\\tools\\bin\\", 64);
            assert_eq!(
                hle_path_cch_remove_backslash(p1.as_mut_ptr(), p1.len()),
                S_OK
            );
            assert_eq!(read_wide_slice(p1.as_ptr()), "C:\\tools\\bin");
            assert_eq!(
                hle_path_cch_remove_backslash(p1.as_mut_ptr(), p1.len()),
                S_FALSE
            );
            assert_eq!(
                hle_path_cch_remove_file_spec(p1.as_mut_ptr(), p1.len()),
                S_OK
            );
            assert_eq!(read_wide_slice(p1.as_ptr()), "C:\\tools");
            assert_eq!(
                hle_path_cch_remove_file_spec(p1.as_mut_ptr(), p1.len()),
                S_OK
            );
            assert_eq!(read_wide_slice(p1.as_ptr()), "C:\\");
            assert_eq!(
                hle_path_cch_remove_file_spec(p1.as_mut_ptr(), p1.len()),
                S_FALSE
            );

            // 3. Sandboxed SCM handle lifecycle
            let scm = hle_open_sc_manager_w(ptr::null(), ptr::null(), 0);
            assert!(!scm.is_null());
            assert_eq!(os.cli_batch15_ext.active_scm_handle_count(), 1);
            let mut bytes_needed = 99u32;
            let mut returned = 99u32;
            assert_eq!(
                hle_enum_services_status_ex_w(
                    scm,
                    0,
                    0,
                    0,
                    ptr::null_mut(),
                    0,
                    &mut bytes_needed,
                    &mut returned,
                    ptr::null_mut(),
                    ptr::null(),
                ),
                1
            );
            assert_eq!((bytes_needed, returned), (0, 0));
            assert_eq!(hle_close_service_handle(scm), 1);
            assert_eq!(os.cli_batch15_ext.active_scm_handle_count(), 0);
            assert_eq!(hle_close_service_handle(scm), 0);
            assert_eq!(os.cli_batch15_ext.last_error(), ERROR_INVALID_HANDLE);

            // 4. SHEvaluateSystemCommandTemplate + CoTaskMemFree cleanup
            let tmpl = wide_z_buf("\"C:\\Program Files\\Tool\\app.exe\" --flag val", 128);
            let mut app_ptr: *mut u16 = ptr::null_mut();
            let mut cmd_ptr: *mut u16 = ptr::null_mut();
            let mut par_ptr: *mut u16 = ptr::null_mut();
            assert_eq!(
                hle_sh_evaluate_system_command_template(
                    tmpl.as_ptr(),
                    &mut app_ptr,
                    &mut cmd_ptr,
                    &mut par_ptr,
                ),
                S_OK
            );
            assert_eq!(read_wide_slice(app_ptr), "C:\\Program Files\\Tool\\app.exe");
            assert_eq!(read_wide_slice(par_ptr), "--flag val");
            hle_co_task_mem_free(app_ptr.cast());
            hle_co_task_mem_free(cmd_ptr.cast());
            hle_co_task_mem_free(par_ptr.cast());

            // 5. __std_type_info_compare
            let mut ti_a = [0u8; 24];
            ti_a[8..15].copy_from_slice(b".?AUA@\0");
            let mut ti_b = [0u8; 24];
            ti_b[8..15].copy_from_slice(b".?AUB@\0");
            assert_eq!(hle_std_type_info_compare(ti_a.as_ptr(), ti_a.as_ptr()), 0);
            assert!(hle_std_type_info_compare(ti_a.as_ptr(), ti_b.as_ptr()) < 0);
            assert!(hle_std_type_info_compare(ti_b.as_ptr(), ti_a.as_ptr()) > 0);

            // 6. UCRT math & wcstoul
            hle_crt_invalid_parameter_noinfo();
            assert_eq!(hle_crt_set_doserrno(5), 0);
            assert_eq!(os.cli_batch15_ext.dos_errno(), 5);

            let hex = wide_z_buf("  0x2a rest", 32);
            let mut endp: *mut u16 = ptr::null_mut();
            assert_eq!(hle_crt_wcstoul(hex.as_ptr(), &mut endp, 0), 42);
            assert_eq!(read_wide_slice(endp), " rest");

            assert_eq!(hle_crt_nearbyintf(2.5), 2.0);
            assert_eq!(hle_crt_rintf(3.5), 4.0);
            assert!((hle_crt_remainderf(5.3, 2.0) - (-0.7)).abs() < 1e-5);
            assert_eq!(hle_crt_scalbnf(1.5, 3), 12.0);
            assert_eq!(hle_crt_ilogbf(8.0), 3);
            assert_eq!(hle_crt_ilogb(0.25), -2);
            assert!((hle_crt_asinhf(0.0)).abs() < 1e-6);
            assert!((hle_crt_acoshf(1.0)).abs() < 1e-6);
            assert!((hle_crt_atanhf(0.0)).abs() < 1e-6);
            assert_eq!(hle_crt_llroundl(42.6), 43);
            assert_eq!(hle_crt_fdclass(0.0), FP_ZERO);
            assert_eq!(hle_crt_ldclass(f64::NAN), FP_NAN);
            assert_ne!(hle_crt_fdsign(-1.0), 0);
            assert_eq!(hle_crt_ldsign(1.0), 0);
        }

        os.cli_batch15_ext.reset();
    }
}
