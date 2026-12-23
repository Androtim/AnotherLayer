//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch23_ext`):
//! closes missing Win64 CRT, advapi32, AppModel, shell, GDI, and user32 exports
//! discovered during CLI Batch 23 (expanding live Linux Win64 CLI tools past 650+):
//! - `ucrtbase.dll!llabs` / `msvcrt.dll!llabs` (`api-ms-win-crt-utility-l1-1-0.dll`)
//! - `ucrtbase.dll!qsort_s` / `msvcrt.dll!qsort_s` (`api-ms-win-crt-utility-l1-1-0.dll`)
//! - `ucrtbase.dll!_rotl` / `msvcrt.dll!_rotl` (`api-ms-win-crt-utility-l1-1-0.dll`)
//! - `ucrtbase.dll!_rotr` / `msvcrt.dll!_rotr` (`api-ms-win-crt-utility-l1-1-0.dll`)
//! - `ucrtbase.dll!_byteswap_uint64` / `msvcrt.dll!_byteswap_uint64`
//! - `ucrtbase.dll!_wcsdup` / `msvcrt.dll!_wcsdup` (`api-ms-win-crt-string-l1-1-0.dll`)
//! - `ucrtbase.dll!_ftime64` / `msvcrt.dll!_ftime64` (`api-ms-win-crt-time-l1-1-0.dll`)
//! - `ucrtbase.dll!_invoke_watson` / `msvcrt.dll!_invoke_watson`
//! - `ucrtbase.dll!_dtest` / `msvcrt.dll!_dtest` (`api-ms-win-crt-math-l1-1-0.dll`)
//! - `ucrtbase.dll!_fdtest` / `msvcrt.dll!_fdtest` (`api-ms-win-crt-math-l1-1-0.dll`)
//! - `advapi32.dll!SetNamedSecurityInfoW`
//! - `advapi32.dll!ConvertSecurityDescriptorToStringSecurityDescriptorW`
//! - `kernel32.dll!GetApplicationUserModelId` (returns `APPMODEL_ERROR_NO_PACKAGE`)
//! - `kernel32.dll!GetPackageFullName` (returns `APPMODEL_ERROR_NO_PACKAGE`)
//! - `kernel32.dll!GetPackageFamilyName` (returns `APPMODEL_ERROR_NO_PACKAGE`)
//! - `shlwapi.dll!SHCreateStreamOnFileW`
//! - `gdi32.dll!GetObjectA`
//! - `user32.dll!DrawTextA`
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::default_os_ext;
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const ADVAPI32_DLL: &str = "advapi32.dll";
const GDI32_DLL: &str = "gdi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_WIDE_DUP_UNITS: usize = 1_048_576;
const MAX_QSORT_BYTES: usize = 64 * 1024 * 1024;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const APPMODEL_ERROR_NO_PACKAGE: u32 = 15_700;

// MSVC `<math.h>` classification codes returned by `_dtest`.
const FP_NORMAL: i16 = -1;
const FP_SUBNORMAL: i16 = -2;
const FP_ZERO: i16 = 0;
const FP_INFINITE: i16 = 1;
const FP_NAN: i16 = 2;

const DT_CALCRECT: u32 = 0x0400;
const DEFAULT_TEXT_LINE_HEIGHT: i32 = 16;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
}

/// MSVC `__timeb64` layout (`x86_64`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Timeb64 {
    pub time: i64,
    pub millitm: u16,
    pub timezone: i16,
    pub dstflag: i16,
    pub _pad: i16,
}

/// Win32 `RECT` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RectA {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[cfg(target_arch = "x86_64")]
type QsortCompareFn = unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type QsortCompareFn = unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void) -> i32;

#[cfg(target_arch = "x86_64")]
macro_rules! win64_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! win64_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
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

/// Shared state for `cli_batch23_ext`.
#[derive(Debug)]
pub struct CliBatch23State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
    last_error: AtomicU32,
}

impl Default for CliBatch23State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch23State {
    /// Creates a new detached state container.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_setter: RwLock::new(None),
            last_error: AtomicU32::new(ERROR_SUCCESS),
        }
    }

    /// Attaches a telemetry [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches the runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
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
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets per-session error state.
    pub fn reset(&self) {
        self.last_error.store(ERROR_SUCCESS, Ordering::Relaxed);
    }

    /// Returns the most recent Win32 error recorded by `cli_batch23_ext`.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error.load(Ordering::Relaxed)
    }

    fn record_call(&self, module: &str, symbol: &str, disposition: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(module, symbol, disposition);
        }
    }

    fn set_last_error(&self, code: u32) {
        self.last_error.store(code, Ordering::Relaxed);
        if let Some(setter) = *self
            .last_error_setter
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(code);
        }
    }
}

/// Pure helper matching MSVC `_dtest(const double *px)`.
#[must_use]
pub fn classify_double_msvc(x: f64) -> i16 {
    if x.is_nan() {
        FP_NAN
    } else if x.is_infinite() {
        FP_INFINITE
    } else if x == 0.0 {
        FP_ZERO
    } else if x.is_subnormal() {
        FP_SUBNORMAL
    } else {
        FP_NORMAL
    }
}

/// Pure helper matching MSVC `_fdtest(const float *px)`.
#[must_use]
pub fn classify_float_msvc(x: f32) -> i16 {
    if x.is_nan() {
        FP_NAN
    } else if x.is_infinite() {
        FP_INFINITE
    } else if x == 0.0 {
        FP_ZERO
    } else if x.is_subnormal() {
        FP_SUBNORMAL
    } else {
        FP_NORMAL
    }
}

/// Returns current wall time as MSVC `__timeb64`.
#[must_use]
pub fn current_timeb64() -> Timeb64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    Timeb64 {
        time: dur.as_secs() as i64,
        millitm: (dur.subsec_millis()) as u16,
        timezone: 0,
        dstflag: 0,
        _pad: 0,
    }
}

win64_abi_fn!(hle_llabs(n: i64) -> i64 {
    default_os_ext()
        .cli_batch23_ext
        .record_call(UCRTBASE_DLL, "llabs", HleCallDisposition::Handled);
    n.wrapping_abs()
});

win64_abi_fn!(hle_rotl(value: u32, shift: i32) -> u32 {
    default_os_ext()
        .cli_batch23_ext
        .record_call(UCRTBASE_DLL, "_rotl", HleCallDisposition::Handled);
    value.rotate_left((shift & 31) as u32)
});

win64_abi_fn!(hle_rotr(value: u32, shift: i32) -> u32 {
    default_os_ext()
        .cli_batch23_ext
        .record_call(UCRTBASE_DLL, "_rotr", HleCallDisposition::Handled);
    value.rotate_right((shift & 31) as u32)
});

win64_abi_fn!(hle_byteswap_uint64(value: u64) -> u64 {
    default_os_ext().cli_batch23_ext.record_call(
        UCRTBASE_DLL,
        "_byteswap_uint64",
        HleCallDisposition::Handled,
    );
    value.swap_bytes()
});

win64_abi_fn!(hle_dtest(px: *const f64) -> i16 {
    default_os_ext()
        .cli_batch23_ext
        .record_call(UCRTBASE_DLL, "_dtest", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(px) {
        return FP_NAN;
    }
    let x = unsafe { *px };
    classify_double_msvc(x)
});

win64_abi_fn!(hle_fdtest(px: *const f32) -> i16 {
    default_os_ext()
        .cli_batch23_ext
        .record_call(UCRTBASE_DLL, "_fdtest", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(px) {
        return FP_NAN;
    }
    let x = unsafe { *px };
    classify_float_msvc(x)
});

win64_abi_fn!(hle_ftime64(timeptr: *mut Timeb64) {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(UCRTBASE_DLL, "_ftime64", HleCallDisposition::Handled);
    if is_valid_guest_mut_ptr(timeptr) {
        unsafe {
            *timeptr = current_timeb64();
        }
    }
});

win64_abi_fn!(hle_wcsdup(src: *const u16) -> *mut u16 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(UCRTBASE_DLL, "_wcsdup", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(src) {
        return ptr::null_mut();
    }
    let mut len = 0usize;
    while len < MAX_WIDE_DUP_UNITS {
        let ch = unsafe { *src.add(len) };
        if ch == 0 {
            break;
        }
        len += 1;
    }
    let total_units = len + 1;
    let byte_len = match total_units.checked_mul(std::mem::size_of::<u16>()) {
        Some(n) => n,
        None => return ptr::null_mut(),
    };
    let out = unsafe { malloc(byte_len) } as *mut u16;
    if out.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(src, out, len);
        *out.add(len) = 0;
    }
    out
});

win64_abi_fn!(hle_qsort_s(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<QsortCompareFn>,
    context: *mut c_void,
) {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(UCRTBASE_DLL, "qsort_s", HleCallDisposition::Handled);
    let Some(cmp) = compare else {
        return;
    };
    if num <= 1 || width == 0 || !is_valid_guest_mut_ptr(base) {
        return;
    }
    let Some(total_bytes) = num.checked_mul(width) else {
        return;
    };
    if total_bytes > MAX_QSORT_BYTES {
        return;
    }
    let raw = base.cast::<u8>();
    // Sort an index permutation via the caller's Win64 comparator, then scatter back.
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { raw.add(a * width) }.cast::<c_void>();
        let pb = unsafe { raw.add(b * width) }.cast::<c_void>();
        let ord = unsafe { cmp(context, pa, pb) };
        ord.cmp(&0)
    });
    let mut tmp = vec![0u8; total_bytes];
    unsafe {
        for (dst_idx, &src_idx) in indices.iter().enumerate() {
            ptr::copy_nonoverlapping(
                raw.add(src_idx * width),
                tmp.as_mut_ptr().add(dst_idx * width),
                width,
            );
        }
        ptr::copy_nonoverlapping(tmp.as_ptr(), raw, total_bytes);
    }
});

win64_abi_fn!(hle_invoke_watson(
    _expression: *const u16,
    _function_name: *const u16,
    _file_name: *const u16,
    _line_number: u32,
    _reserved: usize,
) {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(UCRTBASE_DLL, "_invoke_watson", HleCallDisposition::Handled);
    if let Some(hooks) = super::cli_batch7_ext::active_hooks() {
        (hooks.exit_process)(0xC000_0417);
    }
});

win64_abi_fn!(hle_set_named_security_info_w(
    p_object_name: *mut u16,
    _object_type: u32,
    _security_info: u32,
    _psid_owner: *mut c_void,
    _psid_group: *mut c_void,
    _pdacl: *mut c_void,
    _psacl: *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SetNamedSecurityInfoW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_object_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ERROR_INVALID_PARAMETER;
    }
    st.set_last_error(ERROR_SUCCESS);
    ERROR_SUCCESS
});

win64_abi_fn!(hle_convert_sd_to_string_sd_w(
    security_descriptor: *const c_void,
    _requested_string_sd_revision: u32,
    _security_information: u32,
    string_sd: *mut *mut u16,
    string_sd_len: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(
        ADVAPI32_DLL,
        "ConvertSecurityDescriptorToStringSecurityDescriptorW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(security_descriptor) || !is_valid_guest_mut_ptr(string_sd) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Emit a minimal valid SDDL string ("D:P") compatible with LocalFree/free.
    const SDDL_MIN: &[u16] = &[b'D' as u16, b':' as u16, b'P' as u16, 0];
    let byte_len = std::mem::size_of_val(SDDL_MIN);
    let out = unsafe { malloc(byte_len) } as *mut u16;
    if out.is_null() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(SDDL_MIN.as_ptr(), out, SDDL_MIN.len());
        *string_sd = out;
        if is_valid_guest_mut_ptr(string_sd_len) {
            *string_sd_len = (SDDL_MIN.len() - 1) as u32;
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_application_user_model_id(
    h_process: *mut c_void,
    length: *mut u32,
    _app_user_model_id: *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetApplicationUserModelId",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() || !is_valid_guest_mut_ptr(length) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe {
        *length = 0;
    }
    APPMODEL_ERROR_NO_PACKAGE as i32
});

win64_abi_fn!(hle_get_package_full_name(
    h_process: *mut c_void,
    length: *mut u32,
    _package_full_name: *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetPackageFullName",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() || !is_valid_guest_mut_ptr(length) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe {
        *length = 0;
    }
    APPMODEL_ERROR_NO_PACKAGE as i32
});

win64_abi_fn!(hle_get_package_family_name(
    h_process: *mut c_void,
    length: *mut u32,
    _package_family_name: *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetPackageFamilyName",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() || !is_valid_guest_mut_ptr(length) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe {
        *length = 0;
    }
    APPMODEL_ERROR_NO_PACKAGE as i32
});

win64_abi_fn!(hle_sh_create_stream_on_file_w(
    psz_file: *const u16,
    grf_mode: u32,
    pp_stm: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(
        SHLWAPI_DLL,
        "SHCreateStreamOnFileW",
        HleCallDisposition::Handled,
    );
    unsafe { super::human_cpp_batch7::create_file_stream_on_path_w(psz_file, grf_mode, false, pp_stm) }
});

win64_abi_fn!(hle_get_object_a(
    _h_obj: *mut c_void,
    _cb_buffer: i32,
    _lpv_object: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(GDI32_DLL, "GetObjectA", HleCallDisposition::Handled);
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_draw_text_a(
    hdc: *mut c_void,
    lpch_text: *const u8,
    cch_text: i32,
    lprc: *mut RectA,
    format: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch23_ext;
    st.record_call(USER32_DLL, "DrawTextA", HleCallDisposition::Handled);
    if hdc.is_null() || !is_valid_guest_ptr(lpch_text) || !is_valid_guest_mut_ptr(lprc) {
        return 0;
    }
    let mut byte_len = 0usize;
    if cch_text < 0 {
        while byte_len < 65_536 {
            if unsafe { *lpch_text.add(byte_len) } == 0 {
                break;
            }
            byte_len += 1;
        }
    } else {
        byte_len = cch_text as usize;
    }
    let text = unsafe { std::slice::from_raw_parts(lpch_text, byte_len) };
    let text_str = String::from_utf8_lossy(text);
    let lines = text.iter().filter(|&&b| b == b'\n').count() as i32 + 1;
    let height = lines.saturating_mul(DEFAULT_TEXT_LINE_HEIGHT);
    if (format & DT_CALCRECT) != 0 {
        let max_cols = text
            .split(|&b| b == b'\n')
            .map(|line| line.len() as i32)
            .max()
            .unwrap_or(0);
        unsafe {
            (*lprc).right = (*lprc).left.saturating_add(max_cols.saturating_mul(8));
            (*lprc).bottom = (*lprc).top.saturating_add(height);
        }
    } else {
        let r = unsafe { ptr::read_unaligned(lprc) };
        let (fg, bg, bk_opaque) = super::godot_batch4::lookup_dc_text_attrs(hdc as usize);
        let _ = super::gdi_raster::draw_text_in_rect(
            super::gdi_framebuffer::GdiFramebufferStore::global(),
            hdc as usize,
            &text_str,
            r.left,
            r.top,
            r.right,
            r.bottom,
            format,
            fg,
            bg,
            bk_opaque,
        );
    }
    height
});

/// Classifies whether `(canonical_dll, sym_name)` is handled by `cli_batch23_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match canonical_dll {
        UCRTBASE_DLL | MSVCRT_DLL => match sym_name {
            "llabs" => hle_llabs as *const () as usize,
            "qsort_s" => hle_qsort_s as *const () as usize,
            "_rotl" => hle_rotl as *const () as usize,
            "_rotr" => hle_rotr as *const () as usize,
            "_byteswap_uint64" => hle_byteswap_uint64 as *const () as usize,
            "_wcsdup" => hle_wcsdup as *const () as usize,
            "_ftime64" => hle_ftime64 as *const () as usize,
            "_invoke_watson" => hle_invoke_watson as *const () as usize,
            "_dtest" => hle_dtest as *const () as usize,
            "_fdtest" => hle_fdtest as *const () as usize,
            _ => return None,
        },
        ADVAPI32_DLL => match sym_name {
            "SetNamedSecurityInfoW" => hle_set_named_security_info_w as *const () as usize,
            "ConvertSecurityDescriptorToStringSecurityDescriptorW" => {
                hle_convert_sd_to_string_sd_w as *const () as usize
            }
            _ => return None,
        },
        KERNEL32_DLL | KERNELBASE_DLL => match sym_name {
            "GetApplicationUserModelId" => hle_get_application_user_model_id as *const () as usize,
            "GetPackageFullName" => hle_get_package_full_name as *const () as usize,
            "GetPackageFamilyName" => hle_get_package_family_name as *const () as usize,
            _ => return None,
        },
        SHLWAPI_DLL => match sym_name {
            "SHCreateStreamOnFileW" => hle_sh_create_stream_on_file_w as *const () as usize,
            _ => return None,
        },
        GDI32_DLL => match sym_name {
            "GetObjectA" => hle_get_object_a as *const () as usize,
            _ => return None,
        },
        USER32_DLL => match sym_name {
            "DrawTextA" => hle_draw_text_a as *const () as usize,
            _ => return None,
        },
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn free(ptr: *mut c_void);
    }

    struct DetachGuard;
    impl Drop for DetachGuard {
        fn drop(&mut self) {
            let os = default_os_ext();
            os.cli_batch23_ext.reset();
            os.cli_batch23_ext.detach_runtime_hooks();
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn cmp_i32_desc(
        _ctx: *mut c_void,
        a: *const c_void,
        b: *const c_void,
    ) -> i32 {
        let av = *a.cast::<i32>();
        let bv = *b.cast::<i32>();
        bv.cmp(&av) as i32
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn cmp_i32_desc(
        _ctx: *mut c_void,
        a: *const c_void,
        b: *const c_void,
    ) -> i32 {
        let av = *a.cast::<i32>();
        let bv = *b.cast::<i32>();
        bv.cmp(&av) as i32
    }

    #[test]
    fn batch23_crt_math_time_wcsdup_and_qsort_s() {
        let _lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = DetachGuard;

        unsafe {
            assert_eq!(hle_llabs(-42), 42);
            assert_eq!(hle_llabs(42), 42);
            assert_eq!(hle_rotl(0x8000_0001, 1), 0x0000_0003);
            assert_eq!(hle_rotr(0x0000_0003, 1), 0x8000_0001);
            assert_eq!(
                hle_byteswap_uint64(0x0102_0304_0506_0708),
                0x0807_0605_0403_0201
            );

            assert_eq!(hle_dtest(&0.0), FP_ZERO);
            assert_eq!(hle_dtest(&1.5), FP_NORMAL);
            assert_eq!(hle_dtest(&f64::INFINITY), FP_INFINITE);
            assert_eq!(hle_dtest(&f64::NAN), FP_NAN);
            let sub = f64::from_bits(1);
            assert_eq!(hle_dtest(&sub), FP_SUBNORMAL);

            assert_eq!(hle_fdtest(ptr::null()), FP_NAN);
            assert_eq!(hle_fdtest(&0.0f32), FP_ZERO);
            assert_eq!(hle_fdtest(&-0.0f32), FP_ZERO);
            assert_eq!(hle_fdtest(&1.5f32), FP_NORMAL);
            assert_eq!(hle_fdtest(&f32::INFINITY), FP_INFINITE);
            assert_eq!(hle_fdtest(&f32::NEG_INFINITY), FP_INFINITE);
            assert_eq!(hle_fdtest(&f32::NAN), FP_NAN);
            let fsub = f32::from_bits(1);
            assert_eq!(hle_fdtest(&fsub), FP_SUBNORMAL);

            let mut tb = Timeb64::default();
            hle_ftime64(&mut tb);
            assert!(tb.time > 1_600_000_000);
            assert!(tb.millitm < 1000);

            let src: [u16; 4] = [b'H' as u16, b'i' as u16, b'!' as u16, 0];
            let dup = hle_wcsdup(src.as_ptr());
            assert!(!dup.is_null());
            let out = std::slice::from_raw_parts(dup, 4);
            assert_eq!(out, &src);
            free(dup.cast());

            let mut nums = [3i32, 1, 4, 1, 5, 9];
            hle_qsort_s(
                nums.as_mut_ptr().cast(),
                nums.len(),
                std::mem::size_of::<i32>(),
                Some(cmp_i32_desc),
                ptr::null_mut(),
            );
            assert_eq!(nums, [9, 5, 4, 3, 1, 1]);
        }
    }

    #[test]
    fn batch23_security_appmodel_shell_gdi_user32_and_lookup() {
        let _lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = DetachGuard;

        unsafe {
            let mut path = [b'C' as u16, b':' as u16, 0];
            assert_eq!(
                hle_set_named_security_info_w(
                    path.as_mut_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_SUCCESS
            );

            let sd_dummy = [0u8; 20];
            let mut sddl: *mut u16 = ptr::null_mut();
            let mut sddl_len = 0u32;
            assert_eq!(
                hle_convert_sd_to_string_sd_w(
                    sd_dummy.as_ptr().cast(),
                    1,
                    4,
                    &mut sddl,
                    &mut sddl_len,
                ),
                1
            );
            assert!(!sddl.is_null());
            assert_eq!(sddl_len, 3);
            free(sddl.cast());

            let mut len = 99u32;
            let fake_proc = 1usize as *mut c_void;
            assert_eq!(
                hle_get_application_user_model_id(fake_proc, &mut len, ptr::null_mut()),
                APPMODEL_ERROR_NO_PACKAGE as i32
            );
            assert_eq!(len, 0);
            len = 99;
            assert_eq!(
                hle_get_package_full_name(fake_proc, &mut len, ptr::null_mut()),
                APPMODEL_ERROR_NO_PACKAGE as i32
            );
            len = 99;
            assert_eq!(
                hle_get_package_family_name(fake_proc, &mut len, ptr::null_mut()),
                APPMODEL_ERROR_NO_PACKAGE as i32
            );

            let mut stm: *mut c_void = 1usize as *mut c_void;
            assert!(hle_sh_create_stream_on_file_w(path.as_ptr(), 0, &mut stm) < 0);
            assert!(stm.is_null());

            assert_eq!(hle_get_object_a(ptr::null_mut(), 0, ptr::null_mut()), 0);

            let mut rc = RectA {
                left: 10,
                top: 20,
                right: 10,
                bottom: 20,
            };
            let h = hle_draw_text_a(
                1usize as *mut c_void,
                c"hello\nworld".as_ptr().cast(),
                -1,
                &mut rc,
                DT_CALCRECT,
            );
            assert_eq!(h, 32);
            assert_eq!(rc.bottom, 52);
            assert_eq!(rc.right, 50);
        }

        for (dll, sym) in [
            (UCRTBASE_DLL, "llabs"),
            (UCRTBASE_DLL, "qsort_s"),
            (UCRTBASE_DLL, "_rotl"),
            (UCRTBASE_DLL, "_rotr"),
            (UCRTBASE_DLL, "_byteswap_uint64"),
            (UCRTBASE_DLL, "_wcsdup"),
            (UCRTBASE_DLL, "_ftime64"),
            (UCRTBASE_DLL, "_invoke_watson"),
            (UCRTBASE_DLL, "_dtest"),
            (UCRTBASE_DLL, "_fdtest"),
            (MSVCRT_DLL, "_fdtest"),
            (MSVCRT_DLL, "llabs"),
            (ADVAPI32_DLL, "SetNamedSecurityInfoW"),
            (
                ADVAPI32_DLL,
                "ConvertSecurityDescriptorToStringSecurityDescriptorW",
            ),
            (KERNEL32_DLL, "GetApplicationUserModelId"),
            (KERNEL32_DLL, "GetPackageFullName"),
            (KERNEL32_DLL, "GetPackageFamilyName"),
            (SHLWAPI_DLL, "SHCreateStreamOnFileW"),
            (GDI32_DLL, "GetObjectA"),
            (USER32_DLL, "DrawTextA"),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify_export for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup_export for {dll}!{sym}"
            );
        }
    }
}
