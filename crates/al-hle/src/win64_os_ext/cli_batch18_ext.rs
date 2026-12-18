//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch18_ext`):
//! closes missing Win64 exports discovered during CLI Batch 18
//! (`psapi.dll!EnumProcessModules`, `user32.dll!FindWindowW`, and
//! `ucrtbase.dll` / `msvcrt.dll` / `api-ms-win-crt-stdio-l1-1-0.dll`
//! `__stdio_common_vfwprintf`).
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::bgfx_wgpu_100::hle_k32_enum_process_modules;
use super::cli_batch8_ext::hle_crt_stdio_common_vswprintf;
use super::ucrt_cli_ext::hle_crt_stdio_common_vfprintf;
use super::{default_os_ext, ERROR_SUCCESS};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const PSAPI_DLL: &str = "psapi.dll";
const USER32_DLL: &str = "user32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const API_MS_CRT_STDIO_DLL: &str = "api-ms-win-crt-stdio-l1-1-0.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EINVAL: i32 = 22;
const EIO: i32 = 5;
const UCRT_INTERNAL_PRINTF_LEGACY_WIDE_SPECIFIERS: u64 = 0x02;
const INITIAL_WPRINTF_UNITS: usize = 512;
const MAX_WPRINTF_UNITS: usize = 65_536;

macro_rules! cli18_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch18_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch18_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

/// Sandboxed pure-Rust state for `cli_batch18_ext`.
#[derive(Debug)]
pub struct CliBatch18State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    last_errno: AtomicI32,
}

impl Default for CliBatch18State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch18State {
    /// Creates an isolated state instance for `cli_batch18_ext`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            last_errno: AtomicI32::new(0),
        }
    }

    pub(super) fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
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
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets per-session state between guest executions.
    pub fn reset(&self) {
        self.last_error_fallback.store(0, Ordering::Release);
        self.last_errno.store(0, Ordering::Release);
    }

    /// Returns the most recent errno recorded by `cli_batch18_ext`.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.last_errno.load(Ordering::Acquire)
    }

    /// Returns the most recent Win32 last-error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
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

    fn set_errno(&self, err: i32) {
        self.last_errno.store(err, Ordering::Release);
    }
}

cli18_abi_fn!(pub hle_enum_process_modules(
    h_process: *mut c_void,
    lph_module: *mut *mut c_void,
    cb: u32,
    lpcb_needed: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch18_ext;
    st.record_call(PSAPI_DLL, "EnumProcessModules", HleCallDisposition::Handled);
    unsafe { hle_k32_enum_process_modules(h_process, lph_module, cb, lpcb_needed) }
});

cli18_abi_fn!(pub hle_find_window_w(
    _lp_class_name: *const u16,
    _lp_window_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch18_ext;
    st.record_call(USER32_DLL, "FindWindowW", HleCallDisposition::Handled);
    // Matching Win32 behavior when no matching top-level window exists (and cli_batch9_ext::FindWindowA).
    st.set_last_error(ERROR_SUCCESS);
    ptr::null_mut()
});

cli18_abi_fn!(pub hle_crt_stdio_common_vfwprintf(
    options: u64,
    stream: *mut c_void,
    format: *const u16,
    locale: *mut c_void,
    arg_list: *const u64,
) -> i32 {
    let st = &default_os_ext().cli_batch18_ext;
    st.record_call(
        UCRTBASE_DLL,
        "__stdio_common_vfwprintf",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(stream) || !is_valid_guest_ptr(format) {
        st.set_errno(EINVAL);
        return -1;
    }

    let mut wide_buf = vec![0u16; INITIAL_WPRINTF_UNITS];
    let mut written = unsafe {
        hle_crt_stdio_common_vswprintf(
            options | UCRT_INTERNAL_PRINTF_LEGACY_WIDE_SPECIFIERS,
            wide_buf.as_mut_ptr(),
            wide_buf.len(),
            format,
            locale,
            arg_list,
        )
    };
    if written < 0 {
        st.set_errno(EINVAL);
        return -1;
    }
    let needed = (written as usize).min(MAX_WPRINTF_UNITS);
    if needed >= wide_buf.len() {
        wide_buf.resize(needed.saturating_add(1), 0);
        written = unsafe {
            hle_crt_stdio_common_vswprintf(
                options | UCRT_INTERNAL_PRINTF_LEGACY_WIDE_SPECIFIERS,
                wide_buf.as_mut_ptr(),
                wide_buf.len(),
                format,
                locale,
                arg_list,
            )
        };
        if written < 0 {
            st.set_errno(EINVAL);
            return -1;
        }
    }

    let count = (written as usize).min(wide_buf.len().saturating_sub(1));
    let mut utf8_bytes = String::from_utf16_lossy(&wide_buf[..count]).into_bytes();
    utf8_bytes.retain(|&b| b != 0);
    utf8_bytes.push(0);

    let fmt_s = b"%s\0";
    let va_args: [u64; 1] = [utf8_bytes.as_ptr() as usize as u64];
    let rc = unsafe {
        hle_crt_stdio_common_vfprintf(0, stream, fmt_s.as_ptr(), locale, va_args.as_ptr())
    };
    if rc < 0 {
        st.set_errno(EIO);
        return -1;
    }
    st.set_errno(0);
    count as i32
});

/// Classifies `cli_batch18_ext` exports for static PE64 import auditing.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (PSAPI_DLL, "EnumProcessModules")
        | (USER32_DLL, "FindWindowW")
        | (UCRTBASE_DLL | MSVCRT_DLL | API_MS_CRT_STDIO_DLL, "__stdio_common_vfwprintf") => {
            Some(ImportResolution::HleImplemented)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer for `cli_batch18_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (PSAPI_DLL, "EnumProcessModules") => hle_enum_process_modules as *const () as usize,
        (USER32_DLL, "FindWindowW") => hle_find_window_w as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL | API_MS_CRT_STDIO_DLL, "__stdio_common_vfwprintf") => {
            hle_crt_stdio_common_vfwprintf as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lock_global_os_ext_for_test;

    #[test]
    fn cli_batch18_exports_classify_and_resolve() {
        for (dll, sym) in [
            ("psapi.dll", "EnumProcessModules"),
            ("user32.dll", "FindWindowW"),
            ("ucrtbase.dll", "__stdio_common_vfwprintf"),
            ("msvcrt.dll", "__stdio_common_vfwprintf"),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "__stdio_common_vfwprintf",
            ),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented)
            );
            assert!(lookup_export(dll, sym).is_some());
        }
        assert!(lookup_export("psapi.dll", "__nonexistent_cli18__").is_none());
    }

    #[test]
    fn cli_batch18_find_window_w_and_enum_process_modules() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch18_ext.reset();

        let class_w: Vec<u16> = "Pageant\0".encode_utf16().collect();
        let hwnd = unsafe { hle_find_window_w(class_w.as_ptr(), class_w.as_ptr()) };
        assert!(hwnd.is_null());
        assert_eq!(os.cli_batch18_ext.last_error(), ERROR_SUCCESS);

        // Pseudo-current-process handle (-1isize) should report at least one module slot.
        let mut hmods: [*mut c_void; 4] = [ptr::null_mut(); 4];
        let mut needed: u32 = 0;
        let ok = unsafe {
            hle_enum_process_modules(
                (-1isize) as *mut c_void,
                hmods.as_mut_ptr(),
                std::mem::size_of_val(&hmods) as u32,
                &raw mut needed,
            )
        };
        assert_eq!(ok, 1);
        assert!(needed >= std::mem::size_of::<usize>() as u32);
        assert!(!hmods[0].is_null());

        // Invalid needed pointer fails cleanly.
        let bad = unsafe {
            hle_enum_process_modules(
                (-1isize) as *mut c_void,
                hmods.as_mut_ptr(),
                0,
                ptr::null_mut(),
            )
        };
        assert_eq!(bad, 0);
    }

    #[test]
    fn cli_batch18_vfwprintf_validation_and_roundtrip() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch18_ext.reset();

        let fmt_w: Vec<u16> = "%d\0".encode_utf16().collect();
        let args: [u64; 1] = [42];

        // Null stream returns -1 and records EINVAL.
        let rc_null_stream = unsafe {
            hle_crt_stdio_common_vfwprintf(
                0,
                ptr::null_mut(),
                fmt_w.as_ptr(),
                ptr::null_mut(),
                args.as_ptr(),
            )
        };
        assert_eq!(rc_null_stream, -1);
        assert_eq!(os.cli_batch18_ext.last_errno(), EINVAL);

        // Null format returns -1 and records EINVAL.
        let mut dummy_stream = 0u64;
        let stream_ptr = (&raw mut dummy_stream).cast::<c_void>();
        let rc_null_fmt = unsafe {
            hle_crt_stdio_common_vfwprintf(
                0,
                stream_ptr,
                ptr::null(),
                ptr::null_mut(),
                args.as_ptr(),
            )
        };
        assert_eq!(rc_null_fmt, -1);
        assert_eq!(os.cli_batch18_ext.last_errno(), EINVAL);

        // Valid wide format string roundtrips cleanly (writing UTF-8 to stdout when no hook is attached).
        let empty_w: Vec<u16> = "\0".encode_utf16().collect();
        let rc_empty = unsafe {
            hle_crt_stdio_common_vfwprintf(
                0,
                stream_ptr,
                empty_w.as_ptr(),
                ptr::null_mut(),
                ptr::null(),
            )
        };
        assert_eq!(rc_empty, 0);
        assert_eq!(os.cli_batch18_ext.last_errno(), 0);
    }
}
