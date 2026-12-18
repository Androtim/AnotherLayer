//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch17_ext`):
//! closes missing Win64 UCRT exports discovered while unlocking side-by-side
//! companion DLLs (`libxml2.dll`, `libcurl.dll` for `hurl.exe` and `hurlfmt.exe`)
//! and CLI Batch 17 tools.
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::cli_batch8_ext::{hle_crt_wopen, hle_crt_wstat64i32, CrtStat64i32};
use super::{default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_INVALID_PARAMETER};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const WTSAPI32_DLL: &str = "wtsapi32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EINVAL: i32 = 22;
const ENOENT: i32 = 2;
const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
const SANDBOX_CONSOLE_SESSION_ID: u32 = 1;

macro_rules! cli17_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch17_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch17_ext`).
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

/// Sandboxed pure-Rust state for `cli_batch17_ext`.
#[derive(Debug)]
pub struct CliBatch17State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    last_errno: AtomicI32,
}

impl Default for CliBatch17State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch17State {
    /// Creates an isolated state instance for `cli_batch17_ext`.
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

    /// Returns the most recent errno recorded by `cli_batch17_ext`.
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

cli17_abi_fn!(pub hle_crt_stat64i32(path: *const u8, buffer: *mut CrtStat64i32) -> i32 {
    let st = &default_os_ext().cli_batch17_ext;
    st.record_call(UCRTBASE_DLL, "_stat64i32", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(path) || !is_valid_guest_mut_ptr(buffer) {
        st.set_errno(EINVAL);
        return -1;
    }
    let Some(path_str) = (unsafe { read_cstr_bounded(path, 4096) }).filter(|s| !s.is_empty()) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let mut wide: Vec<u16> = path_str.encode_utf16().collect();
    wide.push(0);
    let rc = unsafe { hle_crt_wstat64i32(wide.as_ptr(), buffer) };
    if rc == 0 {
        st.set_errno(0);
    } else {
        st.set_errno(ENOENT);
    }
    rc
});

cli17_abi_fn!(pub hle_crt_wsopen_s(
    pfh: *mut i32,
    filename: *const u16,
    oflag: i32,
    _shflag: i32,
    pmode: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch17_ext;
    st.record_call(UCRTBASE_DLL, "_wsopen_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pfh) {
        st.set_errno(EINVAL);
        return EINVAL;
    }
    if !is_valid_guest_ptr(filename) {
        unsafe { ptr::write_unaligned(pfh, -1) };
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let Some(_name) = (unsafe { read_wstr_bounded(filename, 4096) }).filter(|s| !s.is_empty()) else {
        unsafe { ptr::write_unaligned(pfh, -1) };
        st.set_errno(EINVAL);
        return EINVAL;
    };
    let fd = unsafe { hle_crt_wopen(filename, oflag, pmode) };
    if fd >= 0 {
        unsafe { ptr::write_unaligned(pfh, fd) };
        st.set_errno(0);
        0
    } else {
        unsafe { ptr::write_unaligned(pfh, -1) };
        st.set_errno(ENOENT);
        ENOENT
    }
});

cli17_abi_fn!(pub hle_wts_get_active_console_session_id() -> u32 {
    let st = &default_os_ext().cli_batch17_ext;
    st.record_call(
        KERNEL32_DLL,
        "WTSGetActiveConsoleSessionId",
        HleCallDisposition::Handled,
    );
    st.set_last_error(0);
    SANDBOX_CONSOLE_SESSION_ID
});

cli17_abi_fn!(pub hle_wts_query_user_token(
    session_id: u32,
    ph_token: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch17_ext;
    st.record_call(
        WTSAPI32_DLL,
        "WTSQueryUserToken",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ph_token) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(ph_token, ptr::null_mut()) };
    let _ = session_id;
    st.set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

cli17_abi_fn!(pub hle_create_process_as_user_w(
    _h_token: *mut c_void,
    _lp_application_name: *const u16,
    _lp_command_line: *mut u16,
    _lp_process_attributes: *mut c_void,
    _lp_thread_attributes: *mut c_void,
    _b_inherit_handles: i32,
    _dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    _lp_current_directory: *const u16,
    _lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch17_ext;
    st.record_call(
        ADVAPI32_DLL,
        "CreateProcessAsUserW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_process_information) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Zero PROCESS_INFORMATION (24 bytes on Win64) and refuse privilege-switched spawn.
    unsafe { ptr::write_bytes(lp_process_information.cast::<u8>(), 0, 24) };
    st.set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

cli17_abi_fn!(pub hle_crt_abs(n: i32) -> i32 {
    let st = &default_os_ext().cli_batch17_ext;
    st.record_call(UCRTBASE_DLL, "abs", HleCallDisposition::Handled);
    n.wrapping_abs()
});

/// Classifies `cli_batch17_ext` exports for static PE64 import auditing.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_stat64i32" | "_wsopen_s" | "abs")
        | (KERNEL32_DLL | "kernelbase.dll", "WTSGetActiveConsoleSessionId")
        | (ADVAPI32_DLL, "CreateProcessAsUserW")
        | (WTSAPI32_DLL, "WTSQueryUserToken") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer for `cli_batch17_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_stat64i32") => hle_crt_stat64i32 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wsopen_s") => hle_crt_wsopen_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "abs") => hle_crt_abs as *const () as usize,
        (KERNEL32_DLL | "kernelbase.dll", "WTSGetActiveConsoleSessionId") => {
            hle_wts_get_active_console_session_id as *const () as usize
        }
        (ADVAPI32_DLL, "CreateProcessAsUserW") => {
            hle_create_process_as_user_w as *const () as usize
        }
        (WTSAPI32_DLL, "WTSQueryUserToken") => hle_wts_query_user_token as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::VfsRouter;
    use crate::win64_os_ext::lock_global_os_ext_for_test;
    use std::fs;
    use std::sync::atomic::AtomicU64;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("al_cli17_{label}_{}_{nanos}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn cli_batch17_exports_classify_and_resolve() {
        for (dll, sym) in [
            ("ucrtbase.dll", "_stat64i32"),
            ("msvcrt.dll", "_stat64i32"),
            ("ucrtbase.dll", "_wsopen_s"),
            ("msvcrt.dll", "_wsopen_s"),
            ("ucrtbase.dll", "abs"),
            ("msvcrt.dll", "abs"),
            ("kernel32.dll", "WTSGetActiveConsoleSessionId"),
            ("advapi32.dll", "CreateProcessAsUserW"),
            ("wtsapi32.dll", "WTSQueryUserToken"),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented)
            );
            assert!(lookup_export(dll, sym).is_some());
        }
        assert!(lookup_export("ucrtbase.dll", "__nonexistent_cli17__").is_none());
    }

    #[test]
    fn cli_batch17_wts_and_abs_roundtrip() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch17_ext.reset();

        assert_eq!(
            unsafe { hle_wts_get_active_console_session_id() },
            SANDBOX_CONSOLE_SESSION_ID
        );
        assert_eq!(os.cli_batch17_ext.last_error(), 0);

        let mut token: *mut c_void = 0x1234 as *mut c_void;
        assert_eq!(unsafe { hle_wts_query_user_token(1, &raw mut token) }, 0);
        assert!(token.is_null());
        assert_eq!(os.cli_batch17_ext.last_error(), ERROR_PRIVILEGE_NOT_HELD);

        assert_eq!(unsafe { hle_wts_query_user_token(1, ptr::null_mut()) }, 0);
        assert_eq!(os.cli_batch17_ext.last_error(), ERROR_INVALID_PARAMETER);

        let mut proc_info = [0xAAu8; 24];
        assert_eq!(
            unsafe {
                hle_create_process_as_user_w(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    proc_info.as_mut_ptr().cast(),
                )
            },
            0
        );
        assert_eq!(proc_info, [0u8; 24]);
        assert_eq!(os.cli_batch17_ext.last_error(), ERROR_PRIVILEGE_NOT_HELD);

        assert_eq!(unsafe { hle_crt_abs(-42) }, 42);
        assert_eq!(unsafe { hle_crt_abs(7) }, 7);
        assert_eq!(unsafe { hle_crt_abs(i32::MIN) }, i32::MIN);
    }

    #[test]
    fn cli_batch17_stat64i32_and_wsopen_s_roundtrip() {
        let _guard = lock_global_os_ext_for_test();
        struct DetachGuard;
        impl Drop for DetachGuard {
            fn drop(&mut self) {
                default_os_ext().detach_runtime_hooks();
            }
        }
        let _detach_guard = DetachGuard;
        let os = default_os_ext();
        os.cli_batch17_ext.reset();
        os.cli_batch8_ext.reset();

        let dir = unique_temp_dir("stat_wsopen");
        let sample = dir.join("sample.txt");
        fs::write(&sample, b"hello-cli17").expect("write sample");

        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(1))));
        vfs.mount_root("T:\\", &dir).expect("register T:");
        os.attach_vfs(vfs);

        let guest_c = b"T:\\sample.txt\0";
        let mut st_buf = CrtStat64i32::default();
        let rc = unsafe { hle_crt_stat64i32(guest_c.as_ptr(), &raw mut st_buf) };
        assert_eq!(rc, 0);
        assert_eq!(st_buf.st_size, 11);
        assert_eq!(os.cli_batch17_ext.last_errno(), 0);

        let mut wide: Vec<u16> = "T:\\sample.txt".encode_utf16().collect();
        wide.push(0);
        let mut fh: i32 = -1;
        let sopen_rc = unsafe { hle_crt_wsopen_s(&raw mut fh, wide.as_ptr(), 0, 0x40, 0) };
        assert_eq!(sopen_rc, 0);
        assert!(fh >= 0);

        // Reset cli_batch8_ext state so standalone file handles are released cleanly.
        os.cli_batch8_ext.reset();

        // Invalid pointer handling.
        let bad_stat = unsafe { hle_crt_stat64i32(ptr::null(), &raw mut st_buf) };
        assert_eq!(bad_stat, -1);
        assert_eq!(os.cli_batch17_ext.last_errno(), EINVAL);

        let mut fh_err: i32 = 99;
        let bad_sopen = unsafe { hle_crt_wsopen_s(&raw mut fh_err, ptr::null(), 0, 0x40, 0) };
        assert_eq!(bad_sopen, EINVAL);
        assert_eq!(fh_err, -1);

        let missing_w: Vec<u16> = "T:\\does_not_exist.txt\0".encode_utf16().collect();
        let miss_rc = unsafe { hle_crt_wsopen_s(&raw mut fh_err, missing_w.as_ptr(), 0, 0x40, 0) };
        assert_eq!(miss_rc, ENOENT);
        assert_eq!(fh_err, -1);

        let _ = fs::remove_dir_all(&dir);
    }
}
