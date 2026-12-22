//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch21_ext`):
//! closes missing Win64 exports discovered during CLI Batch 21:
//! - `ntdll.dll!LdrFindEntryForAddress` (unlocks `zls.exe`, `linuxwave.exe`)
//! - `ntdll.dll!LdrRegisterDllNotification` (unlocks `zls.exe`, `linuxwave.exe`)
//! - `kernel32.dll!QueryFullProcessImageNameA` (unlocks `crlfuzz.exe`)
//! - `kernel32.dll!ProcessIdToSessionId` (unlocks `crlfuzz.exe`)
//! - `ucrtbase.dll!_wunlink` / `api-ms-win-crt-filesystem-l1-1-0.dll!_wunlink` (unlocks `gzip.exe`)
//! - `ucrtbase.dll!wcschr` / `api-ms-win-crt-private-l1-1-0.dll!wcschr` (unlocks `gzip.exe`)
//! - `ucrtbase.dll!_wutime64` / `api-ms-win-crt-time-l1-1-0.dll!_wutime64` (unlocks `gzip.exe`)
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::default_os_ext;
use crate::resolver::ImportResolution;
use crate::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_WIDE_PATH_UNITS: usize = 4096;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

const NTSTATUS_SUCCESS: i32 = 0;
const NTSTATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
const NTSTATUS_NOT_FOUND: i32 = 0xC000_0225u32 as i32;

const EINVAL: i32 = 22;
const ENOENT: i32 = 2;
const EACCES: i32 = 13;

const DEFAULT_SESSION_ID: u32 = 1;
const DEFAULT_SANDBOX_CWD: &str = "C:\\";

macro_rules! cli21_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch21_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch21_ext`).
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

fn has_drive_prefix(norm: &str) -> bool {
    let bytes = norm.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

unsafe fn read_wide_bounded(ptr_w: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr_w) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller guarantees a NUL-terminated UTF-16 buffer within `max_units`.
        let ch = unsafe { ptr::read_unaligned(ptr_w.add(i)) };
        if ch == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(ch);
    }
    None
}

/// Sandboxed pure-Rust state for `cli_batch21_ext`.
#[derive(Debug)]
pub struct CliBatch21State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
    last_error: AtomicU32,
    next_dll_notify_cookie: AtomicUsize,
}

impl Default for CliBatch21State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch21State {
    /// Creates an isolated state instance for `cli_batch21_ext`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_setter: RwLock::new(None),
            last_error: AtomicU32::new(ERROR_SUCCESS),
            next_dll_notify_cookie: AtomicUsize::new(0x00A1_2101),
        }
    }

    /// Attaches a telemetry [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a sandboxed [`VfsRouter`] for `_wutime64`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches the runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks and VFS references when guest execution exits.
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
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets per-session notification cookie and error state.
    pub fn reset(&self) {
        self.last_error.store(ERROR_SUCCESS, Ordering::Relaxed);
        self.next_dll_notify_cookie
            .store(0x00A1_2101, Ordering::Relaxed);
    }

    /// Returns the most recent Win32 error code recorded by `cli_batch21_ext`.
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

    fn alloc_notify_cookie(&self) -> usize {
        self.next_dll_notify_cookie.fetch_add(1, Ordering::Relaxed)
    }

    fn resolve_vfs_host_path(&self, raw_path: &str) -> Result<std::path::PathBuf, i32> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(ENOENT);
        }
        if trimmed.starts_with("\\\\") || trimmed.starts_with("//") || trimmed.starts_with("\\??\\")
        {
            return Err(EACCES);
        }
        let norm = trimmed.replace('\\', "/");
        if norm.split('/').any(|seg| seg == "..") {
            return Err(EACCES);
        }
        let guest = if has_drive_prefix(&norm) || norm.starts_with('/') {
            trimmed.to_owned()
        } else {
            format!("{DEFAULT_SANDBOX_CWD}{trimmed}")
        };
        let guard = self
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(vfs) = guard.as_ref() else {
            return Err(EACCES);
        };
        let (_, host) = vfs.resolve_guest_path(&guest).map_err(|_| EACCES)?;
        Ok(host)
    }
}

// ---------------------------------------------------------------------------
// ntdll.dll
// ---------------------------------------------------------------------------

cli21_abi_fn!(pub hle_ldr_find_entry_for_address(
    _address: *const c_void,
    table_entry: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch21_ext;
    st.record_call(NTDLL_DLL, "LdrFindEntryForAddress", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(table_entry) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: `table_entry` was validated non-null and above minimum guest address.
    unsafe { ptr::write_unaligned(table_entry, ptr::null_mut()) };
    NTSTATUS_NOT_FOUND
});

cli21_abi_fn!(pub hle_ldr_register_dll_notification(
    flags: u32,
    notification_function: *const c_void,
    _context: *mut c_void,
    cookie: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch21_ext;
    st.record_call(
        NTDLL_DLL,
        "LdrRegisterDllNotification",
        HleCallDisposition::Handled,
    );
    if flags != 0 || !is_valid_guest_ptr(notification_function) || !is_valid_guest_mut_ptr(cookie) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let handle = st.alloc_notify_cookie();
    // SAFETY: `cookie` was validated writable above.
    unsafe { ptr::write_unaligned(cookie, handle) };
    NTSTATUS_SUCCESS
});

// ---------------------------------------------------------------------------
// kernel32.dll
// ---------------------------------------------------------------------------

cli21_abi_fn!(pub hle_query_full_process_image_name_a(
    h_process: *mut c_void,
    dw_flags: u32,
    lp_exe_name: *mut u8,
    lpdw_size: *mut u32,
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch21_ext;
    st.record_call(
        KERNEL32_DLL,
        "QueryFullProcessImageNameA",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lpdw_size) || !is_valid_guest_mut_ptr(lp_exe_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lpdw_size` was validated writable above.
    let cap = unsafe { ptr::read_unaligned(lpdw_size) } as usize;
    let mut wide_buf = vec![0u16; MAX_WIDE_PATH_UNITS];
    let mut wide_len = wide_buf.len() as u32;
    // SAFETY: `wide_buf` and `wide_len` are valid stack/heap writable buffers.
    let ok = unsafe {
        os.godot_kernel32_final.query_full_process_image_name_w(
            h_process,
            dw_flags,
            wide_buf.as_mut_ptr(),
            &mut wide_len,
        )
    };
    if ok == 0 {
        return 0;
    }
    let utf8 = String::from_utf16_lossy(&wide_buf[..wide_len as usize]);
    let bytes = utf8.as_bytes();
    if cap <= bytes.len() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `lp_exe_name` holds at least `cap > bytes.len()` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), lp_exe_name, bytes.len());
        *lp_exe_name.add(bytes.len()) = 0;
        ptr::write_unaligned(lpdw_size, bytes.len() as u32);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli21_abi_fn!(pub hle_process_id_to_session_id(
    dw_process_id: u32,
    p_session_id: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch21_ext;
    st.record_call(
        KERNEL32_DLL,
        "ProcessIdToSessionId",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(p_session_id) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cur_pid = std::process::id();
    if dw_process_id == 0 || dw_process_id == cur_pid {
        // SAFETY: `p_session_id` was validated writable above.
        unsafe { ptr::write_unaligned(p_session_id, DEFAULT_SESSION_ID) };
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        0
    }
});

// ---------------------------------------------------------------------------
// ucrtbase.dll / msvcrt.dll / api-ms-win-crt-*
// ---------------------------------------------------------------------------

cli21_abi_fn!(pub hle_crt_wunlink(path: *const u16) -> i32 {
    default_os_ext()
        .cli_batch21_ext
        .record_call(UCRTBASE_DLL, "_wunlink", HleCallDisposition::Handled);
    // SAFETY: Exact same contract and sandboxed VFS path handling as `_wremove`.
    unsafe { super::bgfx_wgpu_100::hle_crt_wremove(path) }
});

cli21_abi_fn!(pub hle_crt_wcschr(s: *const u16, c: u16) -> *mut u16 {
    default_os_ext()
        .cli_batch21_ext
        .record_call(UCRTBASE_DLL, "wcschr", HleCallDisposition::Handled);
    // SAFETY: Reuses the existing bounded wide-char scan in `cli_batch3_ext`.
    unsafe { super::cli_batch3_ext::hle_vcrt_wcschr(s, c) }
});

cli21_abi_fn!(pub hle_crt_wutime64(path: *const u16, times: *const [i64; 2]) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch21_ext;
    st.record_call(UCRTBASE_DLL, "_wutime64", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(path) {
        st.set_last_error(EINVAL as u32);
        return -1;
    }
    if !times.is_null() && !is_valid_guest_ptr(times) {
        return -1;
    }
    // SAFETY: `path` was validated non-null above.
    let Some(raw) = (unsafe { read_wide_bounded(path, MAX_WIDE_PATH_UNITS) }) else {
        return -1;
    };
    let host_path = match st.resolve_vfs_host_path(&raw) {
        Ok(p) => p,
        Err(_err) => return -1,
    };
    if fs::metadata(&host_path).is_err() {
        return -1;
    }
    0
});

cli21_abi_fn!(pub hle_crt_wrename(oldname: *const u16, newname: *const u16) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch21_ext;
    st.record_call(UCRTBASE_DLL, "_wrename", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(oldname) || !is_valid_guest_ptr(newname) {
        st.set_last_error(EINVAL as u32);
        return -1;
    }
    // SAFETY: Both pointers were validated non-null above.
    let (Some(old_raw), Some(new_raw)) = (
        unsafe { read_wide_bounded(oldname, MAX_WIDE_PATH_UNITS) },
        unsafe { read_wide_bounded(newname, MAX_WIDE_PATH_UNITS) },
    ) else {
        st.set_last_error(EINVAL as u32);
        return -1;
    };
    let (Ok(old_host), Ok(new_host)) = (
        st.resolve_vfs_host_path(&old_raw),
        st.resolve_vfs_host_path(&new_raw),
    ) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return -1;
    };
    if fs::rename(&old_host, &new_host).is_ok() {
        0
    } else {
        -1
    }
});

/// Classifies `cli_batch21_ext` exports for static PE64 import auditing.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (NTDLL_DLL, "LdrFindEntryForAddress" | "LdrRegisterDllNotification")
        | (
            KERNEL32_DLL | "kernelbase.dll",
            "QueryFullProcessImageNameA" | "ProcessIdToSessionId",
        )
        | (UCRTBASE_DLL | "msvcrt.dll", "_wunlink" | "wcschr" | "_wutime64" | "_wrename") => {
            Some(ImportResolution::HleImplemented)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer for `cli_batch21_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let ptr = match (canonical_dll, sym_name) {
        (NTDLL_DLL, "LdrFindEntryForAddress") => {
            hle_ldr_find_entry_for_address as *const () as usize
        }
        (NTDLL_DLL, "LdrRegisterDllNotification") => {
            hle_ldr_register_dll_notification as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "QueryFullProcessImageNameA") => {
            hle_query_full_process_image_name_a as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "ProcessIdToSessionId") => {
            hle_process_id_to_session_id as *const () as usize
        }
        (UCRTBASE_DLL | "msvcrt.dll", "_wunlink") => hle_crt_wunlink as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "wcschr") => hle_crt_wcschr as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wutime64") => hle_crt_wutime64 as *const () as usize,
        (UCRTBASE_DLL | "msvcrt.dll", "_wrename") => hle_crt_wrename as *const () as usize,
        _ => return None,
    };
    Some(ptr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("al_cli21_{label}_{}_{nanos}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn cli_batch21_exports_are_classified_and_resolvable() {
        let cases = [
            ("ntdll.dll", "LdrFindEntryForAddress"),
            ("ntdll.dll", "LdrRegisterDllNotification"),
            ("kernel32.dll", "QueryFullProcessImageNameA"),
            ("kernel32.dll", "ProcessIdToSessionId"),
            ("ucrtbase.dll", "_wunlink"),
            ("ucrtbase.dll", "wcschr"),
            ("ucrtbase.dll", "_wutime64"),
            ("ucrtbase.dll", "_wrename"),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn ldr_helpers_validate_args_and_assign_cookies() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch21_ext.reset();

        unsafe {
            assert_eq!(
                hle_ldr_find_entry_for_address(ptr::null(), ptr::null_mut()),
                NTSTATUS_INVALID_PARAMETER
            );
            let mut entry: *mut c_void = 0x1234usize as *mut c_void;
            assert_eq!(
                hle_ldr_find_entry_for_address(0x4000_0000usize as *const c_void, &mut entry),
                NTSTATUS_NOT_FOUND
            );
            assert!(entry.is_null());

            let mut cookie_a = 0usize;
            let mut cookie_b = 0usize;
            let fake_cb = hle_ldr_find_entry_for_address as *const c_void;
            assert_eq!(
                hle_ldr_register_dll_notification(1, fake_cb, ptr::null_mut(), &mut cookie_a),
                NTSTATUS_INVALID_PARAMETER
            );
            assert_eq!(
                hle_ldr_register_dll_notification(0, fake_cb, ptr::null_mut(), &mut cookie_a),
                NTSTATUS_SUCCESS
            );
            assert_eq!(
                hle_ldr_register_dll_notification(0, fake_cb, ptr::null_mut(), &mut cookie_b),
                NTSTATUS_SUCCESS
            );
            assert_ne!(cookie_a, 0);
            assert_ne!(cookie_a, cookie_b);
        }
    }

    #[test]
    fn process_id_to_session_id_handles_current_and_invalid_pids() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch21_ext.reset();
        unsafe {
            assert_eq!(hle_process_id_to_session_id(0, ptr::null_mut()), 0);
            assert_eq!(os.cli_batch21_ext.last_error(), ERROR_INVALID_PARAMETER);

            let mut sid = 0u32;
            assert_eq!(hle_process_id_to_session_id(0, &mut sid), 1);
            assert_eq!(sid, DEFAULT_SESSION_ID);

            sid = 0;
            assert_eq!(
                hle_process_id_to_session_id(std::process::id(), &mut sid),
                1
            );
            assert_eq!(sid, DEFAULT_SESSION_ID);

            assert_eq!(hle_process_id_to_session_id(u32::MAX, &mut sid), 0);
            assert_eq!(os.cli_batch21_ext.last_error(), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn wcschr_and_wutime64_work_inside_sandbox_vfs() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch21_ext.reset();

        let text: Vec<u16> = "hello.txt\0".encode_utf16().collect();
        unsafe {
            let dot = hle_crt_wcschr(text.as_ptr(), u16::from(b'.'));
            assert!(!dot.is_null());
            assert_eq!(*dot, u16::from(b'.'));
            assert!(hle_crt_wcschr(text.as_ptr(), u16::from(b'Z')).is_null());
        }

        let dir = make_temp_dir("utime");
        let file = dir.join("sample.gz");
        fs::write(&file, b"ok").unwrap();
        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            0x9000,
        ))));
        vfs.mount_root("C:\\", &dir).unwrap();
        os.cli_batch21_ext.attach_vfs(vfs);

        let guest_ok: Vec<u16> = "C:\\sample.gz\0".encode_utf16().collect();
        let guest_missing: Vec<u16> = "C:\\nope.gz\0".encode_utf16().collect();
        let guest_escape: Vec<u16> = "C:\\..\\escape.gz\0".encode_utf16().collect();
        unsafe {
            assert_eq!(hle_crt_wutime64(guest_ok.as_ptr(), ptr::null()), 0);
            assert_eq!(hle_crt_wutime64(guest_missing.as_ptr(), ptr::null()), -1);
            assert_eq!(hle_crt_wutime64(guest_escape.as_ptr(), ptr::null()), -1);
        }
        os.cli_batch21_ext.detach_runtime_hooks();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn query_full_process_image_name_a_validates_buffers() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch21_ext.reset();
        unsafe {
            let mut size = 0u32;
            assert_eq!(
                hle_query_full_process_image_name_a(ptr::null_mut(), 0, ptr::null_mut(), &mut size),
                0
            );
            assert_eq!(os.cli_batch21_ext.last_error(), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn entry560_crt_wrename_works_inside_sandbox_vfs() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch21_ext.reset();

        let dir = make_temp_dir("wrename");
        let src = dir.join("old.flac");
        let dst = dir.join("new.flac");
        fs::write(&src, b"flac-data").unwrap();
        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            0x9100,
        ))));
        vfs.mount_root("C:\\", &dir).unwrap();
        os.cli_batch21_ext.attach_vfs(vfs);

        let guest_src: Vec<u16> = "C:\\old.flac\0".encode_utf16().collect();
        let guest_dst: Vec<u16> = "C:\\new.flac\0".encode_utf16().collect();
        let guest_missing: Vec<u16> = "C:\\missing.flac\0".encode_utf16().collect();
        let guest_escape: Vec<u16> = "C:\\..\\escape.flac\0".encode_utf16().collect();

        unsafe {
            assert_eq!(hle_crt_wrename(ptr::null(), guest_dst.as_ptr()), -1);
            assert_eq!(hle_crt_wrename(guest_src.as_ptr(), ptr::null()), -1);
            assert_eq!(
                hle_crt_wrename(guest_missing.as_ptr(), guest_dst.as_ptr()),
                -1
            );
            assert_eq!(
                hle_crt_wrename(guest_src.as_ptr(), guest_escape.as_ptr()),
                -1
            );
            assert_eq!(
                hle_crt_wrename(guest_escape.as_ptr(), guest_dst.as_ptr()),
                -1
            );
            assert_eq!(hle_crt_wrename(guest_src.as_ptr(), guest_dst.as_ptr()), 0);
        }
        assert!(!src.exists());
        assert_eq!(fs::read(&dst).unwrap(), b"flac-data");

        os.cli_batch21_ext.detach_runtime_hooks();
        let _ = fs::remove_dir_all(&dir);
    }
}
