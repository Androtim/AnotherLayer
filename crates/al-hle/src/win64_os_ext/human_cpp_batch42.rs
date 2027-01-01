//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch42`) for Entry #899
//! (M12 Batch 42 real human-written Win64 app compatibility verification on Linux):
//! - `bazelbuild/bazel` `9.4.0` (`Apache-2.0`, C++ launcher & build system)
//! - `horsicq/XPEViewer` `0.05` (`MIT`, C++/Qt5 Win64 PE viewer)
//!
//! - `kernel32.dll` / `kernelbase.dll` (7):
//!   `CloseThreadpool`, `CloseThreadpoolCleanupGroup`,
//!   `CloseThreadpoolCleanupGroupMembers`, `CreateThreadpool`,
//!   `CreateThreadpoolCleanupGroup`, `SetThreadpoolThreadMaximum`,
//!   `SetThreadpoolThreadMinimum`
//! - `crypt32.dll` (1):
//!   `CryptDecodeObject`
//!
//! Exports implemented here (8 total, zero duplicates with earlier batches).
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-createthreadpool
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-closethreadpool
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-setthreadpoolthreadmaximum
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-setthreadpoolthreadminimum
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-createthreadpoolcleanupgroup
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-closethreadpoolcleanupgroupmembers
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/threadpoolapiset/nf-threadpoolapiset-closethreadpoolcleanupgroup
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-cryptdecodeobject

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{
    cli_batch5_ext, default_os_ext, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const CRYPT32_DLL: &str = "crypt32.dll";

const MAX_THREADPOOLS: usize = 256;
const MAX_CLEANUP_GROUPS: usize = 256;
const THREADPOOL_HANDLE_BASE: usize = 0x4200_0001;
const CLEANUP_GROUP_HANDLE_BASE: usize = 0x4210_0001;
const CRYPT_DECODE_ALLOC_FLAG: u32 = 0x0000_8000;

const SYM_CREATE_THREADPOOL: &str = "CreateThreadpool";
const SYM_CLOSE_THREADPOOL: &str = "CloseThreadpool";
const SYM_SET_THREADPOOL_MAX: &str = "SetThreadpoolThreadMaximum";
const SYM_SET_THREADPOOL_MIN: &str = "SetThreadpoolThreadMinimum";
const SYM_CREATE_CLEANUP_GROUP: &str = "CreateThreadpoolCleanupGroup";
const SYM_CLOSE_CLEANUP_GROUP_MEMBERS: &str = "CloseThreadpoolCleanupGroupMembers";
const SYM_CLOSE_CLEANUP_GROUP: &str = "CloseThreadpoolCleanupGroup";
const SYM_CRYPT_DECODE_OBJECT: &str = "CryptDecodeObject";

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct ThreadpoolEntry {
    min_threads: u32,
    max_threads: u32,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct CleanupGroupEntry {
    closed_members: bool,
}

static NEXT_THREADPOOL_HANDLE: AtomicUsize = AtomicUsize::new(THREADPOOL_HANDLE_BASE);
static NEXT_CLEANUP_GROUP_HANDLE: AtomicUsize = AtomicUsize::new(CLEANUP_GROUP_HANDLE_BASE);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb42_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb42_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

fn threadpools() -> &'static Mutex<BTreeMap<usize, ThreadpoolEntry>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, ThreadpoolEntry>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn cleanup_groups() -> &'static Mutex<BTreeMap<usize, CleanupGroupEntry>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, CleanupGroupEntry>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

// ---- 1. `kernel32.dll` / `kernelbase.dll` ----

// `PTP_POOL CreateThreadpool(PVOID reserved)`
hcb42_abi_fn!(pub hle_create_threadpool(reserved: *mut c_void) -> *mut c_void {
    if !reserved.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let handle = NEXT_THREADPOOL_HANDLE.fetch_add(1, Ordering::Relaxed);
    let mut map = threadpools()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= MAX_THREADPOOLS {
        if let Some((&oldest, _)) = map.iter().next() {
            map.remove(&oldest);
        }
    }
    map.insert(
        handle,
        ThreadpoolEntry {
            min_threads: 0,
            max_threads: 500,
        },
    );
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

// `VOID CloseThreadpool(PTP_POOL ptpp)`
hcb42_abi_fn!(pub hle_close_threadpool(ptpp: *mut c_void) -> () {
    if ptpp.is_null() {
        return;
    }
    threadpools()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(ptpp as usize));
});

// `VOID SetThreadpoolThreadMaximum(PTP_POOL ptpp, DWORD cthrdMost)`
hcb42_abi_fn!(pub hle_set_threadpool_thread_maximum(ptpp: *mut c_void, cthrd_most: u32) -> () {
    if ptpp.is_null() {
        return;
    }
    let mut map = threadpools()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = map.get_mut(&(ptpp as usize)) {
        entry.max_threads = cthrd_most;
    }
});

// `BOOL SetThreadpoolThreadMinimum(PTP_POOL ptpp, DWORD cthrdMic)`
hcb42_abi_fn!(pub hle_set_threadpool_thread_minimum(ptpp: *mut c_void, cthrd_mic: u32) -> i32 {
    if ptpp.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let mut map = threadpools()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get_mut(&(ptpp as usize)) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if entry.max_threads != 0 && cthrd_mic > entry.max_threads {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    entry.min_threads = cthrd_mic;
    set_last_error(ERROR_SUCCESS);
    1
});

// `PTP_CLEANUP_GROUP CreateThreadpoolCleanupGroup(void)`
hcb42_abi_fn!(pub hle_create_threadpool_cleanup_group() -> *mut c_void {
    let handle = NEXT_CLEANUP_GROUP_HANDLE.fetch_add(1, Ordering::Relaxed);
    let mut map = cleanup_groups()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= MAX_CLEANUP_GROUPS {
        if let Some((&oldest, _)) = map.iter().next() {
            map.remove(&oldest);
        }
    }
    map.insert(
        handle,
        CleanupGroupEntry {
            closed_members: false,
        },
    );
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

// `VOID CloseThreadpoolCleanupGroupMembers(PTP_CLEANUP_GROUP, BOOL, PVOID)`
hcb42_abi_fn!(pub hle_close_threadpool_cleanup_group_members(
    ptpcg: *mut c_void,
    _f_cancel_pending_callbacks: i32,
    _pv_cleanup_context: *mut c_void,
) -> () {
    if ptpcg.is_null() {
        return;
    }
    let mut map = cleanup_groups()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = map.get_mut(&(ptpcg as usize)) {
        entry.closed_members = true;
    }
});

// `VOID CloseThreadpoolCleanupGroup(PTP_CLEANUP_GROUP ptpcg)`
hcb42_abi_fn!(pub hle_close_threadpool_cleanup_group(ptpcg: *mut c_void) -> () {
    if ptpcg.is_null() {
        return;
    }
    cleanup_groups()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(ptpcg as usize));
});

// ---- 2. `crypt32.dll` ----

// `BOOL CryptDecodeObject(DWORD, LPCSTR, const BYTE*, DWORD, DWORD, void*, DWORD*)`
// Unlike `CryptDecodeObjectEx`, `CryptDecodeObject` does not accept `CRYPT_DECODE_ALLOC_FLAG`.
hcb42_abi_fn!(pub hle_crypt_decode_object(
    dw_cert_encoding_type: u32,
    lpsz_struct_type: *const u8,
    pb_encoded: *const u8,
    cb_encoded: u32,
    dw_flags: u32,
    pv_struct_info: *mut c_void,
    pcb_struct_info: *mut u32,
) -> i32 {
    if (dw_flags & CRYPT_DECODE_ALLOC_FLAG) != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        cli_batch5_ext::hle_crypt_decode_object_ex(
            dw_cert_encoding_type,
            lpsz_struct_type,
            pb_encoded,
            cb_encoded,
            dw_flags,
            ptr::null(),
            pv_struct_info,
            pcb_struct_info,
        )
    }
});

/// Resolves a `human_cpp_batch42` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CREATE_THREADPOOL) => {
            hle_create_threadpool as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CLOSE_THREADPOOL) => {
            hle_close_threadpool as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_SET_THREADPOOL_MAX) => {
            hle_set_threadpool_thread_maximum as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_SET_THREADPOOL_MIN) => {
            hle_set_threadpool_thread_minimum as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CREATE_CLEANUP_GROUP) => {
            hle_create_threadpool_cleanup_group as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CLOSE_CLEANUP_GROUP_MEMBERS) => {
            hle_close_threadpool_cleanup_group_members as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CLOSE_CLEANUP_GROUP) => {
            hle_close_threadpool_cleanup_group as *const () as usize
        }
        (CRYPT32_DLL, SYM_CRYPT_DECODE_OBJECT) => hle_crypt_decode_object as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch42` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch42_exports_classify_and_lookup() {
        let expected = [
            (KERNEL32_DLL, SYM_CREATE_THREADPOOL),
            (KERNELBASE_DLL, SYM_CREATE_THREADPOOL),
            (KERNEL32_DLL, SYM_CLOSE_THREADPOOL),
            (KERNELBASE_DLL, SYM_SET_THREADPOOL_MAX),
            (KERNEL32_DLL, SYM_SET_THREADPOOL_MIN),
            (KERNEL32_DLL, SYM_CREATE_CLEANUP_GROUP),
            (KERNELBASE_DLL, SYM_CLOSE_CLEANUP_GROUP_MEMBERS),
            (KERNEL32_DLL, SYM_CLOSE_CLEANUP_GROUP),
            (CRYPT32_DLL, SYM_CRYPT_DECODE_OBJECT),
        ];
        for (dll, sym) in expected {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
        assert!(lookup_export(CRYPT32_DLL, SYM_CREATE_THREADPOOL).is_none());
        assert!(lookup_export(KERNEL32_DLL, SYM_CRYPT_DECODE_OBJECT).is_none());
    }

    #[test]
    fn threadpool_and_cleanup_group_lifecycle() {
        unsafe {
            assert!(hle_create_threadpool(0x1usize as *mut c_void).is_null());
            let pool = hle_create_threadpool(ptr::null_mut());
            assert!(!pool.is_null());
            hle_set_threadpool_thread_maximum(pool, 4);
            assert_eq!(hle_set_threadpool_thread_minimum(pool, 5), 0);
            assert_eq!(hle_set_threadpool_thread_minimum(pool, 2), 1);
            assert_eq!(hle_set_threadpool_thread_minimum(ptr::null_mut(), 1), 0);
            hle_close_threadpool(pool);
            assert_eq!(hle_set_threadpool_thread_minimum(pool, 1), 0);

            let group = hle_create_threadpool_cleanup_group();
            assert!(!group.is_null());
            hle_close_threadpool_cleanup_group_members(group, 1, ptr::null_mut());
            hle_close_threadpool_cleanup_group(group);
            hle_close_threadpool_cleanup_group(ptr::null_mut());
        }
    }

    #[test]
    fn crypt_decode_object_forwards_and_rejects_alloc_flag() {
        let encoded = [0x30u8, 0x00];
        let mut out = [0xAAu8; 16];
        let mut out_len: u32 = out.len() as u32;
        unsafe {
            assert_eq!(
                hle_crypt_decode_object(
                    1,
                    12usize as *const u8,
                    encoded.as_ptr(),
                    encoded.len() as u32,
                    CRYPT_DECODE_ALLOC_FLAG,
                    out.as_mut_ptr().cast(),
                    &mut out_len,
                ),
                0
            );
            assert_eq!(
                hle_crypt_decode_object(
                    1,
                    12usize as *const u8,
                    encoded.as_ptr(),
                    encoded.len() as u32,
                    0,
                    out.as_mut_ptr().cast(),
                    &mut out_len,
                ),
                1
            );
            assert_eq!(out_len, 16);
            assert!(out.iter().all(|&b| b == 0));
        }
    }
}
