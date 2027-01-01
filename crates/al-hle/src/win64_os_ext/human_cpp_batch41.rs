//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch41`) for Entry #896
//! (M12 Batch 41 real human-written Win64 app compatibility verification on Linux):
//! - `google-deepmind/mujoco` `4.2.0` (`Apache-2.0`, C++ physics engine & tools)
//! - `WasmEdge/WasmEdge` `0.19.0` (`Apache-2.0`, C++ WebAssembly runtime & compiler)
//! - `go-gost/gost` `v3.3.3` (`MIT`, Go proxy/tunnel with Win32 serial support)
//!
//! - `kernel32.dll` / `kernelbase.dll` (5):
//!   `MoveFileTransactedW`, `RemoveDirectoryTransactedW`, `SetCommMask`,
//!   `SetupComm`, `WaitCommEvent`
//! - `dbghelp.dll` (1):
//!   `SymRefreshModuleList`
//! - `msvcp140.dll` (4):
//!   `??_8?$basic_istream@DU?$char_traits@D@std@@@std@@7B@`,
//!   `?_Getcat@facet@locale@std@@SA_KPEAPEBV123@PEBV23@@Z`,
//!   `?is@?$ctype@D@std@@QEBA_NFD@Z`,
//!   `?sync_with_stdio@ios_base@std@@SA_N_N@Z`
//! - `ucrtbase.dll` / `msvcrt.dll` (and `api-ms-win-crt-*` aliases) (2):
//!   `feholdexcept`, `fesetenv`
//!
//! Exports implemented here (12 total, zero duplicates with earlier batches).
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefiletransactedw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-removedirectorytransactedw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setcommmask
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setupcomm
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-waitcommevent
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dbghelp/nf-dbghelp-symrefreshmodulelist
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/ios-base-class#sync_with_stdio
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/ctype-class#is
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/feholdexcept
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/fesetenv

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::io::ErrorKind;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{
    default_os_ext, gui_apps_batch2, human_cpp_batch2, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_PATH_UNITS: usize = 4096;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_DIR_NOT_EMPTY: u32 = 145;
const ERROR_ALREADY_EXISTS: u32 = 183;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
const FP_ROUND_MASK: i32 = 0x0300;
const MAX_COMM_MASKS: usize = 256;

const SYM_MOVE_FILE_TRANSACTED_W: &str = "MoveFileTransactedW";
const SYM_REMOVE_DIR_TRANSACTED_W: &str = "RemoveDirectoryTransactedW";
const SYM_SET_COMM_MASK: &str = "SetCommMask";
const SYM_SETUP_COMM: &str = "SetupComm";
const SYM_WAIT_COMM_EVENT: &str = "WaitCommEvent";
const SYM_SYM_REFRESH_MODULE_LIST: &str = "SymRefreshModuleList";
const SYM_ISTREAM_VBTABLE: &str = "??_8?$basic_istream@DU?$char_traits@D@std@@@std@@7B@";
const SYM_LOCALE_FACET_GETCAT: &str = "?_Getcat@facet@locale@std@@SA_KPEAPEBV123@PEBV23@@Z";
const SYM_CTYPE_CHAR_IS: &str = "?is@?$ctype@D@std@@QEBA_NFD@Z";
const SYM_IOS_SYNC_WITH_STDIO: &str = "?sync_with_stdio@ios_base@std@@SA_N_N@Z";
const SYM_FEHOLDEXCEPT: &str = "feholdexcept";
const SYM_FESETENV: &str = "fesetenv";

// MSVC x64 virtual base table for `std::basic_istream<char>`:
// slot 0 = 0 (self offset), slot 1 = 0x10 (offset to `std::basic_ios<char>` virtual base).
static ISTREAM_VBTABLE: [i32; 2] = [0, 0x10];
static IOS_SYNC_WITH_STDIO: AtomicBool = AtomicBool::new(true);

// MSVC x64 `ctype<char>` stores `_Ctype._Table` (`const short*`) at offset `0x18`.
const CTYPE_TABLE_OFFSET: usize = 0x18;

/// MSVC UCRT x64 `fenv_t` layout (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct FenvT {
    pub fe_ctl: u32,
    pub fe_stat: u32,
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb41_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb41_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

fn comm_event_masks() -> &'static Mutex<BTreeMap<usize, u32>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, u32>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn map_fs_err_to_win32(err: &std::io::Error) -> u32 {
    match err.kind() {
        ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        ErrorKind::DirectoryNotEmpty => ERROR_DIR_NOT_EMPTY,
        _ => ERROR_ACCESS_DENIED,
    }
}

// ---- 1. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL MoveFileTransactedW(LPCWSTR, LPCWSTR, LPPROGRESS_ROUTINE, LPVOID, DWORD, HANDLE)`
hcb41_abi_fn!(pub hle_move_file_transacted_w(
    lp_existing_file_name: *const u16,
    lp_new_file_name: *const u16,
    _lp_progress_routine: *const c_void,
    _lp_data: *mut c_void,
    dw_flags: u32,
    h_transaction: *mut c_void,
) -> i32 {
    if h_transaction.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let Some(src_raw) = (unsafe { read_wstr_bounded(lp_existing_file_name, MAX_PATH_UNITS) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(dst_raw) = (unsafe { read_wstr_bounded(lp_new_file_name, MAX_PATH_UNITS) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let uv = &default_os_ext().uv_ext;
    let Ok(src_host) = uv.resolve_sandbox_path(&src_raw) else {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    let Ok(dst_host) = uv.resolve_sandbox_path(&dst_raw) else {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    if !src_host.exists() {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    }
    let replace = (dw_flags & MOVEFILE_REPLACE_EXISTING) != 0;
    if dst_host.exists() && !replace {
        set_last_error(ERROR_ALREADY_EXISTS);
        return 0;
    }
    match fs::rename(&src_host, &dst_host) {
        Ok(()) => {
            set_last_error(ERROR_SUCCESS);
            1
        }
        Err(err) => {
            set_last_error(map_fs_err_to_win32(&err));
            0
        }
    }
});

// `BOOL RemoveDirectoryTransactedW(LPCWSTR lpPathName, HANDLE hTransaction)`
hcb41_abi_fn!(pub hle_remove_directory_transacted_w(
    lp_path_name: *const u16,
    h_transaction: *mut c_void,
) -> i32 {
    if h_transaction.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let Some(raw) = (unsafe { read_wstr_bounded(lp_path_name, MAX_PATH_UNITS) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(host_path) = default_os_ext().uv_ext.resolve_sandbox_path(&raw) else {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    if !host_path.exists() {
        set_last_error(ERROR_PATH_NOT_FOUND);
        return 0;
    }
    match fs::remove_dir(&host_path) {
        Ok(()) => {
            set_last_error(ERROR_SUCCESS);
            1
        }
        Err(err) => {
            set_last_error(map_fs_err_to_win32(&err));
            0
        }
    }
});

// `BOOL SetCommMask(HANDLE hFile, DWORD dwEvtMask)`
hcb41_abi_fn!(pub hle_set_comm_mask(h_file: *mut c_void, dw_evt_mask: u32) -> i32 {
    if h_file.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let mut masks = comm_event_masks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if masks.len() >= MAX_COMM_MASKS && !masks.contains_key(&(h_file as usize)) {
        if let Some((&oldest, _)) = masks.iter().next() {
            masks.remove(&oldest);
        }
    }
    masks.insert(h_file as usize, dw_evt_mask);
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL SetupComm(HANDLE hFile, DWORD dwInQueue, DWORD dwOutQueue)`
hcb41_abi_fn!(pub hle_setup_comm(h_file: *mut c_void, _dw_in: u32, _dw_out: u32) -> i32 {
    if h_file.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL WaitCommEvent(HANDLE hFile, LPDWORD lpEvtMask, LPOVERLAPPED lpOverlapped)`
hcb41_abi_fn!(pub hle_wait_comm_event(
    h_file: *mut c_void,
    lp_evt_mask: *mut u32,
    _lp_overlapped: *mut c_void,
) -> i32 {
    if h_file.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(lp_evt_mask) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(lp_evt_mask, 0) };
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. `dbghelp.dll` ----

// `BOOL SymRefreshModuleList(HANDLE hProcess)`
hcb41_abi_fn!(pub hle_sym_refresh_module_list(h_process: *mut c_void) -> i32 {
    if h_process.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. `msvcp140.dll` ----

// `size_t std::locale::facet::_Getcat(const facet**, const locale*)`
// Documented MSVC `<xlocale>` base fallback returns `(size_t)-1`.
hcb41_abi_fn!(pub hle_locale_facet_getcat(
    _p_facet: *mut *const c_void,
    _loc: *const c_void,
) -> usize {
    usize::MAX
});

// `bool std::ctype<char>::is(mask m, char c) const`
hcb41_abi_fn!(pub hle_ctype_char_is(this: *const u8, mask: i16, ch: i8) -> u8 {
    let idx = ch as u8 as usize;
    let table_ptr = if is_valid_ptr(this) {
        let p = unsafe { ptr::read_unaligned(this.add(CTYPE_TABLE_OFFSET).cast::<*const i16>()) };
        if is_valid_ptr(p) {
            p
        } else {
            human_cpp_batch2::ASCII_CTYPE_TABLE.as_ptr()
        }
    } else {
        human_cpp_batch2::ASCII_CTYPE_TABLE.as_ptr()
    };
    let entry = unsafe { ptr::read_unaligned(table_ptr.add(idx)) };
    u8::from((entry & mask) != 0)
});

// `static bool std::ios_base::sync_with_stdio(bool new_state)`
hcb41_abi_fn!(pub hle_ios_base_sync_with_stdio(new_state: u8) -> u8 {
    let prev = IOS_SYNC_WITH_STDIO.swap(new_state != 0, Ordering::AcqRel);
    u8::from(prev)
});

// ---- 4. `ucrtbase.dll` / `msvcrt.dll` ----

// `int feholdexcept(fenv_t *envp)`
hcb41_abi_fn!(pub hle_crt_feholdexcept(envp: *mut FenvT) -> i32 {
    if !is_valid_mut_ptr(envp) {
        return -1;
    }
    let round = unsafe { gui_apps_batch2::hle_crt_fegetround() };
    unsafe {
        ptr::write_unaligned(
            envp,
            FenvT {
                fe_ctl: (round & FP_ROUND_MASK) as u32,
                fe_stat: 0,
            },
        );
    }
    0
});

// `int fesetenv(const fenv_t *envp)`
hcb41_abi_fn!(pub hle_crt_fesetenv(envp: *const FenvT) -> i32 {
    if envp.is_null() {
        return -1;
    }
    let round = if !is_valid_ptr(envp) {
        // Guard against MSVC `FE_DFL_ENV` sentinel pointer values.
        0
    } else {
        let env = unsafe { ptr::read_unaligned(envp) };
        (env.fe_ctl as i32) & FP_ROUND_MASK
    };
    unsafe { gui_apps_batch2::hle_crt_fesetround(round) }
});

/// Resolves a `human_cpp_batch41` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_MOVE_FILE_TRANSACTED_W) => {
            hle_move_file_transacted_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_REMOVE_DIR_TRANSACTED_W) => {
            hle_remove_directory_transacted_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_SET_COMM_MASK) => {
            hle_set_comm_mask as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_SETUP_COMM) => hle_setup_comm as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_WAIT_COMM_EVENT) => {
            hle_wait_comm_event as *const () as usize
        }
        (DBGHELP_DLL, SYM_SYM_REFRESH_MODULE_LIST) => {
            hle_sym_refresh_module_list as *const () as usize
        }
        (MSVCP140_DLL, SYM_ISTREAM_VBTABLE) => ISTREAM_VBTABLE.as_ptr() as usize,
        (MSVCP140_DLL, SYM_LOCALE_FACET_GETCAT) => hle_locale_facet_getcat as *const () as usize,
        (MSVCP140_DLL, SYM_CTYPE_CHAR_IS) => hle_ctype_char_is as *const () as usize,
        (MSVCP140_DLL, SYM_IOS_SYNC_WITH_STDIO) => {
            hle_ios_base_sync_with_stdio as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_FEHOLDEXCEPT) => hle_crt_feholdexcept as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_FESETENV) => hle_crt_fesetenv as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch41` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch41_exports_classify_and_lookup() {
        let expected = [
            (KERNEL32_DLL, SYM_MOVE_FILE_TRANSACTED_W),
            (KERNELBASE_DLL, SYM_REMOVE_DIR_TRANSACTED_W),
            (KERNEL32_DLL, SYM_SET_COMM_MASK),
            (KERNEL32_DLL, SYM_SETUP_COMM),
            (KERNELBASE_DLL, SYM_WAIT_COMM_EVENT),
            (DBGHELP_DLL, SYM_SYM_REFRESH_MODULE_LIST),
            (MSVCP140_DLL, SYM_ISTREAM_VBTABLE),
            (MSVCP140_DLL, SYM_LOCALE_FACET_GETCAT),
            (MSVCP140_DLL, SYM_CTYPE_CHAR_IS),
            (MSVCP140_DLL, SYM_IOS_SYNC_WITH_STDIO),
            (UCRTBASE_DLL, SYM_FEHOLDEXCEPT),
            (MSVCRT_DLL, SYM_FEHOLDEXCEPT),
            (UCRTBASE_DLL, SYM_FESETENV),
            (MSVCRT_DLL, SYM_FESETENV),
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
        assert!(lookup_export(DBGHELP_DLL, SYM_FESETENV).is_none());
        assert_eq!(std::mem::size_of::<FenvT>(), 8);
    }

    #[test]
    fn msvcp_vbtable_ctype_is_and_sync_with_stdio_work() {
        let vb_ptr =
            lookup_export(MSVCP140_DLL, SYM_ISTREAM_VBTABLE).unwrap() as usize as *const i32;
        unsafe {
            assert_eq!(ptr::read_unaligned(vb_ptr), 0);
            assert_eq!(ptr::read_unaligned(vb_ptr.add(1)), 0x10);
            assert_eq!(
                hle_locale_facet_getcat(ptr::null_mut(), ptr::null()),
                usize::MAX
            );
            // Windows `_SPACE` = 0x08, `_DIGIT` = 0x04, `_UPPER` = 0x01, `_LOWER` = 0x02.
            assert_eq!(hle_ctype_char_is(ptr::null(), 0x08, b' ' as i8), 1);
            assert_eq!(hle_ctype_char_is(ptr::null(), 0x04, b'7' as i8), 1);
            assert_eq!(hle_ctype_char_is(ptr::null(), 0x01, b'a' as i8), 0);
            assert_eq!(hle_ctype_char_is(ptr::null(), 0x02, b'a' as i8), 1);

            let prev = hle_ios_base_sync_with_stdio(0);
            let after = hle_ios_base_sync_with_stdio(1);
            assert_eq!(after, 0);
            assert_eq!(prev, 1);
        }
    }

    #[test]
    fn fenv_comm_mask_and_sym_refresh_work() {
        let fake_h = 0x0040_2000usize as *mut c_void;
        let mut env = FenvT::default();
        unsafe {
            assert_eq!(gui_apps_batch2::hle_crt_fesetround(0x0200), 0);
            assert_eq!(hle_crt_feholdexcept(&mut env), 0);
            assert_eq!(env.fe_ctl, 0x0200);
            assert_eq!(env.fe_stat, 0);
            assert_eq!(gui_apps_batch2::hle_crt_fesetround(0x0000), 0);
            assert_eq!(hle_crt_fesetenv(&env), 0);
            assert_eq!(gui_apps_batch2::hle_crt_fegetround(), 0x0200);
            assert_eq!(hle_crt_fesetround_default(), 0);
            assert_eq!(hle_crt_feholdexcept(ptr::null_mut()), -1);
            assert_eq!(hle_crt_fesetenv(ptr::null()), -1);

            assert_eq!(hle_set_comm_mask(ptr::null_mut(), 1), 0);
            assert_eq!(hle_set_comm_mask(fake_h, 0x0001), 1);
            assert_eq!(hle_setup_comm(ptr::null_mut(), 4096, 4096), 0);
            assert_eq!(hle_setup_comm(fake_h, 4096, 4096), 1);
            let mut evt = 0xFFFFu32;
            assert_eq!(
                hle_wait_comm_event(ptr::null_mut(), &mut evt, ptr::null_mut()),
                0
            );
            assert_eq!(
                hle_wait_comm_event(fake_h, ptr::null_mut(), ptr::null_mut()),
                0
            );
            assert_eq!(hle_wait_comm_event(fake_h, &mut evt, ptr::null_mut()), 1);
            assert_eq!(evt, 0);
            assert_eq!(hle_sym_refresh_module_list(ptr::null_mut()), 0);
            assert_eq!(hle_sym_refresh_module_list(fake_h), 1);
        }
    }

    unsafe fn hle_crt_fesetround_default() -> i32 {
        unsafe { gui_apps_batch2::hle_crt_fesetround(0x0000) }
    }
}
