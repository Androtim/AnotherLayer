//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch47`) for Entry #915
//! (M12 Batch 47 real human-written Win64 app compatibility verification on Linux):
//! - `HaxeFoundation/hashlink` `1.16` (`MIT`, C VM `hl.exe` + `libhl.dll`)
//! - `PurpleI2P/i2pd` `3.0.0` (`BSD-3-Clause`, C++ MinGW daemon)
//! - `clangen/musikcube` `3.0.5` (`BSD-3-Clause`, C++ terminal audio app)
//! - `skyjake/lagrange` `v2.0.7` (`BSD-2-Clause`, C/SDL2 client)
//! - `tstack/lnav` `v0.14.1` (`BSD-2-Clause`, C++ logfile navigator via `msys-2.0.dll`)
//!
//! Exports implemented or aliased here (19 exports across 5 DLL groups, zero
//! duplicates with earlier batches; delegates existing real implementations for
//! `wsock32.dll!AcceptEx`, `wsock32.dll!GetAcceptExSockaddrs`,
//! `kernel32.dll!IdnToAscii`, `kernel32.dll!IdnToUnicode`, and
//! `ucrtbase.dll!_wstat32` -> `crt_gdi_ext::hle_crt_wstat64`):
//! - `advapi32.dll` (2): `RegisterServiceCtrlHandlerA`, `StartServiceCtrlDispatcherA`
//! - `combase.dll` (1, via `api-ms-win-core-winrt-error-l1-1-1.dll`):
//!   `RoOriginateLanguageException`
//! - `kernel32.dll` / `kernelbase.dll` (12): `CreateDirectoryExA`,
//!   `CreateMailslotA`, `CreateTapePartition`, `EraseTape`, `GetMailslotInfo`,
//!   `GetTapeParameters`, `GetTapePosition`, `GetTapeStatus`, `IdnToAscii`,
//!   `IdnToUnicode`, `IsBadStringPtrA`, `PrepareTape`
//! - `ucrtbase.dll` / `msvcrt.dll` (2, via `api-ms-win-crt-filesystem-l1-1-0.dll`
//!   and `api-ms-win-crt-utility-l1-1-0.dll`): `_wstat32`, `lldiv`
//! - `wsock32.dll` (2): `AcceptEx`, `GetAcceptExSockaddrs`
//!
//! Zero external crates, pure Rust `std` only. Zero host service-control,
//! mailslot IPC, tape device, or directory-template escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-registerservicectrlhandlera
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-startservicectrldispatchera
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/roerrorapi/nf-roerrorapi-rooriginatelanguageexception
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createdirectoryexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createmailslota
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createtapepartition
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-erasetape
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getmailslotinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-gettapeparameters
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-gettapeposition
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-gettapestatus
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-idntoascii
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-idntounicode
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-isbadstringptra
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-preparetape
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/stat-functions
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/div
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mswsock/nf-mswsock-acceptex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mswsock/nf-mswsock-getacceptexsockaddrs

use std::ffi::c_void;
use std::ptr;

use super::crt_gdi_ext::{hle_crt_wstat64, CrtStat64};
use super::godot_msvcrt_gdi_final::CrtStat32;
use super::{
    cli_batch9_ext, default_os_ext, gui_apps_batch12, ERROR_ACCESS_DENIED, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER,
};
use crate::resolver::ImportResolution;

const ADVAPI32_DLL: &str = "advapi32.dll";
const COMBASE_DLL: &str = "combase.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const WSOCK32_DLL: &str = "wsock32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VALUE: *mut c_void = usize::MAX as *mut c_void;
const ERROR_INVALID_FUNCTION: u32 = 1;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_FAILED_SERVICE_CONTROLLER_CONNECT: u32 = 1063;

/// Win64 MSVC `lldiv_t` (16 bytes; returned via caller-allocated hidden first
/// argument `rcx` under the Microsoft x64 ABI).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlDivT {
    pub quot: i64,
    pub rem: i64,
}

const _: () = assert!(std::mem::size_of::<LlDivT>() == 16);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb47_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb47_abi_fn {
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

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn has_non_empty_cstr(p: *const u8, limit: usize) -> bool {
    if !is_valid_ptr(p) {
        return false;
    }
    let first = unsafe { ptr::read_unaligned(p) };
    if first == 0 {
        return false;
    }
    for i in 1..limit {
        if unsafe { ptr::read_unaligned(p.add(i)) } == 0 {
            return true;
        }
    }
    false
}

// ---- 1. `advapi32.dll` (Service Control Manager, sandboxed) ----

// `SERVICE_STATUS_HANDLE RegisterServiceCtrlHandlerA(LPCSTR lpServiceName, LPHANDLER_FUNCTION lpHandlerProc)`
hcb47_abi_fn!(pub hle_register_service_ctrl_handler_a(
    lp_service_name: *const u8,
    lp_handler_proc: *const c_void,
) -> *mut c_void {
    if !(unsafe { has_non_empty_cstr(lp_service_name, 512) }) || lp_handler_proc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // Sandboxed: never register with the host Service Control Manager.
    set_last_error(ERROR_FAILED_SERVICE_CONTROLLER_CONNECT);
    ptr::null_mut()
});

// `BOOL StartServiceCtrlDispatcherA(const SERVICE_TABLE_ENTRYA *lpServiceStartTable)`
hcb47_abi_fn!(pub hle_start_service_ctrl_dispatcher_a(
    lp_service_start_table: *const c_void,
) -> i32 {
    if !is_valid_ptr(lp_service_start_table) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: process is not running under a host Service Control Manager.
    set_last_error(ERROR_FAILED_SERVICE_CONTROLLER_CONNECT);
    0
});

// ---- 2. `combase.dll` (`api-ms-win-core-winrt-error-l1-1-1.dll`) ----

// `BOOL RoOriginateLanguageException(HRESULT error, HSTRING message, IUnknown *languageException)`
hcb47_abi_fn!(pub hle_ro_originate_language_exception(
    error: i32,
    _message: *mut c_void,
    _language_exception: *mut c_void,
) -> i32 {
    // Per Microsoft docs, returns TRUE when a non-zero error HRESULT is recorded.
    // Sandboxed: no host WinRT restricted-error TLS object is created.
    i32::from(error != 0)
});

// ---- 3. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL CreateDirectoryExA(LPCSTR lpTemplateDirectory, LPCSTR lpNewDirectory, LPSECURITY_ATTRIBUTES lpSecurityAttributes)`
hcb47_abi_fn!(pub hle_create_directory_ex_a(
    lp_template_directory: *const u8,
    lp_new_directory: *const u8,
    _lp_security_attributes: *mut c_void,
) -> i32 {
    if !(unsafe { has_non_empty_cstr(lp_template_directory, 4096) })
        || !(unsafe { has_non_empty_cstr(lp_new_directory, 4096) })
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: deny template-based host directory creation without VFS mapping.
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// `HANDLE CreateMailslotA(LPCSTR lpName, DWORD nMaxMessageSize, DWORD lReadTimeout, LPSECURITY_ATTRIBUTES lpSecurityAttributes)`
hcb47_abi_fn!(pub hle_create_mailslot_a(
    lp_name: *const u8,
    _n_max_message_size: u32,
    _l_read_timeout: u32,
    _lp_security_attributes: *mut c_void,
) -> *mut c_void {
    if !(unsafe { has_non_empty_cstr(lp_name, 512) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    }
    // Sandboxed: no host Windows mailslot IPC namespace.
    set_last_error(ERROR_NOT_SUPPORTED);
    INVALID_HANDLE_VALUE
});

// `BOOL GetMailslotInfo(HANDLE hMailslot, LPDWORD lpMaxMessageSize, LPDWORD lpNextSize, LPDWORD lpMessageCount, LPDWORD lpReadTimeout)`
hcb47_abi_fn!(pub hle_get_mailslot_info(
    h_mailslot: *mut c_void,
    lp_max_message_size: *mut u32,
    lp_next_size: *mut u32,
    lp_message_count: *mut u32,
    lp_read_timeout: *mut u32,
) -> i32 {
    if h_mailslot.is_null() || h_mailslot == INVALID_HANDLE_VALUE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if is_valid_mut_ptr(lp_max_message_size) {
        unsafe { ptr::write_unaligned(lp_max_message_size, 0) };
    }
    if is_valid_mut_ptr(lp_next_size) {
        unsafe { ptr::write_unaligned(lp_next_size, u32::MAX) }; // MAILSLOT_NO_MESSAGE
    }
    if is_valid_mut_ptr(lp_message_count) {
        unsafe { ptr::write_unaligned(lp_message_count, 0) };
    }
    if is_valid_mut_ptr(lp_read_timeout) {
        unsafe { ptr::write_unaligned(lp_read_timeout, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// `BOOL IsBadStringPtrA(LPCSTR lpsz, UINT_PTR ucchMax)`
hcb47_abi_fn!(pub hle_is_bad_string_ptr_a(lpsz: *const u8, ucch_max: usize) -> i32 {
    if ucch_max == 0 {
        return 0;
    }
    if !is_valid_ptr(lpsz) {
        return 1;
    }
    let limit = ucch_max.min(65536);
    for i in 0..limit {
        if unsafe { ptr::read_unaligned(lpsz.add(i)) } == 0 {
            return 0;
        }
    }
    0
});

// Tape APIs (sandboxed: no host physical tape device attached).
hcb47_abi_fn!(pub hle_create_tape_partition(
    h_device: *mut c_void,
    _dw_partition_method: u32,
    _dw_count: u32,
    _dw_size: u32,
) -> u32 {
    if h_device.is_null() || h_device == INVALID_HANDLE_VALUE {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_INVALID_FUNCTION
    }
});

hcb47_abi_fn!(pub hle_erase_tape(
    h_device: *mut c_void,
    _dw_erase_type: u32,
    _b_immediate: i32,
) -> u32 {
    if h_device.is_null() || h_device == INVALID_HANDLE_VALUE {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_INVALID_FUNCTION
    }
});

hcb47_abi_fn!(pub hle_get_tape_parameters(
    h_device: *mut c_void,
    _dw_operation: u32,
    lpdw_size: *mut u32,
    _lp_tape_information: *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(lpdw_size) {
        unsafe { ptr::write_unaligned(lpdw_size, 0) };
    }
    if h_device.is_null() || h_device == INVALID_HANDLE_VALUE {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_INVALID_FUNCTION
    }
});

hcb47_abi_fn!(pub hle_get_tape_position(
    h_device: *mut c_void,
    _dw_position_type: u32,
    lpdw_partition: *mut u32,
    lpdw_offset_low: *mut u32,
    lpdw_offset_high: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(lpdw_partition) {
        unsafe { ptr::write_unaligned(lpdw_partition, 0) };
    }
    if is_valid_mut_ptr(lpdw_offset_low) {
        unsafe { ptr::write_unaligned(lpdw_offset_low, 0) };
    }
    if is_valid_mut_ptr(lpdw_offset_high) {
        unsafe { ptr::write_unaligned(lpdw_offset_high, 0) };
    }
    if h_device.is_null() || h_device == INVALID_HANDLE_VALUE {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_INVALID_FUNCTION
    }
});

hcb47_abi_fn!(pub hle_get_tape_status(h_device: *mut c_void) -> u32 {
    if h_device.is_null() || h_device == INVALID_HANDLE_VALUE {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_INVALID_FUNCTION
    }
});

hcb47_abi_fn!(pub hle_prepare_tape(
    h_device: *mut c_void,
    _dw_operation: u32,
    _b_immediate: i32,
) -> u32 {
    if h_device.is_null() || h_device == INVALID_HANDLE_VALUE {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_INVALID_FUNCTION
    }
});

// ---- 4. `ucrtbase.dll` / `msvcrt.dll` ----

// `int _wstat32(const wchar_t *path, struct _stat32 *buffer)`
hcb47_abi_fn!(pub hle_wstat32(path: *const u16, buffer: *mut CrtStat32) -> i32 {
    if !is_valid_ptr(path) || !is_valid_mut_ptr(buffer) {
        // Delegate invalid-pointer errno reporting through hle_crt_wstat64.
        return unsafe { hle_crt_wstat64(ptr::null(), ptr::null_mut()) };
    }
    let mut stat64 = CrtStat64::default();
    let rc = unsafe { hle_crt_wstat64(path, &mut stat64) };
    if rc != 0 {
        return rc;
    }
    let stat32 = CrtStat32 {
        st_dev: stat64.st_dev,
        st_ino: stat64.st_ino,
        st_mode: stat64.st_mode,
        st_nlink: stat64.st_nlink,
        st_uid: stat64.st_uid,
        st_gid: stat64.st_gid,
        _pad0: 0,
        st_rdev: stat64.st_rdev,
        st_size: stat64.st_size.clamp(0, i32::MAX as i64) as i32,
        st_atime: stat64.st_atime.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        st_mtime: stat64.st_mtime.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        st_ctime: stat64.st_ctime.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
    };
    unsafe { ptr::write_unaligned(buffer, stat32) };
    0
});

// `lldiv_t lldiv(long long numer, long long denom)`
// Win64 x64 ABI passes a hidden caller-allocated 16-byte return pointer in `rcx`
// and expects it returned in `rax`.
hcb47_abi_fn!(pub hle_lldiv(out: *mut LlDivT, numer: i64, denom: i64) -> *mut LlDivT {
    if is_valid_mut_ptr(out) {
        let res = if denom == 0 {
            LlDivT { quot: 0, rem: 0 }
        } else {
            LlDivT {
                quot: numer.wrapping_div(denom),
                rem: numer.wrapping_rem(denom),
            }
        };
        unsafe { ptr::write_unaligned(out, res) };
    }
    out
});

/// Resolves a `human_cpp_batch47` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "RegisterServiceCtrlHandlerA") => {
            hle_register_service_ctrl_handler_a as *const () as usize
        }
        (ADVAPI32_DLL, "StartServiceCtrlDispatcherA") => {
            hle_start_service_ctrl_dispatcher_a as *const () as usize
        }
        (COMBASE_DLL, "RoOriginateLanguageException") => {
            hle_ro_originate_language_exception as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateDirectoryExA") => {
            hle_create_directory_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateMailslotA") => {
            hle_create_mailslot_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateTapePartition") => {
            hle_create_tape_partition as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "EraseTape") => hle_erase_tape as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetMailslotInfo") => {
            hle_get_mailslot_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTapeParameters") => {
            hle_get_tape_parameters as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTapePosition") => {
            hle_get_tape_position as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTapeStatus") => {
            hle_get_tape_status as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IdnToAscii") => {
            return cli_batch9_ext::lookup_export("normaliz.dll", "IdnToAscii");
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IdnToUnicode") => {
            return cli_batch9_ext::lookup_export("normaliz.dll", "IdnToUnicode");
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IsBadStringPtrA") => {
            hle_is_bad_string_ptr_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PrepareTape") => hle_prepare_tape as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wstat32") => hle_wstat32 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "lldiv") => hle_lldiv as *const () as usize,
        (WSOCK32_DLL, "AcceptEx") => {
            return gui_apps_batch12::lookup_export("mswsock.dll", "AcceptEx");
        }
        (WSOCK32_DLL, "GetAcceptExSockaddrs") => {
            return gui_apps_batch12::lookup_export("mswsock.dll", "GetAcceptExSockaddrs");
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch47` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch47_exports_resolve_cleanly() {
        let expected = [
            (ADVAPI32_DLL, "RegisterServiceCtrlHandlerA"),
            (ADVAPI32_DLL, "StartServiceCtrlDispatcherA"),
            (COMBASE_DLL, "RoOriginateLanguageException"),
            (KERNEL32_DLL, "CreateDirectoryExA"),
            (KERNEL32_DLL, "CreateMailslotA"),
            (KERNEL32_DLL, "CreateTapePartition"),
            (KERNEL32_DLL, "EraseTape"),
            (KERNEL32_DLL, "GetMailslotInfo"),
            (KERNEL32_DLL, "GetTapeParameters"),
            (KERNEL32_DLL, "GetTapePosition"),
            (KERNEL32_DLL, "GetTapeStatus"),
            (KERNEL32_DLL, "IdnToAscii"),
            (KERNEL32_DLL, "IdnToUnicode"),
            (KERNEL32_DLL, "IsBadStringPtrA"),
            (KERNEL32_DLL, "PrepareTape"),
            (KERNELBASE_DLL, "CreateMailslotA"),
            (UCRTBASE_DLL, "_wstat32"),
            (UCRTBASE_DLL, "lldiv"),
            (MSVCRT_DLL, "_wstat32"),
            (MSVCRT_DLL, "lldiv"),
            (WSOCK32_DLL, "AcceptEx"),
            (WSOCK32_DLL, "GetAcceptExSockaddrs"),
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
        assert_eq!(
            lookup_export(WSOCK32_DLL, "AcceptEx"),
            gui_apps_batch12::lookup_export("mswsock.dll", "AcceptEx")
        );
        assert_eq!(
            lookup_export(KERNEL32_DLL, "IdnToAscii"),
            cli_batch9_ext::lookup_export("normaliz.dll", "IdnToAscii")
        );
    }

    #[test]
    fn batch47_sandbox_and_lldiv_behavior() {
        let fake_h = 0x1234_7000usize as *mut c_void;
        let sample = b"hello\0";
        unsafe {
            assert!(hle_register_service_ctrl_handler_a(sample.as_ptr(), fake_h).is_null());
            assert!(hle_register_service_ctrl_handler_a(ptr::null(), fake_h).is_null());
            assert_eq!(hle_start_service_ctrl_dispatcher_a(fake_h), 0);
            assert_eq!(hle_start_service_ctrl_dispatcher_a(ptr::null()), 0);

            assert_eq!(
                hle_ro_originate_language_exception(0x8000_4005u32 as i32, fake_h, fake_h),
                1
            );
            assert_eq!(hle_ro_originate_language_exception(0, fake_h, fake_h), 0);

            assert_eq!(
                hle_create_directory_ex_a(sample.as_ptr(), sample.as_ptr(), ptr::null_mut()),
                0
            );
            assert_eq!(
                hle_create_mailslot_a(sample.as_ptr(), 0, 0, ptr::null_mut()),
                INVALID_HANDLE_VALUE
            );
            let mut next_sz = 123u32;
            let mut msg_cnt = 4u32;
            assert_eq!(
                hle_get_mailslot_info(
                    fake_h,
                    ptr::null_mut(),
                    &mut next_sz,
                    &mut msg_cnt,
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(next_sz, u32::MAX);
            assert_eq!(msg_cnt, 0);

            assert_eq!(hle_is_bad_string_ptr_a(ptr::null(), 16), 1);
            assert_eq!(hle_is_bad_string_ptr_a(sample.as_ptr(), 0), 0);
            assert_eq!(hle_is_bad_string_ptr_a(sample.as_ptr(), 16), 0);

            assert_eq!(
                hle_create_tape_partition(fake_h, 0, 0, 0),
                ERROR_INVALID_FUNCTION
            );
            assert_eq!(hle_erase_tape(fake_h, 0, 0), ERROR_INVALID_FUNCTION);
            let mut sz = 99u32;
            assert_eq!(
                hle_get_tape_parameters(fake_h, 0, &mut sz, ptr::null_mut()),
                ERROR_INVALID_FUNCTION
            );
            assert_eq!(sz, 0);
            let mut part = 5u32;
            let mut low = 6u32;
            let mut high = 7u32;
            assert_eq!(
                hle_get_tape_position(fake_h, 0, &mut part, &mut low, &mut high),
                ERROR_INVALID_FUNCTION
            );
            assert_eq!((part, low, high), (0, 0, 0));
            assert_eq!(hle_get_tape_status(fake_h), ERROR_INVALID_FUNCTION);
            assert_eq!(hle_prepare_tape(fake_h, 0, 0), ERROR_INVALID_FUNCTION);

            // lldiv Win64 hidden-sret ABI behavior.
            let mut out = LlDivT::default();
            let ret = hle_lldiv(&mut out, -23, 5);
            assert_eq!(ret, &mut out as *mut LlDivT);
            assert_eq!(out, LlDivT { quot: -4, rem: -3 });
            hle_lldiv(&mut out, 100, 0);
            assert_eq!(out, LlDivT { quot: 0, rem: 0 });
            hle_lldiv(&mut out, i64::MIN, -1);
            assert_eq!(
                out,
                LlDivT {
                    quot: i64::MIN,
                    rem: 0
                }
            );
        }
    }
}
