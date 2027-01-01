//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch50`) for Entry #923
//! (M12 Batch 50 real human-written Win64 app compatibility verification on Linux):
//! - `hasherezade/mal_unpack` `1.0` (`BSD-2-Clause`, C++ Win32 PE utility `mal_unpack.exe`)
//! - Plus out-of-the-box verified PE64 suites: `ggml-org/llama.cpp` `b13880` (`MIT`,
//!   C++ Clang 22.1.8 MSVC ABI suite, 14 `.exe` targets tested), `nsqio/nsq` `v1.3.0`
//!   (`MIT`, Go distributed messaging suite, 9 `.exe` targets), `richardlehane/siegfried`
//!   `v1.11.9` (`Apache-2.0`, Go PRONOM file identifier), `notaryproject/notation` `v1.3.2`
//!   (`Apache-2.0`, Go artifact signer), `superfly/flyctl` `v0.5.46` (`Apache-2.0`, Go CLI),
//!   and `argoproj/argo-rollouts` `v1.11.0` (`Apache-2.0`, Go CLI).
//!
//! Exports implemented here (3 unique exports across 2 DLL groups, zero duplicates
//! with earlier batches):
//! - `ntdll.dll` (1): `NtSetInformationProcess`
//! - `rstrtmgr.dll` (2): `RmRestart`, `RmShutdown`
//!
//! Reuses existing sandboxed Restart Manager session tracking via
//! `default_os_ext().cli_batch_ext.has_rm_session`.
//!
//! Zero external crates, pure Rust `std` only. Zero host process-policy mutation,
//! host process shutdown, or host restart escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntsetinformationprocess
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/restartmanager/nf-restartmanager-rmrestart
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/restartmanager/nf-restartmanager-rmshutdown

use std::ffi::c_void;

use super::{
    default_os_ext, ERROR_INVALID_HANDLE, ERROR_SUCCESS, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER,
};
use crate::resolver::ImportResolution;

const NTDLL_DLL: &str = "ntdll.dll";
const RSTRTMGR_DLL: &str = "rstrtmgr.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const STATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;
const ERROR_BAD_ARGUMENTS: u32 = 160;
const RM_FORCE_SHUTDOWN: u32 = 0x0000_0001;
const RM_SHUTDOWN_ONLY_REGISTERED: u32 = 0x0000_0010;
const RM_VALID_SHUTDOWN_FLAGS: u32 = RM_FORCE_SHUTDOWN | RM_SHUTDOWN_ONLY_REGISTERED;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb50_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb50_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

// ---- 1. `ntdll.dll` (sandboxed process information mutation guard) ----

// `NTSTATUS NtSetInformationProcess(HANDLE ProcessHandle, PROCESSINFOCLASS ProcessInformationClass, PVOID ProcessInformation, ULONG ProcessInformationLength)`
hcb50_abi_fn!(pub hle_nt_set_information_process(
    process_handle: *mut c_void,
    _process_information_class: u32,
    process_information: *const c_void,
    process_information_length: u32,
) -> i32 {
    if process_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if process_information_length > 0 && !is_valid_ptr(process_information) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // Sandboxed: never allow mutating host process policy or kernel state.
    STATUS_ACCESS_DENIED
});

// ---- 2. `rstrtmgr.dll` (sandboxed Restart Manager shutdown/restart) ----

// `DWORD RmRestart(DWORD dwSessionHandle, DWORD dwRestartFlags, RM_WRITE_STATUS_CALLBACK fnStatus)`
hcb50_abi_fn!(pub hle_rm_restart(
    dw_session_handle: u32,
    dw_restart_flags: u32,
    _fn_status: *const c_void,
) -> u32 {
    if !default_os_ext()
        .cli_batch_ext
        .has_rm_session(dw_session_handle)
    {
        return ERROR_INVALID_HANDLE;
    }
    if dw_restart_flags != 0 {
        return ERROR_BAD_ARGUMENTS;
    }
    // Sandboxed: no host processes are tracked or restarted.
    ERROR_SUCCESS
});

// `DWORD RmShutdown(DWORD dwSessionHandle, ULONG lActionFlags, RM_WRITE_STATUS_CALLBACK fnStatus)`
hcb50_abi_fn!(pub hle_rm_shutdown(
    dw_session_handle: u32,
    l_action_flags: u32,
    _fn_status: *const c_void,
) -> u32 {
    if !default_os_ext()
        .cli_batch_ext
        .has_rm_session(dw_session_handle)
    {
        return ERROR_INVALID_HANDLE;
    }
    if (l_action_flags & !RM_VALID_SHUTDOWN_FLAGS) != 0 {
        return ERROR_BAD_ARGUMENTS;
    }
    // Sandboxed: no host processes are tracked or terminated.
    ERROR_SUCCESS
});

/// Resolves a `human_cpp_batch50` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (NTDLL_DLL, "NtSetInformationProcess") => {
            hle_nt_set_information_process as *const () as usize
        }
        (RSTRTMGR_DLL, "RmRestart") => hle_rm_restart as *const () as usize,
        (RSTRTMGR_DLL, "RmShutdown") => hle_rm_shutdown as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch50` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::super::cli_batch_ext;
    use super::*;
    use std::ptr;

    #[test]
    fn batch50_exports_resolve_cleanly() {
        let expected = [
            (NTDLL_DLL, "NtSetInformationProcess"),
            (RSTRTMGR_DLL, "RmRestart"),
            (RSTRTMGR_DLL, "RmShutdown"),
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
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export wiring for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn batch50_ntdll_and_rstrtmgr_contracts() {
        let current_proc = (!0usize) as *mut c_void;
        let payload = 1u32;
        unsafe {
            // NtSetInformationProcess validates handle and buffer pointer, then denies mutation.
            assert_eq!(
                hle_nt_set_information_process(ptr::null_mut(), 0x22, ptr::null(), 0),
                NTSTATUS_INVALID_HANDLE
            );
            assert_eq!(
                hle_nt_set_information_process(current_proc, 0x22, ptr::null(), 4),
                NTSTATUS_INVALID_PARAMETER
            );
            assert_eq!(
                hle_nt_set_information_process(
                    current_proc,
                    0x22,
                    (&payload as *const u32).cast::<c_void>(),
                    4
                ),
                STATUS_ACCESS_DENIED
            );

            // RmShutdown / RmRestart reject unknown session handles.
            assert_eq!(
                hle_rm_shutdown(0xDEAD_BEEF, 0, ptr::null()),
                ERROR_INVALID_HANDLE
            );
            assert_eq!(
                hle_rm_restart(0xDEAD_BEEF, 0, ptr::null()),
                ERROR_INVALID_HANDLE
            );

            // Real sandboxed Restart Manager session lifecycle.
            let mut session: u32 = 0;
            let mut key: [u16; 34] = [0; 34];
            assert_eq!(
                cli_batch_ext::hle_rm_start_session(&mut session, 0, key.as_mut_ptr()),
                ERROR_SUCCESS
            );
            assert_ne!(session, 0);

            assert_eq!(
                hle_rm_shutdown(session, 0x0000_0002, ptr::null()),
                ERROR_BAD_ARGUMENTS
            );
            assert_eq!(
                hle_rm_shutdown(
                    session,
                    RM_FORCE_SHUTDOWN | RM_SHUTDOWN_ONLY_REGISTERED,
                    ptr::null()
                ),
                ERROR_SUCCESS
            );
            assert_eq!(hle_rm_restart(session, 1, ptr::null()), ERROR_BAD_ARGUMENTS);
            assert_eq!(hle_rm_restart(session, 0, ptr::null()), ERROR_SUCCESS);

            assert_eq!(cli_batch_ext::hle_rm_end_session(session), ERROR_SUCCESS);
            assert_eq!(
                hle_rm_shutdown(session, 0, ptr::null()),
                ERROR_INVALID_HANDLE
            );
            assert_eq!(
                hle_rm_restart(session, 0, ptr::null()),
                ERROR_INVALID_HANDLE
            );
        }
    }
}
