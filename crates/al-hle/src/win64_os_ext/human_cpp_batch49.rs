//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch49`) for Entry #922
//! (M12 Batch 49 real human-written Win64 app compatibility verification on Linux):
//! - `ponylang/ponyc` `0.78.2` (`BSD-2-Clause`, C/C++ MSVC + LLVM 23.1.3 compiler suite, 7 exes:
//!   `ponyc.exe`, `ponylink.exe`, `pony-lint.exe`, `pony-doc.exe`, `pony-dep.exe`,
//!   `pony-lsp.exe`, `pony-agent-server.exe`)
//! - `civetweb/civetweb` `v1.16` (`MIT`, C Win32 embedded HTTP server `CivetWeb.exe`)
//! - `GameTechDev/PresentMon` `v2.6.1` (`MIT`, C++ MSVC Win32 / ETW tool `PresentMon-2.6.1-x64.exe`)
//! - Plus out-of-the-box verified PE64 suites: `fhanau/Efficient-Compression-Tool` `v0.9.5`
//!   (`Apache-2.0`, C++ optimizer `ect.exe`), `google/guetzli` `v1.0.1` (`Apache-2.0`, C++
//!   JPEG encoder), `docker/buildx` `v0.39.1` (`Apache-2.0`, Go), `carapace-sh/carapace-bin`
//!   `v1.8.6` (`MIT`, Go), and `argoproj/argo-workflows` `v4.1.8` (`Apache-2.0`, Go).
//!
//! Exports implemented here (5 unique exports across 4 DLL groups, zero
//! duplicates with earlier batches):
//! - `advapi32.dll` (2): `ChangeServiceConfig2A`, `OpenSCManagerA`
//! - `tdh.dll` (1): `TdhLoadManifestFromBinary`
//! - `user32.dll` (1): `DialogBoxIndirectParamA`
//! - `ws2_32.dll` (1): `ProcessSocketNotifications`
//!
//! Reuses existing sandboxed implementations where binary contracts match:
//! - `OpenSCManagerA` widens optional ANSI strings and delegates to
//!   `cli_batch15_ext::hle_open_sc_manager_w`.
//! - `ChangeServiceConfig2A` widens `SERVICE_DESCRIPTIONA` when
//!   `dwInfoLevel == SERVICE_CONFIG_DESCRIPTION (1)` and delegates to
//!   `cli_batch16_ext::hle_change_service_config2_w`.
//! - `DialogBoxIndirectParamA` delegates directly to
//!   `default_os_ext().godot_user32_final_a_m.dialog_box_indirect_param_w`
//!   (identical `DLGTEMPLATE` / `DLGTEMPLATEEX` header layout).
//!
//! Zero external crates, pure Rust `std` only. Zero host service-control,
//! ETW manifest, or host socket-notification escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-changeserviceconfig2a
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-openscmanagera
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/tdh/nf-tdh-tdhloadmanifestfrombinary
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-dialogboxindirectparama
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsock2/nf-winsock2-processsocketnotifications

use std::ffi::c_void;
use std::ptr;

use super::{
    cli_batch15_ext, cli_batch16_ext, default_os_ext, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER,
};
use crate::resolver::ImportResolution;

const ADVAPI32_DLL: &str = "advapi32.dll";
const TDH_DLL: &str = "tdh.dll";
const USER32_DLL: &str = "user32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NOT_SUPPORTED: u32 = 50;
const SERVICE_CONFIG_DESCRIPTION: u32 = 1;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb49_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb49_abi_fn {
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

unsafe fn read_cstr_to_utf16_nul(p: *const u8, limit: usize) -> Option<Vec<u16>> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..limit {
        let b = unsafe { ptr::read_unaligned(p.add(i)) };
        if b == 0 {
            let text = String::from_utf8_lossy(&bytes);
            let mut wide: Vec<u16> = text.encode_utf16().collect();
            wide.push(0);
            return Some(wide);
        }
        bytes.push(b);
    }
    None
}

unsafe fn has_non_empty_wstr(p: *const u16, limit: usize) -> bool {
    if !is_valid_ptr(p) {
        return false;
    }
    if unsafe { ptr::read_unaligned(p) } == 0 {
        return false;
    }
    for i in 1..limit {
        if unsafe { ptr::read_unaligned(p.add(i)) } == 0 {
            return true;
        }
    }
    false
}

// ---- 1. `advapi32.dll` (ANSI SCM wrappers delegating to sandboxed W implementations) ----

// `SC_HANDLE OpenSCManagerA(LPCSTR lpMachineName, LPCSTR lpDatabaseName, DWORD dwDesiredAccess)`
hcb49_abi_fn!(pub hle_open_sc_manager_a(
    lp_machine_name: *const u8,
    lp_database_name: *const u8,
    dw_desired_access: u32,
) -> *mut c_void {
    let machine_w = if lp_machine_name.is_null() {
        None
    } else {
        match unsafe { read_cstr_to_utf16_nul(lp_machine_name, 512) } {
            Some(v) => Some(v),
            None => {
                set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            }
        }
    };
    let db_w = if lp_database_name.is_null() {
        None
    } else {
        match unsafe { read_cstr_to_utf16_nul(lp_database_name, 512) } {
            Some(v) => Some(v),
            None => {
                set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            }
        }
    };
    let m_ptr = machine_w.as_ref().map_or(ptr::null(), Vec::as_ptr);
    let d_ptr = db_w.as_ref().map_or(ptr::null(), Vec::as_ptr);
    unsafe { cli_batch15_ext::hle_open_sc_manager_w(m_ptr, d_ptr, dw_desired_access) }
});

// `BOOL ChangeServiceConfig2A(SC_HANDLE hService, DWORD dwInfoLevel, LPVOID lpInfo)`
hcb49_abi_fn!(pub hle_change_service_config2_a(
    h_service: *mut c_void,
    dw_info_level: u32,
    lp_info: *const u8,
) -> i32 {
    if dw_info_level == SERVICE_CONFIG_DESCRIPTION && is_valid_ptr(lp_info) {
        // SERVICE_DESCRIPTIONA has a single `LPSTR lpDescription` field.
        let desc_a = unsafe { ptr::read_unaligned(lp_info.cast::<*const u8>()) };
        let desc_w = if desc_a.is_null() {
            None
        } else {
            unsafe { read_cstr_to_utf16_nul(desc_a, 4096) }
        };
        let desc_w_ptr: *const u16 = desc_w.as_ref().map_or(ptr::null(), Vec::as_ptr);
        return unsafe {
            cli_batch16_ext::hle_change_service_config2_w(
                h_service,
                dw_info_level,
                (&desc_w_ptr as *const *const u16).cast::<u8>(),
            )
        };
    }
    unsafe { cli_batch16_ext::hle_change_service_config2_w(h_service, dw_info_level, lp_info) }
});

// ---- 2. `tdh.dll` (ETW Trace Data Helper, sandboxed) ----

// `TDHSTATUS TdhLoadManifestFromBinary(PWSTR BinaryPath)`
hcb49_abi_fn!(pub hle_tdh_load_manifest_from_binary(binary_path: *const u16) -> u32 {
    if !(unsafe { has_non_empty_wstr(binary_path, 4096) }) {
        return ERROR_INVALID_PARAMETER;
    }
    // Sandboxed: never load host PE ETW instrumentation manifests.
    ERROR_FILE_NOT_FOUND
});

// ---- 3. `user32.dll` (ANSI indirect modal dialog delegating to W implementation) ----

// `INT_PTR DialogBoxIndirectParamA(HINSTANCE hInstance, LPCDLGTEMPLATEA hDialogTemplate, HWND hWndParent, DLGPROC lpDialogFunc, LPARAM dwInitParam)`
hcb49_abi_fn!(pub hle_dialog_box_indirect_param_a(
    h_instance: *mut c_void,
    h_dialog_template: *const c_void,
    h_wnd_parent: *mut c_void,
    lp_dialog_func: usize,
    dw_init_param: isize,
) -> isize {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .dialog_box_indirect_param_w(
                h_instance,
                h_dialog_template,
                h_wnd_parent,
                lp_dialog_func,
                dw_init_param,
            )
    }
});

// ---- 4. `ws2_32.dll` (Windows 11 IOCP socket notifications, sandboxed) ----

// `DWORD WSAAPI ProcessSocketNotifications(HANDLE completionPort, UINT32 registrationCount, SOCK_NOTIFY_REGISTRATION *registrationInfos, UINT32 timeoutMs, ULONG completionCount, OVERLAPPED_ENTRY *completionPortEntries, UINT32 *receivedEntryCount)`
hcb49_abi_fn!(pub hle_process_socket_notifications(
    completion_port: *mut c_void,
    registration_count: u32,
    registration_infos: *mut c_void,
    _timeout_ms: u32,
    completion_count: u32,
    completion_port_entries: *mut c_void,
    received_entry_count: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(received_entry_count) {
        unsafe { ptr::write_unaligned(received_entry_count, 0) };
    }
    if completion_port.is_null()
        || (registration_count > 0 && !is_valid_mut_ptr(registration_infos))
        || (completion_count > 0 && !is_valid_mut_ptr(completion_port_entries))
    {
        return ERROR_INVALID_PARAMETER;
    }
    // Sandboxed: Windows 11 ProcessSocketNotifications is not backed by host IOCP.
    ERROR_NOT_SUPPORTED
});

/// Resolves a `human_cpp_batch49` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "ChangeServiceConfig2A") => {
            hle_change_service_config2_a as *const () as usize
        }
        (ADVAPI32_DLL, "OpenSCManagerA") => hle_open_sc_manager_a as *const () as usize,
        (TDH_DLL, "TdhLoadManifestFromBinary") => {
            hle_tdh_load_manifest_from_binary as *const () as usize
        }
        (USER32_DLL, "DialogBoxIndirectParamA") => {
            hle_dialog_box_indirect_param_a as *const () as usize
        }
        (WS2_32_DLL, "ProcessSocketNotifications") => {
            hle_process_socket_notifications as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch49` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch49_exports_resolve_cleanly() {
        let expected = [
            (ADVAPI32_DLL, "ChangeServiceConfig2A"),
            (ADVAPI32_DLL, "OpenSCManagerA"),
            (TDH_DLL, "TdhLoadManifestFromBinary"),
            (USER32_DLL, "DialogBoxIndirectParamA"),
            (WS2_32_DLL, "ProcessSocketNotifications"),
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
    fn batch49_scm_tdh_dialog_and_ws2_contracts() {
        let fake_h = 0x1234_9000usize as *mut c_void;
        unsafe {
            // OpenSCManagerA accepts localhost/null and rejects remote machines.
            let h_scm = hle_open_sc_manager_a(ptr::null(), ptr::null(), 0);
            assert!(!h_scm.is_null());
            let _ = cli_batch15_ext::hle_close_service_handle(h_scm);

            let local = b"localhost\0";
            let h_local = hle_open_sc_manager_a(local.as_ptr(), ptr::null(), 0);
            assert!(!h_local.is_null());
            let _ = cli_batch15_ext::hle_close_service_handle(h_local);

            let remote = b"\\\\remote-host\0";
            assert!(hle_open_sc_manager_a(remote.as_ptr(), ptr::null(), 0).is_null());

            // ChangeServiceConfig2A rejects unknown service handles cleanly.
            let desc = b"CivetWeb Service\0";
            let desc_ptr = desc.as_ptr();
            assert_eq!(
                hle_change_service_config2_a(
                    fake_h,
                    SERVICE_CONFIG_DESCRIPTION,
                    (&desc_ptr as *const *const u8).cast::<u8>(),
                ),
                0
            );

            // TdhLoadManifestFromBinary validates path and returns sandboxed ERROR_FILE_NOT_FOUND.
            assert_eq!(
                hle_tdh_load_manifest_from_binary(ptr::null()),
                ERROR_INVALID_PARAMETER
            );
            let empty_w: [u16; 1] = [0];
            assert_eq!(
                hle_tdh_load_manifest_from_binary(empty_w.as_ptr()),
                ERROR_INVALID_PARAMETER
            );
            let path_w: [u16; 10] = [
                b'a' as u16,
                b'p' as u16,
                b'p' as u16,
                b'.' as u16,
                b'e' as u16,
                b'x' as u16,
                b'e' as u16,
                0,
                0,
                0,
            ];
            assert_eq!(
                hle_tdh_load_manifest_from_binary(path_w.as_ptr()),
                ERROR_FILE_NOT_FOUND
            );

            // DialogBoxIndirectParamA rejects invalid template pointers with -1.
            assert_eq!(
                hle_dialog_box_indirect_param_a(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    0
                ),
                -1
            );

            // ProcessSocketNotifications validates parameters and reports ERROR_NOT_SUPPORTED.
            let mut received = 77u32;
            assert_eq!(
                hle_process_socket_notifications(
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    &mut received
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(received, 0);

            received = 55;
            assert_eq!(
                hle_process_socket_notifications(
                    fake_h,
                    1,
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    &mut received
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(received, 0);

            received = 33;
            assert_eq!(
                hle_process_socket_notifications(
                    fake_h,
                    0,
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    &mut received
                ),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(received, 0);
        }
    }
}
