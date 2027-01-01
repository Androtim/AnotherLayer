//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch48`) for Entry #919
//! (M12 Batch 48 real human-written Win64 app compatibility verification on Linux):
//! - `PowerShell/Win32-OpenSSH` `10.4.0.0p1-Preview` (`BSD`/OpenSSH, C Win32 suite, 14 exes)
//! - `tporadowski/redis` `v5.0.14.1` (`BSD-3-Clause`, C/C++ MSVC suite, 5 exes)
//! - `nssm` `2.24` (`Public Domain`, C++ Win32 service manager `win64/nssm.exe`)
//! - Plus out-of-the-box verified PE64 suites: `MediaArea/MediaInfo` `25.04`
//!   (`BSD-2-Clause`, C++ MSVC), `nim-lang/Nim` `2.2.2` (`MIT`, Nim/C suite),
//!   `tenable/terrascan` `v1.19.9` (`Apache-2.0`, Go), and `sigstore/cosign` `v3.1.7`
//!   (`Apache-2.0`, Go).
//!
//! Exports implemented here (24 unique exports across 4 DLL groups, zero
//! duplicates with earlier batches; delegates `advapi32.dll!RegCreateKeyA` and
//! `advapi32.dll!RegDeleteKeyExA` to `default_os_ext().advapi32`, and
//! `kernel32.dll!GetStringTypeA` to `sdl3_raylib_wgpu`'s `GetStringTypeW`):
//! - `advapi32.dll` (15): `CreateServiceA`, `EnumServicesStatusW`,
//!   `GetNamedSecurityInfoA`, `GetServiceDisplayNameW`, `GetServiceKeyNameW`,
//!   `InitializeSid`, `LsaEnumerateAccountRights`, `LsaLookupNames`,
//!   `LsaManageSidNameMapping`, `OpenServiceA`, `RegCreateKeyA`, `RegDeleteKeyExA`,
//!   `RegisterServiceCtrlHandlerExA`, `SetNamedSecurityInfoA`, `StartServiceA`
//! - `kernel32.dll` / `kernelbase.dll` (2): `GetStringTypeA`,
//!   `ScrollConsoleScreenBufferA`
//! - `secur32.dll` / `sspicli.dll` (5): `LsaConnectUntrusted`,
//!   `LsaDeregisterLogonProcess`, `LsaLogonUser`, `LsaLookupAuthenticationPackage`,
//!   `LsaRegisterLogonProcess`
//! - `userenv.dll` (2): `LoadUserProfileW`, `UnloadUserProfile`
//!
//! Zero external crates, pure Rust `std` only. Zero host service-control,
//! LSA logon/policy, ACL, or user-profile escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-createservicea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-enumservicesstatusw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/aclapi/nf-aclapi-getnamedsecurityinfoa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-getservicedisplaynamew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-getservicekeynamew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-initializesid
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsaenumerateaccountrights
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsalookupnames
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsamanagesidnamemapping
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-openservicea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-regcreatekeya
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-regdeletekeyexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-registerservicectrlhandlerexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/aclapi/nf-aclapi-setnamedsecurityinfoa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsvc/nf-winsvc-startservicea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/stringapiset/nf-stringapiset-getstringtypew
// Spec: https://learn.microsoft.com/en-us/windows/console/scrollconsolescreenbuffer
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsaconnectuntrusted
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsaderegisterlogonprocess
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsalogonuser
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsalookupauthenticationpackage
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsaregisterlogonprocess
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/userenv/nf-userenv-loaduserprofilew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/userenv/nf-userenv-unloaduserprofile

use std::ffi::c_void;
use std::ptr;

use super::{
    default_os_ext, sdl3_raylib_wgpu, ERROR_ACCESS_DENIED, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, NTSTATUS_INVALID_HANDLE, NTSTATUS_INVALID_PARAMETER,
};
use crate::resolver::ImportResolution;

const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const SECUR32_DLL: &str = "secur32.dll";
const SSPICLI_DLL: &str = "sspicli.dll";
const USERENV_DLL: &str = "userenv.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_ANSI_LEN: usize = 65536;
const SID_REVISION: u8 = 1;
const SID_MAX_SUB_AUTHORITIES: u8 = 15;

const ERROR_SERVICE_DOES_NOT_EXIST: u32 = 1060;
const ERROR_FAILED_SERVICE_CONTROLLER_CONNECT: u32 = 1063;

const STATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;
const STATUS_LOGON_FAILURE: i32 = 0xC000_006Du32 as i32;
const STATUS_NONE_MAPPED: i32 = 0xC000_0073u32 as i32;
const STATUS_NO_SUCH_PACKAGE: i32 = 0xC000_00FEu32 as i32;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb48_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb48_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type GetStringTypeWFn = unsafe extern "win64" fn(u32, *const u16, i32, *mut u16) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type GetStringTypeWFn = unsafe extern "system" fn(u32, *const u16, i32, *mut u16) -> i32;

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

unsafe fn has_non_empty_wstr(p: *const u16, limit: usize) -> bool {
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

unsafe fn read_cstr_lossy(p: *const u8, limit: usize) -> String {
    if !is_valid_ptr(p) {
        return String::new();
    }
    let mut bytes = Vec::new();
    for i in 0..limit {
        let b = unsafe { ptr::read_unaligned(p.add(i)) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

// ---- 1. `advapi32.dll` (SCM, Security/SID, LSA Policy, Registry) ----

// `SC_HANDLE CreateServiceA(SC_HANDLE hSCManager, LPCSTR lpServiceName, ...)`
hcb48_abi_fn!(pub hle_create_service_a(
    h_sc_manager: *mut c_void,
    lp_service_name: *const u8,
    _lp_display_name: *const u8,
    _dw_desired_access: u32,
    _dw_service_type: u32,
    _dw_start_type: u32,
    _dw_error_control: u32,
    _lp_binary_path_name: *const u8,
    _lp_load_order_group: *const u8,
    _lpdw_tag_id: *mut u32,
    _lp_dependencies: *const u8,
    _lp_service_start_name: *const u8,
    _lp_password: *const u8,
) -> *mut c_void {
    if h_sc_manager.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    }
    if !(unsafe { has_non_empty_cstr(lp_service_name, 512) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // Sandboxed: never install services into the host Service Control Manager.
    set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

// `SC_HANDLE OpenServiceA(SC_HANDLE hSCManager, LPCSTR lpServiceName, DWORD dwDesiredAccess)`
hcb48_abi_fn!(pub hle_open_service_a(
    h_sc_manager: *mut c_void,
    lp_service_name: *const u8,
    _dw_desired_access: u32,
) -> *mut c_void {
    if h_sc_manager.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    }
    if !(unsafe { has_non_empty_cstr(lp_service_name, 512) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    ptr::null_mut()
});

// `BOOL StartServiceA(SC_HANDLE hService, DWORD dwNumServiceArgs, LPCSTR *lpServiceArgVectors)`
hcb48_abi_fn!(pub hle_start_service_a(
    h_service: *mut c_void,
    _dw_num_service_args: u32,
    _lp_service_arg_vectors: *const *const u8,
) -> i32 {
    if h_service.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// `SERVICE_STATUS_HANDLE RegisterServiceCtrlHandlerExA(LPCSTR lpServiceName, LPHANDLER_FUNCTION_EX lpHandlerProc, LPVOID lpContext)`
hcb48_abi_fn!(pub hle_register_service_ctrl_handler_ex_a(
    lp_service_name: *const u8,
    lp_handler_proc: *const c_void,
    _lp_context: *mut c_void,
) -> *mut c_void {
    if !(unsafe { has_non_empty_cstr(lp_service_name, 512) }) || lp_handler_proc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_FAILED_SERVICE_CONTROLLER_CONNECT);
    ptr::null_mut()
});

// `BOOL EnumServicesStatusW(SC_HANDLE hSCManager, DWORD dwServiceType, DWORD dwServiceState, LPENUM_SERVICE_STATUSW lpServices, DWORD cbBufSize, LPDWORD pcbBytesNeeded, LPDWORD lpServicesReturned, LPDWORD lpResumeHandle)`
hcb48_abi_fn!(pub hle_enum_services_status_w(
    h_sc_manager: *mut c_void,
    _dw_service_type: u32,
    _dw_service_state: u32,
    _lp_services: *mut c_void,
    _cb_buf_size: u32,
    pcb_bytes_needed: *mut u32,
    lp_services_returned: *mut u32,
    lp_resume_handle: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_bytes_needed) {
        unsafe { ptr::write_unaligned(pcb_bytes_needed, 0) };
    }
    if is_valid_mut_ptr(lp_services_returned) {
        unsafe { ptr::write_unaligned(lp_services_returned, 0) };
    }
    if is_valid_mut_ptr(lp_resume_handle) {
        unsafe { ptr::write_unaligned(lp_resume_handle, 0) };
    }
    if h_sc_manager.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(ERROR_ACCESS_DENIED);
    }
    0
});

// `BOOL GetServiceDisplayNameW(SC_HANDLE hSCManager, LPCWSTR lpServiceName, LPWSTR lpDisplayName, LPDWORD lpcchBuffer)`
hcb48_abi_fn!(pub hle_get_service_display_name_w(
    h_sc_manager: *mut c_void,
    lp_service_name: *const u16,
    _lp_display_name: *mut u16,
    lpcch_buffer: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(lpcch_buffer) {
        unsafe { ptr::write_unaligned(lpcch_buffer, 0) };
    }
    if h_sc_manager.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !(unsafe { has_non_empty_wstr(lp_service_name, 512) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    0
});

// `BOOL GetServiceKeyNameW(SC_HANDLE hSCManager, LPCWSTR lpDisplayName, LPWSTR lpServiceName, LPDWORD lpcchBuffer)`
hcb48_abi_fn!(pub hle_get_service_key_name_w(
    h_sc_manager: *mut c_void,
    lp_display_name: *const u16,
    _lp_service_name: *mut u16,
    lpcch_buffer: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(lpcch_buffer) {
        unsafe { ptr::write_unaligned(lpcch_buffer, 0) };
    }
    if h_sc_manager.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !(unsafe { has_non_empty_wstr(lp_display_name, 512) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    0
});

// `BOOL InitializeSid(PSID Sid, PSID_IDENTIFIER_AUTHORITY pIdentifierAuthority, BYTE nSubAuthorityCount)`
// Pure in-memory SID header initialization matching the Windows SDK `SID` layout:
// byte 0: Revision (1), byte 1: SubAuthorityCount (0..=15),
// bytes 2..8: IdentifierAuthority (6 bytes), bytes 8..8+4*count: SubAuthority DWORDs.
hcb48_abi_fn!(pub hle_initialize_sid(
    sid: *mut u8,
    p_identifier_authority: *const u8,
    n_sub_authority_count: u8,
) -> i32 {
    if !is_valid_mut_ptr(sid)
        || !is_valid_ptr(p_identifier_authority)
        || n_sub_authority_count > SID_MAX_SUB_AUTHORITIES
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        ptr::write_unaligned(sid, SID_REVISION);
        ptr::write_unaligned(sid.add(1), n_sub_authority_count);
        ptr::copy_nonoverlapping(p_identifier_authority, sid.add(2), 6);
        let sub_bytes = (n_sub_authority_count as usize) * 4;
        if sub_bytes > 0 {
            ptr::write_bytes(sid.add(8), 0, sub_bytes);
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `DWORD GetNamedSecurityInfoA(LPCSTR pObjectName, SE_OBJECT_TYPE ObjectType, SECURITY_INFORMATION SecurityInfo, PSID *ppsidOwner, PSID *ppsidGroup, PACL *ppDacl, PACL *ppSacl, PSECURITY_DESCRIPTOR *ppSecurityDescriptor)`
hcb48_abi_fn!(pub hle_get_named_security_info_a(
    p_object_name: *const u8,
    _object_type: u32,
    _security_info: u32,
    ppsid_owner: *mut *mut c_void,
    ppsid_group: *mut *mut c_void,
    pp_dacl: *mut *mut c_void,
    pp_sacl: *mut *mut c_void,
    pp_security_descriptor: *mut *mut c_void,
) -> u32 {
    for out in [
        ppsid_owner,
        ppsid_group,
        pp_dacl,
        pp_sacl,
        pp_security_descriptor,
    ] {
        if is_valid_mut_ptr(out) {
            unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
        }
    }
    if !(unsafe { has_non_empty_cstr(p_object_name, 4096) }) {
        return ERROR_INVALID_PARAMETER;
    }
    // Sandboxed: never query host OS ACLs or security descriptors.
    ERROR_ACCESS_DENIED
});

// `DWORD SetNamedSecurityInfoA(LPSTR pObjectName, SE_OBJECT_TYPE ObjectType, SECURITY_INFORMATION SecurityInfo, PSID psidOwner, PSID psidGroup, PACL pDacl, PACL pSacl)`
hcb48_abi_fn!(pub hle_set_named_security_info_a(
    p_object_name: *const u8,
    _object_type: u32,
    _security_info: u32,
    _psid_owner: *mut c_void,
    _psid_group: *mut c_void,
    _p_dacl: *mut c_void,
    _p_sacl: *mut c_void,
) -> u32 {
    if !(unsafe { has_non_empty_cstr(p_object_name, 4096) }) {
        return ERROR_INVALID_PARAMETER;
    }
    // Sandboxed: never modify host OS ACLs or ownership.
    ERROR_ACCESS_DENIED
});

// `NTSTATUS LsaEnumerateAccountRights(LSA_HANDLE PolicyHandle, PSID AccountSid, PLSA_UNICODE_STRING *UserRights, PULONG CountOfRights)`
hcb48_abi_fn!(pub hle_lsa_enumerate_account_rights(
    policy_handle: *mut c_void,
    account_sid: *const c_void,
    user_rights: *mut *mut c_void,
    count_of_rights: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(user_rights) {
        unsafe { ptr::write_unaligned(user_rights, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(count_of_rights) {
        unsafe { ptr::write_unaligned(count_of_rights, 0) };
    }
    if policy_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_ptr(account_sid) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    STATUS_ACCESS_DENIED
});

// `NTSTATUS LsaLookupNames(LSA_HANDLE PolicyHandle, ULONG Count, PLSA_UNICODE_STRING Names, PLSA_REFERENCED_DOMAIN_LIST *ReferencedDomains, PLSA_TRANSLATED_SID *Sids)`
hcb48_abi_fn!(pub hle_lsa_lookup_names(
    policy_handle: *mut c_void,
    _count: u32,
    names: *const c_void,
    referenced_domains: *mut *mut c_void,
    sids: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(referenced_domains) {
        unsafe { ptr::write_unaligned(referenced_domains, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(sids) {
        unsafe { ptr::write_unaligned(sids, ptr::null_mut()) };
    }
    if policy_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_ptr(names) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    STATUS_NONE_MAPPED
});

// `NTSTATUS LsaManageSidNameMapping(LSA_SID_NAME_MAPPING_OPERATION_TYPE OperationType, PLSA_SID_NAME_MAPPING_OPERATION_INPUT OperationInput, PLSA_SID_NAME_MAPPING_OPERATION_OUTPUT *OperationOutput)`
hcb48_abi_fn!(pub hle_lsa_manage_sid_name_mapping(
    _operation_type: u32,
    operation_input: *const c_void,
    operation_output: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(operation_output) {
        unsafe { ptr::write_unaligned(operation_output, ptr::null_mut()) };
    }
    if !is_valid_ptr(operation_input) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    STATUS_ACCESS_DENIED
});

// `LSTATUS RegCreateKeyA(HKEY hKey, LPCSTR lpSubKey, PHKEY phkResult)`
// Delegates directly to the existing sandboxed `default_os_ext().advapi32.reg_create_key`.
hcb48_abi_fn!(pub hle_reg_create_key_a(
    h_key: usize,
    lp_sub_key: *const u8,
    phk_result: *mut usize,
) -> i32 {
    if !is_valid_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let sub = if lp_sub_key.is_null() {
        String::new()
    } else if !is_valid_ptr(lp_sub_key) {
        return ERROR_INVALID_PARAMETER as i32;
    } else {
        unsafe { read_cstr_lossy(lp_sub_key, 4096) }
    };
    let ctx = default_os_ext();
    match ctx.advapi32.reg_create_key(h_key, &sub, false, ctx.recorder()) {
        Ok((new_key, _disp)) => {
            unsafe { ptr::write_unaligned(phk_result, new_key) };
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

// `LSTATUS RegDeleteKeyExA(HKEY hKey, LPCSTR lpSubKey, REGSAM samDesired, DWORD Reserved)`
// Delegates directly to the existing sandboxed `default_os_ext().advapi32.reg_delete_key`.
hcb48_abi_fn!(pub hle_reg_delete_key_ex_a(
    h_key: usize,
    lp_sub_key: *const u8,
    _sam_desired: u32,
    reserved: u32,
) -> i32 {
    if reserved != 0 || !is_valid_ptr(lp_sub_key) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let sub = unsafe { read_cstr_lossy(lp_sub_key, 4096) };
    let ctx = default_os_ext();
    ctx.advapi32
        .reg_delete_key(h_key, Some(&sub), ctx.recorder()) as i32
});

// ---- 2. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL GetStringTypeA(LCID Locale, DWORD dwInfoType, LPCSTR lpSrcStr, int cchSrc, LPWORD lpCharType)`
// Widens bounded ANSI bytes to UTF-16 and delegates classification to `sdl3_raylib_wgpu`'s `GetStringTypeW`.
hcb48_abi_fn!(pub hle_get_string_type_a(
    _locale: u32,
    dw_info_type: u32,
    lp_src_str: *const u8,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    if cch_src == 0 || !is_valid_ptr(lp_src_str) || !is_valid_mut_ptr(lp_char_type) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(get_w_addr) = sdl3_raylib_wgpu::lookup_export(KERNEL32_DLL, "GetStringTypeW") else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let wide: Vec<u16> = if cch_src < 0 {
        let mut out = Vec::new();
        for i in 0..MAX_ANSI_LEN {
            let b = unsafe { ptr::read_unaligned(lp_src_str.add(i)) };
            out.push(b as u16);
            if b == 0 {
                break;
            }
        }
        out
    } else {
        let n = (cch_src as usize).min(MAX_ANSI_LEN);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(unsafe { ptr::read_unaligned(lp_src_str.add(i)) } as u16);
        }
        out
    };
    let get_w: GetStringTypeWFn = unsafe { std::mem::transmute(get_w_addr as usize) };
    unsafe { get_w(dw_info_type, wide.as_ptr(), wide.len() as i32, lp_char_type) }
});

// `BOOL ScrollConsoleScreenBufferA(HANDLE hConsoleOutput, const SMALL_RECT *lpScrollRectangle, const SMALL_RECT *lpClipRectangle, COORD dwDestinationOrigin, const CHAR_INFO *lpFill)`
hcb48_abi_fn!(pub hle_scroll_console_screen_buffer_a(
    h_console_output: *mut c_void,
    lp_scroll_rectangle: *const c_void,
    _lp_clip_rectangle: *const c_void,
    _dw_destination_origin: u32,
    lp_fill: *const c_void,
) -> i32 {
    if !is_valid_ptr(lp_scroll_rectangle) || !is_valid_ptr(lp_fill) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !default_os_ext()
        .cli_batch_ext
        .is_console_output_handle(h_console_output)
    {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. `secur32.dll` / `sspicli.dll` (LSA Authentication, sandboxed) ----

// `NTSTATUS LsaConnectUntrusted(PHANDLE LsaHandle)`
hcb48_abi_fn!(pub hle_lsa_connect_untrusted(lsa_handle: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(lsa_handle) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(lsa_handle, ptr::null_mut()) };
    STATUS_ACCESS_DENIED
});

// `NTSTATUS LsaRegisterLogonProcess(PLSA_STRING LogonProcessName, PHANDLE LsaHandle, PLSA_OPERATIONAL_MODE SecurityMode)`
hcb48_abi_fn!(pub hle_lsa_register_logon_process(
    logon_process_name: *const c_void,
    lsa_handle: *mut *mut c_void,
    security_mode: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(lsa_handle) {
        unsafe { ptr::write_unaligned(lsa_handle, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(security_mode) {
        unsafe { ptr::write_unaligned(security_mode, 0) };
    }
    if !is_valid_ptr(logon_process_name) || !is_valid_mut_ptr(lsa_handle) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    STATUS_ACCESS_DENIED
});

// `NTSTATUS LsaDeregisterLogonProcess(HANDLE LsaHandle)`
hcb48_abi_fn!(pub hle_lsa_deregister_logon_process(_lsa_handle: *mut c_void) -> i32 {
    NTSTATUS_INVALID_HANDLE
});

// `NTSTATUS LsaLookupAuthenticationPackage(HANDLE LsaHandle, PLSA_STRING PackageName, PULONG AuthenticationPackage)`
hcb48_abi_fn!(pub hle_lsa_lookup_authentication_package(
    lsa_handle: *mut c_void,
    package_name: *const c_void,
    authentication_package: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(authentication_package) {
        unsafe { ptr::write_unaligned(authentication_package, 0) };
    }
    if lsa_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_ptr(package_name) || !is_valid_mut_ptr(authentication_package) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    STATUS_NO_SUCH_PACKAGE
});

// `NTSTATUS LsaLogonUser(HANDLE LsaHandle, ...)`
hcb48_abi_fn!(pub hle_lsa_logon_user(
    lsa_handle: *mut c_void,
    _origin_name: *const c_void,
    _logon_type: u32,
    _authentication_package: u32,
    _authentication_information: *const c_void,
    _authentication_information_length: u32,
    _local_groups: *const c_void,
    _source_context: *const c_void,
    profile_buffer: *mut *mut c_void,
    profile_buffer_length: *mut u32,
    logon_id: *mut u64,
    token: *mut *mut c_void,
    quotas: *mut c_void,
    sub_status: *mut i32,
) -> i32 {
    if is_valid_mut_ptr(profile_buffer) {
        unsafe { ptr::write_unaligned(profile_buffer, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(profile_buffer_length) {
        unsafe { ptr::write_unaligned(profile_buffer_length, 0) };
    }
    if is_valid_mut_ptr(logon_id) {
        unsafe { ptr::write_unaligned(logon_id, 0) };
    }
    if is_valid_mut_ptr(token) {
        unsafe { ptr::write_unaligned(token, ptr::null_mut()) };
    }
    let _ = quotas;
    if is_valid_mut_ptr(sub_status) {
        unsafe { ptr::write_unaligned(sub_status, STATUS_LOGON_FAILURE) };
    }
    if lsa_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    STATUS_LOGON_FAILURE
});

// ---- 4. `userenv.dll` (User Profile loading, sandboxed) ----

// `BOOL LoadUserProfileW(HANDLE hToken, LPPROFILEINFOW lpProfileInfo)`
hcb48_abi_fn!(pub hle_load_user_profile_w(
    h_token: *mut c_void,
    lp_profile_info: *mut c_void,
) -> i32 {
    if h_token.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(lp_profile_info) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// `BOOL UnloadUserProfile(HANDLE hToken, HANDLE hProfile)`
hcb48_abi_fn!(pub hle_unload_user_profile(
    h_token: *mut c_void,
    _h_profile: *mut c_void,
) -> i32 {
    if h_token.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

/// Resolves a `human_cpp_batch48` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "CreateServiceA") => hle_create_service_a as *const () as usize,
        (ADVAPI32_DLL, "EnumServicesStatusW") => hle_enum_services_status_w as *const () as usize,
        (ADVAPI32_DLL, "GetNamedSecurityInfoA") => {
            hle_get_named_security_info_a as *const () as usize
        }
        (ADVAPI32_DLL, "GetServiceDisplayNameW") => {
            hle_get_service_display_name_w as *const () as usize
        }
        (ADVAPI32_DLL, "GetServiceKeyNameW") => hle_get_service_key_name_w as *const () as usize,
        (ADVAPI32_DLL, "InitializeSid") => hle_initialize_sid as *const () as usize,
        (ADVAPI32_DLL, "LsaEnumerateAccountRights") => {
            hle_lsa_enumerate_account_rights as *const () as usize
        }
        (ADVAPI32_DLL, "LsaLookupNames") => hle_lsa_lookup_names as *const () as usize,
        (ADVAPI32_DLL, "LsaManageSidNameMapping") => {
            hle_lsa_manage_sid_name_mapping as *const () as usize
        }
        (ADVAPI32_DLL, "OpenServiceA") => hle_open_service_a as *const () as usize,
        (ADVAPI32_DLL, "RegCreateKeyA") => hle_reg_create_key_a as *const () as usize,
        (ADVAPI32_DLL, "RegDeleteKeyExA") => hle_reg_delete_key_ex_a as *const () as usize,
        (ADVAPI32_DLL, "RegisterServiceCtrlHandlerExA") => {
            hle_register_service_ctrl_handler_ex_a as *const () as usize
        }
        (ADVAPI32_DLL, "SetNamedSecurityInfoA") => {
            hle_set_named_security_info_a as *const () as usize
        }
        (ADVAPI32_DLL, "StartServiceA") => hle_start_service_a as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetStringTypeA") => {
            hle_get_string_type_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ScrollConsoleScreenBufferA") => {
            hle_scroll_console_screen_buffer_a as *const () as usize
        }
        (SECUR32_DLL | SSPICLI_DLL, "LsaConnectUntrusted") => {
            hle_lsa_connect_untrusted as *const () as usize
        }
        (SECUR32_DLL | SSPICLI_DLL, "LsaDeregisterLogonProcess") => {
            hle_lsa_deregister_logon_process as *const () as usize
        }
        (SECUR32_DLL | SSPICLI_DLL, "LsaLogonUser") => hle_lsa_logon_user as *const () as usize,
        (SECUR32_DLL | SSPICLI_DLL, "LsaLookupAuthenticationPackage") => {
            hle_lsa_lookup_authentication_package as *const () as usize
        }
        (SECUR32_DLL | SSPICLI_DLL, "LsaRegisterLogonProcess") => {
            hle_lsa_register_logon_process as *const () as usize
        }
        (USERENV_DLL, "LoadUserProfileW") => hle_load_user_profile_w as *const () as usize,
        (USERENV_DLL, "UnloadUserProfile") => hle_unload_user_profile as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch48` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch48_exports_resolve_cleanly() {
        let expected = [
            (ADVAPI32_DLL, "CreateServiceA"),
            (ADVAPI32_DLL, "EnumServicesStatusW"),
            (ADVAPI32_DLL, "GetNamedSecurityInfoA"),
            (ADVAPI32_DLL, "GetServiceDisplayNameW"),
            (ADVAPI32_DLL, "GetServiceKeyNameW"),
            (ADVAPI32_DLL, "InitializeSid"),
            (ADVAPI32_DLL, "LsaEnumerateAccountRights"),
            (ADVAPI32_DLL, "LsaLookupNames"),
            (ADVAPI32_DLL, "LsaManageSidNameMapping"),
            (ADVAPI32_DLL, "OpenServiceA"),
            (ADVAPI32_DLL, "RegCreateKeyA"),
            (ADVAPI32_DLL, "RegDeleteKeyExA"),
            (ADVAPI32_DLL, "RegisterServiceCtrlHandlerExA"),
            (ADVAPI32_DLL, "SetNamedSecurityInfoA"),
            (ADVAPI32_DLL, "StartServiceA"),
            (KERNEL32_DLL, "GetStringTypeA"),
            (KERNEL32_DLL, "ScrollConsoleScreenBufferA"),
            (KERNELBASE_DLL, "GetStringTypeA"),
            (KERNELBASE_DLL, "ScrollConsoleScreenBufferA"),
            (SECUR32_DLL, "LsaConnectUntrusted"),
            (SECUR32_DLL, "LsaDeregisterLogonProcess"),
            (SECUR32_DLL, "LsaLogonUser"),
            (SECUR32_DLL, "LsaLookupAuthenticationPackage"),
            (SECUR32_DLL, "LsaRegisterLogonProcess"),
            (SSPICLI_DLL, "LsaConnectUntrusted"),
            (USERENV_DLL, "LoadUserProfileW"),
            (USERENV_DLL, "UnloadUserProfile"),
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
    fn batch48_sid_registry_ctype_and_sandbox_behavior() {
        let fake_h = 0x1234_8000usize as *mut c_void;
        let sample_a = b"OpenSSHTest\0";
        let sample_w: [u16; 5] = [b'n' as u16, b's' as u16, b's' as u16, b'm' as u16, 0];

        unsafe {
            // InitializeSid layout verification (NT Authority {0,0,0,0,0,5}, 2 sub-authorities).
            let auth = [0u8, 0, 0, 0, 0, 5];
            let mut sid_buf = [0xAAu8; 20];
            assert_eq!(
                hle_initialize_sid(sid_buf.as_mut_ptr(), auth.as_ptr(), 2),
                1
            );
            assert_eq!(sid_buf[0], SID_REVISION);
            assert_eq!(sid_buf[1], 2);
            assert_eq!(&sid_buf[2..8], &auth);
            assert_eq!(&sid_buf[8..16], &[0u8; 8]);
            assert_eq!(
                hle_initialize_sid(sid_buf.as_mut_ptr(), auth.as_ptr(), 16),
                0
            );

            // SCM and security APIs fail cleanly without host mutation.
            assert!(hle_create_service_a(
                fake_h,
                sample_a.as_ptr(),
                ptr::null(),
                0,
                0,
                0,
                0,
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null()
            )
            .is_null());
            assert!(hle_open_service_a(fake_h, sample_a.as_ptr(), 0).is_null());
            assert_eq!(hle_start_service_a(fake_h, 0, ptr::null()), 0);
            assert!(hle_register_service_ctrl_handler_ex_a(
                sample_a.as_ptr(),
                fake_h,
                ptr::null_mut()
            )
            .is_null());
            let mut needed = 99u32;
            let mut ret_cnt = 99u32;
            let mut resume = 99u32;
            assert_eq!(
                hle_enum_services_status_w(
                    fake_h,
                    0,
                    0,
                    ptr::null_mut(),
                    0,
                    &mut needed,
                    &mut ret_cnt,
                    &mut resume
                ),
                0
            );
            assert_eq!((needed, ret_cnt, resume), (0, 0, 0));
            let mut ch_len = 55u32;
            assert_eq!(
                hle_get_service_display_name_w(
                    fake_h,
                    sample_w.as_ptr(),
                    ptr::null_mut(),
                    &mut ch_len
                ),
                0
            );
            assert_eq!(ch_len, 0);
            ch_len = 55u32;
            assert_eq!(
                hle_get_service_key_name_w(fake_h, sample_w.as_ptr(), ptr::null_mut(), &mut ch_len),
                0
            );
            assert_eq!(ch_len, 0);

            let mut out_ptr = fake_h;
            assert_eq!(
                hle_get_named_security_info_a(
                    sample_a.as_ptr(),
                    1,
                    0,
                    &mut out_ptr,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_ACCESS_DENIED
            );
            assert!(out_ptr.is_null());
            assert_eq!(
                hle_set_named_security_info_a(
                    sample_a.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_ACCESS_DENIED
            );

            // LSA policy & auth sandbox returns.
            let mut count = 7u32;
            assert_eq!(
                hle_lsa_enumerate_account_rights(fake_h, fake_h, &mut out_ptr, &mut count),
                STATUS_ACCESS_DENIED
            );
            assert_eq!(count, 0);
            assert_eq!(
                hle_lsa_lookup_names(fake_h, 1, fake_h, ptr::null_mut(), ptr::null_mut()),
                STATUS_NONE_MAPPED
            );
            assert_eq!(
                hle_lsa_manage_sid_name_mapping(0, fake_h, ptr::null_mut()),
                STATUS_ACCESS_DENIED
            );
            assert_eq!(
                hle_lsa_connect_untrusted(&mut out_ptr),
                STATUS_ACCESS_DENIED
            );
            assert_eq!(
                hle_lsa_register_logon_process(fake_h, &mut out_ptr, &mut count),
                STATUS_ACCESS_DENIED
            );
            assert_eq!(
                hle_lsa_deregister_logon_process(fake_h),
                NTSTATUS_INVALID_HANDLE
            );
            assert_eq!(
                hle_lsa_lookup_authentication_package(fake_h, fake_h, &mut count),
                STATUS_NO_SUCH_PACKAGE
            );
            let mut sub_status = 0i32;
            assert_eq!(
                hle_lsa_logon_user(
                    fake_h,
                    ptr::null(),
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut sub_status
                ),
                STATUS_LOGON_FAILURE
            );
            assert_eq!(sub_status, STATUS_LOGON_FAILURE);

            // User profile sandbox returns.
            assert_eq!(hle_load_user_profile_w(fake_h, fake_h), 0);
            assert_eq!(hle_unload_user_profile(fake_h, fake_h), 0);

            // GetStringTypeA delegates to GetStringTypeW (CT_CTYPE1 = 1).
            let src = b"A1 ";
            let mut types = [0u16; 3];
            assert_eq!(
                hle_get_string_type_a(0, 1, src.as_ptr(), 3, types.as_mut_ptr()),
                1
            );
            assert_ne!(types[0] & 0x0001, 0); // C1_UPPER
            assert_ne!(types[1] & 0x0004, 0); // C1_DIGIT
            assert_ne!(types[2] & 0x0008, 0); // C1_SPACE

            // RegCreateKeyA + RegDeleteKeyExA round-trip on the sandboxed HKCU hive.
            const HKEY_CURRENT_USER: usize = 0x8000_0001;
            let mut key = 0usize;
            let subkey = b"Software\\ALBatch48Test\0";
            assert_eq!(
                hle_reg_create_key_a(HKEY_CURRENT_USER, subkey.as_ptr(), &mut key),
                ERROR_SUCCESS as i32
            );
            assert_ne!(key, 0);
            assert_eq!(
                default_os_ext().advapi32.reg_close_key(key, None),
                ERROR_SUCCESS
            );
            assert_eq!(
                hle_reg_delete_key_ex_a(HKEY_CURRENT_USER, subkey.as_ptr(), 0, 0),
                ERROR_SUCCESS as i32
            );
            assert_eq!(
                hle_reg_delete_key_ex_a(HKEY_CURRENT_USER, subkey.as_ptr(), 0, 1),
                ERROR_INVALID_PARAMETER as i32
            );
        }
    }
}
