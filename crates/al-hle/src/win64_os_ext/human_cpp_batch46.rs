//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch46`) for Entry #912
//! (M12 Batch 46 real human-written Win64 app compatibility verification on Linux):
//! - `EpicGames/raddebugger` `v0.9.30-alpha` (`MIT`, C Win32 GUI debugger)
//! - `square/ghostunnel` `v1.12.1` (`Apache-2.0`, Go TLS proxy)
//! - `hfiref0x/WinObjEx64` `v2.1.2` (`BSD-2-Clause`, C Win32 Object Manager explorer)
//!
//! Exports implemented here (23 exports across 7 DLL groups, zero duplicates
//! with earlier batches; `resolver.rs` adds ordinals `aclui.dll!#1` ->
//! `CreateSecurityPage`, `comctl32.dll!#345` -> `TaskDialogIndirect`, and
//! `shlwapi.dll!#176` -> `IUnknown_QueryService`):
//! - `aclui.dll` (1): `CreateSecurityPage` (`#1`)
//! - `advapi32.dll` (3): `LookupPrivilegeNameW`, `LsaFreeMemory`, `LsaLookupSids`
//! - `comctl32.dll` (1): `ImageList_LoadImageW`
//! - `crypt32.dll` (1): `CertFindChainInStore`
//! - `kernel32.dll` / `kernelbase.dll` (10): `ContinueDebugEvent`, `DebugActiveProcess`,
//!   `DebugActiveProcessStop`, `GetFirmwareEnvironmentVariableW`, `GetXStateFeaturesMask`,
//!   `InitializeContext`, `LocateXStateFeature`, `RtlCompareMemory`,
//!   `SetXStateFeaturesMask`, `WaitForDebugEvent`
//! - `shlwapi.dll` (2): `IUnknown_QueryService` (`#176`), `wnsprintfW`
//! - `user32.dll` (5): `CloseWindowStation`, `DefDlgProcW`, `EnumDesktopsW`,
//!   `OpenDesktopW`, `OpenWindowStationW`
//!
//! Zero external crates, pure Rust `std` only. Zero host process debugging,
//! credential/LSA, certificate-store, firmware NVRAM, or window-station escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/aclui/nf-aclui-createsecuritypage
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-lookupprivilegenamew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsafreememory
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsalookupsids
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commctrl/nf-commctrl-imagelist_loadimagew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-certfindchaininstore
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-continuedebugevent
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-debugactiveprocess
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-debugactiveprocessstop
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getfirmwareenvironmentvariablew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getxstatefeaturesmask
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-initializecontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-locatexstatefeature
// Spec: https://learn.microsoft.com/en-us/windows/win32/devnotes/rtlcomparememory
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setxstatefeaturesmask
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-waitfordebugevent
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-iunknown_queryservice
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-wnsprintfw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-closewindowstation
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-defdlgprocw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-enumdesktopsw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-opendesktopw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-openwindowstationw

use std::ffi::c_void;
use std::ptr;

use super::{
    default_os_ext, lookup_win64_os_export, ERROR_ACCESS_DENIED, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_FAIL, E_NOINTERFACE,
    NTSTATUS_INVALID_HANDLE, NTSTATUS_SUCCESS,
};
use crate::resolver::ImportResolution;

const ACLUI_DLL: &str = "aclui.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const COMCTL32_DLL: &str = "comctl32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_INVALID_FUNCTION: u32 = 1;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_SEM_TIMEOUT: u32 = 121;
const ERROR_NO_SUCH_PRIVILEGE: u32 = 1313;
const ERROR_RESOURCE_TYPE_NOT_FOUND: u32 = 1813;
const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;
const STATUS_NONE_MAPPED: i32 = 0xC000_0073u32 as i32;

const WIN64_CONTEXT_SIZE: usize = 1232;
const WIN64_CONTEXT_ALIGN: usize = 16;
const WIN64_CONTEXT_FLAGS_OFFSET: usize = 0x30;
const MAX_FORMAT_UNITS: usize = 4096;
const MAX_COMPARE_BYTES: usize = 64 * 1024 * 1024;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb46_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb46_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type DefWindowProcWFn = unsafe extern "win64" fn(*mut c_void, u32, usize, isize) -> isize;
#[cfg(not(target_arch = "x86_64"))]
type DefWindowProcWFn = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;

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

unsafe fn has_non_empty_utf16(ptr: *const u16, limit: usize) -> bool {
    if !is_valid_ptr(ptr) {
        return false;
    }
    let first = unsafe { ptr::read_unaligned(ptr) };
    if first == 0 {
        return false;
    }
    for i in 1..limit {
        if unsafe { ptr::read_unaligned(ptr.add(i)) } == 0 {
            return true;
        }
    }
    false
}

unsafe fn read_cstr_bounded_a(p: *const u8, max_len: usize) -> String {
    if !is_valid_ptr(p) {
        return String::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let b = unsafe { ptr::read_unaligned(p.add(i)) };
        if b == 0 {
            break;
        }
        out.push(b);
    }
    String::from_utf8_lossy(&out).into_owned()
}

unsafe fn read_cstr_bounded_w(p: *const u16, max_len: usize) -> String {
    if !is_valid_ptr(p) {
        return String::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let ch = unsafe { ptr::read_unaligned(p.add(i)) };
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    String::from_utf16_lossy(&out)
}

unsafe fn format_wnsprintf(fmt: &str, args: &[u64; 6]) -> String {
    let mut out = String::with_capacity(fmt.len() + 32);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    while i < bytes.len() && out.len() < MAX_FORMAT_UNITS {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        let mut zero_pad = false;
        let mut left_align = false;
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            if bytes[i] == b'0' {
                zero_pad = true;
            } else if bytes[i] == b'-' {
                left_align = true;
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            width = width
                .saturating_mul(10)
                .saturating_add((bytes[i] - b'0') as usize);
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let mut is_long = false;
        let mut is_short = false;
        while i < bytes.len()
            && matches!(
                bytes[i],
                b'l' | b'h' | b'I' | b'z' | b'6' | b'4' | b'3' | b'2'
            )
        {
            if bytes[i] == b'l' || bytes[i] == b'I' || bytes[i] == b'z' {
                is_long = true;
            } else if bytes[i] == b'h' {
                is_short = true;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        let val = args.get(arg_idx).copied().unwrap_or(0);
        arg_idx += 1;
        let piece = match spec {
            b'd' | b'i' => {
                if is_long {
                    (val as i64).to_string()
                } else {
                    (val as i32).to_string()
                }
            }
            b'u' => {
                if is_long {
                    val.to_string()
                } else {
                    (val as u32).to_string()
                }
            }
            b'x' => {
                if is_long {
                    format!("{val:x}")
                } else {
                    format!("{:x}", val as u32)
                }
            }
            b'X' => {
                if is_long {
                    format!("{val:X}")
                } else {
                    format!("{:X}", val as u32)
                }
            }
            b'p' => format!("{val:016X}"),
            b'c' | b'C' => char::from_u32((val & 0xFFFF) as u32)
                .map(|c| c.to_string())
                .unwrap_or_default(),
            b's' => {
                if is_short {
                    unsafe { read_cstr_bounded_a(val as *const u8, MAX_FORMAT_UNITS) }
                } else {
                    unsafe { read_cstr_bounded_w(val as *const u16, MAX_FORMAT_UNITS) }
                }
            }
            b'S' => unsafe { read_cstr_bounded_a(val as *const u8, MAX_FORMAT_UNITS) },
            _ => format!("%{}", spec as char),
        };
        let clamped_w = width.min(128);
        if piece.chars().count() < clamped_w {
            let pad = clamped_w - piece.chars().count();
            if left_align {
                out.push_str(&piece);
                for _ in 0..pad {
                    out.push(' ');
                }
            } else {
                let ch = if zero_pad && matches!(spec, b'd' | b'i' | b'u' | b'x' | b'X') {
                    '0'
                } else {
                    ' '
                };
                for _ in 0..pad {
                    out.push(ch);
                }
                out.push_str(&piece);
            }
        } else {
            out.push_str(&piece);
        }
    }
    if out.len() > MAX_FORMAT_UNITS {
        out.truncate(MAX_FORMAT_UNITS);
    }
    out
}

fn privilege_name_for_luid(low: u32, high: i32) -> Option<&'static str> {
    if high != 0 {
        return None;
    }
    match low {
        2 => Some("SeCreateTokenPrivilege"),
        3 => Some("SeAssignPrimaryTokenPrivilege"),
        4 => Some("SeLockMemoryPrivilege"),
        5 => Some("SeIncreaseQuotaPrivilege"),
        7 => Some("SeTcbPrivilege"),
        8 => Some("SeSecurityPrivilege"),
        9 => Some("SeTakeOwnershipPrivilege"),
        10 => Some("SeLoadDriverPrivilege"),
        11 => Some("SeSystemProfilePrivilege"),
        12 => Some("SeSystemtimePrivilege"),
        13 => Some("SeProfileSingleProcessPrivilege"),
        14 => Some("SeIncreaseBasePriorityPrivilege"),
        15 => Some("SeCreatePagefilePrivilege"),
        16 => Some("SeCreatePermanentPrivilege"),
        17 => Some("SeBackupPrivilege"),
        18 => Some("SeRestorePrivilege"),
        19 => Some("SeShutdownPrivilege"),
        20 => Some("SeDebugPrivilege"),
        21 => Some("SeAuditPrivilege"),
        22 => Some("SeSystemEnvironmentPrivilege"),
        23 => Some("SeChangeNotifyPrivilege"),
        24 => Some("SeRemoteShutdownPrivilege"),
        25 => Some("SeUndockPrivilege"),
        28 => Some("SeManageVolumePrivilege"),
        29 => Some("SeImpersonatePrivilege"),
        30 => Some("SeCreateGlobalPrivilege"),
        33 => Some("SeIncreaseWorkingSetPrivilege"),
        34 => Some("SeTimeZonePrivilege"),
        35 => Some("SeCreateSymbolicLinkPrivilege"),
        _ => None,
    }
}

// ---- 1. `aclui.dll` (ordinal `#1`) ----

// `HPROPSHEETPAGE CreateSecurityPage(LPSECURITYINFO psi)`
hcb46_abi_fn!(pub hle_create_security_page(psi: *mut c_void) -> *mut c_void {
    if psi.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        // Sandboxed: no host ACL property sheet UI.
        set_last_error(ERROR_NOT_SUPPORTED);
    }
    ptr::null_mut()
});

// ---- 2. `advapi32.dll` ----

// `BOOL LookupPrivilegeNameW(LPCWSTR lpSystemName, PLUID lpLuid, LPWSTR lpName, LPDWORD cchName)`
hcb46_abi_fn!(pub hle_lookup_privilege_name_w(
    _lp_system_name: *const u16,
    lp_luid: *const [u32; 2],
    lp_name: *mut u16,
    cch_name: *mut u32,
) -> i32 {
    if !is_valid_ptr(lp_luid) || !is_valid_mut_ptr(cch_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let [low, high_bits] = unsafe { ptr::read_unaligned(lp_luid) };
    let Some(priv_name) = privilege_name_for_luid(low, high_bits as i32) else {
        set_last_error(ERROR_NO_SUCH_PRIVILEGE);
        return 0;
    };
    let units: Vec<u16> = priv_name.encode_utf16().collect();
    let needed_with_nul = (units.len() + 1) as u32;
    let cap = unsafe { ptr::read_unaligned(cch_name) };
    if !is_valid_mut_ptr(lp_name) || cap < needed_with_nul {
        unsafe { ptr::write_unaligned(cch_name, needed_with_nul) };
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), lp_name, units.len());
        ptr::write_unaligned(lp_name.add(units.len()), 0u16);
        ptr::write_unaligned(cch_name, units.len() as u32);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `NTSTATUS LsaFreeMemory(PVOID Buffer)`
hcb46_abi_fn!(pub hle_lsa_free_memory(_buffer: *mut c_void) -> i32 {
    NTSTATUS_SUCCESS
});

// `NTSTATUS LsaLookupSids(LSA_HANDLE, ULONG, PSID*, PLSA_REFERENCED_DOMAIN_LIST*, PLSA_TRANSLATED_NAME*)`
hcb46_abi_fn!(pub hle_lsa_lookup_sids(
    policy_handle: *mut c_void,
    count: u32,
    sids: *const *const c_void,
    referenced_domains: *mut *mut c_void,
    names: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(referenced_domains) {
        unsafe { ptr::write_unaligned(referenced_domains, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(names) {
        unsafe { ptr::write_unaligned(names, ptr::null_mut()) };
    }
    if policy_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if count > 0 && !is_valid_ptr(sids) {
        return NTSTATUS_INVALID_HANDLE;
    }
    // Sandboxed: never query host LSA / directory SID mappings.
    STATUS_NONE_MAPPED
});

// ---- 3. `comctl32.dll` ----

// `HIMAGELIST ImageList_LoadImageW(HINSTANCE, LPCWSTR, int, int, COLORREF, UINT, UINT)`
hcb46_abi_fn!(pub hle_image_list_load_image_w(
    _hi: *mut c_void,
    lpbmp: *const u16,
    cx: i32,
    _c_grow: i32,
    _cr_mask: u32,
    _u_type: u32,
    _u_flags: u32,
) -> *mut c_void {
    if lpbmp.is_null() || cx <= 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_RESOURCE_TYPE_NOT_FOUND);
    ptr::null_mut()
});

// ---- 4. `crypt32.dll` ----

// `PCCERT_CHAIN_CONTEXT CertFindChainInStore(...)`
hcb46_abi_fn!(pub hle_cert_find_chain_in_store(
    h_cert_store: *mut c_void,
    _dw_cert_encoding_type: u32,
    _dw_find_flags: u32,
    _dw_find_type: u32,
    _pv_find_para: *const c_void,
    _p_prev_chain_context: *const c_void,
) -> *mut c_void {
    if h_cert_store.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        // Sandboxed: never enumerate or match host certificate store chains.
        set_last_error(CRYPT_E_NOT_FOUND);
    }
    ptr::null_mut()
});

// ---- 5. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL ContinueDebugEvent(DWORD dwProcessId, DWORD dwThreadId, DWORD dwContinueStatus)`
hcb46_abi_fn!(pub hle_continue_debug_event(
    dw_process_id: u32,
    dw_thread_id: u32,
    _dw_continue_status: u32,
) -> i32 {
    if dw_process_id == 0 || dw_thread_id == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        set_last_error(ERROR_NOT_SUPPORTED);
    }
    0
});

// `BOOL DebugActiveProcess(DWORD dwProcessId)`
hcb46_abi_fn!(pub hle_debug_active_process(dw_process_id: u32) -> i32 {
    if dw_process_id == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        // Sandboxed: never attach a debugger to host processes.
        set_last_error(ERROR_ACCESS_DENIED);
    }
    0
});

// `BOOL DebugActiveProcessStop(DWORD dwProcessId)`
hcb46_abi_fn!(pub hle_debug_active_process_stop(dw_process_id: u32) -> i32 {
    if dw_process_id == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        set_last_error(ERROR_ACCESS_DENIED);
    }
    0
});

// `DWORD GetFirmwareEnvironmentVariableW(LPCWSTR lpName, LPCWSTR lpGuid, PVOID pBuffer, DWORD nSize)`
hcb46_abi_fn!(pub hle_get_firmware_environment_variable_w(
    lp_name: *const u16,
    lp_guid: *const u16,
    _p_buffer: *mut c_void,
    _n_size: u32,
) -> u32 {
    if !(unsafe { has_non_empty_utf16(lp_name, 512) })
        || !(unsafe { has_non_empty_utf16(lp_guid, 128) })
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: never read host UEFI/firmware NVRAM variables.
    set_last_error(ERROR_INVALID_FUNCTION);
    0
});

// `BOOL GetXStateFeaturesMask(PCONTEXT Context, PDWORD64 FeatureMask)`
hcb46_abi_fn!(pub hle_get_xstate_features_mask(
    context: *const c_void,
    feature_mask: *mut u64,
) -> i32 {
    if !is_valid_ptr(context) || !is_valid_mut_ptr(feature_mask) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Baseline x64 CONTEXT reports no extended XState feature areas.
    unsafe { ptr::write_unaligned(feature_mask, 0u64) };
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL InitializeContext(PVOID Buffer, DWORD ContextFlags, PCONTEXT *Context, PDWORD ContextLength)`
hcb46_abi_fn!(pub hle_initialize_context(
    buffer: *mut c_void,
    context_flags: u32,
    context: *mut *mut c_void,
    context_length: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(context_length) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let required = (WIN64_CONTEXT_SIZE + WIN64_CONTEXT_ALIGN - 1) as u32;
    let supplied = unsafe { ptr::read_unaligned(context_length) };
    if !is_valid_mut_ptr(buffer) || !is_valid_mut_ptr(context) || supplied < required {
        unsafe { ptr::write_unaligned(context_length, required) };
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let raw = buffer as usize;
    let aligned = (raw + WIN64_CONTEXT_ALIGN - 1) & !(WIN64_CONTEXT_ALIGN - 1);
    let ctx_ptr = aligned as *mut u8;
    unsafe {
        ptr::write_bytes(ctx_ptr, 0, WIN64_CONTEXT_SIZE);
        ptr::write_unaligned(
            ctx_ptr.add(WIN64_CONTEXT_FLAGS_OFFSET).cast::<u32>(),
            context_flags,
        );
        ptr::write_unaligned(context, ctx_ptr.cast::<c_void>());
        ptr::write_unaligned(context_length, required);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `PVOID LocateXStateFeature(PCONTEXT Context, DWORD FeatureId, PDWORD Length)`
hcb46_abi_fn!(pub hle_locate_xstate_feature(
    context: *const c_void,
    _feature_id: u32,
    length: *mut u32,
) -> *mut c_void {
    if is_valid_mut_ptr(length) {
        unsafe { ptr::write_unaligned(length, 0u32) };
    }
    if !is_valid_ptr(context) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
});

// `SIZE_T RtlCompareMemory(const VOID *Source1, const VOID *Source2, SIZE_T Length)`
hcb46_abi_fn!(pub hle_rtl_compare_memory(
    source1: *const u8,
    source2: *const u8,
    length: usize,
) -> usize {
    if length == 0 {
        return 0;
    }
    if !is_valid_ptr(source1) || !is_valid_ptr(source2) {
        return 0;
    }
    let limit = length.min(MAX_COMPARE_BYTES);
    for i in 0..limit {
        let a = unsafe { ptr::read_unaligned(source1.add(i)) };
        let b = unsafe { ptr::read_unaligned(source2.add(i)) };
        if a != b {
            return i;
        }
    }
    limit
});

// `BOOL SetXStateFeaturesMask(PCONTEXT Context, DWORD64 FeatureMask)`
hcb46_abi_fn!(pub hle_set_xstate_features_mask(
    context: *mut c_void,
    feature_mask: u64,
) -> i32 {
    if !is_valid_mut_ptr(context) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if feature_mask == 0 {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// `BOOL WaitForDebugEvent(LPDEBUG_EVENT lpDebugEvent, DWORD dwMilliseconds)`
hcb46_abi_fn!(pub hle_wait_for_debug_event(
    lp_debug_event: *mut c_void,
    _dw_milliseconds: u32,
) -> i32 {
    if !is_valid_mut_ptr(lp_debug_event) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: no host debug loop events.
    set_last_error(ERROR_SEM_TIMEOUT);
    0
});

// ---- 6. `shlwapi.dll` ----

// `HRESULT IUnknown_QueryService(IUnknown *punk, REFGUID guidService, REFIID riid, void **ppvOut)` (ordinal `#176`)
hcb46_abi_fn!(pub hle_iunknown_query_service(
    punk: *mut c_void,
    _guid_service: *const [u8; 16],
    _riid: *const [u8; 16],
    ppv_out: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv_out) {
        unsafe { ptr::write_unaligned(ppv_out, ptr::null_mut()) };
    }
    if punk.is_null() {
        return E_FAIL;
    }
    if !is_valid_mut_ptr(ppv_out) {
        return E_FAIL;
    }
    E_NOINTERFACE
});

// `int wnsprintfW(PWSTR pszDest, int cchDest, PCWSTR pszFmt, ...)`
hcb46_abi_fn!(pub hle_wnsprintf_w(
    psz_dest: *mut u16,
    cch_dest: i32,
    psz_fmt: *const u16,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
) -> i32 {
    if !is_valid_mut_ptr(psz_dest) || cch_dest <= 0 || !is_valid_ptr(psz_fmt) {
        return -1;
    }
    let fmt_str = unsafe { read_cstr_bounded_w(psz_fmt, MAX_FORMAT_UNITS) };
    let formatted = unsafe { format_wnsprintf(&fmt_str, &[a0, a1, a2, a3, a4, a5]) };
    let units: Vec<u16> = formatted.encode_utf16().collect();
    let max_chars = (cch_dest - 1) as usize;
    let copy_len = units.len().min(max_chars);
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), psz_dest, copy_len);
        }
        ptr::write_unaligned(psz_dest.add(copy_len), 0u16);
    }
    if units.len() > max_chars {
        -1
    } else {
        copy_len as i32
    }
});

// ---- 7. `user32.dll` ----

// `BOOL CloseWindowStation(HWINSTA hWinSta)`
hcb46_abi_fn!(pub hle_close_window_station(h_winsta: *mut c_void) -> i32 {
    if h_winsta.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `LRESULT DefDlgProcW(HWND hDlg, UINT Msg, WPARAM wParam, LPARAM lParam)`
hcb46_abi_fn!(pub hle_def_dlg_proc_w(
    h_dlg: *mut c_void,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "DefWindowProcW") {
        let def_wnd: DefWindowProcWFn = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { def_wnd(h_dlg, msg, w_param, l_param) };
    }
    0
});

// `BOOL EnumDesktopsW(HWINSTA hwinsta, DESKTOPENUMPROCW lpEnumFunc, LPARAM lParam)`
hcb46_abi_fn!(pub hle_enum_desktops_w(
    hwinsta: *mut c_void,
    lp_enum_func: *const c_void,
    _l_param: isize,
) -> i32 {
    if hwinsta.is_null() || lp_enum_func.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: never enumerate host desktop names.
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// `HDESK OpenDesktopW(LPCWSTR lpszDesktop, DWORD dwFlags, BOOL fInherit, ACCESS_MASK dwDesiredAccess)`
hcb46_abi_fn!(pub hle_open_desktop_w(
    lpsz_desktop: *const u16,
    _dw_flags: u32,
    _f_inherit: i32,
    _dw_desired_access: u32,
) -> *mut c_void {
    if !(unsafe { has_non_empty_utf16(lpsz_desktop, 256) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // Sandboxed: never open host desktops.
    set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

// `HWINSTA OpenWindowStationW(LPCWSTR lpszWinSta, BOOL fInherit, ACCESS_MASK dwDesiredAccess)`
hcb46_abi_fn!(pub hle_open_window_station_w(
    lpsz_winsta: *const u16,
    _f_inherit: i32,
    _dw_desired_access: u32,
) -> *mut c_void {
    if !(unsafe { has_non_empty_utf16(lpsz_winsta, 256) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // Sandboxed: never open host window stations.
    set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

/// Resolves a `human_cpp_batch46` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ACLUI_DLL, "CreateSecurityPage") => hle_create_security_page as *const () as usize,
        (ADVAPI32_DLL, "LookupPrivilegeNameW") => hle_lookup_privilege_name_w as *const () as usize,
        (ADVAPI32_DLL, "LsaFreeMemory") => hle_lsa_free_memory as *const () as usize,
        (ADVAPI32_DLL, "LsaLookupSids") => hle_lsa_lookup_sids as *const () as usize,
        (COMCTL32_DLL, "ImageList_LoadImageW") => hle_image_list_load_image_w as *const () as usize,
        (CRYPT32_DLL, "CertFindChainInStore") => hle_cert_find_chain_in_store as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "ContinueDebugEvent") => {
            hle_continue_debug_event as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DebugActiveProcess") => {
            hle_debug_active_process as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DebugActiveProcessStop") => {
            hle_debug_active_process_stop as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetFirmwareEnvironmentVariableW") => {
            hle_get_firmware_environment_variable_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetXStateFeaturesMask") => {
            hle_get_xstate_features_mask as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "InitializeContext") => {
            hle_initialize_context as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LocateXStateFeature") => {
            hle_locate_xstate_feature as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "RtlCompareMemory") => {
            hle_rtl_compare_memory as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetXStateFeaturesMask") => {
            hle_set_xstate_features_mask as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WaitForDebugEvent") => {
            hle_wait_for_debug_event as *const () as usize
        }
        (SHLWAPI_DLL, "IUnknown_QueryService") => hle_iunknown_query_service as *const () as usize,
        (SHLWAPI_DLL, "wnsprintfW") => hle_wnsprintf_w as *const () as usize,
        (USER32_DLL, "CloseWindowStation") => hle_close_window_station as *const () as usize,
        (USER32_DLL, "DefDlgProcW") => hle_def_dlg_proc_w as *const () as usize,
        (USER32_DLL, "EnumDesktopsW") => hle_enum_desktops_w as *const () as usize,
        (USER32_DLL, "OpenDesktopW") => hle_open_desktop_w as *const () as usize,
        (USER32_DLL, "OpenWindowStationW") => hle_open_window_station_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch46` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::resolve_ordinal_symbol;

    fn utf16z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn batch46_exports_and_ordinals_resolve() {
        assert_eq!(
            resolve_ordinal_symbol("aclui.dll", 1),
            Some("CreateSecurityPage")
        );
        assert_eq!(
            resolve_ordinal_symbol("comctl32.dll", 345),
            Some("TaskDialogIndirect")
        );
        assert_eq!(
            resolve_ordinal_symbol("shlwapi.dll", 176),
            Some("IUnknown_QueryService")
        );

        let expected = [
            (ACLUI_DLL, "CreateSecurityPage"),
            (ADVAPI32_DLL, "LookupPrivilegeNameW"),
            (ADVAPI32_DLL, "LsaFreeMemory"),
            (ADVAPI32_DLL, "LsaLookupSids"),
            (COMCTL32_DLL, "ImageList_LoadImageW"),
            (CRYPT32_DLL, "CertFindChainInStore"),
            (KERNEL32_DLL, "ContinueDebugEvent"),
            (KERNEL32_DLL, "DebugActiveProcess"),
            (KERNEL32_DLL, "DebugActiveProcessStop"),
            (KERNEL32_DLL, "GetFirmwareEnvironmentVariableW"),
            (KERNEL32_DLL, "GetXStateFeaturesMask"),
            (KERNEL32_DLL, "InitializeContext"),
            (KERNEL32_DLL, "LocateXStateFeature"),
            (KERNEL32_DLL, "RtlCompareMemory"),
            (KERNEL32_DLL, "SetXStateFeaturesMask"),
            (KERNEL32_DLL, "WaitForDebugEvent"),
            (KERNELBASE_DLL, "InitializeContext"),
            (SHLWAPI_DLL, "IUnknown_QueryService"),
            (SHLWAPI_DLL, "wnsprintfW"),
            (USER32_DLL, "CloseWindowStation"),
            (USER32_DLL, "DefDlgProcW"),
            (USER32_DLL, "EnumDesktopsW"),
            (USER32_DLL, "OpenDesktopW"),
            (USER32_DLL, "OpenWindowStationW"),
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
    }

    #[test]
    fn batch46_sandbox_and_utility_behavior() {
        let fake_h = 0x1234_6000usize as *mut c_void;
        let name_w = utf16z("Default");
        let guid_w = utf16z("{00000000-0000-0000-0000-000000000000}");
        unsafe {
            assert!(hle_create_security_page(fake_h).is_null());

            let luid = [20u32, 0u32]; // SeDebugPrivilege
            let mut priv_buf = [0u16; 64];
            let mut priv_len = 64u32;
            assert_eq!(
                hle_lookup_privilege_name_w(
                    ptr::null(),
                    &luid,
                    priv_buf.as_mut_ptr(),
                    &mut priv_len
                ),
                1
            );
            let got_priv = String::from_utf16_lossy(&priv_buf[..priv_len as usize]);
            assert_eq!(got_priv, "SeDebugPrivilege");

            assert_eq!(hle_lsa_free_memory(ptr::null_mut()), NTSTATUS_SUCCESS);
            let mut dom: *mut c_void = 0x1usize as *mut c_void;
            let mut names: *mut c_void = 0x1usize as *mut c_void;
            assert_eq!(
                hle_lsa_lookup_sids(fake_h, 0, ptr::null(), &mut dom, &mut names),
                STATUS_NONE_MAPPED
            );
            assert!(dom.is_null());
            assert!(names.is_null());

            assert!(
                hle_image_list_load_image_w(ptr::null_mut(), name_w.as_ptr(), 16, 1, 0, 0, 0)
                    .is_null()
            );
            assert!(
                hle_cert_find_chain_in_store(fake_h, 1, 0, 0, ptr::null(), ptr::null()).is_null()
            );

            assert_eq!(hle_continue_debug_event(100, 101, 0), 0);
            assert_eq!(hle_debug_active_process(100), 0);
            assert_eq!(hle_debug_active_process_stop(100), 0);
            let mut dbg_evt = [0u8; 176];
            assert_eq!(hle_wait_for_debug_event(dbg_evt.as_mut_ptr().cast(), 0), 0);
            assert_eq!(
                hle_get_firmware_environment_variable_w(
                    name_w.as_ptr(),
                    guid_w.as_ptr(),
                    ptr::null_mut(),
                    0
                ),
                0
            );

            // InitializeContext two-call sizing protocol.
            let mut ctx_ptr: *mut c_void = ptr::null_mut();
            let mut ctx_len = 0u32;
            assert_eq!(
                hle_initialize_context(ptr::null_mut(), 0x10_000F, &mut ctx_ptr, &mut ctx_len),
                0
            );
            assert!(ctx_len as usize >= WIN64_CONTEXT_SIZE);
            let mut raw_buf = vec![0xAAu8; ctx_len as usize];
            assert_eq!(
                hle_initialize_context(
                    raw_buf.as_mut_ptr().cast(),
                    0x10_000F,
                    &mut ctx_ptr,
                    &mut ctx_len
                ),
                1
            );
            assert_eq!((ctx_ptr as usize) % WIN64_CONTEXT_ALIGN, 0);
            let flags = ptr::read_unaligned(
                (ctx_ptr as *const u8)
                    .add(WIN64_CONTEXT_FLAGS_OFFSET)
                    .cast::<u32>(),
            );
            assert_eq!(flags, 0x10_000F);

            let mut mask = 99u64;
            assert_eq!(hle_get_xstate_features_mask(ctx_ptr, &mut mask), 1);
            assert_eq!(mask, 0);
            assert_eq!(hle_set_xstate_features_mask(ctx_ptr, 0), 1);
            assert_eq!(hle_set_xstate_features_mask(ctx_ptr, 4), 0);
            let mut feat_len = 7u32;
            assert!(hle_locate_xstate_feature(ctx_ptr, 2, &mut feat_len).is_null());
            assert_eq!(feat_len, 0);

            assert_eq!(
                hle_rtl_compare_memory(b"abcX".as_ptr(), b"abcY".as_ptr(), 4),
                3
            );
            assert_eq!(
                hle_rtl_compare_memory(b"abcd".as_ptr(), b"abcd".as_ptr(), 4),
                4
            );

            let mut ppv: *mut c_void = 0x1usize as *mut c_void;
            let guid = [0u8; 16];
            assert_eq!(
                hle_iunknown_query_service(fake_h, &guid, &guid, &mut ppv),
                E_NOINTERFACE
            );
            assert!(ppv.is_null());
            assert_eq!(
                hle_iunknown_query_service(ptr::null_mut(), &guid, &guid, &mut ppv),
                E_FAIL
            );

            let fmt_w = utf16z("pid=%04u tag=%s");
            let tag_w = utf16z("rad");
            let mut out_w = [0u16; 32];
            let n = hle_wnsprintf_w(
                out_w.as_mut_ptr(),
                out_w.len() as i32,
                fmt_w.as_ptr(),
                42,
                tag_w.as_ptr() as u64,
                0,
                0,
                0,
                0,
            );
            assert_eq!(n, 16);
            assert_eq!(
                String::from_utf16_lossy(&out_w[..n as usize]),
                "pid=0042 tag=rad"
            );
            let mut tiny = [0u16; 5];
            assert_eq!(
                hle_wnsprintf_w(
                    tiny.as_mut_ptr(),
                    tiny.len() as i32,
                    fmt_w.as_ptr(),
                    42,
                    tag_w.as_ptr() as u64,
                    0,
                    0,
                    0,
                    0
                ),
                -1
            );
            assert_eq!(tiny[4], 0);

            assert_eq!(hle_close_window_station(fake_h), 1);
            assert_eq!(hle_enum_desktops_w(fake_h, fake_h, 0), 0);
            assert!(hle_open_desktop_w(name_w.as_ptr(), 0, 0, 0).is_null());
            assert!(hle_open_window_station_w(name_w.as_ptr(), 0, 0).is_null());
        }
    }
}
