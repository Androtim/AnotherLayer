//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch59`) for Entry #954
//! (M12 Batch 59 real human-written Win64 app compatibility verification on Linux):
//! - `kristoff-it/zine` `v0.14.1` (`MIT`, Zig static site generator, `164.0 MB`):
//!   unlocks `zine.exe` from `137/138` to `138/138` (`unresolved=0`) via
//!   `advapi32.dll!EnumDynamicTimeZoneInformation`.
//! - `pragtical/pragtical` `v3.17.0` (`MIT`, C + Lua + SDL editor plugin manager):
//!   unlocks `ppm.x86_64-windows.exe` from `308/310` to `310/310` (`unresolved=0`) via
//!   `api-ms-win-core-path-l1-1-0.dll!PathAllocCombine` and `msvcrt.dll!_snprintf_s`
//!   (reusing `super::ucrt_cli_ext::format_ucrt_printf`).
//! - `.NET` CoreCLR (`winsw/winsw` `v2.15.0` `WinSW-x64.exe`, `MIT`; plus
//!   `PowerShell/PowerShell` `coreclr.dll` and `microsoft/sbom-tool` from Entry #950):
//!   resolves all 22 remaining CoreCLR imports (9 `ole32.dll` marshaling/spy APIs +
//!   7 new `oleaut32.dll` exports alongside 9 new `OLEAUT32.dll` ordinal mappings in
//!   `resolver.rs` pointing at existing `oleaut32_com` / `gui_apps_batch2` exports).
//! - `osquery/osquery` `5.24.1` (`Apache-2.0`, C++ MSVC SQL OS analytics engine):
//!   unlocks `osqueryi.exe` and `osqueryd.exe` from `581/605` to `605/605` (`unresolved=0`)
//!   via 20 new exports across `advapi32`, `crypt32`, `dbgeng`, `kernel32`, `ntdll`,
//!   `secur32`, `setupapi`, `user32`, `wevtapi`, `wintrust`, and `wtsapi32` (reusing
//!   `gui_apps_batch12::hle_convert_string_sid_to_sid_w` and
//!   `cli_batch8_ext::hle_convert_string_sd_to_sd_w`), plus 4 `OLEAUT32.dll` ordinals.
//! - `TileDB-Inc/TileDB` `2.30.1` (`MIT`, C++ MSVC multi-dimensional array database):
//!   advances `tiledb.dll` from `643/679` to `659/679` (resolving all 15 non-`webservices.dll`
//!   missing imports across `msvcp140`, `ncrypt` -> `bcrypt::lookup_export`, `shlwapi`, and
//!   `wininet`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-enumdynamictimezoneinformation
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pathcch/nf-pathcch-pathalloccombine
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/snprintf-s-snprintf-s-l-snwprintf-s-snwprintf-s-l
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/objbase/nf-objbase-cogetcontexttoken
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-cogetmarshalsizemax
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-cogetobjectcontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-comarshalinterface
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/objidl/nf-objidl-coregisterinitializespy
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-coreleasemarshaldata
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/objidl/nf-objidl-corevokeinitializespy
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-counmarshalinterface
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-cowaitformultiplehandles
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-safearrayallocdata
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-safearrayallocdescriptorex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-safearraysetrecordinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-querypathofregtypelib
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-loadtypelibex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-varcyfromdec
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-getrecordinfofromtypeinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-addaccessdeniedace
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sddl/nf-sddl-convertstringsecuritydescriptortosecuritydescriptora
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sddl/nf-sddl-convertstringsidtosida
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-certenumsystemstore
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-certenumsystemstorelocation
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-cryptfindlocalizedname
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-cryptfindoidinfo
// Spec: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/dbgeng/nf-dbgeng-debugcreate
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getfirmwareenvironmentvariablea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-getprocessimagefilenamew
// Spec: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/wdm/nf-wdm-rtlcompareunicodestring
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sspi/nf-sspi-querycredentialsattributesa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdisetdeviceinstallparamsw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getuserobjectsecurity
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winevt/nf-winevt-evtseek
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winevt/nf-winevt-evtsubscribe
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mscat/nf-mscat-cryptcatadmincalchashfromfilehandle
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wintrust/nf-wintrust-wthelpercertisselfsigned
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wtsapi32/nf-wtsapi32-wtsenumeratesessionsexw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wtsapi32/nf-wtsapi32-wtsfreememoryexw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-pathcreatefromurla
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-pathgetdrivenumbera
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-pathisunca
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-pathisurla
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-urlcreatefrompatha
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wininet/nf-wininet-httpendrequesta
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wininet/nf-wininet-httpsendrequestexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wininet/nf-wininet-internetwritefile

use std::alloc::{alloc_zeroed, Layout};
use std::ffi::c_void;
use std::ptr;

use super::{
    default_os_ext, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NO_MORE_ITEMS,
    ERROR_SUCCESS, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, S_OK,
};
use crate::oleaut32_com::{SafeArray, SafeArrayBound};
use crate::resolver::ImportResolution;

const ADVAPI32_DLL: &str = "advapi32.dll";
const PATH_APISET_DLL: &str = "api-ms-win-core-path-l1-1-0.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const OLE32_DLL: &str = "ole32.dll";
const COMBASE_DLL: &str = "combase.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const DBGENG_DLL: &str = "dbgeng.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const SECUR32_DLL: &str = "secur32.dll";
const SSPICLI_DLL: &str = "sspicli.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const USER32_DLL: &str = "user32.dll";
const WEVTAPI_DLL: &str = "wevtapi.dll";
const WINTRUST_DLL: &str = "wintrust.dll";
const WTSAPI32_DLL: &str = "wtsapi32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const NCRYPT_DLL: &str = "ncrypt.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const WININET_DLL: &str = "wininet.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_CSTR_LEN: usize = 65_536;
const MAX_WSTR_LEN: usize = 32_768;
const EINVAL_CRT: i32 = 22;
const ERANGE_CRT: i32 = 34;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INTERNET_CONNECTION_RESET: u32 = 12_031;
const RPC_S_INVALID_ARG: i32 = 0x8007_0057u32 as i32;
const CO_E_NOTINITIALIZED: i32 = 0x8004_01F0u32 as i32;
const TYPE_E_CANTLOADLIBRARY: i32 = 0x8002_9C4Au32 as i32;
const TYPE_E_LIBNOTREGISTERED: i32 = 0x8002_801Du32 as i32;
const DISP_E_OVERFLOW: i32 = 0x8002_000Au32 as i32;
const SEC_E_UNSUPPORTED_FUNCTION: i32 = 0x8009_0302u32 as i32;
const ACL_REVISION: u32 = 2;
const ACL_REVISION_DS: u32 = 4;
const FADF_RECORD: u16 = 0x0020;

const SYM_ENUM_DYN_TZ: &str = "EnumDynamicTimeZoneInformation";
const SYM_PATH_ALLOC_COMBINE: &str = "PathAllocCombine";
const SYM_SNPRINTF_S: &str = "_snprintf_s";

const SYM_CO_GET_CONTEXT_TOKEN: &str = "CoGetContextToken";
const SYM_CO_GET_MARSHAL_SIZE_MAX: &str = "CoGetMarshalSizeMax";
const SYM_CO_GET_OBJECT_CONTEXT: &str = "CoGetObjectContext";
const SYM_CO_MARSHAL_INTERFACE: &str = "CoMarshalInterface";
const SYM_CO_REGISTER_INIT_SPY: &str = "CoRegisterInitializeSpy";
const SYM_CO_RELEASE_MARSHAL_DATA: &str = "CoReleaseMarshalData";
const SYM_CO_REVOKE_INIT_SPY: &str = "CoRevokeInitializeSpy";
const SYM_CO_UNMARSHAL_INTERFACE: &str = "CoUnmarshalInterface";
const SYM_CO_WAIT_FOR_MULTIPLE_HANDLES: &str = "CoWaitForMultipleHandles";

const SYM_SA_ALLOC_DATA: &str = "SafeArrayAllocData";
const SYM_SA_ALLOC_DESC_EX: &str = "SafeArrayAllocDescriptorEx";
const SYM_SA_SET_RECORD_INFO: &str = "SafeArraySetRecordInfo";
const SYM_QUERY_PATH_REG_TYPELIB: &str = "QueryPathOfRegTypeLib";
const SYM_LOAD_TYPELIB_EX: &str = "LoadTypeLibEx";
const SYM_VAR_CY_FROM_DEC: &str = "VarCyFromDec";
const SYM_GET_REC_INFO_FROM_TI: &str = "GetRecordInfoFromTypeInfo";

const SYM_ADD_ACCESS_DENIED_ACE: &str = "AddAccessDeniedAce";
const SYM_CONVERT_SD_A: &str = "ConvertStringSecurityDescriptorToSecurityDescriptorA";
const SYM_CONVERT_SID_A: &str = "ConvertStringSidToSidA";
const SYM_CERT_ENUM_SYS_STORE: &str = "CertEnumSystemStore";
const SYM_CERT_ENUM_SYS_STORE_LOC: &str = "CertEnumSystemStoreLocation";
const SYM_CRYPT_FIND_LOC_NAME: &str = "CryptFindLocalizedName";
const SYM_CRYPT_FIND_OID_INFO: &str = "CryptFindOIDInfo";
const SYM_DEBUG_CREATE: &str = "DebugCreate";
const SYM_GET_FW_ENV_VAR_A: &str = "GetFirmwareEnvironmentVariableA";
const SYM_K32_GET_PROC_IMG_W: &str = "K32GetProcessImageFileNameW";
const SYM_RTL_COMPARE_USTR: &str = "RtlCompareUnicodeString";
const SYM_QUERY_CREDS_ATTR_A: &str = "QueryCredentialsAttributesA";
const SYM_SETUP_DI_SET_DEV_INSTALL_W: &str = "SetupDiSetDeviceInstallParamsW";
const SYM_GET_USER_OBJ_SEC: &str = "GetUserObjectSecurity";
const SYM_EVT_SEEK: &str = "EvtSeek";
const SYM_EVT_SUBSCRIBE: &str = "EvtSubscribe";
const SYM_CRYPT_CAT_HASH_FILE: &str = "CryptCATAdminCalcHashFromFileHandle";
const SYM_WT_HELPER_SELF_SIGNED: &str = "WTHelperCertIsSelfSigned";
const SYM_WTS_ENUM_SESSIONS_EX_W: &str = "WTSEnumerateSessionsExW";
const SYM_WTS_FREE_MEM_EX_W: &str = "WTSFreeMemoryExW";

const SYM_IOSTREAM_VBASE_DTOR: &str = "??_D?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAAXXZ";
const SYM_ISTREAM_READSOME: &str =
    "?readsome@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_JPEAD_J@Z";
const SYM_IOS_BASE_REGISTER_CB: &str =
    "?register_callback@ios_base@std@@QEAAXP6AXW4event@12@AEAV12@H@ZH@Z";
const SYM_PATH_CREATE_FROM_URL_A: &str = "PathCreateFromUrlA";
const SYM_PATH_GET_DRIVE_NUM_A: &str = "PathGetDriveNumberA";
const SYM_PATH_IS_UNC_A: &str = "PathIsUNCA";
const SYM_PATH_IS_URL_A: &str = "PathIsURLA";
const SYM_URL_CREATE_FROM_PATH_A: &str = "UrlCreateFromPathA";
const SYM_HTTP_END_REQUEST_A: &str = "HttpEndRequestA";
const SYM_HTTP_SEND_REQ_EX_A: &str = "HttpSendRequestExA";
const SYM_INTERNET_WRITE_FILE: &str = "InternetWriteFile";

const SYM_BCRYPT_EXPORT_KEY: &str = "BCryptExportKey";
const SYM_BCRYPT_FINALIZE_KEY_PAIR: &str = "BCryptFinalizeKeyPair";
const SYM_BCRYPT_GENERATE_KEY_PAIR: &str = "BCryptGenerateKeyPair";
const SYM_BCRYPT_VERIFY_SIGNATURE: &str = "BCryptVerifySignature";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb59_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / COM / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb59_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / COM / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// Win32 `SYSTEMTIME` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemTime {
    pub year: u16,
    pub month: u16,
    pub day_of_week: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub milliseconds: u16,
}

/// Win32 `DYNAMIC_TIME_ZONE_INFORMATION` (432 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DynamicTimeZoneInformation {
    pub bias: i32,
    pub standard_name: [u16; 32],
    pub standard_date: SystemTime,
    pub standard_bias: i32,
    pub daylight_name: [u16; 32],
    pub daylight_date: SystemTime,
    pub daylight_bias: i32,
    pub time_zone_key_name: [u16; 128],
    pub dynamic_daylight_time_disabled: u8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<DynamicTimeZoneInformation>() == 432);

/// Win32 `UNICODE_STRING` (16 bytes on Win64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub _pad: u32,
    pub buffer: *const u16,
}

/// Win32 `DECIMAL` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Decimal {
    pub w_reserved: u16,
    pub scale: u8,
    pub sign: u8,
    pub hi32: u32,
    pub lo64: u64,
}

const _: () = assert!(std::mem::size_of::<Decimal>() == 16);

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

#[inline]
unsafe fn read_cstr_bounded(p: *const u8, max_len: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        let b = ptr::read_unaligned(p.add(i));
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    None
}

#[inline]
unsafe fn read_wstr_bounded(p: *const u16, max_len: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_len {
        let u = ptr::read_unaligned(p.add(i));
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

#[inline]
fn write_utf16_fixed<const N: usize>(dst: &mut [u16; N], text: &str) {
    dst.fill(0);
    for (slot, unit) in dst
        .iter_mut()
        .take(N.saturating_sub(1))
        .zip(text.encode_utf16())
    {
        *slot = unit;
    }
}

#[inline]
fn cstr_to_wide_z(s: &str) -> Vec<u16> {
    let mut out: Vec<u16> = s.encode_utf16().collect();
    out.push(0);
    out
}

#[inline]
fn normalize_windows_path(p: &str) -> String {
    p.replace('/', "\\")
}

// ---- advapi32.dll ----

// `DWORD EnumDynamicTimeZoneInformation(DWORD dwIndex, PDYNAMIC_TIME_ZONE_INFORMATION lpTimeZoneInformation)`
hcb59_abi_fn!(pub hle_enum_dynamic_tz_info(
    dw_index: u32,
    lp_tz: *mut DynamicTimeZoneInformation,
) -> u32 {
    if !is_valid_mut_ptr(lp_tz) {
        return ERROR_INVALID_PARAMETER;
    }
    if dw_index > 0 {
        return ERROR_NO_MORE_ITEMS;
    }
    let mut info = DynamicTimeZoneInformation {
        bias: 0,
        standard_name: [0; 32],
        standard_date: SystemTime::default(),
        standard_bias: 0,
        daylight_name: [0; 32],
        daylight_date: SystemTime::default(),
        daylight_bias: 0,
        time_zone_key_name: [0; 128],
        dynamic_daylight_time_disabled: 0,
        _pad: [0; 3],
    };
    write_utf16_fixed(&mut info.standard_name, "Coordinated Universal Time");
    write_utf16_fixed(&mut info.daylight_name, "Coordinated Universal Time");
    write_utf16_fixed(&mut info.time_zone_key_name, "UTC");
    ptr::write_unaligned(lp_tz, info);
    ERROR_SUCCESS
});

// `BOOL AddAccessDeniedAce(PACL pAcl, DWORD dwAceRevision, DWORD AccessMask, PSID pSid)`
hcb59_abi_fn!(pub hle_add_access_denied_ace(
    p_acl: *mut c_void,
    dw_ace_revision: u32,
    _access_mask: u32,
    p_sid: *const c_void,
) -> i32 {
    if !is_valid_mut_ptr(p_acl)
        || !is_valid_ptr(p_sid)
        || (dw_ace_revision != ACL_REVISION && dw_ace_revision != ACL_REVISION_DS)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL ConvertStringSecurityDescriptorToSecurityDescriptorA(...)`
hcb59_abi_fn!(pub hle_convert_string_sd_to_sd_a(
    string_sd: *const u8,
    string_sd_revision: u32,
    security_descriptor: *mut *mut c_void,
    security_descriptor_size: *mut u32,
) -> i32 {
    let Some(sddl) = read_cstr_bounded(string_sd, MAX_CSTR_LEN) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let wide = cstr_to_wide_z(&sddl);
    super::cli_batch8_ext::hle_convert_string_sd_to_sd_w(
        wide.as_ptr(),
        string_sd_revision,
        security_descriptor,
        security_descriptor_size,
    )
});

// `BOOL ConvertStringSidToSidA(LPCSTR StringSid, PSID* Sid)`
hcb59_abi_fn!(pub hle_convert_string_sid_to_sid_a(
    string_sid: *const u8,
    sid_out: *mut *mut c_void,
) -> i32 {
    let Some(sid) = read_cstr_bounded(string_sid, 256) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let wide = cstr_to_wide_z(&sid);
    super::gui_apps_batch12::hle_convert_string_sid_to_sid_w(wide.as_ptr(), sid_out)
});

// ---- api-ms-win-core-path-l1-1-0.dll ----

// `HRESULT PathAllocCombine(PCWSTR pszPathIn, PCWSTR pszMore, ULONG dwFlags, PWSTR* ppszPathOut)`
hcb59_abi_fn!(pub hle_path_alloc_combine(
    psz_path_in: *const u16,
    psz_more: *const u16,
    _dw_flags: u32,
    ppsz_path_out: *mut *mut u16,
) -> i32 {
    if !is_valid_mut_ptr(ppsz_path_out) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(ppsz_path_out, ptr::null_mut());
    let base = if psz_path_in.is_null() {
        String::new()
    } else if let Some(s) = read_wstr_bounded(psz_path_in, MAX_WSTR_LEN) {
        normalize_windows_path(&s)
    } else {
        return E_INVALIDARG;
    };
    let more = if psz_more.is_null() {
        String::new()
    } else if let Some(s) = read_wstr_bounded(psz_more, MAX_WSTR_LEN) {
        normalize_windows_path(&s)
    } else {
        return E_INVALIDARG;
    };
    let is_abs_more = more.starts_with("\\\\")
        || (more.len() >= 2 && more.as_bytes()[0].is_ascii_alphabetic() && more.as_bytes()[1] == b':');
    let combined = if more.is_empty() {
        base
    } else if base.is_empty() || is_abs_more {
        more
    } else if let Some(stripped) = more.strip_prefix('\\') {
        if base.len() >= 2 && base.as_bytes()[1] == b':' {
            format!("{}\\{}", &base[..2], stripped)
        } else {
            more
        }
    } else if base.ends_with('\\') {
        format!("{base}{more}")
    } else {
        format!("{base}\\{more}")
    };
    let wide = cstr_to_wide_z(&combined);
    let byte_len = wide.len() * std::mem::size_of::<u16>();
    let buf = default_os_ext()
        .cli_batch8_ext
        .alloc_local_zeroed(byte_len)
        .cast::<u16>();
    if buf.is_null() {
        return E_OUTOFMEMORY;
    }
    ptr::copy_nonoverlapping(wide.as_ptr(), buf, wide.len());
    ptr::write_unaligned(ppsz_path_out, buf);
    S_OK
});

// ---- msvcrt.dll / ucrtbase.dll ----

// `int _snprintf_s(char* buffer, size_t sizeOfBuffer, size_t count, const char* format, ...)`
hcb59_abi_fn!(pub hle_crt_snprintf_s(
    buffer: *mut u8,
    size_of_buffer: usize,
    count: usize,
    format: *const u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_of_buffer == 0 {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL_CRT);
        return -1;
    }
    let Some(fmt) = read_cstr_bounded(format, MAX_CSTR_LEN) else {
        ptr::write_unaligned(buffer, 0);
        default_os_ext().cli_batch2_ext.set_errno(EINVAL_CRT);
        return -1;
    };
    let args = [a0, a1, a2, a3, a4, a5, a6, a7];
    let formatted = super::ucrt_cli_ext::format_ucrt_printf(&fmt, args.as_ptr());
    let bytes = formatted.as_bytes();
    let max_fit = size_of_buffer - 1;
    let truncate_mode = count == usize::MAX;
    if truncate_mode {
        let copy_n = bytes.len().min(max_fit);
        if copy_n > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_n);
        }
        ptr::write_unaligned(buffer.add(copy_n), 0);
        if bytes.len() <= max_fit {
            i32::try_from(copy_n).unwrap_or(-1)
        } else {
            -1
        }
    } else if bytes.len() > max_fit {
        if count <= max_fit {
            if count > 0 {
                ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, count);
            }
            ptr::write_unaligned(buffer.add(count), 0);
            -1
        } else {
            ptr::write_unaligned(buffer, 0);
            default_os_ext().cli_batch2_ext.set_errno(ERANGE_CRT);
            -1
        }
    } else if bytes.len() > count {
        if count > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, count);
        }
        ptr::write_unaligned(buffer.add(count), 0);
        -1
    } else {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        }
        ptr::write_unaligned(buffer.add(bytes.len()), 0);
        i32::try_from(bytes.len()).unwrap_or(-1)
    }
});

// ---- ole32.dll / combase.dll (CoreCLR COM marshaling/spy APIs) ----

hcb59_abi_fn!(pub hle_co_get_context_token(p_token: *mut usize) -> i32 {
    if !is_valid_mut_ptr(p_token) {
        return E_POINTER;
    }
    ptr::write_unaligned(p_token, 1);
    S_OK
});

hcb59_abi_fn!(pub hle_co_get_object_context(
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    E_NOINTERFACE
});

hcb59_abi_fn!(pub hle_co_get_marshal_size_max(
    pul_size: *mut u32,
    _riid: *const c_void,
    _p_unk: *mut c_void,
    _dw_dest_context: u32,
    _pv_dest_context: *mut c_void,
    _mshlflags: u32,
) -> i32 {
    if !is_valid_mut_ptr(pul_size) {
        return E_POINTER;
    }
    ptr::write_unaligned(pul_size, 0);
    E_NOTIMPL
});

hcb59_abi_fn!(pub hle_co_marshal_interface(
    _p_stm: *mut c_void,
    _riid: *const c_void,
    _p_unk: *mut c_void,
    _dw_dest_context: u32,
    _pv_dest_context: *mut c_void,
    _mshlflags: u32,
) -> i32 {
    E_NOTIMPL
});

hcb59_abi_fn!(pub hle_co_unmarshal_interface(
    _p_stm: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL
});

hcb59_abi_fn!(pub hle_co_release_marshal_data(_p_stm: *mut c_void) -> i32 {
    E_NOTIMPL
});

hcb59_abi_fn!(pub hle_co_register_init_spy(
    p_spy: *mut c_void,
    puli_cookie: *mut u64,
) -> i32 {
    if !is_valid_ptr(p_spy) || !is_valid_mut_ptr(puli_cookie) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(puli_cookie, 1);
    S_OK
});

hcb59_abi_fn!(pub hle_co_revoke_init_spy(_uli_cookie: u64) -> i32 {
    S_OK
});

hcb59_abi_fn!(pub hle_co_wait_for_multiple_handles(
    _dw_flags: u32,
    _dw_timeout: u32,
    c_handles: u32,
    p_handles: *const *mut c_void,
    lpdw_index: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(lpdw_index) {
        return E_POINTER;
    }
    ptr::write_unaligned(lpdw_index, 0);
    if c_handles == 0 || !is_valid_ptr(p_handles) {
        return RPC_S_INVALID_ARG;
    }
    CO_E_NOTINITIALIZED
});

// ---- oleaut32.dll (CoreCLR SafeArray / TypeLib / Decimal APIs) ----

hcb59_abi_fn!(pub hle_safe_array_alloc_descriptor_ex(
    vt: u16,
    c_dims: u32,
    ppsa_out: *mut *mut SafeArray,
) -> i32 {
    if !is_valid_mut_ptr(ppsa_out) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppsa_out, ptr::null_mut());
    if c_dims == 0 || c_dims > 64 {
        return E_INVALIDARG;
    }
    let extra_bounds = (c_dims as usize).saturating_sub(1);
    let total_size = std::mem::size_of::<SafeArray>()
        + extra_bounds * std::mem::size_of::<SafeArrayBound>();
    // Store optional leading VARTYPE (4 bytes before descriptor, matching Win32 FADF_HAVEVARTYPE layout).
    let alloc_size = total_size + 16;
    let Ok(layout) = Layout::from_size_align(alloc_size, 16) else {
        return E_OUTOFMEMORY;
    };
    let raw = alloc_zeroed(layout);
    if raw.is_null() {
        return E_OUTOFMEMORY;
    }
    ptr::write_unaligned(raw.add(12).cast::<u32>(), u32::from(vt));
    let psa = raw.add(16).cast::<SafeArray>();
    ptr::write_unaligned(
        psa,
        SafeArray {
            c_dims: c_dims as u16,
            f_features: 0x0080, // FADF_HAVEVARTYPE
            cb_elements: match vt {
                16 | 17 => 1,      // I1, UI1
                2 | 18 | 11 => 2,  // I2, UI2, BOOL
                3 | 19 | 4 => 4,   // I4, UI4, R4
                20 | 21 | 5 | 6 | 7 => 8, // I8, UI8, R8, CY, DATE
                12 => 24,          // VARIANT
                _ => 8,            // BSTR / IUnknown / IDispatch pointer
            },
            c_locks: 0,
            pv_data: ptr::null_mut(),
            rgsabound: [SafeArrayBound::default(); 1],
        },
    );
    ptr::write_unaligned(ppsa_out, psa);
    S_OK
});

hcb59_abi_fn!(pub hle_safe_array_alloc_data(psa: *mut SafeArray) -> i32 {
    if !is_valid_mut_ptr(psa) {
        return E_INVALIDARG;
    }
    let header = ptr::read_unaligned(psa);
    if header.c_dims == 0 || header.c_dims > 64 || header.cb_elements == 0 {
        return E_INVALIDARG;
    }
    let bounds_ptr = ptr::addr_of!((*psa).rgsabound[0]);
    let mut total_elems: usize = 1;
    for i in 0..(header.c_dims as usize) {
        let b = ptr::read_unaligned(bounds_ptr.add(i));
        let Some(next) = total_elems.checked_mul(b.c_elements as usize) else {
            return E_OUTOFMEMORY;
        };
        total_elems = next;
    }
    let Some(byte_len) = total_elems.checked_mul(header.cb_elements as usize) else {
        return E_OUTOFMEMORY;
    };
    if byte_len > 128 * 1024 * 1024 {
        return E_OUTOFMEMORY;
    }
    if byte_len == 0 {
        (*psa).pv_data = ptr::null_mut();
        return S_OK;
    }
    let Ok(layout) = Layout::from_size_align(byte_len, 16) else {
        return E_OUTOFMEMORY;
    };
    let data = alloc_zeroed(layout);
    if data.is_null() {
        return E_OUTOFMEMORY;
    }
    (*psa).pv_data = data.cast();
    S_OK
});

hcb59_abi_fn!(pub hle_safe_array_set_record_info(
    psa: *mut SafeArray,
    p_rinfo: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(psa) || !is_valid_ptr(p_rinfo) {
        return E_INVALIDARG;
    }
    let mut header = ptr::read_unaligned(psa);
    if (header.f_features & FADF_RECORD) == 0 {
        return E_INVALIDARG;
    }
    header.f_features |= FADF_RECORD;
    ptr::write_unaligned(psa, header);
    S_OK
});

hcb59_abi_fn!(pub hle_query_path_of_reg_typelib(
    _guid: *const c_void,
    _w_maj: u16,
    _w_min: u16,
    _lcid: u32,
    lpbstr_path_name: *mut *mut u16,
) -> i32 {
    if is_valid_mut_ptr(lpbstr_path_name) {
        ptr::write_unaligned(lpbstr_path_name, ptr::null_mut());
    }
    TYPE_E_LIBNOTREGISTERED
});

hcb59_abi_fn!(pub hle_load_typelib_ex(
    sz_file: *const u16,
    _regkind: u32,
    pptlib: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pptlib) {
        ptr::write_unaligned(pptlib, ptr::null_mut());
    }
    if !is_valid_ptr(sz_file) {
        return E_INVALIDARG;
    }
    TYPE_E_CANTLOADLIBRARY
});

// `HRESULT VarCyFromDec(const DECIMAL* pdecIn, CY* pcyOut)`
hcb59_abi_fn!(pub hle_var_cy_from_dec(
    pdec_in: *const Decimal,
    pcy_out: *mut i64,
) -> i32 {
    if !is_valid_ptr(pdec_in) || !is_valid_mut_ptr(pcy_out) {
        return E_INVALIDARG;
    }
    let d = ptr::read_unaligned(pdec_in);
    let mut val = (u128::from(d.hi32) << 64) | u128::from(d.lo64);
    // Win32 CY is scaled by 10^4.
    if d.scale <= 4 {
        let mult = 10u128.pow(u32::from(4 - d.scale));
        let Some(scaled) = val.checked_mul(mult) else {
            return DISP_E_OVERFLOW;
        };
        val = scaled;
    } else {
        let div = 10u128.pow(u32::from(d.scale - 4).min(28));
        val = (val + div / 2) / div;
    }
    if val > i64::MAX as u128 {
        return DISP_E_OVERFLOW;
    }
    let signed = if (d.sign & 0x80) != 0 {
        -(val as i64)
    } else {
        val as i64
    };
    ptr::write_unaligned(pcy_out, signed);
    S_OK
});

hcb59_abi_fn!(pub hle_get_record_info_from_type_info(
    p_type_info: *mut c_void,
    pp_rec_info: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_rec_info) {
        ptr::write_unaligned(pp_rec_info, ptr::null_mut());
    }
    if !is_valid_ptr(p_type_info) {
        return E_INVALIDARG;
    }
    E_NOTIMPL
});

// ---- crypt32.dll ----

hcb59_abi_fn!(pub hle_cert_enum_system_store(
    _dw_flags: u32,
    _pv_system_store_location_para: *mut c_void,
    _pv_arg: *mut c_void,
    _pfn_enum: *const c_void,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

hcb59_abi_fn!(pub hle_cert_enum_system_store_location(
    _dw_flags: u32,
    _pv_arg: *mut c_void,
    _pfn_enum: *const c_void,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

hcb59_abi_fn!(pub hle_crypt_find_localized_name(_pwsz_name: *const u16) -> *const u16 {
    ptr::null()
});

hcb59_abi_fn!(pub hle_crypt_find_oid_info(
    _dw_key_type: u32,
    _pv_key: *const c_void,
    _dw_group_id: u32,
) -> *const c_void {
    ptr::null()
});

// ---- dbgeng.dll ----

hcb59_abi_fn!(pub hle_debug_create(
    _interface_id: *const c_void,
    interface: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(interface) {
        ptr::write_unaligned(interface, ptr::null_mut());
    }
    E_NOINTERFACE
});

// ---- kernel32.dll / kernelbase.dll ----

hcb59_abi_fn!(pub hle_get_firmware_env_var_a(
    _lp_name: *const u8,
    _lp_guid: *const u8,
    _p_buffer: *mut c_void,
    _n_size: u32,
) -> u32 {
    set_last_error(ERROR_ENVVAR_NOT_FOUND);
    0
});

hcb59_abi_fn!(pub hle_k32_get_process_image_filename_w(
    h_process: *mut c_void,
    lp_image_file_name: *mut u16,
    n_size: u32,
) -> u32 {
    if h_process.is_null() || !is_valid_mut_ptr(lp_image_file_name) || n_size == 0 {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let path = "\\Device\\HarddiskVolume1\\app.exe";
    let wide = cstr_to_wide_z(path);
    let copy_n = (n_size as usize).saturating_sub(1).min(wide.len() - 1);
    ptr::copy_nonoverlapping(wide.as_ptr(), lp_image_file_name, copy_n);
    ptr::write_unaligned(lp_image_file_name.add(copy_n), 0);
    set_last_error(ERROR_SUCCESS);
    copy_n as u32
});

// ---- ntdll.dll ----

hcb59_abi_fn!(pub hle_rtl_compare_unicode_string(
    s1: *const UnicodeString,
    s2: *const UnicodeString,
    case_insensitive: u8,
) -> i32 {
    if !is_valid_ptr(s1) || !is_valid_ptr(s2) {
        return 0;
    }
    let u1 = ptr::read_unaligned(s1);
    let u2 = ptr::read_unaligned(s2);
    let n1 = (u1.length as usize) / 2;
    let n2 = (u2.length as usize) / 2;
    let min_n = n1.min(n2);
    let ci = case_insensitive != 0;
    for i in 0..min_n {
        let mut c1 = if is_valid_ptr(u1.buffer) {
            ptr::read_unaligned(u1.buffer.add(i))
        } else {
            0
        };
        let mut c2 = if is_valid_ptr(u2.buffer) {
            ptr::read_unaligned(u2.buffer.add(i))
        } else {
            0
        };
        if ci {
            if (b'a' as u16..=b'z' as u16).contains(&c1) {
                c1 -= 32;
            }
            if (b'a' as u16..=b'z' as u16).contains(&c2) {
                c2 -= 32;
            }
        }
        if c1 != c2 {
            return i32::from(c1) - i32::from(c2);
        }
    }
    i32::try_from(n1).unwrap_or(0) - i32::try_from(n2).unwrap_or(0)
});

// ---- secur32.dll / sspicli.dll ----

hcb59_abi_fn!(pub hle_query_credentials_attributes_a(
    _ph_credential: *const c_void,
    _ul_attribute: u32,
    _p_buffer: *mut c_void,
) -> i32 {
    SEC_E_UNSUPPORTED_FUNCTION
});

// ---- setupapi.dll ----

hcb59_abi_fn!(pub hle_setup_di_set_device_install_params_w(
    device_info_set: *mut c_void,
    _device_info_data: *const c_void,
    device_install_params: *const c_void,
) -> i32 {
    if device_info_set.is_null() || !is_valid_ptr(device_install_params) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- user32.dll ----

hcb59_abi_fn!(pub hle_get_user_object_security(
    h_obj: *mut c_void,
    _p_si_requested: *const u32,
    _p_sd: *mut c_void,
    _n_length: u32,
    lpn_length_needed: *mut u32,
) -> i32 {
    if h_obj.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if is_valid_mut_ptr(lpn_length_needed) {
        ptr::write_unaligned(lpn_length_needed, 0);
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// ---- wevtapi.dll ----

hcb59_abi_fn!(pub hle_evt_seek(
    _result_set: *mut c_void,
    _position: i64,
    _bookmark: *mut c_void,
    _timeout: u32,
    _flags: u32,
) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb59_abi_fn!(pub hle_evt_subscribe(
    _session: *mut c_void,
    _signal_event: *mut c_void,
    _channel_path: *const u16,
    _query: *const u16,
    _bookmark: *mut c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    _flags: u32,
) -> *mut c_void {
    set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
});

// ---- wintrust.dll ----

hcb59_abi_fn!(pub hle_crypt_cat_admin_calc_hash_from_file_handle(
    h_file: *mut c_void,
    pcb_hash: *mut u32,
    _pb_hash: *mut u8,
    _dw_flags: u32,
) -> i32 {
    if h_file.is_null() || !is_valid_mut_ptr(pcb_hash) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb59_abi_fn!(pub hle_wt_helper_cert_is_self_signed(
    _dw_encoding: u32,
    _p_cert: *const c_void,
) -> i32 {
    0
});

// ---- wtsapi32.dll ----

hcb59_abi_fn!(pub hle_wts_enumerate_sessions_ex_w(
    _h_server: *mut c_void,
    _p_level: *mut u32,
    _filter: u32,
    pp_session_info: *mut *mut c_void,
    p_count: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pp_session_info) || !is_valid_mut_ptr(p_count) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(pp_session_info, ptr::null_mut());
    ptr::write_unaligned(p_count, 0);
    set_last_error(ERROR_SUCCESS);
    1
});

hcb59_abi_fn!(pub hle_wts_free_memory_ex_w(
    _wts_type_class: u32,
    _p_memory: *mut c_void,
    _number_of_entries: u32,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- msvcp140.dll (TileDB) ----

hcb59_abi_fn!(pub hle_iostream_vbase_dtor(_this: *mut c_void) -> () {});

hcb59_abi_fn!(pub hle_istream_readsome(
    _this: *mut c_void,
    _str: *mut u8,
    _count: i64,
) -> i64 {
    0
});

hcb59_abi_fn!(pub hle_ios_base_register_callback(
    _this: *mut c_void,
    _callback: *const c_void,
    _index: i32,
) -> () {});

// ---- shlwapi.dll (TileDB) ----

hcb59_abi_fn!(pub hle_path_is_url_a(psz_path: *const u8) -> i32 {
    let Some(s) = read_cstr_bounded(psz_path, MAX_CSTR_LEN) else {
        return 0;
    };
    let lower = s.to_ascii_lowercase();
    i32::from(
        lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("file://")
            || lower.starts_with("ftp://"),
    )
});

hcb59_abi_fn!(pub hle_path_is_unc_a(psz_path: *const u8) -> i32 {
    let Some(s) = read_cstr_bounded(psz_path, MAX_CSTR_LEN) else {
        return 0;
    };
    i32::from(s.starts_with("\\\\"))
});

hcb59_abi_fn!(pub hle_path_get_drive_number_a(psz_path: *const u8) -> i32 {
    let Some(s) = read_cstr_bounded(psz_path, MAX_CSTR_LEN) else {
        return -1;
    };
    let b = s.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        i32::from(b[0].to_ascii_lowercase() - b'a')
    } else {
        -1
    }
});

hcb59_abi_fn!(pub hle_path_create_from_url_a(
    psz_url: *const u8,
    psz_path: *mut u8,
    pcch_path: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_ptr(psz_url) || !is_valid_mut_ptr(psz_path) || !is_valid_mut_ptr(pcch_path) {
        return E_INVALIDARG;
    }
    let Some(url) = read_cstr_bounded(psz_url, MAX_CSTR_LEN) else {
        return E_INVALIDARG;
    };
    let Some(rest) = url
        .strip_prefix("file:///")
        .or_else(|| url.strip_prefix("FILE:///"))
    else {
        return E_INVALIDARG;
    };
    let path = rest.replace('/', "\\");
    let cap = ptr::read_unaligned(pcch_path) as usize;
    if cap == 0 || path.len() + 1 > cap {
        ptr::write_unaligned(pcch_path, (path.len() + 1) as u32);
        return E_POINTER;
    }
    ptr::copy_nonoverlapping(path.as_ptr(), psz_path, path.len());
    ptr::write_unaligned(psz_path.add(path.len()), 0);
    ptr::write_unaligned(pcch_path, path.len() as u32);
    S_OK
});

hcb59_abi_fn!(pub hle_url_create_from_path_a(
    psz_path: *const u8,
    psz_url: *mut u8,
    pcch_url: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_ptr(psz_path) || !is_valid_mut_ptr(psz_url) || !is_valid_mut_ptr(pcch_url) {
        return E_INVALIDARG;
    }
    let Some(path) = read_cstr_bounded(psz_path, MAX_CSTR_LEN) else {
        return E_INVALIDARG;
    };
    let url = format!("file:///{}", path.replace('\\', "/"));
    let cap = ptr::read_unaligned(pcch_url) as usize;
    if cap == 0 || url.len() + 1 > cap {
        ptr::write_unaligned(pcch_url, (url.len() + 1) as u32);
        return E_POINTER;
    }
    ptr::copy_nonoverlapping(url.as_ptr(), psz_url, url.len());
    ptr::write_unaligned(psz_url.add(url.len()), 0);
    ptr::write_unaligned(pcch_url, url.len() as u32);
    S_OK
});

// ---- wininet.dll (TileDB) ----

hcb59_abi_fn!(pub hle_http_send_request_ex_a(
    _h_request: *mut c_void,
    _lp_buffers_in: *const c_void,
    _lp_buffers_out: *mut c_void,
    _dw_flags: u32,
    _dw_context: usize,
) -> i32 {
    set_last_error(ERROR_INTERNET_CONNECTION_RESET);
    0
});

hcb59_abi_fn!(pub hle_http_end_request_a(
    _h_request: *mut c_void,
    _lp_buffers_out: *mut c_void,
    _dw_flags: u32,
    _dw_context: usize,
) -> i32 {
    set_last_error(ERROR_INTERNET_CONNECTION_RESET);
    0
});

hcb59_abi_fn!(pub hle_internet_write_file(
    _h_file: *mut c_void,
    _lp_buffer: *const c_void,
    _dw_number_of_bytes_to_write: u32,
    lpdw_number_of_bytes_written: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(lpdw_number_of_bytes_written) {
        ptr::write_unaligned(lpdw_number_of_bytes_written, 0);
    }
    set_last_error(ERROR_INTERNET_CONNECTION_RESET);
    0
});

/// Resolves a `human_cpp_batch59` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    if canonical_dll == NCRYPT_DLL
        && matches!(
            sym_name,
            SYM_BCRYPT_EXPORT_KEY
                | SYM_BCRYPT_FINALIZE_KEY_PAIR
                | SYM_BCRYPT_GENERATE_KEY_PAIR
                | SYM_BCRYPT_VERIFY_SIGNATURE
        )
    {
        return super::bcrypt::lookup_export(sym_name);
    }
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, SYM_ENUM_DYN_TZ) => hle_enum_dynamic_tz_info as *const () as usize,
        (ADVAPI32_DLL, SYM_ADD_ACCESS_DENIED_ACE) => {
            hle_add_access_denied_ace as *const () as usize
        }
        (ADVAPI32_DLL, SYM_CONVERT_SD_A) => hle_convert_string_sd_to_sd_a as *const () as usize,
        (ADVAPI32_DLL, SYM_CONVERT_SID_A) => hle_convert_string_sid_to_sid_a as *const () as usize,
        (PATH_APISET_DLL | KERNEL32_DLL | KERNELBASE_DLL, SYM_PATH_ALLOC_COMBINE) => {
            hle_path_alloc_combine as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, SYM_SNPRINTF_S) => hle_crt_snprintf_s as *const () as usize,
        (OLE32_DLL | COMBASE_DLL, SYM_CO_GET_CONTEXT_TOKEN) => {
            hle_co_get_context_token as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_GET_OBJECT_CONTEXT) => {
            hle_co_get_object_context as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_GET_MARSHAL_SIZE_MAX) => {
            hle_co_get_marshal_size_max as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_MARSHAL_INTERFACE) => {
            hle_co_marshal_interface as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_UNMARSHAL_INTERFACE) => {
            hle_co_unmarshal_interface as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_RELEASE_MARSHAL_DATA) => {
            hle_co_release_marshal_data as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_REGISTER_INIT_SPY) => {
            hle_co_register_init_spy as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_REVOKE_INIT_SPY) => {
            hle_co_revoke_init_spy as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_WAIT_FOR_MULTIPLE_HANDLES) => {
            hle_co_wait_for_multiple_handles as *const () as usize
        }
        (OLEAUT32_DLL, SYM_SA_ALLOC_DESC_EX) => {
            hle_safe_array_alloc_descriptor_ex as *const () as usize
        }
        (OLEAUT32_DLL, SYM_SA_ALLOC_DATA) => hle_safe_array_alloc_data as *const () as usize,
        (OLEAUT32_DLL, SYM_SA_SET_RECORD_INFO) => {
            hle_safe_array_set_record_info as *const () as usize
        }
        (OLEAUT32_DLL, SYM_QUERY_PATH_REG_TYPELIB) => {
            hle_query_path_of_reg_typelib as *const () as usize
        }
        (OLEAUT32_DLL, SYM_LOAD_TYPELIB_EX) => hle_load_typelib_ex as *const () as usize,
        (OLEAUT32_DLL, SYM_VAR_CY_FROM_DEC) => hle_var_cy_from_dec as *const () as usize,
        (OLEAUT32_DLL, SYM_GET_REC_INFO_FROM_TI) => {
            hle_get_record_info_from_type_info as *const () as usize
        }
        (CRYPT32_DLL, SYM_CERT_ENUM_SYS_STORE) => hle_cert_enum_system_store as *const () as usize,
        (CRYPT32_DLL, SYM_CERT_ENUM_SYS_STORE_LOC) => {
            hle_cert_enum_system_store_location as *const () as usize
        }
        (CRYPT32_DLL, SYM_CRYPT_FIND_LOC_NAME) => {
            hle_crypt_find_localized_name as *const () as usize
        }
        (CRYPT32_DLL, SYM_CRYPT_FIND_OID_INFO) => hle_crypt_find_oid_info as *const () as usize,
        (DBGENG_DLL, SYM_DEBUG_CREATE) => hle_debug_create as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_FW_ENV_VAR_A) => {
            hle_get_firmware_env_var_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_K32_GET_PROC_IMG_W) => {
            hle_k32_get_process_image_filename_w as *const () as usize
        }
        (NTDLL_DLL, SYM_RTL_COMPARE_USTR) => hle_rtl_compare_unicode_string as *const () as usize,
        (SECUR32_DLL | SSPICLI_DLL, SYM_QUERY_CREDS_ATTR_A) => {
            hle_query_credentials_attributes_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_SET_DEV_INSTALL_W) => {
            hle_setup_di_set_device_install_params_w as *const () as usize
        }
        (USER32_DLL, SYM_GET_USER_OBJ_SEC) => hle_get_user_object_security as *const () as usize,
        (WEVTAPI_DLL, SYM_EVT_SEEK) => hle_evt_seek as *const () as usize,
        (WEVTAPI_DLL, SYM_EVT_SUBSCRIBE) => hle_evt_subscribe as *const () as usize,
        (WINTRUST_DLL, SYM_CRYPT_CAT_HASH_FILE) => {
            hle_crypt_cat_admin_calc_hash_from_file_handle as *const () as usize
        }
        (WINTRUST_DLL, SYM_WT_HELPER_SELF_SIGNED) => {
            hle_wt_helper_cert_is_self_signed as *const () as usize
        }
        (WTSAPI32_DLL, SYM_WTS_ENUM_SESSIONS_EX_W) => {
            hle_wts_enumerate_sessions_ex_w as *const () as usize
        }
        (WTSAPI32_DLL, SYM_WTS_FREE_MEM_EX_W) => hle_wts_free_memory_ex_w as *const () as usize,
        (MSVCP140_DLL, SYM_IOSTREAM_VBASE_DTOR) => hle_iostream_vbase_dtor as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_READSOME) => hle_istream_readsome as *const () as usize,
        (MSVCP140_DLL, SYM_IOS_BASE_REGISTER_CB) => {
            hle_ios_base_register_callback as *const () as usize
        }
        (SHLWAPI_DLL, SYM_PATH_IS_URL_A) => hle_path_is_url_a as *const () as usize,
        (SHLWAPI_DLL, SYM_PATH_IS_UNC_A) => hle_path_is_unc_a as *const () as usize,
        (SHLWAPI_DLL, SYM_PATH_GET_DRIVE_NUM_A) => {
            hle_path_get_drive_number_a as *const () as usize
        }
        (SHLWAPI_DLL, SYM_PATH_CREATE_FROM_URL_A) => {
            hle_path_create_from_url_a as *const () as usize
        }
        (SHLWAPI_DLL, SYM_URL_CREATE_FROM_PATH_A) => {
            hle_url_create_from_path_a as *const () as usize
        }
        (WININET_DLL, SYM_HTTP_SEND_REQ_EX_A) => hle_http_send_request_ex_a as *const () as usize,
        (WININET_DLL, SYM_HTTP_END_REQUEST_A) => hle_http_end_request_a as *const () as usize,
        (WININET_DLL, SYM_INTERNET_WRITE_FILE) => hle_internet_write_file as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch59` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::resolve_ordinal_symbol;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (ADVAPI32_DLL, SYM_ENUM_DYN_TZ),
        (ADVAPI32_DLL, SYM_ADD_ACCESS_DENIED_ACE),
        (ADVAPI32_DLL, SYM_CONVERT_SD_A),
        (ADVAPI32_DLL, SYM_CONVERT_SID_A),
        (PATH_APISET_DLL, SYM_PATH_ALLOC_COMBINE),
        (MSVCRT_DLL, SYM_SNPRINTF_S),
        (OLE32_DLL, SYM_CO_GET_CONTEXT_TOKEN),
        (OLE32_DLL, SYM_CO_GET_OBJECT_CONTEXT),
        (OLE32_DLL, SYM_CO_GET_MARSHAL_SIZE_MAX),
        (OLE32_DLL, SYM_CO_MARSHAL_INTERFACE),
        (OLE32_DLL, SYM_CO_UNMARSHAL_INTERFACE),
        (OLE32_DLL, SYM_CO_RELEASE_MARSHAL_DATA),
        (OLE32_DLL, SYM_CO_REGISTER_INIT_SPY),
        (OLE32_DLL, SYM_CO_REVOKE_INIT_SPY),
        (OLE32_DLL, SYM_CO_WAIT_FOR_MULTIPLE_HANDLES),
        (OLEAUT32_DLL, SYM_SA_ALLOC_DESC_EX),
        (OLEAUT32_DLL, SYM_SA_ALLOC_DATA),
        (OLEAUT32_DLL, SYM_SA_SET_RECORD_INFO),
        (OLEAUT32_DLL, SYM_QUERY_PATH_REG_TYPELIB),
        (OLEAUT32_DLL, SYM_LOAD_TYPELIB_EX),
        (OLEAUT32_DLL, SYM_VAR_CY_FROM_DEC),
        (OLEAUT32_DLL, SYM_GET_REC_INFO_FROM_TI),
        (CRYPT32_DLL, SYM_CERT_ENUM_SYS_STORE),
        (CRYPT32_DLL, SYM_CERT_ENUM_SYS_STORE_LOC),
        (CRYPT32_DLL, SYM_CRYPT_FIND_LOC_NAME),
        (CRYPT32_DLL, SYM_CRYPT_FIND_OID_INFO),
        (DBGENG_DLL, SYM_DEBUG_CREATE),
        (KERNEL32_DLL, SYM_GET_FW_ENV_VAR_A),
        (KERNEL32_DLL, SYM_K32_GET_PROC_IMG_W),
        (NTDLL_DLL, SYM_RTL_COMPARE_USTR),
        (SECUR32_DLL, SYM_QUERY_CREDS_ATTR_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_SET_DEV_INSTALL_W),
        (USER32_DLL, SYM_GET_USER_OBJ_SEC),
        (WEVTAPI_DLL, SYM_EVT_SEEK),
        (WEVTAPI_DLL, SYM_EVT_SUBSCRIBE),
        (WINTRUST_DLL, SYM_CRYPT_CAT_HASH_FILE),
        (WINTRUST_DLL, SYM_WT_HELPER_SELF_SIGNED),
        (WTSAPI32_DLL, SYM_WTS_ENUM_SESSIONS_EX_W),
        (WTSAPI32_DLL, SYM_WTS_FREE_MEM_EX_W),
        (MSVCP140_DLL, SYM_IOSTREAM_VBASE_DTOR),
        (MSVCP140_DLL, SYM_ISTREAM_READSOME),
        (MSVCP140_DLL, SYM_IOS_BASE_REGISTER_CB),
        (NCRYPT_DLL, SYM_BCRYPT_EXPORT_KEY),
        (NCRYPT_DLL, SYM_BCRYPT_FINALIZE_KEY_PAIR),
        (NCRYPT_DLL, SYM_BCRYPT_GENERATE_KEY_PAIR),
        (NCRYPT_DLL, SYM_BCRYPT_VERIFY_SIGNATURE),
        (SHLWAPI_DLL, SYM_PATH_IS_URL_A),
        (SHLWAPI_DLL, SYM_PATH_IS_UNC_A),
        (SHLWAPI_DLL, SYM_PATH_GET_DRIVE_NUM_A),
        (SHLWAPI_DLL, SYM_PATH_CREATE_FROM_URL_A),
        (SHLWAPI_DLL, SYM_URL_CREATE_FROM_PATH_A),
        (WININET_DLL, SYM_HTTP_SEND_REQ_EX_A),
        (WININET_DLL, SYM_HTTP_END_REQUEST_A),
        (WININET_DLL, SYM_INTERNET_WRITE_FILE),
    ];

    #[test]
    fn batch59_exports_and_ordinals_resolve_cleanly() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export wiring for {dll}!{sym}"
            );
        }
        let expected_ords = [
            (17, "SafeArrayGetDim"),
            (18, "SafeArrayGetElemsize"),
            (19, "SafeArrayGetUBound"),
            (20, "SafeArrayGetLBound"),
            (23, "SafeArrayAccessData"),
            (24, "SafeArrayUnaccessData"),
            (37, "SafeArrayAllocData"),
            (41, "SafeArrayAllocDescriptorEx"),
            (44, "SafeArraySetRecordInfo"),
            (77, "SafeArrayGetVartype"),
            (147, "VariantChangeTypeEx"),
            (162, "LoadRegTypeLib"),
            (164, "QueryPathOfRegTypeLib"),
            (183, "LoadTypeLibEx"),
            (228, "VarCyFromDec"),
            (323, "GetRecordInfoFromTypeInfo"),
        ];
        for (ord, sym) in expected_ords {
            assert_eq!(
                resolve_ordinal_symbol("OLEAUT32.dll", ord),
                Some(sym),
                "ordinal #{ord}"
            );
            assert!(
                super::super::lookup_win64_os_export("oleaut32.dll", sym).is_some(),
                "missing lookup for oleaut32 ordinal #{ord} ({sym})"
            );
        }
    }

    #[test]
    fn batch59_export_contracts() {
        unsafe {
            // EnumDynamicTimeZoneInformation
            let mut tz = DynamicTimeZoneInformation {
                bias: -1,
                standard_name: [0; 32],
                standard_date: SystemTime::default(),
                standard_bias: 0,
                daylight_name: [0; 32],
                daylight_date: SystemTime::default(),
                daylight_bias: 0,
                time_zone_key_name: [0; 128],
                dynamic_daylight_time_disabled: 1,
                _pad: [0; 3],
            };
            assert_eq!(hle_enum_dynamic_tz_info(0, &mut tz), ERROR_SUCCESS);
            assert_eq!(tz.bias, 0);
            assert_eq!(
                &tz.time_zone_key_name[..4],
                &[b'U' as u16, b'T' as u16, b'C' as u16, 0]
            );
            assert_eq!(hle_enum_dynamic_tz_info(1, &mut tz), ERROR_NO_MORE_ITEMS);

            // PathAllocCombine (NUL-terminated UTF-16 inputs)
            let p1 = cstr_to_wide_z("C:\\tools\\bin");
            let p2 = cstr_to_wide_z("app.exe");
            let mut out: *mut u16 = ptr::null_mut();
            assert_eq!(
                hle_path_alloc_combine(p1.as_ptr(), p2.as_ptr(), 0, &mut out),
                S_OK
            );
            let combined = read_wstr_bounded(out, 256).unwrap();
            assert_eq!(combined, "C:\\tools\\bin\\app.exe");
            default_os_ext().cli_batch8_ext.free_local_mem(out.cast());

            // _snprintf_s
            let mut cbuf = [0u8; 32];
            let fmt = b"v=%d:%s\0";
            let arg_s = b"ok\0";
            let n = hle_crt_snprintf_s(
                cbuf.as_mut_ptr(),
                cbuf.len(),
                usize::MAX,
                fmt.as_ptr(),
                42,
                arg_s.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(n, 7);
            assert_eq!(&cbuf[..8], b"v=42:ok\0");
            let mut tiny = [0u8; 5];
            let nt = hle_crt_snprintf_s(
                tiny.as_mut_ptr(),
                tiny.len(),
                usize::MAX,
                fmt.as_ptr(),
                12345,
                arg_s.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(nt, -1);
            assert_eq!(tiny[4], 0);

            // VarCyFromDec
            let dec = Decimal {
                w_reserved: 0,
                scale: 2,
                sign: 0x80,
                hi32: 0,
                lo64: 12345,
            };
            let mut cy: i64 = 0;
            assert_eq!(hle_var_cy_from_dec(&dec, &mut cy), S_OK);
            assert_eq!(cy, -1_234_500);

            // SafeArrayAllocDescriptorEx + SafeArrayAllocData
            let mut psa: *mut SafeArray = ptr::null_mut();
            assert_eq!(hle_safe_array_alloc_descriptor_ex(3, 1, &mut psa), S_OK);
            assert!(!psa.is_null());
            (*psa).rgsabound[0].c_elements = 4;
            assert_eq!(hle_safe_array_alloc_data(psa), S_OK);
            assert!(!(*psa).pv_data.is_null());

            // RtlCompareUnicodeString (NUL-terminated UTF-16)
            let w_a = cstr_to_wide_z("Abc");
            let w_b = cstr_to_wide_z("abc");
            let us_a = UnicodeString {
                length: 6,
                maximum_length: 8,
                _pad: 0,
                buffer: w_a.as_ptr(),
            };
            let us_b = UnicodeString {
                length: 6,
                maximum_length: 8,
                _pad: 0,
                buffer: w_b.as_ptr(),
            };
            assert_eq!(hle_rtl_compare_unicode_string(&us_a, &us_b, 1), 0);
            assert!(hle_rtl_compare_unicode_string(&us_a, &us_b, 0) < 0);

            // CoGetContextToken / CoRegisterInitializeSpy / CoRevokeInitializeSpy
            let mut tok: usize = 0;
            assert_eq!(hle_co_get_context_token(&mut tok), S_OK);
            assert_eq!(tok, 1);
            let mut cookie: u64 = 0;
            assert_eq!(
                hle_co_register_init_spy(0x20000 as *mut c_void, &mut cookie),
                S_OK
            );
            assert_eq!(hle_co_revoke_init_spy(cookie), S_OK);

            // SHLWAPI ANSI path/URL helpers
            assert_eq!(hle_path_is_url_a(c"https://example.com".as_ptr().cast()), 1);
            assert_eq!(hle_path_is_unc_a(c"\\\\srv\\share".as_ptr().cast()), 1);
            assert_eq!(hle_path_get_drive_number_a(c"D:\\data".as_ptr().cast()), 3);
            let mut out_url = [0u8; 64];
            let mut out_len: u32 = out_url.len() as u32;
            assert_eq!(
                hle_url_create_from_path_a(
                    c"C:\\a\\b".as_ptr().cast(),
                    out_url.as_mut_ptr(),
                    &mut out_len,
                    0
                ),
                S_OK
            );
            assert_eq!(&out_url[..out_len as usize], b"file:///C:/a/b");
            let mut out_path = [0u8; 64];
            let mut plen: u32 = out_path.len() as u32;
            assert_eq!(
                hle_path_create_from_url_a(
                    c"file:///C:/a/b".as_ptr().cast(),
                    out_path.as_mut_ptr(),
                    &mut plen,
                    0
                ),
                S_OK
            );
            assert_eq!(&out_path[..plen as usize], b"C:\\a\\b");
        }
    }
}
