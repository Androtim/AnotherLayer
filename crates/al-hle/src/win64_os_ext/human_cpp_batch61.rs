//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch61`) for Entry #958
//! (M12 Batch 61 real human-written Win64 app compatibility verification on Linux):
//! - `DCMTK/dcmtk` `DCMTK-3.7.1` (`BSD-3-Clause`, C++ MSVC medical DICOM toolkit, 67 tools):
//!   unlocks `ofstd.dll` and all 67 DICOM executables via `NETAPI32.dll!NetWkstaUserGetInfo`
//!   and `MSVCP140.dll!?get@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@AEA_W@Z`.
//! - `ValdikSS/GoodbyeDPI` `0.2.2` (`Apache-2.0`, C MinGW network utility):
//!   unlocks `goodbyedpi.exe` from 1 unresolved OS import to 0 via `KERNEL32.dll!SetSearchPathMode`.
//! - `apitrace/apitrace` `15.0.1` (`MIT`, C++ MSVC graphics API tracer/replayer):
//!   unlocks `inject.exe` from 125/134 to 134/134 imports via 9 `SETUPAPI.dll` exports.
//! - `google/orbit` `v1.0.2` (`BSD-2-Clause`, C++ MSVC + Qt5 profiler):
//!   unlocks `Orbit64.dll` (231/232 -> 232/232), `Qt5Core.dll` (296/298 -> 298/298), and
//!   completes `tdh.dll` (5/5) and `GLU32.dll` (2/2) for `orbit.exe`.
//!
//! Exports implemented here (19 total, zero duplicates with earlier batches):
//! - `kernel32.dll` / `kernelbase.dll` (1): `SetSearchPathMode`
//! - `netapi32.dll` (1): `NetWkstaUserGetInfo`
//! - `msvcp140.dll` (2): `?get@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@AEA_W@Z`,
//!   `?_Winerror_message@std@@YAKKPEADK@Z`
//! - `vcruntime140.dll` / `vcruntime140_1.dll` (2): `__telemetry_main_invoke_trigger`,
//!   `__telemetry_main_return_trigger`
//! - `glu32.dll` (2): `gluErrorString`, `gluOrtho2D`
//! - `tdh.dll` (2): `TdhGetEventMapInformation`, `TdhFormatProperty`
//! - `setupapi.dll` (9): `CM_Get_Device_ID_ExA`, `SetupDiCallClassInstaller`,
//!   `SetupDiClassGuidsFromNameExA`, `SetupDiCreateDeviceInfoListExA`, `SetupDiGetClassDevsExA`,
//!   `SetupDiGetDeviceInfoListDetailA`, `SetupDiGetDeviceInstallParamsA`, `SetupDiOpenDeviceInfoA`,
//!   `SetupDiSetClassInstallParamsA`
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setsearchpathmode
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/lmwksta/nf-lmwksta-netwkstausergetinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/tdh/nf-tdh-tdhgeteventmapinformation
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/tdh/nf-tdh-tdhformatproperty
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdigetclassdevsexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdicreatedeviceinfolistexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdiclassguidsfromnameexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdigetdeviceinfolistdetaila
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdigetdeviceinstallparamsa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdiopendeviceinfoa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdisetclassinstallparamsa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdicallclassinstaller
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/cfgmgr32/nf-cfgmgr32-cm_get_device_id_exa
// Spec: https://learn.microsoft.com/en-us/windows/win32/opengl/gluerrorstring
// Spec: https://learn.microsoft.com/en-us/windows/win32/opengl/gluortho2d

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{
    default_os_ext, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_NO_MORE_ITEMS, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NETAPI32_DLL: &str = "netapi32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const GLU32_DLL: &str = "glu32.dll";
const TDH_DLL: &str = "tdh.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VALUE_USIZE: usize = usize::MAX;

// `SetSearchPathMode` flags (`winbase.h`).
const BASE_SEARCH_PATH_ENABLE_SAFE_SEARCHMODE: u32 = 0x0000_0001;
const BASE_SEARCH_PATH_DISABLE_SAFE_SEARCHMODE: u32 = 0x0001_0000;
const BASE_SEARCH_PATH_PERMANENT: u32 = 0x0000_8000;
const BASE_SEARCH_PATH_VALID_MASK: u32 = BASE_SEARCH_PATH_ENABLE_SAFE_SEARCHMODE
    | BASE_SEARCH_PATH_DISABLE_SAFE_SEARCHMODE
    | BASE_SEARCH_PATH_PERMANENT;

// `NetWkstaUserGetInfo` errors (`lmerr.h`).
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_LEVEL: u32 = 124;
const ERROR_NOT_FOUND: u32 = 1168;

// `cfgmgr32.h` error codes.
const CR_INVALID_POINTER: u32 = 0x0000_0003;
const CR_NO_SUCH_DEVNODE: u32 = 0x0000_000D;

// `setupapi.h` error codes.
const ERROR_NO_SUCH_DEVINST: u32 = 0xE000_020B;
const ERROR_DI_DO_DEFAULT: u32 = 0xE000_020E;

// `SP_DEVINFO_LIST_DETAIL_DATA_A` minimum size on Win64 (`cbSize` 4 + `GUID` 16 + `RemoteMachineHandle` 8 + `RemoteMachineName[263]` 263 + pad 1 = 292).
const SP_DEVINFO_LIST_DETAIL_A_SIZE: u32 = 292;
// `SP_DEVINSTALL_PARAMS_A` size on Win64 (556 bytes with 1-byte packing; accept >= 520 for struct header checks).
const SP_DEVINSTALL_PARAMS_A_MIN_SIZE: u32 = 520;
// `SP_DEVINFO_DATA` size on Win64 (`cbSize` 4 + `GUID` 16 + `DevInst` 4 + pad 4 + `Reserved` 8 = 32).
const SP_DEVINFO_DATA_WIN64_SIZE: u32 = 32;

// GLU 1.2 error codes (`GL/gl.h`, `GL/glu.h`).
const GL_NO_ERROR: u32 = 0;
const GL_INVALID_ENUM: u32 = 0x0500;
const GL_INVALID_VALUE: u32 = 0x0501;
const GL_INVALID_OPERATION: u32 = 0x0502;
const GL_STACK_OVERFLOW: u32 = 0x0503;
const GL_STACK_UNDERFLOW: u32 = 0x0504;
const GL_OUT_OF_MEMORY: u32 = 0x0505;
const GLU_INVALID_ENUM: u32 = 100_900;
const GLU_INVALID_VALUE: u32 = 100_901;
const GLU_OUT_OF_MEMORY: u32 = 100_902;

// MSVC `ios_base::iostate` bits (`<ios>`).
const IOS_EOFBIT: i32 = 0x01;
const IOS_FAILBIT: i32 = 0x02;

const SYM_SET_SEARCH_PATH_MODE: &str = "SetSearchPathMode";
const SYM_NET_WKSTA_USER_GET_INFO: &str = "NetWkstaUserGetInfo";
const SYM_WISTREAM_GET_WCHAR: &str =
    "?get@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@AEA_W@Z";
const SYM_STD_WINERROR_MESSAGE: &str = "?_Winerror_message@std@@YAKKPEADK@Z";
const SYM_TELEMETRY_INVOKE: &str = "__telemetry_main_invoke_trigger";
const SYM_TELEMETRY_RETURN: &str = "__telemetry_main_return_trigger";
const SYM_GLU_ERROR_STRING: &str = "gluErrorString";
const SYM_GLU_ORTHO_2D: &str = "gluOrtho2D";
const SYM_TDH_GET_EVENT_MAP_INFO: &str = "TdhGetEventMapInformation";
const SYM_TDH_FORMAT_PROPERTY: &str = "TdhFormatProperty";
const SYM_CM_GET_DEV_ID_EX_A: &str = "CM_Get_Device_ID_ExA";
const SYM_SETUP_DI_CALL_CLASS_INSTALLER: &str = "SetupDiCallClassInstaller";
const SYM_SETUP_DI_CLASS_GUIDS_FROM_NAME_EX_A: &str = "SetupDiClassGuidsFromNameExA";
const SYM_SETUP_DI_CREATE_DEV_INFO_LIST_EX_A: &str = "SetupDiCreateDeviceInfoListExA";
const SYM_SETUP_DI_GET_CLASS_DEVS_EX_A: &str = "SetupDiGetClassDevsExA";
const SYM_SETUP_DI_GET_DEV_INFO_LIST_DETAIL_A: &str = "SetupDiGetDeviceInfoListDetailA";
const SYM_SETUP_DI_GET_DEV_INSTALL_PARAMS_A: &str = "SetupDiGetDeviceInstallParamsA";
const SYM_SETUP_DI_OPEN_DEV_INFO_A: &str = "SetupDiOpenDeviceInfoA";
const SYM_SETUP_DI_SET_CLASS_INSTALL_PARAMS_A: &str = "SetupDiSetClassInstallParamsA";

const SANDBOX_USER: &str = "AnotherLayer";
const SANDBOX_DOMAIN: &str = "WORKGROUP";
const SANDBOX_EMPTY: &str = "";

static SEARCH_PATH_MODE: AtomicU32 = AtomicU32::new(BASE_SEARCH_PATH_ENABLE_SAFE_SEARCHMODE);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb61_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC CRT ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb61_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC CRT ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// Win64 `WKSTA_USER_INFO_0` (`lmwksta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct WkstaUserInfo0 {
    wkui0_username: *mut u16,
}

/// Win64 `WKSTA_USER_INFO_1` (`lmwksta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct WkstaUserInfo1 {
    wkui1_username: *mut u16,
    wkui1_logon_domain: *mut u16,
    wkui1_oth_domains: *mut u16,
    wkui1_logon_server: *mut u16,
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

// ---- kernel32.dll / kernelbase.dll ----

// `BOOL SetSearchPathMode(DWORD Flags)`
hcb61_abi_fn!(pub hle_set_search_path_mode(flags: u32) -> i32 {
    if flags == 0 || (flags & !BASE_SEARCH_PATH_VALID_MASK) != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let enable = (flags & BASE_SEARCH_PATH_ENABLE_SAFE_SEARCHMODE) != 0;
    let disable = (flags & BASE_SEARCH_PATH_DISABLE_SAFE_SEARCHMODE) != 0;
    if enable && disable {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (flags & BASE_SEARCH_PATH_PERMANENT) != 0 && disable {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let current = SEARCH_PATH_MODE.load(Ordering::Acquire);
    if (current & BASE_SEARCH_PATH_PERMANENT) != 0 {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    SEARCH_PATH_MODE.store(flags, Ordering::Release);
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- netapi32.dll ----

// `NET_API_STATUS NetWkstaUserGetInfo(LMSTR reserved, DWORD level, LPBYTE *bufptr)`
hcb61_abi_fn!(pub hle_net_wksta_user_get_info(
    reserved: *const u16,
    level: u32,
    bufptr: *mut *mut u8,
) -> u32 {
    if !is_valid_mut_ptr(bufptr) {
        return ERROR_INVALID_PARAMETER;
    }
    ptr::write_unaligned(bufptr, ptr::null_mut());
    if !reserved.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    if level != 0 && level != 1 {
        return ERROR_INVALID_LEVEL;
    }
    let Some(alloc_fn_addr) =
        super::userenv_net_ext::lookup_export(NETAPI32_DLL, "NetApiBufferAllocate")
    else {
        return ERROR_NOT_SUPPORTED;
    };
    #[cfg(target_arch = "x86_64")]
    type NetAllocFn = unsafe extern "win64" fn(u32, *mut *mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type NetAllocFn = unsafe extern "system" fn(u32, *mut *mut c_void) -> u32;
    // SAFETY: Matches `hle_net_api_buffer_allocate` in `userenv_net_ext.rs`.
    let alloc_fn: NetAllocFn = std::mem::transmute(alloc_fn_addr as usize);

    let user_w: Vec<u16> = SANDBOX_USER.encode_utf16().chain(Some(0)).collect();
    let domain_w: Vec<u16> = SANDBOX_DOMAIN.encode_utf16().chain(Some(0)).collect();
    let empty_w: Vec<u16> = SANDBOX_EMPTY.encode_utf16().chain(Some(0)).collect();

    let header_sz = if level == 0 {
        std::mem::size_of::<WkstaUserInfo0>()
    } else {
        std::mem::size_of::<WkstaUserInfo1>()
    };
    let user_off = header_sz;
    let domain_off = user_off + user_w.len() * 2;
    let oth_off = domain_off + domain_w.len() * 2;
    let server_off = oth_off + empty_w.len() * 2;
    let total_bytes = if level == 0 {
        domain_off
    } else {
        server_off + empty_w.len() * 2
    };

    let mut raw: *mut c_void = ptr::null_mut();
    let rc = alloc_fn(total_bytes as u32, &mut raw);
    if rc != ERROR_SUCCESS || raw.is_null() {
        return rc;
    }
    let base = raw.cast::<u8>();
    let user_dst = base.add(user_off).cast::<u16>();
    ptr::copy_nonoverlapping(user_w.as_ptr(), user_dst, user_w.len());
    if level == 0 {
        ptr::write_unaligned(
            base.cast::<WkstaUserInfo0>(),
            WkstaUserInfo0 {
                wkui0_username: user_dst,
            },
        );
    } else {
        let domain_dst = base.add(domain_off).cast::<u16>();
        let oth_dst = base.add(oth_off).cast::<u16>();
        let server_dst = base.add(server_off).cast::<u16>();
        ptr::copy_nonoverlapping(domain_w.as_ptr(), domain_dst, domain_w.len());
        ptr::copy_nonoverlapping(empty_w.as_ptr(), oth_dst, empty_w.len());
        ptr::copy_nonoverlapping(empty_w.as_ptr(), server_dst, empty_w.len());
        ptr::write_unaligned(
            base.cast::<WkstaUserInfo1>(),
            WkstaUserInfo1 {
                wkui1_username: user_dst,
                wkui1_logon_domain: domain_dst,
                wkui1_oth_domains: oth_dst,
                wkui1_logon_server: server_dst,
            },
        );
    }
    ptr::write_unaligned(bufptr, base);
    ERROR_SUCCESS
});

// ---- msvcp140.dll ----

// `std::wistream& std::basic_istream<wchar_t>::get(wchar_t& ch)`
hcb61_abi_fn!(pub hle_wistream_get_wchar(this: *mut c_void, ch_out: *mut u16) -> *mut c_void {
    if is_valid_mut_ptr(ch_out) {
        ptr::write_unaligned(ch_out, 0);
    }
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let base = this.cast::<u8>();
    let vbptr = ptr::read_unaligned(base.cast::<*const i32>());
    if !is_valid_ptr(vbptr) {
        return this;
    }
    let ios_off = ptr::read_unaligned(vbptr.add(1));
    if !(0..=0x200).contains(&ios_off) {
        return this;
    }
    let ios = base.add(ios_off as usize);
    // MSVC x64 `basic_ios` stores `_Mystrbuf` at offset +0x48 and `ios_base::_Mystate` at +0x10.
    let sbuf = ptr::read_unaligned(ios.add(0x48).cast::<*mut u8>());
    if is_valid_mut_ptr(sbuf) {
        let ig_next = ptr::read_unaligned(sbuf.add(0x38).cast::<*mut *mut u16>());
        let ig_count = ptr::read_unaligned(sbuf.add(0x50).cast::<*mut i32>());
        if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
            let cnt = ptr::read_unaligned(ig_count);
            let next_p = ptr::read_unaligned(ig_next);
            if cnt > 0 && is_valid_ptr(next_p) {
                let ch = ptr::read_unaligned(next_p);
                ptr::write_unaligned(ig_next, next_p.add(1));
                ptr::write_unaligned(ig_count, cnt - 1);
                if is_valid_mut_ptr(ch_out) {
                    ptr::write_unaligned(ch_out, ch);
                }
                ptr::write_unaligned(base.add(0x08).cast::<i64>(), 1);
                return this;
            }
        }
    }
    // No readable character left: clear `_Chcount` and set `eofbit | failbit`.
    ptr::write_unaligned(base.add(0x08).cast::<i64>(), 0);
    let state = ptr::read_unaligned(ios.add(0x10).cast::<i32>());
    ptr::write_unaligned(ios.add(0x10).cast::<i32>(), state | IOS_EOFBIT | IOS_FAILBIT);
    this
});

// `unsigned long __cdecl std::_Winerror_message(unsigned long err, char* buf, unsigned long buf_size)`
hcb61_abi_fn!(pub hle_std_winerror_message(err: u32, buf: *mut u8, buf_size: u32) -> u32 {
    if !is_valid_mut_ptr(buf) || buf_size == 0 {
        return 0;
    }
    let msg = match err {
        ERROR_SUCCESS => "The operation completed successfully.",
        ERROR_FILE_NOT_FOUND => "The system cannot find the file specified.",
        ERROR_ACCESS_DENIED => "Access is denied.",
        ERROR_INVALID_HANDLE => "The handle is invalid.",
        ERROR_NOT_SUPPORTED => "The request is not supported.",
        ERROR_INVALID_PARAMETER => "The parameter is incorrect.",
        ERROR_NOT_FOUND => "Element not found.",
        _ => "Unknown system error.",
    };
    let bytes = msg.as_bytes();
    let cap = buf_size as usize;
    if bytes.len() >= cap {
        ptr::write_unaligned(buf, 0);
        return 0;
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
    ptr::write_unaligned(buf.add(bytes.len()), 0);
    bytes.len() as u32
});

// ---- vcruntime140.dll / vcruntime140_1.dll ----

// `void __cdecl __telemetry_main_invoke_trigger(const void* image_base)`
hcb61_abi_fn!(pub hle_telemetry_main_invoke_trigger(_image_base: *const c_void) -> () {});

// `void __cdecl __telemetry_main_return_trigger(const void* image_base)`
hcb61_abi_fn!(pub hle_telemetry_main_return_trigger(_image_base: *const c_void) -> () {});

// ---- glu32.dll ----

// `const GLubyte* APIENTRY gluErrorString(GLenum errCode)`
hcb61_abi_fn!(pub hle_glu_error_string(err_code: u32) -> *const u8 {
    let s: &'static [u8] = match err_code {
        GL_NO_ERROR => b"no error\0",
        GL_INVALID_ENUM | GLU_INVALID_ENUM => b"invalid enumerant\0",
        GL_INVALID_VALUE | GLU_INVALID_VALUE => b"invalid value\0",
        GL_INVALID_OPERATION => b"invalid operation\0",
        GL_STACK_OVERFLOW => b"stack overflow\0",
        GL_STACK_UNDERFLOW => b"stack underflow\0",
        GL_OUT_OF_MEMORY | GLU_OUT_OF_MEMORY => b"out of memory\0",
        _ => return ptr::null(),
    };
    s.as_ptr()
});

// `void APIENTRY gluOrtho2D(GLdouble left, GLdouble right, GLdouble bottom, GLdouble top)`
hcb61_abi_fn!(pub hle_glu_ortho_2d(
    _left: f64,
    _right: f64,
    _bottom: f64,
    _top: f64,
) -> () {});

// ---- tdh.dll ----

// `ULONG TdhGetEventMapInformation(PEVENT_RECORD, LPWSTR, PEVENT_MAP_INFO, PULONG)`
hcb61_abi_fn!(pub hle_tdh_get_event_map_information(
    _p_event: *const c_void,
    _p_map_name: *const u16,
    _p_buffer: *mut c_void,
    p_buffer_size: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(p_buffer_size) {
        ptr::write_unaligned(p_buffer_size, 0);
    }
    ERROR_NOT_FOUND
});

// `ULONG TdhFormatProperty(PTRACE_EVENT_INFO, PEVENT_MAP_INFO, ULONG, USHORT, USHORT, USHORT, USHORT, PBYTE, PUSHORT, LPWSTR, PUSHORT)`
hcb61_abi_fn!(pub hle_tdh_format_property(
    _event_info: *const c_void,
    _map_info: *const c_void,
    _pointer_size: u32,
    _property_in_type: u16,
    _property_out_type: u16,
    _property_length: u16,
    _user_data_length: u16,
    _user_data: *const u8,
    buffer_size: *mut u16,
    buffer: *mut u16,
    user_data_consumed: *mut u16,
) -> u32 {
    if is_valid_mut_ptr(user_data_consumed) {
        ptr::write_unaligned(user_data_consumed, 0);
    }
    if is_valid_mut_ptr(buffer_size) {
        ptr::write_unaligned(buffer_size, 0);
    }
    if is_valid_mut_ptr(buffer) {
        ptr::write_unaligned(buffer, 0);
    }
    ERROR_NOT_SUPPORTED
});

// ---- setupapi.dll ----

// `CONFIGRET CM_Get_Device_ID_ExA(DEVINST dnDevInst, PSTR Buffer, ULONG BufferLen, ULONG ulFlags, HMACHINE hMachine)`
hcb61_abi_fn!(pub hle_cm_get_device_id_ex_a(
    _dn_dev_inst: u32,
    buffer: *mut u8,
    buffer_len: u32,
    _flags: u32,
    _h_machine: *mut c_void,
) -> u32 {
    if !is_valid_mut_ptr(buffer) || buffer_len == 0 {
        return CR_INVALID_POINTER;
    }
    ptr::write_unaligned(buffer, 0);
    CR_NO_SUCH_DEVNODE
});

// `BOOL SetupDiCallClassInstaller(DI_FUNCTION, HDEVINFO, PSP_DEVINFO_DATA)`
hcb61_abi_fn!(pub hle_setup_di_call_class_installer(
    _install_function: u32,
    dev_info_set: *mut c_void,
    _dev_info_data: *const c_void,
) -> i32 {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_DI_DO_DEFAULT);
    0
});

// `BOOL SetupDiClassGuidsFromNameExA(PCSTR, LPGUID, DWORD, PDWORD, PCSTR, PVOID)`
hcb61_abi_fn!(pub hle_setup_di_class_guids_from_name_ex_a(
    class_name: *const u8,
    _class_guid_list: *mut c_void,
    _class_guid_list_size: u32,
    required_size: *mut u32,
    _machine_name: *const u8,
    reserved: *mut c_void,
) -> i32 {
    if !is_valid_ptr(class_name) || !is_valid_mut_ptr(required_size) || !reserved.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(required_size, 0);
    set_last_error(ERROR_SUCCESS);
    1
});

// `HDEVINFO SetupDiCreateDeviceInfoListExA(const GUID*, HWND, PCSTR, PVOID)`
hcb61_abi_fn!(pub hle_setup_di_create_device_info_list_ex_a(
    _class_guid: *const c_void,
    _hwnd_parent: *mut c_void,
    _machine_name: *const u8,
    reserved: *mut c_void,
) -> *mut c_void {
    if !reserved.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE_USIZE as *mut c_void;
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    INVALID_HANDLE_VALUE_USIZE as *mut c_void
});

// `HDEVINFO SetupDiGetClassDevsExA(const GUID*, PCSTR, HWND, DWORD, HDEVINFO, PCSTR, PVOID)`
hcb61_abi_fn!(pub hle_setup_di_get_class_devs_ex_a(
    _class_guid: *const c_void,
    _enumerator: *const u8,
    _hwnd_parent: *mut c_void,
    _flags: u32,
    _device_info_set: *mut c_void,
    _machine_name: *const u8,
    reserved: *mut c_void,
) -> *mut c_void {
    if !reserved.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE_USIZE as *mut c_void;
    }
    set_last_error(ERROR_NO_MORE_ITEMS);
    INVALID_HANDLE_VALUE_USIZE as *mut c_void
});

// `BOOL SetupDiGetDeviceInfoListDetailA(HDEVINFO, PSP_DEVINFO_LIST_DETAIL_DATA_A)`
hcb61_abi_fn!(pub hle_setup_di_get_device_info_list_detail_a(
    dev_info_set: *mut c_void,
    detail_data: *mut u32,
) -> i32 {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(detail_data) || ptr::read_unaligned(detail_data) < SP_DEVINFO_LIST_DETAIL_A_SIZE {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bytes = detail_data.cast::<u8>();
    ptr::write_bytes(bytes.add(4), 0, (SP_DEVINFO_LIST_DETAIL_A_SIZE - 4) as usize);
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL SetupDiGetDeviceInstallParamsA(HDEVINFO, PSP_DEVINFO_DATA, PSP_DEVINSTALL_PARAMS_A)`
hcb61_abi_fn!(pub hle_setup_di_get_device_install_params_a(
    dev_info_set: *mut c_void,
    dev_info_data: *const u32,
    dev_install_params: *mut u32,
) -> i32 {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(dev_install_params)
        || ptr::read_unaligned(dev_install_params) < SP_DEVINSTALL_PARAMS_A_MIN_SIZE
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !dev_info_data.is_null()
        && (!is_valid_ptr(dev_info_data)
            || ptr::read_unaligned(dev_info_data) < SP_DEVINFO_DATA_WIN64_SIZE)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

// `BOOL SetupDiOpenDeviceInfoA(HDEVINFO, PCSTR, HWND, DWORD, PSP_DEVINFO_DATA)`
hcb61_abi_fn!(pub hle_setup_di_open_device_info_a(
    dev_info_set: *mut c_void,
    dev_instance_id: *const u8,
    _hwnd_parent: *mut c_void,
    _open_flags: u32,
    dev_info_data: *mut u32,
) -> i32 {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_ptr(dev_instance_id) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !dev_info_data.is_null()
        && (!is_valid_mut_ptr(dev_info_data)
            || ptr::read_unaligned(dev_info_data) < SP_DEVINFO_DATA_WIN64_SIZE)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NO_SUCH_DEVINST);
    0
});

// `BOOL SetupDiSetClassInstallParamsA(HDEVINFO, PSP_DEVINFO_DATA, PSP_CLASSINSTALL_HEADER, DWORD)`
hcb61_abi_fn!(pub hle_setup_di_set_class_install_params_a(
    dev_info_set: *mut c_void,
    dev_info_data: *const u32,
    class_install_params: *const c_void,
    class_install_params_size: u32,
) -> i32 {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !dev_info_data.is_null()
        && (!is_valid_ptr(dev_info_data)
            || ptr::read_unaligned(dev_info_data) < SP_DEVINFO_DATA_WIN64_SIZE)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if class_install_params.is_null() && class_install_params_size == 0 {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_ptr(class_install_params) || class_install_params_size < 8 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

/// Resolves a `human_cpp_batch61` export function address for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_SET_SEARCH_PATH_MODE) => {
            hle_set_search_path_mode as *const () as usize
        }
        (NETAPI32_DLL, SYM_NET_WKSTA_USER_GET_INFO) => {
            hle_net_wksta_user_get_info as *const () as usize
        }
        (MSVCP140_DLL, SYM_WISTREAM_GET_WCHAR) => hle_wistream_get_wchar as *const () as usize,
        (MSVCP140_DLL, SYM_STD_WINERROR_MESSAGE) => hle_std_winerror_message as *const () as usize,
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, SYM_TELEMETRY_INVOKE) => {
            hle_telemetry_main_invoke_trigger as *const () as usize
        }
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, SYM_TELEMETRY_RETURN) => {
            hle_telemetry_main_return_trigger as *const () as usize
        }
        (GLU32_DLL, SYM_GLU_ERROR_STRING) => hle_glu_error_string as *const () as usize,
        (GLU32_DLL, SYM_GLU_ORTHO_2D) => hle_glu_ortho_2d as *const () as usize,
        (TDH_DLL, SYM_TDH_GET_EVENT_MAP_INFO) => {
            hle_tdh_get_event_map_information as *const () as usize
        }
        (TDH_DLL, SYM_TDH_FORMAT_PROPERTY) => hle_tdh_format_property as *const () as usize,
        (SETUPAPI_DLL, SYM_CM_GET_DEV_ID_EX_A) => hle_cm_get_device_id_ex_a as *const () as usize,
        (SETUPAPI_DLL, SYM_SETUP_DI_CALL_CLASS_INSTALLER) => {
            hle_setup_di_call_class_installer as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_CLASS_GUIDS_FROM_NAME_EX_A) => {
            hle_setup_di_class_guids_from_name_ex_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_CREATE_DEV_INFO_LIST_EX_A) => {
            hle_setup_di_create_device_info_list_ex_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_CLASS_DEVS_EX_A) => {
            hle_setup_di_get_class_devs_ex_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_DEV_INFO_LIST_DETAIL_A) => {
            hle_setup_di_get_device_info_list_detail_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_DEV_INSTALL_PARAMS_A) => {
            hle_setup_di_get_device_install_params_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_OPEN_DEV_INFO_A) => {
            hle_setup_di_open_device_info_a as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_SET_CLASS_INSTALL_PARAMS_A) => {
            hle_setup_di_set_class_install_params_a as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch61` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (KERNEL32_DLL, SYM_SET_SEARCH_PATH_MODE),
        (NETAPI32_DLL, SYM_NET_WKSTA_USER_GET_INFO),
        (MSVCP140_DLL, SYM_WISTREAM_GET_WCHAR),
        (MSVCP140_DLL, SYM_STD_WINERROR_MESSAGE),
        (VCRUNTIME140_DLL, SYM_TELEMETRY_INVOKE),
        (VCRUNTIME140_DLL, SYM_TELEMETRY_RETURN),
        (GLU32_DLL, SYM_GLU_ERROR_STRING),
        (GLU32_DLL, SYM_GLU_ORTHO_2D),
        (TDH_DLL, SYM_TDH_GET_EVENT_MAP_INFO),
        (TDH_DLL, SYM_TDH_FORMAT_PROPERTY),
        (SETUPAPI_DLL, SYM_CM_GET_DEV_ID_EX_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_CALL_CLASS_INSTALLER),
        (SETUPAPI_DLL, SYM_SETUP_DI_CLASS_GUIDS_FROM_NAME_EX_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_CREATE_DEV_INFO_LIST_EX_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_CLASS_DEVS_EX_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_DEV_INFO_LIST_DETAIL_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_DEV_INSTALL_PARAMS_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_OPEN_DEV_INFO_A),
        (SETUPAPI_DLL, SYM_SETUP_DI_SET_CLASS_INSTALL_PARAMS_A),
    ];

    #[test]
    fn batch61_exports_resolve_through_mod_rs() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert_eq!(
                super::super::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing mod.rs classify_win64_os_symbol for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn batch61_net_wksta_user_get_info_and_free() {
        let free_addr =
            super::super::userenv_net_ext::lookup_export(NETAPI32_DLL, "NetApiBufferFree").unwrap();
        #[cfg(target_arch = "x86_64")]
        type NetFreeFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type NetFreeFn = unsafe extern "system" fn(*mut c_void) -> u32;
        unsafe {
            let net_free: NetFreeFn = std::mem::transmute(free_addr as usize);

            // Level 0
            let mut p0: *mut u8 = ptr::null_mut();
            assert_eq!(
                hle_net_wksta_user_get_info(ptr::null(), 0, &mut p0),
                ERROR_SUCCESS
            );
            assert!(!p0.is_null());
            let info0 = ptr::read_unaligned(p0.cast::<WkstaUserInfo0>());
            let mut len = 0usize;
            while ptr::read_unaligned(info0.wkui0_username.add(len)) != 0 {
                len += 1;
            }
            let name =
                String::from_utf16_lossy(std::slice::from_raw_parts(info0.wkui0_username, len));
            assert_eq!(name, SANDBOX_USER);
            assert_eq!(net_free(p0.cast()), ERROR_SUCCESS);

            // Level 1
            let mut p1: *mut u8 = ptr::null_mut();
            assert_eq!(
                hle_net_wksta_user_get_info(ptr::null(), 1, &mut p1),
                ERROR_SUCCESS
            );
            let info1 = ptr::read_unaligned(p1.cast::<WkstaUserInfo1>());
            let mut dlen = 0usize;
            while ptr::read_unaligned(info1.wkui1_logon_domain.add(dlen)) != 0 {
                dlen += 1;
            }
            assert_eq!(
                String::from_utf16_lossy(std::slice::from_raw_parts(
                    info1.wkui1_logon_domain,
                    dlen
                )),
                SANDBOX_DOMAIN
            );
            assert_eq!(net_free(p1.cast()), ERROR_SUCCESS);

            // Invalid level & non-null reserved
            assert_eq!(
                hle_net_wksta_user_get_info(ptr::null(), 99, &mut p0),
                ERROR_INVALID_LEVEL
            );
            let non_null_w: Vec<u16> = "srv\0".encode_utf16().collect();
            assert_eq!(
                hle_net_wksta_user_get_info(non_null_w.as_ptr(), 0, &mut p0),
                ERROR_INVALID_PARAMETER
            );
        }
    }

    #[test]
    fn batch61_search_path_glu_tdh_crt_setupapi_contracts() {
        unsafe {
            // SetSearchPathMode validation (avoid setting PERMANENT in unit test so state stays mutable).
            assert_eq!(hle_set_search_path_mode(0), 0);
            assert_eq!(
                hle_set_search_path_mode(
                    BASE_SEARCH_PATH_ENABLE_SAFE_SEARCHMODE
                        | BASE_SEARCH_PATH_DISABLE_SAFE_SEARCHMODE
                ),
                0
            );
            assert_eq!(
                hle_set_search_path_mode(BASE_SEARCH_PATH_ENABLE_SAFE_SEARCHMODE),
                1
            );

            // std::_Winerror_message
            let mut msg_buf = [0xAAu8; 64];
            let n = hle_std_winerror_message(ERROR_FILE_NOT_FOUND, msg_buf.as_mut_ptr(), 64);
            assert!(n > 0);
            assert_eq!(
                CStr::from_ptr(msg_buf.as_ptr().cast()).to_str().unwrap(),
                "The system cannot find the file specified."
            );
            assert_eq!(
                hle_std_winerror_message(ERROR_SUCCESS, msg_buf.as_mut_ptr(), 2),
                0
            );
            assert_eq!(msg_buf[0], 0);

            // Telemetry hooks
            hle_telemetry_main_invoke_trigger(ptr::null());
            hle_telemetry_main_return_trigger(ptr::null());

            // gluErrorString & gluOrtho2D
            let err_p = hle_glu_error_string(GL_INVALID_ENUM);
            assert!(!err_p.is_null());
            assert_eq!(
                CStr::from_ptr(err_p.cast()).to_str().unwrap(),
                "invalid enumerant"
            );
            assert!(hle_glu_error_string(0xFFFF).is_null());
            hle_glu_ortho_2d(0.0, 1.0, 0.0, 1.0);

            // tdh.dll
            let mut sz: u32 = 99;
            assert_eq!(
                hle_tdh_get_event_map_information(
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sz
                ),
                ERROR_NOT_FOUND
            );
            assert_eq!(sz, 0);
            let mut bsz: u16 = 99;
            let mut consumed: u16 = 99;
            let mut out_w = [0xFFFFu16; 4];
            assert_eq!(
                hle_tdh_format_property(
                    ptr::null(),
                    ptr::null(),
                    8,
                    0,
                    0,
                    0,
                    0,
                    ptr::null(),
                    &mut bsz,
                    out_w.as_mut_ptr(),
                    &mut consumed,
                ),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(bsz, 0);
            assert_eq!(consumed, 0);
            assert_eq!(out_w[0], 0);

            // setupapi.dll
            let mut dev_id = [0x55u8; 16];
            assert_eq!(
                hle_cm_get_device_id_ex_a(1, dev_id.as_mut_ptr(), 16, 0, ptr::null_mut()),
                CR_NO_SUCH_DEVNODE
            );
            assert_eq!(dev_id[0], 0);

            let mut req_sz: u32 = 42;
            assert_eq!(
                hle_setup_di_class_guids_from_name_ex_a(
                    c"Display".as_ptr().cast(),
                    ptr::null_mut(),
                    0,
                    &mut req_sz,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(req_sz, 0);
            assert_eq!(
                hle_setup_di_create_device_info_list_ex_a(
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                ) as usize,
                INVALID_HANDLE_VALUE_USIZE
            );
            assert_eq!(
                hle_setup_di_get_class_devs_ex_a(
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                ) as usize,
                INVALID_HANDLE_VALUE_USIZE
            );
            assert_eq!(
                hle_setup_di_call_class_installer(1, 0x30000 as *mut c_void, ptr::null()),
                0
            );
            let mut detail = [0x11u32; 80];
            detail[0] = SP_DEVINFO_LIST_DETAIL_A_SIZE;
            assert_eq!(
                hle_setup_di_get_device_info_list_detail_a(
                    0x30000 as *mut c_void,
                    detail.as_mut_ptr(),
                ),
                1
            );
            assert_eq!(detail[1], 0);
            let mut params = [0u32; 140];
            params[0] = SP_DEVINSTALL_PARAMS_A_MIN_SIZE;
            assert_eq!(
                hle_setup_di_get_device_install_params_a(
                    0x30000 as *mut c_void,
                    ptr::null(),
                    params.as_mut_ptr(),
                ),
                0
            );
            assert_eq!(
                hle_setup_di_open_device_info_a(
                    0x30000 as *mut c_void,
                    c"ROOT\\SYSTEM\\0000".as_ptr().cast(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                hle_setup_di_set_class_install_params_a(
                    0x30000 as *mut c_void,
                    ptr::null(),
                    ptr::null(),
                    0,
                ),
                1
            );
        }
    }

    #[test]
    fn batch61_wistream_get_wchar_reads_and_sets_eof() {
        unsafe {
            // Build a synthetic MSVC x64 `basic_istream<wchar_t>` + `basic_streambuf<wchar_t>`.
            let mut stream = [0u8; 0x100];
            let vbtable: [i32; 2] = [0, 0x20]; // `basic_ios` starts at offset +0x20
            ptr::write_unaligned(stream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());

            let mut sbuf = [0u8; 0x80];
            let mut wide_chars: [u16; 3] = [b'O' as u16, b'K' as u16, 0];
            let mut gptr: *mut u16 = wide_chars.as_mut_ptr();
            let mut gcount: i32 = 2;
            ptr::write_unaligned(
                sbuf.as_mut_ptr().add(0x38).cast::<*mut *mut u16>(),
                &mut gptr,
            );
            ptr::write_unaligned(sbuf.as_mut_ptr().add(0x50).cast::<*mut i32>(), &mut gcount);
            ptr::write_unaligned(
                stream.as_mut_ptr().add(0x20 + 0x48).cast::<*mut u8>(),
                sbuf.as_mut_ptr(),
            );

            let mut ch: u16 = 0;
            hle_wistream_get_wchar(stream.as_mut_ptr().cast(), &mut ch);
            assert_eq!(ch, b'O' as u16);
            hle_wistream_get_wchar(stream.as_mut_ptr().cast(), &mut ch);
            assert_eq!(ch, b'K' as u16);
            hle_wistream_get_wchar(stream.as_mut_ptr().cast(), &mut ch);
            assert_eq!(ch, 0);
            let state = ptr::read_unaligned(stream.as_ptr().add(0x20 + 0x10).cast::<i32>());
            assert_eq!(state, IOS_EOFBIT | IOS_FAILBIT);
        }
    }
}
