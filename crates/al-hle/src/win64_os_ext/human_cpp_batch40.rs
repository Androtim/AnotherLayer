//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch40`) for Entry #891
//! (M12 Batch 40 real human-written Win64 app compatibility verification on Linux):
//! - `commercialhaskell/stack` `v3.11.1` (`BSD-3-Clause`, Haskell/GHC build tool)
//! - `trealla-prolog/trealla` `v4.2.21` (`MIT`, C Prolog interpreter & VM)
//! - `erlang/otp` `OTP-28.5.0.11` (`Apache-2.0`, C/Erlang BEAM VM)
//! - `f3d-app/f3d` `v4.0.1` (`BSD-3-Clause`, C++ VTK 9.6 / OpenUSD / HDF5 / NetCDF 3D viewer)
//!
//! - `kernel32.dll` / `kernelbase.dll` (3):
//!   `PulseEvent`, `CreateHardLinkA`, `GetSystemWindowsDirectoryA`
//! - `advapi32.dll` (1):
//!   `RegDeleteValueA`
//! - `iphlpapi.dll` (3):
//!   `GetIfEntry`, `GetInterfaceInfo`, `GetIpAddrTable`
//! - `shlwapi.dll` (2):
//!   `PathIsDirectoryEmptyW`, `#12` (`SHCreateMemStream`)
//! - `gdi32.dll` (2):
//!   `SetViewportExtEx`, `SetWindowExtEx`
//! - `msvcp140.dll` (10):
//!   `?iword@ios_base@std@@QEAAAEAJH@Z`, `?pword@ios_base@std@@QEAAAEAPEAXH@Z`,
//!   `?xalloc@ios_base@std@@SAHXZ`,
//!   `??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@AEBV01@@Z`,
//!   `??4?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAAEAV01@AEBV01@@Z`,
//!   `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAK@Z`,
//!   `?getline@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_JD@Z`,
//!   `?setiosflags@std@@YA?AU?$_Smanip@H@1@H@Z`,
//!   `?toupper@?$ctype@_W@std@@QEBA_W_W@Z`,
//!   `?wcerr@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A`
//! - `ucrtbase.dll` / `msvcrt.dll` (and `api-ms-win-crt-*` aliases) (10):
//!   `_getdcwd`, `_splitpath`, `_getmbcp`, `_dpcomp`, `nexttoward`,
//!   `sscanf_s`, `swscanf_s`, `_filbuf`, `_fgetc_nolock`, `_ungetc_nolock`
//!
//! Exports implemented here (31 total, zero duplicates with earlier batches).
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-pulseevent
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createhardlinka
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-regdeletevaluea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/iphlpapi/nf-iphlpapi-getifentry
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/iphlpapi/nf-iphlpapi-getinterfaceinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/iphlpapi/nf-iphlpapi-getipaddrtable
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-pathisdirectoryemptyw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-setviewportextex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-setwindowextex
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/ios-base-class#iword
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/getdcwd-wgetdcwd
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/splitpath-wsplitpath
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/getmbcp
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/nextafter-functions
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/sscanf-s-sscanf-s-l-swscanf-s-swscanf-s-l

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{
    default_os_ext, godot_msvcrt_gdi_final, gui_apps_batch9, msvcp140_ext, read_cstr_bounded,
    read_wstr_bounded, shlwapi_ext, uv_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const GDI32_DLL: &str = "gdi32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_PATH_UNITS: usize = 4096;
const MAX_SCAN_BYTES: usize = 65_536;
const MAX_SPLIT_LEN: usize = 4096;
const ERROR_BUFFER_OVERFLOW: u32 = 111;
const ERROR_NOT_FOUND: u32 = 1168;
const IF_TYPE_SOFTWARE_LOOPBACK: u32 = 24;
const IF_OPER_STATUS_OPERATIONAL: u32 = 5;
const MIB_IF_ADMIN_STATUS_UP: u32 = 1;
const MIB_IPADDR_PRIMARY: u16 = 0x0001;
const LOOPBACK_IPV4_NET_ORDER: u32 = 0x0100_007F; // 127.0.0.1
const LOOPBACK_MASK_NET_ORDER: u32 = 0x0000_00FF; // 255.0.0.0
const FP_LT: i32 = 1;
const FP_EQ: i32 = 2;
const FP_GT: i32 = 4;
const CRT_EOF: i32 = -1;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const SYM_PULSE_EVENT: &str = "PulseEvent";
const SYM_CREATE_HARD_LINK_A: &str = "CreateHardLinkA";
const SYM_GET_SYS_WIN_DIR_A: &str = "GetSystemWindowsDirectoryA";
const SYM_REG_DELETE_VALUE_A: &str = "RegDeleteValueA";
const SYM_GET_IF_ENTRY: &str = "GetIfEntry";
const SYM_GET_INTERFACE_INFO: &str = "GetInterfaceInfo";
const SYM_GET_IP_ADDR_TABLE: &str = "GetIpAddrTable";
const SYM_PATH_IS_DIR_EMPTY_W: &str = "PathIsDirectoryEmptyW";
const SYM_SHLWAPI_ORD12: &str = "#12";
const SYM_SET_VIEWPORT_EXT_EX: &str = "SetViewportExtEx";
const SYM_SET_WINDOW_EXT_EX: &str = "SetWindowExtEx";
const SYM_IOS_IWORD: &str = "?iword@ios_base@std@@QEAAAEAJH@Z";
const SYM_IOS_PWORD: &str = "?pword@ios_base@std@@QEAAAEAPEAXH@Z";
const SYM_IOS_XALLOC: &str = "?xalloc@ios_base@std@@SAHXZ";
const SYM_SB_COPY_CTOR: &str = "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@AEBV01@@Z";
const SYM_SB_COPY_ASSIGN: &str =
    "??4?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAAEAV01@AEBV01@@Z";
const SYM_ISTREAM_READ_ULONG: &str =
    "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAK@Z";
const SYM_ISTREAM_GETLINE_DELIM: &str =
    "?getline@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_JD@Z";
const SYM_SETIOSFLAGS: &str = "?setiosflags@std@@YA?AU?$_Smanip@H@1@H@Z";
const SYM_CTYPE_W_TOUPPER: &str = "?toupper@?$ctype@_W@std@@QEBA_W_W@Z";
const SYM_WCERR: &str = "?wcerr@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A";
const DEFAULT_SYSTEM_WIN_DIR_A: &[u8] = b"C:\\Windows";
const STREAMBUF_SIZE_BYTES: usize = 0x68;
const IOS_EOFBIT: i32 = 0x01;
const IOS_FAILBIT: i32 = 0x02;
const IOS_FMTFL_OFFSET: usize = 0x18;
const BASIC_IOS_RDBUF_OFFSET: usize = 0x48;
const BASIC_ISTREAM_CHCOUNT_OFFSET: usize = 0x08;
const SYM_GETDCWD: &str = "_getdcwd";
const SYM_SPLITPATH: &str = "_splitpath";
const SYM_GETMBCP: &str = "_getmbcp";
const SYM_DPCOMP: &str = "_dpcomp";
const SYM_NEXTTOWARD: &str = "nexttoward";
const SYM_SSCANF_S: &str = "sscanf_s";
const SYM_SWSCANF_S: &str = "swscanf_s";
const SYM_FILBUF: &str = "_filbuf";
const SYM_FGETC_NOLOCK: &str = "_fgetc_nolock";
const SYM_UNGETC_NOLOCK: &str = "_ungetc_nolock";

/// Windows SDK `MIB_IFROW` (860 bytes on Win64).
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MibIfRow {
    pub wsz_name: [u16; 256],
    pub dw_index: u32,
    pub dw_type: u32,
    pub dw_mtu: u32,
    pub dw_speed: u32,
    pub dw_phys_addr_len: u32,
    pub b_phys_addr: [u8; 8],
    pub dw_admin_status: u32,
    pub dw_oper_status: u32,
    pub dw_last_change: u32,
    pub dw_in_octets: u32,
    pub dw_in_ucast_pkts: u32,
    pub dw_in_nucast_pkts: u32,
    pub dw_in_discards: u32,
    pub dw_in_errors: u32,
    pub dw_in_unknown_protos: u32,
    pub dw_out_octets: u32,
    pub dw_out_ucast_pkts: u32,
    pub dw_out_nucast_pkts: u32,
    pub dw_out_discards: u32,
    pub dw_out_errors: u32,
    pub dw_out_qlen: u32,
    pub dw_descr_len: u32,
    pub b_descr: [u8; 256],
}

/// Windows SDK `MIB_IPADDRROW` (24 bytes on Win64).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MibIpAddrRow {
    pub dw_addr: u32,
    pub dw_index: u32,
    pub dw_mask: u32,
    pub dw_bcast_addr: u32,
    pub dw_reasm_size: u32,
    pub unused1: u16,
    pub w_type: u16,
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb40_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb40_abi_fn {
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

#[inline]
fn set_errno(code: i32) {
    default_os_ext().godot_batch4.set_errno(code);
}

static NEXT_IOS_XALLOC: AtomicI32 = AtomicI32::new(0);
static IOS_IWORD_FALLBACK: AtomicI32 = AtomicI32::new(0);
static IOS_PWORD_FALLBACK: AtomicUsize = AtomicUsize::new(0);
static WCERR_VBTABLE: [i32; 2] = [0, 0x10];
static WCERR_VTABLE: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
static WCERR_OBJ: [AtomicUsize; 24] = [const { AtomicUsize::new(0) }; 24];
static WCERR_INIT: OnceLock<()> = OnceLock::new();

fn ios_iword_table() -> &'static Mutex<BTreeMap<(usize, i32), usize>> {
    static MAP: OnceLock<Mutex<BTreeMap<(usize, i32), usize>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn ios_pword_table() -> &'static Mutex<BTreeMap<(usize, i32), usize>> {
    static MAP: OnceLock<Mutex<BTreeMap<(usize, i32), usize>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn stream_pushback() -> &'static Mutex<BTreeMap<usize, u8>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, u8>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn getdcwd_allocs() -> &'static Mutex<Vec<Box<[u8]>>> {
    static ALLOCS: OnceLock<Mutex<Vec<Box<[u8]>>>> = OnceLock::new();
    ALLOCS.get_or_init(|| Mutex::new(Vec::new()))
}

// ---- 1. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL PulseEvent(HANDLE hEvent)`
hcb40_abi_fn!(pub hle_pulse_event(h_event: *mut c_void) -> i32 {
    if h_event.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL CreateHardLinkA(LPCSTR lpFileName, LPCSTR lpExistingFileName, LPSECURITY_ATTRIBUTES)`
hcb40_abi_fn!(pub hle_create_hard_link_a(
    lp_file_name: *const u8,
    lp_existing_file_name: *const u8,
    lp_security_attributes: *const c_void,
) -> i32 {
    let Some(new_name) = (unsafe { read_cstr_bounded(lp_file_name, MAX_PATH_UNITS) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(existing_name) =
        (unsafe { read_cstr_bounded(lp_existing_file_name, MAX_PATH_UNITS) })
    else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let new_w: Vec<u16> = new_name.encode_utf16().chain(std::iter::once(0)).collect();
    let existing_w: Vec<u16> = existing_name
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    unsafe { uv_ext::hle_create_hard_link_w(new_w.as_ptr(), existing_w.as_ptr(), lp_security_attributes) }
});

// `UINT GetSystemWindowsDirectoryA(LPSTR lpBuffer, UINT uSize)`
hcb40_abi_fn!(pub hle_get_system_windows_directory_a(lp_buffer: *mut u8, u_size: u32) -> u32 {
    let needed = (DEFAULT_SYSTEM_WIN_DIR_A.len() + 1) as u32;
    if !is_valid_mut_ptr(lp_buffer) || u_size < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return needed;
    }
    unsafe {
        ptr::copy_nonoverlapping(
            DEFAULT_SYSTEM_WIN_DIR_A.as_ptr(),
            lp_buffer,
            DEFAULT_SYSTEM_WIN_DIR_A.len(),
        );
        ptr::write_unaligned(lp_buffer.add(DEFAULT_SYSTEM_WIN_DIR_A.len()), 0);
    }
    set_last_error(ERROR_SUCCESS);
    DEFAULT_SYSTEM_WIN_DIR_A.len() as u32
});

// ---- 2. `advapi32.dll` ----

// `LSTATUS RegDeleteValueA(HKEY hKey, LPCSTR lpValueName)`
hcb40_abi_fn!(pub hle_reg_delete_value_a(h_key: usize, lp_value_name: *const u8) -> i32 {
    let name = if lp_value_name.is_null() {
        None
    } else if !is_valid_ptr(lp_value_name) {
        return ERROR_INVALID_PARAMETER as i32;
    } else {
        unsafe { read_cstr_bounded(lp_value_name, MAX_PATH_UNITS) }
    };
    let ctx = default_os_ext();
    ctx.advapi32
        .reg_delete_value(h_key, name.as_deref(), ctx.recorder()) as i32
});

// ---- 3. `iphlpapi.dll` ----

// `DWORD GetIfEntry(PMIB_IFROW pIfRow)`
hcb40_abi_fn!(pub hle_get_if_entry(p_if_row: *mut MibIfRow) -> u32 {
    if !is_valid_mut_ptr(p_if_row) {
        return ERROR_INVALID_PARAMETER;
    }
    let idx = unsafe { ptr::read_unaligned(&(*p_if_row).dw_index) };
    if idx != 1 {
        return ERROR_NOT_FOUND;
    }
    let mut row = MibIfRow {
        wsz_name: [0; 256],
        dw_index: 1,
        dw_type: IF_TYPE_SOFTWARE_LOOPBACK,
        dw_mtu: 1500,
        dw_speed: 1_000_000_000,
        dw_phys_addr_len: 0,
        b_phys_addr: [0; 8],
        dw_admin_status: MIB_IF_ADMIN_STATUS_UP,
        dw_oper_status: IF_OPER_STATUS_OPERATIONAL,
        dw_last_change: 0,
        dw_in_octets: 0,
        dw_in_ucast_pkts: 0,
        dw_in_nucast_pkts: 0,
        dw_in_discards: 0,
        dw_in_errors: 0,
        dw_in_unknown_protos: 0,
        dw_out_octets: 0,
        dw_out_ucast_pkts: 0,
        dw_out_nucast_pkts: 0,
        dw_out_discards: 0,
        dw_out_errors: 0,
        dw_out_qlen: 0,
        dw_descr_len: 0,
        b_descr: [0; 256],
    };
    let name_w: Vec<u16> = "\\DEVICE\\TCPIP_LOOPBACK".encode_utf16().collect();
    row.wsz_name[..name_w.len()].copy_from_slice(&name_w);
    let descr = b"Loopback Interface\0";
    row.dw_descr_len = descr.len() as u32;
    row.b_descr[..descr.len()].copy_from_slice(descr);
    unsafe { ptr::write_unaligned(p_if_row, row) };
    ERROR_SUCCESS
});

// `DWORD GetInterfaceInfo(PIP_INTERFACE_INFO pIfTable, PULONG dwOutBufLen)`
hcb40_abi_fn!(pub hle_get_interface_info(
    p_if_table: *mut u32,
    dw_out_buf_len: *mut u32,
) -> u32 {
    if !is_valid_mut_ptr(dw_out_buf_len) {
        return ERROR_INVALID_PARAMETER;
    }
    let required = std::mem::size_of::<u32>() as u32;
    let avail = unsafe { ptr::read_unaligned(dw_out_buf_len) };
    if p_if_table.is_null() || avail < required {
        unsafe { ptr::write_unaligned(dw_out_buf_len, required) };
        return ERROR_BUFFER_OVERFLOW;
    }
    if !is_valid_mut_ptr(p_if_table) {
        return ERROR_INVALID_PARAMETER;
    }
    unsafe {
        ptr::write_unaligned(p_if_table, 0);
        ptr::write_unaligned(dw_out_buf_len, required);
    }
    ERROR_SUCCESS
});

// `DWORD GetIpAddrTable(PMIB_IPADDRTABLE pIpAddrTable, PULONG pdwSize, BOOL bOrder)`
hcb40_abi_fn!(pub hle_get_ip_addr_table(
    p_ip_addr_table: *mut u8,
    pdw_size: *mut u32,
    _b_order: i32,
) -> u32 {
    if !is_valid_mut_ptr(pdw_size) {
        return ERROR_INVALID_PARAMETER;
    }
    let required = (std::mem::size_of::<u32>() + std::mem::size_of::<MibIpAddrRow>()) as u32;
    let avail = unsafe { ptr::read_unaligned(pdw_size) };
    if p_ip_addr_table.is_null() || avail < required {
        unsafe { ptr::write_unaligned(pdw_size, required) };
        return ERROR_INSUFFICIENT_BUFFER;
    }
    if !is_valid_mut_ptr(p_ip_addr_table) {
        return ERROR_INVALID_PARAMETER;
    }
    let row = MibIpAddrRow {
        dw_addr: LOOPBACK_IPV4_NET_ORDER,
        dw_index: 1,
        dw_mask: LOOPBACK_MASK_NET_ORDER,
        dw_bcast_addr: 1,
        dw_reasm_size: 65_535,
        unused1: 0,
        w_type: MIB_IPADDR_PRIMARY,
    };
    unsafe {
        ptr::write_unaligned(p_ip_addr_table.cast::<u32>(), 1);
        ptr::write_unaligned(
            p_ip_addr_table
                .add(std::mem::size_of::<u32>())
                .cast::<MibIpAddrRow>(),
            row,
        );
        ptr::write_unaligned(pdw_size, required);
    }
    ERROR_SUCCESS
});

// ---- 4. `shlwapi.dll` ----

// `BOOL PathIsDirectoryEmptyW(LPCWSTR pszPath)`
hcb40_abi_fn!(pub hle_path_is_directory_empty_w(psz_path: *const u16) -> i32 {
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, MAX_PATH_UNITS) }) else {
        return 0;
    };
    let Ok(host) = default_os_ext().uv_ext.resolve_sandbox_path(&path) else {
        return 0;
    };
    let Ok(meta) = fs::metadata(&host) else {
        return 0;
    };
    if !meta.is_dir() {
        return 0;
    }
    match fs::read_dir(&host) {
        Ok(mut entries) => i32::from(entries.next().is_none()),
        Err(_) => 0,
    }
});

// ---- 5. `gdi32.dll` ----

unsafe fn set_ext_ex(hdc: *mut c_void, lpsz: *mut i32) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !lpsz.is_null() {
        if !is_valid_mut_ptr(lpsz) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        unsafe {
            ptr::write_unaligned(lpsz, 1);
            ptr::write_unaligned(lpsz.add(1), 1);
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
}

// `BOOL SetViewportExtEx(HDC hdc, int x, int y, LPSIZE lpsz)`
hcb40_abi_fn!(pub hle_set_viewport_ext_ex(
    hdc: *mut c_void,
    _x: i32,
    _y: i32,
    lpsz: *mut i32,
) -> i32 {
    unsafe { set_ext_ex(hdc, lpsz) }
});

// `BOOL SetWindowExtEx(HDC hdc, int x, int y, LPSIZE lpsz)`
hcb40_abi_fn!(pub hle_set_window_ext_ex(
    hdc: *mut c_void,
    _x: i32,
    _y: i32,
    lpsz: *mut i32,
) -> i32 {
    unsafe { set_ext_ex(hdc, lpsz) }
});

// ---- 6. `msvcp140.dll` ----

// `static int std::ios_base::xalloc() noexcept`
hcb40_abi_fn!(pub hle_ios_base_xalloc() -> i32 {
    NEXT_IOS_XALLOC.fetch_add(1, Ordering::Relaxed)
});

// `long& std::ios_base::iword(int idx)` (on Win64 MSVC ABI, `long` is 32-bit `i32`).
hcb40_abi_fn!(pub hle_ios_base_iword(this: *mut c_void, idx: i32) -> *mut i32 {
    if !is_valid_mut_ptr(this) || idx < 0 {
        return IOS_IWORD_FALLBACK.as_ptr();
    }
    let mut table = ios_iword_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let addr = *table.entry((this as usize, idx)).or_insert_with(|| {
        let slot = Box::new(0i32);
        Box::into_raw(slot) as usize
    });
    addr as *mut i32
});

// `void*& std::ios_base::pword(int idx)`
hcb40_abi_fn!(pub hle_ios_base_pword(this: *mut c_void, idx: i32) -> *mut *mut c_void {
    if !is_valid_mut_ptr(this) || idx < 0 {
        return IOS_PWORD_FALLBACK.as_ptr().cast::<*mut c_void>();
    }
    let mut table = ios_pword_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let addr = *table.entry((this as usize, idx)).or_insert_with(|| {
        let slot = Box::new(0usize);
        Box::into_raw(slot) as usize
    });
    addr as *mut *mut c_void
});

// `basic_streambuf<char>::basic_streambuf(const basic_streambuf&)`
hcb40_abi_fn!(pub hle_sb_copy_ctor(this: *mut u8, other: *const u8) -> *mut u8 {
    if is_valid_mut_ptr(this) && is_valid_ptr(other) {
        unsafe { ptr::copy_nonoverlapping(other, this, STREAMBUF_SIZE_BYTES) };
    }
    this
});

// `basic_streambuf<char>& basic_streambuf<char>::operator=(const basic_streambuf&)`
hcb40_abi_fn!(pub hle_sb_copy_assign(this: *mut u8, other: *const u8) -> *mut u8 {
    if is_valid_mut_ptr(this) && is_valid_ptr(other) && !ptr::eq(this, other) {
        unsafe { ptr::copy(other, this, STREAMBUF_SIZE_BYTES) };
    }
    this
});

// `basic_istream<char>& basic_istream<char>::operator>>(unsigned long& val)`
hcb40_abi_fn!(pub hle_istream_read_ulong(this: *mut c_void, out: *mut u32) -> *mut c_void {
    if !is_valid_mut_ptr(this) || !is_valid_mut_ptr(out) {
        return this;
    }
    let (_, unsigned_val, ok) =
        unsafe { msvcp140_ext::istream_extract_uint_state(this, u64::from(u32::MAX), false) };
    if ok {
        if let Some(v) = unsigned_val {
            unsafe { ptr::write_unaligned(out, v.min(u64::from(u32::MAX)) as u32) };
        }
    }
    this
});

// `basic_istream<char>& basic_istream<char>::getline(char *str, streamsize count, char delim)`
hcb40_abi_fn!(pub hle_istream_getline_delim(
    this: *mut c_void,
    dst: *mut u8,
    count: i64,
    delim: i8,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let ios = unsafe { msvcp140_ext::resolve_ios_from_stream(this) };
    let chcount_ptr = unsafe {
        this.cast::<u8>()
            .add(BASIC_ISTREAM_CHCOUNT_OFFSET)
            .cast::<i64>()
    };
    if !is_valid_mut_ptr(dst) || count <= 0 {
        unsafe { ptr::write_unaligned(chcount_ptr, 0) };
        if is_valid_mut_ptr(ios) {
            let state_p = unsafe { ios.add(0x10).cast::<i32>() };
            let cur = unsafe { ptr::read_unaligned(state_p) };
            unsafe { ptr::write_unaligned(state_p, cur | IOS_FAILBIT) };
        }
        return this;
    }
    let mut extracted = 0i64;
    let mut state = if is_valid_mut_ptr(ios) {
        unsafe { ptr::read_unaligned(ios.add(0x10).cast::<i32>()) }
    } else {
        IOS_FAILBIT
    };
    let sb = if is_valid_mut_ptr(ios) {
        unsafe { ptr::read_unaligned(ios.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>()) }
    } else {
        ptr::null_mut()
    };
    let mut hit_delim = false;
    if state == 0 && is_valid_mut_ptr(sb) {
        let max_chars = (count - 1).min(MAX_SCAN_BYTES as i64);
        let delim_u8 = delim as u8;
        while extracted < max_chars {
            let ch = unsafe { msvcp140_ext::streambuf_sbumpc(sb) };
            if ch == CRT_EOF {
                state |= IOS_EOFBIT;
                break;
            }
            extracted += 1;
            if (ch as u8) == delim_u8 {
                hit_delim = true;
                break;
            }
            unsafe { ptr::write_unaligned(dst.add((extracted - 1) as usize), ch as u8) };
        }
        if !hit_delim && extracted == max_chars && count > 1 && (state & IOS_EOFBIT) == 0 {
            let peek = unsafe { msvcp140_ext::streambuf_sgetc(sb) };
            if peek == CRT_EOF {
                state |= IOS_EOFBIT;
            } else if (peek as u8) == delim_u8 {
                let _ = unsafe { msvcp140_ext::streambuf_sbumpc(sb) };
                extracted += 1;
                hit_delim = true;
            }
        }
    }
    let written = if hit_delim { extracted - 1 } else { extracted }.max(0) as usize;
    unsafe {
        ptr::write_unaligned(dst.add(written), 0);
        ptr::write_unaligned(chcount_ptr, extracted);
    }
    if extracted == 0 || (!hit_delim && (state & IOS_EOFBIT) == 0) {
        state |= IOS_FAILBIT;
    }
    if is_valid_mut_ptr(ios) {
        unsafe { ptr::write_unaligned(ios.add(0x10).cast::<i32>(), state) };
    }
    this
});

hcb40_abi_fn!(pub hle_smanip_setiosflags(ios: *mut u8, mask: i32) -> () {
    if is_valid_mut_ptr(ios) {
        let p = unsafe { ios.add(IOS_FMTFL_OFFSET).cast::<i32>() };
        let old = unsafe { ptr::read_unaligned(p) };
        unsafe { ptr::write_unaligned(p, old | mask) };
    }
});

// `_Smanip<int> std::setiosflags(ios_base::fmtflags mask)` (hidden sret pointer in `RCX`).
hcb40_abi_fn!(pub hle_std_setiosflags(ret_smanip: *mut [usize; 2], mask: i32) -> *mut [usize; 2] {
    if is_valid_mut_ptr(ret_smanip) {
        unsafe {
            ptr::write_unaligned(
                ret_smanip,
                [
                    hle_smanip_setiosflags as *const () as usize,
                    (mask as u32) as usize,
                ],
            );
        }
    }
    ret_smanip
});

// `wchar_t std::ctype<wchar_t>::toupper(wchar_t c) const`
hcb40_abi_fn!(pub hle_ctype_w_toupper_ch(_this: *const c_void, ch: u16) -> u16 {
    if (u16::from(b'a')..=u16::from(b'z')).contains(&ch) {
        ch - 32
    } else if let Some(c) = char::from_u32(u32::from(ch)) {
        let mut up = c.to_uppercase();
        match (up.next(), up.next()) {
            (Some(u), None) if (u as u32) <= u32::from(u16::MAX) => u as u16,
            _ => ch,
        }
    } else {
        ch
    }
});

hcb40_abi_fn!(pub wcerr_noop_dtor(this: *mut c_void, _flags: u32) -> *mut c_void { this });
hcb40_abi_fn!(pub wcerr_noop_void(_this: *mut c_void) -> () {});
hcb40_abi_fn!(pub wcerr_overflow(_this: *mut c_void, ch: u16) -> u16 {
    if let Some(c) = char::from_u32(u32::from(ch)) {
        eprint!("{c}");
    }
    ch
});
hcb40_abi_fn!(pub wcerr_xsputn(_this: *mut c_void, ptr_w: *const u16, count: i64) -> i64 {
    if !is_valid_ptr(ptr_w) || count <= 0 {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr_w, count.min(MAX_SCAN_BYTES as i64) as usize) };
    eprint!("{}", String::from_utf16_lossy(slice));
    count
});
hcb40_abi_fn!(pub wcerr_sync(_this: *mut c_void) -> i32 {
    use std::io::Write;
    let _ = std::io::stderr().flush();
    0
});

fn ensure_wcerr_singleton() -> usize {
    WCERR_INIT.get_or_init(|| {
        WCERR_VTABLE[0].store(wcerr_noop_dtor as *const () as usize, Ordering::Release);
        WCERR_VTABLE[1].store(wcerr_noop_void as *const () as usize, Ordering::Release);
        WCERR_VTABLE[2].store(wcerr_noop_void as *const () as usize, Ordering::Release);
        WCERR_VTABLE[3].store(wcerr_overflow as *const () as usize, Ordering::Release);
        WCERR_VTABLE[5].store(wcerr_xsputn as *const () as usize, Ordering::Release);
        WCERR_VTABLE[13].store(wcerr_sync as *const () as usize, Ordering::Release);
        WCERR_OBJ[0].store(WCERR_VBTABLE.as_ptr() as usize, Ordering::Release);
        // Point basic_ios::_Mystrbuf at an embedded fake streambuf slot at WCERR_OBJ[10].
        let sb_addr = WCERR_OBJ[12].as_ptr() as usize;
        WCERR_OBJ[12].store(WCERR_VTABLE.as_ptr() as usize, Ordering::Release);
        WCERR_OBJ[2 + 0x48 / 8].store(sb_addr, Ordering::Release);
    });
    WCERR_OBJ.as_ptr() as usize
}

// ---- 7. `ucrtbase.dll` / `msvcrt.dll` ----

// `char *_getdcwd(int drive, char *buffer, int maxlen)`
hcb40_abi_fn!(pub hle_crt_getdcwd(drive: i32, buffer: *mut u8, maxlen: i32) -> *mut u8 {
    if !(0..=26).contains(&drive) {
        set_errno(EINVAL);
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let letter = if drive == 0 {
        'C'
    } else {
        (b'A' + (drive - 1) as u8) as char
    };
    let path_str = format!("{letter}:\\\0");
    let needed = path_str.len();
    if buffer.is_null() {
        let alloc_len = needed.max(maxlen.max(0) as usize);
        let mut owned = vec![0u8; alloc_len].into_boxed_slice();
        owned[..needed].copy_from_slice(path_str.as_bytes());
        let ptr_out = owned.as_mut_ptr();
        getdcwd_allocs()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(owned);
        return ptr_out;
    }
    if !is_valid_mut_ptr(buffer) || maxlen <= 0 {
        set_errno(EINVAL);
        return ptr::null_mut();
    }
    if needed > maxlen as usize {
        set_errno(ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(path_str.as_ptr(), buffer, needed);
    }
    buffer
});

// `void _splitpath(const char *path, char *drive, char *dir, char *fname, char *ext)`
hcb40_abi_fn!(pub hle_crt_splitpath(
    path: *const u8,
    drive: *mut u8,
    dir: *mut u8,
    fname: *mut u8,
    ext: *mut u8,
) -> () {
    let d_cap = if drive.is_null() { 0 } else { MAX_SPLIT_LEN };
    let r_cap = if dir.is_null() { 0 } else { MAX_SPLIT_LEN };
    let f_cap = if fname.is_null() { 0 } else { MAX_SPLIT_LEN };
    let e_cap = if ext.is_null() { 0 } else { MAX_SPLIT_LEN };
    let _ = unsafe {
        gui_apps_batch9::hle_splitpath_s(path, drive, d_cap, dir, r_cap, fname, f_cap, ext, e_cap)
    };
});

// `int _getmbcp(void)`
hcb40_abi_fn!(pub hle_crt_getmbcp() -> i32 {
    // Default `"C"` locale uses SBCS (code page 0).
    0
});

// `int _dpcomp(double x, double y)`
// Returns `_FP_LT` (1), `_FP_EQ` (2), `_FP_GT` (4), or `0` when unordered (NaN).
hcb40_abi_fn!(pub hle_crt_dpcomp(x: f64, y: f64) -> i32 {
    if x < y {
        FP_LT
    } else if x > y {
        FP_GT
    } else if x == y {
        FP_EQ
    } else {
        0
    }
});

// `double nexttoward(double x, long double y)`
// On Win64 MSVC ABI, `long double` is identical to IEEE 754 binary64 (`f64`).
hcb40_abi_fn!(pub hle_crt_nexttoward(x: f64, y: f64) -> f64 {
    unsafe { godot_msvcrt_gdi_final::hle_crt_nextafter(x, y) }
});

fn is_ascii_space_char(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C')
}

fn parse_signed_radix(
    chars: &[char],
    idx: &mut usize,
    limit: Option<usize>,
    base: u32,
) -> Option<i64> {
    let start = *idx;
    let max_end = limit.map_or(chars.len(), |w| start.saturating_add(w).min(chars.len()));
    let mut i = start;
    if i >= max_end {
        return None;
    }
    let neg = if chars[i] == '-' {
        i += 1;
        true
    } else if chars[i] == '+' {
        i += 1;
        false
    } else {
        false
    };
    let mut actual_base = base;
    if actual_base == 0 {
        if i + 1 < max_end && chars[i] == '0' && matches!(chars[i + 1], 'x' | 'X') {
            actual_base = 16;
            i += 2;
        } else if i < max_end && chars[i] == '0' {
            actual_base = 8;
        } else {
            actual_base = 10;
        }
    } else if actual_base == 16
        && i + 1 < max_end
        && chars[i] == '0'
        && matches!(chars[i + 1], 'x' | 'X')
    {
        i += 2;
    }
    let digits_start = i;
    let mut val = 0u64;
    while i < max_end {
        let Some(d) = chars[i].to_digit(actual_base) else {
            break;
        };
        val = val
            .wrapping_mul(u64::from(actual_base))
            .wrapping_add(u64::from(d));
        i += 1;
    }
    if i == digits_start {
        return None;
    }
    *idx = i;
    Some(if neg {
        (val as i64).wrapping_neg()
    } else {
        val as i64
    })
}

fn parse_unsigned_radix(
    chars: &[char],
    idx: &mut usize,
    limit: Option<usize>,
    base: u32,
) -> Option<u64> {
    let start = *idx;
    let max_end = limit.map_or(chars.len(), |w| start.saturating_add(w).min(chars.len()));
    let mut i = start;
    if i >= max_end {
        return None;
    }
    let neg = if chars[i] == '-' {
        i += 1;
        true
    } else if chars[i] == '+' {
        i += 1;
        false
    } else {
        false
    };
    if base == 16 && i + 1 < max_end && chars[i] == '0' && matches!(chars[i + 1], 'x' | 'X') {
        i += 2;
    }
    let digits_start = i;
    let mut val = 0u64;
    while i < max_end {
        let Some(d) = chars[i].to_digit(base) else {
            break;
        };
        val = val.wrapping_mul(u64::from(base)).wrapping_add(u64::from(d));
        i += 1;
    }
    if i == digits_start {
        return None;
    }
    *idx = i;
    Some(if neg { val.wrapping_neg() } else { val })
}

fn sscanf_s_core(src_str: &str, fmt_str: &str, wide_output: bool, args: &[u64; 10]) -> i32 {
    let s: Vec<char> = src_str.chars().collect();
    let f: Vec<char> = fmt_str.chars().collect();
    let mut si = 0usize;
    let mut fi = 0usize;
    let mut ai = 0usize;
    let mut assigned = 0i32;
    let mut any_conv = false;

    let mut next_arg = || -> Option<u64> {
        let v = args.get(ai).copied()?;
        ai += 1;
        Some(v)
    };

    while fi < f.len() {
        if is_ascii_space_char(f[fi]) {
            while fi < f.len() && is_ascii_space_char(f[fi]) {
                fi += 1;
            }
            while si < s.len() && is_ascii_space_char(s[si]) {
                si += 1;
            }
            continue;
        }
        if f[fi] != '%' {
            if si >= s.len() {
                return if assigned == 0 && !any_conv {
                    CRT_EOF
                } else {
                    assigned
                };
            }
            if s[si] != f[fi] {
                return assigned;
            }
            si += 1;
            fi += 1;
            continue;
        }
        fi += 1;
        if fi >= f.len() {
            break;
        }
        if f[fi] == '%' {
            if si >= s.len() {
                return if assigned == 0 && !any_conv {
                    CRT_EOF
                } else {
                    assigned
                };
            }
            if s[si] != '%' {
                return assigned;
            }
            si += 1;
            fi += 1;
            continue;
        }
        let suppress = if f[fi] == '*' {
            fi += 1;
            true
        } else {
            false
        };
        let mut width: Option<usize> = None;
        while fi < f.len() && f[fi].is_ascii_digit() {
            width = Some(
                width
                    .unwrap_or(0)
                    .saturating_mul(10)
                    .saturating_add(f[fi].to_digit(10).unwrap_or(0) as usize),
            );
            fi += 1;
        }
        let mut len_mod = 0u8; // 0=int, 1=short, 2=long long, 3=byte
        if fi < f.len() {
            match f[fi] {
                'h' => {
                    fi += 1;
                    if fi < f.len() && f[fi] == 'h' {
                        fi += 1;
                        len_mod = 3;
                    } else {
                        len_mod = 1;
                    }
                }
                'l' => {
                    fi += 1;
                    if fi < f.len() && f[fi] == 'l' {
                        fi += 1;
                    }
                    len_mod = 2;
                }
                'z' | 'j' | 't' => {
                    fi += 1;
                    len_mod = 2;
                }
                _ => {}
            }
        }
        if fi >= f.len() {
            break;
        }
        let spec = f[fi];
        fi += 1;
        any_conv = true;

        match spec {
            'd' | 'i' => {
                while si < s.len() && is_ascii_space_char(s[si]) {
                    si += 1;
                }
                let base = if spec == 'i' { 0 } else { 10 };
                let Some(val) = parse_signed_radix(&s, &mut si, width, base) else {
                    return if assigned == 0 && si >= s.len() {
                        CRT_EOF
                    } else {
                        assigned
                    };
                };
                if !suppress {
                    let Some(dst) = next_arg().map(|v| v as usize as *mut u8) else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(dst) {
                        set_errno(EINVAL);
                        return CRT_EOF;
                    }
                    unsafe {
                        match len_mod {
                            3 => ptr::write_unaligned(dst.cast::<i8>(), val as i8),
                            1 => ptr::write_unaligned(dst.cast::<i16>(), val as i16),
                            2 => ptr::write_unaligned(dst.cast::<i64>(), val),
                            _ => ptr::write_unaligned(dst.cast::<i32>(), val as i32),
                        }
                    }
                    assigned += 1;
                }
            }
            'u' | 'x' | 'X' | 'o' => {
                while si < s.len() && is_ascii_space_char(s[si]) {
                    si += 1;
                }
                let base = match spec {
                    'x' | 'X' => 16,
                    'o' => 8,
                    _ => 10,
                };
                let Some(val) = parse_unsigned_radix(&s, &mut si, width, base) else {
                    return if assigned == 0 && si >= s.len() {
                        CRT_EOF
                    } else {
                        assigned
                    };
                };
                if !suppress {
                    let Some(dst) = next_arg().map(|v| v as usize as *mut u8) else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(dst) {
                        set_errno(EINVAL);
                        return CRT_EOF;
                    }
                    unsafe {
                        match len_mod {
                            3 => ptr::write_unaligned(dst, val as u8),
                            1 => ptr::write_unaligned(dst.cast::<u16>(), val as u16),
                            2 => ptr::write_unaligned(dst.cast::<u64>(), val),
                            _ => ptr::write_unaligned(dst.cast::<u32>(), val as u32),
                        }
                    }
                    assigned += 1;
                }
            }
            's' => {
                while si < s.len() && is_ascii_space_char(s[si]) {
                    si += 1;
                }
                if si >= s.len() {
                    return if assigned == 0 { CRT_EOF } else { assigned };
                }
                let max_end = width.map_or(s.len(), |w| si.saturating_add(w).min(s.len()));
                let start = si;
                while si < max_end && !is_ascii_space_char(s[si]) {
                    si += 1;
                }
                if !suppress {
                    let Some(dst) = next_arg().map(|v| v as usize as *mut u8) else {
                        return assigned;
                    };
                    let Some(cap) = next_arg().map(|v| v as usize) else {
                        set_errno(EINVAL);
                        return CRT_EOF;
                    };
                    if !is_valid_mut_ptr(dst) || cap == 0 {
                        set_errno(EINVAL);
                        return CRT_EOF;
                    }
                    let slice = &s[start..si];
                    if wide_output {
                        let units: Vec<u16> =
                            slice.iter().collect::<String>().encode_utf16().collect();
                        if units.len() + 1 > cap {
                            unsafe { ptr::write_unaligned(dst.cast::<u16>(), 0) };
                            return assigned;
                        }
                        unsafe {
                            ptr::copy_nonoverlapping(
                                units.as_ptr(),
                                dst.cast::<u16>(),
                                units.len(),
                            );
                            ptr::write_unaligned(dst.cast::<u16>().add(units.len()), 0);
                        }
                    } else {
                        let text: String = slice.iter().collect();
                        let bytes = text.as_bytes();
                        if bytes.len() + 1 > cap {
                            unsafe { ptr::write_unaligned(dst, 0) };
                            return assigned;
                        }
                        unsafe {
                            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                            ptr::write_unaligned(dst.add(bytes.len()), 0);
                        }
                    }
                    assigned += 1;
                }
            }
            'c' => {
                let count = width.unwrap_or(1);
                if si + count > s.len() {
                    return if assigned == 0 { CRT_EOF } else { assigned };
                }
                let slice = &s[si..si + count];
                si += count;
                if !suppress {
                    let Some(dst) = next_arg().map(|v| v as usize as *mut u8) else {
                        return assigned;
                    };
                    let Some(cap) = next_arg().map(|v| v as usize) else {
                        set_errno(EINVAL);
                        return CRT_EOF;
                    };
                    if !is_valid_mut_ptr(dst) || cap < count {
                        set_errno(EINVAL);
                        return CRT_EOF;
                    }
                    if wide_output {
                        let units: Vec<u16> =
                            slice.iter().collect::<String>().encode_utf16().collect();
                        if units.len() > cap {
                            return assigned;
                        }
                        unsafe {
                            ptr::copy_nonoverlapping(
                                units.as_ptr(),
                                dst.cast::<u16>(),
                                units.len(),
                            );
                        }
                    } else {
                        for (i, ch) in slice.iter().enumerate() {
                            unsafe { ptr::write_unaligned(dst.add(i), *ch as u8) };
                        }
                    }
                    assigned += 1;
                }
            }
            'n' => {
                if !suppress {
                    let Some(dst) = next_arg().map(|v| v as usize as *mut i32) else {
                        return assigned;
                    };
                    if is_valid_mut_ptr(dst) {
                        unsafe { ptr::write_unaligned(dst, si as i32) };
                    }
                }
            }
            _ => return assigned,
        }
    }
    assigned
}

// `int sscanf_s(const char *buffer, const char *format, ...)`
hcb40_abi_fn!(pub hle_crt_sscanf_s(
    buffer: *const u8,
    format: *const u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) -> i32 {
    let (Some(src), Some(fmt)) = (
        unsafe { read_cstr_bounded(buffer, MAX_SCAN_BYTES) },
        unsafe { read_cstr_bounded(format, MAX_PATH_UNITS) },
    ) else {
        set_errno(EINVAL);
        return CRT_EOF;
    };
    sscanf_s_core(&src, &fmt, false, &[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9])
});

// `int swscanf_s(const wchar_t *buffer, const wchar_t *format, ...)`
hcb40_abi_fn!(pub hle_crt_swscanf_s(
    buffer: *const u16,
    format: *const u16,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) -> i32 {
    let (Some(src), Some(fmt)) = (
        unsafe { read_wstr_bounded(buffer, MAX_SCAN_BYTES) },
        unsafe { read_wstr_bounded(format, MAX_PATH_UNITS) },
    ) else {
        set_errno(EINVAL);
        return CRT_EOF;
    };
    sscanf_s_core(&src, &fmt, true, &[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9])
});

// `int _filbuf(FILE *stream)`
hcb40_abi_fn!(pub hle_crt_filbuf(stream: *mut c_void) -> i32 {
    if stream.is_null() {
        return CRT_EOF;
    }
    if let Some(b) = stream_pushback()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(stream as usize))
    {
        return i32::from(b);
    }
    CRT_EOF
});

// `int _fgetc_nolock(FILE *stream)`
hcb40_abi_fn!(pub hle_crt_fgetc_nolock(stream: *mut c_void) -> i32 {
    unsafe { hle_crt_filbuf(stream) }
});

// `int _ungetc_nolock(int c, FILE *stream)`
hcb40_abi_fn!(pub hle_crt_ungetc_nolock(c: i32, stream: *mut c_void) -> i32 {
    if c == CRT_EOF || stream.is_null() {
        return CRT_EOF;
    }
    let byte = (c & 0xFF) as u8;
    stream_pushback()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(stream as usize, byte);
    i32::from(byte)
});

/// Resolves a `human_cpp_batch40` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_PULSE_EVENT) => hle_pulse_event as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CREATE_HARD_LINK_A) => {
            hle_create_hard_link_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_SYS_WIN_DIR_A) => {
            hle_get_system_windows_directory_a as *const () as usize
        }
        (ADVAPI32_DLL, SYM_REG_DELETE_VALUE_A) => hle_reg_delete_value_a as *const () as usize,
        (IPHLPAPI_DLL, SYM_GET_IF_ENTRY) => hle_get_if_entry as *const () as usize,
        (IPHLPAPI_DLL, SYM_GET_INTERFACE_INFO) => hle_get_interface_info as *const () as usize,
        (IPHLPAPI_DLL, SYM_GET_IP_ADDR_TABLE) => hle_get_ip_addr_table as *const () as usize,
        (SHLWAPI_DLL, SYM_PATH_IS_DIR_EMPTY_W) => {
            hle_path_is_directory_empty_w as *const () as usize
        }
        // Wine `shlwapi.spec`: ordinal 12 is `SHCreateMemStream`.
        (SHLWAPI_DLL, SYM_SHLWAPI_ORD12) => {
            return shlwapi_ext::lookup_export(SHLWAPI_DLL, "SHCreateMemStream");
        }
        (GDI32_DLL, SYM_SET_VIEWPORT_EXT_EX) => hle_set_viewport_ext_ex as *const () as usize,
        (GDI32_DLL, SYM_SET_WINDOW_EXT_EX) => hle_set_window_ext_ex as *const () as usize,
        (MSVCP140_DLL, SYM_IOS_IWORD) => hle_ios_base_iword as *const () as usize,
        (MSVCP140_DLL, SYM_IOS_PWORD) => hle_ios_base_pword as *const () as usize,
        (MSVCP140_DLL, SYM_IOS_XALLOC) => hle_ios_base_xalloc as *const () as usize,
        (MSVCP140_DLL, SYM_SB_COPY_CTOR) => hle_sb_copy_ctor as *const () as usize,
        (MSVCP140_DLL, SYM_SB_COPY_ASSIGN) => hle_sb_copy_assign as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_READ_ULONG) => hle_istream_read_ulong as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_GETLINE_DELIM) => {
            hle_istream_getline_delim as *const () as usize
        }
        (MSVCP140_DLL, SYM_SETIOSFLAGS) => hle_std_setiosflags as *const () as usize,
        (MSVCP140_DLL, SYM_CTYPE_W_TOUPPER) => hle_ctype_w_toupper_ch as *const () as usize,
        (MSVCP140_DLL, SYM_WCERR) => ensure_wcerr_singleton(),
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_GETDCWD) => hle_crt_getdcwd as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_SPLITPATH) => hle_crt_splitpath as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_GETMBCP) => hle_crt_getmbcp as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_DPCOMP) => hle_crt_dpcomp as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_NEXTTOWARD) => hle_crt_nexttoward as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_SSCANF_S) => hle_crt_sscanf_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_SWSCANF_S) => hle_crt_swscanf_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_FILBUF) => hle_crt_filbuf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_FGETC_NOLOCK) => hle_crt_fgetc_nolock as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_UNGETC_NOLOCK) => {
            hle_crt_ungetc_nolock as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch40` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch40_exports_classify_and_lookup() {
        let expected = [
            (KERNEL32_DLL, SYM_PULSE_EVENT),
            (KERNELBASE_DLL, SYM_CREATE_HARD_LINK_A),
            (KERNEL32_DLL, SYM_GET_SYS_WIN_DIR_A),
            (ADVAPI32_DLL, SYM_REG_DELETE_VALUE_A),
            (IPHLPAPI_DLL, SYM_GET_IF_ENTRY),
            (IPHLPAPI_DLL, SYM_GET_INTERFACE_INFO),
            (IPHLPAPI_DLL, SYM_GET_IP_ADDR_TABLE),
            (SHLWAPI_DLL, SYM_PATH_IS_DIR_EMPTY_W),
            (SHLWAPI_DLL, SYM_SHLWAPI_ORD12),
            (GDI32_DLL, SYM_SET_VIEWPORT_EXT_EX),
            (GDI32_DLL, SYM_SET_WINDOW_EXT_EX),
            (MSVCP140_DLL, SYM_IOS_IWORD),
            (MSVCP140_DLL, SYM_IOS_PWORD),
            (MSVCP140_DLL, SYM_IOS_XALLOC),
            (MSVCP140_DLL, SYM_SB_COPY_CTOR),
            (MSVCP140_DLL, SYM_SB_COPY_ASSIGN),
            (MSVCP140_DLL, SYM_ISTREAM_READ_ULONG),
            (MSVCP140_DLL, SYM_ISTREAM_GETLINE_DELIM),
            (MSVCP140_DLL, SYM_SETIOSFLAGS),
            (MSVCP140_DLL, SYM_CTYPE_W_TOUPPER),
            (MSVCP140_DLL, SYM_WCERR),
            (UCRTBASE_DLL, SYM_GETDCWD),
            (MSVCRT_DLL, SYM_GETDCWD),
            (UCRTBASE_DLL, SYM_SPLITPATH),
            (UCRTBASE_DLL, SYM_GETMBCP),
            (UCRTBASE_DLL, SYM_DPCOMP),
            (UCRTBASE_DLL, SYM_NEXTTOWARD),
            (MSVCRT_DLL, SYM_SSCANF_S),
            (MSVCRT_DLL, SYM_SWSCANF_S),
            (MSVCRT_DLL, SYM_FILBUF),
            (UCRTBASE_DLL, SYM_FGETC_NOLOCK),
            (UCRTBASE_DLL, SYM_UNGETC_NOLOCK),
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
        assert!(lookup_export(GDI32_DLL, SYM_DPCOMP).is_none());
        assert_eq!(std::mem::size_of::<MibIfRow>(), 860);
        assert_eq!(std::mem::size_of::<MibIpAddrRow>(), 24);
    }

    #[test]
    fn iphlpapi_loopback_queries_work() {
        let mut row: MibIfRow = unsafe { std::mem::zeroed() };
        row.dw_index = 1;
        unsafe {
            assert_eq!(hle_get_if_entry(&mut row), ERROR_SUCCESS);
            assert_eq!(row.dw_type, IF_TYPE_SOFTWARE_LOOPBACK);
            assert_eq!(row.dw_mtu, 1500);
            assert_eq!(row.dw_oper_status, IF_OPER_STATUS_OPERATIONAL);
            row.dw_index = 99;
            assert_eq!(hle_get_if_entry(&mut row), ERROR_NOT_FOUND);

            let mut info_len = 0u32;
            assert_eq!(
                hle_get_interface_info(ptr::null_mut(), &mut info_len),
                ERROR_BUFFER_OVERFLOW
            );
            assert_eq!(info_len, 4);
            let mut count = 7u32;
            assert_eq!(
                hle_get_interface_info(&mut count, &mut info_len),
                ERROR_SUCCESS
            );
            assert_eq!(count, 0);

            let mut sz = 0u32;
            assert_eq!(
                hle_get_ip_addr_table(ptr::null_mut(), &mut sz, 0),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert_eq!(sz, 28);
            let mut buf = [0u8; 28];
            assert_eq!(
                hle_get_ip_addr_table(buf.as_mut_ptr(), &mut sz, 0),
                ERROR_SUCCESS
            );
            assert_eq!(u32::from_le_bytes(buf[0..4].try_into().unwrap()), 1);
            let addr = ptr::read_unaligned(buf.as_ptr().add(4).cast::<MibIpAddrRow>());
            assert_eq!(addr.dw_addr, LOOPBACK_IPV4_NET_ORDER);
            assert_eq!(addr.dw_index, 1);
        }
    }

    #[test]
    fn gdi_ext_and_pulse_event_and_ios_xalloc_iword_work() {
        let fake_hdc = 0x1234_5678usize as *mut c_void;
        let mut sz = [0i32; 2];
        unsafe {
            assert_eq!(hle_pulse_event(ptr::null_mut()), 0);
            assert_eq!(hle_pulse_event(fake_hdc), 1);

            assert_eq!(
                hle_set_viewport_ext_ex(ptr::null_mut(), 10, 20, sz.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_set_viewport_ext_ex(fake_hdc, 10, 20, sz.as_mut_ptr()),
                1
            );
            assert_eq!(sz, [1, 1]);
            sz = [0, 0];
            assert_eq!(hle_set_window_ext_ex(fake_hdc, 30, 40, sz.as_mut_ptr()), 1);
            assert_eq!(sz, [1, 1]);

            let idx1 = hle_ios_base_xalloc();
            let idx2 = hle_ios_base_xalloc();
            assert_eq!(idx2, idx1 + 1);
            let mut ios = [0u8; 64];
            let p1 = hle_ios_base_iword(ios.as_mut_ptr().cast(), idx1);
            assert_eq!(*p1, 0);
            *p1 = 42;
            let p1_again = hle_ios_base_iword(ios.as_mut_ptr().cast(), idx1);
            assert_eq!(p1, p1_again);
            assert_eq!(*p1_again, 42);

            let pw = hle_ios_base_pword(ios.as_mut_ptr().cast(), idx1);
            assert!((*pw).is_null());
            let marker = 0xDEAD_BEEFusize as *mut c_void;
            *pw = marker;
            assert_eq!(*hle_ios_base_pword(ios.as_mut_ptr().cast(), idx1), marker);

            let mut win_dir = [0u8; 32];
            let wd_len = hle_get_system_windows_directory_a(win_dir.as_mut_ptr(), 32);
            assert_eq!(&win_dir[..wd_len as usize], DEFAULT_SYSTEM_WIN_DIR_A);

            let mut sb_src = [0x5Au8; STREAMBUF_SIZE_BYTES];
            let mut sb_dst = [0u8; STREAMBUF_SIZE_BYTES];
            assert_eq!(
                hle_sb_copy_ctor(sb_dst.as_mut_ptr(), sb_src.as_ptr()),
                sb_dst.as_mut_ptr()
            );
            assert_eq!(sb_dst, sb_src);
            sb_src[0] = 0x33;
            assert_eq!(
                hle_sb_copy_assign(sb_dst.as_mut_ptr(), sb_src.as_ptr()),
                sb_dst.as_mut_ptr()
            );
            assert_eq!(sb_dst[0], 0x33);

            let mut manip = [0usize; 2];
            hle_std_setiosflags(&mut manip, 0x0800);
            assert_eq!(manip[1], 0x0800);
            let mut fake_ios = [0u8; 0x30];
            hle_smanip_setiosflags(fake_ios.as_mut_ptr(), 0x0800);
            assert_eq!(
                ptr::read_unaligned(fake_ios.as_ptr().add(IOS_FMTFL_OFFSET).cast::<i32>()),
                0x0800
            );
            assert_eq!(
                hle_ctype_w_toupper_ch(ptr::null(), u16::from(b'm')),
                u16::from(b'M')
            );
        }
    }

    #[test]
    fn crt_math_paths_and_stdio_nolock_work() {
        let mut buf = [0u8; 16];
        unsafe {
            let p = hle_crt_getdcwd(0, buf.as_mut_ptr(), buf.len() as i32);
            assert_eq!(p, buf.as_mut_ptr());
            assert_eq!(&buf[..4], b"C:\\\0");

            let alloc = hle_crt_getdcwd(4, ptr::null_mut(), 0);
            assert!(is_valid_ptr(alloc));
            assert_eq!(std::slice::from_raw_parts(alloc, 4), b"D:\\\0");

            let mut drv = [0u8; 8];
            let mut dir = [0u8; 64];
            let mut fname = [0u8; 32];
            let mut ext = [0u8; 16];
            hle_crt_splitpath(
                c"C:\\models\\bunny.gltf".as_ptr().cast(),
                drv.as_mut_ptr(),
                dir.as_mut_ptr(),
                fname.as_mut_ptr(),
                ext.as_mut_ptr(),
            );
            assert_eq!(&drv[..3], b"C:\0");
            assert_eq!(&dir[..9], b"\\models\\\0");
            assert_eq!(&fname[..6], b"bunny\0");
            assert_eq!(&ext[..6], b".gltf\0");

            assert_eq!(hle_crt_getmbcp(), 0);
            assert_eq!(hle_crt_dpcomp(1.0, 2.0), FP_LT);
            assert_eq!(hle_crt_dpcomp(2.0, 2.0), FP_EQ);
            assert_eq!(hle_crt_dpcomp(3.0, 2.0), FP_GT);
            assert_eq!(hle_crt_dpcomp(f64::NAN, 1.0), 0);
            assert!(hle_crt_nexttoward(1.0, 2.0) > 1.0);

            let stream = 0x0040_1234usize as *mut c_void;
            assert_eq!(hle_crt_fgetc_nolock(stream), CRT_EOF);
            assert_eq!(
                hle_crt_ungetc_nolock(i32::from(b'Q'), stream),
                i32::from(b'Q')
            );
            assert_eq!(hle_crt_fgetc_nolock(stream), i32::from(b'Q'));
            assert_eq!(hle_crt_filbuf(stream), CRT_EOF);
        }
    }

    #[test]
    fn sscanf_s_and_swscanf_s_parse_numbers_and_bounded_strings() {
        let mut n = 0i32;
        let mut s = [0u8; 16];
        let mut read = 0i32;
        unsafe {
            let matched = hle_crt_sscanf_s(
                c"42 hello".as_ptr().cast(),
                c"%d %s%n".as_ptr().cast(),
                &mut n as *mut i32 as u64,
                s.as_mut_ptr() as u64,
                s.len() as u64,
                &mut read as *mut i32 as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(matched, 2);
            assert_eq!(n, 42);
            assert_eq!(&s[..6], b"hello\0");
            assert_eq!(read, 8);

            let wsrc: Vec<u16> = "0x1f ok".encode_utf16().chain(std::iter::once(0)).collect();
            let wfmt: Vec<u16> = "%x %s".encode_utf16().chain(std::iter::once(0)).collect();
            let mut x = 0u32;
            let mut ws = [0u16; 8];
            let wm = hle_crt_swscanf_s(
                wsrc.as_ptr(),
                wfmt.as_ptr(),
                &mut x as *mut u32 as u64,
                ws.as_mut_ptr() as u64,
                ws.len() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(wm, 2);
            assert_eq!(x, 0x1f);
            assert_eq!(&ws[..3], &[b'o' as u16, b'k' as u16, 0]);
        }
    }
}
