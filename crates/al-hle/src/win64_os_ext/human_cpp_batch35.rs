//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch35`) for Entry #872
//! (M12 Batch 35 real human-written Win64 app compatibility verification on Linux):
//! - `mamba-org/micromamba-releases` `2.10.0-1` (`BSD-3-Clause`, C++ conda/libsolv package manager)
//!
//! Exports implemented here (30 total, zero duplicates with earlier batches):
//! - `ucrtbase.dll` / `msvcrt.dll` (3):
//!   `mbtowc`, `strtold`, `iswgraph`
//! - `kernel32.dll` / `kernelbase.dll` (1):
//!   `QueryActCtxSettingsW`
//! - `msvcp140.dll` (5):
//!   `_Stolx`,
//!   `?narrow@?$ctype@D@std@@QEBADDD@Z`,
//!   `?putback@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@D@Z`,
//!   `?sgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JPEAD_J@Z`,
//!   `?get@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$istreambuf_iterator@DU?$char_traits@D@std@@@2@V32@0AEAVios_base@2@AEAHPEAUtm@@DD@Z`
//! - `msvcp140_atomic_wait.dll` (6):
//!   `__std_calloc_crt`, `__std_free_crt`,
//!   `__std_tzdb_get_time_zones`, `__std_tzdb_delete_time_zones`,
//!   `__std_tzdb_get_leap_seconds`, `__std_tzdb_delete_leap_seconds`
//! - `shell32.dll` (2):
//!   `#680` (`IsUserAnAdmin`), `ShellExecuteExA`
//! - `wldap32.dll` (12 ordinal aliases matching Windows SDK / Wine `wldap32.spec`):
//!   `#14` (`ldap_set_optionW`), `#73` (`ldap_bind_sW`), `#117` (`ldap_err2stringA`),
//!   `#127` (`ldap_first_attributeW`), `#133` (`ldap_get_dnW`), `#142` (`ldap_get_values_lenW`),
//!   `#145` (`ldap_initW`), `#147` (`ldap_memfreeW`), `#167` (`ldap_next_attributeW`),
//!   `#208` (`ldap_search_sW`), `#216` (`ldap_simple_bind_sW`), `#219` (`ldap_sslinitW`)
//! - `xmllite.dll` (1):
//!   `CreateXmlWriter`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-queryactctxsettingsw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-shellexecuteexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xmllite/nf-xmllite-createxmlwriter
// Spec: https://github.com/microsoft/STL/blob/main/stl/inc/__msvc_tzdb.hpp

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Mutex, OnceLock};

use super::{
    cli_batch7_ext, cli_batch9_ext, default_os_ext, gui_apps_ext, ERROR_ACCESS_DENIED,
    ERROR_INVALID_PARAMETER, E_INVALIDARG, E_NOTIMPL,
};
use crate::resolver::ImportResolution;

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const MSVCP140_ATOMIC_WAIT_DLL: &str = "msvcp140_atomic_wait.dll";
const SHELL32_DLL: &str = "shell32.dll";
const WLDAP32_DLL: &str = "wldap32.dll";
const XMLLITE_DLL: &str = "xmllite.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_SXS_KEY_NOT_FOUND: u32 = 14007;
const ERANGE: i32 = 34;
const IOS_FAILBIT: i32 = 0x02;
const SE_ERR_ACCESSDENIED: usize = 5;
const MAX_NUM_SCAN: usize = 512;

// Export symbols.
const SYM_MBTOWC: &str = "mbtowc";
const SYM_STRTOLD: &str = "strtold";
const SYM_ISWGRAPH: &str = "iswgraph";
const SYM_QUERY_ACT_CTX_SETTINGS_W: &str = "QueryActCtxSettingsW";

const SYM_STOLX: &str = "_Stolx";
const SYM_CTYPE_CHAR_NARROW: &str = "?narrow@?$ctype@D@std@@QEBADDD@Z";
const SYM_ISTREAM_PUTBACK: &str =
    "?putback@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@D@Z";
const SYM_SB_CHAR_SGETN: &str =
    "?sgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JPEAD_J@Z";
const SYM_TIME_GET_CHAR_GET: &str =
    "?get@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$istreambuf_iterator@DU?$char_traits@D@std@@@2@V32@0AEAVios_base@2@AEAHPEAUtm@@DD@Z";

const SYM_STD_CALLOC_CRT: &str = "__std_calloc_crt";
const SYM_STD_FREE_CRT: &str = "__std_free_crt";
const SYM_STD_TZDB_GET_TIME_ZONES: &str = "__std_tzdb_get_time_zones";
const SYM_STD_TZDB_DELETE_TIME_ZONES: &str = "__std_tzdb_delete_time_zones";
const SYM_STD_TZDB_GET_LEAP_SECONDS: &str = "__std_tzdb_get_leap_seconds";
const SYM_STD_TZDB_DELETE_LEAP_SECONDS: &str = "__std_tzdb_delete_leap_seconds";

const SYM_SHELL_ORD_680: &str = "#680";
const SYM_SHELL_EXECUTE_EX_A: &str = "ShellExecuteExA";
const SYM_CREATE_XML_WRITER: &str = "CreateXmlWriter";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb35_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb35_abi_fn {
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

// Tracked allocations for `__std_calloc_crt` / `__std_free_crt` so deallocation
// always passes the exact matching `Layout` with zero UB.
static CRT_ALLOCS: OnceLock<Mutex<BTreeMap<usize, Layout>>> = OnceLock::new();

fn crt_alloc_table() -> &'static Mutex<BTreeMap<usize, Layout>> {
    CRT_ALLOCS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

// MSVC x64 `__std_tzdb_time_zones_info` (`__msvc_tzdb.hpp`, Apache-2.0 WITH LLVM-exception).
#[repr(C)]
struct StdTzdbTimeZonesInfo {
    err: i32,
    _pad: i32,
    version: *const u8,
    num_time_zones: usize,
    names: *const *const u8,
    links: *const *const u8,
}

unsafe impl Sync for StdTzdbTimeZonesInfo {}

static TZDB_VERSION: &[u8] = b"2026a\0";
static TZDB_UTC_NAME: &[u8] = b"UTC\0";
#[repr(transparent)]
struct SyncPtr(*const u8);
unsafe impl Sync for SyncPtr {}
static TZDB_NAMES: [SyncPtr; 1] = [SyncPtr(TZDB_UTC_NAME.as_ptr())];
static TZDB_LINKS: [SyncPtr; 1] = [SyncPtr(ptr::null())];

static STATIC_TZDB_INFO: StdTzdbTimeZonesInfo = StdTzdbTimeZonesInfo {
    err: 0, // `_Success`
    _pad: 0,
    version: TZDB_VERSION.as_ptr(),
    num_time_zones: 1,
    names: TZDB_NAMES.as_ptr().cast::<*const u8>(),
    links: TZDB_LINKS.as_ptr().cast::<*const u8>(),
};

// MSVC x64 `std::istreambuf_iterator<char>` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IstbufIterChar {
    pub strbuf: *mut c_void,
    pub got: u8,
    pub elem: u8,
    pub _pad: [u8; 6],
}

// ---- 1. `ucrtbase.dll` / `msvcrt.dll` ----

hcb35_abi_fn!(pub hle_mbtowc(pwc: *mut u16, s: *const u8, n: usize) -> i32 {
    unsafe { cli_batch7_ext::hle_crt_mbtowc_l(pwc, s, n, ptr::null_mut()) }
});

// `int iswgraph(wint_t c)`
hcb35_abi_fn!(pub hle_iswgraph(c: u16) -> i32 {
    if c == 0 || c == 0xFFFF {
        return 0;
    }
    match char::from_u32(u32::from(c)) {
        Some(ch) if !ch.is_control() && !ch.is_whitespace() => 1,
        _ => 0,
    }
});

// `long double strtold(const char *nptr, char **endptr)` (Win64 MSVC: `long double` == `f64`).
hcb35_abi_fn!(pub hle_strtold(nptr: *const u8, endptr: *mut *mut u8) -> f64 {
    if !is_valid_ptr(nptr) {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr.cast_mut()) };
        }
        return 0.0;
    }
    let mut len = 0usize;
    while len < MAX_NUM_SCAN {
        if unsafe { ptr::read_unaligned(nptr.add(len)) } == 0 {
            break;
        }
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(nptr, len) };
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let start_num = i;
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let rest_lower: Vec<u8> = bytes[i..].iter().map(u8::to_ascii_lowercase).collect();
    if rest_lower.starts_with(b"infinity") {
        let end = i + 8;
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr.add(end).cast_mut()) };
        }
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if rest_lower.starts_with(b"inf") {
        let end = i + 3;
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr.add(end).cast_mut()) };
        }
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if rest_lower.starts_with(b"nan") {
        let mut end = i + 3;
        if end < bytes.len() && bytes[end] == b'(' {
            if let Some(close) = bytes[end + 1..].iter().position(|&b| b == b')') {
                end += close + 2;
            }
        }
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr.add(end).cast_mut()) };
        }
        return if neg { -f64::NAN } else { f64::NAN };
    }

    let mut digits = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr.cast_mut()) };
        }
        return 0.0;
    }
    let mant_end = i;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            i = j;
        } else {
            i = mant_end;
        }
    }
    let slice_str = std::str::from_utf8(&bytes[start_num..i]).unwrap_or("0");
    let val = slice_str.parse::<f64>().unwrap_or(0.0);
    if is_valid_mut_ptr(endptr) {
        unsafe { ptr::write_unaligned(endptr, nptr.add(i).cast_mut()) };
    }
    val
});

// ---- 2. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL QueryActCtxSettingsW(DWORD dwFlags, HANDLE hActCtx, PCWSTR settingsNameSpace,
//   PCWSTR settingName, PWSTR pvBuffer, SIZE_T dwBuffer, SIZE_T *pdwWrittenOrRequired)`
hcb35_abi_fn!(pub hle_query_act_ctx_settings_w(
    _dw_flags: u32,
    _h_act_ctx: *mut c_void,
    _settings_namespace: *const u16,
    setting_name: *const u16,
    _pv_buffer: *mut u16,
    _dw_buffer: usize,
    pdw_written_or_required: *mut usize,
) -> i32 {
    if is_valid_mut_ptr(pdw_written_or_required) {
        unsafe { ptr::write_unaligned(pdw_written_or_required, 0) };
    }
    if !is_valid_ptr(setting_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SXS_KEY_NOT_FOUND);
    0
});

// ---- 3. `msvcp140.dll` ----

// `long _Stolx(const char *s, char **endptr, int base, int *perr)`
hcb35_abi_fn!(pub hle_stolx(
    s: *const u8,
    endptr: *mut *mut u8,
    base: i32,
    perr: *mut i32,
) -> i32 {
    if is_valid_mut_ptr(perr) {
        unsafe { ptr::write_unaligned(perr, 0) };
    }
    if !is_valid_ptr(s) || (base != 0 && !(2..=36).contains(&base)) {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, s.cast_mut()) };
        }
        return 0;
    }
    let mut len = 0usize;
    while len < MAX_NUM_SCAN {
        if unsafe { ptr::read_unaligned(s.add(len)) } == 0 {
            break;
        }
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(s, len) };
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let mut radix = base as u32;
    if (radix == 0 || radix == 16)
        && i + 1 < bytes.len()
        && bytes[i] == b'0'
        && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
    {
        radix = 16;
        i += 2;
    } else if radix == 0 {
        radix = if i < bytes.len() && bytes[i] == b'0' {
            8
        } else {
            10
        };
    }

    let start_digits = i;
    let mut acc: u64 = 0;
    let mut overflow = false;
    let limit: u64 = if neg {
        (i32::MAX as u64) + 1
    } else {
        i32::MAX as u64
    };
    while i < bytes.len() {
        let digit = match bytes[i] {
            b'0'..=b'9' => u32::from(bytes[i] - b'0'),
            b'a'..=b'z' => u32::from(bytes[i] - b'a' + 10),
            b'A'..=b'Z' => u32::from(bytes[i] - b'A' + 10),
            _ => break,
        };
        if digit >= radix {
            break;
        }
        i += 1;
        if !overflow {
            match acc
                .checked_mul(u64::from(radix))
                .and_then(|v| v.checked_add(u64::from(digit)))
            {
                Some(v) if v <= limit => acc = v,
                _ => overflow = true,
            }
        }
    }
    if i == start_digits {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, s.cast_mut()) };
        }
        return 0;
    }
    if is_valid_mut_ptr(endptr) {
        unsafe { ptr::write_unaligned(endptr, s.add(i).cast_mut()) };
    }
    if overflow {
        if is_valid_mut_ptr(perr) {
            unsafe { ptr::write_unaligned(perr, ERANGE) };
        }
        return if neg { i32::MIN } else { i32::MAX };
    }
    if neg {
        if acc == (i32::MAX as u64) + 1 {
            i32::MIN
        } else {
            -(acc as i32)
        }
    } else {
        acc as i32
    }
});

// `char std::ctype<char>::narrow(char ch, char dflt) const`
hcb35_abi_fn!(pub hle_ctype_char_narrow(_this: *const c_void, ch: u8, _dflt: u8) -> u8 {
    ch
});

// `std::basic_istream<char>& std::basic_istream<char>::putback(char ch)`
hcb35_abi_fn!(pub hle_istream_putback(this: *mut c_void, _ch: u8) -> *mut c_void {
    this
});

// `std::streamsize std::basic_streambuf<char>::sgetn(char *ptr, std::streamsize count)`
// Uses the MSVC x64 `basic_streambuf` indirect get-area slots (`0x38` = `_IGnext`, `0x50` = `_IGcount`).
hcb35_abi_fn!(pub hle_sb_char_sgetn(this: *mut c_void, dst: *mut u8, count: i64) -> i64 {
    if !is_valid_mut_ptr(this) || !is_valid_mut_ptr(dst) || count <= 0 {
        return 0;
    }
    let base = this.cast::<u8>();
    let pn = unsafe { ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(0x50).cast::<*mut i32>()) };
    if !is_valid_mut_ptr(pn) || !is_valid_mut_ptr(pc) {
        return 0;
    }
    let cur = unsafe { ptr::read_unaligned(pn) };
    let avail = unsafe { ptr::read_unaligned(pc) };
    if !is_valid_mut_ptr(cur) || avail <= 0 {
        return 0;
    }
    let n = (count as usize).min(avail as usize);
    unsafe {
        ptr::copy_nonoverlapping(cur, dst, n);
        ptr::write_unaligned(pn, cur.add(n));
        ptr::write_unaligned(pc, avail - n as i32);
    }
    n as i64
});

// `istreambuf_iterator<char> std::time_get<char>::get(iter first, iter last,
//   ios_base& ios, iostate& err, tm* t, char fmt, char modifier) const`
hcb35_abi_fn!(pub hle_time_get_char_get(
    _this: *const c_void,
    out_iter: *mut IstbufIterChar,
    first: *const IstbufIterChar,
    _last: *const IstbufIterChar,
    _ios_base: *mut c_void,
    err: *mut i32,
    _tm_ptr: *mut c_void,
    _fmt: u8,
    _modifier: u8,
) -> *mut IstbufIterChar {
    if is_valid_mut_ptr(err) {
        let cur = unsafe { ptr::read_unaligned(err) };
        unsafe { ptr::write_unaligned(err, cur | IOS_FAILBIT) };
    }
    if is_valid_mut_ptr(out_iter) {
        let val = if is_valid_ptr(first) {
            unsafe { ptr::read_unaligned(first) }
        } else {
            IstbufIterChar {
                strbuf: ptr::null_mut(),
                got: 0,
                elem: 0,
                _pad: [0; 6],
            }
        };
        unsafe { ptr::write_unaligned(out_iter, val) };
    }
    out_iter
});

// ---- 4. `msvcp140_atomic_wait.dll` ----

hcb35_abi_fn!(pub hle_std_calloc_crt(count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        return ptr::null_mut();
    };
    let alloc_size = total.max(1);
    let Ok(layout) = Layout::from_size_align(alloc_size, 16) else {
        return ptr::null_mut();
    };
    let p = unsafe { alloc_zeroed(layout) };
    if p.is_null() {
        return ptr::null_mut();
    }
    crt_alloc_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(p as usize, layout);
    p.cast::<c_void>()
});

hcb35_abi_fn!(pub hle_std_free_crt(p: *mut c_void) -> () {
    if p.is_null() {
        return;
    }
    let layout = crt_alloc_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(p as usize));
    if let Some(layout) = layout {
        unsafe { dealloc(p.cast::<u8>(), layout) };
    }
});

hcb35_abi_fn!(pub hle_std_tzdb_get_time_zones() -> *mut c_void {
    (&raw const STATIC_TZDB_INFO).cast_mut().cast::<c_void>()
});

hcb35_abi_fn!(pub hle_std_tzdb_delete_time_zones(_info: *mut c_void) -> () {});

// Matching `microsoft/STL` `stl/src/tzdb.cpp`: sets `*current_reg_ls_size = 0` and returns null.
hcb35_abi_fn!(pub hle_std_tzdb_get_leap_seconds(
    _prev_size: usize,
    current_reg_ls_size: *mut usize,
) -> *mut c_void {
    if is_valid_mut_ptr(current_reg_ls_size) {
        unsafe { ptr::write_unaligned(current_reg_ls_size, 0) };
    }
    ptr::null_mut()
});

hcb35_abi_fn!(pub hle_std_tzdb_delete_leap_seconds(_ptr: *mut c_void) -> () {});

// ---- 5. `shell32.dll` ----

// `BOOL ShellExecuteExA(SHELLEXECUTEINFOA *pExecInfo)` (sandboxed: never launch host processes).
// `SHELLEXECUTEINFOA` x64: `cbSize` (u32 @ +0), `hInstApp` (HINSTANCE @ +0x20), `hProcess` (HANDLE @ +0x68).
hcb35_abi_fn!(pub hle_shell_execute_ex_a(info: *mut u8) -> i32 {
    if !is_valid_mut_ptr(info) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cb_size = unsafe { ptr::read_unaligned(info.cast::<u32>()) };
    if cb_size < 112 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        ptr::write_unaligned(info.add(0x20).cast::<usize>(), SE_ERR_ACCESSDENIED);
        ptr::write_unaligned(info.add(0x68).cast::<usize>(), 0);
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// ---- 6. `xmllite.dll` ----

// `STDAPI CreateXmlWriter(REFIID riid, void **ppvObject, IMalloc *pMalloc)`
hcb35_abi_fn!(pub hle_create_xml_writer(
    _riid: *const c_void,
    ppv_object: *mut *mut c_void,
    _p_malloc: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv_object) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(ppv_object, ptr::null_mut()) };
    E_NOTIMPL
});

// ---- Classification & Dispatch ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_MBTOWC | SYM_STRTOLD | SYM_ISWGRAPH) => {
            Some(ImportResolution::HleImplemented)
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_QUERY_ACT_CTX_SETTINGS_W) => {
            Some(ImportResolution::HleStubbed)
        }
        (
            MSVCP140_DLL,
            SYM_STOLX | SYM_CTYPE_CHAR_NARROW | SYM_ISTREAM_PUTBACK | SYM_SB_CHAR_SGETN,
        ) => Some(ImportResolution::HleImplemented),
        (MSVCP140_DLL, SYM_TIME_GET_CHAR_GET) => Some(ImportResolution::HleStubbed),
        (
            MSVCP140_ATOMIC_WAIT_DLL,
            SYM_STD_CALLOC_CRT
            | SYM_STD_FREE_CRT
            | SYM_STD_TZDB_GET_TIME_ZONES
            | SYM_STD_TZDB_DELETE_TIME_ZONES
            | SYM_STD_TZDB_GET_LEAP_SECONDS
            | SYM_STD_TZDB_DELETE_LEAP_SECONDS,
        ) => Some(ImportResolution::HleImplemented),
        (SHELL32_DLL, SYM_SHELL_ORD_680) => Some(ImportResolution::HleImplemented),
        (SHELL32_DLL, SYM_SHELL_EXECUTE_EX_A) => Some(ImportResolution::HleStubbed),
        (
            WLDAP32_DLL,
            "#14" | "#73" | "#117" | "#127" | "#133" | "#142" | "#145" | "#147" | "#167" | "#208"
            | "#216" | "#219",
        ) => Some(ImportResolution::HleStubbed),
        (XMLLITE_DLL, SYM_CREATE_XML_WRITER) => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_MBTOWC) => hle_mbtowc as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_STRTOLD) => hle_strtold as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_ISWGRAPH) => hle_iswgraph as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_QUERY_ACT_CTX_SETTINGS_W) => {
            hle_query_act_ctx_settings_w as *const () as usize
        }
        (MSVCP140_DLL, SYM_STOLX) => hle_stolx as *const () as usize,
        (MSVCP140_DLL, SYM_CTYPE_CHAR_NARROW) => hle_ctype_char_narrow as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_PUTBACK) => hle_istream_putback as *const () as usize,
        (MSVCP140_DLL, SYM_SB_CHAR_SGETN) => hle_sb_char_sgetn as *const () as usize,
        (MSVCP140_DLL, SYM_TIME_GET_CHAR_GET) => hle_time_get_char_get as *const () as usize,
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_CALLOC_CRT) => hle_std_calloc_crt as *const () as usize,
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_FREE_CRT) => hle_std_free_crt as *const () as usize,
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_GET_TIME_ZONES) => {
            hle_std_tzdb_get_time_zones as *const () as usize
        }
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_DELETE_TIME_ZONES) => {
            hle_std_tzdb_delete_time_zones as *const () as usize
        }
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_GET_LEAP_SECONDS) => {
            hle_std_tzdb_get_leap_seconds as *const () as usize
        }
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_DELETE_LEAP_SECONDS) => {
            hle_std_tzdb_delete_leap_seconds as *const () as usize
        }
        (SHELL32_DLL, SYM_SHELL_ORD_680) => {
            gui_apps_ext::hle_is_user_an_admin as *const () as usize
        }
        (SHELL32_DLL, SYM_SHELL_EXECUTE_EX_A) => hle_shell_execute_ex_a as *const () as usize,
        (WLDAP32_DLL, "#14") => cli_batch9_ext::hle_ldap_set_option as *const () as usize,
        (WLDAP32_DLL, "#73") => cli_batch9_ext::hle_ldap_bind_s as *const () as usize,
        (WLDAP32_DLL, "#117") => cli_batch9_ext::hle_ldap_err2string as *const () as usize,
        (WLDAP32_DLL, "#127") => cli_batch9_ext::hle_ldap_first_attribute as *const () as usize,
        (WLDAP32_DLL, "#133") => cli_batch9_ext::hle_ldap_get_dn as *const () as usize,
        (WLDAP32_DLL, "#142") => cli_batch9_ext::hle_ldap_get_values_len as *const () as usize,
        (WLDAP32_DLL, "#145") => cli_batch9_ext::hle_ldap_init as *const () as usize,
        (WLDAP32_DLL, "#147") => cli_batch9_ext::hle_ldap_memfree as *const () as usize,
        (WLDAP32_DLL, "#167") => cli_batch9_ext::hle_ldap_next_attribute as *const () as usize,
        (WLDAP32_DLL, "#208") => cli_batch9_ext::hle_ldap_search_s as *const () as usize,
        (WLDAP32_DLL, "#216") => cli_batch9_ext::hle_ldap_simple_bind_s as *const () as usize,
        (WLDAP32_DLL, "#219") => cli_batch9_ext::hle_ldap_sslinit as *const () as usize,
        (XMLLITE_DLL, SYM_CREATE_XML_WRITER) => hle_create_xml_writer as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_and_lookup_cover_all_30_exports() {
        let exports = [
            (UCRTBASE_DLL, SYM_MBTOWC),
            (UCRTBASE_DLL, SYM_STRTOLD),
            (UCRTBASE_DLL, SYM_ISWGRAPH),
            (KERNEL32_DLL, SYM_QUERY_ACT_CTX_SETTINGS_W),
            (MSVCP140_DLL, SYM_STOLX),
            (MSVCP140_DLL, SYM_CTYPE_CHAR_NARROW),
            (MSVCP140_DLL, SYM_ISTREAM_PUTBACK),
            (MSVCP140_DLL, SYM_SB_CHAR_SGETN),
            (MSVCP140_DLL, SYM_TIME_GET_CHAR_GET),
            (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_CALLOC_CRT),
            (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_FREE_CRT),
            (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_GET_TIME_ZONES),
            (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_DELETE_TIME_ZONES),
            (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_GET_LEAP_SECONDS),
            (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_DELETE_LEAP_SECONDS),
            (SHELL32_DLL, SYM_SHELL_ORD_680),
            (SHELL32_DLL, SYM_SHELL_EXECUTE_EX_A),
            (WLDAP32_DLL, "#14"),
            (WLDAP32_DLL, "#73"),
            (WLDAP32_DLL, "#117"),
            (WLDAP32_DLL, "#127"),
            (WLDAP32_DLL, "#133"),
            (WLDAP32_DLL, "#142"),
            (WLDAP32_DLL, "#145"),
            (WLDAP32_DLL, "#147"),
            (WLDAP32_DLL, "#167"),
            (WLDAP32_DLL, "#208"),
            (WLDAP32_DLL, "#216"),
            (WLDAP32_DLL, "#219"),
            (XMLLITE_DLL, SYM_CREATE_XML_WRITER),
        ];
        assert_eq!(exports.len(), 30);
        for (dll, sym) in exports {
            assert!(
                classify_export(dll, sym).is_some(),
                "missing classify {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup {dll}!{sym}"
            );
        }
    }

    #[test]
    fn crt_and_msvcp_helpers_work_accurately() {
        unsafe {
            let mut wc = 0u16;
            assert_eq!(hle_mbtowc(&mut wc, b"A".as_ptr(), 1), 1);
            assert_eq!(wc, b'A' as u16);

            assert_eq!(hle_iswgraph(b'A' as u16), 1);
            assert_eq!(hle_iswgraph(b' ' as u16), 0);
            assert_eq!(hle_iswgraph(0), 0);

            let mut end: *mut u8 = ptr::null_mut();
            let v = hle_strtold(c"  -3.25e2abc".as_ptr().cast::<u8>(), &mut end);
            assert!((v + 325.0).abs() < 1e-9);
            assert_eq!(*end, b'a');
            assert!(hle_strtold(c"NaN".as_ptr().cast::<u8>(), &mut end).is_nan());
            assert_eq!(
                hle_strtold(c"-inf".as_ptr().cast::<u8>(), &mut end),
                f64::NEG_INFINITY
            );

            let mut err = 0i32;
            let num = hle_stolx(c"  0x2a!".as_ptr().cast::<u8>(), &mut end, 0, &mut err);
            assert_eq!(num, 42);
            assert_eq!(err, 0);
            assert_eq!(*end, b'!');

            let ov = hle_stolx(
                c"999999999999999".as_ptr().cast::<u8>(),
                &mut end,
                10,
                &mut err,
            );
            assert_eq!(ov, i32::MAX);
            assert_eq!(err, ERANGE);

            assert_eq!(hle_ctype_char_narrow(ptr::null(), b'q', b'?'), b'q');

            let mut src = *b"hello";
            let mut gnext = src.as_mut_ptr();
            let mut gcount = 5i32;
            let mut sb = [0u8; 0x60];
            ptr::write_unaligned(sb.as_mut_ptr().add(0x38).cast::<*mut *mut u8>(), &mut gnext);
            ptr::write_unaligned(sb.as_mut_ptr().add(0x50).cast::<*mut i32>(), &mut gcount);
            let mut out = [0u8; 4];
            assert_eq!(
                hle_sb_char_sgetn(sb.as_mut_ptr().cast(), out.as_mut_ptr(), 3),
                3
            );
            assert_eq!(&out[..3], b"hel");
            assert_eq!(gcount, 2);
            assert_eq!(gnext, src.as_mut_ptr().add(3));
        }
    }

    #[test]
    fn tzdb_alloc_shell_actctx_timeget_and_xmllite_behave_cleanly() {
        unsafe {
            let p = hle_std_calloc_crt(4, 16);
            assert!(!p.is_null());
            hle_std_free_crt(p);

            let tz = hle_std_tzdb_get_time_zones().cast::<StdTzdbTimeZonesInfo>();
            assert!(!tz.is_null());
            assert_eq!((*tz).err, 0);
            assert_eq!((*tz).num_time_zones, 1);
            assert_eq!(TZDB_NAMES[0].0, TZDB_UTC_NAME.as_ptr());
            assert!(TZDB_LINKS[0].0.is_null());
            hle_std_tzdb_delete_time_zones(tz.cast());

            let mut ls_sz = 99usize;
            assert!(hle_std_tzdb_get_leap_seconds(0, &mut ls_sz).is_null());
            assert_eq!(ls_sz, 0);
            hle_std_tzdb_delete_leap_seconds(ptr::null_mut());

            let mut written = 7usize;
            let name: Vec<u16> = "Setting\0".encode_utf16().collect();
            assert_eq!(
                hle_query_act_ctx_settings_w(
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    name.as_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut written
                ),
                0
            );
            assert_eq!(written, 0);

            let mut sei = [0u8; 112];
            ptr::write_unaligned(sei.as_mut_ptr().cast::<u32>(), 112u32);
            assert_eq!(hle_shell_execute_ex_a(sei.as_mut_ptr()), 0);
            assert_eq!(
                ptr::read_unaligned(sei.as_ptr().add(0x20).cast::<usize>()),
                SE_ERR_ACCESSDENIED
            );

            let mut writer = 1usize as *mut c_void;
            assert_eq!(
                hle_create_xml_writer(ptr::null(), &mut writer, ptr::null_mut()),
                E_NOTIMPL
            );
            assert!(writer.is_null());

            let first = IstbufIterChar {
                strbuf: 0x20000usize as *mut c_void,
                got: 1,
                elem: b'x',
                _pad: [0; 6],
            };
            let mut out = IstbufIterChar {
                strbuf: ptr::null_mut(),
                got: 0,
                elem: 0,
                _pad: [0; 6],
            };
            let mut err = 0i32;
            let ret = hle_time_get_char_get(
                ptr::null(),
                &mut out,
                &first,
                &first,
                ptr::null_mut(),
                &mut err,
                ptr::null_mut(),
                b'Y',
                0,
            );
            assert_eq!(ret, ptr::addr_of_mut!(out));
            assert_eq!(err, IOS_FAILBIT);
            assert_eq!(out.elem, b'x');
        }
    }
}
