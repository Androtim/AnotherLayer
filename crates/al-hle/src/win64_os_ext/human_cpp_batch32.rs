//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch32`) for Entry #861
//! (M12 Batch 32 real Win64 app compatibility verification on Linux):
//! - `microsoft/UVAtlas` `oct2025` (`MIT`, C++ 3D UV atlas tool `uvatlastool.exe`)
//! - `microsoft/onnxruntime` `v1.32.0` (`MIT`, C++ ML inference runtime `onnxruntime.dll`)
//! - `aristocratos/btop4win` `v1.0.5` (`Apache-2.0`, C++ system monitor `btop4win.exe`)
//! - `facebook/watchman` `v2026.12.28.00` (`MIT`, C++ file-watching daemon `watchman.exe`)
//! - `kimwalisch/primesieve` `v13.0` (`BSD-2-Clause`, C++ fast prime sieve `primesieve.exe`)
//! - `kimwalisch/primecount` `v9.1` (`BSD-2-Clause`, C++ prime counting function `primecount.exe`)
//! - `microsoft/mimalloc` `v3.7.3` (`MIT`, C allocator tools `minject.exe` / `mimalloc.dll`)
//! - `tree-sitter/tree-sitter` `v0.27.3` (`MIT`, Rust/C parser generator `tree-sitter.exe`)
//! - `qdrant/qdrant` `v1.21.0` (`Apache-2.0`, Rust vector database `qdrant.exe`)
//! - `jj-vcs/jj` `v0.48.0` (`Apache-2.0`, Rust Jujutsu VCS `jj.exe`)
//! - `Wilfred/difftastic` `0.72.0` (`MIT`, Rust structural diff `difft.exe`)
//! - `oxc-project/oxc` `oxlint_v1.100.0` (`MIT`, Rust JS/TS linter `oxlint.exe`)
//! - `sharkdp/numbat` `v1.24.0` (`Apache-2.0`, Rust unit-aware language `numbat.exe`)
//! - `dprint/dprint` `0.67.2` (`MIT`, Rust pluggable formatter `dprint.exe`)
//! - `benbjohnson/litestream` `v0.5.22` (`Apache-2.0`, Go SQLite replication `litestream.exe`)
//! - `xo/usql` `v0.22.2` (`MIT`, Go universal SQL CLI `usql.exe`)
//! - `a-h/templ` `v0.3.1118` (`MIT`, Go HTML template compiler `templ.exe`)
//!
//! Exports implemented here (28 total, zero duplicates with earlier batches):
//! - `kernel32.dll` / `kernelbase.dll` (2, unlocks `xo/usql` `v0.22.2`):
//!   `CreateFileMappingFromApp`, `MapViewOfFileFromApp`
//! - `ucrtbase.dll` / `msvcrt.dll` (4, unlocks `mimalloc/minject.exe` and `watchman.exe`):
//!   `strncat_s`, `tmpfile_s`, `_ctime64_s`, `asctime_s`
//! - `advapi32.dll` (4, unblocks `watchman.exe`):
//!   `ImpersonateLoggedOnUser`, `SaferCreateLevel`, `SaferCloseLevel`,
//!   `SaferComputeTokenFromLevel`
//! - `dbghelp.dll` (2, unblocks `watchman.exe`):
//!   `SymInitializeW`, `SymGetLineFromAddrW64`
//! - `vcruntime140.dll` (1, unblocks `watchman.exe`):
//!   `__AdjustPointer`
//! - `msvcp140_1.dll` (1, unlocks `onnxruntime.dll` and `watchman.exe`):
//!   `_Aligned_get_default_resource`
//! - `msvcp140.dll` (14, unlocks `onnxruntime.dll` and `watchman.exe`):
//!   `??0Init@ios_base@std@@QEAA@XZ`, `?__ExceptionPtrCompare@@YA_NPEBX0@Z`,
//!   `?_XLgamma@std@@YANN@Z`,
//!   `?getline@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z`,
//!   `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z`,
//!   `??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@_J@Z`,
//!   `??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@K@Z`,
//!   `?_Addfac@_Locimp@locale@std@@AEAAXPEAVfacet@23@_K@Z`,
//!   `?widen@?$ctype@_W@std@@QEBA_WD@Z`,
//!   `?wclog@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A`,
//!   `?id@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@2V0locale@2@A`,
//!   `?_Getcat@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z`,
//!   `?put@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@2@V32@AEAVios_base@2@_WPEBUtm@@PEB_W4@Z`,
//!   `?put@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@DU?$char_traits@D@std@@@2@V32@AEAVios_base@2@DPEBUtm@@DD@Z`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-createfilemappingfromapp
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffilefromapp
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/strncat-s-strncat-s-l-wcsncat-s-wcsncat-s-l-mbsncat-s-mbsncat-s-l

use std::alloc::{alloc, dealloc, Layout};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

use super::cli_batch6_ext;
use super::human_cpp_batch12::hle_locimp_addfac;
use super::{default_os_ext, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};
use crate::resolver::ImportResolution;

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const MSVCP140_1_DLL: &str = "msvcp140_1.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const EACCES: i32 = 13;
const STRUNCATE: i32 = 80;
const SAFER_HANDLE_PSEUDO: usize = 0x0000_5AF3_0001;
const IOS_BASE_STATE_OFFSET: usize = 0x10;
const IOS_EOFBIT: i32 = 0x01;
const IOS_FAILBIT: i32 = 0x02;
const LOCALE_TIME_CATEGORY: usize = 4;

const SYM_CREATE_FILE_MAPPING_FROM_APP: &str = "CreateFileMappingFromApp";
const SYM_MAP_VIEW_OF_FILE_FROM_APP: &str = "MapViewOfFileFromApp";
const SYM_STRNCAT_S: &str = "strncat_s";
const SYM_TMPFILE_S: &str = "tmpfile_s";
const SYM_CTIME64_S: &str = "_ctime64_s";
const SYM_ASCTIME_S: &str = "asctime_s";
const SYM_IMPERSONATE_LOGGED_ON_USER: &str = "ImpersonateLoggedOnUser";
const SYM_SAFER_CREATE_LEVEL: &str = "SaferCreateLevel";
const SYM_SAFER_CLOSE_LEVEL: &str = "SaferCloseLevel";
const SYM_SAFER_COMPUTE_TOKEN_FROM_LEVEL: &str = "SaferComputeTokenFromLevel";
const SYM_SYM_INITIALIZE_W: &str = "SymInitializeW";
const SYM_SYM_GET_LINE_FROM_ADDR_W64: &str = "SymGetLineFromAddrW64";
const SYM_ADJUST_POINTER: &str = "__AdjustPointer";
const SYM_ALIGNED_GET_DEFAULT_RESOURCE: &str = "_Aligned_get_default_resource";

const SYM_INIT_CTOR: &str = "??0Init@ios_base@std@@QEAA@XZ";
const SYM_EXCEPTION_PTR_COMPARE: &str = "?__ExceptionPtrCompare@@YA_NPEBX0@Z";
const SYM_XLGAMMA: &str = "?_XLgamma@std@@YANN@Z";
const SYM_ISTREAM_GETLINE_DEFAULT: &str =
    "?getline@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z";
const SYM_ISTREAM_OP_SHR_SELF_MANIP: &str =
    "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z";
const SYM_WOSTREAM_OP_SHL_I64: &str =
    "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@_J@Z";
const SYM_WOSTREAM_OP_SHL_U32: &str =
    "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@K@Z";
const SYM_LOCIMP_ADDFAC_MEMBER: &str = "?_Addfac@_Locimp@locale@std@@AEAAXPEAVfacet@23@_K@Z";
const SYM_CTYPE_W_WIDEN_CHAR: &str = "?widen@?$ctype@_W@std@@QEBA_WD@Z";
const SYM_WCLOG: &str = "?wclog@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A";
const SYM_TIME_PUT_W_ID: &str =
    "?id@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@2V0locale@2@A";
const SYM_TIME_PUT_W_GETCAT: &str =
    "?_Getcat@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z";
const SYM_TIME_PUT_W_PUT: &str =
    "?put@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@2@V32@AEAVios_base@2@_WPEBUtm@@PEB_W4@Z";
const SYM_TIME_PUT_D_PUT_ONE: &str =
    "?put@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@DU?$char_traits@D@std@@@2@V32@AEAVios_base@2@DPEBUtm@@DD@Z";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb32_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb32_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type IstreamManipFn = unsafe extern "win64" fn(*mut c_void) -> *mut c_void;
#[cfg(not(target_arch = "x86_64"))]
type IstreamManipFn = unsafe extern "system" fn(*mut c_void) -> *mut c_void;

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

// ---- 1. `kernel32.dll` / `kernelbase.dll` ----

// `HANDLE CreateFileMappingFromApp(HANDLE hFile, PSECURITY_ATTRIBUTES SecurityAttributes, ULONG PageProtection, ULONG64 MaximumSize, PCWSTR Name)`.
// No host file-mapping handle table is exposed inside this standalone `al-hle` layer;
// reports `ERROR_NOT_SUPPORTED` so callers such as Go/SQLite cleanly fall back to `ReadFile`/`WriteFile`.
hcb32_abi_fn!(pub hle_create_file_mapping_from_app(
    _h_file: *mut c_void,
    _security_attributes: *const c_void,
    _page_protection: u32,
    _maximum_size: u64,
    _name: *const u16,
) -> *mut c_void {
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
});

// `PVOID MapViewOfFileFromApp(HANDLE hFileMappingObject, ULONG DesiredAccess, ULONG64 FileOffset, SIZE_T NumberOfBytesToMap)`.
// Splits the 64-bit `FileOffset` into high/low DWORDs and delegates to `cli_batch6_ext::hle_map_view_of_file_ex`.
hcb32_abi_fn!(pub hle_map_view_of_file_from_app(
    h_file_mapping_object: *mut c_void,
    desired_access: u32,
    file_offset: u64,
    number_of_bytes_to_map: usize,
) -> *mut c_void {
    let offset_high = (file_offset >> 32) as u32;
    let offset_low = file_offset as u32;
    unsafe {
        cli_batch6_ext::hle_map_view_of_file_ex(
            h_file_mapping_object,
            desired_access,
            offset_high,
            offset_low,
            number_of_bytes_to_map,
            ptr::null_mut(),
        )
    }
});

// ---- 2. `ucrtbase.dll` / `msvcrt.dll` ----

// `errno_t strncat_s(char *strDest, size_t numberOfElements, const char *strSource, size_t count)`.
hcb32_abi_fn!(pub hle_strncat_s(
    dest: *mut u8,
    dest_sz: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if !is_valid_mut_ptr(dest) || dest_sz == 0 {
        return EINVAL;
    }
    if count == 0 {
        return 0;
    }
    if !is_valid_ptr(src) {
        unsafe { ptr::write(dest, 0) };
        return EINVAL;
    }
    let mut dest_len = 0usize;
    while dest_len < dest_sz {
        if unsafe { ptr::read(dest.add(dest_len)) } == 0 {
            break;
        }
        dest_len += 1;
    }
    if dest_len == dest_sz {
        unsafe { ptr::write(dest, 0) };
        return EINVAL;
    }
    let avail = dest_sz - dest_len - 1;
    let truncate = count == usize::MAX;
    let max_copy = if truncate { avail } else { count };
    let mut copied = 0usize;
    while copied < max_copy {
        let b = unsafe { ptr::read(src.add(copied)) };
        if b == 0 {
            break;
        }
        if copied >= avail {
            if truncate {
                unsafe { ptr::write(dest.add(dest_len + copied), 0) };
                return STRUNCATE;
            }
            unsafe { ptr::write(dest, 0) };
            return ERANGE;
        }
        unsafe { ptr::write(dest.add(dest_len + copied), b) };
        copied += 1;
    }
    unsafe { ptr::write(dest.add(dest_len + copied), 0) };
    if truncate && unsafe { ptr::read(src.add(copied)) } != 0 {
        return STRUNCATE;
    }
    0
});

// `errno_t tmpfile_s(FILE **pFilePtr)`.
// Host filesystem escapes are forbidden in this sandbox; validates output pointer
// and reports `EACCES`.
hcb32_abi_fn!(pub hle_tmpfile_s(p_file: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(p_file) {
        return EINVAL;
    }
    unsafe { ptr::write_unaligned(p_file, ptr::null_mut()) };
    EACCES
});

const DAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS_SHORT: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

// Howard Hinnant civil-from-days algorithm (UTC, proleptic Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

struct CalendarParts {
    wday: usize,
    mon: usize,
    mday: i32,
    hour: i32,
    min: i32,
    sec: i32,
    year: i64,
}

fn write_asctime_formatted(buf: *mut u8, buf_len: usize, p: CalendarParts) -> i32 {
    if !is_valid_mut_ptr(buf) || buf_len == 0 {
        return EINVAL;
    }
    if buf_len < 26 {
        unsafe { ptr::write(buf, 0) };
        return ERANGE;
    }
    if p.wday > 6
        || p.mon > 11
        || !(1..=31).contains(&p.mday)
        || !(0..=23).contains(&p.hour)
        || !(0..=59).contains(&p.min)
        || !(0..=60).contains(&p.sec)
    {
        unsafe { ptr::write(buf, 0) };
        return EINVAL;
    }
    let formatted = format!(
        "{} {} {:2} {:02}:{:02}:{:02} {:04}\n\0",
        DAYS_SHORT[p.wday], MONTHS_SHORT[p.mon], p.mday, p.hour, p.min, p.sec, p.year
    );
    let bytes = formatted.as_bytes();
    if bytes.len() > buf_len {
        unsafe { ptr::write(buf, 0) };
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len()) };
    0
}

// `errno_t _ctime64_s(char *buffer, size_t numberOfElements, const __time64_t *sourceTime)`.
hcb32_abi_fn!(pub hle_ctime64_s(buffer: *mut u8, elem_count: usize, timer: *const i64) -> i32 {
    if !is_valid_mut_ptr(buffer) || elem_count == 0 {
        return EINVAL;
    }
    if !is_valid_ptr(timer) {
        unsafe { ptr::write(buffer, 0) };
        return EINVAL;
    }
    let t = unsafe { ptr::read_unaligned(timer) };
    if t < 0 {
        unsafe { ptr::write(buffer, 0) };
        return EINVAL;
    }
    let days = t.div_euclid(86_400);
    let secs_of_day = t.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let wday = (days + 4).rem_euclid(7) as usize;
    let hour = (secs_of_day / 3600) as i32;
    let min = ((secs_of_day % 3600) / 60) as i32;
    let sec = (secs_of_day % 60) as i32;
    write_asctime_formatted(
        buffer,
        elem_count,
        CalendarParts {
            wday,
            mon: (month - 1) as usize,
            mday: day as i32,
            hour,
            min,
            sec,
            year,
        },
    )
});

// `errno_t asctime_s(char *buffer, size_t numberOfElements, const struct tm *tmSource)`.
// `struct tm` layout: `[sec, min, hour, mday, mon, year_since_1900, wday, yday, isdst]` (9 `i32`s).
hcb32_abi_fn!(pub hle_asctime_s(buffer: *mut u8, elem_count: usize, timeptr: *const i32) -> i32 {
    if !is_valid_mut_ptr(buffer) || elem_count == 0 {
        return EINVAL;
    }
    if !is_valid_ptr(timeptr) {
        unsafe { ptr::write(buffer, 0) };
        return EINVAL;
    }
    let sec = unsafe { ptr::read_unaligned(timeptr) };
    let min = unsafe { ptr::read_unaligned(timeptr.add(1)) };
    let hour = unsafe { ptr::read_unaligned(timeptr.add(2)) };
    let mday = unsafe { ptr::read_unaligned(timeptr.add(3)) };
    let mon = unsafe { ptr::read_unaligned(timeptr.add(4)) };
    let year_off = unsafe { ptr::read_unaligned(timeptr.add(5)) };
    let wday = unsafe { ptr::read_unaligned(timeptr.add(6)) };
    if mon < 0 || wday < 0 {
        unsafe { ptr::write(buffer, 0) };
        return EINVAL;
    }
    write_asctime_formatted(
        buffer,
        elem_count,
        CalendarParts {
            wday: wday as usize,
            mon: mon as usize,
            mday,
            hour,
            min,
            sec,
            year: i64::from(year_off) + 1900,
        },
    )
});

// ---- 3. `advapi32.dll` ----

// `BOOL ImpersonateLoggedOnUser(HANDLE hToken)`.
hcb32_abi_fn!(pub hle_impersonate_logged_on_user(h_token: *mut c_void) -> i32 {
    let err = if h_token.is_null() {
        ERROR_INVALID_HANDLE
    } else {
        ERROR_PRIVILEGE_NOT_HELD
    };
    default_os_ext().godot_kernel32_final.set_last_error(err);
    0
});

// `BOOL SaferCreateLevel(DWORD dwScopeId, DWORD dwLevelId, DWORD OpenFlags, SAFER_LEVEL_HANDLE *pLevelHandle, LPVOID lpReserved)`.
hcb32_abi_fn!(pub hle_safer_create_level(
    _dw_scope_id: u32,
    _dw_level_id: u32,
    _open_flags: u32,
    p_level_handle: *mut *mut c_void,
    _lp_reserved: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(p_level_handle) {
        default_os_ext()
            .godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(p_level_handle, SAFER_HANDLE_PSEUDO as *mut c_void) };
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL SaferCloseLevel(SAFER_LEVEL_HANDLE hLevelHandle)`.
hcb32_abi_fn!(pub hle_safer_close_level(h_level_handle: *mut c_void) -> i32 {
    if h_level_handle as usize != SAFER_HANDLE_PSEUDO {
        default_os_ext()
            .godot_kernel32_final
            .set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL SaferComputeTokenFromLevel(SAFER_LEVEL_HANDLE LevelHandle, HANDLE InAccessToken, PHANDLE OutAccessToken, DWORD dwFlags, LPVOID lpReserved)`.
hcb32_abi_fn!(pub hle_safer_compute_token_from_level(
    level_handle: *mut c_void,
    _in_access_token: *mut c_void,
    out_access_token: *mut *mut c_void,
    _dw_flags: u32,
    _lp_reserved: *mut c_void,
) -> i32 {
    if level_handle.is_null() || !is_valid_mut_ptr(out_access_token) {
        default_os_ext()
            .godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(out_access_token, ptr::null_mut()) };
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// ---- 4. `dbghelp.dll` ----

// `BOOL SymInitializeW(HANDLE hProcess, PCWSTR UserSearchPath, BOOL fInvadeProcess)`.
hcb32_abi_fn!(pub hle_sym_initialize_w(
    _h_process: *mut c_void,
    _user_search_path: *const u16,
    _f_invade_process: i32,
) -> i32 {
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL SymGetLineFromAddrW64(HANDLE hProcess, DWORD64 qwAddr, PDWORD pdwDisplacement, PIMAGEHLP_LINEW64 Line64)`.
hcb32_abi_fn!(pub hle_sym_get_line_from_addr_w64(
    _h_process: *mut c_void,
    _qw_addr: u64,
    pdw_displacement: *mut u32,
    _line64: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pdw_displacement) {
        unsafe { ptr::write_unaligned(pdw_displacement, 0) };
    }
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_MOD_NOT_FOUND);
    0
});

// ---- 5. `vcruntime140.dll` ----

// MSVC `PMD` (pointer-to-member descriptor): `{ int mdisp; int pdisp; int vdisp; }`.
// `void *__AdjustPointer(void *pThis, const PMD *pmd)`.
hcb32_abi_fn!(pub hle_adjust_pointer(p_this: *mut u8, pmd: *const i32) -> *mut u8 {
    if p_this.is_null() || !is_valid_ptr(pmd) {
        return p_this;
    }
    let mdisp = unsafe { ptr::read_unaligned(pmd) } as isize;
    let pdisp = unsafe { ptr::read_unaligned(pmd.add(1)) } as isize;
    let vdisp = unsafe { ptr::read_unaligned(pmd.add(2)) } as isize;
    let mut adjusted = p_this.wrapping_offset(mdisp);
    if pdisp >= 0 {
        let vbtable_slot = p_this.wrapping_offset(pdisp).cast::<*const u8>();
        if is_valid_ptr(vbtable_slot) {
            let vbtable = unsafe { ptr::read_unaligned(vbtable_slot) };
            let disp_ptr = vbtable.wrapping_offset(vdisp).cast::<i32>();
            if is_valid_ptr(disp_ptr) {
                let offset_from_vbptr = unsafe { ptr::read_unaligned(disp_ptr) } as isize;
                adjusted = adjusted.wrapping_offset(pdisp + offset_from_vbptr);
            }
        }
    }
    adjusted
});

// ---- 6. `msvcp140_1.dll` (`std::pmr::memory_resource`) ----

hcb32_abi_fn!(pub hle_pmr_dtor(_self_ptr: *mut c_void, _flags: u32) -> *mut c_void {
    _self_ptr
});

hcb32_abi_fn!(pub hle_pmr_do_allocate(_self_ptr: *mut c_void, bytes: usize, alignment: usize) -> *mut c_void {
    if bytes == 0 {
        return ptr::null_mut();
    }
    let align = if alignment == 0 {
        16
    } else if alignment.is_power_of_two() {
        alignment.max(16)
    } else {
        alignment.next_power_of_two().max(16)
    };
    let Ok(layout) = Layout::from_size_align(bytes, align) else {
        return ptr::null_mut();
    };
    unsafe { alloc(layout).cast::<c_void>() }
});

hcb32_abi_fn!(pub hle_pmr_do_deallocate(_self_ptr: *mut c_void, ptr_in: *mut c_void, bytes: usize, alignment: usize) -> () {
    if ptr_in.is_null() || bytes == 0 {
        return;
    }
    let align = if alignment == 0 {
        16
    } else if alignment.is_power_of_two() {
        alignment.max(16)
    } else {
        alignment.next_power_of_two().max(16)
    };
    if let Ok(layout) = Layout::from_size_align(bytes, align) {
        unsafe { dealloc(ptr_in.cast::<u8>(), layout) };
    }
});

hcb32_abi_fn!(pub hle_pmr_do_is_equal(self_ptr: *mut c_void, other: *const c_void) -> u8 {
    u8::from(ptr::eq(self_ptr.cast_const(), other))
});

static PMR_VTABLE: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static PMR_OBJECT: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
static PMR_INIT: Once = Once::new();

fn ensure_pmr_default_resource() -> *mut c_void {
    PMR_INIT.call_once(|| {
        PMR_VTABLE[0].store(hle_pmr_dtor as *const () as usize, Ordering::Release);
        PMR_VTABLE[1].store(hle_pmr_do_allocate as *const () as usize, Ordering::Release);
        PMR_VTABLE[2].store(
            hle_pmr_do_deallocate as *const () as usize,
            Ordering::Release,
        );
        PMR_VTABLE[3].store(hle_pmr_do_is_equal as *const () as usize, Ordering::Release);
        PMR_OBJECT[0].store((&raw const PMR_VTABLE) as usize, Ordering::Release);
    });
    (&raw const PMR_OBJECT).cast::<c_void>().cast_mut()
}

// `memory_resource *std::pmr::_Aligned_get_default_resource()`.
hcb32_abi_fn!(pub hle_aligned_get_default_resource() -> *mut c_void {
    ensure_pmr_default_resource()
});

// ---- 7. `msvcp140.dll` ----

// `ios_base::Init::Init()`. Companion to Batch 28 `??1Init@ios_base@std@@QEAA@XZ`.
hcb32_abi_fn!(pub hle_ios_base_init_ctor(self_ptr: *mut c_void) -> *mut c_void {
    self_ptr
});

// `bool __ExceptionPtrCompare(const void *lhs, const void *rhs)`.
// MSVC `std::exception_ptr` is two pointer-sized fields `{ _Data1, _Data2 }`.
hcb32_abi_fn!(pub hle_exception_ptr_compare(lhs: *const usize, rhs: *const usize) -> u8 {
    if !is_valid_ptr(lhs) || !is_valid_ptr(rhs) {
        return u8::from(lhs.is_null() && rhs.is_null());
    }
    let l0 = unsafe { ptr::read_unaligned(lhs) };
    let r0 = unsafe { ptr::read_unaligned(rhs) };
    u8::from(l0 == r0)
});

// Pure-Rust Lanczos approximation for `lgamma(x)` (IEEE 754 `f64`).
pub(super) fn lgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x <= 0.0 && x.fract() == 0.0 {
        return f64::INFINITY;
    }
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let sin_pi_x = (std::f64::consts::PI * x).sin().abs();
        return std::f64::consts::PI.ln() - sin_pi_x.ln() - lgamma_f64(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

// `double std::_XLgamma(double x)`.
hcb32_abi_fn!(pub hle_xlgamma(x: f64) -> f64 {
    lgamma_f64(x)
});

// `basic_istream<char>& basic_istream<char>::getline(char *str, streamsize count)`.
hcb32_abi_fn!(pub hle_istream_getline_default(
    self_ptr: *mut u8,
    dst: *mut u8,
    count: i64,
) -> *mut u8 {
    if is_valid_mut_ptr(dst) && count > 0 {
        unsafe { ptr::write(dst, 0) };
    }
    if is_valid_mut_ptr(self_ptr) {
        let state_ptr = self_ptr.wrapping_add(IOS_BASE_STATE_OFFSET).cast::<i32>();
        let cur = unsafe { ptr::read_unaligned(state_ptr) };
        unsafe { ptr::write_unaligned(state_ptr, cur | IOS_EOFBIT | IOS_FAILBIT) };
    }
    self_ptr
});

// `basic_istream<char>& basic_istream<char>::operator>>(basic_istream<char>& (*pfn)(basic_istream<char>&))`.
hcb32_abi_fn!(pub hle_istream_op_shr_self_manip(
    self_ptr: *mut c_void,
    manip: *const c_void,
) -> *mut c_void {
    if !is_valid_ptr(manip) || !is_valid_mut_ptr(self_ptr) {
        return self_ptr;
    }
    let f: IstreamManipFn = unsafe { std::mem::transmute(manip as usize) };
    unsafe { f(self_ptr) }
});

// `basic_ostream<wchar_t>& basic_ostream<wchar_t>::operator<<(long long val)`.
hcb32_abi_fn!(pub hle_wostream_op_shl_i64(self_ptr: *mut c_void, _val: i64) -> *mut c_void {
    self_ptr
});

// `basic_ostream<wchar_t>& basic_ostream<wchar_t>::operator<<(unsigned long val)`.
hcb32_abi_fn!(pub hle_wostream_op_shl_u32(self_ptr: *mut c_void, _val: u32) -> *mut c_void {
    self_ptr
});

// `void locale::_Locimp::_Addfac(locale::facet *fac, size_t id)`.
hcb32_abi_fn!(pub hle_locimp_addfac_member(
    self_ptr: *mut c_void,
    fac: *mut c_void,
    id: usize,
) -> () {
    unsafe { hle_locimp_addfac(self_ptr, fac, id) };
});

// `wchar_t ctype<wchar_t>::widen(char ch) const`.
hcb32_abi_fn!(pub hle_ctype_w_widen_char(_self_ptr: *const c_void, ch: u8) -> u16 {
    u16::from(ch)
});

// Static `std::wclog` object buffer (256 bytes, matching MSVC `basic_ostream<wchar_t>` footprint).
static mut WCLOG_STORAGE: [u64; 32] = [0; 32];

// Static `std::time_put<wchar_t>::id` and facet instance.
static TIME_PUT_W_ID: AtomicUsize = AtomicUsize::new(0x3201);
static TIME_PUT_W_VTABLE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static TIME_PUT_W_FACET: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static TIME_PUT_W_INIT: Once = Once::new();

hcb32_abi_fn!(pub hle_facet_dtor_noop(self_ptr: *mut c_void, _flags: u32) -> *mut c_void {
    self_ptr
});

hcb32_abi_fn!(pub hle_facet_inc_dec_noop(_self_ptr: *mut c_void) -> *mut c_void {
    ptr::null_mut()
});

fn ensure_time_put_w_facet() {
    TIME_PUT_W_INIT.call_once(|| {
        TIME_PUT_W_VTABLE[0].store(hle_facet_dtor_noop as *const () as usize, Ordering::Release);
        TIME_PUT_W_VTABLE[1].store(
            hle_facet_inc_dec_noop as *const () as usize,
            Ordering::Release,
        );
        TIME_PUT_W_FACET[0].store((&raw const TIME_PUT_W_VTABLE) as usize, Ordering::Release);
        TIME_PUT_W_FACET[1].store(1, Ordering::Release);
    });
}

// `size_t time_put<wchar_t>::_Getcat(const locale::facet **ppfacet, const locale *ploc)`.
hcb32_abi_fn!(pub hle_time_put_w_getcat(
    ppfacet: *mut *const c_void,
    _ploc: *const c_void,
) -> usize {
    ensure_time_put_w_facet();
    if is_valid_mut_ptr(ppfacet) {
        unsafe { ptr::write_unaligned(ppfacet, (&raw const TIME_PUT_W_FACET).cast::<c_void>()) };
    }
    LOCALE_TIME_CATEGORY
});

#[repr(C)]
#[derive(Clone, Copy)]
/// Guest `std::ostreambuf_iterator` layout (MSVC x64).
pub struct OstreambufIter {
    failed: u8,
    _pad: [u8; 7],
    sbuf: usize,
}

// `ostreambuf_iterator<wchar_t> time_put<wchar_t>::put(dst, ios_base&, wchar_t, const tm*, const wchar_t*, const wchar_t*) const`.
hcb32_abi_fn!(pub hle_time_put_w_put(
    _self_ptr: *const c_void,
    ret_ptr: *mut OstreambufIter,
    dst: *const OstreambufIter,
    _ios_base: *mut c_void,
    _fill: u16,
    _tm_ptr: *const i32,
    _fmt_begin: *const u16,
    _fmt_end: *const u16,
) -> *mut OstreambufIter {
    if is_valid_mut_ptr(ret_ptr) {
        let out = if is_valid_ptr(dst) {
            unsafe { ptr::read_unaligned(dst) }
        } else {
            OstreambufIter {
                failed: 1,
                _pad: [0; 7],
                sbuf: 0,
            }
        };
        unsafe { ptr::write_unaligned(ret_ptr, out) };
    }
    ret_ptr
});

// `ostreambuf_iterator<char> time_put<char>::put(dst, ios_base&, char, const tm*, char, char) const`.
hcb32_abi_fn!(pub hle_time_put_d_put_one(
    _self_ptr: *const c_void,
    ret_ptr: *mut OstreambufIter,
    dst: *const OstreambufIter,
    _ios_base: *mut c_void,
    _fill: u8,
    _tm_ptr: *const i32,
    _format: u8,
    _modifier: u8,
) -> *mut OstreambufIter {
    if is_valid_mut_ptr(ret_ptr) {
        let out = if is_valid_ptr(dst) {
            unsafe { ptr::read_unaligned(dst) }
        } else {
            OstreambufIter {
                failed: 1,
                _pad: [0; 7],
                sbuf: 0,
            }
        };
        unsafe { ptr::write_unaligned(ret_ptr, out) };
    }
    ret_ptr
});

/// Classifies Batch 32 Win64 OS exports.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves Batch 32 Win64 OS export function or data pointers.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_CREATE_FILE_MAPPING_FROM_APP) => {
            hle_create_file_mapping_from_app as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_MAP_VIEW_OF_FILE_FROM_APP) => {
            hle_map_view_of_file_from_app as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_STRNCAT_S) => hle_strncat_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_TMPFILE_S) => hle_tmpfile_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_CTIME64_S) => hle_ctime64_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_ASCTIME_S) => hle_asctime_s as *const () as usize,
        (ADVAPI32_DLL, SYM_IMPERSONATE_LOGGED_ON_USER) => {
            hle_impersonate_logged_on_user as *const () as usize
        }
        (ADVAPI32_DLL, SYM_SAFER_CREATE_LEVEL) => hle_safer_create_level as *const () as usize,
        (ADVAPI32_DLL, SYM_SAFER_CLOSE_LEVEL) => hle_safer_close_level as *const () as usize,
        (ADVAPI32_DLL, SYM_SAFER_COMPUTE_TOKEN_FROM_LEVEL) => {
            hle_safer_compute_token_from_level as *const () as usize
        }
        (DBGHELP_DLL, SYM_SYM_INITIALIZE_W) => hle_sym_initialize_w as *const () as usize,
        (DBGHELP_DLL, SYM_SYM_GET_LINE_FROM_ADDR_W64) => {
            hle_sym_get_line_from_addr_w64 as *const () as usize
        }
        (VCRUNTIME140_DLL, SYM_ADJUST_POINTER) => hle_adjust_pointer as *const () as usize,
        (MSVCP140_1_DLL, SYM_ALIGNED_GET_DEFAULT_RESOURCE) => {
            hle_aligned_get_default_resource as *const () as usize
        }
        (MSVCP140_DLL, SYM_INIT_CTOR) => hle_ios_base_init_ctor as *const () as usize,
        (MSVCP140_DLL, SYM_EXCEPTION_PTR_COMPARE) => {
            hle_exception_ptr_compare as *const () as usize
        }
        (MSVCP140_DLL, SYM_XLGAMMA) => hle_xlgamma as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_GETLINE_DEFAULT) => {
            hle_istream_getline_default as *const () as usize
        }
        (MSVCP140_DLL, SYM_ISTREAM_OP_SHR_SELF_MANIP) => {
            hle_istream_op_shr_self_manip as *const () as usize
        }
        (MSVCP140_DLL, SYM_WOSTREAM_OP_SHL_I64) => hle_wostream_op_shl_i64 as *const () as usize,
        (MSVCP140_DLL, SYM_WOSTREAM_OP_SHL_U32) => hle_wostream_op_shl_u32 as *const () as usize,
        (MSVCP140_DLL, SYM_LOCIMP_ADDFAC_MEMBER) => hle_locimp_addfac_member as *const () as usize,
        (MSVCP140_DLL, SYM_CTYPE_W_WIDEN_CHAR) => hle_ctype_w_widen_char as *const () as usize,
        (MSVCP140_DLL, SYM_WCLOG) => (&raw const WCLOG_STORAGE) as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_W_ID) => (&raw const TIME_PUT_W_ID) as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_W_GETCAT) => hle_time_put_w_getcat as *const () as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_W_PUT) => hle_time_put_w_put as *const () as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_D_PUT_ONE) => hle_time_put_d_put_one as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export};
    use super::*;

    #[test]
    fn classify_and_lookup_all_batch32_exports() {
        let cases = [
            ("KERNEL32.dll", SYM_CREATE_FILE_MAPPING_FROM_APP),
            ("KERNEL32.dll", SYM_MAP_VIEW_OF_FILE_FROM_APP),
            ("api-ms-win-crt-string-l1-1-0.dll", SYM_STRNCAT_S),
            ("api-ms-win-crt-stdio-l1-1-0.dll", SYM_TMPFILE_S),
            ("api-ms-win-crt-time-l1-1-0.dll", SYM_CTIME64_S),
            ("api-ms-win-crt-time-l1-1-0.dll", SYM_ASCTIME_S),
            ("ADVAPI32.dll", SYM_IMPERSONATE_LOGGED_ON_USER),
            ("ADVAPI32.dll", SYM_SAFER_CREATE_LEVEL),
            ("ADVAPI32.dll", SYM_SAFER_CLOSE_LEVEL),
            ("ADVAPI32.dll", SYM_SAFER_COMPUTE_TOKEN_FROM_LEVEL),
            ("dbghelp.dll", SYM_SYM_INITIALIZE_W),
            ("dbghelp.dll", SYM_SYM_GET_LINE_FROM_ADDR_W64),
            ("VCRUNTIME140.dll", SYM_ADJUST_POINTER),
            ("MSVCP140_1.dll", SYM_ALIGNED_GET_DEFAULT_RESOURCE),
            ("MSVCP140.dll", SYM_INIT_CTOR),
            ("MSVCP140.dll", SYM_EXCEPTION_PTR_COMPARE),
            ("MSVCP140.dll", SYM_XLGAMMA),
            ("MSVCP140.dll", SYM_ISTREAM_GETLINE_DEFAULT),
            ("MSVCP140.dll", SYM_ISTREAM_OP_SHR_SELF_MANIP),
            ("MSVCP140.dll", SYM_WOSTREAM_OP_SHL_I64),
            ("MSVCP140.dll", SYM_WOSTREAM_OP_SHL_U32),
            ("MSVCP140.dll", SYM_LOCIMP_ADDFAC_MEMBER),
            ("MSVCP140.dll", SYM_CTYPE_W_WIDEN_CHAR),
            ("MSVCP140.dll", SYM_WCLOG),
            ("MSVCP140.dll", SYM_TIME_PUT_W_ID),
            ("MSVCP140.dll", SYM_TIME_PUT_W_GETCAT),
            ("MSVCP140.dll", SYM_TIME_PUT_W_PUT),
            ("MSVCP140.dll", SYM_TIME_PUT_D_PUT_ONE),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
        assert_eq!(lookup_export(KERNEL32_DLL, "DoesNotExist"), None);
    }

    #[test]
    fn strncat_s_ctime64_s_and_asctime_s_honor_bounds() {
        unsafe {
            let mut buf = [0u8; 16];
            buf[..6].copy_from_slice(b"hello\0");
            assert_eq!(
                hle_strncat_s(
                    buf.as_mut_ptr(),
                    buf.len(),
                    c" world".as_ptr().cast::<u8>(),
                    6
                ),
                0
            );
            assert_eq!(&buf[..12], b"hello world\0");

            // Truncation with `_TRUNCATE` (`usize::MAX`)
            let mut small = [0u8; 8];
            small[..3].copy_from_slice(b"ab\0");
            assert_eq!(
                hle_strncat_s(
                    small.as_mut_ptr(),
                    small.len(),
                    c"cdefghij".as_ptr().cast::<u8>(),
                    usize::MAX
                ),
                STRUNCATE
            );
            assert_eq!(&small[..8], b"abcdefg\0");

            // ERANGE without `_TRUNCATE`
            let mut small2 = [0u8; 6];
            small2[..3].copy_from_slice(b"ab\0");
            assert_eq!(
                hle_strncat_s(
                    small2.as_mut_ptr(),
                    small2.len(),
                    c"cdefg".as_ptr().cast::<u8>(),
                    5
                ),
                ERANGE
            );
            assert_eq!(small2[0], 0);

            // Unix epoch `0` -> Thu Jan  1 00:00:00 1970\n
            let mut tbuf = [0u8; 32];
            let epoch = 0i64;
            assert_eq!(hle_ctime64_s(tbuf.as_mut_ptr(), tbuf.len(), &epoch), 0);
            assert_eq!(&tbuf[..26], b"Thu Jan  1 00:00:00 1970\n\0");

            // asctime_s
            let tm = [30i32, 15, 8, 12, 5, 126, 5, 0, 0]; // Fri Jun 12 08:15:30 2026
            assert_eq!(hle_asctime_s(tbuf.as_mut_ptr(), tbuf.len(), tm.as_ptr()), 0);
            assert_eq!(&tbuf[..26], b"Fri Jun 12 08:15:30 2026\n\0");

            // tmpfile_s rejects null and returns EACCES safely
            assert_eq!(hle_tmpfile_s(ptr::null_mut()), EINVAL);
            let mut fp = 1usize as *mut c_void;
            assert_eq!(hle_tmpfile_s(&mut fp), EACCES);
            assert!(fp.is_null());
        }
    }

    #[test]
    fn safer_adjust_pointer_pmr_and_xlgamma_behave_cleanly() {
        unsafe {
            // Safer handle round-trip
            let mut h = ptr::null_mut();
            assert_eq!(
                hle_safer_create_level(1, 0x20000, 1, &mut h, ptr::null_mut()),
                1
            );
            assert_eq!(h as usize, SAFER_HANDLE_PSEUDO);
            assert_eq!(hle_safer_close_level(h), 1);
            assert_eq!(hle_safer_close_level(ptr::null_mut()), 0);

            // __AdjustPointer with mdisp only and with virtual base
            let mut obj = [0u8; 64];
            let vbtable = [0i32, 24i32];
            ptr::write_unaligned(
                obj.as_mut_ptr().add(8).cast::<*const i32>(),
                vbtable.as_ptr(),
            );
            let pmd_nonvirt = [16i32, -1, 0];
            assert_eq!(
                hle_adjust_pointer(obj.as_mut_ptr(), pmd_nonvirt.as_ptr()),
                obj.as_mut_ptr().add(16)
            );
            let pmd_virt = [4i32, 8, 4];
            assert_eq!(
                hle_adjust_pointer(obj.as_mut_ptr(), pmd_virt.as_ptr()),
                obj.as_mut_ptr().add(4 + 8 + 24)
            );

            // PMR allocate/deallocate/is_equal
            let mr = hle_aligned_get_default_resource();
            assert!(!mr.is_null());
            assert_eq!(hle_pmr_do_is_equal(mr, mr), 1);
            let p = hle_pmr_do_allocate(mr, 64, 32);
            assert!(!p.is_null());
            assert_eq!((p as usize) % 32, 0);
            hle_pmr_do_deallocate(mr, p, 64, 32);

            // _XLgamma known values: lgamma(1)=0, lgamma(5)=ln(24), lgamma(0.5)=ln(sqrt(pi))
            assert!(hle_xlgamma(1.0).abs() < 1e-12);
            assert!((hle_xlgamma(5.0) - 24.0f64.ln()).abs() < 1e-11);
            assert!((hle_xlgamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-11);
            assert!(hle_xlgamma(0.0).is_infinite());

            // exception_ptr compare + ctype widen + time_put::_Getcat
            let a = [0x1111usize, 0x2222usize];
            let b = [0x1111usize, 0x3333usize];
            let c = [0x9999usize, 0x2222usize];
            assert_eq!(hle_exception_ptr_compare(a.as_ptr(), b.as_ptr()), 1);
            assert_eq!(hle_exception_ptr_compare(a.as_ptr(), c.as_ptr()), 0);
            assert_eq!(hle_ctype_w_widen_char(ptr::null(), b'Z'), u16::from(b'Z'));

            let mut fac: *const c_void = ptr::null();
            assert_eq!(
                hle_time_put_w_getcat(&mut fac, ptr::null()),
                LOCALE_TIME_CATEGORY
            );
            assert!(!fac.is_null());
        }
    }
}
