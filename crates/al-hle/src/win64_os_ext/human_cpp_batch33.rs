//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch33`) for Entry #865
//! (M12 Batch 33 real human-written Win64 app compatibility verification on Linux):
//! - `godotengine/godot` `4.8-stable` (`MIT`, C++ 3D/2D engine console wrapper)
//! - `microsoft/DirectXTK` `dec2026` (`MIT`, C++ DirectX audio wavebank tool `XWBTool.exe`)
//! - `clangd/clangd` `23.1.0` (`Apache-2.0`, C++/LLVM language server `clangd.exe`)
//! - `LuaLS/lua-language-server` `3.19.4` (`MIT`, C++ Lua LSP `lua-language-server.exe`)
//! - `crystal-lang/crystal` `1.22.3` (`Apache-2.0`, Crystal/LLVM compiler `crystal.exe` / `shards.exe`)
//!
//! Exports implemented here (20 total, zero duplicates with earlier batches):
//! - `shell32.dll` / `shlwapi.dll` (1, unlocks `godotengine/godot` console wrapper):
//!   `StrRStrIW`
//! - `ole32.dll` (1, unlocks `clangd/clangd` `23.1.0`):
//!   `OleRun`
//! - `ntdll.dll` (1, unlocks `LuaLS/lua-language-server` `3.19.4`):
//!   `NtSetTimerResolution`
//! - `vcruntime140.dll` (1, unlocks `LuaLS/lua-language-server` `3.19.4`):
//!   `__C_specific_handler_noexcept`
//! - `dbghelp.dll` (1, unlocks `crystal-lang/crystal` `1.22.3` / `shards.exe` OS imports):
//!   `SymGetModuleInfoW64`
//! - `ucrtbase.dll` / `msvcrt.dll` (1, unlocks `crystal-lang/crystal` `shards.exe` OS imports):
//!   `_wexecvp`
//! - `bcrypt.dll` (1, unlocks `microsoft/typescript-go` `v7.0.2`):
//!   `BCryptGetFipsAlgorithmMode`
//! - `ws2_32.dll` / `wsock32.dll` (3, unlocks `crystal-lang/crystal` `1.22.3` imports):
//!   `FreeAddrInfoExW`, `GetAddrInfoExW`, `GetAddrInfoExOverlappedResult`
//! - `msvcp140.dll` (10, unlocks `DirectXTK/XWBTool.exe` and `LuaLS/lua-language-server`):
//!   `?_Getlconv@_Locinfo@std@@QEBAPEBUlconv@@XZ`,
//!   `?_Gndec@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ`,
//!   `?_Gninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ`,
//!   `?eback@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`,
//!   `?egptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`,
//!   `?epptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`,
//!   `?gptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`,
//!   `?pptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`,
//!   `?rdbuf@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBAPEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@2@XZ`,
//!   `?setg@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W00@Z`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-strrstriw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ole2/nf-ole2-olerun
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dbghelp/nf-dbghelp-symgetmoduleinfow64

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{
    default_os_ext, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_INVALIDARG, NTSTATUS_INVALID_PARAMETER, NTSTATUS_SUCCESS, S_OK,
};
use crate::resolver::ImportResolution;

const SHELL32_DLL: &str = "shell32.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const OLE32_DLL: &str = "ole32.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const BCRYPT_DLL: &str = "bcrypt.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_WIDE_SCAN: usize = 65_536;
const MIN_TIMER_RES_100NS: u32 = 5_000;
const MAX_TIMER_RES_100NS: u32 = 156_250;
const EXCEPTION_CONTINUE_SEARCH: i32 = 1;
const IMAGEHLP_MODULEW64_MIN_SIZE: u32 = 1124;
const BASIC_IOS_RDBUF_OFFSET: usize = 0x48;
const WSAHOST_NOT_FOUND: i32 = 11001;
const WSA_INVALID_PARAMETER: i32 = 87;

const SYM_STR_R_STR_IW: &str = "StrRStrIW";
const SYM_OLE_RUN: &str = "OleRun";
const SYM_NT_SET_TIMER_RESOLUTION: &str = "NtSetTimerResolution";
const SYM_C_SPECIFIC_HANDLER_NOEXCEPT: &str = "__C_specific_handler_noexcept";
const SYM_SYM_GET_MODULE_INFO_W64: &str = "SymGetModuleInfoW64";
const SYM_WEXECVP: &str = "_wexecvp";
const SYM_BCRYPT_GET_FIPS_ALGORITHM_MODE: &str = "BCryptGetFipsAlgorithmMode";
const SYM_FREE_ADDR_INFO_EX_W: &str = "FreeAddrInfoExW";
const SYM_GET_ADDR_INFO_EX_W: &str = "GetAddrInfoExW";
const SYM_GET_ADDR_INFO_EX_OVERLAPPED_RESULT: &str = "GetAddrInfoExOverlappedResult";

const SYM_LOCINFO_GETLCONV: &str = "?_Getlconv@_Locinfo@std@@QEBAPEBUlconv@@XZ";
const SYM_WSB_GNDEC: &str = "?_Gndec@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ";
const SYM_WSB_GNINC: &str = "?_Gninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ";
const SYM_WSB_EBACK: &str = "?eback@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ";
const SYM_WSB_EGPTR: &str = "?egptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ";
const SYM_WSB_EPPTR: &str = "?epptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ";
const SYM_WSB_GPTR: &str = "?gptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ";
const SYM_WSB_PPTR: &str = "?pptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ";
const SYM_WIOS_RDBUF: &str =
    "?rdbuf@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBAPEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@2@XZ";
const SYM_WSB_SETG: &str = "?setg@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W00@Z";

static CURRENT_TIMER_RES_100NS: AtomicU32 = AtomicU32::new(MAX_TIMER_RES_100NS);

// Static MSVC UCRT x64 `struct lconv` for the `"C"` locale (`sizeof == 0x98`).
#[repr(C)]
struct MsvcLconv {
    decimal_point: *const u8,
    thousands_sep: *const u8,
    grouping: *const u8,
    int_curr_symbol: *const u8,
    currency_symbol: *const u8,
    mon_decimal_point: *const u8,
    mon_thousands_sep: *const u8,
    mon_grouping: *const u8,
    positive_sign: *const u8,
    negative_sign: *const u8,
    int_frac_digits: i8,
    frac_digits: i8,
    p_cs_precedes: i8,
    p_sep_by_space: i8,
    n_cs_precedes: i8,
    n_sep_by_space: i8,
    p_sign_posn: i8,
    n_sign_posn: i8,
    w_decimal_point: *const u16,
    w_thousands_sep: *const u16,
    w_int_curr_symbol: *const u16,
    w_currency_symbol: *const u16,
    w_mon_decimal_point: *const u16,
    w_mon_thousands_sep: *const u16,
    w_positive_sign: *const u16,
    w_negative_sign: *const u16,
}

unsafe impl Sync for MsvcLconv {}

static C_EMPTY_A: [u8; 1] = [0];
static C_DOT_A: [u8; 2] = [b'.', 0];
static C_EMPTY_W: [u16; 1] = [0];
static C_DOT_W: [u16; 2] = [b'.' as u16, 0];

static C_LCONV: MsvcLconv = MsvcLconv {
    decimal_point: C_DOT_A.as_ptr(),
    thousands_sep: C_EMPTY_A.as_ptr(),
    grouping: C_EMPTY_A.as_ptr(),
    int_curr_symbol: C_EMPTY_A.as_ptr(),
    currency_symbol: C_EMPTY_A.as_ptr(),
    mon_decimal_point: C_EMPTY_A.as_ptr(),
    mon_thousands_sep: C_EMPTY_A.as_ptr(),
    mon_grouping: C_EMPTY_A.as_ptr(),
    positive_sign: C_EMPTY_A.as_ptr(),
    negative_sign: C_EMPTY_A.as_ptr(),
    int_frac_digits: i8::MAX,
    frac_digits: i8::MAX,
    p_cs_precedes: i8::MAX,
    p_sep_by_space: i8::MAX,
    n_cs_precedes: i8::MAX,
    n_sep_by_space: i8::MAX,
    p_sign_posn: i8::MAX,
    n_sign_posn: i8::MAX,
    w_decimal_point: C_DOT_W.as_ptr(),
    w_thousands_sep: C_EMPTY_W.as_ptr(),
    w_int_curr_symbol: C_EMPTY_W.as_ptr(),
    w_currency_symbol: C_EMPTY_W.as_ptr(),
    w_mon_decimal_point: C_EMPTY_W.as_ptr(),
    w_mon_thousands_sep: C_EMPTY_W.as_ptr(),
    w_positive_sign: C_EMPTY_W.as_ptr(),
    w_negative_sign: C_EMPTY_W.as_ptr(),
};

#[cfg(target_arch = "x86_64")]
macro_rules! hcb33_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb33_abi_fn {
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
fn fold_ascii_lower_u16(ch: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&ch) {
        ch + 32
    } else {
        ch
    }
}

unsafe fn write_fixed_wstr(dst: *mut u16, max_units: usize, s: &str) {
    if max_units == 0 {
        return;
    }
    let mut written = 0usize;
    for unit in s.encode_utf16() {
        if written + 1 >= max_units {
            break;
        }
        unsafe { ptr::write_unaligned(dst.add(written), unit) };
        written += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(written), 0) };
}

unsafe fn read_indirect_wchar_ptr(this: *const c_void, slot_offset: usize) -> *mut u16 {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    let slot =
        unsafe { ptr::read_unaligned(this.cast::<u8>().add(slot_offset).cast::<*mut *mut u16>()) };
    if is_valid_mut_ptr(slot) {
        unsafe { ptr::read_unaligned(slot) }
    } else {
        ptr::null_mut()
    }
}

unsafe fn read_indirect_wchar_end_ptr(
    this: *const c_void,
    ptr_slot_offset: usize,
    cnt_slot_offset: usize,
) -> *mut u16 {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    let base = this.cast::<u8>();
    let pn = unsafe { ptr::read_unaligned(base.add(ptr_slot_offset).cast::<*mut *mut u16>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(cnt_slot_offset).cast::<*mut i32>()) };
    if !is_valid_mut_ptr(pn) {
        return ptr::null_mut();
    }
    let cur = unsafe { ptr::read_unaligned(pn) };
    if !is_valid_mut_ptr(cur) || !is_valid_mut_ptr(pc) {
        return cur;
    }
    let cnt = unsafe { ptr::read_unaligned(pc) };
    if cnt <= 0 {
        cur
    } else {
        cur.wrapping_add(cnt as usize)
    }
}

// ---- 1. `shell32.dll` / `shlwapi.dll` ----

// `PCWSTR StrRStrIW(PCWSTR pszSource, PCWSTR pszLast, PCWSTR pszSrch)`.
hcb33_abi_fn!(pub hle_str_r_str_iw(
    psz_source: *const u16,
    psz_last: *const u16,
    psz_srch: *const u16,
) -> *const u16 {
    if !is_valid_ptr(psz_source) || !is_valid_ptr(psz_srch) {
        return ptr::null();
    }
    let mut srch_len = 0usize;
    while srch_len < MAX_WIDE_SCAN {
        if unsafe { ptr::read_unaligned(psz_srch.add(srch_len)) } == 0 {
            break;
        }
        srch_len += 1;
    }
    if srch_len == 0 {
        return ptr::null();
    }

    let max_source_len = if !psz_last.is_null() {
        let src_addr = psz_source as usize;
        let last_addr = psz_last as usize;
        if last_addr <= src_addr {
            return ptr::null();
        }
        ((last_addr - src_addr) / 2).min(MAX_WIDE_SCAN)
    } else {
        MAX_WIDE_SCAN
    };

    let mut src_len = 0usize;
    while src_len < max_source_len {
        if unsafe { ptr::read_unaligned(psz_source.add(src_len)) } == 0 {
            break;
        }
        src_len += 1;
    }
    if src_len < srch_len {
        return ptr::null();
    }

    let mut pos = src_len - srch_len;
    loop {
        let mut matched = true;
        for i in 0..srch_len {
            let a = fold_ascii_lower_u16(unsafe { ptr::read_unaligned(psz_source.add(pos + i)) });
            let b = fold_ascii_lower_u16(unsafe { ptr::read_unaligned(psz_srch.add(i)) });
            if a != b {
                matched = false;
                break;
            }
        }
        if matched {
            return unsafe { psz_source.add(pos) };
        }
        if pos == 0 {
            break;
        }
        pos -= 1;
    }
    ptr::null()
});

// ---- 2. `ole32.dll` ----

// `HRESULT OleRun(LPUNKNOWN pUnknown)`.
hcb33_abi_fn!(pub hle_ole_run(p_unknown: *mut c_void) -> i32 {
    if p_unknown.is_null() {
        E_INVALIDARG
    } else {
        S_OK
    }
});

// ---- 3. `ntdll.dll` ----

// `NTSTATUS NtSetTimerResolution(ULONG DesiredResolution, BOOLEAN SetResolution, PULONG CurrentResolution)`.
hcb33_abi_fn!(pub hle_nt_set_timer_resolution(
    desired_resolution: u32,
    set_resolution: u8,
    current_resolution: *mut u32,
) -> i32 {
    let cur = if set_resolution != 0 {
        let clamped = desired_resolution.clamp(MIN_TIMER_RES_100NS, MAX_TIMER_RES_100NS);
        CURRENT_TIMER_RES_100NS.store(clamped, Ordering::Release);
        clamped
    } else {
        CURRENT_TIMER_RES_100NS.load(Ordering::Acquire)
    };
    if is_valid_mut_ptr(current_resolution) {
        unsafe { ptr::write_unaligned(current_resolution, cur) };
    }
    NTSTATUS_SUCCESS
});

// ---- 4. `vcruntime140.dll` ----

// `EXCEPTION_DISPOSITION __C_specific_handler_noexcept(...)`.
// Delegates unwind search conservatively by returning `ExceptionContinueSearch` (1).
hcb33_abi_fn!(pub hle_c_specific_handler_noexcept(
    _exception_record: *mut c_void,
    _establisher_frame: *mut c_void,
    _context_record: *mut c_void,
    _dispatcher_context: *mut c_void,
) -> i32 {
    EXCEPTION_CONTINUE_SEARCH
});

// ---- 5. `dbghelp.dll` ----

// `BOOL SymGetModuleInfoW64(HANDLE hProcess, DWORD64 qwAddr, PIMAGEHLP_MODULEW64 ModuleInfo)`.
hcb33_abi_fn!(pub hle_sym_get_module_info_w64(
    h_process: *mut c_void,
    qw_addr: u64,
    module_info: *mut c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(module_info) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let base_u8 = module_info.cast::<u8>();
    let size_of_struct = unsafe { ptr::read_unaligned(base_u8.cast::<u32>()) };
    if size_of_struct < IMAGEHLP_MODULEW64_MIN_SIZE {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (base, size, module_name, image_name) = match st.find_sym_module(h_process as usize, qw_addr)
    {
        Ok(m) => m,
        Err(err) => {
            st.set_last_error(err);
            return 0;
        }
    };
    unsafe {
        ptr::write_bytes(base_u8.add(4), 0, (size_of_struct as usize) - 4);
        ptr::write_unaligned(base_u8.add(8).cast::<u64>(), base);
        ptr::write_unaligned(base_u8.add(16).cast::<u32>(), size);
        write_fixed_wstr(base_u8.add(36).cast::<u16>(), 32, &module_name);
        write_fixed_wstr(base_u8.add(100).cast::<u16>(), 256, &image_name);
        write_fixed_wstr(base_u8.add(612).cast::<u16>(), 256, &image_name);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 6. `ucrtbase.dll` / `msvcrt.dll` ----

// `intptr_t _wexecvp(const wchar_t *cmdname, const wchar_t *const *argv)`.
// Process replacement is disallowed inside the sandbox; fail cleanly with `-1` and `ERROR_FILE_NOT_FOUND`.
hcb33_abi_fn!(pub hle_wexecvp(_cmdname: *const u16, _argv: *const *const u16) -> isize {
    default_os_ext()
        .godot_kernel32_final
        .set_last_error(ERROR_FILE_NOT_FOUND);
    -1
});

// ---- 7. `bcrypt.dll` ----

// `NTSTATUS BCryptGetFipsAlgorithmMode(PBOOLEAN pfEnabled)`.
// Reports FIPS mode disabled (`0`), matching the standard Windows default and unlocking Go crypto init.
hcb33_abi_fn!(pub hle_bcrypt_get_fips_algorithm_mode(pf_enabled: *mut u8) -> i32 {
    if !is_valid_mut_ptr(pf_enabled) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(pf_enabled, 0) };
    NTSTATUS_SUCCESS
});

// ---- 8. `ws2_32.dll` / `wsock32.dll` ----

// `void FreeAddrInfoExW(PADDRINFOEXW pAddrInfoEx)`.
hcb33_abi_fn!(pub hle_free_addr_info_ex_w(_addr_info: *mut c_void) -> () {});

// `INT GetAddrInfoExW(...)`. Offline sandbox: returns `WSAHOST_NOT_FOUND` with null result.
hcb33_abi_fn!(pub hle_get_addr_info_ex_w(
    _p_name: *const u16,
    _p_service_name: *const u16,
    _dw_namespace: u32,
    _lp_nsp_id: *const c_void,
    _hints: *const c_void,
    pp_result: *mut *mut c_void,
    _timeout: *const c_void,
    _lp_overlapped: *mut c_void,
    _lp_completion_routine: *const c_void,
    _lp_handle: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_result) {
        unsafe { ptr::write_unaligned(pp_result, ptr::null_mut()) };
    }
    WSAHOST_NOT_FOUND
});

// `INT GetAddrInfoExOverlappedResult(LPOVERLAPPED lpOverlapped)`.
hcb33_abi_fn!(pub hle_get_addr_info_ex_overlapped_result(lp_overlapped: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(lp_overlapped) {
        WSA_INVALID_PARAMETER
    } else {
        WSAHOST_NOT_FOUND
    }
});

// ---- 9. `msvcp140.dll` ----

// `const lconv* std::_Locinfo::_Getlconv() const`
hcb33_abi_fn!(pub hle_locinfo_getlconv(_this: *const c_void) -> *const c_void {
    (&C_LCONV as *const MsvcLconv).cast::<c_void>()
});

// `wchar_t* std::basic_streambuf<wchar_t>::_Gndec()`
hcb33_abi_fn!(pub hle_wsb_gndec(this: *mut c_void) -> *mut u16 {
    if !is_valid_mut_ptr(this) {
        return ptr::null_mut();
    }
    let base = this.cast::<u8>();
    let pn = unsafe { ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(0x50).cast::<*mut i32>()) };
    if !is_valid_mut_ptr(pn) || !is_valid_mut_ptr(pc) {
        return ptr::null_mut();
    }
    let cur = unsafe { ptr::read_unaligned(pn) };
    let cnt = unsafe { ptr::read_unaligned(pc) };
    if !is_valid_mut_ptr(cur) {
        return ptr::null_mut();
    }
    let next = cur.wrapping_sub(1);
    unsafe {
        ptr::write_unaligned(pn, next);
        ptr::write_unaligned(pc, cnt.wrapping_add(1));
    }
    next
});

// `wchar_t* std::basic_streambuf<wchar_t>::_Gninc()`
hcb33_abi_fn!(pub hle_wsb_gninc(this: *mut c_void) -> *mut u16 {
    if !is_valid_mut_ptr(this) {
        return ptr::null_mut();
    }
    let base = this.cast::<u8>();
    let pn = unsafe { ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(0x50).cast::<*mut i32>()) };
    if !is_valid_mut_ptr(pn) || !is_valid_mut_ptr(pc) {
        return ptr::null_mut();
    }
    let cur = unsafe { ptr::read_unaligned(pn) };
    let cnt = unsafe { ptr::read_unaligned(pc) };
    if !is_valid_mut_ptr(cur) {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write_unaligned(pn, cur.wrapping_add(1));
        ptr::write_unaligned(pc, cnt.wrapping_sub(1));
    }
    cur
});

// `wchar_t* std::basic_streambuf<wchar_t>::eback() const`
hcb33_abi_fn!(pub hle_wsb_eback(this: *const c_void) -> *mut u16 {
    unsafe { read_indirect_wchar_ptr(this, 0x18) }
});

// `wchar_t* std::basic_streambuf<wchar_t>::gptr() const`
hcb33_abi_fn!(pub hle_wsb_gptr(this: *const c_void) -> *mut u16 {
    unsafe { read_indirect_wchar_ptr(this, 0x38) }
});

// `wchar_t* std::basic_streambuf<wchar_t>::egptr() const`
hcb33_abi_fn!(pub hle_wsb_egptr(this: *const c_void) -> *mut u16 {
    unsafe { read_indirect_wchar_end_ptr(this, 0x38, 0x50) }
});

// `wchar_t* std::basic_streambuf<wchar_t>::pptr() const`
hcb33_abi_fn!(pub hle_wsb_pptr(this: *const c_void) -> *mut u16 {
    unsafe { read_indirect_wchar_ptr(this, 0x40) }
});

// `wchar_t* std::basic_streambuf<wchar_t>::epptr() const`
hcb33_abi_fn!(pub hle_wsb_epptr(this: *const c_void) -> *mut u16 {
    unsafe { read_indirect_wchar_end_ptr(this, 0x40, 0x58) }
});

// `basic_streambuf<wchar_t>* std::basic_ios<wchar_t>::rdbuf() const`
hcb33_abi_fn!(pub hle_wios_rdbuf(this: *const c_void) -> *mut c_void {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    unsafe {
        ptr::read_unaligned(
            this.cast::<u8>()
                .add(BASIC_IOS_RDBUF_OFFSET)
                .cast::<*mut c_void>(),
        )
    }
});

// `void std::basic_streambuf<wchar_t>::setg(wchar_t *first, wchar_t *next, wchar_t *last)`
hcb33_abi_fn!(pub hle_wsb_setg(
    this: *mut c_void,
    first: *mut u16,
    next: *mut u16,
    last: *mut u16,
) -> () {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    let pf = unsafe { ptr::read_unaligned(base.add(0x18).cast::<*mut *mut u16>()) };
    let pn = unsafe { ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(0x50).cast::<*mut i32>()) };
    if is_valid_mut_ptr(pf) {
        unsafe { ptr::write_unaligned(pf, first) };
    }
    if is_valid_mut_ptr(pn) {
        unsafe { ptr::write_unaligned(pn, next) };
    }
    if is_valid_mut_ptr(pc) {
        let count = if !last.is_null() && !next.is_null() && (last as usize) >= (next as usize) {
            (((last as usize) - (next as usize)) / 2).min(i32::MAX as usize) as i32
        } else {
            0
        };
        unsafe { ptr::write_unaligned(pc, count) };
    }
});

/// Classifies Batch 33 Win64 OS exports.
#[must_use]
pub fn classify_export(canonical_dll: &str, name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves Batch 33 Win64 OS export pointers.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (SHELL32_DLL | SHLWAPI_DLL, SYM_STR_R_STR_IW) => hle_str_r_str_iw as *const () as usize,
        (OLE32_DLL, SYM_OLE_RUN) => hle_ole_run as *const () as usize,
        (NTDLL_DLL, SYM_NT_SET_TIMER_RESOLUTION) => {
            hle_nt_set_timer_resolution as *const () as usize
        }
        (VCRUNTIME140_DLL, SYM_C_SPECIFIC_HANDLER_NOEXCEPT) => {
            hle_c_specific_handler_noexcept as *const () as usize
        }
        (DBGHELP_DLL, SYM_SYM_GET_MODULE_INFO_W64) => {
            hle_sym_get_module_info_w64 as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WEXECVP) => hle_wexecvp as *const () as usize,
        (BCRYPT_DLL, SYM_BCRYPT_GET_FIPS_ALGORITHM_MODE) => {
            hle_bcrypt_get_fips_algorithm_mode as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, SYM_FREE_ADDR_INFO_EX_W) => {
            hle_free_addr_info_ex_w as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, SYM_GET_ADDR_INFO_EX_W) => {
            hle_get_addr_info_ex_w as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, SYM_GET_ADDR_INFO_EX_OVERLAPPED_RESULT) => {
            hle_get_addr_info_ex_overlapped_result as *const () as usize
        }
        (MSVCP140_DLL, SYM_LOCINFO_GETLCONV) => hle_locinfo_getlconv as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_GNDEC) => hle_wsb_gndec as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_GNINC) => hle_wsb_gninc as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_EBACK) => hle_wsb_eback as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_EGPTR) => hle_wsb_egptr as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_EPPTR) => hle_wsb_epptr as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_GPTR) => hle_wsb_gptr as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_PPTR) => hle_wsb_pptr as *const () as usize,
        (MSVCP140_DLL, SYM_WIOS_RDBUF) => hle_wios_rdbuf as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_SETG) => hle_wsb_setg as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export};
    use super::*;

    #[test]
    fn classify_and_lookup_all_batch33_exports() {
        let cases = [
            ("SHELL32.dll", SYM_STR_R_STR_IW),
            ("SHLWAPI.dll", SYM_STR_R_STR_IW),
            ("ole32.dll", SYM_OLE_RUN),
            ("ntdll.dll", SYM_NT_SET_TIMER_RESOLUTION),
            ("VCRUNTIME140.dll", SYM_C_SPECIFIC_HANDLER_NOEXCEPT),
            ("dbghelp.dll", SYM_SYM_GET_MODULE_INFO_W64),
            ("api-ms-win-crt-process-l1-1-0.dll", SYM_WEXECVP),
            ("bcrypt.dll", SYM_BCRYPT_GET_FIPS_ALGORITHM_MODE),
            ("WS2_32.dll", SYM_FREE_ADDR_INFO_EX_W),
            ("WS2_32.dll", SYM_GET_ADDR_INFO_EX_W),
            ("WS2_32.dll", SYM_GET_ADDR_INFO_EX_OVERLAPPED_RESULT),
            ("MSVCP140.dll", SYM_LOCINFO_GETLCONV),
            ("MSVCP140.dll", SYM_WSB_GNDEC),
            ("MSVCP140.dll", SYM_WSB_GNINC),
            ("MSVCP140.dll", SYM_WSB_EBACK),
            ("MSVCP140.dll", SYM_WSB_EGPTR),
            ("MSVCP140.dll", SYM_WSB_EPPTR),
            ("MSVCP140.dll", SYM_WSB_GPTR),
            ("MSVCP140.dll", SYM_WSB_PPTR),
            ("MSVCP140.dll", SYM_WIOS_RDBUF),
            ("MSVCP140.dll", SYM_WSB_SETG),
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
        assert_eq!(lookup_export(OLE32_DLL, "DoesNotExist"), None);
    }

    #[test]
    fn str_r_str_iw_ole_run_timer_and_wexecvp_behave_cleanly() {
        unsafe {
            let src: Vec<u16> = "Godot_Foo_foo_bar\0".encode_utf16().collect();
            let needle: Vec<u16> = "FOO\0".encode_utf16().collect();
            let found = hle_str_r_str_iw(src.as_ptr(), ptr::null(), needle.as_ptr());
            assert_eq!(found, src.as_ptr().add(10));

            let bounded = hle_str_r_str_iw(src.as_ptr(), src.as_ptr().add(9), needle.as_ptr());
            assert_eq!(bounded, src.as_ptr().add(6));

            let missing: Vec<u16> = "zzz\0".encode_utf16().collect();
            assert!(hle_str_r_str_iw(src.as_ptr(), ptr::null(), missing.as_ptr()).is_null());

            assert_eq!(hle_ole_run(ptr::null_mut()), E_INVALIDARG);
            let mut dummy = 0u64;
            assert_eq!(hle_ole_run((&mut dummy as *mut u64).cast::<c_void>()), S_OK);

            let mut res = 0u32;
            assert_eq!(
                hle_nt_set_timer_resolution(1000, 1, &mut res),
                NTSTATUS_SUCCESS
            );
            assert_eq!(res, MIN_TIMER_RES_100NS);
            assert_eq!(
                hle_nt_set_timer_resolution(500_000, 0, &mut res),
                NTSTATUS_SUCCESS
            );
            assert_eq!(res, MIN_TIMER_RES_100NS);

            assert_eq!(
                hle_c_specific_handler_noexcept(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                EXCEPTION_CONTINUE_SEARCH
            );

            assert_eq!(hle_wexecvp(ptr::null(), ptr::null()), -1);

            let mut fips = 1u8;
            assert_eq!(
                hle_bcrypt_get_fips_algorithm_mode(ptr::null_mut()),
                NTSTATUS_INVALID_PARAMETER
            );
            assert_eq!(
                hle_bcrypt_get_fips_algorithm_mode(&mut fips),
                NTSTATUS_SUCCESS
            );
            assert_eq!(fips, 0);

            hle_free_addr_info_ex_w(ptr::null_mut());
            let mut ai_res = 1usize as *mut c_void;
            assert_eq!(
                hle_get_addr_info_ex_w(
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    &mut ai_res,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                ),
                WSAHOST_NOT_FOUND
            );
            assert!(ai_res.is_null());
            assert_eq!(
                hle_get_addr_info_ex_overlapped_result(ptr::null_mut()),
                WSA_INVALID_PARAMETER
            );

            let mut mod_info = [0u8; 1128];
            ptr::write_unaligned(mod_info.as_mut_ptr().cast::<u32>(), 1124u32);
            assert_eq!(
                hle_sym_get_module_info_w64(
                    ptr::null_mut(),
                    0x1000_0000,
                    mod_info.as_mut_ptr().cast::<c_void>(),
                ),
                0
            );
        }
    }

    #[test]
    fn wide_streambuf_ios_rdbuf_and_lconv_honor_msvc_layout() {
        unsafe {
            let lconv = hle_locinfo_getlconv(ptr::null()).cast::<MsvcLconv>();
            assert!(!lconv.is_null());
            assert_eq!(*(*lconv).decimal_point, b'.');
            assert_eq!(*(*lconv).w_decimal_point, b'.' as u16);
            assert_eq!((*lconv).frac_digits, i8::MAX);
            assert_eq!(std::mem::size_of::<MsvcLconv>(), 0x98);

            let mut data: [u16; 4] = [b'A' as u16, b'B' as u16, b'C' as u16, b'D' as u16];
            let mut gfirst: *mut u16 = ptr::null_mut();
            let mut gnext: *mut u16 = ptr::null_mut();
            let mut gcount: i32 = 0;
            let mut pnext: *mut u16 = data.as_mut_ptr();
            let mut pcount: i32 = 2;

            let mut sb = [0u8; 0x60];
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x18).cast::<*mut *mut u16>(),
                &mut gfirst,
            );
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x38).cast::<*mut *mut u16>(),
                &mut gnext,
            );
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x40).cast::<*mut *mut u16>(),
                &mut pnext,
            );
            ptr::write_unaligned(sb.as_mut_ptr().add(0x50).cast::<*mut i32>(), &mut gcount);
            ptr::write_unaligned(sb.as_mut_ptr().add(0x58).cast::<*mut i32>(), &mut pcount);
            let sb_ptr = sb.as_mut_ptr().cast::<c_void>();

            hle_wsb_setg(
                sb_ptr,
                data.as_mut_ptr(),
                data.as_mut_ptr().add(1),
                data.as_mut_ptr().add(4),
            );
            assert_eq!(hle_wsb_eback(sb_ptr), data.as_mut_ptr());
            assert_eq!(hle_wsb_gptr(sb_ptr), data.as_mut_ptr().add(1));
            assert_eq!(hle_wsb_egptr(sb_ptr), data.as_mut_ptr().add(4));
            assert_eq!(gcount, 3);

            assert_eq!(hle_wsb_gninc(sb_ptr), data.as_mut_ptr().add(1));
            assert_eq!(hle_wsb_gptr(sb_ptr), data.as_mut_ptr().add(2));
            assert_eq!(gcount, 2);

            assert_eq!(hle_wsb_gndec(sb_ptr), data.as_mut_ptr().add(1));
            assert_eq!(gcount, 3);

            assert_eq!(hle_wsb_pptr(sb_ptr), data.as_mut_ptr());
            assert_eq!(hle_wsb_epptr(sb_ptr), data.as_mut_ptr().add(2));

            let mut ios = [0u8; 0x60];
            ptr::write_unaligned(
                ios.as_mut_ptr()
                    .add(BASIC_IOS_RDBUF_OFFSET)
                    .cast::<*mut c_void>(),
                sb_ptr,
            );
            assert_eq!(hle_wios_rdbuf(ios.as_ptr().cast::<c_void>()), sb_ptr);
        }
    }
}
