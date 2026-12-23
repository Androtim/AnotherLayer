//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch9`) closing
//! the 40 missing Win32 / console / locale / network / setup / RPC / spooler
//! imports surfaced by official prebuilt Win64 Far Manager (`Far.exe` 3.0, BSD-3):
//! - `advapi32.dll`: `DecryptFileW`, `EncryptFileW`, `PrivilegeCheck`
//! - `kernel32.dll` / `kernelbase.dll`: `AddConsoleAliasW`, `GetConsoleAliasW`,
//!   `GetConsoleAliasesLengthW`, `GetConsoleAliasesW`,
//!   `GetConsoleAliasExesLengthW`, `GetConsoleAliasExesW`,
//!   `GetConsoleDisplayMode`, `GetConsoleFontSize`, `EnumSystemCodePagesW`,
//!   `GetCalendarInfoW`, `GetNumberFormatW`
//! - `mpr.dll`: `WNetOpenEnumW`, `WNetEnumResourceW`, `WNetCloseEnum`,
//!   `WNetGetUniversalNameW`
//! - `netapi32.dll`: `NetServerGetInfo`
//! - `ole32.dll`: `CreateFileMoniker`
//! - `rpcrt4.dll`: `UuidHash`
//! - `setupapi.dll`: `CM_Get_Child`, `CM_Get_Device_Interface_List_SizeW`,
//!   `CM_Get_Device_Interface_ListW`, `CM_Get_DevNode_Status`, `CM_Get_Sibling`,
//!   `CM_Locate_DevNodeW`, `CM_Request_Device_EjectW` (delegating to existing
//!   `cfgmgr32.dll` implementations in `gui_apps_batch4/6/7/8`)
//! - `user32.dll`: `CharLowerBuffA`, `CharUpperBuffA`, `CharToOemBuffA`,
//!   `GetLastActivePopup`, `IsCharAlphaA`, `IsCharAlphaW`, `IsCharLowerA`,
//!   `IsCharUpperA`
//! - `winspool.drv.dll`: `#203` (forwarding to `GetDefaultPrinterW`),
//!   `StartDocPrinterW`, `WritePrinter`, `EndDocPrinter`
//!
//! Built strictly from public Microsoft Win32 SDK specifications with zero
//! external crates and zero host sandbox escapes.

use super::{
    default_os_ext, read_wstr_bounded, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, E_NOTIMPL,
};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Mutex, OnceLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MPR_DLL: &str = "mpr.dll";
const NETAPI32_DLL: &str = "netapi32.dll";
const OLE32_DLL: &str = "ole32.dll";
const RPCRT4_DLL: &str = "rpcrt4.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const USER32_DLL: &str = "user32.dll";
const WINSPOOL_DRV_DLL: &str = "winspool.drv.dll";
const CFGMGR32_DLL: &str = "cfgmgr32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_WSTRING_SCAN: usize = 4096;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_NOT_CONNECTED: u32 = 2250;
const RPC_S_OK: u32 = 0;

const PLATFORM_ID_NT: u32 = 500;
const SV_TYPE_WORKSTATION: u32 = 0x0000_0001;
const SANDBOX_SERVER_NAME: &str = "ANOTHERLAYER";
const SANDBOX_COMMENT: &str = "AnotherLayer Sandbox";

const CAL_RETURN_NUMBER: u32 = 0x2000_0000;
const CAL_ICALINTVALUE: u32 = 0x0000_0001;
const CAL_SCALNAME: u32 = 0x0000_0002;
const CAL_IYEAROFFSETRANGE: u32 = 0x0000_0003;
const CAL_SERASTRING: u32 = 0x0000_0004;
const CAL_SSHORTDATE: u32 = 0x0000_0005;
const CAL_SLONGDATE: u32 = 0x0000_0006;
const CAL_SDAYNAME1: u32 = 0x0000_0007;
const CAL_SDAYNAME7: u32 = 0x0000_000D;
const CAL_SABBREVDAYNAME1: u32 = 0x0000_000E;
const CAL_SABBREVDAYNAME7: u32 = 0x0000_0014;
const CAL_SMONTHNAME1: u32 = 0x0000_0015;
const CAL_SMONTHNAME12: u32 = 0x0000_0020;
const CAL_SABBREVMONTHNAME1: u32 = 0x0000_0021;
const CAL_SABBREVMONTHNAME12: u32 = 0x0000_002C;
const CAL_SYEARMONTH: u32 = 0x0000_002F;
const CAL_ITWODIGITYEARMAX: u32 = 0x0000_0030;
const CAL_NOUSEROVERRIDE: u32 = 0x8000_0000;
const CAL_SMONTHNAME13: u32 = 0x0000_100E;
const CAL_SABBREVMONTHNAME13: u32 = 0x0000_100F;

const STANDARD_CODE_PAGES: &[&str] = &[
    "65001", "1252", "1251", "1250", "437", "850", "866", "1200", "1201",
];

const DAY_NAMES: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const DAY_ABBREVS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const MONTH_ABBREVS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

#[cfg(target_arch = "x86_64")]
macro_rules! hcb9_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch9`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb9_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch9`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type EnumCodePagesProc = unsafe extern "win64" fn(*mut u16) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type EnumCodePagesProc = unsafe extern "system" fn(*mut u16) -> i32;

#[repr(C)]
struct NumberFmtW {
    num_digits: u32,
    leading_zero: u32,
    grouping: u32,
    lp_decimal_sep: *const u16,
    lp_thousand_sep: *const u16,
    negative_order: u32,
}

#[repr(C)]
struct ServerInfo100 {
    sv100_platform_id: u32,
    _pad: u32,
    sv100_name: *mut u16,
}

#[repr(C)]
struct ServerInfo101 {
    sv101_platform_id: u32,
    _pad0: u32,
    sv101_name: *mut u16,
    sv101_version_major: u32,
    sv101_version_minor: u32,
    sv101_type: u32,
    _pad1: u32,
    sv101_comment: *mut u16,
}

#[derive(Default)]
struct Batch9State {
    aliases: BTreeMap<String, BTreeMap<String, String>>,
    next_wnet_handle: usize,
    wnet_handles: BTreeSet<usize>,
}

fn batch9_state() -> &'static Mutex<Batch9State> {
    static STATE: OnceLock<Mutex<Batch9State>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(Batch9State {
            aliases: BTreeMap::new(),
            next_wnet_handle: 0x0002_A001,
            wnet_handles: BTreeSet::new(),
        })
    })
}

fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

#[inline]
fn is_plausible_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_plausible_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_wstr_opt(p: *const u16) -> Option<String> {
    if !is_plausible_ptr(p) {
        return None;
    }
    // SAFETY: Caller verified pointer is non-null and plausible; bounded scan caps reads.
    unsafe { read_wstr_bounded(p, MAX_WSTRING_SCAN) }
}

unsafe fn write_wstr_buf(buf: *mut u16, cch_buf: i32, text: &str) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
    let needed = units.len() as i32;
    if cch_buf == 0 {
        return needed;
    }
    if !is_plausible_mut_ptr(buf) || cch_buf < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `buf` is plausible and caller reports at least `needed` UTF-16 code units.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
    }
    needed
}

fn format_number_string(
    raw: &str,
    num_digits: u32,
    leading_zero: bool,
    grouping: u32,
    decimal_sep: &str,
    thousand_sep: &str,
    negative_order: u32,
) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (negative, rest) = if let Some(s) = trimmed.strip_prefix('-') {
        (true, s)
    } else if let Some(s) = trimmed.strip_prefix('+') {
        (false, s)
    } else {
        (false, trimmed)
    };
    let (int_raw, frac_raw) = match rest.split_once('.') {
        Some((i, f)) => (i, f),
        None => (rest, ""),
    };
    if !int_raw.bytes().all(|b| b.is_ascii_digit())
        || !frac_raw.bytes().all(|b| b.is_ascii_digit())
        || (int_raw.is_empty() && frac_raw.is_empty())
    {
        return None;
    }
    let stripped = int_raw.trim_start_matches('0');
    let int_digits = if stripped.is_empty() {
        if leading_zero {
            "0"
        } else {
            ""
        }
    } else {
        stripped
    };

    let grouped_int = if grouping > 0 && !int_digits.is_empty() && !thousand_sep.is_empty() {
        let g = grouping as usize;
        let bytes = int_digits.as_bytes();
        let mut rev_parts: Vec<&str> = Vec::new();
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(g);
            if let Ok(seg) = std::str::from_utf8(&bytes[start..end]) {
                rev_parts.push(seg);
            }
            end = start;
        }
        rev_parts.reverse();
        rev_parts.join(thousand_sep)
    } else {
        int_digits.to_owned()
    };

    let mut body = grouped_int;
    if num_digits > 0 {
        let want = (num_digits as usize).min(32);
        let mut frac = String::with_capacity(want);
        for (i, ch) in frac_raw.chars().enumerate() {
            if i >= want {
                break;
            }
            frac.push(ch);
        }
        while frac.len() < want {
            frac.push('0');
        }
        body.push_str(decimal_sep);
        body.push_str(&frac);
    } else if body.is_empty() {
        body.push('0');
    }

    if negative {
        let formatted = match negative_order {
            0 => format!("({body})"),
            2 => format!("- {body}"),
            3 => format!("{body}-"),
            4 => format!("{body} -"),
            _ => format!("-{body}"),
        };
        Some(formatted)
    } else {
        Some(body)
    }
}

// ---------------------------------------------------------------------------
// advapi32.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_decrypt_file_w(lp_file_name: *const u16, dw_reserved: u32) -> i32 {
    if !is_plausible_ptr(lp_file_name) || dw_reserved != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb9_abi_fn!(hle_encrypt_file_w(lp_file_name: *const u16) -> i32 {
    if !is_plausible_ptr(lp_file_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb9_abi_fn!(hle_privilege_check(
    client_token: *mut c_void,
    required_privileges: *mut u32,
    pf_result: *mut i32,
) -> i32 {
    if client_token.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_plausible_mut_ptr(required_privileges) || !is_plausible_mut_ptr(pf_result) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Pointers validated plausible for PRIVILEGE_SET header (PrivilegeCount at offset 0).
    let priv_count = unsafe { ptr::read_unaligned(required_privileges) };
    // Sandbox token holds no elevated privileges; empty set trivially passes.
    unsafe {
        ptr::write_unaligned(pf_result, i32::from(priv_count == 0));
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---------------------------------------------------------------------------
// kernel32.dll / kernelbase.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_add_console_alias_w(
    source: *const u16,
    target: *const u16,
    exe_name: *const u16,
) -> i32 {
    // SAFETY: Bounded UTF-16 reads on validated pointers.
    let (Some(src), Some(exe)) = (unsafe { read_wstr_opt(source) }, unsafe { read_wstr_opt(exe_name) })
    else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if src.is_empty() || exe.is_empty() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let exe_key = exe.to_ascii_lowercase();
    let mut state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if target.is_null() {
        if let Some(map) = state.aliases.get_mut(&exe_key) {
            map.remove(&src);
            if map.is_empty() {
                state.aliases.remove(&exe_key);
            }
        }
    } else if let Some(tgt) = unsafe { read_wstr_opt(target) } {
        state.aliases.entry(exe_key).or_default().insert(src, tgt);
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb9_abi_fn!(hle_get_console_alias_w(
    source: *const u16,
    target_buffer: *mut u16,
    target_buffer_length: u32,
    exe_name: *const u16,
) -> u32 {
    // SAFETY: Bounded UTF-16 reads on validated pointers.
    let (Some(src), Some(exe)) = (unsafe { read_wstr_opt(source) }, unsafe { read_wstr_opt(exe_name) })
    else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let exe_key = exe.to_ascii_lowercase();
    let state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(tgt) = state.aliases.get(&exe_key).and_then(|m| m.get(&src)) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = tgt.encode_utf16().chain(Some(0)).collect();
    let bytes_needed = units.len().saturating_mul(2);
    if !is_plausible_mut_ptr(target_buffer) || (target_buffer_length as usize) < bytes_needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `target_buffer` has room for `bytes_needed` bytes.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), target_buffer, units.len());
    }
    set_last_error(ERROR_SUCCESS);
    bytes_needed as u32
});

hcb9_abi_fn!(hle_get_console_aliases_length_w(exe_name: *const u16) -> u32 {
    // SAFETY: Bounded UTF-16 read on validated pointer.
    let Some(exe) = (unsafe { read_wstr_opt(exe_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let exe_key = exe.to_ascii_lowercase();
    let state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(map) = state.aliases.get(&exe_key) else {
        return 0;
    };
    let mut total_units = 0usize;
    for (k, v) in map {
        total_units = total_units.saturating_add(k.encode_utf16().count() + 1 + v.encode_utf16().count() + 1);
    }
    (total_units.saturating_mul(2)) as u32
});

hcb9_abi_fn!(hle_get_console_aliases_w(
    alias_buffer: *mut u16,
    alias_buffer_length: u32,
    exe_name: *const u16,
) -> u32 {
    // SAFETY: Bounded UTF-16 read on validated pointer.
    let Some(exe) = (unsafe { read_wstr_opt(exe_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let exe_key = exe.to_ascii_lowercase();
    let state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(map) = state.aliases.get(&exe_key) else {
        return 0;
    };
    let mut units: Vec<u16> = Vec::new();
    for (k, v) in map {
        units.extend(k.encode_utf16());
        units.push(u16::from(b'='));
        units.extend(v.encode_utf16());
        units.push(0);
    }
    let bytes_needed = units.len().saturating_mul(2);
    if !is_plausible_mut_ptr(alias_buffer) || (alias_buffer_length as usize) < bytes_needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `alias_buffer` has room for `bytes_needed` bytes.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), alias_buffer, units.len());
    }
    set_last_error(ERROR_SUCCESS);
    bytes_needed as u32
});

hcb9_abi_fn!(hle_get_console_alias_exes_length_w() -> u32 {
    let state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut total_units = 0usize;
    for k in state.aliases.keys() {
        total_units = total_units.saturating_add(k.encode_utf16().count() + 1);
    }
    (total_units.saturating_mul(2)) as u32
});

hcb9_abi_fn!(hle_get_console_alias_exes_w(
    exe_name_buffer: *mut u16,
    exe_name_buffer_length: u32,
) -> u32 {
    let state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut units: Vec<u16> = Vec::new();
    for k in state.aliases.keys() {
        units.extend(k.encode_utf16());
        units.push(0);
    }
    let bytes_needed = units.len().saturating_mul(2);
    if bytes_needed == 0 {
        return 0;
    }
    if !is_plausible_mut_ptr(exe_name_buffer) || (exe_name_buffer_length as usize) < bytes_needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `exe_name_buffer` has room for `bytes_needed` bytes.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), exe_name_buffer, units.len());
    }
    set_last_error(ERROR_SUCCESS);
    bytes_needed as u32
});

hcb9_abi_fn!(hle_get_console_display_mode(lp_mode_flags: *mut u32) -> i32 {
    if !is_plausible_mut_ptr(lp_mode_flags) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller passed a valid writable `u32` pointer.
    unsafe {
        ptr::write_unaligned(lp_mode_flags, 0);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb9_abi_fn!(hle_get_console_font_size(h_console_output: *mut c_void, n_font: u32) -> u32 {
    if h_console_output.is_null() || n_font != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Packed COORD { X: 8, Y: 16 } in low/high 16-bit lanes.
    (16u32 << 16) | 8u32
});

hcb9_abi_fn!(hle_enum_system_code_pages_w(lp_code_page_enum_proc: *const c_void, _dw_flags: u32) -> i32 {
    if !is_plausible_ptr(lp_code_page_enum_proc) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller passed a valid Win64 callback conforming to `CODEPAGE_ENUMPROCW`.
    let cb: EnumCodePagesProc = unsafe { std::mem::transmute(lp_code_page_enum_proc) };
    for cp in STANDARD_CODE_PAGES {
        let mut buf: Vec<u16> = cp.encode_utf16().chain(Some(0)).collect();
        // SAFETY: `buf` is live and NUL-terminated for the duration of the callback.
        let cont = unsafe { cb(buf.as_mut_ptr()) };
        if cont == 0 {
            break;
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb9_abi_fn!(hle_get_calendar_info_w(
    _locale: u32,
    _calendar: u32,
    cal_type: u32,
    lp_cal_data: *mut u16,
    cch_data: i32,
    lp_value: *mut u32,
) -> i32 {
    let return_number = (cal_type & CAL_RETURN_NUMBER) != 0;
    let base_type = cal_type & !(CAL_RETURN_NUMBER | CAL_NOUSEROVERRIDE);
    if return_number {
        let val = match base_type {
            CAL_ICALINTVALUE => 1u32,
            CAL_IYEAROFFSETRANGE => 0u32,
            CAL_ITWODIGITYEARMAX => 2029u32,
            _ => {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };
        if !is_plausible_mut_ptr(lp_value) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Caller passed a valid writable `u32` pointer.
        unsafe {
            ptr::write_unaligned(lp_value, val);
        }
        set_last_error(ERROR_SUCCESS);
        return 2;
    }

    let text: &str = match base_type {
        CAL_ICALINTVALUE => "1",
        CAL_SCALNAME => "Gregorian Calendar",
        CAL_SERASTRING => "A.D.",
        CAL_SSHORTDATE => "yyyy-MM-dd",
        CAL_SLONGDATE => "dddd, MMMM d, yyyy",
        CAL_SYEARMONTH => "MMMM yyyy",
        CAL_ITWODIGITYEARMAX => "2029",
        t if (CAL_SDAYNAME1..=CAL_SDAYNAME7).contains(&t) => {
            DAY_NAMES[(t - CAL_SDAYNAME1) as usize]
        }
        t if (CAL_SABBREVDAYNAME1..=CAL_SABBREVDAYNAME7).contains(&t) => {
            DAY_ABBREVS[(t - CAL_SABBREVDAYNAME1) as usize]
        }
        t if (CAL_SMONTHNAME1..=CAL_SMONTHNAME12).contains(&t) => {
            MONTH_NAMES[(t - CAL_SMONTHNAME1) as usize]
        }
        t if (CAL_SABBREVMONTHNAME1..=CAL_SABBREVMONTHNAME12).contains(&t) => {
            MONTH_ABBREVS[(t - CAL_SABBREVMONTHNAME1) as usize]
        }
        CAL_SMONTHNAME13 | CAL_SABBREVMONTHNAME13 => "",
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };
    set_last_error(ERROR_SUCCESS);
    // SAFETY: `write_wstr_buf` validates `lp_cal_data` and `cch_data`.
    unsafe { write_wstr_buf(lp_cal_data, cch_data, text) }
});

hcb9_abi_fn!(hle_get_number_format_w(
    _locale: u32,
    _dw_flags: u32,
    lp_value: *const u16,
    lp_format: *const NumberFmtW,
    lp_number_str: *mut u16,
    cch_number: i32,
) -> i32 {
    // SAFETY: Bounded UTF-16 read on validated pointer.
    let Some(raw) = (unsafe { read_wstr_opt(lp_value) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let (num_digits, leading_zero, grouping, dec_sep, tho_sep, neg_order) =
        if is_plausible_ptr(lp_format) {
            // SAFETY: Caller passed a plausible `NUMBERFMTW` pointer.
            let fmt = unsafe { ptr::read_unaligned(lp_format) };
            let dec = unsafe { read_wstr_opt(fmt.lp_decimal_sep) }.unwrap_or_else(|| ".".to_owned());
            let tho =
                unsafe { read_wstr_opt(fmt.lp_thousand_sep) }.unwrap_or_else(|| ",".to_owned());
            (
                fmt.num_digits,
                fmt.leading_zero != 0,
                fmt.grouping,
                dec,
                tho,
                fmt.negative_order,
            )
        } else {
            (2u32, true, 3u32, ".".to_owned(), ",".to_owned(), 1u32)
        };
    let Some(formatted) = format_number_string(
        &raw,
        num_digits,
        leading_zero,
        grouping,
        &dec_sep,
        &tho_sep,
        neg_order,
    ) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    set_last_error(ERROR_SUCCESS);
    // SAFETY: `write_wstr_buf` validates `lp_number_str` and `cch_number`.
    unsafe { write_wstr_buf(lp_number_str, cch_number, &formatted) }
});

// ---------------------------------------------------------------------------
// mpr.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_wnet_open_enum_w(
    _dw_scope: u32,
    _dw_type: u32,
    _dw_usage: u32,
    _lp_net_resource: *const c_void,
    lph_enum: *mut *mut c_void,
) -> u32 {
    if !is_plausible_mut_ptr(lph_enum) {
        return ERROR_INVALID_PARAMETER;
    }
    let mut state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let h = state.next_wnet_handle;
    state.next_wnet_handle = state.next_wnet_handle.wrapping_add(1).max(0x0002_A001);
    state.wnet_handles.insert(h);
    // SAFETY: Caller passed a valid writable handle slot.
    unsafe {
        ptr::write_unaligned(lph_enum, h as *mut c_void);
    }
    ERROR_SUCCESS
});

hcb9_abi_fn!(hle_wnet_enum_resource_w(
    h_enum: *mut c_void,
    lpc_count: *mut u32,
    _lp_buffer: *mut c_void,
    lp_buffer_size: *mut u32,
) -> u32 {
    if !is_plausible_mut_ptr(lpc_count) || !is_plausible_mut_ptr(lp_buffer_size) {
        return ERROR_INVALID_PARAMETER;
    }
    let state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !state.wnet_handles.contains(&(h_enum as usize)) {
        return ERROR_INVALID_HANDLE;
    }
    // SAFETY: Validated writable count pointer.
    unsafe {
        ptr::write_unaligned(lpc_count, 0);
    }
    ERROR_NO_MORE_ITEMS
});

hcb9_abi_fn!(hle_wnet_close_enum(h_enum: *mut c_void) -> u32 {
    let mut state = batch9_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if state.wnet_handles.remove(&(h_enum as usize)) {
        ERROR_SUCCESS
    } else {
        ERROR_INVALID_HANDLE
    }
});

hcb9_abi_fn!(hle_wnet_get_universal_name_w(
    lp_local_path: *const u16,
    _dw_info_level: u32,
    _lp_buffer: *mut c_void,
    lp_buffer_size: *mut u32,
) -> u32 {
    if !is_plausible_ptr(lp_local_path) || !is_plausible_mut_ptr(lp_buffer_size) {
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_NOT_CONNECTED
});

// ---------------------------------------------------------------------------
// netapi32.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_net_server_get_info(
    _servername: *const u16,
    level: u32,
    bufptr: *mut *mut u8,
) -> u32 {
    if !is_plausible_mut_ptr(bufptr) {
        return ERROR_INVALID_PARAMETER;
    }
    if level != 100 && level != 101 {
        return ERROR_NOT_SUPPORTED;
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
    let alloc_fn: NetAllocFn = unsafe { std::mem::transmute(alloc_fn_addr as usize) };

    let name_u16: Vec<u16> = SANDBOX_SERVER_NAME.encode_utf16().chain(Some(0)).collect();
    let comment_u16: Vec<u16> = SANDBOX_COMMENT.encode_utf16().chain(Some(0)).collect();
    let header_size = if level == 100 {
        std::mem::size_of::<ServerInfo100>()
    } else {
        std::mem::size_of::<ServerInfo101>()
    };
    let name_offset = header_size;
    let comment_offset = name_offset + name_u16.len() * 2;
    let total_bytes = if level == 100 {
        comment_offset
    } else {
        comment_offset + comment_u16.len() * 2
    };

    let mut raw: *mut c_void = ptr::null_mut();
    // SAFETY: Calls tracked `NetApiBufferAllocate` so `NetApiBufferFree` frees cleanly.
    let rc = unsafe { alloc_fn(total_bytes as u32, &mut raw) };
    if rc != ERROR_SUCCESS || raw.is_null() {
        return rc;
    }
    let base = raw.cast::<u8>();
    // SAFETY: `base` points to `total_bytes` zeroed writable bytes.
    unsafe {
        let name_dst = base.add(name_offset).cast::<u16>();
        ptr::copy_nonoverlapping(name_u16.as_ptr(), name_dst, name_u16.len());
        if level == 100 {
            let info = ServerInfo100 {
                sv100_platform_id: PLATFORM_ID_NT,
                _pad: 0,
                sv100_name: name_dst,
            };
            ptr::write_unaligned(base.cast::<ServerInfo100>(), info);
        } else {
            let comment_dst = base.add(comment_offset).cast::<u16>();
            ptr::copy_nonoverlapping(comment_u16.as_ptr(), comment_dst, comment_u16.len());
            let info = ServerInfo101 {
                sv101_platform_id: PLATFORM_ID_NT,
                _pad0: 0,
                sv101_name: name_dst,
                sv101_version_major: 10,
                sv101_version_minor: 0,
                sv101_type: SV_TYPE_WORKSTATION,
                _pad1: 0,
                sv101_comment: comment_dst,
            };
            ptr::write_unaligned(base.cast::<ServerInfo101>(), info);
        }
        ptr::write_unaligned(bufptr, base);
    }
    ERROR_SUCCESS
});

// ---------------------------------------------------------------------------
// ole32.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_create_file_moniker(lpsz_path_name: *const u16, ppmk: *mut *mut c_void) -> i32 {
    if !is_plausible_mut_ptr(ppmk) {
        return E_NOTIMPL;
    }
    // SAFETY: Caller passed a valid writable output pointer.
    unsafe {
        ptr::write_unaligned(ppmk, ptr::null_mut());
    }
    let _ = lpsz_path_name;
    E_NOTIMPL
});

// ---------------------------------------------------------------------------
// rpcrt4.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_uuid_hash(uuid: *const u8, status: *mut u32) -> u16 {
    if is_plausible_mut_ptr(status) {
        // SAFETY: Caller passed a valid writable `RPC_STATUS` pointer.
        unsafe {
            ptr::write_unaligned(status, RPC_S_OK);
        }
    }
    if !is_plausible_ptr(uuid) {
        return 0;
    }
    // Standard 16-bit XOR fold over the 8 half-words of a UUID.
    let mut hash = 0u16;
    for i in 0..8 {
        // SAFETY: Caller passed a plausible 16-byte `UUID*`.
        let word = unsafe { ptr::read_unaligned(uuid.add(i * 2).cast::<u16>()) };
        hash ^= word;
    }
    hash
});

// ---------------------------------------------------------------------------
// user32.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_char_lower_buff_a(lpsz: *mut u8, cch_length: u32) -> u32 {
    if !is_plausible_mut_ptr(lpsz) || cch_length == 0 {
        return 0;
    }
    for i in 0..cch_length as usize {
        // SAFETY: Caller guarantees `lpsz` is writable for `cch_length` bytes.
        unsafe {
            let p = lpsz.add(i);
            let b = ptr::read(p);
            ptr::write(p, b.to_ascii_lowercase());
        }
    }
    cch_length
});

hcb9_abi_fn!(hle_char_upper_buff_a(lpsz: *mut u8, cch_length: u32) -> u32 {
    if !is_plausible_mut_ptr(lpsz) || cch_length == 0 {
        return 0;
    }
    for i in 0..cch_length as usize {
        // SAFETY: Caller guarantees `lpsz` is writable for `cch_length` bytes.
        unsafe {
            let p = lpsz.add(i);
            let b = ptr::read(p);
            ptr::write(p, b.to_ascii_uppercase());
        }
    }
    cch_length
});

hcb9_abi_fn!(hle_char_to_oem_buff_a(
    lpsz_src: *const u8,
    lpsz_dst: *mut u8,
    cch_dst_length: u32,
) -> i32 {
    if !is_plausible_ptr(lpsz_src) || !is_plausible_mut_ptr(lpsz_dst) {
        return 0;
    }
    // SAFETY: Caller guarantees valid source/destination buffers of `cch_dst_length` bytes.
    unsafe {
        ptr::copy(lpsz_src, lpsz_dst, cch_dst_length as usize);
    }
    1
});

hcb9_abi_fn!(hle_get_last_active_popup(h_wnd: *mut c_void) -> *mut c_void {
    h_wnd
});

hcb9_abi_fn!(hle_is_char_alpha_a(ch: u8) -> i32 {
    i32::from(ch.is_ascii_alphabetic())
});

hcb9_abi_fn!(hle_is_char_alpha_w(ch: u16) -> i32 {
    i32::from(char::from_u32(u32::from(ch)).is_some_and(char::is_alphabetic))
});

hcb9_abi_fn!(hle_is_char_lower_a(ch: u8) -> i32 {
    i32::from(ch.is_ascii_lowercase())
});

hcb9_abi_fn!(hle_is_char_upper_a(ch: u8) -> i32 {
    i32::from(ch.is_ascii_uppercase())
});

// ---------------------------------------------------------------------------
// winspool.drv.dll
// ---------------------------------------------------------------------------

hcb9_abi_fn!(hle_start_doc_printer_w(
    h_printer: *mut c_void,
    level: u32,
    p_doc_info: *const c_void,
) -> u32 {
    if h_printer.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if level != 1 || !is_plausible_ptr(p_doc_info) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb9_abi_fn!(hle_write_printer(
    h_printer: *mut c_void,
    _p_buf: *const c_void,
    _cb_buf: u32,
    pc_written: *mut u32,
) -> i32 {
    if is_plausible_mut_ptr(pc_written) {
        // SAFETY: Validated writable output pointer.
        unsafe {
            ptr::write_unaligned(pc_written, 0);
        }
    }
    if h_printer.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb9_abi_fn!(hle_end_doc_printer(h_printer: *mut c_void) -> i32 {
    if h_printer.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Classifies Win64 HLE exports provided by `human_cpp_batch9`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves a Win64 ABI export address (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match canonical.as_str() {
        ADVAPI32_DLL => match sym_name {
            "DecryptFileW" => hle_decrypt_file_w as *const () as usize,
            "EncryptFileW" => hle_encrypt_file_w as *const () as usize,
            "PrivilegeCheck" => hle_privilege_check as *const () as usize,
            _ => return None,
        },
        KERNEL32_DLL | KERNELBASE_DLL => match sym_name {
            "AddConsoleAliasW" => hle_add_console_alias_w as *const () as usize,
            "GetConsoleAliasW" => hle_get_console_alias_w as *const () as usize,
            "GetConsoleAliasesLengthW" => hle_get_console_aliases_length_w as *const () as usize,
            "GetConsoleAliasesW" => hle_get_console_aliases_w as *const () as usize,
            "GetConsoleAliasExesLengthW" => {
                hle_get_console_alias_exes_length_w as *const () as usize
            }
            "GetConsoleAliasExesW" => hle_get_console_alias_exes_w as *const () as usize,
            "GetConsoleDisplayMode" => hle_get_console_display_mode as *const () as usize,
            "GetConsoleFontSize" => hle_get_console_font_size as *const () as usize,
            "EnumSystemCodePagesW" => hle_enum_system_code_pages_w as *const () as usize,
            "GetCalendarInfoW" => hle_get_calendar_info_w as *const () as usize,
            "GetNumberFormatW" => hle_get_number_format_w as *const () as usize,
            _ => return None,
        },
        MPR_DLL => match sym_name {
            "WNetOpenEnumW" => hle_wnet_open_enum_w as *const () as usize,
            "WNetEnumResourceW" => hle_wnet_enum_resource_w as *const () as usize,
            "WNetCloseEnum" => hle_wnet_close_enum as *const () as usize,
            "WNetGetUniversalNameW" => hle_wnet_get_universal_name_w as *const () as usize,
            _ => return None,
        },
        NETAPI32_DLL => match sym_name {
            "NetServerGetInfo" => hle_net_server_get_info as *const () as usize,
            _ => return None,
        },
        OLE32_DLL => match sym_name {
            "CreateFileMoniker" => hle_create_file_moniker as *const () as usize,
            _ => return None,
        },
        RPCRT4_DLL => match sym_name {
            "UuidHash" => hle_uuid_hash as *const () as usize,
            _ => return None,
        },
        SETUPAPI_DLL => match sym_name {
            "CM_Get_Child" => {
                return super::gui_apps_batch6::lookup_export(CFGMGR32_DLL, "CM_Get_Child");
            }
            "CM_Get_Sibling" => {
                return super::gui_apps_batch6::lookup_export(CFGMGR32_DLL, "CM_Get_Sibling");
            }
            "CM_Get_Device_Interface_List_SizeW" => {
                return super::gui_apps_batch4::lookup_export(
                    CFGMGR32_DLL,
                    "CM_Get_Device_Interface_List_SizeW",
                );
            }
            "CM_Get_Device_Interface_ListW" => {
                return super::gui_apps_batch4::lookup_export(
                    CFGMGR32_DLL,
                    "CM_Get_Device_Interface_ListW",
                );
            }
            "CM_Locate_DevNodeW" => {
                return super::gui_apps_batch4::lookup_export(CFGMGR32_DLL, "CM_Locate_DevNodeW");
            }
            "CM_Get_DevNode_Status" => {
                return super::gui_apps_batch7::lookup_export(
                    CFGMGR32_DLL,
                    "CM_Get_DevNode_Status",
                );
            }
            "CM_Request_Device_EjectW" => {
                return super::gui_apps_batch8::lookup_export(
                    CFGMGR32_DLL,
                    "CM_Request_Device_EjectW",
                );
            }
            _ => return None,
        },
        USER32_DLL => match sym_name {
            "CharLowerBuffA" => hle_char_lower_buff_a as *const () as usize,
            "CharUpperBuffA" => hle_char_upper_buff_a as *const () as usize,
            "CharToOemBuffA" => hle_char_to_oem_buff_a as *const () as usize,
            "GetLastActivePopup" => hle_get_last_active_popup as *const () as usize,
            "IsCharAlphaA" => hle_is_char_alpha_a as *const () as usize,
            "IsCharAlphaW" => hle_is_char_alpha_w as *const () as usize,
            "IsCharLowerA" => hle_is_char_lower_a as *const () as usize,
            "IsCharUpperA" => hle_is_char_upper_a as *const () as usize,
            _ => return None,
        },
        WINSPOOL_DRV_DLL => match sym_name {
            "#203" => {
                return super::gui_apps_batch2::lookup_export(
                    WINSPOOL_DRV_DLL,
                    "GetDefaultPrinterW",
                );
            }
            "StartDocPrinterW" => hle_start_doc_printer_w as *const () as usize,
            "WritePrinter" => hle_write_printer as *const () as usize,
            "EndDocPrinter" => hle_end_doc_printer as *const () as usize,
            _ => return None,
        },
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lock_global_os_ext_for_test;

    #[test]
    fn all_40_far_imports_resolve_and_classify() {
        let syms = [
            (ADVAPI32_DLL, "DecryptFileW"),
            (ADVAPI32_DLL, "EncryptFileW"),
            (ADVAPI32_DLL, "PrivilegeCheck"),
            (KERNEL32_DLL, "AddConsoleAliasW"),
            (KERNEL32_DLL, "EnumSystemCodePagesW"),
            (KERNEL32_DLL, "GetCalendarInfoW"),
            (KERNEL32_DLL, "GetConsoleAliasesLengthW"),
            (KERNEL32_DLL, "GetConsoleAliasesW"),
            (KERNEL32_DLL, "GetConsoleAliasExesLengthW"),
            (KERNEL32_DLL, "GetConsoleAliasExesW"),
            (KERNEL32_DLL, "GetConsoleAliasW"),
            (KERNEL32_DLL, "GetConsoleDisplayMode"),
            (KERNEL32_DLL, "GetConsoleFontSize"),
            (KERNEL32_DLL, "GetNumberFormatW"),
            (MPR_DLL, "WNetCloseEnum"),
            (MPR_DLL, "WNetEnumResourceW"),
            (MPR_DLL, "WNetGetUniversalNameW"),
            (MPR_DLL, "WNetOpenEnumW"),
            (NETAPI32_DLL, "NetServerGetInfo"),
            (OLE32_DLL, "CreateFileMoniker"),
            (RPCRT4_DLL, "UuidHash"),
            (SETUPAPI_DLL, "CM_Get_Child"),
            (SETUPAPI_DLL, "CM_Get_Device_Interface_List_SizeW"),
            (SETUPAPI_DLL, "CM_Get_Device_Interface_ListW"),
            (SETUPAPI_DLL, "CM_Get_DevNode_Status"),
            (SETUPAPI_DLL, "CM_Get_Sibling"),
            (SETUPAPI_DLL, "CM_Locate_DevNodeW"),
            (SETUPAPI_DLL, "CM_Request_Device_EjectW"),
            (USER32_DLL, "CharLowerBuffA"),
            (USER32_DLL, "CharToOemBuffA"),
            (USER32_DLL, "CharUpperBuffA"),
            (USER32_DLL, "GetLastActivePopup"),
            (USER32_DLL, "IsCharAlphaA"),
            (USER32_DLL, "IsCharAlphaW"),
            (USER32_DLL, "IsCharLowerA"),
            (USER32_DLL, "IsCharUpperA"),
            (WINSPOOL_DRV_DLL, "#203"),
            (WINSPOOL_DRV_DLL, "EndDocPrinter"),
            (WINSPOOL_DRV_DLL, "StartDocPrinterW"),
            (WINSPOOL_DRV_DLL, "WritePrinter"),
        ];
        assert_eq!(syms.len(), 40);
        for (dll, sym) in syms {
            assert_eq!(
                super::super::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn console_aliases_roundtrip() {
        let _guard = lock_global_os_ext_for_test();
        let exe: Vec<u16> = "far748.exe".encode_utf16().chain(Some(0)).collect();
        let src: Vec<u16> = "ll".encode_utf16().chain(Some(0)).collect();
        let tgt: Vec<u16> = "dir /w".encode_utf16().chain(Some(0)).collect();
        let mut out = [0u16; 64];
        // SAFETY: All pointers reference valid stack buffers.
        unsafe {
            assert_eq!(
                hle_add_console_alias_w(src.as_ptr(), tgt.as_ptr(), exe.as_ptr()),
                1
            );
            let n = hle_get_console_alias_w(
                src.as_ptr(),
                out.as_mut_ptr(),
                (out.len() * 2) as u32,
                exe.as_ptr(),
            );
            assert!(n > 0);
            assert_eq!(
                read_wstr_bounded(out.as_ptr(), 64).as_deref(),
                Some("dir /w")
            );

            let len_all = hle_get_console_aliases_length_w(exe.as_ptr());
            assert!(len_all > 0);
            let written =
                hle_get_console_aliases_w(out.as_mut_ptr(), (out.len() * 2) as u32, exe.as_ptr());
            assert_eq!(written, len_all);
            assert_eq!(
                read_wstr_bounded(out.as_ptr(), 64).as_deref(),
                Some("ll=dir /w")
            );

            assert_eq!(
                hle_add_console_alias_w(src.as_ptr(), ptr::null(), exe.as_ptr()),
                1
            );
            assert_eq!(hle_get_console_aliases_length_w(exe.as_ptr()), 0);
        }
    }

    #[test]
    fn calendar_number_format_uuid_hash_char_and_wnet() {
        let _guard = lock_global_os_ext_for_test();
        let mut buf = [0u16; 64];
        let mut val = 0u32;
        let num_in: Vec<u16> = "-12345.678".encode_utf16().chain(Some(0)).collect();
        // SAFETY: Stack buffers sized generously for all outputs.
        unsafe {
            assert_eq!(
                hle_get_calendar_info_w(
                    0,
                    1,
                    CAL_RETURN_NUMBER | CAL_ITWODIGITYEARMAX,
                    ptr::null_mut(),
                    0,
                    &mut val
                ),
                2
            );
            assert_eq!(val, 2029);

            assert!(
                hle_get_calendar_info_w(
                    0,
                    1,
                    CAL_SMONTHNAME1,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                    ptr::null_mut()
                ) > 0
            );
            assert_eq!(
                read_wstr_bounded(buf.as_ptr(), 64).as_deref(),
                Some("January")
            );

            assert!(
                hle_get_number_format_w(
                    0,
                    0,
                    num_in.as_ptr(),
                    ptr::null(),
                    buf.as_mut_ptr(),
                    buf.len() as i32
                ) > 0
            );
            assert_eq!(
                read_wstr_bounded(buf.as_ptr(), 64).as_deref(),
                Some("-12,345.67")
            );

            let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            let mut st = 99u32;
            let h1 = hle_uuid_hash(uuid.as_ptr(), &mut st);
            assert_eq!(st, RPC_S_OK);
            assert_eq!(h1, hle_uuid_hash(uuid.as_ptr(), ptr::null_mut()));

            let mut txt = *b"Far30";
            assert_eq!(hle_char_upper_buff_a(txt.as_mut_ptr(), txt.len() as u32), 5);
            assert_eq!(&txt, b"FAR30");
            assert_eq!(hle_char_lower_buff_a(txt.as_mut_ptr(), txt.len() as u32), 5);
            assert_eq!(&txt, b"far30");

            assert_eq!(hle_is_char_alpha_a(b'Z'), 1);
            assert_eq!(hle_is_char_alpha_a(b'7'), 0);
            assert_eq!(hle_is_char_alpha_w(u16::from(b'a')), 1);
            assert_eq!(hle_is_char_lower_a(b'q'), 1);
            assert_eq!(hle_is_char_upper_a(b'Q'), 1);

            let mut henum: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_wnet_open_enum_w(0, 0, 0, ptr::null(), &mut henum),
                ERROR_SUCCESS
            );
            let mut count = 1u32;
            let mut sz = 0u32;
            assert_eq!(
                hle_wnet_enum_resource_w(henum, &mut count, ptr::null_mut(), &mut sz),
                ERROR_NO_MORE_ITEMS
            );
            assert_eq!(count, 0);
            assert_eq!(hle_wnet_close_enum(henum), ERROR_SUCCESS);
            assert_eq!(hle_wnet_close_enum(henum), ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn net_server_get_info_allocates_and_frees_cleanly() {
        let _guard = lock_global_os_ext_for_test();
        let before = default_os_ext().userenv_net_ext.tracked_net_buffer_count();
        let mut p: *mut u8 = ptr::null_mut();
        // SAFETY: Valid stack output pointer and tracked NetAPI buffer lifecycle.
        unsafe {
            assert_eq!(
                hle_net_server_get_info(ptr::null(), 101, &mut p),
                ERROR_SUCCESS
            );
            assert!(!p.is_null());
            let info = ptr::read_unaligned(p.cast::<ServerInfo101>());
            assert_eq!(info.sv101_platform_id, PLATFORM_ID_NT);
            assert_eq!(info.sv101_type, SV_TYPE_WORKSTATION);
            assert_eq!(
                read_wstr_bounded(info.sv101_name, 64).as_deref(),
                Some(SANDBOX_SERVER_NAME)
            );
            assert_eq!(
                default_os_ext()
                    .userenv_net_ext
                    .net_api_buffer_free(p.cast()),
                ERROR_SUCCESS
            );
            assert_eq!(
                default_os_ext().userenv_net_ext.tracked_net_buffer_count(),
                before
            );
        }
    }
}
