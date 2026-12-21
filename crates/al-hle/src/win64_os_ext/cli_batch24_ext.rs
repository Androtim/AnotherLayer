//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch24_ext`):
//! closes missing Win64 CRT, MSVCP140, kernel32, ntdll, user32, advapi32,
//! iphlpapi, and shell32 exports discovered during CLI Batch 24 (crossing
//! 1,000+ unique unmodified strictly permissive Windows CLI tools live on Linux):
//! - `ucrtbase.dll` / `msvcrt.dll`:
//!   - `iswalnum`, `iswalpha`, `iswblank`, `iswdigit`, `iswlower`,
//!     `iswpunct`, `iswspace`, `iswupper`, `iswxdigit`, `_isctype`
//!   - `wcsncpy`, `atoll`, `wcstod`, `wcstof`, `wcstoll`, `wcstoull`, `_ultow_s`
//!   - `lrintf`, `_get_timezone`, `_putenv_s`, `_getcwd`, `fputws`
//!   - `_vsnwprintf`, `__stdio_common_vswprintf_s`, `__intrinsic_setjmpex`
//! - `msvcp140.dll`:
//!   - `?_Raise_handler@std@@3P6AXAEBVexception@stdext@@@ZEA` (data pointer)
//! - `kernel32.dll` / `kernelbase.dll`:
//!   - `GetSystemWindowsDirectoryW`, `IsWow64Process2`, `CreateEventExW`,
//!     `GetProcessMitigationPolicy`, `OpenFileById`
//! - `ntdll.dll`:
//!   - `NtYieldExecution`, `NtQueryInformationByName`
//! - `user32.dll`:
//!   - `GetShellWindow`, `SetMenuDefaultItem`, `RegisterHotKey`,
//!     `UnregisterHotKey`, `GetAncestor`, `IsWindowEnabled`
//! - `advapi32.dll`:
//!   - `SetEntriesInAclW`, `ImpersonateNamedPipeClient`, `SetThreadToken`
//! - `iphlpapi.dll`:
//!   - `SendARP`
//! - `shell32.dll`:
//!   - `SHOpenFolderAndSelectItems`, `SHAppBarMessage`
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::default_os_ext;
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const SHELL32_DLL: &str = "shell32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VALUE: isize = -1;

const ERROR_SUCCESS: u32 = 0;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_BAD_NET_NAME: u32 = 67;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const STATUS_SUCCESS: i32 = 0;
const STATUS_NOT_IMPLEMENTED: i32 = 0xC000_0002u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;

const IMAGE_FILE_MACHINE_UNKNOWN: u16 = 0;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;

// MSVC `<ctype.h>` bitmasks for `_isctype`.
const CTYPE_UPPER: i32 = 0x0001;
const CTYPE_LOWER: i32 = 0x0002;
const CTYPE_DIGIT: i32 = 0x0004;
const CTYPE_SPACE: i32 = 0x0008;
const CTYPE_PUNCT: i32 = 0x0010;
const CTYPE_CONTROL: i32 = 0x0020;
const CTYPE_BLANK: i32 = 0x0040;
const CTYPE_HEX: i32 = 0x0080;
const CTYPE_ALPHA: i32 = 0x0103;

const DEFAULT_SYSTEM_WIN_DIR: &str = "C:\\Windows";

static MSVCP_RAISE_HANDLER: AtomicUsize = AtomicUsize::new(0);

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
}

#[cfg(target_arch = "x86_64")]
macro_rules! win64_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! win64_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

/// Shared state for `cli_batch24_ext`.
#[derive(Debug)]
pub struct CliBatch24State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
    last_error: AtomicU32,
    hotkeys: Mutex<HashSet<(usize, i32)>>,
}

impl Default for CliBatch24State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch24State {
    /// Creates a new detached state container.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_setter: RwLock::new(None),
            last_error: AtomicU32::new(ERROR_SUCCESS),
            hotkeys: Mutex::new(HashSet::new()),
        }
    }

    /// Attaches a telemetry [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches the runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets per-session state.
    pub fn reset(&self) {
        self.last_error.store(ERROR_SUCCESS, Ordering::Relaxed);
        self.hotkeys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        MSVCP_RAISE_HANDLER.store(0, Ordering::Relaxed);
    }

    /// Returns the most recent Win32 error recorded by `cli_batch24_ext`.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error.load(Ordering::Relaxed)
    }

    fn record_call(&self, module: &str, symbol: &str, disposition: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(module, symbol, disposition);
        }
    }

    fn set_last_error(&self, code: u32) {
        self.last_error.store(code, Ordering::Relaxed);
        if let Some(setter) = *self
            .last_error_setter
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(code);
        }
    }
}

/// Pure helper computing MSVC `_isctype(c, desc)` for a single character code.
#[must_use]
pub fn is_ctype_match(c: i32, desc: i32) -> bool {
    if !(0..=255).contains(&c) {
        return false;
    }
    let ch = c as u8;
    let mut mask = 0i32;
    if ch.is_ascii_uppercase() {
        mask |= CTYPE_UPPER | CTYPE_ALPHA;
    }
    if ch.is_ascii_lowercase() {
        mask |= CTYPE_LOWER | CTYPE_ALPHA;
    }
    if ch.is_ascii_digit() {
        mask |= CTYPE_DIGIT;
    }
    if matches!(ch, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
        mask |= CTYPE_SPACE;
    }
    if ch.is_ascii_punctuation() {
        mask |= CTYPE_PUNCT;
    }
    if ch.is_ascii_control() {
        mask |= CTYPE_CONTROL;
    }
    if matches!(ch, b' ' | b'\t') {
        mask |= CTYPE_BLANK;
    }
    if ch.is_ascii_hexdigit() {
        mask |= CTYPE_HEX;
    }
    if (desc & CTYPE_ALPHA) == CTYPE_ALPHA && (mask & (CTYPE_UPPER | CTYPE_LOWER)) != 0 {
        return true;
    }
    (mask & (desc & !0x0100)) != 0
}

fn wide_char(wc: u16) -> Option<char> {
    if wc == 0xFFFF {
        None
    } else {
        char::from_u32(u32::from(wc))
    }
}

/// Parses a signed 64-bit integer from UTF-16LE with optional base (0, 2..=36).
/// Returns `(parsed_value, units_consumed)`.
#[must_use]
pub fn parse_wcstoll_units(units: &[u16], base: i32) -> (i64, usize) {
    let mut idx = 0usize;
    while idx < units.len() && units[idx] != 0 {
        match char::from_u32(u32::from(units[idx])) {
            Some(c) if c.is_whitespace() => idx += 1,
            _ => break,
        }
    }
    let mut neg = false;
    if idx < units.len() {
        if units[idx] == u16::from(b'-') {
            neg = true;
            idx += 1;
        } else if units[idx] == u16::from(b'+') {
            idx += 1;
        }
    }
    let mut radix = base;
    if radix == 0 {
        if idx + 1 < units.len()
            && units[idx] == u16::from(b'0')
            && (units[idx + 1] == u16::from(b'x') || units[idx + 1] == u16::from(b'X'))
        {
            radix = 16;
            idx += 2;
        } else if idx < units.len() && units[idx] == u16::from(b'0') {
            radix = 8;
        } else {
            radix = 10;
        }
    } else if radix == 16
        && idx + 1 < units.len()
        && units[idx] == u16::from(b'0')
        && (units[idx + 1] == u16::from(b'x') || units[idx + 1] == u16::from(b'X'))
    {
        idx += 2;
    }
    if !(2..=36).contains(&radix) {
        return (0, 0);
    }
    let start_digits = idx;
    let mut acc: u64 = 0;
    let mut overflow = false;
    while idx < units.len() {
        let Some(ch) = char::from_u32(u32::from(units[idx])) else {
            break;
        };
        let Some(d) = ch.to_digit(radix as u32) else {
            break;
        };
        match acc
            .checked_mul(radix as u64)
            .and_then(|v| v.checked_add(u64::from(d)))
        {
            Some(next) => acc = next,
            None => {
                overflow = true;
                acc = u64::MAX;
            }
        }
        idx += 1;
    }
    if idx == start_digits {
        return (0, 0);
    }
    if overflow {
        return (if neg { i64::MIN } else { i64::MAX }, idx);
    }
    let signed = if neg {
        if acc > i64::MAX as u64 {
            i64::MIN
        } else {
            -(acc as i64)
        }
    } else if acc > i64::MAX as u64 {
        i64::MAX
    } else {
        acc as i64
    };
    (signed, idx)
}

/// Parses an unsigned 64-bit integer from UTF-16LE with optional base (0, 2..=36).
/// Returns `(parsed_value, units_consumed)`.
#[must_use]
pub fn parse_wcstoull_units(units: &[u16], base: i32) -> (u64, usize) {
    let mut idx = 0usize;
    while idx < units.len() && units[idx] != 0 {
        match char::from_u32(u32::from(units[idx])) {
            Some(c) if c.is_whitespace() => idx += 1,
            _ => break,
        }
    }
    let mut neg = false;
    if idx < units.len() {
        if units[idx] == u16::from(b'-') {
            neg = true;
            idx += 1;
        } else if units[idx] == u16::from(b'+') {
            idx += 1;
        }
    }
    let mut radix = base;
    if radix == 0 {
        if idx + 1 < units.len()
            && units[idx] == u16::from(b'0')
            && (units[idx + 1] == u16::from(b'x') || units[idx + 1] == u16::from(b'X'))
        {
            radix = 16;
            idx += 2;
        } else if idx < units.len() && units[idx] == u16::from(b'0') {
            radix = 8;
        } else {
            radix = 10;
        }
    } else if radix == 16
        && idx + 1 < units.len()
        && units[idx] == u16::from(b'0')
        && (units[idx + 1] == u16::from(b'x') || units[idx + 1] == u16::from(b'X'))
    {
        idx += 2;
    }
    if !(2..=36).contains(&radix) {
        return (0, 0);
    }
    let start_digits = idx;
    let mut acc: u64 = 0;
    let mut overflow = false;
    while idx < units.len() {
        let Some(ch) = char::from_u32(u32::from(units[idx])) else {
            break;
        };
        let Some(d) = ch.to_digit(radix as u32) else {
            break;
        };
        match acc
            .checked_mul(radix as u64)
            .and_then(|v| v.checked_add(u64::from(d)))
        {
            Some(next) => acc = next,
            None => {
                overflow = true;
                acc = u64::MAX;
            }
        }
        idx += 1;
    }
    if idx == start_digits {
        return (0, 0);
    }
    if overflow {
        return (u64::MAX, idx);
    }
    let out = if neg { acc.wrapping_neg() } else { acc };
    (out, idx)
}

unsafe fn read_utf16_slice(ptr: *const u16, max_units: usize) -> Vec<u16> {
    if !is_valid_guest_ptr(ptr) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..max_units {
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == 0 {
            break;
        }
        out.push(u);
    }
    out
}

/// Formats an unsigned 32-bit value into base `radix` (2..=36) lowercase ASCII bytes.
#[must_use]
pub fn format_u32_radix(mut value: u32, radix: i32) -> Vec<u8> {
    if !(2..=36).contains(&radix) {
        return Vec::new();
    }
    let r = radix as u32;
    if value == 0 {
        return vec![b'0'];
    }
    let mut buf = Vec::with_capacity(32);
    while value > 0 {
        let d = (value % r) as u8;
        buf.push(if d < 10 { b'0' + d } else { b'a' + (d - 10) });
        value /= r;
    }
    buf.reverse();
    buf
}

fn parse_f64_prefix_units(units: &[u16]) -> (f64, usize) {
    let mut idx = 0usize;
    while idx < units.len() {
        match char::from_u32(u32::from(units[idx])) {
            Some(c) if c.is_whitespace() => idx += 1,
            _ => break,
        }
    }
    let start = idx;
    let mut s = String::new();
    while idx < units.len() {
        let Some(c) = char::from_u32(u32::from(units[idx])) else {
            break;
        };
        if c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.') {
            s.push(c);
            idx += 1;
        } else {
            break;
        }
    }
    if s.is_empty() {
        return (0.0, 0);
    }
    // Try longest valid Rust f64 prefix.
    for len in (1..=s.len()).rev() {
        if let Ok(v) = s[..len].parse::<f64>() {
            return (v, start + len);
        }
    }
    (0.0, 0)
}

// ---- 1. CRT Wide-Char Classification ----

win64_abi_fn!(hle_iswalnum(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswalnum", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(char::is_alphanumeric))
});

win64_abi_fn!(hle_iswalpha(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswalpha", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(char::is_alphabetic))
});

win64_abi_fn!(hle_iswblank(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswblank", HleCallDisposition::Handled);
    i32::from(matches!(wc, 0x0009 | 0x0020))
});

win64_abi_fn!(hle_iswdigit(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswdigit", HleCallDisposition::Handled);
    i32::from((u16::from(b'0')..=u16::from(b'9')).contains(&wc))
});

win64_abi_fn!(hle_iswlower(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswlower", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(char::is_lowercase))
});

win64_abi_fn!(hle_iswpunct(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswpunct", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(|c| c.is_ascii_punctuation()))
});

win64_abi_fn!(hle_iswspace(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswspace", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(char::is_whitespace))
});

win64_abi_fn!(hle_iswupper(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswupper", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(char::is_uppercase))
});

win64_abi_fn!(hle_iswxdigit(wc: u16) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "iswxdigit", HleCallDisposition::Handled);
    i32::from(wide_char(wc).is_some_and(|c| c.is_ascii_hexdigit()))
});

win64_abi_fn!(hle_isctype(c: i32, desc: i32) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(MSVCRT_DLL, "_isctype", HleCallDisposition::Handled);
    i32::from(is_ctype_match(c, desc))
});

// ---- 2. CRT String & Conversion ----

win64_abi_fn!(hle_wcsncpy(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "wcsncpy", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(dst) || !is_valid_guest_ptr(src) {
        return dst;
    }
    let mut i = 0usize;
    while i < count {
        let u = unsafe { ptr::read_unaligned(src.add(i)) };
        unsafe { ptr::write_unaligned(dst.add(i), u) };
        i += 1;
        if u == 0 {
            break;
        }
    }
    while i < count {
        unsafe { ptr::write_unaligned(dst.add(i), 0) };
        i += 1;
    }
    dst
});

win64_abi_fn!(hle_atoll(s: *const u8) -> i64 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "atoll", HleCallDisposition::Handled);
    let Some(text) = (unsafe { super::read_cstr_bounded(s, 1024) }) else {
        return 0;
    };
    let trimmed = text.trim_start();
    let bytes = trimmed.as_bytes();
    let mut idx = 0usize;
    let mut neg = false;
    if idx < bytes.len() {
        if bytes[idx] == b'-' {
            neg = true;
            idx += 1;
        } else if bytes[idx] == b'+' {
            idx += 1;
        }
    }
    let start = idx;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == start {
        return 0;
    }
    let digits = &trimmed[start..idx];
    let val = digits.parse::<u64>().unwrap_or(u64::MAX);
    if neg {
        if val > i64::MAX as u64 {
            i64::MIN
        } else {
            -(val as i64)
        }
    } else if val > i64::MAX as u64 {
        i64::MAX
    } else {
        val as i64
    }
});

win64_abi_fn!(hle_wcstod(nptr: *const u16, endptr: *mut *const u16) -> f64 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "wcstod", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(nptr) {
        if is_valid_guest_mut_ptr(endptr) {
            unsafe { *endptr = nptr };
        }
        return 0.0;
    }
    let units = unsafe { read_utf16_slice(nptr, 4096) };
    let (val, consumed) = parse_f64_prefix_units(&units);
    if is_valid_guest_mut_ptr(endptr) {
        unsafe { *endptr = nptr.add(consumed) };
    }
    val
});

win64_abi_fn!(hle_wcstof(nptr: *const u16, endptr: *mut *const u16) -> f32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "wcstof", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(nptr) {
        if is_valid_guest_mut_ptr(endptr) {
            unsafe { *endptr = nptr };
        }
        return 0.0;
    }
    let units = unsafe { read_utf16_slice(nptr, 4096) };
    let (val, consumed) = parse_f64_prefix_units(&units);
    if is_valid_guest_mut_ptr(endptr) {
        unsafe { *endptr = nptr.add(consumed) };
    }
    val as f32
});

win64_abi_fn!(hle_wcstoll(nptr: *const u16, endptr: *mut *const u16, base: i32) -> i64 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "wcstoll", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(nptr) {
        if is_valid_guest_mut_ptr(endptr) {
            unsafe { *endptr = nptr };
        }
        return 0;
    }
    let units = unsafe { read_utf16_slice(nptr, 4096) };
    let (val, consumed) = parse_wcstoll_units(&units, base);
    if is_valid_guest_mut_ptr(endptr) {
        unsafe { *endptr = nptr.add(consumed) };
    }
    val
});

win64_abi_fn!(hle_wcstoull(nptr: *const u16, endptr: *mut *const u16, base: i32) -> u64 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "wcstoull", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(nptr) {
        if is_valid_guest_mut_ptr(endptr) {
            unsafe { *endptr = nptr };
        }
        return 0;
    }
    let units = unsafe { read_utf16_slice(nptr, 4096) };
    let (val, consumed) = parse_wcstoull_units(&units, base);
    if is_valid_guest_mut_ptr(endptr) {
        unsafe { *endptr = nptr.add(consumed) };
    }
    val
});

win64_abi_fn!(hle_ultow_s(value: u32, buffer: *mut u16, size_in_words: usize, radix: i32) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "_ultow_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(buffer) || size_in_words == 0 || !(2..=36).contains(&radix) {
        return EINVAL;
    }
    let digits = format_u32_radix(value, radix);
    if digits.len() + 1 > size_in_words {
        unsafe {
            ptr::write_unaligned(buffer, 0);
        }
        return ERANGE;
    }
    unsafe {
        for (i, b) in digits.iter().enumerate() {
            ptr::write_unaligned(buffer.add(i), u16::from(*b));
        }
        ptr::write_unaligned(buffer.add(digits.len()), 0);
    }
    0
});

// ---- 3. CRT Math, Time, Env, Stdio ----

win64_abi_fn!(hle_lrintf(x: f32) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "lrintf", HleCallDisposition::Handled);
    x.round_ties_even() as i32
});

win64_abi_fn!(hle_get_timezone(seconds: *mut i32) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "_get_timezone", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(seconds) {
        return EINVAL;
    }
    // UTC offset in seconds west of UTC.
    unsafe {
        ptr::write_unaligned(seconds, 0);
    }
    0
});

win64_abi_fn!(hle_putenv_s(varname: *const u8, value_string: *const u8) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "_putenv_s", HleCallDisposition::Handled);
    let Some(name) = (unsafe { super::read_cstr_bounded(varname, 4096) }) else {
        return EINVAL;
    };
    let Some(val) = (unsafe { super::read_cstr_bounded(value_string, 32_768) }) else {
        return EINVAL;
    };
    if name.is_empty() || name.contains('=') {
        return EINVAL;
    }
    // Keep sandboxed: do not mutate host environment unsafely across threads.
    let _ = val;
    0
});

win64_abi_fn!(hle_getcwd(buffer: *mut u8, maxlen: i32) -> *mut u8 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "_getcwd", HleCallDisposition::Handled);
    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| ".".to_owned());
    let bytes = cwd.as_bytes();
    let needed = bytes.len() + 1;
    if buffer.is_null() {
        let alloc_len = needed.max(if maxlen > 0 { maxlen as usize } else { 0 });
        let raw = unsafe { malloc(alloc_len) as *mut u8 };
        if raw.is_null() {
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len());
            ptr::write_unaligned(raw.add(bytes.len()), 0);
        }
        return raw;
    }
    if !is_valid_guest_mut_ptr(buffer) || maxlen <= 0 || needed > maxlen as usize {
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        ptr::write_unaligned(buffer.add(bytes.len()), 0);
    }
    buffer
});

win64_abi_fn!(hle_fputws(str_ptr: *const u16, _stream: *mut c_void) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(UCRTBASE_DLL, "fputws", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(str_ptr) {
        return -1;
    }
    let units = unsafe { read_utf16_slice(str_ptr, 65_536) };
    let text = String::from_utf16_lossy(&units);
    print!("{text}");
    0
});

win64_abi_fn!(hle_vsnwprintf(
    buffer: *mut u16,
    count: usize,
    format: *const u16,
    arg_list: *const u64,
) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(MSVCRT_DLL, "_vsnwprintf", HleCallDisposition::Handled);
    unsafe {
        super::cli_batch8_ext::hle_crt_stdio_common_vswprintf(
            0,
            buffer,
            count,
            format,
            ptr::null_mut(),
            arg_list,
        )
    }
});

win64_abi_fn!(hle_stdio_common_vswprintf_s(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    format: *const u16,
    locale: *mut c_void,
    arg_list: *const u64,
) -> i32 {
    default_os_ext().cli_batch24_ext.record_call(
        UCRTBASE_DLL,
        "__stdio_common_vswprintf_s",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(buffer) || buffer_count == 0 || !is_valid_guest_ptr(format) {
        return -1;
    }
    unsafe {
        super::cli_batch8_ext::hle_crt_stdio_common_vswprintf(
            options,
            buffer,
            buffer_count,
            format,
            locale,
            arg_list,
        )
    }
});

// ---- 4. kernel32 / kernelbase ----

win64_abi_fn!(hle_get_system_windows_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetSystemWindowsDirectoryW",
        HleCallDisposition::Handled,
    );
    let units: Vec<u16> = DEFAULT_SYSTEM_WIN_DIR.encode_utf16().collect();
    let needed = (units.len() + 1) as u32;
    if !is_valid_guest_mut_ptr(lp_buffer) || u_size < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return needed;
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len());
        ptr::write_unaligned(lp_buffer.add(units.len()), 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    units.len() as u32
});

win64_abi_fn!(hle_is_wow64_process2(
    _h_process: *mut c_void,
    p_process_machine: *mut u16,
    p_native_machine: *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(
        KERNEL32_DLL,
        "IsWow64Process2",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(p_process_machine) {
        unsafe {
            ptr::write_unaligned(p_process_machine, IMAGE_FILE_MACHINE_UNKNOWN);
        }
    }
    if is_valid_guest_mut_ptr(p_native_machine) {
        unsafe {
            ptr::write_unaligned(p_native_machine, IMAGE_FILE_MACHINE_AMD64);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_create_event_ex_w(
    lp_event_attributes: *mut c_void,
    _lp_name: *const u16,
    dw_flags: u32,
    dw_desired_access: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(KERNEL32_DLL, "CreateEventExW", HleCallDisposition::Handled);
    let Some(addr) = super::engine_ui_sys::lookup_export(KERNEL32_DLL, "CreateEventExA") else {
        st.set_last_error(ERROR_NOT_SUPPORTED);
        return ptr::null_mut();
    };
    #[cfg(target_arch = "x86_64")]
    let f: unsafe extern "win64" fn(*mut c_void, *const u8, u32, u32) -> *mut c_void =
        unsafe { std::mem::transmute(addr as usize) };
    #[cfg(not(target_arch = "x86_64"))]
    let f: unsafe extern "system" fn(*mut c_void, *const u8, u32, u32) -> *mut c_void =
        unsafe { std::mem::transmute(addr as usize) };
    unsafe { f(lp_event_attributes, ptr::null(), dw_flags, dw_desired_access) }
});

win64_abi_fn!(hle_get_process_mitigation_policy(
    _h_process: *mut c_void,
    _mitigation_policy: i32,
    lp_buffer: *mut u8,
    dw_length: usize,
) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetProcessMitigationPolicy",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_buffer) || dw_length == 0 || dw_length > 256 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        ptr::write_bytes(lp_buffer, 0, dw_length);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_open_file_by_id(
    _h_volume_hint: *mut c_void,
    _lp_file_id: *const c_void,
    _dw_desired_access: u32,
    _dw_share_mode: u32,
    _lp_security_attributes: *mut c_void,
    _dw_flags_and_attributes: u32,
) -> isize {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(KERNEL32_DLL, "OpenFileById", HleCallDisposition::Handled);
    st.set_last_error(ERROR_NOT_SUPPORTED);
    INVALID_HANDLE_VALUE
});

// ---- 5. ntdll ----

win64_abi_fn!(hle_nt_yield_execution() -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(NTDLL_DLL, "NtYieldExecution", HleCallDisposition::Handled);
    std::thread::yield_now();
    STATUS_SUCCESS
});

win64_abi_fn!(hle_nt_query_information_by_name(
    _object_attributes: *const c_void,
    _io_status_block: *mut c_void,
    _file_information: *mut c_void,
    _length: u32,
    _file_information_class: i32,
) -> i32 {
    default_os_ext().cli_batch24_ext.record_call(
        NTDLL_DLL,
        "NtQueryInformationByName",
        HleCallDisposition::Handled,
    );
    STATUS_NOT_IMPLEMENTED
});

// ---- 6. user32 ----

win64_abi_fn!(hle_get_shell_window() -> *mut c_void {
    default_os_ext()
        .cli_batch24_ext
        .record_call(USER32_DLL, "GetShellWindow", HleCallDisposition::Handled);
    ptr::null_mut()
});

win64_abi_fn!(hle_set_menu_default_item(_h_menu: *mut c_void, _u_item: u32, _f_by_pos: u32) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(
        USER32_DLL,
        "SetMenuDefaultItem",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_register_hot_key(hwnd: *mut c_void, id: i32, _fs_modifiers: u32, _vk: u32) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(USER32_DLL, "RegisterHotKey", HleCallDisposition::Handled);
    let mut set = st
        .hotkeys
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set.insert((hwnd as usize, id));
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_unregister_hot_key(hwnd: *mut c_void, id: i32) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(USER32_DLL, "UnregisterHotKey", HleCallDisposition::Handled);
    let mut set = st
        .hotkeys
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = set.remove(&(hwnd as usize, id));
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_ancestor(hwnd: *mut c_void, _ga_flags: u32) -> *mut c_void {
    default_os_ext()
        .cli_batch24_ext
        .record_call(USER32_DLL, "GetAncestor", HleCallDisposition::Handled);
    hwnd
});

win64_abi_fn!(hle_is_window_enabled(hwnd: *mut c_void) -> i32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(USER32_DLL, "IsWindowEnabled", HleCallDisposition::Handled);
    if hwnd.is_null() {
        return 0;
    }
    let h = hwnd as usize as u64;
    i32::from(!default_os_ext().sdl3_raylib_wgpu.is_window_disabled(h))
});

// ---- 7. advapi32 ----

win64_abi_fn!(hle_set_entries_in_acl_w(
    c_count_of_explicit_entries: u32,
    p_list_of_explicit_entries: *const c_void,
    old_acl: *const u8,
    new_acl: *mut *mut u8,
) -> u32 {
    default_os_ext()
        .cli_batch24_ext
        .record_call(ADVAPI32_DLL, "SetEntriesInAclW", HleCallDisposition::Handled);
    unsafe {
        super::cli_batch7_ext::hle_set_entries_in_acl_a(
            c_count_of_explicit_entries,
            p_list_of_explicit_entries,
            old_acl,
            new_acl,
        )
    }
});

win64_abi_fn!(hle_impersonate_named_pipe_client(_h_named_pipe: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(
        ADVAPI32_DLL,
        "ImpersonateNamedPipeClient",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_set_thread_token(_thread: *mut c_void, _token: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(ADVAPI32_DLL, "SetThreadToken", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 8. iphlpapi ----

win64_abi_fn!(hle_send_arp(
    _dest_ip: u32,
    _src_ip: u32,
    _p_mac_addr: *mut c_void,
    _phy_addr_len: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch24_ext;
    st.record_call(IPHLPAPI_DLL, "SendARP", HleCallDisposition::Handled);
    ERROR_BAD_NET_NAME
});

// ---- 9. shell32 ----

win64_abi_fn!(hle_sh_open_folder_and_select_items(
    _pidl_folder: *const c_void,
    _cidl: u32,
    _apidl: *const *const c_void,
    _dw_flags: u32,
) -> i32 {
    default_os_ext().cli_batch24_ext.record_call(
        SHELL32_DLL,
        "SHOpenFolderAndSelectItems",
        HleCallDisposition::Handled,
    );
    E_NOTIMPL
});

win64_abi_fn!(hle_sh_app_bar_message(_dw_message: u32, _p_data: *mut c_void) -> usize {
    default_os_ext()
        .cli_batch24_ext
        .record_call(SHELL32_DLL, "SHAppBarMessage", HleCallDisposition::Handled);
    0
});

/// Classifies whether `(canonical_dll, sym_name)` is handled by `cli_batch24_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match canonical_dll {
        UCRTBASE_DLL | MSVCRT_DLL => match sym_name {
            "iswalnum" => hle_iswalnum as *const () as usize,
            "iswalpha" => hle_iswalpha as *const () as usize,
            "iswblank" => hle_iswblank as *const () as usize,
            "iswdigit" => hle_iswdigit as *const () as usize,
            "iswlower" => hle_iswlower as *const () as usize,
            "iswpunct" => hle_iswpunct as *const () as usize,
            "iswspace" => hle_iswspace as *const () as usize,
            "iswupper" => hle_iswupper as *const () as usize,
            "iswxdigit" => hle_iswxdigit as *const () as usize,
            "_isctype" => hle_isctype as *const () as usize,
            "wcsncpy" => hle_wcsncpy as *const () as usize,
            "atoll" => hle_atoll as *const () as usize,
            "wcstod" => hle_wcstod as *const () as usize,
            "wcstof" => hle_wcstof as *const () as usize,
            "wcstoll" => hle_wcstoll as *const () as usize,
            "wcstoull" => hle_wcstoull as *const () as usize,
            "_ultow_s" => hle_ultow_s as *const () as usize,
            "lrintf" => hle_lrintf as *const () as usize,
            "_get_timezone" => hle_get_timezone as *const () as usize,
            "_putenv_s" => hle_putenv_s as *const () as usize,
            "_getcwd" => hle_getcwd as *const () as usize,
            "fputws" => hle_fputws as *const () as usize,
            "_vsnwprintf" => hle_vsnwprintf as *const () as usize,
            "__stdio_common_vswprintf_s" => hle_stdio_common_vswprintf_s as *const () as usize,
            "__intrinsic_setjmpex" => {
                super::ucrt_cli_ext::hle_crt_intrinsic_setjmp as *const () as usize
            }
            _ => return None,
        },
        MSVCP140_DLL => match sym_name {
            "?_Raise_handler@std@@3P6AXAEBVexception@stdext@@@ZEA" => {
                (&raw const MSVCP_RAISE_HANDLER) as usize
            }
            _ => return None,
        },
        KERNEL32_DLL | KERNELBASE_DLL => match sym_name {
            "GetSystemWindowsDirectoryW" => {
                hle_get_system_windows_directory_w as *const () as usize
            }
            "IsWow64Process2" => hle_is_wow64_process2 as *const () as usize,
            "CreateEventExW" => hle_create_event_ex_w as *const () as usize,
            "GetProcessMitigationPolicy" => hle_get_process_mitigation_policy as *const () as usize,
            "OpenFileById" => hle_open_file_by_id as *const () as usize,
            _ => return None,
        },
        NTDLL_DLL => match sym_name {
            "NtYieldExecution" => hle_nt_yield_execution as *const () as usize,
            "NtQueryInformationByName" => hle_nt_query_information_by_name as *const () as usize,
            _ => return None,
        },
        USER32_DLL => match sym_name {
            "GetShellWindow" => hle_get_shell_window as *const () as usize,
            "SetMenuDefaultItem" => hle_set_menu_default_item as *const () as usize,
            "RegisterHotKey" => hle_register_hot_key as *const () as usize,
            "UnregisterHotKey" => hle_unregister_hot_key as *const () as usize,
            "GetAncestor" => hle_get_ancestor as *const () as usize,
            "IsWindowEnabled" => hle_is_window_enabled as *const () as usize,
            _ => return None,
        },
        ADVAPI32_DLL => match sym_name {
            "SetEntriesInAclW" => hle_set_entries_in_acl_w as *const () as usize,
            "ImpersonateNamedPipeClient" => hle_impersonate_named_pipe_client as *const () as usize,
            "SetThreadToken" => hle_set_thread_token as *const () as usize,
            _ => return None,
        },
        IPHLPAPI_DLL => match sym_name {
            "SendARP" => hle_send_arp as *const () as usize,
            _ => return None,
        },
        SHELL32_DLL => match sym_name {
            "SHOpenFolderAndSelectItems" => {
                hle_sh_open_folder_and_select_items as *const () as usize
            }
            "SHAppBarMessage" => hle_sh_app_bar_message as *const () as usize,
            _ => return None,
        },
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DetachGuard;
    impl Drop for DetachGuard {
        fn drop(&mut self) {
            let os = default_os_ext();
            os.cli_batch24_ext.reset();
            os.cli_batch24_ext.detach_runtime_hooks();
        }
    }

    #[test]
    fn ctype_classification_matches_msvc() {
        assert!(is_ctype_match(i32::from(b'A'), CTYPE_UPPER));
        assert!(is_ctype_match(i32::from(b'z'), CTYPE_LOWER));
        assert!(is_ctype_match(i32::from(b'a'), CTYPE_ALPHA));
        assert!(is_ctype_match(i32::from(b'9'), CTYPE_DIGIT));
        assert!(is_ctype_match(i32::from(b'f'), CTYPE_HEX));
        assert!(is_ctype_match(i32::from(b'\t'), CTYPE_BLANK | CTYPE_SPACE));
        assert!(is_ctype_match(i32::from(b'!'), CTYPE_PUNCT));
        assert!(!is_ctype_match(-1, CTYPE_ALPHA));
    }

    #[test]
    fn wide_integer_parsers_handle_radix_and_sign() {
        let neg: Vec<u16> = "  -42abc".encode_utf16().collect();
        assert_eq!(parse_wcstoll_units(&neg, 10), (-42, 5));

        let hex: Vec<u16> = "0x1a".encode_utf16().collect();
        assert_eq!(parse_wcstoull_units(&hex, 0), (0x1a, 4));

        assert_eq!(format_u32_radix(255, 16), b"ff");
        assert_eq!(format_u32_radix(0, 10), b"0");
    }

    #[test]
    fn wide_string_and_number_exports_work() {
        let _guard = DetachGuard;
        unsafe {
            assert_eq!(hle_iswupper(u16::from(b'Q')), 1);
            assert_eq!(hle_iswlower(u16::from(b'Q')), 0);
            assert_eq!(hle_iswdigit(u16::from(b'7')), 1);
            assert_eq!(hle_iswblank(u16::from(b'\t')), 1);
            assert_eq!(hle_iswpunct(u16::from(b'.')), 1);
            assert_eq!(hle_atoll(c"  -12345".as_ptr().cast::<u8>()), -12345);
            assert_eq!(hle_lrintf(2.5), 2);
            assert_eq!(hle_lrintf(3.5), 4);

            let mut buf = [0u16; 16];
            assert_eq!(hle_ultow_s(255, buf.as_mut_ptr(), buf.len(), 16), 0);
            assert_eq!(&buf[..3], &[u16::from(b'f'), u16::from(b'f'), 0]);

            let mut tz = -1i32;
            assert_eq!(hle_get_timezone(&mut tz), 0);
            assert_eq!(tz, 0);
        }
    }

    #[test]
    fn os_exports_resolve_and_behave_safely() {
        let _guard = DetachGuard;
        for (dll, sym) in [
            (UCRTBASE_DLL, "iswupper"),
            (UCRTBASE_DLL, "__stdio_common_vswprintf_s"),
            (UCRTBASE_DLL, "__intrinsic_setjmpex"),
            (
                MSVCP140_DLL,
                "?_Raise_handler@std@@3P6AXAEBVexception@stdext@@@ZEA",
            ),
            (KERNEL32_DLL, "GetSystemWindowsDirectoryW"),
            (KERNEL32_DLL, "IsWow64Process2"),
            (KERNEL32_DLL, "CreateEventExW"),
            (KERNEL32_DLL, "GetProcessMitigationPolicy"),
            (KERNEL32_DLL, "OpenFileById"),
            (NTDLL_DLL, "NtYieldExecution"),
            (NTDLL_DLL, "NtQueryInformationByName"),
            (USER32_DLL, "GetShellWindow"),
            (USER32_DLL, "RegisterHotKey"),
            (ADVAPI32_DLL, "SetEntriesInAclW"),
            (IPHLPAPI_DLL, "SendARP"),
            (SHELL32_DLL, "SHOpenFolderAndSelectItems"),
            (SHELL32_DLL, "SHAppBarMessage"),
        ] {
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

        unsafe {
            let mut dir = [0u16; 32];
            let len = hle_get_system_windows_directory_w(dir.as_mut_ptr(), dir.len() as u32);
            assert_eq!(
                String::from_utf16_lossy(&dir[..len as usize]),
                DEFAULT_SYSTEM_WIN_DIR
            );

            let mut proc_m = 1u16;
            let mut nat_m = 0u16;
            assert_eq!(
                hle_is_wow64_process2(ptr::null_mut(), &mut proc_m, &mut nat_m),
                1
            );
            assert_eq!(proc_m, IMAGE_FILE_MACHINE_UNKNOWN);
            assert_eq!(nat_m, IMAGE_FILE_MACHINE_AMD64);

            assert_eq!(hle_nt_yield_execution(), STATUS_SUCCESS);
            assert_eq!(
                hle_nt_query_information_by_name(
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0
                ),
                STATUS_NOT_IMPLEMENTED
            );
            assert_eq!(
                hle_send_arp(0, 0, ptr::null_mut(), ptr::null_mut()),
                ERROR_BAD_NET_NAME
            );
            assert_eq!(
                hle_sh_open_folder_and_select_items(ptr::null(), 0, ptr::null(), 0),
                E_NOTIMPL
            );
        }
    }

    #[test]
    fn entry507_is_window_enabled_respects_disabled_set() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let hwnd = 0xDEAD_BEEFu64 as *mut c_void;
        let st = &default_os_ext().sdl3_raylib_wgpu;
        st.set_window_disabled_for_test(hwnd as usize as u64, false);
        assert_eq!(unsafe { hle_is_window_enabled(ptr::null_mut()) }, 0);
        assert_eq!(unsafe { hle_is_window_enabled(hwnd) }, 1);
        st.set_window_disabled_for_test(hwnd as usize as u64, true);
        assert_eq!(unsafe { hle_is_window_enabled(hwnd) }, 0);
        st.set_window_disabled_for_test(hwnd as usize as u64, false);
        assert_eq!(unsafe { hle_is_window_enabled(hwnd) }, 1);
    }
}
