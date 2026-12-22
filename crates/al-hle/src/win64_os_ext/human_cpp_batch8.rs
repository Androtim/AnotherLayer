//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch8`) closing
//! the 37 Win32 / UCRT / COM / Crypto / GDI / Uniscribe imports surfaced by
//! official prebuilt Win64 FFmpeg 9.1 (`ffmpeg.exe` + shared `av*`/`sw*` DLLs):
//! - `avicap32.dll`: `capCreateCaptureWindowA`, `capGetDriverDescriptionA`
//! - `advapi32.dll`: `GetCurrentHwProfileW`
//! - `kernel32.dll` / `kernelbase.dll`: `GetComputerNameA`,
//!   `Wow64DisableWow64FsRedirection`, `Wow64RevertWow64FsRedirection`
//! - `ucrtbase.dll` / `msvcrt.dll`: `_ui64toa_s`, `strtoumax`, `wctomb`,
//!   `_mbsrchr`, `wcsspn`, `_ftime64_s`, `_time32`, `_fflush_nolock`,
//!   `_sopen`, `_wsopen`, `_wcreat`, `_wfreopen`, `_wtmpnam_s`,
//!   `_wspawnvp`, `_wspawnvpe`
//! - `crypt32.dll`: `CertCreateSelfSignCertificate`, `CertStrToNameA`,
//!   `CryptEncodeObjectEx`
//! - `gdi32.dll`: `AddFontMemResourceEx`, `RemoveFontMemResourceEx`,
//!   `GetDIBColorTable`
//! - `ncrypt.dll`: `NCryptImportKey`
//! - `ole32.dll`: `CoAllowSetForegroundWindow`, `OleLoadFromStream`,
//!   `OleSaveToStream`
//! - `oleaut32.dll`: `OleCreatePropertyFrame`
//! - `secur32.dll` / `sspicli.dll`: `SetContextAttributesA`
//! - `shlwapi.dll`: `StrRetToStrW`
//! - `user32.dll`: `DrawIcon`
//! - `usp10.dll`: `ScriptFreeCache`, `ScriptItemize`, `ScriptShape`,
//!   `ScriptPlace`
//!
//! Built strictly from public Microsoft Win32 / UCRT / COM / Uniscribe specs
//! with zero external crates and zero host sandbox escapes.

use super::{
    default_os_ext, read_cstr_bounded, ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
    E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, S_OK,
};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const ADVAPI32_DLL: &str = "advapi32.dll";
const AVICAP32_DLL: &str = "avicap32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const GDI32_DLL: &str = "gdi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NCRYPT_DLL: &str = "ncrypt.dll";
const OLE32_DLL: &str = "ole32.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const SECUR32_DLL: &str = "secur32.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const SSPICLI_DLL: &str = "sspicli.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";
const USP10_DLL: &str = "usp10.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_BUFFER_OVERFLOW: u32 = 111;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const DOCKINFO_DOCKED: u32 = 0x0000_0002;
const HW_PROFILE_INFOW_BYTES: usize = 244;
const SANDBOX_COMPUTERNAME: &[u8] = b"ANOTHERLAYER";
const SANDBOX_HW_GUID: &str = "{00000000-0000-0000-0000-000000000001}";
const SANDBOX_HW_NAME: &str = "AnotherLayer";

const NTE_NOT_SUPPORTED: i32 = 0x8009_0029u32 as i32;
const SEC_E_UNSUPPORTED_FUNCTION: i32 = 0x8009_0302u32 as i32;
const USP_E_SCRIPT_NOT_IN_FONT: i32 = 0x8004_0200u32 as i32;

const STRRET_WSTR: u32 = 0;
const STRRET_OFFSET: u32 = 1;
const STRRET_CSTR: u32 = 2;

const FONT_MEM_HANDLE_BASE: usize = 0x0001_F001;
const FONT_MEM_HANDLE_LIMIT: usize = 0x000F_FFFF;

static NEXT_FONT_MEM_HANDLE: AtomicUsize = AtomicUsize::new(FONT_MEM_HANDLE_BASE);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb8_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch8`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb8_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch8`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

#[inline]
fn write_utf16_nul(dst: *mut u16, max_units: usize, s: &str) {
    if max_units == 0 {
        return;
    }
    let mut i = 0usize;
    for unit in s.encode_utf16() {
        if i + 1 >= max_units {
            break;
        }
        // SAFETY: Caller guarantees `dst` is writable for `max_units` `u16` elements.
        unsafe { ptr::write_unaligned(dst.add(i), unit) };
        i += 1;
    }
    // SAFETY: `i < max_units`.
    unsafe { ptr::write_unaligned(dst.add(i), 0) };
}

fn unix_now_ms() -> (i64, u16) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = i64::try_from(dur.as_secs()).unwrap_or(i64::MAX);
    let ms = u16::try_from(dur.subsec_millis()).unwrap_or(0);
    (secs, ms)
}

// ---- 1. advapi32.dll ----

hcb8_abi_fn!(pub hle_get_current_hw_profile_w(lp_hw_profile_info: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(lp_hw_profile_info) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let out = lp_hw_profile_info.cast::<u8>();
    // SAFETY: `HW_PROFILE_INFOW` layout is dwDockInfo (u32 @ 0),
    // szHwProfileGuid ([u16; 39] @ 4), szHwProfileName ([u16; 80] @ 82), padded to 244 bytes.
    unsafe {
        ptr::write_bytes(out, 0, HW_PROFILE_INFOW_BYTES);
        ptr::write_unaligned(out.cast::<u32>(), DOCKINFO_DOCKED);
        write_utf16_nul(out.add(4).cast::<u16>(), 39, SANDBOX_HW_GUID);
        write_utf16_nul(out.add(82).cast::<u16>(), 80, SANDBOX_HW_NAME);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. kernel32.dll / kernelbase.dll ----

hcb8_abi_fn!(pub hle_get_computer_name_a(lp_buffer: *mut u8, n_size: *mut u32) -> i32 {
    if !is_valid_mut_ptr(n_size) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `n_size` is validated non-null guest pointer.
    let cap = unsafe { ptr::read_unaligned(n_size) } as usize;
    let len = SANDBOX_COMPUTERNAME.len();
    if cap < len + 1 || !is_valid_mut_ptr(lp_buffer) {
        // SAFETY: `n_size` is writable.
        unsafe { ptr::write_unaligned(n_size, (len + 1) as u32) };
        set_last_error(ERROR_BUFFER_OVERFLOW);
        return 0;
    }
    // SAFETY: Caller provides `cap >= len + 1` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(SANDBOX_COMPUTERNAME.as_ptr(), lp_buffer, len);
        ptr::write(lp_buffer.add(len), 0);
        ptr::write_unaligned(n_size, len as u32);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb8_abi_fn!(pub hle_wow64_disable_wow64_fs_redirection(old_value: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(old_value) {
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(old_value, ptr::null_mut()) };
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb8_abi_fn!(pub hle_wow64_revert_wow64_fs_redirection(_old_value: *mut c_void) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. ucrtbase.dll / msvcrt.dll ----

hcb8_abi_fn!(pub hle_ui64toa_s(
    value: u64,
    buffer: *mut u8,
    size_in_chars: usize,
    radix: i32,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_in_chars == 0 {
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        // SAFETY: `size_in_chars >= 1`.
        unsafe { ptr::write(buffer, 0) };
        return EINVAL;
    }
    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let base = radix as u64;
    let mut tmp = [0u8; 65];
    let mut n = value;
    let mut pos = 0usize;
    if n == 0 {
        tmp[0] = b'0';
        pos = 1;
    } else {
        while n > 0 {
            tmp[pos] = DIGITS[(n % base) as usize];
            n /= base;
            pos += 1;
        }
    }
    if pos + 1 > size_in_chars {
        // SAFETY: `size_in_chars >= 1`.
        unsafe { ptr::write(buffer, 0) };
        return ERANGE;
    }
    for i in 0..pos {
        // SAFETY: `pos + 1 <= size_in_chars`.
        unsafe { ptr::write(buffer.add(i), tmp[pos - 1 - i]) };
    }
    // SAFETY: `pos < size_in_chars`.
    unsafe { ptr::write(buffer.add(pos), 0) };
    0
});

fn digit_value(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some(u32::from(b - b'0')),
        b'a'..=b'z' => Some(u32::from(b - b'a') + 10),
        b'A'..=b'Z' => Some(u32::from(b - b'A') + 10),
        _ => None,
    }
}

hcb8_abi_fn!(pub hle_strtoumax(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> u64 {
    if !is_valid_ptr(nptr) {
        if is_valid_mut_ptr(endptr) {
            // SAFETY: Valid guest output pointer.
            unsafe { ptr::write_unaligned(endptr, nptr) };
        }
        return 0;
    }
    let mut p = nptr;
    // Skip ASCII whitespace.
    loop {
        // SAFETY: Reading bounded C string from guest memory.
        let b = unsafe { ptr::read(p) };
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
            // SAFETY: Advancing past whitespace byte.
            p = unsafe { p.add(1) };
        } else {
            break;
        }
    }
    let mut neg = false;
    // SAFETY: Reading sign byte.
    let first = unsafe { ptr::read(p) };
    if first == b'-' {
        neg = true;
        // SAFETY: Advancing past sign byte.
        p = unsafe { p.add(1) };
    } else if first == b'+' {
        // SAFETY: Advancing past sign byte.
        p = unsafe { p.add(1) };
    }

    let mut eff_base = if base == 0 {
        0u32
    } else if (2..=36).contains(&base) {
        base as u32
    } else {
        if is_valid_mut_ptr(endptr) {
            // SAFETY: Valid guest output pointer.
            unsafe { ptr::write_unaligned(endptr, nptr) };
        }
        return 0;
    };

    // SAFETY: Inspecting prefix byte(s).
    let b0 = unsafe { ptr::read(p) };
    if eff_base == 0 || eff_base == 16 {
        if b0 == b'0' {
            // SAFETY: Reading character after leading '0'.
            let b1 = unsafe { ptr::read(p.add(1)) };
            if b1 == b'x' || b1 == b'X' {
                // SAFETY: Reading character after "0x".
                let b2 = unsafe { ptr::read(p.add(2)) };
                if digit_value(b2).is_some_and(|d| d < 16) {
                    // SAFETY: Consuming "0x" prefix.
                    p = unsafe { p.add(2) };
                    eff_base = 16;
                } else if eff_base == 0 {
                    eff_base = 8;
                }
            } else if eff_base == 0 {
                eff_base = 8;
            }
        } else if eff_base == 0 {
            eff_base = 10;
        }
    }

    let base_u64 = u64::from(eff_base);
    let mut acc = 0u64;
    let mut overflow = false;
    let mut any = false;
    loop {
        // SAFETY: Reading digit byte.
        let b = unsafe { ptr::read(p) };
        let Some(d) = digit_value(b).filter(|&d| d < eff_base) else {
            break;
        };
        any = true;
        match acc.checked_mul(base_u64).and_then(|v| v.checked_add(u64::from(d))) {
            Some(next) => acc = next,
            None => overflow = true,
        }
        // SAFETY: Advancing past consumed digit.
        p = unsafe { p.add(1) };
    }
    if is_valid_mut_ptr(endptr) {
        let end = if any { p } else { nptr };
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(endptr, end) };
    }
    if !any {
        return 0;
    }
    if overflow {
        u64::MAX
    } else if neg {
        acc.wrapping_neg()
    } else {
        acc
    }
});

hcb8_abi_fn!(pub hle_wctomb(mbchar: *mut u8, wchar: u16) -> i32 {
    if !is_valid_mut_ptr(mbchar) {
        // C locale / UTF-8 has no shift state.
        return 0;
    }
    let Some(ch) = char::from_u32(u32::from(wchar)) else {
        return -1;
    };
    let mut buf = [0u8; 4];
    let encoded = ch.encode_utf8(&mut buf).as_bytes();
    // SAFETY: Caller supplies at least `MB_CUR_MAX` writable bytes.
    unsafe { ptr::copy_nonoverlapping(encoded.as_ptr(), mbchar, encoded.len()) };
    encoded.len() as i32
});

hcb8_abi_fn!(pub hle_mbsrchr(s: *const u8, c: u32) -> *mut u8 {
    if !is_valid_ptr(s) {
        return ptr::null_mut();
    }
    let target = (c & 0xFF) as u8;
    let mut last: *mut u8 = ptr::null_mut();
    let mut p = s;
    for _ in 0..1_048_576 {
        // SAFETY: Reading bounded C string byte.
        let b = unsafe { ptr::read(p) };
        if b == target {
            last = p.cast_mut();
        }
        if b == 0 {
            break;
        }
        // SAFETY: Advancing within NUL-terminated string.
        p = unsafe { p.add(1) };
    }
    last
});

hcb8_abi_fn!(pub hle_wcsspn(s: *const u16, accept: *const u16) -> usize {
    if !is_valid_ptr(s) || !is_valid_ptr(accept) {
        return 0;
    }
    let mut accept_units = Vec::new();
    for i in 0..65_536usize {
        // SAFETY: Bounded scan of NUL-terminated UTF-16 string.
        let u = unsafe { ptr::read_unaligned(accept.add(i)) };
        if u == 0 {
            break;
        }
        accept_units.push(u);
    }
    let mut count = 0usize;
    for i in 0..1_048_576usize {
        // SAFETY: Bounded scan of NUL-terminated UTF-16 string.
        let u = unsafe { ptr::read_unaligned(s.add(i)) };
        if u == 0 || !accept_units.contains(&u) {
            break;
        }
        count += 1;
    }
    count
});

hcb8_abi_fn!(pub hle_ftime64_s(timeptr: *mut u8) -> i32 {
    if !is_valid_mut_ptr(timeptr) {
        return EINVAL;
    }
    let (secs, ms) = unix_now_ms();
    // SAFETY: `__timeb64` is 16 bytes: time(i64@0), millitm(u16@8), timezone(i16@10), dstflag(i16@12).
    unsafe {
        ptr::write_bytes(timeptr, 0, 16);
        ptr::write_unaligned(timeptr.cast::<i64>(), secs);
        ptr::write_unaligned(timeptr.add(8).cast::<u16>(), ms);
    }
    0
});

hcb8_abi_fn!(pub hle_time32(dest_time: *mut i32) -> i32 {
    let (secs, _) = unix_now_ms();
    let t = secs as i32;
    if is_valid_mut_ptr(dest_time) {
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(dest_time, t) };
    }
    t
});

hcb8_abi_fn!(pub hle_fflush_nolock(_stream: *mut c_void) -> i32 {
    0
});

hcb8_abi_fn!(pub hle_sopen(
    filename: *const u8,
    oflag: i32,
    _shflag: i32,
    pmode: i32,
) -> i32 {
    let Some(path) = (unsafe { read_cstr_bounded(filename, 4096) }).filter(|s| !s.is_empty())
    else {
        return -1;
    };
    let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is NUL-terminated UTF-16 and delegates to the active CRT fd table.
    unsafe { super::cli_batch8_ext::hle_crt_wopen(wide.as_ptr(), oflag, pmode) }
});

hcb8_abi_fn!(pub hle_wsopen(
    filename: *const u16,
    oflag: i32,
    _shflag: i32,
    pmode: i32,
) -> i32 {
    // SAFETY: Delegates directly to `cli_batch8_ext::hle_crt_wopen` (connected to runtime fd table).
    unsafe { super::cli_batch8_ext::hle_crt_wopen(filename, oflag, pmode) }
});

hcb8_abi_fn!(pub hle_wcreat(filename: *const u16, pmode: i32) -> i32 {
    // `_O_WRONLY | _O_CREAT | _O_TRUNC` = `0x0001 | 0x0100 | 0x0200`.
    const O_CREAT_TRUNC_WRONLY: i32 = 0x0301;
    // SAFETY: Delegates directly to `cli_batch8_ext::hle_crt_wopen`.
    unsafe { super::cli_batch8_ext::hle_crt_wopen(filename, O_CREAT_TRUNC_WRONLY, pmode) }
});

hcb8_abi_fn!(pub hle_wfreopen(
    _path: *const u16,
    _mode: *const u16,
    _stream: *mut c_void,
) -> *mut c_void {
    ptr::null_mut()
});

hcb8_abi_fn!(pub hle_wtmpnam_s(buffer: *mut u16, size_in_chars: usize) -> i32 {
    if is_valid_mut_ptr(buffer) && size_in_chars > 0 {
        // SAFETY: `size_in_chars >= 1`.
        unsafe { ptr::write_unaligned(buffer, 0) };
    }
    EINVAL
});

hcb8_abi_fn!(pub hle_wspawnvp(
    _mode: i32,
    _cmdname: *const u16,
    _argv: *const *const u16,
) -> isize {
    set_last_error(ERROR_ACCESS_DENIED);
    -1
});

hcb8_abi_fn!(pub hle_wspawnvpe(
    _mode: i32,
    _cmdname: *const u16,
    _argv: *const *const u16,
    _envp: *const *const u16,
) -> isize {
    set_last_error(ERROR_ACCESS_DENIED);
    -1
});

// ---- 4. crypt32.dll ----

hcb8_abi_fn!(pub hle_cert_create_self_sign_certificate(
    _h_prov: usize,
    _p_subject_issuer_blob: *const c_void,
    _dw_flags: u32,
    _p_key_prov_info: *const c_void,
    _p_sig_alg: *const c_void,
    _p_start_time: *const c_void,
    _p_end_time: *const c_void,
    _p_extensions: *const c_void,
) -> *mut c_void {
    set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
});

hcb8_abi_fn!(pub hle_cert_str_to_name_a(
    _dw_cert_encoding_type: u32,
    _psz_x500: *const u8,
    _dw_str_type: u32,
    _pv_reserved: *mut c_void,
    _pb_encoded: *mut u8,
    _pcb_encoded: *mut u32,
    _ppsz_error: *mut *const u8,
) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

hcb8_abi_fn!(pub hle_crypt_encode_object_ex(
    _dw_cert_encoding_type: u32,
    _lpsz_struct_type: *const u8,
    _pv_struct_info: *const c_void,
    _dw_flags: u32,
    _p_encode_para: *const c_void,
    _pv_encoded: *mut c_void,
    _pcb_encoded: *mut u32,
) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// ---- 5. gdi32.dll ----

hcb8_abi_fn!(pub hle_add_font_mem_resource_ex(
    pb_font: *const u8,
    cb_font: u32,
    _pdv: *mut c_void,
    pc_fonts: *mut u32,
) -> *mut c_void {
    if !is_valid_ptr(pb_font) || cb_font == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let h = NEXT_FONT_MEM_HANDLE.fetch_add(1, Ordering::Relaxed);
    if is_valid_mut_ptr(pc_fonts) {
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(pc_fonts, 1) };
    }
    set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

hcb8_abi_fn!(pub hle_remove_font_mem_resource_ex(fh: *mut c_void) -> i32 {
    let val = fh as usize;
    if (FONT_MEM_HANDLE_BASE..=FONT_MEM_HANDLE_LIMIT).contains(&val) {
        set_last_error(ERROR_SUCCESS);
        1
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        0
    }
});

hcb8_abi_fn!(pub hle_get_dib_color_table(
    _hdc: *mut c_void,
    _i_start: u32,
    _c_entries: u32,
    _prgbq: *mut c_void,
) -> u32 {
    0
});

// ---- 6. ncrypt.dll ----

hcb8_abi_fn!(pub hle_ncrypt_import_key(
    _h_provider: usize,
    _h_import_key: usize,
    _psz_blob_type: *const u16,
    _p_parameter_list: *const c_void,
    ph_key: *mut usize,
    _pb_data: *const u8,
    _cb_data: u32,
    _dw_flags: u32,
) -> i32 {
    if is_valid_mut_ptr(ph_key) {
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(ph_key, 0) };
    }
    NTE_NOT_SUPPORTED
});

// ---- 7. ole32.dll ----

hcb8_abi_fn!(pub hle_co_allow_set_foreground_window(
    _p_unk: *mut c_void,
    _lpv_reserved: *mut c_void,
) -> i32 {
    S_OK
});

hcb8_abi_fn!(pub hle_ole_load_from_stream(
    _p_stm: *mut c_void,
    _iid_interface: *const c_void,
    ppv_obj: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv_obj) {
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(ppv_obj, ptr::null_mut()) };
    }
    E_NOTIMPL
});

hcb8_abi_fn!(pub hle_ole_save_to_stream(_p_pstm: *mut c_void, _p_stm: *mut c_void) -> i32 {
    E_NOTIMPL
});

// ---- 8. oleaut32.dll ----

hcb8_abi_fn!(pub hle_ole_create_property_frame(
    _hwnd_owner: *mut c_void,
    _x: u32,
    _y: u32,
    _lpsz_caption: *const u16,
    _c_objects: u32,
    _pp_unk: *mut *mut c_void,
    _c_pages: u32,
    _p_page_clsid: *const c_void,
    _lcid: u32,
    _dw_reserved: u32,
    _pv_reserved: *mut c_void,
) -> i32 {
    E_NOTIMPL
});

// ---- 9. secur32.dll / sspicli.dll ----

hcb8_abi_fn!(pub hle_set_context_attributes_a(
    _ph_context: *mut c_void,
    _ul_attribute: u32,
    _p_buffer: *mut c_void,
    _cb_buffer: u32,
) -> i32 {
    SEC_E_UNSUPPORTED_FUNCTION
});

// ---- 10. shlwapi.dll ----

hcb8_abi_fn!(pub hle_str_ret_to_str_w(
    pstr: *const u8,
    pidl: *const u8,
    ppsz: *mut *mut u16,
) -> i32 {
    if !is_valid_mut_ptr(ppsz) {
        return E_POINTER;
    }
    // SAFETY: `ppsz` is valid writable guest pointer.
    unsafe { ptr::write_unaligned(ppsz, ptr::null_mut()) };
    if !is_valid_ptr(pstr) {
        return E_POINTER;
    }
    // SAFETY: `STRRET` starts with `uType: u32` at offset 0 and union payload at offset 8 (x64).
    let u_type = unsafe { ptr::read_unaligned(pstr.cast::<u32>()) };
    let text = match u_type {
        STRRET_WSTR => {
            // SAFETY: Union arm `pOleStr: *mut u16` at offset 8 on x64.
            let wptr = unsafe { ptr::read_unaligned(pstr.add(8).cast::<*const u16>()) };
            match unsafe { super::read_wstr_bounded(wptr, 32_768) } {
                Some(s) => s,
                None => return E_POINTER,
            }
        }
        STRRET_OFFSET => {
            if !is_valid_ptr(pidl) {
                return E_POINTER;
            }
            // SAFETY: Union arm `uOffset: u32` at offset 8 on x64.
            let off = unsafe { ptr::read_unaligned(pstr.add(8).cast::<u32>()) } as usize;
            // SAFETY: Bounded C string read relative to `pidl`.
            match unsafe { read_cstr_bounded(pidl.add(off), 32_768) } {
                Some(s) => s,
                None => return E_POINTER,
            }
        }
        STRRET_CSTR => {
            // SAFETY: Union arm `cStr: [u8; 260]` at offset 8 on x64.
            match unsafe { read_cstr_bounded(pstr.add(8), 260) } {
                Some(s) => s,
                None => return E_POINTER,
            }
        }
        _ => return E_NOTIMPL,
    };
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let bytes = units.len() * 2;
    let mem = default_os_ext().com.task_mem_alloc(bytes, None);
    if mem.is_null() {
        return E_OUTOFMEMORY;
    }
    // SAFETY: `mem` points to `bytes` writable bytes allocated by `task_mem_alloc`.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr().cast::<u8>(), mem.cast::<u8>(), bytes);
        ptr::write_unaligned(ppsz, mem.cast::<u16>());
    }
    S_OK
});

// ---- 11. user32.dll ----

hcb8_abi_fn!(pub hle_draw_icon(
    _hdc: *mut c_void,
    _x: i32,
    _y: i32,
    _h_icon: *mut c_void,
) -> i32 {
    1
});

// ---- 12. usp10.dll ----

hcb8_abi_fn!(pub hle_script_free_cache(psc: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(psc) {
        // SAFETY: Valid guest cache handle slot.
        unsafe { ptr::write_unaligned(psc, ptr::null_mut()) };
    }
    S_OK
});

hcb8_abi_fn!(pub hle_script_itemize(
    _pwc_in_chars: *const u16,
    c_in_chars: i32,
    c_max_items: i32,
    _ps_control: *const c_void,
    _ps_state: *const c_void,
    p_items: *mut u8,
    pc_items: *mut i32,
) -> i32 {
    if c_max_items < 1 {
        return E_OUTOFMEMORY;
    }
    if !is_valid_mut_ptr(p_items) || !is_valid_mut_ptr(pc_items) {
        return E_POINTER;
    }
    let char_count = c_in_chars.max(0);
    // `SCRIPT_ITEM` is 8 bytes: `iCharPos: i32` + `SCRIPT_ANALYSIS: u32`.
    // MSDN requires `cMaxItems + 1` slots with a trailing sentinel item at `cInChars`.
    // SAFETY: Caller supplies at least 2 `SCRIPT_ITEM` entries (16 bytes).
    unsafe {
        ptr::write_bytes(p_items, 0, 16);
        ptr::write_unaligned(p_items.add(8).cast::<i32>(), char_count);
        ptr::write_unaligned(pc_items, 1);
    }
    S_OK
});

hcb8_abi_fn!(pub hle_script_shape(
    _hdc: *mut c_void,
    _psc: *mut *mut c_void,
    _pwc_chars: *const u16,
    _c_chars: i32,
    _c_max_glyphs: i32,
    _psa: *mut c_void,
    _pw_out_glyphs: *mut u16,
    _pw_log_clust: *mut u16,
    _psva: *mut c_void,
    pc_glyphs: *mut i32,
) -> i32 {
    if is_valid_mut_ptr(pc_glyphs) {
        // SAFETY: Valid guest output pointer.
        unsafe { ptr::write_unaligned(pc_glyphs, 0) };
    }
    USP_E_SCRIPT_NOT_IN_FONT
});

hcb8_abi_fn!(pub hle_script_place(
    _hdc: *mut c_void,
    _psc: *mut *mut c_void,
    _pw_glyphs: *const u16,
    _c_glyphs: i32,
    _psva: *const c_void,
    _psa: *mut c_void,
    _pi_advance: *mut i32,
    _p_goffset: *mut c_void,
    _p_abc: *mut c_void,
) -> i32 {
    E_NOTIMPL
});

// ---- 13. avicap32.dll (Video for Windows capture boundary) ----

hcb8_abi_fn!(pub hle_cap_create_capture_window_a(
    _lpsz_window_name: *const u8,
    _dw_style: u32,
    _x: i32,
    _y: i32,
    _n_width: i32,
    _n_height: i32,
    _hwnd_parent: *mut c_void,
    _n_id: i32,
) -> *mut c_void {
    set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
});

hcb8_abi_fn!(pub hle_cap_get_driver_description_a(
    _w_driver_index: u32,
    _lpsz_name: *mut u8,
    _cb_name: i32,
    _lpsz_ver: *mut u8,
    _cb_ver: i32,
) -> i32 {
    0
});

// ---- Dispatch ----

/// Classifies whether `(canonical_dll, sym_name)` is handled by `human_cpp_batch8`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match canonical.as_str() {
        AVICAP32_DLL => match sym_name {
            "capCreateCaptureWindowA" => hle_cap_create_capture_window_a as *const () as usize,
            "capGetDriverDescriptionA" => hle_cap_get_driver_description_a as *const () as usize,
            _ => return None,
        },
        ADVAPI32_DLL => match sym_name {
            "GetCurrentHwProfileW" => hle_get_current_hw_profile_w as *const () as usize,
            _ => return None,
        },
        KERNEL32_DLL | KERNELBASE_DLL => match sym_name {
            "GetComputerNameA" => hle_get_computer_name_a as *const () as usize,
            "Wow64DisableWow64FsRedirection" => {
                hle_wow64_disable_wow64_fs_redirection as *const () as usize
            }
            "Wow64RevertWow64FsRedirection" => {
                hle_wow64_revert_wow64_fs_redirection as *const () as usize
            }
            _ => return None,
        },
        UCRTBASE_DLL | MSVCRT_DLL => match sym_name {
            "_ui64toa_s" => hle_ui64toa_s as *const () as usize,
            "strtoumax" => hle_strtoumax as *const () as usize,
            "wctomb" => hle_wctomb as *const () as usize,
            "_mbsrchr" => hle_mbsrchr as *const () as usize,
            "wcsspn" => hle_wcsspn as *const () as usize,
            "_ftime64_s" => hle_ftime64_s as *const () as usize,
            "_time32" => hle_time32 as *const () as usize,
            "_fflush_nolock" => hle_fflush_nolock as *const () as usize,
            "_sopen" => hle_sopen as *const () as usize,
            "_wsopen" => hle_wsopen as *const () as usize,
            "_wcreat" => hle_wcreat as *const () as usize,
            "_wfreopen" => hle_wfreopen as *const () as usize,
            "_wtmpnam_s" => hle_wtmpnam_s as *const () as usize,
            "_wspawnvp" => hle_wspawnvp as *const () as usize,
            "_wspawnvpe" => hle_wspawnvpe as *const () as usize,
            _ => return None,
        },
        CRYPT32_DLL => match sym_name {
            "CertCreateSelfSignCertificate" => {
                hle_cert_create_self_sign_certificate as *const () as usize
            }
            "CertStrToNameA" => hle_cert_str_to_name_a as *const () as usize,
            "CryptEncodeObjectEx" => hle_crypt_encode_object_ex as *const () as usize,
            _ => return None,
        },
        GDI32_DLL => match sym_name {
            "AddFontMemResourceEx" => hle_add_font_mem_resource_ex as *const () as usize,
            "RemoveFontMemResourceEx" => hle_remove_font_mem_resource_ex as *const () as usize,
            "GetDIBColorTable" => hle_get_dib_color_table as *const () as usize,
            _ => return None,
        },
        NCRYPT_DLL => match sym_name {
            "NCryptImportKey" => hle_ncrypt_import_key as *const () as usize,
            _ => return None,
        },
        OLE32_DLL => match sym_name {
            "CoAllowSetForegroundWindow" => {
                hle_co_allow_set_foreground_window as *const () as usize
            }
            "OleLoadFromStream" => hle_ole_load_from_stream as *const () as usize,
            "OleSaveToStream" => hle_ole_save_to_stream as *const () as usize,
            _ => return None,
        },
        OLEAUT32_DLL => match sym_name {
            "OleCreatePropertyFrame" => hle_ole_create_property_frame as *const () as usize,
            _ => return None,
        },
        SECUR32_DLL | SSPICLI_DLL => match sym_name {
            "SetContextAttributesA" => hle_set_context_attributes_a as *const () as usize,
            _ => return None,
        },
        SHLWAPI_DLL => match sym_name {
            "StrRetToStrW" => hle_str_ret_to_str_w as *const () as usize,
            _ => return None,
        },
        USER32_DLL => match sym_name {
            "DrawIcon" => hle_draw_icon as *const () as usize,
            _ => return None,
        },
        USP10_DLL => match sym_name {
            "ScriptFreeCache" => hle_script_free_cache as *const () as usize,
            "ScriptItemize" => hle_script_itemize as *const () as usize,
            "ScriptShape" => hle_script_shape as *const () as usize,
            "ScriptPlace" => hle_script_place as *const () as usize,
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
    fn all_37_ffmpeg_imports_resolve_and_classify() {
        let syms = [
            (AVICAP32_DLL, "capCreateCaptureWindowA"),
            (AVICAP32_DLL, "capGetDriverDescriptionA"),
            (ADVAPI32_DLL, "GetCurrentHwProfileW"),
            (KERNEL32_DLL, "GetComputerNameA"),
            (KERNEL32_DLL, "Wow64DisableWow64FsRedirection"),
            (KERNEL32_DLL, "Wow64RevertWow64FsRedirection"),
            (UCRTBASE_DLL, "_ui64toa_s"),
            (UCRTBASE_DLL, "strtoumax"),
            (UCRTBASE_DLL, "wctomb"),
            (UCRTBASE_DLL, "_mbsrchr"),
            (UCRTBASE_DLL, "wcsspn"),
            (UCRTBASE_DLL, "_ftime64_s"),
            (UCRTBASE_DLL, "_time32"),
            (UCRTBASE_DLL, "_fflush_nolock"),
            (UCRTBASE_DLL, "_sopen"),
            (UCRTBASE_DLL, "_wsopen"),
            (UCRTBASE_DLL, "_wcreat"),
            (UCRTBASE_DLL, "_wfreopen"),
            (UCRTBASE_DLL, "_wtmpnam_s"),
            (UCRTBASE_DLL, "_wspawnvp"),
            (UCRTBASE_DLL, "_wspawnvpe"),
            (CRYPT32_DLL, "CertCreateSelfSignCertificate"),
            (CRYPT32_DLL, "CertStrToNameA"),
            (CRYPT32_DLL, "CryptEncodeObjectEx"),
            (GDI32_DLL, "AddFontMemResourceEx"),
            (GDI32_DLL, "RemoveFontMemResourceEx"),
            (GDI32_DLL, "GetDIBColorTable"),
            (NCRYPT_DLL, "NCryptImportKey"),
            (OLE32_DLL, "CoAllowSetForegroundWindow"),
            (OLE32_DLL, "OleLoadFromStream"),
            (OLE32_DLL, "OleSaveToStream"),
            (OLEAUT32_DLL, "OleCreatePropertyFrame"),
            (SECUR32_DLL, "SetContextAttributesA"),
            (SHLWAPI_DLL, "StrRetToStrW"),
            (USER32_DLL, "DrawIcon"),
            (USP10_DLL, "ScriptFreeCache"),
            (USP10_DLL, "ScriptItemize"),
            (USP10_DLL, "ScriptShape"),
            (USP10_DLL, "ScriptPlace"),
        ];
        assert_eq!(syms.len(), 39);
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
    fn ui64toa_strtoumax_wcsspn_mbsrchr_wctomb_work() {
        let mut buf = [0u8; 32];
        // SAFETY: `buf` is valid writable memory.
        unsafe {
            assert_eq!(
                hle_ui64toa_s(0xDEAD_BEEF, buf.as_mut_ptr(), buf.len(), 16),
                0
            );
            assert_eq!(&buf[..8], b"deadbeef");
            assert_eq!(buf[8], 0);
            assert_eq!(hle_ui64toa_s(42, buf.as_mut_ptr(), 2, 10), ERANGE);
            assert_eq!(hle_ui64toa_s(42, buf.as_mut_ptr(), buf.len(), 1), EINVAL);

            let hex = b"  0x1aF!\0";
            let mut end: *const u8 = ptr::null();
            assert_eq!(hle_strtoumax(hex.as_ptr(), &mut end, 0), 0x1AF);
            assert_eq!(ptr::read(end), b'!');

            let ovf = b"999999999999999999999999999999\0";
            assert_eq!(hle_strtoumax(ovf.as_ptr(), ptr::null_mut(), 10), u64::MAX);

            let s = b"ab/cd/ef\0";
            let hit = hle_mbsrchr(s.as_ptr(), u32::from(b'/'));
            assert_eq!(hit.offset_from(s.as_ptr()), 5);

            let ws: Vec<u16> = "aaabbbccc".encode_utf16().chain(Some(0)).collect();
            let acc: Vec<u16> = "ab".encode_utf16().chain(Some(0)).collect();
            assert_eq!(hle_wcsspn(ws.as_ptr(), acc.as_ptr()), 6);

            let mut mb = [0u8; 4];
            assert_eq!(hle_wctomb(mb.as_mut_ptr(), u16::from(b'Z')), 1);
            assert_eq!(mb[0], b'Z');
            assert_eq!(hle_wctomb(ptr::null_mut(), 0), 0);
        }
    }

    #[test]
    fn hw_profile_computer_name_time_and_uniscribe() {
        let _guard = lock_global_os_ext_for_test();
        let mut prof = [0xCCu8; HW_PROFILE_INFOW_BYTES];
        let mut comp = [0u8; 64];
        let mut comp_len: u32 = comp.len() as u32;
        let mut tb = [0u8; 16];
        let mut t32 = 0i32;
        let mut items = [0xAAu8; 16];
        let mut n_items = 0i32;
        let mut cache: *mut c_void = 0x12345 as *mut c_void;

        // SAFETY: All pointers reference live stack buffers of the exact required sizes.
        unsafe {
            assert_eq!(hle_get_current_hw_profile_w(prof.as_mut_ptr().cast()), 1);
            assert_eq!(
                ptr::read_unaligned(prof.as_ptr().cast::<u32>()),
                DOCKINFO_DOCKED
            );

            assert_eq!(hle_get_computer_name_a(comp.as_mut_ptr(), &mut comp_len), 1);
            assert_eq!(comp_len as usize, SANDBOX_COMPUTERNAME.len());
            assert_eq!(&comp[..SANDBOX_COMPUTERNAME.len()], SANDBOX_COMPUTERNAME);

            assert_eq!(hle_ftime64_s(tb.as_mut_ptr()), 0);
            assert!(ptr::read_unaligned(tb.as_ptr().cast::<i64>()) > 1_700_000_000);
            assert!(hle_time32(&mut t32) != 0);

            assert_eq!(hle_script_free_cache(&mut cache), S_OK);
            assert!(cache.is_null());

            assert_eq!(
                hle_script_itemize(
                    ptr::null(),
                    12,
                    4,
                    ptr::null(),
                    ptr::null(),
                    items.as_mut_ptr(),
                    &mut n_items,
                ),
                S_OK
            );
            assert_eq!(n_items, 1);
            assert_eq!(ptr::read_unaligned(items.as_ptr().add(8).cast::<i32>()), 12);

            let dummy = [1u8; 4];
            let mut count = 0u32;
            let h = hle_add_font_mem_resource_ex(dummy.as_ptr(), 4, ptr::null_mut(), &mut count);
            assert!(!h.is_null());
            assert_eq!(count, 1);
            assert_eq!(hle_remove_font_mem_resource_ex(h), 1);
        }
    }

    #[test]
    fn str_ret_to_str_w_decodes_cstr_and_wstr() {
        let _guard = lock_global_os_ext_for_test();
        let mut strret = [0u8; 272];
        // SAFETY: Valid stack buffer matching STRRET layout on x64.
        unsafe {
            ptr::write_unaligned(strret.as_mut_ptr().cast::<u32>(), STRRET_CSTR);
            let txt = b"ffmpeg-test\0";
            ptr::copy_nonoverlapping(txt.as_ptr(), strret.as_mut_ptr().add(8), txt.len());
            let mut out: *mut u16 = ptr::null_mut();
            assert_eq!(
                hle_str_ret_to_str_w(strret.as_ptr(), ptr::null(), &mut out),
                S_OK
            );
            assert!(!out.is_null());
            let got = super::super::read_wstr_bounded(out, 64).expect("decoded string");
            assert_eq!(got, "ffmpeg-test");
        }
    }
}
