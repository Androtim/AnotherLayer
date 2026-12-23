//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch9`) closing focused Win32,
//! GDI32, Advapi32, Userenv, UCRT/MSVCRT, Crypt32, MFPlat, and MSVCP140 exports surfaced
//! while bringing up unmodified strictly permissive Win64 desktop GUI applications
//! (including multi-DLL SDL2 and PDFium apps) on Linux Wayland for Entry #332.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
#[cfg(test)]
use std::alloc::alloc_zeroed;
use std::alloc::{dealloc, Layout};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;

const ERROR_SUCCESS: u32 = 0;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NONE_MAPPED: u32 = 1332;
const CRYPT_E_NO_MATCH: u32 = 0x8009_2009;
const CRYPT_E_BAD_MSG: u32 = 0x8009_200D;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const MAX_SCAN_UNITS: usize = 32_768;
const MAX_SPLIT_LEN: usize = 4096;

#[inline]
fn set_last_error(code: u32) {
    super::default_os_ext()
        .godot_user32_batch6
        .set_last_error(code);
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[cfg(target_arch = "x86_64")]
macro_rules! b9_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b9_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

unsafe fn read_wstr_bounded(ptr: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = ptr::read_unaligned(ptr.add(i));
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

unsafe fn read_wunits_bounded(ptr: *const u16, max_units: usize) -> Option<Vec<u16>> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = ptr::read_unaligned(ptr.add(i));
        if u == 0 {
            return Some(units);
        }
        units.push(u);
    }
    None
}

unsafe fn read_cstr_bounded(ptr: *const u8, max_bytes: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        let b = ptr::read_unaligned(ptr.add(i));
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    None
}

unsafe fn write_wstr_exact(dst: *mut u16, cap_units: usize, src: &[u16]) -> bool {
    if cap_units == 0 || src.len() + 1 > cap_units || !is_valid_mut_ptr(dst) {
        return false;
    }
    for (i, &u) in src.iter().enumerate() {
        ptr::write_unaligned(dst.add(i), u);
    }
    ptr::write_unaligned(dst.add(src.len()), 0);
    true
}

// Track heap allocations created by Crypt32 helpers so CryptMemFree can safely free them.
fn crypt_allocs() -> &'static Mutex<HashMap<usize, Layout>> {
    static MAP: OnceLock<Mutex<HashMap<usize, Layout>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

// ---- user32.dll ----

b9_abi_fn!(pub hle_set_sys_colors(
    c_elements: i32,
    lpa_elements: *const i32,
    lpa_rgb_values: *const u32,
) -> i32 {
    if c_elements < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if c_elements > 0 && (!is_valid_ptr(lpa_elements) || !is_valid_ptr(lpa_rgb_values)) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- gdi32.dll ----

b9_abi_fn!(pub hle_get_text_face_w(
    hdc: *mut c_void,
    c: i32,
    lp_name: *mut u16,
) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let face: Vec<u16> = "Segoe UI".encode_utf16().collect();
    let needed = (face.len() + 1) as i32;
    if lp_name.is_null() || c <= 0 {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_mut_ptr(lp_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cap = (c as usize).saturating_sub(1);
    let copy_len = face.len().min(cap);
    unsafe {
        for (i, &u) in face[..copy_len].iter().enumerate() {
            ptr::write_unaligned(lp_name.add(i), u);
        }
        ptr::write_unaligned(lp_name.add(copy_len), 0);
    }
    set_last_error(ERROR_SUCCESS);
    (copy_len + 1) as i32
});

b9_abi_fn!(pub hle_set_abort_proc(hdc: *mut c_void, _proc_ptr: *const c_void) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return -1; // SP_ERROR
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- advapi32.dll ----

b9_abi_fn!(pub hle_lookup_account_name_w(
    _lp_system_name: *const u16,
    lp_account_name: *const u16,
    sid: *mut u8,
    cb_sid: *mut u32,
    referenced_domain_name: *mut u16,
    cch_referenced_domain_name: *mut u32,
    pe_use: *mut u32,
) -> i32 {
    if !is_valid_ptr(lp_account_name)
        || !is_valid_mut_ptr(cb_sid)
        || !is_valid_mut_ptr(cch_referenced_domain_name)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(account) = (unsafe { read_wstr_bounded(lp_account_name, 512) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let lower = account.to_ascii_lowercase();
    // Deterministic sandboxed SIDs (S-1-5-21-...-1000 or well-known S-1-5-18 SYSTEM / S-1-1-0 Everyone).
    let (sid_bytes, domain, sid_use): (&[u8], &str, u32) = match lower.as_str() {
        "system" | "nt authority\\system" | "local system" => (
            &[1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0],
            "NT AUTHORITY",
            5, // SidTypeWellKnownGroup
        ),
        "everyone" => (
            &[1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            "",
            5,
        ),
        "administrators" | "builtin\\administrators" => (
            &[1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 32, 2, 0, 0],
            "BUILTIN",
            4, // SidTypeAlias
        ),
        "" => {
            set_last_error(ERROR_NONE_MAPPED);
            return 0;
        }
        _ => (
            &[
                1, 5, 0, 0, 0, 0, 0, 5, 21, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 232, 3,
                0, 0,
            ],
            "ANOTHERLAYER",
            1, // SidTypeUser
        ),
    };
    let domain_u16: Vec<u16> = domain.encode_utf16().collect();
    let req_sid = sid_bytes.len() as u32;
    let req_dom = (domain_u16.len() + 1) as u32;

    let avail_sid = unsafe { ptr::read_unaligned(cb_sid) };
    let avail_dom = unsafe { ptr::read_unaligned(cch_referenced_domain_name) };
    unsafe {
        ptr::write_unaligned(cb_sid, req_sid);
        ptr::write_unaligned(cch_referenced_domain_name, req_dom);
    }
    if avail_sid < req_sid || avail_dom < req_dom || sid.is_null() || referenced_domain_name.is_null()
    {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_mut_ptr(sid) || !is_valid_mut_ptr(referenced_domain_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(sid_bytes.as_ptr(), sid, sid_bytes.len());
        let _ = write_wstr_exact(referenced_domain_name, avail_dom as usize, &domain_u16);
        if is_valid_mut_ptr(pe_use) {
            ptr::write_unaligned(pe_use, sid_use);
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

b9_abi_fn!(pub hle_register_service_ctrl_handler_w(
    _lp_service_name: *const u16,
    _lp_handler_proc: *const c_void,
) -> *mut c_void {
    // Desktop sandbox is not a Windows service control manager session.
    set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

// ---- userenv.dll ----

b9_abi_fn!(pub hle_expand_environment_strings_for_user_w(
    _h_token: *mut c_void,
    lp_src: *const u16,
    lp_dest: *mut u16,
    dw_size: u32,
) -> i32 {
    if !is_valid_ptr(lp_src) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(src) = (unsafe { read_wstr_bounded(lp_src, MAX_SCAN_UNITS) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let expanded = expand_sandbox_env(&src);
    let units: Vec<u16> = expanded.encode_utf16().collect();
    if dw_size == 0 || !is_valid_mut_ptr(lp_dest) || (dw_size as usize) < units.len() + 1 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe {
        let _ = write_wstr_exact(lp_dest, dw_size as usize, &units);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

fn expand_sandbox_env(input: &str) -> String {
    let vars = [
        ("USERPROFILE", r"C:\Users\AnotherLayer"),
        ("HOMEPATH", r"\Users\AnotherLayer"),
        ("HOMEDRIVE", "C:"),
        ("APPDATA", r"C:\Users\AnotherLayer\AppData\Roaming"),
        ("LOCALAPPDATA", r"C:\Users\AnotherLayer\AppData\Local"),
        ("TEMP", r"C:\Users\AnotherLayer\AppData\Local\Temp"),
        ("TMP", r"C:\Users\AnotherLayer\AppData\Local\Temp"),
        ("SYSTEMROOT", r"C:\Windows"),
        ("WINDIR", r"C:\Windows"),
        ("PROGRAMDATA", r"C:\ProgramData"),
        ("PROGRAMFILES", r"C:\Program Files"),
        ("USERNAME", "AnotherLayer"),
        ("COMPUTERNAME", "ANOTHERLAYER"),
    ];
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '%' {
            if let Some(rel) = chars[i + 1..].iter().position(|&c| c == '%') {
                let name: String = chars[i + 1..i + 1 + rel].iter().collect();
                if let Some((_, val)) = vars.iter().find(|(k, _)| k.eq_ignore_ascii_case(&name)) {
                    out.push_str(val);
                    i += rel + 2;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// ---- ucrtbase.dll / msvcrt.dll ----

b9_abi_fn!(pub hle_strlwr(s: *mut u8) -> *mut u8 {
    if !is_valid_mut_ptr(s) {
        return s;
    }
    unsafe {
        let mut p = s;
        for _ in 0..MAX_SCAN_UNITS {
            let b = ptr::read_unaligned(p);
            if b == 0 {
                break;
            }
            if b.is_ascii_uppercase() {
                ptr::write_unaligned(p, b.to_ascii_lowercase());
            }
            p = p.add(1);
        }
    }
    s
});

b9_abi_fn!(pub hle_strupr(s: *mut u8) -> *mut u8 {
    if !is_valid_mut_ptr(s) {
        return s;
    }
    unsafe {
        let mut p = s;
        for _ in 0..MAX_SCAN_UNITS {
            let b = ptr::read_unaligned(p);
            if b == 0 {
                break;
            }
            if b.is_ascii_lowercase() {
                ptr::write_unaligned(p, b.to_ascii_uppercase());
            }
            p = p.add(1);
        }
    }
    s
});

b9_abi_fn!(pub hle_wctype(property: *const u8) -> u16 {
    let Some(name) = (unsafe { read_cstr_bounded(property, 64) }) else {
        return 0;
    };
    // Win32 CRT _ctype bitmask constants (ctype.h).
    match name.as_str() {
        "upper" => 0x0001,
        "lower" => 0x0002,
        "digit" => 0x0004,
        "space" => 0x0008,
        "punct" => 0x0010,
        "cntrl" => 0x0020,
        "blank" => 0x0040,
        "xdigit" => 0x0080,
        "alpha" => 0x0103,
        "alnum" => 0x0107,
        "print" => 0x01D7,
        "graph" => 0x0117,
        _ => 0,
    }
});

b9_abi_fn!(pub hle_wsplitpath_s(
    path: *const u16,
    drive: *mut u16,
    drive_count: usize,
    dir: *mut u16,
    dir_count: usize,
    fname: *mut u16,
    fname_count: usize,
    ext: *mut u16,
    ext_count: usize,
) -> i32 {
    if !is_valid_ptr(path) {
        return EINVAL;
    }
    let Some(units) = (unsafe { read_wunits_bounded(path, MAX_SPLIT_LEN) }) else {
        return EINVAL;
    };
    let (drv_s, rest) = if units.len() >= 2 && units[1] == b':' as u16 {
        (&units[..2], &units[2..])
    } else {
        (&units[..0], &units[..])
    };
    let last_sep = rest
        .iter()
        .rposition(|&u| u == b'\\' as u16 || u == b'/' as u16);
    let (dir_s, tail) = match last_sep {
        Some(idx) => (&rest[..=idx], &rest[idx + 1..]),
        None => (&rest[..0], rest),
    };
    let last_dot = tail.iter().rposition(|&u| u == b'.' as u16);
    let (name_s, ext_s) = match last_dot {
        Some(idx) => (&tail[..idx], &tail[idx..]),
        None => (tail, &tail[..0]),
    };

    let write_opt = |dst: *mut u16, cap: usize, part: &[u16]| -> i32 {
        if dst.is_null() {
            return if cap == 0 { 0 } else { EINVAL };
        }
        if !is_valid_mut_ptr(dst) || cap == 0 {
            return EINVAL;
        }
        if part.len() + 1 > cap {
            unsafe { ptr::write_unaligned(dst, 0) };
            return ERANGE;
        }
        unsafe {
            let _ = write_wstr_exact(dst, cap, part);
        }
        0
    };

    for (dst, cap, part) in [
        (drive, drive_count, drv_s),
        (dir, dir_count, dir_s),
        (fname, fname_count, name_s),
        (ext, ext_count, ext_s),
    ] {
        let rc = write_opt(dst, cap, part);
        if rc != 0 {
            return rc;
        }
    }
    0
});

static WMKTEMP_SEQ: AtomicU32 = AtomicU32::new(1);

b9_abi_fn!(pub hle_splitpath_s(
    path: *const u8,
    drive: *mut u8,
    drive_count: usize,
    dir: *mut u8,
    dir_count: usize,
    fname: *mut u8,
    fname_count: usize,
    ext: *mut u8,
    ext_count: usize,
) -> i32 {
    if !is_valid_ptr(path) {
        return EINVAL;
    }
    let mut bytes = Vec::new();
    for i in 0..MAX_SPLIT_LEN {
        let b = unsafe { ptr::read_unaligned(path.add(i)) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    if bytes.len() == MAX_SPLIT_LEN && unsafe { ptr::read_unaligned(path.add(MAX_SPLIT_LEN)) } != 0
    {
        return EINVAL;
    }
    let (drv_s, rest) = if bytes.len() >= 2 && bytes[1] == b':' {
        (&bytes[..2], &bytes[2..])
    } else {
        (&bytes[..0], &bytes[..])
    };
    let last_sep = rest.iter().rposition(|&b| b == b'\\' || b == b'/');
    let (dir_s, tail) = match last_sep {
        Some(idx) => (&rest[..=idx], &rest[idx + 1..]),
        None => (&rest[..0], rest),
    };
    let last_dot = tail.iter().rposition(|&b| b == b'.');
    let (name_s, ext_s) = match last_dot {
        Some(idx) => (&tail[..idx], &tail[idx..]),
        None => (tail, &tail[..0]),
    };

    let write_opt = |dst: *mut u8, cap: usize, part: &[u8]| -> i32 {
        if dst.is_null() {
            return if cap == 0 { 0 } else { EINVAL };
        }
        if !is_valid_mut_ptr(dst) || cap == 0 {
            return EINVAL;
        }
        if part.len() + 1 > cap {
            unsafe { ptr::write_unaligned(dst, 0) };
            return ERANGE;
        }
        unsafe {
            ptr::copy_nonoverlapping(part.as_ptr(), dst, part.len());
            ptr::write_unaligned(dst.add(part.len()), 0);
        }
        0
    };

    for (dst, cap, part) in [
        (drive, drive_count, drv_s),
        (dir, dir_count, dir_s),
        (fname, fname_count, name_s),
        (ext, ext_count, ext_s),
    ] {
        let rc = write_opt(dst, cap, part);
        if rc != 0 {
            return rc;
        }
    }
    0
});

b9_abi_fn!(pub hle_wmktemp_s(template: *mut u16, size_in_words: usize) -> i32 {
    if !is_valid_mut_ptr(template) || size_in_words == 0 {
        return EINVAL;
    }
    let cap = size_in_words.min(MAX_SPLIT_LEN);
    let mut len = None;
    for i in 0..cap {
        if unsafe { ptr::read_unaligned(template.add(i)) } == 0 {
            len = Some(i);
            break;
        }
    }
    let Some(n) = len else {
        return EINVAL;
    };
    if n < 6 {
        return EINVAL;
    }
    let suffix_start = n - 6;
    for i in suffix_start..n {
        if unsafe { ptr::read_unaligned(template.add(i)) } != b'X' as u16 {
            return EINVAL;
        }
    }
    let seq = WMKTEMP_SEQ.fetch_add(1, Ordering::Relaxed) % 1_000_000;
    let digits = format!("a{seq:05}");
    for (i, b) in digits.bytes().enumerate() {
        unsafe { ptr::write_unaligned(template.add(suffix_start + i), u16::from(b)) };
    }
    0
});

b9_abi_fn!(pub hle_wfreopen_s(
    p_file: *mut *mut c_void,
    _path: *const u16,
    _mode: *const u16,
    _stream: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(p_file) {
        unsafe { ptr::write_unaligned(p_file, ptr::null_mut()) };
    }
    // Sandboxed: refuse redirecting arbitrary CRT streams to host filesystem paths.
    EINVAL
});

// ---- crypt32.dll ----

b9_abi_fn!(pub hle_cert_name_to_str_w(
    _dw_cert_encoding_type: u32,
    _p_name: *const c_void,
    _dw_str_type: u32,
    psz: *mut u16,
    csz: u32,
) -> u32 {
    let text: Vec<u16> = "CN=AnotherLayer Sandbox".encode_utf16().collect();
    let needed = (text.len() + 1) as u32;
    if psz.is_null() || csz == 0 {
        return needed;
    }
    if !is_valid_mut_ptr(psz) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let copy_len = text.len().min((csz as usize).saturating_sub(1));
    unsafe {
        for (i, &u) in text[..copy_len].iter().enumerate() {
            ptr::write_unaligned(psz.add(i), u);
        }
        ptr::write_unaligned(psz.add(copy_len), 0);
    }
    (copy_len + 1) as u32
});

b9_abi_fn!(pub hle_crypt_hash_certificate2(
    _pwsz_cng_hash_algid: *const u16,
    _dw_flags: u32,
    _pv_reserved: *mut c_void,
    pb_encoded: *const u8,
    cb_encoded: u32,
    pb_computed_hash: *mut u8,
    pcb_computed_hash: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pcb_computed_hash) || (cb_encoded > 0 && !is_valid_ptr(pb_encoded)) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let digest_len: u32 = 32;
    let avail = unsafe { ptr::read_unaligned(pcb_computed_hash) };
    unsafe { ptr::write_unaligned(pcb_computed_hash, digest_len) };
    if pb_computed_hash.is_null() || avail < digest_len {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_mut_ptr(pb_computed_hash) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Deterministic 32-byte digest using FIPS 180-4 SHA-256 helper already in al-hle.
    let slice = if cb_encoded == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(pb_encoded, cb_encoded as usize) }
    };
    let mut hasher = super::bcrypt::Sha256::new();
    hasher.update(slice);
    let hash = hasher.finalize();
    unsafe { ptr::copy_nonoverlapping(hash.as_ptr(), pb_computed_hash, 32) };
    set_last_error(ERROR_SUCCESS);
    1
});

b9_abi_fn!(pub hle_crypt_mem_free(pv: *mut c_void) -> () {
    if pv.is_null() {
        return;
    }
    let addr = pv as usize;
    let layout = crypt_allocs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&addr);
    if let Some(l) = layout {
        unsafe { dealloc(pv.cast::<u8>(), l) };
    }
});

b9_abi_fn!(pub hle_crypt_msg_close(_h_crypt_msg: *mut c_void) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

b9_abi_fn!(pub hle_crypt_msg_get_param(
    _h_crypt_msg: *mut c_void,
    _dw_param_type: u32,
    _dw_index: u32,
    _pv_data: *mut c_void,
    pcb_data: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_data) {
        unsafe { ptr::write_unaligned(pcb_data, 0) };
    }
    set_last_error(CRYPT_E_NO_MATCH);
    0
});

b9_abi_fn!(pub hle_crypt_sign_message(
    _p_sign_para: *const c_void,
    _f_detached_signature: i32,
    _c_to_be_signed: u32,
    _rgpb_to_be_signed: *const *const u8,
    _rgcb_to_be_signed: *const u32,
    _pb_signed_blob: *mut u8,
    pcb_signed_blob: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_signed_blob) {
        unsafe { ptr::write_unaligned(pcb_signed_blob, 0) };
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

b9_abi_fn!(pub hle_crypt_verify_detached_message_signature(
    _p_verify_para: *const c_void,
    _dw_signer_index: u32,
    _pb_detached_sign_blob: *const u8,
    _cb_detached_sign_blob: u32,
    _c_to_be_signed: u32,
    _rgpb_to_be_signed: *const *const u8,
    _rgcb_to_be_signed: *const u32,
    _pp_signer_cert: *mut *mut c_void,
) -> i32 {
    set_last_error(CRYPT_E_BAD_MSG);
    0
});

b9_abi_fn!(pub hle_crypt_verify_timestamp_signature(
    _pb_ts_context: *const u8,
    _cb_ts_context: u32,
    _pb_data: *const u8,
    _cb_data: u32,
    _h_additional_store: *mut c_void,
    _pp_ts_context: *mut *mut c_void,
    _pp_ts_signer: *mut *mut c_void,
) -> i32 {
    set_last_error(CRYPT_E_BAD_MSG);
    0
});

// Helper used in tests to confirm CryptMemFree safely reclaims tracked allocations.
#[cfg(test)]
fn crypt_mem_alloc_tracked(size: usize) -> *mut c_void {
    let layout = Layout::from_size_align(size.max(1), 8).unwrap();
    let ptr = unsafe { alloc_zeroed(layout) };
    crypt_allocs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize, layout);
    ptr.cast::<c_void>()
}

// ---- mfplat.dll ----

b9_abi_fn!(pub hle_mf_create_dxgi_surface_buffer(
    _riid: *const c_void,
    punk_surface: *mut c_void,
    _u_subresource_index: u32,
    _f_bottom_up_when_linear: i32,
    pp_buffer: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_buffer) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(pp_buffer, ptr::null_mut()) };
    if punk_surface.is_null() {
        return E_INVALIDARG;
    }
    E_NOTIMPL
});

// ---- msvcp140.dll ----

b9_abi_fn!(pub hle_rethrow_future_exception(_exc_ptr: *const c_void) -> () {
    // Sandboxed: never unwind arbitrary foreign C++ exception_ptr across the HLE boundary.
});

/// Classifies `gui_apps_batch9` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves `gui_apps_batch9` `extern "win64"` entrypoint addresses.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr: usize = match (canonical.as_str(), sym_name) {
        ("user32.dll", "SetSysColors") => hle_set_sys_colors as *const () as usize,
        ("gdi32.dll", "GetTextFaceW") => hle_get_text_face_w as *const () as usize,
        ("gdi32.dll", "SetAbortProc") => hle_set_abort_proc as *const () as usize,
        ("advapi32.dll", "LookupAccountNameW") => hle_lookup_account_name_w as *const () as usize,
        ("advapi32.dll", "RegisterServiceCtrlHandlerW") => {
            hle_register_service_ctrl_handler_w as *const () as usize
        }
        ("userenv.dll", "ExpandEnvironmentStringsForUserW") => {
            hle_expand_environment_strings_for_user_w as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "_strlwr") => hle_strlwr as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_strupr") => hle_strupr as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "wctype") => hle_wctype as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_splitpath_s") => hle_splitpath_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_wmktemp_s") => hle_wmktemp_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_wsplitpath_s") => hle_wsplitpath_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_wfreopen_s") => hle_wfreopen_s as *const () as usize,
        ("crypt32.dll", "CertNameToStrW") => hle_cert_name_to_str_w as *const () as usize,
        ("crypt32.dll", "CryptHashCertificate2") => {
            hle_crypt_hash_certificate2 as *const () as usize
        }
        ("crypt32.dll", "CryptMemFree") => hle_crypt_mem_free as *const () as usize,
        ("crypt32.dll", "CryptMsgClose") => hle_crypt_msg_close as *const () as usize,
        ("crypt32.dll", "CryptMsgGetParam") => hle_crypt_msg_get_param as *const () as usize,
        ("crypt32.dll", "CryptSignMessage") => hle_crypt_sign_message as *const () as usize,
        ("crypt32.dll", "CryptVerifyDetachedMessageSignature") => {
            hle_crypt_verify_detached_message_signature as *const () as usize
        }
        ("crypt32.dll", "CryptVerifyTimeStampSignature") => {
            hle_crypt_verify_timestamp_signature as *const () as usize
        }
        ("mfplat.dll", "MFCreateDXGISurfaceBuffer") => {
            hle_mf_create_dxgi_surface_buffer as *const () as usize
        }
        ("msvcp140.dll", "?_Rethrow_future_exception@std@@YAXVexception_ptr@1@@Z") => {
            hle_rethrow_future_exception as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry332_lookup_covers_all_batch9_exports() {
        let cases = [
            ("user32.dll", "SetSysColors"),
            ("gdi32.dll", "GetTextFaceW"),
            ("gdi32.dll", "SetAbortProc"),
            ("advapi32.dll", "LookupAccountNameW"),
            ("advapi32.dll", "RegisterServiceCtrlHandlerW"),
            ("userenv.dll", "ExpandEnvironmentStringsForUserW"),
            ("ucrtbase.dll", "_strlwr"),
            ("msvcrt.dll", "_strlwr"),
            ("ucrtbase.dll", "_strupr"),
            ("msvcrt.dll", "_strupr"),
            ("ucrtbase.dll", "wctype"),
            ("ucrtbase.dll", "_splitpath_s"),
            ("msvcrt.dll", "_splitpath_s"),
            ("ucrtbase.dll", "_wmktemp_s"),
            ("msvcrt.dll", "_wmktemp_s"),
            ("ucrtbase.dll", "_wsplitpath_s"),
            ("msvcrt.dll", "_wsplitpath_s"),
            ("ucrtbase.dll", "_wfreopen_s"),
            ("msvcrt.dll", "_wfreopen_s"),
            ("crypt32.dll", "CertNameToStrW"),
            ("crypt32.dll", "CryptHashCertificate2"),
            ("crypt32.dll", "CryptMemFree"),
            ("crypt32.dll", "CryptMsgClose"),
            ("crypt32.dll", "CryptMsgGetParam"),
            ("crypt32.dll", "CryptSignMessage"),
            ("crypt32.dll", "CryptVerifyDetachedMessageSignature"),
            ("crypt32.dll", "CryptVerifyTimeStampSignature"),
            ("mfplat.dll", "MFCreateDXGISurfaceBuffer"),
            (
                "msvcp140.dll",
                "?_Rethrow_future_exception@std@@YAXVexception_ptr@1@@Z",
            ),
        ];
        for (dll, sym) in cases {
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn entry332_batch9_exports_behave_safely() {
        unsafe {
            // GetTextFaceW
            let mut face = [0u16; 32];
            let n =
                hle_get_text_face_w(1usize as *mut c_void, face.len() as i32, face.as_mut_ptr());
            assert_eq!(n, 9);
            assert_eq!(String::from_utf16_lossy(&face[..8]), "Segoe UI");

            // _strlwr / _strupr / wctype
            let mut buf = *b"Hello_World!\0";
            hle_strlwr(buf.as_mut_ptr());
            assert_eq!(&buf, b"hello_world!\0");
            hle_strupr(buf.as_mut_ptr());
            assert_eq!(&buf, b"HELLO_WORLD!\0");
            assert_eq!(hle_wctype(c"digit".as_ptr().cast::<u8>()), 0x0004);
            assert_eq!(hle_wctype(c"unknown".as_ptr().cast::<u8>()), 0);

            // _wsplitpath_s
            let path: Vec<u16> = r"C:\dir\sub\file.name.txt"
                .encode_utf16()
                .chain([0])
                .collect();
            let (mut drv, mut dir, mut name, mut ext) =
                ([0u16; 8], [0u16; 32], [0u16; 32], [0u16; 16]);
            assert_eq!(
                hle_wsplitpath_s(
                    path.as_ptr(),
                    drv.as_mut_ptr(),
                    drv.len(),
                    dir.as_mut_ptr(),
                    dir.len(),
                    name.as_mut_ptr(),
                    name.len(),
                    ext.as_mut_ptr(),
                    ext.len(),
                ),
                0
            );
            assert_eq!(read_wstr_bounded(drv.as_ptr(), 8).as_deref(), Some("C:"));
            assert_eq!(
                read_wstr_bounded(dir.as_ptr(), 32).as_deref(),
                Some(r"\dir\sub\")
            );
            assert_eq!(
                read_wstr_bounded(name.as_ptr(), 32).as_deref(),
                Some("file.name")
            );
            assert_eq!(read_wstr_bounded(ext.as_ptr(), 16).as_deref(), Some(".txt"));

            // _splitpath_s (narrow)
            let npath = b"D:/textures/albedo.mip.ktx2\0";
            let (mut ndrv, mut ndir, mut nname, mut next) =
                ([0u8; 8], [0u8; 32], [0u8; 32], [0u8; 16]);
            assert_eq!(
                hle_splitpath_s(
                    npath.as_ptr(),
                    ndrv.as_mut_ptr(),
                    ndrv.len(),
                    ndir.as_mut_ptr(),
                    ndir.len(),
                    nname.as_mut_ptr(),
                    nname.len(),
                    next.as_mut_ptr(),
                    next.len(),
                ),
                0
            );
            assert_eq!(
                std::ffi::CStr::from_bytes_until_nul(&ndrv)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "D:"
            );
            assert_eq!(
                std::ffi::CStr::from_bytes_until_nul(&ndir)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "/textures/"
            );
            assert_eq!(
                std::ffi::CStr::from_bytes_until_nul(&nname)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "albedo.mip"
            );
            assert_eq!(
                std::ffi::CStr::from_bytes_until_nul(&next)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                ".ktx2"
            );
            assert_eq!(
                hle_splitpath_s(
                    npath.as_ptr(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    nname.as_mut_ptr(),
                    4,
                    ptr::null_mut(),
                    0,
                ),
                ERANGE
            );

            // _wmktemp_s
            let mut tmpl: Vec<u16> = "ktx_XXXXXX".encode_utf16().chain([0]).collect();
            let tmpl_len = tmpl.len();
            assert_eq!(hle_wmktemp_s(tmpl.as_mut_ptr(), tmpl_len), 0);
            let out = read_wstr_bounded(tmpl.as_ptr(), tmpl_len).unwrap();
            assert!(out.starts_with("ktx_a"));
            assert_eq!(out.len(), 10);
            let mut bad_tmpl: Vec<u16> = "short".encode_utf16().chain([0]).collect();
            let bad_len = bad_tmpl.len();
            assert_eq!(hle_wmktemp_s(bad_tmpl.as_mut_ptr(), bad_len), EINVAL);

            // LookupAccountNameW two-pass sizing
            let acct: Vec<u16> = "Everyone".encode_utf16().chain([0]).collect();
            let (mut cb_sid, mut cch_dom, mut use_kind) = (0u32, 0u32, 0u32);
            assert_eq!(
                hle_lookup_account_name_w(
                    ptr::null(),
                    acct.as_ptr(),
                    ptr::null_mut(),
                    &raw mut cb_sid,
                    ptr::null_mut(),
                    &raw mut cch_dom,
                    &raw mut use_kind,
                ),
                0
            );
            assert_eq!(cb_sid, 12);
            assert_eq!(cch_dom, 1);
            let mut sid = [0u8; 32];
            let mut dom = [0u16; 16];
            assert_eq!(
                hle_lookup_account_name_w(
                    ptr::null(),
                    acct.as_ptr(),
                    sid.as_mut_ptr(),
                    &raw mut cb_sid,
                    dom.as_mut_ptr(),
                    &raw mut cch_dom,
                    &raw mut use_kind,
                ),
                1
            );
            assert_eq!(use_kind, 5);

            // ExpandEnvironmentStringsForUserW
            let env_src: Vec<u16> = r"%LOCALAPPDATA%\cache".encode_utf16().chain([0]).collect();
            let mut env_dst = [0u16; 128];
            assert_eq!(
                hle_expand_environment_strings_for_user_w(
                    ptr::null_mut(),
                    env_src.as_ptr(),
                    env_dst.as_mut_ptr(),
                    env_dst.len() as u32,
                ),
                1
            );
            assert_eq!(
                read_wstr_bounded(env_dst.as_ptr(), 128).as_deref(),
                Some(r"C:\Users\AnotherLayer\AppData\Local\cache")
            );

            // CryptHashCertificate2 + CryptMemFree
            let mut hash = [0u8; 32];
            let mut hash_len = 32u32;
            let data = b"cert-bytes";
            assert_eq!(
                hle_crypt_hash_certificate2(
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    data.as_ptr(),
                    data.len() as u32,
                    hash.as_mut_ptr(),
                    &raw mut hash_len,
                ),
                1
            );
            assert_eq!(hash_len, 32);
            assert_ne!(hash, [0u8; 32]);
            let p = crypt_mem_alloc_tracked(64);
            hle_crypt_mem_free(p);
        }
    }
}
