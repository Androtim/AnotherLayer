//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch4`) for Entry #387
//! closing COMCTL32, SHLWAPI, SHELL32, UxTheme, USER32, GDI32, KERNEL32, ADVAPI32,
//! and `api-ms-win-core-path-l1-1-0` gaps surfaced by Notepad3 7.26.602.1 and
//! Notepad4 v26.12r6496.
//!
//! Zero external crates, zero host registry/device/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::gdi_framebuffer::GdiFramebufferStore;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_STR_SCAN: usize = 65_536;
const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const ERROR_BAD_PATHNAME: i32 = 161;
const STIF_SUPPORT_HEX: i32 = 0x0000_0001;
const NULLREGION: i32 = 1;
const SIMPLEREGION: i32 = 2;
const LANG_EN_US: u16 = 0x0409;
const DT_CALCRECT: u32 = 0x0000_0400;
const WVSPRINTF_MAX_CHARS: usize = 1024;
const MAX_BUF_PAINT_DIM: i32 = 4096;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb4_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch4`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb4_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch4`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[derive(Clone, Copy)]
struct WinRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

struct BufferedPaintEntry {
    target_hdc: usize,
    mem_hdc: usize,
    rect: WinRect,
    width: u32,
    height: u32,
    pixels: Vec<u32>,
}

struct BufferedAnimEntry {
    _from_hdc: usize,
    _to_hdc: usize,
}

static NEXT_BP_HANDLE: AtomicUsize = AtomicUsize::new(0x4250_0001);
static NEXT_BA_HANDLE: AtomicUsize = AtomicUsize::new(0x4241_0001);
static NEXT_BP_HDC: AtomicUsize = AtomicUsize::new(0x4248_0001);
static NEXT_ICON_HANDLE: AtomicUsize = AtomicUsize::new(0x4943_0001);
static BUF_PAINTS: OnceLock<Mutex<BTreeMap<usize, BufferedPaintEntry>>> = OnceLock::new();
static BUF_ANIMS: OnceLock<Mutex<BTreeMap<usize, BufferedAnimEntry>>> = OnceLock::new();
static DUP_STRINGS: OnceLock<Mutex<BTreeMap<usize, Layout>>> = OnceLock::new();

fn buf_paints() -> &'static Mutex<BTreeMap<usize, BufferedPaintEntry>> {
    BUF_PAINTS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn buf_anims() -> &'static Mutex<BTreeMap<usize, BufferedAnimEntry>> {
    BUF_ANIMS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn dup_strings() -> &'static Mutex<BTreeMap<usize, Layout>> {
    DUP_STRINGS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn is_valid_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_cstr_vec(p: *const u8, max_len: usize) -> Vec<u8> {
    if !is_valid_ptr(p) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let b = *p.add(i);
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

unsafe fn read_wstr_vec(p: *const u16, max_len: usize) -> Vec<u16> {
    if !is_valid_ptr(p) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let u = *p.add(i);
        if u == 0 {
            break;
        }
        out.push(u);
    }
    out
}

unsafe fn write_wstr(dst: *mut u16, max_chars: usize, src: &[u16]) -> usize {
    if !is_valid_mut_ptr(dst) || max_chars == 0 {
        return 0;
    }
    let n = src.len().min(max_chars - 1);
    for (i, &ch) in src.iter().take(n).enumerate() {
        *dst.add(i) = ch;
    }
    *dst.add(n) = 0;
    n
}

fn to_lower_ascii_u8(b: u8) -> u8 {
    b.to_ascii_lowercase()
}

fn to_lower_u16(u: u16) -> u16 {
    if let Some(ch) = char::from_u32(u32::from(u)) {
        let mut iter = ch.to_lowercase();
        if let (Some(c), None) = (iter.next(), iter.next()) {
            if let Ok(v) = u16::try_from(u32::from(c)) {
                return v;
            }
        }
    }
    u
}

fn to_upper_u16(u: u16) -> u16 {
    if let Some(ch) = char::from_u32(u32::from(u)) {
        let mut iter = ch.to_uppercase();
        if let (Some(c), None) = (iter.next(), iter.next()) {
            if let Ok(v) = u16::try_from(u32::from(c)) {
                return v;
            }
        }
    }
    u
}

fn cmp_u16_slice(a: &[u16], b: &[u16], ignore_case: bool) -> i32 {
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        let ca = if ignore_case {
            to_lower_u16(a[i])
        } else {
            a[i]
        };
        let cb = if ignore_case {
            to_lower_u16(b[i])
        } else {
            b[i]
        };
        if ca != cb {
            return if ca < cb { -1 } else { 1 };
        }
    }
    a.len().cmp(&b.len()) as i32
}

fn cmp_u8_slice(a: &[u8], b: &[u8], ignore_case: bool) -> i32 {
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        let ca = if ignore_case {
            to_lower_ascii_u8(a[i])
        } else {
            a[i]
        };
        let cb = if ignore_case {
            to_lower_ascii_u8(b[i])
        } else {
            b[i]
        };
        if ca != cb {
            return if ca < cb { -1 } else { 1 };
        }
    }
    a.len().cmp(&b.len()) as i32
}

fn is_path_sep(u: u16) -> bool {
    u == b'\\' as u16 || u == b'/' as u16
}

fn format_byte_size(bytes: u64) -> String {
    const UNITS: [&str; 6] = ["bytes", "KB", "MB", "GB", "TB", "PB"];
    if bytes < 1024 {
        return format!("{bytes} bytes");
    }
    let mut val = bytes as f64;
    let mut idx = 0usize;
    while val >= 1024.0 && idx + 1 < UNITS.len() {
        val /= 1024.0;
        idx += 1;
    }
    if val < 10.0 {
        format!("{val:.2} {}", UNITS[idx])
    } else if val < 100.0 {
        format!("{val:.1} {}", UNITS[idx])
    } else {
        format!("{val:.0} {}", UNITS[idx])
    }
}

fn split_win_path_components(s: &str) -> (String, Vec<String>) {
    let norm = s.replace('/', "\\");
    let chars: Vec<char> = norm.chars().collect();
    let (prefix, rest) = if chars.len() >= 2 && chars[0].is_ascii_alphabetic() && chars[1] == ':' {
        (
            format!("{}:", chars[0].to_ascii_uppercase()),
            norm[2..].to_owned(),
        )
    } else if let Some(stripped) = norm.strip_prefix("\\\\") {
        (String::from("\\\\"), stripped.to_owned())
    } else {
        (String::new(), norm)
    };
    let parts: Vec<String> = rest
        .split('\\')
        .filter(|p| !p.is_empty() && *p != ".")
        .map(str::to_owned)
        .collect();
    (prefix, parts)
}

fn resolve_local_ini_text(path_w: &[u16]) -> Option<String> {
    let raw = String::from_utf16_lossy(path_w);
    if raw.is_empty() {
        return None;
    }
    let candidate = if Path::new(&raw).exists() {
        Some(raw)
    } else {
        let swapped = raw.replace('\\', "/");
        Path::new(&swapped).exists().then_some(swapped)
    }?;
    let bytes = std::fs::read(candidate).ok()?;
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Some(String::from_utf16_lossy(&units))
    } else {
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }
}

unsafe fn write_double_null_wstr(dst: *mut u16, cap: u32, items: &[String]) -> u32 {
    if !is_valid_mut_ptr(dst) || cap == 0 {
        return 0;
    }
    let cap_u = cap as usize;
    if cap_u == 1 {
        *dst = 0;
        return 0;
    }
    let mut pos = 0usize;
    let limit = cap_u - 1;
    let mut truncated = false;
    for item in items {
        let enc: Vec<u16> = item.encode_utf16().collect();
        if pos + enc.len() + 1 > limit {
            let rem = limit.saturating_sub(pos + 1);
            for (i, &u) in enc.iter().take(rem).enumerate() {
                *dst.add(pos + i) = u;
            }
            pos += rem;
            *dst.add(pos) = 0;
            pos += 1;
            truncated = true;
            break;
        }
        for (i, &u) in enc.iter().enumerate() {
            *dst.add(pos + i) = u;
        }
        pos += enc.len();
        *dst.add(pos) = 0;
        pos += 1;
    }
    *dst.add(pos) = 0;
    if truncated {
        cap.saturating_sub(2)
    } else {
        pos as u32
    }
}

// ---- 1. ADVAPI32.dll ----

hcb4_abi_fn!(pub hle_is_text_unicode(lpv: *const c_void, i_size: i32, lpi_result: *mut i32) -> i32 {
    const IS_TEXT_UNICODE_ASCII16: i32 = 0x0001;
    const IS_TEXT_UNICODE_STATISTICS: i32 = 0x0002;
    const IS_TEXT_UNICODE_CONTROLS: i32 = 0x0004;
    const IS_TEXT_UNICODE_SIGNATURE: i32 = 0x0008;
    const IS_TEXT_UNICODE_REVERSE_SIGNATURE: i32 = 0x0080;
    const IS_TEXT_UNICODE_ODD_LENGTH: i32 = 0x0200;
    const IS_TEXT_UNICODE_NULL_BYTES: i32 = 0x1000;

    if !is_valid_ptr(lpv) || i_size < 2 {
        if is_valid_mut_ptr(lpi_result) {
            *lpi_result = if i_size % 2 != 0 { IS_TEXT_UNICODE_ODD_LENGTH } else { 0 };
        }
        return 0;
    }
    let bytes = std::slice::from_raw_parts(lpv.cast::<u8>(), (i_size as usize).min(65_536));
    let flags = if is_valid_mut_ptr(lpi_result) && *lpi_result != 0 {
        *lpi_result
    } else {
        IS_TEXT_UNICODE_ASCII16
            | IS_TEXT_UNICODE_STATISTICS
            | IS_TEXT_UNICODE_CONTROLS
            | IS_TEXT_UNICODE_SIGNATURE
            | IS_TEXT_UNICODE_REVERSE_SIGNATURE
            | IS_TEXT_UNICODE_NULL_BYTES
    };
    let mut result = 0i32;
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        result |= IS_TEXT_UNICODE_SIGNATURE;
    }
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        result |= IS_TEXT_UNICODE_REVERSE_SIGNATURE;
    }
    if bytes.len() % 2 != 0 {
        result |= IS_TEXT_UNICODE_ODD_LENGTH;
    }
    let pairs = bytes.len() / 2;
    let mut odd_zero = 0usize;
    let mut even_zero = 0usize;
    let mut ascii16_ok = pairs > 0;
    for i in 0..pairs {
        let lo = bytes[i * 2];
        let hi = bytes[i * 2 + 1];
        if lo == 0 {
            even_zero += 1;
        }
        if hi == 0 {
            odd_zero += 1;
        }
        if hi != 0 || lo >= 0x80 {
            ascii16_ok = false;
        }
    }
    if ascii16_ok && (flags & IS_TEXT_UNICODE_ASCII16) != 0 {
        result |= IS_TEXT_UNICODE_ASCII16;
    }
    if odd_zero > even_zero.saturating_mul(2) && odd_zero * 2 >= pairs {
        result |= IS_TEXT_UNICODE_STATISTICS;
    }
    if bytes.contains(&0) && (flags & IS_TEXT_UNICODE_NULL_BYTES) != 0 {
        result |= IS_TEXT_UNICODE_NULL_BYTES;
    }
    let masked = result & flags;
    if is_valid_mut_ptr(lpi_result) {
        *lpi_result = masked;
    }
    let positive = (masked
        & (IS_TEXT_UNICODE_ASCII16
            | IS_TEXT_UNICODE_STATISTICS
            | IS_TEXT_UNICODE_SIGNATURE
            | IS_TEXT_UNICODE_NULL_BYTES))
        != 0;
    let odd = (masked & IS_TEXT_UNICODE_ODD_LENGTH) != 0;
    i32::from(positive && !odd)
});

// ---- 2. api-ms-win-core-path-l1-1-0.dll / SHLWAPI Path* ----

hcb4_abi_fn!(pub hle_path_cch_remove_extension(psz_path: *mut u16, cch_path: usize) -> i32 {
    if !is_valid_mut_ptr(psz_path) || cch_path == 0 {
        return E_INVALIDARG;
    }
    let mut len = 0usize;
    while len < cch_path && *psz_path.add(len) != 0 {
        len += 1;
    }
    if len == cch_path {
        return E_INVALIDARG;
    }
    let mut dot = None;
    for i in (0..len).rev() {
        let ch = *psz_path.add(i);
        if is_path_sep(ch) || ch == b':' as u16 {
            break;
        }
        if ch == b'.' as u16 {
            dot = Some(i);
            break;
        }
    }
    if let Some(pos) = dot {
        *psz_path.add(pos) = 0;
        S_OK
    } else {
        S_FALSE
    }
});

hcb4_abi_fn!(pub hle_path_remove_extension_w(psz_path: *mut u16) -> () {
    if is_valid_mut_ptr(psz_path) {
        let _ = hle_path_cch_remove_extension(psz_path, 260);
    }
});

hcb4_abi_fn!(pub hle_path_append_w(psz_path: *mut u16, psz_more: *const u16) -> i32 {
    if !is_valid_mut_ptr(psz_path) || !is_valid_ptr(psz_more) {
        return 0;
    }
    let mut base = read_wstr_vec(psz_path, 260);
    let mut more = read_wstr_vec(psz_more, 260);
    while more.first().copied().is_some_and(is_path_sep) {
        more.remove(0);
    }
    if !base.is_empty() && !is_path_sep(*base.last().unwrap_or(&0)) {
        base.push(b'\\' as u16);
    }
    base.extend_from_slice(&more);
    if base.len() >= 260 {
        return 0;
    }
    write_wstr(psz_path, 260, &base);
    1
});

hcb4_abi_fn!(pub hle_path_common_prefix_w(p1: *const u16, p2: *const u16, ach_path: *mut u16) -> i32 {
    let a = read_wstr_vec(p1, 260);
    let b = read_wstr_vec(p2, 260);
    let mut last_sep = 0usize;
    let mut i = 0usize;
    while i < a.len() && i < b.len() && to_lower_u16(a[i]) == to_lower_u16(b[i]) {
        if is_path_sep(a[i]) {
            last_sep = i;
        }
        i += 1;
    }
    let prefix_len = if (i == a.len() && (i == b.len() || b.get(i).copied().is_some_and(is_path_sep)))
        || (i == b.len() && a.get(i).copied().is_some_and(is_path_sep))
    {
        i
    } else if last_sep == 2 && a.get(1) == Some(&(b':' as u16)) {
        3
    } else {
        last_sep
    };
    if is_valid_mut_ptr(ach_path) {
        write_wstr(ach_path, 260, &a[..prefix_len]);
    }
    prefix_len as i32
});

hcb4_abi_fn!(pub hle_path_compact_path_ex_w(
    psz_out: *mut u16,
    psz_src: *const u16,
    cch_max: u32,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_mut_ptr(psz_out) || !is_valid_ptr(psz_src) || cch_max == 0 {
        return 0;
    }
    let src = read_wstr_vec(psz_src, MAX_STR_SCAN);
    let max_chars = cch_max.saturating_sub(1) as usize;
    if src.len() <= max_chars {
        write_wstr(psz_out, cch_max as usize, &src);
        return 1;
    }
    let ell = [b'.' as u16, b'.' as u16, b'.' as u16];
    if max_chars <= ell.len() {
        write_wstr(psz_out, cch_max as usize, &ell[..max_chars]);
        return 1;
    }
    let remain = max_chars - ell.len();
    let head = remain / 2;
    let tail = remain - head;
    let mut out = Vec::with_capacity(max_chars);
    out.extend_from_slice(&src[..head]);
    out.extend_from_slice(&ell);
    out.extend_from_slice(&src[src.len() - tail..]);
    write_wstr(psz_out, cch_max as usize, &out);
    1
});

hcb4_abi_fn!(pub hle_path_get_drive_number_w(psz_path: *const u16) -> i32 {
    let s = read_wstr_vec(psz_path, 4);
    if s.len() >= 2 && s[1] == b':' as u16 {
        let ch = s[0];
        if (b'A' as u16..=b'Z' as u16).contains(&ch) {
            return i32::from(ch - b'A' as u16);
        }
        if (b'a' as u16..=b'z' as u16).contains(&ch) {
            return i32::from(ch - b'a' as u16);
        }
    }
    -1
});

hcb4_abi_fn!(pub hle_path_is_prefix_w(psz_prefix: *const u16, psz_path: *const u16) -> i32 {
    let pre = read_wstr_vec(psz_prefix, 260);
    let path = read_wstr_vec(psz_path, 260);
    if pre.is_empty() || path.len() < pre.len() {
        return 0;
    }
    let matched = pre
        .iter()
        .zip(path.iter())
        .all(|(&a, &b)| to_lower_u16(a) == to_lower_u16(b));
    i32::from(matched)
});

hcb4_abi_fn!(pub hle_path_is_root_w(psz_path: *const u16) -> i32 {
    let s = read_wstr_vec(psz_path, 260);
    if s.len() == 1 && is_path_sep(s[0]) {
        return 1;
    }
    if s.len() == 3 && s[0] < 128 && (s[0] as u8).is_ascii_alphabetic() && s[1] == b':' as u16 && is_path_sep(s[2]) {
        return 1;
    }
    if s.len() > 2 && is_path_sep(s[0]) && is_path_sep(s[1]) {
        let seps = s[2..].iter().filter(|&&c| is_path_sep(c)).count();
        if seps == 1 {
            return 1;
        }
    }
    0
});

hcb4_abi_fn!(pub hle_path_quote_spaces_w(lpsz: *mut u16) -> i32 {
    if !is_valid_mut_ptr(lpsz) {
        return 0;
    }
    let s = read_wstr_vec(lpsz, 260);
    if !s.contains(&(b' ' as u16)) {
        return 0;
    }
    if s.first() == Some(&(b'"' as u16)) && s.last() == Some(&(b'"' as u16)) {
        return 1;
    }
    if s.len() + 2 >= 260 {
        return 0;
    }
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'"' as u16);
    out.extend_from_slice(&s);
    out.push(b'"' as u16);
    write_wstr(lpsz, 260, &out);
    1
});

hcb4_abi_fn!(pub hle_path_unquote_spaces_w(lpsz: *mut u16) -> () {
    if !is_valid_mut_ptr(lpsz) {
        return;
    }
    let s = read_wstr_vec(lpsz, 260);
    if s.len() >= 2 && s.first() == Some(&(b'"' as u16)) && s.last() == Some(&(b'"' as u16)) {
        write_wstr(lpsz, 260, &s[1..s.len() - 1]);
    }
});

hcb4_abi_fn!(pub hle_path_strip_to_root_w(psz_path: *mut u16) -> i32 {
    if !is_valid_mut_ptr(psz_path) {
        return 0;
    }
    let s = read_wstr_vec(psz_path, 260);
    if s.len() >= 3 && s[0] < 128 && (s[0] as u8).is_ascii_alphabetic() && s[1] == b':' as u16 && is_path_sep(s[2]) {
        *psz_path.add(3) = 0;
        return 1;
    }
    if !s.is_empty() && is_path_sep(s[0]) {
        *psz_path.add(1) = 0;
        return 1;
    }
    0
});

hcb4_abi_fn!(pub hle_path_relative_path_to_w(
    psz_path: *mut u16,
    psz_from: *const u16,
    dw_attr_from: u32,
    psz_to: *const u16,
    _dw_attr_to: u32,
) -> i32 {
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
    if !is_valid_mut_ptr(psz_path) || !is_valid_ptr(psz_from) || !is_valid_ptr(psz_to) {
        return 0;
    }
    let from_s = String::from_utf16_lossy(&read_wstr_vec(psz_from, 260));
    let to_s = String::from_utf16_lossy(&read_wstr_vec(psz_to, 260));
    let (p_from, mut c_from) = split_win_path_components(&from_s);
    let (p_to, c_to) = split_win_path_components(&to_s);
    if !p_from.eq_ignore_ascii_case(&p_to) {
        return 0;
    }
    if (dw_attr_from & FILE_ATTRIBUTE_DIRECTORY) == 0 && !c_from.is_empty() {
        c_from.pop();
    }
    let mut common = 0usize;
    while common < c_from.len() && common < c_to.len() && c_from[common].eq_ignore_ascii_case(&c_to[common]) {
        common += 1;
    }
    let mut rel_parts = vec![".."; c_from.len() - common];
    if rel_parts.is_empty() {
        rel_parts.push(".");
    }
    for part in &c_to[common..] {
        rel_parts.push(part.as_str());
    }
    let rel: Vec<u16> = rel_parts.join("\\").encode_utf16().collect();
    if rel.len() >= 260 {
        return 0;
    }
    write_wstr(psz_path, 260, &rel);
    1
});

hcb4_abi_fn!(pub hle_path_unexpand_env_strings_w(
    psz_path: *const u16,
    psz_buf: *mut u16,
    cch_buf: u32,
) -> i32 {
    if !is_valid_ptr(psz_path) || !is_valid_mut_ptr(psz_buf) || cch_buf == 0 {
        return 0;
    }
    let s = String::from_utf16_lossy(&read_wstr_vec(psz_path, 512));
    let lower = s.to_ascii_lowercase();
    for (prefix, var) in [
        ("c:\\windows", "%SystemRoot%"),
        ("c:\\program files", "%ProgramFiles%"),
        ("c:\\users\\anotherlayer", "%USERPROFILE%"),
    ] {
        if lower.starts_with(prefix) && s.len() >= prefix.len() {
            let replaced = format!("{var}{}", &s[prefix.len()..]);
            let enc: Vec<u16> = replaced.encode_utf16().collect();
            if enc.len() < cch_buf as usize {
                write_wstr(psz_buf, cch_buf as usize, &enc);
                return 1;
            }
        }
    }
    let raw = read_wstr_vec(psz_path, cch_buf as usize);
    write_wstr(psz_buf, cch_buf as usize, &raw);
    0
});

// ---- 3. SHLWAPI.dll string / URL / Shell helpers ----

hcb4_abi_fn!(pub hle_sh_auto_complete(_hwnd_edit: *mut c_void, _dw_flags: u32) -> i32 {
    S_OK
});

hcb4_abi_fn!(pub hle_str_cmp_w(s1: *const u16, s2: *const u16) -> i32 {
    cmp_u16_slice(
        &read_wstr_vec(s1, MAX_STR_SCAN),
        &read_wstr_vec(s2, MAX_STR_SCAN),
        false,
    )
});

hcb4_abi_fn!(pub hle_str_cmp_i_w(s1: *const u16, s2: *const u16) -> i32 {
    cmp_u16_slice(
        &read_wstr_vec(s1, MAX_STR_SCAN),
        &read_wstr_vec(s2, MAX_STR_SCAN),
        true,
    )
});

hcb4_abi_fn!(pub hle_str_cmp_ic_a(s1: *const u8, s2: *const u8) -> i32 {
    cmp_u8_slice(
        &read_cstr_vec(s1, MAX_STR_SCAN),
        &read_cstr_vec(s2, MAX_STR_SCAN),
        true,
    )
});

hcb4_abi_fn!(pub hle_str_cmp_n_a(s1: *const u8, s2: *const u8, n: i32) -> i32 {
    if n <= 0 {
        return 0;
    }
    let cap = n as usize;
    cmp_u8_slice(&read_cstr_vec(s1, cap), &read_cstr_vec(s2, cap), false)
});

hcb4_abi_fn!(pub hle_str_cmp_n_w(s1: *const u16, s2: *const u16, n: i32) -> i32 {
    if n <= 0 {
        return 0;
    }
    let cap = n as usize;
    cmp_u16_slice(&read_wstr_vec(s1, cap), &read_wstr_vec(s2, cap), false)
});

hcb4_abi_fn!(pub hle_str_cspn_a(s: *const u8, reject: *const u8) -> i32 {
    let hay = read_cstr_vec(s, MAX_STR_SCAN);
    let rej = read_cstr_vec(reject, 256);
    for (i, b) in hay.iter().enumerate() {
        if rej.contains(b) {
            return i as i32;
        }
    }
    hay.len() as i32
});

hcb4_abi_fn!(pub hle_str_spn_w(s: *const u16, accept: *const u16) -> i32 {
    let hay = read_wstr_vec(s, MAX_STR_SCAN);
    let acc = read_wstr_vec(accept, 1024);
    let mut n = 0usize;
    for ch in &hay {
        if acc.contains(ch) {
            n += 1;
        } else {
            break;
        }
    }
    n as i32
});

hcb4_abi_fn!(pub hle_str_dup_w(s: *const u16) -> *mut u16 {
    if !is_valid_ptr(s) {
        return ptr::null_mut();
    }
    let units = read_wstr_vec(s, MAX_STR_SCAN);
    let byte_len = (units.len() + 1).saturating_mul(2);
    let Ok(layout) = Layout::from_size_align(byte_len, 2) else {
        return ptr::null_mut();
    };
    let mem = alloc_zeroed(layout);
    if mem.is_null() {
        return ptr::null_mut();
    }
    let out = mem.cast::<u16>();
    for (i, &u) in units.iter().enumerate() {
        *out.add(i) = u;
    }
    *out.add(units.len()) = 0;
    if let Ok(mut map) = dup_strings().lock() {
        map.insert(out as usize, layout);
    }
    out
});

hcb4_abi_fn!(pub hle_str_cat_buff_w(dst: *mut u16, src: *const u16, cch_dest_max: i32) -> *mut u16 {
    if !is_valid_mut_ptr(dst) || cch_dest_max <= 0 {
        return dst;
    }
    let max_u = cch_dest_max as usize;
    let mut dlen = 0usize;
    while dlen < max_u && *dst.add(dlen) != 0 {
        dlen += 1;
    }
    if dlen + 1 >= max_u {
        return dst;
    }
    let add = read_wstr_vec(src, max_u - dlen - 1);
    for (i, &u) in add.iter().enumerate() {
        *dst.add(dlen + i) = u;
    }
    *dst.add(dlen + add.len()) = 0;
    dst
});

hcb4_abi_fn!(pub hle_str_trim_a(s: *mut u8, trim_chars: *const u8) -> i32 {
    if !is_valid_mut_ptr(s) || !is_valid_ptr(trim_chars) {
        return 0;
    }
    let cur = read_cstr_vec(s, MAX_STR_SCAN);
    let trim = read_cstr_vec(trim_chars, 256);
    let start = cur.iter().position(|b| !trim.contains(b)).unwrap_or(cur.len());
    let end = cur
        .iter()
        .rposition(|b| !trim.contains(b))
        .map_or(start, |idx| idx + 1);
    if start == 0 && end == cur.len() {
        return 0;
    }
    let slice = &cur[start..end];
    for (i, &b) in slice.iter().enumerate() {
        *s.add(i) = b;
    }
    *s.add(slice.len()) = 0;
    1
});

hcb4_abi_fn!(pub hle_str_trim_w(s: *mut u16, trim_chars: *const u16) -> i32 {
    if !is_valid_mut_ptr(s) || !is_valid_ptr(trim_chars) {
        return 0;
    }
    let cur = read_wstr_vec(s, MAX_STR_SCAN);
    let trim = read_wstr_vec(trim_chars, 1024);
    let start = cur.iter().position(|u| !trim.contains(u)).unwrap_or(cur.len());
    let end = cur
        .iter()
        .rposition(|u| !trim.contains(u))
        .map_or(start, |idx| idx + 1);
    if start == 0 && end == cur.len() {
        return 0;
    }
    write_wstr(s, cur.len() + 1, &cur[start..end]);
    1
});

hcb4_abi_fn!(pub hle_str_to_int_ex_w(s: *const u16, flags: i32, pi_ret: *mut i32) -> i32 {
    if !is_valid_ptr(s) || !is_valid_mut_ptr(pi_ret) {
        return 0;
    }
    let text = String::from_utf16_lossy(&read_wstr_vec(s, 128));
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return 0;
    }
    if (flags & STIF_SUPPORT_HEX) != 0 {
        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            let digits: String = hex.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
            if !digits.is_empty() {
                if let Ok(v) = u32::from_str_radix(&digits, 16) {
                    *pi_ret = v as i32;
                    return 1;
                }
            }
            return 0;
        }
    }
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return 0;
    }
    let mag = digits.parse::<i64>().unwrap_or(0);
    *pi_ret = if neg { (-mag) as i32 } else { mag as i32 };
    1
});

hcb4_abi_fn!(pub hle_str_format_byte_size_w(qdw: i64, psz_buf: *mut u16, cch_buf: u32) -> *mut u16 {
    if !is_valid_mut_ptr(psz_buf) || cch_buf == 0 {
        return ptr::null_mut();
    }
    let text = format_byte_size(qdw.max(0) as u64);
    let enc: Vec<u16> = text.encode_utf16().collect();
    write_wstr(psz_buf, cch_buf as usize, &enc);
    psz_buf
});

hcb4_abi_fn!(pub hle_str_format_byte_size_ex(
    ull: u64,
    _flags: i32,
    psz_buf: *mut u16,
    cch_buf: u32,
) -> i32 {
    if !is_valid_mut_ptr(psz_buf) || cch_buf == 0 {
        return E_INVALIDARG;
    }
    let text = format_byte_size(ull);
    let enc: Vec<u16> = text.encode_utf16().collect();
    write_wstr(psz_buf, cch_buf as usize, &enc);
    S_OK
});

hcb4_abi_fn!(pub hle_str_ret_to_buf_w(
    pstr: *mut u8,
    pidl: *const u8,
    psz_buf: *mut u16,
    cch_buf: u32,
) -> i32 {
    const STRRET_WSTR: u32 = 0;
    const STRRET_OFFSET: u32 = 1;
    const STRRET_CSTR: u32 = 2;
    if !is_valid_ptr(pstr) || !is_valid_mut_ptr(psz_buf) || cch_buf == 0 {
        return E_INVALIDARG;
    }
    let u_type = ptr::read_unaligned(pstr.cast::<u32>());
    match u_type {
        STRRET_WSTR => {
            let p_ole = ptr::read_unaligned(pstr.add(8).cast::<*const u16>());
            let src = read_wstr_vec(p_ole, cch_buf as usize);
            write_wstr(psz_buf, cch_buf as usize, &src);
            S_OK
        }
        STRRET_OFFSET => {
            if !is_valid_ptr(pidl) {
                *psz_buf = 0;
                return E_FAIL;
            }
            let off = ptr::read_unaligned(pstr.add(8).cast::<u32>()) as usize;
            let bytes = read_cstr_vec(pidl.add(off), cch_buf as usize);
            let s: Vec<u16> = String::from_utf8_lossy(&bytes).encode_utf16().collect();
            write_wstr(psz_buf, cch_buf as usize, &s);
            S_OK
        }
        STRRET_CSTR => {
            let bytes = read_cstr_vec(pstr.add(8), 260);
            let s: Vec<u16> = String::from_utf8_lossy(&bytes).encode_utf16().collect();
            write_wstr(psz_buf, cch_buf as usize, &s);
            S_OK
        }
        _ => {
            *psz_buf = 0;
            E_FAIL
        }
    }
});

hcb4_abi_fn!(pub hle_url_create_from_path_w(
    psz_path: *const u16,
    psz_url: *mut u16,
    pcch_url: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_ptr(psz_path) || !is_valid_mut_ptr(psz_url) || !is_valid_mut_ptr(pcch_url) {
        return E_INVALIDARG;
    }
    let raw = String::from_utf16_lossy(&read_wstr_vec(psz_path, 512)).replace('\\', "/");
    let mut url = String::from("file:///");
    for ch in raw.chars() {
        match ch {
            ' ' => url.push_str("%20"),
            '#' => url.push_str("%23"),
            '%' => url.push_str("%25"),
            _ => url.push(ch),
        }
    }
    let enc: Vec<u16> = url.encode_utf16().collect();
    let cap = *pcch_url as usize;
    if cap <= enc.len() {
        *pcch_url = (enc.len() + 1) as u32;
        return 0x8000_4003u32 as i32; // E_POINTER / insufficient buffer
    }
    write_wstr(psz_url, cap, &enc);
    *pcch_url = enc.len() as u32;
    S_OK
});

// ---- 4. SHELL32.dll ----

hcb4_abi_fn!(pub hle_sh_get_new_link_info_w(
    _psz_link_to: *const u16,
    _psz_dir: *const u16,
    _psz_name: *mut u16,
    pf_must_copy: *mut i32,
    _u_flags: u32,
) -> i32 {
    if is_valid_mut_ptr(pf_must_copy) {
        *pf_must_copy = 0;
    }
    0
});

hcb4_abi_fn!(pub hle_sh_create_directory_ex_w(
    _hwnd: *mut c_void,
    psz_path: *const u16,
    _psa: *const c_void,
) -> i32 {
    if !is_valid_ptr(psz_path) || *psz_path == 0 {
        return ERROR_BAD_PATHNAME;
    }
    S_OK
});

hcb4_abi_fn!(pub hle_sh_get_data_from_id_list_w(
    _psf: *mut c_void,
    _pidl: *const c_void,
    _n_format: i32,
    _pv: *mut c_void,
    _cb: i32,
) -> i32 {
    E_NOTIMPL
});

// ---- 5. COMCTL32.dll ----

hcb4_abi_fn!(pub hle_create_mapped_bitmap(
    _h_instance: *mut c_void,
    _id_bitmap: isize,
    _w_flags: u32,
    _lp_color_map: *const c_void,
    _i_num_maps: i32,
) -> *mut c_void {
    ptr::null_mut()
});

hcb4_abi_fn!(pub hle_image_list_get_icon(himl: *mut c_void, _i: i32, _flags: u32) -> *mut c_void {
    if himl.is_null() {
        return ptr::null_mut();
    }
    NEXT_ICON_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb4_abi_fn!(pub hle_image_list_draw(
    himl: *mut c_void,
    _i: i32,
    hdc_dst: *mut c_void,
    _x: i32,
    _y: i32,
    _f_style: u32,
) -> i32 {
    i32::from(!himl.is_null() && !hdc_dst.is_null())
});

hcb4_abi_fn!(pub hle_init_mui_language(_ui_lang: u16) -> () {});

hcb4_abi_fn!(pub hle_create_status_window_w(
    _style: i32,
    _lpsz_text: *const u16,
    hwnd_parent: *mut c_void,
    w_id: u32,
) -> *mut c_void {
    if hwnd_parent.is_null() {
        return ptr::null_mut();
    }
    (0x5342_0000usize | ((w_id as usize) & 0xFFFF)) as *mut c_void
});

// ---- 6. GDI32.dll ----

hcb4_abi_fn!(pub hle_set_di_bits(
    _hdc: *mut c_void,
    _hbm: *mut c_void,
    _start: u32,
    c_lines: u32,
    lp_bits: *const c_void,
    lpbmi: *const c_void,
    _color_use: u32,
) -> i32 {
    if !is_valid_ptr(lp_bits) || !is_valid_ptr(lpbmi) {
        return 0;
    }
    c_lines as i32
});

hcb4_abi_fn!(pub hle_select_clip_rgn(hdc: *mut c_void, hrgn: *mut c_void) -> i32 {
    if hrgn.is_null() {
        if !hdc.is_null() {
            super::godot_batch4::set_dc_clip_rect(hdc as usize, None);
        }
        NULLREGION
    } else {
        SIMPLEREGION
    }
});

// ---- 7. KERNEL32.dll ----

hcb4_abi_fn!(pub hle_get_system_default_ui_language() -> u16 {
    LANG_EN_US
});

hcb4_abi_fn!(pub hle_set_thread_ui_language(lang_id: u16) -> u16 {
    if lang_id == 0 {
        LANG_EN_US
    } else {
        lang_id
    }
});

hcb4_abi_fn!(pub hle_lstrcmpi_a(s1: *const u8, s2: *const u8) -> i32 {
    cmp_u8_slice(
        &read_cstr_vec(s1, MAX_STR_SCAN),
        &read_cstr_vec(s2, MAX_STR_SCAN),
        true,
    )
});

hcb4_abi_fn!(pub hle_lstrcpy_w(dst: *mut u16, src: *const u16) -> *mut u16 {
    if !is_valid_mut_ptr(dst) || !is_valid_ptr(src) {
        return dst;
    }
    let units = read_wstr_vec(src, MAX_STR_SCAN);
    for (i, &u) in units.iter().enumerate() {
        *dst.add(i) = u;
    }
    *dst.add(units.len()) = 0;
    dst
});

hcb4_abi_fn!(pub hle_lstrcpyn_w(dst: *mut u16, src: *const u16, max_count: i32) -> *mut u16 {
    if !is_valid_mut_ptr(dst) || max_count <= 0 {
        return dst;
    }
    let units = read_wstr_vec(src, (max_count as usize).saturating_sub(1));
    write_wstr(dst, max_count as usize, &units);
    dst
});

hcb4_abi_fn!(pub hle_get_string_type_ex_w(
    _locale: u32,
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    const CT_CTYPE1: u32 = 1;
    const CT_CTYPE2: u32 = 2;
    const C1_UPPER: u16 = 0x0001;
    const C1_LOWER: u16 = 0x0002;
    const C1_DIGIT: u16 = 0x0004;
    const C1_SPACE: u16 = 0x0008;
    const C1_PUNCT: u16 = 0x0010;
    const C1_CNTRL: u16 = 0x0020;
    const C1_BLANK: u16 = 0x0040;
    const C1_XDIGIT: u16 = 0x0080;
    const C1_ALPHA: u16 = 0x0100;
    const C1_DEFINED: u16 = 0x0200;
    const C2_LEFTTORIGHT: u16 = 1;
    const C2_EUROPENUMBER: u16 = 3;
    const C2_WHITESPACE: u16 = 7;

    if !is_valid_ptr(lp_src_str) || !is_valid_mut_ptr(lp_char_type) {
        return 0;
    }
    let len = if cch_src < 0 {
        read_wstr_vec(lp_src_str, MAX_STR_SCAN).len() + 1
    } else {
        cch_src as usize
    };
    for i in 0..len {
        let u = *lp_src_str.add(i);
        let ch = char::from_u32(u32::from(u));
        let val = if dw_info_type == CT_CTYPE1 {
            let mut f = C1_DEFINED;
            if let Some(c) = ch {
                if c.is_uppercase() {
                    f |= C1_UPPER | C1_ALPHA;
                }
                if c.is_lowercase() {
                    f |= C1_LOWER | C1_ALPHA;
                }
                if c.is_alphabetic() {
                    f |= C1_ALPHA;
                }
                if c.is_ascii_digit() {
                    f |= C1_DIGIT;
                }
                if c.is_ascii_hexdigit() {
                    f |= C1_XDIGIT;
                }
                if c.is_whitespace() {
                    f |= C1_SPACE;
                }
                if c == ' ' || c == '\t' {
                    f |= C1_BLANK;
                }
                if c.is_control() {
                    f |= C1_CNTRL;
                }
                if c.is_ascii_punctuation() {
                    f |= C1_PUNCT;
                }
            }
            f
        } else if dw_info_type == CT_CTYPE2 {
            if let Some(c) = ch {
                if c.is_ascii_digit() {
                    C2_EUROPENUMBER
                } else if c.is_whitespace() {
                    C2_WHITESPACE
                } else {
                    C2_LEFTTORIGHT
                }
            } else {
                0
            }
        } else {
            0
        };
        *lp_char_type.add(i) = val;
    }
    1
});

hcb4_abi_fn!(pub hle_get_private_profile_section_names_w(
    lpsz_return_buffer: *mut u16,
    n_size: u32,
    lp_file_name: *const u16,
) -> u32 {
    let text = resolve_local_ini_text(&read_wstr_vec(lp_file_name, 512)).unwrap_or_default();
    let mut sections = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            sections.push(inner.trim().to_owned());
        }
    }
    write_double_null_wstr(lpsz_return_buffer, n_size, &sections)
});

hcb4_abi_fn!(pub hle_get_private_profile_section_w(
    lp_app_name: *const u16,
    lp_returned_string: *mut u16,
    n_size: u32,
    lp_file_name: *const u16,
) -> u32 {
    let target = String::from_utf16_lossy(&read_wstr_vec(lp_app_name, 256));
    let text = resolve_local_ini_text(&read_wstr_vec(lp_file_name, 512)).unwrap_or_default();
    let mut in_section = false;
    let mut items = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with('#') {
            continue;
        }
        if let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            in_section = inner.trim().eq_ignore_ascii_case(&target);
            continue;
        }
        if in_section && t.contains('=') {
            items.push(t.to_owned());
        }
    }
    write_double_null_wstr(lp_returned_string, n_size, &items)
});

hcb4_abi_fn!(pub hle_write_private_profile_section_w(
    _lp_app_name: *const u16,
    _lp_string: *const u16,
    lp_file_name: *const u16,
) -> i32 {
    i32::from(is_valid_ptr(lp_file_name))
});

// ---- 8. USER32.dll ----

hcb4_abi_fn!(pub hle_char_lower_a(lpsz: *mut u8) -> *mut u8 {
    let raw = lpsz as usize;
    if raw <= 0xFFFF {
        return usize::from((raw as u8).to_ascii_lowercase()) as *mut u8;
    }
    if is_valid_mut_ptr(lpsz) {
        for i in 0..MAX_STR_SCAN {
            let b = *lpsz.add(i);
            if b == 0 {
                break;
            }
            *lpsz.add(i) = b.to_ascii_lowercase();
        }
    }
    lpsz
});

hcb4_abi_fn!(pub hle_char_prev_w(start: *const u16, current: *const u16) -> *mut u16 {
    if !is_valid_ptr(start) || !is_valid_ptr(current) {
        return current as *mut u16;
    }
    if (current as usize) > (start as usize) {
        (current as *mut u16).sub(1)
    } else {
        start as *mut u16
    }
});

hcb4_abi_fn!(pub hle_char_upper_buff_w(lpsz: *mut u16, cch_len: u32) -> u32 {
    if !is_valid_mut_ptr(lpsz) || cch_len == 0 {
        return 0;
    }
    for i in 0..cch_len as usize {
        let u = *lpsz.add(i);
        *lpsz.add(i) = to_upper_u16(u);
    }
    cch_len
});

hcb4_abi_fn!(pub hle_is_char_alpha_numeric_a(ch: u8) -> i32 {
    i32::from(ch.is_ascii_alphanumeric())
});

hcb4_abi_fn!(pub hle_is_char_alpha_numeric_w(ch: u16) -> i32 {
    i32::from(char::from_u32(u32::from(ch)).is_some_and(char::is_alphanumeric))
});

hcb4_abi_fn!(pub hle_is_char_lower_w(ch: u16) -> i32 {
    i32::from(char::from_u32(u32::from(ch)).is_some_and(char::is_lowercase))
});

hcb4_abi_fn!(pub hle_is_char_upper_w(ch: u16) -> i32 {
    i32::from(char::from_u32(u32::from(ch)).is_some_and(char::is_uppercase))
});

hcb4_abi_fn!(pub hle_equal_rect(r1: *const i32, r2: *const i32) -> i32 {
    if !is_valid_ptr(r1) || !is_valid_ptr(r2) {
        return 0;
    }
    let a = std::slice::from_raw_parts(r1, 4);
    let b = std::slice::from_raw_parts(r2, 4);
    i32::from(a == b)
});

hcb4_abi_fn!(pub hle_child_window_from_point(hwnd_parent: *mut c_void, _pt: u64) -> *mut c_void {
    hwnd_parent
});

hcb4_abi_fn!(pub hle_draw_animated_rects(
    _hwnd: *mut c_void,
    _id_ani: i32,
    _lprc_from: *const i32,
    _lprc_to: *const i32,
) -> i32 {
    1
});

hcb4_abi_fn!(pub hle_lock_set_foreground_window(_u_lock_code: u32) -> i32 {
    1
});

hcb4_abi_fn!(pub hle_show_owned_popups(_hwnd: *mut c_void, _f_show: i32) -> i32 {
    1
});

hcb4_abi_fn!(pub hle_get_combo_box_info(hwnd_combo: *mut c_void, pcbi: *mut u8) -> i32 {
    if !is_valid_mut_ptr(pcbi) {
        return 0;
    }
    let cb_size = ptr::read_unaligned(pcbi.cast::<u32>()) as usize;
    if cb_size < 64 {
        return 0;
    }
    ptr::write_bytes(pcbi.add(4), 0, cb_size.saturating_sub(4).min(64));
    // COMBOBOXINFO x64 layout: cbSize(0), rcItem(4..20), rcButton(20..36),
    // stateButton(36), hwndCombo(40), hwndItem(48), hwndList(56).
    ptr::write_unaligned(pcbi.add(4).cast::<[i32; 4]>(), [0, 0, 100, 22]);
    ptr::write_unaligned(pcbi.add(20).cast::<[i32; 4]>(), [83, 0, 100, 22]);
    ptr::write_unaligned(pcbi.add(40).cast::<u64>(), hwnd_combo as usize as u64);
    ptr::write_unaligned(pcbi.add(48).cast::<u64>(), hwnd_combo as usize as u64);
    ptr::write_unaligned(pcbi.add(56).cast::<u64>(), 0);
    1
});

hcb4_abi_fn!(pub hle_get_menu_string_w(
    _h_menu: *mut c_void,
    _u_id_item: u32,
    lp_string: *mut u16,
    cch_max: i32,
    _flags: u32,
) -> i32 {
    if is_valid_mut_ptr(lp_string) && cch_max > 0 {
        *lp_string = 0;
    }
    0
});

hcb4_abi_fn!(pub hle_message_box_ex_w(
    _hwnd: *mut c_void,
    _text: *const u16,
    _caption: *const u16,
    _u_type: u32,
    _lang_id: u16,
) -> i32 {
    1 // IDOK
});

/// Optional runtime hook backing `user32.dll!CreateDialogIndirectParamW`.
pub type CreateDialogIndirectFn = fn(
    h_inst: usize,
    lp_template: usize,
    hwnd_parent: usize,
    dlg_proc: usize,
    dw_init_param: isize,
) -> usize;

static ACTIVE_CREATE_DIALOG_INDIRECT_HOOK: std::sync::RwLock<Option<CreateDialogIndirectFn>> =
    std::sync::RwLock::new(None);

/// Installs or clears the runtime hook for `user32.dll!CreateDialogIndirectParamW`.
pub fn set_create_dialog_indirect_hook(hook: Option<CreateDialogIndirectFn>) {
    *ACTIVE_CREATE_DIALOG_INDIRECT_HOOK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
}

hcb4_abi_fn!(pub hle_create_dialog_indirect_param_w(
    h_inst: *mut c_void,
    lp_template: *const c_void,
    hwnd_parent: *mut c_void,
    dlg_proc: usize,
    dw_init_param: isize,
) -> *mut c_void {
    if let Some(hook) = *ACTIVE_CREATE_DIALOG_INDIRECT_HOOK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return hook(
            h_inst as usize,
            lp_template as usize,
            hwnd_parent as usize,
            dlg_proc,
            dw_init_param,
        ) as *mut c_void;
    }
    ptr::null_mut()
});

hcb4_abi_fn!(pub hle_wvsprintf_w(out: *mut u16, fmt: *const u16, args: *const u64) -> i32 {
    if !is_valid_mut_ptr(out) || !is_valid_ptr(fmt) {
        return 0;
    }
    let fmt_s = String::from_utf16_lossy(&read_wstr_vec(fmt, WVSPRINTF_MAX_CHARS));
    let chars: Vec<char> = fmt_s.chars().collect();
    let mut rendered = String::new();
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    let next_arg = |idx: &mut usize| -> u64 {
        let v = if is_valid_ptr(args) {
            *args.add(*idx)
        } else {
            0
        };
        *idx += 1;
        v
    };
    while i < chars.len() && rendered.len() < WVSPRINTF_MAX_CHARS {
        if chars[i] != '%' {
            rendered.push(chars[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i < chars.len() && chars[i] == '%' {
            rendered.push('%');
            i += 1;
            continue;
        }
        let mut zero_pad = false;
        let mut left_align = false;
        while i < chars.len() {
            match chars[i] {
                '0' => zero_pad = true,
                '-' => left_align = true,
                ' ' | '+' | '#' => {}
                _ => break,
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < chars.len() && chars[i].is_ascii_digit() {
            width = width.saturating_mul(10).saturating_add((chars[i] as u8 - b'0') as usize);
            i += 1;
        }
        let mut precision: Option<usize> = None;
        if i < chars.len() && chars[i] == '.' {
            i += 1;
            let mut p = 0usize;
            while i < chars.len() && chars[i].is_ascii_digit() {
                p = p.saturating_mul(10).saturating_add((chars[i] as u8 - b'0') as usize);
                i += 1;
            }
            precision = Some(p);
        }
        let mut long_mod = 0u8; // 0=default, 1=h, 2=l, 3=ll/I64
        while i < chars.len() {
            match chars[i] {
                'h' => {
                    long_mod = 1;
                    i += 1;
                }
                'l' => {
                    long_mod = if long_mod == 2 { 3 } else { 2 };
                    i += 1;
                }
                'I' if i + 2 < chars.len() && chars[i + 1] == '6' && chars[i + 2] == '4' => {
                    long_mod = 3;
                    i += 3;
                }
                'I' if i + 2 < chars.len() && chars[i + 1] == '3' && chars[i + 2] == '2' => {
                    i += 3;
                }
                _ => break,
            }
        }
        if i >= chars.len() {
            break;
        }
        let spec = chars[i];
        i += 1;
        let val = next_arg(&mut arg_idx);
        let mut piece = match spec {
            'd' | 'i' => {
                if long_mod == 3 {
                    format!("{}", val as i64)
                } else {
                    format!("{}", val as i32)
                }
            }
            'u' => {
                if long_mod == 3 {
                    format!("{val}")
                } else {
                    format!("{}", val as u32)
                }
            }
            'x' => {
                if long_mod == 3 {
                    format!("{val:x}")
                } else {
                    format!("{:x}", val as u32)
                }
            }
            'X' => {
                if long_mod == 3 {
                    format!("{val:X}")
                } else {
                    format!("{:X}", val as u32)
                }
            }
            'p' => format!("{val:016X}"),
            'c' | 'C' => char::from_u32((val & 0xFFFF) as u32)
                .map_or_else(String::new, |c| c.to_string()),
            's' | 'S' => {
                let p = val as usize;
                let s = if p < MIN_VALID_GUEST_PTR {
                    String::from("(null)")
                } else if long_mod == 1 || spec == 'S' {
                    String::from_utf8_lossy(&read_cstr_vec(p as *const u8, WVSPRINTF_MAX_CHARS))
                        .into_owned()
                } else {
                    String::from_utf16_lossy(&read_wstr_vec(p as *const u16, WVSPRINTF_MAX_CHARS))
                };
                if let Some(lim) = precision {
                    s.chars().take(lim).collect()
                } else {
                    s
                }
            }
            _ => format!("%{spec}"),
        };
        if width > piece.len() {
            let pad = width - piece.len();
            let pad_ch = if zero_pad && !left_align && matches!(spec, 'd' | 'i' | 'u' | 'x' | 'X') {
                '0'
            } else {
                ' '
            };
            let filler: String = std::iter::repeat(pad_ch).take(pad).collect();
            if left_align {
                piece.push_str(&filler);
            } else {
                piece = format!("{filler}{piece}");
            }
        }
        rendered.push_str(&piece);
    }
    let enc: Vec<u16> = rendered.encode_utf16().collect();
    write_wstr(out, WVSPRINTF_MAX_CHARS + 1, &enc) as i32
});

// ---- 9. UxTheme.dll ----

hcb4_abi_fn!(pub hle_begin_buffered_paint(
    hdc_target: *mut c_void,
    prc_target: *const i32,
    _dw_format: u32,
    _p_paint_params: *const c_void,
    phdc: *mut *mut c_void,
) -> *mut c_void {
    if !is_valid_ptr(prc_target) || !is_valid_mut_ptr(phdc) {
        return ptr::null_mut();
    }
    let rect = WinRect {
        left: *prc_target,
        top: *prc_target.add(1),
        right: *prc_target.add(2),
        bottom: *prc_target.add(3),
    };
    let w = (rect.right - rect.left).clamp(1, MAX_BUF_PAINT_DIM) as u32;
    let h = (rect.bottom - rect.top).clamp(1, MAX_BUF_PAINT_DIM) as u32;
    let mem_hdc = NEXT_BP_HDC.fetch_add(1, Ordering::Relaxed);
    GdiFramebufferStore::global().ensure_surface_size(mem_hdc, w, h);
    let handle = NEXT_BP_HANDLE.fetch_add(1, Ordering::Relaxed);
    let entry = BufferedPaintEntry {
        target_hdc: hdc_target as usize,
        mem_hdc,
        rect,
        width: w,
        height: h,
        pixels: vec![0u32; (w as usize).saturating_mul(h as usize)],
    };
    if let Ok(mut map) = buf_paints().lock() {
        map.insert(handle, entry);
    }
    *phdc = mem_hdc as *mut c_void;
    handle as *mut c_void
});

hcb4_abi_fn!(pub hle_end_buffered_paint(h_bp: *mut c_void, f_update_target: i32) -> i32 {
    let entry = buf_paints()
        .lock()
        .ok()
        .and_then(|mut map| map.remove(&(h_bp as usize)));
    let Some(e) = entry else {
        return E_INVALIDARG;
    };
    if f_update_target != 0 && e.target_hdc != 0 {
        let _ = GdiFramebufferStore::global().blit_hdc_to_hdc(
            e.target_hdc,
            e.rect.left,
            e.rect.top,
            e.width as i32,
            e.height as i32,
            e.mem_hdc,
            0,
            0,
        );
    }
    S_OK
});

hcb4_abi_fn!(pub hle_get_buffered_paint_bits(
    h_bp: *mut c_void,
    ppb_buffer: *mut *mut u32,
    pcx_row: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(ppb_buffer) || !is_valid_mut_ptr(pcx_row) {
        return E_INVALIDARG;
    }
    let Ok(mut map) = buf_paints().lock() else {
        return E_FAIL;
    };
    let Some(e) = map.get_mut(&(h_bp as usize)) else {
        return E_INVALIDARG;
    };
    *ppb_buffer = e.pixels.as_mut_ptr();
    *pcx_row = e.width as i32;
    S_OK
});

hcb4_abi_fn!(pub hle_begin_buffered_animation(
    _hwnd: *mut c_void,
    _hdc_target: *mut c_void,
    prc_target: *const i32,
    _dw_format: u32,
    _p_paint_params: *const c_void,
    _p_anim_params: *const c_void,
    phdc_from: *mut *mut c_void,
    phdc_to: *mut *mut c_void,
) -> *mut c_void {
    if !is_valid_ptr(prc_target) {
        return ptr::null_mut();
    }
    let from_hdc = NEXT_BP_HDC.fetch_add(1, Ordering::Relaxed);
    let to_hdc = NEXT_BP_HDC.fetch_add(1, Ordering::Relaxed);
    let handle = NEXT_BA_HANDLE.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut map) = buf_anims().lock() {
        map.insert(
            handle,
            BufferedAnimEntry {
                _from_hdc: from_hdc,
                _to_hdc: to_hdc,
            },
        );
    }
    if is_valid_mut_ptr(phdc_from) {
        *phdc_from = from_hdc as *mut c_void;
    }
    if is_valid_mut_ptr(phdc_to) {
        *phdc_to = to_hdc as *mut c_void;
    }
    handle as *mut c_void
});

hcb4_abi_fn!(pub hle_end_buffered_animation(h_ba: *mut c_void, _f_update_target: i32) -> i32 {
    if let Ok(mut map) = buf_anims().lock() {
        let _ = map.remove(&(h_ba as usize));
    }
    S_OK
});

hcb4_abi_fn!(pub hle_buffered_paint_render_animation(
    _hwnd: *mut c_void,
    _hdc_target: *mut c_void,
) -> i32 {
    0
});

hcb4_abi_fn!(pub hle_buffered_paint_stop_all_animations(_hwnd: *mut c_void) -> i32 {
    S_OK
});

hcb4_abi_fn!(pub hle_draw_theme_text_ex(
    _h_theme: *mut c_void,
    _hdc: *mut c_void,
    _part_id: i32,
    _state_id: i32,
    psz_text: *const u16,
    cch_text: i32,
    dw_text_flags: u32,
    p_rect: *mut i32,
    _p_options: *const c_void,
) -> i32 {
    if (dw_text_flags & DT_CALCRECT) != 0 && is_valid_mut_ptr(p_rect) && is_valid_ptr(psz_text) {
        let len = if cch_text < 0 {
            read_wstr_vec(psz_text, 4096).len()
        } else {
            cch_text as usize
        };
        let left = *p_rect;
        let top = *p_rect.add(1);
        *p_rect.add(2) = left.saturating_add((len.saturating_mul(7)) as i32);
        *p_rect.add(3) = top.saturating_add(16);
    }
    S_OK
});

hcb4_abi_fn!(pub hle_get_theme_transition_duration(
    _h_theme: *mut c_void,
    _part_id: i32,
    _state_id_from: i32,
    _state_id_to: i32,
    _prop_id: i32,
    pdw_duration: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pdw_duration) {
        return E_INVALIDARG;
    }
    *pdw_duration = 0;
    S_OK
});

// ---- 10. 7-Zip (KERNEL32 DOS FILETIME / MoveFileWithProgressW / SetFileApisToOEM / msvcrt C++) ----

hcb4_abi_fn!(pub hle_dos_date_time_to_file_time(
    w_fat_date: u16,
    w_fat_time: u16,
    lp_file_time: *mut u64,
) -> i32 {
    if !is_valid_mut_ptr(lp_file_time) {
        return 0;
    }
    let year = 1980i64 + i64::from((w_fat_date >> 9) & 0x7F);
    let month = i64::from((w_fat_date >> 5) & 0x0F).clamp(1, 12);
    let day = i64::from(w_fat_date & 0x1F).clamp(1, 31);
    let hour = i64::from((w_fat_time >> 11) & 0x1F).min(23);
    let min = i64::from((w_fat_time >> 5) & 0x3F).min(59);
    let sec = i64::from((w_fat_time & 0x1F) * 2).min(59);
    // Howard Hinnant civil-from/to-days shifted to Windows epoch (1601-01-01).
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_since_1970 = era * 146_097 + doe - 719_468;
    let days_since_1601 = days_since_1970 + 134_774;
    let secs = days_since_1601 * 86_400 + hour * 3_600 + min * 60 + sec;
    *lp_file_time = (secs.max(0) as u64).saturating_mul(10_000_000);
    1
});

hcb4_abi_fn!(pub hle_file_time_to_dos_date_time(
    lp_file_time: *const u64,
    lp_fat_date: *mut u16,
    lp_fat_time: *mut u16,
) -> i32 {
    if !is_valid_ptr(lp_file_time) || !is_valid_mut_ptr(lp_fat_date) || !is_valid_mut_ptr(lp_fat_time)
    {
        return 0;
    }
    let ft = *lp_file_time;
    let secs_1601 = (ft / 10_000_000) as i64;
    let days_1601 = secs_1601.div_euclid(86_400);
    let sod = secs_1601.rem_euclid(86_400);
    let z = days_1601 - 134_774 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = (y + i64::from(m <= 2)).clamp(1980, 2107);
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    *lp_fat_date = (((year - 1980) as u16) << 9) | ((m as u16) << 5) | (d as u16);
    *lp_fat_time = ((hour as u16) << 11) | ((min as u16) << 5) | ((sec / 2) as u16);
    1
});

hcb4_abi_fn!(pub hle_move_file_with_progress_w(
    _lp_existing: *const u16,
    _lp_new: *const u16,
    _lp_progress: *const c_void,
    _lp_data: *mut c_void,
    _dw_flags: u32,
) -> i32 {
    0
});

hcb4_abi_fn!(pub hle_set_file_apis_to_oem() -> () {});

hcb4_abi_fn!(pub hle_msvcrt_type_info_dtor(_this: *mut c_void) -> () {});

hcb4_abi_fn!(pub hle_msvcrt_terminate() -> () {});

/// Helper to free a string allocated by `StrDupW` if called from tests.
#[cfg(test)]
fn free_dup_wstr(p: *mut u16) {
    if let Ok(mut map) = dup_strings().lock() {
        if let Some(layout) = map.remove(&(p as usize)) {
            unsafe { dealloc(p.cast(), layout) };
        }
    }
}
#[cfg(not(test))]
#[allow(dead_code)]
fn free_dup_wstr(_p: *mut u16) {
    let _ = dealloc;
}

/// Classifies symbols implemented in `human_cpp_batch4`.
#[must_use]
pub fn classify_export(canonical_dll: &str, name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let dll = canonical_module_name(canonical_dll);
    let addr = match (dll.as_str(), sym_name) {
        ("advapi32.dll", "IsTextUnicode") => hle_is_text_unicode as *const () as usize,
        (
            "api-ms-win-core-path-l1-1-0.dll" | "kernelbase.dll" | "kernel32.dll",
            "PathCchRemoveExtension",
        ) => hle_path_cch_remove_extension as *const () as usize,
        ("comctl32.dll", "CreateMappedBitmap" | "#8") => {
            hle_create_mapped_bitmap as *const () as usize
        }
        ("comctl32.dll", "ImageList_GetIcon") => hle_image_list_get_icon as *const () as usize,
        ("comctl32.dll", "ImageList_Draw") => hle_image_list_draw as *const () as usize,
        ("comctl32.dll", "InitMUILanguage") => hle_init_mui_language as *const () as usize,
        ("comctl32.dll", "CreateStatusWindowW") => hle_create_status_window_w as *const () as usize,
        ("gdi32.dll", "SetDIBits") => hle_set_di_bits as *const () as usize,
        ("gdi32.dll", "SelectClipRgn") => hle_select_clip_rgn as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetSystemDefaultUILanguage") => {
            hle_get_system_default_ui_language as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadUILanguage") => {
            hle_set_thread_ui_language as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "lstrcmpiA") => hle_lstrcmpi_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "lstrcpyW") => hle_lstrcpy_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "lstrcpynW") => hle_lstrcpyn_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetStringTypeExW") => {
            hle_get_string_type_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetPrivateProfileSectionNamesW") => {
            hle_get_private_profile_section_names_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetPrivateProfileSectionW") => {
            hle_get_private_profile_section_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WritePrivateProfileSectionW") => {
            hle_write_private_profile_section_w as *const () as usize
        }
        ("shell32.dll", "SHGetNewLinkInfoW" | "#180") => {
            hle_sh_get_new_link_info_w as *const () as usize
        }
        ("shell32.dll", "SHCreateDirectoryExW") => {
            hle_sh_create_directory_ex_w as *const () as usize
        }
        ("shell32.dll", "SHGetDataFromIDListW") => {
            hle_sh_get_data_from_id_list_w as *const () as usize
        }
        ("shlwapi.dll", "StrCmpICA" | "#157") => hle_str_cmp_ic_a as *const () as usize,
        ("shlwapi.dll", "SHAutoComplete") => hle_sh_auto_complete as *const () as usize,
        ("shlwapi.dll", "StrCmpW") => hle_str_cmp_w as *const () as usize,
        ("shlwapi.dll", "StrCmpIW") => hle_str_cmp_i_w as *const () as usize,
        ("shlwapi.dll", "StrCmpNA") => hle_str_cmp_n_a as *const () as usize,
        ("shlwapi.dll", "StrCmpNW") => hle_str_cmp_n_w as *const () as usize,
        ("shlwapi.dll", "StrCSpnA") => hle_str_cspn_a as *const () as usize,
        ("shlwapi.dll", "StrSpnW") => hle_str_spn_w as *const () as usize,
        ("shlwapi.dll", "StrDupW") => hle_str_dup_w as *const () as usize,
        ("shlwapi.dll", "StrCatBuffW") => hle_str_cat_buff_w as *const () as usize,
        ("shlwapi.dll", "StrTrimA") => hle_str_trim_a as *const () as usize,
        ("shlwapi.dll", "StrTrimW") => hle_str_trim_w as *const () as usize,
        ("shlwapi.dll", "StrToIntExW") => hle_str_to_int_ex_w as *const () as usize,
        ("shlwapi.dll", "StrFormatByteSizeW") => hle_str_format_byte_size_w as *const () as usize,
        ("shlwapi.dll", "StrFormatByteSizeEx") => hle_str_format_byte_size_ex as *const () as usize,
        ("shlwapi.dll", "StrRetToBufW") => hle_str_ret_to_buf_w as *const () as usize,
        ("shlwapi.dll", "UrlCreateFromPathW") => hle_url_create_from_path_w as *const () as usize,
        ("shlwapi.dll", "PathAppendW") => hle_path_append_w as *const () as usize,
        ("shlwapi.dll", "PathCommonPrefixW") => hle_path_common_prefix_w as *const () as usize,
        ("shlwapi.dll", "PathCompactPathExW") => hle_path_compact_path_ex_w as *const () as usize,
        ("shlwapi.dll", "PathGetDriveNumberW") => hle_path_get_drive_number_w as *const () as usize,
        ("shlwapi.dll", "PathIsPrefixW") => hle_path_is_prefix_w as *const () as usize,
        ("shlwapi.dll", "PathIsRootW") => hle_path_is_root_w as *const () as usize,
        ("shlwapi.dll", "PathQuoteSpacesW") => hle_path_quote_spaces_w as *const () as usize,
        ("shlwapi.dll", "PathUnquoteSpacesW") => hle_path_unquote_spaces_w as *const () as usize,
        ("shlwapi.dll", "PathRemoveExtensionW") => {
            hle_path_remove_extension_w as *const () as usize
        }
        ("shlwapi.dll", "PathStripToRootW") => hle_path_strip_to_root_w as *const () as usize,
        ("shlwapi.dll", "PathRelativePathToW") => hle_path_relative_path_to_w as *const () as usize,
        ("shlwapi.dll", "PathUnExpandEnvStringsW") => {
            hle_path_unexpand_env_strings_w as *const () as usize
        }
        ("user32.dll", "CharLowerA") => hle_char_lower_a as *const () as usize,
        ("user32.dll", "CharPrevW") => hle_char_prev_w as *const () as usize,
        ("user32.dll", "CharUpperBuffW") => hle_char_upper_buff_w as *const () as usize,
        ("user32.dll", "IsCharAlphaNumericA") => hle_is_char_alpha_numeric_a as *const () as usize,
        ("user32.dll", "IsCharAlphaNumericW") => hle_is_char_alpha_numeric_w as *const () as usize,
        ("user32.dll", "IsCharLowerW") => hle_is_char_lower_w as *const () as usize,
        ("user32.dll", "IsCharUpperW") => hle_is_char_upper_w as *const () as usize,
        ("user32.dll", "EqualRect") => hle_equal_rect as *const () as usize,
        ("user32.dll", "ChildWindowFromPoint") => hle_child_window_from_point as *const () as usize,
        ("user32.dll", "DrawAnimatedRects") => hle_draw_animated_rects as *const () as usize,
        ("user32.dll", "LockSetForegroundWindow") => {
            hle_lock_set_foreground_window as *const () as usize
        }
        ("user32.dll", "ShowOwnedPopups") => hle_show_owned_popups as *const () as usize,
        ("user32.dll", "GetComboBoxInfo") => hle_get_combo_box_info as *const () as usize,
        ("user32.dll", "GetMenuStringW") => hle_get_menu_string_w as *const () as usize,
        ("user32.dll", "MessageBoxExW") => hle_message_box_ex_w as *const () as usize,
        ("user32.dll", "CreateDialogIndirectParamW") => {
            hle_create_dialog_indirect_param_w as *const () as usize
        }
        ("user32.dll", "wvsprintfW") => hle_wvsprintf_w as *const () as usize,
        ("uxtheme.dll", "BeginBufferedPaint") => hle_begin_buffered_paint as *const () as usize,
        ("uxtheme.dll", "EndBufferedPaint") => hle_end_buffered_paint as *const () as usize,
        ("uxtheme.dll", "GetBufferedPaintBits") => {
            hle_get_buffered_paint_bits as *const () as usize
        }
        ("uxtheme.dll", "BeginBufferedAnimation") => {
            hle_begin_buffered_animation as *const () as usize
        }
        ("uxtheme.dll", "EndBufferedAnimation") => hle_end_buffered_animation as *const () as usize,
        ("uxtheme.dll", "BufferedPaintRenderAnimation") => {
            hle_buffered_paint_render_animation as *const () as usize
        }
        ("uxtheme.dll", "BufferedPaintStopAllAnimations") => {
            hle_buffered_paint_stop_all_animations as *const () as usize
        }
        ("uxtheme.dll", "DrawThemeTextEx") => hle_draw_theme_text_ex as *const () as usize,
        ("uxtheme.dll", "GetThemeTransitionDuration") => {
            hle_get_theme_transition_duration as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DosDateTimeToFileTime") => {
            hle_dos_date_time_to_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FileTimeToDosDateTime") => {
            hle_file_time_to_dos_date_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MoveFileWithProgressW") => {
            hle_move_file_with_progress_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileApisToOEM") => {
            hle_set_file_apis_to_oem as *const () as usize
        }
        ("msvcrt.dll", "??1type_info@@UEAA@XZ") => hle_msvcrt_type_info_dtor as *const () as usize,
        ("msvcrt.dll", "?terminate@@YAXXZ") => hle_msvcrt_terminate as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn batch4_path_and_string_helpers_work() {
        unsafe {
            let mut path = to_w("C:\\dir\\notes.txt");
            assert_eq!(
                hle_path_cch_remove_extension(path.as_mut_ptr(), path.len()),
                S_OK
            );
            assert_eq!(
                String::from_utf16_lossy(&read_wstr_vec(path.as_ptr(), 64)),
                "C:\\dir\\notes"
            );

            let mut rel = vec![0u16; 64];
            let from = to_w("C:\\a\\b\\file.txt");
            let to = to_w("C:\\a\\c\\other.txt");
            assert_eq!(
                hle_path_relative_path_to_w(rel.as_mut_ptr(), from.as_ptr(), 0, to.as_ptr(), 0),
                1
            );
            assert_eq!(
                String::from_utf16_lossy(&read_wstr_vec(rel.as_ptr(), 64)),
                "..\\c\\other.txt"
            );

            let mut out = vec![0u16; 64];
            assert_eq!(
                hle_str_format_byte_size_ex(2048, 0, out.as_mut_ptr(), 64),
                S_OK
            );
            assert_eq!(
                String::from_utf16_lossy(&read_wstr_vec(out.as_ptr(), 64)),
                "2.00 KB"
            );

            let mut url = vec![0u16; 128];
            let mut cap = 128u32;
            let src = to_w("C:\\my dir\\a.txt");
            assert_eq!(
                hle_url_create_from_path_w(src.as_ptr(), url.as_mut_ptr(), &mut cap, 0),
                S_OK
            );
            assert_eq!(
                String::from_utf16_lossy(&read_wstr_vec(url.as_ptr(), 128)),
                "file:///C:/my%20dir/a.txt"
            );

            let dup = hle_str_dup_w(src.as_ptr());
            assert_eq!(hle_str_cmp_w(dup, src.as_ptr()), 0);
            free_dup_wstr(dup);

            let mut trimmed = to_w("  hi  ");
            let chars = to_w(" ");
            assert_eq!(hle_str_trim_w(trimmed.as_mut_ptr(), chars.as_ptr()), 1);
            assert_eq!(
                String::from_utf16_lossy(&read_wstr_vec(trimmed.as_ptr(), 16)),
                "hi"
            );

            let mut num = 0i32;
            let hex = to_w("0x1A");
            assert_eq!(
                hle_str_to_int_ex_w(hex.as_ptr(), STIF_SUPPORT_HEX, &mut num),
                1
            );
            assert_eq!(num, 26);

            let fmt = to_w("%s:%04X:%d");
            let word = to_w("ok");
            let args = [word.as_ptr() as usize as u64, 0x2A, 7];
            let mut fbuf = vec![0u16; 64];
            let written = hle_wvsprintf_w(fbuf.as_mut_ptr(), fmt.as_ptr(), args.as_ptr());
            assert_eq!(written, 9);
            assert_eq!(
                String::from_utf16_lossy(&read_wstr_vec(fbuf.as_ptr(), 64)),
                "ok:002A:7"
            );
        }
    }

    #[test]
    fn batch4_uxtheme_buffered_paint_and_is_text_unicode() {
        unsafe {
            let rect = [0i32, 0, 16, 8];
            let mut hdc = ptr::null_mut();
            let hbp =
                hle_begin_buffered_paint(ptr::null_mut(), rect.as_ptr(), 0, ptr::null(), &mut hdc);
            assert!(!hbp.is_null());
            assert!(!hdc.is_null());
            let mut bits = ptr::null_mut();
            let mut stride = 0i32;
            assert_eq!(
                hle_get_buffered_paint_bits(hbp, &mut bits, &mut stride),
                S_OK
            );
            assert!(!bits.is_null());
            assert_eq!(stride, 16);
            assert_eq!(hle_end_buffered_paint(hbp, 0), S_OK);

            let sample: Vec<u16> = "Hello".encode_utf16().collect();
            let bytes = std::slice::from_raw_parts(sample.as_ptr().cast::<u8>(), sample.len() * 2);
            let mut res = 0i32;
            assert_eq!(
                hle_is_text_unicode(bytes.as_ptr().cast(), bytes.len() as i32, &mut res),
                1
            );
        }
    }
}
