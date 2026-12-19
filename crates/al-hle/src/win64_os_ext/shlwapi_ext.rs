//! Pure-Rust Win64 ABI HLE exports for `shlwapi.dll` path, string, URL, and `IStream` helpers,
//! authored strictly from public Windows SDK `shlwapi.h` documentation and RFC 3986.
//! Zero external crates and zero host filesystem escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/

use super::shell32::{path_find_extension_offset, path_remove_file_spec_units};
use super::{
    default_os_ext, read_cstr_bounded, read_guid_unaligned, read_wstr_bounded, E_INVALIDARG,
    E_NOINTERFACE, E_POINTER, S_FALSE, S_OK,
};
use crate::d3d12_com::Guid;
use al_core::HleCallDisposition;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

const SHLWAPI_DLL: &str = "shlwapi.dll";
const MIN_GUEST_PTR: usize = 0x10000;
const MAX_PATH_UNITS: usize = 260;
const MAX_URL_UNITS: usize = 2084;
const E_INSUFFICIENT_BUFFER: i32 = 0x8007_007A_u32 as i32; // HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)
const STG_E_INVALIDFUNCTION: i32 = 0x8003_0001_u32 as i32;
const STG_E_INVALIDPOINTER: i32 = 0x8003_0009_u32 as i32;
const STG_E_INVALIDPARAMETER: i32 = 0x8003_0057_u32 as i32;
const STG_E_CANTSAVE: i32 = 0x8003_0103_u32 as i32;

// URLIS enum values (shlwapi.h)
const URLIS_URL: i32 = 0;
const URLIS_OPAQUE: i32 = 1;
const URLIS_NOHISTORY: i32 = 2;
const URLIS_FILEURL: i32 = 3;
const URLIS_APPLIABLE: i32 = 4;
const URLIS_DIRECTORY: i32 = 5;
const URLIS_HASQUERY: i32 = 6;

// URL escape/unescape flags (shlwapi.h)
const URL_UNESCAPE_INPLACE: u32 = 0x0010_0000;
const URL_ESCAPE_SPACES_ONLY: u32 = 0x0400_0000;
const URL_ESCAPE_PERCENT: u32 = 0x0000_1000;
const URL_ESCAPE_SEGMENT_ONLY: u32 = 0x0000_2000;
const URL_ESCAPE_AS_UTF8: u32 = 0x0004_0000;

// STREAM_SEEK enum values (objidl.h)
const STREAM_SEEK_SET: u32 = 0;
const STREAM_SEEK_CUR: u32 = 1;
const STREAM_SEEK_END: u32 = 2;
const STGTY_STREAM: u32 = 2;

const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const IID_ISEQUENTIAL_STREAM: Guid = Guid::new(
    0x0C73_3A30,
    0x2A1C,
    0x11CE,
    [0xAD, 0xE5, 0x00, 0xAA, 0x00, 0x44, 0x77, 0x3D],
);
const IID_ISTREAM: Guid = Guid::new(
    0x0000_000C,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);

#[inline]
fn valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_GUEST_PTR
}

#[inline]
fn valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_GUEST_PTR
}

#[inline]
fn record(sym: &str) {
    if let Some(rec) = default_os_ext().recorder() {
        rec.record_hle_call(SHLWAPI_DLL, sym, HleCallDisposition::Handled);
    }
}

unsafe fn read_wunits(ptr: *const u16, max_units: usize) -> Option<Vec<u16>> {
    if !valid_ptr(ptr) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..max_units {
        let ch = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    Some(out)
}

unsafe fn read_aunits(ptr: *const u8, max_bytes: usize) -> Option<Vec<u8>> {
    if !valid_ptr(ptr) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..max_bytes {
        let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if b == 0 {
            break;
        }
        out.push(b);
    }
    Some(out)
}

unsafe fn write_cstr_buf(dst: *mut u8, s: &str, cap: usize) -> bool {
    if !valid_mut_ptr(dst) || cap == 0 {
        return false;
    }
    let bytes = s.as_bytes();
    if bytes.len() + 1 > cap {
        return false;
    }
    unsafe {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        ptr::write_unaligned(dst.add(bytes.len()), 0);
    }
    true
}

unsafe fn write_wstr_buf(dst: *mut u16, s: &str, cap: usize) -> bool {
    if !valid_mut_ptr(dst) || cap == 0 {
        return false;
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    if units.len() + 1 > cap {
        return false;
    }
    unsafe {
        if !units.is_empty() {
            ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
        }
        ptr::write_unaligned(dst.add(units.len()), 0);
    }
    true
}

// ---- Pure-Rust Path Logic ----

/// Canonicalizes a Windows path string by collapsing `.` and `..` segments per `PathCanonicalizeW`.
#[must_use]
pub fn canonicalize_path_str(input: &str) -> String {
    if input.is_empty() {
        return "\\".to_owned();
    }
    let (prefix, rest) = if input.len() >= 2
        && input.as_bytes()[0].is_ascii_alphabetic()
        && input.as_bytes()[1] == b':'
    {
        let drive = &input[..2];
        let after = &input[2..];
        if after.starts_with('\\') || after.starts_with('/') {
            (format!("{drive}\\"), &after[1..])
        } else {
            (drive.to_owned(), after)
        }
    } else if input.starts_with("\\\\") || input.starts_with("//") {
        ("\\\\".to_owned(), &input[2..])
    } else if input.starts_with('\\') || input.starts_with('/') {
        ("\\".to_owned(), &input[1..])
    } else {
        (String::new(), input)
    };

    let rooted = prefix.ends_with('\\');
    let mut stack: Vec<&str> = Vec::new();
    for seg in rest.split(['\\', '/']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(last) = stack.last() {
                if *last != ".." {
                    stack.pop();
                    continue;
                }
            }
            if !rooted {
                stack.push("..");
            }
        } else {
            stack.push(seg);
        }
    }

    if stack.is_empty() {
        if prefix.is_empty() {
            "\\".to_owned()
        } else {
            prefix
        }
    } else {
        let joined = stack.join("\\");
        if prefix.is_empty() {
            joined
        } else {
            format!("{prefix}{joined}")
        }
    }
}

/// Combines a directory and relative/absolute file path per `PathCombineW`.
#[must_use]
pub fn combine_path_str(dir: Option<&str>, file: Option<&str>) -> String {
    let d = dir.unwrap_or("");
    let f = file.unwrap_or("");
    if d.is_empty() && f.is_empty() {
        return String::new();
    }
    if d.is_empty() {
        return canonicalize_path_str(f);
    }
    if f.is_empty() {
        return canonicalize_path_str(d);
    }
    if !is_relative_path_str(f) {
        if (f.starts_with('\\') || f.starts_with('/'))
            && !(f.starts_with("\\\\") || f.starts_with("//"))
            && d.len() >= 2
            && d.as_bytes()[0].is_ascii_alphabetic()
            && d.as_bytes()[1] == b':'
        {
            return canonicalize_path_str(&format!("{}{}", &d[..2], f));
        }
        return canonicalize_path_str(f);
    }
    let sep = if d.ends_with('\\') || d.ends_with('/') {
        ""
    } else {
        "\\"
    };
    canonicalize_path_str(&format!("{d}{sep}{f}"))
}

#[must_use]
pub fn is_relative_path_str(path: &str) -> bool {
    let b = path.as_bytes();
    if b.is_empty() {
        return true;
    }
    if b[0] == b'\\' || b[0] == b'/' {
        return false;
    }
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return false;
    }
    true
}

/// Returns the byte offset of the filename component within `bytes` per `PathFindFileNameA`.
#[must_use]
pub fn path_find_file_name_offset_u8(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\\' || bytes[end - 1] == b'/') {
        end -= 1;
    }
    if end == 0 {
        return 0;
    }
    for i in (0..end).rev() {
        if bytes[i] == b'\\' || bytes[i] == b'/' {
            return i + 1;
        }
    }
    if end >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return 2;
    }
    0
}

/// Returns the UTF-16 offset of the filename component within `units` per `PathFindFileNameW`.
#[must_use]
pub fn path_find_file_name_offset_u16(units: &[u16]) -> usize {
    if units.is_empty() {
        return 0;
    }
    let mut end = units.len();
    while end > 0 && (units[end - 1] == b'\\' as u16 || units[end - 1] == b'/' as u16) {
        end -= 1;
    }
    if end == 0 {
        return 0;
    }
    for i in (0..end).rev() {
        if units[i] == b'\\' as u16 || units[i] == b'/' as u16 {
            return i + 1;
        }
    }
    if end >= 2
        && units[0] < 128
        && (units[0] as u8).is_ascii_alphabetic()
        && units[1] == b':' as u16
    {
        return 2;
    }
    0
}

/// Matches a filename against a single `*` / `?` wildcard pattern (ASCII case-insensitive).
#[must_use]
fn match_single_wildcard_u16(text: &[u16], pattern: &[u16]) -> bool {
    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < text.len() {
        if pi < pattern.len() && pattern[pi] == b'*' as u16 {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if pi < pattern.len()
            && (pattern[pi] == b'?' as u16 || eq_ci_u16(text[ti], pattern[pi]))
        {
            ti += 1;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == b'*' as u16 {
        pi += 1;
    }
    pi == pattern.len()
}

/// Full `PathMatchSpecW` matcher supporting `*`, `?`, and `;`-separated pattern lists.
#[must_use]
pub fn path_match_spec(text: &str, spec: &str) -> bool {
    let text_u: Vec<u16> = text.encode_utf16().collect();
    for pat in spec.split(';') {
        let trimmed = pat.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Per shlwapi spec, "*.*" matches everything including names without dots.
        if trimmed == "*.*" || trimmed == "*" {
            return true;
        }
        let pat_u: Vec<u16> = trimmed.encode_utf16().collect();
        if match_single_wildcard_u16(&text_u, &pat_u) {
            return true;
        }
    }
    false
}

#[inline]
fn fold_lower_u16(ch: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&ch) {
        ch + 32
    } else if let Some(c) = char::from_u32(ch as u32) {
        let mut lower = c.to_lowercase();
        let first = lower.next().unwrap_or(c);
        if lower.next().is_none() && (first as u32) <= u16::MAX as u32 {
            first as u16
        } else {
            ch
        }
    } else {
        ch
    }
}

#[inline]
fn eq_ci_u16(a: u16, b: u16) -> bool {
    a == b || fold_lower_u16(a) == fold_lower_u16(b)
}

#[inline]
fn eq_ci_u8(a: u8, b: u8) -> bool {
    a.eq_ignore_ascii_case(&b)
}

/// Natural numeric string comparison matching Windows Explorer `StrCmpLogicalW`.
#[must_use]
pub fn str_cmp_logical_u16(a: &[u16], b: &[u16]) -> i32 {
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < a.len() && ib < b.len() {
        let a_digit = (b'0' as u16..=b'9' as u16).contains(&a[ia]);
        let b_digit = (b'0' as u16..=b'9' as u16).contains(&b[ib]);
        if a_digit && b_digit {
            let a_start = ia;
            while ia < a.len() && (b'0' as u16..=b'9' as u16).contains(&a[ia]) {
                ia += 1;
            }
            let b_start = ib;
            while ib < b.len() && (b'0' as u16..=b'9' as u16).contains(&b[ib]) {
                ib += 1;
            }
            let a_run = &a[a_start..ia];
            let b_run = &b[b_start..ib];
            let a_nz = a_run
                .iter()
                .position(|&c| c != b'0' as u16)
                .unwrap_or(a_run.len());
            let b_nz = b_run
                .iter()
                .position(|&c| c != b'0' as u16)
                .unwrap_or(b_run.len());
            let a_sig = &a_run[a_nz..];
            let b_sig = &b_run[b_nz..];
            if a_sig.len() != b_sig.len() {
                return if a_sig.len() < b_sig.len() { -1 } else { 1 };
            }
            for (&da, &db) in a_sig.iter().zip(b_sig.iter()) {
                if da != db {
                    return if da < db { -1 } else { 1 };
                }
            }
            // Equal numeric value: shorter run (fewer leading zeros) comes first per Win32 docs.
            if a_run.len() != b_run.len() {
                return if a_run.len() > b_run.len() { -1 } else { 1 };
            }
        } else {
            let la = fold_lower_u16(a[ia]);
            let lb = fold_lower_u16(b[ib]);
            if la != lb {
                return if la < lb { -1 } else { 1 };
            }
            ia += 1;
            ib += 1;
        }
    }
    if ia == a.len() && ib == b.len() {
        0
    } else if ia < a.len() {
        1
    } else {
        -1
    }
}

// ---- Pure-Rust RFC 3986 URL Helpers ----

fn split_scheme(url: &str) -> Option<(&str, &str)> {
    let colon = url.find(':')?;
    let scheme = &url[..colon];
    if scheme.is_empty() || !scheme.as_bytes()[0].is_ascii_alphabetic() {
        return None;
    }
    if !scheme
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return None;
    }
    Some((scheme, &url[colon + 1..]))
}

/// Removes `.` and `..` dot segments per RFC 3986 Section 5.2.4.
#[must_use]
fn remove_dot_segments(path: &str) -> String {
    let mut input = path;
    let mut output = String::with_capacity(path.len());
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix("../") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("./") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("/./") {
            input = &input[2..];
            let _ = rest;
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") {
            input = &input[3..];
            if let Some(pos) = output.rfind('/') {
                output.truncate(pos);
            } else {
                output.clear();
            }
        } else if input == "/.." {
            input = "/";
            if let Some(pos) = output.rfind('/') {
                output.truncate(pos);
            } else {
                output.clear();
            }
        } else if input == "." || input == ".." {
            input = "";
        } else {
            let start = usize::from(input.starts_with('/'));
            let next_slash = input[start..].find('/').map_or(input.len(), |p| start + p);
            output.push_str(&input[..next_slash]);
            input = &input[next_slash..];
        }
    }
    output
}

/// Canonicalizes a URL per RFC 3986 and `UrlCanonicalizeW`.
#[must_use]
pub fn url_canonicalize_str(url: &str) -> String {
    let trimmed = url.trim();
    let Some((scheme, rest)) = split_scheme(trimmed) else {
        return remove_dot_segments(trimmed);
    };
    let scheme_lower = scheme.to_ascii_lowercase();
    let (frag_less, fragment) = match rest.find('#') {
        Some(pos) => (&rest[..pos], Some(&rest[pos..])),
        None => (rest, None),
    };
    let (no_query, query) = match frag_less.find('?') {
        Some(pos) => (&frag_less[..pos], Some(&frag_less[pos..])),
        None => (frag_less, None),
    };
    let mut out = if let Some(after_slashes) = no_query.strip_prefix("//") {
        let auth_end = after_slashes.find('/').unwrap_or(after_slashes.len());
        let auth = &after_slashes[..auth_end];
        let raw_path = &after_slashes[auth_end..];
        let clean_path = if raw_path.is_empty() {
            if scheme_lower == "http" || scheme_lower == "https" {
                "/".to_owned()
            } else {
                String::new()
            }
        } else {
            remove_dot_segments(raw_path)
        };
        let auth_norm = if let Some(at) = auth.rfind('@') {
            format!("{}@{}", &auth[..at], auth[at + 1..].to_ascii_lowercase())
        } else {
            auth.to_ascii_lowercase()
        };
        format!("{scheme_lower}://{auth_norm}{clean_path}")
    } else {
        format!("{scheme_lower}:{}", remove_dot_segments(no_query))
    };
    if let Some(q) = query {
        out.push_str(q);
    }
    if let Some(f) = fragment {
        out.push_str(f);
    }
    out
}

/// Resolves a relative URL against a base URL per RFC 3986 Section 5.2.
#[must_use]
pub fn url_combine_str(base: &str, relative: &str) -> String {
    if relative.is_empty() {
        return url_canonicalize_str(base);
    }
    if split_scheme(relative).is_some() {
        return url_canonicalize_str(relative);
    }
    let Some((b_scheme, b_rest)) = split_scheme(base) else {
        return remove_dot_segments(relative);
    };
    if relative.starts_with("//") {
        return url_canonicalize_str(&format!("{b_scheme}:{relative}"));
    }
    let (b_no_frag, _) = match b_rest.find('#') {
        Some(p) => (&b_rest[..p], Some(&b_rest[p..])),
        None => (b_rest, None),
    };
    let (b_no_query, b_query) = match b_no_frag.find('?') {
        Some(p) => (&b_no_frag[..p], Some(&b_no_frag[p..])),
        None => (b_no_frag, None),
    };
    let (auth_prefix, b_path) = if let Some(after) = b_no_query.strip_prefix("//") {
        let auth_end = after.find('/').unwrap_or(after.len());
        (format!("//{}", &after[..auth_end]), &after[auth_end..])
    } else {
        (String::new(), b_no_query)
    };
    if relative.starts_with('#') {
        let mut s = format!("{b_scheme}:{auth_prefix}{b_path}");
        if let Some(q) = b_query {
            s.push_str(q);
        }
        s.push_str(relative);
        return url_canonicalize_str(&s);
    }
    if relative.starts_with('?') {
        return url_canonicalize_str(&format!("{b_scheme}:{auth_prefix}{b_path}{relative}"));
    }
    if relative.starts_with('/') {
        return url_canonicalize_str(&format!("{b_scheme}:{auth_prefix}{relative}"));
    }
    let merged = if !auth_prefix.is_empty() && b_path.is_empty() {
        format!("/{relative}")
    } else if let Some(last_slash) = b_path.rfind('/') {
        format!("{}{}", &b_path[..=last_slash], relative)
    } else {
        relative.to_owned()
    };
    url_canonicalize_str(&format!("{b_scheme}:{auth_prefix}{merged}"))
}

#[must_use]
fn is_unreserved_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~')
}

/// Percent-encodes a URL string according to `shlwapi.h` flags and RFC 3986.
#[must_use]
pub fn url_escape_str(input: &str, flags: u32) -> String {
    let spaces_only = (flags & URL_ESCAPE_SPACES_ONLY) != 0;
    let esc_percent = (flags & URL_ESCAPE_PERCENT) != 0;
    let seg_only = (flags & URL_ESCAPE_SEGMENT_ONLY) != 0;
    let _as_utf8 = (flags & URL_ESCAPE_AS_UTF8) != 0;
    let mut out = String::with_capacity(input.len() + 16);
    for b in input.bytes() {
        let encode = if spaces_only {
            b == b' ' || (esc_percent && b == b'%')
        } else if seg_only {
            !is_unreserved_byte(b)
        } else {
            b <= 0x20
                || b >= 0x7F
                || matches!(
                    b,
                    b'<' | b'>' | b'"' | b'{' | b'}' | b'|' | b'\\' | b'^' | b'`' | b'[' | b']'
                )
                || (esc_percent && b == b'%')
        };
        if encode {
            out.push('%');
            let hi = (b >> 4) & 0xF;
            let lo = b & 0xF;
            out.push(if hi < 10 { b'0' + hi } else { b'A' + (hi - 10) } as char);
            out.push(if lo < 10 { b'0' + lo } else { b'A' + (lo - 10) } as char);
        } else {
            out.push(b as char);
        }
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Percent-decodes a URL string per RFC 3986.
#[must_use]
pub fn url_unescape_str(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Evaluates `UrlIsA/W` checks (`shlwapi.h`).
#[must_use]
pub fn url_is_check(url: &str, url_is: i32) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return false;
    }
    match url_is {
        URLIS_URL | URLIS_APPLIABLE => split_scheme(trimmed).is_some(),
        URLIS_FILEURL => split_scheme(trimmed).is_some_and(|(s, _)| s.eq_ignore_ascii_case("file")),
        URLIS_OPAQUE => split_scheme(trimmed).is_some_and(|(_, r)| !r.starts_with("//")),
        URLIS_NOHISTORY => split_scheme(trimmed).is_some_and(|(s, _)| {
            s.eq_ignore_ascii_case("javascript") || s.eq_ignore_ascii_case("mailto")
        }),
        URLIS_DIRECTORY => {
            let no_qf = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
            no_qf.ends_with('/')
        }
        URLIS_HASQUERY => trimmed.contains('?'),
        _ => false,
    }
}

// ---- Pure-Rust COM IStream for SHCreateMemStream ----

#[repr(C)]
struct IStreamVtbl {
    query_interface: *const (),
    add_ref: *const (),
    release: *const (),
    read: *const (),
    write: *const (),
    seek: *const (),
    set_size: *const (),
    copy_to: *const (),
    commit: *const (),
    revert: *const (),
    lock_region: *const (),
    unlock_region: *const (),
    stat: *const (),
    clone: *const (),
}

// SAFETY: Immutable table of static function pointers.
unsafe impl Sync for IStreamVtbl {}

#[repr(C)]
pub struct MemStreamObj {
    vtbl: *const IStreamVtbl,
    ref_count: AtomicU32,
    inner: Mutex<MemStreamInner>,
}

struct MemStreamInner {
    data: Vec<u8>,
    pos: u64,
}

#[repr(C)]
pub struct StatStg {
    pwcs_name: *mut u16,
    ty: u32,
    _pad0: u32,
    cb_size: u64,
    mtime: u64,
    ctime: u64,
    atime: u64,
    grf_mode: u32,
    grf_locks_supported: u32,
    clsid: Guid,
    grf_state_bits: u32,
    reserved: u32,
}

win64_abi_fn!(mem_stream_qi(this: *mut MemStreamObj, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { *ppv = ptr::null_mut() };
    let Some(guid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_POINTER;
    };
    if guid == IID_IUNKNOWN || guid == IID_ISEQUENTIAL_STREAM || guid == IID_ISTREAM {
        unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) };
        unsafe { *ppv = this.cast::<c_void>() };
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(mem_stream_add_ref(this: *mut MemStreamObj) -> u32 {
    if !valid_mut_ptr(this) {
        return 0;
    }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
});

win64_abi_fn!(mem_stream_release(this: *mut MemStreamObj) -> u32 {
    if !valid_mut_ptr(this) {
        return 0;
    }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this)) };
        0
    } else {
        prev.saturating_sub(1)
    }
});

win64_abi_fn!(mem_stream_read(
    this: *mut MemStreamObj,
    pv: *mut c_void,
    cb: u32,
    pcb_read: *mut u32,
) -> i32 {
    if !valid_mut_ptr(this) || (cb > 0 && !valid_mut_ptr(pv)) {
        return STG_E_INVALIDPOINTER;
    }
    let mut inner = unsafe {
        (*this)
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let pos = inner.pos.min(inner.data.len() as u64) as usize;
    let avail = inner.data.len().saturating_sub(pos);
    let to_read = (cb as usize).min(avail);
    if to_read > 0 {
        unsafe {
            ptr::copy_nonoverlapping(inner.data.as_ptr().add(pos), pv.cast::<u8>(), to_read);
        }
        inner.pos = (pos + to_read) as u64;
    }
    if valid_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, to_read as u32) };
    }
    if to_read < cb as usize {
        S_FALSE
    } else {
        S_OK
    }
});

win64_abi_fn!(mem_stream_write(
    this: *mut MemStreamObj,
    pv: *const c_void,
    cb: u32,
    pcb_written: *mut u32,
) -> i32 {
    if !valid_mut_ptr(this) || (cb > 0 && !valid_ptr(pv)) {
        return STG_E_INVALIDPOINTER;
    }
    let mut inner = unsafe {
        (*this)
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let pos = inner.pos as usize;
    let end = match pos.checked_add(cb as usize) {
        Some(e) if e <= 256 * 1024 * 1024 => e,
        _ => return STG_E_CANTSAVE,
    };
    if end > inner.data.len() {
        inner.data.resize(end, 0);
    }
    if cb > 0 {
        unsafe {
            ptr::copy_nonoverlapping(pv.cast::<u8>(), inner.data.as_mut_ptr().add(pos), cb as usize);
        }
    }
    inner.pos = end as u64;
    if valid_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, cb) };
    }
    S_OK
});

win64_abi_fn!(mem_stream_seek(
    this: *mut MemStreamObj,
    dlib_move: i64,
    dw_origin: u32,
    plib_new_position: *mut u64,
) -> i32 {
    if !valid_mut_ptr(this) {
        return STG_E_INVALIDPOINTER;
    }
    let mut inner = unsafe {
        (*this)
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let base: i128 = match dw_origin {
        STREAM_SEEK_SET => 0,
        STREAM_SEEK_CUR => inner.pos as i128,
        STREAM_SEEK_END => inner.data.len() as i128,
        _ => return STG_E_INVALIDFUNCTION,
    };
    let next = base + dlib_move as i128;
    if next < 0 {
        return STG_E_INVALIDFUNCTION;
    }
    inner.pos = next as u64;
    if valid_mut_ptr(plib_new_position) {
        unsafe { ptr::write_unaligned(plib_new_position, inner.pos) };
    }
    S_OK
});

win64_abi_fn!(mem_stream_set_size(this: *mut MemStreamObj, lib_new_size: u64) -> i32 {
    if !valid_mut_ptr(this) {
        return STG_E_INVALIDPOINTER;
    }
    if lib_new_size > 256 * 1024 * 1024 {
        return STG_E_CANTSAVE;
    }
    let mut inner = unsafe {
        (*this)
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    inner.data.resize(lib_new_size as usize, 0);
    S_OK
});

win64_abi_fn!(mem_stream_copy_to(
    this: *mut MemStreamObj,
    pstm: *mut c_void,
    cb: u64,
    pcb_read: *mut u64,
    pcb_written: *mut u64,
) -> i32 {
    if !valid_mut_ptr(this) || !valid_mut_ptr(pstm) {
        return STG_E_INVALIDPOINTER;
    }
    let slice = {
        let mut inner = unsafe {
            (*this)
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        let pos = inner.pos.min(inner.data.len() as u64) as usize;
        let avail = inner.data.len().saturating_sub(pos);
        let n = (cb.min(u32::MAX as u64) as usize).min(avail);
        let buf = inner.data[pos..pos + n].to_vec();
        inner.pos = (pos + n) as u64;
        buf
    };
    if valid_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, slice.len() as u64) };
    }
    let vtbl_ptr = unsafe { *(pstm.cast::<*const IStreamVtbl>()) };
    if !valid_ptr(vtbl_ptr) {
        return STG_E_INVALIDPOINTER;
    }
    #[cfg(target_arch = "x86_64")]
    type WriteFn = unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type WriteFn = unsafe extern "system" fn(*mut c_void, *const c_void, u32, *mut u32) -> i32;
    let write_fn: WriteFn = unsafe { std::mem::transmute((*vtbl_ptr).write) };
    let mut written = 0u32;
    let hr = unsafe { write_fn(pstm, slice.as_ptr().cast(), slice.len() as u32, &mut written) };
    if valid_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, written as u64) };
    }
    hr
});

win64_abi_fn!(mem_stream_commit(_this: *mut MemStreamObj, _grf: u32) -> i32 { S_OK });
win64_abi_fn!(mem_stream_revert(_this: *mut MemStreamObj) -> i32 { S_OK });
win64_abi_fn!(mem_stream_lock_region(_this: *mut MemStreamObj, _off: u64, _cb: u64, _ty: u32) -> i32 {
    STG_E_INVALIDFUNCTION
});
win64_abi_fn!(mem_stream_unlock_region(_this: *mut MemStreamObj, _off: u64, _cb: u64, _ty: u32) -> i32 {
    STG_E_INVALIDFUNCTION
});

win64_abi_fn!(mem_stream_stat(this: *mut MemStreamObj, pstatstg: *mut StatStg, _flags: u32) -> i32 {
    if !valid_mut_ptr(this) || !valid_mut_ptr(pstatstg) {
        return STG_E_INVALIDPOINTER;
    }
    let len = unsafe {
        (*this)
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .data
            .len() as u64
    };
    unsafe {
        ptr::write_unaligned(
            pstatstg,
            StatStg {
                pwcs_name: ptr::null_mut(),
                ty: STGTY_STREAM,
                _pad0: 0,
                cb_size: len,
                mtime: 0,
                ctime: 0,
                atime: 0,
                grf_mode: 2, // STGM_READWRITE
                grf_locks_supported: 0,
                clsid: Guid::new(0, 0, 0, [0; 8]),
                grf_state_bits: 0,
                reserved: 0,
            },
        );
    }
    S_OK
});

win64_abi_fn!(mem_stream_clone(this: *mut MemStreamObj, ppstm: *mut *mut c_void) -> i32 {
    if !valid_mut_ptr(this) || !valid_mut_ptr(ppstm) {
        return STG_E_INVALIDPARAMETER;
    }
    let (data, pos) = {
        let inner = unsafe {
            (*this)
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        (inner.data.clone(), inner.pos)
    };
    let cloned = alloc_mem_stream(data, pos);
    unsafe { *ppstm = cloned };
    S_OK
});

static MEM_STREAM_VTBL: IStreamVtbl = IStreamVtbl {
    query_interface: mem_stream_qi as *const (),
    add_ref: mem_stream_add_ref as *const (),
    release: mem_stream_release as *const (),
    read: mem_stream_read as *const (),
    write: mem_stream_write as *const (),
    seek: mem_stream_seek as *const (),
    set_size: mem_stream_set_size as *const (),
    copy_to: mem_stream_copy_to as *const (),
    commit: mem_stream_commit as *const (),
    revert: mem_stream_revert as *const (),
    lock_region: mem_stream_lock_region as *const (),
    unlock_region: mem_stream_unlock_region as *const (),
    stat: mem_stream_stat as *const (),
    clone: mem_stream_clone as *const (),
};

fn alloc_mem_stream(data: Vec<u8>, pos: u64) -> *mut c_void {
    let boxed = Box::new(MemStreamObj {
        vtbl: &raw const MEM_STREAM_VTBL,
        ref_count: AtomicU32::new(1),
        inner: Mutex::new(MemStreamInner { data, pos }),
    });
    Box::into_raw(boxed).cast::<c_void>()
}

// ---- Win64 ABI Path Exports ----

win64_abi_fn!(hle_path_canonicalize_a(psz_buf: *mut u8, psz_path: *const u8) -> i32 {
    record("PathCanonicalizeA");
    let Some(path) = (unsafe { read_cstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    let canon = canonicalize_path_str(&path);
    i32::from(unsafe { write_cstr_buf(psz_buf, &canon, MAX_PATH_UNITS) })
});

win64_abi_fn!(hle_path_canonicalize_w(psz_buf: *mut u16, psz_path: *const u16) -> i32 {
    record("PathCanonicalizeW");
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    let canon = canonicalize_path_str(&path);
    i32::from(unsafe { write_wstr_buf(psz_buf, &canon, MAX_PATH_UNITS) })
});

win64_abi_fn!(hle_path_combine_a(
    psz_dest: *mut u8,
    psz_dir: *const u8,
    psz_file: *const u8,
) -> *mut u8 {
    record("PathCombineA");
    if !valid_mut_ptr(psz_dest) {
        return ptr::null_mut();
    }
    let dir = unsafe { read_cstr_bounded(psz_dir, 4096) };
    let file = unsafe { read_cstr_bounded(psz_file, 4096) };
    let combined = combine_path_str(dir.as_deref(), file.as_deref());
    if unsafe { write_cstr_buf(psz_dest, &combined, MAX_PATH_UNITS) } {
        psz_dest
    } else {
        ptr::null_mut()
    }
});

win64_abi_fn!(hle_path_combine_w(
    psz_dest: *mut u16,
    psz_dir: *const u16,
    psz_file: *const u16,
) -> *mut u16 {
    record("PathCombineW");
    if !valid_mut_ptr(psz_dest) {
        return ptr::null_mut();
    }
    let dir = unsafe { read_wstr_bounded(psz_dir, 4096) };
    let file = unsafe { read_wstr_bounded(psz_file, 4096) };
    let combined = combine_path_str(dir.as_deref(), file.as_deref());
    if unsafe { write_wstr_buf(psz_dest, &combined, MAX_PATH_UNITS) } {
        psz_dest
    } else {
        ptr::null_mut()
    }
});

win64_abi_fn!(hle_path_find_file_name_a(psz_path: *const u8) -> *const u8 {
    record("PathFindFileNameA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, 4096) }) else {
        return ptr::null();
    };
    let off = path_find_file_name_offset_u8(&bytes);
    unsafe { psz_path.add(off) }
});

win64_abi_fn!(hle_path_find_file_name_w(psz_path: *const u16) -> *const u16 {
    record("PathFindFileNameW");
    let Some(units) = (unsafe { read_wunits(psz_path, 4096) }) else {
        return ptr::null();
    };
    let off = path_find_file_name_offset_u16(&units);
    unsafe { psz_path.add(off) }
});

win64_abi_fn!(hle_path_find_extension_a(psz_path: *const u8) -> *const u8 {
    record("PathFindExtensionA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, 4096) }) else {
        return ptr::null();
    };
    let units: Vec<u16> = bytes.iter().map(|&b| b as u16).collect();
    let off = path_find_extension_offset(&units);
    unsafe { psz_path.add(off) }
});

win64_abi_fn!(hle_path_remove_file_spec_a(psz_path: *mut u8) -> i32 {
    record("PathRemoveFileSpecA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, 4096) }) else {
        return 0;
    };
    let mut units: Vec<u16> = bytes.iter().map(|&b| b as u16).collect();
    let changed = path_remove_file_spec_units(&mut units);
    if changed {
        unsafe {
            for (i, &u) in units.iter().enumerate() {
                ptr::write_unaligned(psz_path.add(i), u as u8);
            }
            ptr::write_unaligned(psz_path.add(units.len()), 0);
        }
    }
    i32::from(changed)
});

win64_abi_fn!(hle_path_strip_path_a(psz_path: *mut u8) -> () {
    record("PathStripPathA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, 4096) }) else {
        return;
    };
    let off = path_find_file_name_offset_u8(&bytes);
    if off > 0 {
        let rem = &bytes[off..];
        unsafe {
            if !rem.is_empty() {
                ptr::copy(rem.as_ptr(), psz_path, rem.len());
            }
            ptr::write_unaligned(psz_path.add(rem.len()), 0);
        }
    }
});

win64_abi_fn!(hle_path_strip_path_w(psz_path: *mut u16) -> () {
    record("PathStripPathW");
    let Some(units) = (unsafe { read_wunits(psz_path, 4096) }) else {
        return;
    };
    let off = path_find_file_name_offset_u16(&units);
    if off > 0 {
        let rem = &units[off..];
        unsafe {
            if !rem.is_empty() {
                ptr::copy(rem.as_ptr(), psz_path, rem.len());
            }
            ptr::write_unaligned(psz_path.add(rem.len()), 0);
        }
    }
});

win64_abi_fn!(hle_path_rename_extension_a(psz_path: *mut u8, psz_ext: *const u8) -> i32 {
    record("PathRenameExtensionA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, MAX_PATH_UNITS) }) else {
        return 0;
    };
    let Some(ext) = (unsafe { read_aunits(psz_ext, MAX_PATH_UNITS) }) else {
        return 0;
    };
    let units: Vec<u16> = bytes.iter().map(|&b| b as u16).collect();
    let base_len = path_find_extension_offset(&units);
    let mut out = bytes[..base_len].to_vec();
    out.extend_from_slice(&ext);
    if out.len() + 1 > MAX_PATH_UNITS {
        return 0;
    }
    unsafe {
        if !out.is_empty() {
            ptr::copy_nonoverlapping(out.as_ptr(), psz_path, out.len());
        }
        ptr::write_unaligned(psz_path.add(out.len()), 0);
    }
    1
});

win64_abi_fn!(hle_path_rename_extension_w(psz_path: *mut u16, psz_ext: *const u16) -> i32 {
    record("PathRenameExtensionW");
    let Some(units) = (unsafe { read_wunits(psz_path, MAX_PATH_UNITS) }) else {
        return 0;
    };
    let Some(ext) = (unsafe { read_wunits(psz_ext, MAX_PATH_UNITS) }) else {
        return 0;
    };
    let base_len = path_find_extension_offset(&units);
    let mut out = units[..base_len].to_vec();
    out.extend_from_slice(&ext);
    if out.len() + 1 > MAX_PATH_UNITS {
        return 0;
    }
    unsafe {
        if !out.is_empty() {
            ptr::copy_nonoverlapping(out.as_ptr(), psz_path, out.len());
        }
        ptr::write_unaligned(psz_path.add(out.len()), 0);
    }
    1
});

win64_abi_fn!(hle_path_add_backslash_a(psz_path: *mut u8) -> *mut u8 {
    record("PathAddBackslashA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, MAX_PATH_UNITS) }) else {
        return ptr::null_mut();
    };
    if bytes.is_empty() {
        return psz_path;
    }
    let last = *bytes.last().unwrap();
    if last == b'\\' || last == b'/' {
        return unsafe { psz_path.add(bytes.len()) };
    }
    if bytes.len() + 2 > MAX_PATH_UNITS {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write_unaligned(psz_path.add(bytes.len()), b'\\');
        ptr::write_unaligned(psz_path.add(bytes.len() + 1), 0);
        psz_path.add(bytes.len() + 1)
    }
});

win64_abi_fn!(hle_path_add_backslash_w(psz_path: *mut u16) -> *mut u16 {
    record("PathAddBackslashW");
    let Some(units) = (unsafe { read_wunits(psz_path, MAX_PATH_UNITS) }) else {
        return ptr::null_mut();
    };
    if units.is_empty() {
        return psz_path;
    }
    let last = *units.last().unwrap();
    if last == b'\\' as u16 || last == b'/' as u16 {
        return unsafe { psz_path.add(units.len()) };
    }
    if units.len() + 2 > MAX_PATH_UNITS {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write_unaligned(psz_path.add(units.len()), b'\\' as u16);
        ptr::write_unaligned(psz_path.add(units.len() + 1), 0);
        psz_path.add(units.len() + 1)
    }
});

win64_abi_fn!(hle_path_remove_backslash_a(psz_path: *mut u8) -> *mut u8 {
    record("PathRemoveBackslashA");
    let Some(bytes) = (unsafe { read_aunits(psz_path, MAX_PATH_UNITS) }) else {
        return ptr::null_mut();
    };
    if bytes.is_empty() {
        return psz_path;
    }
    let len = bytes.len();
    let is_drive_root = len == 3 && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/');
    if !is_drive_root && len > 1 && (bytes[len - 1] == b'\\' || bytes[len - 1] == b'/') {
        unsafe {
            ptr::write_unaligned(psz_path.add(len - 1), 0);
            return psz_path.add(len - 1);
        }
    }
    unsafe { psz_path.add(len) }
});

win64_abi_fn!(hle_path_remove_backslash_w(psz_path: *mut u16) -> *mut u16 {
    record("PathRemoveBackslashW");
    let Some(units) = (unsafe { read_wunits(psz_path, MAX_PATH_UNITS) }) else {
        return ptr::null_mut();
    };
    if units.is_empty() {
        return psz_path;
    }
    let len = units.len();
    let is_drive_root =
        len == 3 && units[1] == b':' as u16 && (units[2] == b'\\' as u16 || units[2] == b'/' as u16);
    if !is_drive_root && len > 1 && (units[len - 1] == b'\\' as u16 || units[len - 1] == b'/' as u16) {
        unsafe {
            ptr::write_unaligned(psz_path.add(len - 1), 0);
            return psz_path.add(len - 1);
        }
    }
    unsafe { psz_path.add(len) }
});

win64_abi_fn!(hle_path_is_relative_w(psz_path: *const u16) -> i32 {
    record("PathIsRelativeW");
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
        return 1;
    };
    i32::from(is_relative_path_str(&path))
});

win64_abi_fn!(hle_path_is_directory_a(psz_path: *const u8) -> i32 {
    record("PathIsDirectoryA");
    let Some(path) = (unsafe { read_cstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    i32::from(default_os_ext().shell.path_is_directory(&path))
});

win64_abi_fn!(hle_path_is_directory_w(psz_path: *const u16) -> i32 {
    record("PathIsDirectoryW");
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    i32::from(default_os_ext().shell.path_is_directory(&path))
});

win64_abi_fn!(hle_path_file_exists_a(psz_path: *const u8) -> i32 {
    record("PathFileExistsA");
    let Some(path) = (unsafe { read_cstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    i32::from(default_os_ext().shell.path_file_exists(&path, None))
});

win64_abi_fn!(hle_path_match_spec_a(psz_file: *const u8, psz_spec: *const u8) -> i32 {
    record("PathMatchSpecA");
    let (Some(file), Some(spec)) = (
        unsafe { read_cstr_bounded(psz_file, 4096) },
        unsafe { read_cstr_bounded(psz_spec, 4096) },
    ) else {
        return 0;
    };
    i32::from(path_match_spec(&file, &spec))
});

win64_abi_fn!(hle_path_match_spec_w(psz_file: *const u16, psz_spec: *const u16) -> i32 {
    record("PathMatchSpecW");
    let (Some(file), Some(spec)) = (
        unsafe { read_wstr_bounded(psz_file, 4096) },
        unsafe { read_wstr_bounded(psz_spec, 4096) },
    ) else {
        return 0;
    };
    i32::from(path_match_spec(&file, &spec))
});

// ---- Win64 ABI String Exports ----

fn find_subslice_a(hay: &[u8], needle: &[u8], ci: bool) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| {
        if ci {
            w.iter().zip(needle).all(|(&a, &b)| eq_ci_u8(a, b))
        } else {
            w == needle
        }
    })
}

fn find_subslice_w(hay: &[u16], needle: &[u16], ci: bool) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| {
        if ci {
            w.iter().zip(needle).all(|(&a, &b)| eq_ci_u16(a, b))
        } else {
            w == needle
        }
    })
}

win64_abi_fn!(hle_str_str_a(psz_first: *const u8, psz_srch: *const u8) -> *const u8 {
    record("StrStrA");
    let (Some(hay), Some(needle)) = (
        unsafe { read_aunits(psz_first, 65536) },
        unsafe { read_aunits(psz_srch, 4096) },
    ) else {
        return ptr::null();
    };
    find_subslice_a(&hay, &needle, false)
        .map_or(ptr::null(), |off| unsafe { psz_first.add(off) })
});

win64_abi_fn!(hle_str_str_w(psz_first: *const u16, psz_srch: *const u16) -> *const u16 {
    record("StrStrW");
    let (Some(hay), Some(needle)) = (
        unsafe { read_wunits(psz_first, 65536) },
        unsafe { read_wunits(psz_srch, 4096) },
    ) else {
        return ptr::null();
    };
    find_subslice_w(&hay, &needle, false)
        .map_or(ptr::null(), |off| unsafe { psz_first.add(off) })
});

win64_abi_fn!(hle_str_str_ia(psz_first: *const u8, psz_srch: *const u8) -> *const u8 {
    record("StrStrIA");
    let (Some(hay), Some(needle)) = (
        unsafe { read_aunits(psz_first, 65536) },
        unsafe { read_aunits(psz_srch, 4096) },
    ) else {
        return ptr::null();
    };
    find_subslice_a(&hay, &needle, true)
        .map_or(ptr::null(), |off| unsafe { psz_first.add(off) })
});

win64_abi_fn!(hle_str_str_iw(psz_first: *const u16, psz_srch: *const u16) -> *const u16 {
    record("StrStrIW");
    let (Some(hay), Some(needle)) = (
        unsafe { read_wunits(psz_first, 65536) },
        unsafe { read_wunits(psz_srch, 4096) },
    ) else {
        return ptr::null();
    };
    find_subslice_w(&hay, &needle, true)
        .map_or(ptr::null(), |off| unsafe { psz_first.add(off) })
});

win64_abi_fn!(hle_str_chr_a(psz_start: *const u8, w_match: u8) -> *const u8 {
    record("StrChrA");
    let Some(hay) = (unsafe { read_aunits(psz_start, 65536) }) else {
        return ptr::null();
    };
    hay.iter()
        .position(|&b| b == w_match)
        .map_or(ptr::null(), |off| unsafe { psz_start.add(off) })
});

win64_abi_fn!(hle_str_chr_w(psz_start: *const u16, w_match: u16) -> *const u16 {
    record("StrChrW");
    let Some(hay) = (unsafe { read_wunits(psz_start, 65536) }) else {
        return ptr::null();
    };
    hay.iter()
        .position(|&c| c == w_match)
        .map_or(ptr::null(), |off| unsafe { psz_start.add(off) })
});

win64_abi_fn!(hle_str_chr_ia(psz_start: *const u8, w_match: u8) -> *const u8 {
    record("StrChrIA");
    let Some(hay) = (unsafe { read_aunits(psz_start, 65536) }) else {
        return ptr::null();
    };
    hay.iter()
        .position(|&b| eq_ci_u8(b, w_match))
        .map_or(ptr::null(), |off| unsafe { psz_start.add(off) })
});

win64_abi_fn!(hle_str_chr_iw(psz_start: *const u16, w_match: u16) -> *const u16 {
    record("StrChrIW");
    let Some(hay) = (unsafe { read_wunits(psz_start, 65536) }) else {
        return ptr::null();
    };
    hay.iter()
        .position(|&c| eq_ci_u16(c, w_match))
        .map_or(ptr::null(), |off| unsafe { psz_start.add(off) })
});

win64_abi_fn!(hle_str_rchr_a(
    psz_start: *const u8,
    psz_end: *const u8,
    w_match: u8,
) -> *const u8 {
    record("StrRChrA");
    if !valid_ptr(psz_start) {
        return ptr::null();
    }
    let limit = if valid_ptr(psz_end) && psz_end >= psz_start {
        ((psz_end as usize) - (psz_start as usize)).min(65536)
    } else {
        65536
    };
    let mut last: Option<usize> = None;
    for i in 0..limit {
        let b = unsafe { ptr::read_unaligned(psz_start.add(i)) };
        if b == 0 {
            break;
        }
        if b == w_match {
            last = Some(i);
        }
    }
    last.map_or(ptr::null(), |off| unsafe { psz_start.add(off) })
});

win64_abi_fn!(hle_str_rchr_w(
    psz_start: *const u16,
    psz_end: *const u16,
    w_match: u16,
) -> *const u16 {
    record("StrRChrW");
    if !valid_ptr(psz_start) {
        return ptr::null();
    }
    let limit = if valid_ptr(psz_end) && psz_end >= psz_start {
        (((psz_end as usize) - (psz_start as usize)) / 2).min(65536)
    } else {
        65536
    };
    let mut last: Option<usize> = None;
    for i in 0..limit {
        let c = unsafe { ptr::read_unaligned(psz_start.add(i)) };
        if c == 0 {
            break;
        }
        if c == w_match {
            last = Some(i);
        }
    }
    last.map_or(ptr::null(), |off| unsafe { psz_start.add(off) })
});

win64_abi_fn!(hle_str_cmp_nia(psz1: *const u8, psz2: *const u8, n_char: i32) -> i32 {
    record("StrCmpNIA");
    if n_char <= 0 {
        return 0;
    }
    let (Some(a), Some(b)) = (
        unsafe { read_aunits(psz1, n_char as usize) },
        unsafe { read_aunits(psz2, n_char as usize) },
    ) else {
        return 0;
    };
    for i in 0..(n_char as usize) {
        let ca = a.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        let cb = b.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        if ca != cb {
            return if ca < cb { -1 } else { 1 };
        }
        if ca == 0 {
            return 0;
        }
    }
    0
});

win64_abi_fn!(hle_str_cmp_niw(psz1: *const u16, psz2: *const u16, n_char: i32) -> i32 {
    record("StrCmpNIW");
    if n_char <= 0 {
        return 0;
    }
    let (Some(a), Some(b)) = (
        unsafe { read_wunits(psz1, n_char as usize) },
        unsafe { read_wunits(psz2, n_char as usize) },
    ) else {
        return 0;
    };
    for i in 0..(n_char as usize) {
        let ca = fold_lower_u16(a.get(i).copied().unwrap_or(0));
        let cb = fold_lower_u16(b.get(i).copied().unwrap_or(0));
        if ca != cb {
            return if ca < cb { -1 } else { 1 };
        }
        if ca == 0 {
            return 0;
        }
    }
    0
});

win64_abi_fn!(hle_str_cmp_logical_w(psz1: *const u16, psz2: *const u16) -> i32 {
    record("StrCmpLogicalW");
    let a = unsafe { read_wunits(psz1, 65536) }.unwrap_or_default();
    let b = unsafe { read_wunits(psz2, 65536) }.unwrap_or_default();
    str_cmp_logical_u16(&a, &b)
});

// ---- Win64 ABI URL & Stream Exports ----

fn write_url_a_out(result: &str, psz_out: *mut u8, pcch_out: *mut u32) -> i32 {
    if !valid_mut_ptr(pcch_out) {
        return E_INVALIDARG;
    }
    let cap = unsafe { ptr::read_unaligned(pcch_out) } as usize;
    let bytes = result.as_bytes();
    if bytes.len() + 1 > cap || !valid_mut_ptr(psz_out) {
        unsafe { ptr::write_unaligned(pcch_out, (bytes.len() + 1) as u32) };
        return E_POINTER;
    }
    unsafe {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), psz_out, bytes.len());
        }
        ptr::write_unaligned(psz_out.add(bytes.len()), 0);
        ptr::write_unaligned(pcch_out, bytes.len() as u32);
    }
    S_OK
}

fn write_url_w_out(result: &str, psz_out: *mut u16, pcch_out: *mut u32) -> i32 {
    if !valid_mut_ptr(pcch_out) {
        return E_INVALIDARG;
    }
    let cap = unsafe { ptr::read_unaligned(pcch_out) } as usize;
    let units: Vec<u16> = result.encode_utf16().collect();
    if units.len() + 1 > cap || !valid_mut_ptr(psz_out) {
        unsafe { ptr::write_unaligned(pcch_out, (units.len() + 1) as u32) };
        return E_POINTER;
    }
    unsafe {
        if !units.is_empty() {
            ptr::copy_nonoverlapping(units.as_ptr(), psz_out, units.len());
        }
        ptr::write_unaligned(psz_out.add(units.len()), 0);
        ptr::write_unaligned(pcch_out, units.len() as u32);
    }
    S_OK
}

win64_abi_fn!(hle_url_canonicalize_a(
    psz_url: *const u8,
    psz_canonicalized: *mut u8,
    pcch_canonicalized: *mut u32,
    _dw_flags: u32,
) -> i32 {
    record("UrlCanonicalizeA");
    let Some(url) = (unsafe { read_cstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return E_INVALIDARG;
    };
    let canon = url_canonicalize_str(&url);
    write_url_a_out(&canon, psz_canonicalized, pcch_canonicalized)
});

win64_abi_fn!(hle_url_canonicalize_w(
    psz_url: *const u16,
    psz_canonicalized: *mut u16,
    pcch_canonicalized: *mut u32,
    _dw_flags: u32,
) -> i32 {
    record("UrlCanonicalizeW");
    let Some(url) = (unsafe { read_wstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return E_INVALIDARG;
    };
    let canon = url_canonicalize_str(&url);
    write_url_w_out(&canon, psz_canonicalized, pcch_canonicalized)
});

win64_abi_fn!(hle_url_combine_a(
    psz_base: *const u8,
    psz_relative: *const u8,
    psz_combined: *mut u8,
    pcch_combined: *mut u32,
    _dw_flags: u32,
) -> i32 {
    record("UrlCombineA");
    let (Some(base), Some(rel)) = (
        unsafe { read_cstr_bounded(psz_base, MAX_URL_UNITS) },
        unsafe { read_cstr_bounded(psz_relative, MAX_URL_UNITS) },
    ) else {
        return E_INVALIDARG;
    };
    let out = url_combine_str(&base, &rel);
    write_url_a_out(&out, psz_combined, pcch_combined)
});

win64_abi_fn!(hle_url_combine_w(
    psz_base: *const u16,
    psz_relative: *const u16,
    psz_combined: *mut u16,
    pcch_combined: *mut u32,
    _dw_flags: u32,
) -> i32 {
    record("UrlCombineW");
    let (Some(base), Some(rel)) = (
        unsafe { read_wstr_bounded(psz_base, MAX_URL_UNITS) },
        unsafe { read_wstr_bounded(psz_relative, MAX_URL_UNITS) },
    ) else {
        return E_INVALIDARG;
    };
    let out = url_combine_str(&base, &rel);
    write_url_w_out(&out, psz_combined, pcch_combined)
});

win64_abi_fn!(hle_url_escape_a(
    psz_url: *const u8,
    psz_escaped: *mut u8,
    pcch_escaped: *mut u32,
    dw_flags: u32,
) -> i32 {
    record("UrlEscapeA");
    let Some(url) = (unsafe { read_cstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return E_INVALIDARG;
    };
    let esc = url_escape_str(&url, dw_flags);
    write_url_a_out(&esc, psz_escaped, pcch_escaped)
});

win64_abi_fn!(hle_url_escape_w(
    psz_url: *const u16,
    psz_escaped: *mut u16,
    pcch_escaped: *mut u32,
    dw_flags: u32,
) -> i32 {
    record("UrlEscapeW");
    let Some(url) = (unsafe { read_wstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return E_INVALIDARG;
    };
    let esc = url_escape_str(&url, dw_flags);
    write_url_w_out(&esc, psz_escaped, pcch_escaped)
});

win64_abi_fn!(hle_url_unescape_a(
    psz_url: *mut u8,
    psz_unescaped: *mut u8,
    pcch_unescaped: *mut u32,
    dw_flags: u32,
) -> i32 {
    record("UrlUnescapeA");
    let Some(url) = (unsafe { read_cstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return E_INVALIDARG;
    };
    let unesc = url_unescape_str(&url);
    if (dw_flags & URL_UNESCAPE_INPLACE) != 0 {
        let bytes = unesc.as_bytes();
        unsafe {
            if !bytes.is_empty() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), psz_url, bytes.len());
            }
            ptr::write_unaligned(psz_url.add(bytes.len()), 0);
        }
        return S_OK;
    }
    let hr = write_url_a_out(&unesc, psz_unescaped, pcch_unescaped);
    if hr == E_POINTER {
        E_INSUFFICIENT_BUFFER
    } else {
        hr
    }
});

win64_abi_fn!(hle_url_unescape_w(
    psz_url: *mut u16,
    psz_unescaped: *mut u16,
    pcch_unescaped: *mut u32,
    dw_flags: u32,
) -> i32 {
    record("UrlUnescapeW");
    let Some(url) = (unsafe { read_wstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return E_INVALIDARG;
    };
    let unesc = url_unescape_str(&url);
    if (dw_flags & URL_UNESCAPE_INPLACE) != 0 {
        let units: Vec<u16> = unesc.encode_utf16().collect();
        unsafe {
            if !units.is_empty() {
                ptr::copy_nonoverlapping(units.as_ptr(), psz_url, units.len());
            }
            ptr::write_unaligned(psz_url.add(units.len()), 0);
        }
        return S_OK;
    }
    let hr = write_url_w_out(&unesc, psz_unescaped, pcch_unescaped);
    if hr == E_POINTER {
        E_INSUFFICIENT_BUFFER
    } else {
        hr
    }
});

win64_abi_fn!(hle_url_is_a(psz_url: *const u8, url_is: i32) -> i32 {
    record("UrlIsA");
    let Some(url) = (unsafe { read_cstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return 0;
    };
    i32::from(url_is_check(&url, url_is))
});

win64_abi_fn!(hle_url_is_w(psz_url: *const u16, url_is: i32) -> i32 {
    record("UrlIsW");
    let Some(url) = (unsafe { read_wstr_bounded(psz_url, MAX_URL_UNITS) }) else {
        return 0;
    };
    i32::from(url_is_check(&url, url_is))
});

win64_abi_fn!(hle_sh_create_mem_stream(p_init: *const u8, cb_init: u32) -> *mut c_void {
    record("SHCreateMemStream");
    let data = if cb_init == 0 || !valid_ptr(p_init) {
        Vec::new()
    } else if cb_init > 256 * 1024 * 1024 {
        return ptr::null_mut();
    } else {
        let mut buf = vec![0u8; cb_init as usize];
        unsafe {
            ptr::copy_nonoverlapping(p_init, buf.as_mut_ptr(), cb_init as usize);
        }
        buf
    };
    alloc_mem_stream(data, 0)
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    if dll != SHLWAPI_DLL {
        return None;
    }
    let addr: usize = match sym {
        "PathCanonicalizeA" => hle_path_canonicalize_a as *const () as usize,
        "PathCanonicalizeW" => hle_path_canonicalize_w as *const () as usize,
        "PathCombineA" => hle_path_combine_a as *const () as usize,
        "PathCombineW" => hle_path_combine_w as *const () as usize,
        "PathFindFileNameA" => hle_path_find_file_name_a as *const () as usize,
        "PathFindFileNameW" => hle_path_find_file_name_w as *const () as usize,
        "PathFindExtensionA" => hle_path_find_extension_a as *const () as usize,
        "PathRemoveFileSpecA" => hle_path_remove_file_spec_a as *const () as usize,
        "PathStripPathA" => hle_path_strip_path_a as *const () as usize,
        "PathStripPathW" => hle_path_strip_path_w as *const () as usize,
        "PathRenameExtensionA" => hle_path_rename_extension_a as *const () as usize,
        "PathRenameExtensionW" => hle_path_rename_extension_w as *const () as usize,
        "PathAddBackslashA" => hle_path_add_backslash_a as *const () as usize,
        "PathAddBackslashW" => hle_path_add_backslash_w as *const () as usize,
        "PathRemoveBackslashA" => hle_path_remove_backslash_a as *const () as usize,
        "PathRemoveBackslashW" => hle_path_remove_backslash_w as *const () as usize,
        "PathIsRelativeW" => hle_path_is_relative_w as *const () as usize,
        "PathIsDirectoryA" => hle_path_is_directory_a as *const () as usize,
        "PathIsDirectoryW" => hle_path_is_directory_w as *const () as usize,
        "PathFileExistsA" => hle_path_file_exists_a as *const () as usize,
        "PathMatchSpecA" => hle_path_match_spec_a as *const () as usize,
        "PathMatchSpecW" => hle_path_match_spec_w as *const () as usize,
        "StrStrA" => hle_str_str_a as *const () as usize,
        "StrStrW" => hle_str_str_w as *const () as usize,
        "StrStrIA" => hle_str_str_ia as *const () as usize,
        "StrStrIW" => hle_str_str_iw as *const () as usize,
        "StrChrA" => hle_str_chr_a as *const () as usize,
        "StrChrW" => hle_str_chr_w as *const () as usize,
        "StrChrIA" => hle_str_chr_ia as *const () as usize,
        "StrChrIW" => hle_str_chr_iw as *const () as usize,
        "StrRChrA" => hle_str_rchr_a as *const () as usize,
        "StrRChrW" => hle_str_rchr_w as *const () as usize,
        "StrCmpNIA" => hle_str_cmp_nia as *const () as usize,
        "StrCmpNIW" => hle_str_cmp_niw as *const () as usize,
        "StrCmpLogicalW" => hle_str_cmp_logical_w as *const () as usize,
        "UrlCanonicalizeA" => hle_url_canonicalize_a as *const () as usize,
        "UrlCanonicalizeW" => hle_url_canonicalize_w as *const () as usize,
        "UrlCombineA" => hle_url_combine_a as *const () as usize,
        "UrlCombineW" => hle_url_combine_w as *const () as usize,
        "UrlEscapeA" => hle_url_escape_a as *const () as usize,
        "UrlEscapeW" => hle_url_escape_w as *const () as usize,
        "UrlUnescapeA" => hle_url_unescape_a as *const () as usize,
        "UrlUnescapeW" => hle_url_unescape_w as *const () as usize,
        "UrlIsA" => hle_url_is_a as *const () as usize,
        "UrlIsW" => hle_url_is_w as *const () as usize,
        "SHCreateMemStream" => hle_sh_create_mem_stream as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn shlwapi_path_helpers_and_match_spec() {
        assert_eq!(
            canonicalize_path_str("C:\\foo\\bar\\..\\baz\\.\\file.txt"),
            "C:\\foo\\baz\\file.txt"
        );
        assert_eq!(
            combine_path_str(Some("C:\\Users\\AnotherLayer"), Some("Documents\\a.txt")),
            "C:\\Users\\AnotherLayer\\Documents\\a.txt"
        );
        assert_eq!(
            combine_path_str(Some("C:\\foo\\bar"), Some("\\root\\x.bin")),
            "C:\\root\\x.bin"
        );
        assert!(path_match_spec("Report_2026.PDF", "*.txt;*.pdf"));
        assert!(path_match_spec("item3.bin", "item?.bin"));
        assert!(!path_match_spec("item10.bin", "item?.bin"));
        assert!(path_match_spec("README", "*.*"));
        assert_eq!(path_find_file_name_offset_u8(b"C:\\dir\\sub\\file.ext"), 11);
        assert_eq!(
            path_find_file_name_offset_u16(&wide_z("C:\\dir\\sub\\")[..11]),
            7
        );
    }

    #[test]
    fn shlwapi_str_cmp_logical_natural_sort() {
        let mut names = vec!["item10", "item2", "item1", "item02", "item20", "alpha"];
        names.sort_by(|a, b| {
            let wa: Vec<u16> = a.encode_utf16().collect();
            let wb: Vec<u16> = b.encode_utf16().collect();
            str_cmp_logical_u16(&wa, &wb).cmp(&0)
        });
        assert_eq!(
            names,
            vec!["alpha", "item1", "item02", "item2", "item10", "item20"]
        );
    }

    #[test]
    fn shlwapi_url_helpers() {
        assert_eq!(
            url_canonicalize_str("HTTP://Example.COM/a/b/../c/./d?x=1#top"),
            "http://example.com/a/c/d?x=1#top"
        );
        assert_eq!(
            url_combine_str("http://localhost:8080/dir/page.html", "../api/v1?ok=1"),
            "http://localhost:8080/api/v1?ok=1"
        );
        assert_eq!(
            url_escape_str("hello world/a b", URL_ESCAPE_SPACES_ONLY),
            "hello%20world/a%20b"
        );
        assert_eq!(
            url_escape_str("a/b c", URL_ESCAPE_SEGMENT_ONLY),
            "a%2Fb%20c"
        );
        assert_eq!(url_unescape_str("hello%20world%21"), "hello world!");
        assert!(url_is_check("https://localhost/test", URLIS_URL));
        assert!(url_is_check("file:///C:/test.txt", URLIS_FILEURL));
        assert!(url_is_check("mailto:dev@example.invalid", URLIS_OPAQUE));
        assert!(url_is_check("http://localhost/dir/", URLIS_DIRECTORY));
        assert!(url_is_check("http://localhost/x?a=1", URLIS_HASQUERY));
    }

    #[test]
    fn shlwapi_mem_stream_roundtrip_and_clone() {
        let init = b"AnotherLayer";
        let stm = unsafe { hle_sh_create_mem_stream(init.as_ptr(), init.len() as u32) };
        assert!(!stm.is_null());

        let mut buf = [0u8; 32];
        let mut read = 0u32;
        assert_eq!(
            unsafe { mem_stream_read(stm.cast(), buf.as_mut_ptr().cast(), 7, &mut read) },
            S_OK
        );
        assert_eq!(read, 7);
        assert_eq!(&buf[..7], b"Another");

        let mut pos = 0u64;
        assert_eq!(
            unsafe { mem_stream_seek(stm.cast(), 0, STREAM_SEEK_END, &mut pos) },
            S_OK
        );
        assert_eq!(pos, 12);

        let extra = b"!";
        let mut written = 0u32;
        assert_eq!(
            unsafe { mem_stream_write(stm.cast(), extra.as_ptr().cast(), 1, &mut written) },
            S_OK
        );
        assert_eq!(written, 1);

        let mut stg = StatStg {
            pwcs_name: ptr::null_mut(),
            ty: 0,
            _pad0: 0,
            cb_size: 0,
            mtime: 0,
            ctime: 0,
            atime: 0,
            grf_mode: 0,
            grf_locks_supported: 0,
            clsid: Guid::new(0, 0, 0, [0; 8]),
            grf_state_bits: 0,
            reserved: 0,
        };
        assert_eq!(unsafe { mem_stream_stat(stm.cast(), &mut stg, 1) }, S_OK);
        assert_eq!(stg.cb_size, 13);
        assert_eq!(stg.ty, STGTY_STREAM);

        let mut cloned: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { mem_stream_clone(stm.cast(), &mut cloned) }, S_OK);
        assert!(!cloned.is_null());
        assert_eq!(
            unsafe { mem_stream_seek(cloned.cast(), 0, STREAM_SEEK_SET, &mut pos) },
            S_OK
        );
        assert_eq!(
            unsafe { mem_stream_read(cloned.cast(), buf.as_mut_ptr().cast(), 13, &mut read) },
            S_OK
        );
        assert_eq!(&buf[..13], b"AnotherLayer!");

        assert_eq!(unsafe { mem_stream_release(cloned.cast()) }, 0);
        assert_eq!(unsafe { mem_stream_release(stm.cast()) }, 0);
    }
}
