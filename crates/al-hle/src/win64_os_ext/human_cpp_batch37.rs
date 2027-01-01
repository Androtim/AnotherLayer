//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch37`) for Entry #879
//! (M12 Batch 37 real human-written Win64 app compatibility verification on Linux):
//! - `shaka-project/shaka-packager` `v3.9.3` (`BSD-3-Clause`, C++ DASH/HLS media packager + `mpd_generator`)
//! - `sass/dart-sass` `2.3.0` (`MIT`, Google Dart AOT VM & CSS compiler)
//! - `rhasspy/piper` `2023.11.14-2` (`MIT`, C++ ONNX Runtime neural TTS + `piper_phonemize.dll` + `espeak-ng.dll`)
//!
//! Exports implemented here (10 total, zero duplicates with earlier batches):
//! - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-multibyte-l1-1-0.dll`) (2):
//!   `_mbschr`, `_mbsnbcpy_s`
//! - `crypt32.dll` (2):
//!   `CertFreeCRLContext`, `CertFreeCTLContext`
//! - `wldap32.dll` (1 ordinal alias verified against Wine `wldap32.spec`):
//!   `#45` (`ldap_bind_sA` -> `cli_batch9_ext::hle_ldap_bind_s`)
//! - `api-ms-win-core-path-l1-1-0.dll` (1):
//!   `PathAllocCanonicalize`
//! - `dbghelp.dll` (1):
//!   `EnumerateLoadedModulesEx`
//! - `ws2_32.dll` / `wsock32.dll` (2):
//!   `InetPtonW`, `InetNtopW`
//! - `msvcp140.dll` (1):
//!   `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAF@Z`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/mbschr-mbschr-l
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/mbsnbcpy-s-mbsnbcpy-s-l
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-certfreecrlcontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-certfreectlcontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pathcch/nf-pathcch-pathalloccanonicalize
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dbghelp/nf-dbghelp-enumerateloadedmodulesex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ws2tcpip/nf-ws2tcpip-inetptonw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ws2tcpip/nf-ws2tcpip-inetntopw

use std::ffi::c_void;
use std::ptr;

use super::{
    cli_batch9_ext, default_os_ext, godot_batch4, msvcp140_ext, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_PARAMETER, E_INVALIDARG, S_OK,
};
use crate::resolver::ImportResolution;

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const WLDAP32_DLL: &str = "wldap32.dll";
const PATH_APISET_DLL: &str = "api-ms-win-core-path-l1-1-0.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_SCAN_BYTES: usize = 1 << 20;
const MAX_PATH_WCHARS: usize = 260;
const MAX_LONG_PATH_WCHARS: usize = 32_768;
const MAX_IP_WCHARS: usize = 128;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const WSAEFAULT: i32 = 10014;
const IOS_FAILBIT: i32 = 0x02;

const PATHCCH_ALLOW_LONG_PATHS: u32 = 0x0000_0001;
const PATHCCH_FORCE_ENABLE_LONG_NAME_PROCESS: u32 = 0x0000_0004;
const HRESULT_ERROR_FILENAME_EXCED_RANGE: i32 = 0x8007_00CEu32 as i32;
const HRESULT_E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;

const SYM_MBSCHR: &str = "_mbschr";
const SYM_MBSNBCPY_S: &str = "_mbsnbcpy_s";
const SYM_CERT_FREE_CRL_CONTEXT: &str = "CertFreeCRLContext";
const SYM_CERT_FREE_CTL_CONTEXT: &str = "CertFreeCTLContext";
const SYM_WLDAP_ORD_45: &str = "#45";
const SYM_PATH_ALLOC_CANONICALIZE: &str = "PathAllocCanonicalize";
const SYM_ENUMERATE_LOADED_MODULES_EX: &str = "EnumerateLoadedModulesEx";
const SYM_INET_PTON_W: &str = "InetPtonW";
const SYM_INET_NTOP_W: &str = "InetNtopW";
const SYM_ISTREAM_EXT_I16: &str =
    "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAF@Z";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb37_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb37_abi_fn {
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

// ---- 1. `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-multibyte-l1-1-0.dll`) ----

// `unsigned char *_mbschr(const unsigned char *str, unsigned int c)`
hcb37_abi_fn!(pub hle_mbschr(str_ptr: *const u8, c: u32) -> *mut u8 {
    if !is_valid_ptr(str_ptr) {
        return ptr::null_mut();
    }
    let mut i = 0usize;
    while i < MAX_SCAN_BYTES {
        let b = unsafe { ptr::read_unaligned(str_ptr.add(i)) };
        if c <= 0xFF {
            if u32::from(b) == c {
                return unsafe { str_ptr.add(i).cast_mut() };
            }
            if b == 0 {
                return ptr::null_mut();
            }
            i += 1;
        } else {
            if b == 0 {
                return ptr::null_mut();
            }
            let next = unsafe { ptr::read_unaligned(str_ptr.add(i + 1)) };
            let lead = ((c >> 8) & 0xFF) as u8;
            let trail = (c & 0xFF) as u8;
            if b == lead && next == trail {
                return unsafe { str_ptr.add(i).cast_mut() };
            }
            if next == 0 {
                return ptr::null_mut();
            }
            i += 1;
        }
    }
    ptr::null_mut()
});

// `errno_t _mbsnbcpy_s(unsigned char *dest, size_t sizeInBytes, const unsigned char *src, size_t count)`
hcb37_abi_fn!(pub hle_mbsnbcpy_s(
    dest: *mut u8,
    size_in_bytes: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if !is_valid_mut_ptr(dest) || size_in_bytes == 0 {
        return EINVAL;
    }
    if !is_valid_ptr(src) {
        unsafe { ptr::write_unaligned(dest, 0) };
        return EINVAL;
    }
    if count == 0 {
        unsafe { ptr::write_unaligned(dest, 0) };
        return 0;
    }
    let truncate = count == usize::MAX;
    let limit = if truncate {
        MAX_SCAN_BYTES
    } else {
        count.min(MAX_SCAN_BYTES)
    };
    let mut src_len = 0usize;
    while src_len < limit {
        let b = unsafe { ptr::read_unaligned(src.add(src_len)) };
        if b == 0 {
            break;
        }
        src_len += 1;
    }
    if src_len >= size_in_bytes {
        if truncate {
            let copy_n = size_in_bytes - 1;
            unsafe {
                ptr::copy_nonoverlapping(src, dest, copy_n);
                ptr::write_unaligned(dest.add(copy_n), 0);
            }
            return STRUNCATE;
        }
        unsafe { ptr::write_unaligned(dest, 0) };
        return ERANGE;
    }
    unsafe {
        if src_len > 0 {
            ptr::copy_nonoverlapping(src, dest, src_len);
        }
        ptr::write_unaligned(dest.add(src_len), 0);
    }
    0
});

// ---- 2. `crypt32.dll` ----

// `BOOL CertFreeCRLContext(PCCRL_CONTEXT pCrlContext)`
hcb37_abi_fn!(pub hle_cert_free_crl_context(_ctx: *const c_void) -> i32 {
    1
});

// `BOOL CertFreeCTLContext(PCCTL_CONTEXT pCtlContext)`
hcb37_abi_fn!(pub hle_cert_free_ctl_context(_ctx: *const c_void) -> i32 {
    1
});

// ---- 3. `api-ms-win-core-path-l1-1-0.dll` ----

fn canonicalize_win_path(raw: &str) -> String {
    let normalized = raw.replace('/', "\\");

    // Detect prefix (extended-length, UNC, drive-letter, or rooted backslash).
    let (prefix, is_rooted, rest) = if let Some(after) = normalized.strip_prefix("\\\\?\\UNC\\") {
        // Keep `\\?\UNC\server\share` as prefix when present.
        let mut parts = after.splitn(3, '\\');
        let server = parts.next().unwrap_or("");
        let share = parts.next().unwrap_or("");
        let tail = parts.next().unwrap_or("");
        if !server.is_empty() && !share.is_empty() {
            (format!("\\\\?\\UNC\\{server}\\{share}\\"), true, tail)
        } else {
            ("\\\\?\\UNC\\".to_owned(), true, after)
        }
    } else if let Some(after) = normalized.strip_prefix("\\\\?\\") {
        let bytes = after.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let drive = after[..2].to_owned();
            let tail = &after[2..];
            if let Some(stripped) = tail.strip_prefix('\\') {
                (format!("\\\\?\\{drive}\\"), true, stripped)
            } else {
                (format!("\\\\?\\{drive}"), false, tail)
            }
        } else {
            ("\\\\?\\".to_owned(), true, after)
        }
    } else if let Some(after) = normalized.strip_prefix("\\\\") {
        let mut parts = after.splitn(3, '\\');
        let server = parts.next().unwrap_or("");
        let share = parts.next().unwrap_or("");
        let tail = parts.next().unwrap_or("");
        if !server.is_empty() && !share.is_empty() {
            (format!("\\\\{server}\\{share}\\"), true, tail)
        } else {
            ("\\\\".to_owned(), true, after)
        }
    } else {
        let bytes = normalized.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let drive = normalized[..2].to_owned();
            let tail = &normalized[2..];
            if let Some(stripped) = tail.strip_prefix('\\') {
                (format!("{drive}\\"), true, stripped)
            } else {
                (drive, false, tail)
            }
        } else if let Some(stripped) = normalized.strip_prefix('\\') {
            ("\\".to_owned(), true, stripped)
        } else {
            (String::new(), false, normalized.as_str())
        }
    };

    let mut stack: Vec<&str> = Vec::new();
    for seg in rest.split('\\') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(&last) = stack.last() {
                if last != ".." {
                    stack.pop();
                    continue;
                }
            }
            if !is_rooted {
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
        format!("{prefix}{}", stack.join("\\"))
    }
}

// `HRESULT PathAllocCanonicalize(PCWSTR pszPathIn, ULONG dwFlags, PWSTR *ppszPathOut)`
hcb37_abi_fn!(pub hle_path_alloc_canonicalize(
    psz_path_in: *const u16,
    dw_flags: u32,
    ppsz_path_out: *mut *mut u16,
) -> i32 {
    if !is_valid_mut_ptr(ppsz_path_out) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(ppsz_path_out, ptr::null_mut()) };
    if !is_valid_ptr(psz_path_in) {
        return E_INVALIDARG;
    }

    let mut units = Vec::new();
    let mut i = 0usize;
    while i < MAX_LONG_PATH_WCHARS {
        let u = unsafe { ptr::read_unaligned(psz_path_in.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    if i == MAX_LONG_PATH_WCHARS {
        return HRESULT_ERROR_FILENAME_EXCED_RANGE;
    }

    let input = String::from_utf16_lossy(&units);
    let canon = canonicalize_win_path(&input);
    let out_units: Vec<u16> = canon.encode_utf16().chain(std::iter::once(0)).collect();

    let allow_long = (dw_flags
        & (PATHCCH_ALLOW_LONG_PATHS | PATHCCH_FORCE_ENABLE_LONG_NAME_PROCESS))
        != 0;
    if !allow_long && out_units.len() > MAX_PATH_WCHARS {
        return HRESULT_ERROR_FILENAME_EXCED_RANGE;
    }
    if out_units.len() > MAX_LONG_PATH_WCHARS {
        return HRESULT_ERROR_FILENAME_EXCED_RANGE;
    }

    let byte_len = out_units.len() * 2;
    let buf = default_os_ext()
        .cli_batch8_ext
        .alloc_local_zeroed(byte_len)
        .cast::<u16>();
    if buf.is_null() {
        return HRESULT_E_OUTOFMEMORY;
    }
    unsafe {
        ptr::copy_nonoverlapping(out_units.as_ptr(), buf, out_units.len());
        ptr::write_unaligned(ppsz_path_out, buf);
    }
    S_OK
});

// ---- 4. `dbghelp.dll` ----

// `BOOL EnumerateLoadedModulesEx(HANDLE hProcess, PENUMLOADED_MODULES_CALLBACK64 cb, PVOID ctx)`
hcb37_abi_fn!(pub hle_enumerate_loaded_modules_ex(
    _h_process: *mut c_void,
    callback: usize,
    _user_context: *mut c_void,
) -> i32 {
    if callback == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed fallback: report success without disclosing host process mappings.
    1
});

// ---- 5. `ws2_32.dll` / `wsock32.dll` ----

// `INT InetPtonW(INT Family, PCWSTR pszAddrString, PVOID pAddrBuf)`
hcb37_abi_fn!(pub hle_ws2_inet_pton_w(
    family: i32,
    psz_addr_string: *const u16,
    p_addr_buf: *mut u8,
) -> i32 {
    if !is_valid_ptr(psz_addr_string) || !is_valid_mut_ptr(p_addr_buf) {
        default_os_ext().godot_batch4.set_wsa_error(WSAEFAULT);
        return -1;
    }
    let mut ascii = Vec::with_capacity(64);
    for i in 0..MAX_IP_WCHARS {
        let u = unsafe { ptr::read_unaligned(psz_addr_string.add(i)) };
        if u == 0 {
            break;
        }
        if u > 0x7F {
            return 0;
        }
        ascii.push(u as u8);
    }
    ascii.push(0);
    unsafe { godot_batch4::hle_ws2_inet_pton(family, ascii.as_ptr(), p_addr_buf) }
});

// `PCWSTR InetNtopW(INT Family, const VOID *pAddr, PWSTR pStringBuf, size_t StringBufSize)`
hcb37_abi_fn!(pub hle_ws2_inet_ntop_w(
    family: i32,
    p_addr: *const u8,
    p_string_buf: *mut u16,
    string_buf_size: usize,
) -> *const u16 {
    if !is_valid_ptr(p_addr) || !is_valid_mut_ptr(p_string_buf) {
        default_os_ext().godot_batch4.set_wsa_error(WSAEFAULT);
        return ptr::null();
    }
    let mut ansi = [0u8; 64];
    let res = unsafe {
        godot_batch4::hle_ws2_inet_ntop(family, p_addr, ansi.as_mut_ptr(), ansi.len())
    };
    if res.is_null() {
        return ptr::null();
    }
    let len = ansi.iter().position(|&b| b == 0).unwrap_or(ansi.len());
    if string_buf_size <= len {
        default_os_ext()
            .godot_batch4
            .set_wsa_error(ERROR_INSUFFICIENT_BUFFER as i32);
        return ptr::null();
    }
    unsafe {
        for (idx, &b) in ansi[..len].iter().enumerate() {
            ptr::write_unaligned(p_string_buf.add(idx), u16::from(b));
        }
        ptr::write_unaligned(p_string_buf.add(len), 0);
    }
    p_string_buf
});

// ---- 6. `msvcp140.dll` ----

// `basic_istream<char>& basic_istream<char>::operator>>(short& val)`
hcb37_abi_fn!(pub hle_istream_ext_i16(this: *mut c_void, out: *mut i16) -> *mut c_void {
    unsafe {
        if let (Some(val), _, true) = msvcp140_ext::istream_extract_uint_state(this, u64::MAX, true)
        {
            let clamped = if val < i64::from(i16::MIN) || val > i64::from(i16::MAX) {
                let ios = msvcp140_ext::resolve_ios_from_stream(this);
                if is_valid_mut_ptr(ios) {
                    let state_p = ios.add(0x10).cast::<i32>();
                    let cur = ptr::read_unaligned(state_p);
                    ptr::write_unaligned(state_p, cur | IOS_FAILBIT);
                }
                val.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
            } else {
                val as i16
            };
            if is_valid_mut_ptr(out) {
                ptr::write_unaligned(out, clamped);
            }
        }
    }
    this
});

/// Resolves a `human_cpp_batch37` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_MBSCHR) => hle_mbschr as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_MBSNBCPY_S) => hle_mbsnbcpy_s as *const () as usize,
        (CRYPT32_DLL, SYM_CERT_FREE_CRL_CONTEXT) => hle_cert_free_crl_context as *const () as usize,
        (CRYPT32_DLL, SYM_CERT_FREE_CTL_CONTEXT) => hle_cert_free_ctl_context as *const () as usize,
        (WLDAP32_DLL, SYM_WLDAP_ORD_45) => cli_batch9_ext::hle_ldap_bind_s as *const () as usize,
        (PATH_APISET_DLL | KERNEL32_DLL | KERNELBASE_DLL, SYM_PATH_ALLOC_CANONICALIZE) => {
            hle_path_alloc_canonicalize as *const () as usize
        }
        (DBGHELP_DLL, SYM_ENUMERATE_LOADED_MODULES_EX) => {
            hle_enumerate_loaded_modules_ex as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, SYM_INET_PTON_W) => hle_ws2_inet_pton_w as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, SYM_INET_NTOP_W) => hle_ws2_inet_ntop_w as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_EXT_I16) => hle_istream_ext_i16 as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch37` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch37_exports_classify_and_lookup() {
        let expected = [
            (UCRTBASE_DLL, SYM_MBSCHR),
            (MSVCRT_DLL, SYM_MBSCHR),
            (UCRTBASE_DLL, SYM_MBSNBCPY_S),
            (MSVCRT_DLL, SYM_MBSNBCPY_S),
            (CRYPT32_DLL, SYM_CERT_FREE_CRL_CONTEXT),
            (CRYPT32_DLL, SYM_CERT_FREE_CTL_CONTEXT),
            (WLDAP32_DLL, SYM_WLDAP_ORD_45),
            (PATH_APISET_DLL, SYM_PATH_ALLOC_CANONICALIZE),
            (KERNEL32_DLL, SYM_PATH_ALLOC_CANONICALIZE),
            (KERNELBASE_DLL, SYM_PATH_ALLOC_CANONICALIZE),
            (DBGHELP_DLL, SYM_ENUMERATE_LOADED_MODULES_EX),
            (WS2_32_DLL, SYM_INET_PTON_W),
            (WSOCK32_DLL, SYM_INET_PTON_W),
            (WS2_32_DLL, SYM_INET_NTOP_W),
            (WSOCK32_DLL, SYM_INET_NTOP_W),
            (MSVCP140_DLL, SYM_ISTREAM_EXT_I16),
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
        assert!(lookup_export(MSVCP140_DLL, SYM_MBSCHR).is_none());
        assert!(lookup_export(CRYPT32_DLL, SYM_WLDAP_ORD_45).is_none());
    }

    #[test]
    fn mbschr_and_mbsnbcpy_s_behave_per_spec() {
        let s = b"hello\x81\x40world\0";
        unsafe {
            let p_w = hle_mbschr(s.as_ptr(), u32::from(b'w'));
            assert_eq!(p_w, s.as_ptr().add(7).cast_mut());
            let p_nul = hle_mbschr(s.as_ptr(), 0);
            assert_eq!(p_nul, s.as_ptr().add(s.len() - 1).cast_mut());
            let p_mb = hle_mbschr(s.as_ptr(), 0x8140);
            assert_eq!(p_mb, s.as_ptr().add(5).cast_mut());
            assert!(hle_mbschr(s.as_ptr(), u32::from(b'z')).is_null());
            assert!(hle_mbschr(ptr::null(), u32::from(b'h')).is_null());

            let mut dst = [0xAAu8; 8];
            assert_eq!(
                hle_mbsnbcpy_s(dst.as_mut_ptr(), dst.len(), c"abc".as_ptr().cast(), 5),
                0
            );
            assert_eq!(&dst[..4], b"abc\0");
            assert_eq!(
                hle_mbsnbcpy_s(dst.as_mut_ptr(), 4, c"abcdef".as_ptr().cast(), 6),
                ERANGE
            );
            assert_eq!(dst[0], 0);
            assert_eq!(
                hle_mbsnbcpy_s(dst.as_mut_ptr(), 4, c"abcdef".as_ptr().cast(), usize::MAX),
                STRUNCATE
            );
            assert_eq!(&dst[..4], b"abc\0");
            assert_eq!(
                hle_mbsnbcpy_s(ptr::null_mut(), 4, c"a".as_ptr().cast(), 1),
                EINVAL
            );
        }
    }

    #[test]
    fn path_alloc_canonicalize_normalizes_and_frees() {
        let read_w = |p: *const u16| -> String {
            let mut out = Vec::new();
            let mut i = 0usize;
            while i < 512 {
                let u = unsafe { ptr::read_unaligned(p.add(i)) };
                if u == 0 {
                    break;
                }
                out.push(u);
                i += 1;
            }
            String::from_utf16_lossy(&out)
        };

        let input: Vec<u16> = "C:\\foo/bar\\..\\baz\\.\\sass.snapshot\0"
            .encode_utf16()
            .collect();
        let mut out_ptr: *mut u16 = ptr::null_mut();
        unsafe {
            assert_eq!(
                hle_path_alloc_canonicalize(input.as_ptr(), 0, &mut out_ptr),
                S_OK
            );
            assert!(!out_ptr.is_null());
            assert_eq!(read_w(out_ptr), "C:\\foo\\baz\\sass.snapshot");
            default_os_ext()
                .cli_batch8_ext
                .free_local_mem(out_ptr.cast());
        }

        let long_tail = "a\\".repeat(150);
        let long_in: Vec<u16> = format!("C:\\{long_tail}file.txt\0")
            .encode_utf16()
            .collect();
        let mut out_long: *mut u16 = ptr::null_mut();
        unsafe {
            assert_eq!(
                hle_path_alloc_canonicalize(long_in.as_ptr(), 0, &mut out_long),
                HRESULT_ERROR_FILENAME_EXCED_RANGE
            );
            assert!(out_long.is_null());
            assert_eq!(
                hle_path_alloc_canonicalize(
                    long_in.as_ptr(),
                    PATHCCH_ALLOW_LONG_PATHS,
                    &mut out_long
                ),
                S_OK
            );
            assert!(!out_long.is_null());
            default_os_ext()
                .cli_batch8_ext
                .free_local_mem(out_long.cast());
        }
    }

    #[test]
    fn inet_pton_w_ntop_w_and_dbghelp_and_crypt32() {
        let addr_v4: Vec<u16> = "127.0.0.1\0".encode_utf16().collect();
        let mut raw_v4 = [0u8; 4];
        let mut buf_w = [0u16; 64];
        unsafe {
            assert_eq!(
                hle_ws2_inet_pton_w(2, addr_v4.as_ptr(), raw_v4.as_mut_ptr()),
                1
            );
            assert_eq!(raw_v4, [127, 0, 0, 1]);
            let ret = hle_ws2_inet_ntop_w(2, raw_v4.as_ptr(), buf_w.as_mut_ptr(), buf_w.len());
            assert_eq!(ret, buf_w.as_ptr());
            let end = buf_w.iter().position(|&u| u == 0).unwrap_or(buf_w.len());
            assert_eq!(String::from_utf16_lossy(&buf_w[..end]), "127.0.0.1");

            assert_eq!(hle_cert_free_crl_context(ptr::null()), 1);
            assert_eq!(hle_cert_free_ctl_context(ptr::null()), 1);
            assert_eq!(
                hle_enumerate_loaded_modules_ex(ptr::null_mut(), 0, ptr::null_mut()),
                0
            );
            assert_eq!(
                hle_enumerate_loaded_modules_ex(ptr::null_mut(), 0x1000_0000, ptr::null_mut()),
                1
            );
        }
    }
}
