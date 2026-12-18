//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch13_ext`):
//! closes missing `ntdll.dll` CRT memory/string/math exports (`memcmp`, `memcpy`,
//! `memmove`, `memset`, `strlen`, `wcslen`, `log`) for `fclones.exe` and
//! MinGW-linked Win64 CLI tools alongside `curlie.exe`, `miniserve.exe`,
//! `jaq.exe`, `b3sum.exe`, `scc.exe`, `micro.exe`, `caddy.exe`, `gron.exe`,
//! `gdu.exe`, `tspin.exe`, `kondo.exe`, `doggo.exe`, `htmlq.exe`, `lychee.exe`,
//! and `rage.exe`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! environment leaks, and zero GPU dependencies.

use super::{default_os_ext, read_wstr_bounded};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::ptr;
use std::sync::RwLock;

const NTDLL_DLL: &str = "ntdll.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_SCAN_LEN: usize = 16 * 1024 * 1024;

macro_rules! cli13_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch13_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch13_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

/// Runtime state for `cli_batch13_ext` HLE telemetry.
#[derive(Debug, Default)]
pub struct CliBatch13State {
    attached_recorder: RwLock<Option<std::sync::Arc<FlightRecorder>>>,
}

impl CliBatch13State {
    /// Creates an isolated state instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
        }
    }

    /// Attaches a runtime [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: std::sync::Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Detaches any runtime [`FlightRecorder`].
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn record_call(&self, dll: &str, sym: &str, disposition: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disposition);
        }
    }
}

cli13_abi_fn!(pub hle_ntdll_memcmp(
    a: *const u8,
    b: *const u8,
    n: usize,
) -> i32 {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "memcmp", HleCallDisposition::Handled);
    if n == 0 || !is_valid_guest_ptr(a) || !is_valid_guest_ptr(b) {
        return 0;
    }
    let sa = unsafe { std::slice::from_raw_parts(a, n) };
    let sb = unsafe { std::slice::from_raw_parts(b, n) };
    match sa.cmp(sb) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
});

cli13_abi_fn!(pub hle_ntdll_memcpy(
    dst: *mut u8,
    src: *const u8,
    n: usize,
) -> *mut c_void {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "memcpy", HleCallDisposition::Handled);
    if n > 0 && is_valid_guest_mut_ptr(dst) && is_valid_guest_ptr(src) {
        unsafe { ptr::copy(src, dst, n) };
    }
    dst.cast()
});

cli13_abi_fn!(pub hle_ntdll_memmove(
    dst: *mut u8,
    src: *const u8,
    n: usize,
) -> *mut c_void {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "memmove", HleCallDisposition::Handled);
    if n > 0 && is_valid_guest_mut_ptr(dst) && is_valid_guest_ptr(src) {
        unsafe { ptr::copy(src, dst, n) };
    }
    dst.cast()
});

cli13_abi_fn!(pub hle_ntdll_memset(
    dst: *mut u8,
    val: i32,
    n: usize,
) -> *mut c_void {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "memset", HleCallDisposition::Handled);
    if n > 0 && is_valid_guest_mut_ptr(dst) {
        unsafe { ptr::write_bytes(dst, val as u8, n) };
    }
    dst.cast()
});

cli13_abi_fn!(pub hle_ntdll_strlen(s: *const u8) -> usize {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "strlen", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(s) {
        return 0;
    }
    for i in 0..MAX_SCAN_LEN {
        if unsafe { ptr::read_unaligned(s.add(i)) } == 0 {
            return i;
        }
    }
    MAX_SCAN_LEN
});

cli13_abi_fn!(pub hle_ntdll_wcslen(s: *const u16) -> usize {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "wcslen", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(s) {
        return 0;
    }
    unsafe { read_wstr_bounded(s, MAX_SCAN_LEN) }
        .map_or(0, |units| units.len())
});

cli13_abi_fn!(pub hle_ntdll_log(x: f64) -> f64 {
    default_os_ext()
        .cli_batch13_ext
        .record_call(NTDLL_DLL, "log", HleCallDisposition::Handled);
    x.ln()
});

/// Classifies `cli_batch13_ext` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves `cli_batch13_ext` `extern "win64"` entrypoint addresses.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (NTDLL_DLL, "memcmp") => hle_ntdll_memcmp as *const () as usize,
        (NTDLL_DLL, "memcpy") => hle_ntdll_memcpy as *const () as usize,
        (NTDLL_DLL, "memmove") => hle_ntdll_memmove as *const () as usize,
        (NTDLL_DLL, "memset") => hle_ntdll_memset as *const () as usize,
        (NTDLL_DLL, "strlen") => hle_ntdll_strlen as *const () as usize,
        (NTDLL_DLL, "wcslen") => hle_ntdll_wcslen as *const () as usize,
        (NTDLL_DLL, "log") => hle_ntdll_log as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_batch13_ntdll_exports_classify_and_resolve() {
        for sym in [
            "memcmp", "memcpy", "memmove", "memset", "strlen", "wcslen", "log",
        ] {
            assert_eq!(
                classify_export("ntdll.dll", sym),
                Some(ImportResolution::HleImplemented)
            );
            assert!(lookup_export("ntdll.dll", sym).is_some());
        }
    }

    #[test]
    fn cli_batch13_ntdll_crt_contracts() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut buf = [0u8; 16];
        let src = b"AnotherLayer\0";
        unsafe {
            assert_eq!(
                hle_ntdll_memset(buf.as_mut_ptr(), b'A' as i32, 4),
                buf.as_mut_ptr().cast()
            );
            assert_eq!(&buf[..4], b"AAAA");
            assert_eq!(
                hle_ntdll_memcpy(buf.as_mut_ptr(), src.as_ptr(), src.len()),
                buf.as_mut_ptr().cast()
            );
            assert_eq!(hle_ntdll_strlen(buf.as_ptr()), 12);
            assert_eq!(hle_ntdll_memcmp(buf.as_ptr(), src.as_ptr(), 12), 0);
            assert_eq!(
                hle_ntdll_memmove(buf.as_mut_ptr().add(2), buf.as_ptr(), 4),
                buf.as_mut_ptr().add(2).cast()
            );
            assert_eq!(&buf[2..6], b"Anot");

            let wide: Vec<u16> = "Win64CLI\0".encode_utf16().collect();
            assert_eq!(hle_ntdll_wcslen(wide.as_ptr()), 8);
            assert!((hle_ntdll_log(std::f64::consts::E) - 1.0).abs() < 1e-12);
        }
    }
}
