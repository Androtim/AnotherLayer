//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch36`) for Entry #876
//! (M12 Batch 36 real human-written Win64 app compatibility verification on Linux):
//! - `chipsalliance/verible` `v0.0-4318-g18044dc8` (`Apache-2.0`, C++ SystemVerilog EDA suite, 11 tools)
//! - `llvm/circt` `firtool-1.166.1` (`Apache-2.0 WITH LLVM-exception`, C++ LLVM hardware compiler suite, 7 tools)
//! - `DeadSix27/waifu2x-converter-cpp` `v5.3.4` (`MIT`, C++ image upscaler companion `w2xcr.exe`)
//!
//! Exports implemented here (3 total, zero duplicates with earlier batches):
//! - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-time-l1-1-0.dll`) (1):
//!   `__dstbias`
//! - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-filesystem-l1-1-0.dll`) (1):
//!   `_wsplitpath`
//! - `msvcp140.dll` (1):
//!   `?set_new_handler@std@@YAP6AXXZP6AXXZ@Z`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/dstbias
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/splitpath-wsplitpath
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/new-functions#set_new_handler

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

use super::gui_apps_batch9;
use crate::resolver::ImportResolution;

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const SYM_DSTBIAS: &str = "__dstbias";
const SYM_WSPLITPATH: &str = "_wsplitpath";
const SYM_SET_NEW_HANDLER: &str = "?set_new_handler@std@@YAP6AXXZP6AXXZ@Z";

// Windows SDK `<stdlib.h>` documented maximum component lengths for `_wsplitpath`.
const MAX_DRIVE: usize = 3;
const MAX_DIR: usize = 256;
const MAX_FNAME: usize = 256;
const MAX_EXT: usize = 256;

// Process-wide MSVC UCRT `_dstbias` (LLP64 `long` = `i32`, default `-3600` seconds).
static DSTBIAS: AtomicI32 = AtomicI32::new(-3600);

// Process-wide C++ `std::new_handler` pointer installed by `std::set_new_handler`.
static NEW_HANDLER: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn current_new_handler() -> usize {
    NEW_HANDLER.load(Ordering::SeqCst)
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb36_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb36_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// `long *__dstbias(void)` (LLP64: `long` is 32-bit `i32`).
hcb36_abi_fn!(pub hle_crt_fn_dstbias() -> *mut i32 {
    DSTBIAS.as_ptr()
});

// `void _wsplitpath(const wchar_t *path, wchar_t *drive, wchar_t *dir, wchar_t *fname, wchar_t *ext)`
hcb36_abi_fn!(pub hle_wsplitpath(
    path: *const u16,
    drive: *mut u16,
    dir: *mut u16,
    fname: *mut u16,
    ext: *mut u16,
) -> () {
    let drive_cap = if drive.is_null() { 0 } else { MAX_DRIVE };
    let dir_cap = if dir.is_null() { 0 } else { MAX_DIR };
    let fname_cap = if fname.is_null() { 0 } else { MAX_FNAME };
    let ext_cap = if ext.is_null() { 0 } else { MAX_EXT };
    unsafe {
        let _ = gui_apps_batch9::hle_wsplitpath_s(
            path,
            drive,
            drive_cap,
            dir,
            dir_cap,
            fname,
            fname_cap,
            ext,
            ext_cap,
        );
    }
});

// `std::new_handler __cdecl std::set_new_handler(std::new_handler pnew)`
hcb36_abi_fn!(pub hle_std_set_new_handler(new_handler: usize) -> usize {
    NEW_HANDLER.swap(new_handler, Ordering::SeqCst)
});

/// Resolves a `human_cpp_batch36` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_DSTBIAS) => hle_crt_fn_dstbias as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WSPLITPATH) => hle_wsplitpath as *const () as usize,
        (MSVCP140_DLL, SYM_SET_NEW_HANDLER) => hle_std_set_new_handler as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch36` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch36_exports_classify_and_lookup() {
        let expected = [
            (UCRTBASE_DLL, SYM_DSTBIAS),
            (MSVCRT_DLL, SYM_DSTBIAS),
            (UCRTBASE_DLL, SYM_WSPLITPATH),
            (MSVCRT_DLL, SYM_WSPLITPATH),
            (MSVCP140_DLL, SYM_SET_NEW_HANDLER),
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
        assert!(lookup_export(MSVCP140_DLL, SYM_DSTBIAS).is_none());
        assert!(lookup_export(UCRTBASE_DLL, SYM_SET_NEW_HANDLER).is_none());
    }

    #[test]
    fn dstbias_and_set_new_handler_behave_per_spec() {
        unsafe {
            let p = hle_crt_fn_dstbias();
            assert!(!p.is_null());
            let prev_bias = *p;
            assert_eq!(prev_bias, -3600);
            *p = 0;
            assert_eq!(*hle_crt_fn_dstbias(), 0);
            *p = prev_bias;

            let sentinel_a = 0x1000_2000usize;
            let sentinel_b = 0x3000_4000usize;
            let orig = hle_std_set_new_handler(sentinel_a);
            assert_eq!(hle_std_set_new_handler(sentinel_b), sentinel_a);
            assert_eq!(hle_std_set_new_handler(orig), sentinel_b);
        }
    }

    #[test]
    fn wsplitpath_splits_drive_dir_fname_ext() {
        let path: Vec<u16> = "D:\\src\\eda\\adder.sv\0".encode_utf16().collect();
        let mut drive = [0u16; MAX_DRIVE];
        let mut dir = [0u16; MAX_DIR];
        let mut fname = [0u16; MAX_FNAME];
        let mut ext = [0u16; MAX_EXT];

        let read_w = |buf: &[u16]| -> String {
            let end = buf.iter().position(|&u| u == 0).unwrap_or(buf.len());
            String::from_utf16_lossy(&buf[..end])
        };

        unsafe {
            hle_wsplitpath(
                path.as_ptr(),
                drive.as_mut_ptr(),
                dir.as_mut_ptr(),
                fname.as_mut_ptr(),
                ext.as_mut_ptr(),
            );
        }
        assert_eq!(read_w(&drive), "D:");
        assert_eq!(read_w(&dir), "\\src\\eda\\");
        assert_eq!(read_w(&fname), "adder");
        assert_eq!(read_w(&ext), ".sv");

        // Null optional output pointers must succeed cleanly without crashing.
        let mut only_ext = [0u16; MAX_EXT];
        unsafe {
            hle_wsplitpath(
                path.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                only_ext.as_mut_ptr(),
            );
        }
        assert_eq!(read_w(&only_ext), ".sv");
    }
}
