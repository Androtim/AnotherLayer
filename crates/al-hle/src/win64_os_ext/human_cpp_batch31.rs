//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch31`) for Entry #858
//! (M12 Batch 31 real Win64 app compatibility verification on Linux):
//! - `WebAssembly/binaryen` `version_134.a` (`Apache-2.0`, C++ Wasm compiler/optimizer, 14 tools)
//! - `odin-lang/Odin` `dev-2026-12a` (`Zlib`, C++/LLVM Odin compiler + `LLVM-C.dll`)
//! - `tigerbeetle/tigerbeetle` `0.18.2` (`Apache-2.0`, Zig financial accounting database)
//! - `mozilla/sccache` `v0.23.0` (`Apache-2.0`, Rust shared compiler cache)
//! - `gleam-lang/gleam` `v1.20.0` (`Apache-2.0`, Rust Gleam compiler & formatter)
//! - `sharkdp/pastel` `v0.12.0` (`MIT`/`Apache-2.0`, Rust color manipulation CLI)
//! - `bytecodealliance/wizer` `v11.0.3` (`Apache-2.0 WITH LLVM-exception`, Rust Wasm pre-initializer)
//! - `ajeetdsouza/zoxide` `v0.11.0` (`MIT`, Rust smart `cd` CLI)
//! - `FiloSottile/mkcert` `v1.4.4` (`BSD-3-Clause`, Go local TLS cert tool)
//! - `rhysd/actionlint` `v1.7.12` (`MIT`, Go GitHub Actions workflow linter)
//! - `mvdan/sh` `v3.15.0` (`BSD-3-Clause`, Go `shfmt` shell formatter)
//! - `zricethezav/gitleaks` `v8.30.1` (`MIT`, Go secret scanner)
//! - `bazelbuild/buildtools` `v10.3.0` (`Apache-2.0`, Go `buildifier` Bazel formatter)
//! - `nektos/act` `v0.2.99` (`MIT`, Go local GitHub Actions runner)
//! - `prometheus/prometheus` `v3.17.0` (`Apache-2.0`, Go monitoring TSDB + `promtool`)
//!
//! Exports implemented here (2 total, zero duplicates with earlier batches):
//! - `shlwapi.dll` (1): `SHGetValueA` (documented Win32 Shlwapi registry helper)
//! - `msvcp140.dll` (1): `?_Init_dtor@Init@ios_base@std@@CAXPEAV123@@Z`
//!   (companion teardown helper to Batch 28 `?_Init_ctor@Init@ios_base@std@@CAXPEAV123@@Z`)
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/nf-shlwapi-shgetvaluea

use std::ffi::c_void;
use std::ptr;

use super::{
    default_os_ext, read_cstr_bounded, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const SHLWAPI_DLL: &str = "shlwapi.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const SYM_SH_GET_VALUE_A: &str = "SHGetValueA";
const SYM_INIT_DTOR: &str = "?_Init_dtor@Init@ios_base@std@@CAXPEAV123@@Z";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const RRF_RT_ANY: u32 = 0x0000_FFFF;
const MAX_REG_STR_BYTES: usize = 16_384;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb31_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb31_abi_fn {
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

// `shlwapi.dll!SHGetValueA(HKEY hkey, LPCSTR pszSubKey, LPCSTR pszValue, DWORD *pdwType, void *pvData, DWORD *pcbData) -> LSTATUS`
//
// Reads a registry value from the sandboxed `advapi32` store without allocating a
// temporary guest handle. Honors Win32 size-query (`pvData == NULL`) and
// `ERROR_MORE_DATA` contracts.
hcb31_abi_fn!(pub hle_sh_get_value_a(
    hkey: usize,
    psz_sub_key: *const u8,
    psz_value: *const u8,
    pdw_type: *mut u32,
    pv_data: *mut c_void,
    pcb_data: *mut u32,
) -> u32 {
    if hkey == 0 {
        return ERROR_INVALID_PARAMETER;
    }
    let subkey = if is_valid_ptr(psz_sub_key) {
        unsafe { read_cstr_bounded(psz_sub_key, MAX_REG_STR_BYTES) }
    } else {
        None
    };
    let value_name = if is_valid_ptr(psz_value) {
        unsafe { read_cstr_bounded(psz_value, MAX_REG_STR_BYTES) }
    } else {
        None
    };
    let ctx = default_os_ext();
    match ctx.advapi32.reg_get_value_ex(
        hkey,
        subkey.as_deref(),
        value_name.as_deref(),
        RRF_RT_ANY,
        false,
        ctx.recorder(),
    ) {
        Ok((reg_type, bytes)) => {
            if is_valid_mut_ptr(pdw_type) {
                unsafe { ptr::write_unaligned(pdw_type, reg_type) };
            }
            let needed = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
            if !is_valid_mut_ptr(pcb_data) {
                return ERROR_SUCCESS;
            }
            let cap = unsafe { ptr::read_unaligned(pcb_data) };
            if !is_valid_mut_ptr(pv_data) {
                unsafe { ptr::write_unaligned(pcb_data, needed) };
                return ERROR_SUCCESS;
            }
            if (cap as usize) < bytes.len() {
                unsafe { ptr::write_unaligned(pcb_data, needed) };
                return ERROR_MORE_DATA;
            }
            if !bytes.is_empty() {
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), pv_data.cast::<u8>(), bytes.len());
                }
            }
            unsafe { ptr::write_unaligned(pcb_data, needed) };
            ERROR_SUCCESS
        }
        Err(code) => code,
    }
});

// `msvcp140.dll!?_Init_dtor@Init@ios_base@std@@CAXPEAV123@@Z`
//
// Companion to Batch 28 `?_Init_ctor@Init@ios_base@std@@CAXPEAV123@@Z`.
// Standard streams remain alive for process lifetime to avoid teardown order faults.
hcb31_abi_fn!(pub hle_ios_base_init_dtor(_self_ptr: *mut c_void) -> () {});

/// Classifies Batch 31 Win64 OS exports.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves Batch 31 Win64 OS export function pointers.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (SHLWAPI_DLL, SYM_SH_GET_VALUE_A) => hle_sh_get_value_a as *const () as usize,
        (MSVCP140_DLL, SYM_INIT_DTOR) => hle_ios_base_init_dtor as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::advapi32::{HKEY_CURRENT_USER, REG_DWORD, REG_SZ};
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export, ERROR_FILE_NOT_FOUND};
    use super::*;

    #[test]
    fn classify_and_lookup_batch31_exports() {
        for (dll, sym) in [
            ("SHLWAPI.dll", SYM_SH_GET_VALUE_A),
            ("MSVCP140.dll", SYM_INIT_DTOR),
        ] {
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
        assert_eq!(classify_export("kernel32.dll", SYM_SH_GET_VALUE_A), None);
        assert_eq!(lookup_export(SHLWAPI_DLL, "NonExistent"), None);
    }

    #[test]
    fn sh_get_value_a_reads_sandbox_registry_and_enforces_sizes() {
        let _guard = super::super::lock_global_os_ext_for_test();
        let adv = &default_os_ext().advapi32;
        let subkey_str = "Software\\AnotherLayerBatch31Test";
        let (hkey, _) = adv
            .reg_create_key(HKEY_CURRENT_USER, subkey_str, false, None)
            .expect("create subkey");
        assert_eq!(
            adv.reg_set_value(hkey, Some("Greeting"), REG_SZ, b"hello\0", false, None),
            ERROR_SUCCESS
        );
        assert_eq!(
            adv.reg_set_value(
                hkey,
                Some("Answer"),
                REG_DWORD,
                &42u32.to_le_bytes(),
                false,
                None
            ),
            ERROR_SUCCESS
        );
        assert_eq!(adv.reg_close_key(hkey, None), ERROR_SUCCESS);

        let subkey_c = b"Software\\AnotherLayerBatch31Test\0";
        let val_greet = b"Greeting\0";
        let val_dword = b"Answer\0";
        let val_missing = b"Missing\0";

        unsafe {
            // Invalid root handle
            assert_eq!(
                hle_sh_get_value_a(
                    0,
                    subkey_c.as_ptr(),
                    val_greet.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_INVALID_PARAMETER
            );

            // Size query (pvData == NULL)
            let mut reg_type = 0u32;
            let mut size = 0u32;
            assert_eq!(
                hle_sh_get_value_a(
                    HKEY_CURRENT_USER,
                    subkey_c.as_ptr(),
                    val_greet.as_ptr(),
                    &mut reg_type,
                    ptr::null_mut(),
                    &mut size
                ),
                ERROR_SUCCESS
            );
            assert_eq!(reg_type, REG_SZ);
            assert_eq!(size, 6);

            // Undersized buffer returns ERROR_MORE_DATA and reports required byte count
            let mut small = [0u8; 3];
            let mut small_sz = small.len() as u32;
            assert_eq!(
                hle_sh_get_value_a(
                    HKEY_CURRENT_USER,
                    subkey_c.as_ptr(),
                    val_greet.as_ptr(),
                    &mut reg_type,
                    small.as_mut_ptr().cast::<c_void>(),
                    &mut small_sz
                ),
                ERROR_MORE_DATA
            );
            assert_eq!(small_sz, 6);

            // Full read
            let mut buf = [0u8; 16];
            let mut buf_sz = buf.len() as u32;
            assert_eq!(
                hle_sh_get_value_a(
                    HKEY_CURRENT_USER,
                    subkey_c.as_ptr(),
                    val_greet.as_ptr(),
                    &mut reg_type,
                    buf.as_mut_ptr().cast::<c_void>(),
                    &mut buf_sz
                ),
                ERROR_SUCCESS
            );
            assert_eq!(buf_sz, 6);
            assert_eq!(&buf[..6], b"hello\0");

            // REG_DWORD read
            let mut dw = 0u32;
            let mut dw_sz = 4u32;
            assert_eq!(
                hle_sh_get_value_a(
                    HKEY_CURRENT_USER,
                    subkey_c.as_ptr(),
                    val_dword.as_ptr(),
                    &mut reg_type,
                    (&raw mut dw).cast::<c_void>(),
                    &mut dw_sz
                ),
                ERROR_SUCCESS
            );
            assert_eq!(reg_type, REG_DWORD);
            assert_eq!(dw_sz, 4);
            assert_eq!(dw, 42);

            // Missing value returns ERROR_FILE_NOT_FOUND
            assert_eq!(
                hle_sh_get_value_a(
                    HKEY_CURRENT_USER,
                    subkey_c.as_ptr(),
                    val_missing.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_FILE_NOT_FOUND
            );

            // _Init_dtor is safe for null and non-null pointers
            let mut dummy = 0u64;
            hle_ios_base_init_dtor(ptr::null_mut());
            hle_ios_base_init_dtor((&raw mut dummy).cast::<c_void>());
        }
    }
}
