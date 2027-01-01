//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch55`) for Entry #940
//! (M12 Batch 55 real human-written Win64 app compatibility verification on Linux):
//! - `microsoft/SymCrypt` `v103.13.0` (`MIT`, Microsoft C/C++ cryptographic library and
//!   unit test harness `symcryptunittest.exe`, `symcrypt.dll`, `symcrypttestmodule.dll`):
//!   unlocked `symcryptunittest.exe` from 61 unresolved imports (59 OS-private UCRT
//!   `api-ms-win-crt-private-l1-1-0.dll!_o_*` forwarders plus 2 `ncrypt.dll` exports)
//!   by pairing general `_o_*` forwarding in `al-runtime` with `NCryptSecretAgreement`,
//!   `NCryptDeriveKey`, and `_wsetlocale` here (and `_calloc_base` sharing
//!   `hle_crt_calloc` in `al-runtime`).
//! - `uxlfoundation/oneTBB` `v2023.3.0` (`Apache-2.0`, C++ MSVC threading runtime and
//!   companion `tcm-1.7.0` DLLs): resolved the missing `MSVCP140.dll` export
//!   `?get_new_handler@std@@YAP6AXXZXZ` in `tbbmalloc_proxy.dll`, sharing the atomic
//!   handler slot already maintained by `human_cpp_batch36::hle_std_set_new_handler`.
//! - Plus out-of-the-box verified PE64 apps: `moby/buildkit` `v0.35.2` (`Apache-2.0`,
//!   Go `buildctl.exe` + `buildkitd.exe`), `ossf/scorecard` `v5.7.0` (`Apache-2.0`, Go
//!   `scorecard.exe`), `knative/client` `knative-v1.24.1` (`Apache-2.0`, Go
//!   `kn-windows-amd64.exe`), `ory/kratos` `v26.2.0` (`Apache-2.0`, Go + CGO SQLite
//!   `kratos.exe`), `ory/hydra` `v26.2.0` (`Apache-2.0`, Go + CGO SQLite `hydra.exe`),
//!   `GoogleCloudPlatform/docker-credential-gcr` `v2.2.4` (`Apache-2.0`, Go
//!   `docker-credential-gcr.exe`), `openfga/cli` `v0.9.0` (`Apache-2.0`, Go `fga.exe`),
//!   and `in-toto/witness` `v0.12.0` (`Apache-2.0`, Go `witness.exe`).
//!
//! Exports implemented here (4 unique exports across 3 DLL groups, zero duplicates with
//! earlier batches, zero external crates, zero host escapes):
//! - `ncrypt.dll` (2): `NCryptSecretAgreement`, `NCryptDeriveKey`
//! - `msvcp140.dll` (1): `?get_new_handler@std@@YAP6AXXZXZ`
//! - `ucrtbase.dll` / `msvcrt.dll` (1): `_wsetlocale`
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ncrypt/nf-ncrypt-ncryptsecretagreement
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ncrypt/nf-ncrypt-ncryptderivekey
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/new-functions#get_new_handler
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/setlocale-wsetlocale

use std::ffi::c_void;
use std::ptr;

use crate::resolver::ImportResolution;

const NCRYPT_DLL: &str = "ncrypt.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_LOCALE_WCHARS: usize = 256;

// Documented Windows SDK CNG (`winerror.h`) status codes.
const NTE_BAD_KEY: u32 = 0x8009_0003;
const NTE_INVALID_PARAMETER: u32 = 0x8009_0027;
const NTE_NOT_SUPPORTED: u32 = 0x8009_0029;

const SYM_NCRYPT_SECRET_AGREEMENT: &str = "NCryptSecretAgreement";
const SYM_NCRYPT_DERIVE_KEY: &str = "NCryptDeriveKey";
const SYM_GET_NEW_HANDLER: &str = "?get_new_handler@std@@YAP6AXXZXZ";
const SYM_WSETLOCALE: &str = "_wsetlocale";

// Static NUL-terminated UTF-16LE `"C"` locale name returned by `_wsetlocale`.
static C_LOCALE_WIDE: [u16; 2] = [b'C' as u16, 0];

#[cfg(target_arch = "x86_64")]
macro_rules! hcb55_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb55_abi_fn {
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

unsafe fn read_utf16_bounded(p: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let ch = ptr::read_unaligned(p.add(i));
        if ch == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(ch);
    }
    None
}

// `SECURITY_STATUS NCryptSecretAgreement(NCRYPT_KEY_HANDLE hPrivKey, NCRYPT_KEY_HANDLE hPubKey, NCRYPT_SECRET_HANDLE *phAgreedSecret, DWORD dwFlags)`
hcb55_abi_fn!(pub hle_ncrypt_secret_agreement(
    h_priv_key: usize,
    h_pub_key: usize,
    ph_agreed_secret: *mut usize,
    _dw_flags: u32,
) -> u32 {
    if !is_valid_mut_ptr(ph_agreed_secret) {
        return NTE_INVALID_PARAMETER;
    }
    ptr::write_unaligned(ph_agreed_secret, 0);
    if h_priv_key == 0 || h_pub_key == 0 {
        return NTE_BAD_KEY;
    }
    NTE_NOT_SUPPORTED
});

// `SECURITY_STATUS NCryptDeriveKey(NCRYPT_SECRET_HANDLE hSharedSecret, LPCWSTR pwszKDF, NCryptBufferDesc *pParameterList, PBYTE pbDerivedKey, DWORD cbDerivedKey, DWORD *pcbResult, DWORD dwFlags)`
hcb55_abi_fn!(pub hle_ncrypt_derive_key(
    h_shared_secret: usize,
    pwsz_kdf: *const u16,
    _p_parameter_list: *const c_void,
    _pb_derived_key: *mut u8,
    _cb_derived_key: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> u32 {
    if is_valid_mut_ptr(pcb_result) {
        ptr::write_unaligned(pcb_result, 0);
    }
    if h_shared_secret == 0 {
        return NTE_BAD_KEY;
    }
    if !is_valid_ptr(pwsz_kdf) || !is_valid_mut_ptr(pcb_result) {
        return NTE_INVALID_PARAMETER;
    }
    NTE_NOT_SUPPORTED
});

// `std::new_handler __cdecl std::get_new_handler(void)`
// Reads the exact atomic slot updated by `human_cpp_batch36::hle_std_set_new_handler`.
hcb55_abi_fn!(pub hle_std_get_new_handler() -> usize {
    super::human_cpp_batch36::current_new_handler()
});

// `wchar_t *_wsetlocale(int category, const wchar_t *locale)`
// Matches the sandboxed `"C"` / `"C.UTF-8"` locale behavior used by `setlocale`:
// returns a static UTF-16LE `"C\0"` pointer for NULL/empty/C queries and NULL for
// unrecognized locale identifiers.
hcb55_abi_fn!(pub hle_wsetlocale(_category: i32, locale: *const u16) -> *const u16 {
    if locale.is_null() {
        return C_LOCALE_WIDE.as_ptr();
    }
    let Some(name) = read_utf16_bounded(locale, MAX_LOCALE_WCHARS) else {
        return ptr::null();
    };
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("C")
        || trimmed.eq_ignore_ascii_case("POSIX")
        || trimmed.eq_ignore_ascii_case("C.UTF-8")
        || trimmed.eq_ignore_ascii_case("C.UTF8")
        || trimmed.eq_ignore_ascii_case(".UTF-8")
        || trimmed.eq_ignore_ascii_case(".UTF8")
        || trimmed.eq_ignore_ascii_case("en_US.UTF-8")
        || trimmed.eq_ignore_ascii_case("en-US")
    {
        C_LOCALE_WIDE.as_ptr()
    } else {
        ptr::null()
    }
});

/// Resolves a `human_cpp_batch55` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (NCRYPT_DLL, SYM_NCRYPT_SECRET_AGREEMENT) => {
            hle_ncrypt_secret_agreement as *const () as usize
        }
        (NCRYPT_DLL, SYM_NCRYPT_DERIVE_KEY) => hle_ncrypt_derive_key as *const () as usize,
        (MSVCP140_DLL, SYM_GET_NEW_HANDLER) => hle_std_get_new_handler as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WSETLOCALE) => hle_wsetlocale as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch55` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (NCRYPT_DLL, SYM_NCRYPT_SECRET_AGREEMENT),
        (NCRYPT_DLL, SYM_NCRYPT_DERIVE_KEY),
        (MSVCP140_DLL, SYM_GET_NEW_HANDLER),
        (UCRTBASE_DLL, SYM_WSETLOCALE),
        (MSVCRT_DLL, SYM_WSETLOCALE),
    ];

    #[test]
    fn batch55_exports_resolve_cleanly() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export wiring for {dll}!{sym}"
            );
        }
        assert!(super::super::lookup_win64_os_export(
            "api-ms-win-crt-locale-l1-1-0.dll",
            SYM_WSETLOCALE
        )
        .is_some());
        assert_eq!(classify_export("kernel32.dll", SYM_WSETLOCALE), None);
        assert_eq!(classify_export(NCRYPT_DLL, SYM_GET_NEW_HANDLER), None);
    }

    #[test]
    fn batch55_ncrypt_new_handler_and_wsetlocale_contracts() {
        unsafe {
            assert_eq!(
                hle_ncrypt_secret_agreement(1, 2, ptr::null_mut(), 0),
                NTE_INVALID_PARAMETER
            );
            let mut secret = 0xCAFEusize;
            assert_eq!(
                hle_ncrypt_secret_agreement(0, 2, &mut secret, 0),
                NTE_BAD_KEY
            );
            assert_eq!(secret, 0);
            secret = 0xCAFEusize;
            assert_eq!(
                hle_ncrypt_secret_agreement(1, 2, &mut secret, 0),
                NTE_NOT_SUPPORTED
            );
            assert_eq!(secret, 0);

            let kdf: Vec<u16> = "HKDF\0".encode_utf16().collect();
            let mut cb = 99u32;
            assert_eq!(
                hle_ncrypt_derive_key(0, kdf.as_ptr(), ptr::null(), ptr::null_mut(), 0, &mut cb, 0),
                NTE_BAD_KEY
            );
            assert_eq!(cb, 0);
            assert_eq!(
                hle_ncrypt_derive_key(1, ptr::null(), ptr::null(), ptr::null_mut(), 0, &mut cb, 0),
                NTE_INVALID_PARAMETER
            );
            cb = 77u32;
            assert_eq!(
                hle_ncrypt_derive_key(1, kdf.as_ptr(), ptr::null(), ptr::null_mut(), 0, &mut cb, 0),
                NTE_NOT_SUPPORTED
            );
            assert_eq!(cb, 0);

            let prev = super::super::human_cpp_batch36::hle_std_set_new_handler(0x4000_5500);
            assert_eq!(hle_std_get_new_handler(), 0x4000_5500);
            let _ = super::super::human_cpp_batch36::hle_std_set_new_handler(prev);
            assert_eq!(hle_std_get_new_handler(), prev);

            let c_ptr = hle_wsetlocale(0, ptr::null());
            assert!(!c_ptr.is_null());
            assert_eq!(*c_ptr, b'C' as u16);
            assert_eq!(*c_ptr.add(1), 0);

            let empty_w: Vec<u16> = "\0".encode_utf16().collect();
            assert_eq!(hle_wsetlocale(0, empty_w.as_ptr()), c_ptr);

            let utf8_w: Vec<u16> = "C.UTF-8\0".encode_utf16().collect();
            assert_eq!(hle_wsetlocale(0, utf8_w.as_ptr()), c_ptr);

            let bad_w: Vec<u16> = "nonexistent_locale_zz\0".encode_utf16().collect();
            assert!(hle_wsetlocale(0, bad_w.as_ptr()).is_null());
        }
    }
}
