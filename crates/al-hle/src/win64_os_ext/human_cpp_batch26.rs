//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch26`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `k2-fsa/sherpa-onnx` `nightly` + Microsoft `onnxruntime.dll` (`Apache-2.0`, C++ MSVC)
//! - `xmake-io/xmake` `v3.1.3` (`Apache-2.0`, C/Lua MSVC)
//! - `tinygo-org/tinygo` `v0.45.0` (`BSD-3-Clause`, Go + C++/LLVM 22.1.4)
//! - `zlib-ng/zlib-ng` `2.3.3` (`Zlib`, C MSVC)
//! - `google/osv-scanner` `v2.8.1` (`Apache-2.0`, Go)
//! - `derailed/k9s` `v0.60.0` (`Apache-2.0`, Go)
//! - `open-policy-agent/conftest` `v0.71.1` (`Apache-2.0`, Go)
//! - `smallstep/cli` `v0.31.1` (`Apache-2.0`, Go)
//! - `go-delve/delve` `v1.28.0` (`MIT`, Go)
//! - `pdfcpu/pdfcpu` `v0.16.4` (`Apache-2.0`, Go)
//! - `wader/fq` `v0.18.0` (`MIT`, Go)
//! - `antonmedv/fx` `40.0.2` (`MIT`, Go)
//! - `ffuf/ffuf` `v2.3.0` (`MIT`, Go)
//! - `muesli/duf` `v0.9.1` (`MIT`, Go)
//!
//! Exports implemented here (zero duplicates with earlier batches):
//! - `ole32.dll` / `combase.dll`:
//!   - `CoDisconnectObject`

use std::ffi::c_void;

use crate::resolver::ImportResolution;
use crate::win64_os_ext::{E_INVALIDARG, S_OK};

const OLE32_DLL: &str = "ole32.dll";
const COMBASE_DLL: &str = "combase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;

macro_rules! hcb26_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

// ---- 1. `ole32.dll` / `combase.dll` COM lifetime helper ----

// `HRESULT CoDisconnectObject(LPUNKNOWN pUnk, DWORD dwReserved)`.
//
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-codisconnectobject
// Returns `E_INVALIDARG` when `pUnk` is null or below the minimum valid guest
// address. In our single-process sandbox there are no out-of-process DCOM stub
// managers or external proxy references attached to `pUnk`, so disconnecting a
// valid in-process object succeeds cleanly with `S_OK` without altering the
// caller's reference count.
hcb26_abi_fn!(pub hle_co_disconnect_object(p_unk: *mut c_void, _dw_reserved: u32) -> i32 {
    if !is_valid_ptr(p_unk) {
        return E_INVALIDARG;
    }
    S_OK
});

// ---- Dispatch tables ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (OLE32_DLL | COMBASE_DLL, "CoDisconnectObject") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (OLE32_DLL | COMBASE_DLL, "CoDisconnectObject") => {
            hle_co_disconnect_object as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_batch26_exports_are_classified_and_registered() {
        for dll in [OLE32_DLL, COMBASE_DLL] {
            assert_eq!(
                classify_export(dll, "CoDisconnectObject"),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!CoDisconnectObject"
            );
            assert!(
                lookup_export(dll, "CoDisconnectObject").is_some_and(|p| p != 0),
                "lookup failed for {dll}!CoDisconnectObject"
            );
        }
        assert_eq!(classify_export("kernel32.dll", "CoDisconnectObject"), None);
        assert_eq!(lookup_export("kernel32.dll", "CoDisconnectObject"), None);
    }

    #[test]
    fn co_disconnect_object_validates_pointer_and_returns_s_ok() {
        let mut dummy = 0u64;
        unsafe {
            assert_eq!(
                hle_co_disconnect_object(std::ptr::null_mut(), 0),
                E_INVALIDARG
            );
            assert_eq!(
                hle_co_disconnect_object(0x100 as *mut c_void, 0),
                E_INVALIDARG
            );
            assert_eq!(
                hle_co_disconnect_object((&mut dummy as *mut u64).cast::<c_void>(), 0),
                S_OK
            );
            assert_eq!(
                hle_co_disconnect_object((&mut dummy as *mut u64).cast::<c_void>(), 1234),
                S_OK
            );
        }
    }
}
