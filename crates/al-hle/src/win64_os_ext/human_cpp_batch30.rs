//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch30`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `google/filament` (`Apache-2.0`, C++ 3D PBR rendering engine & 16 tools)
//! - `Tencent/ncnn` `20261020` (`BSD-3-Clause`, C++ neural net inference tools)
//! - `nigels-com/glew` `2.3.1` (`BSD-3-Clause` / `MIT`, C OpenGL extension wrangler)
//! - `libsdl-org/SDL_net` (`Zlib`, C networking DLL with companion `SDL3.dll`)
//! - `bytecodealliance/wasm-tools` `1.264.0` (`Apache-2.0 WITH LLVM-exception` / `MIT`, Rust WebAssembly toolkit)
//! - `tectonic-typesetting/tectonic` `0.17.0` (`MIT`, Rust TeX/LaTeX engine)
//! - `cloudflare/cloudflared` `2026.12.2` (`Apache-2.0`, Go tunnel daemon)
//! - `fatedier/frp` `0.73.0` (`Apache-2.0`, Go reverse proxy `frpc`/`frps`)
//! - `golang-migrate/migrate` `4.20.1` (`MIT`, Go database migration CLI)
//! - `pressly/goose` `v3.30.2` (`MIT`, Go database migration CLI)
//! - `projectdiscovery/dnsx` (`MIT`, Go DNS toolkit)
//! - `projectdiscovery/subfinder` `v2.17.0` (`MIT`, Go subdomain discovery CLI)
//! - `projectdiscovery/nuclei` `v3.11.1` (`MIT`, Go template scanner CLI)
//! - `gotestyourself/gotestsum` `v1.13.0` (`Apache-2.0`, Go test runner)
//! - `evilmartians/lefthook` `2.3.3` (`MIT`, Go Git hooks manager)
//! - `bojand/ghz` `v0.121.0` (`Apache-2.0`, Go gRPC load tester + `ghz-web`)
//! - `jpillora/chisel` `1.13.1` (`MIT`, Go TCP/UDP tunnel over HTTP)
//! - `yorukot/superfile` `v1.6.1` (`MIT`, Go terminal file manager `spf`)
//!
//! Exports implemented here (1 total, zero duplicates with earlier batches):
//! - `glu32.dll` (1, unlocks `glew/visualinfo.exe` from 92/93 to 93/93 imports):
//!   `gluGetString`

use std::ptr;

use crate::resolver::ImportResolution;

const GLU32_DLL: &str = "glu32.dll";
const SYM_GLU_GET_STRING: &str = "gluGetString";

const GLU_VERSION: u32 = 100_800;
const GLU_EXTENSIONS: u32 = 100_801;

const GLU_VERSION_STR: &[u8] = b"1.2.2.0 Microsoft Corporation\0";
const GLU_EXTENSIONS_STR: &[u8] = b"\0";

fn glu_get_string_impl(name: u32) -> *const u8 {
    match name {
        GLU_VERSION => GLU_VERSION_STR.as_ptr(),
        GLU_EXTENSIONS => GLU_EXTENSIONS_STR.as_ptr(),
        _ => ptr::null(),
    }
}

/// Win64 `glu32.dll!gluGetString(GLenum name)` following the public GLU 1.2 contract.
///
/// # Safety
///
/// Returns either a `'static` NUL-terminated ASCII byte pointer or null for unknown enums.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_glu_get_string(name: u32) -> *const u8 {
    glu_get_string_impl(name)
}

/// Non-x86_64 fallback ABI shim for `glu32.dll!gluGetString`.
///
/// # Safety
///
/// Returns either a `'static` NUL-terminated ASCII byte pointer or null for unknown enums.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "C" fn hle_glu_get_string(name: u32) -> *const u8 {
    glu_get_string_impl(name)
}

/// Classifies Batch 30 Win64 OS exports.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if canonical_dll == GLU32_DLL && sym_name == SYM_GLU_GET_STRING {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves Batch 30 Win64 OS export function pointers.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    if canonical_dll == GLU32_DLL && sym_name == SYM_GLU_GET_STRING {
        Some(hle_glu_get_string as *const () as usize as u64)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn classify_and_lookup_glu_get_string() {
        assert_eq!(
            classify_export(GLU32_DLL, SYM_GLU_GET_STRING),
            Some(ImportResolution::HleImplemented)
        );
        assert_eq!(classify_export("opengl32.dll", SYM_GLU_GET_STRING), None);
        assert_eq!(classify_export(GLU32_DLL, "gluNonExistent"), None);
        assert!(lookup_export(GLU32_DLL, SYM_GLU_GET_STRING).is_some());
        assert_eq!(lookup_export("user32.dll", SYM_GLU_GET_STRING), None);
        assert_eq!(
            super::super::classify_win64_os_symbol("GLU32.dll", SYM_GLU_GET_STRING),
            Some(ImportResolution::HleImplemented)
        );
        assert_eq!(
            super::super::lookup_win64_os_export("GLU32.dll", SYM_GLU_GET_STRING),
            lookup_export(GLU32_DLL, SYM_GLU_GET_STRING)
        );
    }

    #[test]
    fn glu_get_string_returns_spec_strings_and_null_for_unknown() {
        unsafe {
            let ver = hle_glu_get_string(GLU_VERSION);
            assert!(!ver.is_null());
            assert_eq!(
                CStr::from_ptr(ver.cast()).to_str().unwrap(),
                "1.2.2.0 Microsoft Corporation"
            );

            let ext = hle_glu_get_string(GLU_EXTENSIONS);
            assert!(!ext.is_null());
            assert_eq!(CStr::from_ptr(ext.cast()).to_str().unwrap(), "");

            assert!(hle_glu_get_string(0).is_null());
            assert!(hle_glu_get_string(99_999).is_null());
        }
    }
}
