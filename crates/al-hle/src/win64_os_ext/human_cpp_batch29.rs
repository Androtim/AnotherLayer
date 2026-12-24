//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch29`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `AcademySoftwareFoundation/MaterialX` `v1.39.6` (`Apache-2.0`, C++ 3D/VFX material viewer and graph editor)
//! - `GPUOpen-Effects/FidelityFX-CLI` `v1.0.3` (`MIT`, AMD C++ CAS/FSR1/WIC image CLI)
//! - `libsdl-org/SDL_ttf` `release-3.2.2`, `SDL_image` `release-3.4.10`, `SDL_mixer` `release-3.2.6` (`Zlib`)
//! - `raysan5/raylib` `6.2` (`Zlib`, MSVC16 C 2D/3D engine library)
//! - `glfw/glfw` `3.5.1` (`Zlib`, C windowing library)
//! - `zigtools/zls` `0.17.1` (`MIT`, Zig language server)
//! - `microsoft/edit` `v2.1.0` (`MIT`, console text editor)
//! - `linebender/resvg` `v0.51.0` (`Apache-2.0`/`MIT`, SVG renderer)
//! - `twpayne/chezmoi` `v2.75.0` (`MIT`, Go dotfile manager)
//! - `mvdan/gofumpt` `v0.12.0` (`BSD-3-Clause`, Go formatter)
//! - `dominikh/go-tools` `2026.2.2` (`MIT`, Go `staticcheck`)
//! - `prometheus/blackbox_exporter` `v0.30.0` (`Apache-2.0`, Go network prober)
//! - `goreleaser/nfpm` `v2.49.2` (`MIT`, Go package builder)
//! - `kubernetes-sigs/kind` `v0.33.0` (`Apache-2.0`, Go k8s-in-Docker CLI)
//! - `k3d-io/k3d` `v5.9.0` (`MIT`, Go k3s-in-Docker CLI)
//! - `projectdiscovery/httpx` `v1.13.1` (`MIT`, Go HTTP toolkit)
//!
//! Exports implemented here (1 total, zero duplicates with earlier batches):
//! - `msvcp140.dll` (1, unlocks `MaterialXView.exe` and `MaterialXGraphEditor.exe`):
//!   `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAJ@Z`

use std::ffi::c_void;

use crate::resolver::ImportResolution;

const MSVCP140_DLL: &str = "msvcp140.dll";
const SYM_ISTREAM_EXT_LONG: &str =
    "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAJ@Z";

/// Win64 `std::basic_istream<char>::operator>>(long&)` (`AEAJ`).
///
/// Under Win64 LLP64 ABI, `long` is signed 32-bit (`i32`), identical in size,
/// representation, clamping, and stream-state contract to `int` (`AEAH`).
///
/// # Safety
///
/// Caller must pass a valid Win64 `std::basic_istream<char>` pointer and a
/// valid writable `i32` reference matching the MSVC ABI.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_istream_ext_long(this: *mut c_void, out: *mut i32) -> *mut c_void {
    // SAFETY: Win64 `long` is `i32`; delegate directly to the validated `int` extractor.
    unsafe { super::human_cpp_batch2::hle_istream_ext_i32(this, out) }
}

/// Non-x86_64 fallback ABI shim for `std::basic_istream<char>::operator>>(long&)`.
///
/// # Safety
///
/// Caller must pass valid `std::basic_istream<char>` and `i32` pointers.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "C" fn hle_istream_ext_long(this: *mut c_void, out: *mut i32) -> *mut c_void {
    // SAFETY: Win64 `long` is `i32`; delegate directly to the validated `int` extractor.
    unsafe { super::human_cpp_batch2::hle_istream_ext_i32(this, out) }
}

/// Classifies Batch 29 Win64 OS exports.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if canonical_dll == MSVCP140_DLL && sym_name == SYM_ISTREAM_EXT_LONG {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves Batch 29 Win64 OS export function pointers.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    if canonical_dll == MSVCP140_DLL && sym_name == SYM_ISTREAM_EXT_LONG {
        Some(hle_istream_ext_long as *const () as usize as u64)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn classify_and_lookup_istream_long() {
        assert_eq!(
            classify_export(MSVCP140_DLL, SYM_ISTREAM_EXT_LONG),
            Some(ImportResolution::HleImplemented)
        );
        assert_eq!(classify_export("kernel32.dll", SYM_ISTREAM_EXT_LONG), None);
        assert_eq!(classify_export(MSVCP140_DLL, "NonExistent"), None);
        assert!(lookup_export(MSVCP140_DLL, SYM_ISTREAM_EXT_LONG).is_some());
        assert_eq!(lookup_export("user32.dll", SYM_ISTREAM_EXT_LONG), None);
        assert_eq!(
            super::super::lookup_win64_os_export(MSVCP140_DLL, SYM_ISTREAM_EXT_LONG),
            lookup_export(MSVCP140_DLL, SYM_ISTREAM_EXT_LONG)
        );
    }

    #[test]
    fn istream_ext_long_handles_null_stream_and_matches_i32_delegation() {
        let mut out = 42i32;
        unsafe {
            let ret = hle_istream_ext_long(ptr::null_mut(), &raw mut out);
            assert!(ret.is_null());
            assert_eq!(out, 42);
        }
    }

    #[test]
    fn istream_ext_long_parses_signed_values_and_clamps_overflow() {
        const IOS_FAILBIT: i32 = 2;
        const IOS_SKIPWS: i32 = 0x0001;

        fn run_case(input: &[u8]) -> (i32, i32) {
            let mut buf = input.to_vec();
            let mut gfirst = buf.as_mut_ptr();
            let mut gnext = buf.as_mut_ptr();
            let mut gcount = buf.len() as i32;
            let mut pfirst = ptr::null_mut::<u8>();
            let mut pnext = ptr::null_mut::<u8>();
            let mut pcount = 0i32;

            let mut sb = [0usize; 16];
            sb[3] = (&raw mut gfirst) as usize;
            sb[4] = (&raw mut pfirst) as usize;
            sb[7] = (&raw mut gnext) as usize;
            sb[8] = (&raw mut pnext) as usize;
            sb[10] = (&raw mut gcount) as usize;
            sb[11] = (&raw mut pcount) as usize;

            let vb: [i32; 2] = [0, 0x10];
            let mut is_obj = [0usize; 16];
            is_obj[0] = vb.as_ptr() as usize;
            is_obj[5] = IOS_SKIPWS as usize; // ios_base::_Fmtfl at ios + 0x18 (0x10 + 0x18 = 0x28 = idx 5)
            is_obj[11] = sb.as_mut_ptr() as usize; // basic_ios::_Mystrbuf at ios + 0x48 (0x10 + 0x48 = 0x58 = idx 11)

            let mut out = -999i32;
            unsafe {
                let ret = hle_istream_ext_long(is_obj.as_mut_ptr().cast(), &raw mut out);
                assert_eq!(ret, is_obj.as_mut_ptr().cast());
            }
            let state = is_obj[4] as i32; // ios_base::_Mystate at ios + 0x10 (0x10 + 0x10 = 0x20 = idx 4)
            (out, state & IOS_FAILBIT)
        }

        assert_eq!(run_case(b"  12345 "), (12345, 0));
        assert_eq!(run_case(b"-789 "), (-789, 0));
        assert_eq!(run_case(b"999999999999 "), (i32::MAX, IOS_FAILBIT));
        assert_eq!(run_case(b"-999999999999 "), (i32::MIN, IOS_FAILBIT));
    }
}
