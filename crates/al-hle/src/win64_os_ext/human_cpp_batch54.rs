//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch54`) for Entry #937
//! (M12 Batch 54 real human-written Win64 app compatibility verification on Linux):
//! - `FStarLang/FStar` `v2026.12.20` (`Apache-2.0`, OCaml native theorem prover `fstar.exe`
//!   plus bundled MIT `Z3` `5.3.0` / `4.15.3`): unlocked `fstar.exe` from `125/126` to
//!   `126/126` (`unresolved=0`) via `ucrtbase.dll!_getc_nolock` (imported through
//!   `api-ms-win-crt-stdio-l1-1-0.dll`).
//! - `mstorsjo/llvm-mingw` `20261215` (ISC / Apache-2.0 WITH LLVM-exception / MIT / ZPL,
//!   LLVM 23.1.8 toolchain with `clang-23.exe`, `clang-format.exe`, `clang-tidy.exe`,
//!   `ld.lld.exe`, `lldb.exe`, `lldb-dap.exe`, `llvm-objdump.exe`, `llvm-nm.exe`,
//!   `llvm-ar.exe`, `llvm-readelf.exe`, `llvm-rc.exe`, `llvm-size.exe`, `llvm-cxxfilt.exe`,
//!   `llvm-strings.exe`, `llvm-cov.exe`, `llvm-symbolizer.exe`, `llvm-ml.exe`,
//!   `llvm-objcopy.exe`, `llvm-profdata.exe`, plus `libLLVM-23.dll`, `libclang-cpp.dll`,
//!   `liblldb.dll`, `libpython3.14.dll`): unlocked 57 wrapper executables
//!   (`clang.exe`, `clang++.exe`, `llvm-wrapper.exe`, `clang-target-wrapper.exe`, etc.)
//!   via `ucrtbase.dll!_wperror` (imported through `api-ms-win-crt-runtime-l1-1-0.dll`).
//! - Plus out-of-the-box verified PE64 apps and suites: `isl-org/Open3D` `v0.20.0` (`MIT`,
//!   C++ MSVC 3D viewer GUI + `tbb12.dll`), `microsoft/onnxruntime-genai` `v0.20.0` (`MIT`,
//!   C++ MSVC `onnxruntime-genai.dll`), `concourse/concourse` `v8.3.4` (`Apache-2.0`, Go
//!   `fly.exe`), `cert-manager/cmctl` `v2.7.0` (`Apache-2.0`, Go `cmctl.exe`),
//!   `buildkite/agent` `v4.25.0` (`MIT`, Go `buildkite-agent.exe`),
//!   `VictoriaMetrics/VictoriaLogs` `v1.57.0` (`Apache-2.0`, Go
//!   `victoria-logs-windows-amd64-prod.exe`), `Azure/kubelogin` `v0.2.23` (`MIT`, Go
//!   `kubelogin.exe`), `harness/drone-cli` `v1.9.0` (`Apache-2.0`, Go `drone.exe`),
//!   `prometheus/snmp_exporter` `v0.31.0` (`Apache-2.0`, Go `snmp_exporter.exe`), and
//!   `cheat/cheat` `5.1.0` (`MIT`, Go `cheat-windows-amd64.exe`).
//!
//! Exports implemented here (2 unique exports under `ucrtbase.dll` / `msvcrt.dll`, zero
//! duplicates with earlier batches, zero external crates, zero host escapes):
//! - `_getc_nolock` (delegates to `human_cpp_batch40::hle_crt_fgetc_nolock`)
//! - `_wperror` (converts bounded UTF-16LE prefix and delegates to
//!   `godot_msvcrt_gdi_final::hle_crt_perror`)
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/getc-nolock-getwc-nolock
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/perror-wperror

use std::ffi::c_void;
use std::ptr;

use crate::resolver::ImportResolution;

const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_WPERROR_CHARS: usize = 4096;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb54_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft UCRT signature.
        pub unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb54_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft UCRT signature.
        pub unsafe extern "system" fn $name($($arg: $ty),*) $(-> $ret)? $body
    };
}

unsafe fn read_utf16_bounded(ptr: *const u16, max_units: usize) -> Vec<u16> {
    if ptr.is_null() || (ptr as usize) < MIN_VALID_GUEST_PTR {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..max_units {
        let ch = ptr::read_unaligned(ptr.add(i));
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    out
}

// `int _getc_nolock(FILE *stream)`
// Identical contract to `_fgetc_nolock`: reads one unsigned byte from the sandboxed
// stream without locking and returns `EOF` (-1) on null/error/end-of-file.
hcb54_abi_fn!(pub hle_crt_getc_nolock(stream: *mut c_void) -> i32 {
    super::human_cpp_batch40::hle_crt_fgetc_nolock(stream)
});

// `void _wperror(const wchar_t *string)`
// Converts a bounded UTF-16LE message prefix to UTF-8 and delegates to `hle_crt_perror`
// so errno lookup, `last_perror` tracking, flight recorder telemetry, and stderr output
// stay unified in one place.
hcb54_abi_fn!(pub hle_crt_wperror(errmsg: *const u16) -> () {
    let units = read_utf16_bounded(errmsg, MAX_WPERROR_CHARS);
    let mut utf8 = String::from_utf16_lossy(&units).into_bytes();
    utf8.push(0);
    super::godot_msvcrt_gdi_final::hle_crt_perror(utf8.as_ptr());
});

/// Resolves a `human_cpp_batch54` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_getc_nolock") => hle_crt_getc_nolock as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wperror") => hle_crt_wperror as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch54` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] =
        &[(UCRTBASE_DLL, "_getc_nolock"), (UCRTBASE_DLL, "_wperror")];

    #[test]
    fn batch54_exports_resolve_cleanly() {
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
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "_getc_nolock"
        )
        .is_some());
        assert!(super::super::lookup_win64_os_export(
            "api-ms-win-crt-runtime-l1-1-0.dll",
            "_wperror"
        )
        .is_some());
        assert_eq!(classify_export("kernel32.dll", "_getc_nolock"), None);
        assert_eq!(classify_export("kernel32.dll", "_wperror"), None);
    }

    #[test]
    fn batch54_getc_nolock_and_wperror_contracts() {
        unsafe {
            assert_eq!(hle_crt_getc_nolock(ptr::null_mut()), -1);

            let fake_stream = 0xBEEF_5401usize as *mut c_void;
            assert_eq!(
                super::super::human_cpp_batch40::hle_crt_ungetc_nolock(b'Z' as i32, fake_stream),
                i32::from(b'Z')
            );
            assert_eq!(hle_crt_getc_nolock(fake_stream), i32::from(b'Z'));
            assert_eq!(hle_crt_getc_nolock(fake_stream), -1);

            let msg: Vec<u16> = "clang-wrapper\0".encode_utf16().collect();
            hle_crt_wperror(msg.as_ptr());
            assert!(super::super::default_os_ext()
                .godot_msvcrt_gdi_final
                .last_perror()
                .is_some_and(|s| s.starts_with("clang-wrapper: ")));

            hle_crt_wperror(ptr::null());
            assert!(super::super::default_os_ext()
                .godot_msvcrt_gdi_final
                .last_perror()
                .is_some_and(|s| !s.is_empty() && !s.starts_with("clang-wrapper: ")));
        }
    }
}
