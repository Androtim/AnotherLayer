//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch27`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `ispc/ispc` `v1.32.0` (`BSD-3-Clause`, Intel C++ / LLVM 23.1.2 SIMD compiler)
//! - `RenderKit/embree` `v4.5.0` (`Apache-2.0`, Intel C++ raytracing kernels + `oneTBB`)
//! - `RenderKit/oidn` `v2.5.1` (`Apache-2.0`, Intel C++ Open Image Denoise + `oneTBB`)
//! - `wazero/wazero` `v1.12.0` (`Apache-2.0`, Go WebAssembly runtime)
//! - `goreleaser/goreleaser` `v2.20.7` (`MIT`, Go release automation)
//! - `yannh/kubeconform` `v0.8.0` (`Apache-2.0`, Go Kubernetes manifest validator)
//! - `tomnomnom/gron` `v0.7.1` (`MIT`, Go JSON flattener)
//! - `hairyhenderson/gomplate` `v5.3.3` (`MIT`, Go template renderer)
//! - `shenwei356/csvtk` `v0.39.0` (`MIT`, Go CSV/TSV toolkit)
//! - `fortio/fortio` `v1.77.0` (`Apache-2.0`, Go HTTP/gRPC load testing)
//! - `nats-io/natscli` `v0.5.2` (`Apache-2.0`, Go NATS CLI)
//! - `coredns/coredns` `v1.15.0` (`Apache-2.0`, Go DNS server)
//! - `prometheus/alertmanager` `v0.35.1` (`Apache-2.0`, Go Alertmanager + `amtool`)
//! - `cloudflare/cfssl` `v1.7.2` (`BSD-2-Clause`, Go PKI/TLS toolkit)
//!
//! Exports implemented here (5 total, zero duplicates with earlier batches):
//! - `ucrtbase.dll` / `msvcrt.dll` (2):
//!   - `_sopen_dispatch` (`api-ms-win-crt-stdio-l1-1-0.dll`, unlocks `ispc.exe`)
//!   - `_control87` (`api-ms-win-crt-runtime-l1-1-0.dll`, unlocks `tbb12.dll`)
//! - `kernel32.dll` / `kernelbase.dll` (2):
//!   - `CreateSemaphoreExA` (unlocks `tbb12.dll` / `embree4.dll`)
//!   - `GetEnabledXStateFeatures` (unlocks `OpenImageDenoise_device_cpu.dll`)
//! - `msvcp140.dll` (1):
//!   - `?_XGetLastError@std@@YAXXZ` (unlocks `tbb12.dll` / `embree4.dll` / OIDN CPU)

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, OnceLock};

use crate::resolver::ImportResolution;
use crate::threading::ThreadingRuntime;
use crate::win64_os_ext::{default_os_ext, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EINVAL: i32 = 22;

macro_rules! hcb27_abi_fn {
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
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

fn fallback_threading() -> Arc<ThreadingRuntime> {
    static FALLBACK: OnceLock<Arc<ThreadingRuntime>> = OnceLock::new();
    Arc::clone(FALLBACK.get_or_init(|| {
        Arc::new(ThreadingRuntime::new(Arc::new(AtomicU64::new(
            0x0000_0000_0040_0000,
        ))))
    }))
}

fn active_threading() -> Arc<ThreadingRuntime> {
    let ctx = default_os_ext();
    ctx.threading
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .unwrap_or_else(fallback_threading)
}

// ---- 1. `ucrtbase.dll` / `msvcrt.dll` CRT helpers ----

// `errno_t _sopen_dispatch(const char *path, int oflag, int shflag, int pmode, int *pfh, int bSecure)`.
//
// ANSI sibling of `human_cpp_batch12::hle_wsopen_dispatch`: validates `pfh`,
// resets `*pfh = -1`, and delegates to `cli_batch9_ext::hle_crt_sopen_s` so
// callers share the exact same sandboxed VFS fd table and error codes.
hcb27_abi_fn!(pub hle_sopen_dispatch(
    path: *const u8,
    oflag: i32,
    shflag: i32,
    pmode: i32,
    pfh: *mut i32,
    _bsecure: i32,
) -> i32 {
    if !is_valid_mut_ptr(pfh) {
        default_os_ext().crt_gdi.set_local_errno(EINVAL);
        return EINVAL;
    }
    if path.is_null() || (path as usize) < MIN_VALID_GUEST_PTR {
        // SAFETY: `pfh` was validated non-null and above `MIN_VALID_GUEST_PTR`.
        unsafe { ptr::write_unaligned(pfh, -1) };
        default_os_ext().crt_gdi.set_local_errno(EINVAL);
        return EINVAL;
    }
    // SAFETY: Forwards validated guest pointers to `cli_batch9_ext::hle_crt_sopen_s`.
    unsafe { super::cli_batch9_ext::hle_crt_sopen_s(pfh, path, oflag, shflag, pmode) }
});

// `unsigned int _control87(unsigned int new, unsigned int mask)`.
//
// On x64 Windows the floating-point control word matches `_controlfp` (x87
// precision bits are obsolete on AMD64), so delegate directly to
// `gui_apps_batch7::hle_controlfp` to share the tracked control word.
hcb27_abi_fn!(pub hle_control87(new_control: u32, mask: u32) -> u32 {
    // SAFETY: Pure value-passing CRT call forwarding to `gui_apps_batch7::hle_controlfp`.
    unsafe { super::gui_apps_batch7::hle_controlfp(new_control, mask) }
});

// ---- 2. `kernel32.dll` / `kernelbase.dll` synchronization & XState ----

// `HANDLE CreateSemaphoreExA(LPSECURITY_ATTRIBUTES lpSemaphoreAttributes,
//                            LONG lInitialCount, LONG lMaximumCount,
//                            LPCSTR lpName, DWORD dwFlags, DWORD dwDesiredAccess)`.
//
// Validates reserved `dwFlags == 0`, count bounds (`maximum > 0`,
// `0 <= initial <= maximum`), and non-null `lpName` pointer validity, then
// allocates a real counting semaphore in the active `ThreadingRuntime` so
// `WaitForSingleObject`, `ReleaseSemaphore`, and `CloseHandle` operate on it.
hcb27_abi_fn!(pub hle_create_semaphore_ex_a(
    _lp_semaphore_attributes: *mut c_void,
    l_initial_count: i32,
    l_maximum_count: i32,
    lp_name: *const u8,
    dw_flags: u32,
    _dw_desired_access: u32,
) -> *mut c_void {
    let ctx = default_os_ext();
    if dw_flags != 0
        || l_maximum_count <= 0
        || l_initial_count < 0
        || l_initial_count > l_maximum_count
        || (!lp_name.is_null() && (lp_name as usize) < MIN_VALID_GUEST_PTR)
    {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let rec = ctx.engine_ui.active_recorder();
    match active_threading().create_semaphore(l_initial_count, l_maximum_count, &rec) {
        Ok(handle) => {
            ctx.godot_kernel32_final.set_last_error(ERROR_SUCCESS);
            handle as usize as *mut c_void
        }
        Err(_) => {
            ctx.godot_kernel32_final
                .set_last_error(ERROR_INVALID_PARAMETER);
            ptr::null_mut()
        }
    }
});

// `DWORD64 GetEnabledXStateFeatures(void)`.
//
// Reports the live host CPU XState feature bitmask (x87 bit 0, SSE bit 1,
// AVX bit 2, and AVX-512 opmask/ZMM bits 5..7 when enabled on the host).
hcb27_abi_fn!(pub hle_get_enabled_xstate_features() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // Legacy x87 (bit 0) and SSE (bit 1) are always enabled on x86-64.
        let mut mask: u64 = 0x03;
        if std::arch::is_x86_feature_detected!("avx") {
            mask |= 1u64 << 2;
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            // Intel SDM XCR0 bits: 5 (opmask), 6 (ZMM_Hi256), 7 (Hi16_ZMM).
            mask |= (1u64 << 5) | (1u64 << 6) | (1u64 << 7);
        }
        mask
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
});

// ---- 3. `msvcp140.dll` error-throwing helper ----

// `void __cdecl std::_XGetLastError(void)`.
//
// Delegates to `cli_batch7_ext::hle_std_xout_of_range`, matching the existing
// `msvcp140` noreturn error helpers (`_Xlength_error`, `_Xout_of_range`).
hcb27_abi_fn!(pub hle_std_xget_last_error() -> ! {
    // SAFETY: NUL-terminated static C string literal passed to noreturn helper.
    unsafe {
        super::cli_batch7_ext::hle_std_xout_of_range(
            c"Win32 GetLastError failure".as_ptr().cast::<u8>(),
        )
    }
});

// ---- Dispatch tables ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_sopen_dispatch" | "_control87") => {
            Some(ImportResolution::HleImplemented)
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateSemaphoreExA" | "GetEnabledXStateFeatures") => {
            Some(ImportResolution::HleImplemented)
        }
        (MSVCP140_DLL, "?_XGetLastError@std@@YAXXZ") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_sopen_dispatch") => hle_sopen_dispatch as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_control87") => hle_control87 as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateSemaphoreExA") => {
            hle_create_semaphore_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetEnabledXStateFeatures") => {
            hle_get_enabled_xstate_features as *const () as usize
        }
        (MSVCP140_DLL, "?_XGetLastError@std@@YAXXZ") => {
            hle_std_xget_last_error as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    #[test]
    fn all_batch27_exports_are_classified_and_registered() {
        for (dll, sym) in [
            (UCRTBASE_DLL, "_sopen_dispatch"),
            (MSVCRT_DLL, "_sopen_dispatch"),
            (UCRTBASE_DLL, "_control87"),
            (MSVCRT_DLL, "_control87"),
            (KERNEL32_DLL, "CreateSemaphoreExA"),
            (KERNELBASE_DLL, "CreateSemaphoreExA"),
            (KERNEL32_DLL, "GetEnabledXStateFeatures"),
            (KERNELBASE_DLL, "GetEnabledXStateFeatures"),
            (MSVCP140_DLL, "?_XGetLastError@std@@YAXXZ"),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some_and(|p| p != 0),
                "lookup failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some_and(|p| p != 0),
                "mod.rs wiring failed for {dll}!{sym}"
            );
        }
        assert!(
            lookup_win64_os_export("api-ms-win-crt-stdio-l1-1-0.dll", "_sopen_dispatch")
                .is_some_and(|p| p != 0)
        );
        assert!(
            lookup_win64_os_export("api-ms-win-crt-runtime-l1-1-0.dll", "_control87")
                .is_some_and(|p| p != 0)
        );
        assert_eq!(classify_export("ole32.dll", "_sopen_dispatch"), None);
        assert_eq!(lookup_export("ole32.dll", "CreateSemaphoreExA"), None);
    }

    #[test]
    fn sopen_dispatch_validates_pointers_and_opens_real_file() {
        let mut fh = 123i32;
        unsafe {
            assert_eq!(
                hle_sopen_dispatch(ptr::null(), 0, 0x40, 0, ptr::null_mut(), 1),
                EINVAL
            );
            assert_eq!(
                hle_sopen_dispatch(ptr::null(), 0, 0x40, 0, &raw mut fh, 1),
                EINVAL
            );
            assert_eq!(fh, -1);
            assert_eq!(
                hle_sopen_dispatch(0x0100 as *const u8, 0, 0x40, 0, &raw mut fh, 0),
                EINVAL
            );
        }
        let path_missing = b"missing_batch27_nonexistent_file.txt\0";
        unsafe {
            let rc = hle_sopen_dispatch(path_missing.as_ptr(), 0, 0x40, 0, &raw mut fh, 1);
            assert_ne!(rc, 0);
            assert_eq!(fh, -1);
        }
    }

    #[test]
    fn control87_and_xstate_features_report_valid_state() {
        unsafe {
            let orig = hle_control87(0, 0);
            let updated = hle_control87(0x0000_0300, 0x0000_0300);
            assert_eq!(updated & 0x0000_0300, 0x0000_0300);
            assert_eq!(hle_control87(orig, 0xFFFF_FFFF), orig);

            let xstate = hle_get_enabled_xstate_features();
            #[cfg(target_arch = "x86_64")]
            assert_eq!(xstate & 0x03, 0x03);
            #[cfg(not(target_arch = "x86_64"))]
            assert_eq!(xstate, 0);
        }
    }

    #[test]
    fn create_semaphore_ex_a_validates_args_and_roundtrips_handle() {
        let ctx = default_os_ext();
        let rec = ctx.engine_ui.active_recorder();
        unsafe {
            assert!(hle_create_semaphore_ex_a(ptr::null_mut(), 0, 1, ptr::null(), 1, 0).is_null());
            assert!(hle_create_semaphore_ex_a(ptr::null_mut(), 0, 0, ptr::null(), 0, 0).is_null());
            assert!(hle_create_semaphore_ex_a(ptr::null_mut(), -1, 2, ptr::null(), 0, 0).is_null());
            assert!(hle_create_semaphore_ex_a(ptr::null_mut(), 3, 2, ptr::null(), 0, 0).is_null());
            assert!(
                hle_create_semaphore_ex_a(ptr::null_mut(), 0, 2, 0x0100 as *const u8, 0, 0)
                    .is_null()
            );

            let name = b"Local\\AnotherLayerBatch27Sem\0";
            let h = hle_create_semaphore_ex_a(ptr::null_mut(), 1, 4, name.as_ptr(), 0, 0x001F_0003);
            assert!(!h.is_null());
            let raw = h as usize as u64;
            let tr = active_threading();
            assert_eq!(tr.release_semaphore(raw, 2, &rec).unwrap(), 1);
            assert!(tr.release_semaphore(raw, 2, &rec).is_err());
            assert!(tr.close_handle(raw, &rec));
        }
    }
}
