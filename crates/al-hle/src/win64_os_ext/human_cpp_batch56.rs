//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch56`) for Entry #944
//! (M12 Batch 56 real human-written Win64 app compatibility verification on Linux):
//! - `lightgbm-org/LightGBM` (`microsoft/LightGBM`) `v4.7.0` (`MIT`, Microsoft C++
//!   MSVC gradient boosting library `lightgbm.exe` and `lib_lightgbm.dll`): unlocked
//!   both binaries from 1 unresolved OpenMP export (`VCOMP140.DLL!_vcomp_reduction_i8`)
//!   to `264/264` and `256/256` (`unresolved=0`).
//! - `uxlfoundation/oneDNN` `v3.15` (`Apache-2.0`, Intel oneAPI Deep Neural Network
//!   MSVC C++ library `dnnl.dll`): unlocked from `262/264` to `264/264` (`unresolved=0`)
//!   via `VCOMP140.DLL!omp_in_parallel` and `VCOMP140.DLL!omp_set_num_threads`.
//! - `apache/arrow` `apache-arrow-27.0.0` (`Apache-2.0`, C++ MSVC ODBC driver
//!   `arrow_flight_sql_odbc.dll`): resolved the remaining 2 `msvcp140_atomic_wait.dll`
//!   exports (`__std_tzdb_get_sys_info` and `__std_tzdb_delete_sys_info`), moving that
//!   DLL import group from `6/8` to `8/8` (`unresolved=0`).
//! - `thanos-io/thanos` `v0.42.5` (`Apache-2.0`, Go `thanos.exe`): unlocked from
//!   `panic: Failed to find GetProcessImageFileNameA procedure in psapi.dll` by
//!   exposing `psapi.dll!GetProcessImageFileNameA` delegating directly to the existing
//!   `gui_apps_batch12::hle_k32_get_process_image_file_name_a`.
//! - Plus out-of-the-box verified PE64 apps: `google/or-tools` `v9.15` (`Apache-2.0`,
//!   MSVC2022 C++ suite including `sat_runner.exe`, `solve.exe`, `highs.exe`, `scip.exe`,
//!   `fzn-cp-sat.exe`, `vector_bin_packing.exe`, `protoc.exe`, and companion DLLs),
//!   `catboost/catboost` `v1.2.10` (`Apache-2.0`, C++ `catboost-windows-x86_64-1.2.10.exe`
//!   and `catboostmodel-windows-x86_64-1.2.10.dll`), `usememos/memos` `26.11.3` (`MIT`,
//!   Go `memos.exe`), `pocket-id/pocket-id` `v3.6.0` (`BSD-2-Clause`, Go
//!   `pocket-id_windows_amd64.exe`), and `binwiederhier/ntfy` `v2.41.0` (`Apache-2.0`,
//!   Go `ntfy.exe`).
//!
//! Exports implemented here (6 unique exports across 3 DLLs, zero duplicates with
//! earlier batches, zero external crates, zero host escapes):
//! - `vcomp140.dll` (3): `_vcomp_reduction_i8`, `omp_in_parallel`, `omp_set_num_threads`
//! - `msvcp140_atomic_wait.dll` (2): `__std_tzdb_get_sys_info`, `__std_tzdb_delete_sys_info`
//! - `psapi.dll` (1): `GetProcessImageFileNameA` (delegates to
//!   `gui_apps_batch12::hle_k32_get_process_image_file_name_a`, unlocking `thanos.exe`)
// Spec: https://learn.microsoft.com/en-us/cpp/parallel/openmp/reference/omp-in-parallel
// Spec: https://learn.microsoft.com/en-us/cpp/parallel/openmp/reference/omp-set-num-threads
// Spec: https://github.com/microsoft/STL/blob/main/stl/inc/__msvc_tzdb.hpp

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI64, Ordering};

use crate::resolver::ImportResolution;

const VCOMP140_DLL: &str = "vcomp140.dll";
const MSVCP140_ATOMIC_WAIT_DLL: &str = "msvcp140_atomic_wait.dll";
const PSAPI_DLL: &str = "psapi.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_TZ_NAME_BYTES: usize = 128;

// Matching `microsoft/STL` `__std_tzdb_error` enum values.
const TZDB_ERR_SUCCESS: u32 = 0;
const TZDB_ERR_ICU_ERROR: u32 = 2;

const UTC_ABBREV: &[u8] = b"UTC\0";

// Broad valid range in epoch milliseconds (roughly -271821 to +275760).
const EPOCH_MILLI_MIN: f64 = -8.64e15;
const EPOCH_MILLI_MAX: f64 = 8.64e15;

// MSVC x64 `__std_tzdb_sys_info` layout (40 bytes):
// +0x00: __std_tzdb_error _Err (i32/u32)
// +0x04: padding (4 bytes)
// +0x08: double _Begin
// +0x10: double _End
// +0x18: int32_t _Offset (seconds east of UTC)
// +0x1C: int32_t _Save (DST offset in minutes)
// +0x20: const char* _Abbrev
#[repr(C)]
struct StdTzdbSysInfo {
    err: u32,
    _pad: u32,
    begin: f64,
    end: f64,
    offset: i32,
    save: i32,
    abbrev: *const u8,
}

unsafe impl Sync for StdTzdbSysInfo {}

static STATIC_UTC_SYS_INFO: StdTzdbSysInfo = StdTzdbSysInfo {
    err: TZDB_ERR_SUCCESS,
    _pad: 0,
    begin: EPOCH_MILLI_MIN,
    end: EPOCH_MILLI_MAX,
    offset: 0,
    save: 0,
    abbrev: UTC_ABBREV.as_ptr(),
};

static STATIC_ERR_SYS_INFO: StdTzdbSysInfo = StdTzdbSysInfo {
    err: TZDB_ERR_ICU_ERROR,
    _pad: 0,
    begin: 0.0,
    end: 0.0,
    offset: 0,
    save: 0,
    abbrev: UTC_ABBREV.as_ptr(),
};

const SYM_VCOMP_REDUCTION_I8: &str = "_vcomp_reduction_i8";
const SYM_OMP_IN_PARALLEL: &str = "omp_in_parallel";
const SYM_OMP_SET_NUM_THREADS: &str = "omp_set_num_threads";
const SYM_STD_TZDB_GET_SYS_INFO: &str = "__std_tzdb_get_sys_info";
const SYM_STD_TZDB_DELETE_SYS_INFO: &str = "__std_tzdb_delete_sys_info";
const SYM_GET_PROCESS_IMAGE_FILE_NAME_A: &str = "GetProcessImageFileNameA";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb56_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb56_abi_fn {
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

// Applies a 64-bit signed integer OpenMP reduction atomically to `*dest`.
// Matches the MSVC OpenMP operator encoding used in `human_cpp_batch6::hle_vcomp_reduction_r8`
// and `human_cpp_batch24::hle_vcomp_reduction_i4` (`0x40..` add, `0x50..` mul, `0x60..` sub,
// `0x70..` bit-and, `0x80..` bit-or, `0x90..` bit-xor, `0xA0..` logical-and, `0xB0..` logical-or)
// as well as ASCII operator tags (`+`, `*`, `-`, `&`, `|`, `^`).
hcb56_abi_fn!(pub hle_vcomp_reduction_i8(op: u32, dest: *mut i64, val: i64) -> () {
    if !is_valid_mut_ptr(dest) {
        return;
    }
    let atom = &*(dest.cast::<AtomicI64>());
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let next = match op & 0xFF {
            0x2A | 0x50 | 0x58 => cur.wrapping_mul(val),
            0x2D | 0x60 | 0x68 => cur.wrapping_sub(val),
            0x26 | 0x70 | 0x78 => cur & val,
            0x7C | 0x80 | 0x88 => cur | val,
            0x5E | 0x90 | 0x98 => cur ^ val,
            0xA0 | 0xA8 => i64::from(cur != 0 && val != 0),
            0xB0 | 0xB8 => i64::from(cur != 0 || val != 0),
            _ => cur.wrapping_add(val),
        };
        match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
});

// `int omp_in_parallel(void)`
// Single-threaded team model matching `human_cpp_batch6` and `human_cpp_batch24`:
// returns `0` (not executing inside a nested parallel team).
hcb56_abi_fn!(pub hle_omp_in_parallel() -> i32 {
    0
});

// `void omp_set_num_threads(int num_threads)`
// Delegates directly to `human_cpp_batch6::hle_vcomp_set_num_threads` so both symbols
// share the exact same `OMP_REQUESTED_THREADS` slot.
hcb56_abi_fn!(pub hle_omp_set_num_threads(num_threads: i32) -> () {
    super::human_cpp_batch6::hle_vcomp_set_num_threads(num_threads);
});

// `__std_tzdb_sys_info* __stdcall __std_tzdb_get_sys_info(const char* tz, size_t tz_len, double sys)`
// Matches `human_cpp_batch35::hle_std_tzdb_get_time_zones` by exposing the sandboxed UTC zone.
// Returns `_Success` UTC info for UTC/GMT/Z names and `_Icu_error` for unknown or invalid names.
hcb56_abi_fn!(pub hle_std_tzdb_get_sys_info(
    tz: *const u8,
    tz_len: usize,
    _sys_epoch_milli: f64,
) -> *mut c_void {
    if !is_valid_ptr(tz) || tz_len == 0 || tz_len > MAX_TZ_NAME_BYTES {
        return (&raw const STATIC_ERR_SYS_INFO).cast_mut().cast::<c_void>();
    }
    let slice = ptr::slice_from_raw_parts(tz, tz_len);
    let bytes = &*slice;
    let is_utc = bytes.eq_ignore_ascii_case(b"UTC")
        || bytes.eq_ignore_ascii_case(b"Etc/UTC")
        || bytes.eq_ignore_ascii_case(b"GMT")
        || bytes.eq_ignore_ascii_case(b"Etc/GMT")
        || bytes.eq_ignore_ascii_case(b"Z")
        || bytes.eq_ignore_ascii_case(b"Universal");
    if is_utc {
        (&raw const STATIC_UTC_SYS_INFO).cast_mut().cast::<c_void>()
    } else {
        (&raw const STATIC_ERR_SYS_INFO).cast_mut().cast::<c_void>()
    }
});

// `void __stdcall __std_tzdb_delete_sys_info(__std_tzdb_sys_info* info)`
// No-op matching the static UTC/error records returned by `hle_std_tzdb_get_sys_info`.
hcb56_abi_fn!(pub hle_std_tzdb_delete_sys_info(_info: *mut c_void) -> () {});

/// Resolves a `human_cpp_batch56` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (VCOMP140_DLL, SYM_VCOMP_REDUCTION_I8) => hle_vcomp_reduction_i8 as *const () as usize,
        (VCOMP140_DLL, SYM_OMP_IN_PARALLEL) => hle_omp_in_parallel as *const () as usize,
        (VCOMP140_DLL, SYM_OMP_SET_NUM_THREADS) => hle_omp_set_num_threads as *const () as usize,
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_GET_SYS_INFO) => {
            hle_std_tzdb_get_sys_info as *const () as usize
        }
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_DELETE_SYS_INFO) => {
            hle_std_tzdb_delete_sys_info as *const () as usize
        }
        (PSAPI_DLL, SYM_GET_PROCESS_IMAGE_FILE_NAME_A) => {
            super::gui_apps_batch12::hle_k32_get_process_image_file_name_a as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch56` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (VCOMP140_DLL, SYM_VCOMP_REDUCTION_I8),
        (VCOMP140_DLL, SYM_OMP_IN_PARALLEL),
        (VCOMP140_DLL, SYM_OMP_SET_NUM_THREADS),
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_GET_SYS_INFO),
        (MSVCP140_ATOMIC_WAIT_DLL, SYM_STD_TZDB_DELETE_SYS_INFO),
        (PSAPI_DLL, SYM_GET_PROCESS_IMAGE_FILE_NAME_A),
    ];

    #[test]
    fn batch56_exports_resolve_cleanly() {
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
        assert_eq!(classify_export("kernel32.dll", SYM_OMP_IN_PARALLEL), None);
        assert_eq!(
            classify_export(VCOMP140_DLL, SYM_STD_TZDB_GET_SYS_INFO),
            None
        );
    }

    #[test]
    fn batch56_vcomp_and_tzdb_contracts() {
        unsafe {
            assert_eq!(hle_omp_in_parallel(), 0);
            hle_omp_set_num_threads(4);
            hle_omp_set_num_threads(0);

            // Null destination pointer is safely ignored.
            hle_vcomp_reduction_i8(0x48, ptr::null_mut(), 7);

            let mut acc: i64 = 10;
            hle_vcomp_reduction_i8(0x48, &mut acc, 5);
            assert_eq!(acc, 15);
            hle_vcomp_reduction_i8(0x68, &mut acc, 3);
            assert_eq!(acc, 12);
            hle_vcomp_reduction_i8(0x58, &mut acc, 4);
            assert_eq!(acc, 48);
            hle_vcomp_reduction_i8(0x78, &mut acc, 0x30);
            assert_eq!(acc, 0x30);
            hle_vcomp_reduction_i8(0x88, &mut acc, 0x05);
            assert_eq!(acc, 0x35);
            hle_vcomp_reduction_i8(0x98, &mut acc, 0x0F);
            assert_eq!(acc, 0x3A);
            hle_vcomp_reduction_i8(0xA8, &mut acc, 0);
            assert_eq!(acc, 0);
            hle_vcomp_reduction_i8(0xB8, &mut acc, 1);
            assert_eq!(acc, 1);

            let utc = b"UTC";
            let info_ptr =
                hle_std_tzdb_get_sys_info(utc.as_ptr(), utc.len(), 0.0).cast::<StdTzdbSysInfo>();
            assert!(!info_ptr.is_null());
            let info = &*info_ptr;
            assert_eq!(info.err, TZDB_ERR_SUCCESS);
            assert_eq!(info.offset, 0);
            assert_eq!(info.save, 0);
            assert!(!info.abbrev.is_null());
            assert_eq!(
                ptr::slice_from_raw_parts(info.abbrev, 3).as_ref(),
                Some(b"UTC".as_slice())
            );
            hle_std_tzdb_delete_sys_info(info_ptr.cast::<c_void>());

            let etc_utc = b"Etc/UTC";
            let info2 = &*hle_std_tzdb_get_sys_info(etc_utc.as_ptr(), etc_utc.len(), 1234.0)
                .cast::<StdTzdbSysInfo>();
            assert_eq!(info2.err, TZDB_ERR_SUCCESS);

            let bad = b"Mars/Olympus_Mons";
            let err_info =
                &*hle_std_tzdb_get_sys_info(bad.as_ptr(), bad.len(), 0.0).cast::<StdTzdbSysInfo>();
            assert_eq!(err_info.err, TZDB_ERR_ICU_ERROR);
            let null_err =
                &*hle_std_tzdb_get_sys_info(ptr::null(), 3, 0.0).cast::<StdTzdbSysInfo>();
            assert_eq!(null_err.err, TZDB_ERR_ICU_ERROR);
            hle_std_tzdb_delete_sys_info(ptr::null_mut());
        }
    }
}
