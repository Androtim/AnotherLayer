//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch52`) for Entry #931
//! (M12 Batch 52 real human-written Win64 app compatibility verification on Linux):
//! - `google/sentencepiece` `v0.2.3` (`Apache-2.0`, Google C++ subword tokenizer suite:
//!   `spm_train.exe`, `spm_encode.exe`, `spm_decode.exe`, `spm_eval.exe`,
//!   `spm_export_vocab.exe`, `spm_normalize.exe`)
//! - `grafana/alloy` `v1.23.0` (`Apache-2.0`, Go OpenTelemetry Collector distribution:
//!   `alloy-windows-amd64.exe`, surfacing `pdh.dll` performance counter lookup APIs
//!   from `opentelemetry-collector-contrib/pkg/winperfcounters`)
//! - Plus out-of-the-box verified PE64 suites: `spiffe/spire` `v1.17.0` (`Apache-2.0`,
//!   `spire-server.exe` + `spire-agent.exe`), `dapr/cli` `v1.19.1` (`Apache-2.0`,
//!   `dapr.exe`), `openziti/zrok` `v2.0.13` (`Apache-2.0`, `zrok2.exe`), and
//!   `openziti/ziti` `v2.0.9` (`Apache-2.0`, `ziti.exe`).
//!
//! Exports implemented here (9 unique exports across 2 DLLs, zero duplicates with
//! earlier batches):
//! - `vcomp140.dll` (3):
//!   - `_vcomp_master_begin`, `_vcomp_master_end`, `omp_get_dynamic`
//! - `pdh.dll` (6):
//!   - `PdhValidatePathW`, `PdhCollectQueryDataWithTime`, `PdhGetCounterTimeBase`,
//!     `PdhGetCounterInfoW`, `PdhGetRawCounterValue`, `PdhGetRawCounterArrayW`
//!
//! Zero external crates, pure Rust `std` only. Zero host filesystem, registry, or
//! process escapes.
// Spec: https://learn.microsoft.com/en-us/cpp/parallel/openmp/reference/openmp-functions
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhvalidatepathw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhcollectquerydatawithtime
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetcountertimebase
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetcounterinfow
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetrawcountervalue
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetrawcounterarrayw

use std::ffi::c_void;
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::resolver::ImportResolution;

const VCOMP140_DLL: &str = "vcomp140.dll";
const PDH_DLL: &str = "pdh.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_PDH_PATH_WCHARS: usize = 1024;

// Windows SDK `pdhmsg.h` status codes.
const PDH_ERROR_SUCCESS: i32 = 0;
const PDH_MORE_DATA: i32 = 0x8000_07D2u32 as i32;
const PDH_INVALID_ARGUMENT: i32 = 0xC000_0BBBu32 as i32;
const PDH_INVALID_HANDLE: i32 = 0xC000_0BBCu32 as i32;
const PDH_CSTATUS_BAD_COUNTERNAME: i32 = 0xC000_0BC0u32 as i32;

// Windows SDK `winperf.h` / `pdh.h` constants.
const PERF_COUNTER_RAWCOUNT: u32 = 0x0001_0000;
const PDH_CVERSION_WIN50: u32 = 0x0000_0050;
const PDH_TIME_BASE_100NS: i64 = 10_000_000;
const FILETIME_UNIX_EPOCH_TICKS: i64 = 116_444_736_000_000_000;

// `sizeof(PDH_COUNTER_INFO_W)` on Win64 (`pdh.h`):
// 0x00 dwLength, 0x04 dwType, 0x08 CVersion, 0x0C CStatus,
// 0x10 lScale, 0x14 lDefaultScale, 0x18 dwUserData, 0x20 dwQueryUserData,
// 0x28 szFullPath, 0x30 DataItemPath (48 bytes), 0x60 szExplainText,
// 0x68 DataBuffer[1] (4 bytes + 4 bytes tail padding) = 0x70 (112 bytes).
const PDH_COUNTER_INFO_W_SIZE: usize = 0x70;
const PDH_COUNTER_INFO_DW_LENGTH_OFF: usize = 0x00;
const PDH_COUNTER_INFO_DW_TYPE_OFF: usize = 0x04;
const PDH_COUNTER_INFO_CVERSION_OFF: usize = 0x08;
const PDH_COUNTER_INFO_CSTATUS_OFF: usize = 0x0C;
const PDH_COUNTER_INFO_SZ_FULL_PATH_OFF: usize = 0x28;
const PDH_COUNTER_INFO_SZ_MACHINE_OFF: usize = 0x30;
const PDH_COUNTER_INFO_SZ_OBJECT_OFF: usize = 0x38;
const PDH_COUNTER_INFO_SZ_INSTANCE_OFF: usize = 0x40;
const PDH_COUNTER_INFO_SZ_PARENT_OFF: usize = 0x48;
const PDH_COUNTER_INFO_SZ_COUNTER_OFF: usize = 0x58;
const PDH_COUNTER_INFO_SZ_EXPLAIN_OFF: usize = 0x60;
const PDH_COUNTER_INFO_DATA_BUFFER_OFF: usize = 0x68;

// `sizeof(PDH_RAW_COUNTER)` on Win64 (`pdh.h`):
// 0x00 CStatus (u32 + 4 pad), 0x08 TimeStamp (FILETIME),
// 0x10 FirstValue (i64), 0x18 SecondValue (i64), 0x20 MultiCount (u32 + 4 pad).
const PDH_RAW_COUNTER_SIZE: usize = 0x28;
const PDH_RAW_COUNTER_TIMESTAMP_OFF: usize = 0x08;
const PDH_RAW_COUNTER_MULTI_COUNT_OFF: usize = 0x20;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb52_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb52_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) $(-> $ret)? $body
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

#[inline]
fn current_filetime_100ns() -> i64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = (dur.as_secs() as i64)
        .saturating_mul(10_000_000)
        .saturating_add((dur.subsec_nanos() / 100) as i64);
    FILETIME_UNIX_EPOCH_TICKS.saturating_add(ticks)
}

unsafe fn read_utf16_bounded(ptr: *const u16, max_chars: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for idx in 0..max_chars {
        let ch = ptr::read_unaligned(ptr.add(idx));
        if ch == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(ch);
    }
    Some(String::from_utf16_lossy(&units))
}

// ---- 1. `vcomp140.dll` OpenMP helpers (single-threaded team model matching batches 6 & 24) ----

// Enters an OpenMP `#pragma omp master` region.
// Returns `1` on the master thread (thread 0 in AnotherLayer's single-threaded team).
hcb52_abi_fn!(pub hle_vcomp_master_begin() -> i32 {
    1
});

// Exits an OpenMP `#pragma omp master` region paired with `_vcomp_master_begin`.
hcb52_abi_fn!(pub hle_vcomp_master_end() -> () {});

// Reports whether dynamic adjustment of OpenMP team threads is enabled (`0` = disabled).
hcb52_abi_fn!(pub hle_omp_get_dynamic() -> i32 {
    0
});

// ---- 2. `pdh.dll` Performance Data Helper extensions ----

hcb52_abi_fn!(pub hle_pdh_validate_path_w(sz_full_path_buffer: *const u16) -> i32 {
    let Some(path) = read_utf16_bounded(sz_full_path_buffer, MAX_PDH_PATH_WCHARS) else {
        return PDH_INVALID_ARGUMENT;
    };
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return PDH_INVALID_ARGUMENT;
    }
    if !trimmed.contains('\\') || trimmed.ends_with('\\') {
        return PDH_CSTATUS_BAD_COUNTERNAME;
    }
    PDH_ERROR_SUCCESS
});

hcb52_abi_fn!(pub hle_pdh_collect_query_data_with_time(
    h_query: *mut c_void,
    pll_time_stamp: *mut i64,
) -> i32 {
    if h_query.is_null() {
        return PDH_INVALID_HANDLE;
    }
    if !is_valid_mut_ptr(pll_time_stamp) {
        return PDH_INVALID_ARGUMENT;
    }
    ptr::write_unaligned(pll_time_stamp, current_filetime_100ns());
    PDH_ERROR_SUCCESS
});

hcb52_abi_fn!(pub hle_pdh_get_counter_time_base(
    h_counter: *mut c_void,
    p_time_base: *mut i64,
) -> i32 {
    if h_counter.is_null() {
        return PDH_INVALID_HANDLE;
    }
    if !is_valid_mut_ptr(p_time_base) {
        return PDH_INVALID_ARGUMENT;
    }
    ptr::write_unaligned(p_time_base, PDH_TIME_BASE_100NS);
    PDH_ERROR_SUCCESS
});

hcb52_abi_fn!(pub hle_pdh_get_counter_info_w(
    h_counter: *mut c_void,
    _b_retrieve_explain_text: i32,
    pdw_buffer_size: *mut u32,
    lp_buffer: *mut c_void,
) -> i32 {
    if h_counter.is_null() {
        return PDH_INVALID_HANDLE;
    }
    if !is_valid_mut_ptr(pdw_buffer_size) {
        return PDH_INVALID_ARGUMENT;
    }
    let avail = ptr::read_unaligned(pdw_buffer_size) as usize;
    if !is_valid_mut_ptr(lp_buffer) || avail < PDH_COUNTER_INFO_W_SIZE {
        ptr::write_unaligned(pdw_buffer_size, PDH_COUNTER_INFO_W_SIZE as u32);
        return PDH_MORE_DATA;
    }

    let base = lp_buffer.cast::<u8>();
    ptr::write_bytes(base, 0, PDH_COUNTER_INFO_W_SIZE);
    let empty_wstr = base.add(PDH_COUNTER_INFO_DATA_BUFFER_OFF).cast::<u16>();

    ptr::write_unaligned(
        base.add(PDH_COUNTER_INFO_DW_LENGTH_OFF).cast::<u32>(),
        PDH_COUNTER_INFO_W_SIZE as u32,
    );
    ptr::write_unaligned(
        base.add(PDH_COUNTER_INFO_DW_TYPE_OFF).cast::<u32>(),
        PERF_COUNTER_RAWCOUNT,
    );
    ptr::write_unaligned(
        base.add(PDH_COUNTER_INFO_CVERSION_OFF).cast::<u32>(),
        PDH_CVERSION_WIN50,
    );
    ptr::write_unaligned(base.add(PDH_COUNTER_INFO_CSTATUS_OFF).cast::<u32>(), 0);

    for off in [
        PDH_COUNTER_INFO_SZ_FULL_PATH_OFF,
        PDH_COUNTER_INFO_SZ_MACHINE_OFF,
        PDH_COUNTER_INFO_SZ_OBJECT_OFF,
        PDH_COUNTER_INFO_SZ_INSTANCE_OFF,
        PDH_COUNTER_INFO_SZ_PARENT_OFF,
        PDH_COUNTER_INFO_SZ_COUNTER_OFF,
        PDH_COUNTER_INFO_SZ_EXPLAIN_OFF,
    ] {
        ptr::write_unaligned(base.add(off).cast::<*mut u16>(), empty_wstr);
    }

    ptr::write_unaligned(pdw_buffer_size, PDH_COUNTER_INFO_W_SIZE as u32);
    PDH_ERROR_SUCCESS
});

hcb52_abi_fn!(pub hle_pdh_get_raw_counter_value(
    h_counter: *mut c_void,
    lpdw_type: *mut u32,
    p_value: *mut c_void,
) -> i32 {
    if h_counter.is_null() {
        return PDH_INVALID_HANDLE;
    }
    if !is_valid_mut_ptr(p_value) {
        return PDH_INVALID_ARGUMENT;
    }
    if is_valid_mut_ptr(lpdw_type) {
        ptr::write_unaligned(lpdw_type, PERF_COUNTER_RAWCOUNT);
    }
    let base = p_value.cast::<u8>();
    ptr::write_bytes(base, 0, PDH_RAW_COUNTER_SIZE);
    ptr::write_unaligned(
        base.add(PDH_RAW_COUNTER_TIMESTAMP_OFF).cast::<i64>(),
        current_filetime_100ns(),
    );
    ptr::write_unaligned(base.add(PDH_RAW_COUNTER_MULTI_COUNT_OFF).cast::<u32>(), 1);
    PDH_ERROR_SUCCESS
});

hcb52_abi_fn!(pub hle_pdh_get_raw_counter_array_w(
    h_counter: *mut c_void,
    lpdw_buffer_size: *mut u32,
    lpdw_item_count: *mut u32,
    _item_buffer: *mut c_void,
) -> i32 {
    if h_counter.is_null() {
        return PDH_INVALID_HANDLE;
    }
    if !is_valid_mut_ptr(lpdw_buffer_size) || !is_valid_mut_ptr(lpdw_item_count) {
        return PDH_INVALID_ARGUMENT;
    }
    ptr::write_unaligned(lpdw_buffer_size, 0);
    ptr::write_unaligned(lpdw_item_count, 0);
    PDH_ERROR_SUCCESS
});

/// Resolves a `human_cpp_batch52` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (VCOMP140_DLL, "_vcomp_master_begin") => hle_vcomp_master_begin as *const () as usize,
        (VCOMP140_DLL, "_vcomp_master_end") => hle_vcomp_master_end as *const () as usize,
        (VCOMP140_DLL, "omp_get_dynamic") => hle_omp_get_dynamic as *const () as usize,
        (PDH_DLL, "PdhValidatePathW") => hle_pdh_validate_path_w as *const () as usize,
        (PDH_DLL, "PdhCollectQueryDataWithTime") => {
            hle_pdh_collect_query_data_with_time as *const () as usize
        }
        (PDH_DLL, "PdhGetCounterTimeBase") => hle_pdh_get_counter_time_base as *const () as usize,
        (PDH_DLL, "PdhGetCounterInfoW") => hle_pdh_get_counter_info_w as *const () as usize,
        (PDH_DLL, "PdhGetRawCounterValue") => hle_pdh_get_raw_counter_value as *const () as usize,
        (PDH_DLL, "PdhGetRawCounterArrayW") => {
            hle_pdh_get_raw_counter_array_w as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch52` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch52_exports_resolve_cleanly() {
        let expected = [
            (VCOMP140_DLL, "_vcomp_master_begin"),
            (VCOMP140_DLL, "_vcomp_master_end"),
            (VCOMP140_DLL, "omp_get_dynamic"),
            (PDH_DLL, "PdhValidatePathW"),
            (PDH_DLL, "PdhCollectQueryDataWithTime"),
            (PDH_DLL, "PdhGetCounterTimeBase"),
            (PDH_DLL, "PdhGetCounterInfoW"),
            (PDH_DLL, "PdhGetRawCounterValue"),
            (PDH_DLL, "PdhGetRawCounterArrayW"),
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
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export wiring for {dll}!{sym}"
            );
        }
        assert_eq!(classify_export("kernel32.dll", "PdhValidatePathW"), None);
    }

    #[test]
    fn batch52_vcomp_and_pdh_contracts() {
        let fake_handle = 0xC600_0001usize as *mut c_void;
        let valid_path: Vec<u16> = "\\Processor(_Total)\\% Processor Time\0"
            .encode_utf16()
            .collect();
        let bad_path: Vec<u16> = "Processor\0".encode_utf16().collect();
        let empty_path: Vec<u16> = "\0".encode_utf16().collect();

        unsafe {
            assert_eq!(hle_vcomp_master_begin(), 1);
            hle_vcomp_master_end();
            assert_eq!(hle_omp_get_dynamic(), 0);

            assert_eq!(
                hle_pdh_validate_path_w(valid_path.as_ptr()),
                PDH_ERROR_SUCCESS
            );
            assert_eq!(
                hle_pdh_validate_path_w(bad_path.as_ptr()),
                PDH_CSTATUS_BAD_COUNTERNAME
            );
            assert_eq!(
                hle_pdh_validate_path_w(empty_path.as_ptr()),
                PDH_INVALID_ARGUMENT
            );
            assert_eq!(hle_pdh_validate_path_w(ptr::null()), PDH_INVALID_ARGUMENT);

            let mut ts = 0i64;
            assert_eq!(
                hle_pdh_collect_query_data_with_time(ptr::null_mut(), &mut ts),
                PDH_INVALID_HANDLE
            );
            assert_eq!(
                hle_pdh_collect_query_data_with_time(fake_handle, &mut ts),
                PDH_ERROR_SUCCESS
            );
            assert!(ts > FILETIME_UNIX_EPOCH_TICKS);

            let mut tb = 0i64;
            assert_eq!(
                hle_pdh_get_counter_time_base(fake_handle, &mut tb),
                PDH_ERROR_SUCCESS
            );
            assert_eq!(tb, PDH_TIME_BASE_100NS);

            let mut sz = 0u32;
            assert_eq!(
                hle_pdh_get_counter_info_w(fake_handle, 0, &mut sz, ptr::null_mut()),
                PDH_MORE_DATA
            );
            assert_eq!(sz as usize, PDH_COUNTER_INFO_W_SIZE);

            let mut info_buf = [0xAAu8; PDH_COUNTER_INFO_W_SIZE];
            assert_eq!(
                hle_pdh_get_counter_info_w(fake_handle, 1, &mut sz, info_buf.as_mut_ptr().cast(),),
                PDH_ERROR_SUCCESS
            );
            assert_eq!(
                u32::from_le_bytes(info_buf[0..4].try_into().unwrap()) as usize,
                PDH_COUNTER_INFO_W_SIZE
            );
            assert_eq!(
                u32::from_le_bytes(info_buf[4..8].try_into().unwrap()),
                PERF_COUNTER_RAWCOUNT
            );
            assert_eq!(
                u32::from_le_bytes(info_buf[8..12].try_into().unwrap()),
                PDH_CVERSION_WIN50
            );
            let full_path_ptr = ptr::read_unaligned(
                info_buf
                    .as_ptr()
                    .add(PDH_COUNTER_INFO_SZ_FULL_PATH_OFF)
                    .cast::<*const u16>(),
            );
            assert_eq!(ptr::read_unaligned(full_path_ptr), 0u16);

            let mut raw_type = 0u32;
            let mut raw_buf = [0xFFu8; PDH_RAW_COUNTER_SIZE];
            assert_eq!(
                hle_pdh_get_raw_counter_value(
                    fake_handle,
                    &mut raw_type,
                    raw_buf.as_mut_ptr().cast(),
                ),
                PDH_ERROR_SUCCESS
            );
            assert_eq!(raw_type, PERF_COUNTER_RAWCOUNT);
            let raw_ts = i64::from_le_bytes(
                raw_buf[PDH_RAW_COUNTER_TIMESTAMP_OFF..PDH_RAW_COUNTER_TIMESTAMP_OFF + 8]
                    .try_into()
                    .unwrap(),
            );
            assert!(raw_ts > FILETIME_UNIX_EPOCH_TICKS);
            assert_eq!(
                u32::from_le_bytes(
                    raw_buf[PDH_RAW_COUNTER_MULTI_COUNT_OFF..PDH_RAW_COUNTER_MULTI_COUNT_OFF + 4]
                        .try_into()
                        .unwrap()
                ),
                1
            );

            let mut arr_bytes = 99u32;
            let mut arr_count = 7u32;
            assert_eq!(
                hle_pdh_get_raw_counter_array_w(
                    fake_handle,
                    &mut arr_bytes,
                    &mut arr_count,
                    ptr::null_mut(),
                ),
                PDH_ERROR_SUCCESS
            );
            assert_eq!(arr_bytes, 0);
            assert_eq!(arr_count, 0);
        }
    }
}
