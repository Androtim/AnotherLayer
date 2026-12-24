//! Sandboxed pure-Rust Win64 HLE extensions for `wasmtime.exe`, `btm.exe`, and `nu.exe`
//! (`kernel32` volume/topology/process/runtime-function exports, `iphlpapi` TCP table,
//! and `advapi32` security descriptor, ACL, and SID helpers).
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU/Vulkan dependencies.

use super::api_set_ext::parse_guest_sid;
use super::{
    default_os_ext, read_wstr_bounded, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const VOLUME_SEARCH_BASE: usize = 0xC700_0001;

const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_FILENAME_EXCED_RANGE: u32 = 206;
const ERROR_MORE_DATA: u32 = 234;
const ERROR_INVALID_SID: u32 = 1337;
pub(super) const ERROR_INVALID_SECURITY_DESCR: u32 = 1338;
const ERROR_INVALID_ACL: u32 = 1336;
const ERROR_ALLOTTED_SPACE_EXCEEDED: u32 = 1344;
const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

const SE_OWNER_DEFAULTED: u16 = 0x0001;
const SE_GROUP_DEFAULTED: u16 = 0x0002;
pub(super) const SE_DACL_PRESENT: u16 = 0x0004;
const SE_DACL_DEFAULTED: u16 = 0x0008;
pub(super) const SE_SACL_PRESENT: u16 = 0x0010;
const SE_SACL_DEFAULTED: u16 = 0x0020;
pub(super) const SE_SELF_RELATIVE: u16 = 0x8000;
const SD_REVISION: u8 = 1;
const SD_ABS_LEN: usize = 40;
const ACL_HEADER_LEN: usize = 8;

const SANDBOX_VOLUME_GUID: &str = "\\\\?\\Volume{00000000-0000-0000-0000-000000000001}\\";
const SANDBOX_DRIVE_ROOT: &str = "C:\\";

#[cfg(target_arch = "x86_64")]
macro_rules! cli4_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! cli4_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// Stateful sandboxed HLE store for `cli_batch4_ext`.
#[derive(Debug)]
pub struct CliBatch4State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    next_volume_handle: AtomicUsize,
    volume_handles: Mutex<BTreeSet<usize>>,
    dynamic_fn_tables: Mutex<BTreeMap<usize, (u32, u64)>>,
}

impl Default for CliBatch4State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch4State {
    /// Creates an isolated [`CliBatch4State`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            next_volume_handle: AtomicUsize::new(VOLUME_SEARCH_BASE),
            volume_handles: Mutex::new(BTreeSet::new()),
            dynamic_fn_tables: Mutex::new(BTreeMap::new()),
        }
    }

    pub(super) fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub(super) fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    pub(super) fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    pub(super) fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
        }
    }

    #[cfg(test)]
    pub(crate) fn last_error_value(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr_val: *const T) -> bool {
    !ptr_val.is_null() && (ptr_val as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr_val: *mut T) -> bool {
    !ptr_val.is_null() && (ptr_val as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn write_utf16_slice(dst: *mut u16, cap: usize, units: &[u16]) -> bool {
    if !is_valid_guest_mut_ptr(dst) || cap < units.len() {
        return false;
    }
    // SAFETY: Caller verified `dst` is writable and `cap >= units.len()`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len()) };
    true
}

// ---- 1. kernel32 / ntdll Exports ----

cli4_abi_fn!(pub hle_reopen_file(
    _h_original_file: *mut c_void,
    _dw_desired_access: u32,
    _dw_share_mode: u32,
    _dw_flags_and_attributes: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(KERNEL32_DLL, "ReOpenFile", HleCallDisposition::Handled);
    st.set_last_error(ERROR_INVALID_HANDLE);
    INVALID_HANDLE_VAL as *mut c_void
});

cli4_abi_fn!(pub hle_rtl_add_function_table(
    function_table: *const c_void,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "RtlAddFunctionTable",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(function_table) || entry_count == 0 {
        return 0;
    }
    st.dynamic_fn_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(function_table as usize, (entry_count, base_address));
    1
});

cli4_abi_fn!(pub hle_rtl_delete_function_table(function_table: *const c_void) -> u8 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "RtlDeleteFunctionTable",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(function_table) {
        return 0;
    }
    let removed = st
        .dynamic_fn_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(function_table as usize))
        .is_some();
    u8::from(removed)
});

cli4_abi_fn!(pub hle_find_first_volume_w(
    lpsz_volume_name: *mut u16,
    cch_buffer_length: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "FindFirstVolumeW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lpsz_volume_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    }
    let units: Vec<u16> = SANDBOX_VOLUME_GUID
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    if !write_utf16_slice(lpsz_volume_name, cch_buffer_length as usize, &units) {
        st.set_last_error(ERROR_FILENAME_EXCED_RANGE);
        return INVALID_HANDLE_VAL as *mut c_void;
    }
    let h = st.next_volume_handle.fetch_add(1, Ordering::Relaxed);
    st.volume_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    st.set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

cli4_abi_fn!(pub hle_find_next_volume_w(
    h_find_volume: *mut c_void,
    lpsz_volume_name: *mut u16,
    cch_buffer_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "FindNextVolumeW",
        HleCallDisposition::Handled,
    );
    let known = st
        .volume_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(h_find_volume as usize));
    if !known {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lpsz_volume_name) || cch_buffer_length == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_NO_MORE_FILES);
    0
});

cli4_abi_fn!(pub hle_find_volume_close(h_find_volume: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "FindVolumeClose",
        HleCallDisposition::Handled,
    );
    let removed = st
        .volume_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_find_volume as usize));
    if removed {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        0
    }
});

cli4_abi_fn!(pub hle_get_volume_name_for_volume_mount_point_w(
    lpsz_volume_mount_point: *const u16,
    lpsz_volume_name: *mut u16,
    cch_buffer_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetVolumeNameForVolumeMountPointW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated guest UTF-16 string pointer inside `read_wstr_bounded`.
    let Some(mount) = (unsafe { read_wstr_bounded(lpsz_volume_mount_point, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let trimmed = mount.trim();
    if trimmed.is_empty() {
        st.set_last_error(ERROR_PATH_NOT_FOUND);
        return 0;
    }
    let units: Vec<u16> = SANDBOX_VOLUME_GUID
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    if !is_valid_guest_mut_ptr(lpsz_volume_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !write_utf16_slice(lpsz_volume_name, cch_buffer_length as usize, &units) {
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_volume_path_names_for_volume_name_w(
    lpsz_volume_name: *const u16,
    lpsz_volume_path_names: *mut u16,
    cch_buffer_length: u32,
    lpcch_return_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetVolumePathNamesForVolumeNameW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated guest UTF-16 string pointer inside `read_wstr_bounded`.
    let Some(vol) = (unsafe { read_wstr_bounded(lpsz_volume_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if vol.trim().is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let multi_sz: Vec<u16> = SANDBOX_DRIVE_ROOT
        .encode_utf16()
        .chain([0u16, 0u16])
        .collect();
    let needed = multi_sz.len() as u32;
    if is_valid_guest_mut_ptr(lpcch_return_length) {
        // SAFETY: Validated writable `lpcch_return_length`.
        unsafe { ptr::write_unaligned(lpcch_return_length, needed) };
    }
    if lpsz_volume_path_names.is_null() || (cch_buffer_length as usize) < multi_sz.len() {
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    if !write_utf16_slice(lpsz_volume_path_names, cch_buffer_length as usize, &multi_sz) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_volume_path_name_w(
    lpsz_file_name: *const u16,
    lpsz_volume_path_name: *mut u16,
    cch_buffer_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetVolumePathNameW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated guest UTF-16 string pointer inside `read_wstr_bounded`.
    let Some(file_name) = (unsafe { read_wstr_bounded(lpsz_file_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let trimmed = file_name.trim();
    if trimmed.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(stripped) = super::human_cpp_batch19::unwrap_volume_query_path(trimmed) else {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    let root = match stripped.as_bytes() {
        [drive, b':', ..] if drive.is_ascii_alphabetic() => {
            format!("{}:\\", (*drive as char).to_ascii_uppercase())
        }
        _ => SANDBOX_DRIVE_ROOT.to_owned(),
    };
    let units: Vec<u16> = root.encode_utf16().chain(std::iter::once(0)).collect();
    if !is_valid_guest_mut_ptr(lpsz_volume_path_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !write_utf16_slice(lpsz_volume_path_name, cch_buffer_length as usize, &units) {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

/// Shared deterministic sandbox disk geometry writer for `GetDiskFreeSpaceW` / `GetDiskFreeSpaceA`.
///
/// # Safety
/// Non-null output pointers must be valid writable guest pointers.
pub(super) unsafe fn write_disk_free_space_defaults(
    lp_sectors_per_cluster: *mut u32,
    lp_bytes_per_sector: *mut u32,
    lp_number_of_free_clusters: *mut u32,
    lp_total_number_of_clusters: *mut u32,
) {
    // 8 * 512 = 4096 B/cluster; 33_554_432 free = 128 GiB; 67_108_864 total = 256 GiB.
    if is_valid_guest_mut_ptr(lp_sectors_per_cluster) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(lp_sectors_per_cluster, 8) };
    }
    if is_valid_guest_mut_ptr(lp_bytes_per_sector) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(lp_bytes_per_sector, 512) };
    }
    if is_valid_guest_mut_ptr(lp_number_of_free_clusters) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(lp_number_of_free_clusters, 33_554_432) };
    }
    if is_valid_guest_mut_ptr(lp_total_number_of_clusters) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(lp_total_number_of_clusters, 67_108_864) };
    }
}

cli4_abi_fn!(pub hle_get_disk_free_space_w(
    _lp_root_path_name: *const u16,
    lp_sectors_per_cluster: *mut u32,
    lp_bytes_per_sector: *mut u32,
    lp_number_of_free_clusters: *mut u32,
    lp_total_number_of_clusters: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetDiskFreeSpaceW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Helper validates each non-null pointer before writing.
    unsafe {
        write_disk_free_space_defaults(
            lp_sectors_per_cluster,
            lp_bytes_per_sector,
            lp_number_of_free_clusters,
            lp_total_number_of_clusters,
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_priority_class(h_process: *mut c_void) -> u32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetPriorityClass",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    NORMAL_PRIORITY_CLASS
});

cli4_abi_fn!(pub hle_get_compressed_file_size_w(
    lp_file_name: *const u16,
    lp_file_size_high: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetCompressedFileSizeW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated guest UTF-16 string pointer inside `read_wstr_bounded`.
    let Some(path) = (unsafe { read_wstr_bounded(lp_file_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    let resolved = st
        .attached_vfs
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|vfs| vfs.resolve_guest_path(&path).ok())
        .map(|(p, _)| p)
        .or_else(|| default_os_ext().cli_batch2_ext.resolve_host_path(&path).ok());
    let Some(host_path) = resolved else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return u32::MAX;
    };
    let Ok(meta) = fs::metadata(&host_path) else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return u32::MAX;
    };
    let len = meta.len();
    if is_valid_guest_mut_ptr(lp_file_size_high) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(lp_file_size_high, (len >> 32) as u32) };
    }
    st.set_last_error(ERROR_SUCCESS);
    len as u32
});

cli4_abi_fn!(pub hle_get_logical_processor_information(
    buffer: *mut u8,
    returned_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetLogicalProcessorInformation",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(returned_length) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cpus = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, 64);
    // Each SYSTEM_LOGICAL_PROCESSOR_INFORMATION entry on Win64 is 32 bytes:
    //   0x00: ProcessorMask (u64)
    //   0x08: Relationship (u32) + pad (u32)
    //   0x10: Union payload ([u8; 16])
    let entry_size = 32usize;
    let total_entries = cpus + 1; // `cpus` RelationProcessorCore + 1 RelationNumaNode
    let needed = (total_entries * entry_size) as u32;
    // SAFETY: Validated writable pointer.
    let cap = unsafe { ptr::read_unaligned(returned_length) };
    // SAFETY: Validated writable pointer.
    unsafe { ptr::write_unaligned(returned_length, needed) };
    if buffer.is_null() || cap < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `buffer` is valid and `cap >= needed`.
    unsafe {
        ptr::write_bytes(buffer, 0, needed as usize);
        for i in 0..cpus {
            let entry = buffer.add(i * entry_size);
            ptr::write_unaligned(entry.cast::<u64>(), 1u64 << i);
            ptr::write_unaligned(entry.add(8).cast::<u32>(), 0); // RelationProcessorCore
        }
        let numa_mask = if cpus == 64 {
            u64::MAX
        } else {
            (1u64 << cpus) - 1
        };
        let numa_entry = buffer.add(cpus * entry_size);
        ptr::write_unaligned(numa_entry.cast::<u64>(), numa_mask);
        ptr::write_unaligned(numa_entry.add(8).cast::<u32>(), 1); // RelationNumaNode
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_user_preferred_ui_languages(
    _dw_flags: u32,
    pul_num_languages: *mut u32,
    pwsz_languages_buffer: *mut u16,
    pcch_languages_buffer: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetUserPreferredUILanguages",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(pul_num_languages) || !is_valid_guest_mut_ptr(pcch_languages_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let multi_sz: Vec<u16> = "en-US".encode_utf16().chain([0u16, 0u16]).collect();
    let needed = multi_sz.len() as u32;
    // SAFETY: Validated writable pointers.
    let cap = unsafe { ptr::read_unaligned(pcch_languages_buffer) };
    // SAFETY: Validated writable pointers.
    unsafe {
        ptr::write_unaligned(pul_num_languages, 1);
        ptr::write_unaligned(pcch_languages_buffer, needed);
    }
    if pwsz_languages_buffer.is_null() && cap == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !write_utf16_slice(pwsz_languages_buffer, cap as usize, &multi_sz) {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_disconnect_named_pipe(h_named_pipe: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        KERNEL32_DLL,
        "DisconnectNamedPipe",
        HleCallDisposition::Handled,
    );
    if h_named_pipe.is_null() || (h_named_pipe as usize) == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    default_os_ext()
        .godot_kernel32_final
        .notify_pipe_disconnected(h_named_pipe as usize as u64);
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. iphlpapi.dll (1 symbol) ----

cli4_abi_fn!(pub hle_get_tcp_table2(
    tcp_table: *mut u8,
    size_pointer: *mut u32,
    _order: i32,
) -> u32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(IPHLPAPI_DLL, "GetTcpTable2", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(size_pointer) {
        return ERROR_INVALID_PARAMETER;
    }
    // MIB_TCPTABLE2 header (`dwNumEntries: u32` + alignment padding = 8 bytes).
    let needed = 8u32;
    // SAFETY: Validated writable pointer.
    let cap = unsafe { ptr::read_unaligned(size_pointer) };
    if tcp_table.is_null() || cap < needed {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(size_pointer, needed) };
        return ERROR_INSUFFICIENT_BUFFER;
    }
    if !is_valid_guest_mut_ptr(tcp_table) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Validated writable buffer of length `cap >= 8`.
    unsafe {
        ptr::write_bytes(tcp_table, 0, needed as usize);
        ptr::write_unaligned(size_pointer, needed);
    }
    ERROR_SUCCESS
});

// ---- 3. advapi32.dll Security Descriptor / ACL / SID (17 symbols) ----

#[inline]
pub(super) unsafe fn read_sd_control(p_sd: *const u8) -> Option<u16> {
    if !is_valid_guest_ptr(p_sd) {
        return None;
    }
    // SAFETY: Validated readable pointer to at least 20-byte SECURITY_DESCRIPTOR header.
    let rev = unsafe { ptr::read_unaligned(p_sd) };
    if rev != SD_REVISION {
        return None;
    }
    // SAFETY: Control is u16 at offset 2.
    Some(unsafe { ptr::read_unaligned(p_sd.add(2).cast::<u16>()) })
}

#[inline]
pub(super) unsafe fn read_sd_ptr_field(
    p_sd: *const u8,
    ctrl: u16,
    rel_offset_u32: usize,
    abs_offset_usize: usize,
) -> *mut c_void {
    if (ctrl & SE_SELF_RELATIVE) != 0 {
        // SAFETY: Self-relative header is 20 bytes; `rel_offset_u32` is 4, 8, 12, or 16.
        let off = unsafe { ptr::read_unaligned(p_sd.add(rel_offset_u32).cast::<u32>()) };
        if off == 0 {
            ptr::null_mut()
        } else {
            // SAFETY: Offset is relative to `p_sd`.
            unsafe { p_sd.add(off as usize) as *mut c_void }
        }
    } else {
        // SAFETY: Absolute SD is 40 bytes; `abs_offset_usize` is 8, 16, 24, or 32.
        let raw = unsafe { ptr::read_unaligned(p_sd.add(abs_offset_usize).cast::<usize>()) };
        raw as *mut c_void
    }
}

#[inline]
unsafe fn write_sd_abs_field(p_sd: *mut u8, abs_offset_usize: usize, val: *const c_void) {
    // SAFETY: Caller verified `p_sd` is an initialized absolute 40-byte SECURITY_DESCRIPTOR.
    unsafe { ptr::write_unaligned(p_sd.add(abs_offset_usize).cast::<usize>(), val as usize) };
}

#[inline]
unsafe fn update_sd_flag(p_sd: *mut u8, ctrl: u16, mask: u16, set: bool) {
    let next = if set { ctrl | mask } else { ctrl & !mask };
    // SAFETY: Control is u16 at offset 2.
    unsafe { ptr::write_unaligned(p_sd.add(2).cast::<u16>(), next) };
}

#[inline]
pub(super) unsafe fn walk_acl_header(p_acl: *const u8) -> Option<(u8, u16, u16, usize)> {
    if !is_valid_guest_ptr(p_acl) {
        return None;
    }
    // SAFETY: Validated readable 8-byte ACL header.
    let rev = unsafe { ptr::read_unaligned(p_acl) };
    if rev != 2 && rev != 4 {
        return None;
    }
    // SAFETY: AclSize at offset 2, AceCount at offset 4.
    let acl_size = unsafe { ptr::read_unaligned(p_acl.add(2).cast::<u16>()) };
    let ace_count = unsafe { ptr::read_unaligned(p_acl.add(4).cast::<u16>()) };
    if (acl_size as usize) < ACL_HEADER_LEN {
        return None;
    }
    let mut off = ACL_HEADER_LEN;
    for _ in 0..ace_count {
        if off + 4 > acl_size as usize {
            return None;
        }
        // SAFETY: `off + 4 <= acl_size`.
        let ace_sz = unsafe { ptr::read_unaligned(p_acl.add(off + 2).cast::<u16>()) } as usize;
        if ace_sz < 4 || off + ace_sz > acl_size as usize {
            return None;
        }
        off += ace_sz;
    }
    Some((rev, acl_size, ace_count, off))
}

cli4_abi_fn!(pub hle_initialize_security_descriptor(
    p_security_descriptor: *mut u8,
    dw_revision: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "InitializeSecurityDescriptor",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(p_security_descriptor) || dw_revision != u32::from(SD_REVISION) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable 40-byte SECURITY_DESCRIPTOR.
    unsafe {
        ptr::write_bytes(p_security_descriptor, 0, SD_ABS_LEN);
        ptr::write_unaligned(p_security_descriptor, SD_REVISION);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_security_descriptor_control(
    p_security_descriptor: *const u8,
    p_control: *mut u16,
    lpdw_revision: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSecurityDescriptorControl",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if !is_valid_guest_mut_ptr(p_control) || !is_valid_guest_mut_ptr(lpdw_revision) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable output pointers.
    unsafe {
        ptr::write_unaligned(p_control, ctrl);
        ptr::write_unaligned(lpdw_revision, u32::from(SD_REVISION));
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_set_security_descriptor_control(
    p_security_descriptor: *mut u8,
    control_bits_of_interest: u16,
    control_bits_to_set: u16,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SetSecurityDescriptorControl",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    let modifiable_mask: u16 = 0x3F00;
    if (control_bits_of_interest & !modifiable_mask) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let next = (ctrl & !control_bits_of_interest) | (control_bits_to_set & control_bits_of_interest);
    // SAFETY: Validated writable SD header.
    unsafe { ptr::write_unaligned(p_security_descriptor.add(2).cast::<u16>(), next) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_security_descriptor_owner(
    p_security_descriptor: *const u8,
    p_owner: *mut *mut c_void,
    lpb_owner_defaulted: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSecurityDescriptorOwner",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if !is_valid_guest_mut_ptr(p_owner) || !is_valid_guest_mut_ptr(lpb_owner_defaulted) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated SD and output pointers.
    unsafe {
        let owner = read_sd_ptr_field(p_security_descriptor, ctrl, 4, 8);
        ptr::write_unaligned(p_owner, owner);
        ptr::write_unaligned(
            lpb_owner_defaulted,
            i32::from((ctrl & SE_OWNER_DEFAULTED) != 0),
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_set_security_descriptor_owner(
    p_security_descriptor: *mut u8,
    p_owner: *const c_void,
    b_owner_defaulted: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SetSecurityDescriptorOwner",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if (ctrl & SE_SELF_RELATIVE) != 0 {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    }
    if !p_owner.is_null() && unsafe { parse_guest_sid(p_owner) }.is_none() {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    }
    // SAFETY: Validated writable absolute SD.
    unsafe {
        write_sd_abs_field(p_security_descriptor, 8, p_owner);
        update_sd_flag(
            p_security_descriptor,
            ctrl,
            SE_OWNER_DEFAULTED,
            b_owner_defaulted != 0,
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_security_descriptor_group(
    p_security_descriptor: *const u8,
    p_group: *mut *mut c_void,
    lpb_group_defaulted: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSecurityDescriptorGroup",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if !is_valid_guest_mut_ptr(p_group) || !is_valid_guest_mut_ptr(lpb_group_defaulted) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated SD and output pointers.
    unsafe {
        let group = read_sd_ptr_field(p_security_descriptor, ctrl, 8, 16);
        ptr::write_unaligned(p_group, group);
        ptr::write_unaligned(
            lpb_group_defaulted,
            i32::from((ctrl & SE_GROUP_DEFAULTED) != 0),
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_set_security_descriptor_group(
    p_security_descriptor: *mut u8,
    p_group: *const c_void,
    b_group_defaulted: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SetSecurityDescriptorGroup",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if (ctrl & SE_SELF_RELATIVE) != 0 {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    }
    if !p_group.is_null() && unsafe { parse_guest_sid(p_group) }.is_none() {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    }
    // SAFETY: Validated writable absolute SD.
    unsafe {
        write_sd_abs_field(p_security_descriptor, 16, p_group);
        update_sd_flag(
            p_security_descriptor,
            ctrl,
            SE_GROUP_DEFAULTED,
            b_group_defaulted != 0,
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_security_descriptor_dacl(
    p_security_descriptor: *const u8,
    lpb_dacl_present: *mut i32,
    p_dacl: *mut *mut c_void,
    lpb_dacl_defaulted: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSecurityDescriptorDacl",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if !is_valid_guest_mut_ptr(lpb_dacl_present) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let present = (ctrl & SE_DACL_PRESENT) != 0;
    // SAFETY: Validated `lpb_dacl_present`.
    unsafe { ptr::write_unaligned(lpb_dacl_present, i32::from(present)) };
    if present {
        if is_valid_guest_mut_ptr(p_dacl) {
            // SAFETY: Validated SD and output pointer.
            let dacl = unsafe { read_sd_ptr_field(p_security_descriptor, ctrl, 16, 32) };
            // SAFETY: Validated writable output pointer.
            unsafe { ptr::write_unaligned(p_dacl, dacl) };
        }
        if is_valid_guest_mut_ptr(lpb_dacl_defaulted) {
            // SAFETY: Validated writable output pointer.
            unsafe {
                ptr::write_unaligned(
                    lpb_dacl_defaulted,
                    i32::from((ctrl & SE_DACL_DEFAULTED) != 0),
                );
            }
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_set_security_descriptor_dacl(
    p_security_descriptor: *mut u8,
    b_dacl_present: i32,
    p_dacl: *const c_void,
    b_dacl_defaulted: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SetSecurityDescriptorDacl",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if (ctrl & SE_SELF_RELATIVE) != 0 {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    }
    let mut next_ctrl = ctrl & !(SE_DACL_PRESENT | SE_DACL_DEFAULTED);
    let dacl_ptr = if b_dacl_present != 0 {
        if !p_dacl.is_null() && unsafe { walk_acl_header(p_dacl.cast::<u8>()) }.is_none() {
            st.set_last_error(ERROR_INVALID_ACL);
            return 0;
        }
        next_ctrl |= SE_DACL_PRESENT;
        if b_dacl_defaulted != 0 {
            next_ctrl |= SE_DACL_DEFAULTED;
        }
        p_dacl
    } else {
        ptr::null()
    };
    // SAFETY: Validated writable absolute SD.
    unsafe {
        write_sd_abs_field(p_security_descriptor, 32, dacl_ptr);
        ptr::write_unaligned(p_security_descriptor.add(2).cast::<u16>(), next_ctrl);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_security_descriptor_sacl(
    p_security_descriptor: *const u8,
    lpb_sacl_present: *mut i32,
    p_sacl: *mut *mut c_void,
    lpb_sacl_defaulted: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSecurityDescriptorSacl",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if !is_valid_guest_mut_ptr(lpb_sacl_present) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let present = (ctrl & SE_SACL_PRESENT) != 0;
    // SAFETY: Validated `lpb_sacl_present`.
    unsafe { ptr::write_unaligned(lpb_sacl_present, i32::from(present)) };
    if present {
        if is_valid_guest_mut_ptr(p_sacl) {
            // SAFETY: Validated SD and output pointer.
            let sacl = unsafe { read_sd_ptr_field(p_security_descriptor, ctrl, 12, 24) };
            // SAFETY: Validated writable output pointer.
            unsafe { ptr::write_unaligned(p_sacl, sacl) };
        }
        if is_valid_guest_mut_ptr(lpb_sacl_defaulted) {
            // SAFETY: Validated writable output pointer.
            unsafe {
                ptr::write_unaligned(
                    lpb_sacl_defaulted,
                    i32::from((ctrl & SE_SACL_DEFAULTED) != 0),
                );
            }
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_set_security_descriptor_sacl(
    p_security_descriptor: *mut u8,
    b_sacl_present: i32,
    p_sacl: *const c_void,
    b_sacl_defaulted: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "SetSecurityDescriptorSacl",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    if (ctrl & SE_SELF_RELATIVE) != 0 {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    }
    let mut next_ctrl = ctrl & !(SE_SACL_PRESENT | SE_SACL_DEFAULTED);
    let sacl_ptr = if b_sacl_present != 0 {
        if !p_sacl.is_null() && unsafe { walk_acl_header(p_sacl.cast::<u8>()) }.is_none() {
            st.set_last_error(ERROR_INVALID_ACL);
            return 0;
        }
        next_ctrl |= SE_SACL_PRESENT;
        if b_sacl_defaulted != 0 {
            next_ctrl |= SE_SACL_DEFAULTED;
        }
        p_sacl
    } else {
        ptr::null()
    };
    // SAFETY: Validated writable absolute SD.
    unsafe {
        write_sd_abs_field(p_security_descriptor, 24, sacl_ptr);
        ptr::write_unaligned(p_security_descriptor.add(2).cast::<u16>(), next_ctrl);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_initialize_acl(
    p_acl: *mut u8,
    n_acl_length: u32,
    dw_acl_revision: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(ADVAPI32_DLL, "InitializeAcl", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(p_acl) || (dw_acl_revision != 2 && dw_acl_revision != 4) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (n_acl_length as usize) < ACL_HEADER_LEN || n_acl_length > 0xFFFC {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let aligned_len = (n_acl_length as u16) & !3;
    // SAFETY: Validated writable 8-byte ACL header.
    unsafe {
        ptr::write_bytes(p_acl, 0, ACL_HEADER_LEN);
        ptr::write_unaligned(p_acl, dw_acl_revision as u8);
        ptr::write_unaligned(p_acl.add(2).cast::<u16>(), aligned_len);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_acl_information(
    p_acl: *const u8,
    p_acl_information: *mut u8,
    n_acl_information_length: u32,
    dw_acl_information_class: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetAclInformation",
        HleCallDisposition::Handled,
    );
    let Some((rev, acl_size, ace_count, bytes_in_use)) = (unsafe { walk_acl_header(p_acl) }) else {
        st.set_last_error(ERROR_INVALID_ACL);
        return 0;
    };
    if !is_valid_guest_mut_ptr(p_acl_information) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    match dw_acl_information_class {
        1 => {
            if (n_acl_information_length as usize) < 4 {
                st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: Validated 4-byte ACL_REVISION_INFORMATION.
            unsafe { ptr::write_unaligned(p_acl_information.cast::<u32>(), u32::from(rev)) };
        }
        2 => {
            if (n_acl_information_length as usize) < 12 {
                st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            let bytes_free = usize::from(acl_size).saturating_sub(bytes_in_use);
            // SAFETY: Validated 12-byte ACL_SIZE_INFORMATION.
            unsafe {
                ptr::write_unaligned(p_acl_information.cast::<u32>(), u32::from(ace_count));
                ptr::write_unaligned(p_acl_information.add(4).cast::<u32>(), bytes_in_use as u32);
                ptr::write_unaligned(p_acl_information.add(8).cast::<u32>(), bytes_free as u32);
            }
        }
        _ => {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_add_ace(
    p_acl: *mut u8,
    dw_ace_revision: u32,
    dw_starting_ace_index: u32,
    p_ace_list: *const u8,
    n_ace_list_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(ADVAPI32_DLL, "AddAce", HleCallDisposition::Handled);
    let Some((rev, acl_size, ace_count, bytes_in_use)) =
        (unsafe { walk_acl_header(p_acl.cast_const()) })
    else {
        st.set_last_error(ERROR_INVALID_ACL);
        return 0;
    };
    if !is_valid_guest_ptr(p_ace_list) || (dw_ace_revision != 2 && dw_ace_revision != 4) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if dw_ace_revision as u8 > rev {
        // SAFETY: Promote ACL revision when adding revision-4 ACEs.
        unsafe { ptr::write_unaligned(p_acl, dw_ace_revision as u8) };
    }
    let add_len = n_ace_list_length as usize;
    let mut added_count: u16 = 0;
    let mut scan = 0usize;
    while scan < add_len {
        if scan + 4 > add_len {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `scan + 4 <= add_len`.
        let ace_sz = unsafe { ptr::read_unaligned(p_ace_list.add(scan + 2).cast::<u16>()) } as usize;
        if ace_sz < 4 || scan + ace_sz > add_len {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        scan += ace_sz;
        added_count = added_count.saturating_add(1);
    }
    if bytes_in_use + add_len > usize::from(acl_size) {
        st.set_last_error(ERROR_ALLOTTED_SPACE_EXCEEDED);
        return 0;
    }
    let insert_idx = (dw_starting_ace_index as usize).min(usize::from(ace_count));
    let mut insert_off = ACL_HEADER_LEN;
    for _ in 0..insert_idx {
        // SAFETY: `walk_acl_header` verified all existing ACE boundaries.
        let ace_sz = unsafe { ptr::read_unaligned(p_acl.add(insert_off + 2).cast::<u16>()) } as usize;
        insert_off += ace_sz;
    }
    let tail_len = bytes_in_use.saturating_sub(insert_off);
    // SAFETY: All offsets are within `acl_size` and non-overlapping after `ptr::copy`.
    unsafe {
        if tail_len > 0 {
            ptr::copy(
                p_acl.add(insert_off),
                p_acl.add(insert_off + add_len),
                tail_len,
            );
        }
        if add_len > 0 {
            ptr::copy_nonoverlapping(p_ace_list, p_acl.add(insert_off), add_len);
        }
        ptr::write_unaligned(p_acl.add(4).cast::<u16>(), ace_count.saturating_add(added_count));
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_ace(
    p_acl: *const u8,
    dw_ace_index: u32,
    p_ace: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(ADVAPI32_DLL, "GetAce", HleCallDisposition::Handled);
    let Some((_, _, ace_count, _)) = (unsafe { walk_acl_header(p_acl) }) else {
        st.set_last_error(ERROR_INVALID_ACL);
        return 0;
    };
    if !is_valid_guest_mut_ptr(p_ace) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if dw_ace_index >= u32::from(ace_count) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut off = ACL_HEADER_LEN;
    for _ in 0..dw_ace_index {
        // SAFETY: `walk_acl_header` verified all existing ACE boundaries.
        let ace_sz = unsafe { ptr::read_unaligned(p_acl.add(off + 2).cast::<u16>()) } as usize;
        off += ace_sz;
    }
    // SAFETY: Validated `p_ace` and ACE offset within ACL.
    unsafe { ptr::write_unaligned(p_ace, p_acl.add(off) as *mut c_void) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli4_abi_fn!(pub hle_get_sid_length_required(n_sub_authority_count: u8) -> u32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSidLengthRequired",
        HleCallDisposition::Handled,
    );
    8 + 4 * u32::from(n_sub_authority_count)
});

cli4_abi_fn!(pub hle_convert_sid_to_string_sid_w(
    sid: *const c_void,
    string_sid: *mut *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch4_ext;
    st.record_call(
        ADVAPI32_DLL,
        "ConvertSidToStringSidW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(string_sid) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some((auth, subs)) = (unsafe { parse_guest_sid(sid) }) else {
        st.set_last_error(ERROR_INVALID_SID);
        return 0;
    };
    let auth_val = u64::from_be_bytes([0, 0, auth[0], auth[1], auth[2], auth[3], auth[4], auth[5]]);
    let mut text = if auth_val <= u64::from(u32::MAX) {
        format!("S-1-{auth_val}")
    } else {
        format!("S-1-0x{auth_val:x}")
    };
    for sub in subs {
        text.push('-');
        text.push_str(&sub.to_string());
    }
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = units.len() * 2;
    let buf = default_os_ext()
        .cli_batch_ext
        .alloc_local_zeroed(byte_len)
        .cast::<u16>();
    if buf.is_null() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `buf` has `byte_len` allocated bytes.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        ptr::write_unaligned(string_sid, buf);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- Classification & Export Lookup ----

/// Classifies Win64 OS imports implemented by `cli_batch4_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "ReOpenFile"
            | "RtlAddFunctionTable"
            | "RtlDeleteFunctionTable"
            | "FindFirstVolumeW"
            | "FindNextVolumeW"
            | "FindVolumeClose"
            | "GetVolumeNameForVolumeMountPointW"
            | "GetVolumePathNamesForVolumeNameW"
            | "GetVolumePathNameW"
            | "GetDiskFreeSpaceW"
            | "GetPriorityClass"
            | "GetCompressedFileSizeW"
            | "GetLogicalProcessorInformation"
            | "GetUserPreferredUILanguages"
            | "DisconnectNamedPipe",
        )
        | (NTDLL_DLL, "RtlAddFunctionTable" | "RtlDeleteFunctionTable")
        | (IPHLPAPI_DLL, "GetTcpTable2")
        | (
            ADVAPI32_DLL,
            "InitializeSecurityDescriptor"
            | "GetSecurityDescriptorControl"
            | "SetSecurityDescriptorControl"
            | "GetSecurityDescriptorOwner"
            | "SetSecurityDescriptorOwner"
            | "GetSecurityDescriptorGroup"
            | "SetSecurityDescriptorGroup"
            | "GetSecurityDescriptorDacl"
            | "SetSecurityDescriptorDacl"
            | "GetSecurityDescriptorSacl"
            | "SetSecurityDescriptorSacl"
            | "InitializeAcl"
            | "GetAclInformation"
            | "AddAce"
            | "GetAce"
            | "GetSidLengthRequired"
            | "ConvertSidToStringSidW",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "ReOpenFile") => hle_reopen_file as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL | NTDLL_DLL, "RtlAddFunctionTable") => {
            hle_rtl_add_function_table as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL | NTDLL_DLL, "RtlDeleteFunctionTable") => {
            hle_rtl_delete_function_table as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FindFirstVolumeW") => {
            hle_find_first_volume_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FindNextVolumeW") => {
            hle_find_next_volume_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FindVolumeClose") => {
            hle_find_volume_close as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVolumeNameForVolumeMountPointW") => {
            hle_get_volume_name_for_volume_mount_point_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVolumePathNamesForVolumeNameW") => {
            hle_get_volume_path_names_for_volume_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVolumePathNameW") => {
            hle_get_volume_path_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDiskFreeSpaceW") => {
            hle_get_disk_free_space_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetPriorityClass") => {
            hle_get_priority_class as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCompressedFileSizeW") => {
            hle_get_compressed_file_size_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLogicalProcessorInformation") => {
            hle_get_logical_processor_information as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetUserPreferredUILanguages") => {
            hle_get_user_preferred_ui_languages as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DisconnectNamedPipe") => {
            hle_disconnect_named_pipe as *const () as usize
        }

        (IPHLPAPI_DLL, "GetTcpTable2") => hle_get_tcp_table2 as *const () as usize,

        (ADVAPI32_DLL, "InitializeSecurityDescriptor") => {
            hle_initialize_security_descriptor as *const () as usize
        }
        (ADVAPI32_DLL, "GetSecurityDescriptorControl") => {
            hle_get_security_descriptor_control as *const () as usize
        }
        (ADVAPI32_DLL, "SetSecurityDescriptorControl") => {
            hle_set_security_descriptor_control as *const () as usize
        }
        (ADVAPI32_DLL, "GetSecurityDescriptorOwner") => {
            hle_get_security_descriptor_owner as *const () as usize
        }
        (ADVAPI32_DLL, "SetSecurityDescriptorOwner") => {
            hle_set_security_descriptor_owner as *const () as usize
        }
        (ADVAPI32_DLL, "GetSecurityDescriptorGroup") => {
            hle_get_security_descriptor_group as *const () as usize
        }
        (ADVAPI32_DLL, "SetSecurityDescriptorGroup") => {
            hle_set_security_descriptor_group as *const () as usize
        }
        (ADVAPI32_DLL, "GetSecurityDescriptorDacl") => {
            hle_get_security_descriptor_dacl as *const () as usize
        }
        (ADVAPI32_DLL, "SetSecurityDescriptorDacl") => {
            hle_set_security_descriptor_dacl as *const () as usize
        }
        (ADVAPI32_DLL, "GetSecurityDescriptorSacl") => {
            hle_get_security_descriptor_sacl as *const () as usize
        }
        (ADVAPI32_DLL, "SetSecurityDescriptorSacl") => {
            hle_set_security_descriptor_sacl as *const () as usize
        }
        (ADVAPI32_DLL, "InitializeAcl") => hle_initialize_acl as *const () as usize,
        (ADVAPI32_DLL, "GetAclInformation") => hle_get_acl_information as *const () as usize,
        (ADVAPI32_DLL, "AddAce") => hle_add_ace as *const () as usize,
        (ADVAPI32_DLL, "GetAce") => hle_get_ace as *const () as usize,
        (ADVAPI32_DLL, "GetSidLengthRequired") => hle_get_sid_length_required as *const () as usize,
        (ADVAPI32_DLL, "ConvertSidToStringSidW") => {
            hle_convert_sid_to_string_sid_w as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::api_set_ext::{build_sid_bytes, synthetic_user_sid};
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch4_all_exports_classify_and_resolve() {
        let pairs = [
            ("kernel32.dll", "ReOpenFile"),
            ("kernel32.dll", "RtlAddFunctionTable"),
            ("kernel32.dll", "RtlDeleteFunctionTable"),
            ("kernel32.dll", "FindFirstVolumeW"),
            ("kernel32.dll", "FindNextVolumeW"),
            ("kernel32.dll", "FindVolumeClose"),
            ("kernel32.dll", "GetVolumeNameForVolumeMountPointW"),
            ("kernel32.dll", "GetVolumePathNamesForVolumeNameW"),
            ("kernel32.dll", "GetVolumePathNameW"),
            ("kernel32.dll", "GetDiskFreeSpaceW"),
            ("kernel32.dll", "GetPriorityClass"),
            ("kernel32.dll", "GetCompressedFileSizeW"),
            ("kernel32.dll", "GetLogicalProcessorInformation"),
            ("kernel32.dll", "GetUserPreferredUILanguages"),
            ("kernel32.dll", "DisconnectNamedPipe"),
            ("iphlpapi.dll", "GetTcpTable2"),
            ("advapi32.dll", "InitializeSecurityDescriptor"),
            ("advapi32.dll", "GetSecurityDescriptorControl"),
            ("advapi32.dll", "SetSecurityDescriptorControl"),
            ("advapi32.dll", "GetSecurityDescriptorOwner"),
            ("advapi32.dll", "SetSecurityDescriptorOwner"),
            ("advapi32.dll", "GetSecurityDescriptorGroup"),
            ("advapi32.dll", "SetSecurityDescriptorGroup"),
            ("advapi32.dll", "GetSecurityDescriptorDacl"),
            ("advapi32.dll", "SetSecurityDescriptorDacl"),
            ("advapi32.dll", "GetSecurityDescriptorSacl"),
            ("advapi32.dll", "SetSecurityDescriptorSacl"),
            ("advapi32.dll", "InitializeAcl"),
            ("advapi32.dll", "GetAclInformation"),
            ("advapi32.dll", "AddAce"),
            ("advapi32.dll", "GetAce"),
            ("advapi32.dll", "GetSidLengthRequired"),
            ("advapi32.dll", "ConvertSidToStringSidW"),
        ];
        for (dll, sym) in pairs {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn cli_batch4_volumes_disk_topology_ui_and_tcp_table_work() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        unsafe {
            let mut vol_buf = [0u16; 64];
            let h = hle_find_first_volume_w(vol_buf.as_mut_ptr(), vol_buf.len() as u32);
            assert_ne!(h as usize, INVALID_HANDLE_VAL);
            let vol =
                String::from_utf16_lossy(&vol_buf[..vol_buf.iter().position(|&c| c == 0).unwrap()]);
            assert_eq!(vol, SANDBOX_VOLUME_GUID);
            assert_eq!(
                hle_find_next_volume_w(h, vol_buf.as_mut_ptr(), vol_buf.len() as u32),
                0
            );
            assert_eq!(hle_find_volume_close(h), 1);

            let mp = wide_z("C:\\");
            let mut vol2 = [0u16; 64];
            assert_eq!(
                hle_get_volume_name_for_volume_mount_point_w(
                    mp.as_ptr(),
                    vol2.as_mut_ptr(),
                    vol2.len() as u32
                ),
                1
            );
            let mut paths = [0u16; 16];
            let mut ret_len = 0u32;
            assert_eq!(
                hle_get_volume_path_names_for_volume_name_w(
                    vol2.as_ptr(),
                    paths.as_mut_ptr(),
                    paths.len() as u32,
                    &mut ret_len
                ),
                1
            );
            assert_eq!(ret_len, 5);

            let fpath = wide_z("D:\\work\\wasm.wat");
            let mut vp = [0u16; 16];
            assert_eq!(
                hle_get_volume_path_name_w(fpath.as_ptr(), vp.as_mut_ptr(), vp.len() as u32),
                1
            );
            assert_eq!(String::from_utf16_lossy(&vp[..3]), "D:\\");

            let (mut spc, mut bps, mut fc, mut tc) = (0u32, 0u32, 0u32, 0u32);
            assert_eq!(
                hle_get_disk_free_space_w(ptr::null(), &mut spc, &mut bps, &mut fc, &mut tc),
                1
            );
            assert_eq!((spc, bps), (8, 512));
            assert!(tc > fc && fc > 0);
            assert_eq!(
                hle_get_priority_class(usize::MAX as *mut c_void),
                NORMAL_PRIORITY_CLASS
            );

            let mut lpi_len = 0u32;
            assert_eq!(
                hle_get_logical_processor_information(ptr::null_mut(), &mut lpi_len),
                0
            );
            assert!(lpi_len >= 64);
            let mut lpi_buf = vec![0u8; lpi_len as usize];
            assert_eq!(
                hle_get_logical_processor_information(lpi_buf.as_mut_ptr(), &mut lpi_len),
                1
            );

            let mut num_langs = 0u32;
            let mut lang_cch = 0u32;
            assert_eq!(
                hle_get_user_preferred_ui_languages(
                    0,
                    &mut num_langs,
                    ptr::null_mut(),
                    &mut lang_cch
                ),
                1
            );
            assert_eq!((num_langs, lang_cch), (1, 7));
            let mut lang_buf = [0u16; 16];
            assert_eq!(
                hle_get_user_preferred_ui_languages(
                    0,
                    &mut num_langs,
                    lang_buf.as_mut_ptr(),
                    &mut lang_cch
                ),
                1
            );
            assert_eq!(String::from_utf16_lossy(&lang_buf[..5]), "en-US");

            let mut tcp_sz = 0u32;
            assert_eq!(
                hle_get_tcp_table2(ptr::null_mut(), &mut tcp_sz, 1),
                ERROR_INSUFFICIENT_BUFFER
            );
            let mut tcp_buf = vec![0u8; tcp_sz as usize];
            assert_eq!(
                hle_get_tcp_table2(tcp_buf.as_mut_ptr(), &mut tcp_sz, 1),
                ERROR_SUCCESS
            );
            assert_eq!(u32::from_le_bytes(tcp_buf[0..4].try_into().unwrap()), 0);
        }
    }

    #[test]
    fn cli_batch4_security_descriptor_acl_and_sid_round_trip() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        unsafe {
            let mut sd = [0u8; SD_ABS_LEN];
            assert_eq!(hle_initialize_security_descriptor(sd.as_mut_ptr(), 1), 1);

            let sid = synthetic_user_sid();
            assert_eq!(hle_get_sid_length_required(2), 16);
            assert_eq!(
                hle_set_security_descriptor_owner(sd.as_mut_ptr(), sid.as_ptr().cast(), 1),
                1
            );
            let group_sid = build_sid_bytes([0, 0, 0, 0, 0, 5], &[32, 545]);
            assert_eq!(
                hle_set_security_descriptor_group(sd.as_mut_ptr(), group_sid.as_ptr().cast(), 0),
                1
            );

            let mut acl = [0u8; 64];
            assert_eq!(hle_initialize_acl(acl.as_mut_ptr(), 64, 2), 1);
            let mut ace = [0u8; 24];
            ace[0] = 0; // ACCESS_ALLOWED_ACE_TYPE
            ace[1] = 0;
            ace[2..4].copy_from_slice(&20u16.to_le_bytes());
            ace[4..8].copy_from_slice(&0x001F_01FFu32.to_le_bytes());
            ace[8..20].copy_from_slice(&sid[..12]);
            assert_eq!(
                hle_add_ace(acl.as_mut_ptr(), 2, u32::MAX, ace.as_ptr(), 20),
                1
            );
            let mut size_info = [0u32; 3];
            assert_eq!(
                hle_get_acl_information(acl.as_ptr(), size_info.as_mut_ptr().cast::<u8>(), 12, 2),
                1
            );
            assert_eq!(size_info, [1, 28, 36]);

            let mut ace_out: *mut c_void = ptr::null_mut();
            assert_eq!(hle_get_ace(acl.as_ptr(), 0, &mut ace_out), 1);
            assert_eq!(ace_out as usize, acl.as_ptr() as usize + 8);

            assert_eq!(
                hle_set_security_descriptor_dacl(sd.as_mut_ptr(), 1, acl.as_ptr().cast(), 0),
                1
            );

            let (mut ctrl, mut rev) = (0u16, 0u32);
            assert_eq!(
                hle_get_security_descriptor_control(sd.as_ptr(), &mut ctrl, &mut rev),
                1
            );
            assert_eq!(rev, 1);
            assert_ne!(ctrl & SE_DACL_PRESENT, 0);
            assert_eq!(
                hle_set_security_descriptor_control(sd.as_mut_ptr(), 0x1000, 0x1000),
                1
            );

            let (mut out_owner, mut owner_def) = (ptr::null_mut(), 0);
            assert_eq!(
                hle_get_security_descriptor_owner(sd.as_ptr(), &mut out_owner, &mut owner_def),
                1
            );
            assert_eq!(out_owner as usize, sid.as_ptr() as usize);
            assert_eq!(owner_def, 1);

            let (mut dacl_present, mut out_dacl, mut dacl_def) = (0, ptr::null_mut(), 1);
            assert_eq!(
                hle_get_security_descriptor_dacl(
                    sd.as_ptr(),
                    &mut dacl_present,
                    &mut out_dacl,
                    &mut dacl_def
                ),
                1
            );
            assert_eq!((dacl_present, dacl_def), (1, 0));
            assert_eq!(out_dacl as usize, acl.as_ptr() as usize);

            // A concurrent CLI reset would free the string before we finish reading it.
            let _guard = crate::win64_os_ext::cli_batch_ext::TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut str_sid: *mut u16 = ptr::null_mut();
            assert_eq!(
                hle_convert_sid_to_string_sid_w(sid.as_ptr().cast(), &mut str_sid),
                1
            );
            assert!(!str_sid.is_null());
            let mut len = 0usize;
            while *str_sid.add(len) != 0 {
                len += 1;
            }
            let s = String::from_utf16_lossy(std::slice::from_raw_parts(str_sid, len));
            assert!(s.starts_with("S-1-5-21-"), "got {s}");
        }
    }
}
