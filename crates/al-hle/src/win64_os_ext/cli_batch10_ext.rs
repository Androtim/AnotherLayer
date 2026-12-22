//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch10_ext`):
//! closes missing Win64 exports for `pixi.exe`, `mise.exe`, `tldr.exe`,
//! `glow.exe`, `gum.exe`, and `fx.exe` across `advapi32`, `propsys`,
//! `kernel32`, and `ntdll`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! environment leaks, and zero GPU dependencies.

use super::uv_ext::{CredentialW, UnicodeString};
use super::{
    default_os_ext, read_wstr_bounded, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_POINTER, NTSTATUS_INVALID_PARAMETER, NTSTATUS_SUCCESS, S_OK,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const PROPSYS_DLL: &str = "propsys.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_NOT_FOUND: u32 = 1168;
const APPMODEL_ERROR_NO_PACKAGE: i32 = 15_700;
const CRED_ENUMERATE_ALL_CREDENTIALS: u32 = 0x0000_0001;
const VT_VECTOR_LPWSTR: u16 = 0x101F;
const STATUS_OBJECT_NAME_INVALID: i32 = 0xC000_0033u32 as i32;

macro_rules! cli10_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch10_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch10_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch10_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
        /// Win64 ABI HLE export entrypoint (`cli_batch10_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[derive(Debug)]
struct OwnedRtlAlloc {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: Tracked allocations are owned exclusively by `CliBatch10State` under a `Mutex`
// and freed by `RtlFreeUnicodeString` or when the state resets/drops.
unsafe impl Send for OwnedRtlAlloc {}

/// Win32 `THREADENTRY32` (`tlhelp32.h`, 28 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadEntry32 {
    pub dw_size: u32,
    pub cnt_usage: u32,
    pub th32_thread_id: u32,
    pub th32_owner_process_id: u32,
    pub tp_base_pri: i32,
    pub tp_delta_pri: i32,
    pub dw_flags: u32,
}

const _: () = assert!(size_of::<ThreadEntry32>() == 28);

/// Win64 `RTL_RELATIVE_NAME_U` (`ntrtl.h`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RtlRelativeNameU {
    pub relative_name: UnicodeString,
    pub containing_directory: *mut c_void,
    pub cur_dir_ref: *mut c_void,
}

const _: () = assert!(size_of::<RtlRelativeNameU>() == 32);

/// Thread-safe sandboxed state for `cli_batch10_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch10State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    rtl_unicode_allocs: Mutex<BTreeMap<usize, OwnedRtlAlloc>>,
}

impl Default for CliBatch10State {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CliBatch10State {
    fn drop(&mut self) {
        self.clear_rtl_allocs();
    }
}

impl CliBatch10State {
    /// Creates an isolated `CliBatch10State`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            rtl_unicode_allocs: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`] for sandboxed path resolution.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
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

    fn clear_rtl_allocs(&self) {
        let mut guard = self
            .rtl_unicode_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (_, alloc_item) in std::mem::take(&mut *guard) {
            // SAFETY: Allocated with `alloc_zeroed(alloc_item.layout)` in this state.
            unsafe { dealloc(alloc_item.ptr, alloc_item.layout) };
        }
    }

    /// Resets transient allocations and error state.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
        self.clear_rtl_allocs();
    }

    /// Returns the most recent Win32 error recorded by this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Number of currently live `RtlDosPathNameToNtPathName_U_WithStatus` allocations.
    #[must_use]
    pub fn live_rtl_alloc_count(&self) -> usize {
        self.rtl_unicode_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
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

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

// ---- 1. advapi32.dll ----

cli10_abi_fn!(pub hle_cred_enumerate_w(
    filter: *const u16,
    flags: u32,
    count: *mut u32,
    credentials: *mut *mut *mut CredentialW,
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch10_ext;
    st.record_call(ADVAPI32_DLL, "CredEnumerateW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(count) || !is_valid_guest_mut_ptr(credentials) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Output pointers were validated writable above.
    unsafe {
        ptr::write_unaligned(count, 0);
        ptr::write_unaligned(credentials, ptr::null_mut());
    }
    if (flags & !CRED_ENUMERATE_ALL_CREDENTIALS) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let enum_all = (flags & CRED_ENUMERATE_ALL_CREDENTIALS) != 0;
    if enum_all && !filter.is_null() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let filter_str = if filter.is_null() {
        None
    } else {
        let Some(s) = (unsafe { read_wstr_bounded(filter, 4096) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        Some(s)
    };
    match os.uv_ext.enumerate_credentials_raw(filter_str.as_deref()) {
        Ok(Some((ptr_table, n))) => {
            // SAFETY: Output pointers were validated writable above.
            unsafe {
                ptr::write_unaligned(count, n);
                ptr::write_unaligned(credentials, ptr_table);
            }
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        Ok(None) => {
            st.set_last_error(ERROR_NOT_FOUND);
            0
        }
        Err(err) => {
            st.set_last_error(err);
            0
        }
    }
});

// ---- 2. propsys.dll ----

cli10_abi_fn!(pub hle_init_prop_variant_from_string_as_vector(
    psz: *const u16,
    ppropvar: *mut [u64; 3],
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch10_ext;
    st.record_call(
        PROPSYS_DLL,
        "InitPropVariantFromStringAsVector",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ppropvar) {
        return E_POINTER;
    }
    // SAFETY: `ppropvar` is validated writable for 24 bytes (`[u64; 3]`).
    unsafe { ptr::write_unaligned(ppropvar, [0u64; 3]) };

    let parts: Vec<String> = if psz.is_null() {
        Vec::new()
    } else {
        let Some(raw_str) = (unsafe { read_wstr_bounded(psz, 65_536) }) else {
            return super::E_INVALIDARG;
        };
        if raw_str.trim().is_empty() {
            Vec::new()
        } else {
            raw_str
                .split(';')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect()
        }
    };

    let c_elems = parts.len() as u32;
    let p_elems: *mut *mut u16 = if parts.is_empty() {
        ptr::null_mut()
    } else {
        let table_bytes = parts.len() * size_of::<*mut u16>();
        let arr = os.com.task_mem_alloc(table_bytes, None).cast::<*mut u16>();
        if arr.is_null() {
            return super::E_OUTOFMEMORY;
        }
        for (idx, part) in parts.iter().enumerate() {
            let s_ptr = os.com.alloc_wide_string(part, None);
            if s_ptr.is_null() {
                for j in 0..idx {
                    // SAFETY: `arr.add(j)` was initialized above.
                    let prev = unsafe { ptr::read_unaligned(arr.add(j)) };
                    os.com.task_mem_free(prev.cast(), None);
                }
                os.com.task_mem_free(arr.cast(), None);
                return super::E_OUTOFMEMORY;
            }
            // SAFETY: `arr` has space for `parts.len()` `*mut u16` elements.
            unsafe { ptr::write_unaligned(arr.add(idx), s_ptr) };
        }
        arr
    };

    let mut raw_pv = [0u64; 3];
    raw_pv[0] = u64::from(VT_VECTOR_LPWSTR);
    raw_pv[1] = u64::from(c_elems);
    raw_pv[2] = p_elems as usize as u64;
    // SAFETY: `ppropvar` was validated writable for 24 bytes above.
    unsafe { ptr::write_unaligned(ppropvar, raw_pv) };
    S_OK
});

// ---- 3. kernel32.dll ----

cli10_abi_fn!(pub hle_get_current_package_full_name(
    package_full_name_length: *mut u32,
    _package_full_name: *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch10_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetCurrentPackageFullName",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(package_full_name_length) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    APPMODEL_ERROR_NO_PACKAGE
});

cli10_abi_fn!(pub hle_thread32_first(
    h_snapshot: *mut c_void,
    lpte: *mut ThreadEntry32,
) -> i32 {
    let st = &default_os_ext().cli_batch10_ext;
    st.record_call(KERNEL32_DLL, "Thread32First", HleCallDisposition::Handled);
    if h_snapshot.is_null() || h_snapshot == (-1isize as usize as *mut c_void) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lpte) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lpte` was validated writable for `ThreadEntry32`.
    let dw_size = unsafe { ptr::read_unaligned(&raw const (*lpte).dw_size) };
    if (dw_size as usize) < size_of::<ThreadEntry32>() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let entry = ThreadEntry32 {
        dw_size,
        cnt_usage: 1,
        th32_thread_id: 1,
        th32_owner_process_id: 1,
        tp_base_pri: 8,
        tp_delta_pri: 0,
        dw_flags: 0,
    };
    // SAFETY: `lpte` was validated writable above.
    unsafe { ptr::write_unaligned(lpte, entry) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli10_abi_fn!(pub hle_thread32_next(
    _h_snapshot: *mut c_void,
    _lpte: *mut ThreadEntry32,
) -> i32 {
    let st = &default_os_ext().cli_batch10_ext;
    st.record_call(KERNEL32_DLL, "Thread32Next", HleCallDisposition::Handled);
    st.set_last_error(ERROR_NO_MORE_FILES);
    0
});

// ---- 4. ntdll.dll ----

fn dos_to_nt_path(dos_path: &str, vfs: Option<&VfsRouter>) -> String {
    let normalized = dos_path.replace('/', "\\");
    if normalized.starts_with(r"\??\") {
        return normalized;
    }
    if let Some(rest) = normalized
        .strip_prefix(r"\\?\")
        .or_else(|| normalized.strip_prefix(r"\\.\"))
    {
        if let Some(unc) = rest
            .strip_prefix("UNC\\")
            .or_else(|| rest.strip_prefix("unc\\"))
        {
            return format!(r"\??\UNC\{unc}");
        }
        return format!(r"\??\{rest}");
    }
    if let Some(unc) = normalized.strip_prefix(r"\\") {
        return format!(r"\??\UNC\{unc}");
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return format!(r"\??\{normalized}");
    }
    if let Some(router) = vfs {
        if let Some(cwd) = router.guest_cwd() {
            let full = super::ucrt_cli_ext::normalize_win_or_posix_fullpath(&cwd, &normalized);
            if !full.starts_with(r"\??\") {
                return format!(r"\??\{full}");
            }
            return full;
        }
    }
    let trimmed = normalized.trim_start_matches('\\');
    format!(r"\??\C:\{trimmed}")
}

cli10_abi_fn!(pub hle_rtl_dos_path_name_to_nt_path_name_u_with_status(
    dos_file_name: *const u16,
    nt_file_name: *mut UnicodeString,
    file_part: *mut *mut u16,
    relative_name: *mut RtlRelativeNameU,
) -> i32 {
    let st = &default_os_ext().cli_batch10_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlDosPathNameToNtPathName_U_WithStatus",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(dos_file_name) || !is_valid_guest_mut_ptr(nt_file_name) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if !file_part.is_null() && !is_valid_guest_mut_ptr(file_part) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if !relative_name.is_null() && !is_valid_guest_mut_ptr(relative_name) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(dos) = (unsafe { read_wstr_bounded(dos_file_name, 32_768) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    if dos.is_empty() {
        return STATUS_OBJECT_NAME_INVALID;
    }

    let vfs = st.vfs();
    let nt_path = dos_to_nt_path(&dos, vfs.as_deref());
    let units: Vec<u16> = nt_path.encode_utf16().collect();
    let Some(byte_len_no_nul) = units.len().checked_mul(2) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    if byte_len_no_nul + 2 > usize::from(u16::MAX) {
        return STATUS_OBJECT_NAME_INVALID;
    }
    let Ok(layout) = Layout::from_size_align(byte_len_no_nul + 2, 2) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    // SAFETY: Non-zero size and power-of-two alignment.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let buf_u16 = raw.cast::<u16>();
    // SAFETY: `buf_u16` has space for `units.len() + 1` u16 elements (zero-initialized NUL).
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buf_u16, units.len());
    }
    st.rtl_unicode_allocs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(raw as usize, OwnedRtlAlloc { ptr: raw, layout });

    // SAFETY: `nt_file_name` was validated writable above.
    unsafe {
        ptr::write_unaligned(
            nt_file_name,
            UnicodeString {
                length: byte_len_no_nul as u16,
                maximum_length: (byte_len_no_nul + 2) as u16,
                buffer: buf_u16,
            },
        );
    }

    if !file_part.is_null() {
        let part_ptr = match units.iter().rposition(|&c| c == u16::from(b'\\')) {
            Some(sep_idx) if sep_idx + 1 < units.len() => unsafe { buf_u16.add(sep_idx + 1) },
            _ => ptr::null_mut(),
        };
        // SAFETY: `file_part` was validated writable above.
        unsafe { ptr::write_unaligned(file_part, part_ptr) };
    }
    if !relative_name.is_null() {
        // SAFETY: `relative_name` was validated writable above.
        unsafe {
            ptr::write_unaligned(
                relative_name,
                RtlRelativeNameU {
                    relative_name: UnicodeString {
                        length: 0,
                        maximum_length: 0,
                        buffer: ptr::null_mut(),
                    },
                    containing_directory: ptr::null_mut(),
                    cur_dir_ref: ptr::null_mut(),
                },
            );
        }
    }

    NTSTATUS_SUCCESS
});

cli10_abi_fn!(pub hle_rtl_free_unicode_string(unicode_string: *mut UnicodeString) {
    let st = &default_os_ext().cli_batch10_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlFreeUnicodeString",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(unicode_string) {
        return;
    }
    // SAFETY: `unicode_string` was validated readable/writable above.
    let us = unsafe { ptr::read_unaligned(unicode_string) };
    if !us.buffer.is_null() {
        let removed = st
            .rtl_unicode_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(us.buffer as usize));
        if let Some(item) = removed {
            // SAFETY: Allocated with `alloc_zeroed(item.layout)` in this state.
            unsafe { dealloc(item.ptr, item.layout) };
        }
    }
    // SAFETY: `unicode_string` was validated writable above.
    unsafe {
        ptr::write_unaligned(
            unicode_string,
            UnicodeString {
                length: 0,
                maximum_length: 0,
                buffer: ptr::null_mut(),
            },
        );
    }
});

// ---- Classification & Export Lookup ----

/// Classifies `cli_batch10_ext` Win64 symbols as HLE-implemented.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "CredEnumerateW")
        | (PROPSYS_DLL, "InitPropVariantFromStringAsVector")
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetCurrentPackageFullName" | "Thread32First" | "Thread32Next",
        )
        | (NTDLL_DLL, "RtlDosPathNameToNtPathName_U_WithStatus" | "RtlFreeUnicodeString") => {
            Some(ImportResolution::HleImplemented)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "CredEnumerateW") => hle_cred_enumerate_w as *const () as usize,
        (PROPSYS_DLL, "InitPropVariantFromStringAsVector") => {
            hle_init_prop_variant_from_string_as_vector as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCurrentPackageFullName") => {
            hle_get_current_package_full_name as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Thread32First") => {
            hle_thread32_first as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Thread32Next") => hle_thread32_next as *const () as usize,
        (NTDLL_DLL, "RtlDosPathNameToNtPathName_U_WithStatus") => {
            hle_rtl_dos_path_name_to_nt_path_name_u_with_status as *const () as usize
        }
        (NTDLL_DLL, "RtlFreeUnicodeString") => hle_rtl_free_unicode_string as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::uv_ext::{hle_cred_free, hle_cred_write_w};
    use crate::win64_os_ext::{lock_global_os_ext_for_test, lookup_win64_os_export};
    use al_loader::ImportSymbol;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch10_all_7_exports_classify_and_resolve() {
        let pairs = [
            ("advapi32.dll", "CredEnumerateW"),
            ("propsys.dll", "InitPropVariantFromStringAsVector"),
            ("kernel32.dll", "GetCurrentPackageFullName"),
            ("kernel32.dll", "Thread32First"),
            ("kernel32.dll", "Thread32Next"),
            ("ntdll.dll", "RtlDosPathNameToNtPathName_U_WithStatus"),
            ("ntdll.dll", "RtlFreeUnicodeString"),
        ];
        for (dll, sym) in pairs {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_string(),
                    }
                ),
                ImportResolution::HleImplemented,
                "failed classify for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "failed lookup for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn cli_batch10_functional_contracts_and_zero_leaks() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.uv_ext.reset();
        os.cli_batch10_ext.reset();

        unsafe {
            // 1. CredWriteW -> CredEnumerateW (filtered & wildcard) -> CredFree
            let target1 = wide_z("pixi:https://prefix.dev");
            let target2 = wide_z("pixi:https://conda.anaconda.org");
            let user1 = wide_z("alice");
            let secret = b"tok_1234";
            let c1 = CredentialW {
                flags: 0,
                cred_type: 1,
                target_name: target1.as_ptr().cast_mut(),
                comment: ptr::null_mut(),
                last_written: 1,
                credential_blob_size: secret.len() as u32,
                credential_blob: secret.as_ptr().cast_mut(),
                persist: 2,
                attribute_count: 0,
                attributes: ptr::null_mut(),
                target_alias: ptr::null_mut(),
                user_name: user1.as_ptr().cast_mut(),
            };
            let c2 = CredentialW {
                target_name: target2.as_ptr().cast_mut(),
                ..c1
            };
            assert_eq!(hle_cred_write_w(&raw const c1, 0), 1);
            assert_eq!(hle_cred_write_w(&raw const c2, 0), 1);

            let mut count = 0u32;
            let mut creds: *mut *mut CredentialW = ptr::null_mut();
            let prefix = wide_z("pixi:*");
            assert_eq!(
                hle_cred_enumerate_w(prefix.as_ptr(), 0, &mut count, &mut creds),
                1
            );
            assert_eq!(count, 2);
            assert!(!creds.is_null());
            hle_cred_free(creds.cast());

            let miss = wide_z("missing:*");
            assert_eq!(
                hle_cred_enumerate_w(miss.as_ptr(), 0, &mut count, &mut creds),
                0
            );
            assert_eq!(os.cli_batch10_ext.last_error(), ERROR_NOT_FOUND);

            // 2. InitPropVariantFromStringAsVector + PropVariantClear
            let initial_com_bytes = os.com.active_alloc_bytes();
            let vec_str = wide_z("alpha; beta ; gamma");
            let mut pv = [0u64; 3];
            assert_eq!(
                hle_init_prop_variant_from_string_as_vector(vec_str.as_ptr(), &raw mut pv),
                S_OK
            );
            assert_eq!(pv[0] as u16, VT_VECTOR_LPWSTR);
            assert_eq!(pv[1], 3);
            let elem_arr = pv[2] as usize as *const *const u16;
            assert!(!elem_arr.is_null());
            assert_eq!(
                read_wstr_bounded(ptr::read_unaligned(elem_arr.add(1)), 64).as_deref(),
                Some("beta")
            );
            assert_eq!(os.com.prop_variant_clear((&raw mut pv).cast(), None), S_OK);
            assert_eq!(pv, [0u64; 3]);
            assert_eq!(os.com.active_alloc_bytes(), initial_com_bytes);

            // 3. GetCurrentPackageFullName + Thread32First/Next
            let mut pkg_len = 64u32;
            assert_eq!(
                hle_get_current_package_full_name(&mut pkg_len, ptr::null_mut()),
                APPMODEL_ERROR_NO_PACKAGE
            );
            let mut te = ThreadEntry32 {
                dw_size: size_of::<ThreadEntry32>() as u32,
                cnt_usage: 0,
                th32_thread_id: 0,
                th32_owner_process_id: 0,
                tp_base_pri: 0,
                tp_delta_pri: 0,
                dw_flags: 0,
            };
            let snap = 0x1234usize as *mut c_void;
            assert_eq!(hle_thread32_first(snap, &raw mut te), 1);
            assert_eq!(te.th32_thread_id, 1);
            assert_eq!(hle_thread32_next(snap, &raw mut te), 0);
            assert_eq!(os.cli_batch10_ext.last_error(), ERROR_NO_MORE_FILES);

            // 4. RtlDosPathNameToNtPathName_U_WithStatus + RtlFreeUnicodeString
            let dos = wide_z("C:/Users/demo/mise.toml");
            let mut nt_us = UnicodeString {
                length: 0,
                maximum_length: 0,
                buffer: ptr::null_mut(),
            };
            let mut file_part: *mut u16 = ptr::null_mut();
            let mut rel_name = RtlRelativeNameU {
                relative_name: nt_us,
                containing_directory: 1usize as *mut c_void,
                cur_dir_ref: 1usize as *mut c_void,
            };
            assert_eq!(
                hle_rtl_dos_path_name_to_nt_path_name_u_with_status(
                    dos.as_ptr(),
                    &raw mut nt_us,
                    &raw mut file_part,
                    &raw mut rel_name,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(os.cli_batch10_ext.live_rtl_alloc_count(), 1);
            assert_eq!(
                super::super::uv_ext::read_unicode_string(&raw const nt_us).as_deref(),
                Some(r"\??\C:\Users\demo\mise.toml")
            );
            assert_eq!(
                read_wstr_bounded(file_part, 128).as_deref(),
                Some("mise.toml")
            );
            assert!(rel_name.containing_directory.is_null());
            hle_rtl_free_unicode_string(&raw mut nt_us);
            assert_eq!(os.cli_batch10_ext.live_rtl_alloc_count(), 0);
            assert!(nt_us.buffer.is_null());
        }

        os.uv_ext.reset();
        os.cli_batch10_ext.reset();
    }
}
