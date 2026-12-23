//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch14_ext`):
//! closes missing Win64 OS and CRT exports for `croc.exe`, `jql.exe`,
//! `fselect.exe`, `websocat.exe`, `minisign.exe`, and `yazi.exe` alongside
//! `bombardier.exe`, `dive.exe`, `ffuf.exe`, `gobuster.exe`, `hl.exe`,
//! `step.exe`, `task.exe`, `vegeta.exe`, `vhs.exe`, `viddy.exe`, `xan.exe`,
//! and `xq.exe` across `advapi32`, `kernel32`, `propsys`, `shell32`,
//! `crypt32`, `vcruntime140`, and `ucrtbase`/`msvcrt`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment leaks, and zero GPU dependencies.

use super::api_set_ext::parse_guest_sid;
use super::cli_batch12_ext::{alloc_shell_item_com, valid_shell_item};
use super::cli_batch4_ext::{
    read_sd_control, read_sd_ptr_field, walk_acl_header, ERROR_INVALID_SECURITY_DESCR,
    SE_DACL_PRESENT, SE_SACL_PRESENT, SE_SELF_RELATIVE,
};
use super::{
    default_os_ext, read_cstr_bounded, read_guid_unaligned, read_wstr_bounded,
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
    E_INVALIDARG, E_POINTER, S_OK,
};
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const PROPSYS_DLL: &str = "propsys.dll";
const SHELL32_DLL: &str = "shell32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const STREAM_HANDLE_BASE: usize = 0x0001_E000;
const ERROR_HANDLE_EOF: u32 = 38;
const CRYPT_E_NO_KEY_PROPERTY: u32 = 0x8009_200B;
const DISP_E_TYPEMISMATCH: i32 = 0x8002_0005u32 as i32;
const EACCES: i32 = 13;
const EINVAL: i32 = 22;
const EBADF: i32 = 9;
const MAX_SCAN_LEN: usize = 65_536;

const SD_MIN_LEN: usize = 20;
const VT_EMPTY: u16 = 0;
const VT_NULL: u16 = 1;
const VT_I4: u16 = 3;
const VT_BSTR: u16 = 8;
const VT_BOOL: u16 = 11;
const VT_UI4: u16 = 19;
const VT_I8: u16 = 20;
const VT_UI8: u16 = 21;
const VT_INT: u16 = 22;
const VT_UINT: u16 = 23;
const VT_LPSTR: u16 = 30;
const VT_LPWSTR: u16 = 31;
const VT_VECTOR_LPWSTR: u16 = 0x101F;

macro_rules! cli14_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch14_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch14_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

#[inline]
fn align_dword(len: usize) -> usize {
    (len + 3) & !3
}

/// Win64 `WIN32_FIND_STREAM_DATA` (`fileapi.h`, 600 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Win32FindStreamData {
    pub stream_size: i64,
    pub c_stream_name: [u16; 296],
}

const _: () = assert!(size_of::<Win32FindStreamData>() == 600);

/// Win64 `SHQUERYRBINFO` (`shellapi.h`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShQueryRbInfo {
    pub cb_size: u32,
    pub i64_size: i64,
    pub i64_num_items: i64,
}

const _: () = assert!(size_of::<ShQueryRbInfo>() == 24);

/// Thread-safe sandboxed state for `cli_batch14_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch14State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    last_errno: AtomicI32,
    next_stream_handle: AtomicUsize,
    stream_find_handles: Mutex<BTreeSet<usize>>,
}

impl Default for CliBatch14State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch14State {
    /// Creates an isolated `CliBatch14State`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            last_errno: AtomicI32::new(0),
            next_stream_handle: AtomicUsize::new(STREAM_HANDLE_BASE),
            stream_find_handles: Mutex::new(BTreeSet::new()),
        }
    }

    /// Attaches a [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a sandboxed [`VfsRouter`] for `FindFirstStreamW` lookups.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches a runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime hooks when tearing down a guest session.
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

    /// Resets tracked stream search handles for a clean guest session.
    pub fn reset(&self) {
        self.last_error_fallback.store(0, Ordering::Release);
        self.last_errno.store(0, Ordering::Release);
        self.next_stream_handle
            .store(STREAM_HANDLE_BASE, Ordering::Release);
        self.stream_find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns the most recent Win32 error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Returns the most recent CRT errno recorded on this state.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.last_errno.load(Ordering::Acquire)
    }

    /// Number of currently open `FindFirstStreamW` handles.
    #[must_use]
    pub fn active_stream_find_handle_count(&self) -> usize {
        self.stream_find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(setter) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(err);
        }
    }

    fn set_errno(&self, err: i32) {
        self.last_errno.store(err, Ordering::Release);
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn resolve_vfs_host_path(&self, raw_path: &str) -> Option<PathBuf> {
        let trimmed = raw_path
            .trim()
            .trim_start_matches(r"\\?\")
            .trim_start_matches(r"\\.\");
        if let Some(vfs) = self
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
        {
            return vfs.resolve_guest_path(trimmed).ok().map(|(_, host)| host);
        }
        let candidate = PathBuf::from(trimmed);
        candidate.exists().then_some(candidate)
    }

    fn open_stream_find_handle(&self) -> usize {
        let handle = self.next_stream_handle.fetch_add(1, Ordering::AcqRel);
        self.stream_find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle);
        handle
    }

    fn has_stream_find_handle(&self, handle: usize) -> bool {
        self.stream_find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&handle)
    }

    fn close_stream_find_handle(&self, handle: usize) -> bool {
        self.stream_find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle)
    }
}

/// Closes a `FindFirstStreamW` handle if owned by `cli_batch14_ext`.
#[must_use]
pub fn close_stream_find_handle(handle: *mut c_void) -> bool {
    let raw = handle as usize;
    if raw == 0 || raw == INVALID_HANDLE_VAL {
        return false;
    }
    default_os_ext()
        .cli_batch14_ext
        .close_stream_find_handle(raw)
}

// ---- 1. advapi32.dll!GetSecurityDescriptorLength ----

cli14_abi_fn!(pub hle_get_security_descriptor_length(p_security_descriptor: *const u8) -> u32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetSecurityDescriptorLength",
        HleCallDisposition::Handled,
    );
    let Some(ctrl) = (unsafe { read_sd_control(p_security_descriptor) }) else {
        st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
        return 0;
    };
    let mut total = SD_MIN_LEN;
    let owner_ptr = unsafe { read_sd_ptr_field(p_security_descriptor, ctrl, 4, 8) };
    if !owner_ptr.is_null() {
        let Some((_, subs)) = (unsafe { parse_guest_sid(owner_ptr.cast()) }) else {
            st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
            return 0;
        };
        total += align_dword(8 + subs.len() * 4);
    }
    let group_ptr = unsafe { read_sd_ptr_field(p_security_descriptor, ctrl, 8, 16) };
    if !group_ptr.is_null() {
        let Some((_, subs)) = (unsafe { parse_guest_sid(group_ptr.cast()) }) else {
            st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
            return 0;
        };
        total += align_dword(8 + subs.len() * 4);
    }
    if (ctrl & SE_SACL_PRESENT) != 0 || (ctrl & SE_SELF_RELATIVE) != 0 {
        let sacl_ptr = unsafe { read_sd_ptr_field(p_security_descriptor, ctrl, 12, 24) };
        if !sacl_ptr.is_null() {
            let Some((_, acl_size, _, _)) = (unsafe { walk_acl_header(sacl_ptr.cast()) }) else {
                st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
                return 0;
            };
            total += align_dword(usize::from(acl_size));
        }
    }
    if (ctrl & SE_DACL_PRESENT) != 0 || (ctrl & SE_SELF_RELATIVE) != 0 {
        let dacl_ptr = unsafe { read_sd_ptr_field(p_security_descriptor, ctrl, 16, 32) };
        if !dacl_ptr.is_null() {
            let Some((_, acl_size, _, _)) = (unsafe { walk_acl_header(dacl_ptr.cast()) }) else {
                st.set_last_error(ERROR_INVALID_SECURITY_DESCR);
                return 0;
            };
            total += align_dword(usize::from(acl_size));
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    total as u32
});

// ---- 2. kernel32.dll NTFS Stream Enumeration & Working Set ----

cli14_abi_fn!(pub hle_find_first_stream_w(
    lp_file_name: *const u16,
    info_level: u32,
    lp_find_stream_data: *mut Win32FindStreamData,
    dw_flags: u32,
) -> usize {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        KERNEL32_DLL,
        "FindFirstStreamW",
        HleCallDisposition::Handled,
    );
    if info_level != 0
        || dw_flags != 0
        || !is_valid_guest_ptr(lp_file_name)
        || !is_valid_guest_mut_ptr(lp_find_stream_data)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    }
    let Some(path) = (unsafe { read_wstr_bounded(lp_file_name, 32_768) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    let Some(host_path) = st.resolve_vfs_host_path(&path) else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    };
    let Ok(meta) = fs::metadata(&host_path) else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    };
    let mut data = Win32FindStreamData {
        stream_size: if meta.is_dir() { 0 } else { meta.len() as i64 },
        c_stream_name: [0u16; 296],
    };
    for (idx, u) in "::$DATA".encode_utf16().enumerate() {
        data.c_stream_name[idx] = u;
    }
    // SAFETY: `lp_find_stream_data` was validated writable above.
    unsafe { ptr::write_unaligned(lp_find_stream_data, data) };
    let handle = st.open_stream_find_handle();
    st.set_last_error(ERROR_SUCCESS);
    handle
});

cli14_abi_fn!(pub hle_find_next_stream_w(
    h_find_stream: usize,
    lp_find_stream_data: *mut Win32FindStreamData,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        KERNEL32_DLL,
        "FindNextStreamW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_find_stream_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !st.has_stream_find_handle(h_find_stream) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_HANDLE_EOF);
    0
});

#[inline]
fn is_valid_process_handle(h_process: *mut c_void) -> bool {
    let raw = h_process as usize;
    raw == INVALID_HANDLE_VAL || raw >= 0x1000
}

cli14_abi_fn!(pub hle_get_process_working_set_size(
    h_process: *mut c_void,
    lp_minimum_working_set_size: *mut usize,
    lp_maximum_working_set_size: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetProcessWorkingSetSize",
        HleCallDisposition::Handled,
    );
    if !is_valid_process_handle(h_process) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_minimum_working_set_size)
        || !is_valid_guest_mut_ptr(lp_maximum_working_set_size)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Output pointers validated writable above.
    unsafe {
        ptr::write_unaligned(lp_minimum_working_set_size, 204_800);
        ptr::write_unaligned(lp_maximum_working_set_size, 1_413_120);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli14_abi_fn!(pub hle_get_process_working_set_size_ex(
    h_process: *mut c_void,
    lp_minimum_working_set_size: *mut usize,
    lp_maximum_working_set_size: *mut usize,
    flags: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetProcessWorkingSetSizeEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_process_handle(h_process) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_minimum_working_set_size)
        || !is_valid_guest_mut_ptr(lp_maximum_working_set_size)
        || !is_valid_guest_mut_ptr(flags)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Output pointers validated writable above.
    unsafe {
        ptr::write_unaligned(lp_minimum_working_set_size, 204_800);
        ptr::write_unaligned(lp_maximum_working_set_size, 1_413_120);
        ptr::write_unaligned(flags, 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli14_abi_fn!(pub hle_set_process_working_set_size_ex(
    h_process: *mut c_void,
    _dw_minimum_working_set_size: usize,
    _dw_maximum_working_set_size: usize,
    _flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetProcessWorkingSetSizeEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_process_handle(h_process) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. propsys.dll!PropVariantToBSTR ----

fn alloc_bstr_from_str(text: &str) -> *mut u16 {
    let os = default_os_ext();
    let mut wide: Vec<u16> = text.encode_utf16().collect();
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated UTF-16LE.
    unsafe { os.engine_ui.sys_alloc_string(&os.com, wide.as_ptr()) }
}

cli14_abi_fn!(pub hle_prop_variant_to_bstr(
    propvar_in: *const [u64; 3],
    pbstr_out: *mut *mut u16,
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch14_ext;
    st.record_call(
        PROPSYS_DLL,
        "PropVariantToBSTR",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(pbstr_out) {
        return E_POINTER;
    }
    // SAFETY: `pbstr_out` validated writable above.
    unsafe { ptr::write_unaligned(pbstr_out, ptr::null_mut()) };
    if !is_valid_guest_ptr(propvar_in) {
        return E_INVALIDARG;
    }
    // SAFETY: `propvar_in` validated readable 24-byte PROPVARIANT.
    let raw = unsafe { ptr::read_unaligned(propvar_in) };
    let vt = (raw[0] & 0xFFFF) as u16;
    let bstr = match vt {
        VT_EMPTY | VT_NULL => alloc_bstr_from_str(""),
        VT_BSTR | VT_LPWSTR => {
            let p = raw[1] as usize as *const u16;
            if p.is_null() {
                alloc_bstr_from_str("")
            } else if !is_valid_guest_ptr(p) {
                return E_INVALIDARG;
            } else {
                // SAFETY: Caller supplied a valid UTF-16LE BSTR/LPWSTR pointer.
                unsafe { os.engine_ui.sys_alloc_string(&os.com, p) }
            }
        }
        VT_LPSTR => {
            let p = raw[1] as usize as *const u8;
            if p.is_null() {
                alloc_bstr_from_str("")
            } else if let Some(s) = unsafe { read_cstr_bounded(p, MAX_SCAN_LEN) } {
                alloc_bstr_from_str(&s)
            } else {
                return E_INVALIDARG;
            }
        }
        VT_I4 | VT_INT => alloc_bstr_from_str(&(raw[1] as i32).to_string()),
        VT_UI4 | VT_UINT => alloc_bstr_from_str(&(raw[1] as u32).to_string()),
        VT_I8 => alloc_bstr_from_str(&(raw[1] as i64).to_string()),
        VT_UI8 => alloc_bstr_from_str(&raw[1].to_string()),
        VT_BOOL => {
            let val = if (raw[1] as i16) != 0 { "-1" } else { "0" };
            alloc_bstr_from_str(val)
        }
        VT_VECTOR_LPWSTR => {
            let count = (raw[1] & 0xFFFF_FFFF) as usize;
            let elems = raw[2] as usize as *const *const u16;
            if count == 0 {
                alloc_bstr_from_str("")
            } else if !is_valid_guest_ptr(elems) || count > 4096 {
                return E_INVALIDARG;
            } else {
                let mut joined = Vec::with_capacity(count);
                for idx in 0..count {
                    // SAFETY: `elems` validated readable for `count` pointers.
                    let item_ptr = unsafe { ptr::read_unaligned(elems.add(idx)) };
                    let text = unsafe { read_wstr_bounded(item_ptr, MAX_SCAN_LEN) }
                        .unwrap_or_default();
                    joined.push(text);
                }
                alloc_bstr_from_str(&joined.join("; "))
            }
        }
        _ => return DISP_E_TYPEMISMATCH,
    };
    if bstr.is_null() {
        return super::E_OUTOFMEMORY;
    }
    // SAFETY: `pbstr_out` validated writable above.
    unsafe { ptr::write_unaligned(pbstr_out, bstr) };
    S_OK
});

// ---- 4. shell32.dll Item & Recycle Bin Exports ----

cli14_abi_fn!(pub hle_sh_create_item_from_relative_name(
    psi_parent: *mut c_void,
    psz_name: *const u16,
    _pbc: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        SHELL32_DLL,
        "SHCreateItemFromRelativeName",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    // SAFETY: `ppv` validated writable above.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(parent_path) = (unsafe { valid_shell_item(psi_parent.cast()) }) else {
        return E_INVALIDARG;
    };
    let Some(rel_name) = (unsafe { read_wstr_bounded(psz_name, 32_768) }) else {
        return E_INVALIDARG;
    };
    let Some(req_iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    let clean_rel = rel_name.trim_start_matches(['\\', '/']);
    let combined = if clean_rel.is_empty() {
        parent_path.to_owned()
    } else if parent_path.ends_with(['\\', '/']) {
        format!("{parent_path}{clean_rel}")
    } else {
        format!("{parent_path}\\{clean_rel}")
    };
    unsafe { alloc_shell_item_com(Cow::Owned(combined), &req_iid, ppv) }
});

cli14_abi_fn!(pub hle_sh_empty_recycle_bin_w(
    _hwnd: *mut c_void,
    _psz_root_path: *const u16,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        SHELL32_DLL,
        "SHEmptyRecycleBinW",
        HleCallDisposition::Handled,
    );
    S_OK
});

cli14_abi_fn!(pub hle_sh_query_recycle_bin_w(
    _psz_root_path: *const u16,
    p_sh_query_rb_info: *mut ShQueryRbInfo,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        SHELL32_DLL,
        "SHQueryRecycleBinW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(p_sh_query_rb_info) {
        return E_INVALIDARG;
    }
    // SAFETY: `p_sh_query_rb_info` validated readable/writable for 24 bytes.
    let mut info = unsafe { ptr::read_unaligned(p_sh_query_rb_info) };
    if (info.cb_size as usize) < size_of::<ShQueryRbInfo>() {
        return E_INVALIDARG;
    }
    info.i64_size = 0;
    info.i64_num_items = 0;
    // SAFETY: `p_sh_query_rb_info` validated writable above.
    unsafe { ptr::write_unaligned(p_sh_query_rb_info, info) };
    S_OK
});

// ---- 5. crypt32.dll!CryptAcquireCertificatePrivateKey ----

cli14_abi_fn!(pub hle_crypt_acquire_certificate_private_key(
    p_cert: *const c_void,
    _dw_flags: u32,
    _pv_parameters: *mut c_void,
    ph_crypt_prov_or_ncrypt_key: *mut usize,
    pdw_key_spec: *mut u32,
    pf_caller_free_prov_or_ncrypt_key: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(
        CRYPT32_DLL,
        "CryptAcquireCertificatePrivateKey",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(ph_crypt_prov_or_ncrypt_key) {
        // SAFETY: Output pointer validated writable.
        unsafe { ptr::write_unaligned(ph_crypt_prov_or_ncrypt_key, 0) };
    }
    if is_valid_guest_mut_ptr(pdw_key_spec) {
        // SAFETY: Output pointer validated writable.
        unsafe { ptr::write_unaligned(pdw_key_spec, 0) };
    }
    if is_valid_guest_mut_ptr(pf_caller_free_prov_or_ncrypt_key) {
        // SAFETY: Output pointer validated writable.
        unsafe { ptr::write_unaligned(pf_caller_free_prov_or_ncrypt_key, 0) };
    }
    if !is_valid_guest_ptr(p_cert) || !is_valid_guest_mut_ptr(ph_crypt_prov_or_ncrypt_key) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(CRYPT_E_NO_KEY_PROPERTY);
    0
});

// ---- 6. ucrtbase.dll / msvcrt.dll Standalone CRT Exports ----

cli14_abi_fn!(pub hle_crt_isgraph(c: i32) -> i32 {
    default_os_ext().cli_batch14_ext.record_call(
        UCRTBASE_DLL,
        "isgraph",
        HleCallDisposition::Handled,
    );
    i32::from((0x21..=0x7E).contains(&c))
});

cli14_abi_fn!(pub hle_crt_popen(_command: *const u8, _mode: *const u8) -> *mut c_void {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(UCRTBASE_DLL, "_popen", HleCallDisposition::Stubbed);
    st.set_errno(EACCES);
    ptr::null_mut()
});

cli14_abi_fn!(pub hle_crt_pclose(stream: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(UCRTBASE_DLL, "_pclose", HleCallDisposition::Stubbed);
    st.set_errno(if stream.is_null() { EINVAL } else { EBADF });
    -1
});

cli14_abi_fn!(pub hle_crt_system(command: *const u8) -> i32 {
    let st = &default_os_ext().cli_batch14_ext;
    st.record_call(UCRTBASE_DLL, "system", HleCallDisposition::Stubbed);
    if command.is_null() {
        return 0;
    }
    st.set_errno(EACCES);
    -1
});

/// Classifies `cli_batch14_ext` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "GetSecurityDescriptorLength")
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "FindFirstStreamW"
            | "FindNextStreamW"
            | "GetProcessWorkingSetSize"
            | "GetProcessWorkingSetSizeEx"
            | "SetProcessWorkingSetSizeEx",
        )
        | (PROPSYS_DLL, "PropVariantToBSTR")
        | (
            SHELL32_DLL,
            "SHCreateItemFromRelativeName" | "SHEmptyRecycleBinW" | "SHQueryRecycleBinW",
        )
        | (CRYPT32_DLL, "CryptAcquireCertificatePrivateKey")
        | (
            VCRUNTIME140_DLL | VCRUNTIME140_1_DLL,
            "__std_terminate" | "__intrinsic_setjmp" | "longjmp",
        )
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "isgraph" | "freopen" | "getenv_s" | "tmpfile" | "tmpnam" | "rename",
        ) => Some(ImportResolution::HleImplemented),
        (UCRTBASE_DLL | MSVCRT_DLL, "_popen" | "_pclose" | "system") => {
            Some(ImportResolution::HleStubbed)
        }
        _ => None,
    }
}

/// Resolves `cli_batch14_ext` `extern "win64"` entrypoint addresses.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "GetSecurityDescriptorLength") => {
            hle_get_security_descriptor_length as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FindFirstStreamW") => {
            hle_find_first_stream_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FindNextStreamW") => {
            hle_find_next_stream_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProcessWorkingSetSize") => {
            hle_get_process_working_set_size as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProcessWorkingSetSizeEx") => {
            hle_get_process_working_set_size_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetProcessWorkingSetSizeEx") => {
            hle_set_process_working_set_size_ex as *const () as usize
        }
        (PROPSYS_DLL, "PropVariantToBSTR") => hle_prop_variant_to_bstr as *const () as usize,
        (SHELL32_DLL, "SHCreateItemFromRelativeName") => {
            hle_sh_create_item_from_relative_name as *const () as usize
        }
        (SHELL32_DLL, "SHEmptyRecycleBinW") => hle_sh_empty_recycle_bin_w as *const () as usize,
        (SHELL32_DLL, "SHQueryRecycleBinW") => hle_sh_query_recycle_bin_w as *const () as usize,
        (CRYPT32_DLL, "CryptAcquireCertificatePrivateKey") => {
            hle_crypt_acquire_certificate_private_key as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "isgraph") => hle_crt_isgraph as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_popen") => hle_crt_popen as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_pclose") => hle_crt_pclose as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "system") => hle_crt_system as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::cli_batch10_ext::hle_init_prop_variant_from_string_as_vector;
    use crate::win64_os_ext::cli_batch12_ext::{hle_sh_get_known_folder_item, IID_ISHELL_ITEM};
    use crate::win64_os_ext::cli_batch4_ext::{
        hle_initialize_security_descriptor, hle_set_security_descriptor_dacl,
        hle_set_security_descriptor_owner,
    };
    use crate::win64_os_ext::engine_ui_sys::{hle_sys_free_string, hle_sys_string_len};
    use crate::win64_os_ext::ole32::hle_prop_variant_clear;
    use crate::win64_os_ext::shell32::FOLDERID_LOCAL_APPDATA;

    fn wide_z(s: &str) -> Vec<u16> {
        let mut out: Vec<u16> = s.encode_utf16().collect();
        out.push(0);
        out
    }

    #[test]
    fn cli_batch14_exports_classify_and_resolve() {
        let implemented = [
            ("advapi32.dll", "GetSecurityDescriptorLength"),
            ("kernel32.dll", "FindFirstStreamW"),
            ("kernel32.dll", "FindNextStreamW"),
            ("kernel32.dll", "GetProcessWorkingSetSize"),
            ("kernel32.dll", "GetProcessWorkingSetSizeEx"),
            ("kernel32.dll", "SetProcessWorkingSetSizeEx"),
            ("propsys.dll", "PropVariantToBSTR"),
            ("shell32.dll", "SHCreateItemFromRelativeName"),
            ("shell32.dll", "SHEmptyRecycleBinW"),
            ("shell32.dll", "SHQueryRecycleBinW"),
            ("crypt32.dll", "CryptAcquireCertificatePrivateKey"),
            ("ucrtbase.dll", "isgraph"),
        ];
        for (dll, sym) in implemented {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify {dll}!{sym}"
            );
            assert!(lookup_export(dll, sym).is_some(), "lookup {dll}!{sym}");
        }
        for sym in ["_popen", "_pclose", "system"] {
            assert_eq!(
                classify_export("ucrtbase.dll", sym),
                Some(ImportResolution::HleStubbed)
            );
            assert!(lookup_export("ucrtbase.dll", sym).is_some());
        }
        for (dll, sym) in [
            ("vcruntime140.dll", "__std_terminate"),
            ("vcruntime140.dll", "__intrinsic_setjmp"),
            ("vcruntime140.dll", "longjmp"),
            ("ucrtbase.dll", "freopen"),
            ("ucrtbase.dll", "getenv_s"),
            ("ucrtbase.dll", "tmpfile"),
            ("ucrtbase.dll", "tmpnam"),
            ("ucrtbase.dll", "rename"),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify {dll}!{sym}"
            );
        }
    }

    #[test]
    fn cli_batch14_functional_contracts_and_zero_leaks() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        struct DetachGuard;
        impl Drop for DetachGuard {
            fn drop(&mut self) {
                default_os_ext().detach_runtime_hooks();
            }
        }
        let _detach_guard = DetachGuard;
        let os = default_os_ext();
        os.cli_batch14_ext.detach_runtime_hooks();
        os.cli_batch14_ext.reset();
        os.cli_batch12_ext.reset();
        let before_bstr = os.engine_ui.active_bstr_count();

        // 1. GetSecurityDescriptorLength on absolute SD with owner SID + empty DACL
        let mut sd = [0u8; 40];
        let sid = [1u8, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0]; // S-1-5-18 (12 bytes)
        let acl = [2u8, 0, 8, 0, 0, 0, 0, 0]; // 8-byte empty ACL
        unsafe {
            assert_eq!(hle_initialize_security_descriptor(sd.as_mut_ptr(), 1), 1);
            assert_eq!(
                hle_set_security_descriptor_owner(sd.as_mut_ptr(), sid.as_ptr().cast(), 0),
                1
            );
            assert_eq!(
                hle_set_security_descriptor_dacl(sd.as_mut_ptr(), 1, acl.as_ptr().cast(), 0),
                1
            );
            assert_eq!(hle_get_security_descriptor_length(sd.as_ptr()), 40);
            assert_eq!(hle_get_security_descriptor_length(ptr::null()), 0);
        }

        // 2. FindFirstStreamW / FindNextStreamW / close_stream_find_handle
        let unique = format!(
            "al_cli14_stream_{}_{}.txt",
            std::process::id(),
            os.cli_batch14_ext.active_stream_find_handle_count()
        );
        let temp_file = std::env::temp_dir().join(unique);
        fs::write(&temp_file, b"AnotherLayerStream").expect("write temp stream probe");
        let wpath = wide_z(&temp_file.to_string_lossy());
        let mut stream_data = Win32FindStreamData {
            stream_size: 0,
            c_stream_name: [0u16; 296],
        };
        unsafe {
            let h = hle_find_first_stream_w(wpath.as_ptr(), 0, &mut stream_data, 0);
            assert_ne!(h, INVALID_HANDLE_VAL);
            assert_eq!(stream_data.stream_size, 18);
            assert_eq!(hle_find_next_stream_w(h, &mut stream_data), 0);
            assert_eq!(os.cli_batch14_ext.last_error(), ERROR_HANDLE_EOF);
            assert!(close_stream_find_handle(h as *mut c_void));
            assert_eq!(os.cli_batch14_ext.active_stream_find_handle_count(), 0);
        }
        let _ = fs::remove_file(&temp_file);

        // 3. Working set queries + recycle bin + CryptAcquireCertificatePrivateKey
        let mut min_ws = 0usize;
        let mut max_ws = 0usize;
        let mut ws_flags = 99u32;
        let mut rb = ShQueryRbInfo {
            cb_size: size_of::<ShQueryRbInfo>() as u32,
            i64_size: 123,
            i64_num_items: 4,
        };
        let mut key_handle = 99usize;
        let mut key_spec = 99u32;
        let mut caller_free = 99i32;
        let dummy_cert = [0u8; 16];
        unsafe {
            assert_eq!(
                hle_get_process_working_set_size(
                    INVALID_HANDLE_VAL as *mut c_void,
                    &mut min_ws,
                    &mut max_ws,
                ),
                1
            );
            assert_eq!(min_ws, 204_800);
            assert_eq!(max_ws, 1_413_120);
            assert_eq!(
                hle_get_process_working_set_size(ptr::null_mut(), &mut min_ws, &mut max_ws),
                0
            );
            assert_eq!(os.cli_batch14_ext.last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(
                hle_get_process_working_set_size(
                    INVALID_HANDLE_VAL as *mut c_void,
                    ptr::null_mut(),
                    &mut max_ws,
                ),
                0
            );
            assert_eq!(os.cli_batch14_ext.last_error(), ERROR_INVALID_PARAMETER);
            min_ws = 0;
            max_ws = 0;
            assert_eq!(
                hle_get_process_working_set_size_ex(
                    INVALID_HANDLE_VAL as *mut c_void,
                    &mut min_ws,
                    &mut max_ws,
                    &mut ws_flags,
                ),
                1
            );
            assert!(min_ws > 0 && max_ws >= min_ws);
            assert_eq!(ws_flags, 0);
            assert_eq!(
                hle_set_process_working_set_size_ex(
                    INVALID_HANDLE_VAL as *mut c_void,
                    min_ws,
                    max_ws,
                    0,
                ),
                1
            );
            assert_eq!(hle_sh_query_recycle_bin_w(ptr::null(), &mut rb), S_OK);
            assert_eq!((rb.i64_size, rb.i64_num_items), (0, 0));
            assert_eq!(
                hle_sh_empty_recycle_bin_w(ptr::null_mut(), ptr::null(), 0),
                S_OK
            );
            assert_eq!(
                hle_crypt_acquire_certificate_private_key(
                    dummy_cert.as_ptr().cast(),
                    0,
                    ptr::null_mut(),
                    &mut key_handle,
                    &mut key_spec,
                    &mut caller_free,
                ),
                0
            );
            assert_eq!((key_handle, key_spec, caller_free), (0, 0, 0));
            assert_eq!(os.cli_batch14_ext.last_error(), CRYPT_E_NO_KEY_PROPERTY);
        }

        // 4. PropVariantToBSTR + SHCreateItemFromRelativeName (COM + BSTR leak-free round-trip)
        let vec_str = wide_z("alpha;beta");
        let mut pv = [0u64; 3];
        let mut bstr: *mut u16 = ptr::null_mut();
        let mut parent_item: *mut c_void = ptr::null_mut();
        let mut child_item: *mut c_void = ptr::null_mut();
        let rel_name = wide_z("cache\\yazi");
        unsafe {
            assert_eq!(
                hle_init_prop_variant_from_string_as_vector(vec_str.as_ptr(), &mut pv),
                S_OK
            );
            assert_eq!(hle_prop_variant_to_bstr(&pv, &mut bstr), S_OK);
            assert!(!bstr.is_null());
            assert_eq!(hle_sys_string_len(bstr), 11); // "alpha; beta"
            hle_sys_free_string(bstr);
            assert_eq!(hle_prop_variant_clear(pv.as_mut_ptr().cast()), S_OK);

            assert_eq!(
                hle_sh_get_known_folder_item(
                    &FOLDERID_LOCAL_APPDATA,
                    0,
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut parent_item,
                ),
                S_OK
            );
            assert_eq!(
                hle_sh_create_item_from_relative_name(
                    parent_item.cast(),
                    rel_name.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut child_item,
                ),
                S_OK
            );
            assert_eq!(os.cli_batch12_ext.live_shell_item_count(), 2);
            // Release both COM objects via IUnknown::Release (vtbl[2]).
            #[cfg(target_arch = "x86_64")]
            type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
            let parent_vtbl = *(parent_item as *const *const *const c_void);
            let child_vtbl = *(child_item as *const *const *const c_void);
            let parent_rel: ReleaseFn = std::mem::transmute(*parent_vtbl.add(2));
            let child_rel: ReleaseFn = std::mem::transmute(*child_vtbl.add(2));
            assert_eq!(child_rel(child_item), 0);
            assert_eq!(parent_rel(parent_item), 0);
            assert_eq!(os.cli_batch12_ext.live_shell_item_count(), 0);
        }
        assert_eq!(os.engine_ui.active_bstr_count(), before_bstr);

        // 5. Sandboxed CRT exports
        unsafe {
            assert_eq!(hle_crt_isgraph(b'A' as i32), 1);
            assert_eq!(hle_crt_isgraph(b' ' as i32), 0);
            assert_eq!(hle_crt_system(ptr::null()), 0);
            assert_eq!(hle_crt_system(c"echo nope".as_ptr().cast()), -1);
            assert!(hle_crt_popen(c"ls".as_ptr().cast(), c"r".as_ptr().cast()).is_null());
            assert_eq!(hle_crt_pclose(ptr::null_mut()), -1);
        }

        os.cli_batch14_ext.reset();
        os.cli_batch12_ext.reset();
    }
}
