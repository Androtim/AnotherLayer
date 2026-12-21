//! Pure-Rust Win64 OS extension shims for `version.dll`
//! (`GetFileVersionInfoSizeW`, `GetFileVersionInfoW`, `GetFileVersionInfoSizeExW`,
//! `GetFileVersionInfoExW`, `VerQueryValueW`), reading PE64 `RT_VERSION` resources
//! strictly through the sandboxed [`VfsRouter`] and validating via
//! [`al_loader::resources::parse_vs_fixed_file_info`].
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winver/

use super::{
    default_os_ext, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS,
};
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_loader::resource_decoders::parse_version_info;
use al_loader::resources::{
    find_resource_in_pe, list_resources_in_pe, parse_vs_fixed_file_info, read_resource_data_in_pe,
    ResourceId, VsFixedFileInfo, LANG_NEUTRAL, RT_VERSION, VS_FIXEDFILEINFO_SIZE,
};
use al_loader::Pe64Image;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const VERSION_DLL: &str = "version.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_PATH_W_UNITS: usize = 4096;
const MAX_SUB_BLOCK_W_UNITS: usize = 1024;
const MAX_PE_VERSION_FILE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_VERSION_TREE_DEPTH: usize = 8;
const MAX_VERSION_TREE_NODES: usize = 512;

const ERROR_INVALID_DATA: u32 = 13;
const ERROR_BAD_EXE_FORMAT: u32 = 193;
const ERROR_RESOURCE_DATA_NOT_FOUND: u32 = 1812;
const ERROR_RESOURCE_TYPE_NOT_FOUND: u32 = 1813;
const ERROR_RESOURCE_NAME_NOT_FOUND: u32 = 1814;

/// `GetFileVersionInfoExW` flag requesting localized version resources.
pub const FILE_VER_GET_LOCALISED: u32 = 0x0000_0001;
/// `GetFileVersionInfoExW` flag requesting language-neutral resources.
pub const FILE_VER_GET_NEUTRAL: u32 = 0x0000_0002;
/// `GetFileVersionInfoExW` flag hinting prefetched file version access.
pub const FILE_VER_GET_PREFETCHED: u32 = 0x0000_0004;

/// Thread-safe `version.dll` state backed by the sandboxed [`VfsRouter`] and
/// runtime `SetLastError` / [`FlightRecorder`] hooks.
#[derive(Debug)]
pub struct VersionRsrcState {
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for VersionRsrcState {
    fn default() -> Self {
        Self::new()
    }
}

impl VersionRsrcState {
    /// Creates an isolated `version.dll` state container with no host filesystem access.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_vfs: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
        }
    }

    /// Attaches a sandboxed [`VfsRouter`] used to resolve guest PE paths safely.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Detaches any currently attached [`VfsRouter`].
    pub fn clear_vfs(&self) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Attaches an optional [`FlightRecorder`] for Win64 ABI HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks when guest execution ends.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Returns the most recent Win32 error recorded by this `version.dll` state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn record_call(&self, symbol: &str, detail: String) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(VERSION_DLL, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            rec.emit_event(SubsystemDomain::Hle, "hle.version", None, detail, fields);
        }
    }

    fn load_version_resource_block(
        &self,
        guest_path: &str,
        _dw_flags: u32,
    ) -> Result<(Vec<u8>, VsFixedFileInfo), u32> {
        if guest_path.is_empty() {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let vfs_err = if let Some(vfs) = self.vfs() {
            match self.load_version_resource_from_vfs(&vfs, guest_path) {
                Ok(res) => return Ok(res),
                Err(err) => err,
            }
        } else {
            ERROR_FILE_NOT_FOUND
        };
        // Fall back to the live loaded primary module's RT_VERSION block when available.
        if let Some((bytes, info)) = default_os_ext().kernel32_rsrc.load_version_info_bytes(0) {
            if let Some(ffi) = info.fixed_info {
                return Ok((bytes, ffi));
            }
        }
        Err(vfs_err)
    }

    fn load_version_resource_from_vfs(
        &self,
        vfs: &VfsRouter,
        guest_path: &str,
    ) -> Result<(Vec<u8>, VsFixedFileInfo), u32> {
        let (_, host_path) = vfs
            .resolve_guest_path(guest_path)
            .map_err(|_| ERROR_FILE_NOT_FOUND)?;

        let file = File::open(&host_path).map_err(|_| ERROR_FILE_NOT_FOUND)?;
        let meta = file.metadata().map_err(|_| ERROR_FILE_NOT_FOUND)?;
        if !meta.is_file() {
            return Err(ERROR_FILE_NOT_FOUND);
        }
        if meta.len() > MAX_PE_VERSION_FILE_BYTES {
            return Err(ERROR_BAD_EXE_FORMAT);
        }

        let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
        let limit = MAX_PE_VERSION_FILE_BYTES.saturating_add(1);
        file.take(limit)
            .read_to_end(&mut bytes)
            .map_err(|_| ERROR_FILE_NOT_FOUND)?;
        if (bytes.len() as u64) > MAX_PE_VERSION_FILE_BYTES {
            return Err(ERROR_BAD_EXE_FORMAT);
        }

        let pe = Pe64Image::parse(&bytes).map_err(|_| ERROR_BAD_EXE_FORMAT)?;
        let mut entry = find_resource_in_pe(&bytes, &pe, RT_VERSION, 1u32, LANG_NEUTRAL)
            .map_err(|_| ERROR_RESOURCE_DATA_NOT_FOUND)?;
        if entry.is_none() {
            let entries =
                list_resources_in_pe(&bytes, &pe).map_err(|_| ERROR_RESOURCE_DATA_NOT_FOUND)?;
            entry = entries
                .into_iter()
                .find(|e| e.res_type == ResourceId::Id(RT_VERSION))
                .map(|e| e.data);
        }
        let Some(found) = entry else {
            return Err(ERROR_RESOURCE_TYPE_NOT_FOUND);
        };

        let raw_slice = read_resource_data_in_pe(&bytes, &pe, &found)
            .map_err(|_| ERROR_RESOURCE_DATA_NOT_FOUND)?;
        let decoded = parse_version_info(raw_slice).map_err(|_| ERROR_RESOURCE_DATA_NOT_FOUND)?;
        let ffi = decoded
            .fixed_info
            .or_else(|| parse_vs_fixed_file_info(raw_slice).ok())
            .ok_or(ERROR_RESOURCE_DATA_NOT_FOUND)?;
        let w_length = usize::from(u16::from_le_bytes([raw_slice[0], raw_slice[1]]));
        if w_length < 6 || w_length > raw_slice.len() {
            return Err(ERROR_RESOURCE_DATA_NOT_FOUND);
        }
        Ok((raw_slice[..w_length].to_vec(), ffi))
    }

    /// `GetFileVersionInfoSizeExW` (also backs `GetFileVersionInfoSizeW`).
    ///
    /// # Safety
    /// `lpwstr_filename` and optional `lpdw_handle` must follow Win64 pointer contracts.
    pub unsafe fn get_file_version_info_size_ex_w(
        &self,
        dw_flags: u32,
        lpwstr_filename: *const u16,
        lpdw_handle: *mut u32,
    ) -> u32 {
        if !lpdw_handle.is_null() {
            if !is_valid_guest_mut_ptr(lpdw_handle) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                self.record_call(
                    "GetFileVersionInfoSizeExW",
                    "GetFileVersionInfoSizeExW(invalid lpdwHandle) -> 0".to_owned(),
                );
                return 0;
            }
            // SAFETY: `lpdw_handle` passed guest mut-pointer validation.
            unsafe { ptr::write_unaligned(lpdw_handle, 0) };
        }

        let Some(path) = (unsafe { read_guest_wstr_z(lpwstr_filename, MAX_PATH_W_UNITS) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "GetFileVersionInfoSizeExW",
                "GetFileVersionInfoSizeExW(invalid filename) -> 0".to_owned(),
            );
            return 0;
        };

        match self.load_version_resource_block(&path, dw_flags) {
            Ok((block, ffi)) => {
                let len = u32::try_from(block.len()).unwrap_or(0);
                self.set_last_error(ERROR_SUCCESS);
                self.record_call(
                    "GetFileVersionInfoSizeExW",
                    format!(
                        "GetFileVersionInfoSizeExW(flags=0x{dw_flags:x}, path={path}, ver={}) -> {len}",
                        ffi.file_version_string()
                    ),
                );
                len
            }
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "GetFileVersionInfoSizeExW",
                    format!(
                        "GetFileVersionInfoSizeExW(flags=0x{dw_flags:x}, path={path}) -> 0 (err={err})"
                    ),
                );
                0
            }
        }
    }

    /// `GetFileVersionInfoExW` (also backs `GetFileVersionInfoW`).
    ///
    /// # Safety
    /// `lpwstr_filename` must be NUL-terminated UTF-16LE and `lp_data` must hold `dw_len` bytes.
    pub unsafe fn get_file_version_info_ex_w(
        &self,
        dw_flags: u32,
        lpwstr_filename: *const u16,
        _dw_handle: u32,
        dw_len: u32,
        lp_data: *mut c_void,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(lp_data) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "GetFileVersionInfoExW",
                "GetFileVersionInfoExW(invalid lpData) -> FALSE".to_owned(),
            );
            return 0;
        }
        let Some(path) = (unsafe { read_guest_wstr_z(lpwstr_filename, MAX_PATH_W_UNITS) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "GetFileVersionInfoExW",
                "GetFileVersionInfoExW(invalid filename) -> FALSE".to_owned(),
            );
            return 0;
        };
        if dw_len == 0 {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            self.record_call(
                "GetFileVersionInfoExW",
                format!("GetFileVersionInfoExW(path={path}, dwLen=0) -> FALSE"),
            );
            return 0;
        }

        let (block, ffi) = match self.load_version_resource_block(&path, dw_flags) {
            Ok(res) => res,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "GetFileVersionInfoExW",
                    format!("GetFileVersionInfoExW(path={path}) -> FALSE (err={err})"),
                );
                return 0;
            }
        };

        if (dw_len as usize) < block.len() {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            self.record_call(
                "GetFileVersionInfoExW",
                format!(
                    "GetFileVersionInfoExW(path={path}, dwLen={dw_len}, need={}) -> FALSE",
                    block.len()
                ),
            );
            return 0;
        }

        // SAFETY: `lp_data` passed guest mut-pointer check and caller provided `dw_len >= block.len()`.
        unsafe {
            ptr::copy_nonoverlapping(block.as_ptr(), lp_data.cast::<u8>(), block.len());
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "GetFileVersionInfoExW",
            format!(
                "GetFileVersionInfoExW(flags=0x{dw_flags:x}, path={path}, len={}, ver={}) -> TRUE",
                block.len(),
                ffi.file_version_string()
            ),
        );
        1
    }

    /// `VerQueryValueW`: validates `p_block` via [`al_loader::resources::parse_vs_fixed_file_info`]
    /// and resolves `\\`, `\\VarFileInfo\\Translation`, or `\\StringFileInfo\\<lang-cp>\\<key>`.
    ///
    /// # Safety
    /// `p_block`, `lp_sub_block`, `lplp_buffer`, and optional `pu_len` must satisfy Win64 contracts.
    pub unsafe fn ver_query_value_w(
        &self,
        p_block: *const c_void,
        lp_sub_block: *const u16,
        lplp_buffer: *mut *mut c_void,
        pu_len: *mut u32,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(lplp_buffer) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lplp_buffer` passed guest mut-pointer check.
        unsafe { ptr::write_unaligned(lplp_buffer, ptr::null_mut()) };

        if !pu_len.is_null() {
            if !is_valid_guest_mut_ptr(pu_len) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `pu_len` passed guest mut-pointer check.
            unsafe { ptr::write_unaligned(pu_len, 0) };
        }

        if !is_valid_guest_ptr(p_block) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(sub_block) = (unsafe { read_guest_wstr_z(lp_sub_block, MAX_SUB_BLOCK_W_UNITS) })
        else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };

        // SAFETY: `p_block` passed guest pointer check; reading 2-byte `wLength` prefix.
        let w_length = usize::from(unsafe { ptr::read_unaligned(p_block.cast::<u16>()) });
        if w_length < 6 {
            self.set_last_error(ERROR_INVALID_DATA);
            return 0;
        }
        // SAFETY: `VS_VERSIONINFO` `wLength` is bounded by `u16::MAX` (65535 bytes) within `p_block`.
        let block_slice = unsafe { std::slice::from_raw_parts(p_block.cast::<u8>(), w_length) };

        let Ok(decoded) = parse_version_info(block_slice) else {
            self.set_last_error(ERROR_INVALID_DATA);
            self.record_call(
                "VerQueryValueW",
                format!("VerQueryValueW(sub={sub_block}) -> FALSE (invalid VS_VERSIONINFO)"),
            );
            return 0;
        };
        let Some(ffi) = decoded
            .fixed_info
            .or_else(|| parse_vs_fixed_file_info(block_slice).ok())
        else {
            self.set_last_error(ERROR_INVALID_DATA);
            return 0;
        };

        let Some((root_val_off, root_val_bytes, children_start)) =
            inspect_version_node_layout(block_slice, 0, w_length)
        else {
            self.set_last_error(ERROR_INVALID_DATA);
            return 0;
        };

        if sub_block == "\\" {
            if root_val_bytes < VS_FIXEDFILEINFO_SIZE {
                self.set_last_error(ERROR_INVALID_DATA);
                return 0;
            }
            // SAFETY: `root_val_off + VS_FIXEDFILEINFO_SIZE <= w_length` inside caller-owned `p_block`.
            let out_ptr = unsafe { p_block.cast::<u8>().add(root_val_off).cast_mut().cast() };
            // SAFETY: `lplp_buffer` verified writable above.
            unsafe { ptr::write_unaligned(lplp_buffer, out_ptr) };
            if !pu_len.is_null() {
                // SAFETY: `pu_len` verified writable above.
                unsafe { ptr::write_unaligned(pu_len, VS_FIXEDFILEINFO_SIZE as u32) };
            }
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                "VerQueryValueW",
                format!(
                    "VerQueryValueW(sub=\\, ver={}) -> TRUE (52 bytes)",
                    ffi.file_version_string()
                ),
            );
            return 1;
        }

        let Some(segments) = parse_sub_block_segments(&sub_block) else {
            self.set_last_error(ERROR_RESOURCE_NAME_NOT_FOUND);
            return 0;
        };

        let mut node_budget = 0usize;
        let Some((val_off, val_len_units)) = find_version_child_value(
            block_slice,
            children_start,
            w_length,
            &segments,
            0,
            &mut node_budget,
        ) else {
            self.set_last_error(ERROR_RESOURCE_NAME_NOT_FOUND);
            self.record_call(
                "VerQueryValueW",
                format!("VerQueryValueW(sub={sub_block}) -> FALSE (not found)"),
            );
            return 0;
        };

        // SAFETY: `val_off` lies strictly within `block_slice` (`0..w_length`) inside `p_block`.
        let out_ptr = unsafe { p_block.cast::<u8>().add(val_off).cast_mut().cast() };
        // SAFETY: `lplp_buffer` verified writable above.
        unsafe { ptr::write_unaligned(lplp_buffer, out_ptr) };
        if !pu_len.is_null() {
            // SAFETY: `pu_len` verified writable above.
            unsafe { ptr::write_unaligned(pu_len, u32::from(val_len_units)) };
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "VerQueryValueW",
            format!("VerQueryValueW(sub={sub_block}) -> TRUE (len={val_len_units})"),
        );
        1
    }
}

// ---- Bounded `VS_VERSIONINFO` Helpers ----

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_guest_wstr_z(ptr: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller supplies a guest UTF-16LE pointer above `MIN_VALID_GUEST_PTR`.
        let unit = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if unit == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(unit);
    }
    None
}

const fn align4(off: usize) -> usize {
    off.saturating_add(3) & !3
}

fn read_u16_le(slice: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = slice.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

/// Reads a NUL-terminated UTF-16LE string key from `slice[start..end]`, returning `(key, next_off)`.
#[must_use]
pub fn read_utf16_nul_key(slice: &[u8], start: usize, end: usize) -> Option<(String, usize)> {
    let end = end.min(slice.len());
    let mut off = start;
    let mut units = Vec::new();
    while off.checked_add(2)? <= end {
        let unit = read_u16_le(slice, off)?;
        off += 2;
        if unit == 0 {
            return Some((String::from_utf16_lossy(&units), off));
        }
        units.push(unit);
    }
    None
}

/// Validates and decodes a `VS_VERSIONINFO` node header, returning `(val_off, val_bytes, children_start)`.
#[must_use]
pub fn inspect_version_node_layout(
    slice: &[u8],
    node_off: usize,
    parent_end: usize,
) -> Option<(usize, usize, usize)> {
    let node_len = usize::from(read_u16_le(slice, node_off)?);
    let val_len = usize::from(read_u16_le(slice, node_off.checked_add(2)?)?);
    let val_type = read_u16_le(slice, node_off.checked_add(4)?)?;
    if node_len < 6 || val_type > 1 {
        return None;
    }
    let node_end = node_off.checked_add(node_len)?;
    if node_end > parent_end || node_end > slice.len() {
        return None;
    }
    let (_, key_end) = read_utf16_nul_key(slice, node_off + 6, node_end)?;
    let val_off = align4(key_end).min(node_end);
    let val_bytes = if val_type == 1 {
        val_len.checked_mul(2)?
    } else {
        val_len
    };
    let val_end = val_off.checked_add(val_bytes)?;
    if val_end > node_end {
        return None;
    }
    let children_start = align4(val_end).min(node_end);
    Some((val_off, val_bytes, children_start))
}

/// Parses a `VerQueryValueW` sub-block path (such as `\StringFileInfo\040904B0\FileVersion`).
#[must_use]
pub fn parse_sub_block_segments(sub_block: &str) -> Option<Vec<&str>> {
    let trimmed = sub_block.strip_prefix('\\')?;
    if trimmed.is_empty() {
        return None;
    }
    let segments: Vec<&str> = trimmed.split('\\').collect();
    if segments.iter().any(|s| s.is_empty()) || segments.len() > MAX_VERSION_TREE_DEPTH {
        return None;
    }
    Some(segments)
}

/// Walks a bounded `VS_VERSIONINFO` node tree to find the value offset and length for `segments`.
pub fn find_version_child_value(
    slice: &[u8],
    start: usize,
    parent_end: usize,
    segments: &[&str],
    depth: usize,
    budget: &mut usize,
) -> Option<(usize, u16)> {
    let parent_end = parent_end.min(slice.len());
    let target = *segments.get(depth)?;
    let mut cursor = align4(start);
    while cursor.checked_add(6).is_some_and(|end| end <= parent_end) {
        *budget = budget.saturating_add(1);
        if *budget > MAX_VERSION_TREE_NODES {
            return None;
        }
        let c_len = usize::from(read_u16_le(slice, cursor)?);
        let c_val_len = read_u16_le(slice, cursor + 2)?;
        if c_len < 6 {
            return None;
        }
        let c_end = cursor.checked_add(c_len)?;
        if c_end > parent_end {
            return None;
        }
        let (c_key, _) = read_utf16_nul_key(slice, cursor + 6, c_end)?;
        let (val_off, _val_bytes, children_start) =
            inspect_version_node_layout(slice, cursor, parent_end)?;
        if c_key.eq_ignore_ascii_case(target) {
            if depth + 1 == segments.len() {
                return Some((val_off, c_val_len));
            }
            return find_version_child_value(
                slice,
                children_start,
                c_end,
                segments,
                depth + 1,
                budget,
            );
        }
        let next = align4(c_end);
        if next <= cursor {
            return None;
        }
        cursor = next;
    }
    None
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_get_file_version_info_size_w(
    lptstr_filename: *const u16,
    lpdw_handle: *mut u32,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `get_file_version_info_size_ex_w`.
    unsafe {
        ctx.version_rsrc.get_file_version_info_size_ex_w(
            FILE_VER_GET_LOCALISED,
            lptstr_filename,
            lpdw_handle,
        )
    }
});

win64_abi_fn!(hle_get_file_version_info_w(
    lptstr_filename: *const u16,
    dw_handle: u32,
    dw_len: u32,
    lp_data: *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `get_file_version_info_ex_w`.
    unsafe {
        ctx.version_rsrc.get_file_version_info_ex_w(
            FILE_VER_GET_LOCALISED,
            lptstr_filename,
            dw_handle,
            dw_len,
            lp_data,
        )
    }
});

win64_abi_fn!(hle_get_file_version_info_size_ex_w(
    dw_flags: u32,
    lpwstr_filename: *const u16,
    lpdw_handle: *mut u32,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `get_file_version_info_size_ex_w`.
    unsafe {
        ctx.version_rsrc
            .get_file_version_info_size_ex_w(dw_flags, lpwstr_filename, lpdw_handle)
    }
});

win64_abi_fn!(hle_get_file_version_info_ex_w(
    dw_flags: u32,
    lpwstr_filename: *const u16,
    dw_handle: u32,
    dw_len: u32,
    lp_data: *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `get_file_version_info_ex_w`.
    unsafe {
        ctx.version_rsrc.get_file_version_info_ex_w(
            dw_flags,
            lpwstr_filename,
            dw_handle,
            dw_len,
            lp_data,
        )
    }
});

win64_abi_fn!(hle_ver_query_value_w(
    p_block: *const c_void,
    lp_sub_block: *const u16,
    lplp_buffer: *mut *mut c_void,
    pu_len: *mut u32,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `ver_query_value_w`.
    unsafe {
        ctx.version_rsrc
            .ver_query_value_w(p_block, lp_sub_block, lplp_buffer, pu_len)
    }
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "GetFileVersionInfoSizeW" => hle_get_file_version_info_size_w as *const () as usize,
        "GetFileVersionInfoW" => hle_get_file_version_info_w as *const () as usize,
        "GetFileVersionInfoSizeExW" => hle_get_file_version_info_size_ex_w as *const () as usize,
        "GetFileVersionInfoExW" => hle_get_file_version_info_ex_w as *const () as usize,
        "VerQueryValueW" => hle_ver_query_value_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::lookup_win64_os_export;
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use al_loader::resources::{
        IMAGE_DIRECTORY_ENTRY_RESOURCE, VFT_APP, VOS_NT_WINDOWS32, VS_FFI_SIGNATURE,
        VS_FF_PRERELEASE, VS_FF_SPECIALBUILD,
    };
    use al_loader::{
        ImportSymbol, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
        IMAGE_NT_SIGNATURE,
    };
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};

    const IMAGE_RESOURCE_DATA_IS_DIRECTORY: u32 = 0x8000_0000;
    const RESOURCE_DIRECTORY_SIZE: usize = 16;
    const RESOURCE_DIRECTORY_ENTRY_SIZE: usize = 8;

    static ABI_VFS_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn write_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn push_pad4(buf: &mut Vec<u8>) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn build_version_node(
        w_type: u16,
        key: &str,
        value_bytes: &[u8],
        w_value_len: u16,
        children: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&[0u8; 6]);
        for u in key.encode_utf16().chain(std::iter::once(0)) {
            buf.extend_from_slice(&u.to_le_bytes());
        }
        push_pad4(&mut buf);
        buf.extend_from_slice(value_bytes);
        if !children.is_empty() {
            push_pad4(&mut buf);
            for child in children {
                push_pad4(&mut buf);
                buf.extend_from_slice(child);
            }
        }
        let total_len = u16::try_from(buf.len()).expect("version node fits u16");
        write_u16(&mut buf, 0, total_len);
        write_u16(&mut buf, 2, w_value_len);
        write_u16(&mut buf, 4, w_type);
        buf
    }

    fn build_utf16_string_node(key: &str, value: &str) -> Vec<u8> {
        let units: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
        let mut val_bytes = Vec::with_capacity(units.len() * 2);
        for u in &units {
            val_bytes.extend_from_slice(&u.to_le_bytes());
        }
        build_version_node(1, key, &val_bytes, units.len() as u16, &[])
    }

    fn build_synthetic_vs_version_info() -> Vec<u8> {
        let mut ffi_bytes = Vec::with_capacity(VS_FIXEDFILEINFO_SIZE);
        let file_ms = (3u32 << 16) | 1u32;
        let file_ls = (4u32 << 16) | 98u32;
        let prod_ms = (3u32 << 16) | 1u32;
        let prod_ls = 0u32;
        for word in [
            VS_FFI_SIGNATURE,
            0x0001_0000,
            file_ms,
            file_ls,
            prod_ms,
            prod_ls,
            0x3Fu32,
            VS_FF_PRERELEASE | VS_FF_SPECIALBUILD,
            VOS_NT_WINDOWS32,
            VFT_APP,
            0u32,
            0u32,
            0u32,
        ] {
            ffi_bytes.extend_from_slice(&word.to_le_bytes());
        }

        let str_desc = build_utf16_string_node("FileDescription", "AnotherLayer Test Host");
        let str_prod = build_utf16_string_node("ProductName", "AnotherLayer Runtime");
        let str_table = build_version_node(1, "040904b0", &[], 0, &[str_desc, str_prod]);
        let string_file_info = build_version_node(1, "StringFileInfo", &[], 0, &[str_table]);

        let mut trans_bytes = Vec::with_capacity(4);
        trans_bytes.extend_from_slice(&0x0409u16.to_le_bytes());
        trans_bytes.extend_from_slice(&0x04B0u16.to_le_bytes());
        let trans_var = build_version_node(0, "Translation", &trans_bytes, 4, &[]);
        let var_file_info = build_version_node(1, "VarFileInfo", &[], 0, &[trans_var]);

        build_version_node(
            0,
            "VS_VERSION_INFO",
            &ffi_bytes,
            VS_FIXEDFILEINFO_SIZE as u16,
            &[string_file_info, var_file_info],
        )
    }

    fn build_synthetic_pe64_with_rt_version(ver_blob: Option<&[u8]>) -> Vec<u8> {
        let rsrc_rva = 0x2000u32;
        let rsrc_bytes = if let Some(blob) = ver_blob {
            let mut r = vec![0u8; 3 * (RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE)];
            let root = 0usize;
            let name_dir = RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE;
            let lang_dir = 2 * (RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);

            // Root -> RT_VERSION (16)
            write_u16(&mut r, root + 14, 1);
            write_u32(&mut r, root + 16, RT_VERSION);
            write_u32(
                &mut r,
                root + 20,
                IMAGE_RESOURCE_DATA_IS_DIRECTORY | (name_dir as u32),
            );

            // Name -> ID 1
            write_u16(&mut r, name_dir + 14, 1);
            write_u32(&mut r, name_dir + 16, 1);
            write_u32(
                &mut r,
                name_dir + 20,
                IMAGE_RESOURCE_DATA_IS_DIRECTORY | (lang_dir as u32),
            );

            // Lang -> 0x0409 (en-US)
            let data_entry_off = r.len();
            r.extend_from_slice(&[0u8; 16]);
            let data_off = r.len();
            r.extend_from_slice(blob);

            write_u16(&mut r, lang_dir + 14, 1);
            write_u32(&mut r, lang_dir + 16, 0x0409);
            write_u32(&mut r, lang_dir + 20, data_entry_off as u32);

            write_u32(&mut r, data_entry_off, rsrc_rva + (data_off as u32));
            write_u32(&mut r, data_entry_off + 4, blob.len() as u32);
            write_u32(&mut r, data_entry_off + 8, 1200);
            r
        } else {
            Vec::new()
        };

        let has_rsrc = !rsrc_bytes.is_empty();
        let raw_len = if has_rsrc {
            rsrc_bytes.len().div_ceil(0x200) * 0x200
        } else {
            0x200
        };
        let mut pe_bytes = vec![0u8; 0x400 + raw_len];
        write_u16(&mut pe_bytes, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut pe_bytes, 0x3C, 0x80);
        write_u32(&mut pe_bytes, 0x80, IMAGE_NT_SIGNATURE);

        let coff = 0x84usize;
        write_u16(&mut pe_bytes, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut pe_bytes, coff + 2, 1);
        write_u16(&mut pe_bytes, coff + 16, 240);
        write_u16(&mut pe_bytes, coff + 18, 0x2022);

        let opt = coff + 20;
        write_u16(&mut pe_bytes, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u64(&mut pe_bytes, opt + 24, 0x1_4000_0000);
        write_u32(&mut pe_bytes, opt + 32, 0x1000);
        write_u32(&mut pe_bytes, opt + 36, 0x200);
        write_u32(&mut pe_bytes, opt + 56, 0x3000);
        write_u32(&mut pe_bytes, opt + 60, 0x400);
        write_u32(&mut pe_bytes, opt + 108, 16);

        if has_rsrc {
            let dd_rsrc = opt + 112 + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8;
            write_u32(&mut pe_bytes, dd_rsrc, rsrc_rva);
            write_u32(&mut pe_bytes, dd_rsrc + 4, rsrc_bytes.len() as u32);
        }

        let sec = opt + 240;
        pe_bytes[sec..sec + 5].copy_from_slice(b".rsrc");
        write_u32(
            &mut pe_bytes,
            sec + 8,
            if has_rsrc {
                rsrc_bytes.len() as u32
            } else {
                0x10
            },
        );
        write_u32(&mut pe_bytes, sec + 12, rsrc_rva);
        write_u32(&mut pe_bytes, sec + 16, raw_len as u32);
        write_u32(&mut pe_bytes, sec + 20, 0x400);
        write_u32(&mut pe_bytes, sec + 36, 0x4000_0040);

        if has_rsrc {
            pe_bytes[0x400..0x400 + rsrc_bytes.len()].copy_from_slice(&rsrc_bytes);
        }
        pe_bytes
    }

    fn make_temp_sandbox_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "al_version_rsrc_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp sandbox dir");
        root
    }

    struct ScopedVersionVfs {
        root: PathBuf,
    }

    impl ScopedVersionVfs {
        fn new(tag: &str) -> (Self, Arc<VfsRouter>) {
            let root = make_temp_sandbox_dir(tag);
            let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0xA000))));
            vfs.mount_root("T:\\", &root).expect("mount T:\\");
            default_os_ext().version_rsrc.attach_vfs(Arc::clone(&vfs));
            (Self { root }, vfs)
        }
    }

    impl Drop for ScopedVersionVfs {
        fn drop(&mut self) {
            default_os_ext().version_rsrc.clear_vfs();
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn resolver_and_win64_export_lookup_cover_all_5_version_symbols() {
        let syms = [
            "GetFileVersionInfoSizeW",
            "GetFileVersionInfoW",
            "GetFileVersionInfoSizeExW",
            "GetFileVersionInfoExW",
            "VerQueryValueW",
        ];
        for dll in ["version.dll", "api-ms-win-core-version-l1-1-0.dll"] {
            for sym in syms {
                assert_eq!(
                    classify_import(
                        dll,
                        &ImportSymbol::ByName {
                            hint: 0,
                            name: sym.to_owned(),
                        },
                    ),
                    ImportResolution::HleImplemented,
                    "classification mismatch for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing lookup_win64_os_export for {dll}!{sym}"
                );
            }
            assert!(lookup_win64_os_export(dll, "NonExistentVersionSym").is_none());
        }
        assert_eq!(
            classify_import(
                "version.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "VerFindFileW".to_owned(),
                },
            ),
            ImportResolution::NativeHostForward
        );
    }

    #[test]
    fn version_rsrc_sandbox_vfs_and_error_handling() {
        let state = VersionRsrcState::new();
        let w_valid = wide_z("T:\\sample.exe");
        let w_escape = wide_z("T:\\..\\outside.exe");
        let w_unc = wide_z("\\\\server\\share\\sample.exe");
        let w_unmounted = wide_z("C:\\Windows\\System32\\kernel32.dll");
        let w_no_rsrc = wide_z("T:\\no_rsrc.exe");
        let w_bad_pe = wide_z("T:\\not_pe.bin");

        let mut handle = 0xDEADu32;
        unsafe {
            // No VFS attached yet -> fails cleanly without host escape.
            assert_eq!(
                state.get_file_version_info_size_ex_w(
                    FILE_VER_GET_LOCALISED,
                    w_valid.as_ptr(),
                    &mut handle
                ),
                0
            );
            assert_eq!(handle, 0);
            assert_eq!(state.last_error(), ERROR_FILE_NOT_FOUND);
        }

        let dir = make_temp_sandbox_dir("isolated");
        let ver_blob = build_synthetic_vs_version_info();
        let pe_with_ver = build_synthetic_pe64_with_rt_version(Some(&ver_blob));
        let pe_without_ver = build_synthetic_pe64_with_rt_version(None);
        fs::write(dir.join("sample.exe"), &pe_with_ver).unwrap();
        fs::write(dir.join("no_rsrc.exe"), &pe_without_ver).unwrap();
        fs::write(dir.join("not_pe.bin"), b"NOT_A_PE_BINARY").unwrap();

        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0xB000))));
        vfs.mount_root("T:\\", &dir).unwrap();
        state.attach_vfs(vfs);

        unsafe {
            // Sandbox escapes and missing files fail cleanly.
            for bad_path in [w_escape.as_ptr(), w_unc.as_ptr(), w_unmounted.as_ptr()] {
                assert_eq!(
                    state.get_file_version_info_size_ex_w(
                        FILE_VER_GET_LOCALISED,
                        bad_path,
                        ptr::null_mut()
                    ),
                    0
                );
                assert_eq!(state.last_error(), ERROR_FILE_NOT_FOUND);
            }

            // PE without RT_VERSION and non-PE fail with distinct Win32 codes.
            assert_eq!(
                state.get_file_version_info_size_ex_w(
                    FILE_VER_GET_LOCALISED,
                    w_no_rsrc.as_ptr(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_TYPE_NOT_FOUND);

            assert_eq!(
                state.get_file_version_info_size_ex_w(
                    FILE_VER_GET_LOCALISED,
                    w_bad_pe.as_ptr(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_BAD_EXE_FORMAT);

            // Insufficient buffer fails cleanly with ERROR_INSUFFICIENT_BUFFER.
            let mut small = [0u8; 16];
            assert_eq!(
                state.get_file_version_info_ex_w(
                    FILE_VER_GET_LOCALISED,
                    w_valid.as_ptr(),
                    0,
                    small.len() as u32,
                    small.as_mut_ptr().cast()
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);

            // Corrupted VS_VERSIONINFO buffer rejected by VerQueryValueW.
            let mut corrupted = ver_blob.clone();
            corrupted[40] ^= 0xFF;
            let w_root = wide_z("\\");
            let mut out_ptr: *mut c_void = 1usize as *mut c_void;
            let mut out_len = 99u32;
            assert_eq!(
                state.ver_query_value_w(
                    corrupted.as_ptr().cast(),
                    w_root.as_ptr(),
                    &mut out_ptr,
                    &mut out_len
                ),
                0
            );
            assert!(out_ptr.is_null());
            assert_eq!(out_len, 0);
            assert_eq!(state.last_error(), ERROR_INVALID_DATA);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn win64_os_ext_version_dll_abi_round_trip_on_synthetic_pe64() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_VFS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (scoped, _vfs) = ScopedVersionVfs::new("abi");

        let ver_blob = build_synthetic_vs_version_info();
        let pe_bytes = build_synthetic_pe64_with_rt_version(Some(&ver_blob));
        fs::write(scoped.root.join("app.exe"), &pe_bytes).expect("write synthetic PE64");

        let fn_size_w: abi_fn!(fn(*const u16, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("version.dll", "GetFileVersionInfoSizeW").unwrap() as usize,
            )
        };
        let fn_info_w: abi_fn!(fn(*const u16, u32, u32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("version.dll", "GetFileVersionInfoW").unwrap() as usize,
            )
        };
        let fn_size_ex_w: abi_fn!(fn(u32, *const u16, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("version.dll", "GetFileVersionInfoSizeExW").unwrap()
                    as usize,
            )
        };
        let fn_info_ex_w: abi_fn!(fn(u32, *const u16, u32, u32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("version.dll", "GetFileVersionInfoExW").unwrap() as usize,
            )
        };
        let fn_query_w: abi_fn!(fn(*const c_void, *const u16, *mut *mut c_void, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("version.dll", "VerQueryValueW").unwrap() as usize,
            )
        };

        let w_path = wide_z("T:\\app.exe");
        let w_root = wide_z("\\");
        let w_trans = wide_z("\\VarFileInfo\\Translation");
        let w_prod = wide_z("\\StringFileInfo\\040904b0\\ProductName");
        let w_missing = wide_z("\\StringFileInfo\\040904b0\\MissingKey");

        unsafe {
            let mut handle = 0x1234_5678u32;
            let size = fn_size_w(w_path.as_ptr(), &mut handle);
            assert_eq!(handle, 0);
            assert_eq!(size as usize, ver_blob.len());

            let mut buf = vec![0u8; size as usize];
            assert_eq!(
                fn_info_w(w_path.as_ptr(), handle, size, buf.as_mut_ptr().cast()),
                1
            );

            // Query root VS_FIXEDFILEINFO ("\\") and cross-check against al-loader parser.
            let mut ffi_ptr: *mut c_void = ptr::null_mut();
            let mut ffi_len = 0u32;
            assert_eq!(
                fn_query_w(
                    buf.as_ptr().cast(),
                    w_root.as_ptr(),
                    &mut ffi_ptr,
                    &mut ffi_len
                ),
                1
            );
            assert_eq!(ffi_len as usize, VS_FIXEDFILEINFO_SIZE);
            assert!(!ffi_ptr.is_null());

            let raw_ffi = std::slice::from_raw_parts(ffi_ptr.cast::<u8>(), VS_FIXEDFILEINFO_SIZE);
            let sig = u32::from_le_bytes(raw_ffi[0..4].try_into().unwrap());
            let file_ms = u32::from_le_bytes(raw_ffi[8..12].try_into().unwrap());
            let file_ls = u32::from_le_bytes(raw_ffi[12..16].try_into().unwrap());
            let prod_ms = u32::from_le_bytes(raw_ffi[16..20].try_into().unwrap());
            let prod_ls = u32::from_le_bytes(raw_ffi[20..24].try_into().unwrap());
            assert_eq!(sig, VS_FFI_SIGNATURE);
            let parsed_ffi = parse_vs_fixed_file_info(&buf).expect("parse_vs_fixed_file_info");
            assert_eq!(parsed_ffi.file_version(), (3, 1, 4, 98));
            assert_eq!(parsed_ffi.product_version(), (3, 1, 0, 0));
            assert_eq!(file_ms, parsed_ffi.file_version_ms);
            assert_eq!(file_ls, parsed_ffi.file_version_ls);
            assert_eq!(prod_ms, parsed_ffi.product_version_ms);
            assert_eq!(prod_ls, parsed_ffi.product_version_ls);

            // Query ExW variants + Translation + StringFileInfo string + missing key.
            let mut handle_ex = 7u32;
            let size_ex = fn_size_ex_w(FILE_VER_GET_NEUTRAL, w_path.as_ptr(), &mut handle_ex);
            assert_eq!(handle_ex, 0);
            assert_eq!(size_ex, size);
            let mut buf_ex = vec![0u8; size_ex as usize];
            assert_eq!(
                fn_info_ex_w(
                    FILE_VER_GET_NEUTRAL,
                    w_path.as_ptr(),
                    handle_ex,
                    size_ex,
                    buf_ex.as_mut_ptr().cast()
                ),
                1
            );

            let mut trans_ptr: *mut c_void = ptr::null_mut();
            let mut trans_len = 0u32;
            assert_eq!(
                fn_query_w(
                    buf_ex.as_ptr().cast(),
                    w_trans.as_ptr(),
                    &mut trans_ptr,
                    &mut trans_len
                ),
                1
            );
            assert_eq!(trans_len, 4);
            let trans_bytes = std::slice::from_raw_parts(trans_ptr.cast::<u8>(), 4);
            assert_eq!(u16::from_le_bytes([trans_bytes[0], trans_bytes[1]]), 0x0409);
            assert_eq!(u16::from_le_bytes([trans_bytes[2], trans_bytes[3]]), 0x04B0);

            let mut str_ptr: *mut c_void = ptr::null_mut();
            let mut str_cch = 0u32;
            assert_eq!(
                fn_query_w(
                    buf_ex.as_ptr().cast(),
                    w_prod.as_ptr(),
                    &mut str_ptr,
                    &mut str_cch
                ),
                1
            );
            let units = std::slice::from_raw_parts(str_ptr.cast::<u16>(), str_cch as usize);
            assert_eq!(
                String::from_utf16_lossy(units).trim_end_matches('\0'),
                "AnotherLayer Runtime"
            );

            let mut miss_ptr: *mut c_void = 1usize as *mut c_void;
            let mut miss_len = 77u32;
            assert_eq!(
                fn_query_w(
                    buf_ex.as_ptr().cast(),
                    w_missing.as_ptr(),
                    &mut miss_ptr,
                    &mut miss_len
                ),
                0
            );
            assert!(miss_ptr.is_null());
            assert_eq!(miss_len, 0);
        }
    }
}
