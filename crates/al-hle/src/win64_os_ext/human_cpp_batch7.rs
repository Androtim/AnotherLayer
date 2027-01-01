//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch7`) closing
//! real-world gaps surfaced by official prebuilt Win64 multi-runtime binaries
//! (Google `libwebp` `cwebp.exe`/`dwebp.exe`, `yq.exe`, and `pandoc.exe` 3.15):
//! - `shlwapi.dll`: VFS-backed streaming `IStream` via `SHCreateStreamOnFileW`,
//!   `SHCreateStreamOnFileA`, and `SHCreateStreamOnFileEx`.
//! - `rpcrt4.dll`: `UuidToStringW` and `RpcStringFreeW` (RFC 4122 formatting).
//! - `ucrtbase.dll` / `msvcrt.dll`: `_ctime64` (thread-local 26-byte ASCII UTC
//!   formatter) and `_creat` (safe sandbox error fallback when CRT fd table is
//!   owned outside `al-hle`).
//! - `advapi32.dll`: `RegQueryValueW`, `RegReplaceKeyW`, `RegRestoreKeyW`,
//!   `RegUnLoadKeyW` (sandboxed registry boundary, zero host registry access).
//! - `kernel32.dll` / `kernelbase.dll`: `DefineDosDeviceW`,
//!   `DeleteTimerQueueEx`, `SetFileApisToANSI`, `SetHandleCount`,
//!   `SetSystemTimeAdjustment`, `SetVolumeLabelW`, `VirtualAllocExNuma`,
//!   `WriteConsoleInputA`.
//! - `user32.dll`: `ExitWindowsEx`.
//!
//! Built strictly from public Microsoft Win32 / COM / UCRT / RFC 4122 specs
//! with zero external crates and zero host sandbox escapes.

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, E_INVALIDARG,
    E_NOINTERFACE, E_POINTER, S_FALSE, S_OK,
};
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const RPCRT4_DLL: &str = "rpcrt4.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
const ERROR_ALREADY_EXISTS: u32 = 183;
const RPC_S_OK: i32 = 0;
const RPC_S_INVALID_ARG: i32 = 87;
const RPC_S_INVALID_STRING_UUID: i32 = 1705;

const STGM_WRITE: u32 = 0x0000_0001;
const STGM_READWRITE: u32 = 0x0000_0002;
const STGM_CREATE: u32 = 0x0000_1000;
const STGTY_STREAM: u32 = 2;
const STATFLAG_NONAME: u32 = 1;

const STG_E_INVALIDFUNCTION: i32 = 0x8003_0001u32 as i32;
const STG_E_ACCESSDENIED: i32 = 0x8003_0005u32 as i32;
const STG_E_SEEKERROR: i32 = 0x8003_0019u32 as i32;
const STG_E_INVALIDPOINTER: i32 = 0x8003_0009u32 as i32;
const STG_E_MEDIUMFULL: i32 = 0x8003_0070u32 as i32;
const HRESULT_ERROR_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;
const HRESULT_ERROR_ACCESS_DENIED: i32 = 0x8007_0005u32 as i32;
const HRESULT_ERROR_FILE_EXISTS: i32 = 0x8007_0050u32 as i32;
const HRESULT_ERROR_ALREADY_EXISTS: i32 = 0x8007_00B7u32 as i32;

const IID_IUNKNOWN_BYTES: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_ISEQUENTIALSTREAM_BYTES: [u8; 16] = [
    0x30, 0x3A, 0x73, 0x0C, 0x1C, 0x2A, 0xCE, 0x11, 0xAD, 0xE5, 0x00, 0xAA, 0x00, 0x44, 0x77, 0x3D,
];
const IID_ISTREAM_BYTES: [u8; 16] = [
    0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];

#[cfg(target_arch = "x86_64")]
macro_rules! hcb7_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch7`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb7_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch7`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type StreamWriteFn = unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type StreamWriteFn = unsafe extern "system" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

#[inline]
fn guid_matches(ptr: *const Guid, expected: &[u8; 16]) -> bool {
    if !is_valid_ptr(ptr) {
        return false;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 16) };
    bytes == expected
}

// ---- 1. VFS-backed streaming COM IStream (shlwapi.dll) ----

#[repr(C)]
struct FileComStream {
    vtbl: *const usize,
    refs: AtomicU32,
    file: Mutex<File>,
    writable: bool,
    grf_mode: u32,
    name: String,
}

hcb7_abi_fn!(hle_file_stream_qi(
    this: *mut FileComStream,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if !is_valid_ptr(this) || !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    if guid_matches(riid, &IID_IUNKNOWN_BYTES)
        || guid_matches(riid, &IID_ISEQUENTIALSTREAM_BYTES)
        || guid_matches(riid, &IID_ISTREAM_BYTES)
    {
        unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) };
        unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
        return S_OK;
    }
    E_NOINTERFACE
});

hcb7_abi_fn!(hle_file_stream_add_ref(this: *mut FileComStream) -> u32 {
    if !is_valid_ptr(this) {
        return 0;
    }
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed).saturating_add(1) }
});

hcb7_abi_fn!(hle_file_stream_release(this: *mut FileComStream) -> u32 {
    if !is_valid_ptr(this) {
        return 0;
    }
    let prev = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) };
    if prev <= 1 {
        // SAFETY: `this` was allocated via `Box::into_raw` in `create_file_stream_from_str`.
        unsafe { drop(Box::from_raw(this)) };
        return 0;
    }
    prev - 1
});

hcb7_abi_fn!(hle_file_stream_read(
    this: *mut FileComStream,
    pv: *mut u8,
    cb: u32,
    pcb_read: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, 0) };
    }
    if !is_valid_ptr(this) || (cb > 0 && !is_valid_mut_ptr(pv)) {
        return STG_E_INVALIDPOINTER;
    }
    if cb == 0 {
        return S_OK;
    }
    let mut f = unsafe { (*this).file.lock().unwrap_or_else(std::sync::PoisonError::into_inner) };
    let dst = unsafe { std::slice::from_raw_parts_mut(pv, cb as usize) };
    let mut total = 0usize;
    while total < dst.len() {
        match f.read(&mut dst[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return STG_E_ACCESSDENIED,
        }
    }
    if is_valid_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, total as u32) };
    }
    if total < cb as usize {
        S_FALSE
    } else {
        S_OK
    }
});

hcb7_abi_fn!(hle_file_stream_write(
    this: *mut FileComStream,
    pv: *const u8,
    cb: u32,
    pcb_written: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, 0) };
    }
    if !is_valid_ptr(this) || (cb > 0 && !is_valid_ptr(pv)) {
        return STG_E_INVALIDPOINTER;
    }
    let stream = unsafe { &*this };
    if !stream.writable {
        return STG_E_ACCESSDENIED;
    }
    if cb == 0 {
        return S_OK;
    }
    let mut f = stream
        .file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let src = unsafe { std::slice::from_raw_parts(pv, cb as usize) };
    if f.write_all(src).is_err() {
        return STG_E_MEDIUMFULL;
    }
    if is_valid_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, cb) };
    }
    S_OK
});

hcb7_abi_fn!(hle_file_stream_seek(
    this: *mut FileComStream,
    dlib_move: i64,
    dw_origin: u32,
    plib_new_position: *mut u64,
) -> i32 {
    if !is_valid_ptr(this) {
        return E_INVALIDARG;
    }
    let from = match dw_origin {
        0 => SeekFrom::Start(if dlib_move < 0 {
            return STG_E_SEEKERROR;
        } else {
            dlib_move as u64
        }),
        1 => SeekFrom::Current(dlib_move),
        2 => SeekFrom::End(dlib_move),
        _ => return STG_E_INVALIDFUNCTION,
    };
    let mut f = unsafe { (*this).file.lock().unwrap_or_else(std::sync::PoisonError::into_inner) };
    match f.seek(from) {
        Ok(pos) => {
            if is_valid_mut_ptr(plib_new_position) {
                unsafe { ptr::write_unaligned(plib_new_position, pos) };
            }
            S_OK
        }
        Err(_) => STG_E_SEEKERROR,
    }
});

hcb7_abi_fn!(hle_file_stream_set_size(this: *mut FileComStream, lib_new_size: u64) -> i32 {
    if !is_valid_ptr(this) {
        return E_INVALIDARG;
    }
    let stream = unsafe { &*this };
    if !stream.writable {
        return STG_E_ACCESSDENIED;
    }
    let f = stream
        .file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if f.set_len(lib_new_size).is_ok() {
        S_OK
    } else {
        STG_E_MEDIUMFULL
    }
});

hcb7_abi_fn!(hle_file_stream_copy_to(
    this: *mut FileComStream,
    pstm: *mut c_void,
    cb: u64,
    pcb_read: *mut u64,
    pcb_written: *mut u64,
) -> i32 {
    if is_valid_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, 0) };
    }
    if is_valid_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, 0) };
    }
    if !is_valid_ptr(this) || !is_valid_ptr(pstm) {
        return STG_E_INVALIDPOINTER;
    }
    let vtbl = unsafe { *pstm.cast::<*const usize>() };
    if !is_valid_ptr(vtbl) {
        return STG_E_INVALIDPOINTER;
    }
    let write_addr = unsafe { *vtbl.add(4) };
    if write_addr == 0 {
        return STG_E_INVALIDPOINTER;
    }
    let write_fn: StreamWriteFn = unsafe { std::mem::transmute(write_addr) };

    let mut f = unsafe { (*this).file.lock().unwrap_or_else(std::sync::PoisonError::into_inner) };
    let mut buf = [0u8; 16 * 1024];
    let mut remaining = cb;
    let mut total_read = 0u64;
    let mut total_written = 0u64;
    while remaining > 0 {
        let want = (remaining.min(buf.len() as u64)) as usize;
        let got = match f.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return STG_E_ACCESSDENIED,
        };
        total_read += got as u64;
        remaining -= got as u64;
        let mut written = 0u32;
        let hr = unsafe { write_fn(pstm, buf.as_ptr(), got as u32, &mut written) };
        total_written += u64::from(written);
        if hr < 0 {
            if is_valid_mut_ptr(pcb_read) {
                unsafe { ptr::write_unaligned(pcb_read, total_read) };
            }
            if is_valid_mut_ptr(pcb_written) {
                unsafe { ptr::write_unaligned(pcb_written, total_written) };
            }
            return hr;
        }
    }
    if is_valid_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, total_read) };
    }
    if is_valid_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, total_written) };
    }
    S_OK
});

hcb7_abi_fn!(hle_file_stream_commit(this: *mut FileComStream, _flags: u32) -> i32 {
    if !is_valid_ptr(this) {
        return E_INVALIDARG;
    }
    let stream = unsafe { &*this };
    if !stream.writable {
        return S_OK;
    }
    let mut f = stream
        .file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if f.flush().is_ok() {
        S_OK
    } else {
        STG_E_MEDIUMFULL
    }
});

hcb7_abi_fn!(hle_file_stream_revert(_this: *mut FileComStream) -> i32 { S_OK });

hcb7_abi_fn!(hle_file_stream_lock(
    _this: *mut FileComStream,
    _offset: u64,
    _cb: u64,
    _lock_type: u32,
) -> i32 {
    STG_E_INVALIDFUNCTION
});

hcb7_abi_fn!(hle_file_stream_stat(
    this: *mut FileComStream,
    pstatstg: *mut u8,
    grf_statflag: u32,
) -> i32 {
    if !is_valid_ptr(this) || !is_valid_mut_ptr(pstatstg) {
        return STG_E_INVALIDPOINTER;
    }
    let stream = unsafe { &*this };
    let size = stream
        .file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .metadata()
        .map(|m| m.len())
        .unwrap_or(0);
    // Win64 STATSTG is 80 bytes:
    //   0: pwcsName (*mut u16), 8: type (u32), 16: cbSize (u64),
    //   24: mtime, 32: ctime, 40: atime, 48: grfMode (u32), 52: grfLocksSupported (u32).
    unsafe {
        ptr::write_bytes(pstatstg, 0, 80);
        if (grf_statflag & STATFLAG_NONAME) == 0 {
            let mut wide: Vec<u16> = stream.name.encode_utf16().collect();
            wide.push(0);
            let bytes = wide.len().saturating_mul(2);
            let mem = default_os_ext().com.task_mem_alloc(bytes, None);
            if !mem.is_null() {
                ptr::copy_nonoverlapping(wide.as_ptr(), mem.cast::<u16>(), wide.len());
                ptr::write_unaligned(pstatstg.cast::<*mut u16>(), mem.cast::<u16>());
            }
        }
        ptr::write_unaligned(pstatstg.add(8).cast::<u32>(), STGTY_STREAM);
        ptr::write_unaligned(pstatstg.add(16).cast::<u64>(), size);
        ptr::write_unaligned(pstatstg.add(48).cast::<u32>(), stream.grf_mode);
    }
    S_OK
});

hcb7_abi_fn!(hle_file_stream_clone(_this: *mut FileComStream, ppstm: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(ppstm) {
        unsafe { ptr::write_unaligned(ppstm, ptr::null_mut()) };
    }
    super::E_NOTIMPL
});

fn file_stream_vtable() -> *const usize {
    static VTABLE: OnceLock<[usize; 14]> = OnceLock::new();
    VTABLE
        .get_or_init(|| {
            [
                hle_file_stream_qi as *const () as usize,
                hle_file_stream_add_ref as *const () as usize,
                hle_file_stream_release as *const () as usize,
                hle_file_stream_read as *const () as usize,
                hle_file_stream_write as *const () as usize,
                hle_file_stream_seek as *const () as usize,
                hle_file_stream_set_size as *const () as usize,
                hle_file_stream_copy_to as *const () as usize,
                hle_file_stream_commit as *const () as usize,
                hle_file_stream_revert as *const () as usize,
                hle_file_stream_lock as *const () as usize,
                hle_file_stream_lock as *const () as usize, // UnlockRegion
                hle_file_stream_stat as *const () as usize,
                hle_file_stream_clone as *const () as usize,
            ]
        })
        .as_ptr()
}

/// Shared sandboxed VFS-backed `IStream` factory for `SHCreateStreamOnFileW/A/Ex`.
///
/// # Safety
/// `pp_stm` must be a valid writable guest pointer if non-null.
pub(crate) unsafe fn create_file_stream_from_str(
    guest_path: &str,
    grf_mode: u32,
    f_create: bool,
    pp_stm: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_stm) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_stm, ptr::null_mut());
    if guest_path.is_empty() {
        return E_INVALIDARG;
    }
    let Some(vfs) = default_os_ext().shell.attached_vfs() else {
        return HRESULT_ERROR_FILE_NOT_FOUND;
    };
    let Ok((_root, host_path)) = vfs.resolve_guest_path(guest_path) else {
        return HRESULT_ERROR_ACCESS_DENIED;
    };
    if host_path.is_dir() {
        return STG_E_ACCESSDENIED;
    }

    let access = grf_mode & 0x3;
    let writable = access == STGM_WRITE || access == STGM_READWRITE;
    let readable = access != STGM_WRITE;
    let want_create = f_create || (grf_mode & STGM_CREATE) != 0;

    if !want_create && !host_path.exists() {
        return HRESULT_ERROR_FILE_NOT_FOUND;
    }

    let mut opts = OpenOptions::new();
    opts.read(readable).write(writable);
    if want_create {
        if !writable {
            return STG_E_ACCESSDENIED;
        }
        opts.create(true).truncate(true);
    }

    let file = match opts.open(&host_path) {
        Ok(f) => f,
        Err(e) => {
            return match e.kind() {
                std::io::ErrorKind::NotFound => HRESULT_ERROR_FILE_NOT_FOUND,
                std::io::ErrorKind::PermissionDenied => HRESULT_ERROR_ACCESS_DENIED,
                std::io::ErrorKind::AlreadyExists => HRESULT_ERROR_ALREADY_EXISTS,
                _ if e.raw_os_error() == Some(ERROR_ALREADY_EXISTS as i32) => {
                    HRESULT_ERROR_FILE_EXISTS
                }
                _ => STG_E_ACCESSDENIED,
            };
        }
    };

    let obj = Box::into_raw(Box::new(FileComStream {
        vtbl: file_stream_vtable(),
        refs: AtomicU32::new(1),
        file: Mutex::new(file),
        writable,
        grf_mode,
        name: guest_path.to_string(),
    }))
    .cast::<c_void>();
    ptr::write_unaligned(pp_stm, obj);
    S_OK
}

/// Shared wide-string helper for `SHCreateStreamOnFileW` and `SHCreateStreamOnFileEx`.
///
/// # Safety
/// Caller must pass valid guest pointers conforming to `shlwapi.h`.
pub(crate) unsafe fn create_file_stream_on_path_w(
    psz_file: *const u16,
    grf_mode: u32,
    f_create: bool,
    pp_stm: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_stm) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_stm, ptr::null_mut());
    let Some(path) = read_wstr_bounded(psz_file, 32_768) else {
        return E_POINTER;
    };
    create_file_stream_from_str(&path, grf_mode, f_create, pp_stm)
}

hcb7_abi_fn!(pub hle_sh_create_stream_on_file_a(
    psz_file: *const u8,
    grf_mode: u32,
    pp_stm: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_stm) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_stm, ptr::null_mut()) };
    let Some(path) = (unsafe { read_cstr_bounded(psz_file, 32_768) }) else {
        return E_POINTER;
    };
    unsafe { create_file_stream_from_str(&path, grf_mode, false, pp_stm) }
});

// ---- 2. rpcrt4.dll UUID string helpers (RFC 4122) ----

fn rpc_uuid_allocs() -> &'static Mutex<BTreeMap<usize, Box<[u16]>>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, Box<[u16]>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub(super) fn format_uuid_rfc4122(g: &Guid) -> String {
    format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

hcb7_abi_fn!(pub hle_uuid_to_string_w(
    uuid: *const Guid,
    string_uuid: *mut *mut u16,
) -> i32 {
    if !is_valid_mut_ptr(string_uuid) {
        return RPC_S_INVALID_ARG;
    }
    unsafe { ptr::write_unaligned(string_uuid, ptr::null_mut()) };
    if !is_valid_ptr(uuid) {
        return RPC_S_INVALID_ARG;
    }
    let g = unsafe { ptr::read_unaligned(uuid) };
    let text = format_uuid_rfc4122(&g);
    let mut wide: Vec<u16> = text.encode_utf16().collect();
    wide.push(0);
    let mut boxed = wide.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    rpc_uuid_allocs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize, boxed);
    unsafe { ptr::write_unaligned(string_uuid, ptr) };
    RPC_S_OK
});

fn parse_uuid_rfc4122(s: &str) -> Option<Guid> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    let data1 = u32::from_str_radix(&s[0..8], 16).ok()?;
    let data2 = u16::from_str_radix(&s[9..13], 16).ok()?;
    let data3 = u16::from_str_radix(&s[14..18], 16).ok()?;
    let d4_0 = u8::from_str_radix(&s[19..21], 16).ok()?;
    let d4_1 = u8::from_str_radix(&s[21..23], 16).ok()?;
    let mut data4 = [d4_0, d4_1, 0, 0, 0, 0, 0, 0];
    for i in 0..6 {
        let start = 24 + i * 2;
        data4[2 + i] = u8::from_str_radix(&s[start..start + 2], 16).ok()?;
    }
    Some(Guid {
        data1,
        data2,
        data3,
        data4,
    })
}

hcb7_abi_fn!(pub hle_uuid_from_string_w(
    string_uuid: *const u16,
    uuid: *mut Guid,
) -> i32 {
    if !is_valid_mut_ptr(uuid) {
        return RPC_S_INVALID_ARG;
    }
    if string_uuid.is_null() {
        unsafe { ptr::write_unaligned(uuid, Guid { data1: 0, data2: 0, data3: 0, data4: [0; 8] }) };
        return RPC_S_OK;
    }
    let Some(text) = (unsafe { read_wstr_bounded(string_uuid, 64) }) else {
        return RPC_S_INVALID_STRING_UUID;
    };
    let Some(parsed) = parse_uuid_rfc4122(&text) else {
        return RPC_S_INVALID_STRING_UUID;
    };
    unsafe { ptr::write_unaligned(uuid, parsed) };
    RPC_S_OK
});

hcb7_abi_fn!(pub hle_uuid_create_sequential(uuid: *mut Guid) -> i32 {
    use std::sync::atomic::AtomicU64;
    static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);
    if !is_valid_mut_ptr(uuid) {
        return RPC_S_INVALID_ARG;
    }
    // 100-ns intervals since UUID epoch (1582-10-15) = unix_100ns + 0x01B21DD213814000.
    let unix_100ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u64, |d| (d.as_nanos() / 100) as u64);
    let seq = SEQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = unix_100ns
        .wrapping_add(0x01B2_1DD2_1381_4000)
        .wrapping_add(seq);
    let time_low = (ts & 0xFFFF_FFFF) as u32;
    let time_mid = ((ts >> 32) & 0xFFFF) as u16;
    let time_hi_and_version = (((ts >> 48) & 0x0FFF) as u16) | 0x1000; // RFC 4122 v1
    let clock_seq = (seq & 0x3FFF) as u16 | 0x8000; // variant 1
    // Locally-administered unicast node identifier (deterministic per process).
    let pid = std::process::id();
    let data4 = [
        (clock_seq >> 8) as u8,
        (clock_seq & 0xFF) as u8,
        0x02,
        0x41,
        0x4C,
        ((pid >> 16) & 0xFF) as u8,
        ((pid >> 8) & 0xFF) as u8,
        (pid & 0xFF) as u8,
    ];
    unsafe {
        ptr::write_unaligned(
            uuid,
            Guid {
                data1: time_low,
                data2: time_mid,
                data3: time_hi_and_version,
                data4,
            },
        );
    }
    RPC_S_OK
});

hcb7_abi_fn!(pub hle_rpc_string_free_w(string_uuid: *mut *mut u16) -> i32 {
    if !is_valid_mut_ptr(string_uuid) {
        return RPC_S_INVALID_ARG;
    }
    let p = unsafe { ptr::read_unaligned(string_uuid) };
    if !p.is_null() {
        let mut map = rpc_uuid_allocs()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = map.remove(&(p as usize));
        unsafe { ptr::write_unaligned(string_uuid, ptr::null_mut()) };
    }
    RPC_S_OK
});

// ---- 3. ucrtbase.dll / msvcrt.dll (_ctime64, _creat) ----

fn format_unix_ctime_utc(secs: i64) -> Option<String> {
    if secs < 0 {
        return None;
    }
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    // Howard Hinnant's civil_from_days algorithm (public domain).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    if !(0..=9999).contains(&year) {
        return None;
    }
    const WDAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let wday = WDAYS[days.rem_euclid(7) as usize];
    let mon = MONTHS[(m - 1) as usize];
    Some(format!(
        "{wday} {mon} {d:2} {hour:02}:{min:02}:{sec:02} {year:04}\n"
    ))
}

hcb7_abi_fn!(pub hle_ctime64(timer: *const i64) -> *mut u8 {
    thread_local! {
        static BUF: RefCell<[u8; 32]> = const { RefCell::new([0u8; 32]) };
    }
    if !is_valid_ptr(timer) {
        return ptr::null_mut();
    }
    let t = unsafe { ptr::read_unaligned(timer) };
    let Some(s) = format_unix_ctime_utc(t) else {
        return ptr::null_mut();
    };
    let bytes = s.as_bytes();
    BUF.with(|cell| {
        let mut arr = cell.borrow_mut();
        let n = bytes.len().min(arr.len() - 1);
        arr[..n].copy_from_slice(&bytes[..n]);
        arr[n] = 0;
        arr.as_mut_ptr()
    })
});

hcb7_abi_fn!(pub hle_creat(_filename: *const u8, _pmode: i32) -> i32 {
    // CRT fd table is owned by `al-runtime`; fail cleanly instead of issuing a bogus fd.
    -1
});

// ---- 4. advapi32.dll sandboxed registry denials (zero host registry touch) ----

hcb7_abi_fn!(pub hle_reg_query_value_w(
    _hkey: *mut c_void,
    _lp_sub_key: *const u16,
    lp_data: *mut u16,
    lpcb_data: *mut i32,
) -> i32 {
    if is_valid_mut_ptr(lp_data) && is_valid_mut_ptr(lpcb_data) {
        let cap = unsafe { ptr::read_unaligned(lpcb_data) };
        if cap >= 2 {
            unsafe { ptr::write_unaligned(lp_data, 0) };
        }
        unsafe { ptr::write_unaligned(lpcb_data, 0) };
    }
    ERROR_FILE_NOT_FOUND as i32
});

hcb7_abi_fn!(pub hle_reg_replace_key_w(
    _hkey: *mut c_void,
    _lp_sub_key: *const u16,
    _lp_new_file: *const u16,
    _lp_old_file: *const u16,
) -> i32 {
    ERROR_ACCESS_DENIED as i32
});

hcb7_abi_fn!(pub hle_reg_restore_key_w(
    _hkey: *mut c_void,
    _lp_file: *const u16,
    _dw_flags: u32,
) -> i32 {
    ERROR_ACCESS_DENIED as i32
});

hcb7_abi_fn!(pub hle_reg_unload_key_w(
    _hkey: *mut c_void,
    _lp_sub_key: *const u16,
) -> i32 {
    ERROR_ACCESS_DENIED as i32
});

// ---- 5. kernel32.dll / user32.dll system boundary APIs (pandoc/GHC RTS) ----

hcb7_abi_fn!(pub hle_define_dos_device_w(
    _dw_flags: u32,
    _lp_device_name: *const u16,
    _lp_target_path: *const u16,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

hcb7_abi_fn!(pub hle_delete_timer_queue_ex(
    _timer_queue: *mut c_void,
    _completion_event: *mut c_void,
) -> i32 {
    1
});

hcb7_abi_fn!(pub hle_set_file_apis_to_ansi() -> () {});

hcb7_abi_fn!(pub hle_set_handle_count(u_number_of_handles: u32) -> u32 {
    // Spec: obsolete on Vista+, returns the parameter unmodified.
    u_number_of_handles
});

hcb7_abi_fn!(pub hle_get_system_time_adjustment(
    lp_time_adjustment: *mut u32,
    lp_time_increment: *mut u32,
    lp_time_adjustment_disabled: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(lp_time_adjustment)
        || !is_valid_mut_ptr(lp_time_increment)
        || !is_valid_mut_ptr(lp_time_adjustment_disabled)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Nominal 15.625 ms clock tick in 100 ns units, adjustment disabled.
    unsafe {
        ptr::write_unaligned(lp_time_adjustment, 156_250);
        ptr::write_unaligned(lp_time_increment, 156_250);
        ptr::write_unaligned(lp_time_adjustment_disabled, 1);
    }
    1
});

hcb7_abi_fn!(pub hle_set_system_time(_lp_system_time: *const c_void) -> i32 {
    set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

hcb7_abi_fn!(pub hle_set_system_time_adjustment(
    _dw_time_adjustment: u32,
    _b_time_adjustment_disabled: i32,
) -> i32 {
    set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

hcb7_abi_fn!(pub hle_set_volume_label_w(
    _lp_root_path_name: *const u16,
    _lp_volume_name: *const u16,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

hcb7_abi_fn!(pub hle_virtual_alloc_ex_numa(
    _h_process: *mut c_void,
    _lp_address: *mut c_void,
    _dw_size: usize,
    _fl_allocation_type: u32,
    _fl_protect: u32,
    _nnd_preferred: u32,
) -> *mut c_void {
    // Runtime VirtualAlloc table lives in `al-runtime`; returning NULL with
    // ERROR_NOT_SUPPORTED prompts callers (including GHC RTS) to fall back to VirtualAlloc.
    set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
});

hcb7_abi_fn!(pub hle_write_console_input_a(
    _h_console_input: *mut c_void,
    _lp_buffer: *const c_void,
    _n_length: u32,
    lp_number_of_events_written: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(lp_number_of_events_written) {
        unsafe { ptr::write_unaligned(lp_number_of_events_written, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

hcb7_abi_fn!(pub hle_exit_windows_ex(_u_flags: u32, _dw_reason: u32) -> i32 {
    set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

// ---- Dispatch ----

/// Classifies whether `(canonical_dll, sym_name)` is handled by `human_cpp_batch7`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match canonical.as_str() {
        SHLWAPI_DLL => match sym_name {
            "SHCreateStreamOnFileA" => hle_sh_create_stream_on_file_a as *const () as usize,
            _ => return None,
        },
        RPCRT4_DLL => match sym_name {
            "UuidToStringW" => hle_uuid_to_string_w as *const () as usize,
            "UuidFromStringW" => hle_uuid_from_string_w as *const () as usize,
            "UuidCreateSequential" => hle_uuid_create_sequential as *const () as usize,
            "RpcStringFreeW" => hle_rpc_string_free_w as *const () as usize,
            _ => return None,
        },
        UCRTBASE_DLL | MSVCRT_DLL => match sym_name {
            "_ctime64" => hle_ctime64 as *const () as usize,
            "_creat" => hle_creat as *const () as usize,
            _ => return None,
        },
        ADVAPI32_DLL => match sym_name {
            "RegQueryValueW" => hle_reg_query_value_w as *const () as usize,
            "RegReplaceKeyW" => hle_reg_replace_key_w as *const () as usize,
            "RegRestoreKeyW" => hle_reg_restore_key_w as *const () as usize,
            "RegUnLoadKeyW" => hle_reg_unload_key_w as *const () as usize,
            _ => return None,
        },
        KERNEL32_DLL | KERNELBASE_DLL => match sym_name {
            "DefineDosDeviceW" => hle_define_dos_device_w as *const () as usize,
            "DeleteTimerQueueEx" => hle_delete_timer_queue_ex as *const () as usize,
            "GetSystemTimeAdjustment" => hle_get_system_time_adjustment as *const () as usize,
            "SetFileApisToANSI" => hle_set_file_apis_to_ansi as *const () as usize,
            "SetHandleCount" => hle_set_handle_count as *const () as usize,
            "SetSystemTime" => hle_set_system_time as *const () as usize,
            "SetSystemTimeAdjustment" => hle_set_system_time_adjustment as *const () as usize,
            "SetVolumeLabelW" => hle_set_volume_label_w as *const () as usize,
            "VirtualAllocExNuma" => hle_virtual_alloc_ex_numa as *const () as usize,
            "WriteConsoleInputA" => hle_write_console_input_a as *const () as usize,
            _ => return None,
        },
        USER32_DLL => match sym_name {
            "ExitWindowsEx" => hle_exit_windows_ex as *const () as usize,
            _ => return None,
        },
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::VfsRouter;
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("al_hcb7_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn sh_create_stream_on_file_roundtrips_and_blocks_escapes() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let dir = unique_temp_dir("stream");
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x1000))));
        vfs.mount_root("T:\\", &dir).expect("mount T:");
        let prev_vfs = default_os_ext().shell.attached_vfs();
        default_os_ext().shell.attach_vfs(vfs);

        let wpath: Vec<u16> = "T:\\sample.bin\0".encode_utf16().collect();
        let mut out_stm: *mut c_void = ptr::null_mut();
        unsafe {
            // Write stream via SHCreateStreamOnFileW
            let hr = create_file_stream_on_path_w(
                wpath.as_ptr(),
                STGM_READWRITE | STGM_CREATE,
                true,
                &mut out_stm,
            );
            assert_eq!(hr, S_OK);
            assert!(!out_stm.is_null());
            let s = out_stm.cast::<FileComStream>();
            let payload = b"AnotherLayer-IStream";
            let mut written = 0u32;
            assert_eq!(
                hle_file_stream_write(s, payload.as_ptr(), payload.len() as u32, &mut written),
                S_OK
            );
            assert_eq!(written, payload.len() as u32);
            assert_eq!(hle_file_stream_commit(s, 0), S_OK);

            // Seek back to 0 and read via SHCreateStreamOnFileA
            let mut pos = 99u64;
            assert_eq!(hle_file_stream_seek(s, 0, 0, &mut pos), S_OK);
            assert_eq!(pos, 0);
            let mut stat = [0u8; 80];
            assert_eq!(
                hle_file_stream_stat(s, stat.as_mut_ptr(), STATFLAG_NONAME),
                S_OK
            );
            assert_eq!(
                u32::from_le_bytes(stat[8..12].try_into().unwrap()),
                STGTY_STREAM
            );
            assert_eq!(
                u64::from_le_bytes(stat[16..24].try_into().unwrap()),
                payload.len() as u64
            );

            // QueryInterface for IID_IStream and Release
            let mut qi_out: *mut c_void = ptr::null_mut();
            let iid = ptr::read_unaligned(IID_ISTREAM_BYTES.as_ptr().cast::<Guid>());
            assert_eq!(hle_file_stream_qi(s, &iid, &mut qi_out), S_OK);
            assert_eq!(qi_out, out_stm);
            assert_eq!(hle_file_stream_release(s), 1);
            assert_eq!(hle_file_stream_release(s), 0);

            // Open read-only via SHCreateStreamOnFileA
            let mut ro_stm: *mut c_void = ptr::null_mut();
            let apath = b"T:\\sample.bin\0";
            assert_eq!(
                hle_sh_create_stream_on_file_a(apath.as_ptr(), 0, &mut ro_stm),
                S_OK
            );
            let rs = ro_stm.cast::<FileComStream>();
            let mut buf = [0u8; 32];
            let mut read = 0u32;
            assert_eq!(
                hle_file_stream_read(rs, buf.as_mut_ptr(), buf.len() as u32, &mut read),
                S_FALSE
            );
            assert_eq!(&buf[..read as usize], payload);
            assert_eq!(
                hle_file_stream_write(rs, payload.as_ptr(), 1, &mut written),
                STG_E_ACCESSDENIED
            );
            assert_eq!(hle_file_stream_release(rs), 0);

            // Reject traversal & UNC escapes
            let mut bad_stm: *mut c_void = ptr::null_mut();
            let trav = b"T:\\..\\secret.txt\0";
            assert_ne!(
                hle_sh_create_stream_on_file_a(trav.as_ptr(), 0, &mut bad_stm),
                S_OK
            );
            assert!(bad_stm.is_null());
            let unc = b"\\\\server\\share\\file.bin\0";
            assert_ne!(
                hle_sh_create_stream_on_file_a(unc.as_ptr(), 0, &mut bad_stm),
                S_OK
            );
            assert!(bad_stm.is_null());
        }

        if let Some(prev) = prev_vfs {
            default_os_ext().shell.attach_vfs(prev);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uuid_format_and_ctime64_and_sandbox_denials() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let g = Guid::new(
            0x0123_4567,
            0x89ab,
            0xcdef,
            [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
        );
        let mut out: *mut u16 = ptr::null_mut();
        unsafe {
            assert_eq!(hle_uuid_to_string_w(&g, &mut out), RPC_S_OK);
            assert!(!out.is_null());
            let s = read_wstr_bounded(out, 64).expect("uuid string");
            assert_eq!(s, "01234567-89ab-cdef-0123-456789abcdef");
            assert_eq!(hle_rpc_string_free_w(&mut out), RPC_S_OK);
            assert!(out.is_null());

            let epoch = 0i64;
            let p = hle_ctime64(&epoch);
            assert!(!p.is_null());
            assert_eq!(
                read_cstr_bounded(p, 32).as_deref(),
                Some("Thu Jan  1 00:00:00 1970\n")
            );

            let neg = -1i64;
            assert!(hle_ctime64(&neg).is_null());

            assert_eq!(hle_set_handle_count(256), 256);
            assert_eq!(
                hle_delete_timer_queue_ex(ptr::null_mut(), ptr::null_mut()),
                1
            );
            hle_set_file_apis_to_ansi();
            assert_eq!(
                hle_reg_replace_key_w(ptr::null_mut(), ptr::null(), ptr::null(), ptr::null()),
                ERROR_ACCESS_DENIED as i32
            );
            assert_eq!(
                hle_reg_restore_key_w(ptr::null_mut(), ptr::null(), 0),
                ERROR_ACCESS_DENIED as i32
            );
            assert_eq!(
                hle_reg_unload_key_w(ptr::null_mut(), ptr::null()),
                ERROR_ACCESS_DENIED as i32
            );
            assert_eq!(hle_define_dos_device_w(0, ptr::null(), ptr::null()), 0);
            let mut adj = 0u32;
            let mut inc = 0u32;
            let mut disabled = 0i32;
            assert_eq!(
                hle_get_system_time_adjustment(&mut adj, &mut inc, &mut disabled),
                1
            );
            assert_eq!((adj, inc, disabled), (156_250, 156_250, 1));
            assert_eq!(hle_set_system_time(ptr::null()), 0);
            assert_eq!(hle_set_system_time_adjustment(0, 1), 0);
            assert_eq!(hle_set_volume_label_w(ptr::null(), ptr::null()), 0);
            assert!(hle_virtual_alloc_ex_numa(
                ptr::null_mut(),
                ptr::null_mut(),
                4096,
                0x3000,
                4,
                0
            )
            .is_null());
            assert_eq!(hle_exit_windows_ex(0, 0), 0);
            assert_eq!(hle_creat(ptr::null(), 0), -1);
            let mut written = 99u32;
            assert_eq!(
                hle_write_console_input_a(ptr::null_mut(), ptr::null(), 0, &mut written),
                0
            );
            assert_eq!(written, 0);

            // Entry #744: UuidFromStringW round-trip + invalid/null cases + UuidCreateSequential
            let mut gen_uuid = Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            };
            let mut gen_uuid2 = gen_uuid;
            assert_eq!(hle_uuid_create_sequential(&mut gen_uuid), RPC_S_OK);
            assert_eq!(hle_uuid_create_sequential(&mut gen_uuid2), RPC_S_OK);
            assert_eq!(gen_uuid.data3 >> 12, 1); // RFC 4122 v1
            assert_eq!(gen_uuid.data4[0] >> 6, 2); // variant 1
            assert_ne!(
                format_uuid_rfc4122(&gen_uuid),
                format_uuid_rfc4122(&gen_uuid2)
            );
            let mut wide_ptr: *mut u16 = ptr::null_mut();
            assert_eq!(hle_uuid_to_string_w(&gen_uuid, &mut wide_ptr), RPC_S_OK);
            let mut parsed = Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            };
            assert_eq!(hle_uuid_from_string_w(wide_ptr, &mut parsed), RPC_S_OK);
            assert_eq!(format_uuid_rfc4122(&parsed), format_uuid_rfc4122(&gen_uuid));
            assert_eq!(hle_rpc_string_free_w(&mut wide_ptr), RPC_S_OK);
            assert_eq!(hle_uuid_from_string_w(ptr::null(), &mut parsed), RPC_S_OK);
            assert_eq!(parsed.data1, 0);
            assert_eq!(parsed.data4, [0; 8]);
            let bad: Vec<u16> = "not-a-uuid".encode_utf16().chain(Some(0)).collect();
            assert_eq!(
                hle_uuid_from_string_w(bad.as_ptr(), &mut parsed),
                RPC_S_INVALID_STRING_UUID
            );
        }

        for (dll, sym) in [
            (SHLWAPI_DLL, "SHCreateStreamOnFileA"),
            (RPCRT4_DLL, "UuidToStringW"),
            (RPCRT4_DLL, "UuidFromStringW"),
            (RPCRT4_DLL, "UuidCreateSequential"),
            (RPCRT4_DLL, "RpcStringFreeW"),
            (UCRTBASE_DLL, "_ctime64"),
            (UCRTBASE_DLL, "_creat"),
            (ADVAPI32_DLL, "RegQueryValueW"),
            (ADVAPI32_DLL, "RegReplaceKeyW"),
            (ADVAPI32_DLL, "RegRestoreKeyW"),
            (ADVAPI32_DLL, "RegUnLoadKeyW"),
            (KERNEL32_DLL, "DefineDosDeviceW"),
            (KERNEL32_DLL, "DeleteTimerQueueEx"),
            (KERNEL32_DLL, "GetSystemTimeAdjustment"),
            (KERNEL32_DLL, "SetFileApisToANSI"),
            (KERNEL32_DLL, "SetHandleCount"),
            (KERNEL32_DLL, "SetSystemTime"),
            (KERNEL32_DLL, "SetSystemTimeAdjustment"),
            (KERNEL32_DLL, "SetVolumeLabelW"),
            (KERNEL32_DLL, "VirtualAllocExNuma"),
            (KERNEL32_DLL, "WriteConsoleInputA"),
            (USER32_DLL, "ExitWindowsEx"),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
    }
}
