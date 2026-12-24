//! Sandboxed pure-Rust `msvcrt`/`ucrtbase`, `gdi32`, and `shell32` Win64 HLE extensions
//! built from public Windows SDK and UCRT specifications with zero external crates and
//! zero host process spawning.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/crt-alphabetical-function-reference
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shellapi/

use super::{default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED};
use crate::vfs::VfsRouter;

macro_rules! crt_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK / UCRT contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK / UCRT contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}
use al_core::{FlightRecorder, HleCallDisposition};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MSVCRT_DLL: &str = "msvcrt.dll";
const GDI32_DLL: &str = "gdi32.dll";
const SHELL32_DLL: &str = "shell32.dll";

const EINVAL: i32 = 22;
const ENOENT: i32 = 2;
const EACCES: i32 = 13;
const EEXIST: i32 = 17;
const ERANGE: i32 = 34;

const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

const STOCK_DEFAULT_OBJ: usize = 0x0003_0001;
const GDI_DYNAMIC_HANDLE_BASE: usize = 0x0003_1000;
const MAX_DIB_BYTES: u64 = 256 * 1024 * 1024;
const SRCCOPY: u32 = 0x00CC_0020;

/// Win32 `SE_ERR_ACCESSDENIED` returned by sandboxed `ShellExecuteA`/`ShellExecuteW`.
pub const SE_ERR_ACCESSDENIED: usize = 5;

/// Win64 MSVCRT `struct __stat64` layout (56 bytes on Windows x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtStat64 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub st_rdev: u32,
    pub st_size: i64,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

const _: () = assert!(std::mem::size_of::<CrtStat64>() == 56);

/// Win32 `SIZE` structure returned by `GetTextExtentPoint32W`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GdiSize {
    pub cx: i32,
    pub cy: i32,
}

const _: () = assert!(std::mem::size_of::<GdiSize>() == 8);

/// Single-byte read outcome returned by active runtime CRT hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrtReadByte {
    Byte(u8),
    Eof,
    Error,
    UnknownStream,
}

/// Optional host-runtime hooks registered while `al-runtime` executes a PE64 binary so
/// `fopen`/`fread`/`fclose` and `fopen_s`/`fseek`/`ftell`/`fgets`/`feof`/`ferror` share
/// the exact same `FILE*` table, `VfsRouter`, `errno`, and working directory.
pub struct CrtRuntimeHooks {
    pub fopen_path: fn(path: &str, mode: &str) -> Result<*mut c_void, i32>,
    pub stream_seek: fn(stream: *mut c_void, offset: i64, origin: i32) -> Result<i64, i32>,
    pub stream_tell: fn(stream: *mut c_void) -> Result<i64, i32>,
    pub stream_eof: fn(stream: *mut c_void) -> Option<i32>,
    pub stream_error: fn(stream: *mut c_void) -> Option<i32>,
    pub stream_read_byte: fn(stream: *mut c_void) -> CrtReadByte,
    pub resolve_host_path: fn(raw_path: &str) -> Option<PathBuf>,
    pub crt_malloc: fn(size: usize) -> *mut c_void,
    pub set_errno: fn(code: i32),
    pub set_last_error: fn(code: u32),
    pub chdir_w: fn(path: &str) -> Result<(), i32>,
    pub getcwd_w: fn() -> Option<String>,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static CrtRuntimeHooks>> = RwLock::new(None);

/// Installs or clears active runtime CRT hooks.
pub fn set_runtime_crt_hooks(hooks: Option<&'static CrtRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

pub(crate) fn active_hooks() -> Option<&'static CrtRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Debug)]
struct SandboxCrtStream {
    _iob_storage: Pin<Box<[u8; 64]>>,
    file: File,
    cursor: u64,
    unget_buf: Vec<u8>,
    eof: bool,
    err: bool,
}

#[derive(Debug, Default)]
struct GdiDcState {
    selected_obj: Option<usize>,
}

#[derive(Debug)]
struct GdiBitmapState {
    width: u32,
    height: u32,
    bit_count: u16,
    stride: usize,
    top_down: bool,
    pixels: Pin<Box<[u8]>>,
}

#[derive(Debug, Clone, Copy)]
struct OwnedAlloc {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: Managed strictly under `Mutex` and deallocated on `Drop` or explicit free.
unsafe impl Send for OwnedAlloc {}

/// Sandboxed pure-Rust state for standalone CRT stdio/cwd/stat and GDI32 handle tracking.
#[derive(Debug)]
pub struct CrtGdiSandboxState {
    vfs: RwLock<Option<Arc<VfsRouter>>>,
    cwd: Mutex<String>,
    last_errno: AtomicI32,
    streams: Mutex<BTreeMap<usize, SandboxCrtStream>>,
    cwd_allocs: Mutex<BTreeMap<usize, OwnedAlloc>>,
    next_gdi_id: AtomicUsize,
    gdi_dcs: Mutex<BTreeMap<usize, GdiDcState>>,
    gdi_bitmaps: Mutex<BTreeMap<usize, GdiBitmapState>>,
}

impl Default for CrtGdiSandboxState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CrtGdiSandboxState {
    fn drop(&mut self) {
        let allocs = std::mem::take(
            &mut *self
                .cwd_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, entry) in allocs {
            // SAFETY: Allocated with `alloc_zeroed(entry.layout)` and owned by `cwd_allocs`.
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
        }
    }
}

impl CrtGdiSandboxState {
    /// Creates a new sandboxed CRT/GDI state defaulting CWD to `T:\`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vfs: RwLock::new(None),
            cwd: Mutex::new("T:\\".to_owned()),
            last_errno: AtomicI32::new(0),
            streams: Mutex::new(BTreeMap::new()),
            cwd_allocs: Mutex::new(BTreeMap::new()),
            next_gdi_id: AtomicUsize::new(GDI_DYNAMIC_HANDLE_BASE),
            gdi_dcs: Mutex::new(BTreeMap::new()),
            gdi_bitmaps: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches a [`VfsRouter`] for standalone file/stat/cwd operations.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Returns the last CRT `errno` recorded in standalone sandbox mode.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.last_errno.load(Ordering::Relaxed)
    }

    /// Closes a standalone `FILE*` allocated by `fopen_s` / `_wfopen_s` without runtime hooks.
    pub fn close_standalone_stream(&self, stream: *mut c_void) -> bool {
        if stream.is_null() {
            return false;
        }
        self.streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(stream as usize))
            .is_some()
    }

    /// Frees a `_wgetcwd(NULL, ...)` allocation in standalone mode.
    pub fn free_standalone_cwd(&self, ptr: *mut u16) -> bool {
        if ptr.is_null() {
            return false;
        }
        if let Some(entry) = self
            .cwd_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(ptr as usize))
        {
            // SAFETY: Matches `alloc_zeroed(entry.layout)` in `_wgetcwd`.
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
            true
        } else {
            false
        }
    }

    pub(crate) fn read_local_stream(&self, stream: *mut c_void, dst: &mut [u8]) -> Option<usize> {
        let mut streams = self
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = streams.get_mut(&(stream as usize))?;
        let mut copied = 0usize;
        while copied < dst.len() {
            if let Some(b) = st.unget_buf.pop() {
                dst[copied] = b;
                copied += 1;
            } else {
                break;
            }
        }
        if copied < dst.len() {
            match st.file.read(&mut dst[copied..]) {
                Ok(0) => st.eof = true,
                Ok(n) => {
                    st.cursor = st.cursor.saturating_add(n as u64);
                    st.eof = false;
                    copied += n;
                }
                Err(_) => {
                    st.err = true;
                }
            }
        }
        Some(copied)
    }

    pub(crate) fn write_local_stream(&self, stream: *mut c_void, src: &[u8]) -> Option<usize> {
        let mut streams = self
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = streams.get_mut(&(stream as usize))?;
        st.unget_buf.clear();
        match std::io::Write::write_all(&mut st.file, src) {
            Ok(()) => {
                st.cursor = st.cursor.saturating_add(src.len() as u64);
                st.err = false;
                Some(src.len())
            }
            Err(_) => {
                st.err = true;
                Some(0)
            }
        }
    }

    pub(crate) fn close_local_stream(&self, stream: *mut c_void) -> Option<i32> {
        self.streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(stream as usize))
            .map(|_| 0)
    }

    pub(crate) fn set_local_errno(&self, code: i32) {
        self.set_errno(code);
    }

    /// Number of currently live standalone GDI DCs.
    #[must_use]
    pub fn live_gdi_dc_count(&self) -> usize {
        self.gdi_dcs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of currently live standalone GDI bitmaps / DIB sections.
    #[must_use]
    pub fn live_gdi_bitmap_count(&self) -> usize {
        self.gdi_bitmaps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn set_errno(&self, code: i32) {
        self.last_errno.store(code, Ordering::Relaxed);
        if let Some(hooks) = active_hooks() {
            (hooks.set_errno)(code);
        }
    }

    fn resolve_guest_to_host(&self, raw_path: &str) -> Result<PathBuf, i32> {
        let trimmed =
            super::human_cpp_batch17::unwrap_extended_local_path(raw_path).map_err(|err| {
                if err == ENOENT {
                    EINVAL
                } else {
                    err
                }
            })?;
        if let Some(hooks) = active_hooks() {
            if let Some(p) = (hooks.resolve_host_path)(trimmed) {
                return Ok(p);
            }
        }
        let guest_path = combine_with_sandbox_cwd(
            &self
                .cwd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            trimmed,
        );
        let vfs_guard = self
            .vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(vfs) = vfs_guard.as_ref() else {
            return Err(ENOENT);
        };
        vfs.resolve_guest_path(&guest_path)
            .map(|(_, host)| host)
            .map_err(|_| ENOENT)
    }

    fn open_standalone_stream(&self, raw_path: &str, mode_str: &str) -> Result<*mut c_void, i32> {
        let trimmed_mode = mode_str.trim_start();
        let Some(base_op) = trimmed_mode
            .bytes()
            .find(|b| matches!(b, b'r' | b'w' | b'a'))
        else {
            return Err(EINVAL);
        };
        let plus = trimmed_mode.as_bytes().contains(&b'+');
        let excl = trimmed_mode.as_bytes().contains(&b'x');
        let mut opts = OpenOptions::new();
        match base_op {
            b'r' => {
                opts.read(true).write(plus);
            }
            b'w' => {
                opts.read(plus).write(true);
                if excl {
                    opts.create_new(true);
                } else {
                    opts.create(true).truncate(true);
                }
            }
            b'a' => {
                opts.read(plus).write(true).append(true);
                if excl {
                    opts.create_new(true);
                } else {
                    opts.create(true);
                }
            }
            _ => return Err(EINVAL),
        }
        let host_path = self.resolve_guest_to_host(raw_path)?;
        let mut file = opts.open(&host_path).map_err(io_err_to_errno)?;
        let cursor = if base_op == b'a' {
            file.seek(SeekFrom::End(0)).unwrap_or(0)
        } else {
            0
        };
        let mut iob = Box::pin([0u8; 64]);
        let ptr_val = iob.as_mut_ptr() as usize;
        self.streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                ptr_val,
                SandboxCrtStream {
                    _iob_storage: iob,
                    file,
                    cursor,
                    unget_buf: Vec::new(),
                    eof: false,
                    err: false,
                },
            );
        Ok(ptr_val as *mut c_void)
    }
}

fn io_err_to_errno(err: std::io::Error) -> i32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ENOENT,
        std::io::ErrorKind::PermissionDenied => EACCES,
        std::io::ErrorKind::AlreadyExists => EEXIST,
        _ => EINVAL,
    }
}

fn has_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn combine_with_sandbox_cwd(cwd: &str, raw: &str) -> String {
    if has_drive_prefix(raw) || raw.starts_with('/') || raw.starts_with('\\') {
        raw.to_owned()
    } else if cwd.ends_with('\\') || cwd.ends_with('/') {
        format!("{cwd}{raw}")
    } else {
        format!("{cwd}\\{raw}")
    }
}

fn record_call(rec: Option<&FlightRecorder>, dll: &str, sym: &str, disp: HleCallDisposition) {
    if let Some(r) = rec {
        r.record_hle_call(dll, sym, disp);
    }
}

fn valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

fn valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

fn system_time_to_unix_secs(st: Result<SystemTime, std::io::Error>) -> i64 {
    st.ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ---- `msvcrt.dll` / `ucrtbase.dll` File & Stream Functions ----

fn fopen_s_impl(
    ctx: &super::Win64OsExtContext,
    p_file: *mut *mut c_void,
    path_res: Option<String>,
    mode_res: Option<String>,
    sym_name: &str,
) -> i32 {
    if !valid_guest_mut_ptr(p_file) {
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    }
    // SAFETY: `p_file` was checked non-null.
    unsafe { *p_file = ptr::null_mut() };
    let (Some(path), Some(mode)) = (path_res, mode_res) else {
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    };
    record_call(
        ctx.recorder(),
        MSVCRT_DLL,
        sym_name,
        HleCallDisposition::Handled,
    );
    let opened = if let Some(hooks) = active_hooks() {
        (hooks.fopen_path)(&path, &mode)
    } else {
        ctx.crt_gdi.open_standalone_stream(&path, &mode)
    };
    match opened {
        Ok(stream) => {
            // SAFETY: `p_file` is writable.
            unsafe { *p_file = stream };
            ctx.crt_gdi.set_errno(0);
            0
        }
        Err(code) => {
            ctx.crt_gdi.set_errno(code);
            code
        }
    }
}

crt_abi_fn!(pub hle_crt_fopen_s(
    p_file: *mut *mut c_void,
    filename: *const u8,
    mode: *const u8,
) -> i32 {
    let ctx = default_os_ext();
    let path = unsafe { read_cstr_bounded(filename, 4096) };
    let mode_s = unsafe { read_cstr_bounded(mode, 64) };
    fopen_s_impl(ctx, p_file, path, mode_s, "fopen_s")
});

crt_abi_fn!(pub hle_crt_wfopen_s(
    p_file: *mut *mut c_void,
    filename: *const u16,
    mode: *const u16,
) -> i32 {
    let ctx = default_os_ext();
    let path = unsafe { read_wstr_bounded(filename, 4096) };
    let mode_s = unsafe { read_wstr_bounded(mode, 64) };
    fopen_s_impl(ctx, p_file, path, mode_s, "_wfopen_s")
});

fn fseek64_impl(
    ctx: &super::Win64OsExtContext,
    stream: *mut c_void,
    offset: i64,
    origin: i32,
) -> i32 {
    if !valid_guest_ptr(stream) {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    }
    if let Some(hooks) = active_hooks() {
        match (hooks.stream_seek)(stream, offset, origin) {
            Ok(_) => {
                ctx.crt_gdi.set_errno(0);
                return 0;
            }
            Err(code) if code != 0 => {
                // If runtime doesn't recognize `stream` (e.g. standalone unit test), check sandbox.
                let in_sandbox = ctx
                    .crt_gdi
                    .streams
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains_key(&(stream as usize));
                if !in_sandbox {
                    ctx.crt_gdi.set_errno(code);
                    return -1;
                }
            }
            Err(_) => {}
        }
    }
    let mut streams = ctx
        .crt_gdi
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = streams.get_mut(&(stream as usize)) else {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    };
    let seek_from = match origin {
        SEEK_SET => {
            if offset < 0 {
                ctx.crt_gdi.set_errno(EINVAL);
                return -1;
            }
            SeekFrom::Start(offset as u64)
        }
        SEEK_CUR => {
            let logical = (st.cursor as i64).saturating_sub(st.unget_buf.len() as i64);
            let Some(pos) = logical.checked_add(offset) else {
                ctx.crt_gdi.set_errno(EINVAL);
                return -1;
            };
            if pos < 0 {
                ctx.crt_gdi.set_errno(EINVAL);
                return -1;
            }
            SeekFrom::Start(pos as u64)
        }
        SEEK_END => SeekFrom::End(offset),
        _ => {
            ctx.crt_gdi.set_errno(EINVAL);
            return -1;
        }
    };
    match st.file.seek(seek_from) {
        Ok(new_pos) => {
            st.cursor = new_pos;
            st.unget_buf.clear();
            st.eof = false;
            ctx.crt_gdi.set_errno(0);
            0
        }
        Err(_) => {
            st.err = true;
            ctx.crt_gdi.set_errno(EINVAL);
            -1
        }
    }
}

fn ftell64_impl(ctx: &super::Win64OsExtContext, stream: *mut c_void) -> i64 {
    if !valid_guest_ptr(stream) {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    }
    if let Some(hooks) = active_hooks() {
        match (hooks.stream_tell)(stream) {
            Ok(pos) => {
                ctx.crt_gdi.set_errno(0);
                return pos;
            }
            Err(code) => {
                let in_sandbox = ctx
                    .crt_gdi
                    .streams
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains_key(&(stream as usize));
                if !in_sandbox {
                    ctx.crt_gdi.set_errno(code);
                    return -1;
                }
            }
        }
    }
    let streams = ctx
        .crt_gdi
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = streams.get(&(stream as usize)) else {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    };
    let logical = (st.cursor as i64)
        .saturating_sub(st.unget_buf.len() as i64)
        .max(0);
    ctx.crt_gdi.set_errno(0);
    logical
}

crt_abi_fn!(pub hle_crt_fseek(stream: *mut c_void, offset: i32, origin: i32) -> i32 {
    let ctx = default_os_ext();
    // On Win64 LLP64, C `long` is 32-bit signed (`i32`).
    fseek64_impl(ctx, stream, i64::from(offset), origin)
});

crt_abi_fn!(pub hle_crt_fseeki64(stream: *mut c_void, offset: i64, origin: i32) -> i32 {
    let ctx = default_os_ext();
    fseek64_impl(ctx, stream, offset, origin)
});

crt_abi_fn!(pub hle_crt_ftell(stream: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    let pos = ftell64_impl(ctx, stream);
    if pos < 0 {
        return -1;
    }
    match i32::try_from(pos) {
        Ok(v) => v,
        Err(_) => {
            ctx.crt_gdi.set_errno(ERANGE);
            -1
        }
    }
});

crt_abi_fn!(pub hle_crt_ftelli64(stream: *mut c_void) -> i64 {
    let ctx = default_os_ext();
    ftell64_impl(ctx, stream)
});

crt_abi_fn!(pub hle_crt_feof(stream: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    if !valid_guest_ptr(stream) {
        ctx.crt_gdi.set_errno(EINVAL);
        return 0;
    }
    if let Some(hooks) = active_hooks() {
        if let Some(flag) = (hooks.stream_eof)(stream) {
            return flag;
        }
    }
    ctx.crt_gdi
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map_or(0, |st| i32::from(st.eof))
});

crt_abi_fn!(pub hle_crt_ferror(stream: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    if !valid_guest_ptr(stream) {
        ctx.crt_gdi.set_errno(EINVAL);
        return 0;
    }
    if let Some(hooks) = active_hooks() {
        if let Some(flag) = (hooks.stream_error)(stream) {
            return flag;
        }
    }
    ctx.crt_gdi
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map_or(0, |st| i32::from(st.err))
});

fn read_one_byte_sandbox(ctx: &super::Win64OsExtContext, stream: *mut c_void) -> CrtReadByte {
    let mut streams = ctx
        .crt_gdi
        .streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = streams.get_mut(&(stream as usize)) else {
        return CrtReadByte::UnknownStream;
    };
    if let Some(b) = st.unget_buf.pop() {
        st.eof = false;
        return CrtReadByte::Byte(b);
    }
    if st.file.seek(SeekFrom::Start(st.cursor)).is_err() {
        st.err = true;
        return CrtReadByte::Error;
    }
    let mut buf = [0u8; 1];
    loop {
        match st.file.read(&mut buf) {
            Ok(0) => {
                st.eof = true;
                return CrtReadByte::Eof;
            }
            Ok(_) => {
                st.cursor = st.cursor.saturating_add(1);
                return CrtReadByte::Byte(buf[0]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                st.err = true;
                return CrtReadByte::Error;
            }
        }
    }
}

crt_abi_fn!(pub hle_crt_fgets(s: *mut u8, n: i32, stream: *mut c_void) -> *mut u8 {
    let ctx = default_os_ext();
    if !valid_guest_mut_ptr(s) || n <= 0 || !valid_guest_ptr(stream) {
        ctx.crt_gdi.set_errno(EINVAL);
        return ptr::null_mut();
    }
    if n == 1 {
        // SAFETY: `s` is non-null with space for 1 byte (`n == 1`).
        unsafe { *s = 0 };
        return s;
    }
    let limit = (n - 1) as usize;
    let mut count = 0usize;
    let mut hit_err = false;

    while count < limit {
        let next = if let Some(hooks) = active_hooks() {
            match (hooks.stream_read_byte)(stream) {
                CrtReadByte::UnknownStream => read_one_byte_sandbox(ctx, stream),
                other => other,
            }
        } else {
            read_one_byte_sandbox(ctx, stream)
        };
        match next {
            CrtReadByte::Byte(b) => {
                // SAFETY: `count < limit < n` and caller provided `n` writable bytes at `s`.
                unsafe { *s.add(count) = b };
                count += 1;
                if b == b'\n' {
                    break;
                }
            }
            CrtReadByte::Eof => break,
            CrtReadByte::Error | CrtReadByte::UnknownStream => {
                hit_err = true;
                break;
            }
        }
    }

    if count == 0 || hit_err {
        return ptr::null_mut();
    }
    // SAFETY: `count <= limit == n - 1`, so `s.add(count)` is within `[0..n)`.
    unsafe { *s.add(count) = 0 };
    s
});

crt_abi_fn!(pub hle_crt_wstat64(path: *const u16, buffer: *mut CrtStat64) -> i32 {
    let ctx = default_os_ext();
    let Some(raw) = (unsafe { read_wstr_bounded(path, 4096) }) else {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    };
    if !valid_guest_mut_ptr(buffer) {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    }
    let stripped = if raw.len() > 3 && (raw.ends_with('\\') || raw.ends_with('/')) {
        &raw[..raw.len() - 1]
    } else {
        raw.as_str()
    };
    let host_path = match ctx.crt_gdi.resolve_guest_to_host(stripped) {
        Ok(p) => p,
        Err(e) => {
            ctx.crt_gdi.set_errno(e);
            return -1;
        }
    };
    let Ok(meta) = fs::metadata(&host_path) else {
        ctx.crt_gdi.set_errno(ENOENT);
        return -1;
    };
    let st_mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
    let stat_val = CrtStat64 {
        st_dev: 0,
        st_ino: 0,
        st_mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 0,
        st_size: meta.len() as i64,
        st_atime: system_time_to_unix_secs(meta.accessed()),
        st_mtime: system_time_to_unix_secs(meta.modified()),
        st_ctime: system_time_to_unix_secs(meta.created().or_else(|_| meta.modified())),
    };
    // SAFETY: `buffer` is valid for writing `CrtStat64`.
    unsafe { ptr::write_unaligned(buffer, stat_val) };
    ctx.crt_gdi.set_errno(0);
    0
});

crt_abi_fn!(pub hle_crt_wchdir(dirname: *const u16) -> i32 {
    let ctx = default_os_ext();
    let Some(raw) = (unsafe { read_wstr_bounded(dirname, 4096) }) else {
        ctx.crt_gdi.set_errno(EINVAL);
        return -1;
    };
    if raw.is_empty() {
        ctx.crt_gdi.set_errno(ENOENT);
        return -1;
    }
    if let Some(hooks) = active_hooks() {
        match (hooks.chdir_w)(&raw) {
            Ok(()) => {
                ctx.crt_gdi.set_errno(0);
                return 0;
            }
            Err(code) => {
                ctx.crt_gdi.set_errno(code);
                return -1;
            }
        }
    }
    let host_path = match ctx.crt_gdi.resolve_guest_to_host(&raw) {
        Ok(p) => p,
        Err(e) => {
            ctx.crt_gdi.set_errno(e);
            return -1;
        }
    };
    if !host_path.is_dir() {
        ctx.crt_gdi.set_errno(ENOENT);
        return -1;
    }
    let mut cwd_guard = ctx
        .crt_gdi
        .cwd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *cwd_guard = combine_with_sandbox_cwd(&cwd_guard, &raw).replace('/', "\\");
    ctx.crt_gdi.set_errno(0);
    0
});

crt_abi_fn!(pub hle_crt_wgetcwd(buffer: *mut u16, maxlen: i32) -> *mut u16 {
    let ctx = default_os_ext();
    let cwd = if let Some(hooks) = active_hooks() {
        (hooks.getcwd_w)().unwrap_or_else(|| "T:\\".to_owned())
    } else {
        ctx.crt_gdi
            .cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    };
    let mut units: Vec<u16> = cwd.encode_utf16().collect();
    units.push(0);

    if buffer.is_null() {
        let alloc_units = units.len().max(maxlen.max(0) as usize);
        let byte_len = alloc_units.saturating_mul(2);
        let out_ptr = if let Some(hooks) = active_hooks() {
            (hooks.crt_malloc)(byte_len).cast::<u16>()
        } else if let Ok(layout) = Layout::from_size_align(byte_len.max(2), 2) {
            // SAFETY: Non-zero layout aligned to `u16`; tracked in `cwd_allocs`.
            let raw = unsafe { alloc_zeroed(layout) };
            if let Some(nn) = NonNull::new(raw) {
                ctx.crt_gdi
                    .cwd_allocs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(raw as usize, OwnedAlloc { ptr: nn, layout });
            }
            raw.cast::<u16>()
        } else {
            ptr::null_mut()
        };
        if out_ptr.is_null() {
            ctx.crt_gdi.set_errno(12); // ENOMEM
            return ptr::null_mut();
        }
        // SAFETY: `out_ptr` has room for `alloc_units >= units.len()` UTF-16 code units.
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), out_ptr, units.len());
        }
        ctx.crt_gdi.set_errno(0);
        return out_ptr;
    }

    if (buffer as usize) < 0x10000 || maxlen <= 0 {
        ctx.crt_gdi.set_errno(EINVAL);
        return ptr::null_mut();
    }
    if units.len() > maxlen as usize {
        ctx.crt_gdi.set_errno(ERANGE);
        return ptr::null_mut();
    }
    // SAFETY: Caller supplied writable buffer of at least `maxlen >= units.len()` code units.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
    }
    ctx.crt_gdi.set_errno(0);
    buffer
});

// ---- `msvcrt.dll` / `ucrtbase.dll` String, Sort/Search, and Math Functions ----

crt_abi_fn!(pub hle_crt_strcpy(dest: *mut u8, src: *const u8) -> *mut u8 {
    if !valid_guest_mut_ptr(dest) || !valid_guest_ptr(src) {
        return dest;
    }
    let mut len = 0usize;
    // SAFETY: Caller guarantees NUL-terminated `src` string.
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `ptr::copy` supports overlapping regions cleanly; `len + 1` includes NUL.
    unsafe {
        ptr::copy(src, dest, len + 1);
    }
    dest
});

crt_abi_fn!(pub hle_crt_strncpy(dest: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    if !valid_guest_mut_ptr(dest) || !valid_guest_ptr(src) || count == 0 {
        return dest;
    }
    let mut i = 0usize;
    while i < count {
        // SAFETY: Caller guarantees readable `src` up to NUL and writable `dest[..count]`.
        let b = unsafe { *src.add(i) };
        unsafe { *dest.add(i) = b };
        i += 1;
        if b == 0 {
            break;
        }
    }
    while i < count {
        // SAFETY: Standard `strncpy` NUL-pads remainder of `dest[..count]`.
        unsafe { *dest.add(i) = 0 };
        i += 1;
    }
    dest
});

crt_abi_fn!(pub hle_crt_strcpy_s(dest: *mut u8, dest_size: usize, src: *const u8) -> i32 {
    let ctx = default_os_ext();
    if !valid_guest_mut_ptr(dest) || dest_size == 0 {
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    }
    if !valid_guest_ptr(src) {
        // SAFETY: `dest` has at least 1 byte (`dest_size > 0`).
        unsafe { *dest = 0 };
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    }
    let mut len = 0usize;
    while len < dest_size {
        // SAFETY: `src` is valid up to NUL or `dest_size`.
        if unsafe { *src.add(len) } == 0 {
            // SAFETY: `len + 1 <= dest_size`.
            unsafe {
                ptr::copy(src, dest, len + 1);
            }
            ctx.crt_gdi.set_errno(0);
            return 0;
        }
        len += 1;
    }
    // SAFETY: `dest_size > 0`; UCRT zeroes `dest[0]` on ERANGE.
    unsafe { *dest = 0 };
    ctx.crt_gdi.set_errno(ERANGE);
    ERANGE
});

crt_abi_fn!(pub hle_crt_strcat_s(dest: *mut u8, dest_size: usize, src: *const u8) -> i32 {
    let ctx = default_os_ext();
    if !valid_guest_mut_ptr(dest) || dest_size == 0 {
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    }
    if !valid_guest_ptr(src) {
        // SAFETY: `dest_size > 0`.
        unsafe { *dest = 0 };
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    }
    let mut dest_len = 0usize;
    while dest_len < dest_size && unsafe { *dest.add(dest_len) } != 0 {
        dest_len += 1;
    }
    if dest_len >= dest_size {
        // SAFETY: `dest` was not NUL-terminated within `dest_size`.
        unsafe { *dest = 0 };
        ctx.crt_gdi.set_errno(EINVAL);
        return EINVAL;
    }
    let avail = dest_size - dest_len;
    let mut src_len = 0usize;
    while src_len < avail {
        // SAFETY: `src` is valid up to NUL or `avail`.
        if unsafe { *src.add(src_len) } == 0 {
            // SAFETY: `dest_len + src_len + 1 <= dest_size`.
            unsafe {
                ptr::copy(src, dest.add(dest_len), src_len + 1);
            }
            ctx.crt_gdi.set_errno(0);
            return 0;
        }
        src_len += 1;
    }
    // SAFETY: `dest_size > 0`; UCRT zeroes `dest[0]` on ERANGE.
    unsafe { *dest = 0 };
    ctx.crt_gdi.set_errno(ERANGE);
    ERANGE
});

fn parse_digit(ch: u8, radix: u32) -> Option<u32> {
    let d = match ch {
        b'0'..=b'9' => u32::from(ch - b'0'),
        b'a'..=b'z' => u32::from(ch - b'a') + 10,
        b'A'..=b'Z' => u32::from(ch - b'A') + 10,
        _ => return None,
    };
    (d < radix).then_some(d)
}

crt_abi_fn!(pub hle_crt_strtol(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> i32 {
    let ctx = default_os_ext();
    let set_end = |p: *const u8| {
        if valid_guest_mut_ptr(endptr) {
            // SAFETY: Caller passed writable `endptr`.
            unsafe { *endptr = p };
        }
    };
    if !valid_guest_ptr(nptr) || (base != 0 && !(2..=36).contains(&base)) {
        set_end(nptr);
        ctx.crt_gdi.set_errno(EINVAL);
        return 0;
    }
    let mut i = 0usize;
    // SAFETY: `nptr` is NUL-terminated.
    while matches!(unsafe { *nptr.add(i) }, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
        i += 1;
    }
    let mut neg = false;
    // SAFETY: Reading within NUL-terminated string.
    let sign_ch = unsafe { *nptr.add(i) };
    if sign_ch == b'-' {
        neg = true;
        i += 1;
    } else if sign_ch == b'+' {
        i += 1;
    }

    let mut radix = base as u32;
    let cur = unsafe { *nptr.add(i) };
    if radix == 0 {
        if cur == b'0' {
            let next = unsafe { *nptr.add(i + 1) };
            let next2 = if next != 0 {
                unsafe { *nptr.add(i + 2) }
            } else {
                0
            };
            if matches!(next, b'x' | b'X') && parse_digit(next2, 16).is_some() {
                radix = 16;
                i += 2;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16 && cur == b'0' {
        let next = unsafe { *nptr.add(i + 1) };
        let next2 = if next != 0 {
            unsafe { *nptr.add(i + 2) }
        } else {
            0
        };
        if matches!(next, b'x' | b'X') && parse_digit(next2, 16).is_some() {
            i += 2;
        }
    }

    // On Win64 LLP64, `long` is 32-bit signed (`i32::MIN..=i32::MAX`).
    let limit: u64 = if neg {
        (i32::MAX as u64) + 1
    } else {
        i32::MAX as u64
    };
    let mut acc: u64 = 0;
    let mut any = false;
    let mut overflow = false;
    let radix64 = u64::from(radix);

    loop {
        // SAFETY: Scanning until NUL or non-digit.
        let ch = unsafe { *nptr.add(i) };
        let Some(d) = parse_digit(ch, radix) else {
            break;
        };
        any = true;
        if !overflow {
            let next = acc.saturating_mul(radix64).saturating_add(u64::from(d));
            if next > limit {
                overflow = true;
                acc = limit;
            } else {
                acc = next;
            }
        }
        i += 1;
    }

    if !any {
        set_end(nptr);
        return 0;
    }
    set_end(unsafe { nptr.add(i) });
    if overflow {
        ctx.crt_gdi.set_errno(ERANGE);
        return if neg { i32::MIN } else { i32::MAX };
    }
    if neg {
        if acc == (i32::MAX as u64) + 1 {
            i32::MIN
        } else {
            -(acc as i32)
        }
    } else {
        acc as i32
    }
});

crt_abi_fn!(pub hle_crt_tolower(c: i32) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    }
});

#[cfg(target_arch = "x86_64")]
type CrtCmpFn = unsafe extern "win64" fn(*const c_void, *const c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type CrtCmpFn = unsafe extern "system" fn(*const c_void, *const c_void) -> i32;

#[inline]
unsafe fn swap_elem(base: *mut u8, width: usize, i: usize, j: usize) {
    if i != j {
        // SAFETY: Distinct non-overlapping `width`-byte elements inside `base`.
        unsafe {
            ptr::swap_nonoverlapping(base.add(i * width), base.add(j * width), width);
        }
    }
}

#[inline]
unsafe fn cmp_elem(base: *const u8, width: usize, i: usize, j: usize, cmp: CrtCmpFn) -> i32 {
    // SAFETY: Valid indices `i` and `j` within `base`.
    unsafe {
        cmp(
            base.add(i * width).cast::<c_void>(),
            base.add(j * width).cast::<c_void>(),
        )
    }
}

unsafe fn insertion_sort_range(base: *mut u8, width: usize, lo: usize, hi: usize, cmp: CrtCmpFn) {
    for i in (lo + 1)..hi {
        let mut j = i;
        while j > lo && unsafe { cmp_elem(base, width, j, j - 1, cmp) } < 0 {
            unsafe { swap_elem(base, width, j, j - 1) };
            j -= 1;
        }
    }
}

unsafe fn heapsort_range(base: *mut u8, width: usize, lo: usize, hi: usize, cmp: CrtCmpFn) {
    let n = hi - lo;
    if n <= 1 {
        return;
    }
    let sift_down = |start: usize, end: usize| {
        let mut root = start;
        loop {
            let child = 2 * root + 1;
            if child >= end {
                break;
            }
            let mut swap_idx = root;
            if unsafe { cmp_elem(base, width, lo + swap_idx, lo + child, cmp) } < 0 {
                swap_idx = child;
            }
            if child + 1 < end
                && unsafe { cmp_elem(base, width, lo + swap_idx, lo + child + 1, cmp) } < 0
            {
                swap_idx = child + 1;
            }
            if swap_idx == root {
                return;
            }
            unsafe { swap_elem(base, width, lo + root, lo + swap_idx) };
            root = swap_idx;
        }
    };
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        unsafe { swap_elem(base, width, lo, lo + end) };
        sift_down(0, end);
    }
}

unsafe fn introsort_range(
    base: *mut u8,
    width: usize,
    mut lo: usize,
    mut hi: usize,
    mut depth_limit: u32,
    cmp: CrtCmpFn,
) {
    while hi - lo > 16 {
        if depth_limit == 0 {
            unsafe { heapsort_range(base, width, lo, hi, cmp) };
            return;
        }
        depth_limit -= 1;

        // Median-of-three pivot placed at `lo`.
        let mid = lo + (hi - lo) / 2;
        let last = hi - 1;
        if unsafe { cmp_elem(base, width, mid, lo, cmp) } < 0 {
            unsafe { swap_elem(base, width, mid, lo) };
        }
        if unsafe { cmp_elem(base, width, last, lo, cmp) } < 0 {
            unsafe { swap_elem(base, width, last, lo) };
        }
        if unsafe { cmp_elem(base, width, mid, last, cmp) } < 0 {
            unsafe { swap_elem(base, width, mid, last) };
        }
        unsafe { swap_elem(base, width, lo, last) };

        // Three-way Dutch National Flag partition around `base[lo]`.
        let mut lt = lo;
        let mut gt = hi;
        let mut i = lo + 1;
        while i < gt {
            let c = unsafe { cmp_elem(base, width, i, lt, cmp) };
            if c < 0 {
                unsafe { swap_elem(base, width, lt, i) };
                lt += 1;
                i += 1;
            } else if c > 0 {
                gt -= 1;
                unsafe { swap_elem(base, width, i, gt) };
            } else {
                i += 1;
            }
        }

        // Recurse on smaller side, tail-iterate on larger side to bound stack depth to O(log N).
        if lt - lo < hi - gt {
            if lt - lo > 1 {
                unsafe { introsort_range(base, width, lo, lt, depth_limit, cmp) };
            }
            lo = gt;
        } else {
            if hi - gt > 1 {
                unsafe { introsort_range(base, width, gt, hi, depth_limit, cmp) };
            }
            hi = lt;
        }
    }
    if hi - lo > 1 {
        unsafe { insertion_sort_range(base, width, lo, hi, cmp) };
    }
}

crt_abi_fn!(pub hle_crt_qsort(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<CrtCmpFn>,
) -> () {
    if num == 0 {
        return;
    }
    if !valid_guest_mut_ptr(base) || width == 0 {
        default_os_ext().crt_gdi.set_errno(EINVAL);
        return;
    }
    let Some(cmp) = compare else {
        default_os_ext().crt_gdi.set_errno(EINVAL);
        return;
    };
    if num <= 1 {
        return;
    }
    let depth_limit = 2 * (usize::BITS - num.leading_zeros());
    // SAFETY: Caller supplies mutable array of `num` elements of `width` bytes.
    unsafe {
        introsort_range(base.cast::<u8>(), width, 0, num, depth_limit, cmp);
    }
});

crt_abi_fn!(pub hle_crt_bsearch(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    width: usize,
    compare: Option<CrtCmpFn>,
) -> *mut c_void {
    if !valid_guest_ptr(key) || width == 0 {
        default_os_ext().crt_gdi.set_errno(EINVAL);
        return ptr::null_mut();
    }
    let Some(cmp) = compare else {
        default_os_ext().crt_gdi.set_errno(EINVAL);
        return ptr::null_mut();
    };
    if num == 0 {
        return ptr::null_mut();
    }
    if !valid_guest_ptr(base) {
        default_os_ext().crt_gdi.set_errno(EINVAL);
        return ptr::null_mut();
    }
    let bytes = base.cast::<u8>();
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: `mid < num` inside sorted `base`. C contract requires `(key, elem)` order.
        let elem = unsafe { bytes.add(mid * width).cast::<c_void>() };
        let ord = unsafe { cmp(key, elem) };
        if ord == 0 {
            return elem.cast_mut();
        } else if ord < 0 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    ptr::null_mut()
});

crt_abi_fn!(pub hle_crt_acos(x: f64) -> f64 { x.acos() });
crt_abi_fn!(pub hle_crt_acosf(x: f32) -> f32 { x.acos() });
crt_abi_fn!(pub hle_crt_asin(x: f64) -> f64 { x.asin() });
crt_abi_fn!(pub hle_crt_asinf(x: f32) -> f32 { x.asin() });
crt_abi_fn!(pub hle_crt_atan(x: f64) -> f64 { x.atan() });
crt_abi_fn!(pub hle_crt_atanf(x: f32) -> f32 { x.atan() });

// ---- `gdi32.dll` In-Memory DC, DIBSection, BitBlt & Font Metric Helpers ----

crt_abi_fn!(pub hle_gdi32_create_compatible_dc(_hdc: *mut c_void) -> *mut c_void {
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "CreateCompatibleDC",
        HleCallDisposition::Handled,
    );
    let id = ctx.crt_gdi.next_gdi_id.fetch_add(1, Ordering::Relaxed);
    ctx.crt_gdi
        .gdi_dcs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id, GdiDcState::default());
    id as *mut c_void
});

crt_abi_fn!(pub hle_gdi32_delete_dc(hdc: *mut c_void) -> i32 {
    if !valid_guest_ptr(hdc) {
        return 0;
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "DeleteDC",
        HleCallDisposition::Handled,
    );
    let removed = ctx
        .crt_gdi
        .gdi_dcs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(hdc as usize))
        .is_some();
    if removed || (hdc as usize) < GDI_DYNAMIC_HANDLE_BASE {
        1
    } else {
        0
    }
});

fn alloc_tracked_bitmap(
    ctx: &super::Win64OsExtContext,
    width: u32,
    height: u32,
    bit_count: u16,
    top_down: bool,
    min_bytes: usize,
) -> Option<(usize, *mut u8)> {
    let stride = (u64::from(width) * u64::from(bit_count)).div_ceil(32) * 4;
    let calc_bytes = stride.checked_mul(u64::from(height))?;
    let total_u64 = calc_bytes.max(min_bytes as u64);
    if total_u64 == 0 || total_u64 > MAX_DIB_BYTES {
        return None;
    }
    let total = total_u64 as usize;
    let mut pixels = vec![0u8; total].into_boxed_slice();
    let bits_ptr = pixels.as_mut_ptr();
    let id = ctx.crt_gdi.next_gdi_id.fetch_add(1, Ordering::Relaxed);
    ctx.crt_gdi
        .gdi_bitmaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            id,
            GdiBitmapState {
                width,
                height,
                bit_count,
                stride: stride as usize,
                top_down,
                pixels: Pin::new(pixels),
            },
        );
    Some((id, bits_ptr))
}

crt_abi_fn!(pub hle_gdi32_create_compatible_bitmap(
    hdc: *mut c_void,
    cx: i32,
    cy: i32,
) -> *mut c_void {
    if !valid_guest_ptr(hdc) || cx < 0 || cy < 0 {
        return ptr::null_mut();
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "CreateCompatibleBitmap",
        HleCallDisposition::Handled,
    );
    let w = (cx as u32).max(1);
    let h = (cy as u32).max(1);
    alloc_tracked_bitmap(ctx, w, h, 32, true, 0)
        .map_or(ptr::null_mut(), |(id, _)| id as *mut c_void)
});

crt_abi_fn!(pub hle_gdi32_create_dib_section(
    _hdc: *mut c_void,
    pbmi: *const c_void,
    _usage: u32,
    ppv_bits: *mut *mut c_void,
    _h_section: *mut c_void,
    _offset: u32,
) -> *mut c_void {
    if valid_guest_mut_ptr(ppv_bits) {
        // SAFETY: `ppv_bits` is writable.
        unsafe { *ppv_bits = ptr::null_mut() };
    }
    if !valid_guest_ptr(pbmi) {
        return ptr::null_mut();
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "CreateDIBSection",
        HleCallDisposition::Handled,
    );
    let hdr = pbmi.cast::<u8>();
    // SAFETY: Caller supplies `BITMAPINFO` beginning with `biSize: u32`.
    let bi_size = unsafe { ptr::read_unaligned(hdr.cast::<u32>()) };
    let (width, height, bit_count, image_size) = if bi_size == 12 {
        // BITMAPCOREHEADER (12 bytes)
        let w = i32::from(unsafe { ptr::read_unaligned(hdr.add(4).cast::<u16>()) });
        let h = i32::from(unsafe { ptr::read_unaligned(hdr.add(6).cast::<u16>()) });
        let bpp = unsafe { ptr::read_unaligned(hdr.add(10).cast::<u16>()) };
        (w, h, bpp, 0u32)
    } else if bi_size >= 40 {
        // BITMAPINFOHEADER / V4 / V5
        let w = unsafe { ptr::read_unaligned(hdr.add(4).cast::<i32>()) };
        let h = unsafe { ptr::read_unaligned(hdr.add(8).cast::<i32>()) };
        let bpp = unsafe { ptr::read_unaligned(hdr.add(14).cast::<u16>()) };
        let img = unsafe { ptr::read_unaligned(hdr.add(20).cast::<u32>()) };
        (w, h, bpp, img)
    } else {
        return ptr::null_mut();
    };

    if width <= 0 || height == 0 {
        return ptr::null_mut();
    }
    let eff_bpp = if bit_count == 0 { 32 } else { bit_count };
    let min_bytes = (image_size as usize).min(MAX_DIB_BYTES as usize);
    let Some((id, bits_ptr)) = alloc_tracked_bitmap(
        ctx,
        width as u32,
        height.unsigned_abs(),
        eff_bpp,
        height < 0,
        min_bytes,
    ) else {
        return ptr::null_mut();
    };
    if valid_guest_mut_ptr(ppv_bits) {
        // SAFETY: `ppv_bits` is writable and `bits_ptr` points to pinned DIB pixel storage.
        unsafe { *ppv_bits = bits_ptr.cast::<c_void>() };
    }
    id as *mut c_void
});

crt_abi_fn!(pub hle_gdi32_delete_object(ho: *mut c_void) -> i32 {
    if !valid_guest_ptr(ho) {
        return 0;
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "DeleteObject",
        HleCallDisposition::Handled,
    );
    let handle = ho as usize;
    if handle < GDI_DYNAMIC_HANDLE_BASE {
        return 1;
    }
    i32::from(
        ctx.crt_gdi
            .gdi_bitmaps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle)
            .is_some(),
    )
});

crt_abi_fn!(pub hle_gdi32_select_object(hdc: *mut c_void, h: *mut c_void) -> *mut c_void {
    if !valid_guest_ptr(hdc) || !valid_guest_ptr(h) {
        return ptr::null_mut();
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "SelectObject",
        HleCallDisposition::Handled,
    );
    let handle = h as usize;
    let is_bitmap = ctx
        .crt_gdi
        .gdi_bitmaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&handle);
    if !is_bitmap {
        if let Some(prev) = super::godot_batch4::select_dc_object(hdc as usize, handle) {
            return prev as *mut c_void;
        }
    }
    let mut dcs = ctx
        .crt_gdi
        .gdi_dcs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(dc) = dcs.get_mut(&(hdc as usize)) {
        let prev = dc.selected_obj.unwrap_or(STOCK_DEFAULT_OBJ);
        dc.selected_obj = Some(handle);
        return prev as *mut c_void;
    }
    h
});

crt_abi_fn!(pub hle_gdi32_bit_blt(
    hdc_dest: *mut c_void,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    hdc_src: *mut c_void,
    x1: i32,
    y1: i32,
    rop: u32,
) -> i32 {
    if !valid_guest_ptr(hdc_dest) {
        return 0;
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "BitBlt",
        HleCallDisposition::Handled,
    );
    if rop != SRCCOPY || cx <= 0 || cy <= 0 || !valid_guest_ptr(hdc_src) {
        return 1;
    }
    let (dst_bmp_id, src_bmp_id) = {
        let dcs = ctx
            .crt_gdi
            .gdi_dcs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dst = dcs.get(&(hdc_dest as usize)).and_then(|d| d.selected_obj);
        let src = dcs.get(&(hdc_src as usize)).and_then(|d| d.selected_obj);
        (dst, src)
    };
    let fb_store = super::gdi_framebuffer::GdiFramebufferStore::global();
    // If the guest drew onto `hdc_src` via GDI raster primitives (ExtTextOutW,
    // RoundRect, Polygon, LineTo, Ellipse, etc.), copy that rendered surface directly
    // so drawing onto a memory DC with a selected compatible bitmap is preserved.
    if dst_bmp_id.is_none() && fb_store.has_surface(hdc_src as usize) {
        if fb_store.blit_hdc_to_hdc(
            hdc_dest as usize,
            x,
            y,
            cx,
            cy,
            hdc_src as usize,
            x1,
            y1,
        ) {
            super::gdi_framebuffer::present_and_capture_hdc(hdc_dest as usize);
        }
        return 1;
    }
    let Some(src_id) = src_bmp_id else {
        if dst_bmp_id.is_none()
            && fb_store.blit_hdc_to_hdc(
                hdc_dest as usize,
                x,
                y,
                cx,
                cy,
                hdc_src as usize,
                x1,
                y1,
            )
        {
            super::gdi_framebuffer::present_and_capture_hdc(hdc_dest as usize);
        }
        return 1;
    };
    let Some(dst_id) = dst_bmp_id else {
        // Window DC destination (e.g. `GetDC`/`BeginPaint`): blit source bitmap
        // directly into the shared software framebuffer and present/capture.
        let blit_ok = {
            let bitmaps = ctx
                .crt_gdi
                .gdi_bitmaps
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(src_bmp) = bitmaps.get(&src_id) else {
                return 1;
            };
            super::gdi_framebuffer::GdiFramebufferStore::global().blit_bitmap_to_hdc(
                hdc_dest as usize,
                x,
                y,
                cx,
                cy,
                src_bmp.width,
                src_bmp.height,
                src_bmp.bit_count,
                src_bmp.stride,
                src_bmp.top_down,
                &src_bmp.pixels,
                x1,
                y1,
            )
        };
        if blit_ok {
            super::gdi_framebuffer::present_and_capture_hdc(hdc_dest as usize);
        }
        return 1;
    };
    if dst_id == src_id {
        return 1;
    }
    let mut bitmaps = ctx
        .crt_gdi
        .gdi_bitmaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (Some(src_bmp), Some(dst_bmp)) = (bitmaps.get(&src_id), bitmaps.get(&dst_id)) else {
        return 1;
    };
    if src_bmp.bit_count != dst_bmp.bit_count || src_bmp.bit_count < 8 {
        return 1;
    }
    let bpp_bytes = usize::from(src_bmp.bit_count / 8);
    let sx0 = x1.max(0) as u32;
    let sy0 = y1.max(0) as u32;
    let dx0 = x.max(0) as u32;
    let dy0 = y.max(0) as u32;
    if sx0 >= src_bmp.width || sy0 >= src_bmp.height || dx0 >= dst_bmp.width || dy0 >= dst_bmp.height
    {
        return 1;
    }
    let copy_w = (cx as u32)
        .min(src_bmp.width - sx0)
        .min(dst_bmp.width - dx0) as usize;
    let copy_h = (cy as u32)
        .min(src_bmp.height - sy0)
        .min(dst_bmp.height - dy0) as usize;
    let row_bytes = copy_w.saturating_mul(bpp_bytes);

    let src_stride = src_bmp.stride;
    let dst_stride = dst_bmp.stride;
    let mut staged_rows = Vec::with_capacity(copy_h * row_bytes);
    for row in 0..copy_h {
        let s_off = ((sy0 as usize + row) * src_stride) + (sx0 as usize * bpp_bytes);
        if s_off + row_bytes <= src_bmp.pixels.len() {
            staged_rows.extend_from_slice(&src_bmp.pixels[s_off..s_off + row_bytes]);
        }
    }
    if staged_rows.len() == copy_h * row_bytes {
        if let Some(dst_mut) = bitmaps.get_mut(&dst_id) {
            for row in 0..copy_h {
                let d_off = ((dy0 as usize + row) * dst_stride) + (dx0 as usize * bpp_bytes);
                let s_slice = &staged_rows[row * row_bytes..(row + 1) * row_bytes];
                if d_off + row_bytes <= dst_mut.pixels.len() {
                    dst_mut.pixels[d_off..d_off + row_bytes].copy_from_slice(s_slice);
                }
            }
        }
    }
    1
});

crt_abi_fn!(pub hle_gdi32_get_text_extent_point32_w(
    hdc: *mut c_void,
    lp_string: *const u16,
    c: i32,
    psizl: *mut GdiSize,
) -> i32 {
    if !valid_guest_mut_ptr(psizl) {
        return 0;
    }
    if !valid_guest_ptr(hdc) || c < 0 || (c > 0 && !valid_guest_ptr(lp_string)) {
        // SAFETY: `psizl` is writable.
        unsafe { ptr::write_unaligned(psizl, GdiSize { cx: 0, cy: 0 }) };
        return 0;
    }
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        GDI32_DLL,
        "GetTextExtentPoint32W",
        HleCallDisposition::Handled,
    );
    let extent = GdiSize {
        cx: c.saturating_mul(8),
        cy: 16,
    };
    // SAFETY: `psizl` is writable.
    unsafe { ptr::write_unaligned(psizl, extent) };
    1
});

// ---- `shell32.dll` Sandboxed Extras ----

crt_abi_fn!(pub hle_shell_drag_query_file_w(
    _h_drop: *mut c_void,
    i_file: u32,
    lpsz_file: *mut u16,
    cch: u32,
) -> u32 {
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        SHELL32_DLL,
        "DragQueryFileW",
        HleCallDisposition::Stubbed,
    );
    if i_file != u32::MAX && valid_guest_mut_ptr(lpsz_file) && cch > 0 {
        // SAFETY: `lpsz_file` has at least 1 writable `u16`.
        unsafe { *lpsz_file = 0 };
    }
    0
});

fn sandbox_shell_execute(sym_name: &str) -> *mut c_void {
    let ctx = default_os_ext();
    record_call(
        ctx.recorder(),
        SHELL32_DLL,
        sym_name,
        HleCallDisposition::Stubbed,
    );
    if let Some(hooks) = active_hooks() {
        (hooks.set_last_error)(ERROR_ACCESS_DENIED);
    }
    SE_ERR_ACCESSDENIED as *mut c_void
}

crt_abi_fn!(pub hle_shell_execute_a(
    _hwnd: *mut c_void,
    _lp_operation: *const u8,
    _lp_file: *const u8,
    _lp_parameters: *const u8,
    _lp_directory: *const u8,
    _n_show_cmd: i32,
) -> *mut c_void {
    sandbox_shell_execute("ShellExecuteA")
});

crt_abi_fn!(pub hle_shell_execute_w(
    _hwnd: *mut c_void,
    _lp_operation: *const u16,
    _lp_file: *const u16,
    _lp_parameters: *const u16,
    _lp_directory: *const u16,
    _n_show_cmd: i32,
) -> *mut c_void {
    sandbox_shell_execute("ShellExecuteW")
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        ("msvcrt.dll" | "ucrtbase.dll", "fseek") => hle_crt_fseek as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fseeki64") => hle_crt_fseeki64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ftell") => hle_crt_ftell as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_ftelli64") => hle_crt_ftelli64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "feof") => hle_crt_feof as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ferror") => hle_crt_ferror as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgets") => hle_crt_fgets as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fopen_s") => hle_crt_fopen_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wfopen_s") => hle_crt_wfopen_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wstat64") => hle_crt_wstat64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wchdir") => hle_crt_wchdir as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wgetcwd") => hle_crt_wgetcwd as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcpy") => hle_crt_strcpy as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strncpy") => hle_crt_strncpy as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcpy_s") => hle_crt_strcpy_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcat_s") => hle_crt_strcat_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strtol") => hle_crt_strtol as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tolower") => hle_crt_tolower as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "qsort") => hle_crt_qsort as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "bsearch") => hle_crt_bsearch as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "acos") => hle_crt_acos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "acosf") => hle_crt_acosf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "asin") => hle_crt_asin as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "asinf") => hle_crt_asinf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atan") => hle_crt_atan as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atanf") => hle_crt_atanf as *const () as usize,
        ("gdi32.dll", "CreateCompatibleDC") => hle_gdi32_create_compatible_dc as *const () as usize,
        ("gdi32.dll", "DeleteDC") => hle_gdi32_delete_dc as *const () as usize,
        ("gdi32.dll", "CreateCompatibleBitmap") => {
            hle_gdi32_create_compatible_bitmap as *const () as usize
        }
        ("gdi32.dll", "CreateDIBSection") => hle_gdi32_create_dib_section as *const () as usize,
        ("gdi32.dll", "DeleteObject") => hle_gdi32_delete_object as *const () as usize,
        ("gdi32.dll", "SelectObject") => hle_gdi32_select_object as *const () as usize,
        ("gdi32.dll", "BitBlt") => hle_gdi32_bit_blt as *const () as usize,
        ("gdi32.dll", "GetTextExtentPoint32W") => {
            hle_gdi32_get_text_extent_point32_w as *const () as usize
        }
        ("shell32.dll", "DragQueryFileW") => hle_shell_drag_query_file_w as *const () as usize,
        ("shell32.dll", "ShellExecuteA") => hle_shell_execute_a as *const () as usize,
        ("shell32.dll", "ShellExecuteW") => hle_shell_execute_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
        (fn($($arg:ty),* $(,)?)) => { unsafe extern "win64" fn($($arg),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
        (fn($($arg:ty),* $(,)?)) => { unsafe extern "system" fn($($arg),*) };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn cmp_i32_asc(a: *const c_void, b: *const c_void) -> i32 {
        let va = *a.cast::<i32>();
        let vb = *b.cast::<i32>();
        va.cmp(&vb) as i32
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn cmp_i32_asc(a: *const c_void, b: *const c_void) -> i32 {
        let va = *a.cast::<i32>();
        let vb = *b.cast::<i32>();
        va.cmp(&vb) as i32
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(C)]
    struct PairItem {
        key: i32,
        tag: u64,
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn cmp_pair_key(a: *const c_void, b: *const c_void) -> i32 {
        let pa = &*a.cast::<PairItem>();
        let pb = &*b.cast::<PairItem>();
        pa.key.cmp(&pb.key) as i32
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn cmp_pair_key(a: *const c_void, b: *const c_void) -> i32 {
        let pa = &*a.cast::<PairItem>();
        let pb = &*b.cast::<PairItem>();
        pa.key.cmp(&pb.key) as i32
    }

    #[test]
    fn crt_string_safe_ops_strtol_tolower_qsort_and_bsearch() {
        // strcpy / strncpy / strcpy_s / strcat_s
        let mut buf = [0xAAu8; 16];
        let src = c"hello".as_ptr().cast::<u8>();
        unsafe {
            assert_eq!(hle_crt_strcpy(buf.as_mut_ptr(), src), buf.as_mut_ptr());
            assert_eq!(&buf[..6], b"hello\0");

            let mut pad_buf = [0xFFu8; 8];
            hle_crt_strncpy(pad_buf.as_mut_ptr(), c"abc".as_ptr().cast(), 8);
            assert_eq!(&pad_buf, b"abc\0\0\0\0\0");

            let mut sbuf = [0u8; 8];
            assert_eq!(
                hle_crt_strcpy_s(sbuf.as_mut_ptr(), 8, c"hi".as_ptr().cast()),
                0
            );
            assert_eq!(&sbuf[..3], b"hi\0");
            assert_eq!(
                hle_crt_strcat_s(sbuf.as_mut_ptr(), 8, c"!".as_ptr().cast()),
                0
            );
            assert_eq!(&sbuf[..4], b"hi!\0");

            // Overflow sets ERANGE and zeroes destination.
            assert_eq!(
                hle_crt_strcpy_s(sbuf.as_mut_ptr(), 4, c"toolong".as_ptr().cast()),
                ERANGE
            );
            assert_eq!(sbuf[0], 0);
            assert_eq!(
                hle_crt_strcpy_s(sbuf.as_mut_ptr(), 5, c"abcd".as_ptr().cast()),
                0
            );
            assert_eq!(
                hle_crt_strcat_s(sbuf.as_mut_ptr(), 5, c"z".as_ptr().cast()),
                ERANGE
            );
            assert_eq!(sbuf[0], 0);
            assert_eq!(hle_crt_strcpy_s(ptr::null_mut(), 4, src), EINVAL);
        }

        // strtol (LLP64 32-bit signed long) & tolower
        unsafe {
            let mut end: *const u8 = ptr::null();
            assert_eq!(
                hle_crt_strtol(c"  -42px".as_ptr().cast(), &mut end, 10),
                -42
            );
            assert_eq!(read_cstr_bounded(end, 8).as_deref(), Some("px"));
            assert_eq!(hle_crt_strtol(c"0x1aF".as_ptr().cast(), &mut end, 0), 0x1AF);
            assert_eq!(hle_crt_strtol(c"077".as_ptr().cast(), &mut end, 0), 63);
            assert_eq!(hle_crt_strtol(c"0xyz".as_ptr().cast(), &mut end, 0), 0);
            assert_eq!(read_cstr_bounded(end, 8).as_deref(), Some("xyz"));
            assert_eq!(
                hle_crt_strtol(c"999999999999".as_ptr().cast(), &mut end, 10),
                i32::MAX
            );
            assert_eq!(
                hle_crt_strtol(c"-999999999999".as_ptr().cast(), &mut end, 10),
                i32::MIN
            );
        }
        unsafe {
            assert_eq!(hle_crt_tolower(b'A' as i32), b'a' as i32);
            assert_eq!(hle_crt_tolower(b'z' as i32), b'z' as i32);
            assert_eq!(hle_crt_tolower(-1), -1);
        }

        // qsort + bsearch on scalar i32 and multi-field structs
        let mut nums = [
            42i32, -7, 19, 42, 0, -100, 7, 19, 3, 99, -1, 5, 5, 2, 11, -50, 88, 1,
        ];
        unsafe {
            hle_crt_qsort(
                nums.as_mut_ptr().cast(),
                nums.len(),
                std::mem::size_of::<i32>(),
                Some(cmp_i32_asc),
            );
        }
        assert!(nums.windows(2).all(|w| w[0] <= w[1]));

        let mut pairs = [
            PairItem { key: 30, tag: 3 },
            PairItem { key: 10, tag: 1 },
            PairItem { key: 20, tag: 2 },
        ];
        unsafe {
            hle_crt_qsort(
                pairs.as_mut_ptr().cast(),
                pairs.len(),
                std::mem::size_of::<PairItem>(),
                Some(cmp_pair_key),
            );
            let needle = PairItem { key: 20, tag: 0 };
            let found = hle_crt_bsearch(
                ptr::addr_of!(needle).cast(),
                pairs.as_ptr().cast(),
                pairs.len(),
                std::mem::size_of::<PairItem>(),
                Some(cmp_pair_key),
            );
            assert!(!found.is_null());
            assert_eq!((*found.cast::<PairItem>()).tag, 2);

            let missing = PairItem { key: 99, tag: 0 };
            assert!(hle_crt_bsearch(
                ptr::addr_of!(missing).cast(),
                pairs.as_ptr().cast(),
                pairs.len(),
                std::mem::size_of::<PairItem>(),
                Some(cmp_pair_key),
            )
            .is_null());
        }
    }

    #[test]
    fn crt_trig_acos_asin_atan_match_std() {
        unsafe {
            assert!((hle_crt_acos(0.5) - std::f64::consts::FRAC_PI_3).abs() < 1e-12);
            assert!((hle_crt_asin(0.5) - std::f64::consts::FRAC_PI_6).abs() < 1e-12);
            assert!((hle_crt_atan(1.0) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
            assert!((hle_crt_acosf(0.0) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
            assert!((hle_crt_asinf(1.0) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
            assert!((hle_crt_atanf(0.0)).abs() < 1e-6);
        }
    }

    #[test]
    fn crt_stdio_fopen_s_fseek_ftell_fgets_feof_ferror_wstat64_and_cwd() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        struct DetachGuard;
        impl Drop for DetachGuard {
            fn drop(&mut self) {
                default_os_ext().detach_runtime_hooks();
            }
        }
        let _detach_guard = DetachGuard;
        let temp_dir =
            std::env::temp_dir().join(format!("al_crt_gdi_ext_test_{}", std::process::id()));
        let sub_dir = temp_dir.join("sub");
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&sub_dir).unwrap();
        let file_path = sub_dir.join("hello.txt");
        fs::write(&file_path, b"first line\nsecond line").unwrap();

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("T:\\", &temp_dir).unwrap();
        default_os_ext().attach_vfs(vfs);

        let w_sub = wide_z("T:\\sub");
        assert_eq!(unsafe { hle_crt_wchdir(w_sub.as_ptr()) }, 0);

        let mut cwd_buf = [0u16; 64];
        unsafe {
            assert!(!hle_crt_wgetcwd(cwd_buf.as_mut_ptr(), 64).is_null());
            assert_eq!(
                read_wstr_bounded(cwd_buf.as_ptr(), 64).as_deref(),
                Some("T:\\sub")
            );

            let dyn_cwd = hle_crt_wgetcwd(ptr::null_mut(), 0);
            assert!(!dyn_cwd.is_null());
            assert_eq!(read_wstr_bounded(dyn_cwd, 64).as_deref(), Some("T:\\sub"));
            assert!(default_os_ext().crt_gdi.free_standalone_cwd(dyn_cwd));
        }

        let w_rel = wide_z("hello.txt");
        let mut st = CrtStat64::default();
        assert_eq!(unsafe { hle_crt_wstat64(w_rel.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_size, 22);
        assert_eq!(st.st_mode & 0o170000, 0o100000);

        let mut fp: *mut c_void = ptr::null_mut();
        let w_mode = wide_z("rb");
        assert_eq!(
            unsafe { hle_crt_wfopen_s(&mut fp, w_rel.as_ptr(), w_mode.as_ptr()) },
            0
        );
        assert!(!fp.is_null());

        let mut line = [0u8; 32];
        unsafe {
            assert!(!hle_crt_fgets(line.as_mut_ptr(), 32, fp).is_null());
            assert_eq!(
                read_cstr_bounded(line.as_ptr(), 32).as_deref(),
                Some("first line\n")
            );
            assert_eq!(hle_crt_ftell(fp), 11);
            assert_eq!(hle_crt_feof(fp), 0);
            assert_eq!(hle_crt_ferror(fp), 0);

            assert!(!hle_crt_fgets(line.as_mut_ptr(), 32, fp).is_null());
            assert_eq!(
                read_cstr_bounded(line.as_ptr(), 32).as_deref(),
                Some("second line")
            );
            assert_eq!(hle_crt_feof(fp), 1);
            assert!(hle_crt_fgets(line.as_mut_ptr(), 32, fp).is_null());

            assert_eq!(hle_crt_fseek(fp, 0, SEEK_END), 0);
            assert_eq!(hle_crt_ftell(fp), 22);
            assert_eq!(hle_crt_feof(fp), 0);
            assert_eq!(hle_crt_fseek(fp, -6, SEEK_CUR), 0);
            assert_eq!(hle_crt_ftell(fp), 16);
        }
        assert!(default_os_ext().crt_gdi.close_standalone_stream(fp));

        // Reset CWD back to root before cleanup.
        let w_root = wide_z("T:\\");
        assert_eq!(unsafe { hle_crt_wchdir(w_root.as_ptr()) }, 0);
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn gdi32_dc_dib_section_bitblt_delete_object_and_text_extent() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let base_dcs = default_os_ext().crt_gdi.live_gdi_dc_count();
        let base_bmps = default_os_ext().crt_gdi.live_gdi_bitmap_count();

        let src_dc = unsafe { hle_gdi32_create_compatible_dc(ptr::null_mut()) };
        let dst_dc = unsafe { hle_gdi32_create_compatible_dc(ptr::null_mut()) };
        assert!(!src_dc.is_null() && !dst_dc.is_null());

        // 4x2 top-down 32-bit DIB section (`BITMAPINFOHEADER`).
        let mut bmi = [0u8; 40];
        bmi[0..4].copy_from_slice(&40u32.to_le_bytes());
        bmi[4..8].copy_from_slice(&4i32.to_le_bytes());
        bmi[8..12].copy_from_slice(&(-2i32).to_le_bytes());
        bmi[12..14].copy_from_slice(&1u16.to_le_bytes());
        bmi[14..16].copy_from_slice(&32u16.to_le_bytes());

        let mut src_bits: *mut c_void = ptr::null_mut();
        let mut dst_bits: *mut c_void = ptr::null_mut();
        let src_bmp = unsafe {
            hle_gdi32_create_dib_section(
                src_dc,
                bmi.as_ptr().cast(),
                0,
                &mut src_bits,
                ptr::null_mut(),
                0,
            )
        };
        let dst_bmp = unsafe {
            hle_gdi32_create_dib_section(
                dst_dc,
                bmi.as_ptr().cast(),
                0,
                &mut dst_bits,
                ptr::null_mut(),
                0,
            )
        };
        assert!(!src_bmp.is_null() && !dst_bmp.is_null());
        assert!(!src_bits.is_null() && !dst_bits.is_null());

        unsafe {
            let src_slice = std::slice::from_raw_parts_mut(src_bits.cast::<u8>(), 4 * 2 * 4);
            src_slice[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0xFF]);

            let old_src = hle_gdi32_select_object(src_dc, src_bmp);
            let old_dst = hle_gdi32_select_object(dst_dc, dst_bmp);
            assert_eq!(old_src as usize, STOCK_DEFAULT_OBJ);
            assert_eq!(old_dst as usize, STOCK_DEFAULT_OBJ);

            assert_eq!(
                hle_gdi32_bit_blt(dst_dc, 0, 0, 4, 2, src_dc, 0, 0, SRCCOPY),
                1
            );
            let dst_slice = std::slice::from_raw_parts(dst_bits.cast::<u8>(), 4 * 2 * 4);
            assert_eq!(&dst_slice[0..4], &[0x11, 0x22, 0x33, 0xFF]);

            let mut sz = GdiSize::default();
            let text = wide_z("Hello");
            assert_eq!(
                hle_gdi32_get_text_extent_point32_w(dst_dc, text.as_ptr(), 5, &mut sz),
                1
            );
            assert_eq!(sz, GdiSize { cx: 40, cy: 16 });

            assert_eq!(hle_gdi32_delete_object(src_bmp), 1);
            assert_eq!(hle_gdi32_delete_object(src_bmp), 0); // double delete
            assert_eq!(hle_gdi32_delete_object(dst_bmp), 1);
            assert_eq!(hle_gdi32_delete_object(STOCK_DEFAULT_OBJ as *mut c_void), 1);
            assert_eq!(hle_gdi32_delete_dc(src_dc), 1);
            assert_eq!(hle_gdi32_delete_dc(dst_dc), 1);
            assert_eq!(hle_gdi32_delete_dc(dst_dc), 0);
        }
        assert_eq!(default_os_ext().crt_gdi.live_gdi_dc_count(), base_dcs);
        assert_eq!(default_os_ext().crt_gdi.live_gdi_bitmap_count(), base_bmps);
    }

    #[test]
    fn shell32_sandbox_blocks_shell_execute_and_drag_query() {
        let shell_exec_w: abi_fn!(
            fn(*mut c_void, *const u16, *const u16, *const u16, *const u16, i32) -> *mut c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "ShellExecuteW").unwrap() as usize,
            )
        };
        let shell_exec_a: abi_fn!(
            fn(*mut c_void, *const u8, *const u8, *const u8, *const u8, i32) -> *mut c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "ShellExecuteA").unwrap() as usize,
            )
        };
        let drag_query: abi_fn!(fn(*mut c_void, u32, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "DragQueryFileW").unwrap() as usize,
            )
        };

        let op_w = wide_z("open");
        let url_w = wide_z("https://example.invalid");
        unsafe {
            let rw = shell_exec_w(
                ptr::null_mut(),
                op_w.as_ptr(),
                url_w.as_ptr(),
                ptr::null(),
                ptr::null(),
                1,
            );
            assert_eq!(rw as usize, SE_ERR_ACCESSDENIED);
            let ra = shell_exec_a(
                ptr::null_mut(),
                c"open".as_ptr().cast(),
                c"cmd.exe".as_ptr().cast(),
                ptr::null(),
                ptr::null(),
                1,
            );
            assert_eq!(ra as usize, SE_ERR_ACCESSDENIED);

            let mut dropped = [0x1234u16; 8];
            assert_eq!(drag_query(ptr::null_mut(), u32::MAX, ptr::null_mut(), 0), 0);
            assert_eq!(drag_query(ptr::null_mut(), 0, dropped.as_mut_ptr(), 8), 0);
            assert_eq!(dropped[0], 0);
        }

        for (dll, sym, expected) in [
            (
                "msvcrt.dll",
                "fseek",
                crate::resolver::ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-stdio-l1-1-0.dll",
                "fopen_s",
                crate::resolver::ImportResolution::HleImplemented,
            ),
            (
                "msvcrt.dll",
                "qsort",
                crate::resolver::ImportResolution::HleImplemented,
            ),
            (
                "gdi32.dll",
                "CreateDIBSection",
                crate::resolver::ImportResolution::HleImplemented,
            ),
            (
                "shell32.dll",
                "ShellExecuteW",
                crate::resolver::ImportResolution::HleStubbed,
            ),
            (
                "shell32.dll",
                "DragQueryFileW",
                crate::resolver::ImportResolution::HleStubbed,
            ),
        ] {
            assert_eq!(
                crate::resolver::classify_import(
                    dll,
                    &al_loader::ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                expected,
                "unexpected classification for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing win64 export for {dll}!{sym}"
            );
        }
    }
}
