//! Sandboxed pure-Rust Win64 HLE extensions closing all remaining missing
//! `msvcrt.dll` (`28` symbols), `gdi32.dll` (`10` symbols), and `ws2_32.dll`
//! (`2` symbols: `getaddrinfo`, `freeaddrinfo`) standalone Linux Win64 imports
//! for `Godot_v4.8-stable_win64.exe`, built with Rust `std` only and zero host
//! network, process, or filesystem escapes.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/crt-alphabetical-function-reference
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ws2tcpip/

use super::bgfx_wgpu_100::CrtTm;
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::vfs::VfsRouter;
use crate::winsock_sandbox::{
    SandboxAddrInfo, SandboxSockAddr, WinsockSandbox, AF_INET, AF_INET6, AF_UNSPEC, IPPROTO_TCP,
    IPPROTO_UDP, SOCK_DGRAM, SOCK_STREAM,
};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::alloc::{alloc_zeroed, dealloc, Layout};
#[cfg(test)]
use std::cell::RefCell;
use std::cell::{Cell, UnsafeCell};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::PathBuf;
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

macro_rules! gfinal_abi_fn {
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

const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const GDI32_DLL: &str = "gdi32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";

const ENOENT: i32 = 2;
const EBADF: i32 = 9;
const EACCES: i32 = 13;
const EEXIST: i32 = 17;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const O_WRONLY: i32 = 0x0001;
const O_RDWR: i32 = 0x0002;
const O_ACCMODE: i32 = 0x0003;
const O_APPEND: i32 = 0x0008;
const O_TEMPORARY: i32 = 0x0040;
const O_CREAT: i32 = 0x0100;
const O_TRUNC: i32 = 0x0200;
const O_EXCL: i32 = 0x0400;

const OUT_TO_DEFAULT: i32 = 0;
const OUT_TO_MSGBOX: i32 = 2;
const REPORT_ERRMODE: i32 = 3;

const DEFAULT_MAXSTDIO: i32 = 512;
const MIN_MAXSTDIO: i32 = 20;
const MAX_MAXSTDIO: i32 = 8192;
const MAX_TIME64_SECS: i64 = 32_535_215_999; // 3000-12-31 23:59:59 UTC

const GDI_FINAL_HANDLE_BASE: usize = 0x4746_0001;
const CRT_GDI_DYNAMIC_HANDLE_BASE: usize = 0x0003_1000;
const MAX_DIB_BYTES: u64 = 256 * 1024 * 1024;
const CLR_INVALID: u32 = 0xFFFF_FFFF;
const DEFAULT_SCREEN_W: i32 = 1920;
const DEFAULT_SCREEN_H: i32 = 1080;
const MAX_SURFACE_DIM: u32 = 4096;

const RGN_ERROR: i32 = 0;
const NULLREGION: i32 = 1;
const SIMPLEREGION: i32 = 2;
const COMPLEXREGION: i32 = 3;

const RGN_AND: i32 = 1;
const RGN_OR: i32 = 2;
const RGN_XOR: i32 = 3;
const RGN_DIFF: i32 = 4;
const RGN_COPY: i32 = 5;

const ALTERNATE: i32 = 1;
const WINDING: i32 = 2;

const WGL_PIXEL_FORMAT_INDEX: i32 = 1;

const WSAEFAULT: i32 = 10014;
const WSAEINVAL: i32 = 10022;
const WSAHOST_NOT_FOUND: i32 = 11001;
const WSA_SUCCESS: i32 = 0;
const AI_CANONNAME: i32 = 0x0002;

/// Win64 MSVCRT legacy `struct _stat32` layout (36 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtStat32 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub st_size: i32,
    pub st_atime: i32,
    pub st_mtime: i32,
    pub st_ctime: i32,
}

const _: () = assert!(size_of::<CrtStat32>() == 36);

/// Win32 `POINT` structure (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GdiPoint {
    pub x: i32,
    pub y: i32,
}

const _: () = assert!(size_of::<GdiPoint>() == 8);

/// Axis-aligned Win32 `RECT` structure (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GdiRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

const _: () = assert!(size_of::<GdiRect>() == 16);

/// Win32 `PIXELFORMATDESCRIPTOR` layout (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PixelFormatDescriptor {
    pub n_size: u16,
    pub n_version: u16,
    pub dw_flags: u32,
    pub i_pixel_type: u8,
    pub c_color_bits: u8,
    pub c_red_bits: u8,
    pub c_red_shift: u8,
    pub c_green_bits: u8,
    pub c_green_shift: u8,
    pub c_blue_bits: u8,
    pub c_blue_shift: u8,
    pub c_alpha_bits: u8,
    pub c_alpha_shift: u8,
    pub c_accum_bits: u8,
    pub c_accum_red_bits: u8,
    pub c_accum_green_bits: u8,
    pub c_accum_blue_bits: u8,
    pub c_accum_alpha_bits: u8,
    pub c_depth_bits: u8,
    pub c_stencil_bits: u8,
    pub c_aux_buffers: u8,
    pub i_layer_type: u8,
    pub b_reserved: u8,
    pub dw_layer_mask: u32,
    pub dw_visible_mask: u32,
    pub dw_damage_mask: u32,
}

const _: () = assert!(size_of::<PixelFormatDescriptor>() == 40);

/// Win64 `ADDRINFOA` layout (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AddrInfoA {
    pub ai_flags: i32,
    pub ai_family: i32,
    pub ai_socktype: i32,
    pub ai_protocol: i32,
    pub ai_addrlen: usize,
    pub ai_canonname: *mut u8,
    pub ai_addr: *mut u8,
    pub ai_next: *mut AddrInfoA,
}

const _: () = assert!(size_of::<AddrInfoA>() == 48);

/// Runtime hook signature for Winsock `getaddrinfo` resolution.
pub type WinsockGetAddrInfoFn = fn(
    node: Option<&str>,
    service: Option<&str>,
    af_hint: i32,
    sock_type_hint: i32,
) -> Result<Vec<SandboxAddrInfo>, i32>;

/// Runtime hooks bridging `godot_msvcrt_gdi_final` with an active `al-runtime` Linux PE64 run.
pub struct GodotMsvcrtGdiFinalRuntimeHooks {
    pub set_errno: fn(code: i32),
    pub get_errno: fn() -> i32,
    pub open_fd_flags: fn(path: &str, oflag: i32, pmode: i32) -> Result<i32, i32>,
    pub fopen_path: fn(path: &str, mode: &str) -> Result<*mut c_void, i32>,
    pub chsize_fd: fn(fd: i32, size: i32) -> Result<(), i32>,
    pub fstat_fd: fn(fd: i32) -> Result<CrtStat32, i32>,
    pub resolve_host_path: fn(raw_path: &str) -> Option<PathBuf>,
    pub stream_rewind: fn(stream: *mut c_void) -> Result<(), i32>,
    pub stream_exists: fn(stream: *mut c_void) -> bool,
    pub stream_write: fn(stream: *mut c_void, bytes: &[u8]) -> bool,
    pub assert_abort: fn(msg: &str, file: &str, line: u32) -> !,
    pub winsock_getaddrinfo: WinsockGetAddrInfoFn,
    pub winsock_set_last_error: fn(err: i32),
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotMsvcrtGdiFinalRuntimeHooks>> =
    RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_msvcrt_gdi_final`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotMsvcrtGdiFinalRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotMsvcrtGdiFinalRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

thread_local! {
    static TLS_LAST_ERRNO: Cell<i32> = const { Cell::new(0) };
    #[cfg(test)]
    static TLS_TEST_VFS: RefCell<Option<Arc<VfsRouter>>> = const { RefCell::new(None) };
    static TLS_GMTIME_TM: UnsafeCell<CrtTm> = const {
        UnsafeCell::new(CrtTm {
            tm_sec: 0,
            tm_min: 0,
            tm_hour: 0,
            tm_mday: 1,
            tm_mon: 0,
            tm_year: 70,
            tm_wday: 4,
            tm_yday: 0,
            tm_isdst: 0,
        })
    };
}

#[derive(Debug)]
struct StandaloneOpenFd {
    file: File,
    host_path: PathBuf,
    delete_on_close: bool,
}

#[derive(Debug)]
struct StandaloneStream {
    _iob: Pin<Box<[u8; 64]>>,
    file: File,
    cursor: u64,
    eof: bool,
    err: bool,
}

#[derive(Debug)]
struct TrackedBitmap {
    width: u32,
    height: u32,
    planes: u16,
    bit_count: u16,
    word_stride: usize,
    pixels: Vec<u8>,
}

#[derive(Debug, Clone)]
struct TrackedRegion {
    rects: Vec<GdiRect>,
    is_complex_poly: bool,
}

#[derive(Debug)]
struct DcSurface {
    width: u32,
    height: u32,
    pixels: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct OwnedBlock {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: Managed strictly under `Mutex` and freed on `freeaddrinfo` or `Drop`.
unsafe impl Send for OwnedBlock {}

/// Thread-safe state for final `msvcrt.dll`, `gdi32.dll`, and `ws2_32.dll` HLE handlers.
#[derive(Debug)]
pub struct GodotMsvcrtGdiFinalState {
    start_instant: Instant,
    max_stdio: AtomicI32,
    error_mode: AtomicI32,
    tz_set_count: AtomicU32,
    last_errno: AtomicI32,
    last_error_fallback: AtomicU32,
    wsa_last_error: AtomicI32,
    last_assert: Mutex<Option<(String, String, u32)>>,
    last_perror: Mutex<Option<String>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    fallback_recorder: FlightRecorder,
    standalone_cwd: Mutex<String>,
    next_standalone_fd: AtomicI32,
    standalone_fds: Mutex<BTreeMap<i32, StandaloneOpenFd>>,
    standalone_streams: Mutex<BTreeMap<usize, StandaloneStream>>,
    next_gdi_handle: AtomicUsize,
    bitmaps: Mutex<BTreeMap<usize, TrackedBitmap>>,
    regions: Mutex<BTreeMap<usize, TrackedRegion>>,
    dc_surfaces: Mutex<BTreeMap<usize, DcSurface>>,
    dc_pixel_formats: Mutex<BTreeMap<usize, i32>>,
    standalone_winsock: WinsockSandbox,
    addrinfo_lists: Mutex<BTreeMap<usize, Vec<OwnedBlock>>>,
}

impl Default for GodotMsvcrtGdiFinalState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GodotMsvcrtGdiFinalState {
    fn drop(&mut self) {
        let lists = std::mem::take(
            &mut *self
                .addrinfo_lists
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, blocks) in lists {
            free_owned_blocks(blocks);
        }
        let fds = std::mem::take(
            &mut *self
                .standalone_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, entry) in fds {
            let delete_path = entry.delete_on_close.then_some(entry.host_path);
            drop(entry.file);
            if let Some(path) = delete_path {
                let _ = fs::remove_file(path);
            }
        }
    }
}

fn free_owned_blocks(blocks: Vec<OwnedBlock>) {
    for blk in blocks {
        // SAFETY: Every `OwnedBlock` was allocated with `alloc_zeroed(blk.layout)`.
        unsafe {
            dealloc(blk.ptr.as_ptr(), blk.layout);
        }
    }
}

impl GodotMsvcrtGdiFinalState {
    /// Creates an isolated sandboxed state instance.
    #[must_use]
    pub fn new() -> Self {
        let fallback_recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-godot-msvcrt-gdi-final",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        Self {
            start_instant: Instant::now(),
            max_stdio: AtomicI32::new(DEFAULT_MAXSTDIO),
            error_mode: AtomicI32::new(OUT_TO_DEFAULT),
            tz_set_count: AtomicU32::new(0),
            last_errno: AtomicI32::new(0),
            last_error_fallback: AtomicU32::new(0),
            wsa_last_error: AtomicI32::new(WSA_SUCCESS),
            last_assert: Mutex::new(None),
            last_perror: Mutex::new(None),
            attached_vfs: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            fallback_recorder,
            standalone_cwd: Mutex::new("T:\\".to_owned()),
            next_standalone_fd: AtomicI32::new(0x2000),
            standalone_fds: Mutex::new(BTreeMap::new()),
            standalone_streams: Mutex::new(BTreeMap::new()),
            next_gdi_handle: AtomicUsize::new(GDI_FINAL_HANDLE_BASE),
            bitmaps: Mutex::new(BTreeMap::new()),
            regions: Mutex::new(BTreeMap::new()),
            dc_surfaces: Mutex::new(BTreeMap::new()),
            dc_pixel_formats: Mutex::new(BTreeMap::new()),
            standalone_winsock: WinsockSandbox::new(),
            addrinfo_lists: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches a [`FlightRecorder`] for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Returns a Win64 `BITMAP` struct (`32` bytes) for a tracked bitmap handle.
    pub fn query_bitmap_object(&self, handle: usize) -> Option<[u8; 32]> {
        let map = self
            .bitmaps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let b = map.get(&handle)?;
        let mut buf = [0u8; 32];
        buf[4..8].copy_from_slice(&(b.width as i32).to_le_bytes());
        buf[8..12].copy_from_slice(&(b.height as i32).to_le_bytes());
        buf[12..16].copy_from_slice(&(b.word_stride as i32).to_le_bytes());
        buf[16..18].copy_from_slice(&b.planes.to_le_bytes());
        buf[18..20].copy_from_slice(&b.bit_count.to_le_bytes());
        if !b.pixels.is_empty() {
            buf[24..32].copy_from_slice(&(b.pixels.as_ptr() as u64).to_le_bytes());
        }
        Some(buf)
    }

    /// Registers a decoded top-down RGBA8 bitmap (for example from an embedded
    /// `RT_BITMAP` resource) in Win32 32-bpp BGRA byte order and returns its `HBITMAP`.
    pub fn register_rgba8_bitmap(&self, width: u32, height: u32, rgba: &[u8]) -> Option<usize> {
        if width == 0 || height == 0 {
            return None;
        }
        let stride_u64 = u64::from(width).checked_mul(4)?;
        let total_u64 = stride_u64.checked_mul(u64::from(height))?;
        if total_u64 == 0 || total_u64 > MAX_DIB_BYTES {
            return None;
        }
        let total = total_u64 as usize;
        if rgba.len() < total {
            return None;
        }
        let mut bgra = vec![0u8; total];
        for (dst, src) in bgra.chunks_exact_mut(4).zip(rgba[..total].chunks_exact(4)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = src[3];
        }
        let handle = self.next_gdi_handle.fetch_add(1, Ordering::Relaxed);
        self.bitmaps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                TrackedBitmap {
                    width,
                    height,
                    planes: 1,
                    bit_count: 32,
                    word_stride: stride_u64 as usize,
                    pixels: bgra,
                },
            );
        Some(handle)
    }

    /// Returns a cloned copy of the stored `(width, height, bit_count, pixels)` for a bitmap handle.
    #[must_use]
    pub fn query_bitmap_pixels(&self, handle: usize) -> Option<(u32, u32, u16, Vec<u8>)> {
        let map = self
            .bitmaps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let b = map.get(&handle)?;
        Some((b.width, b.height, b.bit_count, b.pixels.clone()))
    }

    /// Attaches a sandboxed [`VfsRouter`] for standalone CRT file calls.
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

    /// Detaches runtime-scoped hooks when guest execution ends.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Returns the most recent standalone CRT `errno` (thread-local when available).
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        TLS_LAST_ERRNO.with(Cell::get)
    }

    /// Returns the most recent Win32 `LastError` code set by this module.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Returns the most recent Winsock error set by this module.
    #[must_use]
    pub fn wsa_last_error(&self) -> i32 {
        self.wsa_last_error.load(Ordering::Acquire)
    }

    /// Number of times `_tzset` has been invoked.
    #[must_use]
    pub fn tz_set_count(&self) -> u32 {
        self.tz_set_count.load(Ordering::Acquire)
    }

    /// Most recent assertion captured in standalone mode.
    #[must_use]
    pub fn last_assert(&self) -> Option<(String, String, u32)> {
        self.last_assert
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Most recent `perror` message formatted by this module.
    #[must_use]
    pub fn last_perror(&self) -> Option<String> {
        self.last_perror
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the standalone [`WinsockSandbox`] used when runtime hooks are absent.
    #[must_use]
    pub fn standalone_winsock(&self) -> &WinsockSandbox {
        &self.standalone_winsock
    }

    /// Number of currently live `addrinfo` allocations tracked by this module.
    #[must_use]
    pub fn active_addrinfo_count(&self) -> usize {
        self.addrinfo_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the recorded pixel format for `hdc`, if set via `SetPixelFormat`.
    #[must_use]
    pub fn dc_pixel_format(&self, hdc: *mut c_void) -> Option<i32> {
        self.dc_pixel_formats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(hdc as usize))
            .copied()
    }

    /// Closes a standalone `_open` descriptor created without runtime hooks.
    pub fn close_standalone_fd(&self, fd: i32) -> bool {
        let removed = self
            .standalone_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&fd);
        if let Some(entry) = removed {
            let delete_path = entry.delete_on_close.then_some(entry.host_path);
            drop(entry.file);
            if let Some(path) = delete_path {
                let _ = fs::remove_file(path);
            }
            true
        } else {
            false
        }
    }

    /// Closes a standalone `_wfsopen` stream created without runtime hooks.
    pub fn close_standalone_stream(&self, stream: *mut c_void) -> bool {
        self.standalone_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(stream as usize))
            .is_some()
    }

    /// Reads the current standalone stream cursor position for tests.
    #[must_use]
    pub fn standalone_stream_cursor(&self, stream: *mut c_void) -> Option<u64> {
        self.standalone_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(stream as usize))
            .map(|s| s.cursor)
    }

    /// Releases a standalone GDI bitmap or region handle created by this module.
    pub fn delete_standalone_gdi_object(&self, handle: *mut c_void) -> bool {
        let key = handle as usize;
        let bmp = self
            .bitmaps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
            .is_some();
        let rgn = self
            .regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
            .is_some();
        bmp || rgn
    }

    /// Returns the rectangle list for a tracked GDI region handle.
    #[must_use]
    pub fn region_rects(&self, hrgn: *mut c_void) -> Option<Vec<GdiRect>> {
        self.regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(hrgn as usize))
            .map(|r| r.rects.clone())
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        let guard = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rec) = guard.as_ref() {
            rec.record_hle_call(dll, sym, disp);
        } else {
            self.fallback_recorder.record_hle_call(dll, sym, disp);
        }
    }

    fn set_errno(&self, code: i32) {
        self.last_errno.store(code, Ordering::Release);
        TLS_LAST_ERRNO.with(|c| c.set(code));
        if let Some(hooks) = active_hooks() {
            (hooks.set_errno)(code);
        }
    }

    fn get_errno(&self) -> i32 {
        if let Some(hooks) = active_hooks() {
            (hooks.get_errno)()
        } else {
            TLS_LAST_ERRNO.with(Cell::get)
        }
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

    fn set_wsa_error(&self, err: i32) {
        self.wsa_last_error.store(err, Ordering::Release);
        if let Some(hooks) = active_hooks() {
            (hooks.winsock_set_last_error)(err);
        } else {
            self.standalone_winsock.set_last_error(err);
        }
    }

    fn resolve_guest_to_host(&self, raw_path: &str) -> Result<PathBuf, i32> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(EINVAL);
        }
        if trimmed.starts_with("\\\\") || trimmed.starts_with("//") || trimmed.starts_with("\\??\\")
        {
            return Err(EACCES);
        }
        let norm = trimmed.replace('\\', "/");
        if norm.split('/').any(|seg| seg == "..") {
            return Err(EACCES);
        }
        if let Some(hooks) = active_hooks() {
            if let Some(p) = (hooks.resolve_host_path)(trimmed) {
                return Ok(p);
            }
        }
        let guest_path = if has_drive_prefix(&norm) || norm.starts_with('/') {
            trimmed.to_owned()
        } else {
            let cwd = self
                .standalone_cwd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let base = cwd.trim_end_matches(['\\', '/']);
            format!("{base}\\{trimmed}")
        };
        #[cfg(test)]
        if let Some(vfs) = TLS_TEST_VFS.with(|cell| cell.borrow().clone()) {
            return vfs
                .resolve_guest_path(&guest_path)
                .map(|(_, host)| host)
                .map_err(|_| ENOENT);
        }
        let vfs_guard = self
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(vfs) = vfs_guard.as_ref() else {
            return Err(ENOENT);
        };
        vfs.resolve_guest_path(&guest_path)
            .map(|(_, host)| host)
            .map_err(|_| ENOENT)
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

fn has_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn map_io_err_to_errno(err: &std::io::Error) -> i32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ENOENT,
        std::io::ErrorKind::AlreadyExists => EEXIST,
        std::io::ErrorKind::PermissionDenied => EACCES,
        _ => EINVAL,
    }
}

fn system_time_to_unix_i32(st: Result<SystemTime, std::io::Error>) -> i32 {
    st.ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs().min(i32::MAX as u64) as i32)
        .unwrap_or(0)
}

fn unix_secs_to_utc_tm(secs: i64) -> Option<CrtTm> {
    if !(0..=MAX_TIME64_SECS).contains(&secs) {
        return None;
    }
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let tm_hour = (rem / 3600) as i32;
    let tm_min = ((rem % 3600) / 60) as i32;
    let tm_sec = (rem % 60) as i32;
    let tm_wday = (days + 4).rem_euclid(7) as i32;

    // Civil-from-days calendar conversion (Howard Hinnant algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    const CUM_DAYS: [i32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let is_leap = (year % 4 == 0) && (year % 100 != 0 || year % 400 == 0);
    let leap_adj = i32::from(is_leap && m > 2);
    let tm_yday = CUM_DAYS[(m - 1) as usize] + leap_adj + (d as i32) - 1;

    Some(CrtTm {
        tm_sec,
        tm_min,
        tm_hour,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (year - 1900) as i32,
        tm_wday,
        tm_yday,
        tm_isdst: 0,
    })
}

fn errno_description(code: i32) -> &'static str {
    match code {
        0 => "No error",
        ENOENT => "No such file or directory",
        EBADF => "Bad file descriptor",
        EACCES => "Permission denied",
        EEXIST => "File exists",
        EINVAL => "Invalid argument",
        ERANGE => "Result too large",
        _ => "Unknown error",
    }
}

fn open_options_from_oflag(oflag: i32) -> Result<(OpenOptions, bool, bool), i32> {
    let acc = oflag & O_ACCMODE;
    if acc == O_ACCMODE {
        return Err(EINVAL);
    }
    let read = acc != O_WRONLY;
    let write = acc == O_WRONLY || acc == O_RDWR;
    let append = (oflag & O_APPEND) != 0;
    let creat = (oflag & O_CREAT) != 0;
    let trunc = (oflag & O_TRUNC) != 0;
    let excl = (oflag & O_EXCL) != 0;
    let temp = (oflag & O_TEMPORARY) != 0;

    let mut opts = OpenOptions::new();
    opts.read(read).write(write || append);
    if append {
        opts.append(true);
    }
    if creat && excl {
        opts.create_new(true);
    } else if creat {
        opts.create(true);
    }
    if trunc && write {
        opts.truncate(true);
    }
    Ok((opts, append, temp))
}

// ---- Unified Pure-Rust Printf Formatter ----

#[derive(Clone, Copy)]
struct PrintfSpec {
    left_align: bool,
    force_sign: bool,
    space_sign: bool,
    alt_form: bool,
    zero_pad: bool,
    width: Option<usize>,
    precision: Option<usize>,
    is_64: bool,
    is_short: bool,
    force_wide: bool,
    force_narrow: bool,
    conv: u8,
}

fn format_printf_with_reader<F>(fmt: &str, default_wide_str: bool, mut next_arg: F) -> String
where
    F: FnMut() -> Option<u64>,
{
    use std::fmt::Write as _;
    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            // Preserve valid UTF-8 characters when formatting wide strings converted to UTF-8.
            if let Some(ch) = fmt[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                out.push(bytes[i] as char);
                i += 1;
            }
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut spec = PrintfSpec {
            left_align: false,
            force_sign: false,
            space_sign: false,
            alt_form: false,
            zero_pad: false,
            width: None,
            precision: None,
            is_64: false,
            is_short: false,
            force_wide: false,
            force_narrow: false,
            conv: 0,
        };

        while i < bytes.len() {
            match bytes[i] {
                b'-' => spec.left_align = true,
                b'+' => spec.force_sign = true,
                b' ' => spec.space_sign = true,
                b'#' => spec.alt_form = true,
                b'0' => spec.zero_pad = true,
                _ => break,
            }
            i += 1;
        }

        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let w = next_arg().unwrap_or(0) as i32;
            if w < 0 {
                spec.left_align = true;
                spec.width = Some(w.unsigned_abs() as usize);
            } else {
                spec.width = Some(w as usize);
            }
        } else {
            let start_w = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > start_w {
                if let Ok(w) = std::str::from_utf8(&bytes[start_w..i])
                    .unwrap_or("0")
                    .parse::<usize>()
                {
                    spec.width = Some(w);
                }
            }
        }

        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let p = next_arg().unwrap_or(0) as i32;
                spec.precision = (p >= 0).then_some(p as usize);
            } else {
                let start_p = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let p = if i > start_p {
                    std::str::from_utf8(&bytes[start_p..i])
                        .unwrap_or("0")
                        .parse::<usize>()
                        .unwrap_or(0)
                } else {
                    0
                };
                spec.precision = Some(p);
            }
        }

        if bytes.get(i..i + 3) == Some(b"I64") {
            spec.is_64 = true;
            i += 3;
        } else if bytes.get(i..i + 3) == Some(b"I32") {
            i += 3;
        } else {
            let mut l_count = 0usize;
            while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z' | b't' | b'w') {
                match bytes[i] {
                    b'l' => {
                        l_count += 1;
                        spec.force_wide = true;
                    }
                    b'h' => {
                        spec.is_short = true;
                        spec.force_narrow = true;
                    }
                    b'w' => spec.force_wide = true,
                    b'z' | b't' => spec.is_64 = true,
                    _ => {}
                }
                i += 1;
            }
            if l_count >= 2 {
                spec.is_64 = true;
            }
        }

        if i >= bytes.len() {
            break;
        }
        spec.conv = bytes[i];
        i += 1;

        let arg = next_arg().unwrap_or(0);
        let formatted_token = format_single_spec(spec, default_wide_str, arg);
        let width = spec.width.unwrap_or(0);
        let char_len = formatted_token.chars().count();
        if char_len < width {
            let pad = width - char_len;
            if spec.left_align {
                out.push_str(&formatted_token);
                for _ in 0..pad {
                    out.push(' ');
                }
            } else if spec.zero_pad
                && matches!(spec.conv, b'd' | b'i' | b'u' | b'o' | b'x' | b'X')
                && spec.precision.is_none()
            {
                if let Some(rest) = formatted_token.strip_prefix('-') {
                    out.push('-');
                    for _ in 0..pad {
                        out.push('0');
                    }
                    out.push_str(rest);
                } else if let Some(rest) = formatted_token.strip_prefix('+') {
                    out.push('+');
                    for _ in 0..pad {
                        out.push('0');
                    }
                    out.push_str(rest);
                } else if let Some(rest) = formatted_token.strip_prefix("0x") {
                    out.push_str("0x");
                    for _ in 0..pad {
                        out.push('0');
                    }
                    out.push_str(rest);
                } else if let Some(rest) = formatted_token.strip_prefix("0X") {
                    out.push_str("0X");
                    for _ in 0..pad {
                        out.push('0');
                    }
                    out.push_str(rest);
                } else {
                    for _ in 0..pad {
                        out.push('0');
                    }
                    out.push_str(&formatted_token);
                }
            } else {
                for _ in 0..pad {
                    out.push(' ');
                }
                out.push_str(&formatted_token);
            }
        } else {
            let _ = write!(out, "{formatted_token}");
        }
    }
    out
}

fn format_single_spec(spec: PrintfSpec, default_wide_str: bool, arg: u64) -> String {
    use std::fmt::Write as _;
    match spec.conv {
        b'd' | b'i' => {
            let v: i64 = if spec.is_64 {
                arg as i64
            } else if spec.is_short {
                i64::from(arg as i16)
            } else {
                i64::from(arg as i32)
            };
            let neg = v < 0;
            let mag = v.unsigned_abs();
            let mut digits = if spec.precision == Some(0) && mag == 0 {
                String::new()
            } else {
                mag.to_string()
            };
            if let Some(prec) = spec.precision {
                if digits.len() < prec {
                    digits = format!("{}{}", "0".repeat(prec - digits.len()), digits);
                }
            }
            let prefix = if neg {
                "-"
            } else if spec.force_sign {
                "+"
            } else if spec.space_sign {
                " "
            } else {
                ""
            };
            format!("{prefix}{digits}")
        }
        b'u' | b'o' | b'x' | b'X' => {
            let v: u64 = if spec.is_64 {
                arg
            } else if spec.is_short {
                u64::from(arg as u16)
            } else {
                u64::from(arg as u32)
            };
            let mut digits = if spec.precision == Some(0) && v == 0 {
                String::new()
            } else {
                match spec.conv {
                    b'u' => v.to_string(),
                    b'o' => format!("{v:o}"),
                    b'x' => format!("{v:x}"),
                    _ => format!("{v:X}"),
                }
            };
            if let Some(prec) = spec.precision {
                if digits.len() < prec {
                    digits = format!("{}{}", "0".repeat(prec - digits.len()), digits);
                }
            }
            if spec.alt_form && v != 0 {
                match spec.conv {
                    b'o' if !digits.starts_with('0') => digits.insert(0, '0'),
                    b'x' => digits.insert_str(0, "0x"),
                    b'X' => digits.insert_str(0, "0X"),
                    _ => {}
                }
            }
            digits
        }
        b'p' => format!("{arg:016X}"),
        b'c' | b'C' => {
            let use_wide = if spec.conv == b'C' {
                !default_wide_str
            } else if spec.force_narrow {
                false
            } else if spec.force_wide {
                true
            } else {
                default_wide_str
            };
            if use_wide {
                let ch = char::from_u32(u32::from(arg as u16)).unwrap_or('\u{FFFD}');
                ch.to_string()
            } else {
                ((arg as u8) as char).to_string()
            }
        }
        b's' | b'S' => {
            let use_wide = if spec.conv == b'S' {
                !default_wide_str
            } else if spec.force_narrow {
                false
            } else if spec.force_wide {
                true
            } else {
                default_wide_str
            };
            let text = if use_wide {
                // SAFETY: `read_wstr_bounded` checks null and minimum guest address `0x10000`.
                unsafe { read_wstr_bounded(arg as usize as *const u16, 65_536) }
                    .unwrap_or_else(|| "(null)".to_owned())
            } else {
                // SAFETY: `read_cstr_bounded` checks null and minimum guest address `0x10000`.
                unsafe { read_cstr_bounded(arg as usize as *const u8, 65_536) }
                    .unwrap_or_else(|| "(null)".to_owned())
            };
            if let Some(prec) = spec.precision {
                text.chars().take(prec).collect()
            } else {
                text
            }
        }
        b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
            let val = f64::from_bits(arg);
            let prec = spec.precision.unwrap_or(6);
            let mut s = String::new();
            match spec.conv {
                b'f' | b'F' => {
                    let _ = write!(s, "{val:.prec$}");
                }
                b'e' => {
                    let _ = write!(s, "{val:.prec$e}");
                }
                b'E' => {
                    let _ = write!(s, "{val:.prec$E}");
                }
                _ => {
                    let _ = write!(s, "{val}");
                }
            }
            if spec.force_sign && !s.starts_with('-') {
                s.insert(0, '+');
            } else if spec.space_sign && !s.starts_with('-') {
                s.insert(0, ' ');
            }
            s
        }
        other => format!("%{}", other as char),
    }
}

// ---- 1. msvcrt.dll / ucrtbase.dll Helpers (28 symbols) ----

gfinal_abi_fn!(pub hle_crt_assert(
    message: *const u8,
    filename: *const u8,
    line: u32,
) -> () {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_assert", HleCallDisposition::Handled);
    // SAFETY: `read_cstr_bounded` checks null/address bounds before reading.
    let msg = unsafe { read_cstr_bounded(message, 4096) }.unwrap_or_default();
    // SAFETY: `read_cstr_bounded` checks null/address bounds before reading.
    let file = unsafe { read_cstr_bounded(filename, 4096) }.unwrap_or_default();
    *st.last_assert
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((msg.clone(), file.clone(), line));
    if let Some(hooks) = active_hooks() {
        let _ = writeln!(
            std::io::stderr(),
            "Assertion failed: {msg}, file {file}, line {line}"
        );
        (hooks.assert_abort)(&msg, &file, line);
    }
});

gfinal_abi_fn!(pub hle_crt_open(
    filename: *const u8,
    oflag: i32,
    pmode: i32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_open", HleCallDisposition::Handled);
    // SAFETY: `read_cstr_bounded` validates guest pointer before reading.
    let Some(path) = (unsafe { read_cstr_bounded(filename, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    if let Some(hooks) = active_hooks() {
        return match (hooks.open_fd_flags)(&path, oflag, pmode) {
            Ok(fd) => {
                st.set_errno(0);
                fd
            }
            Err(err) => {
                st.set_errno(err);
                -1
            }
        };
    }
    let (opts, _append, delete_on_close) = match open_options_from_oflag(oflag) {
        Ok(v) => v,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    let host_path = match st.resolve_guest_to_host(&path) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    let file = match opts.open(&host_path) {
        Ok(f) => f,
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            return -1;
        }
    };
    let fd = st.next_standalone_fd.fetch_add(1, Ordering::Relaxed);
    st.standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            fd,
            StandaloneOpenFd {
                file,
                host_path,
                delete_on_close,
            },
        );
    st.set_errno(0);
    fd
});

gfinal_abi_fn!(pub hle_crt_chsize(fd: i32, size: i32) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_chsize", HleCallDisposition::Handled);
    if size < 0 {
        st.set_errno(EINVAL);
        return -1;
    }
    if fd < 0 || matches!(fd, 0..=2) {
        st.set_errno(EBADF);
        return -1;
    }
    if let Some(hooks) = active_hooks() {
        return match (hooks.chsize_fd)(fd, size) {
            Ok(()) => {
                st.set_errno(0);
                0
            }
            Err(err) => {
                st.set_errno(err);
                -1
            }
        };
    }
    let mut fds = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = fds.get_mut(&fd) else {
        st.set_errno(EBADF);
        return -1;
    };
    match entry.file.set_len(size as u64) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

gfinal_abi_fn!(pub hle_crt_fstat(fd: i32, buffer: *mut CrtStat32) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_fstat", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(buffer) {
        st.set_errno(EINVAL);
        return -1;
    }
    if matches!(fd, 0..=2) {
        let chr = CrtStat32 {
            st_mode: 0x21B6,
            st_nlink: 1,
            ..CrtStat32::default()
        };
        // SAFETY: `buffer` was validated as a writable `CrtStat32` pointer.
        unsafe { ptr::write_unaligned(buffer, chr) };
        st.set_errno(0);
        return 0;
    }
    if let Some(hooks) = active_hooks() {
        return match (hooks.fstat_fd)(fd) {
            Ok(stat) => {
                // SAFETY: `buffer` was validated as writable above.
                unsafe { ptr::write_unaligned(buffer, stat) };
                st.set_errno(0);
                0
            }
            Err(err) => {
                st.set_errno(err);
                -1
            }
        };
    }
    let fds = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = fds.get(&fd) else {
        st.set_errno(EBADF);
        return -1;
    };
    let Ok(meta) = entry.file.metadata() else {
        st.set_errno(EBADF);
        return -1;
    };
    let stat = CrtStat32 {
        st_dev: 0,
        st_ino: 0,
        st_mode: if meta.is_dir() { 0o040755 } else { 0o100644 },
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: 0,
        st_size: meta.len().min(i32::MAX as u64) as i32,
        st_atime: system_time_to_unix_i32(meta.accessed()),
        st_mtime: system_time_to_unix_i32(meta.modified()),
        st_ctime: system_time_to_unix_i32(meta.created().or_else(|_| meta.modified())),
    };
    // SAFETY: `buffer` was validated as writable above.
    unsafe { ptr::write_unaligned(buffer, stat) };
    st.set_errno(0);
    0
});

gfinal_abi_fn!(pub hle_crt_getmaxstdio() -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_getmaxstdio", HleCallDisposition::Handled);
    st.max_stdio.load(Ordering::Acquire)
});

gfinal_abi_fn!(pub hle_crt_setmaxstdio(new_max: i32) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_setmaxstdio", HleCallDisposition::Handled);
    if !(MIN_MAXSTDIO..=MAX_MAXSTDIO).contains(&new_max) {
        st.set_errno(EINVAL);
        return -1;
    }
    st.max_stdio.store(new_max, Ordering::Release);
    st.set_errno(0);
    new_max
});

gfinal_abi_fn!(pub hle_crt_getpid() -> i32 {
    default_os_ext().godot_msvcrt_gdi_final.record_call(
        MSVCRT_DLL,
        "_getpid",
        HleCallDisposition::Handled,
    );
    std::process::id() as i32
});

gfinal_abi_fn!(pub hle_crt_gmtime64(source_time: *const i64) -> *mut CrtTm {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_gmtime64", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(source_time) {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    }
    // SAFETY: `source_time` was validated as a readable `i64` guest pointer.
    let secs = unsafe { ptr::read_unaligned(source_time) };
    let Some(tm) = unix_secs_to_utc_tm(secs) else {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    };
    TLS_GMTIME_TM.with(|cell| {
        // SAFETY: `TLS_GMTIME_TM` is thread-local and only mutated inside `_gmtime64`.
        unsafe {
            *cell.get() = tm;
        }
        cell.get()
    })
});

gfinal_abi_fn!(pub hle_crt_itoa_s(
    value: i32,
    buffer: *mut u8,
    size_in_characters: usize,
    radix: i32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_itoa_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(buffer) || size_in_characters == 0 {
        st.set_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        // SAFETY: `size_in_characters > 0` and `buffer` is writable.
        unsafe { *buffer = 0 };
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let rad = radix as u32;
    let mut digits = Vec::<u8>::with_capacity(34);
    let mut mag: u32 = if radix == 10 && value < 0 {
        i64::from(value).unsigned_abs() as u32
    } else {
        value as u32
    };
    if mag == 0 {
        digits.push(b'0');
    } else {
        while mag > 0 {
            let d = (mag % rad) as u8;
            digits.push(if d < 10 { b'0' + d } else { b'a' + (d - 10) });
            mag /= rad;
        }
    }
    if radix == 10 && value < 0 {
        digits.push(b'-');
    }
    digits.reverse();
    if digits.len() + 1 > size_in_characters {
        // SAFETY: `size_in_characters > 0` and `buffer` is writable.
        unsafe { *buffer = 0 };
        st.set_errno(ERANGE);
        return ERANGE;
    }
    // SAFETY: `digits.len() + 1 <= size_in_characters` inside writable `buffer`.
    unsafe {
        ptr::copy_nonoverlapping(digits.as_ptr(), buffer, digits.len());
        *buffer.add(digits.len()) = 0;
    }
    st.set_errno(0);
    0
});

gfinal_abi_fn!(pub hle_crt_memicmp(
    buffer1: *const u8,
    buffer2: *const u8,
    count: usize,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_memicmp", HleCallDisposition::Handled);
    if count == 0 {
        return 0;
    }
    if !is_valid_guest_ptr(buffer1) || !is_valid_guest_ptr(buffer2) {
        st.set_errno(EINVAL);
        return 0x7FFF;
    }
    for i in 0..count {
        // SAFETY: `buffer1` and `buffer2` hold at least `count` readable bytes.
        let a = unsafe { *buffer1.add(i) }.to_ascii_lowercase();
        // SAFETY: Same as above.
        let b = unsafe { *buffer2.add(i) }.to_ascii_lowercase();
        if a != b {
            return i32::from(a) - i32::from(b);
        }
    }
    0
});

gfinal_abi_fn!(pub hle_crt_nextafter(x: f64, y: f64) -> f64 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_nextafter", HleCallDisposition::Handled);
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x == y {
        return y;
    }
    let res = if x == 0.0 {
        if y > 0.0 {
            f64::from_bits(1)
        } else {
            f64::from_bits(0x8000_0000_0000_0001)
        }
    } else {
        let mut bits = x.to_bits();
        if (x < y) == (x > 0.0) {
            bits = bits.wrapping_add(1);
        } else {
            bits = bits.wrapping_sub(1);
        }
        f64::from_bits(bits)
    };
    if x.is_finite() && res.is_infinite() {
        st.set_errno(ERANGE);
    }
    res
});

gfinal_abi_fn!(pub hle_crt_set_error_mode(mode_val: i32) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_set_error_mode", HleCallDisposition::Handled);
    if mode_val == REPORT_ERRMODE {
        return st.error_mode.load(Ordering::Acquire);
    }
    if !(OUT_TO_DEFAULT..=OUT_TO_MSGBOX).contains(&mode_val) {
        st.set_errno(EINVAL);
        return -1;
    }
    st.error_mode.swap(mode_val, Ordering::AcqRel)
});

gfinal_abi_fn!(pub hle_crt_tzset() -> () {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_tzset", HleCallDisposition::Handled);
    st.tz_set_count.fetch_add(1, Ordering::Relaxed);
});

gfinal_abi_fn!(pub hle_crt_vsnprintf_s(
    buffer: *mut u8,
    size_of_buffer: usize,
    count: usize,
    format: *const u8,
    argptr: *const u64,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_vsnprintf_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(buffer) || size_of_buffer == 0 {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: `read_cstr_bounded` validates `format` before reading.
    let Some(fmt_str) = (unsafe { read_cstr_bounded(format, 65_536) }) else {
        // SAFETY: `size_of_buffer > 0` and `buffer` is writable.
        unsafe { *buffer = 0 };
        st.set_errno(EINVAL);
        return -1;
    };
    if count == 0 {
        // SAFETY: `size_of_buffer > 0` and `buffer` is writable.
        unsafe { *buffer = 0 };
        st.set_errno(0);
        return 0;
    }
    let mut arg_idx = 0usize;
    let formatted = format_printf_with_reader(&fmt_str, false, || {
        if !is_valid_guest_ptr(argptr) {
            return None;
        }
        // SAFETY: Guest `va_list` holds 8-byte aligned slots on Win64.
        let v = unsafe { ptr::read_unaligned(argptr.add(arg_idx)) };
        arg_idx += 1;
        Some(v)
    });
    let bytes = formatted.as_bytes();
    if bytes.len() < size_of_buffer && (count == usize::MAX || bytes.len() <= count) {
        // SAFETY: `bytes.len() + 1 <= size_of_buffer` inside writable `buffer`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
            *buffer.add(bytes.len()) = 0;
        }
        st.set_errno(0);
        return bytes.len() as i32;
    }
    if count == usize::MAX {
        let copy_len = size_of_buffer - 1;
        // SAFETY: `copy_len + 1 == size_of_buffer` inside writable `buffer`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_len);
            *buffer.add(copy_len) = 0;
        }
        return -1;
    }
    if count < size_of_buffer {
        // SAFETY: `count + 1 <= size_of_buffer` inside writable `buffer`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, count);
            *buffer.add(count) = 0;
        }
        return -1;
    }
    // SAFETY: `size_of_buffer > 0` inside writable `buffer`.
    unsafe { *buffer = 0 };
    st.set_errno(ERANGE);
    -1
});

gfinal_abi_fn!(pub hle_crt_wfsopen(
    filename: *const u16,
    mode: *const u16,
    _shflag: i32,
) -> *mut c_void {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "_wfsopen", HleCallDisposition::Handled);
    let (Some(path), Some(mode_s)) = (
        // SAFETY: `read_wstr_bounded` validates guest pointers safely.
        unsafe { read_wstr_bounded(filename, 4096) },
        // SAFETY: Same as above.
        unsafe { read_wstr_bounded(mode, 64) },
    ) else {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    };
    if let Some(hooks) = active_hooks() {
        return match (hooks.fopen_path)(&path, &mode_s) {
            Ok(stream) => {
                st.set_errno(0);
                stream
            }
            Err(err) => {
                st.set_errno(err);
                ptr::null_mut()
            }
        };
    }
    let trimmed_mode = mode_s.trim_start();
    let Some(base_op) = trimmed_mode
        .bytes()
        .find(|b| matches!(b, b'r' | b'w' | b'a'))
    else {
        st.set_errno(EINVAL);
        return ptr::null_mut();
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
        _ => {
            st.set_errno(EINVAL);
            return ptr::null_mut();
        }
    }
    let host_path = match st.resolve_guest_to_host(&path) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return ptr::null_mut();
        }
    };
    let mut file = match opts.open(&host_path) {
        Ok(f) => f,
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            return ptr::null_mut();
        }
    };
    let cursor = if base_op == b'a' {
        file.seek(SeekFrom::End(0)).unwrap_or(0)
    } else {
        0
    };
    let mut iob = Box::pin([0u8; 64]);
    let ptr_val = iob.as_mut_ptr() as usize;
    st.standalone_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            ptr_val,
            StandaloneStream {
                _iob: iob,
                file,
                cursor,
                eof: false,
                err: false,
            },
        );
    st.set_errno(0);
    ptr_val as *mut c_void
});

gfinal_abi_fn!(pub hle_crt_clock() -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "clock", HleCallDisposition::Handled);
    let ms = st.start_instant.elapsed().as_millis() as u64;
    (ms & 0x7FFF_FFFF) as i32
});

gfinal_abi_fn!(pub hle_crt_fwprintf(
    stream: *mut c_void,
    format: *const u16,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "fwprintf", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(stream) {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: `read_wstr_bounded` validates guest pointer safely.
    let Some(fmt_str) = (unsafe { read_wstr_bounded(format, 65_536) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let args = [a0, a1, a2, a3, a4, a5, a6, a7];
    let mut arg_idx = 0usize;
    let formatted = format_printf_with_reader(&fmt_str, true, || {
        let v = args.get(arg_idx).copied();
        arg_idx += 1;
        v
    });
    let wide_count = formatted.encode_utf16().count() as i32;
    let bytes = formatted.as_bytes();
    if let Some(hooks) = active_hooks() {
        return if (hooks.stream_write)(stream, bytes) {
            wide_count
        } else {
            -1
        };
    }
    let mut streams = st
        .standalone_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = streams.get_mut(&(stream as usize)) {
        if entry.file.seek(SeekFrom::Start(entry.cursor)).is_ok()
            && entry.file.write_all(bytes).is_ok()
        {
            entry.cursor = entry.cursor.saturating_add(bytes.len() as u64);
            wide_count
        } else {
            entry.err = true;
            -1
        }
    } else if std::io::stdout().write_all(bytes).is_ok() {
        wide_count
    } else {
        -1
    }
});

gfinal_abi_fn!(pub hle_crt_perror(errmsg: *const u8) -> () {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "perror", HleCallDisposition::Handled);
    let err_code = st.get_errno();
    let desc = errno_description(err_code);
    // SAFETY: `read_cstr_bounded` returns `None` if null or unmapped address.
    let prefix = unsafe { read_cstr_bounded(errmsg, 4096) }.unwrap_or_default();
    let line = if prefix.is_empty() {
        desc.to_owned()
    } else {
        format!("{prefix}: {desc}")
    };
    *st.last_perror
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(line.clone());
    let _ = writeln!(std::io::stderr(), "{line}");
});

gfinal_abi_fn!(pub hle_crt_remove(path: *const u8) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "remove", HleCallDisposition::Handled);
    // SAFETY: `read_cstr_bounded` validates guest pointer safely.
    let Some(raw) = (unsafe { read_cstr_bounded(path, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let host_path = match st.resolve_guest_to_host(&raw) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    match fs::remove_file(&host_path) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

gfinal_abi_fn!(pub hle_crt_rewind(stream: *mut c_void) -> () {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "rewind", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(stream) {
        st.set_errno(EINVAL);
        return;
    }
    if let Some(hooks) = active_hooks() {
        if let Err(err) = (hooks.stream_rewind)(stream) {
            st.set_errno(err);
        } else {
            st.set_errno(0);
        }
        return;
    }
    let mut streams = st
        .standalone_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = streams.get_mut(&(stream as usize)) else {
        st.set_errno(EBADF);
        return;
    };
    if entry.file.seek(SeekFrom::Start(0)).is_ok() {
        entry.cursor = 0;
        entry.eof = false;
        entry.err = false;
        st.set_errno(0);
    } else {
        entry.err = true;
        st.set_errno(EINVAL);
    }
});

gfinal_abi_fn!(pub hle_crt_setbuf(stream: *mut c_void, _buffer: *mut u8) -> () {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(MSVCRT_DLL, "setbuf", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(stream) {
        st.set_errno(EINVAL);
        return;
    }
    if let Some(hooks) = active_hooks() {
        if (hooks.stream_exists)(stream) {
            st.set_errno(0);
        } else {
            st.set_errno(EBADF);
        }
        return;
    }
    let exists = st
        .standalone_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(stream as usize));
    st.set_errno(if exists { 0 } else { EBADF });
});

gfinal_abi_fn!(pub hle_crt_strcat(dest: *mut u8, src: *const u8) -> *mut u8 {
    if !is_valid_guest_mut_ptr(dest) || !is_valid_guest_ptr(src) {
        return dest;
    }
    let mut dst_len = 0usize;
    // SAFETY: Caller passes NUL-terminated `dest`.
    while unsafe { *dest.add(dst_len) } != 0 {
        dst_len += 1;
    }
    let mut src_len = 0usize;
    // SAFETY: Caller passes NUL-terminated `src`.
    while unsafe { *src.add(src_len) } != 0 {
        src_len += 1;
    }
    // SAFETY: `ptr::copy` handles overlap safely; `src_len + 1` includes NUL.
    unsafe {
        ptr::copy(src, dest.add(dst_len), src_len + 1);
    }
    dest
});

gfinal_abi_fn!(pub hle_crt_strcspn(str1: *const u8, str2: *const u8) -> usize {
    if !is_valid_guest_ptr(str1) || !is_valid_guest_ptr(str2) {
        return 0;
    }
    let mut reject = [false; 256];
    let mut j = 0usize;
    loop {
        // SAFETY: Scanning NUL-terminated `str2`.
        let b = unsafe { *str2.add(j) };
        if b == 0 {
            break;
        }
        reject[usize::from(b)] = true;
        j += 1;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Scanning NUL-terminated `str1`.
        let b = unsafe { *str1.add(i) };
        if b == 0 || reject[usize::from(b)] {
            return i;
        }
        i += 1;
    }
});

gfinal_abi_fn!(pub hle_crt_strncat(dest: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    if !is_valid_guest_mut_ptr(dest) || !is_valid_guest_ptr(src) || count == 0 {
        return dest;
    }
    let mut dst_len = 0usize;
    // SAFETY: Caller passes NUL-terminated `dest`.
    while unsafe { *dest.add(dst_len) } != 0 {
        dst_len += 1;
    }
    let mut i = 0usize;
    while i < count {
        // SAFETY: `src` is readable until NUL; `dest` is writable at `dst_len + i`.
        let b = unsafe { *src.add(i) };
        if b == 0 {
            break;
        }
        // SAFETY: `dest` has capacity for appended bytes and NUL.
        unsafe { *dest.add(dst_len + i) = b };
        i += 1;
    }
    // SAFETY: `strncat` always appends a terminating NUL byte.
    unsafe { *dest.add(dst_len + i) = 0 };
    dest
});

gfinal_abi_fn!(pub hle_crt_strpbrk(str1: *const u8, str2: *const u8) -> *const u8 {
    if !is_valid_guest_ptr(str1) || !is_valid_guest_ptr(str2) {
        return ptr::null();
    }
    let mut accept = [false; 256];
    let mut j = 0usize;
    loop {
        // SAFETY: Scanning NUL-terminated `str2`.
        let b = unsafe { *str2.add(j) };
        if b == 0 {
            break;
        }
        accept[usize::from(b)] = true;
        j += 1;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Scanning NUL-terminated `str1`.
        let p = unsafe { str1.add(i) };
        // SAFETY: `p` is within NUL-terminated `str1`.
        let b = unsafe { *p };
        if b == 0 {
            return ptr::null();
        }
        if accept[usize::from(b)] {
            return p;
        }
        i += 1;
    }
});

gfinal_abi_fn!(pub hle_crt_wcscpy(dest: *mut u16, src: *const u16) -> *mut u16 {
    if !is_valid_guest_mut_ptr(dest) || !is_valid_guest_ptr(src) {
        return dest;
    }
    let mut len = 0usize;
    // SAFETY: Scanning NUL-terminated UTF-16LE `src`.
    while unsafe { ptr::read_unaligned(src.add(len)) } != 0 {
        len += 1;
    }
    // SAFETY: `ptr::copy` handles overlap; `len + 1` includes NUL terminator.
    unsafe {
        ptr::copy(src, dest, len + 1);
    }
    dest
});

gfinal_abi_fn!(pub hle_crt_wcscpy_s(
    dest: *mut u16,
    dest_size: usize,
    src: *const u16,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    if !is_valid_guest_mut_ptr(dest) || dest_size == 0 {
        st.set_errno(EINVAL);
        return EINVAL;
    }
    if !is_valid_guest_ptr(src) {
        // SAFETY: `dest_size > 0` and `dest` is writable.
        unsafe { ptr::write_unaligned(dest, 0) };
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let mut len = 0usize;
    while len < dest_size {
        // SAFETY: `src` is valid up to NUL or `dest_size`.
        if unsafe { ptr::read_unaligned(src.add(len)) } == 0 {
            // SAFETY: `len + 1 <= dest_size`.
            unsafe {
                ptr::copy(src, dest, len + 1);
            }
            st.set_errno(0);
            return 0;
        }
        len += 1;
    }
    // SAFETY: `dest_size > 0`; UCRT zeroes `dest[0]` on ERANGE.
    unsafe { ptr::write_unaligned(dest, 0) };
    st.set_errno(ERANGE);
    ERANGE
});

fn parse_w_digit(u: u16, radix: u32) -> Option<u32> {
    let d = if (u16::from(b'0')..=u16::from(b'9')).contains(&u) {
        u32::from(u - u16::from(b'0'))
    } else if (u16::from(b'a')..=u16::from(b'z')).contains(&u) {
        u32::from(u - u16::from(b'a')) + 10
    } else if (u16::from(b'A')..=u16::from(b'Z')).contains(&u) {
        u32::from(u - u16::from(b'A')) + 10
    } else {
        return None;
    };
    (d < radix).then_some(d)
}

fn is_w_space(u: u16) -> bool {
    matches!(u, 0x20 | 0x09..=0x0D) || char::from_u32(u32::from(u)).is_some_and(char::is_whitespace)
}

gfinal_abi_fn!(pub hle_crt_wcstol(
    nptr: *const u16,
    endptr: *mut *const u16,
    base: i32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    let set_end = |p: *const u16| {
        if is_valid_guest_mut_ptr(endptr) {
            // SAFETY: Caller passed a writable `endptr`.
            unsafe { ptr::write_unaligned(endptr, p) };
        }
    };
    if !is_valid_guest_ptr(nptr) || (base != 0 && !(2..=36).contains(&base)) {
        set_end(nptr);
        st.set_errno(EINVAL);
        return 0;
    }

    let mut i = 0usize;
    // SAFETY: Scanning NUL-terminated UTF-16LE string.
    while is_w_space(unsafe { ptr::read_unaligned(nptr.add(i)) }) {
        i += 1;
    }

    let mut neg = false;
    // SAFETY: Reading within NUL-terminated UTF-16LE string.
    let sign_u = unsafe { ptr::read_unaligned(nptr.add(i)) };
    if sign_u == u16::from(b'-') {
        neg = true;
        i += 1;
    } else if sign_u == u16::from(b'+') {
        i += 1;
    }

    let mut radix = base as u32;
    // SAFETY: Reading within NUL-terminated UTF-16LE string.
    let cur = unsafe { ptr::read_unaligned(nptr.add(i)) };
    if radix == 0 {
        if cur == u16::from(b'0') {
            // SAFETY: `cur != 0`, so `i + 1` is in-bounds.
            let next = unsafe { ptr::read_unaligned(nptr.add(i + 1)) };
            let next2 = if next != 0 {
                // SAFETY: `next != 0`, so `i + 2` is in-bounds.
                unsafe { ptr::read_unaligned(nptr.add(i + 2)) }
            } else {
                0
            };
            if (next == u16::from(b'x') || next == u16::from(b'X'))
                && parse_w_digit(next2, 16).is_some()
            {
                radix = 16;
                i += 2;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16 && cur == u16::from(b'0') {
        // SAFETY: `cur != 0`, so `i + 1` is in-bounds.
        let next = unsafe { ptr::read_unaligned(nptr.add(i + 1)) };
        let next2 = if next != 0 {
            // SAFETY: `next != 0`, so `i + 2` is in-bounds.
            unsafe { ptr::read_unaligned(nptr.add(i + 2)) }
        } else {
            0
        };
        if (next == u16::from(b'x') || next == u16::from(b'X'))
            && parse_w_digit(next2, 16).is_some()
        {
            i += 2;
        }
    }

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
        let ch = unsafe { ptr::read_unaligned(nptr.add(i)) };
        let Some(d) = parse_w_digit(ch, radix) else {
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
    // SAFETY: `i` does not exceed the terminating NUL unit.
    set_end(unsafe { nptr.add(i) });
    if overflow {
        st.set_errno(ERANGE);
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

// ---- 2. gdi32.dll Helpers (10 symbols) ----

fn norm_rect(x1: i32, y1: i32, x2: i32, y2: i32) -> Option<GdiRect> {
    let left = x1.min(x2);
    let top = y1.min(y2);
    let right = x1.max(x2);
    let bottom = y1.max(y2);
    (left < right && top < bottom).then_some(GdiRect {
        left,
        top,
        right,
        bottom,
    })
}

fn intersect_rect(a: GdiRect, b: GdiRect) -> Option<GdiRect> {
    let left = a.left.max(b.left);
    let top = a.top.max(b.top);
    let right = a.right.min(b.right);
    let bottom = a.bottom.min(b.bottom);
    (left < right && top < bottom).then_some(GdiRect {
        left,
        top,
        right,
        bottom,
    })
}

fn subtract_rect(a: GdiRect, b: GdiRect) -> Vec<GdiRect> {
    let Some(inter) = intersect_rect(a, b) else {
        return vec![a];
    };
    let mut out = Vec::with_capacity(4);
    if a.top < inter.top {
        out.push(GdiRect {
            left: a.left,
            top: a.top,
            right: a.right,
            bottom: inter.top,
        });
    }
    if inter.bottom < a.bottom {
        out.push(GdiRect {
            left: a.left,
            top: inter.bottom,
            right: a.right,
            bottom: a.bottom,
        });
    }
    if a.left < inter.left {
        out.push(GdiRect {
            left: a.left,
            top: inter.top,
            right: inter.left,
            bottom: inter.bottom,
        });
    }
    if inter.right < a.right {
        out.push(GdiRect {
            left: inter.right,
            top: inter.top,
            right: a.right,
            bottom: inter.bottom,
        });
    }
    out
}

fn subtract_rect_lists(lhs: &[GdiRect], rhs: &[GdiRect]) -> Vec<GdiRect> {
    let mut cur = lhs.to_vec();
    for &b in rhs {
        let mut next = Vec::with_capacity(cur.len());
        for a in cur {
            next.extend(subtract_rect(a, b));
        }
        cur = next;
    }
    cur
}

fn intersect_rect_lists(lhs: &[GdiRect], rhs: &[GdiRect]) -> Vec<GdiRect> {
    let mut out = Vec::new();
    for &a in lhs {
        for &b in rhs {
            if let Some(inter) = intersect_rect(a, b) {
                out.push(inter);
            }
        }
    }
    out
}

fn union_disjoint_rects(lhs: &[GdiRect], rhs: &[GdiRect]) -> Vec<GdiRect> {
    let mut out = lhs.to_vec();
    let rem = subtract_rect_lists(rhs, lhs);
    out.extend(rem);
    // Coalesce adjacent/identical pairs so equivalent single rects stay SIMPLEREGION.
    let mut changed = true;
    while changed && out.len() > 1 {
        changed = false;
        'outer: for i in 0..out.len() {
            for j in (i + 1)..out.len() {
                let a = out[i];
                let b = out[j];
                let merged = if a.top == b.top && a.bottom == b.bottom && a.right == b.left {
                    Some(GdiRect {
                        left: a.left,
                        top: a.top,
                        right: b.right,
                        bottom: a.bottom,
                    })
                } else if a.top == b.top && a.bottom == b.bottom && b.right == a.left {
                    Some(GdiRect {
                        left: b.left,
                        top: a.top,
                        right: a.right,
                        bottom: a.bottom,
                    })
                } else if a.left == b.left && a.right == b.right && a.bottom == b.top {
                    Some(GdiRect {
                        left: a.left,
                        top: a.top,
                        right: a.right,
                        bottom: b.bottom,
                    })
                } else if a.left == b.left && a.right == b.right && b.bottom == a.top {
                    Some(GdiRect {
                        left: a.left,
                        top: b.top,
                        right: a.right,
                        bottom: a.bottom,
                    })
                } else {
                    None
                };
                if let Some(m) = merged {
                    out.remove(j);
                    out[i] = m;
                    changed = true;
                    break 'outer;
                }
            }
        }
    }
    out
}

fn region_complexity(rgn: &TrackedRegion) -> i32 {
    if rgn.rects.is_empty() {
        NULLREGION
    } else if rgn.rects.len() == 1 && !rgn.is_complex_poly {
        SIMPLEREGION
    } else {
        COMPLEXREGION
    }
}

gfinal_abi_fn!(pub hle_gdi32_create_rect_rgn(
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
) -> *mut c_void {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "CreateRectRgn", HleCallDisposition::Handled);
    let rects = norm_rect(x1, y1, x2, y2).into_iter().collect();
    let handle = st.next_gdi_handle.fetch_add(1, Ordering::Relaxed);
    st.regions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            TrackedRegion {
                rects,
                is_complex_poly: false,
            },
        );
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

gfinal_abi_fn!(pub hle_gdi32_create_polygon_rgn(
    pptl: *const GdiPoint,
    c_point: i32,
    i_mode: i32,
) -> *mut c_void {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "CreatePolygonRgn", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(pptl)
        || c_point <= 0
        || c_point > 1_048_576
        || !matches!(i_mode, ALTERNATE | WINDING)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let count = c_point as usize;
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for idx in 0..count {
        // SAFETY: `pptl` holds `c_point` readable `GdiPoint` elements.
        let pt = unsafe { ptr::read_unaligned(pptl.add(idx)) };
        min_x = min_x.min(pt.x);
        min_y = min_y.min(pt.y);
        max_x = max_x.max(pt.x);
        max_y = max_y.max(pt.y);
    }
    let rects: Vec<GdiRect> = norm_rect(min_x, min_y, max_x, max_y).into_iter().collect();
    let is_complex_poly = !rects.is_empty() && count >= 3;
    let handle = st.next_gdi_handle.fetch_add(1, Ordering::Relaxed);
    st.regions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            TrackedRegion {
                rects,
                is_complex_poly,
            },
        );
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

gfinal_abi_fn!(pub hle_gdi32_combine_rgn(
    hrgn_dst: *mut c_void,
    hrgn_src1: *mut c_void,
    hrgn_src2: *mut c_void,
    i_mode: i32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "CombineRgn", HleCallDisposition::Handled);
    if !(RGN_AND..=RGN_COPY).contains(&i_mode) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return RGN_ERROR;
    }
    let mut regions = st
        .regions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !regions.contains_key(&(hrgn_dst as usize)) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return RGN_ERROR;
    }
    let Some(r1) = regions.get(&(hrgn_src1 as usize)).cloned() else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return RGN_ERROR;
    };
    let result = if i_mode == RGN_COPY {
        r1
    } else {
        let Some(r2) = regions.get(&(hrgn_src2 as usize)).cloned() else {
            st.set_last_error(ERROR_INVALID_HANDLE);
            return RGN_ERROR;
        };
        let rects = match i_mode {
            RGN_AND => intersect_rect_lists(&r1.rects, &r2.rects),
            RGN_OR => union_disjoint_rects(&r1.rects, &r2.rects),
            RGN_DIFF => subtract_rect_lists(&r1.rects, &r2.rects),
            RGN_XOR => {
                let a_minus_b = subtract_rect_lists(&r1.rects, &r2.rects);
                let b_minus_a = subtract_rect_lists(&r2.rects, &r1.rects);
                union_disjoint_rects(&a_minus_b, &b_minus_a)
            }
            _ => Vec::new(),
        };
        TrackedRegion {
            rects,
            is_complex_poly: false,
        }
    };
    let kind = region_complexity(&result);
    regions.insert(hrgn_dst as usize, result);
    st.set_last_error(ERROR_SUCCESS);
    kind
});

gfinal_abi_fn!(pub hle_gdi32_set_bitmap_bits(
    hbm: *mut c_void,
    cb: u32,
    pv_bits: *const c_void,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "SetBitmapBits", HleCallDisposition::Handled);
    if hbm.is_null() || !is_valid_guest_ptr(pv_bits) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut bitmaps = st
        .bitmaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = bitmaps.get_mut(&(hbm as usize)) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let copy_len = (cb as usize).min(entry.pixels.len());
    if copy_len > 0 {
        // SAFETY: Caller supplies at least `cb` readable bytes and `copy_len <= entry.pixels.len()`.
        unsafe {
            ptr::copy_nonoverlapping(pv_bits.cast::<u8>(), entry.pixels.as_mut_ptr(), copy_len);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    copy_len as i32
});

gfinal_abi_fn!(pub hle_gdi32_create_bitmap(
    n_width: i32,
    n_height: i32,
    n_planes: u32,
    n_bit_count: u32,
    lp_bits: *const c_void,
) -> *mut c_void {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "CreateBitmap", HleCallDisposition::Handled);
    if n_width < 0 || n_height < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let (w, h, planes, bpp) = if n_width == 0 || n_height == 0 {
        (1u32, 1u32, 1u16, 1u16)
    } else {
        (
            n_width as u32,
            n_height as u32,
            n_planes.clamp(1, 32) as u16,
            n_bit_count.clamp(1, 32) as u16,
        )
    };
    let bits_per_pixel = u64::from(planes) * u64::from(bpp);
    let stride_u64 = (u64::from(w) * bits_per_pixel).div_ceil(16) * 2;
    let Some(total_u64) = stride_u64.checked_mul(u64::from(h)) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if total_u64 == 0 || total_u64 > MAX_DIB_BYTES {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let total = total_u64 as usize;
    let mut pixels = vec![0u8; total];
    if is_valid_guest_ptr(lp_bits) {
        // SAFETY: Caller provides at least `total` readable bytes matching `nWidth * nHeight * stride`.
        unsafe {
            ptr::copy_nonoverlapping(lp_bits.cast::<u8>(), pixels.as_mut_ptr(), total);
        }
    }
    let handle = st.next_gdi_handle.fetch_add(1, Ordering::Relaxed);
    st.bitmaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            TrackedBitmap {
                width: w,
                height: h,
                planes,
                bit_count: bpp,
                word_stride: stride_u64 as usize,
                pixels,
            },
        );
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

struct ParsedDibHeader {
    bi_size: u32,
    width: i32,
    height: i32,
    bit_count: u16,
}

unsafe fn read_dib_header(pbmi: *const u8) -> Option<ParsedDibHeader> {
    if !is_valid_guest_ptr(pbmi) {
        return None;
    }
    // SAFETY: Caller supplies a readable `BITMAPINFO` header starting with `biSize: u32`.
    let bi_size = unsafe { ptr::read_unaligned(pbmi.cast::<u32>()) };
    if bi_size == 12 {
        // SAFETY: `BITMAPCOREHEADER` is 12 bytes.
        let w = i32::from(unsafe { ptr::read_unaligned(pbmi.add(4).cast::<u16>()) });
        // SAFETY: Same as above.
        let h = i32::from(unsafe { ptr::read_unaligned(pbmi.add(6).cast::<u16>()) });
        // SAFETY: Same as above.
        let bpp = unsafe { ptr::read_unaligned(pbmi.add(10).cast::<u16>()) };
        Some(ParsedDibHeader {
            bi_size,
            width: w,
            height: h,
            bit_count: bpp,
        })
    } else if bi_size >= 40 {
        // SAFETY: `BITMAPINFOHEADER` is at least 40 bytes.
        let w = unsafe { ptr::read_unaligned(pbmi.add(4).cast::<i32>()) };
        // SAFETY: Same as above.
        let h = unsafe { ptr::read_unaligned(pbmi.add(8).cast::<i32>()) };
        // SAFETY: Same as above.
        let bpp = unsafe { ptr::read_unaligned(pbmi.add(14).cast::<u16>()) };
        Some(ParsedDibHeader {
            bi_size,
            width: w,
            height: h,
            bit_count: bpp,
        })
    } else {
        None
    }
}

fn read_pixel_colorref(src: &[u8], bpp: u16, x: usize) -> u32 {
    match bpp {
        32 => {
            let off = x * 4;
            if off + 3 < src.len() {
                let b = u32::from(src[off]);
                let g = u32::from(src[off + 1]);
                let r = u32::from(src[off + 2]);
                (b << 16) | (g << 8) | r
            } else {
                0
            }
        }
        24 => {
            let off = x * 3;
            if off + 2 < src.len() {
                let b = u32::from(src[off]);
                let g = u32::from(src[off + 1]);
                let r = u32::from(src[off + 2]);
                (b << 16) | (g << 8) | r
            } else {
                0
            }
        }
        1 => {
            let byte = src.get(x / 8).copied().unwrap_or(0);
            let bit = (byte >> (7 - (x % 8))) & 1;
            if bit != 0 {
                0x00FF_FFFF
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn write_dib_pixel(dst: &mut [u8], bpp: u16, x: usize, colorref: u32) {
    let r = (colorref & 0xFF) as u8;
    let g = ((colorref >> 8) & 0xFF) as u8;
    let b = ((colorref >> 16) & 0xFF) as u8;
    match bpp {
        32 => {
            let off = x * 4;
            if off + 3 < dst.len() {
                dst[off] = b;
                dst[off + 1] = g;
                dst[off + 2] = r;
                dst[off + 3] = 0xFF;
            }
        }
        24 => {
            let off = x * 3;
            if off + 2 < dst.len() {
                dst[off] = b;
                dst[off + 1] = g;
                dst[off + 2] = r;
            }
        }
        1 => {
            if let Some(slot) = dst.get_mut(x / 8) {
                let mask = 1u8 << (7 - (x % 8));
                if (colorref & 0x00FF_FFFF) != 0 {
                    *slot |= mask;
                } else {
                    *slot &= !mask;
                }
            }
        }
        _ => {}
    }
}

gfinal_abi_fn!(pub hle_gdi32_get_dibits(
    hdc: *mut c_void,
    hbm: *mut c_void,
    start: u32,
    c_lines: u32,
    lpv_bits: *mut c_void,
    lpbmi: *mut c_void,
    _usage: u32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "GetDIBits", HleCallDisposition::Handled);
    if hdc.is_null() || hbm.is_null() || !is_valid_guest_mut_ptr(lpbmi) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bmi_ptr = lpbmi.cast::<u8>();
    // SAFETY: Validated non-null writable `lpbmi` above.
    let Some(hdr) = (unsafe { read_dib_header(bmi_ptr) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };

    let tracked = st
        .bitmaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(hbm as usize))
        .map(|b| {
            (
                b.width,
                b.height,
                b.bit_count * b.planes,
                b.word_stride,
                b.pixels.clone(),
            )
        });

    let (src_w, src_h, src_bpp, src_stride, src_pixels) = if let Some(info) = tracked {
        info
    } else if (hbm as usize) >= CRT_GDI_DYNAMIC_HANDLE_BASE && (hbm as usize) < GDI_FINAL_HANDLE_BASE {
        let fw = hdr.width.max(1) as u32;
        let fh = hdr.height.unsigned_abs().max(1);
        let fbpp = if hdr.bit_count == 0 { 32 } else { hdr.bit_count };
        let fstride = ((u64::from(fw) * u64::from(fbpp)).div_ceil(32) * 4) as usize;
        (fw, fh, fbpp, fstride, Vec::new())
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };

    let dst_bpp = if hdr.bit_count == 0 {
        src_bpp
    } else {
        hdr.bit_count
    };
    let dst_stride = ((u64::from(src_w) * u64::from(dst_bpp)).div_ceil(32) * 4) as usize;
    let total_img = dst_stride.saturating_mul(src_h as usize);

    if hdr.bi_size >= 40 {
        // SAFETY: `lpbmi` is a writable `BITMAPINFOHEADER` of at least 40 bytes.
        unsafe {
            ptr::write_unaligned(bmi_ptr.add(4).cast::<i32>(), src_w as i32);
            if hdr.height == 0 {
                ptr::write_unaligned(bmi_ptr.add(8).cast::<i32>(), src_h as i32);
            }
            ptr::write_unaligned(bmi_ptr.add(12).cast::<u16>(), 1);
            ptr::write_unaligned(bmi_ptr.add(14).cast::<u16>(), dst_bpp);
            ptr::write_unaligned(bmi_ptr.add(16).cast::<u32>(), 0);
            ptr::write_unaligned(bmi_ptr.add(20).cast::<u32>(), total_img as u32);
        }
    }

    if lpv_bits.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return src_h as i32;
    }
    if !is_valid_guest_mut_ptr(lpv_bits) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let start_u = start.min(src_h);
    let lines = c_lines.min(src_h - start_u) as usize;
    let top_down = hdr.height < 0;
    let out_bytes_len = dst_stride.saturating_mul(lines);
    if out_bytes_len > MAX_DIB_BYTES as usize {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let mut out_buf = vec![0u8; out_bytes_len];
    if !src_pixels.is_empty() {
        for row_idx in 0..lines {
            let dib_scan = (start_u as usize) + row_idx;
            let src_y = if top_down {
                dib_scan
            } else {
                (src_h as usize) - 1 - dib_scan
            };
            let s_off = src_y * src_stride;
            let d_off = row_idx * dst_stride;
            if s_off + src_stride > src_pixels.len() {
                continue;
            }
            let src_row = &src_pixels[s_off..s_off + src_stride];
            let dst_row = &mut out_buf[d_off..d_off + dst_stride];
            if src_bpp == dst_bpp {
                let cp = src_stride.min(dst_stride);
                dst_row[..cp].copy_from_slice(&src_row[..cp]);
            } else {
                for x in 0..(src_w as usize) {
                    let c = read_pixel_colorref(src_row, src_bpp, x);
                    write_dib_pixel(dst_row, dst_bpp, x, c);
                }
            }
        }
    }

    if out_bytes_len > 0 {
        // SAFETY: Caller supplies writable `lpv_bits` sized for `lines * dst_stride` bytes.
        unsafe {
            ptr::copy_nonoverlapping(out_buf.as_ptr(), lpv_bits.cast::<u8>(), out_bytes_len);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    lines as i32
});

gfinal_abi_fn!(pub hle_gdi32_set_dibits_to_device(
    hdc: *mut c_void,
    x_dest: i32,
    y_dest: i32,
    w: u32,
    h: u32,
    x_src: i32,
    y_src: i32,
    start_scan: u32,
    c_lines: u32,
    lpv_bits: *const c_void,
    lpbmi: *const c_void,
    _color_use: u32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "SetDIBitsToDevice", HleCallDisposition::Handled);
    if hdc.is_null() || !is_valid_guest_ptr(lpv_bits) || !is_valid_guest_ptr(lpbmi) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated readable `lpbmi` above.
    let Some(hdr) = (unsafe { read_dib_header(lpbmi.cast::<u8>()) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if hdr.width <= 0 || hdr.height == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let src_w = hdr.width as u32;
    let src_h = hdr.height.unsigned_abs();
    let eff_bpp = if hdr.bit_count == 0 { 32 } else { hdr.bit_count };
    let src_stride = ((u64::from(src_w) * u64::from(eff_bpp)).div_ceil(32) * 4) as usize;
    let band_lines = c_lines.min(src_h.saturating_sub(start_scan));
    let total_src_bytes = src_stride.saturating_mul(band_lines as usize);
    if total_src_bytes > MAX_DIB_BYTES as usize {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if w == 0 || h == 0 || band_lines == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return band_lines as i32;
    }

    // SAFETY: Caller supplies readable `lpv_bits` covering `band_lines * src_stride` bytes.
    let src_bytes = unsafe { std::slice::from_raw_parts(lpv_bits.cast::<u8>(), total_src_bytes) };
    let target_w = ((x_dest.max(0) as u32).saturating_add(w)).min(MAX_SURFACE_DIM);
    let target_h = ((y_dest.max(0) as u32).saturating_add(h)).min(MAX_SURFACE_DIM);

    // Mirror into shared GDI32 software framebuffer for unified GetPixel/capture/present.
    if let Some(info) =
        unsafe { super::gdi_framebuffer::parse_dib_info(lpbmi.cast::<u8>(), _color_use) }
    {
        let fb_written = super::gdi_framebuffer::GdiFramebufferStore::global().blit_dib_bits(
            hdc as usize,
            x_dest,
            y_dest,
            w as i32,
            h as i32,
            x_src,
            y_src,
            info.width,
            info.height,
            info.bit_count,
            info.top_down,
            info.stride,
            start_scan,
            band_lines,
            src_bytes,
            &info.palette,
            info.bit_masks,
            w as i32,
            h as i32,
        );
        if fb_written > 0 {
            super::gdi_framebuffer::present_and_capture_hdc(hdc as usize);
        }
    }

    let mut surfaces = st
        .dc_surfaces
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let surf = surfaces.entry(hdc as usize).or_insert_with(|| DcSurface {
        width: target_w.max(1),
        height: target_h.max(1),
        pixels: vec![0; (target_w.max(1) as usize) * (target_h.max(1) as usize)],
    });
    if surf.width < target_w || surf.height < target_h {
        let new_w = surf.width.max(target_w);
        let new_h = surf.height.max(target_h);
        let mut resized = vec![0u32; (new_w as usize) * (new_h as usize)];
        for ry in 0..(surf.height as usize) {
            let old_row = &surf.pixels[ry * (surf.width as usize)..(ry + 1) * (surf.width as usize)];
            resized[ry * (new_w as usize)..ry * (new_w as usize) + (surf.width as usize)]
                .copy_from_slice(old_row);
        }
        surf.width = new_w;
        surf.height = new_h;
        surf.pixels = resized;
    }

    let top_down = hdr.height < 0;
    let copy_w = w.min(src_w.saturating_sub(x_src.max(0) as u32));
    let mut lines_written = 0i32;
    for row_y in 0..h {
        let src_row_logical = (y_src.max(0) as u32).saturating_add(row_y);
        if src_row_logical >= src_h {
            continue;
        }
        let dib_scan = if top_down {
            src_row_logical
        } else {
            src_h - 1 - src_row_logical
        };
        if dib_scan < start_scan || dib_scan >= start_scan + band_lines {
            continue;
        }
        lines_written += 1;
        let dy = y_dest + (row_y as i32);
        if dy < 0 || (dy as u32) >= surf.height {
            continue;
        }
        let band_row = (dib_scan - start_scan) as usize;
        let s_row = &src_bytes[band_row * src_stride..(band_row + 1) * src_stride];
        for col_x in 0..copy_w {
            let dx = x_dest + (col_x as i32);
            if dx < 0 || (dx as u32) >= surf.width {
                continue;
            }
            let sx = (x_src.max(0) as usize) + (col_x as usize);
            let px = read_pixel_colorref(s_row, eff_bpp, sx);
            surf.pixels[(dy as usize) * (surf.width as usize) + (dx as usize)] = px;
        }
    }

    st.set_last_error(ERROR_SUCCESS);
    lines_written.max(band_lines.min(h) as i32)
});

gfinal_abi_fn!(pub hle_gdi32_get_pixel(hdc: *mut c_void, x: i32, y: i32) -> u32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "GetPixel", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return CLR_INVALID;
    }
    if x < 0 || y < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return CLR_INVALID;
    }
    if let Some(cr) = super::gdi_framebuffer::GdiFramebufferStore::global()
        .get_pixel_colorref(hdc as usize, x, y)
    {
        st.set_last_error(ERROR_SUCCESS);
        return cr;
    }
    let surfaces = st
        .dc_surfaces
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(surf) = surfaces.get(&(hdc as usize)) {
        if (x as u32) < surf.width && (y as u32) < surf.height {
            st.set_last_error(ERROR_SUCCESS);
            return surf.pixels[(y as usize) * (surf.width as usize) + (x as usize)];
        }
        return CLR_INVALID;
    }
    if x < DEFAULT_SCREEN_W && y < DEFAULT_SCREEN_H {
        st.set_last_error(ERROR_SUCCESS);
        0
    } else {
        CLR_INVALID
    }
});

gfinal_abi_fn!(pub hle_gdi32_stretch_dibits(
    hdc: *mut c_void,
    x_dest: i32,
    y_dest: i32,
    dest_w: i32,
    dest_h: i32,
    x_src: i32,
    y_src: i32,
    src_w: i32,
    src_h: i32,
    lp_bits: *const c_void,
    lpbmi: *const c_void,
    color_use: u32,
    _rop: u32,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "StretchDIBits", HleCallDisposition::Handled);
    if hdc.is_null() || !is_valid_guest_ptr(lp_bits) || !is_valid_guest_ptr(lpbmi) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if dest_w == 0 || dest_h == 0 || src_w == 0 || src_h == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return 0;
    }
    let Some(info) =
        (unsafe { super::gdi_framebuffer::parse_dib_info(lpbmi.cast::<u8>(), color_use) })
    else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let total_src_bytes = info.stride.saturating_mul(info.height as usize);
    if total_src_bytes == 0 || total_src_bytes > MAX_DIB_BYTES as usize {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller supplies readable `lp_bits` covering `height * stride` bytes.
    let src_bytes = unsafe { std::slice::from_raw_parts(lp_bits.cast::<u8>(), total_src_bytes) };
    let lines = super::gdi_framebuffer::GdiFramebufferStore::global().blit_dib_bits(
        hdc as usize,
        x_dest,
        y_dest,
        dest_w,
        dest_h,
        x_src,
        y_src,
        info.width,
        info.height,
        info.bit_count,
        info.top_down,
        info.stride,
        0,
        info.height,
        src_bytes,
        &info.palette,
        info.bit_masks,
        src_w,
        src_h,
    );
    if lines > 0 {
        super::gdi_framebuffer::present_and_capture_hdc(hdc as usize);
    }
    st.set_last_error(ERROR_SUCCESS);
    lines
});

gfinal_abi_fn!(pub hle_gdi32_choose_pixel_format(
    hdc: *mut c_void,
    ppfd: *const PixelFormatDescriptor,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "ChoosePixelFormat", HleCallDisposition::Stubbed);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(ppfd) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller supplies a readable `PIXELFORMATDESCRIPTOR`.
    let desc = unsafe { ptr::read_unaligned(ppfd) };
    if usize::from(desc.n_size) < size_of::<PixelFormatDescriptor>() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    WGL_PIXEL_FORMAT_INDEX
});

gfinal_abi_fn!(pub hle_gdi32_set_pixel_format(
    hdc: *mut c_void,
    format: i32,
    ppfd: *const PixelFormatDescriptor,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "SetPixelFormat", HleCallDisposition::Stubbed);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if format <= 0 || (!ppfd.is_null() && !is_valid_guest_ptr(ppfd)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.dc_pixel_formats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hdc as usize, format);
    st.set_last_error(ERROR_SUCCESS);
    1
});

gfinal_abi_fn!(pub hle_gdi32_swap_buffers(hdc: *mut c_void) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(GDI32_DLL, "SwapBuffers", HleCallDisposition::Stubbed);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. ws2_32.dll Helpers (2 symbols: getaddrinfo, freeaddrinfo) ----

unsafe fn alloc_zeroed_tracked(layout: Layout, blocks: &mut Vec<OwnedBlock>) -> Option<*mut u8> {
    // SAFETY: Caller ensures non-zero `layout`.
    let raw = unsafe { alloc_zeroed(layout) };
    let nn = NonNull::new(raw)?;
    blocks.push(OwnedBlock { ptr: nn, layout });
    Some(raw)
}

fn build_sockaddr_bytes(addr: SandboxSockAddr) -> Vec<u8> {
    match addr {
        SandboxSockAddr::V4 { ip, port } => {
            let mut buf = vec![0u8; 16];
            buf[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
            buf[2..4].copy_from_slice(&port.to_be_bytes());
            buf[4..8].copy_from_slice(&ip);
            buf
        }
        SandboxSockAddr::V6 { ip, port } => {
            let mut buf = vec![0u8; 28];
            buf[0..2].copy_from_slice(&(AF_INET6 as u16).to_le_bytes());
            buf[2..4].copy_from_slice(&port.to_be_bytes());
            buf[8..24].copy_from_slice(&ip);
            buf
        }
    }
}

gfinal_abi_fn!(pub hle_ws2_getaddrinfo(
    p_node_name: *const u8,
    p_service_name: *const u8,
    p_hints: *const AddrInfoA,
    pp_result: *mut *mut AddrInfoA,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    if !is_valid_guest_mut_ptr(pp_result) {
        st.record_call(WS2_32_DLL, "getaddrinfo", HleCallDisposition::Handled);
        st.set_wsa_error(WSAEFAULT);
        return WSAEFAULT;
    }
    // SAFETY: Validated non-null writable `pp_result`.
    unsafe { ptr::write_unaligned(pp_result, ptr::null_mut()) };

    if p_node_name.is_null() && p_service_name.is_null() {
        st.record_call(WS2_32_DLL, "getaddrinfo", HleCallDisposition::Handled);
        st.set_wsa_error(WSAHOST_NOT_FOUND);
        return WSAHOST_NOT_FOUND;
    }
    if (!p_node_name.is_null() && !is_valid_guest_ptr(p_node_name))
        || (!p_service_name.is_null() && !is_valid_guest_ptr(p_service_name))
        || (!p_hints.is_null() && !is_valid_guest_ptr(p_hints))
    {
        st.record_call(WS2_32_DLL, "getaddrinfo", HleCallDisposition::Handled);
        st.set_wsa_error(WSAEFAULT);
        return WSAEFAULT;
    }

    // SAFETY: Validated `p_node_name` pointer if non-null.
    let node_str = unsafe { read_cstr_bounded(p_node_name, 512) };
    // SAFETY: Validated `p_service_name` pointer if non-null.
    let svc_str = unsafe { read_cstr_bounded(p_service_name, 128) };
    let (ai_flags, af_hint, sock_type_hint) = if p_hints.is_null() {
        (0, AF_UNSPEC, SOCK_STREAM)
    } else {
        // SAFETY: Validated readable `p_hints` pointer.
        let h = unsafe { ptr::read_unaligned(p_hints) };
        (h.ai_flags, h.ai_family, h.ai_socktype)
    };

    resolve_addrinfo_common(
        node_str.as_deref(),
        svc_str.as_deref(),
        ai_flags,
        af_hint,
        sock_type_hint,
        false,
        pp_result,
    )
});

/// Shared `getaddrinfo` / `GetAddrInfoW` builder storing tracked blocks in `addrinfo_lists`.
pub(super) fn resolve_addrinfo_common(
    node_str: Option<&str>,
    svc_str: Option<&str>,
    ai_flags: i32,
    af_hint: i32,
    sock_type_hint: i32,
    wide_canon: bool,
    pp_result: *mut *mut AddrInfoA,
) -> i32 {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    let entries = if let Some(hooks) = active_hooks() {
        (hooks.winsock_getaddrinfo)(node_str, svc_str, af_hint, sock_type_hint)
    } else {
        let guard = st
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = guard.as_deref().unwrap_or(&st.fallback_recorder);
        let res =
            st.standalone_winsock
                .getaddrinfo(node_str, svc_str, af_hint, sock_type_hint, rec);
        st.wsa_last_error
            .store(st.standalone_winsock.get_last_error(), Ordering::Release);
        res
    };

    let entries = match entries {
        Ok(list) => list,
        Err(err) => {
            st.set_wsa_error(err);
            return err;
        }
    };
    if entries.is_empty() {
        st.set_wsa_error(WSAHOST_NOT_FOUND);
        return WSAHOST_NOT_FOUND;
    }

    let mut owned_blocks = Vec::new();
    let mut head: *mut AddrInfoA = ptr::null_mut();
    let mut prev: *mut AddrInfoA = ptr::null_mut();

    for (idx, item) in entries.into_iter().enumerate() {
        let Ok(node_layout) = Layout::from_size_align(size_of::<AddrInfoA>(), 8) else {
            free_owned_blocks(owned_blocks);
            st.set_wsa_error(WSAEINVAL);
            return WSAEINVAL;
        };
        let Some(node_raw) = (unsafe { alloc_zeroed_tracked(node_layout, &mut owned_blocks) })
        else {
            free_owned_blocks(owned_blocks);
            st.set_wsa_error(WSAEINVAL);
            return WSAEINVAL;
        };
        let node_ptr = node_raw.cast::<AddrInfoA>();

        let sa_bytes = build_sockaddr_bytes(item.addr);
        let Ok(sa_layout) = Layout::from_size_align(sa_bytes.len(), 4) else {
            free_owned_blocks(owned_blocks);
            st.set_wsa_error(WSAEINVAL);
            return WSAEINVAL;
        };
        let Some(sa_raw) = (unsafe { alloc_zeroed_tracked(sa_layout, &mut owned_blocks) }) else {
            free_owned_blocks(owned_blocks);
            st.set_wsa_error(WSAEINVAL);
            return WSAEINVAL;
        };
        // SAFETY: `sa_raw` holds `sa_bytes.len()` writable bytes.
        unsafe { ptr::copy_nonoverlapping(sa_bytes.as_ptr(), sa_raw, sa_bytes.len()) };

        let canon_ptr = if idx == 0 && (ai_flags & AI_CANONNAME) != 0 {
            let (cbytes, align) = if wide_canon {
                let mut wide = Vec::with_capacity((item.canon_name.len() + 1) * 2);
                for u in item.canon_name.encode_utf16().chain(std::iter::once(0)) {
                    wide.extend_from_slice(&u.to_le_bytes());
                }
                (wide, 2usize)
            } else {
                let mut bytes = item.canon_name.into_bytes();
                bytes.push(0);
                (bytes, 1usize)
            };
            let Ok(clayout) = Layout::from_size_align(cbytes.len(), align) else {
                free_owned_blocks(owned_blocks);
                st.set_wsa_error(WSAEINVAL);
                return WSAEINVAL;
            };
            let Some(craw) = (unsafe { alloc_zeroed_tracked(clayout, &mut owned_blocks) }) else {
                free_owned_blocks(owned_blocks);
                st.set_wsa_error(WSAEINVAL);
                return WSAEINVAL;
            };
            // SAFETY: `craw` holds `cbytes.len()` writable bytes.
            unsafe { ptr::copy_nonoverlapping(cbytes.as_ptr(), craw, cbytes.len()) };
            craw
        } else {
            ptr::null_mut()
        };

        let protocol = if item.protocol != 0 {
            item.protocol
        } else if item.sock_type == SOCK_DGRAM {
            IPPROTO_UDP
        } else {
            IPPROTO_TCP
        };
        let entry = AddrInfoA {
            ai_flags: 0,
            ai_family: item.family,
            ai_socktype: item.sock_type,
            ai_protocol: protocol,
            ai_addrlen: sa_bytes.len(),
            ai_canonname: canon_ptr,
            ai_addr: sa_raw,
            ai_next: ptr::null_mut(),
        };
        // SAFETY: `node_ptr` is a freshly allocated aligned `AddrInfoA`.
        unsafe { ptr::write(node_ptr, entry) };
        if head.is_null() {
            head = node_ptr;
        } else {
            // SAFETY: `prev` was allocated in the prior loop iteration.
            unsafe { (*prev).ai_next = node_ptr };
        }
        prev = node_ptr;
    }

    st.addrinfo_lists
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(head as usize, owned_blocks);
    // SAFETY: `pp_result` was validated as writable above.
    unsafe { ptr::write_unaligned(pp_result, head) };
    st.set_wsa_error(WSA_SUCCESS);
    WSA_SUCCESS
}

gfinal_abi_fn!(pub hle_ws2_freeaddrinfo(p_addr_info: *mut AddrInfoA) -> () {
    let st = &default_os_ext().godot_msvcrt_gdi_final;
    st.record_call(WS2_32_DLL, "freeaddrinfo", HleCallDisposition::Handled);
    if p_addr_info.is_null() {
        return;
    }
    if let Some(blocks) = st
        .addrinfo_lists
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(p_addr_info as usize))
    {
        free_owned_blocks(blocks);
    }
});

/// Resolves Win64 ABI export function addresses for `godot_msvcrt_gdi_final` symbols.
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (MSVCRT_DLL | UCRTBASE_DLL, "_assert") => hle_crt_assert as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_chsize") => hle_crt_chsize as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_fstat") => hle_crt_fstat as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_getmaxstdio") => hle_crt_getmaxstdio as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_getpid") => hle_crt_getpid as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_gmtime64") => hle_crt_gmtime64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_itoa_s") => hle_crt_itoa_s as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_memicmp") => hle_crt_memicmp as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_nextafter") => hle_crt_nextafter as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_open") => hle_crt_open as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_set_error_mode") => {
            hle_crt_set_error_mode as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, "_setmaxstdio") => hle_crt_setmaxstdio as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_tzset") => hle_crt_tzset as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_vsnprintf_s") => hle_crt_vsnprintf_s as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wfsopen") => hle_crt_wfsopen as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "clock") => hle_crt_clock as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "fwprintf") => hle_crt_fwprintf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "perror") => hle_crt_perror as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "remove") => hle_crt_remove as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "rewind") => hle_crt_rewind as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "setbuf") => hle_crt_setbuf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strcat") => hle_crt_strcat as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strcspn") => hle_crt_strcspn as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strncat") => hle_crt_strncat as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strpbrk") => hle_crt_strpbrk as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "wcscpy") => hle_crt_wcscpy as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "wcscpy_s") => hle_crt_wcscpy_s as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "wcstol") => hle_crt_wcstol as *const () as usize,

        (GDI32_DLL, "ChoosePixelFormat") => hle_gdi32_choose_pixel_format as *const () as usize,
        (GDI32_DLL, "CombineRgn") => hle_gdi32_combine_rgn as *const () as usize,
        (GDI32_DLL, "CreateBitmap") => hle_gdi32_create_bitmap as *const () as usize,
        (GDI32_DLL, "CreatePolygonRgn") => hle_gdi32_create_polygon_rgn as *const () as usize,
        (GDI32_DLL, "CreateRectRgn") => hle_gdi32_create_rect_rgn as *const () as usize,
        (GDI32_DLL, "GetDIBits") => hle_gdi32_get_dibits as *const () as usize,
        (GDI32_DLL, "GetPixel") => hle_gdi32_get_pixel as *const () as usize,
        (GDI32_DLL, "SetBitmapBits") => hle_gdi32_set_bitmap_bits as *const () as usize,
        (GDI32_DLL, "SetDIBitsToDevice") => hle_gdi32_set_dibits_to_device as *const () as usize,
        (GDI32_DLL, "SetPixelFormat") => hle_gdi32_set_pixel_format as *const () as usize,
        (GDI32_DLL, "StretchDIBits") => hle_gdi32_stretch_dibits as *const () as usize,
        (GDI32_DLL, "SwapBuffers") => hle_gdi32_swap_buffers as *const () as usize,

        (WS2_32_DLL | WSOCK32_DLL, "getaddrinfo") => hle_ws2_getaddrinfo as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "freeaddrinfo") => hle_ws2_freeaddrinfo as *const () as usize,

        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn make_temp_sandbox_dir(tag: &str) -> (PathBuf, Arc<VfsRouter>) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1);
        let dir =
            std::env::temp_dir().join(format!("al_gfinal_{tag}_{}_{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create sandbox dir");
        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("T:\\", &dir).expect("mount T:\\");
        (dir, vfs)
    }

    #[test]
    fn all_40_symbols_resolve_and_classify_cleanly() {
        let expected: &[(&str, &str, ImportResolution)] = &[
            ("msvcrt.dll", "_assert", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_chsize", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_fstat", ImportResolution::HleImplemented),
            (
                "msvcrt.dll",
                "_getmaxstdio",
                ImportResolution::HleImplemented,
            ),
            ("msvcrt.dll", "_getpid", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_gmtime64", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_itoa_s", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_memicmp", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_nextafter", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_open", ImportResolution::HleImplemented),
            (
                "msvcrt.dll",
                "_set_error_mode",
                ImportResolution::HleImplemented,
            ),
            (
                "msvcrt.dll",
                "_setmaxstdio",
                ImportResolution::HleImplemented,
            ),
            ("msvcrt.dll", "_tzset", ImportResolution::HleImplemented),
            (
                "msvcrt.dll",
                "_vsnprintf_s",
                ImportResolution::HleImplemented,
            ),
            ("msvcrt.dll", "_wfsopen", ImportResolution::HleImplemented),
            ("msvcrt.dll", "clock", ImportResolution::HleImplemented),
            ("msvcrt.dll", "fwprintf", ImportResolution::HleImplemented),
            ("msvcrt.dll", "perror", ImportResolution::HleImplemented),
            ("msvcrt.dll", "remove", ImportResolution::HleImplemented),
            ("msvcrt.dll", "rewind", ImportResolution::HleImplemented),
            ("msvcrt.dll", "setbuf", ImportResolution::HleImplemented),
            ("msvcrt.dll", "strcat", ImportResolution::HleImplemented),
            ("msvcrt.dll", "strcspn", ImportResolution::HleImplemented),
            ("msvcrt.dll", "strncat", ImportResolution::HleImplemented),
            ("msvcrt.dll", "strpbrk", ImportResolution::HleImplemented),
            ("msvcrt.dll", "wcscpy", ImportResolution::HleImplemented),
            ("msvcrt.dll", "wcscpy_s", ImportResolution::HleImplemented),
            ("msvcrt.dll", "wcstol", ImportResolution::HleImplemented),
            (
                "gdi32.dll",
                "ChoosePixelFormat",
                ImportResolution::HleStubbed,
            ),
            ("gdi32.dll", "CombineRgn", ImportResolution::HleImplemented),
            (
                "gdi32.dll",
                "CreateBitmap",
                ImportResolution::HleImplemented,
            ),
            (
                "gdi32.dll",
                "SetBitmapBits",
                ImportResolution::HleImplemented,
            ),
            (
                "gdi32.dll",
                "CreatePolygonRgn",
                ImportResolution::HleImplemented,
            ),
            (
                "gdi32.dll",
                "CreateRectRgn",
                ImportResolution::HleImplemented,
            ),
            ("gdi32.dll", "GetDIBits", ImportResolution::HleImplemented),
            ("gdi32.dll", "GetPixel", ImportResolution::HleImplemented),
            (
                "gdi32.dll",
                "SetDIBitsToDevice",
                ImportResolution::HleImplemented,
            ),
            ("gdi32.dll", "SetPixelFormat", ImportResolution::HleStubbed),
            ("gdi32.dll", "SwapBuffers", ImportResolution::HleStubbed),
            (
                "ws2_32.dll",
                "getaddrinfo",
                ImportResolution::HleImplemented,
            ),
            (
                "ws2_32.dll",
                "freeaddrinfo",
                ImportResolution::HleImplemented,
            ),
        ];
        assert_eq!(expected.len(), 41);
        for &(dll, sym, res) in expected {
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing export lookup for {dll}!{sym}"
            );
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                res,
                "classification mismatch for {dll}!{sym}"
            );
        }
        // Check ucrtbase.dll / API-Set / wsock32.dll routing aliases too.
        assert!(lookup_win64_os_export("ucrtbase.dll", "_vsnprintf_s").is_some());
        assert!(lookup_win64_os_export("api-ms-win-crt-stdio-l1-1-0.dll", "_wfsopen").is_some());
        assert!(lookup_win64_os_export("wsock32.dll", "getaddrinfo").is_some());
    }

    #[test]
    fn msvcrt_strings_wcstol_itoa_memicmp_math_and_time_helpers() {
        // strcat / strncat / strcspn / strpbrk
        let strcat_fn: abi_fn!(fn(*mut u8, *const u8) -> *mut u8) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strcat").unwrap() as usize)
        };
        let strncat_fn: abi_fn!(fn(*mut u8, *const u8, usize) -> *mut u8) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strncat").unwrap() as usize)
        };
        let strcspn_fn: abi_fn!(fn(*const u8, *const u8) -> usize) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strcspn").unwrap() as usize)
        };
        let strpbrk_fn: abi_fn!(fn(*const u8, *const u8) -> *const u8) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strpbrk").unwrap() as usize)
        };

        let mut buf = [0u8; 32];
        buf[..6].copy_from_slice(b"Hello\0");
        unsafe {
            assert_eq!(
                strcat_fn(buf.as_mut_ptr(), c", ".as_ptr().cast()),
                buf.as_mut_ptr()
            );
            assert_eq!(
                strncat_fn(buf.as_mut_ptr(), c"GodotEngine".as_ptr().cast(), 5),
                buf.as_mut_ptr()
            );
            assert_eq!(&buf[..13], b"Hello, Godot\0");
            assert_eq!(
                strcspn_fn(c"alpha-123".as_ptr().cast(), c"0123456789".as_ptr().cast()),
                6
            );
            let hay = c"alpha-123".as_ptr().cast::<u8>();
            let hit = strpbrk_fn(hay, c"92-".as_ptr().cast());
            assert_eq!(hit, hay.add(5));
            assert!(strpbrk_fn(c"abc".as_ptr().cast(), c"xyz".as_ptr().cast()).is_null());
        }

        // wcscpy / wcscpy_s / wcstol
        let wcscpy_fn: abi_fn!(fn(*mut u16, *const u16) -> *mut u16) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "wcscpy").unwrap() as usize)
        };
        let wcscpy_s_fn: abi_fn!(fn(*mut u16, usize, *const u16) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "wcscpy_s").unwrap() as usize)
        };
        let wcstol_fn: abi_fn!(fn(*const u16, *mut *const u16, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "wcstol").unwrap() as usize)
        };

        let mut wbuf = [0u16; 16];
        let wsrc = wide_z("Shader");
        unsafe {
            assert_eq!(
                wcscpy_fn(wbuf.as_mut_ptr(), wsrc.as_ptr()),
                wbuf.as_mut_ptr()
            );
            assert_eq!(&wbuf[..7], &wsrc[..7]);
            assert_eq!(wcscpy_s_fn(wbuf.as_mut_ptr(), 16, wsrc.as_ptr()), 0);
            let mut small = [0xFFFFu16; 4];
            assert_eq!(wcscpy_s_fn(small.as_mut_ptr(), 4, wsrc.as_ptr()), ERANGE);
            assert_eq!(small[0], 0);
        }

        let num_hex = wide_z("  -0x2aZ");
        let mut end_ptr: *const u16 = ptr::null();
        unsafe {
            assert_eq!(wcstol_fn(num_hex.as_ptr(), &mut end_ptr, 0), -42);
            assert_eq!(*end_ptr, u16::from(b'Z'));
            let num_min = wide_z("-2147483648");
            assert_eq!(wcstol_fn(num_min.as_ptr(), ptr::null_mut(), 10), i32::MIN);
            let num_ovf = wide_z("9999999999999");
            assert_eq!(wcstol_fn(num_ovf.as_ptr(), ptr::null_mut(), 10), i32::MAX);
            assert_eq!(default_os_ext().godot_msvcrt_gdi_final.last_errno(), ERANGE);
        }

        // _itoa_s / _memicmp / _nextafter
        let itoa_s_fn: abi_fn!(fn(i32, *mut u8, usize, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_itoa_s").unwrap() as usize)
        };
        let memicmp_fn: abi_fn!(fn(*const u8, *const u8, usize) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_memicmp").unwrap() as usize)
        };
        let nextafter_fn: abi_fn!(fn(f64, f64) -> f64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_nextafter").unwrap() as usize)
        };

        let mut ibuf = [0u8; 32];
        unsafe {
            assert_eq!(itoa_s_fn(-12345, ibuf.as_mut_ptr(), 32, 10), 0);
            assert_eq!(&ibuf[..7], b"-12345\0");
            assert_eq!(itoa_s_fn(255, ibuf.as_mut_ptr(), 32, 16), 0);
            assert_eq!(&ibuf[..3], b"ff\0");
            assert_eq!(itoa_s_fn(-1, ibuf.as_mut_ptr(), 32, 16), 0);
            assert_eq!(&ibuf[..9], b"ffffffff\0");
            assert_eq!(itoa_s_fn(12345, ibuf.as_mut_ptr(), 3, 10), ERANGE);
            assert_eq!(ibuf[0], 0);

            assert_eq!(
                memicmp_fn(c"Vulkan".as_ptr().cast(), c"vULkAn".as_ptr().cast(), 6),
                0
            );
            assert!(memicmp_fn(b"abc".as_ptr(), b"abd".as_ptr(), 3) < 0);

            let up = nextafter_fn(1.0, 2.0);
            assert!(up > 1.0 && (up - 1.0 - f64::EPSILON).abs() < 1e-30);
            let dn = nextafter_fn(0.0, -1.0);
            assert!(dn < 0.0 && dn == -f64::from_bits(1));
            assert_eq!(nextafter_fn(-0.0, 0.0).to_bits(), 0);
            assert!(nextafter_fn(f64::NAN, 1.0).is_nan());
        }

        // _gmtime64 / clock / _tzset / _getpid / _set_error_mode / _getmaxstdio / _setmaxstdio
        let gmtime64_fn: abi_fn!(fn(*const i64) -> *mut CrtTm) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_gmtime64").unwrap() as usize)
        };
        let clock_fn: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "clock").unwrap() as usize)
        };
        let tzset_fn: abi_fn!(fn()) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_tzset").unwrap() as usize)
        };
        let getpid_fn: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_getpid").unwrap() as usize)
        };
        let set_err_mode_fn: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("msvcrt.dll", "_set_error_mode").unwrap() as usize,
            )
        };
        let getmaxstdio_fn: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("msvcrt.dll", "_getmaxstdio").unwrap() as usize,
            )
        };
        let setmaxstdio_fn: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("msvcrt.dll", "_setmaxstdio").unwrap() as usize,
            )
        };

        let ts: i64 = 1_700_000_000; // 2023-11-14 22:13:20 UTC (Tue)
        unsafe {
            let tm_ptr = gmtime64_fn(&ts);
            assert!(!tm_ptr.is_null());
            let tm = *tm_ptr;
            assert_eq!(tm.tm_year + 1900, 2023);
            assert_eq!(tm.tm_mon + 1, 11);
            assert_eq!(tm.tm_mday, 14);
            assert_eq!(tm.tm_hour, 22);
            assert_eq!(tm.tm_min, 13);
            assert_eq!(tm.tm_sec, 20);
            let neg_ts = -5i64;
            assert!(gmtime64_fn(&neg_ts).is_null());

            assert!(clock_fn() >= 0);
            let before_tz = default_os_ext().godot_msvcrt_gdi_final.tz_set_count();
            tzset_fn();
            assert_eq!(
                default_os_ext().godot_msvcrt_gdi_final.tz_set_count(),
                before_tz + 1
            );
            assert_eq!(getpid_fn(), std::process::id() as i32);

            assert_eq!(set_err_mode_fn(1), 0);
            assert_eq!(set_err_mode_fn(REPORT_ERRMODE), 1);
            assert_eq!(set_err_mode_fn(0), 1);
            assert_eq!(set_err_mode_fn(99), -1);

            assert_eq!(getmaxstdio_fn(), 512);
            assert_eq!(setmaxstdio_fn(1024), 1024);
            assert_eq!(getmaxstdio_fn(), 1024);
            assert_eq!(setmaxstdio_fn(512), 512);
            assert_eq!(setmaxstdio_fn(5), -1);
        }
    }

    #[test]
    fn msvcrt_vsnprintf_s_assert_perror_and_vfs_file_stream_lifecycle() {
        // _vsnprintf_s with Win64 va_list slots
        let vsnprintf_s_fn: abi_fn!(fn(*mut u8, usize, usize, *const u8, *const u64) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("msvcrt.dll", "_vsnprintf_s").unwrap() as usize,
            )
        };
        let s_arg = b"Godot\0";
        let args = [s_arg.as_ptr() as u64, 42u64, (3.25f64).to_bits()];
        let mut out = [0u8; 64];
        unsafe {
            let n = vsnprintf_s_fn(
                out.as_mut_ptr(),
                out.len(),
                usize::MAX,
                c"%s-%d-%.2f".as_ptr().cast(),
                args.as_ptr(),
            );
            assert_eq!(n, 13);
            assert_eq!(&out[..14], b"Godot-42-3.25\0");

            // _TRUNCATE returns -1 and truncates cleanly at buffer_size - 1
            let mut small = [0u8; 8];
            let nt = vsnprintf_s_fn(
                small.as_mut_ptr(),
                small.len(),
                usize::MAX,
                c"%s-%d".as_ptr().cast(),
                args.as_ptr(),
            );
            assert_eq!(nt, -1);
            assert_eq!(&small, b"Godot-4\0");

            // Non-truncate overflow sets ERANGE and clears buffer[0]
            let nr = vsnprintf_s_fn(
                small.as_mut_ptr(),
                small.len(),
                10,
                c"%s-%d".as_ptr().cast(),
                args.as_ptr(),
            );
            assert_eq!(nr, -1);
            assert_eq!(small[0], 0);
            assert_eq!(default_os_ext().godot_msvcrt_gdi_final.last_errno(), ERANGE);
        }

        // _assert + perror
        let assert_fn: abi_fn!(fn(*const u8, *const u8, u32)) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_assert").unwrap() as usize)
        };
        let perror_fn: abi_fn!(fn(*const u8)) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "perror").unwrap() as usize)
        };
        unsafe {
            assert_fn(c"x > 0".as_ptr().cast(), c"main.cpp".as_ptr().cast(), 77);
            assert_eq!(
                default_os_ext().godot_msvcrt_gdi_final.last_assert(),
                Some(("x > 0".to_owned(), "main.cpp".to_owned(), 77))
            );
            default_os_ext().godot_msvcrt_gdi_final.set_errno(ENOENT);
            perror_fn(c"open".as_ptr().cast());
            assert_eq!(
                default_os_ext().godot_msvcrt_gdi_final.last_perror(),
                Some("open: No such file or directory".to_owned())
            );
        }

        // VFS-backed _open / _chsize / _fstat / _wfsopen / fwprintf / rewind / setbuf / remove
        struct TlsVfsGuard;
        impl Drop for TlsVfsGuard {
            fn drop(&mut self) {
                TLS_TEST_VFS.with(|cell| *cell.borrow_mut() = None);
            }
        }
        let (tmp_dir, vfs) = make_temp_sandbox_dir("crt_io");
        TLS_TEST_VFS.with(|cell| *cell.borrow_mut() = Some(Arc::clone(&vfs)));
        let _vfs_guard = TlsVfsGuard;
        let st = &default_os_ext().godot_msvcrt_gdi_final;

        let open_fn: abi_fn!(fn(*const u8, i32, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_open").unwrap() as usize)
        };
        let chsize_fn: abi_fn!(fn(i32, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_chsize").unwrap() as usize)
        };
        let fstat_fn: abi_fn!(fn(i32, *mut CrtStat32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_fstat").unwrap() as usize)
        };
        let wfsopen_fn: abi_fn!(fn(*const u16, *const u16, i32) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_wfsopen").unwrap() as usize)
        };
        let fwprintf_fn: abi_fn!(
            fn(*mut c_void, *const u16, u64, u64, u64, u64, u64, u64, u64, u64) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "fwprintf").unwrap() as usize)
        };
        let rewind_fn: abi_fn!(fn(*mut c_void)) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "rewind").unwrap() as usize)
        };
        let setbuf_fn: abi_fn!(fn(*mut c_void, *mut u8)) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "setbuf").unwrap() as usize)
        };
        let remove_fn: abi_fn!(fn(*const u8) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "remove").unwrap() as usize)
        };

        unsafe {
            // Path traversal escape is rejected
            assert_eq!(
                open_fn(
                    c"T:\\..\\escape.txt".as_ptr().cast(),
                    O_CREAT | O_RDWR,
                    0o644
                ),
                -1
            );
            assert_eq!(remove_fn(c"T:\\..\\escape.txt".as_ptr().cast()), -1);

            let fd = open_fn(
                c"T:\\data.bin".as_ptr().cast(),
                O_CREAT | O_RDWR | O_TRUNC,
                0o644,
            );
            assert!(fd >= 0);
            assert_eq!(chsize_fn(fd, 128), 0);
            let mut stat32 = CrtStat32::default();
            assert_eq!(fstat_fn(fd, &mut stat32), 0);
            assert_eq!(stat32.st_size, 128);
            assert_ne!(stat32.st_mode & 0o100000, 0);
            assert!(st.close_standalone_fd(fd));

            let wpath = wide_z("T:\\log.txt");
            let wmode = wide_z("w+");
            let stream = wfsopen_fn(wpath.as_ptr(), wmode.as_ptr(), 0x40);
            assert!(!stream.is_null());
            setbuf_fn(stream, ptr::null_mut());
            assert_eq!(st.last_errno(), 0);
            let wfmt = wide_z("k=%s n=%d");
            let wval = wide_z("ok");
            let written = fwprintf_fn(
                stream,
                wfmt.as_ptr(),
                wval.as_ptr() as u64,
                7,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(written, 8);
            assert_eq!(st.standalone_stream_cursor(stream), Some(8));
            rewind_fn(stream);
            assert_eq!(st.standalone_stream_cursor(stream), Some(0));
            assert!(st.close_standalone_stream(stream));

            assert_eq!(
                fs::read_to_string(tmp_dir.join("log.txt")).unwrap(),
                "k=ok n=7"
            );
            assert_eq!(remove_fn(c"T:\\log.txt".as_ptr().cast()), 0);
            assert!(!tmp_dir.join("log.txt").exists());
            assert_eq!(remove_fn(c"T:\\data.bin".as_ptr().cast()), 0);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn gdi32_bitmaps_dibits_pixels_regions_and_wgl_stubs() {
        let st = &default_os_ext().godot_msvcrt_gdi_final;
        let create_rect_rgn: abi_fn!(fn(i32, i32, i32, i32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateRectRgn").unwrap() as usize,
            )
        };
        let create_poly_rgn: abi_fn!(fn(*const GdiPoint, i32, i32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreatePolygonRgn").unwrap() as usize,
            )
        };
        let combine_rgn: abi_fn!(fn(*mut c_void, *mut c_void, *mut c_void, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "CombineRgn").unwrap() as usize)
        };
        let create_bitmap: abi_fn!(fn(i32, i32, u32, u32, *const c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateBitmap").unwrap() as usize
            )
        };
        let set_bitmap_bits: abi_fn!(fn(*mut c_void, u32, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "SetBitmapBits").unwrap() as usize,
            )
        };
        let get_dibits: abi_fn!(
            fn(*mut c_void, *mut c_void, u32, u32, *mut c_void, *mut c_void, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "GetDIBits").unwrap() as usize)
        };
        let set_dibits_to_dev: abi_fn!(
            fn(
                *mut c_void,
                i32,
                i32,
                u32,
                u32,
                i32,
                i32,
                u32,
                u32,
                *const c_void,
                *const c_void,
                u32,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "SetDIBitsToDevice").unwrap() as usize,
            )
        };
        let get_pixel: abi_fn!(fn(*mut c_void, i32, i32) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "GetPixel").unwrap() as usize)
        };
        let choose_pf: abi_fn!(fn(*mut c_void, *const PixelFormatDescriptor) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "ChoosePixelFormat").unwrap() as usize,
            )
        };
        let set_pf: abi_fn!(fn(*mut c_void, i32, *const PixelFormatDescriptor) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "SetPixelFormat").unwrap() as usize,
            )
        };
        let swap_bufs: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "SwapBuffers").unwrap() as usize)
        };

        // Regions: rect + polygon + CombineRgn
        unsafe {
            let r1 = create_rect_rgn(0, 0, 10, 10);
            let r2 = create_rect_rgn(5, 5, 15, 15);
            let rdst = create_rect_rgn(0, 0, 1, 1);
            assert!(!r1.is_null() && !r2.is_null() && !rdst.is_null());
            assert_eq!(combine_rgn(rdst, r1, r2, RGN_AND), SIMPLEREGION);
            assert_eq!(
                st.region_rects(rdst),
                Some(vec![GdiRect {
                    left: 5,
                    top: 5,
                    right: 10,
                    bottom: 10
                }])
            );
            assert_eq!(combine_rgn(rdst, r1, r2, RGN_DIFF), COMPLEXREGION);
            let pts = [
                GdiPoint { x: 0, y: 0 },
                GdiPoint { x: 20, y: 0 },
                GdiPoint { x: 10, y: 20 },
            ];
            let rpoly = create_poly_rgn(pts.as_ptr(), 3, WINDING);
            assert!(!rpoly.is_null());
            assert!(st.delete_standalone_gdi_object(r1));
            assert!(st.delete_standalone_gdi_object(r2));
            assert!(st.delete_standalone_gdi_object(rdst));
            assert!(st.delete_standalone_gdi_object(rpoly));
        }

        // CreateBitmap -> GetDIBits -> SetDIBitsToDevice -> GetPixel
        let hdc = 0x0002_0099usize as *mut c_void;
        // 2x2 32-bit BGRA pixels (top row: red, green; bottom row: blue, white)
        let src_px: [u8; 16] = [
            0x00, 0x00, 0xFF, 0xFF, // (0,0) R=255 -> COLORREF 0x000000FF
            0x00, 0xFF, 0x00, 0xFF, // (1,0) G=255 -> COLORREF 0x0000FF00
            0xFF, 0x00, 0x00, 0xFF, // (0,1) B=255 -> COLORREF 0x00FF0000
            0xFF, 0xFF, 0xFF, 0xFF, // (1,1) white -> COLORREF 0x00FFFFFF
        ];
        let mut bmi = [0u8; 40];
        bmi[0..4].copy_from_slice(&40u32.to_le_bytes());
        bmi[4..8].copy_from_slice(&2i32.to_le_bytes());
        bmi[8..12].copy_from_slice(&(-2i32).to_le_bytes()); // top-down
        bmi[12..14].copy_from_slice(&1u16.to_le_bytes());
        bmi[14..16].copy_from_slice(&32u16.to_le_bytes());
        let mut out_dib = [0u8; 16];

        unsafe {
            let hbm = create_bitmap(2, 2, 1, 32, src_px.as_ptr().cast());
            assert!(!hbm.is_null());
            assert_eq!(
                get_dibits(hdc, hbm, 0, 2, ptr::null_mut(), bmi.as_mut_ptr().cast(), 0),
                2
            );
            assert_eq!(
                get_dibits(
                    hdc,
                    hbm,
                    0,
                    2,
                    out_dib.as_mut_ptr().cast(),
                    bmi.as_mut_ptr().cast(),
                    0
                ),
                2
            );
            assert_eq!(out_dib, src_px);
            let mut updated_px = src_px;
            updated_px[0] = 0x77;
            assert_eq!(set_bitmap_bits(hbm, 16, updated_px.as_ptr().cast()), 16);
            assert_eq!(
                get_dibits(
                    hdc,
                    hbm,
                    0,
                    2,
                    out_dib.as_mut_ptr().cast(),
                    bmi.as_mut_ptr().cast(),
                    0
                ),
                2
            );
            assert_eq!(out_dib, updated_px);
            assert_eq!(set_bitmap_bits(hbm, 16, src_px.as_ptr().cast()), 16);
            out_dib = src_px;
            assert_eq!(
                set_dibits_to_dev(
                    hdc,
                    10,
                    20,
                    2,
                    2,
                    0,
                    0,
                    0,
                    2,
                    out_dib.as_ptr().cast(),
                    bmi.as_ptr().cast(),
                    0
                ),
                2
            );
            assert_eq!(get_pixel(hdc, 10, 20), 0x0000_00FF);
            assert_eq!(get_pixel(hdc, 11, 20), 0x0000_FF00);
            assert_eq!(get_pixel(hdc, 10, 21), 0x00FF_0000);
            assert_eq!(get_pixel(hdc, 11, 21), 0x00FF_FFFF);
            assert_eq!(get_pixel(ptr::null_mut(), 0, 0), CLR_INVALID);
            assert!(st.delete_standalone_gdi_object(hbm));
        }

        // OpenGL / WGL pixel format stubs
        let pfd = PixelFormatDescriptor {
            n_size: size_of::<PixelFormatDescriptor>() as u16,
            n_version: 1,
            c_color_bits: 32,
            ..PixelFormatDescriptor::default()
        };
        unsafe {
            assert_eq!(choose_pf(ptr::null_mut(), &pfd), 0);
            assert_eq!(choose_pf(hdc, ptr::null()), 0);
            let pf_idx = choose_pf(hdc, &pfd);
            assert_eq!(pf_idx, WGL_PIXEL_FORMAT_INDEX);
            assert_eq!(set_pf(hdc, pf_idx, &pfd), 1);
            assert_eq!(st.dc_pixel_format(hdc), Some(WGL_PIXEL_FORMAT_INDEX));
            assert_eq!(set_pf(hdc, 0, &pfd), 0);
            assert_eq!(swap_bufs(hdc), 1);
            assert_eq!(swap_bufs(ptr::null_mut()), 0);
        }
    }

    #[test]
    fn ws2_getaddrinfo_freeaddrinfo_loopback_and_external_isolation() {
        let st = &default_os_ext().godot_msvcrt_gdi_final;
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-gfinal-ws2",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        st.standalone_winsock().wsa_startup(0x0202, &rec).unwrap();

        let gai_fn: abi_fn!(
            fn(*const u8, *const u8, *const AddrInfoA, *mut *mut AddrInfoA) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ws2_32.dll", "getaddrinfo").unwrap() as usize
            )
        };
        let free_fn: abi_fn!(fn(*mut AddrInfoA)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ws2_32.dll", "freeaddrinfo").unwrap() as usize,
            )
        };

        let hints = AddrInfoA {
            ai_flags: AI_CANONNAME,
            ai_family: AF_INET,
            ai_socktype: SOCK_STREAM,
            ai_protocol: IPPROTO_TCP,
            ai_addrlen: 0,
            ai_canonname: ptr::null_mut(),
            ai_addr: ptr::null_mut(),
            ai_next: ptr::null_mut(),
        };
        let mut res_ptr: *mut AddrInfoA = ptr::null_mut();
        unsafe {
            assert_eq!(
                gai_fn(
                    c"localhost".as_ptr().cast(),
                    c"8080".as_ptr().cast(),
                    &hints,
                    &mut res_ptr
                ),
                0
            );
            assert!(!res_ptr.is_null());
            let node = &*res_ptr;
            assert_eq!(node.ai_family, AF_INET);
            assert_eq!(node.ai_socktype, SOCK_STREAM);
            assert_eq!(node.ai_addrlen, 16);
            assert!(!node.ai_addr.is_null());
            let sa = std::slice::from_raw_parts(node.ai_addr, 16);
            assert_eq!(u16::from_le_bytes([sa[0], sa[1]]), AF_INET as u16);
            assert_eq!(u16::from_be_bytes([sa[2], sa[3]]), 8080);
            assert_eq!(&sa[4..8], &[127, 0, 0, 1]);
            assert_eq!(
                read_cstr_bounded(node.ai_canonname, 64).as_deref(),
                Some("localhost")
            );
            assert_eq!(st.active_addrinfo_count(), 1);
            free_fn(res_ptr);
            assert_eq!(st.active_addrinfo_count(), 0);
            free_fn(ptr::null_mut());

            // External host must be strictly blocked offline
            let mut ext_ptr: *mut AddrInfoA = ptr::null_mut();
            let err = gai_fn(
                c"example.com".as_ptr().cast(),
                c"443".as_ptr().cast(),
                &hints,
                &mut ext_ptr,
            );
            assert_ne!(err, 0);
            assert!(ext_ptr.is_null());
        }
        assert_eq!(st.standalone_winsock().wsa_cleanup(&rec), 0);
    }
}
