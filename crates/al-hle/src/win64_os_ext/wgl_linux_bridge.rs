//! Pure-Rust, zero-external-crate Linux `opengl32.dll` WGL-to-EGL bridge.
//!
//! Translates Win64 WGL context creation, extension queries, pixel format
//! negotiation, `wglGetProcAddress`, `gdi32.dll!SwapBuffers`, and OpenGL
//! 1.1-4.6 Core/Compat calls to Mesa/host `libEGL.so.1` + `libGL.so.1` via
//! runtime `dlopen`/`dlsym`.
//!
//! Calling convention safety:
//! - Guest Win64 code invokes exports and `wglGetProcAddress` pointers with
//!   the Microsoft x64 (`extern "win64"`) ABI (`rcx, rdx, r8, r9`, shared
//!   positional `xmm0..xmm3`, 32-byte shadow space, callee-saved
//!   `rdi/rsi/xmm6..xmm15`).
//! - Linux `libEGL.so.1` and `libGL.so.1` use the System V AMD64 (`extern "C"`)
//!   ABI (`rdi, rsi, rdx, rcx, r8, r9`, independent `xmm0..xmm7`).
//! - Never hand a raw host `dlsym` or `eglGetProcAddress` pointer to guest code.
//!   Every WGL export and every OpenGL function returned by `opengl32.dll` or
//!   `wglGetProcAddress` is routed through a statically typed Rust
//!   `extern "win64"` -> `extern "C"` trampoline (zero W^X mappings, zero raw
//!   assembly). `glDebugMessageCallback` uses a reverse `extern "C"` ->
//!   `extern "win64"` callback adapter.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use super::wgl_wsi_linux::WglWindowEvent;
use super::{
    default_os_ext, read_cstr_bounded, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

#[cfg(target_arch = "x86_64")]
macro_rules! wgl_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI WGL/GDI bridge entrypoint.
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Windows SDK / WGL specification.
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! wgl_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI WGL/GDI bridge entrypoint.
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Windows SDK / WGL specification.
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

const OPENGL32_DLL: &str = "opengl32.dll";
const GDI32_DLL: &str = "gdi32.dll";

const DEFAULT_PBUFFER_WIDTH: i32 = 1280;
const DEFAULT_PBUFFER_HEIGHT: i32 = 720;
/// Maximum WGL framebuffer/readback dimension in pixels.
pub const MAX_WGL_FB_DIM: i32 = 8192;
/// Maximum WGL RGBA readback buffer size in bytes (256 MiB).
pub const MAX_WGL_FB_BYTES: usize = 256 * 1024 * 1024;
/// Maximum pixel-format attributes queried in one `wglGetPixelFormatAttrib*ARB` call.
pub const MAX_PIXEL_FORMAT_ATTRIBS: u32 = 256;
const HGLRC_BASE: usize = 0x5747_4C01;
const MIN_VALID_HOST_FN: usize = 0x1000;
const MAX_PROC_NAME_LEN: usize = 256;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const ERROR_DC_NOT_FOUND: u32 = 1425;

// WGL ARB/EXT constants
const WGL_NUMBER_PIXEL_FORMATS_ARB: i32 = 0x2000;
const WGL_DRAW_TO_WINDOW_ARB: i32 = 0x2001;
const WGL_DRAW_TO_BITMAP_ARB: i32 = 0x2002;
const WGL_ACCELERATION_ARB: i32 = 0x2003;
const WGL_NEED_PALETTE_ARB: i32 = 0x2004;
const WGL_NEED_SYSTEM_PALETTE_ARB: i32 = 0x2005;
const WGL_SWAP_LAYER_BUFFERS_ARB: i32 = 0x2006;
const WGL_SWAP_METHOD_ARB: i32 = 0x2007;
const WGL_NUMBER_OVERLAYS_ARB: i32 = 0x2008;
const WGL_NUMBER_UNDERLAYS_ARB: i32 = 0x2009;
const WGL_TRANSPARENT_ARB: i32 = 0x200A;
const WGL_SHARE_DEPTH_ARB: i32 = 0x200C;
const WGL_SHARE_STENCIL_ARB: i32 = 0x200D;
const WGL_SHARE_ACCUM_ARB: i32 = 0x200E;
const WGL_SUPPORT_GDI_ARB: i32 = 0x200F;
const WGL_SUPPORT_OPENGL_ARB: i32 = 0x2010;
const WGL_DOUBLE_BUFFER_ARB: i32 = 0x2011;
const WGL_STEREO_ARB: i32 = 0x2012;
const WGL_PIXEL_TYPE_ARB: i32 = 0x2013;
const WGL_COLOR_BITS_ARB: i32 = 0x2014;
const WGL_RED_BITS_ARB: i32 = 0x2015;
const WGL_RED_SHIFT_ARB: i32 = 0x2016;
const WGL_GREEN_BITS_ARB: i32 = 0x2017;
const WGL_GREEN_SHIFT_ARB: i32 = 0x2018;
const WGL_BLUE_BITS_ARB: i32 = 0x2019;
const WGL_BLUE_SHIFT_ARB: i32 = 0x201A;
const WGL_ALPHA_BITS_ARB: i32 = 0x201B;
const WGL_ALPHA_SHIFT_ARB: i32 = 0x201C;
const WGL_ACCUM_BITS_ARB: i32 = 0x201D;
const WGL_ACCUM_RED_BITS_ARB: i32 = 0x201E;
const WGL_ACCUM_GREEN_BITS_ARB: i32 = 0x201F;
const WGL_ACCUM_BLUE_BITS_ARB: i32 = 0x2020;
const WGL_ACCUM_ALPHA_BITS_ARB: i32 = 0x2021;
const WGL_DEPTH_BITS_ARB: i32 = 0x2022;
const WGL_STENCIL_BITS_ARB: i32 = 0x2023;
const WGL_AUX_BUFFERS_ARB: i32 = 0x2024;
const WGL_FULL_ACCELERATION_ARB: i32 = 0x2027;
const WGL_SWAP_EXCHANGE_ARB: i32 = 0x2028;
const WGL_TYPE_RGBA_ARB: i32 = 0x202B;
const WGL_DRAW_TO_PBUFFER_ARB: i32 = 0x202D;
const WGL_MAX_PBUFFER_PIXELS_ARB: i32 = 0x202E;
const WGL_MAX_PBUFFER_WIDTH_ARB: i32 = 0x202F;
const WGL_MAX_PBUFFER_HEIGHT_ARB: i32 = 0x2030;
const WGL_SAMPLE_BUFFERS_ARB: i32 = 0x2041;
const WGL_SAMPLES_ARB: i32 = 0x2042;
const WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB: i32 = 0x20A9;

const WGL_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
const WGL_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
const WGL_CONTEXT_FLAGS_ARB: i32 = 0x2094;
const WGL_CONTEXT_DEBUG_BIT_ARB: i32 = 0x0001;
const WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB: i32 = 0x0002;
const WGL_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: i32 = 0x0001;
const WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB: i32 = 0x0002;

const WGL_EXTENSIONS_STR: &[u8] = b"WGL_ARB_extensions_string WGL_EXT_extensions_string \
WGL_ARB_pixel_format WGL_ARB_create_context WGL_ARB_create_context_profile \
WGL_ARB_create_context_robustness WGL_EXT_swap_control WGL_EXT_swap_control_tear \
WGL_ARB_multisample WGL_ARB_framebuffer_sRGB WGL_EXT_framebuffer_sRGB \
WGL_ARB_pbuffer WGL_ARB_make_current_read WGL_ARB_context_flush_control\0";

// OpenGL constants used internally
const GL_VENDOR: u32 = 0x1F00;
const GL_RENDERER: u32 = 0x1F01;
const GL_VERSION: u32 = 0x1F02;
#[cfg(any(test, target_os = "linux"))]
const GL_RGBA: u32 = 0x1908;
#[cfg(any(test, target_os = "linux"))]
const GL_UNSIGNED_BYTE: u32 = 0x1401;

// EGL constants
#[cfg(target_os = "linux")]
mod egl_consts {
    pub const EGL_FALSE: i32 = 0;
    pub const EGL_NONE: i32 = 0x3038;
    pub const EGL_RED_SIZE: i32 = 0x3024;
    pub const EGL_GREEN_SIZE: i32 = 0x3023;
    pub const EGL_BLUE_SIZE: i32 = 0x3022;
    pub const EGL_ALPHA_SIZE: i32 = 0x3021;
    pub const EGL_DEPTH_SIZE: i32 = 0x3025;
    pub const EGL_STENCIL_SIZE: i32 = 0x3026;
    pub const EGL_SURFACE_TYPE: i32 = 0x3033;
    pub const EGL_RENDERABLE_TYPE: i32 = 0x3040;
    pub const EGL_PBUFFER_BIT: i32 = 0x0001;
    pub const EGL_WINDOW_BIT: i32 = 0x0004;
    pub const EGL_OPENGL_BIT: i32 = 0x0008;
    pub const EGL_WIDTH: i32 = 0x3057;
    pub const EGL_HEIGHT: i32 = 0x3056;
    pub const EGL_VENDOR: i32 = 0x3053;
    pub const EGL_VERSION: i32 = 0x3054;
    pub const EGL_OPENGL_API: u32 = 0x30A2;
    pub const EGL_CONTEXT_MAJOR_VERSION: i32 = 0x3098;
    pub const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30FB;
    pub const EGL_CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
    pub const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: i32 = 0x0001;
    pub const EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT: i32 = 0x0002;
    pub const EGL_CONTEXT_OPENGL_DEBUG: i32 = 0x31B0;
    pub const EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE: i32 = 0x31B1;
}

thread_local! {
    static THREAD_CURRENT_HGLRC: Cell<usize> = const { Cell::new(0) };
    static THREAD_CURRENT_HDC: Cell<usize> = const { Cell::new(0) };
    #[cfg(target_os = "linux")]
    static THREAD_CURRENT_USE_SURFACELESS: Cell<bool> = const { Cell::new(false) };
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

fn set_last_error(code: u32) {
    THREAD_LAST_ERROR.with(|c| c.set(code));
}

#[allow(dead_code)]
fn last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

fn wgl_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("AL_WGL_TRACE").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes")
        )
    })
}

fn wgl_trace_capture_enabled() -> Option<std::path::PathBuf> {
    std::env::var_os("AL_WGL_CAPTURE_PATH")
        .or_else(|| std::env::var_os("AL_WGL_CAPTURE_PPM"))
        .map(std::path::PathBuf::from)
}

fn wgl_trace_capture_swap_index() -> u64 {
    std::env::var("AL_WGL_CAPTURE_SWAP")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(3)
}

fn is_valid_host_fn(addr: usize) -> bool {
    addr >= MIN_VALID_HOST_FN && addr != usize::MAX
}

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

// =========================================================================
// Linux runtime dlopen/dlsym EGL + GL backend (zero external crates)
// =========================================================================

#[cfg(target_os = "linux")]
mod linux_egl {
    use super::super::wgl_wsi_linux::imp::{
        NativeWindowHandle, NativeWsi, WaylandBackend, X11Backend,
    };
    use super::super::wgl_wsi_linux::{
        env_has_wayland, env_has_x11, env_prefers_headless, select_platform_order, EglPlatform,
        WglWindowEvent,
    };
    use super::egl_consts::*;
    use super::{is_valid_host_fn, DEFAULT_PBUFFER_HEIGHT, DEFAULT_PBUFFER_WIDTH};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::ptr;
    use std::sync::OnceLock;

    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type EglGetDisplayFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type EglGetPlatformDisplayFn =
        unsafe extern "C" fn(u32, *mut c_void, *const isize) -> *mut c_void;
    type EglInitializeFn = unsafe extern "C" fn(*mut c_void, *mut i32, *mut i32) -> i32;
    type EglBindApiFn = unsafe extern "C" fn(u32) -> i32;
    type EglQueryStringFn = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
    type EglChooseConfigFn =
        unsafe extern "C" fn(*mut c_void, *const i32, *mut *mut c_void, i32, *mut i32) -> i32;
    type EglCreatePbufferSurfaceFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const i32) -> *mut c_void;
    type EglCreateWindowSurfaceFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *const i32) -> *mut c_void;
    type EglDestroySurfaceFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    type EglCreateContextFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *const i32) -> *mut c_void;
    type EglDestroyContextFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    type EglMakeCurrentFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> i32;
    type EglSwapBuffersFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    type EglSwapIntervalFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
    type EglGetProcAddressFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type EglGetErrorFn = unsafe extern "C" fn() -> i32;

    pub struct EglBackend {
        libgl: usize,
        pub display: usize,
        pub pbuffer_config: usize,
        pub window_config: usize,
        pub platform: EglPlatform,
        pub egl_version: String,
        pub egl_vendor: String,
        pub used_surfaceless: bool,
        native_wsi: Option<NativeWsi>,
        egl_create_pbuffer_surface: EglCreatePbufferSurfaceFn,
        egl_create_window_surface: Option<EglCreateWindowSurfaceFn>,
        egl_destroy_surface: EglDestroySurfaceFn,
        egl_create_context: EglCreateContextFn,
        egl_destroy_context: EglDestroyContextFn,
        egl_bind_api: EglBindApiFn,
        egl_make_current: EglMakeCurrentFn,
        egl_swap_buffers: EglSwapBuffersFn,
        egl_swap_interval: Option<EglSwapIntervalFn>,
        egl_get_proc_address: EglGetProcAddressFn,
        egl_get_error: Option<EglGetErrorFn>,
        surfaceless_fallback: OnceLock<Option<Box<EglBackend>>>,
        egl_get_display: EglGetDisplayFn,
        egl_get_platform_display: Option<EglGetPlatformDisplayFn>,
        egl_initialize: EglInitializeFn,
        egl_query_string: EglQueryStringFn,
        egl_choose_config: EglChooseConfigFn,
    }

    // SAFETY: EGL handles are process-global opaque pointers synchronized by the caller / EGL spec.
    unsafe impl Send for EglBackend {}
    unsafe impl Sync for EglBackend {}

    unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        let p = unsafe { dlsym(handle, name.as_ptr()) };
        if !is_valid_host_fn(p as usize) {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }

    unsafe fn cstr_to_string(ptr: *const c_char) -> String {
        if ptr.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn resolve_platform_display_fn(
        egl_get_platform_display: Option<EglGetPlatformDisplayFn>,
        egl_get_proc_address: EglGetProcAddressFn,
    ) -> Option<EglGetPlatformDisplayFn> {
        egl_get_platform_display.or_else(|| {
            let p = unsafe { egl_get_proc_address(c"eglGetPlatformDisplayEXT".as_ptr()) };
            if is_valid_host_fn(p as usize) {
                Some(unsafe {
                    std::mem::transmute_copy::<*mut c_void, EglGetPlatformDisplayFn>(&p)
                })
            } else {
                None
            }
        })
    }

    fn choose_config_for_bits(
        egl_choose_config: EglChooseConfigFn,
        dpy: *mut c_void,
        surface_bits: i32,
    ) -> Option<*mut c_void> {
        let primary: [i32; 17] = [
            EGL_SURFACE_TYPE,
            surface_bits,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_BIT,
            EGL_RED_SIZE,
            8,
            EGL_GREEN_SIZE,
            8,
            EGL_BLUE_SIZE,
            8,
            EGL_ALPHA_SIZE,
            8,
            EGL_DEPTH_SIZE,
            24,
            EGL_STENCIL_SIZE,
            8,
            EGL_NONE,
        ];
        let fallback: [i32; 13] = [
            EGL_SURFACE_TYPE,
            surface_bits,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_BIT,
            EGL_RED_SIZE,
            8,
            EGL_GREEN_SIZE,
            8,
            EGL_BLUE_SIZE,
            8,
            EGL_ALPHA_SIZE,
            8,
            EGL_NONE,
        ];
        let mut config: *mut c_void = ptr::null_mut();
        let mut num_configs = 0i32;
        if unsafe { egl_choose_config(dpy, primary.as_ptr(), &mut config, 1, &mut num_configs) }
            != EGL_FALSE
            && num_configs > 0
            && !config.is_null()
        {
            return Some(config);
        }
        if unsafe { egl_choose_config(dpy, fallback.as_ptr(), &mut config, 1, &mut num_configs) }
            != EGL_FALSE
            && num_configs > 0
            && !config.is_null()
        {
            return Some(config);
        }
        None
    }

    fn try_open_platform(
        platform: EglPlatform,
        egl_get_display: EglGetDisplayFn,
        egl_get_platform_display: Option<EglGetPlatformDisplayFn>,
        egl_initialize: EglInitializeFn,
        egl_get_proc_address: EglGetProcAddressFn,
    ) -> Option<(*mut c_void, i32, i32, Option<NativeWsi>)> {
        let platform_fn =
            resolve_platform_display_fn(egl_get_platform_display, egl_get_proc_address);
        let (dpy, native_wsi) = match platform {
            EglPlatform::Wayland => {
                let wl = WaylandBackend::open()?;
                let native_dpy = wl.native_display_ptr();
                let dpy = if let Some(pf) = platform_fn {
                    unsafe { pf(platform.egl_enum(), native_dpy, ptr::null()) }
                } else {
                    unsafe { egl_get_display(native_dpy) }
                };
                (dpy, Some(NativeWsi::Wayland(wl)))
            }
            EglPlatform::X11 => {
                let x11 = X11Backend::open()?;
                let native_dpy = x11.native_display_ptr();
                let dpy = if let Some(pf) = platform_fn {
                    unsafe { pf(platform.egl_enum(), native_dpy, ptr::null()) }
                } else {
                    unsafe { egl_get_display(native_dpy) }
                };
                (dpy, Some(NativeWsi::X11(x11)))
            }
            EglPlatform::Surfaceless => {
                let dpy = if let Some(pf) = platform_fn {
                    unsafe { pf(platform.egl_enum(), ptr::null_mut(), ptr::null()) }
                } else {
                    unsafe { egl_get_display(ptr::null_mut()) }
                };
                (dpy, None)
            }
        };
        if dpy.is_null() {
            return None;
        }
        let mut major = 0i32;
        let mut minor = 0i32;
        if unsafe { egl_initialize(dpy, &mut major, &mut minor) } == EGL_FALSE {
            return None;
        }
        Some((dpy, major, minor, native_wsi))
    }

    impl EglBackend {
        pub fn get() -> Option<&'static Self> {
            static BACKEND: OnceLock<Option<EglBackend>> = OnceLock::new();
            BACKEND.get_or_init(Self::init).as_ref()
        }

        fn init() -> Option<Self> {
            let libegl = unsafe { dlopen(c"libEGL.so.1".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if libegl.is_null() {
                return None;
            }
            let mut libgl = unsafe { dlopen(c"libGL.so.1".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if libgl.is_null() {
                libgl = unsafe { dlopen(c"libOpenGL.so.0".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            }
            if libgl.is_null() {
                return None;
            }

            let egl_get_display: EglGetDisplayFn = unsafe { load_sym(libegl, c"eglGetDisplay")? };
            let egl_get_platform_display: Option<EglGetPlatformDisplayFn> =
                unsafe { load_sym(libegl, c"eglGetPlatformDisplay") };
            let egl_initialize: EglInitializeFn = unsafe { load_sym(libegl, c"eglInitialize")? };
            let egl_bind_api: EglBindApiFn = unsafe { load_sym(libegl, c"eglBindAPI")? };
            let egl_query_string: EglQueryStringFn =
                unsafe { load_sym(libegl, c"eglQueryString")? };
            let egl_choose_config: EglChooseConfigFn =
                unsafe { load_sym(libegl, c"eglChooseConfig")? };
            let egl_create_pbuffer_surface: EglCreatePbufferSurfaceFn =
                unsafe { load_sym(libegl, c"eglCreatePbufferSurface")? };
            let egl_create_window_surface: Option<EglCreateWindowSurfaceFn> =
                unsafe { load_sym(libegl, c"eglCreateWindowSurface") };
            let egl_destroy_surface: EglDestroySurfaceFn =
                unsafe { load_sym(libegl, c"eglDestroySurface")? };
            let egl_create_context: EglCreateContextFn =
                unsafe { load_sym(libegl, c"eglCreateContext")? };
            let egl_destroy_context: EglDestroyContextFn =
                unsafe { load_sym(libegl, c"eglDestroyContext")? };
            let egl_make_current: EglMakeCurrentFn =
                unsafe { load_sym(libegl, c"eglMakeCurrent")? };
            let egl_swap_buffers: EglSwapBuffersFn =
                unsafe { load_sym(libegl, c"eglSwapBuffers")? };
            let egl_swap_interval: Option<EglSwapIntervalFn> =
                unsafe { load_sym(libegl, c"eglSwapInterval") };
            let egl_get_proc_address: EglGetProcAddressFn =
                unsafe { load_sym(libegl, c"eglGetProcAddress")? };
            let egl_get_error: Option<EglGetErrorFn> = unsafe { load_sym(libegl, c"eglGetError") };

            let pref = std::env::var("AL_WGL_PLATFORM").ok();
            let order = select_platform_order(
                env_prefers_headless(),
                pref.as_deref(),
                env_has_wayland(),
                env_has_x11(),
            );

            let mut opened = None;
            for plat in order {
                if let Some((dpy, mj, mn, wsi)) = try_open_platform(
                    plat,
                    egl_get_display,
                    egl_get_platform_display,
                    egl_initialize,
                    egl_get_proc_address,
                ) {
                    opened = Some((plat, dpy, mj, mn, wsi));
                    break;
                }
            }
            let (platform, dpy, maj, min, native_wsi) = opened?;

            if unsafe { egl_bind_api(EGL_OPENGL_API) } == EGL_FALSE {
                return None;
            }

            let (window_config, pbuffer_config) = if native_wsi.is_some() {
                let both = choose_config_for_bits(
                    egl_choose_config,
                    dpy,
                    EGL_WINDOW_BIT | EGL_PBUFFER_BIT,
                );
                let win_cfg = both
                    .or_else(|| choose_config_for_bits(egl_choose_config, dpy, EGL_WINDOW_BIT))?;
                let pb_cfg = both
                    .or_else(|| choose_config_for_bits(egl_choose_config, dpy, EGL_PBUFFER_BIT))
                    .unwrap_or(win_cfg);
                (win_cfg, pb_cfg)
            } else {
                let pb_cfg = choose_config_for_bits(egl_choose_config, dpy, EGL_PBUFFER_BIT)?;
                (pb_cfg, pb_cfg)
            };

            let egl_vendor = unsafe { cstr_to_string(egl_query_string(dpy, EGL_VENDOR)) };
            let ver_raw = unsafe { cstr_to_string(egl_query_string(dpy, EGL_VERSION)) };
            let egl_version = if ver_raw.is_empty() {
                format!("{maj}.{min}")
            } else {
                ver_raw
            };
            let used_surfaceless = platform == EglPlatform::Surfaceless;

            Some(Self {
                libgl: libgl as usize,
                display: dpy as usize,
                pbuffer_config: pbuffer_config as usize,
                window_config: window_config as usize,
                platform,
                egl_version,
                egl_vendor,
                used_surfaceless,
                native_wsi,
                egl_create_pbuffer_surface,
                egl_create_window_surface,
                egl_destroy_surface,
                egl_create_context,
                egl_destroy_context,
                egl_bind_api,
                egl_make_current,
                egl_swap_buffers,
                egl_swap_interval,
                egl_get_proc_address,
                egl_get_error,
                surfaceless_fallback: OnceLock::new(),
                egl_get_display,
                egl_get_platform_display,
                egl_initialize,
                egl_query_string,
                egl_choose_config,
            })
        }

        pub fn backend_for(&self, use_surfaceless: bool) -> &Self {
            if !use_surfaceless || self.used_surfaceless {
                return self;
            }
            self.surfaceless_backend().unwrap_or(self)
        }

        pub fn surfaceless_backend(&self) -> Option<&Self> {
            if self.used_surfaceless {
                return Some(self);
            }
            self.surfaceless_fallback
                .get_or_init(|| self.init_surfaceless_fallback().map(Box::new))
                .as_deref()
        }

        fn init_surfaceless_fallback(&self) -> Option<Self> {
            let (dpy, maj, min, _wsi) = try_open_platform(
                EglPlatform::Surfaceless,
                self.egl_get_display,
                self.egl_get_platform_display,
                self.egl_initialize,
                self.egl_get_proc_address,
            )?;
            if unsafe { (self.egl_bind_api)(EGL_OPENGL_API) } == EGL_FALSE {
                return None;
            }
            let pb_cfg = choose_config_for_bits(self.egl_choose_config, dpy, EGL_PBUFFER_BIT)?;
            let egl_vendor = unsafe { cstr_to_string((self.egl_query_string)(dpy, EGL_VENDOR)) };
            let ver_raw = unsafe { cstr_to_string((self.egl_query_string)(dpy, EGL_VERSION)) };
            let egl_version = if ver_raw.is_empty() {
                format!("{maj}.{min}")
            } else {
                ver_raw
            };
            Some(Self {
                libgl: self.libgl,
                display: dpy as usize,
                pbuffer_config: pb_cfg as usize,
                window_config: pb_cfg as usize,
                platform: EglPlatform::Surfaceless,
                egl_version,
                egl_vendor,
                used_surfaceless: true,
                native_wsi: None,
                egl_create_pbuffer_surface: self.egl_create_pbuffer_surface,
                egl_create_window_surface: self.egl_create_window_surface,
                egl_destroy_surface: self.egl_destroy_surface,
                egl_create_context: self.egl_create_context,
                egl_destroy_context: self.egl_destroy_context,
                egl_bind_api: self.egl_bind_api,
                egl_make_current: self.egl_make_current,
                egl_swap_buffers: self.egl_swap_buffers,
                egl_swap_interval: self.egl_swap_interval,
                egl_get_proc_address: self.egl_get_proc_address,
                egl_get_error: self.egl_get_error,
                surfaceless_fallback: OnceLock::new(),
                egl_get_display: self.egl_get_display,
                egl_get_platform_display: self.egl_get_platform_display,
                egl_initialize: self.egl_initialize,
                egl_query_string: self.egl_query_string,
                egl_choose_config: self.egl_choose_config,
            })
        }

        pub fn resolve_gl_symbol(&self, name: &str) -> usize {
            let Ok(c_name) = CString::new(name) else {
                return 0;
            };
            let p1 = unsafe { (self.egl_get_proc_address)(c_name.as_ptr()) } as usize;
            if is_valid_host_fn(p1) {
                return p1;
            }
            let p2 = unsafe { dlsym(self.libgl as *mut c_void, c_name.as_ptr()) } as usize;
            if is_valid_host_fn(p2) {
                p2
            } else {
                0
            }
        }

        pub fn create_context_with_surface(
            &self,
            share_egl_ctx: usize,
            major: Option<i32>,
            minor: Option<i32>,
            profile_mask: Option<i32>,
            flags: i32,
            window_req: Option<(u64, &str, u32, u32)>,
        ) -> Option<(usize, usize, i32, i32, Option<NativeWindowHandle>)> {
            let mut native_win = None;
            let (surf, cfg, width, height) =
                if let (Some(wsi), Some(create_win_surf), Some((hwnd, title, w, h))) = (
                    self.native_wsi.as_ref(),
                    self.egl_create_window_surface,
                    window_req,
                ) {
                    if w >= 16 && h >= 16 {
                        if let Some(handle) = wsi.create_window(hwnd, title, w, h) {
                            let ws = unsafe {
                                create_win_surf(
                                    self.display as *mut c_void,
                                    self.window_config as *mut c_void,
                                    handle.egl_native_window_ptr(),
                                    ptr::null(),
                                )
                            };
                            if !ws.is_null() {
                                native_win = Some(handle);
                                (ws, self.window_config, w as i32, h as i32)
                            } else {
                                wsi.destroy_window(handle);
                                self.create_pbuffer_surface_fallback()?
                            }
                        } else {
                            self.create_pbuffer_surface_fallback()?
                        }
                    } else {
                        self.create_pbuffer_surface_fallback()?
                    }
                } else {
                    self.create_pbuffer_surface_fallback()?
                };

            // EGL's bound rendering API is per-thread (defaulting to OpenGL ES).
            let _ = unsafe { (self.egl_bind_api)(EGL_OPENGL_API) };

            let share = share_egl_ctx as *mut c_void;
            let mut candidates: Vec<Vec<i32>> = Vec::new();
            if let Some(maj) = major {
                let mut attrs = vec![
                    EGL_CONTEXT_MAJOR_VERSION,
                    maj,
                    EGL_CONTEXT_MINOR_VERSION,
                    minor.unwrap_or(0),
                ];
                if let Some(mask) = profile_mask {
                    let egl_mask = if (mask & super::WGL_CONTEXT_CORE_PROFILE_BIT_ARB) != 0 {
                        EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT
                    } else if (mask & super::WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB) != 0 {
                        EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT
                    } else {
                        0
                    };
                    if egl_mask != 0 && maj >= 3 {
                        attrs.push(EGL_CONTEXT_OPENGL_PROFILE_MASK);
                        attrs.push(egl_mask);
                    }
                }
                if (flags & super::WGL_CONTEXT_DEBUG_BIT_ARB) != 0 {
                    attrs.push(EGL_CONTEXT_OPENGL_DEBUG);
                    attrs.push(1);
                }
                if (flags & super::WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB) != 0 && maj >= 3 {
                    attrs.push(EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE);
                    attrs.push(1);
                }
                attrs.push(EGL_NONE);
                candidates.push(attrs);
            } else {
                candidates.push(vec![
                    EGL_CONTEXT_MAJOR_VERSION,
                    4,
                    EGL_CONTEXT_MINOR_VERSION,
                    5,
                    EGL_CONTEXT_OPENGL_PROFILE_MASK,
                    EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
                    EGL_NONE,
                ]);
                candidates.push(vec![
                    EGL_CONTEXT_MAJOR_VERSION,
                    3,
                    EGL_CONTEXT_MINOR_VERSION,
                    3,
                    EGL_CONTEXT_OPENGL_PROFILE_MASK,
                    EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
                    EGL_NONE,
                ]);
            }
            candidates.push(vec![EGL_NONE]);

            let mut ctx = ptr::null_mut();
            for attrs in &candidates {
                let c = unsafe {
                    (self.egl_create_context)(
                        self.display as *mut c_void,
                        cfg as *mut c_void,
                        share,
                        attrs.as_ptr(),
                    )
                };
                if !c.is_null() {
                    ctx = c;
                    break;
                }
            }
            if ctx.is_null() && !share.is_null() {
                for attrs in &candidates {
                    let c = unsafe {
                        (self.egl_create_context)(
                            self.display as *mut c_void,
                            cfg as *mut c_void,
                            ptr::null_mut(),
                            attrs.as_ptr(),
                        )
                    };
                    if !c.is_null() {
                        ctx = c;
                        break;
                    }
                }
            }

            if ctx.is_null() {
                let _ = unsafe { (self.egl_destroy_surface)(self.display as *mut c_void, surf) };
                if let (Some(wsi), Some(handle)) = (self.native_wsi.as_ref(), native_win) {
                    wsi.destroy_window(handle);
                }
                return None;
            }
            Some((ctx as usize, surf as usize, width, height, native_win))
        }

        fn create_pbuffer_surface_fallback(&self) -> Option<(*mut c_void, usize, i32, i32)> {
            let width = std::env::var("AL_WGL_WIDTH")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .filter(|&w| w > 0 && w <= 16384)
                .unwrap_or(DEFAULT_PBUFFER_WIDTH);
            let height = std::env::var("AL_WGL_HEIGHT")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .filter(|&h| h > 0 && h <= 16384)
                .unwrap_or(DEFAULT_PBUFFER_HEIGHT);
            let surf_attribs: [i32; 5] = [EGL_WIDTH, width, EGL_HEIGHT, height, EGL_NONE];
            let surf = unsafe {
                (self.egl_create_pbuffer_surface)(
                    self.display as *mut c_void,
                    self.pbuffer_config as *mut c_void,
                    surf_attribs.as_ptr(),
                )
            };
            if surf.is_null() {
                return None;
            }
            Some((surf, self.pbuffer_config, width, height))
        }

        fn create_pbuffer_surface_sized(&self, width: i32, height: i32) -> Option<usize> {
            let w = width.clamp(1, super::MAX_WGL_FB_DIM);
            let h = height.clamp(1, super::MAX_WGL_FB_DIM);
            let surf_attribs: [i32; 5] = [EGL_WIDTH, w, EGL_HEIGHT, h, EGL_NONE];
            let surf = unsafe {
                (self.egl_create_pbuffer_surface)(
                    self.display as *mut c_void,
                    self.pbuffer_config as *mut c_void,
                    surf_attribs.as_ptr(),
                )
            };
            if surf.is_null() {
                None
            } else {
                Some(surf as usize)
            }
        }

        /// Promotes a dummy pbuffer surface (created for a hidden 1x1 WGL probe window
        /// such as `glutin`/`wgpu`'s bootstrap context) to either a live native Wayland/X11
        /// window surface or an exact-sized pbuffer matching the target `HWND` dimensions.
        pub fn promote_surface_for_window(
            &self,
            egl_context: usize,
            hwnd: u64,
            title: &str,
            width: u32,
            height: u32,
        ) -> Option<(usize, i32, i32, Option<NativeWindowHandle>)> {
            let w = (width as i32).clamp(16, super::MAX_WGL_FB_DIM);
            let h = (height as i32).clamp(16, super::MAX_WGL_FB_DIM);
            if let (Some(wsi), Some(create_win_surf)) =
                (self.native_wsi.as_ref(), self.egl_create_window_surface)
            {
                if let Some(handle) = wsi.create_window(hwnd, title, w as u32, h as u32) {
                    let ws = unsafe {
                        create_win_surf(
                            self.display as *mut c_void,
                            self.window_config as *mut c_void,
                            handle.egl_native_window_ptr(),
                            ptr::null(),
                        )
                    };
                    if !ws.is_null() {
                        if self.make_current(ws as usize, egl_context) {
                            return Some((ws as usize, w, h, Some(handle)));
                        }
                        self.destroy_surface_and_native(ws as usize, Some(handle));
                    } else {
                        wsi.destroy_window(handle);
                    }
                }
            }
            let pb = self.create_pbuffer_surface_sized(w, h)?;
            if self.make_current(pb, egl_context) {
                Some((pb, w, h, None))
            } else {
                self.destroy_surface_and_native(pb, None);
                None
            }
        }

        pub fn resize_native_window(&self, handle: NativeWindowHandle, width: u32, height: u32) {
            if let Some(wsi) = self.native_wsi.as_ref() {
                wsi.resize_window(handle, width, height);
            }
        }

        pub fn set_native_window_title(&self, handle: NativeWindowHandle, title: &str) {
            if let Some(wsi) = self.native_wsi.as_ref() {
                wsi.set_title(handle, title);
            }
        }

        pub fn pump_events(&self, out: &mut Vec<WglWindowEvent>) {
            if let Some(wsi) = self.native_wsi.as_ref() {
                wsi.pump_events(out);
            }
        }

        pub fn make_current(&self, surface: usize, context: usize) -> bool {
            let _ = unsafe { (self.egl_bind_api)(EGL_OPENGL_API) };
            unsafe {
                (self.egl_make_current)(
                    self.display as *mut c_void,
                    surface as *mut c_void,
                    surface as *mut c_void,
                    context as *mut c_void,
                ) != EGL_FALSE
            }
        }

        pub fn swap_buffers(&self, surface: usize) -> bool {
            if surface == 0 {
                return false;
            }
            unsafe {
                (self.egl_swap_buffers)(self.display as *mut c_void, surface as *mut c_void)
                    != EGL_FALSE
            }
        }

        pub fn swap_interval(&self, interval: i32) -> bool {
            let Some(f) = self.egl_swap_interval else {
                return true;
            };
            unsafe { f(self.display as *mut c_void, interval) != EGL_FALSE }
        }

        pub fn destroy_surface_and_native(
            &self,
            surface: usize,
            native_win: Option<NativeWindowHandle>,
        ) {
            if surface != 0 {
                let _ = unsafe {
                    (self.egl_destroy_surface)(self.display as *mut c_void, surface as *mut c_void)
                };
            }
            if let (Some(wsi), Some(handle)) = (self.native_wsi.as_ref(), native_win) {
                wsi.destroy_window(handle);
            }
        }

        pub fn destroy_context_and_surface(
            &self,
            context: usize,
            surface: usize,
            native_win: Option<NativeWindowHandle>,
        ) {
            if context != 0 {
                let _ = unsafe {
                    (self.egl_destroy_context)(self.display as *mut c_void, context as *mut c_void)
                };
            }
            self.destroy_surface_and_native(surface, native_win);
        }

        #[allow(dead_code)]
        pub fn last_egl_error(&self) -> i32 {
            self.egl_get_error.map_or(0, |f| unsafe { f() })
        }
    }
}

fn resolve_host_gl_symbol(name: &str) -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Some(egl) = linux_egl::EglBackend::get() {
            return egl.resolve_gl_symbol(name);
        }
    }
    let _ = name;
    0
}

// =========================================================================
// State & diagnostics
// =========================================================================

#[derive(Debug, Clone)]
struct WindowMeta {
    title: String,
    width: u32,
    height: u32,
}

#[cfg(target_os = "linux")]
#[derive(Debug, Clone)]
struct WglContextRecord {
    egl_context: usize,
    egl_surface: usize,
    hwnd: u64,
    native_win: Option<linux_egl_native::NativeWindowHandle>,
    _hdc: usize,
    /// Actual allocated EGL surface width/height (always matches pbuffer or native window size).
    surface_w: i32,
    surface_h: i32,
    use_surfaceless_backend: bool,
    _major: i32,
    _minor: i32,
    _profile_mask: i32,
    share_group: usize,
    swap_interval: i32,
}

#[cfg(not(target_os = "linux"))]
#[derive(Debug, Clone)]
struct WglContextRecord {
    egl_context: usize,
    egl_surface: usize,
    hwnd: u64,
    _hdc: usize,
    surface_w: i32,
    surface_h: i32,
    use_surfaceless_backend: bool,
    _major: i32,
    _minor: i32,
    _profile_mask: i32,
    share_group: usize,
    swap_interval: i32,
}

#[cfg(target_os = "linux")]
use super::wgl_wsi_linux::imp as linux_egl_native;

/// Snapshot of WGL-to-EGL bridge runtime telemetry and active GL strings.
#[derive(Debug, Clone, Default)]
pub struct WglDiagnostics {
    pub egl_available: bool,
    pub used_surfaceless: bool,
    pub egl_platform: String,
    pub egl_vendor: String,
    pub egl_version: String,
    pub gl_vendor: String,
    pub gl_renderer: String,
    pub gl_version: String,
    pub contexts_created: u64,
    pub contexts_active: usize,
    pub swap_count: u64,
    pub resolved_gl_procs: usize,
    pub unresolved_gl_procs: Vec<String>,
}

/// Shared state for the Win64 WGL-to-EGL bridge.
const WGL_IDLE_WAIT_CLOSE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

#[derive(Debug)]
pub struct WglBridgeState {
    next_hglrc: AtomicUsize,
    contexts: Mutex<BTreeMap<usize, WglContextRecord>>,
    hdc_to_hglrc: Mutex<BTreeMap<usize, usize>>,
    dc_to_hwnd: Mutex<BTreeMap<usize, u64>>,
    windows: Mutex<BTreeMap<u64, WindowMeta>>,
    pending_window_events: Mutex<Vec<WglWindowEvent>>,
    resolved_procs: Mutex<BTreeSet<String>>,
    unresolved_procs: Mutex<BTreeSet<String>>,
    gl_strings: Mutex<(String, String, String)>,
    contexts_created: AtomicU64,
    swap_count: AtomicU64,
    session_swaps: AtomicU64,
    capture_path: Mutex<Option<std::path::PathBuf>>,
    capture_swap_target: AtomicU64,
    auto_close_after_swaps: AtomicU64,
    last_swap_hwnd: AtomicU64,
    last_swap_at: Mutex<Option<std::time::Instant>>,
    idle_close_sent: AtomicBool,
    last_captured: Mutex<Option<(u32, u32, u64)>>,
    last_captured_non_uniform: AtomicBool,
    recorder: RwLock<Option<std::sync::Arc<FlightRecorder>>>,
}

impl Default for WglBridgeState {
    fn default() -> Self {
        Self::new()
    }
}

impl WglBridgeState {
    /// Creates an empty WGL bridge state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_hglrc: AtomicUsize::new(HGLRC_BASE),
            contexts: Mutex::new(BTreeMap::new()),
            hdc_to_hglrc: Mutex::new(BTreeMap::new()),
            dc_to_hwnd: Mutex::new(BTreeMap::new()),
            windows: Mutex::new(BTreeMap::new()),
            pending_window_events: Mutex::new(Vec::new()),
            resolved_procs: Mutex::new(BTreeSet::new()),
            unresolved_procs: Mutex::new(BTreeSet::new()),
            gl_strings: Mutex::new((String::new(), String::new(), String::new())),
            contexts_created: AtomicU64::new(0),
            swap_count: AtomicU64::new(0),
            session_swaps: AtomicU64::new(0),
            capture_path: Mutex::new(None),
            capture_swap_target: AtomicU64::new(0),
            auto_close_after_swaps: AtomicU64::new(0),
            last_swap_hwnd: AtomicU64::new(0),
            last_swap_at: Mutex::new(None),
            idle_close_sent: AtomicBool::new(false),
            last_captured: Mutex::new(None),
            last_captured_non_uniform: AtomicBool::new(false),
            recorder: RwLock::new(None),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: std::sync::Arc<FlightRecorder>) {
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    fn record_call(&self, dll: &str, sym: &str, disposition: HleCallDisposition) {
        if let Some(rec) = self
            .recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disposition);
        }
    }

    fn capture_gl_strings_if_empty(&self) {
        let already = {
            let g = self
                .gl_strings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            !g.2.is_empty()
        };
        if already {
            return;
        }
        let get_str_addr = resolve_host_gl_symbol("glGetString");
        if !is_valid_host_fn(get_str_addr) {
            return;
        }
        let get_str: unsafe extern "C" fn(u32) -> *const c_char =
            unsafe { std::mem::transmute(get_str_addr) };
        let read = |en: u32| -> String {
            let p = unsafe { get_str(en) };
            if p.is_null() {
                String::new()
            } else {
                unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        let vendor = read(GL_VENDOR);
        let renderer = read(GL_RENDERER);
        let version = read(GL_VERSION);
        let mut g = self
            .gl_strings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.2.is_empty() && !version.is_empty() {
            if wgl_trace_enabled() {
                eprintln!(
                    "[wgl] GL_VENDOR=\"{vendor}\" GL_RENDERER=\"{renderer}\" GL_VERSION=\"{version}\""
                );
            }
            *g = (vendor, renderer, version);
        }
    }

    /// Returns a diagnostic snapshot of the bridge and live Mesa strings.
    #[must_use]
    pub fn diagnostics(&self) -> WglDiagnostics {
        let (gl_vendor, gl_renderer, gl_version) = self
            .gl_strings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let contexts_active = self
            .contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        let resolved_gl_procs = self
            .resolved_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        let unresolved_gl_procs = self
            .unresolved_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect();

        #[cfg(target_os = "linux")]
        let (egl_available, used_surfaceless, egl_platform, egl_vendor, egl_version) =
            if let Some(egl) = linux_egl::EglBackend::get() {
                (
                    true,
                    egl.used_surfaceless,
                    egl.platform.as_str().to_owned(),
                    egl.egl_vendor.clone(),
                    egl.egl_version.clone(),
                )
            } else {
                (false, false, String::new(), String::new(), String::new())
            };
        #[cfg(not(target_os = "linux"))]
        let (egl_available, used_surfaceless, egl_platform, egl_vendor, egl_version) =
            (false, false, String::new(), String::new(), String::new());

        WglDiagnostics {
            egl_available,
            used_surfaceless,
            egl_platform,
            egl_vendor,
            egl_version,
            gl_vendor,
            gl_renderer,
            gl_version,
            contexts_created: self.contexts_created.load(Ordering::Relaxed),
            contexts_active,
            swap_count: self.swap_count.load(Ordering::Relaxed),
            resolved_gl_procs,
            unresolved_gl_procs,
        }
    }
}

fn state() -> &'static WglBridgeState {
    &default_os_ext().wgl_linux_bridge
}

/// Returns a snapshot of current WGL-to-EGL bridge diagnostics.
#[must_use]
pub fn diagnostics_snapshot() -> WglDiagnostics {
    state().diagnostics()
}

/// Configures optional PNG capture and auto-close swap limits for the current WGL execution session.
pub fn configure_capture_and_auto_close(
    capture_path: Option<std::path::PathBuf>,
    max_swaps: Option<u64>,
) {
    let st = state();
    st.session_swaps.store(0, Ordering::Relaxed);
    st.last_swap_hwnd.store(0, Ordering::Relaxed);
    *st.last_swap_at
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    st.idle_close_sent.store(false, Ordering::Relaxed);
    *st.last_captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    st.last_captured_non_uniform.store(false, Ordering::Relaxed);
    let target = max_swaps.map_or(1, |n| n.max(1));
    let has_capture = capture_path.is_some();
    *st.capture_path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = capture_path;
    st.capture_swap_target
        .store(if has_capture { target } else { 0 }, Ordering::Relaxed);
    st.auto_close_after_swaps
        .store(max_swaps.map_or(0, |n| n.max(1)), Ordering::Relaxed);
    super::gdi_framebuffer::reset_session_capture();
}

/// Clears session WGL capture and auto-close configuration.
pub fn reset_capture_and_auto_close() {
    let st = state();
    *st.capture_path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    st.capture_swap_target.store(0, Ordering::Relaxed);
    st.auto_close_after_swaps.store(0, Ordering::Relaxed);
    st.last_swap_hwnd.store(0, Ordering::Relaxed);
    *st.last_swap_at
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    st.idle_close_sent.store(false, Ordering::Relaxed);
    *st.last_captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    st.last_captured_non_uniform.store(false, Ordering::Relaxed);
    st.session_swaps.store(0, Ordering::Relaxed);
    super::gdi_framebuffer::reset_session_capture();
}

/// Returns the current session capture path and finite frame auto-close limit.
#[must_use]
pub(super) fn session_capture_config() -> (Option<std::path::PathBuf>, u64) {
    let st = state();
    let path = st
        .capture_path
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let auto_close = st.auto_close_after_swaps.load(Ordering::Relaxed);
    (path, auto_close)
}

/// Posts `CloseRequested` for `hwnd` and forwards pending events to the active window runtime.
pub(super) fn request_window_close(hwnd: u64) {
    if hwnd == 0 {
        return;
    }
    let st = state();
    st.pending_window_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(WglWindowEvent::CloseRequested { hwnd });
    let ui = &super::default_os_ext().engine_ui;
    if let Some(wins) = ui.active_windows() {
        let rec = ui.active_recorder();
        let _ = forward_pending_wgl_events(&wins, &rec);
    }
}

#[must_use]
fn should_capture_before_swap(
    swaps: u64,
    env_cap_swap: Option<u64>,
    session_swaps: u64,
    session_target: u64,
    prev_capture_non_black: Option<u64>,
    prev_capture_non_uniform: bool,
) -> Option<bool> {
    if env_cap_swap == Some(swaps) {
        Some(false)
    } else if session_target > 0
        && (session_swaps == session_target
            || session_swaps == 1
            || prev_capture_non_black == Some(0)
            || (prev_capture_non_black.is_some() && !prev_capture_non_uniform))
    {
        Some(true)
    } else {
        None
    }
}

#[must_use]
fn should_close_idle_wait(
    auto_close: u64,
    session_swaps: u64,
    idle_close_sent: bool,
    has_pending_messages: bool,
    hwnd: u64,
    elapsed: Option<std::time::Duration>,
    timeout: std::time::Duration,
) -> bool {
    auto_close > 0
        && session_swaps > 0
        && session_swaps < auto_close
        && !idle_close_sent
        && !has_pending_messages
        && hwnd != 0
        && elapsed.is_some_and(|d| d >= timeout)
}

/// Posts `CloseRequested` for event-driven WGL windows that stay idle in
/// `WaitMessage()` after presenting at least one frame under a finite frame limit.
pub(super) fn maybe_close_idle_wait_message(has_pending_messages: bool) -> bool {
    let st = state();
    let auto_close = st.auto_close_after_swaps.load(Ordering::Relaxed);
    let session_swaps = st.session_swaps.load(Ordering::Relaxed);
    let sent = st.idle_close_sent.load(Ordering::Relaxed);
    let hwnd = st.last_swap_hwnd.load(Ordering::Relaxed);
    let elapsed = st
        .last_swap_at
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .map(|t| t.elapsed());
    if !should_close_idle_wait(
        auto_close,
        session_swaps,
        sent,
        has_pending_messages,
        hwnd,
        elapsed,
        WGL_IDLE_WAIT_CLOSE_TIMEOUT,
    ) {
        return false;
    }
    if st
        .idle_close_sent
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    st.pending_window_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(WglWindowEvent::CloseRequested { hwnd });
    #[cfg(target_os = "linux")]
    {
        let ui = &super::default_os_ext().engine_ui;
        if let Some(wins) = ui.active_windows() {
            let rec = ui.active_recorder();
            let _ = forward_pending_wgl_events(&wins, &rec);
        }
    }
    true
}

/// Returns `(width, height, non_black_pixels)` if a WGL session capture was written.
#[must_use]
pub fn last_captured_frame() -> Option<(u32, u32, u64)> {
    *state()
        .last_captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Records metadata for a newly created guest `HWND` so WGL can create a live
/// X11 or Wayland window surface when not running in headless mode.
pub fn notify_window_created(hwnd: u64, title: &str, width: u32, height: u32) {
    if hwnd == 0 {
        return;
    }
    state()
        .windows
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            hwnd,
            WindowMeta {
                title: title.to_owned(),
                width: width.max(1),
                height: height.max(1),
            },
        );
}

/// Records an `HDC -> HWND` association acquired via `GetDC` / `BeginPaint`.
pub fn register_dc_hwnd(hdc: usize, hwnd: u64) {
    if hdc == 0 || hwnd == 0 {
        return;
    }
    state()
        .dc_to_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hdc, hwnd);
}

/// Returns the guest `HWND` currently associated with `hdc`, if registered.
#[must_use]
pub fn hwnd_for_dc(hdc: usize) -> Option<u64> {
    if hdc == 0 {
        return None;
    }
    state()
        .dc_to_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hdc)
        .copied()
}

/// Removes an `HDC` mapping released via `ReleaseDC`.
pub fn release_dc(hdc: usize) {
    if hdc == 0 {
        return;
    }
    state()
        .dc_to_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hdc);
}

/// Updates the stored title and any live X11/Wayland WGL window title for `hwnd`.
pub fn notify_window_title(hwnd: u64, title: &str) {
    if hwnd == 0 {
        return;
    }
    let st = state();
    if let Some(meta) = st
        .windows
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&hwnd)
    {
        meta.title = title.to_owned();
    }
    #[cfg(target_os = "linux")]
    {
        let handles: Vec<linux_egl_native::NativeWindowHandle> = st
            .contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter(|r| r.hwnd == hwnd)
            .filter_map(|r| r.native_win)
            .collect();
        if let Some(egl) = linux_egl::EglBackend::get() {
            for h in handles {
                egl.set_native_window_title(h, title);
            }
        }
    }
}

/// Propagates a Win32 resize (`WM_SIZE`, `SetWindowPos`, `MoveWindow`) to any
/// live X11/Wayland EGL surface backing `hwnd`.
pub fn notify_window_resized(hwnd: u64, width: u32, height: u32) {
    if hwnd == 0 || width == 0 || height == 0 {
        return;
    }
    let width = width.min(MAX_WGL_FB_DIM as u32);
    let height = height.min(MAX_WGL_FB_DIM as u32);
    let st = state();
    if let Some(meta) = st
        .windows
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&hwnd)
    {
        meta.width = width;
        meta.height = height;
    }
    #[cfg(target_os = "linux")]
    let mut to_resize = Vec::new();
    {
        let mut ctxs = st
            .contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for rec in ctxs.values_mut() {
            if rec.hwnd == hwnd {
                // Only update readback/surface dimensions for live resizable native
                // windows. Fixed-size headless pbuffers keep their allocated bounds so
                // glReadPixels never reads past the pbuffer edge.
                #[cfg(target_os = "linux")]
                if let Some(nw) = rec.native_win {
                    rec.surface_w = width as i32;
                    rec.surface_h = height as i32;
                    to_resize.push(nw);
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    if !to_resize.is_empty() {
        if let Some(egl) = linux_egl::EglBackend::get() {
            for nw in to_resize {
                egl.resize_native_window(nw, width, height);
            }
        }
    }
}

/// Tears down any live X11/Wayland EGL surfaces bound to `hwnd` before the
/// guest window is destroyed.
pub fn notify_window_destroyed(hwnd: u64) {
    if hwnd == 0 {
        return;
    }
    let st = state();
    st.windows
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hwnd);
    st.dc_to_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|_, v| *v != hwnd);

    #[cfg(target_os = "linux")]
    let mut detached = Vec::new();
    {
        let mut ctxs = st
            .contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur = THREAD_CURRENT_HGLRC.with(Cell::get);
        for (hglrc, rec) in ctxs.iter_mut() {
            if rec.hwnd == hwnd {
                #[cfg(target_os = "linux")]
                if rec.native_win.is_some() {
                    if *hglrc == cur {
                        if let Some(egl) = linux_egl::EglBackend::get() {
                            let _ = egl.make_current(0, 0);
                        }
                        THREAD_CURRENT_HGLRC.with(|c| c.set(0));
                        THREAD_CURRENT_HDC.with(|c| c.set(0));
                    }
                    detached.push((rec.egl_surface, rec.native_win.take()));
                    rec.egl_surface = 0;
                }
                #[cfg(not(target_os = "linux"))]
                let _ = (hglrc, cur);
            }
        }
    }
    #[cfg(target_os = "linux")]
    if !detached.is_empty() {
        if let Some(egl) = linux_egl::EglBackend::get() {
            for (surf, nw) in detached {
                egl.destroy_surface_and_native(surf, nw);
            }
        }
    }
}

/// Drains resize and close events emitted by live X11/Wayland WGL windows.
#[must_use]
pub fn drain_window_events() -> Vec<WglWindowEvent> {
    let st = state();
    #[cfg(target_os = "linux")]
    if let Some(egl) = linux_egl::EglBackend::get() {
        if !egl.used_surfaceless {
            let mut polled = Vec::new();
            egl.pump_events(&mut polled);
            if !polled.is_empty() {
                st.pending_window_events
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .extend(polled);
            }
        }
    }
    std::mem::take(
        &mut *st
            .pending_window_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

/// Translates pending WGL host window events into Win32 `WM_SIZE` / `WM_CLOSE` messages.
pub fn forward_pending_wgl_events(
    windows: &crate::WindowRuntime,
    recorder: &FlightRecorder,
) -> usize {
    let events = drain_window_events();
    forward_wgl_events_into(events, windows, recorder)
}

/// Forwards an explicit batch of [`WglWindowEvent`] items into `windows`.
pub fn forward_wgl_events_into(
    events: impl IntoIterator<Item = WglWindowEvent>,
    windows: &crate::WindowRuntime,
    recorder: &FlightRecorder,
) -> usize {
    let mut forwarded = 0usize;
    for ev in events {
        match ev {
            WglWindowEvent::Resized {
                hwnd,
                width,
                height,
            } => {
                if width > 0
                    && height > 0
                    && windows.resize_window(hwnd, width, height, recorder).is_ok()
                {
                    forwarded += 1;
                }
            }
            WglWindowEvent::CloseRequested { hwnd } => {
                if windows.post_close_request(hwnd) {
                    forwarded += 1;
                }
            }
        }
    }
    forwarded
}

/// Reads back an RGBA8 rectangle from the currently bound OpenGL framebuffer.
#[must_use]
pub fn read_current_framebuffer_rgba(width: i32, height: i32) -> Option<Vec<u8>> {
    read_framebuffer_rgba_tight(width, height, false)
}

fn read_framebuffer_rgba_tight(
    width: i32,
    height: i32,
    force_default_fbo: bool,
) -> Option<Vec<u8>> {
    #[cfg(target_os = "linux")]
    {
        if width <= 0 || height <= 0 || width > MAX_WGL_FB_DIM || height > MAX_WGL_FB_DIM {
            return None;
        }
        if THREAD_CURRENT_HGLRC.with(Cell::get) == 0 {
            return None;
        }
        let rp_addr = resolve_host_gl_symbol("glReadPixels");
        if !is_valid_host_fn(rp_addr) {
            return None;
        }
        let read_pixels: unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, *mut c_void) =
            unsafe { std::mem::transmute(rp_addr) };
        let len = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if len > MAX_WGL_FB_BYTES {
            return None;
        }
        let mut buf = vec![0u8; len];
        let get_i_addr = resolve_host_gl_symbol("glGetIntegerv");
        let bind_fb_addr = resolve_host_gl_symbol("glBindFramebuffer");
        let bind_buf_addr = resolve_host_gl_symbol("glBindBuffer");
        let pixel_store_addr = resolve_host_gl_symbol("glPixelStorei");
        const GL_READ_FRAMEBUFFER: u32 = 0x8CA8;
        const GL_READ_FRAMEBUFFER_BINDING: u32 = 0x8CAA;
        const GL_PIXEL_PACK_BUFFER: u32 = 0x88EB;
        const GL_PIXEL_PACK_BUFFER_BINDING: u32 = 0x88ED;
        const GL_PACK_ALIGNMENT: u32 = 0x0D05;
        const GL_PACK_ROW_LENGTH: u32 = 0x0D02;
        const GL_PACK_SKIP_ROWS: u32 = 0x0D03;
        const GL_PACK_SKIP_PIXELS: u32 = 0x0D04;

        let mut prev_read_fb = 0i32;
        let mut prev_pack_buf = 0i32;
        let mut prev_align = 4i32;
        let mut prev_row_len = 0i32;
        let mut prev_skip_rows = 0i32;
        let mut prev_skip_pixels = 0i32;
        unsafe {
            if is_valid_host_fn(get_i_addr) {
                let get_i: extern "C" fn(u32, *mut i32) = std::mem::transmute(get_i_addr);
                if force_default_fbo {
                    get_i(GL_READ_FRAMEBUFFER_BINDING, &mut prev_read_fb);
                }
                get_i(GL_PIXEL_PACK_BUFFER_BINDING, &mut prev_pack_buf);
                get_i(GL_PACK_ALIGNMENT, &mut prev_align);
                get_i(GL_PACK_ROW_LENGTH, &mut prev_row_len);
                get_i(GL_PACK_SKIP_ROWS, &mut prev_skip_rows);
                get_i(GL_PACK_SKIP_PIXELS, &mut prev_skip_pixels);
            }
            if force_default_fbo && is_valid_host_fn(bind_fb_addr) && prev_read_fb != 0 {
                let bind_fb: extern "C" fn(u32, u32) = std::mem::transmute(bind_fb_addr);
                bind_fb(GL_READ_FRAMEBUFFER, 0);
            }
            if is_valid_host_fn(bind_buf_addr) && prev_pack_buf != 0 {
                let bind_buf: extern "C" fn(u32, u32) = std::mem::transmute(bind_buf_addr);
                bind_buf(GL_PIXEL_PACK_BUFFER, 0);
            }
            if is_valid_host_fn(pixel_store_addr) {
                let ps: extern "C" fn(u32, i32) = std::mem::transmute(pixel_store_addr);
                ps(GL_PACK_ALIGNMENT, 1);
                ps(GL_PACK_ROW_LENGTH, 0);
                ps(GL_PACK_SKIP_ROWS, 0);
                ps(GL_PACK_SKIP_PIXELS, 0);
            }
            read_pixels(
                0,
                0,
                width,
                height,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                buf.as_mut_ptr().cast(),
            );
            if is_valid_host_fn(pixel_store_addr) {
                let ps: extern "C" fn(u32, i32) = std::mem::transmute(pixel_store_addr);
                ps(GL_PACK_ALIGNMENT, prev_align.max(1));
                ps(GL_PACK_ROW_LENGTH, prev_row_len.max(0));
                ps(GL_PACK_SKIP_ROWS, prev_skip_rows.max(0));
                ps(GL_PACK_SKIP_PIXELS, prev_skip_pixels.max(0));
            }
            if is_valid_host_fn(bind_buf_addr) && prev_pack_buf != 0 {
                let bind_buf: extern "C" fn(u32, u32) = std::mem::transmute(bind_buf_addr);
                bind_buf(GL_PIXEL_PACK_BUFFER, prev_pack_buf as u32);
            }
            if force_default_fbo && is_valid_host_fn(bind_fb_addr) && prev_read_fb != 0 {
                let bind_fb: extern "C" fn(u32, u32) = std::mem::transmute(bind_fb_addr);
                bind_fb(GL_READ_FRAMEBUFFER, prev_read_fb as u32);
            }
        }
        Some(buf)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (width, height, force_default_fbo);
        None
    }
}

// =========================================================================
// Reverse callback adapter: glDebugMessageCallback (SysV -> Win64)
// =========================================================================

#[cfg(target_arch = "x86_64")]
type GuestDebugProc = unsafe extern "win64" fn(u32, u32, u32, u32, i32, *const u8, *mut c_void);
#[cfg(not(target_arch = "x86_64"))]
type GuestDebugProc = unsafe extern "system" fn(u32, u32, u32, u32, i32, *const u8, *mut c_void);

static GUEST_DEBUG_CB: AtomicUsize = AtomicUsize::new(0);
static GUEST_DEBUG_USER: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn host_debug_callback_adapter(
    source: u32,
    msg_type: u32,
    id: u32,
    severity: u32,
    length: i32,
    message: *const c_char,
    _host_user_param: *mut c_void,
) {
    let cb_addr = GUEST_DEBUG_CB.load(Ordering::Acquire);
    if cb_addr == 0 {
        return;
    }
    let user = GUEST_DEBUG_USER.load(Ordering::Acquire) as *mut c_void;
    let cb: GuestDebugProc = unsafe { std::mem::transmute(cb_addr) };
    unsafe {
        cb(
            source,
            msg_type,
            id,
            severity,
            length,
            message.cast::<u8>(),
            user,
        );
    }
}

fn install_debug_callback(sym_name: &str, cb: usize, user_param: usize) {
    let host_addr = resolve_host_gl_symbol(sym_name);
    if !is_valid_host_fn(host_addr) {
        return;
    }
    let host_fn: unsafe extern "C" fn(
        Option<unsafe extern "C" fn(u32, u32, u32, u32, i32, *const c_char, *mut c_void)>,
        *const c_void,
    ) = unsafe { std::mem::transmute(host_addr) };
    if cb == 0 {
        GUEST_DEBUG_CB.store(0, Ordering::Release);
        GUEST_DEBUG_USER.store(0, Ordering::Release);
        unsafe { host_fn(None, ptr::null()) };
    } else {
        GUEST_DEBUG_USER.store(user_param, Ordering::Release);
        GUEST_DEBUG_CB.store(cb, Ordering::Release);
        unsafe { host_fn(Some(host_debug_callback_adapter), ptr::null()) };
    }
}

wgl_abi_fn!(hle_gl_debug_message_callback(cb: *mut c_void, user_param: *mut c_void) -> () {
    install_debug_callback("glDebugMessageCallback", cb as usize, user_param as usize);
});
wgl_abi_fn!(hle_gl_debug_message_callback_arb(cb: *mut c_void, user_param: *mut c_void) -> () {
    install_debug_callback("glDebugMessageCallbackARB", cb as usize, user_param as usize);
});
wgl_abi_fn!(hle_gl_debug_message_callback_khr(cb: *mut c_void, user_param: *mut c_void) -> () {
    install_debug_callback("glDebugMessageCallbackKHR", cb as usize, user_param as usize);
});

// =========================================================================
// Core WGL context creation helpers & exports
// =========================================================================

fn create_context_internal(
    hdc: *mut c_void,
    share_hglrc: *mut c_void,
    major: Option<i32>,
    minor: Option<i32>,
    profile_mask: Option<i32>,
    flags: i32,
) -> *mut c_void {
    if hdc.is_null() {
        set_last_error(ERROR_DC_NOT_FOUND);
        return ptr::null_mut();
    }

    #[cfg(target_os = "linux")]
    {
        let st = state();
        let (share_egl_ctx, share_use_surfaceless) = if !share_hglrc.is_null() {
            st.contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&(share_hglrc as usize))
                .map_or((0, false), |r| (r.egl_context, r.use_surfaceless_backend))
        } else {
            (0, false)
        };
        let hwnd = st
            .dc_to_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(hdc as usize))
            .copied()
            .unwrap_or(0);
        let window_meta = if hwnd != 0 {
            st.windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&hwnd)
                .cloned()
        } else {
            None
        };
        let window_req = window_meta
            .as_ref()
            .map(|m| (hwnd, m.title.as_str(), m.width, m.height));
        let Some(egl_root) = linux_egl::EglBackend::get() else {
            set_last_error(ERROR_NOT_SUPPORTED);
            return ptr::null_mut();
        };
        let primary_attempt = if share_use_surfaceless {
            None
        } else {
            egl_root
                .create_context_with_surface(
                    share_egl_ctx,
                    major,
                    minor,
                    profile_mask,
                    flags,
                    window_req,
                )
                .map(|res| (res, false, egl_root))
        };
        let attempt = primary_attempt.or_else(|| {
            if egl_root.used_surfaceless && !share_use_surfaceless {
                return None;
            }
            let sf = egl_root.surfaceless_backend()?;
            let sf_share = if share_use_surfaceless {
                share_egl_ctx
            } else {
                0
            };
            sf.create_context_with_surface(sf_share, major, minor, profile_mask, flags, None)
                .map(|res| (res, true, sf))
        });
        let Some((
            (egl_context, egl_surface, width, height, native_win),
            use_surfaceless_backend,
            egl,
        )) = attempt
        else {
            set_last_error(ERROR_NOT_SUPPORTED);
            return ptr::null_mut();
        };
        let hglrc = st.next_hglrc.fetch_add(1, Ordering::Relaxed);
        let rec = WglContextRecord {
            egl_context,
            egl_surface,
            hwnd,
            native_win,
            _hdc: hdc as usize,
            surface_w: width,
            surface_h: height,
            use_surfaceless_backend,
            _major: major.unwrap_or(0),
            _minor: minor.unwrap_or(0),
            _profile_mask: profile_mask.unwrap_or(0),
            share_group: if share_hglrc.is_null() {
                hglrc
            } else {
                share_hglrc as usize
            },
            swap_interval: 1,
        };
        st.contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hglrc, rec);
        st.contexts_created.fetch_add(1, Ordering::Relaxed);
        if wgl_trace_enabled() {
            eprintln!(
                "[wgl] create_context hglrc=0x{hglrc:x} hdc=0x{:x} hwnd=0x{hwnd:x} plat={} egl_ver=\"{}\" surfaceless={} native_win={} ver={:?}.{:?} profile={:?} size={}x{}",
                hdc as usize,
                egl.platform.as_str(),
                egl.egl_version,
                egl.used_surfaceless,
                native_win.is_some(),
                major,
                minor,
                profile_mask,
                width,
                height
            );
        }
        set_last_error(ERROR_SUCCESS);
        hglrc as *mut c_void
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (share_hglrc, major, minor, profile_mask, flags);
        set_last_error(ERROR_NOT_SUPPORTED);
        ptr::null_mut()
    }
}

wgl_abi_fn!(pub hle_wgl_create_context(hdc: *mut c_void) -> *mut c_void {
    state().record_call(OPENGL32_DLL, "wglCreateContext", HleCallDisposition::Handled);
    create_context_internal(hdc, ptr::null_mut(), None, None, None, 0)
});

wgl_abi_fn!(pub hle_wgl_create_context_attribs_arb(
    hdc: *mut c_void,
    h_share_context: *mut c_void,
    attrib_list: *const i32,
) -> *mut c_void {
    state().record_call(
        OPENGL32_DLL,
        "wglCreateContextAttribsARB",
        HleCallDisposition::Handled,
    );
    let mut major: Option<i32> = None;
    let mut minor: Option<i32> = None;
    let mut profile_mask: Option<i32> = None;
    let mut flags: i32 = 0;

    if is_valid_guest_ptr(attrib_list) {
        let mut i = 0usize;
        while i < 64 {
            let key = unsafe { ptr::read_unaligned(attrib_list.add(i)) };
            if key == 0 {
                break;
            }
            let val = unsafe { ptr::read_unaligned(attrib_list.add(i + 1)) };
            match key {
                WGL_CONTEXT_MAJOR_VERSION_ARB => major = Some(val),
                WGL_CONTEXT_MINOR_VERSION_ARB => minor = Some(val),
                WGL_CONTEXT_PROFILE_MASK_ARB => profile_mask = Some(val),
                WGL_CONTEXT_FLAGS_ARB => flags = val,
                _ => {}
            }
            i += 2;
        }
    }

    create_context_internal(hdc, h_share_context, major, minor, profile_mask, flags)
});

wgl_abi_fn!(pub hle_wgl_delete_context(hglrc: *mut c_void) -> i32 {
    let st = state();
    st.record_call(OPENGL32_DLL, "wglDeleteContext", HleCallDisposition::Handled);
    if hglrc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let key = hglrc as usize;
    let removed = st
        .contexts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    let Some(rec) = removed else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if THREAD_CURRENT_HGLRC.with(Cell::get) == key {
        #[cfg(target_os = "linux")]
        if let Some(egl) = linux_egl::EglBackend::get() {
            let _ = egl
                .backend_for(rec.use_surfaceless_backend)
                .make_current(0, 0);
        }
        THREAD_CURRENT_HGLRC.with(|c| c.set(0));
        THREAD_CURRENT_HDC.with(|c| c.set(0));
        #[cfg(target_os = "linux")]
        THREAD_CURRENT_USE_SURFACELESS.with(|c| c.set(false));
    }
    st.hdc_to_hglrc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|_, v| *v != key);
    #[cfg(target_os = "linux")]
    if let Some(egl) = linux_egl::EglBackend::get() {
        egl.backend_for(rec.use_surfaceless_backend)
            .destroy_context_and_surface(rec.egl_context, rec.egl_surface, rec.native_win);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = rec;
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_make_current(hdc: *mut c_void, hglrc: *mut c_void) -> i32 {
    let st = state();
    st.record_call(OPENGL32_DLL, "wglMakeCurrent", HleCallDisposition::Handled);
    if hglrc.is_null() {
        #[cfg(target_os = "linux")]
        if let Some(egl) = linux_egl::EglBackend::get() {
            let use_sf = THREAD_CURRENT_USE_SURFACELESS.with(Cell::get);
            let _ = egl.backend_for(use_sf).make_current(0, 0);
        }
        THREAD_CURRENT_HGLRC.with(|c| c.set(0));
        THREAD_CURRENT_HDC.with(|c| c.set(0));
        #[cfg(target_os = "linux")]
        THREAD_CURRENT_USE_SURFACELESS.with(|c| c.set(false));
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let key = hglrc as usize;
    let rec = st
        .contexts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .cloned();
    let Some(rec) = rec else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    #[cfg(target_os = "linux")]
    {
        let Some(egl) = linux_egl::EglBackend::get() else {
            set_last_error(ERROR_NOT_SUPPORTED);
            return 0;
        };
        let active_egl = egl.backend_for(rec.use_surfaceless_backend);
        let mut cur_surface = rec.egl_surface;
        let mut promoted = false;
        if rec.native_win.is_none() {
            let target_hwnd = st
                .dc_to_hwnd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&(hdc as usize))
                .copied()
                .unwrap_or(0);
            if target_hwnd != 0 {
                let target_meta = st
                    .windows
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&target_hwnd)
                    .cloned();
                if let Some(meta) = target_meta {
                    let needs_promote = meta.width >= 16
                        && meta.height >= 16
                        && (target_hwnd != rec.hwnd
                            || meta.width as i32 != rec.surface_w
                            || meta.height as i32 != rec.surface_h);
                    if needs_promote {
                        if let Some((new_surf, new_w, new_h, new_nw)) = active_egl
                            .promote_surface_for_window(
                                rec.egl_context,
                                target_hwnd,
                                &meta.title,
                                meta.width,
                                meta.height,
                            )
                        {
                            let old_surf = cur_surface;
                            cur_surface = new_surf;
                            promoted = true;
                            {
                                let mut ctxs = st
                                    .contexts
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if let Some(entry) = ctxs.get_mut(&key) {
                                    entry.hwnd = target_hwnd;
                                    entry.egl_surface = new_surf;
                                    entry.surface_w = new_w;
                                    entry.surface_h = new_h;
                                    entry.native_win = new_nw;
                                }
                            }
                            if old_surf != 0 && old_surf != new_surf {
                                active_egl.destroy_surface_and_native(old_surf, None);
                            }
                            if wgl_trace_enabled() {
                                eprintln!(
                                    "[wgl] make_current promoted hglrc=0x{key:x} to hwnd=0x{target_hwnd:x} native_win={} size={new_w}x{new_h}",
                                    new_nw.is_some()
                                );
                            }
                        }
                    }
                }
            }
        }
        if !promoted && !active_egl.make_current(cur_surface, rec.egl_context) {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = rec;

    THREAD_CURRENT_HGLRC.with(|c| c.set(key));
    THREAD_CURRENT_HDC.with(|c| c.set(hdc as usize));
    #[cfg(target_os = "linux")]
    THREAD_CURRENT_USE_SURFACELESS.with(|c| c.set(rec.use_surfaceless_backend));
    st.hdc_to_hglrc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hdc as usize, key);
    st.capture_gl_strings_if_empty();
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_make_context_current_arb(
    h_draw_dc: *mut c_void,
    _h_read_dc: *mut c_void,
    hglrc: *mut c_void,
) -> i32 {
    unsafe { hle_wgl_make_current(h_draw_dc, hglrc) }
});

wgl_abi_fn!(pub hle_wgl_get_current_context() -> *mut c_void {
    state().record_call(
        OPENGL32_DLL,
        "wglGetCurrentContext",
        HleCallDisposition::Handled,
    );
    set_last_error(ERROR_SUCCESS);
    THREAD_CURRENT_HGLRC.with(Cell::get) as *mut c_void
});

wgl_abi_fn!(pub hle_wgl_get_current_dc() -> *mut c_void {
    state().record_call(OPENGL32_DLL, "wglGetCurrentDC", HleCallDisposition::Handled);
    set_last_error(ERROR_SUCCESS);
    THREAD_CURRENT_HDC.with(Cell::get) as *mut c_void
});

wgl_abi_fn!(pub hle_wgl_get_current_read_dc_arb() -> *mut c_void {
    state().record_call(
        OPENGL32_DLL,
        "wglGetCurrentReadDCARB",
        HleCallDisposition::Handled,
    );
    set_last_error(ERROR_SUCCESS);
    THREAD_CURRENT_HDC.with(Cell::get) as *mut c_void
});

wgl_abi_fn!(pub hle_wgl_share_lists(hglrc1: *mut c_void, hglrc2: *mut c_void) -> i32 {
    let st = state();
    st.record_call(OPENGL32_DLL, "wglShareLists", HleCallDisposition::Handled);
    if hglrc1.is_null() || hglrc2.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let mut map = st
        .contexts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(group) = map.get(&(hglrc1 as usize)).map(|r| r.share_group) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Some(c2) = map.get_mut(&(hglrc2 as usize)) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    c2.share_group = group;
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_copy_context(
    hglrc_src: *mut c_void,
    hglrc_dst: *mut c_void,
    _mask: u32,
) -> i32 {
    state().record_call(OPENGL32_DLL, "wglCopyContext", HleCallDisposition::Stubbed);
    if hglrc_src.is_null() || hglrc_dst.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_create_layer_context(hdc: *mut c_void, _i_layer_plane: i32) -> *mut c_void {
    state().record_call(
        OPENGL32_DLL,
        "wglCreateLayerContext",
        HleCallDisposition::Handled,
    );
    unsafe { hle_wgl_create_context(hdc) }
});

wgl_abi_fn!(pub hle_wgl_swap_layer_buffers(hdc: *mut c_void, _fu_planes: u32) -> i32 {
    state().record_call(
        OPENGL32_DLL,
        "wglSwapLayerBuffers",
        HleCallDisposition::Handled,
    );
    unsafe { hle_gdi32_swap_buffers(hdc) }
});

wgl_abi_fn!(pub hle_wgl_describe_layer_plane(
    _hdc: *mut c_void,
    _i_pixel_format: i32,
    _i_layer_plane: i32,
    _n_bytes: u32,
    _plpd: *mut c_void,
) -> i32 {
    state().record_call(
        OPENGL32_DLL,
        "wglDescribeLayerPlane",
        HleCallDisposition::Stubbed,
    );
    0
});

wgl_abi_fn!(pub hle_wgl_get_layer_palette_entries(
    _hdc: *mut c_void,
    _i_layer_plane: i32,
    _i_start: i32,
    _c_entries: i32,
    _pcr: *mut u32,
) -> i32 {
    0
});

wgl_abi_fn!(pub hle_wgl_set_layer_palette_entries(
    _hdc: *mut c_void,
    _i_layer_plane: i32,
    _i_start: i32,
    _c_entries: i32,
    _pcr: *const u32,
) -> i32 {
    0
});

wgl_abi_fn!(pub hle_wgl_realize_layer_palette(
    _hdc: *mut c_void,
    _i_layer_plane: i32,
    _b_realize: i32,
) -> i32 {
    0
});

wgl_abi_fn!(pub hle_wgl_use_font_bitmaps_a(
    _hdc: *mut c_void,
    _first: u32,
    _count: u32,
    _list_base: u32,
) -> i32 {
    1
});

wgl_abi_fn!(pub hle_wgl_use_font_bitmaps_w(
    _hdc: *mut c_void,
    _first: u32,
    _count: u32,
    _list_base: u32,
) -> i32 {
    1
});

wgl_abi_fn!(pub hle_wgl_use_font_outlines_a(
    _hdc: *mut c_void,
    _first: u32,
    _count: u32,
    _list_base: u32,
    _deviation: f32,
    _extrusion: f32,
    _format: i32,
    _lpgmf: *mut c_void,
) -> i32 {
    0
});

wgl_abi_fn!(pub hle_wgl_use_font_outlines_w(
    _hdc: *mut c_void,
    _first: u32,
    _count: u32,
    _list_base: u32,
    _deviation: f32,
    _extrusion: f32,
    _format: i32,
    _lpgmf: *mut c_void,
) -> i32 {
    0
});

// =========================================================================
// WGL ARB / EXT extension functions
// =========================================================================

wgl_abi_fn!(pub hle_wgl_get_extensions_string_arb(_hdc: *mut c_void) -> *const u8 {
    state().record_call(
        OPENGL32_DLL,
        "wglGetExtensionsStringARB",
        HleCallDisposition::Handled,
    );
    set_last_error(ERROR_SUCCESS);
    WGL_EXTENSIONS_STR.as_ptr()
});

wgl_abi_fn!(pub hle_wgl_get_extensions_string_ext() -> *const u8 {
    state().record_call(
        OPENGL32_DLL,
        "wglGetExtensionsStringEXT",
        HleCallDisposition::Handled,
    );
    set_last_error(ERROR_SUCCESS);
    WGL_EXTENSIONS_STR.as_ptr()
});

fn query_pixel_format_attrib(attr: i32) -> i32 {
    match attr {
        WGL_NUMBER_PIXEL_FORMATS_ARB => 1,
        WGL_DRAW_TO_WINDOW_ARB | WGL_DRAW_TO_PBUFFER_ARB => 1,
        WGL_DRAW_TO_BITMAP_ARB | WGL_SUPPORT_GDI_ARB => 0,
        WGL_ACCELERATION_ARB => WGL_FULL_ACCELERATION_ARB,
        WGL_NEED_PALETTE_ARB | WGL_NEED_SYSTEM_PALETTE_ARB => 0,
        WGL_SWAP_LAYER_BUFFERS_ARB => 0,
        WGL_SWAP_METHOD_ARB => WGL_SWAP_EXCHANGE_ARB,
        WGL_NUMBER_OVERLAYS_ARB | WGL_NUMBER_UNDERLAYS_ARB | WGL_TRANSPARENT_ARB => 0,
        WGL_SHARE_DEPTH_ARB | WGL_SHARE_STENCIL_ARB | WGL_SHARE_ACCUM_ARB => 1,
        WGL_SUPPORT_OPENGL_ARB | WGL_DOUBLE_BUFFER_ARB => 1,
        WGL_STEREO_ARB => 0,
        WGL_PIXEL_TYPE_ARB => WGL_TYPE_RGBA_ARB,
        WGL_COLOR_BITS_ARB => 32,
        WGL_RED_BITS_ARB | WGL_GREEN_BITS_ARB | WGL_BLUE_BITS_ARB | WGL_ALPHA_BITS_ARB => 8,
        WGL_RED_SHIFT_ARB => 0,
        WGL_GREEN_SHIFT_ARB => 8,
        WGL_BLUE_SHIFT_ARB => 16,
        WGL_ALPHA_SHIFT_ARB => 24,
        WGL_ACCUM_BITS_ARB
        | WGL_ACCUM_RED_BITS_ARB
        | WGL_ACCUM_GREEN_BITS_ARB
        | WGL_ACCUM_BLUE_BITS_ARB
        | WGL_ACCUM_ALPHA_BITS_ARB => 0,
        WGL_DEPTH_BITS_ARB => 24,
        WGL_STENCIL_BITS_ARB => 8,
        WGL_AUX_BUFFERS_ARB => 0,
        WGL_MAX_PBUFFER_PIXELS_ARB => 16384 * 16384,
        WGL_MAX_PBUFFER_WIDTH_ARB | WGL_MAX_PBUFFER_HEIGHT_ARB => 16384,
        WGL_SAMPLE_BUFFERS_ARB | WGL_SAMPLES_ARB => 0,
        WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB => 1,
        _ => 0,
    }
}

wgl_abi_fn!(pub hle_wgl_choose_pixel_format_arb(
    hdc: *mut c_void,
    _pi_attrib_i_list: *const i32,
    _pf_attrib_f_list: *const f32,
    n_max_formats: u32,
    pi_formats: *mut i32,
    n_num_formats: *mut u32,
) -> i32 {
    state().record_call(
        OPENGL32_DLL,
        "wglChoosePixelFormatARB",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if n_max_formats == 0 || !is_valid_guest_mut_ptr(pi_formats) || !is_valid_guest_mut_ptr(n_num_formats) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        ptr::write_unaligned(pi_formats, 1);
        ptr::write_unaligned(n_num_formats, 1);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_get_pixel_format_attribiv_arb(
    hdc: *mut c_void,
    i_pixel_format: i32,
    _i_layer_plane: i32,
    n_attributes: u32,
    pi_attributes: *const i32,
    pi_values: *mut i32,
) -> i32 {
    state().record_call(
        OPENGL32_DLL,
        "wglGetPixelFormatAttribivARB",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if n_attributes == 0 {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if n_attributes > MAX_PIXEL_FORMAT_ATTRIBS
        || !is_valid_guest_ptr(pi_attributes)
        || !is_valid_guest_mut_ptr(pi_values)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if i_pixel_format != 1 {
        // WGL_NUMBER_PIXEL_FORMATS_ARB may be queried with format 0.
        let first_attr = unsafe { ptr::read_unaligned(pi_attributes) };
        if i_pixel_format == 0 && first_attr == WGL_NUMBER_PIXEL_FORMATS_ARB {
            unsafe { ptr::write_unaligned(pi_values, 1) };
            set_last_error(ERROR_SUCCESS);
            return 1;
        }
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    for i in 0..(n_attributes as usize) {
        let attr = unsafe { ptr::read_unaligned(pi_attributes.add(i)) };
        let val = query_pixel_format_attrib(attr);
        unsafe { ptr::write_unaligned(pi_values.add(i), val) };
    }
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_get_pixel_format_attribfv_arb(
    hdc: *mut c_void,
    i_pixel_format: i32,
    _i_layer_plane: i32,
    n_attributes: u32,
    pi_attributes: *const i32,
    pf_values: *mut f32,
) -> i32 {
    state().record_call(
        OPENGL32_DLL,
        "wglGetPixelFormatAttribfvARB",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if n_attributes == 0 {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if i_pixel_format != 1
        || n_attributes > MAX_PIXEL_FORMAT_ATTRIBS
        || !is_valid_guest_ptr(pi_attributes)
        || !is_valid_guest_mut_ptr(pf_values)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    for i in 0..(n_attributes as usize) {
        let attr = unsafe { ptr::read_unaligned(pi_attributes.add(i)) };
        let val = query_pixel_format_attrib(attr) as f32;
        unsafe { ptr::write_unaligned(pf_values.add(i), val) };
    }
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_swap_interval_ext(interval: i32) -> i32 {
    let st = state();
    st.record_call(OPENGL32_DLL, "wglSwapIntervalEXT", HleCallDisposition::Handled);
    let cur = THREAD_CURRENT_HGLRC.with(Cell::get);
    if cur != 0 {
        let use_sf = {
            #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
            let mut flag = false;
            if let Some(rec) = st
                .contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(&cur)
            {
                rec.swap_interval = interval;
                #[cfg(target_os = "linux")]
                {
                    flag = rec.use_surfaceless_backend;
                }
            }
            flag
        };
        #[cfg(not(target_os = "linux"))]
        let _ = use_sf;
        #[cfg(target_os = "linux")]
        if let Some(egl) = linux_egl::EglBackend::get() {
            let _ = egl.backend_for(use_sf).swap_interval(interval.max(0));
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

wgl_abi_fn!(pub hle_wgl_get_swap_interval_ext() -> i32 {
    let st = state();
    st.record_call(
        OPENGL32_DLL,
        "wglGetSwapIntervalEXT",
        HleCallDisposition::Handled,
    );
    let cur = THREAD_CURRENT_HGLRC.with(Cell::get);
    let interval = if cur != 0 {
        st.contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&cur)
            .map_or(1, |r| r.swap_interval)
    } else {
        1
    };
    set_last_error(ERROR_SUCCESS);
    interval
});

wgl_abi_fn!(pub hle_gdi32_swap_buffers(hdc: *mut c_void) -> i32 {
    let st = state();
    st.record_call(GDI32_DLL, "SwapBuffers", HleCallDisposition::Handled);
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let cur = THREAD_CURRENT_HGLRC.with(Cell::get);
    let target_hglrc = if cur != 0 {
        Some(cur)
    } else {
        st.hdc_to_hglrc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(hdc as usize))
            .copied()
    };
    if let Some(hglrc) = target_hglrc {
        let (target, ctx_hwnd, dims) = st
            .contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hglrc)
            .map_or((None, 0, None), |r| {
                (
                    Some((r.egl_surface, r.use_surfaceless_backend)),
                    r.hwnd,
                    Some((r.surface_w, r.surface_h)),
                )
            });
        let hwnd = if ctx_hwnd != 0 {
            ctx_hwnd
        } else {
            st.dc_to_hwnd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&(hdc as usize))
                .copied()
                .unwrap_or(0)
        };
        let swaps = st.swap_count.fetch_add(1, Ordering::Relaxed) + 1;
        let session_swaps = st.session_swaps.fetch_add(1, Ordering::Relaxed) + 1;
        let env_cap_path = wgl_trace_capture_enabled();
        let env_cap_swap = env_cap_path.as_ref().map(|_| wgl_trace_capture_swap_index());
        let session_target = st.capture_swap_target.load(Ordering::Relaxed);
        let prev_non_black = st
            .last_captured
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map(|(_, _, nb)| nb);
        let prev_non_uniform = st.last_captured_non_uniform.load(Ordering::Relaxed);
        // Read back the rendered back buffer before eglSwapBuffers rotates it away.
        // If early swaps are empty or a single solid clear color, retry on subsequent
        // swaps until a non-uniform UI frame or the target swap index is reached.
        let cap_info = match should_capture_before_swap(
            swaps,
            env_cap_swap,
            session_swaps,
            session_target,
            prev_non_black,
            prev_non_uniform,
        ) {
            Some(false) => env_cap_path.map(|p| (p, false)),
            Some(true) => st
                .capture_path
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .map(|p| (p, true)),
            None => None,
        };
        if let Some((cap_path, is_session_cap)) = cap_info {
            if let Some((w, h)) = dims {
                if let Some(rgba) = read_framebuffer_rgba_tight(w, h, true) {
                    let non_zero = rgba.iter().any(|&b| b != 0);
                    let mut non_uniform = false;
                    if rgba.len() >= 4 {
                        let first = &rgba[0..4];
                        non_uniform = rgba.chunks_exact(4).any(|px| px != first);
                    }
                    let (wu, hu) = (w as usize, h as usize);
                    if let Some(pixel_count) = wu.checked_mul(hu) {
                        if let Some(expected_rgba) = pixel_count.checked_mul(4) {
                            if rgba.len() >= expected_rgba {
                                let mut xrgb = Vec::with_capacity(pixel_count);
                                let mut non_black = 0u64;
                                for y in (0..hu).rev() {
                                    let row = &rgba[y * wu * 4..(y + 1) * wu * 4];
                                    for px in row.chunks_exact(4) {
                                        let val = (u32::from(px[0]) << 16)
                                            | (u32::from(px[1]) << 8)
                                            | u32::from(px[2]);
                                        if val != 0 {
                                            non_black += 1;
                                        }
                                        xrgb.push(val);
                                    }
                                }
                                let res = super::gdi_framebuffer::write_capture_atomic(
                                    &cap_path, w as u32, h as u32, &xrgb,
                                );
                                if is_session_cap && res.is_ok() {
                                    *st.last_captured
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                                        Some((w as u32, h as u32, non_black));
                                    st.last_captured_non_uniform
                                        .store(non_uniform, Ordering::Relaxed);
                                }
                                if wgl_trace_enabled() {
                                    match res {
                                        Ok(()) => eprintln!(
                                            "[wgl] captured frame #{swaps} {w}x{h} non_zero={non_zero} non_uniform={non_uniform} -> {}",
                                            cap_path.display()
                                        ),
                                        Err(err) => eprintln!(
                                            "[wgl] capture failed ({}): {err}",
                                            cap_path.display()
                                        ),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        #[cfg(target_os = "linux")]
        if let Some((surf, use_sf)) = target {
            if surf != 0 {
                if let Some(egl) = linux_egl::EglBackend::get() {
                    let active_egl = egl.backend_for(use_sf);
                    let _ = active_egl.swap_buffers(surf);
                    if !active_egl.used_surfaceless {
                        let mut polled = Vec::new();
                        active_egl.pump_events(&mut polled);
                        if !polled.is_empty() {
                            st.pending_window_events
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .extend(polled);
                            let ui = &super::default_os_ext().engine_ui;
                            if let Some(wins) = ui.active_windows() {
                                let rec = ui.active_recorder();
                                let _ = forward_pending_wgl_events(&wins, &rec);
                            }
                        }
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = target;
        if hwnd != 0 {
            st.last_swap_hwnd.store(hwnd, Ordering::Relaxed);
        }
        *st.last_swap_at
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::time::Instant::now());
        if wgl_trace_enabled() && (swaps <= 5 || swaps % 60 == 0) {
            let resolved = st
                .resolved_procs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len();
            let unresolved: Vec<String> = st
                .unresolved_procs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .cloned()
                .collect();
            eprintln!(
                "[wgl] SwapBuffers #{swaps} hdc=0x{:x} resolved_procs={resolved} unresolved={unresolved:?}",
                hdc as usize
            );
        }
        let auto_close = st.auto_close_after_swaps.load(Ordering::Relaxed);
        if auto_close > 0 && session_swaps == auto_close && hwnd != 0 {
            st.pending_window_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(WglWindowEvent::CloseRequested { hwnd });
            let ui = &super::default_os_ext().engine_ui;
            if let Some(wins) = ui.active_windows() {
                let rec = ui.active_recorder();
                let _ = forward_pending_wgl_events(&wins, &rec);
            }
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

fn lookup_wgl_ext_proc(name: &str) -> Option<usize> {
    let addr = match name {
        "wglCreateContextAttribsARB" => hle_wgl_create_context_attribs_arb as *const () as usize,
        "wglChoosePixelFormatARB" | "wglChoosePixelFormatEXT" => {
            hle_wgl_choose_pixel_format_arb as *const () as usize
        }
        "wglGetPixelFormatAttribivARB" | "wglGetPixelFormatAttribivEXT" => {
            hle_wgl_get_pixel_format_attribiv_arb as *const () as usize
        }
        "wglGetPixelFormatAttribfvARB" | "wglGetPixelFormatAttribfvEXT" => {
            hle_wgl_get_pixel_format_attribfv_arb as *const () as usize
        }
        "wglGetExtensionsStringARB" => hle_wgl_get_extensions_string_arb as *const () as usize,
        "wglGetExtensionsStringEXT" => hle_wgl_get_extensions_string_ext as *const () as usize,
        "wglSwapIntervalEXT" => hle_wgl_swap_interval_ext as *const () as usize,
        "wglGetSwapIntervalEXT" => hle_wgl_get_swap_interval_ext as *const () as usize,
        "wglMakeContextCurrentARB" | "wglMakeContextCurrentEXT" => {
            hle_wgl_make_context_current_arb as *const () as usize
        }
        "wglGetCurrentReadDCARB" | "wglGetCurrentReadDCEXT" => {
            hle_wgl_get_current_read_dc_arb as *const () as usize
        }
        "glDebugMessageCallback" => hle_gl_debug_message_callback as *const () as usize,
        "glDebugMessageCallbackARB" => hle_gl_debug_message_callback_arb as *const () as usize,
        "glDebugMessageCallbackKHR" => hle_gl_debug_message_callback_khr as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

wgl_abi_fn!(pub hle_wgl_get_proc_address(lpsz_proc: *const u8) -> *mut c_void {
    let st = state();
    st.record_call(OPENGL32_DLL, "wglGetProcAddress", HleCallDisposition::Handled);
    // WGL spec: wglGetProcAddress returns NULL when no context is current on this thread.
    if THREAD_CURRENT_HGLRC.with(Cell::get) == 0 {
        set_last_error(ERROR_PROC_NOT_FOUND);
        return ptr::null_mut();
    }
    let Some(name) = (unsafe { read_cstr_bounded(lpsz_proc, MAX_PROC_NAME_LEN) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if let Some(ext_addr) = lookup_wgl_ext_proc(&name) {
        st.resolved_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name);
        set_last_error(ERROR_SUCCESS);
        return ext_addr as *mut c_void;
    }
    if let Some(thunk) = resolve_gl_thunk(&name) {
        st.resolved_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name);
        set_last_error(ERROR_SUCCESS);
        return thunk as *mut c_void;
    }
    let is_new = st
        .unresolved_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(name.clone());
    if is_new && wgl_trace_enabled() {
        eprintln!("[wgl] unresolved wglGetProcAddress(\"{name}\")");
    }
    set_last_error(ERROR_PROC_NOT_FOUND);
    ptr::null_mut()
});

// =========================================================================
// Typed Win64 -> SysV OpenGL trampoline table (zero W^X, zero raw asm)
// =========================================================================

macro_rules! define_gl_thunks {
    (
        $(
            $id:ident = $sym:literal ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty ;
        )*
    ) => {
        mod gl_thunks {
            use super::*;

            #[inline]
            fn resolve_slot_for(slot: &AtomicUsize, name: &str) -> usize {
                let cached = slot.load(Ordering::Acquire);
                if cached != 0 {
                    return cached;
                }
                let addr = resolve_host_gl_symbol(name);
                if is_valid_host_fn(addr) {
                    slot.store(addr, Ordering::Release);
                    addr
                } else {
                    0
                }
            }

            mod slots {
                use std::sync::atomic::AtomicUsize;
                $(
                    #[allow(non_upper_case_globals)]
                    pub static $id: AtomicUsize = AtomicUsize::new(0);
                )*
            }

            $(
                #[cfg(target_arch = "x86_64")]
                #[allow(non_snake_case, clippy::too_many_arguments)]
                pub unsafe extern "win64" fn $id($($arg : $ty),*) -> $ret {
                    let addr = resolve_slot_for(&slots::$id, $sym);
                    if addr == 0 {
                        // All OpenGL return types in this table are unit, scalar integers, or raw pointers.
                        return unsafe { std::mem::zeroed() };
                    }
                    let f: unsafe extern "C" fn($($ty),*) -> $ret =
                        unsafe { std::mem::transmute(addr) };
                    unsafe { f($($arg),*) }
                }

                #[cfg(not(target_arch = "x86_64"))]
                #[allow(non_snake_case, clippy::too_many_arguments)]
                pub unsafe extern "system" fn $id($($arg : $ty),*) -> $ret {
                    let addr = resolve_slot_for(&slots::$id, $sym);
                    if addr == 0 {
                        // All OpenGL return types in this table are unit, scalar integers, or raw pointers.
                        return unsafe { std::mem::zeroed() };
                    }
                    let f: unsafe extern "C" fn($($ty),*) -> $ret =
                        unsafe { std::mem::transmute(addr) };
                    unsafe { f($($arg),*) }
                }
            )*

            pub fn has_symbol(name: &str) -> bool {
                matches!(name, $($sym)|*)
            }

            pub fn resolve_thunk(name: &str) -> Option<usize> {
                let (slot, thunk, sym): (&AtomicUsize, usize, &str) = match name {
                    $(
                        $sym => (&slots::$id, $id as *const () as usize, $sym),
                    )*
                    _ => return None,
                };
                let host = resolve_slot_for(slot, sym);
                if host == 0 {
                    return None;
                }
                Some(thunk)
            }

            pub fn static_thunk(name: &str) -> Option<usize> {
                let addr = match name {
                    $(
                        $sym => $id as *const () as usize,
                    )*
                    _ => return None,
                };
                Some(addr)
            }
        }
    };
}

define_gl_thunks! {
    // ---- OpenGL 1.1 state, clear, viewport, errors, strings ----
    glAlphaFunc = "glAlphaFunc"(func: u32, r: f32) -> ();
    glBegin = "glBegin"(mode: u32) -> ();
    glBindTexture = "glBindTexture"(target: u32, texture: u32) -> ();
    glBlendFunc = "glBlendFunc"(sfactor: u32, dfactor: u32) -> ();
    glCallList = "glCallList"(list: u32) -> ();
    glCallLists = "glCallLists"(n: i32, ty: u32, lists: *const c_void) -> ();
    glClear = "glClear"(mask: u32) -> ();
    glClearAccum = "glClearAccum"(r: f32, g: f32, b: f32, a: f32) -> ();
    glClearColor = "glClearColor"(r: f32, g: f32, b: f32, a: f32) -> ();
    glClearDepth = "glClearDepth"(depth: f64) -> ();
    glClearIndex = "glClearIndex"(c: f32) -> ();
    glClearStencil = "glClearStencil"(s: i32) -> ();
    glClipPlane = "glClipPlane"(plane: u32, eq: *const f64) -> ();
    glColor3b = "glColor3b"(r: i8, g: i8, b: i8) -> ();
    glColor3f = "glColor3f"(r: f32, g: f32, b: f32) -> ();
    glColor3fv = "glColor3fv"(v: *const f32) -> ();
    glColor3ub = "glColor3ub"(r: u8, g: u8, b: u8) -> ();
    glColor3ubv = "glColor3ubv"(v: *const u8) -> ();
    glColor4b = "glColor4b"(r: i8, g: i8, b: i8, a: i8) -> ();
    glColor4f = "glColor4f"(r: f32, g: f32, b: f32, a: f32) -> ();
    glColor4fv = "glColor4fv"(v: *const f32) -> ();
    glColor4ub = "glColor4ub"(r: u8, g: u8, b: u8, a: u8) -> ();
    glColor4ubv = "glColor4ubv"(v: *const u8) -> ();
    glColorMask = "glColorMask"(r: u8, g: u8, b: u8, a: u8) -> ();
    glColorMaterial = "glColorMaterial"(face: u32, mode: u32) -> ();
    glColorPointer = "glColorPointer"(size: i32, ty: u32, stride: i32, ptr: *const c_void) -> ();
    glCopyPixels = "glCopyPixels"(x: i32, y: i32, width: i32, height: i32, ty: u32) -> ();
    glCopyTexImage1D = "glCopyTexImage1D"(target: u32, level: i32, internal: u32, x: i32, y: i32, w: i32, border: i32) -> ();
    glCopyTexImage2D = "glCopyTexImage2D"(target: u32, level: i32, internal: u32, x: i32, y: i32, w: i32, h: i32, border: i32) -> ();
    glCopyTexSubImage1D = "glCopyTexSubImage1D"(target: u32, level: i32, xoff: i32, x: i32, y: i32, w: i32) -> ();
    glCopyTexSubImage2D = "glCopyTexSubImage2D"(target: u32, level: i32, xoff: i32, yoff: i32, x: i32, y: i32, w: i32, h: i32) -> ();
    glCullFace = "glCullFace"(mode: u32) -> ();
    glDeleteLists = "glDeleteLists"(list: u32, range: i32) -> ();
    glDeleteTextures = "glDeleteTextures"(n: i32, textures: *const u32) -> ();
    glDepthFunc = "glDepthFunc"(func: u32) -> ();
    glDepthMask = "glDepthMask"(flag: u8) -> ();
    glDepthRange = "glDepthRange"(near: f64, far: f64) -> ();
    glDisable = "glDisable"(cap: u32) -> ();
    glDisableClientState = "glDisableClientState"(arr: u32) -> ();
    glDrawArrays = "glDrawArrays"(mode: u32, first: i32, count: i32) -> ();
    glDrawBuffer = "glDrawBuffer"(buf: u32) -> ();
    glDrawElements = "glDrawElements"(mode: u32, count: i32, ty: u32, indices: *const c_void) -> ();
    glDrawPixels = "glDrawPixels"(w: i32, h: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glEdgeFlag = "glEdgeFlag"(flag: u8) -> ();
    glEdgeFlagPointer = "glEdgeFlagPointer"(stride: i32, ptr: *const c_void) -> ();
    glEnable = "glEnable"(cap: u32) -> ();
    glEnableClientState = "glEnableClientState"(arr: u32) -> ();
    glEnd = "glEnd"() -> ();
    glEndList = "glEndList"() -> ();
    glFinish = "glFinish"() -> ();
    glFlush = "glFlush"() -> ();
    glFogf = "glFogf"(pname: u32, param: f32) -> ();
    glFogfv = "glFogfv"(pname: u32, params: *const f32) -> ();
    glFogi = "glFogi"(pname: u32, param: i32) -> ();
    glFogiv = "glFogiv"(pname: u32, params: *const i32) -> ();
    glFrontFace = "glFrontFace"(mode: u32) -> ();
    glFrustum = "glFrustum"(left: f64, right: f64, bottom: f64, top: f64, near: f64, far: f64) -> ();
    glGenLists = "glGenLists"(range: i32) -> u32;
    glGenTextures = "glGenTextures"(n: i32, textures: *mut u32) -> ();
    glGetBooleanv = "glGetBooleanv"(pname: u32, data: *mut u8) -> ();
    glGetClipPlane = "glGetClipPlane"(plane: u32, eq: *mut f64) -> ();
    glGetDoublev = "glGetDoublev"(pname: u32, data: *mut f64) -> ();
    glGetError = "glGetError"() -> u32;
    glGetFloatv = "glGetFloatv"(pname: u32, data: *mut f32) -> ();
    glGetIntegerv = "glGetIntegerv"(pname: u32, data: *mut i32) -> ();
    glGetLightfv = "glGetLightfv"(light: u32, pname: u32, params: *mut f32) -> ();
    glGetLightiv = "glGetLightiv"(light: u32, pname: u32, params: *mut i32) -> ();
    glGetMaterialfv = "glGetMaterialfv"(face: u32, pname: u32, params: *mut f32) -> ();
    glGetMaterialiv = "glGetMaterialiv"(face: u32, pname: u32, params: *mut i32) -> ();
    glGetPointerv = "glGetPointerv"(pname: u32, params: *mut *mut c_void) -> ();
    glGetString = "glGetString"(name: u32) -> *const u8;
    glGetTexEnvfv = "glGetTexEnvfv"(target: u32, pname: u32, params: *mut f32) -> ();
    glGetTexEnviv = "glGetTexEnviv"(target: u32, pname: u32, params: *mut i32) -> ();
    glGetTexGendv = "glGetTexGendv"(coord: u32, pname: u32, params: *mut f64) -> ();
    glGetTexGenfv = "glGetTexGenfv"(coord: u32, pname: u32, params: *mut f32) -> ();
    glGetTexGeniv = "glGetTexGeniv"(coord: u32, pname: u32, params: *mut i32) -> ();
    glGetTexImage = "glGetTexImage"(target: u32, level: i32, format: u32, ty: u32, pixels: *mut c_void) -> ();
    glGetTexLevelParameterfv = "glGetTexLevelParameterfv"(target: u32, level: i32, pname: u32, params: *mut f32) -> ();
    glGetTexLevelParameteriv = "glGetTexLevelParameteriv"(target: u32, level: i32, pname: u32, params: *mut i32) -> ();
    glGetTexParameterfv = "glGetTexParameterfv"(target: u32, pname: u32, params: *mut f32) -> ();
    glGetTexParameteriv = "glGetTexParameteriv"(target: u32, pname: u32, params: *mut i32) -> ();
    glHint = "glHint"(target: u32, mode: u32) -> ();
    glIndexPointer = "glIndexPointer"(ty: u32, stride: i32, ptr: *const c_void) -> ();
    glInitNames = "glInitNames"() -> ();
    glInterleavedArrays = "glInterleavedArrays"(format: u32, stride: i32, ptr: *const c_void) -> ();
    glIsEnabled = "glIsEnabled"(cap: u32) -> u8;
    glIsList = "glIsList"(list: u32) -> u8;
    glIsTexture = "glIsTexture"(texture: u32) -> u8;
    glLightModelf = "glLightModelf"(pname: u32, param: f32) -> ();
    glLightModelfv = "glLightModelfv"(pname: u32, params: *const f32) -> ();
    glLightModeli = "glLightModeli"(pname: u32, param: i32) -> ();
    glLightModeliv = "glLightModeliv"(pname: u32, params: *const i32) -> ();
    glLightf = "glLightf"(light: u32, pname: u32, param: f32) -> ();
    glLightfv = "glLightfv"(light: u32, pname: u32, params: *const f32) -> ();
    glLighti = "glLighti"(light: u32, pname: u32, param: i32) -> ();
    glLightiv = "glLightiv"(light: u32, pname: u32, params: *const i32) -> ();
    glLineStipple = "glLineStipple"(factor: i32, pattern: u16) -> ();
    glLineWidth = "glLineWidth"(width: f32) -> ();
    glListBase = "glListBase"(base: u32) -> ();
    glLoadIdentity = "glLoadIdentity"() -> ();
    glLoadMatrixd = "glLoadMatrixd"(m: *const f64) -> ();
    glLoadMatrixf = "glLoadMatrixf"(m: *const f32) -> ();
    glLoadName = "glLoadName"(name: u32) -> ();
    glLogicOp = "glLogicOp"(opcode: u32) -> ();
    glMaterialf = "glMaterialf"(face: u32, pname: u32, param: f32) -> ();
    glMaterialfv = "glMaterialfv"(face: u32, pname: u32, params: *const f32) -> ();
    glMateriali = "glMateriali"(face: u32, pname: u32, param: i32) -> ();
    glMaterialiv = "glMaterialiv"(face: u32, pname: u32, params: *const i32) -> ();
    glMatrixMode = "glMatrixMode"(mode: u32) -> ();
    glMultMatrixd = "glMultMatrixd"(m: *const f64) -> ();
    glMultMatrixf = "glMultMatrixf"(m: *const f32) -> ();
    glNewList = "glNewList"(list: u32, mode: u32) -> ();
    glNormal3b = "glNormal3b"(nx: i8, ny: i8, nz: i8) -> ();
    glNormal3f = "glNormal3f"(nx: f32, ny: f32, nz: f32) -> ();
    glNormal3fv = "glNormal3fv"(v: *const f32) -> ();
    glNormalPointer = "glNormalPointer"(ty: u32, stride: i32, ptr: *const c_void) -> ();
    glOrtho = "glOrtho"(left: f64, right: f64, bottom: f64, top: f64, near: f64, far: f64) -> ();
    glPassThrough = "glPassThrough"(token: f32) -> ();
    glPixelMapfv = "glPixelMapfv"(map: u32, mapsize: i32, values: *const f32) -> ();
    glPixelStoref = "glPixelStoref"(pname: u32, param: f32) -> ();
    glPixelStorei = "glPixelStorei"(pname: u32, param: i32) -> ();
    glPixelTransferf = "glPixelTransferf"(pname: u32, param: f32) -> ();
    glPixelTransferi = "glPixelTransferi"(pname: u32, param: i32) -> ();
    glPixelZoom = "glPixelZoom"(xfactor: f32, yfactor: f32) -> ();
    glPointSize = "glPointSize"(size: f32) -> ();
    glPolygonMode = "glPolygonMode"(face: u32, mode: u32) -> ();
    glPolygonOffset = "glPolygonOffset"(factor: f32, units: f32) -> ();
    glPolygonStipple = "glPolygonStipple"(mask: *const u8) -> ();
    glPopAttrib = "glPopAttrib"() -> ();
    glPopClientAttrib = "glPopClientAttrib"() -> ();
    glPopMatrix = "glPopMatrix"() -> ();
    glPopName = "glPopName"() -> ();
    glPrioritizeTextures = "glPrioritizeTextures"(n: i32, textures: *const u32, priorities: *const f32) -> ();
    glPushAttrib = "glPushAttrib"(mask: u32) -> ();
    glPushClientAttrib = "glPushClientAttrib"(mask: u32) -> ();
    glPushMatrix = "glPushMatrix"() -> ();
    glPushName = "glPushName"(name: u32) -> ();
    glRasterPos2f = "glRasterPos2f"(x: f32, y: f32) -> ();
    glRasterPos2i = "glRasterPos2i"(x: i32, y: i32) -> ();
    glRasterPos3f = "glRasterPos3f"(x: f32, y: f32, z: f32) -> ();
    glReadBuffer = "glReadBuffer"(src: u32) -> ();
    glReadPixels = "glReadPixels"(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, pixels: *mut c_void) -> ();
    glRectf = "glRectf"(x1: f32, y1: f32, x2: f32, y2: f32) -> ();
    glRenderMode = "glRenderMode"(mode: u32) -> i32;
    glRotated = "glRotated"(angle: f64, x: f64, y: f64, z: f64) -> ();
    glRotatef = "glRotatef"(angle: f32, x: f32, y: f32, z: f32) -> ();
    glScaled = "glScaled"(x: f64, y: f64, z: f64) -> ();
    glScalef = "glScalef"(x: f32, y: f32, z: f32) -> ();
    glScissor = "glScissor"(x: i32, y: i32, w: i32, h: i32) -> ();
    glSelectBuffer = "glSelectBuffer"(size: i32, buffer: *mut u32) -> ();
    glShadeModel = "glShadeModel"(mode: u32) -> ();
    glStencilFunc = "glStencilFunc"(func: u32, r: i32, mask: u32) -> ();
    glStencilMask = "glStencilMask"(mask: u32) -> ();
    glStencilOp = "glStencilOp"(fail: u32, zfail: u32, zpass: u32) -> ();
    glTexCoord1f = "glTexCoord1f"(s: f32) -> ();
    glTexCoord2f = "glTexCoord2f"(s: f32, t: f32) -> ();
    glTexCoord2fv = "glTexCoord2fv"(v: *const f32) -> ();
    glTexCoord3f = "glTexCoord3f"(s: f32, t: f32, r: f32) -> ();
    glTexCoord4f = "glTexCoord4f"(s: f32, t: f32, r: f32, q: f32) -> ();
    glTexCoordPointer = "glTexCoordPointer"(size: i32, ty: u32, stride: i32, ptr: *const c_void) -> ();
    glTexEnvf = "glTexEnvf"(target: u32, pname: u32, param: f32) -> ();
    glTexEnvfv = "glTexEnvfv"(target: u32, pname: u32, params: *const f32) -> ();
    glTexEnvi = "glTexEnvi"(target: u32, pname: u32, param: i32) -> ();
    glTexEnviv = "glTexEnviv"(target: u32, pname: u32, params: *const i32) -> ();
    glTexGend = "glTexGend"(coord: u32, pname: u32, param: f64) -> ();
    glTexGenf = "glTexGenf"(coord: u32, pname: u32, param: f32) -> ();
    glTexGeni = "glTexGeni"(coord: u32, pname: u32, param: i32) -> ();
    glTexImage1D = "glTexImage1D"(target: u32, level: i32, internal: i32, w: i32, border: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glTexImage2D = "glTexImage2D"(target: u32, level: i32, internal: i32, w: i32, h: i32, border: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glTexParameterf = "glTexParameterf"(target: u32, pname: u32, param: f32) -> ();
    glTexParameterfv = "glTexParameterfv"(target: u32, pname: u32, params: *const f32) -> ();
    glTexParameteri = "glTexParameteri"(target: u32, pname: u32, param: i32) -> ();
    glTexParameteriv = "glTexParameteriv"(target: u32, pname: u32, params: *const i32) -> ();
    glTexSubImage1D = "glTexSubImage1D"(target: u32, level: i32, xoff: i32, w: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glTexSubImage2D = "glTexSubImage2D"(target: u32, level: i32, xoff: i32, yoff: i32, w: i32, h: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glTranslated = "glTranslated"(x: f64, y: f64, z: f64) -> ();
    glTranslatef = "glTranslatef"(x: f32, y: f32, z: f32) -> ();
    glVertex2d = "glVertex2d"(x: f64, y: f64) -> ();
    glVertex2f = "glVertex2f"(x: f32, y: f32) -> ();
    glVertex2fv = "glVertex2fv"(v: *const f32) -> ();
    glVertex2i = "glVertex2i"(x: i32, y: i32) -> ();
    glVertex3d = "glVertex3d"(x: f64, y: f64, z: f64) -> ();
    glVertex3f = "glVertex3f"(x: f32, y: f32, z: f32) -> ();
    glVertex3fv = "glVertex3fv"(v: *const f32) -> ();
    glVertex3i = "glVertex3i"(x: i32, y: i32, z: i32) -> ();
    glVertex4f = "glVertex4f"(x: f32, y: f32, z: f32, w: f32) -> ();
    glVertexPointer = "glVertexPointer"(size: i32, ty: u32, stride: i32, ptr: *const c_void) -> ();
    glViewport = "glViewport"(x: i32, y: i32, w: i32, h: i32) -> ();

    // ---- OpenGL 1.2 - 1.5 ----
    glActiveTexture = "glActiveTexture"(texture: u32) -> ();
    glActiveTextureARB = "glActiveTextureARB"(texture: u32) -> ();
    glBeginQuery = "glBeginQuery"(target: u32, id: u32) -> ();
    glBindBuffer = "glBindBuffer"(target: u32, buffer: u32) -> ();
    glBindBufferARB = "glBindBufferARB"(target: u32, buffer: u32) -> ();
    glBlendColor = "glBlendColor"(r: f32, g: f32, b: f32, a: f32) -> ();
    glBlendEquation = "glBlendEquation"(mode: u32) -> ();
    glBlendEquationEXT = "glBlendEquationEXT"(mode: u32) -> ();
    glBlendFuncSeparate = "glBlendFuncSeparate"(srgb: u32, drgb: u32, sa: u32, da: u32) -> ();
    glBufferData = "glBufferData"(target: u32, size: isize, data: *const c_void, usage: u32) -> ();
    glBufferDataARB = "glBufferDataARB"(target: u32, size: isize, data: *const c_void, usage: u32) -> ();
    glBufferSubData = "glBufferSubData"(target: u32, offset: isize, size: isize, data: *const c_void) -> ();
    glBufferSubDataARB = "glBufferSubDataARB"(target: u32, offset: isize, size: isize, data: *const c_void) -> ();
    glClientActiveTexture = "glClientActiveTexture"(texture: u32) -> ();
    glCompressedTexImage1D = "glCompressedTexImage1D"(target: u32, level: i32, internal: u32, w: i32, border: i32, image_size: i32, data: *const c_void) -> ();
    glCompressedTexImage2D = "glCompressedTexImage2D"(target: u32, level: i32, internal: u32, w: i32, h: i32, border: i32, image_size: i32, data: *const c_void) -> ();
    glCompressedTexImage3D = "glCompressedTexImage3D"(target: u32, level: i32, internal: u32, w: i32, h: i32, d: i32, border: i32, image_size: i32, data: *const c_void) -> ();
    glCompressedTexSubImage1D = "glCompressedTexSubImage1D"(target: u32, level: i32, xoff: i32, w: i32, format: u32, image_size: i32, data: *const c_void) -> ();
    glCompressedTexSubImage2D = "glCompressedTexSubImage2D"(target: u32, level: i32, xoff: i32, yoff: i32, w: i32, h: i32, format: u32, image_size: i32, data: *const c_void) -> ();
    glCompressedTexSubImage3D = "glCompressedTexSubImage3D"(target: u32, level: i32, xoff: i32, yoff: i32, zoff: i32, w: i32, h: i32, d: i32, format: u32, image_size: i32, data: *const c_void) -> ();
    glCopyTexSubImage3D = "glCopyTexSubImage3D"(target: u32, level: i32, xoff: i32, yoff: i32, zoff: i32, x: i32, y: i32, w: i32, h: i32) -> ();
    glDeleteBuffers = "glDeleteBuffers"(n: i32, buffers: *const u32) -> ();
    glDeleteBuffersARB = "glDeleteBuffersARB"(n: i32, buffers: *const u32) -> ();
    glDeleteQueries = "glDeleteQueries"(n: i32, ids: *const u32) -> ();
    glDrawRangeElements = "glDrawRangeElements"(mode: u32, start: u32, end: u32, count: i32, ty: u32, indices: *const c_void) -> ();
    glEndQuery = "glEndQuery"(target: u32) -> ();
    glGenBuffers = "glGenBuffers"(n: i32, buffers: *mut u32) -> ();
    glGenBuffersARB = "glGenBuffersARB"(n: i32, buffers: *mut u32) -> ();
    glGenQueries = "glGenQueries"(n: i32, ids: *mut u32) -> ();
    glGetBufferParameteriv = "glGetBufferParameteriv"(target: u32, pname: u32, params: *mut i32) -> ();
    glGetBufferPointerv = "glGetBufferPointerv"(target: u32, pname: u32, params: *mut *mut c_void) -> ();
    glGetBufferSubData = "glGetBufferSubData"(target: u32, offset: isize, size: isize, data: *mut c_void) -> ();
    glGetCompressedTexImage = "glGetCompressedTexImage"(target: u32, level: i32, img: *mut c_void) -> ();
    glGetQueryObjectiv = "glGetQueryObjectiv"(id: u32, pname: u32, params: *mut i32) -> ();
    glGetQueryObjectuiv = "glGetQueryObjectuiv"(id: u32, pname: u32, params: *mut u32) -> ();
    glGetQueryiv = "glGetQueryiv"(target: u32, pname: u32, params: *mut i32) -> ();
    glIsBuffer = "glIsBuffer"(buffer: u32) -> u8;
    glIsQuery = "glIsQuery"(id: u32) -> u8;
    glMapBuffer = "glMapBuffer"(target: u32, access: u32) -> *mut c_void;
    glMultiDrawArrays = "glMultiDrawArrays"(mode: u32, first: *const i32, count: *const i32, drawcount: i32) -> ();
    glMultiDrawElements = "glMultiDrawElements"(mode: u32, count: *const i32, ty: u32, indices: *const *const c_void, drawcount: i32) -> ();
    glPointParameterf = "glPointParameterf"(pname: u32, param: f32) -> ();
    glPointParameterfv = "glPointParameterfv"(pname: u32, params: *const f32) -> ();
    glPointParameteri = "glPointParameteri"(pname: u32, param: i32) -> ();
    glPointParameteriv = "glPointParameteriv"(pname: u32, params: *const i32) -> ();
    glSampleCoverage = "glSampleCoverage"(value: f32, invert: u8) -> ();
    glTexImage3D = "glTexImage3D"(target: u32, level: i32, internal: i32, w: i32, h: i32, d: i32, border: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glTexSubImage3D = "glTexSubImage3D"(target: u32, level: i32, xoff: i32, yoff: i32, zoff: i32, w: i32, h: i32, d: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glUnmapBuffer = "glUnmapBuffer"(target: u32) -> u8;

    // ---- OpenGL 2.0 - 2.1 (shaders, programs, uniforms, attributes) ----
    glAttachShader = "glAttachShader"(program: u32, shader: u32) -> ();
    glBindAttribLocation = "glBindAttribLocation"(program: u32, index: u32, name: *const u8) -> ();
    glBlendEquationSeparate = "glBlendEquationSeparate"(mode_rgb: u32, mode_alpha: u32) -> ();
    glCompileShader = "glCompileShader"(shader: u32) -> ();
    glCreateProgram = "glCreateProgram"() -> u32;
    glCreateShader = "glCreateShader"(ty: u32) -> u32;
    glDeleteProgram = "glDeleteProgram"(program: u32) -> ();
    glDeleteShader = "glDeleteShader"(shader: u32) -> ();
    glDetachShader = "glDetachShader"(program: u32, shader: u32) -> ();
    glDisableVertexAttribArray = "glDisableVertexAttribArray"(index: u32) -> ();
    glDrawBuffers = "glDrawBuffers"(n: i32, bufs: *const u32) -> ();
    glEnableVertexAttribArray = "glEnableVertexAttribArray"(index: u32) -> ();
    glGetActiveAttrib = "glGetActiveAttrib"(program: u32, index: u32, buf_size: i32, length: *mut i32, size: *mut i32, ty: *mut u32, name: *mut u8) -> ();
    glGetActiveUniform = "glGetActiveUniform"(program: u32, index: u32, buf_size: i32, length: *mut i32, size: *mut i32, ty: *mut u32, name: *mut u8) -> ();
    glGetAttachedShaders = "glGetAttachedShaders"(program: u32, max_count: i32, count: *mut i32, shaders: *mut u32) -> ();
    glGetAttribLocation = "glGetAttribLocation"(program: u32, name: *const u8) -> i32;
    glGetProgramInfoLog = "glGetProgramInfoLog"(program: u32, buf_size: i32, length: *mut i32, info_log: *mut u8) -> ();
    glGetProgramiv = "glGetProgramiv"(program: u32, pname: u32, params: *mut i32) -> ();
    glGetShaderInfoLog = "glGetShaderInfoLog"(shader: u32, buf_size: i32, length: *mut i32, info_log: *mut u8) -> ();
    glGetShaderSource = "glGetShaderSource"(shader: u32, buf_size: i32, length: *mut i32, source: *mut u8) -> ();
    glGetShaderiv = "glGetShaderiv"(shader: u32, pname: u32, params: *mut i32) -> ();
    glGetUniformLocation = "glGetUniformLocation"(program: u32, name: *const u8) -> i32;
    glGetUniformfv = "glGetUniformfv"(program: u32, location: i32, params: *mut f32) -> ();
    glGetUniformiv = "glGetUniformiv"(program: u32, location: i32, params: *mut i32) -> ();
    glGetVertexAttribPointerv = "glGetVertexAttribPointerv"(index: u32, pname: u32, pointer: *mut *mut c_void) -> ();
    glGetVertexAttribdv = "glGetVertexAttribdv"(index: u32, pname: u32, params: *mut f64) -> ();
    glGetVertexAttribfv = "glGetVertexAttribfv"(index: u32, pname: u32, params: *mut f32) -> ();
    glGetVertexAttribiv = "glGetVertexAttribiv"(index: u32, pname: u32, params: *mut i32) -> ();
    glIsProgram = "glIsProgram"(program: u32) -> u8;
    glIsShader = "glIsShader"(shader: u32) -> u8;
    glLinkProgram = "glLinkProgram"(program: u32) -> ();
    glShaderSource = "glShaderSource"(shader: u32, count: i32, string: *const *const u8, length: *const i32) -> ();
    glStencilFuncSeparate = "glStencilFuncSeparate"(face: u32, func: u32, r: i32, mask: u32) -> ();
    glStencilMaskSeparate = "glStencilMaskSeparate"(face: u32, mask: u32) -> ();
    glStencilOpSeparate = "glStencilOpSeparate"(face: u32, sfail: u32, dpfail: u32, dppass: u32) -> ();
    glUniform1f = "glUniform1f"(loc: i32, v0: f32) -> ();
    glUniform1fv = "glUniform1fv"(loc: i32, count: i32, value: *const f32) -> ();
    glUniform1i = "glUniform1i"(loc: i32, v0: i32) -> ();
    glUniform1iv = "glUniform1iv"(loc: i32, count: i32, value: *const i32) -> ();
    glUniform2f = "glUniform2f"(loc: i32, v0: f32, v1: f32) -> ();
    glUniform2fv = "glUniform2fv"(loc: i32, count: i32, value: *const f32) -> ();
    glUniform2i = "glUniform2i"(loc: i32, v0: i32, v1: i32) -> ();
    glUniform2iv = "glUniform2iv"(loc: i32, count: i32, value: *const i32) -> ();
    glUniform3f = "glUniform3f"(loc: i32, v0: f32, v1: f32, v2: f32) -> ();
    glUniform3fv = "glUniform3fv"(loc: i32, count: i32, value: *const f32) -> ();
    glUniform3i = "glUniform3i"(loc: i32, v0: i32, v1: i32, v2: i32) -> ();
    glUniform3iv = "glUniform3iv"(loc: i32, count: i32, value: *const i32) -> ();
    glUniform4f = "glUniform4f"(loc: i32, v0: f32, v1: f32, v2: f32, v3: f32) -> ();
    glUniform4fv = "glUniform4fv"(loc: i32, count: i32, value: *const f32) -> ();
    glUniform4i = "glUniform4i"(loc: i32, v0: i32, v1: i32, v2: i32, v3: i32) -> ();
    glUniform4iv = "glUniform4iv"(loc: i32, count: i32, value: *const i32) -> ();
    glUniformMatrix2fv = "glUniformMatrix2fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix2x3fv = "glUniformMatrix2x3fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix2x4fv = "glUniformMatrix2x4fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix3fv = "glUniformMatrix3fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix3x2fv = "glUniformMatrix3x2fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix3x4fv = "glUniformMatrix3x4fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix4fv = "glUniformMatrix4fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix4x2fv = "glUniformMatrix4x2fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUniformMatrix4x3fv = "glUniformMatrix4x3fv"(loc: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glUseProgram = "glUseProgram"(program: u32) -> ();
    glValidateProgram = "glValidateProgram"(program: u32) -> ();
    glVertexAttrib1f = "glVertexAttrib1f"(idx: u32, x: f32) -> ();
    glVertexAttrib1fv = "glVertexAttrib1fv"(idx: u32, v: *const f32) -> ();
    glVertexAttrib2f = "glVertexAttrib2f"(idx: u32, x: f32, y: f32) -> ();
    glVertexAttrib2fv = "glVertexAttrib2fv"(idx: u32, v: *const f32) -> ();
    glVertexAttrib3f = "glVertexAttrib3f"(idx: u32, x: f32, y: f32, z: f32) -> ();
    glVertexAttrib3fv = "glVertexAttrib3fv"(idx: u32, v: *const f32) -> ();
    glVertexAttrib4f = "glVertexAttrib4f"(idx: u32, x: f32, y: f32, z: f32, w: f32) -> ();
    glVertexAttrib4fv = "glVertexAttrib4fv"(idx: u32, v: *const f32) -> ();
    glVertexAttribPointer = "glVertexAttribPointer"(idx: u32, size: i32, ty: u32, normalized: u8, stride: i32, pointer: *const c_void) -> ();

    // ---- OpenGL 3.0 - 3.3 Core (FBO, RBO, VAO, instancing, sync, UBO, samplers) ----
    glBeginConditionalRender = "glBeginConditionalRender"(id: u32, mode: u32) -> ();
    glBeginTransformFeedback = "glBeginTransformFeedback"(primitive_mode: u32) -> ();
    glBindBufferBase = "glBindBufferBase"(target: u32, index: u32, buffer: u32) -> ();
    glBindBufferRange = "glBindBufferRange"(target: u32, index: u32, buffer: u32, offset: isize, size: isize) -> ();
    glBindFragDataLocation = "glBindFragDataLocation"(program: u32, color: u32, name: *const u8) -> ();
    glBindFragDataLocationIndexed = "glBindFragDataLocationIndexed"(program: u32, color: u32, index: u32, name: *const u8) -> ();
    glBindFramebuffer = "glBindFramebuffer"(target: u32, framebuffer: u32) -> ();
    glBindFramebufferEXT = "glBindFramebufferEXT"(target: u32, framebuffer: u32) -> ();
    glBindRenderbuffer = "glBindRenderbuffer"(target: u32, renderbuffer: u32) -> ();
    glBindRenderbufferEXT = "glBindRenderbufferEXT"(target: u32, renderbuffer: u32) -> ();
    glBindSampler = "glBindSampler"(unit: u32, sampler: u32) -> ();
    glBindVertexArray = "glBindVertexArray"(array: u32) -> ();
    glBindVertexArrayARB = "glBindVertexArrayARB"(array: u32) -> ();
    glBlitFramebuffer = "glBlitFramebuffer"(sx0: i32, sy0: i32, sx1: i32, sy1: i32, dx0: i32, dy0: i32, dx1: i32, dy1: i32, mask: u32, filter: u32) -> ();
    glBlitFramebufferEXT = "glBlitFramebufferEXT"(sx0: i32, sy0: i32, sx1: i32, sy1: i32, dx0: i32, dy0: i32, dx1: i32, dy1: i32, mask: u32, filter: u32) -> ();
    glCheckFramebufferStatus = "glCheckFramebufferStatus"(target: u32) -> u32;
    glCheckFramebufferStatusEXT = "glCheckFramebufferStatusEXT"(target: u32) -> u32;
    glClampColor = "glClampColor"(target: u32, clamp: u32) -> ();
    glClearBufferfi = "glClearBufferfi"(buffer: u32, drawbuffer: i32, depth: f32, stencil: i32) -> ();
    glClearBufferfv = "glClearBufferfv"(buffer: u32, drawbuffer: i32, value: *const f32) -> ();
    glClearBufferiv = "glClearBufferiv"(buffer: u32, drawbuffer: i32, value: *const i32) -> ();
    glClearBufferuiv = "glClearBufferuiv"(buffer: u32, drawbuffer: i32, value: *const u32) -> ();
    glClientWaitSync = "glClientWaitSync"(sync: *mut c_void, flags: u32, timeout: u64) -> u32;
    glColorMaski = "glColorMaski"(index: u32, r: u8, g: u8, b: u8, a: u8) -> ();
    glCopyBufferSubData = "glCopyBufferSubData"(read_target: u32, write_target: u32, read_off: isize, write_off: isize, size: isize) -> ();
    glDeleteFramebuffers = "glDeleteFramebuffers"(n: i32, framebuffers: *const u32) -> ();
    glDeleteFramebuffersEXT = "glDeleteFramebuffersEXT"(n: i32, framebuffers: *const u32) -> ();
    glDeleteRenderbuffers = "glDeleteRenderbuffers"(n: i32, renderbuffers: *const u32) -> ();
    glDeleteRenderbuffersEXT = "glDeleteRenderbuffersEXT"(n: i32, renderbuffers: *const u32) -> ();
    glDeleteSamplers = "glDeleteSamplers"(n: i32, samplers: *const u32) -> ();
    glDeleteSync = "glDeleteSync"(sync: *mut c_void) -> ();
    glDeleteVertexArrays = "glDeleteVertexArrays"(n: i32, arrays: *const u32) -> ();
    glDeleteVertexArraysARB = "glDeleteVertexArraysARB"(n: i32, arrays: *const u32) -> ();
    glDisablei = "glDisablei"(target: u32, index: u32) -> ();
    glDrawArraysInstanced = "glDrawArraysInstanced"(mode: u32, first: i32, count: i32, instancecount: i32) -> ();
    glDrawElementsBaseVertex = "glDrawElementsBaseVertex"(mode: u32, count: i32, ty: u32, indices: *const c_void, basevertex: i32) -> ();
    glDrawElementsInstanced = "glDrawElementsInstanced"(mode: u32, count: i32, ty: u32, indices: *const c_void, instancecount: i32) -> ();
    glDrawElementsInstancedBaseVertex = "glDrawElementsInstancedBaseVertex"(mode: u32, count: i32, ty: u32, indices: *const c_void, instancecount: i32, basevertex: i32) -> ();
    glEnablei = "glEnablei"(target: u32, index: u32) -> ();
    glEndConditionalRender = "glEndConditionalRender"() -> ();
    glEndTransformFeedback = "glEndTransformFeedback"() -> ();
    glFenceSync = "glFenceSync"(condition: u32, flags: u32) -> *mut c_void;
    glFlushMappedBufferRange = "glFlushMappedBufferRange"(target: u32, offset: isize, length: isize) -> ();
    glFramebufferRenderbuffer = "glFramebufferRenderbuffer"(target: u32, attachment: u32, rb_target: u32, renderbuffer: u32) -> ();
    glFramebufferRenderbufferEXT = "glFramebufferRenderbufferEXT"(target: u32, attachment: u32, rb_target: u32, renderbuffer: u32) -> ();
    glFramebufferTexture = "glFramebufferTexture"(target: u32, attachment: u32, texture: u32, level: i32) -> ();
    glFramebufferTexture1D = "glFramebufferTexture1D"(target: u32, attachment: u32, tex_target: u32, texture: u32, level: i32) -> ();
    glFramebufferTexture2D = "glFramebufferTexture2D"(target: u32, attachment: u32, tex_target: u32, texture: u32, level: i32) -> ();
    glFramebufferTexture2DEXT = "glFramebufferTexture2DEXT"(target: u32, attachment: u32, tex_target: u32, texture: u32, level: i32) -> ();
    glFramebufferTexture3D = "glFramebufferTexture3D"(target: u32, attachment: u32, tex_target: u32, texture: u32, level: i32, zoffset: i32) -> ();
    glFramebufferTextureLayer = "glFramebufferTextureLayer"(target: u32, attachment: u32, texture: u32, level: i32, layer: i32) -> ();
    glFramebufferTextureLayerARB = "glFramebufferTextureLayerARB"(target: u32, attachment: u32, texture: u32, level: i32, layer: i32) -> ();
    glGenFramebuffers = "glGenFramebuffers"(n: i32, framebuffers: *mut u32) -> ();
    glGenFramebuffersEXT = "glGenFramebuffersEXT"(n: i32, framebuffers: *mut u32) -> ();
    glGenRenderbuffers = "glGenRenderbuffers"(n: i32, renderbuffers: *mut u32) -> ();
    glGenRenderbuffersEXT = "glGenRenderbuffersEXT"(n: i32, renderbuffers: *mut u32) -> ();
    glGenSamplers = "glGenSamplers"(n: i32, samplers: *mut u32) -> ();
    glGenVertexArrays = "glGenVertexArrays"(n: i32, arrays: *mut u32) -> ();
    glGenVertexArraysARB = "glGenVertexArraysARB"(n: i32, arrays: *mut u32) -> ();
    glGenerateMipmap = "glGenerateMipmap"(target: u32) -> ();
    glGenerateMipmapEXT = "glGenerateMipmapEXT"(target: u32) -> ();
    glGetActiveUniformBlockName = "glGetActiveUniformBlockName"(program: u32, index: u32, buf_size: i32, length: *mut i32, name: *mut u8) -> ();
    glGetActiveUniformBlockiv = "glGetActiveUniformBlockiv"(program: u32, index: u32, pname: u32, params: *mut i32) -> ();
    glGetActiveUniformName = "glGetActiveUniformName"(program: u32, index: u32, buf_size: i32, length: *mut i32, name: *mut u8) -> ();
    glGetActiveUniformsiv = "glGetActiveUniformsiv"(program: u32, count: i32, indices: *const u32, pname: u32, params: *mut i32) -> ();
    glGetBooleani_v = "glGetBooleani_v"(target: u32, index: u32, data: *mut u8) -> ();
    glGetBufferParameteri64v = "glGetBufferParameteri64v"(target: u32, pname: u32, params: *mut i64) -> ();
    glGetFragDataIndex = "glGetFragDataIndex"(program: u32, name: *const u8) -> i32;
    glGetFragDataLocation = "glGetFragDataLocation"(program: u32, name: *const u8) -> i32;
    glGetFramebufferAttachmentParameteriv = "glGetFramebufferAttachmentParameteriv"(target: u32, attachment: u32, pname: u32, params: *mut i32) -> ();
    glGetInteger64i_v = "glGetInteger64i_v"(target: u32, index: u32, data: *mut i64) -> ();
    glGetInteger64v = "glGetInteger64v"(pname: u32, data: *mut i64) -> ();
    glGetIntegeri_v = "glGetIntegeri_v"(target: u32, index: u32, data: *mut i32) -> ();
    glGetMultisamplefv = "glGetMultisamplefv"(pname: u32, index: u32, val: *mut f32) -> ();
    glGetQueryObjecti64v = "glGetQueryObjecti64v"(id: u32, pname: u32, params: *mut i64) -> ();
    glGetQueryObjectui64v = "glGetQueryObjectui64v"(id: u32, pname: u32, params: *mut u64) -> ();
    glGetRenderbufferParameteriv = "glGetRenderbufferParameteriv"(target: u32, pname: u32, params: *mut i32) -> ();
    glGetSamplerParameterIiv = "glGetSamplerParameterIiv"(sampler: u32, pname: u32, params: *mut i32) -> ();
    glGetSamplerParameterIuiv = "glGetSamplerParameterIuiv"(sampler: u32, pname: u32, params: *mut u32) -> ();
    glGetSamplerParameterfv = "glGetSamplerParameterfv"(sampler: u32, pname: u32, params: *mut f32) -> ();
    glGetSamplerParameteriv = "glGetSamplerParameteriv"(sampler: u32, pname: u32, params: *mut i32) -> ();
    glGetStringi = "glGetStringi"(name: u32, index: u32) -> *const u8;
    glGetSynciv = "glGetSynciv"(sync: *mut c_void, pname: u32, count: i32, length: *mut i32, values: *mut i32) -> ();
    glGetTexParameterIiv = "glGetTexParameterIiv"(target: u32, pname: u32, params: *mut i32) -> ();
    glGetTexParameterIuiv = "glGetTexParameterIuiv"(target: u32, pname: u32, params: *mut u32) -> ();
    glGetTransformFeedbackVarying = "glGetTransformFeedbackVarying"(program: u32, index: u32, buf_size: i32, length: *mut i32, size: *mut i32, ty: *mut u32, name: *mut u8) -> ();
    glGetUniformBlockIndex = "glGetUniformBlockIndex"(program: u32, name: *const u8) -> u32;
    glGetUniformIndices = "glGetUniformIndices"(program: u32, count: i32, names: *const *const u8, indices: *mut u32) -> ();
    glGetUniformuiv = "glGetUniformuiv"(program: u32, location: i32, params: *mut u32) -> ();
    glGetVertexAttribIiv = "glGetVertexAttribIiv"(index: u32, pname: u32, params: *mut i32) -> ();
    glGetVertexAttribIuiv = "glGetVertexAttribIuiv"(index: u32, pname: u32, params: *mut u32) -> ();
    glIsEnabledi = "glIsEnabledi"(target: u32, index: u32) -> u8;
    glIsFramebuffer = "glIsFramebuffer"(framebuffer: u32) -> u8;
    glIsRenderbuffer = "glIsRenderbuffer"(renderbuffer: u32) -> u8;
    glIsSampler = "glIsSampler"(sampler: u32) -> u8;
    glIsSync = "glIsSync"(sync: *mut c_void) -> u8;
    glIsVertexArray = "glIsVertexArray"(array: u32) -> u8;
    glMapBufferRange = "glMapBufferRange"(target: u32, offset: isize, length: isize, access: u32) -> *mut c_void;
    glMultiDrawElementsBaseVertex = "glMultiDrawElementsBaseVertex"(mode: u32, count: *const i32, ty: u32, indices: *const *const c_void, drawcount: i32, basevertex: *const i32) -> ();
    glPrimitiveRestartIndex = "glPrimitiveRestartIndex"(index: u32) -> ();
    glProvokingVertex = "glProvokingVertex"(mode: u32) -> ();
    glQueryCounter = "glQueryCounter"(id: u32, target: u32) -> ();
    glRenderbufferStorage = "glRenderbufferStorage"(target: u32, internal: u32, w: i32, h: i32) -> ();
    glRenderbufferStorageEXT = "glRenderbufferStorageEXT"(target: u32, internal: u32, w: i32, h: i32) -> ();
    glRenderbufferStorageMultisample = "glRenderbufferStorageMultisample"(target: u32, samples: i32, internal: u32, w: i32, h: i32) -> ();
    glRenderbufferStorageMultisampleEXT = "glRenderbufferStorageMultisampleEXT"(target: u32, samples: i32, internal: u32, w: i32, h: i32) -> ();
    glSampleMaski = "glSampleMaski"(mask_number: u32, mask: u32) -> ();
    glSamplerParameterIiv = "glSamplerParameterIiv"(sampler: u32, pname: u32, param: *const i32) -> ();
    glSamplerParameterIuiv = "glSamplerParameterIuiv"(sampler: u32, pname: u32, param: *const u32) -> ();
    glSamplerParameterf = "glSamplerParameterf"(sampler: u32, pname: u32, param: f32) -> ();
    glSamplerParameterfv = "glSamplerParameterfv"(sampler: u32, pname: u32, param: *const f32) -> ();
    glSamplerParameteri = "glSamplerParameteri"(sampler: u32, pname: u32, param: i32) -> ();
    glSamplerParameteriv = "glSamplerParameteriv"(sampler: u32, pname: u32, param: *const i32) -> ();
    glTexBuffer = "glTexBuffer"(target: u32, internal: u32, buffer: u32) -> ();
    glTexImage2DMultisample = "glTexImage2DMultisample"(target: u32, samples: i32, internal: u32, w: i32, h: i32, fixed: u8) -> ();
    glTexImage3DMultisample = "glTexImage3DMultisample"(target: u32, samples: i32, internal: u32, w: i32, h: i32, d: i32, fixed: u8) -> ();
    glTexParameterIiv = "glTexParameterIiv"(target: u32, pname: u32, params: *const i32) -> ();
    glTexParameterIuiv = "glTexParameterIuiv"(target: u32, pname: u32, params: *const u32) -> ();
    glTransformFeedbackVaryings = "glTransformFeedbackVaryings"(program: u32, count: i32, varyings: *const *const u8, buffer_mode: u32) -> ();
    glUniform1ui = "glUniform1ui"(loc: i32, v0: u32) -> ();
    glUniform1uiv = "glUniform1uiv"(loc: i32, count: i32, value: *const u32) -> ();
    glUniform2ui = "glUniform2ui"(loc: i32, v0: u32, v1: u32) -> ();
    glUniform2uiv = "glUniform2uiv"(loc: i32, count: i32, value: *const u32) -> ();
    glUniform3ui = "glUniform3ui"(loc: i32, v0: u32, v1: u32, v2: u32) -> ();
    glUniform3uiv = "glUniform3uiv"(loc: i32, count: i32, value: *const u32) -> ();
    glUniform4ui = "glUniform4ui"(loc: i32, v0: u32, v1: u32, v2: u32, v3: u32) -> ();
    glUniform4uiv = "glUniform4uiv"(loc: i32, count: i32, value: *const u32) -> ();
    glUniformBlockBinding = "glUniformBlockBinding"(program: u32, block_index: u32, block_binding: u32) -> ();
    glVertexAttribDivisor = "glVertexAttribDivisor"(index: u32, divisor: u32) -> ();
    glVertexAttribDivisorARB = "glVertexAttribDivisorARB"(index: u32, divisor: u32) -> ();
    glVertexAttribIPointer = "glVertexAttribIPointer"(index: u32, size: i32, ty: u32, stride: i32, pointer: *const c_void) -> ();
    glWaitSync = "glWaitSync"(sync: *mut c_void, flags: u32, timeout: u64) -> ();

    // ---- OpenGL 4.0 - 4.6 & common ARB/EXT/KHR ----
    glBindImageTexture = "glBindImageTexture"(unit: u32, texture: u32, level: i32, layered: u8, layer: i32, access: u32, format: u32) -> ();
    glBindProgramPipeline = "glBindProgramPipeline"(pipeline: u32) -> ();
    glBindTextureUnit = "glBindTextureUnit"(unit: u32, texture: u32) -> ();
    glBindTransformFeedback = "glBindTransformFeedback"(target: u32, id: u32) -> ();
    glBindVertexBuffer = "glBindVertexBuffer"(binding_index: u32, buffer: u32, offset: isize, stride: i32) -> ();
    glBlendEquationSeparatei = "glBlendEquationSeparatei"(buf: u32, mode_rgb: u32, mode_alpha: u32) -> ();
    glBlendEquationi = "glBlendEquationi"(buf: u32, mode: u32) -> ();
    glBlendFuncSeparatei = "glBlendFuncSeparatei"(buf: u32, srgb: u32, drgb: u32, sa: u32, da: u32) -> ();
    glBlendFunci = "glBlendFunci"(buf: u32, sfactor: u32, dfactor: u32) -> ();
    glBufferStorage = "glBufferStorage"(target: u32, size: isize, data: *const c_void, flags: u32) -> ();
    glClearBufferData = "glClearBufferData"(target: u32, internal: u32, format: u32, ty: u32, data: *const c_void) -> ();
    glClearBufferSubData = "glClearBufferSubData"(target: u32, internal: u32, offset: isize, size: isize, format: u32, ty: u32, data: *const c_void) -> ();
    glClearDepthf = "glClearDepthf"(d: f32) -> ();
    glClearTexImage = "glClearTexImage"(texture: u32, level: i32, format: u32, ty: u32, data: *const c_void) -> ();
    glClearTexSubImage = "glClearTexSubImage"(texture: u32, level: i32, xoff: i32, yoff: i32, zoff: i32, w: i32, h: i32, d: i32, format: u32, ty: u32, data: *const c_void) -> ();
    glClipControl = "glClipControl"(origin: u32, depth: u32) -> ();
    glCopyImageSubData = "glCopyImageSubData"(src_name: u32, src_target: u32, src_level: i32, sx: i32, sy: i32, sz: i32, dst_name: u32, dst_target: u32, dst_level: i32, dx: i32, dy: i32, dz: i32, sw: i32, sh: i32, sd: i32) -> ();
    glCreateBuffers = "glCreateBuffers"(n: i32, buffers: *mut u32) -> ();
    glCreateFramebuffers = "glCreateFramebuffers"(n: i32, framebuffers: *mut u32) -> ();
    glCreateProgramPipelines = "glCreateProgramPipelines"(n: i32, pipelines: *mut u32) -> ();
    glCreateRenderbuffers = "glCreateRenderbuffers"(n: i32, renderbuffers: *mut u32) -> ();
    glCreateSamplers = "glCreateSamplers"(n: i32, samplers: *mut u32) -> ();
    glCreateTextures = "glCreateTextures"(target: u32, n: i32, textures: *mut u32) -> ();
    glCreateVertexArrays = "glCreateVertexArrays"(n: i32, arrays: *mut u32) -> ();
    glDebugMessageControl = "glDebugMessageControl"(source: u32, ty: u32, severity: u32, count: i32, ids: *const u32, enabled: u8) -> ();
    glDebugMessageControlARB = "glDebugMessageControlARB"(source: u32, ty: u32, severity: u32, count: i32, ids: *const u32, enabled: u8) -> ();
    glDebugMessageControlKHR = "glDebugMessageControlKHR"(source: u32, ty: u32, severity: u32, count: i32, ids: *const u32, enabled: u8) -> ();
    glDebugMessageInsert = "glDebugMessageInsert"(source: u32, ty: u32, id: u32, severity: u32, length: i32, buf: *const u8) -> ();
    glDebugMessageInsertARB = "glDebugMessageInsertARB"(source: u32, ty: u32, id: u32, severity: u32, length: i32, buf: *const u8) -> ();
    glDebugMessageInsertKHR = "glDebugMessageInsertKHR"(source: u32, ty: u32, id: u32, severity: u32, length: i32, buf: *const u8) -> ();
    glDeleteTransformFeedbacks = "glDeleteTransformFeedbacks"(n: i32, ids: *const u32) -> ();
    glDepthRangeArrayv = "glDepthRangeArrayv"(first: u32, count: i32, v: *const f64) -> ();
    glDepthRangeIndexed = "glDepthRangeIndexed"(index: u32, n: f64, f: f64) -> ();
    glDepthRangef = "glDepthRangef"(n: f32, f: f32) -> ();
    glDispatchCompute = "glDispatchCompute"(nx: u32, ny: u32, nz: u32) -> ();
    glDispatchComputeIndirect = "glDispatchComputeIndirect"(indirect: isize) -> ();
    glDrawArraysIndirect = "glDrawArraysIndirect"(mode: u32, indirect: *const c_void) -> ();
    glDrawArraysInstancedBaseInstance = "glDrawArraysInstancedBaseInstance"(mode: u32, first: i32, count: i32, instancecount: i32, baseinstance: u32) -> ();
    glDrawElementsIndirect = "glDrawElementsIndirect"(mode: u32, ty: u32, indirect: *const c_void) -> ();
    glDrawElementsInstancedBaseInstance = "glDrawElementsInstancedBaseInstance"(mode: u32, count: i32, ty: u32, indices: *const c_void, instancecount: i32, baseinstance: u32) -> ();
    glDrawElementsInstancedBaseVertexBaseInstance = "glDrawElementsInstancedBaseVertexBaseInstance"(mode: u32, count: i32, ty: u32, indices: *const c_void, instancecount: i32, basevertex: i32, baseinstance: u32) -> ();
    glDrawTransformFeedback = "glDrawTransformFeedback"(mode: u32, id: u32) -> ();
    glDrawTransformFeedbackInstanced = "glDrawTransformFeedbackInstanced"(mode: u32, id: u32, instancecount: i32) -> ();
    glGenTransformFeedbacks = "glGenTransformFeedbacks"(n: i32, ids: *mut u32) -> ();
    glGetDebugMessageLog = "glGetDebugMessageLog"(count: u32, buf_size: i32, sources: *mut u32, types: *mut u32, ids: *mut u32, severities: *mut u32, lengths: *mut i32, message_log: *mut u8) -> u32;
    glGetDebugMessageLogKHR = "glGetDebugMessageLogKHR"(count: u32, buf_size: i32, sources: *mut u32, types: *mut u32, ids: *mut u32, severities: *mut u32, lengths: *mut i32, message_log: *mut u8) -> u32;
    glGetPointervKHR = "glGetPointervKHR"(pname: u32, params: *mut *mut c_void) -> ();
    glGetGraphicsResetStatus = "glGetGraphicsResetStatus"() -> u32;
    glGetGraphicsResetStatusARB = "glGetGraphicsResetStatusARB"() -> u32;
    glGetGraphicsResetStatusKHR = "glGetGraphicsResetStatusKHR"() -> u32;
    glGetInternalformativ = "glGetInternalformativ"(target: u32, internal: u32, pname: u32, count: i32, params: *mut i32) -> ();
    glGetProgramBinary = "glGetProgramBinary"(program: u32, buf_size: i32, length: *mut i32, binary_format: *mut u32, binary: *mut c_void) -> ();
    glGetProgramInterfaceiv = "glGetProgramInterfaceiv"(program: u32, interface: u32, pname: u32, params: *mut i32) -> ();
    glGetProgramResourceIndex = "glGetProgramResourceIndex"(program: u32, interface: u32, name: *const u8) -> u32;
    glGetProgramResourceName = "glGetProgramResourceName"(program: u32, interface: u32, index: u32, buf_size: i32, length: *mut i32, name: *mut u8) -> ();
    glGetProgramResourceiv = "glGetProgramResourceiv"(program: u32, interface: u32, index: u32, prop_count: i32, props: *const u32, count: i32, length: *mut i32, params: *mut i32) -> ();
    glGetShaderPrecisionFormat = "glGetShaderPrecisionFormat"(shadertype: u32, precisiontype: u32, range: *mut i32, precision: *mut i32) -> ();
    glInvalidateFramebuffer = "glInvalidateFramebuffer"(target: u32, num: i32, attachments: *const u32) -> ();
    glInvalidateSubFramebuffer = "glInvalidateSubFramebuffer"(target: u32, num: i32, attachments: *const u32, x: i32, y: i32, w: i32, h: i32) -> ();
    glMemoryBarrier = "glMemoryBarrier"(barriers: u32) -> ();
    glMinSampleShading = "glMinSampleShading"(value: f32) -> ();
    glMultiDrawArraysIndirect = "glMultiDrawArraysIndirect"(mode: u32, indirect: *const c_void, drawcount: i32, stride: i32) -> ();
    glMultiDrawElementsIndirect = "glMultiDrawElementsIndirect"(mode: u32, ty: u32, indirect: *const c_void, drawcount: i32, stride: i32) -> ();
    glNamedBufferData = "glNamedBufferData"(buffer: u32, size: isize, data: *const c_void, usage: u32) -> ();
    glNamedBufferStorage = "glNamedBufferStorage"(buffer: u32, size: isize, data: *const c_void, flags: u32) -> ();
    glNamedBufferSubData = "glNamedBufferSubData"(buffer: u32, offset: isize, size: isize, data: *const c_void) -> ();
    glObjectLabel = "glObjectLabel"(identifier: u32, name: u32, length: i32, label: *const u8) -> ();
    glObjectLabelKHR = "glObjectLabelKHR"(identifier: u32, name: u32, length: i32, label: *const u8) -> ();
    glPatchParameterfv = "glPatchParameterfv"(pname: u32, values: *const f32) -> ();
    glPatchParameteri = "glPatchParameteri"(pname: u32, value: i32) -> ();
    glPopDebugGroup = "glPopDebugGroup"() -> ();
    glPopDebugGroupKHR = "glPopDebugGroupKHR"() -> ();
    glProgramBinary = "glProgramBinary"(program: u32, binary_format: u32, binary: *const c_void, length: i32) -> ();
    glProgramParameteri = "glProgramParameteri"(program: u32, pname: u32, value: i32) -> ();
    glPushDebugGroup = "glPushDebugGroup"(source: u32, id: u32, length: i32, message: *const u8) -> ();
    glPushDebugGroupKHR = "glPushDebugGroupKHR"(source: u32, id: u32, length: i32, message: *const u8) -> ();
    glReadnPixels = "glReadnPixels"(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, buf_size: i32, data: *mut c_void) -> ();
    glReadnPixelsKHR = "glReadnPixelsKHR"(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, buf_size: i32, data: *mut c_void) -> ();
    glReleaseShaderCompiler = "glReleaseShaderCompiler"() -> ();
    glScissorArrayv = "glScissorArrayv"(first: u32, count: i32, v: *const i32) -> ();
    glScissorIndexed = "glScissorIndexed"(index: u32, left: i32, bottom: i32, w: i32, h: i32) -> ();
    glScissorIndexedv = "glScissorIndexedv"(index: u32, v: *const i32) -> ();
    glShaderBinary = "glShaderBinary"(count: i32, shaders: *const u32, binary_format: u32, binary: *const c_void, length: i32) -> ();
    glShaderStorageBlockBinding = "glShaderStorageBlockBinding"(program: u32, index: u32, binding: u32) -> ();
    glTexStorage1D = "glTexStorage1D"(target: u32, levels: i32, internal: u32, w: i32) -> ();
    glTexStorage2D = "glTexStorage2D"(target: u32, levels: i32, internal: u32, w: i32, h: i32) -> ();
    glTexStorage2DMultisample = "glTexStorage2DMultisample"(target: u32, samples: i32, internal: u32, w: i32, h: i32, fixed: u8) -> ();
    glTexStorage3D = "glTexStorage3D"(target: u32, levels: i32, internal: u32, w: i32, h: i32, d: i32) -> ();
    glTexStorage3DMultisample = "glTexStorage3DMultisample"(target: u32, samples: i32, internal: u32, w: i32, h: i32, d: i32, fixed: u8) -> ();
    glTextureBarrier = "glTextureBarrier"() -> ();
    glTextureParameterf = "glTextureParameterf"(texture: u32, pname: u32, param: f32) -> ();
    glTextureParameteri = "glTextureParameteri"(texture: u32, pname: u32, param: i32) -> ();
    glTextureStorage2D = "glTextureStorage2D"(texture: u32, levels: i32, internal: u32, w: i32, h: i32) -> ();
    glTextureSubImage2D = "glTextureSubImage2D"(texture: u32, level: i32, xoff: i32, yoff: i32, w: i32, h: i32, format: u32, ty: u32, pixels: *const c_void) -> ();
    glVertexAttribBinding = "glVertexAttribBinding"(attrib_index: u32, binding_index: u32) -> ();
    glVertexAttribFormat = "glVertexAttribFormat"(attrib_index: u32, size: i32, ty: u32, normalized: u8, relative_offset: u32) -> ();
    glVertexAttribIFormat = "glVertexAttribIFormat"(attrib_index: u32, size: i32, ty: u32, relative_offset: u32) -> ();
    glVertexBindingDivisor = "glVertexBindingDivisor"(binding_index: u32, divisor: u32) -> ();
    glViewportArrayv = "glViewportArrayv"(first: u32, count: i32, v: *const f32) -> ();
    glViewportIndexedf = "glViewportIndexedf"(index: u32, x: f32, y: f32, w: f32, h: f32) -> ();
    glViewportIndexedfv = "glViewportIndexedfv"(index: u32, v: *const f32) -> ();

    // ---- OpenGL 4.x Core / DSA / Separate Shaders / ARB / EXT / KHR / NV / OES (Skia & modern toolkits) ----
    glActiveShaderProgram = "glActiveShaderProgram"(pipeline: u32, program: u32) -> ();
    glBeginQueryIndexed = "glBeginQueryIndexed"(target: u32, index: u32, id: u32) -> ();
    glBindBuffersBase = "glBindBuffersBase"(target: u32, first: u32, count: i32, buffers: *const u32) -> ();
    glBindBuffersRange = "glBindBuffersRange"(target: u32, first: u32, count: i32, buffers: *const u32, offsets: *const isize, sizes: *const isize) -> ();
    glBindImageTextures = "glBindImageTextures"(first: u32, count: i32, textures: *const u32) -> ();
    glBindSamplers = "glBindSamplers"(first: u32, count: i32, samplers: *const u32) -> ();
    glBindTextures = "glBindTextures"(first: u32, count: i32, textures: *const u32) -> ();
    glBindVertexBuffers = "glBindVertexBuffers"(first: u32, count: i32, buffers: *const u32, offsets: *const isize, strides: *const i32) -> ();
    glBlendBarrierKHR = "glBlendBarrierKHR"() -> ();
    glBlitNamedFramebuffer = "glBlitNamedFramebuffer"(readFramebuffer: u32, drawFramebuffer: u32, srcX0: i32, srcY0: i32, srcX1: i32, srcY1: i32, dstX0: i32, dstY0: i32, dstX1: i32, dstY1: i32, mask: u32, filter: u32) -> ();
    glCheckNamedFramebufferStatus = "glCheckNamedFramebufferStatus"(framebuffer: u32, target: u32) -> u32;
    glClearNamedBufferData = "glClearNamedBufferData"(buffer: u32, internalformat: u32, format: u32, type_: u32, data: *const c_void) -> ();
    glClearNamedBufferSubData = "glClearNamedBufferSubData"(buffer: u32, internalformat: u32, offset: isize, size: isize, format: u32, type_: u32, data: *const c_void) -> ();
    glClearNamedFramebufferfi = "glClearNamedFramebufferfi"(framebuffer: u32, buffer: u32, drawbuffer: i32, depth: f32, stencil: i32) -> ();
    glClearNamedFramebufferfv = "glClearNamedFramebufferfv"(framebuffer: u32, buffer: u32, drawbuffer: i32, value: *const f32) -> ();
    glClearNamedFramebufferiv = "glClearNamedFramebufferiv"(framebuffer: u32, buffer: u32, drawbuffer: i32, value: *const i32) -> ();
    glClearNamedFramebufferuiv = "glClearNamedFramebufferuiv"(framebuffer: u32, buffer: u32, drawbuffer: i32, value: *const u32) -> ();
    glColorP3ui = "glColorP3ui"(type_: u32, color: u32) -> ();
    glColorP3uiv = "glColorP3uiv"(type_: u32, color: *const u32) -> ();
    glColorP4ui = "glColorP4ui"(type_: u32, color: u32) -> ();
    glColorP4uiv = "glColorP4uiv"(type_: u32, color: *const u32) -> ();
    glCompressedTextureSubImage1D = "glCompressedTextureSubImage1D"(texture: u32, level: i32, xoffset: i32, width: i32, format: u32, imageSize: i32, data: *const c_void) -> ();
    glCompressedTextureSubImage2D = "glCompressedTextureSubImage2D"(texture: u32, level: i32, xoffset: i32, yoffset: i32, width: i32, height: i32, format: u32, imageSize: i32, data: *const c_void) -> ();
    glCompressedTextureSubImage3D = "glCompressedTextureSubImage3D"(texture: u32, level: i32, xoffset: i32, yoffset: i32, zoffset: i32, width: i32, height: i32, depth: i32, format: u32, imageSize: i32, data: *const c_void) -> ();
    glCopyNamedBufferSubData = "glCopyNamedBufferSubData"(readBuffer: u32, writeBuffer: u32, readOffset: isize, writeOffset: isize, size: isize) -> ();
    glCopyTextureSubImage1D = "glCopyTextureSubImage1D"(texture: u32, level: i32, xoffset: i32, x: i32, y: i32, width: i32) -> ();
    glCopyTextureSubImage2D = "glCopyTextureSubImage2D"(texture: u32, level: i32, xoffset: i32, yoffset: i32, x: i32, y: i32, width: i32, height: i32) -> ();
    glCopyTextureSubImage3D = "glCopyTextureSubImage3D"(texture: u32, level: i32, xoffset: i32, yoffset: i32, zoffset: i32, x: i32, y: i32, width: i32, height: i32) -> ();
    glCreateQueries = "glCreateQueries"(target: u32, n: i32, ids: *mut u32) -> ();
    glCreateShaderProgramv = "glCreateShaderProgramv"(type_: u32, count: i32, strings: *const *const u8) -> u32;
    glCreateTransformFeedbacks = "glCreateTransformFeedbacks"(n: i32, ids: *mut u32) -> ();
    glDeleteProgramPipelines = "glDeleteProgramPipelines"(n: i32, pipelines: *const u32) -> ();
    glDisableVertexArrayAttrib = "glDisableVertexArrayAttrib"(vaobj: u32, index: u32) -> ();
    glDrawRangeElementsBaseVertex = "glDrawRangeElementsBaseVertex"(mode: u32, start: u32, end: u32, count: i32, type_: u32, indices: *const c_void, basevertex: i32) -> ();
    glDrawRangeElementsBaseVertexEXT = "glDrawRangeElementsBaseVertexEXT"(mode: u32, start: u32, end: u32, count: i32, type_: u32, indices: *const c_void, basevertex: i32) -> ();
    glDrawRangeElementsBaseVertexOES = "glDrawRangeElementsBaseVertexOES"(mode: u32, start: u32, end: u32, count: i32, type_: u32, indices: *const c_void, basevertex: i32) -> ();
    glDrawTransformFeedbackStream = "glDrawTransformFeedbackStream"(mode: u32, id: u32, stream: u32) -> ();
    glDrawTransformFeedbackStreamInstanced = "glDrawTransformFeedbackStreamInstanced"(mode: u32, id: u32, stream: u32, instancecount: i32) -> ();
    glEnableVertexArrayAttrib = "glEnableVertexArrayAttrib"(vaobj: u32, index: u32) -> ();
    glEndQueryIndexed = "glEndQueryIndexed"(target: u32, index: u32) -> ();
    glFlushMappedNamedBufferRange = "glFlushMappedNamedBufferRange"(buffer: u32, offset: isize, length: isize) -> ();
    glFramebufferParameteri = "glFramebufferParameteri"(target: u32, pname: u32, param: i32) -> ();
    glGenProgramPipelines = "glGenProgramPipelines"(n: i32, pipelines: *mut u32) -> ();
    glGenerateTextureMipmap = "glGenerateTextureMipmap"(texture: u32) -> ();
    glGetActiveAtomicCounterBufferiv = "glGetActiveAtomicCounterBufferiv"(program: u32, bufferIndex: u32, pname: u32, params: *mut i32) -> ();
    glGetActiveSubroutineName = "glGetActiveSubroutineName"(program: u32, shadertype: u32, index: u32, bufSize: i32, length: *mut i32, name: *mut u8) -> ();
    glGetActiveSubroutineUniformName = "glGetActiveSubroutineUniformName"(program: u32, shadertype: u32, index: u32, bufSize: i32, length: *mut i32, name: *mut u8) -> ();
    glGetActiveSubroutineUniformiv = "glGetActiveSubroutineUniformiv"(program: u32, shadertype: u32, index: u32, pname: u32, values: *mut i32) -> ();
    glGetCompressedTextureImage = "glGetCompressedTextureImage"(texture: u32, level: i32, bufSize: i32, pixels: *mut c_void) -> ();
    glGetCompressedTextureSubImage = "glGetCompressedTextureSubImage"(texture: u32, level: i32, xoffset: i32, yoffset: i32, zoffset: i32, width: i32, height: i32, depth: i32, bufSize: i32, pixels: *mut c_void) -> ();
    glGetDoubleIndexedvEXT = "glGetDoubleIndexedvEXT"(target: u32, index: u32, data: *mut f64) -> ();
    glGetDoublei_v = "glGetDoublei_v"(target: u32, index: u32, data: *mut f64) -> ();
    glGetDoublei_vEXT = "glGetDoublei_vEXT"(pname: u32, index: u32, params: *mut f64) -> ();
    glGetFloatIndexedvEXT = "glGetFloatIndexedvEXT"(target: u32, index: u32, data: *mut f32) -> ();
    glGetFloati_v = "glGetFloati_v"(target: u32, index: u32, data: *mut f32) -> ();
    glGetFloati_vEXT = "glGetFloati_vEXT"(pname: u32, index: u32, params: *mut f32) -> ();
    glGetFloati_vNV = "glGetFloati_vNV"(target: u32, index: u32, data: *mut f32) -> ();
    glGetFloati_vOES = "glGetFloati_vOES"(target: u32, index: u32, data: *mut f32) -> ();
    glGetFramebufferParameteriv = "glGetFramebufferParameteriv"(target: u32, pname: u32, params: *mut i32) -> ();
    glGetInternalformati64v = "glGetInternalformati64v"(target: u32, internalformat: u32, pname: u32, count: i32, params: *mut i64) -> ();
    glGetNamedBufferParameteri64v = "glGetNamedBufferParameteri64v"(buffer: u32, pname: u32, params: *mut i64) -> ();
    glGetNamedBufferParameteriv = "glGetNamedBufferParameteriv"(buffer: u32, pname: u32, params: *mut i32) -> ();
    glGetNamedBufferPointerv = "glGetNamedBufferPointerv"(buffer: u32, pname: u32, params: *mut *mut c_void) -> ();
    glGetNamedBufferSubData = "glGetNamedBufferSubData"(buffer: u32, offset: isize, size: isize, data: *mut c_void) -> ();
    glGetNamedFramebufferAttachmentParameteriv = "glGetNamedFramebufferAttachmentParameteriv"(framebuffer: u32, attachment: u32, pname: u32, params: *mut i32) -> ();
    glGetNamedFramebufferParameteriv = "glGetNamedFramebufferParameteriv"(framebuffer: u32, pname: u32, param: *mut i32) -> ();
    glGetNamedRenderbufferParameteriv = "glGetNamedRenderbufferParameteriv"(renderbuffer: u32, pname: u32, params: *mut i32) -> ();
    glGetObjectLabel = "glGetObjectLabel"(identifier: u32, name: u32, bufSize: i32, length: *mut i32, label: *mut u8) -> ();
    glGetObjectLabelKHR = "glGetObjectLabelKHR"(identifier: u32, name: u32, bufSize: i32, length: *mut i32, label: *mut u8) -> ();
    glGetObjectPtrLabel = "glGetObjectPtrLabel"(ptr: *const c_void, bufSize: i32, length: *mut i32, label: *mut u8) -> ();
    glGetObjectPtrLabelKHR = "glGetObjectPtrLabelKHR"(ptr: *const c_void, bufSize: i32, length: *mut i32, label: *mut u8) -> ();
    glGetProgramPipelineInfoLog = "glGetProgramPipelineInfoLog"(pipeline: u32, bufSize: i32, length: *mut i32, infoLog: *mut u8) -> ();
    glGetProgramPipelineiv = "glGetProgramPipelineiv"(pipeline: u32, pname: u32, params: *mut i32) -> ();
    glGetProgramResourceLocation = "glGetProgramResourceLocation"(program: u32, programInterface: u32, name: *const u8) -> i32;
    glGetProgramResourceLocationIndex = "glGetProgramResourceLocationIndex"(program: u32, programInterface: u32, name: *const u8) -> i32;
    glGetProgramStageiv = "glGetProgramStageiv"(program: u32, shadertype: u32, pname: u32, values: *mut i32) -> ();
    glGetQueryBufferObjecti64v = "glGetQueryBufferObjecti64v"(id: u32, buffer: u32, pname: u32, offset: isize) -> ();
    glGetQueryBufferObjectiv = "glGetQueryBufferObjectiv"(id: u32, buffer: u32, pname: u32, offset: isize) -> ();
    glGetQueryBufferObjectui64v = "glGetQueryBufferObjectui64v"(id: u32, buffer: u32, pname: u32, offset: isize) -> ();
    glGetQueryBufferObjectuiv = "glGetQueryBufferObjectuiv"(id: u32, buffer: u32, pname: u32, offset: isize) -> ();
    glGetQueryIndexediv = "glGetQueryIndexediv"(target: u32, index: u32, pname: u32, params: *mut i32) -> ();
    glGetSubroutineIndex = "glGetSubroutineIndex"(program: u32, shadertype: u32, name: *const u8) -> u32;
    glGetSubroutineUniformLocation = "glGetSubroutineUniformLocation"(program: u32, shadertype: u32, name: *const u8) -> i32;
    glGetTextureImage = "glGetTextureImage"(texture: u32, level: i32, format: u32, type_: u32, bufSize: i32, pixels: *mut c_void) -> ();
    glGetTextureLevelParameterfv = "glGetTextureLevelParameterfv"(texture: u32, level: i32, pname: u32, params: *mut f32) -> ();
    glGetTextureLevelParameteriv = "glGetTextureLevelParameteriv"(texture: u32, level: i32, pname: u32, params: *mut i32) -> ();
    glGetTextureParameterIiv = "glGetTextureParameterIiv"(texture: u32, pname: u32, params: *mut i32) -> ();
    glGetTextureParameterIuiv = "glGetTextureParameterIuiv"(texture: u32, pname: u32, params: *mut u32) -> ();
    glGetTextureParameterfv = "glGetTextureParameterfv"(texture: u32, pname: u32, params: *mut f32) -> ();
    glGetTextureParameteriv = "glGetTextureParameteriv"(texture: u32, pname: u32, params: *mut i32) -> ();
    glGetTextureSubImage = "glGetTextureSubImage"(texture: u32, level: i32, xoffset: i32, yoffset: i32, zoffset: i32, width: i32, height: i32, depth: i32, format: u32, type_: u32, bufSize: i32, pixels: *mut c_void) -> ();
    glGetTransformFeedbacki64_v = "glGetTransformFeedbacki64_v"(xfb: u32, pname: u32, index: u32, param: *mut i64) -> ();
    glGetTransformFeedbacki_v = "glGetTransformFeedbacki_v"(xfb: u32, pname: u32, index: u32, param: *mut i32) -> ();
    glGetTransformFeedbackiv = "glGetTransformFeedbackiv"(xfb: u32, pname: u32, param: *mut i32) -> ();
    glGetUniformSubroutineuiv = "glGetUniformSubroutineuiv"(shadertype: u32, location: i32, params: *mut u32) -> ();
    glGetUniformdv = "glGetUniformdv"(program: u32, location: i32, params: *mut f64) -> ();
    glGetVertexArrayIndexed64iv = "glGetVertexArrayIndexed64iv"(vaobj: u32, index: u32, pname: u32, param: *mut i64) -> ();
    glGetVertexArrayIndexediv = "glGetVertexArrayIndexediv"(vaobj: u32, index: u32, pname: u32, param: *mut i32) -> ();
    glGetVertexArrayiv = "glGetVertexArrayiv"(vaobj: u32, pname: u32, param: *mut i32) -> ();
    glGetVertexAttribLdv = "glGetVertexAttribLdv"(index: u32, pname: u32, params: *mut f64) -> ();
    glGetVertexAttribLdvEXT = "glGetVertexAttribLdvEXT"(index: u32, pname: u32, params: *mut f64) -> ();
    glGetnColorTable = "glGetnColorTable"(target: u32, format: u32, type_: u32, bufSize: i32, table: *mut c_void) -> ();
    glGetnCompressedTexImage = "glGetnCompressedTexImage"(target: u32, lod: i32, bufSize: i32, pixels: *mut c_void) -> ();
    glGetnConvolutionFilter = "glGetnConvolutionFilter"(target: u32, format: u32, type_: u32, bufSize: i32, image: *mut c_void) -> ();
    glGetnHistogram = "glGetnHistogram"(target: u32, reset: u8, format: u32, type_: u32, bufSize: i32, values: *mut c_void) -> ();
    glGetnMapdv = "glGetnMapdv"(target: u32, query: u32, bufSize: i32, v: *mut f64) -> ();
    glGetnMapfv = "glGetnMapfv"(target: u32, query: u32, bufSize: i32, v: *mut f32) -> ();
    glGetnMapiv = "glGetnMapiv"(target: u32, query: u32, bufSize: i32, v: *mut i32) -> ();
    glGetnMinmax = "glGetnMinmax"(target: u32, reset: u8, format: u32, type_: u32, bufSize: i32, values: *mut c_void) -> ();
    glGetnPixelMapfv = "glGetnPixelMapfv"(map: u32, bufSize: i32, values: *mut f32) -> ();
    glGetnPixelMapuiv = "glGetnPixelMapuiv"(map: u32, bufSize: i32, values: *mut u32) -> ();
    glGetnPixelMapusv = "glGetnPixelMapusv"(map: u32, bufSize: i32, values: *mut u16) -> ();
    glGetnPolygonStipple = "glGetnPolygonStipple"(bufSize: i32, pattern: *mut u8) -> ();
    glGetnSeparableFilter = "glGetnSeparableFilter"(target: u32, format: u32, type_: u32, rowBufSize: i32, row: *mut c_void, columnBufSize: i32, column: *mut c_void, span: *mut c_void) -> ();
    glGetnTexImage = "glGetnTexImage"(target: u32, level: i32, format: u32, type_: u32, bufSize: i32, pixels: *mut c_void) -> ();
    glGetnUniformdv = "glGetnUniformdv"(program: u32, location: i32, bufSize: i32, params: *mut f64) -> ();
    glGetnUniformfv = "glGetnUniformfv"(program: u32, location: i32, bufSize: i32, params: *mut f32) -> ();
    glGetnUniformfvEXT = "glGetnUniformfvEXT"(program: u32, location: i32, bufSize: i32, params: *mut f32) -> ();
    glGetnUniformfvKHR = "glGetnUniformfvKHR"(program: u32, location: i32, bufSize: i32, params: *mut f32) -> ();
    glGetnUniformiv = "glGetnUniformiv"(program: u32, location: i32, bufSize: i32, params: *mut i32) -> ();
    glGetnUniformivEXT = "glGetnUniformivEXT"(program: u32, location: i32, bufSize: i32, params: *mut i32) -> ();
    glGetnUniformivKHR = "glGetnUniformivKHR"(program: u32, location: i32, bufSize: i32, params: *mut i32) -> ();
    glGetnUniformuiv = "glGetnUniformuiv"(program: u32, location: i32, bufSize: i32, params: *mut u32) -> ();
    glGetnUniformuivKHR = "glGetnUniformuivKHR"(program: u32, location: i32, bufSize: i32, params: *mut u32) -> ();
    glInvalidateBufferData = "glInvalidateBufferData"(buffer: u32) -> ();
    glInvalidateBufferSubData = "glInvalidateBufferSubData"(buffer: u32, offset: isize, length: isize) -> ();
    glInvalidateNamedFramebufferData = "glInvalidateNamedFramebufferData"(framebuffer: u32, numAttachments: i32, attachments: *const u32) -> ();
    glInvalidateNamedFramebufferSubData = "glInvalidateNamedFramebufferSubData"(framebuffer: u32, numAttachments: i32, attachments: *const u32, x: i32, y: i32, width: i32, height: i32) -> ();
    glInvalidateTexImage = "glInvalidateTexImage"(texture: u32, level: i32) -> ();
    glInvalidateTexSubImage = "glInvalidateTexSubImage"(texture: u32, level: i32, xoffset: i32, yoffset: i32, zoffset: i32, width: i32, height: i32, depth: i32) -> ();
    glIsProgramPipeline = "glIsProgramPipeline"(pipeline: u32) -> u8;
    glIsTransformFeedback = "glIsTransformFeedback"(id: u32) -> u8;
    glIsTransformFeedbackNV = "glIsTransformFeedbackNV"(id: u32) -> u8;
    glMapNamedBuffer = "glMapNamedBuffer"(buffer: u32, access: u32) -> *mut c_void;
    glMapNamedBufferRange = "glMapNamedBufferRange"(buffer: u32, offset: isize, length: isize, access: u32) -> *mut c_void;
    glMemoryBarrierByRegion = "glMemoryBarrierByRegion"(barriers: u32) -> ();
    glMultiDrawArraysIndirectCount = "glMultiDrawArraysIndirectCount"(mode: u32, indirect: *const c_void, drawcount: isize, maxdrawcount: i32, stride: i32) -> ();
    glMultiDrawElementsIndirectCount = "glMultiDrawElementsIndirectCount"(mode: u32, type_: u32, indirect: *const c_void, drawcount: isize, maxdrawcount: i32, stride: i32) -> ();
    glMultiTexCoordP1ui = "glMultiTexCoordP1ui"(texture: u32, type_: u32, coords: u32) -> ();
    glMultiTexCoordP1uiv = "glMultiTexCoordP1uiv"(texture: u32, type_: u32, coords: *const u32) -> ();
    glMultiTexCoordP2ui = "glMultiTexCoordP2ui"(texture: u32, type_: u32, coords: u32) -> ();
    glMultiTexCoordP2uiv = "glMultiTexCoordP2uiv"(texture: u32, type_: u32, coords: *const u32) -> ();
    glMultiTexCoordP3ui = "glMultiTexCoordP3ui"(texture: u32, type_: u32, coords: u32) -> ();
    glMultiTexCoordP3uiv = "glMultiTexCoordP3uiv"(texture: u32, type_: u32, coords: *const u32) -> ();
    glMultiTexCoordP4ui = "glMultiTexCoordP4ui"(texture: u32, type_: u32, coords: u32) -> ();
    glMultiTexCoordP4uiv = "glMultiTexCoordP4uiv"(texture: u32, type_: u32, coords: *const u32) -> ();
    glNamedFramebufferDrawBuffer = "glNamedFramebufferDrawBuffer"(framebuffer: u32, buf: u32) -> ();
    glNamedFramebufferDrawBuffers = "glNamedFramebufferDrawBuffers"(framebuffer: u32, n: i32, bufs: *const u32) -> ();
    glNamedFramebufferParameteri = "glNamedFramebufferParameteri"(framebuffer: u32, pname: u32, param: i32) -> ();
    glNamedFramebufferReadBuffer = "glNamedFramebufferReadBuffer"(framebuffer: u32, src: u32) -> ();
    glNamedFramebufferRenderbuffer = "glNamedFramebufferRenderbuffer"(framebuffer: u32, attachment: u32, renderbuffertarget: u32, renderbuffer: u32) -> ();
    glNamedFramebufferTexture = "glNamedFramebufferTexture"(framebuffer: u32, attachment: u32, texture: u32, level: i32) -> ();
    glNamedFramebufferTextureLayer = "glNamedFramebufferTextureLayer"(framebuffer: u32, attachment: u32, texture: u32, level: i32, layer: i32) -> ();
    glNamedRenderbufferStorage = "glNamedRenderbufferStorage"(renderbuffer: u32, internalformat: u32, width: i32, height: i32) -> ();
    glNamedRenderbufferStorageMultisample = "glNamedRenderbufferStorageMultisample"(renderbuffer: u32, samples: i32, internalformat: u32, width: i32, height: i32) -> ();
    glNormalP3ui = "glNormalP3ui"(type_: u32, coords: u32) -> ();
    glNormalP3uiv = "glNormalP3uiv"(type_: u32, coords: *const u32) -> ();
    glObjectPtrLabel = "glObjectPtrLabel"(ptr: *const c_void, length: i32, label: *const u8) -> ();
    glObjectPtrLabelKHR = "glObjectPtrLabelKHR"(ptr: *const c_void, length: i32, label: *const u8) -> ();
    glPauseTransformFeedback = "glPauseTransformFeedback"() -> ();
    glPauseTransformFeedbackNV = "glPauseTransformFeedbackNV"() -> ();
    glPolygonOffsetClamp = "glPolygonOffsetClamp"(factor: f32, units: f32, clamp: f32) -> ();
    glProgramUniform1d = "glProgramUniform1d"(program: u32, location: i32, v0: f64) -> ();
    glProgramUniform1dv = "glProgramUniform1dv"(program: u32, location: i32, count: i32, value: *const f64) -> ();
    glProgramUniform1f = "glProgramUniform1f"(program: u32, location: i32, v0: f32) -> ();
    glProgramUniform1fEXT = "glProgramUniform1fEXT"(program: u32, location: i32, v0: f32) -> ();
    glProgramUniform1fv = "glProgramUniform1fv"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform1fvEXT = "glProgramUniform1fvEXT"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform1i = "glProgramUniform1i"(program: u32, location: i32, v0: i32) -> ();
    glProgramUniform1iEXT = "glProgramUniform1iEXT"(program: u32, location: i32, v0: i32) -> ();
    glProgramUniform1iv = "glProgramUniform1iv"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform1ivEXT = "glProgramUniform1ivEXT"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform1ui = "glProgramUniform1ui"(program: u32, location: i32, v0: u32) -> ();
    glProgramUniform1uiEXT = "glProgramUniform1uiEXT"(program: u32, location: i32, v0: u32) -> ();
    glProgramUniform1uiv = "glProgramUniform1uiv"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform1uivEXT = "glProgramUniform1uivEXT"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform2d = "glProgramUniform2d"(program: u32, location: i32, v0: f64, v1: f64) -> ();
    glProgramUniform2dv = "glProgramUniform2dv"(program: u32, location: i32, count: i32, value: *const f64) -> ();
    glProgramUniform2f = "glProgramUniform2f"(program: u32, location: i32, v0: f32, v1: f32) -> ();
    glProgramUniform2fEXT = "glProgramUniform2fEXT"(program: u32, location: i32, v0: f32, v1: f32) -> ();
    glProgramUniform2fv = "glProgramUniform2fv"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform2fvEXT = "glProgramUniform2fvEXT"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform2i = "glProgramUniform2i"(program: u32, location: i32, v0: i32, v1: i32) -> ();
    glProgramUniform2iEXT = "glProgramUniform2iEXT"(program: u32, location: i32, v0: i32, v1: i32) -> ();
    glProgramUniform2iv = "glProgramUniform2iv"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform2ivEXT = "glProgramUniform2ivEXT"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform2ui = "glProgramUniform2ui"(program: u32, location: i32, v0: u32, v1: u32) -> ();
    glProgramUniform2uiEXT = "glProgramUniform2uiEXT"(program: u32, location: i32, v0: u32, v1: u32) -> ();
    glProgramUniform2uiv = "glProgramUniform2uiv"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform2uivEXT = "glProgramUniform2uivEXT"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform3d = "glProgramUniform3d"(program: u32, location: i32, v0: f64, v1: f64, v2: f64) -> ();
    glProgramUniform3dv = "glProgramUniform3dv"(program: u32, location: i32, count: i32, value: *const f64) -> ();
    glProgramUniform3f = "glProgramUniform3f"(program: u32, location: i32, v0: f32, v1: f32, v2: f32) -> ();
    glProgramUniform3fEXT = "glProgramUniform3fEXT"(program: u32, location: i32, v0: f32, v1: f32, v2: f32) -> ();
    glProgramUniform3fv = "glProgramUniform3fv"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform3fvEXT = "glProgramUniform3fvEXT"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform3i = "glProgramUniform3i"(program: u32, location: i32, v0: i32, v1: i32, v2: i32) -> ();
    glProgramUniform3iEXT = "glProgramUniform3iEXT"(program: u32, location: i32, v0: i32, v1: i32, v2: i32) -> ();
    glProgramUniform3iv = "glProgramUniform3iv"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform3ivEXT = "glProgramUniform3ivEXT"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform3ui = "glProgramUniform3ui"(program: u32, location: i32, v0: u32, v1: u32, v2: u32) -> ();
    glProgramUniform3uiEXT = "glProgramUniform3uiEXT"(program: u32, location: i32, v0: u32, v1: u32, v2: u32) -> ();
    glProgramUniform3uiv = "glProgramUniform3uiv"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform3uivEXT = "glProgramUniform3uivEXT"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform4d = "glProgramUniform4d"(program: u32, location: i32, v0: f64, v1: f64, v2: f64, v3: f64) -> ();
    glProgramUniform4dv = "glProgramUniform4dv"(program: u32, location: i32, count: i32, value: *const f64) -> ();
    glProgramUniform4f = "glProgramUniform4f"(program: u32, location: i32, v0: f32, v1: f32, v2: f32, v3: f32) -> ();
    glProgramUniform4fEXT = "glProgramUniform4fEXT"(program: u32, location: i32, v0: f32, v1: f32, v2: f32, v3: f32) -> ();
    glProgramUniform4fv = "glProgramUniform4fv"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform4fvEXT = "glProgramUniform4fvEXT"(program: u32, location: i32, count: i32, value: *const f32) -> ();
    glProgramUniform4i = "glProgramUniform4i"(program: u32, location: i32, v0: i32, v1: i32, v2: i32, v3: i32) -> ();
    glProgramUniform4iEXT = "glProgramUniform4iEXT"(program: u32, location: i32, v0: i32, v1: i32, v2: i32, v3: i32) -> ();
    glProgramUniform4iv = "glProgramUniform4iv"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform4ivEXT = "glProgramUniform4ivEXT"(program: u32, location: i32, count: i32, value: *const i32) -> ();
    glProgramUniform4ui = "glProgramUniform4ui"(program: u32, location: i32, v0: u32, v1: u32, v2: u32, v3: u32) -> ();
    glProgramUniform4uiEXT = "glProgramUniform4uiEXT"(program: u32, location: i32, v0: u32, v1: u32, v2: u32, v3: u32) -> ();
    glProgramUniform4uiv = "glProgramUniform4uiv"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniform4uivEXT = "glProgramUniform4uivEXT"(program: u32, location: i32, count: i32, value: *const u32) -> ();
    glProgramUniformMatrix2dv = "glProgramUniformMatrix2dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix2fv = "glProgramUniformMatrix2fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix2fvEXT = "glProgramUniformMatrix2fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix2x3dv = "glProgramUniformMatrix2x3dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix2x3fv = "glProgramUniformMatrix2x3fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix2x3fvEXT = "glProgramUniformMatrix2x3fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix2x4dv = "glProgramUniformMatrix2x4dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix2x4fv = "glProgramUniformMatrix2x4fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix2x4fvEXT = "glProgramUniformMatrix2x4fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix3dv = "glProgramUniformMatrix3dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix3fv = "glProgramUniformMatrix3fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix3fvEXT = "glProgramUniformMatrix3fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix3x2dv = "glProgramUniformMatrix3x2dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix3x2fv = "glProgramUniformMatrix3x2fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix3x2fvEXT = "glProgramUniformMatrix3x2fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix3x4dv = "glProgramUniformMatrix3x4dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix3x4fv = "glProgramUniformMatrix3x4fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix3x4fvEXT = "glProgramUniformMatrix3x4fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix4dv = "glProgramUniformMatrix4dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix4fv = "glProgramUniformMatrix4fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix4fvEXT = "glProgramUniformMatrix4fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix4x2dv = "glProgramUniformMatrix4x2dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix4x2fv = "glProgramUniformMatrix4x2fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix4x2fvEXT = "glProgramUniformMatrix4x2fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix4x3dv = "glProgramUniformMatrix4x3dv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glProgramUniformMatrix4x3fv = "glProgramUniformMatrix4x3fv"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glProgramUniformMatrix4x3fvEXT = "glProgramUniformMatrix4x3fvEXT"(program: u32, location: i32, count: i32, transpose: u8, value: *const f32) -> ();
    glResumeTransformFeedback = "glResumeTransformFeedback"() -> ();
    glResumeTransformFeedbackNV = "glResumeTransformFeedbackNV"() -> ();
    glSecondaryColorP3ui = "glSecondaryColorP3ui"(type_: u32, color: u32) -> ();
    glSecondaryColorP3uiv = "glSecondaryColorP3uiv"(type_: u32, color: *const u32) -> ();
    glSpecializeShader = "glSpecializeShader"(shader: u32, pEntryPoint: *const u8, numSpecializationConstants: u32, pConstantIndex: *const u32, pConstantValue: *const u32) -> ();
    glTexBufferRange = "glTexBufferRange"(target: u32, internalformat: u32, buffer: u32, offset: isize, size: isize) -> ();
    glTexBufferRangeEXT = "glTexBufferRangeEXT"(target: u32, internalformat: u32, buffer: u32, offset: isize, size: isize) -> ();
    glTexBufferRangeOES = "glTexBufferRangeOES"(target: u32, internalformat: u32, buffer: u32, offset: isize, size: isize) -> ();
    glTexCoordP1ui = "glTexCoordP1ui"(type_: u32, coords: u32) -> ();
    glTexCoordP1uiv = "glTexCoordP1uiv"(type_: u32, coords: *const u32) -> ();
    glTexCoordP2ui = "glTexCoordP2ui"(type_: u32, coords: u32) -> ();
    glTexCoordP2uiv = "glTexCoordP2uiv"(type_: u32, coords: *const u32) -> ();
    glTexCoordP3ui = "glTexCoordP3ui"(type_: u32, coords: u32) -> ();
    glTexCoordP3uiv = "glTexCoordP3uiv"(type_: u32, coords: *const u32) -> ();
    glTexCoordP4ui = "glTexCoordP4ui"(type_: u32, coords: u32) -> ();
    glTexCoordP4uiv = "glTexCoordP4uiv"(type_: u32, coords: *const u32) -> ();
    glTextureBuffer = "glTextureBuffer"(texture: u32, internalformat: u32, buffer: u32) -> ();
    glTextureBufferRange = "glTextureBufferRange"(texture: u32, internalformat: u32, buffer: u32, offset: isize, size: isize) -> ();
    glTextureParameterIiv = "glTextureParameterIiv"(texture: u32, pname: u32, params: *const i32) -> ();
    glTextureParameterIuiv = "glTextureParameterIuiv"(texture: u32, pname: u32, params: *const u32) -> ();
    glTextureParameterfv = "glTextureParameterfv"(texture: u32, pname: u32, param: *const f32) -> ();
    glTextureParameteriv = "glTextureParameteriv"(texture: u32, pname: u32, param: *const i32) -> ();
    glTextureStorage1D = "glTextureStorage1D"(texture: u32, levels: i32, internalformat: u32, width: i32) -> ();
    glTextureStorage2DMultisample = "glTextureStorage2DMultisample"(texture: u32, samples: i32, internalformat: u32, width: i32, height: i32, fixedsamplelocations: u8) -> ();
    glTextureStorage3D = "glTextureStorage3D"(texture: u32, levels: i32, internalformat: u32, width: i32, height: i32, depth: i32) -> ();
    glTextureStorage3DMultisample = "glTextureStorage3DMultisample"(texture: u32, samples: i32, internalformat: u32, width: i32, height: i32, depth: i32, fixedsamplelocations: u8) -> ();
    glTextureSubImage1D = "glTextureSubImage1D"(texture: u32, level: i32, xoffset: i32, width: i32, format: u32, type_: u32, pixels: *const c_void) -> ();
    glTextureSubImage3D = "glTextureSubImage3D"(texture: u32, level: i32, xoffset: i32, yoffset: i32, zoffset: i32, width: i32, height: i32, depth: i32, format: u32, type_: u32, pixels: *const c_void) -> ();
    glTextureView = "glTextureView"(texture: u32, target: u32, origtexture: u32, internalformat: u32, minlevel: u32, numlevels: u32, minlayer: u32, numlayers: u32) -> ();
    glTextureViewEXT = "glTextureViewEXT"(texture: u32, target: u32, origtexture: u32, internalformat: u32, minlevel: u32, numlevels: u32, minlayer: u32, numlayers: u32) -> ();
    glTextureViewOES = "glTextureViewOES"(texture: u32, target: u32, origtexture: u32, internalformat: u32, minlevel: u32, numlevels: u32, minlayer: u32, numlayers: u32) -> ();
    glTransformFeedbackBufferBase = "glTransformFeedbackBufferBase"(xfb: u32, index: u32, buffer: u32) -> ();
    glTransformFeedbackBufferRange = "glTransformFeedbackBufferRange"(xfb: u32, index: u32, buffer: u32, offset: isize, size: isize) -> ();
    glUniform1d = "glUniform1d"(location: i32, x: f64) -> ();
    glUniform1dv = "glUniform1dv"(location: i32, count: i32, value: *const f64) -> ();
    glUniform2d = "glUniform2d"(location: i32, x: f64, y: f64) -> ();
    glUniform2dv = "glUniform2dv"(location: i32, count: i32, value: *const f64) -> ();
    glUniform3d = "glUniform3d"(location: i32, x: f64, y: f64, z: f64) -> ();
    glUniform3dv = "glUniform3dv"(location: i32, count: i32, value: *const f64) -> ();
    glUniform4d = "glUniform4d"(location: i32, x: f64, y: f64, z: f64, w: f64) -> ();
    glUniform4dv = "glUniform4dv"(location: i32, count: i32, value: *const f64) -> ();
    glUniformMatrix2dv = "glUniformMatrix2dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix2x3dv = "glUniformMatrix2x3dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix2x4dv = "glUniformMatrix2x4dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix3dv = "glUniformMatrix3dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix3x2dv = "glUniformMatrix3x2dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix3x4dv = "glUniformMatrix3x4dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix4dv = "glUniformMatrix4dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix4x2dv = "glUniformMatrix4x2dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformMatrix4x3dv = "glUniformMatrix4x3dv"(location: i32, count: i32, transpose: u8, value: *const f64) -> ();
    glUniformSubroutinesuiv = "glUniformSubroutinesuiv"(shadertype: u32, count: i32, indices: *const u32) -> ();
    glUnmapNamedBuffer = "glUnmapNamedBuffer"(buffer: u32) -> u8;
    glUseProgramStages = "glUseProgramStages"(pipeline: u32, stages: u32, program: u32) -> ();
    glValidateProgramPipeline = "glValidateProgramPipeline"(pipeline: u32) -> ();
    glVertexArrayAttribBinding = "glVertexArrayAttribBinding"(vaobj: u32, attribindex: u32, bindingindex: u32) -> ();
    glVertexArrayAttribFormat = "glVertexArrayAttribFormat"(vaobj: u32, attribindex: u32, size: i32, type_: u32, normalized: u8, relativeoffset: u32) -> ();
    glVertexArrayAttribIFormat = "glVertexArrayAttribIFormat"(vaobj: u32, attribindex: u32, size: i32, type_: u32, relativeoffset: u32) -> ();
    glVertexArrayAttribLFormat = "glVertexArrayAttribLFormat"(vaobj: u32, attribindex: u32, size: i32, type_: u32, relativeoffset: u32) -> ();
    glVertexArrayBindingDivisor = "glVertexArrayBindingDivisor"(vaobj: u32, bindingindex: u32, divisor: u32) -> ();
    glVertexArrayElementBuffer = "glVertexArrayElementBuffer"(vaobj: u32, buffer: u32) -> ();
    glVertexArrayVertexBuffer = "glVertexArrayVertexBuffer"(vaobj: u32, bindingindex: u32, buffer: u32, offset: isize, stride: i32) -> ();
    glVertexArrayVertexBuffers = "glVertexArrayVertexBuffers"(vaobj: u32, first: u32, count: i32, buffers: *const u32, offsets: *const isize, strides: *const i32) -> ();
    glVertexAttrib1d = "glVertexAttrib1d"(index: u32, x: f64) -> ();
    glVertexAttrib1dARB = "glVertexAttrib1dARB"(index: u32, x: f64) -> ();
    glVertexAttrib1dNV = "glVertexAttrib1dNV"(index: u32, x: f64) -> ();
    glVertexAttrib1dv = "glVertexAttrib1dv"(index: u32, v: *const f64) -> ();
    glVertexAttrib1dvARB = "glVertexAttrib1dvARB"(index: u32, v: *const f64) -> ();
    glVertexAttrib1dvNV = "glVertexAttrib1dvNV"(index: u32, v: *const f64) -> ();
    glVertexAttrib1s = "glVertexAttrib1s"(index: u32, x: i16) -> ();
    glVertexAttrib1sARB = "glVertexAttrib1sARB"(index: u32, x: i16) -> ();
    glVertexAttrib1sNV = "glVertexAttrib1sNV"(index: u32, x: i16) -> ();
    glVertexAttrib1sv = "glVertexAttrib1sv"(index: u32, v: *const i16) -> ();
    glVertexAttrib1svARB = "glVertexAttrib1svARB"(index: u32, v: *const i16) -> ();
    glVertexAttrib1svNV = "glVertexAttrib1svNV"(index: u32, v: *const i16) -> ();
    glVertexAttrib2d = "glVertexAttrib2d"(index: u32, x: f64, y: f64) -> ();
    glVertexAttrib2dARB = "glVertexAttrib2dARB"(index: u32, x: f64, y: f64) -> ();
    glVertexAttrib2dNV = "glVertexAttrib2dNV"(index: u32, x: f64, y: f64) -> ();
    glVertexAttrib2dv = "glVertexAttrib2dv"(index: u32, v: *const f64) -> ();
    glVertexAttrib2dvARB = "glVertexAttrib2dvARB"(index: u32, v: *const f64) -> ();
    glVertexAttrib2dvNV = "glVertexAttrib2dvNV"(index: u32, v: *const f64) -> ();
    glVertexAttrib2s = "glVertexAttrib2s"(index: u32, x: i16, y: i16) -> ();
    glVertexAttrib2sARB = "glVertexAttrib2sARB"(index: u32, x: i16, y: i16) -> ();
    glVertexAttrib2sNV = "glVertexAttrib2sNV"(index: u32, x: i16, y: i16) -> ();
    glVertexAttrib2sv = "glVertexAttrib2sv"(index: u32, v: *const i16) -> ();
    glVertexAttrib2svARB = "glVertexAttrib2svARB"(index: u32, v: *const i16) -> ();
    glVertexAttrib2svNV = "glVertexAttrib2svNV"(index: u32, v: *const i16) -> ();
    glVertexAttrib3d = "glVertexAttrib3d"(index: u32, x: f64, y: f64, z: f64) -> ();
    glVertexAttrib3dARB = "glVertexAttrib3dARB"(index: u32, x: f64, y: f64, z: f64) -> ();
    glVertexAttrib3dNV = "glVertexAttrib3dNV"(index: u32, x: f64, y: f64, z: f64) -> ();
    glVertexAttrib3dv = "glVertexAttrib3dv"(index: u32, v: *const f64) -> ();
    glVertexAttrib3dvARB = "glVertexAttrib3dvARB"(index: u32, v: *const f64) -> ();
    glVertexAttrib3dvNV = "glVertexAttrib3dvNV"(index: u32, v: *const f64) -> ();
    glVertexAttrib3s = "glVertexAttrib3s"(index: u32, x: i16, y: i16, z: i16) -> ();
    glVertexAttrib3sARB = "glVertexAttrib3sARB"(index: u32, x: i16, y: i16, z: i16) -> ();
    glVertexAttrib3sNV = "glVertexAttrib3sNV"(index: u32, x: i16, y: i16, z: i16) -> ();
    glVertexAttrib3sv = "glVertexAttrib3sv"(index: u32, v: *const i16) -> ();
    glVertexAttrib3svARB = "glVertexAttrib3svARB"(index: u32, v: *const i16) -> ();
    glVertexAttrib3svNV = "glVertexAttrib3svNV"(index: u32, v: *const i16) -> ();
    glVertexAttrib4Nbv = "glVertexAttrib4Nbv"(index: u32, v: *const i8) -> ();
    glVertexAttrib4NbvARB = "glVertexAttrib4NbvARB"(index: u32, v: *const i8) -> ();
    glVertexAttrib4Niv = "glVertexAttrib4Niv"(index: u32, v: *const i32) -> ();
    glVertexAttrib4NivARB = "glVertexAttrib4NivARB"(index: u32, v: *const i32) -> ();
    glVertexAttrib4Nsv = "glVertexAttrib4Nsv"(index: u32, v: *const i16) -> ();
    glVertexAttrib4NsvARB = "glVertexAttrib4NsvARB"(index: u32, v: *const i16) -> ();
    glVertexAttrib4Nub = "glVertexAttrib4Nub"(index: u32, x: u8, y: u8, z: u8, w: u8) -> ();
    glVertexAttrib4NubARB = "glVertexAttrib4NubARB"(index: u32, x: u8, y: u8, z: u8, w: u8) -> ();
    glVertexAttrib4Nubv = "glVertexAttrib4Nubv"(index: u32, v: *const u8) -> ();
    glVertexAttrib4NubvARB = "glVertexAttrib4NubvARB"(index: u32, v: *const u8) -> ();
    glVertexAttrib4Nuiv = "glVertexAttrib4Nuiv"(index: u32, v: *const u32) -> ();
    glVertexAttrib4NuivARB = "glVertexAttrib4NuivARB"(index: u32, v: *const u32) -> ();
    glVertexAttrib4Nusv = "glVertexAttrib4Nusv"(index: u32, v: *const u16) -> ();
    glVertexAttrib4NusvARB = "glVertexAttrib4NusvARB"(index: u32, v: *const u16) -> ();
    glVertexAttrib4bv = "glVertexAttrib4bv"(index: u32, v: *const i8) -> ();
    glVertexAttrib4bvARB = "glVertexAttrib4bvARB"(index: u32, v: *const i8) -> ();
    glVertexAttrib4d = "glVertexAttrib4d"(index: u32, x: f64, y: f64, z: f64, w: f64) -> ();
    glVertexAttrib4dARB = "glVertexAttrib4dARB"(index: u32, x: f64, y: f64, z: f64, w: f64) -> ();
    glVertexAttrib4dNV = "glVertexAttrib4dNV"(index: u32, x: f64, y: f64, z: f64, w: f64) -> ();
    glVertexAttrib4dv = "glVertexAttrib4dv"(index: u32, v: *const f64) -> ();
    glVertexAttrib4dvARB = "glVertexAttrib4dvARB"(index: u32, v: *const f64) -> ();
    glVertexAttrib4dvNV = "glVertexAttrib4dvNV"(index: u32, v: *const f64) -> ();
    glVertexAttrib4iv = "glVertexAttrib4iv"(index: u32, v: *const i32) -> ();
    glVertexAttrib4ivARB = "glVertexAttrib4ivARB"(index: u32, v: *const i32) -> ();
    glVertexAttrib4s = "glVertexAttrib4s"(index: u32, x: i16, y: i16, z: i16, w: i16) -> ();
    glVertexAttrib4sARB = "glVertexAttrib4sARB"(index: u32, x: i16, y: i16, z: i16, w: i16) -> ();
    glVertexAttrib4sNV = "glVertexAttrib4sNV"(index: u32, x: i16, y: i16, z: i16, w: i16) -> ();
    glVertexAttrib4sv = "glVertexAttrib4sv"(index: u32, v: *const i16) -> ();
    glVertexAttrib4svARB = "glVertexAttrib4svARB"(index: u32, v: *const i16) -> ();
    glVertexAttrib4svNV = "glVertexAttrib4svNV"(index: u32, v: *const i16) -> ();
    glVertexAttrib4ubNV = "glVertexAttrib4ubNV"(index: u32, x: u8, y: u8, z: u8, w: u8) -> ();
    glVertexAttrib4ubv = "glVertexAttrib4ubv"(index: u32, v: *const u8) -> ();
    glVertexAttrib4ubvARB = "glVertexAttrib4ubvARB"(index: u32, v: *const u8) -> ();
    glVertexAttrib4ubvNV = "glVertexAttrib4ubvNV"(index: u32, v: *const u8) -> ();
    glVertexAttrib4uiv = "glVertexAttrib4uiv"(index: u32, v: *const u32) -> ();
    glVertexAttrib4uivARB = "glVertexAttrib4uivARB"(index: u32, v: *const u32) -> ();
    glVertexAttrib4usv = "glVertexAttrib4usv"(index: u32, v: *const u16) -> ();
    glVertexAttrib4usvARB = "glVertexAttrib4usvARB"(index: u32, v: *const u16) -> ();
    glVertexAttribI1i = "glVertexAttribI1i"(index: u32, x: i32) -> ();
    glVertexAttribI1iEXT = "glVertexAttribI1iEXT"(index: u32, x: i32) -> ();
    glVertexAttribI1iv = "glVertexAttribI1iv"(index: u32, v: *const i32) -> ();
    glVertexAttribI1ivEXT = "glVertexAttribI1ivEXT"(index: u32, v: *const i32) -> ();
    glVertexAttribI1ui = "glVertexAttribI1ui"(index: u32, x: u32) -> ();
    glVertexAttribI1uiEXT = "glVertexAttribI1uiEXT"(index: u32, x: u32) -> ();
    glVertexAttribI1uiv = "glVertexAttribI1uiv"(index: u32, v: *const u32) -> ();
    glVertexAttribI1uivEXT = "glVertexAttribI1uivEXT"(index: u32, v: *const u32) -> ();
    glVertexAttribI2i = "glVertexAttribI2i"(index: u32, x: i32, y: i32) -> ();
    glVertexAttribI2iEXT = "glVertexAttribI2iEXT"(index: u32, x: i32, y: i32) -> ();
    glVertexAttribI2iv = "glVertexAttribI2iv"(index: u32, v: *const i32) -> ();
    glVertexAttribI2ivEXT = "glVertexAttribI2ivEXT"(index: u32, v: *const i32) -> ();
    glVertexAttribI2ui = "glVertexAttribI2ui"(index: u32, x: u32, y: u32) -> ();
    glVertexAttribI2uiEXT = "glVertexAttribI2uiEXT"(index: u32, x: u32, y: u32) -> ();
    glVertexAttribI2uiv = "glVertexAttribI2uiv"(index: u32, v: *const u32) -> ();
    glVertexAttribI2uivEXT = "glVertexAttribI2uivEXT"(index: u32, v: *const u32) -> ();
    glVertexAttribI3i = "glVertexAttribI3i"(index: u32, x: i32, y: i32, z: i32) -> ();
    glVertexAttribI3iEXT = "glVertexAttribI3iEXT"(index: u32, x: i32, y: i32, z: i32) -> ();
    glVertexAttribI3iv = "glVertexAttribI3iv"(index: u32, v: *const i32) -> ();
    glVertexAttribI3ivEXT = "glVertexAttribI3ivEXT"(index: u32, v: *const i32) -> ();
    glVertexAttribI3ui = "glVertexAttribI3ui"(index: u32, x: u32, y: u32, z: u32) -> ();
    glVertexAttribI3uiEXT = "glVertexAttribI3uiEXT"(index: u32, x: u32, y: u32, z: u32) -> ();
    glVertexAttribI3uiv = "glVertexAttribI3uiv"(index: u32, v: *const u32) -> ();
    glVertexAttribI3uivEXT = "glVertexAttribI3uivEXT"(index: u32, v: *const u32) -> ();
    glVertexAttribI4bv = "glVertexAttribI4bv"(index: u32, v: *const i8) -> ();
    glVertexAttribI4bvEXT = "glVertexAttribI4bvEXT"(index: u32, v: *const i8) -> ();
    glVertexAttribI4i = "glVertexAttribI4i"(index: u32, x: i32, y: i32, z: i32, w: i32) -> ();
    glVertexAttribI4iEXT = "glVertexAttribI4iEXT"(index: u32, x: i32, y: i32, z: i32, w: i32) -> ();
    glVertexAttribI4iv = "glVertexAttribI4iv"(index: u32, v: *const i32) -> ();
    glVertexAttribI4ivEXT = "glVertexAttribI4ivEXT"(index: u32, v: *const i32) -> ();
    glVertexAttribI4sv = "glVertexAttribI4sv"(index: u32, v: *const i16) -> ();
    glVertexAttribI4svEXT = "glVertexAttribI4svEXT"(index: u32, v: *const i16) -> ();
    glVertexAttribI4ubv = "glVertexAttribI4ubv"(index: u32, v: *const u8) -> ();
    glVertexAttribI4ubvEXT = "glVertexAttribI4ubvEXT"(index: u32, v: *const u8) -> ();
    glVertexAttribI4ui = "glVertexAttribI4ui"(index: u32, x: u32, y: u32, z: u32, w: u32) -> ();
    glVertexAttribI4uiEXT = "glVertexAttribI4uiEXT"(index: u32, x: u32, y: u32, z: u32, w: u32) -> ();
    glVertexAttribI4uiv = "glVertexAttribI4uiv"(index: u32, v: *const u32) -> ();
    glVertexAttribI4uivEXT = "glVertexAttribI4uivEXT"(index: u32, v: *const u32) -> ();
    glVertexAttribI4usv = "glVertexAttribI4usv"(index: u32, v: *const u16) -> ();
    glVertexAttribI4usvEXT = "glVertexAttribI4usvEXT"(index: u32, v: *const u16) -> ();
    glVertexAttribL1d = "glVertexAttribL1d"(index: u32, x: f64) -> ();
    glVertexAttribL1dEXT = "glVertexAttribL1dEXT"(index: u32, x: f64) -> ();
    glVertexAttribL1dv = "glVertexAttribL1dv"(index: u32, v: *const f64) -> ();
    glVertexAttribL1dvEXT = "glVertexAttribL1dvEXT"(index: u32, v: *const f64) -> ();
    glVertexAttribL2d = "glVertexAttribL2d"(index: u32, x: f64, y: f64) -> ();
    glVertexAttribL2dEXT = "glVertexAttribL2dEXT"(index: u32, x: f64, y: f64) -> ();
    glVertexAttribL2dv = "glVertexAttribL2dv"(index: u32, v: *const f64) -> ();
    glVertexAttribL2dvEXT = "glVertexAttribL2dvEXT"(index: u32, v: *const f64) -> ();
    glVertexAttribL3d = "glVertexAttribL3d"(index: u32, x: f64, y: f64, z: f64) -> ();
    glVertexAttribL3dEXT = "glVertexAttribL3dEXT"(index: u32, x: f64, y: f64, z: f64) -> ();
    glVertexAttribL3dv = "glVertexAttribL3dv"(index: u32, v: *const f64) -> ();
    glVertexAttribL3dvEXT = "glVertexAttribL3dvEXT"(index: u32, v: *const f64) -> ();
    glVertexAttribL4d = "glVertexAttribL4d"(index: u32, x: f64, y: f64, z: f64, w: f64) -> ();
    glVertexAttribL4dEXT = "glVertexAttribL4dEXT"(index: u32, x: f64, y: f64, z: f64, w: f64) -> ();
    glVertexAttribL4dv = "glVertexAttribL4dv"(index: u32, v: *const f64) -> ();
    glVertexAttribL4dvEXT = "glVertexAttribL4dvEXT"(index: u32, v: *const f64) -> ();
    glVertexAttribLFormat = "glVertexAttribLFormat"(attribindex: u32, size: i32, type_: u32, relativeoffset: u32) -> ();
    glVertexAttribLPointer = "glVertexAttribLPointer"(index: u32, size: i32, type_: u32, stride: i32, pointer: *const c_void) -> ();
    glVertexAttribLPointerEXT = "glVertexAttribLPointerEXT"(index: u32, size: i32, type_: u32, stride: i32, pointer: *const c_void) -> ();
    glVertexAttribP1ui = "glVertexAttribP1ui"(index: u32, type_: u32, normalized: u8, value: u32) -> ();
    glVertexAttribP1uiv = "glVertexAttribP1uiv"(index: u32, type_: u32, normalized: u8, value: *const u32) -> ();
    glVertexAttribP2ui = "glVertexAttribP2ui"(index: u32, type_: u32, normalized: u8, value: u32) -> ();
    glVertexAttribP2uiv = "glVertexAttribP2uiv"(index: u32, type_: u32, normalized: u8, value: *const u32) -> ();
    glVertexAttribP3ui = "glVertexAttribP3ui"(index: u32, type_: u32, normalized: u8, value: u32) -> ();
    glVertexAttribP3uiv = "glVertexAttribP3uiv"(index: u32, type_: u32, normalized: u8, value: *const u32) -> ();
    glVertexAttribP4ui = "glVertexAttribP4ui"(index: u32, type_: u32, normalized: u8, value: u32) -> ();
    glVertexAttribP4uiv = "glVertexAttribP4uiv"(index: u32, type_: u32, normalized: u8, value: *const u32) -> ();
    glVertexP2ui = "glVertexP2ui"(type_: u32, value: u32) -> ();
    glVertexP2uiv = "glVertexP2uiv"(type_: u32, value: *const u32) -> ();
    glVertexP3ui = "glVertexP3ui"(type_: u32, value: u32) -> ();
    glVertexP3uiv = "glVertexP3uiv"(type_: u32, value: *const u32) -> ();
    glVertexP4ui = "glVertexP4ui"(type_: u32, value: u32) -> ();
    glVertexP4uiv = "glVertexP4uiv"(type_: u32, value: *const u32) -> ();
}

fn resolve_gl_thunk(name: &str) -> Option<usize> {
    gl_thunks::resolve_thunk(name)
}

/// Returns `true` if `sym` is a known `opengl32.dll` WGL or OpenGL export handled by this bridge.
#[must_use]
pub fn is_known_gl_or_wgl_export(sym: &str) -> bool {
    matches!(
        sym,
        "wglCreateContext"
            | "wglDeleteContext"
            | "wglMakeCurrent"
            | "wglGetCurrentContext"
            | "wglGetCurrentDC"
            | "wglGetProcAddress"
            | "wglShareLists"
            | "wglCopyContext"
            | "wglCreateLayerContext"
            | "wglDescribeLayerPlane"
            | "wglGetLayerPaletteEntries"
            | "wglSetLayerPaletteEntries"
            | "wglRealizeLayerPalette"
            | "wglSwapLayerBuffers"
            | "wglUseFontBitmapsA"
            | "wglUseFontBitmapsW"
            | "wglUseFontOutlinesA"
            | "wglUseFontOutlinesW"
    ) || lookup_wgl_ext_proc(sym).is_some()
        || gl_thunks::has_symbol(sym)
}

/// Resolves `opengl32.dll` WGL and OpenGL static exports and `gdi32.dll!SwapBuffers`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    if canonical_dll == GDI32_DLL && sym == "SwapBuffers" {
        return Some(hle_gdi32_swap_buffers as *const () as usize as u64);
    }
    if canonical_dll != OPENGL32_DLL {
        return None;
    }
    let addr: usize = match sym {
        "wglCreateContext" => hle_wgl_create_context as *const () as usize,
        "wglDeleteContext" => hle_wgl_delete_context as *const () as usize,
        "wglMakeCurrent" => hle_wgl_make_current as *const () as usize,
        "wglGetCurrentContext" => hle_wgl_get_current_context as *const () as usize,
        "wglGetCurrentDC" => hle_wgl_get_current_dc as *const () as usize,
        "wglGetProcAddress" => hle_wgl_get_proc_address as *const () as usize,
        "wglShareLists" => hle_wgl_share_lists as *const () as usize,
        "wglCopyContext" => hle_wgl_copy_context as *const () as usize,
        "wglCreateLayerContext" => hle_wgl_create_layer_context as *const () as usize,
        "wglDescribeLayerPlane" => hle_wgl_describe_layer_plane as *const () as usize,
        "wglGetLayerPaletteEntries" => hle_wgl_get_layer_palette_entries as *const () as usize,
        "wglSetLayerPaletteEntries" => hle_wgl_set_layer_palette_entries as *const () as usize,
        "wglRealizeLayerPalette" => hle_wgl_realize_layer_palette as *const () as usize,
        "wglSwapLayerBuffers" => hle_wgl_swap_layer_buffers as *const () as usize,
        "wglUseFontBitmapsA" => hle_wgl_use_font_bitmaps_a as *const () as usize,
        "wglUseFontBitmapsW" => hle_wgl_use_font_bitmaps_w as *const () as usize,
        "wglUseFontOutlinesA" => hle_wgl_use_font_outlines_a as *const () as usize,
        "wglUseFontOutlinesW" => hle_wgl_use_font_outlines_w as *const () as usize,
        _ => {
            if let Some(ext) = lookup_wgl_ext_proc(sym) {
                ext
            } else {
                gl_thunks::static_thunk(sym)?
            }
        }
    };
    Some(addr as u64)
}

// =========================================================================
// Unit & Linux Mesa EGL integration tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    #[test]
    fn wgl_pixel_format_and_extension_queries() {
        let fake_hdc = 0x1234_5678usize as *mut c_void;

        // Invalid handles fail cleanly
        unsafe {
            assert_eq!(hle_wgl_create_context(ptr::null_mut()), ptr::null_mut());
            assert_eq!(hle_wgl_delete_context(ptr::null_mut()), 0);
            assert_eq!(hle_wgl_delete_context(0xDEADusize as *mut c_void), 0);
            assert_eq!(hle_wgl_make_current(ptr::null_mut(), ptr::null_mut()), 1);
            assert_eq!(
                hle_wgl_make_current(fake_hdc, 0xDEADusize as *mut c_void),
                0
            );
            assert!(hle_wgl_get_proc_address(c"glCreateProgram".as_ptr().cast()).is_null());
            assert_eq!(hle_gdi32_swap_buffers(ptr::null_mut()), 0);
            assert_eq!(hle_gdi32_swap_buffers(fake_hdc), 1);
        }

        // Extension strings
        let ext_ptr = unsafe { hle_wgl_get_extensions_string_arb(fake_hdc) };
        let ext_str = unsafe { std::ffi::CStr::from_ptr(ext_ptr.cast::<c_char>()) }
            .to_string_lossy()
            .into_owned();
        assert!(ext_str.contains("WGL_ARB_create_context"));
        assert!(ext_str.contains("WGL_ARB_create_context_profile"));
        assert!(ext_str.contains("WGL_ARB_pixel_format"));
        assert!(ext_str.contains("WGL_EXT_swap_control"));
        assert_eq!(unsafe { hle_wgl_get_extensions_string_ext() }, ext_ptr);

        // ChoosePixelFormatARB + GetPixelFormatAttribivARB + AttribfvARB
        let mut fmt = 0i32;
        let mut count = 0u32;
        unsafe {
            assert_eq!(
                hle_wgl_choose_pixel_format_arb(
                    fake_hdc,
                    ptr::null(),
                    ptr::null(),
                    1,
                    &mut fmt,
                    &mut count,
                ),
                1
            );
        }
        assert_eq!(fmt, 1);
        assert_eq!(count, 1);

        let attrs = [
            WGL_SUPPORT_OPENGL_ARB,
            WGL_DOUBLE_BUFFER_ARB,
            WGL_COLOR_BITS_ARB,
            WGL_DEPTH_BITS_ARB,
            WGL_STENCIL_BITS_ARB,
            WGL_ACCELERATION_ARB,
            WGL_PIXEL_TYPE_ARB,
            WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB,
        ];
        let mut ivals = [0i32; 8];
        let mut fvals = [0f32; 8];
        unsafe {
            assert_eq!(
                hle_wgl_get_pixel_format_attribiv_arb(
                    fake_hdc,
                    1,
                    0,
                    attrs.len() as u32,
                    attrs.as_ptr(),
                    ivals.as_mut_ptr(),
                ),
                1
            );
            assert_eq!(
                hle_wgl_get_pixel_format_attribfv_arb(
                    fake_hdc,
                    1,
                    0,
                    attrs.len() as u32,
                    attrs.as_ptr(),
                    fvals.as_mut_ptr(),
                ),
                1
            );
        }
        assert_eq!(
            ivals,
            [
                1,
                1,
                32,
                24,
                8,
                WGL_FULL_ACCELERATION_ARB,
                WGL_TYPE_RGBA_ARB,
                1
            ]
        );
        assert!((fvals[2] - 32.0).abs() < f32::EPSILON);

        // Static lookup wiring through win64_os_ext::lookup_win64_os_export
        for sym in [
            "wglCreateContext",
            "wglDeleteContext",
            "wglMakeCurrent",
            "wglGetCurrentContext",
            "wglGetCurrentDC",
            "wglGetProcAddress",
            "wglShareLists",
            "wglCreateContextAttribsARB",
            "wglChoosePixelFormatARB",
            "wglGetPixelFormatAttribivARB",
            "wglSwapIntervalEXT",
            "wglGetExtensionsStringARB",
            "wglGetExtensionsStringEXT",
            "glGetString",
            "glClearColor",
            "glClear",
            "glViewport",
            "glGenFramebuffers",
            "glUniform4f",
            "glVertexAttribPointer",
            "glOrtho",
        ] {
            assert!(
                lookup_win64_os_export("opengl32.dll", sym).is_some(),
                "missing opengl32.dll!{sym}"
            );
        }
        assert_eq!(
            lookup_win64_os_export("gdi32.dll", "SwapBuffers"),
            Some(hle_gdi32_swap_buffers as *const () as usize as u64)
        );
    }

    #[cfg(target_os = "linux")]
    static EGL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(target_os = "linux")]
    #[test]
    fn wgl_linux_egl_real_context_shader_uniform4f_fbo_and_cleanup() {
        let _egl_guard = EGL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(_egl) = linux_egl::EglBackend::get() else {
            eprintln!("skipping live EGL test: libEGL.so.1 unavailable");
            return;
        };

        let hdc = 0x0001_0100usize as *mut c_void;
        let attribs = [
            WGL_CONTEXT_MAJOR_VERSION_ARB,
            3,
            WGL_CONTEXT_MINOR_VERSION_ARB,
            3,
            WGL_CONTEXT_PROFILE_MASK_ARB,
            WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
            0,
        ];
        let ctx =
            unsafe { hle_wgl_create_context_attribs_arb(hdc, ptr::null_mut(), attribs.as_ptr()) };
        assert!(!ctx.is_null(), "wglCreateContextAttribsARB returned null");
        assert_eq!(unsafe { hle_wgl_make_current(hdc, ctx) }, 1);
        assert_eq!(unsafe { hle_wgl_get_current_context() }, ctx);
        assert_eq!(unsafe { hle_wgl_get_current_dc() }, hdc);

        // Verify wglShareLists with a second context
        let ctx2 = unsafe { hle_wgl_create_context_attribs_arb(hdc, ctx, attribs.as_ptr()) };
        assert!(!ctx2.is_null());
        assert_eq!(unsafe { hle_wgl_share_lists(ctx, ctx2) }, 1);

        // Swap interval
        assert_eq!(unsafe { hle_wgl_swap_interval_ext(0) }, 1);
        assert_eq!(unsafe { hle_wgl_get_swap_interval_ext() }, 0);

        // Resolve GL procs through wglGetProcAddress (returns Win64 ABI thunks!)
        macro_rules! load_gl {
            ($name:literal, $sig:ty) => {{
                let p = unsafe { hle_wgl_get_proc_address(concat!($name, "\0").as_ptr()) };
                assert!(!p.is_null(), "wglGetProcAddress failed for {}", $name);
                #[allow(clippy::missing_transmute_annotations)]
                let f: $sig = unsafe { std::mem::transmute(p) };
                f
            }};
        }

        type WinFn<T> = T;
        let gl_get_string: WinFn<unsafe extern "win64" fn(u32) -> *const u8> =
            load_gl!("glGetString", _);
        let gl_get_error: WinFn<unsafe extern "win64" fn() -> u32> = load_gl!("glGetError", _);
        let gl_viewport: WinFn<unsafe extern "win64" fn(i32, i32, i32, i32)> =
            load_gl!("glViewport", _);
        let gl_clear_color: WinFn<unsafe extern "win64" fn(f32, f32, f32, f32)> =
            load_gl!("glClearColor", _);
        let gl_clear: WinFn<unsafe extern "win64" fn(u32)> = load_gl!("glClear", _);
        let gl_gen_fbos: WinFn<unsafe extern "win64" fn(i32, *mut u32)> =
            load_gl!("glGenFramebuffers", _);
        let gl_bind_fbo: WinFn<unsafe extern "win64" fn(u32, u32)> =
            load_gl!("glBindFramebuffer", _);
        let gl_delete_fbos: WinFn<unsafe extern "win64" fn(i32, *const u32)> =
            load_gl!("glDeleteFramebuffers", _);
        let gl_gen_tex: WinFn<unsafe extern "win64" fn(i32, *mut u32)> =
            load_gl!("glGenTextures", _);
        let gl_bind_tex: WinFn<unsafe extern "win64" fn(u32, u32)> = load_gl!("glBindTexture", _);
        let gl_tex_image_2d: WinFn<
            unsafe extern "win64" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void),
        > = load_gl!("glTexImage2D", _);
        let gl_fbo_tex_2d: WinFn<unsafe extern "win64" fn(u32, u32, u32, u32, i32)> =
            load_gl!("glFramebufferTexture2D", _);
        let gl_check_fbo: WinFn<unsafe extern "win64" fn(u32) -> u32> =
            load_gl!("glCheckFramebufferStatus", _);
        let gl_delete_tex: WinFn<unsafe extern "win64" fn(i32, *const u32)> =
            load_gl!("glDeleteTextures", _);
        let gl_create_shader: WinFn<unsafe extern "win64" fn(u32) -> u32> =
            load_gl!("glCreateShader", _);
        let gl_shader_source: WinFn<
            unsafe extern "win64" fn(u32, i32, *const *const u8, *const i32),
        > = load_gl!("glShaderSource", _);
        let gl_compile_shader: WinFn<unsafe extern "win64" fn(u32)> =
            load_gl!("glCompileShader", _);
        let gl_get_shader_iv: WinFn<unsafe extern "win64" fn(u32, u32, *mut i32)> =
            load_gl!("glGetShaderiv", _);
        let gl_create_program: WinFn<unsafe extern "win64" fn() -> u32> =
            load_gl!("glCreateProgram", _);
        let gl_attach_shader: WinFn<unsafe extern "win64" fn(u32, u32)> =
            load_gl!("glAttachShader", _);
        let gl_link_program: WinFn<unsafe extern "win64" fn(u32)> = load_gl!("glLinkProgram", _);
        let gl_get_program_iv: WinFn<unsafe extern "win64" fn(u32, u32, *mut i32)> =
            load_gl!("glGetProgramiv", _);
        let gl_use_program: WinFn<unsafe extern "win64" fn(u32)> = load_gl!("glUseProgram", _);
        let gl_get_uniform_loc: WinFn<unsafe extern "win64" fn(u32, *const u8) -> i32> =
            load_gl!("glGetUniformLocation", _);
        let gl_uniform_4f: WinFn<unsafe extern "win64" fn(i32, f32, f32, f32, f32)> =
            load_gl!("glUniform4f", _);
        let gl_gen_vaos: WinFn<unsafe extern "win64" fn(i32, *mut u32)> =
            load_gl!("glGenVertexArrays", _);
        let gl_bind_vao: WinFn<unsafe extern "win64" fn(u32)> = load_gl!("glBindVertexArray", _);
        let gl_draw_arrays: WinFn<unsafe extern "win64" fn(u32, i32, i32)> =
            load_gl!("glDrawArrays", _);
        let gl_delete_program: WinFn<unsafe extern "win64" fn(u32)> =
            load_gl!("glDeleteProgram", _);
        let gl_delete_shader: WinFn<unsafe extern "win64" fn(u32)> = load_gl!("glDeleteShader", _);
        let gl_delete_vaos: WinFn<unsafe extern "win64" fn(i32, *const u32)> =
            load_gl!("glDeleteVertexArrays", _);
        let gl_debug_cb: WinFn<unsafe extern "win64" fn(*mut c_void, *mut c_void)> =
            load_gl!("glDebugMessageCallback", _);

        let ver = unsafe { std::ffi::CStr::from_ptr(gl_get_string(GL_VERSION).cast::<c_char>()) }
            .to_string_lossy()
            .into_owned();
        let renderer =
            unsafe { std::ffi::CStr::from_ptr(gl_get_string(GL_RENDERER).cast::<c_char>()) }
                .to_string_lossy()
                .into_owned();
        assert!(!ver.is_empty(), "empty GL_VERSION");
        assert!(!renderer.is_empty(), "empty GL_RENDERER");

        // Safe debug callback adapter test (register & unregister)
        unsafe extern "win64" fn dummy_dbg(
            _s: u32,
            _t: u32,
            _id: u32,
            _sev: u32,
            _len: i32,
            _msg: *const u8,
            _user: *mut c_void,
        ) {
        }
        unsafe {
            gl_debug_cb(dummy_dbg as *mut c_void, ptr::null_mut());
            gl_debug_cb(ptr::null_mut(), ptr::null_mut());
        }

        // Create FBO + RGBA8 texture
        let (mut fbo, mut tex, mut vao) = (0u32, 0u32, 0u32);
        const GL_FRAMEBUFFER: u32 = 0x8D40;
        const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const GL_TEXTURE_2D: u32 = 0x0DE1;
        const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
        const GL_COLOR_BUFFER_BIT: u32 = 0x4000;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_COMPILE_STATUS: u32 = 0x8B81;
        const GL_LINK_STATUS: u32 = 0x8B82;
        const GL_TRIANGLES: u32 = 0x0004;

        unsafe {
            gl_gen_fbos(1, &mut fbo);
            gl_bind_fbo(GL_FRAMEBUFFER, fbo);
            gl_gen_tex(1, &mut tex);
            gl_bind_tex(GL_TEXTURE_2D, tex);
            gl_tex_image_2d(
                GL_TEXTURE_2D,
                0,
                GL_RGBA as i32,
                16,
                16,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
            gl_fbo_tex_2d(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            assert_eq!(gl_check_fbo(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

            // Clear to red and verify readback
            gl_viewport(0, 0, 16, 16);
            gl_clear_color(1.0, 0.0, 0.0, 1.0);
            gl_clear(GL_COLOR_BUFFER_BIT);
            let px = read_current_framebuffer_rgba(16, 16).expect("readback");
            assert!(
                px[0] > 240 && px[1] < 10 && px[2] < 10 && px[3] > 240,
                "clear mismatch: {:?}",
                &px[..4]
            );

            // Compile & link GLSL 330 core shader and test mixed int+float glUniform4f ABI
            // (Win64: rcx, xmm1, xmm2, xmm3, [rsp+40] -> SysV: rdi, xmm0, xmm1, xmm2, xmm3)
            let vs_src = c"#version 330 core\nvoid main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";
            let fs_src = c"#version 330 core\nuniform vec4 u_color;\nout vec4 frag;\nvoid main() { frag = u_color; }\n";
            let vs = gl_create_shader(GL_VERTEX_SHADER);
            let fs = gl_create_shader(GL_FRAGMENT_SHADER);
            let vs_ptr = vs_src.as_ptr().cast::<u8>();
            let fs_ptr = fs_src.as_ptr().cast::<u8>();
            gl_shader_source(vs, 1, &vs_ptr, ptr::null());
            gl_compile_shader(vs);
            let mut ok = 0i32;
            gl_get_shader_iv(vs, GL_COMPILE_STATUS, &mut ok);
            assert_eq!(ok, 1, "vertex shader compile failed");
            gl_shader_source(fs, 1, &fs_ptr, ptr::null());
            gl_compile_shader(fs);
            gl_get_shader_iv(fs, GL_COMPILE_STATUS, &mut ok);
            assert_eq!(ok, 1, "fragment shader compile failed");

            let prog = gl_create_program();
            gl_attach_shader(prog, vs);
            gl_attach_shader(prog, fs);
            gl_link_program(prog);
            gl_get_program_iv(prog, GL_LINK_STATUS, &mut ok);
            assert_eq!(ok, 1, "program link failed");

            gl_use_program(prog);
            let loc = gl_get_uniform_loc(prog, c"u_color".as_ptr().cast::<u8>());
            assert!(loc >= 0, "u_color uniform not found");
            gl_uniform_4f(loc, 0.25, 0.50, 0.75, 1.0);
            gl_gen_vaos(1, &mut vao);
            gl_bind_vao(vao);
            gl_draw_arrays(GL_TRIANGLES, 0, 3);
            assert_eq!(gl_get_error(), 0);

            let px2 = read_current_framebuffer_rgba(16, 16).expect("readback after draw");
            assert!(
                (px2[0] as i32 - 64).abs() <= 4
                    && (px2[1] as i32 - 128).abs() <= 4
                    && (px2[2] as i32 - 191).abs() <= 4
                    && px2[3] > 240,
                "glUniform4f ABI draw pixel mismatch: {:?}",
                &px2[..4]
            );

            gl_delete_vaos(1, &vao);
            gl_delete_program(prog);
            gl_delete_shader(vs);
            gl_delete_shader(fs);
            gl_delete_tex(1, &tex);
            gl_delete_fbos(1, &fbo);
            assert_eq!(hle_gdi32_swap_buffers(hdc), 1);
            assert_eq!(hle_wgl_delete_context(ctx2), 1);
            assert_eq!(hle_wgl_delete_context(ctx), 1);
            assert!(hle_wgl_get_current_context().is_null());
        }

        let diag = diagnostics_snapshot();
        assert!(diag.egl_available);
        assert!(!diag.egl_platform.is_empty());
        assert!(!diag.gl_version.is_empty());
        assert!(!diag.gl_renderer.is_empty());
        assert!(diag.contexts_created >= 2);
        assert!(diag.swap_count >= 1);
        assert!(diag.resolved_gl_procs >= 20);
    }

    #[test]
    fn wgl_window_lifecycle_hooks_track_and_clean_up() {
        let hwnd = 0xDEAD_BEEF_0001u64;
        let hdc = 0x0002_9999usize;
        notify_window_created(hwnd, "Test Win", 800, 600);
        register_dc_hwnd(hdc, hwnd);
        notify_window_title(hwnd, "Renamed Win");
        notify_window_resized(hwnd, 1024, 768);
        {
            let st = state();
            let meta = st
                .windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&hwnd)
                .cloned()
                .expect("window tracked");
            assert_eq!(meta.title, "Renamed Win");
            assert_eq!((meta.width, meta.height), (1024, 768));
            assert_eq!(
                st.dc_to_hwnd
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&hdc)
                    .copied(),
                Some(hwnd)
            );
        }
        let _ = drain_window_events();
        release_dc(hdc);
        notify_window_destroyed(hwnd);
        {
            let st = state();
            assert!(!st
                .windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&hwnd));
            assert!(!st
                .dc_to_hwnd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&hdc));
        }
    }

    #[test]
    fn skia_gl4_core_dsa_and_ext_thunks_are_registered() {
        let skia_gl4_procs = [
            // Separate shader objects / program pipelines (GL 4.1)
            "glActiveShaderProgram",
            "glCreateShaderProgramv",
            "glDeleteProgramPipelines",
            "glGenProgramPipelines",
            "glIsProgramPipeline",
            "glUseProgramStages",
            "glValidateProgramPipeline",
            "glGetProgramPipelineiv",
            "glGetProgramPipelineInfoLog",
            // Program uniforms (GL 4.1) including doubles and matrices
            "glProgramUniform1d",
            "glProgramUniform4f",
            "glProgramUniform4fv",
            "glProgramUniformMatrix4fv",
            "glProgramUniformMatrix4dv",
            "glUniform1d",
            "glUniform4d",
            "glUniformMatrix4dv",
            // DSA (GL 4.5)
            "glBindBuffersBase",
            "glBindBuffersRange",
            "glBindImageTextures",
            "glBindSamplers",
            "glBindTextures",
            "glBindVertexBuffers",
            "glBlitNamedFramebuffer",
            "glCheckNamedFramebufferStatus",
            "glClearNamedBufferData",
            "glClearNamedBufferSubData",
            "glClearNamedFramebufferfi",
            "glClearNamedFramebufferfv",
            "glClearNamedFramebufferiv",
            "glClearNamedFramebufferuiv",
            "glCopyNamedBufferSubData",
            "glCreateQueries",
            "glCreateTransformFeedbacks",
            "glEnableVertexArrayAttrib",
            "glDisableVertexArrayAttrib",
            "glFlushMappedNamedBufferRange",
            "glGenerateTextureMipmap",
            "glGetNamedBufferParameteriv",
            "glGetNamedFramebufferAttachmentParameteriv",
            "glGetNamedRenderbufferParameteriv",
            "glGetTextureImage",
            "glGetTextureSubImage",
            "glInvalidateBufferData",
            "glInvalidateNamedFramebufferData",
            "glInvalidateNamedFramebufferSubData",
            "glMapNamedBuffer",
            "glMapNamedBufferRange",
            "glUnmapNamedBuffer",
            "glNamedFramebufferDrawBuffer",
            "glNamedFramebufferDrawBuffers",
            "glNamedFramebufferParameteri",
            "glNamedFramebufferReadBuffer",
            "glNamedFramebufferRenderbuffer",
            "glNamedFramebufferTexture",
            "glNamedFramebufferTextureLayer",
            "glNamedRenderbufferStorage",
            "glNamedRenderbufferStorageMultisample",
            "glTextureBuffer",
            "glTextureBufferRange",
            "glTextureParameterfv",
            "glTextureParameteriv",
            "glTextureStorage1D",
            "glTextureStorage2DMultisample",
            "glTextureStorage3D",
            "glTextureStorage3DMultisample",
            "glTextureSubImage1D",
            "glTextureSubImage3D",
            "glVertexArrayAttribBinding",
            "glVertexArrayAttribFormat",
            "glVertexArrayAttribIFormat",
            "glVertexArrayAttribLFormat",
            "glVertexArrayBindingDivisor",
            "glVertexArrayElementBuffer",
            "glVertexArrayVertexBuffer",
            "glVertexArrayVertexBuffers",
            // GL 4.3-4.6 Core + KHR/EXT/ARB
            "glGetDebugMessageLogKHR",
            "glGetPointervKHR",
            "glReadnPixelsKHR",
            "glBlendBarrierKHR",
            "glDrawRangeElementsBaseVertex",
            "glFramebufferParameteri",
            "glGetFramebufferParameteriv",
            "glGetInternalformati64v",
            "glGetObjectLabel",
            "glGetObjectPtrLabel",
            "glObjectPtrLabel",
            "glGetnUniformfv",
            "glGetnUniformiv",
            "glGetnUniformuiv",
            "glMemoryBarrierByRegion",
            "glMultiDrawArraysIndirectCount",
            "glMultiDrawElementsIndirectCount",
            "glPolygonOffsetClamp",
            "glSpecializeShader",
            "glTexBufferRange",
            "glTextureView",
            "glVertexAttribI1i",
            "glVertexAttribI4ui",
            "glVertexAttribL1d",
            "glVertexAttribLFormat",
            "glVertexAttribLPointer",
            "glVertexAttribP4ui",
        ];
        for sym in skia_gl4_procs {
            assert!(
                gl_thunks::has_symbol(sym),
                "missing GL 4.x thunk registration for {sym}"
            );
            assert!(
                gl_thunks::static_thunk(sym).is_some(),
                "missing static thunk ptr for {sym}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn skia_gl4_live_mesa_proc_resolution_and_sanity() {
        let _egl_guard = EGL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(_egl) = linux_egl::EglBackend::get() else {
            eprintln!("skipping live GL 4.x Mesa test: libEGL.so.1 unavailable");
            return;
        };
        let hdc = 0x0001_0200usize as *mut c_void;
        let attribs = [
            WGL_CONTEXT_MAJOR_VERSION_ARB,
            3,
            WGL_CONTEXT_MINOR_VERSION_ARB,
            3,
            WGL_CONTEXT_PROFILE_MASK_ARB,
            WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
            0,
        ];
        let ctx =
            unsafe { hle_wgl_create_context_attribs_arb(hdc, ptr::null_mut(), attribs.as_ptr()) };
        assert!(!ctx.is_null());
        assert_eq!(unsafe { hle_wgl_make_current(hdc, ctx) }, 1);

        let must_resolve = [
            "glGetDebugMessageLogKHR",
            "glGetPointervKHR",
            "glReadnPixelsKHR",
            "glBlendBarrierKHR",
            "glTextureView",
            "glTexBufferRange",
            "glMemoryBarrierByRegion",
            "glFramebufferParameteri",
            "glGetFramebufferParameteriv",
            "glGenProgramPipelines",
            "glDeleteProgramPipelines",
            "glIsProgramPipeline",
            "glCheckNamedFramebufferStatus",
            "glCreateShaderProgramv",
            "glGetInternalformati64v",
            "glDrawRangeElementsBaseVertex",
            "glVertexAttribLFormat",
            "glVertexAttribLPointer",
        ];
        for sym in must_resolve {
            let c_name = std::ffi::CString::new(sym).unwrap();
            let p = unsafe { hle_wgl_get_proc_address(c_name.as_ptr().cast()) };
            assert!(!p.is_null(), "expected live Mesa thunk for {sym}");
        }

        // Exercise glGenProgramPipelines / glIsProgramPipeline / glDeleteProgramPipelines
        let gen_p = unsafe { hle_wgl_get_proc_address(c"glGenProgramPipelines".as_ptr().cast()) };
        let is_p = unsafe { hle_wgl_get_proc_address(c"glIsProgramPipeline".as_ptr().cast()) };
        let del_p =
            unsafe { hle_wgl_get_proc_address(c"glDeleteProgramPipelines".as_ptr().cast()) };
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            let gen_fn: unsafe extern "win64" fn(i32, *mut u32) = std::mem::transmute(gen_p);
            let is_fn: unsafe extern "win64" fn(u32) -> u8 = std::mem::transmute(is_p);
            let del_fn: unsafe extern "win64" fn(i32, *const u32) = std::mem::transmute(del_p);
            let mut pipe = 0u32;
            gen_fn(1, &mut pipe);
            assert_ne!(pipe, 0, "expected non-zero program pipeline id");
            let _ = is_fn(pipe);
            del_fn(1, &pipe);
            assert_eq!(hle_wgl_delete_context(ctx), 1);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn session_capture_and_auto_close_queues_close_on_target_swap() {
        let _egl_guard = EGL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hwnd = 0xDEAD_BEEF_u64;
        let fake_hdc = 0xBEEF_0042_usize as *mut c_void;
        notify_window_created(hwnd, "wgl-autoclose-test", 320, 240);
        register_dc_hwnd(fake_hdc as usize, hwnd);
        let _ = drain_window_events();
        configure_capture_and_auto_close(None, Some(2));
        let ctx = unsafe { hle_wgl_create_context(fake_hdc) };
        if !ctx.is_null() {
            assert_eq!(unsafe { hle_wgl_make_current(fake_hdc, ctx) }, 1);
            assert_eq!(unsafe { hle_gdi32_swap_buffers(fake_hdc) }, 1);
            assert!(
                drain_window_events().is_empty(),
                "must not request close before max_swaps"
            );
            assert_eq!(unsafe { hle_gdi32_swap_buffers(fake_hdc) }, 1);
            let evs = drain_window_events();
            assert!(
                evs.iter().any(|e| matches!(
                    e,
                    WglWindowEvent::CloseRequested { hwnd: h } if *h == hwnd
                )),
                "expected CloseRequested at swap #2, got {evs:?}"
            );
            let _ = unsafe { hle_wgl_make_current(ptr::null_mut(), ptr::null_mut()) };
            let _ = unsafe { hle_wgl_delete_context(ctx) };
        }
        reset_capture_and_auto_close();
        assert!(last_captured_frame().is_none());
        release_dc(fake_hdc as usize);
        notify_window_destroyed(hwnd);
    }

    #[test]
    fn entry514_wgl_capture_trigger_and_idle_wait_close_policy() {
        assert_eq!(
            should_capture_before_swap(3, Some(3), 1, 5, None, false),
            Some(false)
        );
        assert_eq!(
            should_capture_before_swap(1, None, 1, 5, None, false),
            Some(true)
        );
        assert_eq!(
            should_capture_before_swap(2, None, 2, 5, Some(100), true),
            None
        );
        assert_eq!(
            should_capture_before_swap(2, None, 2, 5, Some(100), false),
            Some(true)
        );
        assert_eq!(
            should_capture_before_swap(2, None, 2, 5, Some(0), false),
            Some(true)
        );
        assert_eq!(
            should_capture_before_swap(5, None, 5, 5, Some(100), true),
            Some(true)
        );
        assert_eq!(should_capture_before_swap(1, None, 1, 0, None, false), None);

        let timeout = std::time::Duration::from_millis(500);
        let past = Some(std::time::Duration::from_millis(600));
        let early = Some(std::time::Duration::from_millis(100));
        assert!(should_close_idle_wait(
            5, 1, false, false, 0x1234, past, timeout
        ));
        assert!(!should_close_idle_wait(
            0, 1, false, false, 0x1234, past, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 0, false, false, 0x1234, past, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 5, false, false, 0x1234, past, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 1, true, false, 0x1234, past, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 1, false, true, 0x1234, past, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 1, false, false, 0, past, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 1, false, false, 0x1234, early, timeout
        ));
        assert!(!should_close_idle_wait(
            5, 1, false, false, 0x1234, None, timeout
        ));
    }
}
