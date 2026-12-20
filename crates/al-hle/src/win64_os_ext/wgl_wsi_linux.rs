//! Pure-Rust, zero-external-crate Linux X11 and Wayland native window helpers
//! for the `opengl32.dll` WGL-to-EGL bridge.
//!
//! Uses runtime `dlopen`/`dlsym` only:
//! - Wayland: `libwayland-client.so.0` + `libwayland-egl.so.1` (`xdg-shell` toplevel)
//! - X11: `libX11.so.6` (`XOpenDisplay`, `XCreateSimpleWindow`, `WM_DELETE_WINDOW`)
//! - Headless fallback: `EGL_PLATFORM_SURFACELESS_MESA` + pbuffer surface (handled
//!   by `wgl_linux_bridge.rs`).

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

/// Maximum native WSI window or presentation dimension in pixels.
pub const MAX_WSI_DIM: u32 = 8192;

/// Clamps a native WSI window dimension to `[1, MAX_WSI_DIM]` so casts to `i32` never wrap negative.
#[must_use]
pub const fn clamp_wsi_dim(dim: u32) -> u32 {
    if dim == 0 {
        1
    } else if dim > MAX_WSI_DIM {
        MAX_WSI_DIM
    } else {
        dim
    }
}

/// EGL display platform selection for the Linux WGL bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EglPlatform {
    Wayland,
    X11,
    Surfaceless,
}

impl EglPlatform {
    /// Human-readable platform identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wayland => "wayland",
            Self::X11 => "x11",
            Self::Surfaceless => "surfaceless",
        }
    }

    /// Corresponding Khronos/Mesa EGL platform enum token.
    #[must_use]
    pub const fn egl_enum(self) -> u32 {
        match self {
            Self::X11 => 0x31D5,         // EGL_PLATFORM_X11_KHR
            Self::Wayland => 0x31D8,     // EGL_PLATFORM_WAYLAND_KHR
            Self::Surfaceless => 0x31DD, // EGL_PLATFORM_SURFACELESS_MESA
        }
    }
}

/// Host window events produced by a live X11 or Wayland WGL presentation window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WglWindowEvent {
    Resized { hwnd: u64, width: u32, height: u32 },
    CloseRequested { hwnd: u64 },
}

/// Computes the ordered list of EGL platforms to probe.
///
/// Guarantees:
/// - When `headless` is `true` (`AL_HEADLESS=1` or no display server), only
///   [`EglPlatform::Surfaceless`] is returned so no visible window ever opens.
/// - When `preferred` is set (`AL_WGL_PLATFORM`), that platform is prioritized.
/// - Always ends with [`EglPlatform::Surfaceless`] as the safe fallback.
#[must_use]
pub fn select_platform_order(
    headless: bool,
    preferred: Option<&str>,
    has_wayland: bool,
    has_x11: bool,
) -> Vec<EglPlatform> {
    if headless {
        return vec![EglPlatform::Surfaceless];
    }
    let pref = preferred.map(|s| s.trim().to_ascii_lowercase());
    let mut order = Vec::with_capacity(3);
    match pref.as_deref() {
        Some("surfaceless" | "headless") => {
            order.push(EglPlatform::Surfaceless);
            return order;
        }
        Some("x11") => {
            if has_x11 {
                order.push(EglPlatform::X11);
            }
            if has_wayland {
                order.push(EglPlatform::Wayland);
            }
        }
        Some("wayland") => {
            if has_wayland {
                order.push(EglPlatform::Wayland);
            }
            if has_x11 {
                order.push(EglPlatform::X11);
            }
        }
        _ => {
            if has_wayland {
                order.push(EglPlatform::Wayland);
            }
            if has_x11 {
                order.push(EglPlatform::X11);
            }
        }
    }
    order.push(EglPlatform::Surfaceless);
    order
}

/// Returns `true` if `AL_HEADLESS` disables live windows or no display server is set.
#[must_use]
pub fn env_prefers_headless() -> bool {
    match std::env::var("AL_HEADLESS") {
        Ok(v) => !matches!(v.trim(), "" | "0" | "false" | "FALSE"),
        Err(_) => {
            std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none()
        }
    }
}

/// Returns whether a non-empty Wayland display socket name is configured.
#[must_use]
pub fn env_has_wayland() -> bool {
    std::env::var("WAYLAND_DISPLAY")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

/// Returns whether a non-empty X11 `DISPLAY` is configured.
#[must_use]
pub fn env_has_x11() -> bool {
    std::env::var("DISPLAY")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

// Xlib LP64 event structs verified in unit tests on both Linux and Windows.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct XConfigureEvent {
    event_type: i32,
    _pad0: i32,
    serial: u64,
    send_event: i32,
    _pad1: i32,
    display: usize,
    event: u64,
    window: u64,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    border_width: i32,
    _pad2: i32,
    above: u64,
    override_redirect: i32,
    _pad3: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct XClientMessageEvent {
    event_type: i32,
    _pad0: i32,
    serial: u64,
    send_event: i32,
    _pad1: i32,
    display: usize,
    window: u64,
    message_type: u64,
    format: i32,
    _pad2: i32,
    data_l: [i64; 5],
}

#[cfg(target_os = "linux")]
pub mod imp {
    use super::{WglWindowEvent, XClientMessageEvent, XConfigureEvent};
    use std::collections::BTreeMap;
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CStr, CString};
    use std::ptr;
    use std::sync::Mutex;

    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;
    const MIN_VALID_HOST_FN: usize = 0x1000;

    // X11 constants
    const X_STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;
    const X_KEY_PRESS_MASK: c_long = 1 << 0;
    const X_KEY_RELEASE_MASK: c_long = 1 << 1;
    const X_CONFIGURE_NOTIFY: c_int = 22;
    const X_CLIENT_MESSAGE: c_int = 33;

    // Wayland constants
    const WL_MARSHAL_FLAG_DESTROY: u32 = 1;
    const WL_COMPOSITOR_CREATE_SURFACE: u32 = 0;
    const WL_REGISTRY_BIND: u32 = 0;
    const XDG_WM_BASE_DESTROY: u32 = 0;
    const XDG_WM_BASE_GET_XDG_SURFACE: u32 = 2;
    const XDG_WM_BASE_PONG: u32 = 3;
    const XDG_SURFACE_DESTROY: u32 = 0;
    const XDG_SURFACE_GET_TOPLEVEL: u32 = 1;
    const XDG_SURFACE_ACK_CONFIGURE: u32 = 4;
    const XDG_TOPLEVEL_DESTROY: u32 = 0;
    const XDG_TOPLEVEL_SET_TITLE: u32 = 2;
    const WL_SURFACE_COMMIT: u32 = 6;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        let p = unsafe { dlsym(handle, name.as_ptr()) };
        if (p as usize) < MIN_VALID_HOST_FN || (p as usize) == usize::MAX {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }

    /// Native window handle returned by either X11 or Wayland backends.
    #[derive(Debug, Clone, Copy)]
    pub enum NativeWindowHandle {
        X11 { window: c_ulong },
        Wayland { wl_egl_window: usize },
    }

    impl NativeWindowHandle {
        /// Pointer argument passed to `eglCreateWindowSurface`.
        #[must_use]
        pub fn egl_native_window_ptr(self) -> *mut c_void {
            match self {
                Self::X11 { window } => window as usize as *mut c_void,
                Self::Wayland { wl_egl_window } => wl_egl_window as *mut c_void,
            }
        }
    }

    // =========================================================================
    // X11 backend (`libX11.so.6`)
    // =========================================================================

    type FnXInitThreads = unsafe extern "C" fn() -> c_int;
    type FnXOpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type FnXDefaultScreen = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXRootWindow = unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong;
    type FnXCreateSimpleWindow = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> c_ulong;
    type FnXSelectInput = unsafe extern "C" fn(*mut c_void, c_ulong, c_long) -> c_int;
    type FnXInternAtom = unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_ulong;
    type FnXSetWmProtocols =
        unsafe extern "C" fn(*mut c_void, c_ulong, *mut c_ulong, c_int) -> c_int;
    type FnXStoreName = unsafe extern "C" fn(*mut c_void, c_ulong, *const c_char) -> c_int;
    type FnXMapWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    type FnXResizeWindow = unsafe extern "C" fn(*mut c_void, c_ulong, c_uint, c_uint) -> c_int;
    type FnXDestroyWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    type FnXFlush = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXPending = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXNextEvent = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;

    struct X11Inner {
        display: usize,
        root: c_ulong,
        wm_delete_window: c_ulong,
        win_to_hwnd: BTreeMap<c_ulong, u64>,
        create_simple_window: FnXCreateSimpleWindow,
        select_input: FnXSelectInput,
        set_wm_protocols: Option<FnXSetWmProtocols>,
        store_name: Option<FnXStoreName>,
        map_window: FnXMapWindow,
        resize_window: FnXResizeWindow,
        destroy_window: FnXDestroyWindow,
        flush: FnXFlush,
        pending: FnXPending,
        next_event: FnXNextEvent,
    }

    pub struct X11Backend {
        inner: Mutex<X11Inner>,
    }

    // SAFETY: All Xlib calls are serialized behind `self.inner`.
    unsafe impl Send for X11Backend {}
    unsafe impl Sync for X11Backend {}

    impl X11Backend {
        pub fn open() -> Option<Self> {
            let lib = unsafe { dlopen(c"libX11.so.6".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if lib.is_null() {
                return None;
            }
            if let Some(init_threads) = unsafe { load_sym::<FnXInitThreads>(lib, c"XInitThreads") }
            {
                unsafe {
                    let _ = init_threads();
                }
            }
            let open_display: FnXOpenDisplay = unsafe { load_sym(lib, c"XOpenDisplay")? };
            let default_screen: FnXDefaultScreen = unsafe { load_sym(lib, c"XDefaultScreen")? };
            let root_window: FnXRootWindow = unsafe { load_sym(lib, c"XRootWindow")? };
            let create_simple_window: FnXCreateSimpleWindow =
                unsafe { load_sym(lib, c"XCreateSimpleWindow")? };
            let select_input: FnXSelectInput = unsafe { load_sym(lib, c"XSelectInput")? };
            let intern_atom: Option<FnXInternAtom> = unsafe { load_sym(lib, c"XInternAtom") };
            let set_wm_protocols: Option<FnXSetWmProtocols> =
                unsafe { load_sym(lib, c"XSetWMProtocols") };
            let store_name: Option<FnXStoreName> = unsafe { load_sym(lib, c"XStoreName") };
            let map_window: FnXMapWindow = unsafe { load_sym(lib, c"XMapWindow")? };
            let resize_window: FnXResizeWindow = unsafe { load_sym(lib, c"XResizeWindow")? };
            let destroy_window: FnXDestroyWindow = unsafe { load_sym(lib, c"XDestroyWindow")? };
            let flush: FnXFlush = unsafe { load_sym(lib, c"XFlush")? };
            let pending: FnXPending = unsafe { load_sym(lib, c"XPending")? };
            let next_event: FnXNextEvent = unsafe { load_sym(lib, c"XNextEvent")? };

            let dpy = unsafe { open_display(ptr::null()) };
            if dpy.is_null() {
                return None;
            }
            let screen = unsafe { default_screen(dpy) };
            let root = unsafe { root_window(dpy, screen) };
            let wm_delete_window = intern_atom
                .map(|f| unsafe { f(dpy, c"WM_DELETE_WINDOW".as_ptr(), 0) })
                .unwrap_or(0);

            Some(Self {
                inner: Mutex::new(X11Inner {
                    display: dpy as usize,
                    root,
                    wm_delete_window,
                    win_to_hwnd: BTreeMap::new(),
                    create_simple_window,
                    select_input,
                    set_wm_protocols,
                    store_name,
                    map_window,
                    resize_window,
                    destroy_window,
                    flush,
                    pending,
                    next_event,
                }),
            })
        }

        pub fn native_display_ptr(&self) -> *mut c_void {
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .display as *mut c_void
        }

        pub fn create_window(
            &self,
            hwnd: u64,
            title: &str,
            width: u32,
            height: u32,
        ) -> Option<NativeWindowHandle> {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let dpy = st.display as *mut c_void;
            let w = super::clamp_wsi_dim(width);
            let h = super::clamp_wsi_dim(height);
            let win = unsafe { (st.create_simple_window)(dpy, st.root, 0, 0, w, h, 0, 0, 0) };
            if win == 0 {
                return None;
            }
            unsafe {
                let _ = (st.select_input)(
                    dpy,
                    win,
                    X_STRUCTURE_NOTIFY_MASK | X_KEY_PRESS_MASK | X_KEY_RELEASE_MASK,
                );
                if st.wm_delete_window != 0 {
                    if let Some(set_proto) = st.set_wm_protocols {
                        let mut proto = st.wm_delete_window;
                        let _ = set_proto(dpy, win, &mut proto, 1);
                    }
                }
                if let Some(set_title) = st.store_name {
                    let safe_title = CString::new(title.replace('\0', "")).unwrap_or_default();
                    let _ = set_title(dpy, win, safe_title.as_ptr());
                }
                let _ = (st.map_window)(dpy, win);
                let _ = (st.flush)(dpy);
            }
            st.win_to_hwnd.insert(win, hwnd);
            Some(NativeWindowHandle::X11 { window: win })
        }

        pub fn resize_window(&self, handle: NativeWindowHandle, width: u32, height: u32) {
            let NativeWindowHandle::X11 { window } = handle else {
                return;
            };
            let st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let dpy = st.display as *mut c_void;
            unsafe {
                let _ = (st.resize_window)(
                    dpy,
                    window,
                    super::clamp_wsi_dim(width),
                    super::clamp_wsi_dim(height),
                );
                let _ = (st.flush)(dpy);
            }
        }

        pub fn set_title(&self, handle: NativeWindowHandle, title: &str) {
            let NativeWindowHandle::X11 { window } = handle else {
                return;
            };
            let st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(set_title) = st.store_name {
                let dpy = st.display as *mut c_void;
                let safe = CString::new(title.replace('\0', "")).unwrap_or_default();
                unsafe {
                    let _ = set_title(dpy, window, safe.as_ptr());
                    let _ = (st.flush)(dpy);
                }
            }
        }

        pub fn destroy_window(&self, handle: NativeWindowHandle) {
            let NativeWindowHandle::X11 { window } = handle else {
                return;
            };
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.win_to_hwnd.remove(&window);
            let dpy = st.display as *mut c_void;
            unsafe {
                let _ = (st.destroy_window)(dpy, window);
                let _ = (st.flush)(dpy);
            }
        }

        pub fn pump_events(&self, out: &mut Vec<WglWindowEvent>) {
            let st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let dpy = st.display as *mut c_void;
            // XEvent is 192 bytes (24 x 64-bit words) on Linux x86_64.
            let mut ev_buf = [0u64; 24];
            let mut count = 0usize;
            while count < 64 && unsafe { (st.pending)(dpy) } > 0 {
                count += 1;
                unsafe {
                    let _ = (st.next_event)(dpy, ev_buf.as_mut_ptr().cast());
                }
                let ev_type = ev_buf[0] as i32;
                if ev_type == X_CONFIGURE_NOTIFY {
                    let cfg: XConfigureEvent =
                        unsafe { ptr::read_unaligned(ev_buf.as_ptr().cast()) };
                    if let Some(&hwnd) = st.win_to_hwnd.get(&cfg.window) {
                        if cfg.width > 0 && cfg.height > 0 {
                            out.push(WglWindowEvent::Resized {
                                hwnd,
                                width: cfg.width as u32,
                                height: cfg.height as u32,
                            });
                        }
                    }
                } else if ev_type == X_CLIENT_MESSAGE {
                    let msg: XClientMessageEvent =
                        unsafe { ptr::read_unaligned(ev_buf.as_ptr().cast()) };
                    if st.wm_delete_window != 0 && (msg.data_l[0] as c_ulong) == st.wm_delete_window
                    {
                        if let Some(&hwnd) = st.win_to_hwnd.get(&msg.window) {
                            out.push(WglWindowEvent::CloseRequested { hwnd });
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Wayland backend (`libwayland-client.so.0` + `libwayland-egl.so.1`)
    // =========================================================================

    #[repr(C)]
    struct WlMessage {
        name: *const c_char,
        signature: *const c_char,
        types: *const *const WlInterface,
    }

    #[repr(C)]
    struct WlInterface {
        name: *const c_char,
        version: c_int,
        method_count: c_int,
        methods: *const WlMessage,
        event_count: c_int,
        events: *const WlMessage,
    }

    unsafe impl Sync for WlInterface {}
    unsafe impl Sync for WlMessage {}

    #[repr(C)]
    #[derive(Clone, Copy)]
    union WlArgument {
        i: i32,
        u: u32,
        s: *const c_char,
        o: *mut c_void,
        n: u32,
        p: *mut c_void,
    }

    type FnWlDisplayConnect = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type FnWlDisplayRoundtrip = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnWlDisplayDispatchPending = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnWlDisplayFlush = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnWlProxyAddListener =
        unsafe extern "C" fn(*mut c_void, *mut *const c_void, *mut c_void) -> c_int;
    type FnWlProxyDestroy = unsafe extern "C" fn(*mut c_void);
    type FnWlProxyMarshalArrayFlags = unsafe extern "C" fn(
        *mut c_void,
        u32,
        *const WlInterface,
        u32,
        u32,
        *mut WlArgument,
    ) -> *mut c_void;
    type FnWlProxyGetVersion = unsafe extern "C" fn(*mut c_void) -> u32;

    type FnWlEglWindowCreate = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> *mut c_void;
    type FnWlEglWindowDestroy = unsafe extern "C" fn(*mut c_void);
    type FnWlEglWindowResize = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int);

    struct XdgIfaces {
        wm_base: Box<WlInterface>,
        xdg_surface: Box<WlInterface>,
        xdg_toplevel: Box<WlInterface>,
        _keep_alive: Vec<Box<dyn std::any::Any + Send + Sync>>,
    }

    unsafe impl Send for XdgIfaces {}
    unsafe impl Sync for XdgIfaces {}

    #[repr(transparent)]
    struct SyncTypePtrs(Box<[*const WlInterface]>);
    unsafe impl Send for SyncTypePtrs {}
    unsafe impl Sync for SyncTypePtrs {}

    #[repr(transparent)]
    struct SyncMessages(Box<[WlMessage]>);
    unsafe impl Send for SyncMessages {}
    unsafe impl Sync for SyncMessages {}

    fn build_xdg_ifaces() -> XdgIfaces {
        let null4 = Box::new(SyncTypePtrs(vec![ptr::null(); 4].into_boxed_slice()));
        let null4_ptr = null4.0.as_ptr();

        let mut xdg_surface = Box::new(WlInterface {
            name: c"xdg_surface".as_ptr(),
            version: 1,
            method_count: 0,
            methods: ptr::null(),
            event_count: 0,
            events: ptr::null(),
        });
        let mut xdg_toplevel = Box::new(WlInterface {
            name: c"xdg_toplevel".as_ptr(),
            version: 1,
            method_count: 0,
            methods: ptr::null(),
            event_count: 0,
            events: ptr::null(),
        });

        let get_xdg_surf_types = Box::new(SyncTypePtrs(
            vec![xdg_surface.as_ref() as *const WlInterface, ptr::null()].into_boxed_slice(),
        ));
        let get_toplevel_types = Box::new(SyncTypePtrs(
            vec![xdg_toplevel.as_ref() as *const WlInterface].into_boxed_slice(),
        ));

        let wm_methods = Box::new(SyncMessages(
            vec![
                WlMessage {
                    name: c"destroy".as_ptr(),
                    signature: c"".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"create_positioner".as_ptr(),
                    signature: c"n".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"get_xdg_surface".as_ptr(),
                    signature: c"no".as_ptr(),
                    types: get_xdg_surf_types.0.as_ptr(),
                },
                WlMessage {
                    name: c"pong".as_ptr(),
                    signature: c"u".as_ptr(),
                    types: null4_ptr,
                },
            ]
            .into_boxed_slice(),
        ));
        let wm_events = Box::new(SyncMessages(
            vec![WlMessage {
                name: c"ping".as_ptr(),
                signature: c"u".as_ptr(),
                types: null4_ptr,
            }]
            .into_boxed_slice(),
        ));
        let wm_base = Box::new(WlInterface {
            name: c"xdg_wm_base".as_ptr(),
            version: 1,
            method_count: 4,
            methods: wm_methods.0.as_ptr(),
            event_count: 1,
            events: wm_events.0.as_ptr(),
        });

        let surf_methods = Box::new(SyncMessages(
            vec![
                WlMessage {
                    name: c"destroy".as_ptr(),
                    signature: c"".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"get_toplevel".as_ptr(),
                    signature: c"n".as_ptr(),
                    types: get_toplevel_types.0.as_ptr(),
                },
                WlMessage {
                    name: c"get_popup".as_ptr(),
                    signature: c"n?oo".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"set_window_geometry".as_ptr(),
                    signature: c"iiii".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"ack_configure".as_ptr(),
                    signature: c"u".as_ptr(),
                    types: null4_ptr,
                },
            ]
            .into_boxed_slice(),
        ));
        let surf_events = Box::new(SyncMessages(
            vec![WlMessage {
                name: c"configure".as_ptr(),
                signature: c"u".as_ptr(),
                types: null4_ptr,
            }]
            .into_boxed_slice(),
        ));
        xdg_surface.method_count = 5;
        xdg_surface.methods = surf_methods.0.as_ptr();
        xdg_surface.event_count = 1;
        xdg_surface.events = surf_events.0.as_ptr();

        let top_methods = Box::new(SyncMessages(
            vec![
                WlMessage {
                    name: c"destroy".as_ptr(),
                    signature: c"".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"set_parent".as_ptr(),
                    signature: c"?o".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"set_title".as_ptr(),
                    signature: c"s".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"set_app_id".as_ptr(),
                    signature: c"s".as_ptr(),
                    types: null4_ptr,
                },
            ]
            .into_boxed_slice(),
        ));
        let top_events = Box::new(SyncMessages(
            vec![
                WlMessage {
                    name: c"configure".as_ptr(),
                    signature: c"iia".as_ptr(),
                    types: null4_ptr,
                },
                WlMessage {
                    name: c"close".as_ptr(),
                    signature: c"".as_ptr(),
                    types: null4_ptr,
                },
            ]
            .into_boxed_slice(),
        ));
        xdg_toplevel.method_count = 4;
        xdg_toplevel.methods = top_methods.0.as_ptr();
        xdg_toplevel.event_count = 2;
        xdg_toplevel.events = top_events.0.as_ptr();

        XdgIfaces {
            wm_base,
            xdg_surface,
            xdg_toplevel,
            _keep_alive: vec![
                null4,
                get_xdg_surf_types,
                get_toplevel_types,
                wm_methods,
                wm_events,
                surf_methods,
                surf_events,
                top_methods,
                top_events,
            ],
        }
    }

    struct WaylandGlobals {
        display: *mut c_void,
        compositor: *mut c_void,
        shm: *mut c_void,
        wm_base: *mut c_void,
        proxy_marshal_array_flags: FnWlProxyMarshalArrayFlags,
        proxy_add_listener: FnWlProxyAddListener,
        proxy_get_version: FnWlProxyGetVersion,
        wl_compositor_interface: *const WlInterface,
        wl_shm_interface: *const WlInterface,
        xdg_wm_base_interface: *const WlInterface,
        pending_events: Vec<WglWindowEvent>,
    }

    struct WaylandSurfaceState {
        hwnd: u64,
        wl_surface: usize,
        xdg_surface: usize,
        xdg_toplevel: usize,
        wl_egl_window: usize,
        pending_size: Option<(u32, u32)>,
        globals: *mut WaylandGlobals,
    }

    unsafe extern "C" fn on_wm_base_ping(data: *mut c_void, wm_base: *mut c_void, serial: u32) {
        if data.is_null() || wm_base.is_null() {
            return;
        }
        let g = unsafe { &*(data.cast::<WaylandGlobals>()) };
        let ver = unsafe { (g.proxy_get_version)(wm_base) };
        let mut args = [WlArgument { u: serial }];
        unsafe {
            let _ = (g.proxy_marshal_array_flags)(
                wm_base,
                XDG_WM_BASE_PONG,
                ptr::null(),
                ver,
                0,
                args.as_mut_ptr(),
            );
        }
    }

    #[repr(C)]
    struct WmBaseListener([*const c_void; 1]);
    unsafe impl Sync for WmBaseListener {}
    static WM_BASE_LISTENER: WmBaseListener =
        WmBaseListener([on_wm_base_ping as *const () as *const c_void]);

    unsafe extern "C" fn on_registry_global(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const c_char,
        version: u32,
    ) {
        if data.is_null() || registry.is_null() || interface.is_null() {
            return;
        }
        let g = unsafe { &mut *(data.cast::<WaylandGlobals>()) };
        let iface_name = unsafe { CStr::from_ptr(interface) }.to_bytes();
        if iface_name == b"wl_compositor" && g.compositor.is_null() {
            let bind_ver = version.min(4);
            let mut args = [
                WlArgument { u: name },
                WlArgument {
                    s: unsafe { (*g.wl_compositor_interface).name },
                },
                WlArgument { u: bind_ver },
                WlArgument { n: 0 },
            ];
            let obj = unsafe {
                (g.proxy_marshal_array_flags)(
                    registry,
                    WL_REGISTRY_BIND,
                    g.wl_compositor_interface,
                    bind_ver,
                    0,
                    args.as_mut_ptr(),
                )
            };
            g.compositor = obj;
        } else if iface_name == b"wl_shm" && g.shm.is_null() && !g.wl_shm_interface.is_null() {
            let bind_ver = version.min(1);
            let mut args = [
                WlArgument { u: name },
                WlArgument {
                    s: unsafe { (*g.wl_shm_interface).name },
                },
                WlArgument { u: bind_ver },
                WlArgument { n: 0 },
            ];
            let obj = unsafe {
                (g.proxy_marshal_array_flags)(
                    registry,
                    WL_REGISTRY_BIND,
                    g.wl_shm_interface,
                    bind_ver,
                    0,
                    args.as_mut_ptr(),
                )
            };
            g.shm = obj;
        } else if iface_name == b"xdg_wm_base" && g.wm_base.is_null() {
            let bind_ver = version.min(1);
            let mut args = [
                WlArgument { u: name },
                WlArgument {
                    s: unsafe { (*g.xdg_wm_base_interface).name },
                },
                WlArgument { u: bind_ver },
                WlArgument { n: 0 },
            ];
            let obj = unsafe {
                (g.proxy_marshal_array_flags)(
                    registry,
                    WL_REGISTRY_BIND,
                    g.xdg_wm_base_interface,
                    bind_ver,
                    0,
                    args.as_mut_ptr(),
                )
            };
            if !obj.is_null() {
                unsafe {
                    let _ = (g.proxy_add_listener)(
                        obj,
                        WM_BASE_LISTENER.0.as_ptr() as *mut *const c_void,
                        data,
                    );
                }
                g.wm_base = obj;
            }
        }
    }

    unsafe extern "C" fn on_registry_global_remove(
        _data: *mut c_void,
        _registry: *mut c_void,
        _name: u32,
    ) {
    }

    #[repr(C)]
    struct RegistryListener([*const c_void; 2]);
    unsafe impl Sync for RegistryListener {}
    static REGISTRY_LISTENER: RegistryListener = RegistryListener([
        on_registry_global as *const () as *const c_void,
        on_registry_global_remove as *const () as *const c_void,
    ]);

    unsafe extern "C" fn on_xdg_surface_configure(
        data: *mut c_void,
        xdg_surface: *mut c_void,
        serial: u32,
    ) {
        if data.is_null() || xdg_surface.is_null() {
            return;
        }
        let s = unsafe { &mut *(data.cast::<WaylandSurfaceState>()) };
        let g = unsafe { &mut *(s.globals) };
        let ver = unsafe { (g.proxy_get_version)(xdg_surface) };
        let mut args = [WlArgument { u: serial }];
        unsafe {
            let _ = (g.proxy_marshal_array_flags)(
                xdg_surface,
                XDG_SURFACE_ACK_CONFIGURE,
                ptr::null(),
                ver,
                0,
                args.as_mut_ptr(),
            );
        }
        if let Some((w, h)) = s.pending_size.take() {
            if w > 0 && h > 0 {
                g.pending_events.push(WglWindowEvent::Resized {
                    hwnd: s.hwnd,
                    width: w,
                    height: h,
                });
            }
        }
    }

    #[repr(C)]
    struct XdgSurfaceListener([*const c_void; 1]);
    unsafe impl Sync for XdgSurfaceListener {}
    static XDG_SURFACE_LISTENER: XdgSurfaceListener =
        XdgSurfaceListener([on_xdg_surface_configure as *const () as *const c_void]);

    unsafe extern "C" fn on_xdg_toplevel_configure(
        data: *mut c_void,
        _toplevel: *mut c_void,
        width: i32,
        height: i32,
        _states: *mut c_void,
    ) {
        if data.is_null() || width <= 0 || height <= 0 {
            return;
        }
        let s = unsafe { &mut *(data.cast::<WaylandSurfaceState>()) };
        s.pending_size = Some((width as u32, height as u32));
    }

    unsafe extern "C" fn on_xdg_toplevel_close(data: *mut c_void, _toplevel: *mut c_void) {
        if data.is_null() {
            return;
        }
        let s = unsafe { &mut *(data.cast::<WaylandSurfaceState>()) };
        let g = unsafe { &mut *(s.globals) };
        g.pending_events
            .push(WglWindowEvent::CloseRequested { hwnd: s.hwnd });
    }

    #[repr(C)]
    struct XdgToplevelListener([*const c_void; 2]);
    unsafe impl Sync for XdgToplevelListener {}
    static XDG_TOPLEVEL_LISTENER: XdgToplevelListener = XdgToplevelListener([
        on_xdg_toplevel_configure as *const () as *const c_void,
        on_xdg_toplevel_close as *const () as *const c_void,
    ]);

    struct WaylandInner {
        globals: Box<WaylandGlobals>,
        _ifaces: XdgIfaces,
        _registry: usize,
        wl_surface_interface: *const WlInterface,
        display_roundtrip: FnWlDisplayRoundtrip,
        display_dispatch_pending: FnWlDisplayDispatchPending,
        display_flush: FnWlDisplayFlush,
        proxy_destroy: FnWlProxyDestroy,
        egl_window_create: FnWlEglWindowCreate,
        egl_window_destroy: FnWlEglWindowDestroy,
        egl_window_resize: FnWlEglWindowResize,
        surfaces: BTreeMap<usize, Box<WaylandSurfaceState>>,
    }

    pub struct WaylandBackend {
        inner: Mutex<WaylandInner>,
    }

    unsafe impl Send for WaylandBackend {}
    unsafe impl Sync for WaylandBackend {}

    impl WaylandBackend {
        pub fn open() -> Option<Self> {
            let libwl =
                unsafe { dlopen(c"libwayland-client.so.0".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if libwl.is_null() {
                return None;
            }
            let libegl_wl =
                unsafe { dlopen(c"libwayland-egl.so.1".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if libegl_wl.is_null() {
                return None;
            }

            let display_connect: FnWlDisplayConnect =
                unsafe { load_sym(libwl, c"wl_display_connect")? };
            let display_roundtrip: FnWlDisplayRoundtrip =
                unsafe { load_sym(libwl, c"wl_display_roundtrip")? };
            let display_dispatch_pending: FnWlDisplayDispatchPending =
                unsafe { load_sym(libwl, c"wl_display_dispatch_pending")? };
            let display_flush: FnWlDisplayFlush = unsafe { load_sym(libwl, c"wl_display_flush")? };
            let proxy_add_listener: FnWlProxyAddListener =
                unsafe { load_sym(libwl, c"wl_proxy_add_listener")? };
            let proxy_destroy: FnWlProxyDestroy = unsafe { load_sym(libwl, c"wl_proxy_destroy")? };
            let proxy_marshal_array_flags: FnWlProxyMarshalArrayFlags =
                unsafe { load_sym(libwl, c"wl_proxy_marshal_array_flags")? };
            let proxy_get_version: FnWlProxyGetVersion =
                unsafe { load_sym(libwl, c"wl_proxy_get_version")? };

            let wl_registry_interface =
                unsafe { dlsym(libwl, c"wl_registry_interface".as_ptr()) as *const WlInterface };
            let wl_compositor_interface =
                unsafe { dlsym(libwl, c"wl_compositor_interface".as_ptr()) as *const WlInterface };
            let wl_surface_interface =
                unsafe { dlsym(libwl, c"wl_surface_interface".as_ptr()) as *const WlInterface };
            let wl_shm_interface =
                unsafe { dlsym(libwl, c"wl_shm_interface".as_ptr()) as *const WlInterface };
            if wl_registry_interface.is_null()
                || wl_compositor_interface.is_null()
                || wl_surface_interface.is_null()
            {
                return None;
            }

            let egl_window_create: FnWlEglWindowCreate =
                unsafe { load_sym(libegl_wl, c"wl_egl_window_create")? };
            let egl_window_destroy: FnWlEglWindowDestroy =
                unsafe { load_sym(libegl_wl, c"wl_egl_window_destroy")? };
            let egl_window_resize: FnWlEglWindowResize =
                unsafe { load_sym(libegl_wl, c"wl_egl_window_resize")? };

            let dpy = unsafe { display_connect(ptr::null()) };
            if dpy.is_null() {
                return None;
            }

            let ifaces = build_xdg_ifaces();
            let mut globals = Box::new(WaylandGlobals {
                display: dpy,
                compositor: ptr::null_mut(),
                shm: ptr::null_mut(),
                wm_base: ptr::null_mut(),
                proxy_marshal_array_flags,
                proxy_add_listener,
                proxy_get_version,
                wl_compositor_interface,
                wl_shm_interface,
                xdg_wm_base_interface: ifaces.wm_base.as_ref() as *const WlInterface,
                pending_events: Vec::new(),
            });

            // wl_display::get_registry is opcode 1
            let mut get_reg_args = [WlArgument { n: 0 }];
            let registry = unsafe {
                proxy_marshal_array_flags(
                    dpy,
                    1,
                    wl_registry_interface,
                    proxy_get_version(dpy),
                    0,
                    get_reg_args.as_mut_ptr(),
                )
            };
            if registry.is_null() {
                return None;
            }
            unsafe {
                let _ = proxy_add_listener(
                    registry,
                    REGISTRY_LISTENER.0.as_ptr() as *mut *const c_void,
                    (globals.as_mut() as *mut WaylandGlobals).cast(),
                );
                let _ = display_roundtrip(dpy);
            }
            if globals.compositor.is_null() || globals.wm_base.is_null() {
                unsafe {
                    proxy_destroy(registry);
                }
                return None;
            }

            Some(Self {
                inner: Mutex::new(WaylandInner {
                    globals,
                    _ifaces: ifaces,
                    _registry: registry as usize,
                    wl_surface_interface,
                    display_roundtrip,
                    display_dispatch_pending,
                    display_flush,
                    proxy_destroy,
                    egl_window_create,
                    egl_window_destroy,
                    egl_window_resize,
                    surfaces: BTreeMap::new(),
                }),
            })
        }

        pub fn native_display_ptr(&self) -> *mut c_void {
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .globals
                .display
        }

        pub fn create_window(
            &self,
            hwnd: u64,
            title: &str,
            width: u32,
            height: u32,
        ) -> Option<NativeWindowHandle> {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let g_ptr = st.globals.as_mut() as *mut WaylandGlobals;
            let g = unsafe { &*g_ptr };
            if g.compositor.is_null() || g.wm_base.is_null() {
                return None;
            }

            let comp_ver = unsafe { (g.proxy_get_version)(g.compositor) };
            let mut surf_args = [WlArgument { n: 0 }];
            let wl_surface = unsafe {
                (g.proxy_marshal_array_flags)(
                    g.compositor,
                    WL_COMPOSITOR_CREATE_SURFACE,
                    st.wl_surface_interface,
                    comp_ver,
                    0,
                    surf_args.as_mut_ptr(),
                )
            };
            if wl_surface.is_null() {
                return None;
            }

            let wm_ver = unsafe { (g.proxy_get_version)(g.wm_base) };
            let mut xdg_surf_args = [WlArgument { n: 0 }, WlArgument { o: wl_surface }];
            let xdg_surface = unsafe {
                (g.proxy_marshal_array_flags)(
                    g.wm_base,
                    XDG_WM_BASE_GET_XDG_SURFACE,
                    st._ifaces.xdg_surface.as_ref() as *const WlInterface,
                    wm_ver,
                    0,
                    xdg_surf_args.as_mut_ptr(),
                )
            };
            if xdg_surface.is_null() {
                unsafe {
                    (st.proxy_destroy)(wl_surface);
                }
                return None;
            }

            let xs_ver = unsafe { (g.proxy_get_version)(xdg_surface) };
            let mut top_args = [WlArgument { n: 0 }];
            let xdg_toplevel = unsafe {
                (g.proxy_marshal_array_flags)(
                    xdg_surface,
                    XDG_SURFACE_GET_TOPLEVEL,
                    st._ifaces.xdg_toplevel.as_ref() as *const WlInterface,
                    xs_ver,
                    0,
                    top_args.as_mut_ptr(),
                )
            };
            if xdg_toplevel.is_null() {
                unsafe {
                    (st.proxy_destroy)(xdg_surface);
                    (st.proxy_destroy)(wl_surface);
                }
                return None;
            }

            let wl_egl_window = unsafe {
                (st.egl_window_create)(
                    wl_surface,
                    super::clamp_wsi_dim(width) as i32,
                    super::clamp_wsi_dim(height) as i32,
                )
            };
            if wl_egl_window.is_null() {
                unsafe {
                    (st.proxy_destroy)(xdg_toplevel);
                    (st.proxy_destroy)(xdg_surface);
                    (st.proxy_destroy)(wl_surface);
                }
                return None;
            }

            let mut surf_state = Box::new(WaylandSurfaceState {
                hwnd,
                wl_surface: wl_surface as usize,
                xdg_surface: xdg_surface as usize,
                xdg_toplevel: xdg_toplevel as usize,
                wl_egl_window: wl_egl_window as usize,
                pending_size: None,
                globals: g_ptr,
            });
            let state_ptr = (surf_state.as_mut() as *mut WaylandSurfaceState).cast::<c_void>();
            let safe_title = CString::new(title.replace('\0', "")).unwrap_or_default();
            unsafe {
                let _ = (g.proxy_add_listener)(
                    xdg_surface,
                    XDG_SURFACE_LISTENER.0.as_ptr() as *mut *const c_void,
                    state_ptr,
                );
                let _ = (g.proxy_add_listener)(
                    xdg_toplevel,
                    XDG_TOPLEVEL_LISTENER.0.as_ptr() as *mut *const c_void,
                    state_ptr,
                );
                let top_ver = (g.proxy_get_version)(xdg_toplevel);
                let mut title_args = [WlArgument {
                    s: safe_title.as_ptr(),
                }];
                let _ = (g.proxy_marshal_array_flags)(
                    xdg_toplevel,
                    XDG_TOPLEVEL_SET_TITLE,
                    ptr::null(),
                    top_ver,
                    0,
                    title_args.as_mut_ptr(),
                );
                let mut empty_args: [WlArgument; 0] = [];
                let surf_ver = (g.proxy_get_version)(wl_surface);
                let _ = (g.proxy_marshal_array_flags)(
                    wl_surface,
                    WL_SURFACE_COMMIT,
                    ptr::null(),
                    surf_ver,
                    0,
                    empty_args.as_mut_ptr(),
                );
                let _ = (st.display_roundtrip)(g.display);
                let _ = (st.display_flush)(g.display);
            }
            let key = wl_egl_window as usize;
            st.surfaces.insert(key, surf_state);
            Some(NativeWindowHandle::Wayland { wl_egl_window: key })
        }

        pub fn resize_window(&self, handle: NativeWindowHandle, width: u32, height: u32) {
            let NativeWindowHandle::Wayland { wl_egl_window } = handle else {
                return;
            };
            let st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.surfaces.contains_key(&wl_egl_window) {
                unsafe {
                    (st.egl_window_resize)(
                        wl_egl_window as *mut c_void,
                        super::clamp_wsi_dim(width) as i32,
                        super::clamp_wsi_dim(height) as i32,
                        0,
                        0,
                    );
                    let _ = (st.display_flush)(st.globals.display);
                }
            }
        }

        pub fn set_title(&self, handle: NativeWindowHandle, title: &str) {
            let NativeWindowHandle::Wayland { wl_egl_window } = handle else {
                return;
            };
            let st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(s) = st.surfaces.get(&wl_egl_window) else {
                return;
            };
            let safe_title = CString::new(title.replace('\0', "")).unwrap_or_default();
            let g = st.globals.as_ref();
            unsafe {
                let top_ver = (g.proxy_get_version)(s.xdg_toplevel as *mut c_void);
                let mut args = [WlArgument {
                    s: safe_title.as_ptr(),
                }];
                let _ = (g.proxy_marshal_array_flags)(
                    s.xdg_toplevel as *mut c_void,
                    XDG_TOPLEVEL_SET_TITLE,
                    ptr::null(),
                    top_ver,
                    0,
                    args.as_mut_ptr(),
                );
                let _ = (st.display_flush)(g.display);
            }
        }

        pub fn destroy_window(&self, handle: NativeWindowHandle) {
            let NativeWindowHandle::Wayland { wl_egl_window } = handle else {
                return;
            };
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(s) = st.surfaces.remove(&wl_egl_window) else {
                return;
            };
            let g = st.globals.as_ref();
            unsafe {
                (st.egl_window_destroy)(s.wl_egl_window as *mut c_void);
                let mut empty: [WlArgument; 0] = [];
                let top_ver = (g.proxy_get_version)(s.xdg_toplevel as *mut c_void);
                let _ = (g.proxy_marshal_array_flags)(
                    s.xdg_toplevel as *mut c_void,
                    XDG_TOPLEVEL_DESTROY,
                    ptr::null(),
                    top_ver,
                    WL_MARSHAL_FLAG_DESTROY,
                    empty.as_mut_ptr(),
                );
                let xs_ver = (g.proxy_get_version)(s.xdg_surface as *mut c_void);
                let _ = (g.proxy_marshal_array_flags)(
                    s.xdg_surface as *mut c_void,
                    XDG_SURFACE_DESTROY,
                    ptr::null(),
                    xs_ver,
                    WL_MARSHAL_FLAG_DESTROY,
                    empty.as_mut_ptr(),
                );
                (st.proxy_destroy)(s.wl_surface as *mut c_void);
                let _ = (st.display_flush)(g.display);
            }
        }

        pub fn pump_events(&self, out: &mut Vec<WglWindowEvent>) {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let dpy = st.globals.display;
            unsafe {
                let _ = (st.display_dispatch_pending)(dpy);
                let _ = (st.display_flush)(dpy);
            }
            if !st.globals.pending_events.is_empty() {
                out.append(&mut st.globals.pending_events);
            }
        }
    }

    /// Unused helper guard keeping `XDG_WM_BASE_DESTROY` documented.
    #[allow(dead_code)]
    const _KEEP_XDG_WM_BASE_DESTROY: u32 = XDG_WM_BASE_DESTROY;

    /// Unified native display backend backing EGL window surfaces.
    pub enum NativeWsi {
        Wayland(WaylandBackend),
        X11(X11Backend),
    }

    impl NativeWsi {
        pub fn native_display_ptr(&self) -> *mut c_void {
            match self {
                Self::Wayland(w) => w.native_display_ptr(),
                Self::X11(x) => x.native_display_ptr(),
            }
        }

        pub fn create_window(
            &self,
            hwnd: u64,
            title: &str,
            width: u32,
            height: u32,
        ) -> Option<NativeWindowHandle> {
            match self {
                Self::Wayland(w) => w.create_window(hwnd, title, width, height),
                Self::X11(x) => x.create_window(hwnd, title, width, height),
            }
        }

        pub fn resize_window(&self, handle: NativeWindowHandle, width: u32, height: u32) {
            match self {
                Self::Wayland(w) => w.resize_window(handle, width, height),
                Self::X11(x) => x.resize_window(handle, width, height),
            }
        }

        pub fn set_title(&self, handle: NativeWindowHandle, title: &str) {
            match self {
                Self::Wayland(w) => w.set_title(handle, title),
                Self::X11(x) => x.set_title(handle, title),
            }
        }

        pub fn destroy_window(&self, handle: NativeWindowHandle) {
            match self {
                Self::Wayland(w) => w.destroy_window(handle),
                Self::X11(x) => x.destroy_window(handle),
            }
        }

        pub fn pump_events(&self, out: &mut Vec<WglWindowEvent>) {
            match self {
                Self::Wayland(w) => w.pump_events(out),
                Self::X11(x) => x.pump_events(out),
            }
        }
    }

    // =========================================================================
    // GDI32 software framebuffer X11 presentation (`XPutImage` via `dlopen`)
    // =========================================================================

    type FnXDefaultGc = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
    type FnXDefaultVisual = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
    type FnXDefaultDepth = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnXCreateImage = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        c_uint,
        c_int,
        c_int,
        *mut c_char,
        c_uint,
        c_uint,
        c_int,
        c_int,
    ) -> *mut c_void;
    type FnXPutImage = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_uint,
        c_uint,
    ) -> c_int;
    type FnXDestroyImage = unsafe extern "C" fn(*mut c_void) -> c_int;

    extern "C" {
        fn malloc(size: usize) -> *mut c_void;
        fn free(ptr: *mut c_void);
    }

    const X_Z_PIXMAP: c_int = 2;

    struct GdiX11Inner {
        backend: X11Backend,
        screen: c_int,
        gc: usize,
        visual: usize,
        depth: c_int,
        create_image: FnXCreateImage,
        put_image: FnXPutImage,
        destroy_image: FnXDestroyImage,
        hwnd_to_win: BTreeMap<u64, (NativeWindowHandle, u32, u32)>,
    }

    struct GdiX11Presenter {
        inner: Mutex<GdiX11Inner>,
    }

    // SAFETY: Serialized behind `inner`.
    unsafe impl Send for GdiX11Presenter {}
    unsafe impl Sync for GdiX11Presenter {}

    impl GdiX11Presenter {
        fn open() -> Option<Self> {
            if !super::env_has_x11() {
                return None;
            }
            let backend = X11Backend::open()?;
            let lib = unsafe { dlopen(c"libX11.so.6".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if lib.is_null() {
                return None;
            }
            let default_screen: FnXDefaultScreen = unsafe { load_sym(lib, c"XDefaultScreen")? };
            let default_gc: FnXDefaultGc = unsafe { load_sym(lib, c"XDefaultGC")? };
            let default_visual: FnXDefaultVisual = unsafe { load_sym(lib, c"XDefaultVisual")? };
            let default_depth: FnXDefaultDepth = unsafe { load_sym(lib, c"XDefaultDepth")? };
            let create_image: FnXCreateImage = unsafe { load_sym(lib, c"XCreateImage")? };
            let put_image: FnXPutImage = unsafe { load_sym(lib, c"XPutImage")? };
            let destroy_image: FnXDestroyImage = unsafe { load_sym(lib, c"XDestroyImage")? };
            let dpy = backend.native_display_ptr();
            let screen = unsafe { default_screen(dpy) };
            let gc = unsafe { default_gc(dpy, screen) } as usize;
            let visual = unsafe { default_visual(dpy, screen) } as usize;
            let depth = unsafe { default_depth(dpy, screen) };
            if gc == 0 || visual == 0 || depth < 24 {
                return None;
            }
            Some(Self {
                inner: Mutex::new(GdiX11Inner {
                    backend,
                    screen,
                    gc,
                    visual,
                    depth,
                    create_image,
                    put_image,
                    destroy_image,
                    hwnd_to_win: BTreeMap::new(),
                }),
            })
        }

        fn present(&self, hwnd: u64, width: u32, height: u32, xrgb: &[u32]) {
            if hwnd == 0
                || width == 0
                || height == 0
                || width > super::MAX_WSI_DIM
                || height > super::MAX_WSI_DIM
            {
                return;
            }
            let Some(count) = (width as usize).checked_mul(height as usize) else {
                return;
            };
            let Some(byte_len) = count.checked_mul(4) else {
                return;
            };
            let Some(bytes_per_line) = (width as c_int).checked_mul(4) else {
                return;
            };
            if byte_len == 0 || xrgb.len() < count {
                return;
            }
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = st.screen;
            let handle = if let Some(&(h, cur_w, cur_h)) = st.hwnd_to_win.get(&hwnd) {
                if cur_w != width || cur_h != height {
                    st.backend.resize_window(h, width, height);
                    st.hwnd_to_win.insert(hwnd, (h, width, height));
                }
                h
            } else {
                let Some(h) = st
                    .backend
                    .create_window(hwnd, "AnotherLayer GDI32", width, height)
                else {
                    return;
                };
                st.hwnd_to_win.insert(hwnd, (h, width, height));
                h
            };
            let NativeWindowHandle::X11 { window } = handle else {
                return;
            };
            // Allocate with libc `malloc` so `XDestroyImage` frees the buffer with matching allocator.
            let raw = unsafe { malloc(byte_len) }.cast::<u8>();
            if raw.is_null() {
                return;
            }
            unsafe {
                ptr::copy_nonoverlapping(xrgb.as_ptr().cast::<u8>(), raw, byte_len);
                let dpy = st.backend.native_display_ptr();
                let img = (st.create_image)(
                    dpy,
                    st.visual as *mut c_void,
                    st.depth as c_uint,
                    X_Z_PIXMAP,
                    0,
                    raw.cast::<c_char>(),
                    width,
                    height,
                    32,
                    bytes_per_line,
                );
                if !img.is_null() {
                    let _ = (st.put_image)(
                        dpy,
                        window,
                        st.gc as *mut c_void,
                        img,
                        0,
                        0,
                        0,
                        0,
                        width,
                        height,
                    );
                    let _ = (st.destroy_image)(img);
                } else {
                    free(raw.cast::<c_void>());
                }
            }
        }
    }

    // =========================================================================
    // GDI32 software framebuffer Wayland `wl_shm` presentation (`dlopen`)
    // =========================================================================

    const WL_SHM_CREATE_POOL: u32 = 0;
    const WL_SHM_POOL_CREATE_BUFFER: u32 = 0;
    const WL_SHM_FORMAT_XRGB8888: u32 = 1;
    const WL_SURFACE_ATTACH: u32 = 1;
    const WL_SURFACE_DAMAGE: u32 = 2;
    const MFD_CLOEXEC: c_uint = 1;
    const PROT_READ_WRITE: c_int = 3;
    const MAP_SHARED: c_int = 1;

    extern "C" {
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, length: i64) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    struct GdiWaylandWindow {
        state: Box<WaylandSurfaceState>,
        width: u32,
        height: u32,
        shm_fd: c_int,
        shm_ptr: *mut u8,
        shm_len: usize,
        wl_pool: usize,
        wl_buffer: usize,
    }

    struct GdiWaylandInner {
        globals: Box<WaylandGlobals>,
        _ifaces: XdgIfaces,
        _registry: usize,
        wl_surface_interface: *const WlInterface,
        wl_shm_pool_interface: *const WlInterface,
        wl_buffer_interface: *const WlInterface,
        display_roundtrip: FnWlDisplayRoundtrip,
        display_dispatch_pending: FnWlDisplayDispatchPending,
        display_flush: FnWlDisplayFlush,
        proxy_destroy: FnWlProxyDestroy,
        windows: BTreeMap<u64, GdiWaylandWindow>,
    }

    struct GdiWaylandPresenter {
        inner: Mutex<GdiWaylandInner>,
    }

    // SAFETY: Serialized behind `inner`.
    unsafe impl Send for GdiWaylandPresenter {}
    unsafe impl Sync for GdiWaylandPresenter {}

    impl GdiWaylandPresenter {
        fn open() -> Option<Self> {
            if !super::env_has_wayland() {
                return None;
            }
            let libwl =
                unsafe { dlopen(c"libwayland-client.so.0".as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if libwl.is_null() {
                return None;
            }
            let display_connect: FnWlDisplayConnect =
                unsafe { load_sym(libwl, c"wl_display_connect")? };
            let display_roundtrip: FnWlDisplayRoundtrip =
                unsafe { load_sym(libwl, c"wl_display_roundtrip")? };
            let display_dispatch_pending: FnWlDisplayDispatchPending =
                unsafe { load_sym(libwl, c"wl_display_dispatch_pending")? };
            let display_flush: FnWlDisplayFlush = unsafe { load_sym(libwl, c"wl_display_flush")? };
            let proxy_add_listener: FnWlProxyAddListener =
                unsafe { load_sym(libwl, c"wl_proxy_add_listener")? };
            let proxy_destroy: FnWlProxyDestroy = unsafe { load_sym(libwl, c"wl_proxy_destroy")? };
            let proxy_marshal_array_flags: FnWlProxyMarshalArrayFlags =
                unsafe { load_sym(libwl, c"wl_proxy_marshal_array_flags")? };
            let proxy_get_version: FnWlProxyGetVersion =
                unsafe { load_sym(libwl, c"wl_proxy_get_version")? };

            let wl_registry_interface =
                unsafe { dlsym(libwl, c"wl_registry_interface".as_ptr()) as *const WlInterface };
            let wl_compositor_interface =
                unsafe { dlsym(libwl, c"wl_compositor_interface".as_ptr()) as *const WlInterface };
            let wl_surface_interface =
                unsafe { dlsym(libwl, c"wl_surface_interface".as_ptr()) as *const WlInterface };
            let wl_shm_interface =
                unsafe { dlsym(libwl, c"wl_shm_interface".as_ptr()) as *const WlInterface };
            let wl_shm_pool_interface =
                unsafe { dlsym(libwl, c"wl_shm_pool_interface".as_ptr()) as *const WlInterface };
            let wl_buffer_interface =
                unsafe { dlsym(libwl, c"wl_buffer_interface".as_ptr()) as *const WlInterface };
            if wl_registry_interface.is_null()
                || wl_compositor_interface.is_null()
                || wl_surface_interface.is_null()
                || wl_shm_interface.is_null()
                || wl_shm_pool_interface.is_null()
                || wl_buffer_interface.is_null()
            {
                return None;
            }

            let dpy = unsafe { display_connect(ptr::null()) };
            if dpy.is_null() {
                return None;
            }

            let ifaces = build_xdg_ifaces();
            let mut globals = Box::new(WaylandGlobals {
                display: dpy,
                compositor: ptr::null_mut(),
                shm: ptr::null_mut(),
                wm_base: ptr::null_mut(),
                proxy_marshal_array_flags,
                proxy_add_listener,
                proxy_get_version,
                wl_compositor_interface,
                wl_shm_interface,
                xdg_wm_base_interface: ifaces.wm_base.as_ref() as *const WlInterface,
                pending_events: Vec::new(),
            });

            let mut get_reg_args = [WlArgument { n: 0 }];
            let registry = unsafe {
                proxy_marshal_array_flags(
                    dpy,
                    1,
                    wl_registry_interface,
                    proxy_get_version(dpy),
                    0,
                    get_reg_args.as_mut_ptr(),
                )
            };
            if registry.is_null() {
                return None;
            }
            unsafe {
                let _ = proxy_add_listener(
                    registry,
                    REGISTRY_LISTENER.0.as_ptr() as *mut *const c_void,
                    (globals.as_mut() as *mut WaylandGlobals).cast(),
                );
                let _ = display_roundtrip(dpy);
            }
            if globals.compositor.is_null() || globals.shm.is_null() || globals.wm_base.is_null() {
                unsafe {
                    proxy_destroy(registry);
                }
                return None;
            }

            Some(Self {
                inner: Mutex::new(GdiWaylandInner {
                    globals,
                    _ifaces: ifaces,
                    _registry: registry as usize,
                    wl_surface_interface,
                    wl_shm_pool_interface,
                    wl_buffer_interface,
                    display_roundtrip,
                    display_dispatch_pending,
                    display_flush,
                    proxy_destroy,
                    windows: BTreeMap::new(),
                }),
            })
        }

        fn release_shm(win: &mut GdiWaylandWindow, proxy_destroy: FnWlProxyDestroy) {
            if win.wl_buffer != 0 {
                unsafe { proxy_destroy(win.wl_buffer as *mut c_void) };
                win.wl_buffer = 0;
            }
            if win.wl_pool != 0 {
                unsafe { proxy_destroy(win.wl_pool as *mut c_void) };
                win.wl_pool = 0;
            }
            if !win.shm_ptr.is_null() && win.shm_len > 0 {
                unsafe {
                    let _ = munmap(win.shm_ptr.cast(), win.shm_len);
                }
                win.shm_ptr = ptr::null_mut();
                win.shm_len = 0;
            }
            if win.shm_fd >= 0 {
                unsafe {
                    let _ = close(win.shm_fd);
                }
                win.shm_fd = -1;
            }
        }

        fn alloc_shm_buffer(
            g: &WaylandGlobals,
            wl_shm_pool_interface: *const WlInterface,
            wl_buffer_interface: *const WlInterface,
            width: u32,
            height: u32,
        ) -> Option<(c_int, *mut u8, usize, usize, usize)> {
            let stride = (width as usize).checked_mul(4)?;
            let byte_len = stride.checked_mul(height as usize)?;
            if byte_len == 0 || byte_len > i32::MAX as usize {
                return None;
            }
            let fd = unsafe { memfd_create(c"al-gdi-shm".as_ptr(), MFD_CLOEXEC) };
            if fd < 0 {
                return None;
            }
            if unsafe { ftruncate(fd, byte_len as i64) } != 0 {
                unsafe {
                    let _ = close(fd);
                }
                return None;
            }
            let mapped = unsafe {
                mmap(
                    ptr::null_mut(),
                    byte_len,
                    PROT_READ_WRITE,
                    MAP_SHARED,
                    fd,
                    0,
                )
            };
            if mapped.is_null() || mapped as isize == -1 {
                unsafe {
                    let _ = close(fd);
                }
                return None;
            }
            let shm_ver = unsafe { (g.proxy_get_version)(g.shm) };
            let mut pool_args = [
                WlArgument { n: 0 },
                WlArgument { i: fd },
                WlArgument { i: byte_len as i32 },
            ];
            let pool = unsafe {
                (g.proxy_marshal_array_flags)(
                    g.shm,
                    WL_SHM_CREATE_POOL,
                    wl_shm_pool_interface,
                    shm_ver,
                    0,
                    pool_args.as_mut_ptr(),
                )
            };
            if pool.is_null() {
                unsafe {
                    let _ = munmap(mapped, byte_len);
                    let _ = close(fd);
                }
                return None;
            }
            let pool_ver = unsafe { (g.proxy_get_version)(pool) };
            let mut buf_args = [
                WlArgument { n: 0 },
                WlArgument { i: 0 },
                WlArgument { i: width as i32 },
                WlArgument { i: height as i32 },
                WlArgument { i: stride as i32 },
                WlArgument {
                    u: WL_SHM_FORMAT_XRGB8888,
                },
            ];
            let buffer = unsafe {
                (g.proxy_marshal_array_flags)(
                    pool,
                    WL_SHM_POOL_CREATE_BUFFER,
                    wl_buffer_interface,
                    pool_ver,
                    0,
                    buf_args.as_mut_ptr(),
                )
            };
            if buffer.is_null() {
                unsafe {
                    let _ = munmap(mapped, byte_len);
                    let _ = close(fd);
                }
                return None;
            }
            Some((
                fd,
                mapped.cast::<u8>(),
                byte_len,
                pool as usize,
                buffer as usize,
            ))
        }

        fn present(&self, hwnd: u64, width: u32, height: u32, xrgb: &[u32]) -> bool {
            if hwnd == 0
                || width == 0
                || height == 0
                || width > super::MAX_WSI_DIM
                || height > super::MAX_WSI_DIM
            {
                return false;
            }
            let Some(count) = (width as usize).checked_mul(height as usize) else {
                return false;
            };
            let Some(byte_len) = count.checked_mul(4) else {
                return false;
            };
            if byte_len == 0 || xrgb.len() < count {
                return false;
            }
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let g_ptr = st.globals.as_mut() as *mut WaylandGlobals;
            let wl_surface_iface = st.wl_surface_interface;
            let wl_shm_pool_iface = st.wl_shm_pool_interface;
            let wl_buffer_iface = st.wl_buffer_interface;
            let roundtrip = st.display_roundtrip;
            let dispatch_pending = st.display_dispatch_pending;
            let flush = st.display_flush;
            let proxy_destroy = st.proxy_destroy;
            let wm_base_iface = st._ifaces.xdg_surface.as_ref() as *const WlInterface;
            let toplevel_iface = st._ifaces.xdg_toplevel.as_ref() as *const WlInterface;

            if let std::collections::btree_map::Entry::Vacant(entry) = st.windows.entry(hwnd) {
                let g = unsafe { &*g_ptr };
                let comp_ver = unsafe { (g.proxy_get_version)(g.compositor) };
                let mut surf_args = [WlArgument { n: 0 }];
                let wl_surface = unsafe {
                    (g.proxy_marshal_array_flags)(
                        g.compositor,
                        WL_COMPOSITOR_CREATE_SURFACE,
                        wl_surface_iface,
                        comp_ver,
                        0,
                        surf_args.as_mut_ptr(),
                    )
                };
                if wl_surface.is_null() {
                    return false;
                }
                let wm_ver = unsafe { (g.proxy_get_version)(g.wm_base) };
                let mut xs_args = [WlArgument { n: 0 }, WlArgument { o: wl_surface }];
                let xdg_surface = unsafe {
                    (g.proxy_marshal_array_flags)(
                        g.wm_base,
                        XDG_WM_BASE_GET_XDG_SURFACE,
                        wm_base_iface,
                        wm_ver,
                        0,
                        xs_args.as_mut_ptr(),
                    )
                };
                if xdg_surface.is_null() {
                    unsafe { proxy_destroy(wl_surface) };
                    return false;
                }
                let xs_ver = unsafe { (g.proxy_get_version)(xdg_surface) };
                let mut top_args = [WlArgument { n: 0 }];
                let xdg_toplevel = unsafe {
                    (g.proxy_marshal_array_flags)(
                        xdg_surface,
                        XDG_SURFACE_GET_TOPLEVEL,
                        toplevel_iface,
                        xs_ver,
                        0,
                        top_args.as_mut_ptr(),
                    )
                };
                if xdg_toplevel.is_null() {
                    unsafe {
                        proxy_destroy(xdg_surface);
                        proxy_destroy(wl_surface);
                    }
                    return false;
                }
                let mut surf_state = Box::new(WaylandSurfaceState {
                    hwnd,
                    wl_surface: wl_surface as usize,
                    xdg_surface: xdg_surface as usize,
                    xdg_toplevel: xdg_toplevel as usize,
                    wl_egl_window: 0,
                    pending_size: None,
                    globals: g_ptr,
                });
                let state_ptr = (surf_state.as_mut() as *mut WaylandSurfaceState).cast::<c_void>();
                let safe_title = CString::new("AnotherLayer Win32").unwrap_or_default();
                unsafe {
                    let _ = (g.proxy_add_listener)(
                        xdg_surface,
                        XDG_SURFACE_LISTENER.0.as_ptr() as *mut *const c_void,
                        state_ptr,
                    );
                    let _ = (g.proxy_add_listener)(
                        xdg_toplevel,
                        XDG_TOPLEVEL_LISTENER.0.as_ptr() as *mut *const c_void,
                        state_ptr,
                    );
                    let top_ver = (g.proxy_get_version)(xdg_toplevel);
                    let mut title_args = [WlArgument {
                        s: safe_title.as_ptr(),
                    }];
                    let _ = (g.proxy_marshal_array_flags)(
                        xdg_toplevel,
                        XDG_TOPLEVEL_SET_TITLE,
                        ptr::null(),
                        top_ver,
                        0,
                        title_args.as_mut_ptr(),
                    );
                    let mut empty_args: [WlArgument; 0] = [];
                    let surf_ver = (g.proxy_get_version)(wl_surface);
                    let _ = (g.proxy_marshal_array_flags)(
                        wl_surface,
                        WL_SURFACE_COMMIT,
                        ptr::null(),
                        surf_ver,
                        0,
                        empty_args.as_mut_ptr(),
                    );
                    let _ = roundtrip(g.display);
                }
                entry.insert(GdiWaylandWindow {
                    state: surf_state,
                    width: 0,
                    height: 0,
                    shm_fd: -1,
                    shm_ptr: ptr::null_mut(),
                    shm_len: 0,
                    wl_pool: 0,
                    wl_buffer: 0,
                });
            }

            let Some(win) = st.windows.get_mut(&hwnd) else {
                return false;
            };
            let g = unsafe { &*g_ptr };
            if win.width != width || win.height != height || win.wl_buffer == 0 {
                Self::release_shm(win, proxy_destroy);
                let Some((fd, ptr_u8, len, pool, buffer)) =
                    Self::alloc_shm_buffer(g, wl_shm_pool_iface, wl_buffer_iface, width, height)
                else {
                    return false;
                };
                win.shm_fd = fd;
                win.shm_ptr = ptr_u8;
                win.shm_len = len;
                win.wl_pool = pool;
                win.wl_buffer = buffer;
                win.width = width;
                win.height = height;
            }
            if win.shm_ptr.is_null() || win.shm_len < byte_len {
                return false;
            }
            unsafe {
                ptr::copy_nonoverlapping(xrgb.as_ptr().cast::<u8>(), win.shm_ptr, byte_len);
                let wl_surface = win.state.wl_surface as *mut c_void;
                let surf_ver = (g.proxy_get_version)(wl_surface);
                let mut attach_args = [
                    WlArgument {
                        o: win.wl_buffer as *mut c_void,
                    },
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                ];
                let _ = (g.proxy_marshal_array_flags)(
                    wl_surface,
                    WL_SURFACE_ATTACH,
                    ptr::null(),
                    surf_ver,
                    0,
                    attach_args.as_mut_ptr(),
                );
                let mut dmg_args = [
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                    WlArgument { i: width as i32 },
                    WlArgument { i: height as i32 },
                ];
                let _ = (g.proxy_marshal_array_flags)(
                    wl_surface,
                    WL_SURFACE_DAMAGE,
                    ptr::null(),
                    surf_ver,
                    0,
                    dmg_args.as_mut_ptr(),
                );
                let mut empty_args: [WlArgument; 0] = [];
                let _ = (g.proxy_marshal_array_flags)(
                    wl_surface,
                    WL_SURFACE_COMMIT,
                    ptr::null(),
                    surf_ver,
                    0,
                    empty_args.as_mut_ptr(),
                );
                let _ = dispatch_pending(g.display);
                let _ = flush(g.display);
            }
            if super::super::gdi_framebuffer::gdi_trace_enabled() {
                eprintln!("[gdi-wl] presented hwnd=0x{hwnd:x} {width}x{height} via wl_shm");
            }
            true
        }
    }

    /// Presents a GDI32 `0x00RR_GGBB` software framebuffer to a live Wayland (`wl_shm`)
    /// window when available, falling back to X11 (`XPutImage`).
    pub fn present_gdi_xrgb(hwnd: u64, width: u32, height: u32, xrgb: &[u32]) {
        static WL_PRESENTER: std::sync::OnceLock<Option<GdiWaylandPresenter>> =
            std::sync::OnceLock::new();
        static X11_PRESENTER: std::sync::OnceLock<Option<GdiX11Presenter>> =
            std::sync::OnceLock::new();

        let prefer_x11 = std::env::var("AL_WGL_PLATFORM")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("x11"));
        if !prefer_x11 && super::env_has_wayland() {
            if let Some(wl) = WL_PRESENTER.get_or_init(GdiWaylandPresenter::open).as_ref() {
                if wl.present(hwnd, width, height, xrgb) {
                    return;
                }
            }
        }
        if let Some(p) = X11_PRESENTER.get_or_init(GdiX11Presenter::open).as_ref() {
            p.present(hwnd, width, height, xrgb);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_order_respects_headless_and_preference() {
        // Headless always picks surfaceless only, even if displays exist.
        assert_eq!(
            select_platform_order(true, None, true, true),
            vec![EglPlatform::Surfaceless]
        );
        assert_eq!(
            select_platform_order(true, Some("x11"), true, true),
            vec![EglPlatform::Surfaceless]
        );
        assert_eq!(
            select_platform_order(false, Some("headless"), true, true),
            vec![EglPlatform::Surfaceless]
        );

        // Default non-headless prefers Wayland -> X11 -> Surfaceless.
        assert_eq!(
            select_platform_order(false, None, true, true),
            vec![
                EglPlatform::Wayland,
                EglPlatform::X11,
                EglPlatform::Surfaceless
            ]
        );
        assert_eq!(
            select_platform_order(false, None, false, true),
            vec![EglPlatform::X11, EglPlatform::Surfaceless]
        );
        assert_eq!(
            select_platform_order(false, None, false, false),
            vec![EglPlatform::Surfaceless]
        );

        // Explicit AL_WGL_PLATFORM=x11 prioritizes X11 with Wayland + Surfaceless fallbacks.
        assert_eq!(
            select_platform_order(false, Some("x11"), true, true),
            vec![
                EglPlatform::X11,
                EglPlatform::Wayland,
                EglPlatform::Surfaceless
            ]
        );
        assert_eq!(
            select_platform_order(false, Some("WAYLAND"), true, true),
            vec![
                EglPlatform::Wayland,
                EglPlatform::X11,
                EglPlatform::Surfaceless
            ]
        );
    }

    #[test]
    fn x11_event_struct_offsets_match_lp64() {
        assert_eq!(std::mem::offset_of!(XConfigureEvent, window), 40);
        assert_eq!(std::mem::offset_of!(XConfigureEvent, width), 56);
        assert_eq!(std::mem::offset_of!(XConfigureEvent, height), 60);
        assert_eq!(std::mem::offset_of!(XClientMessageEvent, window), 32);
        assert_eq!(std::mem::offset_of!(XClientMessageEvent, data_l), 56);
        assert_eq!(EglPlatform::X11.egl_enum(), 0x31D5);
        assert_eq!(EglPlatform::Wayland.egl_enum(), 0x31D8);
        assert_eq!(EglPlatform::Surfaceless.egl_enum(), 0x31DD);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_wayland_and_x11_dlopen_probe_is_safe() {
        // Only assert graceful behavior; CI/headless hosts may not have live compositors.
        let mut events = Vec::new();
        if env_has_wayland() {
            if let Some(wl) = imp::WaylandBackend::open() {
                assert!(!wl.native_display_ptr().is_null());
                wl.pump_events(&mut events);
            }
        }
        if env_has_x11() {
            if let Some(x11) = imp::X11Backend::open() {
                assert!(!x11.native_display_ptr().is_null());
                x11.pump_events(&mut events);
            }
        }
    }
}
