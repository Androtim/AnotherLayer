//! Sandboxed pure-Rust Win64 HLE extensions closing the remaining imports
//! required by `wgpu-native`, `raylib`, and `SDL3` on Linux PE64 execution
//! (`version.dll` ANSI wrappers, `setupapi.dll` / PnP `CM_*`, `imm32.dll`,
//! `ole32.dll!CLSIDFromString`, `shell32.dll`, `gdi32.dll`, `kernel32.dll`,
//! and `user32.dll`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::{
    default_os_ext, engine_ui_sys, godot_msvcrt_gdi_final::PixelFormatDescriptor,
    lookup_win64_os_export, read_cstr_bounded, read_wstr_bounded, version_rsrc,
    ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, E_INVALIDARG, S_OK,
};
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const GDI32_DLL: &str = "gdi32.dll";
const IMM32_DLL: &str = "imm32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const OLE32_DLL: &str = "ole32.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const SHELL32_DLL: &str = "shell32.dll";
const USER32_DLL: &str = "user32.dll";
const VERSION_DLL: &str = "version.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_STR_UNITS: usize = 4096;

const ERROR_INVALID_FLAGS: u32 = 1004;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_INVALID_MENU_HANDLE: u32 = 1401;
const ERROR_INVALID_CURSOR_HANDLE: u32 = 1402;
const ERROR_CLASS_DOES_NOT_EXIST: u32 = 1411;

const CLR_INVALID: u32 = 0xFFFF_FFFF;
const CO_E_CLASSSTRING: i32 = 0x8004_01F3u32 as i32;

const CR_SUCCESS: u32 = 0x0000_0000;
const CR_INVALID_POINTER: u32 = 0x0000_0003;
const CR_INVALID_FLAG: u32 = 0x0000_0004;
const CR_NO_SUCH_DEVNODE: u32 = 0x0000_000D;
const CR_BUFFER_SMALL: u32 = 0x0000_001A;

const ES_CONTINUOUS: u32 = 0x8000_0000;
const ES_VALID_MASK: u32 = 0x8000_0047;

const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;

const CT_CTYPE1: u32 = 1;
const CT_CTYPE2: u32 = 2;
const CT_CTYPE3: u32 = 4;

const NORM_IGNORECASE: u32 = 0x0000_0001;
const LINGUISTIC_IGNORECASE: u32 = 0x0000_0010;
const CSTR_LESS_THAN: i32 = 1;
const CSTR_EQUAL: i32 = 2;
const CSTR_GREATER_THAN: i32 = 3;

const LCMAP_LOWERCASE: u32 = 0x0000_0100;
const LCMAP_UPPERCASE: u32 = 0x0000_0200;
const LCMAP_TITLECASE: u32 = 0x0000_0300;
const LCMAP_SORTKEY: u32 = 0x0000_0400;
const LCMAP_BYTEREV: u32 = 0x0000_0800;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
const EXCEPTION_EXECUTE_HANDLER: i32 = 1;

const PFD_DOUBLEBUFFER: u32 = 0x0000_0001;
const PFD_DRAW_TO_WINDOW: u32 = 0x0000_0004;
const PFD_SUPPORT_OPENGL: u32 = 0x0000_0020;
const PFD_TYPE_RGBA: u8 = 0;
const PFD_MAIN_PLANE: u8 = 0;

const DISPLAY_DEVICE_ATTACHED_TO_DESKTOP: u32 = 0x0000_0001;
const DISPLAY_DEVICE_PRIMARY_DEVICE: u32 = 0x0000_0004;
const DISPLAY_DEVICE_ACTIVE: u32 = 0x0000_0001;
const DISPLAY_DEVICE_ATTACHED: u32 = 0x0000_0002;
const DISPLAY_DEVICE_W_BYTES: usize = 840;

const ENUM_CURRENT_SETTINGS: u32 = u32::MAX;
const ENUM_REGISTRY_SETTINGS: u32 = u32::MAX - 1;
const DEVMODE_W_BYTES: usize = 220;
const DEVMODE_W_MIN_BYTES: usize = 188;
const DM_POSITION: u32 = 0x0000_0020;
const DM_DISPLAYORIENTATION: u32 = 0x0000_0080;
const DM_BITSPERPEL: u32 = 0x0004_0000;
const DM_PELSWIDTH: u32 = 0x0008_0000;
const DM_PELSHEIGHT: u32 = 0x0010_0000;
const DM_DISPLAYFREQUENCY: u32 = 0x0040_0000;
const CDS_TEST: u32 = 0x0000_0002;
const DISP_CHANGE_SUCCESSFUL: i32 = 0;
const DISP_CHANGE_BADMODE: i32 = -2;

const DESKTOP_HWND_SENTINEL: usize = 0x0001_0001;
const CURSOR_HANDLE_BASE: usize = 0x4355_0000;
const ICON_HANDLE_BASE: usize = 0x4943_0001;
const WIN_MSG_ATOM_BASE: u32 = 0xC000;
const WIN_MSG_ATOM_MAX: u32 = 0xFFFF;

const GWL_STYLE: i32 = -16;
const GCL_STYLE: i32 = -26;
const GCW_ATOM: i32 = -32;
const GCLP_WNDPROC: i32 = -24;
const GCLP_HMODULE: i32 = -16;
const GCLP_HICON: i32 = -14;
const GCLP_HCURSOR: i32 = -12;
const GCLP_HBRBACKGROUND: i32 = -10;
const GCLP_HICONSM: i32 = -34;

const MF_BYPOSITION: u32 = 0x0000_0400;
const MF_CHECKED: u32 = 0x0000_0008;
const MF_UNCHECKED: u32 = 0x0000_0000;
const MF_GRAYED: u32 = 0x0000_0001;
const MF_DISABLED: u32 = 0x0000_0002;
const MF_POPUP: u32 = 0x0000_0010;
const MF_SEPARATOR: u32 = 0x0000_0800;

const MIIM_STATE: u32 = 0x0000_0001;
const MIIM_ID: u32 = 0x0000_0002;
const MIIM_SUBMENU: u32 = 0x0000_0004;
const MIIM_STRING: u32 = 0x0000_0040;
const MIIM_FTYPE: u32 = 0x0000_0100;
const MFS_GRAYED: u32 = 0x0000_0003;
const MFS_CHECKED: u32 = 0x0000_0008;

const LWA_COLORKEY: u32 = 0x0000_0001;
const LWA_ALPHA: u32 = 0x0000_0002;

const IMAGE_BITMAP: u32 = 0;
const IMAGE_ICON: u32 = 1;
const IMAGE_CURSOR: u32 = 2;
const LR_LOADFROMFILE: u32 = 0x0000_0010;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

#[cfg(target_arch = "x86_64")]
macro_rules! win64_fn_ptr {
    (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! win64_fn_ptr {
    (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
}

/// Win32 `POINT` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

const _: () = assert!(std::mem::size_of::<Point>() == 8);

/// Win32 `RECT` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

const _: () = assert!(std::mem::size_of::<Rect>() == 16);

/// Win32 `SIZE` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GdiSize {
    pub cx: i32,
    pub cy: i32,
}

const _: () = assert!(std::mem::size_of::<GdiSize>() == 8);

/// Win32 `SYSTEMTIME` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemTime {
    pub w_year: u16,
    pub w_month: u16,
    pub w_day_of_week: u16,
    pub w_day: u16,
    pub w_hour: u16,
    pub w_minute: u16,
    pub w_second: u16,
    pub w_milliseconds: u16,
}

const _: () = assert!(std::mem::size_of::<SystemTime>() == 16);

/// Win32 `SYSTEM_POWER_STATUS` layout (12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemPowerStatus {
    pub ac_line_status: u8,
    pub battery_flag: u8,
    pub battery_life_percent: u8,
    pub system_status_flag: u8,
    pub battery_life_time: u32,
    pub battery_full_life_time: u32,
}

const _: () = assert!(std::mem::size_of::<SystemPowerStatus>() == 12);

/// Win32 `TEXTMETRICW` layout (60 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextMetricW {
    pub tm_height: i32,
    pub tm_ascent: i32,
    pub tm_descent: i32,
    pub tm_internal_leading: i32,
    pub tm_external_leading: i32,
    pub tm_ave_char_width: i32,
    pub tm_max_char_width: i32,
    pub tm_weight: i32,
    pub tm_overhang: i32,
    pub tm_digitized_aspect_x: i32,
    pub tm_digitized_aspect_y: i32,
    pub tm_first_char: u16,
    pub tm_last_char: u16,
    pub tm_default_char: u16,
    pub tm_break_char: u16,
    pub tm_italic: u8,
    pub tm_underlined: u8,
    pub tm_struck_out: u8,
    pub tm_pitch_and_family: u8,
    pub tm_char_set: u8,
}

const _: () = assert!(std::mem::size_of::<TextMetricW>() == 60);

/// Win32 `WINDOWPLACEMENT` layout (44 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WindowPlacement {
    pub length: u32,
    pub flags: u32,
    pub show_cmd: u32,
    pub pt_min_position: Point,
    pub pt_max_position: Point,
    pub rc_normal_position: Rect,
}

const _: () = assert!(std::mem::size_of::<WindowPlacement>() == 44);

/// Win64 `WNDCLASSEXW` layout (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WndClassExW {
    pub cb_size: u32,
    pub style: u32,
    pub lpfn_wnd_proc: usize,
    pub cb_cls_extra: i32,
    pub cb_wnd_extra: i32,
    pub h_instance: usize,
    pub h_icon: usize,
    pub h_cursor: usize,
    pub hbr_background: usize,
    pub lpsz_menu_name: usize,
    pub lpsz_class_name: usize,
    pub h_icon_sm: usize,
}

const _: () = assert!(std::mem::size_of::<WndClassExW>() == 80);

/// Win64 `MENUITEMINFOW` layout (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct MenuItemInfoW {
    cb_size: u32,
    f_mask: u32,
    f_type: u32,
    f_state: u32,
    w_id: u32,
    h_sub_menu: *mut c_void,
    hbmp_checked: *mut c_void,
    hbmp_unchecked: *mut c_void,
    dw_item_data: usize,
    dw_type_data: *mut u16,
    cch: u32,
    hbmp_item: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<MenuItemInfoW>() == 80);

/// Hook callback resolving a window class by name or atom to `(atom, wndproc)`.
pub type LookupWindowClassHook = fn(Result<&str, u16>) -> Option<(u16, usize)>;

/// Runtime hooks bridging `sdl3_raylib_wgpu` with an active `al-runtime` Linux PE64 execution.
pub struct Sdl3RaylibWgpuRuntimeHooks {
    pub set_end_of_file: fn(h_file: *mut c_void) -> Result<(), u32>,
    pub is_console_input_handle: fn(h: *mut c_void) -> bool,
    pub pc_to_image_base: fn(pc: usize) -> Option<usize>,
    pub free_library_and_exit_thread: fn(h_module: *mut c_void, exit_code: u32) -> !,
    pub unhandled_exception_filter: fn(exc_info: *const c_void) -> Option<i32>,
    pub lookup_window_class: LookupWindowClassHook,
    pub is_known_window: fn(hwnd: u64) -> bool,
    pub clear_dirty_paint: fn(hwnd: u64),
    pub has_pending_messages: fn() -> bool,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static Sdl3RaylibWgpuRuntimeHooks>> =
    RwLock::new(None);

/// Callback invoked when `SetParent(child, new_parent)` succeeds.
pub type SetParentHookFn = fn(u64, u64);

static ACTIVE_SET_PARENT_HOOK: RwLock<Option<SetParentHookFn>> = RwLock::new(None);

/// Installs or clears the optional `SetParent(child, new_parent)` notification hook.
pub fn set_parent_hook(hook: Option<SetParentHookFn>) {
    *ACTIVE_SET_PARENT_HOOK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
}

/// Installs or clears active runtime hooks for `sdl3_raylib_wgpu`.
pub fn set_runtime_hooks(hooks: Option<&'static Sdl3RaylibWgpuRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static Sdl3RaylibWgpuRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Debug, Clone, Copy)]
struct DisplayModeState {
    width: u32,
    height: u32,
    bpp: u32,
    freq: u32,
}

impl Default for DisplayModeState {
    fn default() -> Self {
        Self {
            width: engine_ui_sys::VIRTUAL_DISPLAY_WIDTH as u32,
            height: engine_ui_sys::VIRTUAL_DISPLAY_HEIGHT as u32,
            bpp: 32,
            freq: 60,
        }
    }
}

/// Thread-safe state for `sdl3_raylib_wgpu` Win64 OS extensions.
#[derive(Debug)]
pub struct Sdl3RaylibWgpuState {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    thread_exec_state: AtomicU32,
    ansi_version_strings: Mutex<Vec<Pin<Box<[u8]>>>>,
    gamma_ramps: Mutex<BTreeMap<usize, [u16; 768]>>,
    gdi_pixels: Mutex<BTreeMap<(usize, i32, i32), u32>>,
    display_mode: Mutex<DisplayModeState>,
    active_hwnd: Mutex<u64>,
    pub(super) focused_hwnd: Mutex<u64>,
    disabled_hwnds: Mutex<BTreeSet<u64>>,
    window_parents: Mutex<BTreeMap<u64, u64>>,
    window_placements: Mutex<BTreeMap<u64, WindowPlacement>>,
    flashed_hwnds: Mutex<BTreeSet<u64>>,
    layered_attrs: Mutex<BTreeMap<u64, (u32, u8, u32)>>,
    window_menus: Mutex<BTreeMap<u64, usize>>,
    next_win_msg_atom: AtomicU32,
    win_msg_atoms: Mutex<BTreeMap<String, u32>>,
    next_icon_handle: AtomicUsize,
    loaded_icons: Mutex<BTreeSet<usize>>,
    standalone_windows: Mutex<BTreeSet<u64>>,
    standalone_classes: Mutex<BTreeMap<String, (u16, usize)>>,
}

impl Default for Sdl3RaylibWgpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl Sdl3RaylibWgpuState {
    /// Creates an isolated `Sdl3RaylibWgpuState` with zero host escapes.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            attached_windows: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            thread_exec_state: AtomicU32::new(ES_CONTINUOUS),
            ansi_version_strings: Mutex::new(Vec::new()),
            gamma_ramps: Mutex::new(BTreeMap::new()),
            gdi_pixels: Mutex::new(BTreeMap::new()),
            display_mode: Mutex::new(DisplayModeState::default()),
            active_hwnd: Mutex::new(0),
            focused_hwnd: Mutex::new(0),
            disabled_hwnds: Mutex::new(BTreeSet::new()),
            window_parents: Mutex::new(BTreeMap::new()),
            window_placements: Mutex::new(BTreeMap::new()),
            flashed_hwnds: Mutex::new(BTreeSet::new()),
            layered_attrs: Mutex::new(BTreeMap::new()),
            window_menus: Mutex::new(BTreeMap::new()),
            next_win_msg_atom: AtomicU32::new(WIN_MSG_ATOM_BASE),
            win_msg_atoms: Mutex::new(BTreeMap::new()),
            next_icon_handle: AtomicUsize::new(ICON_HANDLE_BASE),
            loaded_icons: Mutex::new(BTreeSet::new()),
            standalone_windows: Mutex::new(BTreeSet::new()),
            standalone_classes: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`].
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional [`WindowRuntime`].
    pub fn attach_windows(&self, windows: Arc<WindowRuntime>) {
        *self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(windows);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks and clears transient execution state.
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
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.window_placements
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ansi_version_strings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns the most recent Win32 error recorded on the calling thread.
    #[must_use]
    pub fn thread_last_error() -> u32 {
        THREAD_LAST_ERROR.with(Cell::get)
    }

    /// Registers a standalone window handle for isolated unit tests.
    pub fn register_standalone_window(&self, hwnd: u64) {
        if hwnd != 0 {
            self.standalone_windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd);
        }
    }

    /// Registers a standalone window class for isolated unit tests.
    pub fn register_standalone_class(&self, name: &str, atom: u16, wndproc: usize) {
        self.standalone_classes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name.to_ascii_lowercase(), (atom, wndproc));
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        THREAD_LAST_ERROR.with(|c| c.set(code));
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn windows(&self) -> Option<Arc<WindowRuntime>> {
        self.attached_windows
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Associates a loaded `HMENU` handle with `hwnd` so `GetMenu` and top-level
    /// GDI32 menu bar painting see the live menu.
    pub fn set_window_menu(&self, hwnd: u64, h_menu: usize) {
        if hwnd == 0 {
            return;
        }
        let mut map = self
            .window_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if h_menu == 0 {
            map.remove(&hwnd);
        } else {
            map.insert(hwnd, h_menu);
        }
    }

    /// Returns the `HMENU` currently associated with `hwnd`, if any.
    #[must_use]
    pub fn get_window_menu(&self, hwnd: u64) -> Option<usize> {
        self.window_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Returns whether `hwnd` has been explicitly disabled via `EnableWindow(hwnd, FALSE)`.
    #[must_use]
    pub fn is_window_disabled(&self, hwnd: u64) -> bool {
        self.disabled_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hwnd)
    }

    /// Test helper to update disabled state directly without requiring a full runtime window hook.
    #[cfg(test)]
    pub fn set_window_disabled_for_test(&self, hwnd: u64, disabled: bool) {
        let mut set = self
            .disabled_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if disabled {
            set.insert(hwnd);
        } else {
            set.remove(&hwnd);
        }
    }

    fn is_known_window(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        if self
            .windows()
            .is_some_and(|w| w.window_state(hwnd).is_some())
        {
            return true;
        }
        if active_hooks().is_some_and(|h| (h.is_known_window)(hwnd)) {
            return true;
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hwnd)
    }
}

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn utf16_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn write_wstr_fixed(dst: *mut u16, cap_units: usize, text: &str) {
    let mut written = 0usize;
    for u in text.encode_utf16() {
        if written + 1 >= cap_units {
            break;
        }
        // SAFETY: Caller guarantees `dst` has `cap_units` writable `u16` elements.
        unsafe { ptr::write_unaligned(dst.add(written), u) };
        written += 1;
    }
    if cap_units > 0 {
        // SAFETY: `written < cap_units`.
        unsafe { ptr::write_unaligned(dst.add(written), 0) };
    }
}

// ---- 1. version.dll ANSI Wrappers (3 symbols) ----

win64_abi_fn!(hle_get_file_version_info_size_a(
    lptstr_filename: *const u8,
    lpdw_handle: *mut u32,
) -> u32 {
    if is_valid_guest_mut_ptr(lpdw_handle) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lpdw_handle, 0) };
    }
    // SAFETY: Validated bounded guest C-string read.
    let Some(path) = (unsafe { read_cstr_bounded(lptstr_filename, MAX_STR_UNITS) }) else {
        default_os_ext().sdl3_raylib_wgpu.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let w_path = utf16_z(&path);
    // SAFETY: `w_path` is a valid NUL-terminated UTF-16LE buffer.
    unsafe {
        default_os_ext()
            .version_rsrc
            .get_file_version_info_size_ex_w(
                version_rsrc::FILE_VER_GET_LOCALISED,
                w_path.as_ptr(),
                lpdw_handle,
            )
    }
});

win64_abi_fn!(hle_get_file_version_info_a(
    lptstr_filename: *const u8,
    dw_handle: u32,
    dw_len: u32,
    lp_data: *mut c_void,
) -> i32 {
    // SAFETY: Validated bounded guest C-string read.
    let Some(path) = (unsafe { read_cstr_bounded(lptstr_filename, MAX_STR_UNITS) }) else {
        default_os_ext().sdl3_raylib_wgpu.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let w_path = utf16_z(&path);
    // SAFETY: `w_path` is a valid NUL-terminated UTF-16LE buffer.
    unsafe {
        default_os_ext().version_rsrc.get_file_version_info_ex_w(
            version_rsrc::FILE_VER_GET_LOCALISED,
            w_path.as_ptr(),
            dw_handle,
            dw_len,
            lp_data,
        )
    }
});

win64_abi_fn!(hle_ver_query_value_a(
    p_block: *const c_void,
    lp_sub_block: *const u8,
    lplp_buffer: *mut *mut c_void,
    pu_len: *mut u32,
) -> i32 {
    // SAFETY: Validated bounded guest C-string read.
    let Some(sub_block) = (unsafe { read_cstr_bounded(lp_sub_block, MAX_STR_UNITS) }) else {
        if is_valid_guest_mut_ptr(lplp_buffer) {
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(lplp_buffer, ptr::null_mut()) };
        }
        if is_valid_guest_mut_ptr(pu_len) {
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(pu_len, 0) };
        }
        default_os_ext().sdl3_raylib_wgpu.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let w_sub = utf16_z(&sub_block);
    let mut out_ptr: *mut c_void = ptr::null_mut();
    let mut out_len: u32 = 0;
    // SAFETY: `w_sub`, `out_ptr`, and `out_len` are valid stack-backed targets.
    let ok = unsafe {
        default_os_ext().version_rsrc.ver_query_value_w(
            p_block,
            w_sub.as_ptr(),
            &mut out_ptr,
            &mut out_len,
        )
    };
    if ok == 0 {
        if is_valid_guest_mut_ptr(lplp_buffer) {
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(lplp_buffer, ptr::null_mut()) };
        }
        if is_valid_guest_mut_ptr(pu_len) {
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(pu_len, 0) };
        }
        return 0;
    }

    let is_string_info = sub_block
        .get(..16)
        .is_some_and(|p| p.eq_ignore_ascii_case("\\StringFileInfo\\"));
    if is_string_info && !out_ptr.is_null() && out_len > 0 {
        let units = out_len as usize;
        // SAFETY: `ver_query_value_w` returned a valid UTF-16 slice inside `p_block`.
        let w_slice = unsafe { std::slice::from_raw_parts(out_ptr.cast::<u16>(), units) };
        let nul_pos = w_slice.iter().position(|&c| c == 0).unwrap_or(units);
        let text = String::from_utf16_lossy(&w_slice[..nul_pos]);
        let mut ansi = text.into_bytes();
        ansi.push(0);
        let ansi_len = ansi.len() as u32;
        let pinned = Pin::new(ansi.into_boxed_slice());
        let ansi_ptr = pinned.as_ptr().cast_mut().cast::<c_void>();
        default_os_ext()
            .sdl3_raylib_wgpu
            .ansi_version_strings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(pinned);
        out_ptr = ansi_ptr;
        out_len = ansi_len;
    }

    if is_valid_guest_mut_ptr(lplp_buffer) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lplp_buffer, out_ptr) };
    }
    if is_valid_guest_mut_ptr(pu_len) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pu_len, out_len) };
    }
    1
});

// ---- 2. setupapi.dll (5 symbols) ----

win64_abi_fn!(hle_setup_di_get_class_devs_a(
    class_guid: *const c_void,
    enumerator: *const u8,
    hwnd_parent: *mut c_void,
    flags: u32,
) -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(SETUPAPI_DLL, "SetupDiGetClassDevsA", HleCallDisposition::Stubbed);
    let w_enum = if is_valid_guest_ptr(enumerator) {
        // SAFETY: Validated guest C-string pointer.
        unsafe { read_cstr_bounded(enumerator, MAX_STR_UNITS) }.map(|s| utf16_z(&s))
    } else {
        None
    };
    if let Some(addr) = lookup_win64_os_export(SETUPAPI_DLL, "SetupDiGetClassDevsW") {
        // SAFETY: Signature matches `SetupDiGetClassDevsW` in `bgfx_wgpu_100`.
        let f: win64_fn_ptr!(fn(*const c_void, *const u16, *mut c_void, u32) -> *mut c_void) =
            unsafe { std::mem::transmute(addr as usize) };
        let enum_ptr = w_enum.as_ref().map_or(ptr::null(), |v| v.as_ptr());
        return unsafe { f(class_guid, enum_ptr, hwnd_parent, flags) };
    }
    st.set_last_error(ERROR_SUCCESS);
    usize::MAX as *mut c_void
});

win64_abi_fn!(hle_setup_di_get_device_instance_id_a(
    device_info_set: *mut c_void,
    device_info_data: *const c_void,
    device_instance_id: *mut u8,
    device_instance_id_size: u32,
    required_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiGetDeviceInstanceIdA",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_mut_ptr(required_size) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    if is_valid_guest_mut_ptr(device_instance_id) && device_instance_id_size > 0 {
        // SAFETY: Validated writable guest pointer with non-zero capacity.
        unsafe { ptr::write_unaligned(device_instance_id, 0) };
    }
    if device_info_set.is_null()
        || (device_info_set as usize) == usize::MAX
        || default_os_ext().bgfx_wgpu.active_devinfo_count() == 0
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(device_info_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

win64_abi_fn!(hle_cm_locate_dev_node_a(
    pdn_dev_inst: *mut u32,
    _p_device_id: *const u8,
    ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(SETUPAPI_DLL, "CM_Locate_DevNodeA", HleCallDisposition::Stubbed);
    if !is_valid_guest_mut_ptr(pdn_dev_inst) {
        return CR_INVALID_POINTER;
    }
    // SAFETY: Validated writable guest pointer.
    unsafe { ptr::write_unaligned(pdn_dev_inst, 0) };
    if (ul_flags & !0x7) != 0 {
        return CR_INVALID_FLAG;
    }
    CR_NO_SUCH_DEVNODE
});

win64_abi_fn!(hle_cm_get_parent(
    pdn_dev_inst: *mut u32,
    _dn_dev_inst: u32,
    ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(SETUPAPI_DLL, "CM_Get_Parent", HleCallDisposition::Stubbed);
    if !is_valid_guest_mut_ptr(pdn_dev_inst) {
        return CR_INVALID_POINTER;
    }
    // SAFETY: Validated writable guest pointer.
    unsafe { ptr::write_unaligned(pdn_dev_inst, 0) };
    if ul_flags != 0 {
        return CR_INVALID_FLAG;
    }
    CR_NO_SUCH_DEVNODE
});

win64_abi_fn!(hle_cm_get_device_id_a(
    _dn_dev_inst: u32,
    buffer: *mut u8,
    buffer_len: u32,
    ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(SETUPAPI_DLL, "CM_Get_Device_IDA", HleCallDisposition::Stubbed);
    if !is_valid_guest_mut_ptr(buffer) {
        return CR_INVALID_POINTER;
    }
    if buffer_len == 0 {
        return CR_BUFFER_SMALL;
    }
    // SAFETY: Validated writable guest pointer with `buffer_len > 0`.
    unsafe { ptr::write_unaligned(buffer, 0) };
    if ul_flags != 0 {
        return CR_INVALID_FLAG;
    }
    CR_NO_SUCH_DEVNODE
});

win64_abi_fn!(hle_cm_get_device_id_w(
    _dn_dev_inst: u32,
    buffer: *mut u16,
    buffer_len: u32,
    ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        "cfgmgr32.dll",
        "CM_Get_Device_IDW",
        HleCallDisposition::Stubbed,
    );
    if !is_valid_guest_mut_ptr(buffer) {
        return CR_INVALID_POINTER;
    }
    if buffer_len == 0 {
        return CR_BUFFER_SMALL;
    }
    // SAFETY: Validated writable guest pointer with `buffer_len > 0`.
    unsafe { ptr::write_unaligned(buffer, 0) };
    if ul_flags != 0 {
        return CR_INVALID_FLAG;
    }
    CR_NO_SUCH_DEVNODE
});

win64_abi_fn!(hle_cm_get_dev_node_registry_property_w(
    _dn_dev_inst: u32,
    _ul_property: u32,
    pul_reg_data_type: *mut u32,
    buffer: *mut u8,
    pul_length: *mut u32,
    ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        "cfgmgr32.dll",
        "CM_Get_DevNode_Registry_PropertyW",
        HleCallDisposition::Stubbed,
    );
    if ul_flags != 0 {
        return CR_INVALID_FLAG;
    }
    if is_valid_guest_mut_ptr(pul_reg_data_type) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pul_reg_data_type, 0) };
    }
    if is_valid_guest_mut_ptr(pul_length) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pul_length, 0) };
    }
    if !buffer.is_null() && !is_valid_guest_mut_ptr(buffer) {
        return CR_INVALID_POINTER;
    }
    CR_NO_SUCH_DEVNODE
});

win64_abi_fn!(hle_cm_get_device_id_list_size_w(
    pul_len: *mut u32,
    psz_filter: *const u16,
    _ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        "cfgmgr32.dll",
        "CM_Get_Device_ID_List_SizeW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(pul_len) {
        return CR_INVALID_POINTER;
    }
    if !psz_filter.is_null() && (psz_filter as usize) < MIN_VALID_GUEST_PTR {
        return CR_INVALID_POINTER;
    }
    // Empty multi-sz list (`"\0\0"`): 2 WCHARs.
    unsafe { ptr::write_unaligned(pul_len, 2) };
    CR_SUCCESS
});

win64_abi_fn!(hle_cm_get_device_id_list_w(
    psz_filter: *const u16,
    buffer: *mut u16,
    buffer_len: u32,
    _ul_flags: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        "cfgmgr32.dll",
        "CM_Get_Device_ID_ListW",
        HleCallDisposition::Handled,
    );
    if !psz_filter.is_null() && (psz_filter as usize) < MIN_VALID_GUEST_PTR {
        return CR_INVALID_POINTER;
    }
    if !is_valid_guest_mut_ptr(buffer) {
        return CR_INVALID_POINTER;
    }
    if buffer_len == 0 {
        return CR_BUFFER_SMALL;
    }
    unsafe {
        ptr::write_unaligned(buffer, 0);
        if buffer_len >= 2 {
            ptr::write_unaligned(buffer.add(1), 0);
        }
    }
    CR_SUCCESS
});

// ---- 3. imm32.dll (4 symbols) ----

win64_abi_fn!(hle_imm_set_composition_string_w(
    h_imc: *mut c_void,
    dw_index: u32,
    lp_comp: *const c_void,
    dw_comp_len: u32,
    lp_read: *const c_void,
    dw_read_len: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .imm_set_composition_string_w(h_imc, dw_index, lp_comp, dw_comp_len, lp_read, dw_read_len)
    }
});

win64_abi_fn!(hle_imm_get_candidate_list_w(
    _h_imc: *mut c_void,
    _de_index: u32,
    lp_cand_list: *mut u8,
    dw_buf_len: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        IMM32_DLL,
        "ImmGetCandidateListW",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_mut_ptr(lp_cand_list) && dw_buf_len >= 4 {
        // SAFETY: Validated writable guest pointer with at least 4 bytes.
        unsafe { ptr::write_unaligned(lp_cand_list.cast::<u32>(), 0) };
    }
    0
});

win64_abi_fn!(hle_imm_get_composition_font_w(h_imc: *mut c_void, lplf: *mut u8) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .imm_get_composition_font_w(h_imc, lplf)
    }
});

win64_abi_fn!(hle_imm_get_ime_file_name_a(
    _hkl: *mut c_void,
    lpsz_file_name: *mut u8,
    u_buf_len: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(IMM32_DLL, "ImmGetIMEFileNameA", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(lpsz_file_name) && u_buf_len > 0 {
        // SAFETY: Validated writable guest pointer with non-zero length.
        unsafe { ptr::write_unaligned(lpsz_file_name, 0) };
    }
    0
});

// ---- 4. ole32.dll (1 symbol) ----

#[must_use]
pub fn parse_braced_guid(s: &str) -> Option<Guid> {
    let inner = s.strip_prefix('{')?.strip_suffix('}')?;
    let parts: Vec<&str> = inner.split('-').collect();
    if parts.len() != 5
        || parts[0].len() != 8
        || parts[1].len() != 4
        || parts[2].len() != 4
        || parts[3].len() != 4
        || parts[4].len() != 12
    {
        return None;
    }
    let data1 = u32::from_str_radix(parts[0], 16).ok()?;
    let data2 = u16::from_str_radix(parts[1], 16).ok()?;
    let data3 = u16::from_str_radix(parts[2], 16).ok()?;
    let tail = format!("{}{}", parts[3], parts[4]);
    let mut data4 = [0u8; 8];
    for (i, slot) in data4.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&tail[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(Guid::new(data1, data2, data3, data4))
}

win64_abi_fn!(hle_clsid_from_string(lpsz: *const u16, pclsid: *mut Guid) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(OLE32_DLL, "CLSIDFromString", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pclsid) {
        return E_INVALIDARG;
    }
    // SAFETY: Validated writable `Guid` pointer.
    unsafe { ptr::write_unaligned(pclsid, Guid::new(0, 0, 0, [0; 8])) };
    if lpsz.is_null() {
        return S_OK;
    }
    // SAFETY: Validated bounded guest UTF-16 read.
    let Some(text) = (unsafe { read_wstr_bounded(lpsz, 256) }) else {
        return E_INVALIDARG;
    };
    let Some(guid) = parse_braced_guid(text.trim()) else {
        return CO_E_CLASSSTRING;
    };
    // SAFETY: Validated writable `Guid` pointer.
    unsafe { ptr::write_unaligned(pclsid, guid) };
    S_OK
});

// ---- 5. shell32.dll (4 symbols) ----

win64_abi_fn!(hle_drag_finish(_h_drop: *mut c_void) -> () {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(SHELL32_DLL, "DragFinish", HleCallDisposition::Stubbed);
});

win64_abi_fn!(hle_drag_query_point(_h_drop: *mut c_void, ppt: *mut Point) -> i32 {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(SHELL32_DLL, "DragQueryPoint", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(ppt) {
        // SAFETY: Validated writable `Point` pointer.
        unsafe { ptr::write_unaligned(ppt, Point { x: 0, y: 0 }) };
    }
    0
});

win64_abi_fn!(hle_sh_browse_for_folder_w(_lpbi: *mut c_void) -> *mut c_void {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        SHELL32_DLL,
        "SHBrowseForFolderW",
        HleCallDisposition::Stubbed,
    );
    ptr::null_mut()
});

win64_abi_fn!(hle_sh_get_path_from_id_list_w(
    pidl: *const c_void,
    psz_path: *mut u16,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        SHELL32_DLL,
        "SHGetPathFromIDListW",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_mut_ptr(psz_path) {
        // SAFETY: Validated writable guest `u16` pointer.
        unsafe { ptr::write_unaligned(psz_path, 0) };
    }
    let _ = pidl;
    0
});

// ---- 6. gdi32.dll (9 symbols) ----

fn default_pfd() -> PixelFormatDescriptor {
    PixelFormatDescriptor {
        n_size: std::mem::size_of::<PixelFormatDescriptor>() as u16,
        n_version: 1,
        dw_flags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
        i_pixel_type: PFD_TYPE_RGBA,
        c_color_bits: 32,
        c_red_bits: 8,
        c_red_shift: 16,
        c_green_bits: 8,
        c_green_shift: 8,
        c_blue_bits: 8,
        c_blue_shift: 0,
        c_alpha_bits: 8,
        c_alpha_shift: 24,
        c_depth_bits: 24,
        c_stencil_bits: 8,
        i_layer_type: PFD_MAIN_PLANE,
        ..PixelFormatDescriptor::default()
    }
}

win64_abi_fn!(hle_get_pixel_format(hdc: *mut c_void) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(GDI32_DLL, "GetPixelFormat", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    default_os_ext()
        .godot_msvcrt_gdi_final
        .dc_pixel_format(hdc)
        .unwrap_or(0)
});

win64_abi_fn!(hle_describe_pixel_format(
    hdc: *mut c_void,
    i_pixel_format: i32,
    n_bytes: u32,
    ppfd: *mut PixelFormatDescriptor,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        GDI32_DLL,
        "DescribePixelFormat",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if ppfd.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if i_pixel_format != 1
        || (n_bytes as usize) < std::mem::size_of::<PixelFormatDescriptor>()
        || !is_valid_guest_mut_ptr(ppfd)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `ppfd` is validated writable and `n_bytes >= sizeof(PixelFormatDescriptor)`.
    unsafe { ptr::write_unaligned(ppfd, default_pfd()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_create_dc_w(
    _pwsz_driver: *const u16,
    _pwsz_device: *const u16,
    _psz_port: *const u16,
    _pdm: *const c_void,
) -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(GDI32_DLL, "CreateDCW", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    if let Some(addr) = lookup_win64_os_export(GDI32_DLL, "CreateCompatibleDC") {
        // SAFETY: `CreateCompatibleDC` matches `fn(*mut c_void) -> *mut c_void`.
        let f: win64_fn_ptr!(fn(*mut c_void) -> *mut c_void) =
            unsafe { std::mem::transmute(addr as usize) };
        return unsafe { f(ptr::null_mut()) };
    }
    ptr::null_mut()
});

win64_abi_fn!(hle_get_device_gamma_ramp(hdc: *mut c_void, lp_ramp: *mut u16) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        GDI32_DLL,
        "GetDeviceGammaRamp",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_ramp) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ramps = st
        .gamma_ramps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ramp) = ramps.get(&(hdc as usize)) {
        // SAFETY: `lp_ramp` is a caller-supplied 768-word gamma ramp buffer.
        unsafe { ptr::copy_nonoverlapping(ramp.as_ptr(), lp_ramp, 768) };
    } else {
        for ch in 0..3usize {
            for i in 0..256usize {
                let val = (i as u16).saturating_mul(257);
                // SAFETY: `lp_ramp` holds 3 * 256 `u16` values.
                unsafe { ptr::write_unaligned(lp_ramp.add(ch * 256 + i), val) };
            }
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_set_device_gamma_ramp(hdc: *mut c_void, lp_ramp: *const u16) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        GDI32_DLL,
        "SetDeviceGammaRamp",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(lp_ramp) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut ramp = [0u16; 768];
    // SAFETY: `lp_ramp` holds 768 readable `u16` values.
    unsafe { ptr::copy_nonoverlapping(lp_ramp, ramp.as_mut_ptr(), 768) };
    st.gamma_ramps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hdc as usize, ramp);
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_icm_profile_w(
    hdc: *mut c_void,
    lpcb_name: *mut u32,
    lpsz_filename: *mut u16,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(GDI32_DLL, "GetICMProfileW", HleCallDisposition::Stubbed);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if is_valid_guest_mut_ptr(lpcb_name) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lpcb_name, 0) };
    }
    if is_valid_guest_mut_ptr(lpsz_filename) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lpsz_filename, 0) };
    }
    st.set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

win64_abi_fn!(hle_get_text_metrics_w(hdc: *mut c_void, lptm: *mut TextMetricW) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(GDI32_DLL, "GetTextMetricsW", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lptm) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let tm = TextMetricW {
        tm_height: 16,
        tm_ascent: 13,
        tm_descent: 3,
        tm_internal_leading: 2,
        tm_external_leading: 0,
        tm_ave_char_width: 8,
        tm_max_char_width: 16,
        tm_weight: 400,
        tm_overhang: 0,
        tm_digitized_aspect_x: 96,
        tm_digitized_aspect_y: 96,
        tm_first_char: 32,
        tm_last_char: 0xFFFF,
        tm_default_char: 63,
        tm_break_char: 32,
        tm_italic: 0,
        tm_underlined: 0,
        tm_struck_out: 0,
        tm_pitch_and_family: 0,
        tm_char_set: 1,
    };
    // SAFETY: `lptm` is validated writable `TextMetricW`.
    unsafe { ptr::write_unaligned(lptm, tm) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_text_extent_point32_a(
    hdc: *mut c_void,
    lp_string: *const u8,
    c: i32,
    psizl: *mut GdiSize,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        GDI32_DLL,
        "GetTextExtentPoint32A",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(psizl) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if hdc.is_null() || c < 0 || (c > 0 && !is_valid_guest_ptr(lp_string)) {
        // SAFETY: `psizl` is validated writable.
        unsafe { ptr::write_unaligned(psizl, GdiSize { cx: 0, cy: 0 }) };
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let extent = GdiSize {
        cx: c.saturating_mul(8),
        cy: 16,
    };
    // SAFETY: `psizl` is validated writable.
    unsafe { ptr::write_unaligned(psizl, extent) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_set_pixel(hdc: *mut c_void, x: i32, y: i32, color: u32) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(GDI32_DLL, "SetPixel", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return CLR_INVALID;
    }
    if x < 0 || y < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return CLR_INVALID;
    }
    let rgb = color & 0x00FF_FFFF;
    let mut pixels = st
        .gdi_pixels
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if pixels.len() >= 16_384 {
        pixels.clear();
    }
    pixels.insert((hdc as usize, x, y), rgb);
    st.set_last_error(ERROR_SUCCESS);
    rgb
});

// ---- 7. kernel32.dll (16 symbols) ----

win64_abi_fn!(hle_set_thread_execution_state(es_flags: u32) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "SetThreadExecutionState",
        HleCallDisposition::Handled,
    );
    if (es_flags & !ES_VALID_MASK) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let prev = if (es_flags & ES_CONTINUOUS) != 0 {
        st.thread_exec_state.swap(es_flags, Ordering::AcqRel)
    } else {
        st.thread_exec_state.load(Ordering::Acquire)
    };
    st.set_last_error(ERROR_SUCCESS);
    prev
});

win64_abi_fn!(hle_set_end_of_file(h_file: *mut c_void) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "SetEndOfFile", HleCallDisposition::Handled);
    if h_file.is_null() || (h_file as usize) == usize::MAX {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if let Some(hooks) = active_hooks() {
        return match (hooks.set_end_of_file)(h_file) {
            Ok(()) => {
                st.set_last_error(ERROR_SUCCESS);
                1
            }
            Err(err) => {
                st.set_last_error(err);
                0
            }
        };
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

fn classify_ctype1(u: u16) -> u16 {
    let mut mask = 0x0200u16; // C1_DEFINED
    if let Some(ch) = char::from_u32(u32::from(u)) {
        if ch.is_ascii_control() || u == 0x7F {
            mask |= 0x0020; // C1_CNTRL
        }
        if ch.is_uppercase() {
            mask |= 0x0001; // C1_UPPER
        }
        if ch.is_lowercase() {
            mask |= 0x0002; // C1_LOWER
        }
        if ch.is_ascii_digit() {
            mask |= 0x0004; // C1_DIGIT
        }
        if ch.is_whitespace() {
            mask |= 0x0008; // C1_SPACE
            if ch == ' ' || ch == '\t' {
                mask |= 0x0040; // C1_BLANK
            }
        }
        if ch.is_ascii_hexdigit() {
            mask |= 0x0080; // C1_XDIGIT
        }
        if ch.is_alphabetic() {
            mask |= 0x0100; // C1_ALPHA
        }
        if ch.is_ascii_punctuation() {
            mask |= 0x0010; // C1_PUNCT
        }
    }
    mask
}

fn classify_ctype2(u: u16) -> u16 {
    let Some(ch) = char::from_u32(u32::from(u)) else {
        return 11;
    };
    if ch.is_ascii_digit() {
        3 // C2_EUROPENUMBER
    } else if ch.is_whitespace() {
        10 // C2_WHITESPACE
    } else if ch.is_alphabetic() {
        1 // C2_LEFTTORIGHT
    } else {
        11 // C2_OTHERNEUTRAL
    }
}

fn classify_ctype3(u: u16) -> u16 {
    let Some(ch) = char::from_u32(u32::from(u)) else {
        return 0;
    };
    let mut mask = 0u16;
    if ch.is_alphabetic() {
        mask |= 0x8000; // C3_ALPHA
    }
    if ch.is_ascii_punctuation() {
        mask |= 0x0010; // C3_PUNCT
    }
    mask
}

pub(super) unsafe fn read_counted_wstr(ptr_w: *const u16, count: i32) -> Option<Vec<u16>> {
    if !is_valid_guest_ptr(ptr_w) {
        return None;
    }
    let mut out = Vec::new();
    if count < 0 {
        for i in 0..MAX_STR_UNITS {
            // SAFETY: Validated guest pointer within bounded read.
            let u = unsafe { ptr::read_unaligned(ptr_w.add(i)) };
            if u == 0 {
                break;
            }
            out.push(u);
        }
    } else {
        let len = (count as usize).min(MAX_STR_UNITS);
        for i in 0..len {
            // SAFETY: Validated guest pointer within caller-specified `count`.
            out.push(unsafe { ptr::read_unaligned(ptr_w.add(i)) });
        }
    }
    Some(out)
}

unsafe fn read_counted_cstr(ptr_a: *const u8, count: i32) -> Option<Vec<u8>> {
    if !is_valid_guest_ptr(ptr_a) {
        return None;
    }
    let mut out = Vec::new();
    if count < 0 {
        for i in 0..MAX_STR_UNITS {
            // SAFETY: Validated guest pointer within bounded read.
            let b = unsafe { ptr::read_unaligned(ptr_a.add(i)) };
            if b == 0 {
                break;
            }
            out.push(b);
        }
    } else {
        let len = (count as usize).min(MAX_STR_UNITS);
        for i in 0..len {
            // SAFETY: Validated guest pointer within caller-specified `count`.
            out.push(unsafe { ptr::read_unaligned(ptr_a.add(i)) });
        }
    }
    Some(out)
}

win64_abi_fn!(hle_get_string_type_w(
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "GetStringTypeW", HleCallDisposition::Handled);
    if cch_src == 0 || !is_valid_guest_ptr(lp_src_str) || !is_valid_guest_mut_ptr(lp_char_type) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !matches!(dw_info_type, CT_CTYPE1 | CT_CTYPE2 | CT_CTYPE3) {
        st.set_last_error(ERROR_INVALID_FLAGS);
        return 0;
    }
    let units: Vec<u16> = if cch_src < 0 {
        let mut v = Vec::new();
        for i in 0..MAX_STR_UNITS {
            // SAFETY: Validated guest pointer within bounded scan.
            let u = unsafe { ptr::read_unaligned(lp_src_str.add(i)) };
            v.push(u);
            if u == 0 {
                break;
            }
        }
        v
    } else {
        // SAFETY: Validated guest pointer with `cch_src > 0`.
        unsafe { read_counted_wstr(lp_src_str, cch_src) }.unwrap_or_default()
    };
    for (i, &u) in units.iter().enumerate() {
        let val = match dw_info_type {
            CT_CTYPE1 => classify_ctype1(u),
            CT_CTYPE2 => classify_ctype2(u),
            CT_CTYPE3 => classify_ctype3(u),
            _ => 0,
        };
        // SAFETY: `lp_char_type` is sized for `units.len()` `u16` entries per SDK contract.
        unsafe { ptr::write_unaligned(lp_char_type.add(i), val) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_read_console_w(
    h_console_input: *mut c_void,
    lp_buffer: *mut u16,
    n_number_of_chars_to_read: u32,
    lp_number_of_chars_read: *mut u32,
    _p_input_control: *const c_void,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "ReadConsoleW", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(lp_number_of_chars_read) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lp_number_of_chars_read, 0) };
    }
    if n_number_of_chars_to_read > 0 && !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let valid_console = active_hooks().is_some_and(|h| (h.is_console_input_handle)(h_console_input))
        || (h_console_input as usize) == 0x10;
    if !valid_console {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

/// Shared `LCMapStringW` / `LCMapStringEx` implementation.
///
/// # Safety
/// `lp_src_str` and `lp_dest_str` must be valid guest buffers matching `cch_src` and `cch_dest`.
pub(crate) unsafe fn lc_map_string_w_impl(
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    if cch_src == 0 || cch_dest < 0 || !is_valid_guest_ptr(lp_src_str) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let include_nul = cch_src < 0;
    let mut src = if include_nul {
        let mut v = Vec::new();
        for i in 0..MAX_STR_UNITS {
            // SAFETY: Validated guest pointer within bounded scan.
            let u = unsafe { ptr::read_unaligned(lp_src_str.add(i)) };
            v.push(u);
            if u == 0 {
                break;
            }
        }
        v
    } else {
        // SAFETY: Validated guest pointer with `cch_src > 0`.
        unsafe { read_counted_wstr(lp_src_str, cch_src) }.unwrap_or_default()
    };

    if (dw_map_flags & LCMAP_SORTKEY) != 0 {
        let raw_text = String::from_utf16_lossy(src.strip_suffix(&[0]).unwrap_or(&src));
        let text = if (dw_map_flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE)) != 0 {
            raw_text.to_lowercase()
        } else {
            raw_text
        };
        let mut key: Vec<u8> = text.bytes().collect();
        key.push(0);
        let needed = key.len() as i32;
        if cch_dest == 0 {
            st.set_last_error(ERROR_SUCCESS);
            return needed;
        }
        if !is_valid_guest_mut_ptr(lp_dest_str) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if (cch_dest as usize) < key.len() {
            st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: `lp_dest_str` has at least `cch_dest` writable bytes for `LCMAP_SORTKEY`.
        unsafe { ptr::copy_nonoverlapping(key.as_ptr(), lp_dest_str.cast::<u8>(), key.len()) };
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }

    let case_bits = dw_map_flags & 0x0000_0300;
    let mut out = if case_bits == 0 {
        src
    } else {
        let has_nul = src.last() == Some(&0);
        if has_nul {
            src.pop();
        }
        let s = String::from_utf16_lossy(&src);
        let mapped = match case_bits {
            LCMAP_LOWERCASE => s.to_lowercase(),
            LCMAP_UPPERCASE => s.to_uppercase(),
            LCMAP_TITLECASE => {
                let mut res = String::with_capacity(s.len());
                let mut new_word = true;
                for ch in s.chars() {
                    if ch.is_alphabetic() {
                        if new_word {
                            res.extend(ch.to_uppercase());
                        } else {
                            res.extend(ch.to_lowercase());
                        }
                        new_word = false;
                    } else {
                        res.push(ch);
                        new_word = !ch.is_alphanumeric();
                    }
                }
                res
            }
            _ => s,
        };
        let mut units: Vec<u16> = mapped.encode_utf16().collect();
        if has_nul {
            units.push(0);
        }
        units
    };

    if (dw_map_flags & LCMAP_BYTEREV) != 0 {
        for u in &mut out {
            *u = u.swap_bytes();
        }
    }

    let needed = out.len() as i32;
    if cch_dest == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(lp_dest_str) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (cch_dest as usize) < out.len() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `lp_dest_str` has at least `out.len()` writable `u16` units.
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), lp_dest_str, out.len()) };
    st.set_last_error(ERROR_SUCCESS);
    needed
}

win64_abi_fn!(hle_lc_map_string_w(
    _locale: u32,
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "LCMapStringW", HleCallDisposition::Handled);
    unsafe { lc_map_string_w_impl(dw_map_flags, lp_src_str, cch_src, lp_dest_str, cch_dest) }
});

pub(super) fn compare_str_order(a: &str, b: &str, ignore_case: bool) -> i32 {
    let ord = if ignore_case {
        a.chars()
            .flat_map(char::to_lowercase)
            .cmp(b.chars().flat_map(char::to_lowercase))
    } else {
        a.cmp(b)
    };
    match ord {
        std::cmp::Ordering::Less => CSTR_LESS_THAN,
        std::cmp::Ordering::Equal => CSTR_EQUAL,
        std::cmp::Ordering::Greater => CSTR_GREATER_THAN,
    }
}

win64_abi_fn!(hle_compare_string_w(
    _locale: u32,
    dw_cmp_flags: u32,
    lp_string1: *const u16,
    cch_count1: i32,
    lp_string2: *const u16,
    cch_count2: i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "CompareStringW", HleCallDisposition::Handled);
    let (Some(u1), Some(u2)) = (
        // SAFETY: Validated inside `read_counted_wstr`.
        unsafe { read_counted_wstr(lp_string1, cch_count1) },
        // SAFETY: Validated inside `read_counted_wstr`.
        unsafe { read_counted_wstr(lp_string2, cch_count2) },
    ) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let s1 = String::from_utf16_lossy(&u1);
    let s2 = String::from_utf16_lossy(&u2);
    let ignore_case = (dw_cmp_flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE)) != 0;
    st.set_last_error(ERROR_SUCCESS);
    compare_str_order(&s1, &s2, ignore_case)
});

win64_abi_fn!(hle_compare_string_a(
    _locale: u32,
    dw_cmp_flags: u32,
    lp_string1: *const u8,
    cch_count1: i32,
    lp_string2: *const u8,
    cch_count2: i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "CompareStringA", HleCallDisposition::Handled);
    let (Some(b1), Some(b2)) = (
        // SAFETY: Validated inside `read_counted_cstr`.
        unsafe { read_counted_cstr(lp_string1, cch_count1) },
        // SAFETY: Validated inside `read_counted_cstr`.
        unsafe { read_counted_cstr(lp_string2, cch_count2) },
    ) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let s1 = String::from_utf8_lossy(&b1);
    let s2 = String::from_utf8_lossy(&b2);
    let ignore_case = (dw_cmp_flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE)) != 0;
    st.set_last_error(ERROR_SUCCESS);
    compare_str_order(&s1, &s2, ignore_case)
});

win64_abi_fn!(hle_unhandled_exception_filter(exception_info: *const c_void) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "UnhandledExceptionFilter",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(exception_info) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if let Some(hooks) = active_hooks() {
        if let Some(disp) = (hooks.unhandled_exception_filter)(exception_info) {
            return disp;
        }
    }
    EXCEPTION_EXECUTE_HANDLER
});

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, u16, u16) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + i64::from(m <= 2), m as u16, d as u16)
}

win64_abi_fn!(hle_system_time_to_tz_specific_local_time(
    lp_time_zone_information: *const c_void,
    lp_universal_time: *const SystemTime,
    lp_local_time: *mut SystemTime,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "SystemTimeToTzSpecificLocalTime",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_universal_time) || !is_valid_guest_mut_ptr(lp_local_time) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated readable `SystemTime`.
    let utc = unsafe { ptr::read_unaligned(lp_universal_time) };
    if !(1..=12).contains(&utc.w_month)
        || !(1..=31).contains(&utc.w_day)
        || utc.w_hour >= 24
        || utc.w_minute >= 60
        || utc.w_second >= 60
        || utc.w_milliseconds >= 1000
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bias_minutes = if is_valid_guest_ptr(lp_time_zone_information) {
        // SAFETY: `TIME_ZONE_INFORMATION.Bias` is an `i32` at offset 0.
        unsafe { ptr::read_unaligned(lp_time_zone_information.cast::<i32>()) }
    } else {
        0
    };
    let days = days_from_civil(
        i64::from(utc.w_year),
        i64::from(utc.w_month),
        i64::from(utc.w_day),
    );
    let total_secs = days * 86_400
        + i64::from(utc.w_hour) * 3600
        + i64::from(utc.w_minute) * 60
        + i64::from(utc.w_second)
        - i64::from(bias_minutes) * 60;
    let local_days = total_secs.div_euclid(86_400);
    let rem = total_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(local_days);
    let dow = (local_days + 4).rem_euclid(7) as u16;
    let out = SystemTime {
        w_year: year.clamp(1601, 30827) as u16,
        w_month: month,
        w_day_of_week: dow,
        w_day: day,
        w_hour: (rem / 3600) as u16,
        w_minute: ((rem % 3600) / 60) as u16,
        w_second: (rem % 60) as u16,
        w_milliseconds: utc.w_milliseconds,
    };
    // SAFETY: Validated writable `SystemTime`.
    unsafe { ptr::write_unaligned(lp_local_time, out) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_rtl_pc_to_file_header(
    pc_value: *const c_void,
    base_of_image: *mut *mut c_void,
) -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "RtlPcToFileHeader",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(base_of_image) {
        return ptr::null_mut();
    }
    // SAFETY: Validated writable pointer.
    unsafe { ptr::write_unaligned(base_of_image, ptr::null_mut()) };
    if pc_value.is_null() {
        return ptr::null_mut();
    }
    if let Some(hooks) = active_hooks() {
        if let Some(base) = (hooks.pc_to_image_base)(pc_value as usize) {
            let p = base as *mut c_void;
            // SAFETY: Validated writable pointer.
            unsafe { ptr::write_unaligned(base_of_image, p) };
            return p;
        }
    }
    ptr::null_mut()
});

win64_abi_fn!(hle_get_locale_info_a(
    locale: u32,
    lc_type: u32,
    lp_lc_data: *mut u8,
    cch_data: i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "GetLocaleInfoA", HleCallDisposition::Handled);
    if cch_data < 0 || (cch_data > 0 && !is_valid_guest_mut_ptr(lp_lc_data)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(addr) = lookup_win64_os_export(KERNEL32_DLL, "GetLocaleInfoW") else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    // SAFETY: Matches `GetLocaleInfoW` signature in `godot_kernel32_final`.
    let get_w: win64_fn_ptr!(fn(u32, u32, *mut u16, i32) -> i32) =
        unsafe { std::mem::transmute(addr as usize) };

    if (lc_type & LOCALE_RETURN_NUMBER) != 0 {
        let mut num_w = [0u16; 2];
        let res = unsafe { get_w(locale, lc_type, num_w.as_mut_ptr(), 2) };
        if res == 0 {
            return 0;
        }
        if cch_data == 0 {
            st.set_last_error(ERROR_SUCCESS);
            return 4;
        }
        if cch_data < 4 {
            st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        let val = u32::from(num_w[0]) | (u32::from(num_w[1]) << 16);
        // SAFETY: `lp_lc_data` has at least 4 writable bytes.
        unsafe { ptr::write_unaligned(lp_lc_data.cast::<u32>(), val) };
        st.set_last_error(ERROR_SUCCESS);
        return 4;
    }

    let need_w = unsafe { get_w(locale, lc_type, ptr::null_mut(), 0) };
    if need_w <= 0 {
        return 0;
    }
    let mut wbuf = vec![0u16; need_w as usize];
    let got_w = unsafe { get_w(locale, lc_type, wbuf.as_mut_ptr(), need_w) };
    if got_w <= 0 {
        return 0;
    }
    let nul_pos = wbuf.iter().position(|&c| c == 0).unwrap_or(wbuf.len());
    let mut bytes = String::from_utf16_lossy(&wbuf[..nul_pos]).into_bytes();
    bytes.push(0);
    let need_a = bytes.len() as i32;
    if cch_data == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return need_a;
    }
    if (cch_data as usize) < bytes.len() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `lp_lc_data` has at least `bytes.len()` writable bytes.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), lp_lc_data, bytes.len()) };
    st.set_last_error(ERROR_SUCCESS);
    need_a
});

win64_abi_fn!(hle_get_system_power_status(
    lp_system_power_status: *mut SystemPowerStatus,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "GetSystemPowerStatus",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_system_power_status) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let status = SystemPowerStatus {
        ac_line_status: 1,
        battery_flag: 128,
        battery_life_percent: 255,
        system_status_flag: 0,
        battery_life_time: u32::MAX,
        battery_full_life_time: u32::MAX,
    };
    // SAFETY: Validated writable `SystemPowerStatus`.
    unsafe { ptr::write_unaligned(lp_system_power_status, status) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_generate_console_ctrl_event(
    dw_ctrl_event: u32,
    _dw_process_group_id: u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "GenerateConsoleCtrlEvent",
        HleCallDisposition::Stubbed,
    );
    if dw_ctrl_event > 1 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_is_wow64_process(
    h_process: *mut c_void,
    wow64_process: *mut i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(KERNEL32_DLL, "IsWow64Process", HleCallDisposition::Handled);
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(wow64_process) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable `BOOL` output pointer.
    unsafe { ptr::write_unaligned(wow64_process, 0) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_mul_div(n_number: i32, n_numerator: i32, n_denominator: i32) -> i32 {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        KERNEL32_DLL,
        "MulDiv",
        HleCallDisposition::Handled,
    );
    if n_denominator == 0 {
        return -1;
    }
    let prod = i64::from(n_number) * i64::from(n_numerator);
    let denom = i64::from(n_denominator);
    let neg = (prod < 0) ^ (denom < 0);
    let abs_prod = prod.unsigned_abs();
    let abs_denom = denom.unsigned_abs();
    let mag = (abs_prod + (abs_denom / 2)) / abs_denom;
    if neg {
        if mag > (i32::MAX as u64) + 1 {
            -1
        } else if mag == (i32::MAX as u64) + 1 {
            i32::MIN
        } else {
            -(mag as i32)
        }
    } else if mag > i32::MAX as u64 {
        -1
    } else {
        mag as i32
    }
});

win64_abi_fn!(hle_free_library_and_exit_thread(
    h_lib_module: *mut c_void,
    dw_exit_code: u32,
) -> ! {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        KERNEL32_DLL,
        "FreeLibraryAndExitThread",
        HleCallDisposition::Handled,
    );
    if let Some(hooks) = active_hooks() {
        (hooks.free_library_and_exit_thread)(h_lib_module, dw_exit_code);
    }
    std::process::exit(dw_exit_code as i32);
});

// ---- 8. user32.dll (45 symbols) ----

win64_abi_fn!(hle_set_rect(
    lprc: *mut Rect,
    x_left: i32,
    y_top: i32,
    x_right: i32,
    y_bottom: i32,
) -> i32 {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(USER32_DLL, "SetRect", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lprc) {
        return 0;
    }
    // SAFETY: Validated writable `Rect`.
    unsafe {
        ptr::write_unaligned(
            lprc,
            Rect {
                left: x_left,
                top: y_top,
                right: x_right,
                bottom: y_bottom,
            },
        );
    }
    1
});

win64_abi_fn!(hle_set_rect_empty(lprc: *mut Rect) -> i32 {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "SetRectEmpty",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lprc) {
        return 0;
    }
    // SAFETY: Validated writable `Rect`.
    unsafe { ptr::write_unaligned(lprc, Rect::default()) };
    1
});

win64_abi_fn!(hle_offset_rect(lprc: *mut Rect, dx: i32, dy: i32) -> i32 {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(USER32_DLL, "OffsetRect", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lprc) {
        return 0;
    }
    // SAFETY: Validated writable `Rect`.
    let mut r = unsafe { ptr::read_unaligned(lprc) };
    r.left = r.left.wrapping_add(dx);
    r.right = r.right.wrapping_add(dx);
    r.top = r.top.wrapping_add(dy);
    r.bottom = r.bottom.wrapping_add(dy);
    // SAFETY: Validated writable `Rect`.
    unsafe { ptr::write_unaligned(lprc, r) };
    1
});

win64_abi_fn!(hle_pt_in_rect(lprc: *const Rect, pt: Point) -> i32 {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(USER32_DLL, "PtInRect", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lprc) {
        return 0;
    }
    // SAFETY: Validated readable `Rect`.
    let r = unsafe { ptr::read_unaligned(lprc) };
    i32::from(pt.x >= r.left && pt.x < r.right && pt.y >= r.top && pt.y < r.bottom)
});

win64_abi_fn!(hle_intersect_rect(
    lprc_dst: *mut Rect,
    lprc_src1: *const Rect,
    lprc_src2: *const Rect,
) -> i32 {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "IntersectRect",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lprc_dst)
        || !is_valid_guest_ptr(lprc_src1)
        || !is_valid_guest_ptr(lprc_src2)
    {
        return 0;
    }
    // SAFETY: Validated readable `Rect` pointers.
    let r1 = unsafe { ptr::read_unaligned(lprc_src1) };
    // SAFETY: Validated readable `Rect` pointers.
    let r2 = unsafe { ptr::read_unaligned(lprc_src2) };
    let left = r1.left.max(r2.left);
    let top = r1.top.max(r2.top);
    let right = r1.right.min(r2.right);
    let bottom = r1.bottom.min(r2.bottom);
    if left >= right || top >= bottom {
        // SAFETY: Validated writable `Rect`.
        unsafe { ptr::write_unaligned(lprc_dst, Rect::default()) };
        0
    } else {
        // SAFETY: Validated writable `Rect`.
        unsafe {
            ptr::write_unaligned(
                lprc_dst,
                Rect {
                    left,
                    top,
                    right,
                    bottom,
                },
            );
        }
        1
    }
});

win64_abi_fn!(hle_monitor_from_point(pt: Point, dw_flags: u32) -> *mut c_void {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "MonitorFromPoint",
        HleCallDisposition::Handled,
    );
    let inside = pt.x >= 0
        && pt.x < engine_ui_sys::VIRTUAL_DISPLAY_WIDTH
        && pt.y >= 0
        && pt.y < engine_ui_sys::VIRTUAL_DISPLAY_HEIGHT;
    let fallback = (dw_flags
        & (engine_ui_sys::MONITOR_DEFAULTTOPRIMARY | engine_ui_sys::MONITOR_DEFAULTTONEAREST))
        != 0;
    if inside || fallback {
        engine_ui_sys::PRIMARY_HMONITOR as *mut c_void
    } else {
        ptr::null_mut()
    }
});

win64_abi_fn!(hle_enum_display_devices_w(
    lp_device: *const u16,
    i_dev_num: u32,
    lp_display_device: *mut u8,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "EnumDisplayDevicesW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_display_device) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller provides `DISPLAY_DEVICEW` starting with `cb: u32`.
    let cb = unsafe { ptr::read_unaligned(lp_display_device.cast::<u32>()) } as usize;
    if cb < DISPLAY_DEVICE_W_BYTES {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if i_dev_num != 0 {
        st.set_last_error(ERROR_SUCCESS);
        return 0;
    }
    let dev_filter = if is_valid_guest_ptr(lp_device) {
        // SAFETY: Validated bounded UTF-16 read.
        unsafe { read_wstr_bounded(lp_device, 64) }
    } else {
        None
    };

    let (name, string, flags, dev_id, dev_key) = match dev_filter {
        None => (
            "\\\\.\\DISPLAY1",
            "AnotherLayer Virtual Display",
            DISPLAY_DEVICE_ATTACHED_TO_DESKTOP | DISPLAY_DEVICE_PRIMARY_DEVICE,
            "PCI\\VEN_1414&DEV_0001",
            "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Video\\{00000000-0000-0000-0000-000000000000}\\0000",
        ),
        Some(ref s) if s.eq_ignore_ascii_case("\\\\.\\DISPLAY1") => (
            "\\\\.\\DISPLAY1\\Monitor0",
            "Generic PnP Monitor",
            DISPLAY_DEVICE_ACTIVE | DISPLAY_DEVICE_ATTACHED,
            "MONITOR\\Default_Monitor\\{4d36e96e-e325-11ce-bfc1-08002be10318}\\0000",
            "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Class\\{4d36e96e-e325-11ce-bfc1-08002be10318}\\0000",
        ),
        Some(_) => {
            st.set_last_error(ERROR_SUCCESS);
            return 0;
        }
    };

    // SAFETY: Caller verified `cb >= 840`.
    unsafe {
        ptr::write_bytes(lp_display_device.add(4), 0, DISPLAY_DEVICE_W_BYTES - 4);
        write_wstr_fixed(lp_display_device.add(4).cast::<u16>(), 32, name);
        write_wstr_fixed(lp_display_device.add(68).cast::<u16>(), 128, string);
        ptr::write_unaligned(lp_display_device.add(324).cast::<u32>(), flags);
        write_wstr_fixed(lp_display_device.add(328).cast::<u16>(), 128, dev_id);
        write_wstr_fixed(lp_display_device.add(584).cast::<u16>(), 128, dev_key);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_enum_display_settings_ex_w(
    lpsz_device_name: *const u16,
    i_mode_num: u32,
    lp_dev_mode: *mut u8,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "EnumDisplaySettingsExW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_dev_mode) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if is_valid_guest_ptr(lpsz_device_name) {
        if let Some(name) = unsafe { read_wstr_bounded(lpsz_device_name, 64) } {
            if !name.is_empty() && !name.eq_ignore_ascii_case("\\\\.\\DISPLAY1") {
                return 0;
            }
        }
    }
    if i_mode_num != 0 && i_mode_num != ENUM_CURRENT_SETTINGS && i_mode_num != ENUM_REGISTRY_SETTINGS {
        return 0;
    }
    // SAFETY: Caller provides `DEVMODEW` starting with `dmSize` at offset 68.
    let raw_size = unsafe { ptr::read_unaligned(lp_dev_mode.add(68).cast::<u16>()) } as usize;
    let write_len = if raw_size == 0 || raw_size >= DEVMODE_W_BYTES {
        DEVMODE_W_BYTES
    } else if raw_size >= DEVMODE_W_MIN_BYTES {
        raw_size
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };

    let mode = if i_mode_num == ENUM_CURRENT_SETTINGS {
        *st.display_mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    } else {
        DisplayModeState::default()
    };

    // SAFETY: `lp_dev_mode` has at least `write_len` (`>= 188`) writable bytes.
    unsafe {
        ptr::write_bytes(lp_dev_mode, 0, write_len);
        write_wstr_fixed(lp_dev_mode.cast::<u16>(), 32, "\\\\.\\DISPLAY1");
        ptr::write_unaligned(lp_dev_mode.add(64).cast::<u16>(), 0x0401);
        ptr::write_unaligned(lp_dev_mode.add(66).cast::<u16>(), 0x0400);
        ptr::write_unaligned(lp_dev_mode.add(68).cast::<u16>(), write_len as u16);
        ptr::write_unaligned(
            lp_dev_mode.add(72).cast::<u32>(),
            DM_POSITION
                | DM_DISPLAYORIENTATION
                | DM_BITSPERPEL
                | DM_PELSWIDTH
                | DM_PELSHEIGHT
                | DM_DISPLAYFREQUENCY,
        );
        ptr::write_unaligned(lp_dev_mode.add(166).cast::<u16>(), 96);
        ptr::write_unaligned(lp_dev_mode.add(168).cast::<u32>(), mode.bpp);
        ptr::write_unaligned(lp_dev_mode.add(172).cast::<u32>(), mode.width);
        ptr::write_unaligned(lp_dev_mode.add(176).cast::<u32>(), mode.height);
        ptr::write_unaligned(lp_dev_mode.add(184).cast::<u32>(), mode.freq);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_change_display_settings_ex_w(
    _lpsz_device_name: *const u16,
    lp_dev_mode: *const u8,
    _hwnd: *mut c_void,
    dw_flags: u32,
    _l_param: *mut c_void,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "ChangeDisplaySettingsExW",
        HleCallDisposition::Handled,
    );
    if lp_dev_mode.is_null() {
        if (dw_flags & CDS_TEST) == 0 {
            *st.display_mode
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = DisplayModeState::default();
        }
        return DISP_CHANGE_SUCCESSFUL;
    }
    if !is_valid_guest_ptr(lp_dev_mode) {
        return DISP_CHANGE_BADMODE;
    }
    // SAFETY: Caller passed a readable `DEVMODEW` prefix (`>= 188` bytes).
    let fields = unsafe { ptr::read_unaligned(lp_dev_mode.add(72).cast::<u32>()) };
    let bpp = unsafe { ptr::read_unaligned(lp_dev_mode.add(168).cast::<u32>()) };
    let w = unsafe { ptr::read_unaligned(lp_dev_mode.add(172).cast::<u32>()) };
    let h = unsafe { ptr::read_unaligned(lp_dev_mode.add(176).cast::<u32>()) };
    let freq = unsafe { ptr::read_unaligned(lp_dev_mode.add(184).cast::<u32>()) };
    if ((fields & DM_PELSWIDTH) != 0 && w == 0) || ((fields & DM_PELSHEIGHT) != 0 && h == 0) {
        return DISP_CHANGE_BADMODE;
    }
    if (dw_flags & CDS_TEST) == 0 {
        let mut cur = st
            .display_mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if (fields & DM_PELSWIDTH) != 0 {
            cur.width = w;
        }
        if (fields & DM_PELSHEIGHT) != 0 {
            cur.height = h;
        }
        if (fields & DM_BITSPERPEL) != 0 && bpp > 0 {
            cur.bpp = bpp;
        }
        if (fields & DM_DISPLAYFREQUENCY) != 0 && freq > 0 {
            cur.freq = freq;
        }
    }
    DISP_CHANGE_SUCCESSFUL
});

win64_abi_fn!(hle_get_desktop_window() -> *mut c_void {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "GetDesktopWindow",
        HleCallDisposition::Handled,
    );
    DESKTOP_HWND_SENTINEL as *mut c_void
});

win64_abi_fn!(hle_get_active_window() -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "GetActiveWindow", HleCallDisposition::Handled);
    let h = *st
        .active_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if h != 0 && st.is_known_window(h) {
        return h as usize as *mut c_void;
    }
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "GetForegroundWindow") {
        // SAFETY: `GetForegroundWindow` takes 0 args and returns `*mut c_void`.
        let f: win64_fn_ptr!(fn() -> *mut c_void) = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { f() };
    }
    ptr::null_mut()
});

win64_abi_fn!(hle_set_active_window(hwnd: *mut c_void) -> *mut c_void {
    let ctx = default_os_ext();
    let st = &ctx.sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "SetActiveWindow", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return ptr::null_mut();
    }
    let mut active = st
        .active_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev = *active;
    *active = h;
    drop(active);
    let prev_focus = {
        let mut focus = st
            .focused_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = *focus;
        *focus = h;
        old
    };
    ctx.godot_user32_batch6
        .focus_hwnd
        .store(h, Ordering::Release);
    if let Some(wins) = st.attached_windows.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
        wins.post_focus_change(prev_focus, h);
    }
    st.set_last_error(ERROR_SUCCESS);
    prev as usize as *mut c_void
});

win64_abi_fn!(hle_get_focus() -> *mut c_void {
    let ctx = default_os_ext();
    let st = &ctx.sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "GetFocus", HleCallDisposition::Handled);
    let h = *st
        .focused_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if h != 0 && st.is_known_window(h) {
        return h as usize as *mut c_void;
    }
    let b6 = ctx.godot_user32_batch6.focus_hwnd();
    if b6 != 0 && st.is_known_window(b6) {
        return b6 as usize as *mut c_void;
    }
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "GetForegroundWindow") {
        // SAFETY: `GetForegroundWindow` takes 0 args and returns `*mut c_void`.
        let f: win64_fn_ptr!(fn() -> *mut c_void) = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { f() };
    }
    ptr::null_mut()
});

win64_abi_fn!(hle_enable_window(hwnd: *mut c_void, b_enable: i32) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "EnableWindow", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    let mut disabled = st
        .disabled_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let was_disabled = disabled.contains(&h);
    if b_enable == 0 {
        disabled.insert(h);
    } else {
        disabled.remove(&h);
    }
    st.set_last_error(ERROR_SUCCESS);
    i32::from(was_disabled)
});

win64_abi_fn!(hle_bring_window_to_top(hwnd: *mut c_void) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "BringWindowToTop", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    *st.active_hwnd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = h;
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_set_parent(
    hwnd_child: *mut c_void,
    hwnd_new_parent: *mut c_void,
) -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "SetParent", HleCallDisposition::Handled);
    let child = hwnd_child as usize as u64;
    let parent = hwnd_new_parent as usize as u64;
    if !st.is_known_window(child)
        || (parent != 0 && parent != DESKTOP_HWND_SENTINEL as u64 && !st.is_known_window(parent))
    {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return ptr::null_mut();
    }
    let mut parents = st
        .window_parents
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev = parents.get(&child).copied().unwrap_or(0);
    if parent == 0 {
        parents.remove(&child);
    } else {
        parents.insert(child, parent);
    }
    drop(parents);
    if let Some(hook) = *ACTIVE_SET_PARENT_HOOK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        hook(child, parent);
    }
    st.set_last_error(ERROR_SUCCESS);
    prev as usize as *mut c_void
});

win64_abi_fn!(hle_get_window_placement(
    hwnd: *mut c_void,
    lpwndpl: *mut WindowPlacement,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "GetWindowPlacement",
        HleCallDisposition::Handled,
    );
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lpwndpl) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller supplies `WINDOWPLACEMENT` with `length` at offset 0.
    let len = unsafe { ptr::read_unaligned(&raw const (*lpwndpl).length) };
    if len as usize != std::mem::size_of::<WindowPlacement>() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let placement = if let Some(&saved) = st
        .window_placements
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
    {
        saved
    } else {
        let rc = if let Some(ws) = st.windows().and_then(|w| w.window_state(h)) {
            Rect {
                left: ws.x,
                top: ws.y,
                right: ws.x.saturating_add(ws.width as i32),
                bottom: ws.y.saturating_add(ws.height as i32),
            }
        } else {
            Rect {
                left: 0,
                top: 0,
                right: 1280,
                bottom: 720,
            }
        };
        WindowPlacement {
            length: std::mem::size_of::<WindowPlacement>() as u32,
            flags: 0,
            show_cmd: 1,
            pt_min_position: Point { x: -1, y: -1 },
            pt_max_position: Point { x: -1, y: -1 },
            rc_normal_position: rc,
        }
    };
    // SAFETY: Validated writable `WindowPlacement`.
    unsafe { ptr::write_unaligned(lpwndpl, placement) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowplacement
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-windowplacement
fn apply_window_placement(
    windows: &WindowRuntime,
    geometry: &super::godot_batch3::GodotBatch3State,
    recorder: &FlightRecorder,
    hwnd: u64,
    placement: WindowPlacement,
) {
    // The virtual workspace uses the screen origin. Apply both position and
    // show state before the next camera decision, even if the size is unchanged.
    let rect = placement.rc_normal_position;
    let width = rect.right.saturating_sub(rect.left).max(1);
    let height = rect.bottom.saturating_sub(rect.top).max(1);
    geometry.note_window_pos(hwnd, rect.left, rect.top, width, height, 0);
    windows.show_with_placement(
        hwnd,
        placement.show_cmd as i32,
        Some((width as u32, height as u32)),
        recorder,
    );
}

win64_abi_fn!(hle_set_window_placement(
    hwnd: *mut c_void,
    lpwndpl: *const WindowPlacement,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "SetWindowPlacement",
        HleCallDisposition::Handled,
    );
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(lpwndpl) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated readable `WindowPlacement`.
    let wp = unsafe { ptr::read_unaligned(lpwndpl) };
    if wp.length as usize != std::mem::size_of::<WindowPlacement>() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let windows = st.windows();
    if let Some(windows) = &windows {
        if !windows.accepts_raw_input() {
            st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        super::godot_batch3::poll_window_input();
    }
    st.window_placements
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, wp);
    let recorder = st.attached_recorder
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if let (Some(windows), Some(recorder)) = (windows, recorder) {
        apply_window_placement(&windows, &default_os_ext().godot_batch3, &recorder, h, wp);
        super::godot_batch3::sync_pointer_lock();
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_flash_window(hwnd: *mut c_void, b_invert: i32) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "FlashWindow", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    let mut flashed = st
        .flashed_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev = flashed.contains(&h);
    if b_invert != 0 {
        if prev {
            flashed.remove(&h);
        } else {
            flashed.insert(h);
        }
    } else {
        flashed.remove(&h);
    }
    st.set_last_error(ERROR_SUCCESS);
    i32::from(prev)
});

win64_abi_fn!(hle_set_layered_window_attributes(
    hwnd: *mut c_void,
    cr_key: u32,
    b_alpha: u8,
    dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "SetLayeredWindowAttributes",
        HleCallDisposition::Handled,
    );
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if (dw_flags & !(LWA_COLORKEY | LWA_ALPHA)) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.layered_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, (cr_key, b_alpha, dw_flags));
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_layered_window_attributes(
    hwnd: *mut c_void,
    pcr_key: *mut u32,
    pb_alpha: *mut u8,
    pdw_flags: *mut u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "GetLayeredWindowAttributes",
        HleCallDisposition::Handled,
    );
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    let Some(&(cr_key, b_alpha, dw_flags)) = st
        .layered_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
    else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if is_valid_guest_mut_ptr(pcr_key) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pcr_key, cr_key) };
    }
    if is_valid_guest_mut_ptr(pb_alpha) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pb_alpha, b_alpha) };
    }
    if is_valid_guest_mut_ptr(pdw_flags) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pdw_flags, dw_flags) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_validate_rect(hwnd: *mut c_void, _lp_rect: *const Rect) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "ValidateRect", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if h != 0 && !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    default_os_ext()
        .godot_user32_final_a_m
        .set_update_rect(h, None);
    if h != 0 {
        if let Some(hooks) = active_hooks() {
            (hooks.clear_dirty_paint)(h);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_change_window_message_filter_ex(
    hwnd: *mut c_void,
    _message: u32,
    action: u32,
    p_change_filter_struct: *mut u8,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "ChangeWindowMessageFilterEx",
        HleCallDisposition::Stubbed,
    );
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if action > 2 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if is_valid_guest_mut_ptr(p_change_filter_struct) {
        // SAFETY: `CHANGEFILTERSTRUCT` has `cbSize: u32` @ 0, `ExtStatus: u32` @ 4.
        let cb = unsafe { ptr::read_unaligned(p_change_filter_struct.cast::<u32>()) };
        if cb != 8 {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated 8-byte `CHANGEFILTERSTRUCT`.
        unsafe { ptr::write_unaligned(p_change_filter_struct.add(4).cast::<u32>(), 0) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

fn builtin_class_atom(name_lower: &str) -> Option<u16> {
    match name_lower {
        "button" => Some(0xC001),
        "edit" => Some(0xC002),
        "static" => Some(0xC003),
        "listbox" => Some(0xC004),
        "combobox" => Some(0xC005),
        "scrollbar" => Some(0xC006),
        "mdiclient" => Some(0xC007),
        "message" => Some(0xC008),
        "systabcontrol32" => Some(0xC010),
        "systreeview32" => Some(0xC011),
        "syslistview32" => Some(0xC012),
        "toolbarwindow32" => Some(0xC013),
        "msctls_statusbar32" => Some(0xC014),
        "msctls_progress32" => Some(0xC015),
        "msctls_trackbar32" => Some(0xC016),
        "msctls_updown32" => Some(0xC017),
        "rebarwindow32" => Some(0xC018),
        "comboboxex32" => Some(0xC019),
        "tooltips_class32" => Some(0xC01A),
        "sysheader32" => Some(0xC01B),
        "syslink" => Some(0xC01C),
        "sysdatetimepick32" => Some(0xC01D),
        "sysmonthcal32" => Some(0xC01E),
        "sysanimate32" => Some(0xC01F),
        "hotkey_class32" => Some(0xC020),
        "richedit20w" | "richedit20a" | "richedit50w" => Some(0xC021),
        "#32770" => Some(0x8002),
        _ => None,
    }
}

win64_abi_fn!(builtin_default_control_wndproc(
    _hwnd: *mut c_void,
    msg: u32,
    _wparam: u64,
    _lparam: i64,
) -> isize {
    if msg == 0x0081 {
        // WM_NCCREATE must return TRUE so control creation succeeds.
        1
    } else {
        0
    }
});

win64_abi_fn!(hle_get_class_info_ex_w(
    h_instance: *mut c_void,
    lpsz_class: *const u16,
    lpwcx: *mut WndClassExW,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "GetClassInfoExW", HleCallDisposition::Handled);
    if lpsz_class.is_null() || !is_valid_guest_mut_ptr(lpwcx) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let raw = lpsz_class as usize;
    let found = if raw <= 0xFFFF {
        let atom = raw as u16;
        active_hooks()
            .and_then(|h| (h.lookup_window_class)(Err(atom)))
            .or_else(|| {
                st.standalone_classes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .values()
                    .find(|&&(a, _)| a == atom)
                    .copied()
            })
    } else {
        // SAFETY: Validated guest UTF-16 class name pointer.
        let Some(name) = (unsafe { read_wstr_bounded(lpsz_class, 256) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let lower = name.to_ascii_lowercase();
        active_hooks()
            .and_then(|h| (h.lookup_window_class)(Ok(&name)))
            .or_else(|| {
                st.standalone_classes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&lower)
                    .copied()
            })
            .or_else(|| {
                builtin_class_atom(&lower).map(|a| (a, builtin_default_control_wndproc as *const () as usize))
            })
    };

    let Some((atom, wndproc)) = found else {
        st.set_last_error(ERROR_CLASS_DOES_NOT_EXIST);
        return 0;
    };
    let wc = WndClassExW {
        cb_size: std::mem::size_of::<WndClassExW>() as u32,
        style: 0x0023,
        lpfn_wnd_proc: wndproc,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: if h_instance.is_null() {
            0x0001_4000_0000
        } else {
            h_instance as usize
        },
        h_icon: 0,
        h_cursor: CURSOR_HANDLE_BASE + 1,
        hbr_background: 0,
        lpsz_menu_name: 0,
        lpsz_class_name: raw,
        h_icon_sm: 0,
    };
    // SAFETY: Validated writable `WndClassExW`.
    unsafe { ptr::write_unaligned(lpwcx, wc) };
    st.set_last_error(ERROR_SUCCESS);
    i32::from(atom)
});

win64_abi_fn!(hle_get_class_long_ptr_w(hwnd: *mut c_void, n_index: i32) -> usize {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "GetClassLongPtrW", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    let class_meta = st.windows().and_then(|w| w.window_state(h)).and_then(|ws| {
        let lower = ws.class_name.to_ascii_lowercase();
        active_hooks()
            .and_then(|hk| (hk.lookup_window_class)(Ok(&ws.class_name)))
            .or_else(|| {
                st.standalone_classes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&lower)
                    .copied()
            })
            .or_else(|| {
                builtin_class_atom(&lower).map(|a| (a, builtin_default_control_wndproc as *const () as usize))
            })
    });
    st.set_last_error(ERROR_SUCCESS);
    match n_index {
        GCLP_WNDPROC => class_meta.map_or(0, |(_, p)| p),
        GCW_ATOM => class_meta.map_or(0xC010, |(a, _)| usize::from(a)),
        GCL_STYLE => 0x0023,
        GCLP_HMODULE => 0x0001_4000_0000,
        GCLP_HCURSOR => CURSOR_HANDLE_BASE + 1,
        GCLP_HICON | GCLP_HICONSM | GCLP_HBRBACKGROUND => 0,
        _ => {
            if n_index == GWL_STYLE {
                0x0023
            } else {
                0
            }
        }
    }
});

win64_abi_fn!(hle_register_clipboard_format_w(lpsz_format: *const u16) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "RegisterClipboardFormatW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated bounded UTF-16 read.
    let Some(name) = (unsafe { read_wstr_bounded(lpsz_format, 260) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if name.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    default_os_ext()
        .godot_user32_final_n_z
        .register_clipboard_format_name(&name)
});

win64_abi_fn!(hle_get_clipboard_format_name_a(
    format: u32,
    lpsz_format_name: *mut u8,
    cch_max_count: i32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "GetClipboardFormatNameA",
        HleCallDisposition::Handled,
    );
    if cch_max_count <= 0 || !is_valid_guest_mut_ptr(lpsz_format_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(name) = default_os_ext()
        .godot_user32_final_n_z
        .registered_clipboard_format_name(format)
    else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let bytes = name.as_bytes();
    let copy_len = bytes.len().min((cch_max_count as usize).saturating_sub(1));
    // SAFETY: `lpsz_format_name` has `cch_max_count > copy_len` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), lpsz_format_name, copy_len);
        ptr::write_unaligned(lpsz_format_name.add(copy_len), 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    copy_len as i32
});

win64_abi_fn!(hle_enum_clipboard_formats(format: u32) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "EnumClipboardFormats",
        HleCallDisposition::Handled,
    );
    let mut all: BTreeSet<u32> = default_os_ext()
        .godot_batch3
        .clipboard_available_formats()
        .into_iter()
        .collect();
    for fmt in default_os_ext()
        .godot_user32_final_a_m
        .clipboard_available_format_flags()
    {
        all.insert(fmt);
    }
    st.set_last_error(ERROR_SUCCESS);
    if format == 0 {
        return all.into_iter().next().unwrap_or(0);
    }
    all.into_iter().find(|&f| f > format).unwrap_or(0)
});

win64_abi_fn!(hle_get_clipboard_sequence_number() -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "GetClipboardSequenceNumber",
        HleCallDisposition::Handled,
    );
    default_os_ext().godot_batch3.clipboard_sequence_number()
});

win64_abi_fn!(hle_get_menu(hwnd: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "GetMenu", HleCallDisposition::Handled);
    let h = hwnd as usize;
    if h == 0 {
        return ptr::null_mut();
    }
    let gui_menu = default_os_ext().gui_apps_ext.window_menu(h);
    if gui_menu != 0 {
        return gui_menu as *mut c_void;
    }
    let h64 = h as u64;
    if !st.is_known_window(h64) {
        return ptr::null_mut();
    }
    st.window_menus
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h64)
        .copied()
        .unwrap_or(0) as *mut c_void
});

fn is_known_menu_handle(h_menu: *mut c_void) -> bool {
    if h_menu.is_null() {
        return false;
    }
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "GetMenuItemCount") {
        // SAFETY: `GetMenuItemCount` takes `*mut c_void` and returns `i32` (`-1` if unknown).
        let f: win64_fn_ptr!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(addr as usize) };
        if unsafe { f(h_menu) } >= 0 {
            return true;
        }
    }
    default_os_ext()
        .godot_user32_final_n_z
        .menu_snapshot(h_menu)
        .is_some()
}

win64_abi_fn!(hle_insert_menu_w(
    h_menu: *mut c_void,
    u_position: u32,
    u_flags: u32,
    u_id_new_item: usize,
    lp_new_item: *const u16,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "InsertMenuW", HleCallDisposition::Handled);
    if !is_known_menu_handle(h_menu) {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
        return 0;
    }
    let Some(addr) = lookup_win64_os_export(USER32_DLL, "InsertMenuItemW") else {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
        return 0;
    };
    let mut f_state = 0u32;
    if (u_flags & (MF_GRAYED | MF_DISABLED)) != 0 {
        f_state |= MFS_GRAYED;
    }
    if (u_flags & MF_CHECKED) != 0 {
        f_state |= MFS_CHECKED;
    }
    let mut f_mask = MIIM_STATE | MIIM_FTYPE;
    let mut f_type = 0u32;
    if (u_flags & MF_SEPARATOR) != 0 {
        f_type = 0x0000_0800; // MFT_SEPARATOR
    } else if is_valid_guest_ptr(lp_new_item) {
        f_mask |= MIIM_STRING;
    }
    let mut h_sub_menu = ptr::null_mut();
    let mut w_id = u_id_new_item as u32;
    if (u_flags & MF_POPUP) != 0 {
        f_mask |= MIIM_SUBMENU;
        h_sub_menu = u_id_new_item as *mut c_void;
        w_id = 0;
    } else {
        f_mask |= MIIM_ID;
    }
    let mii = MenuItemInfoW {
        cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
        f_mask,
        f_type,
        f_state,
        w_id,
        h_sub_menu,
        hbmp_checked: ptr::null_mut(),
        hbmp_unchecked: ptr::null_mut(),
        dw_item_data: 0,
        dw_type_data: lp_new_item.cast_mut(),
        cch: 0,
        hbmp_item: ptr::null_mut(),
    };
    let f_by_pos = i32::from((u_flags & MF_BYPOSITION) != 0);
    // SAFETY: `InsertMenuItemW` accepts `(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32`.
    let f: win64_fn_ptr!(fn(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32) =
        unsafe { std::mem::transmute(addr as usize) };
    unsafe { f(h_menu, u_position, f_by_pos, &mii) }
});

win64_abi_fn!(hle_delete_menu(h_menu: *mut c_void, u_position: u32, u_flags: u32) -> i32 {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(USER32_DLL, "DeleteMenu", HleCallDisposition::Handled);
    default_os_ext()
        .godot_user32_final_n_z
        .remove_menu(h_menu, u_position, u_flags)
});

win64_abi_fn!(hle_enable_menu_item(
    h_menu: *mut c_void,
    u_id_enable_item: u32,
    u_enable: u32,
) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "EnableMenuItem", HleCallDisposition::Handled);
    if !is_known_menu_handle(h_menu) {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
        return -1;
    }
    let f_by_pos = i32::from((u_enable & MF_BYPOSITION) != 0);
    let mut prev_state = 0u32;
    if let Some(get_addr) = lookup_win64_os_export(USER32_DLL, "GetMenuItemInfoW") {
        let mut cur = MenuItemInfoW {
            cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
            f_mask: MIIM_STATE,
            ..MenuItemInfoW::default()
        };
        // SAFETY: `GetMenuItemInfoW` matches `fn(*mut c_void, u32, i32, *mut MenuItemInfoW) -> i32`.
        let get_f: win64_fn_ptr!(fn(*mut c_void, u32, i32, *mut MenuItemInfoW) -> i32) =
            unsafe { std::mem::transmute(get_addr as usize) };
        if unsafe { get_f(h_menu, u_id_enable_item, f_by_pos, &mut cur) } != 0 {
            prev_state = cur.f_state;
        }
    }
    let new_state = if (u_enable & (MF_GRAYED | MF_DISABLED)) != 0 {
        prev_state | MFS_GRAYED
    } else {
        prev_state & !MFS_GRAYED
    };
    if let Some(set_addr) = lookup_win64_os_export(USER32_DLL, "SetMenuItemInfoW") {
        let upd = MenuItemInfoW {
            cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
            f_mask: MIIM_STATE,
            f_state: new_state,
            ..MenuItemInfoW::default()
        };
        // SAFETY: `SetMenuItemInfoW` matches `fn(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32`.
        let set_f: win64_fn_ptr!(fn(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32) =
            unsafe { std::mem::transmute(set_addr as usize) };
        let _ = unsafe { set_f(h_menu, u_id_enable_item, f_by_pos, &upd) };
    }
    st.set_last_error(ERROR_SUCCESS);
    i32::from((prev_state & MFS_GRAYED) != 0)
});

win64_abi_fn!(hle_check_menu_item(
    h_menu: *mut c_void,
    u_id_check_item: u32,
    u_check: u32,
) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "CheckMenuItem", HleCallDisposition::Handled);
    if !is_known_menu_handle(h_menu) {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
        return u32::MAX;
    }
    let f_by_pos = i32::from((u_check & MF_BYPOSITION) != 0);
    let mut prev_state = 0u32;
    if let Some(get_addr) = lookup_win64_os_export(USER32_DLL, "GetMenuItemInfoW") {
        let mut cur = MenuItemInfoW {
            cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
            f_mask: MIIM_STATE,
            ..MenuItemInfoW::default()
        };
        // SAFETY: Matches `GetMenuItemInfoW`.
        let get_f: win64_fn_ptr!(fn(*mut c_void, u32, i32, *mut MenuItemInfoW) -> i32) =
            unsafe { std::mem::transmute(get_addr as usize) };
        if unsafe { get_f(h_menu, u_id_check_item, f_by_pos, &mut cur) } != 0 {
            prev_state = cur.f_state;
        }
    }
    let new_state = if (u_check & MF_CHECKED) != 0 {
        prev_state | MFS_CHECKED
    } else {
        prev_state & !MFS_CHECKED
    };
    if let Some(set_addr) = lookup_win64_os_export(USER32_DLL, "SetMenuItemInfoW") {
        let upd = MenuItemInfoW {
            cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
            f_mask: MIIM_STATE,
            f_state: new_state,
            ..MenuItemInfoW::default()
        };
        // SAFETY: Matches `SetMenuItemInfoW`.
        let set_f: win64_fn_ptr!(fn(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32) =
            unsafe { std::mem::transmute(set_addr as usize) };
        let _ = unsafe { set_f(h_menu, u_id_check_item, f_by_pos, &upd) };
    }
    st.set_last_error(ERROR_SUCCESS);
    if (prev_state & MFS_CHECKED) != 0 {
        MF_CHECKED
    } else {
        MF_UNCHECKED
    }
});

win64_abi_fn!(hle_track_popup_menu(
    h_menu: *mut c_void,
    u_flags: u32,
    x: i32,
    y: i32,
    _n_reserved: i32,
    hwnd: *mut c_void,
    _prc_rect: *const Rect,
) -> i32 {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "TrackPopupMenu",
        HleCallDisposition::Handled,
    );
    // SAFETY: Passing null `lptpm` satisfies `track_popup_menu_ex` contract.
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .track_popup_menu_ex(h_menu, u_flags, x, y, hwnd, ptr::null())
    }
});

win64_abi_fn!(hle_create_icon_from_resource(
    presbits: *const u8,
    dw_res_size: u32,
    f_icon: i32,
    dw_ver: u32,
) -> *mut c_void {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "CreateIconFromResource",
        HleCallDisposition::Handled,
    );
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "CreateIconFromResourceEx") {
        // SAFETY: `CreateIconFromResourceEx` matches 7-arg signature.
        let f: win64_fn_ptr!(
            fn(*const u8, u32, i32, u32, i32, i32, u32) -> *mut c_void
        ) = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { f(presbits, dw_res_size, f_icon, dw_ver, 0, 0, 0) };
    }
    ptr::null_mut()
});

win64_abi_fn!(hle_load_image_w(
    h_inst: *mut c_void,
    name: *const u16,
    u_type: u32,
    cx: i32,
    cy: i32,
    fu_load: u32,
) -> *mut c_void {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "LoadImageW", HleCallDisposition::Handled);
    if name.is_null() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    if (fu_load & LR_LOADFROMFILE) != 0 {
        let Some(path) = (unsafe { read_wstr_bounded(name, MAX_STR_UNITS) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        };
        let resolved = st
            .vfs()
            .and_then(|v| v.resolve_guest_path(&path).ok())
            .is_some_and(|(_, hp)| hp.is_file());
        if !resolved {
            st.set_last_error(ERROR_FILE_NOT_FOUND);
            return ptr::null_mut();
        }
    }
    match u_type {
        IMAGE_CURSOR => {
            if let Some(addr) = lookup_win64_os_export(USER32_DLL, "LoadCursorW") {
                // SAFETY: `LoadCursorW` matches `fn(*mut c_void, *const u16) -> *mut c_void`.
                let f: win64_fn_ptr!(fn(*mut c_void, *const u16) -> *mut c_void) =
                    unsafe { std::mem::transmute(addr as usize) };
                return unsafe { f(h_inst, name) };
            }
            ptr::null_mut()
        }
        IMAGE_ICON => {
            let h = st.next_icon_handle.fetch_add(1, Ordering::Relaxed);
            st.loaded_icons
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h);
            st.set_last_error(ERROR_SUCCESS);
            h as *mut c_void
        }
        IMAGE_BITMAP => {
            if (fu_load & LR_LOADFROMFILE) == 0 {
                let res_id = if (name as usize) <= 0xFFFF {
                    Some(al_loader::resources::ResourceId::Id(name as usize as u32))
                } else {
                    (unsafe { read_wstr_bounded(name, MAX_STR_UNITS) }).and_then(|text| {
                        super::kernel32_rsrc::parse_resource_str_or_hash_id(&text).ok()
                    })
                };
                if let Some(res_name) = res_id {
                    let ext = default_os_ext();
                    if let Some(decoded) = ext
                        .kernel32_rsrc
                        .load_bitmap_resource(h_inst as usize, &res_name)
                    {
                        if let Some(handle) = ext.godot_msvcrt_gdi_final.register_rgba8_bitmap(
                            decoded.width,
                            decoded.height,
                            &decoded.pixels_rgba8,
                        ) {
                            st.set_last_error(ERROR_SUCCESS);
                            return handle as *mut c_void;
                        }
                    }
                }
            }
            let w = if cx > 0 { cx } else { 16 };
            let h = if cy > 0 { cy } else { 16 };
            if let Some(addr) = lookup_win64_os_export(GDI32_DLL, "CreateBitmap") {
                // SAFETY: `CreateBitmap` matches `fn(i32, i32, u32, u32, *const c_void) -> *mut c_void`.
                let f: win64_fn_ptr!(fn(i32, i32, u32, u32, *const c_void) -> *mut c_void) =
                    unsafe { std::mem::transmute(addr as usize) };
                return unsafe { f(w, h, 1, 32, ptr::null()) };
            }
            ptr::null_mut()
        }
        _ => {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            ptr::null_mut()
        }
    }
});

win64_abi_fn!(hle_destroy_cursor(h_cursor: *mut c_void) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "DestroyCursor", HleCallDisposition::Handled);
    if h_cursor.is_null() {
        st.set_last_error(ERROR_INVALID_CURSOR_HANDLE);
        return 0;
    }
    st.loaded_icons
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_cursor as usize));
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_set_windows_hook_ex_w(
    id_hook: i32,
    lpfn: usize,
    h_mod: *mut c_void,
    dw_thread_id: u32,
) -> *mut c_void {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "SetWindowsHookExW",
        HleCallDisposition::Handled,
    );
    default_os_ext()
        .godot_user32_final_n_z
        .set_windows_hook_ex_a(id_hook, lpfn, h_mod, dw_thread_id)
});

fn register_window_message_common(st: &Sdl3RaylibWgpuState, name: String) -> u32 {
    if name.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let key = name.to_ascii_lowercase();
    let mut map = st
        .win_msg_atoms
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&existing) = map.get(&key) {
        st.set_last_error(ERROR_SUCCESS);
        return existing;
    }
    let atom = st.next_win_msg_atom.fetch_add(1, Ordering::Relaxed);
    if atom > WIN_MSG_ATOM_MAX {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    map.insert(key, atom);
    st.set_last_error(ERROR_SUCCESS);
    atom
}

win64_abi_fn!(hle_register_window_message_a(lp_string: *const u8) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "RegisterWindowMessageA",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated bounded C-string read.
    let Some(name) = (unsafe { read_cstr_bounded(lp_string, 260) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    register_window_message_common(st, name)
});

win64_abi_fn!(hle_register_window_message_w(lp_string: *const u16) -> u32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(
        USER32_DLL,
        "RegisterWindowMessageW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Validated bounded UTF-16 read.
    let Some(name) = (unsafe { read_wstr_bounded(lp_string, 260) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    register_window_message_common(st, name)
});

win64_abi_fn!(hle_get_clip_cursor(lp_rect: *mut Rect) -> i32 {
    let st = &default_os_ext().sdl3_raylib_wgpu;
    st.record_call(USER32_DLL, "GetClipCursor", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_rect) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let rect = if let Some([l, t, r, b]) = default_os_ext().godot_batch3.clip_rect() {
        Rect {
            left: l,
            top: t,
            right: r,
            bottom: b,
        }
    } else {
        Rect {
            left: 0,
            top: 0,
            right: engine_ui_sys::VIRTUAL_DISPLAY_WIDTH,
            bottom: engine_ui_sys::VIRTUAL_DISPLAY_HEIGHT,
        }
    };
    // SAFETY: Validated writable `Rect`.
    unsafe { ptr::write_unaligned(lp_rect, rect) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_message_pos() -> u32 {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "GetMessagePos",
        HleCallDisposition::Handled,
    );
    let (x, y) = default_os_ext()
        .godot_user32_final_n_z
        .synthetic_cursor_pos();
    ((u32::from(y as i16 as u16)) << 16) | u32::from(x as i16 as u16)
});

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getqueuestatus
pub(crate) const QS_RAWINPUT: u32 = 0x0400;

impl Sdl3RaylibWgpuState {
    fn queue_status(&self, flags: u32, pending: bool) -> u32 {
        // Other queue classes retain the existing coarse pending-message hint.
        let ready = if pending { flags & 0x00ff } else { 0 };
        let mut status = (ready << 16) | ready;
        if flags & QS_RAWINPUT != 0 {
            if let Some(windows) = self.windows().filter(|w| w.accepts_raw_input()) {
                super::godot_batch3::poll_window_input();
                status |= windows.raw_queue_status(true);
            }
        }
        status
    }
}

win64_abi_fn!(hle_get_queue_status(flags: u32) -> u32 {
    default_os_ext().sdl3_raylib_wgpu.record_call(
        USER32_DLL,
        "GetQueueStatus",
        HleCallDisposition::Handled,
    );
    let pending = active_hooks().is_some_and(|h| (h.has_pending_messages)());
    default_os_ext().sdl3_raylib_wgpu.queue_status(flags, pending)
});

win64_abi_fn!(hle_wait_message() -> i32 {
    default_os_ext()
        .sdl3_raylib_wgpu
        .record_call(USER32_DLL, "WaitMessage", HleCallDisposition::Stubbed);
    if !active_hooks().is_some_and(|h| (h.has_pending_messages)()) {
        let _ = super::wgl_linux_bridge::maybe_close_idle_wait_message(false);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    1
});

// ---- Dispatch & Classification ----

/// Classifies symbols owned by `sdl3_raylib_wgpu` for `al-hle::resolver::classify_import`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (VERSION_DLL, "GetFileVersionInfoSizeA" | "GetFileVersionInfoA" | "VerQueryValueA") => {
            Some(ImportResolution::HleImplemented)
        }
        (
            SETUPAPI_DLL | "cfgmgr32.dll",
            "CM_Get_Device_ID_List_SizeW" | "CM_Get_Device_ID_ListW",
        ) => Some(ImportResolution::HleImplemented),
        (
            SETUPAPI_DLL | "cfgmgr32.dll",
            "SetupDiGetClassDevsA"
            | "SetupDiGetDeviceInstanceIdA"
            | "CM_Locate_DevNodeA"
            | "CM_Get_Parent"
            | "CM_Get_Device_IDA"
            | "CM_Get_Device_IDW"
            | "CM_Get_DevNode_Registry_PropertyW",
        ) => Some(ImportResolution::HleStubbed),
        (IMM32_DLL, "ImmSetCompositionStringW" | "ImmGetCompositionFontW") => {
            Some(ImportResolution::HleImplemented)
        }
        (IMM32_DLL, "ImmGetCandidateListW" | "ImmGetIMEFileNameA") => {
            Some(ImportResolution::HleStubbed)
        }
        (OLE32_DLL, "CLSIDFromString") => Some(ImportResolution::HleImplemented),
        (
            SHELL32_DLL,
            "DragFinish" | "DragQueryPoint" | "SHBrowseForFolderW" | "SHGetPathFromIDListW",
        ) => Some(ImportResolution::HleStubbed),
        (
            GDI32_DLL,
            "GetPixelFormat"
            | "DescribePixelFormat"
            | "CreateDCW"
            | "GetDeviceGammaRamp"
            | "SetDeviceGammaRamp"
            | "GetTextMetricsW"
            | "GetTextExtentPoint32A"
            | "SetPixel",
        ) => Some(ImportResolution::HleImplemented),
        (GDI32_DLL, "GetICMProfileW") => Some(ImportResolution::HleStubbed),
        ("ntdll.dll", "RtlPcToFileHeader") => Some(ImportResolution::HleImplemented),
        (
            KERNEL32_DLL | "kernelbase.dll",
            "SetThreadExecutionState"
            | "SetEndOfFile"
            | "GetStringTypeW"
            | "LCMapStringW"
            | "CompareStringW"
            | "CompareStringA"
            | "UnhandledExceptionFilter"
            | "SystemTimeToTzSpecificLocalTime"
            | "RtlPcToFileHeader"
            | "GetLocaleInfoA"
            | "GetSystemPowerStatus"
            | "IsWow64Process"
            | "MulDiv"
            | "FreeLibraryAndExitThread",
        ) => Some(ImportResolution::HleImplemented),
        (KERNEL32_DLL | "kernelbase.dll", "ReadConsoleW" | "GenerateConsoleCtrlEvent") => {
            Some(ImportResolution::HleStubbed)
        }
        (
            USER32_DLL,
            "BringWindowToTop"
            | "ChangeDisplaySettingsExW"
            | "CheckMenuItem"
            | "CreateIconFromResource"
            | "DeleteMenu"
            | "DestroyCursor"
            | "EnableMenuItem"
            | "EnableWindow"
            | "EnumClipboardFormats"
            | "EnumDisplayDevicesW"
            | "EnumDisplaySettingsExW"
            | "FlashWindow"
            | "GetActiveWindow"
            | "GetClassInfoExW"
            | "GetClassLongPtrW"
            | "GetClipCursor"
            | "GetClipboardFormatNameA"
            | "GetClipboardSequenceNumber"
            | "GetDesktopWindow"
            | "GetFocus"
            | "GetLayeredWindowAttributes"
            | "GetMenu"
            | "GetMessagePos"
            | "GetQueueStatus"
            | "GetWindowPlacement"
            | "InsertMenuW"
            | "IntersectRect"
            | "LoadImageW"
            | "MonitorFromPoint"
            | "OffsetRect"
            | "PtInRect"
            | "RegisterClipboardFormatW"
            | "RegisterWindowMessageA"
            | "RegisterWindowMessageW"
            | "SetActiveWindow"
            | "SetLayeredWindowAttributes"
            | "SetParent"
            | "SetRect"
            | "SetRectEmpty"
            | "SetWindowPlacement"
            | "SetWindowsHookExW"
            | "TrackPopupMenu"
            | "ValidateRect",
        ) => Some(ImportResolution::HleImplemented),
        (USER32_DLL, "ChangeWindowMessageFilterEx" | "WaitMessage") => {
            Some(ImportResolution::HleStubbed)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (VERSION_DLL, "GetFileVersionInfoSizeA") => {
            hle_get_file_version_info_size_a as *const () as usize
        }
        (VERSION_DLL, "GetFileVersionInfoA") => hle_get_file_version_info_a as *const () as usize,
        (VERSION_DLL, "VerQueryValueA") => hle_ver_query_value_a as *const () as usize,

        (SETUPAPI_DLL, "SetupDiGetClassDevsA") => {
            hle_setup_di_get_class_devs_a as *const () as usize
        }
        (SETUPAPI_DLL, "SetupDiGetDeviceInstanceIdA") => {
            hle_setup_di_get_device_instance_id_a as *const () as usize
        }
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Locate_DevNodeA") => {
            hle_cm_locate_dev_node_a as *const () as usize
        }
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Get_Parent") => hle_cm_get_parent as *const () as usize,
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Get_Device_IDA") => {
            hle_cm_get_device_id_a as *const () as usize
        }
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Get_Device_IDW") => {
            hle_cm_get_device_id_w as *const () as usize
        }
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Get_DevNode_Registry_PropertyW") => {
            hle_cm_get_dev_node_registry_property_w as *const () as usize
        }
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW") => {
            hle_cm_get_device_id_list_size_w as *const () as usize
        }
        (SETUPAPI_DLL | "cfgmgr32.dll", "CM_Get_Device_ID_ListW") => {
            hle_cm_get_device_id_list_w as *const () as usize
        }

        (IMM32_DLL, "ImmSetCompositionStringW") => {
            hle_imm_set_composition_string_w as *const () as usize
        }
        (IMM32_DLL, "ImmGetCandidateListW") => hle_imm_get_candidate_list_w as *const () as usize,
        (IMM32_DLL, "ImmGetCompositionFontW") => {
            hle_imm_get_composition_font_w as *const () as usize
        }
        (IMM32_DLL, "ImmGetIMEFileNameA") => hle_imm_get_ime_file_name_a as *const () as usize,

        (OLE32_DLL, "CLSIDFromString") => hle_clsid_from_string as *const () as usize,

        (SHELL32_DLL, "DragFinish") => hle_drag_finish as *const () as usize,
        (SHELL32_DLL, "DragQueryPoint") => hle_drag_query_point as *const () as usize,
        (SHELL32_DLL, "SHBrowseForFolderW") => hle_sh_browse_for_folder_w as *const () as usize,
        (SHELL32_DLL, "SHGetPathFromIDListW") => {
            hle_sh_get_path_from_id_list_w as *const () as usize
        }

        (GDI32_DLL, "GetPixelFormat") => hle_get_pixel_format as *const () as usize,
        (GDI32_DLL, "DescribePixelFormat") => hle_describe_pixel_format as *const () as usize,
        (GDI32_DLL, "CreateDCW") => hle_create_dc_w as *const () as usize,
        (GDI32_DLL, "GetDeviceGammaRamp") => hle_get_device_gamma_ramp as *const () as usize,
        (GDI32_DLL, "SetDeviceGammaRamp") => hle_set_device_gamma_ramp as *const () as usize,
        (GDI32_DLL, "GetICMProfileW") => hle_get_icm_profile_w as *const () as usize,
        (GDI32_DLL, "GetTextMetricsW") => hle_get_text_metrics_w as *const () as usize,
        (GDI32_DLL, "GetTextExtentPoint32A") => hle_get_text_extent_point32_a as *const () as usize,
        (GDI32_DLL, "SetPixel") => hle_set_pixel as *const () as usize,

        (KERNEL32_DLL | "kernelbase.dll", "SetThreadExecutionState") => {
            hle_set_thread_execution_state as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "SetEndOfFile") => {
            hle_set_end_of_file as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "GetStringTypeW") => {
            hle_get_string_type_w as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "ReadConsoleW") => {
            hle_read_console_w as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "LCMapStringW") => {
            hle_lc_map_string_w as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "CompareStringW") => {
            hle_compare_string_w as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "CompareStringA") => {
            hle_compare_string_a as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "UnhandledExceptionFilter") => {
            hle_unhandled_exception_filter as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "SystemTimeToTzSpecificLocalTime") => {
            hle_system_time_to_tz_specific_local_time as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll" | "ntdll.dll", "RtlPcToFileHeader") => {
            hle_rtl_pc_to_file_header as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "GetLocaleInfoA") => {
            hle_get_locale_info_a as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "GetSystemPowerStatus") => {
            hle_get_system_power_status as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "GenerateConsoleCtrlEvent") => {
            hle_generate_console_ctrl_event as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "IsWow64Process") => {
            hle_is_wow64_process as *const () as usize
        }
        (KERNEL32_DLL | "kernelbase.dll", "MulDiv") => hle_mul_div as *const () as usize,
        (KERNEL32_DLL | "kernelbase.dll", "FreeLibraryAndExitThread") => {
            hle_free_library_and_exit_thread as *const () as usize
        }

        (USER32_DLL, "BringWindowToTop") => hle_bring_window_to_top as *const () as usize,
        (USER32_DLL, "ChangeDisplaySettingsExW") => {
            hle_change_display_settings_ex_w as *const () as usize
        }
        (USER32_DLL, "ChangeWindowMessageFilterEx") => {
            hle_change_window_message_filter_ex as *const () as usize
        }
        (USER32_DLL, "CheckMenuItem") => hle_check_menu_item as *const () as usize,
        (USER32_DLL, "CreateIconFromResource") => {
            hle_create_icon_from_resource as *const () as usize
        }
        (USER32_DLL, "DeleteMenu") => hle_delete_menu as *const () as usize,
        (USER32_DLL, "DestroyCursor") => hle_destroy_cursor as *const () as usize,
        (USER32_DLL, "EnableMenuItem") => hle_enable_menu_item as *const () as usize,
        (USER32_DLL, "EnableWindow") => hle_enable_window as *const () as usize,
        (USER32_DLL, "EnumClipboardFormats") => hle_enum_clipboard_formats as *const () as usize,
        (USER32_DLL, "EnumDisplayDevicesW") => hle_enum_display_devices_w as *const () as usize,
        (USER32_DLL, "EnumDisplaySettingsExW") => {
            hle_enum_display_settings_ex_w as *const () as usize
        }
        (USER32_DLL, "FlashWindow") => hle_flash_window as *const () as usize,
        (USER32_DLL, "GetActiveWindow") => hle_get_active_window as *const () as usize,
        (USER32_DLL, "GetClassInfoExW") => hle_get_class_info_ex_w as *const () as usize,
        (USER32_DLL, "GetClassLongPtrW") => hle_get_class_long_ptr_w as *const () as usize,
        (USER32_DLL, "GetClipCursor") => hle_get_clip_cursor as *const () as usize,
        (USER32_DLL, "GetClipboardFormatNameA") => {
            hle_get_clipboard_format_name_a as *const () as usize
        }
        (USER32_DLL, "GetClipboardSequenceNumber") => {
            hle_get_clipboard_sequence_number as *const () as usize
        }
        (USER32_DLL, "GetDesktopWindow") => hle_get_desktop_window as *const () as usize,
        (USER32_DLL, "GetFocus") => hle_get_focus as *const () as usize,
        (USER32_DLL, "GetLayeredWindowAttributes") => {
            hle_get_layered_window_attributes as *const () as usize
        }
        (USER32_DLL, "GetMenu") => hle_get_menu as *const () as usize,
        (USER32_DLL, "GetMessagePos") => hle_get_message_pos as *const () as usize,
        (USER32_DLL, "GetQueueStatus") => hle_get_queue_status as *const () as usize,
        (USER32_DLL, "GetWindowPlacement") => hle_get_window_placement as *const () as usize,
        (USER32_DLL, "InsertMenuW") => hle_insert_menu_w as *const () as usize,
        (USER32_DLL, "IntersectRect") => hle_intersect_rect as *const () as usize,
        (USER32_DLL, "LoadImageW") => hle_load_image_w as *const () as usize,
        (USER32_DLL, "MonitorFromPoint") => hle_monitor_from_point as *const () as usize,
        (USER32_DLL, "OffsetRect") => hle_offset_rect as *const () as usize,
        (USER32_DLL, "PtInRect") => hle_pt_in_rect as *const () as usize,
        (USER32_DLL, "RegisterClipboardFormatW") => {
            hle_register_clipboard_format_w as *const () as usize
        }
        (USER32_DLL, "RegisterWindowMessageA") => {
            hle_register_window_message_a as *const () as usize
        }
        (USER32_DLL, "RegisterWindowMessageW") => {
            hle_register_window_message_w as *const () as usize
        }
        (USER32_DLL, "SetActiveWindow") => hle_set_active_window as *const () as usize,
        (USER32_DLL, "SetLayeredWindowAttributes") => {
            hle_set_layered_window_attributes as *const () as usize
        }
        (USER32_DLL, "SetParent") => hle_set_parent as *const () as usize,
        (USER32_DLL, "SetRect") => hle_set_rect as *const () as usize,
        (USER32_DLL, "SetRectEmpty") => hle_set_rect_empty as *const () as usize,
        (USER32_DLL, "SetWindowPlacement") => hle_set_window_placement as *const () as usize,
        (USER32_DLL, "SetWindowsHookExW") => hle_set_windows_hook_ex_w as *const () as usize,
        (USER32_DLL, "TrackPopupMenu") => hle_track_popup_menu as *const () as usize,
        (USER32_DLL, "ValidateRect") => hle_validate_rect as *const () as usize,
        (USER32_DLL, "WaitMessage") => hle_wait_message as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, resolve_ordinal_symbol};
    use al_loader::ImportSymbol;

    #[test]
    fn keyboard_restore_placement_does_not_survive_runtime_detach() {
        let st = Sdl3RaylibWgpuState::new();
        st.window_placements.lock().unwrap().insert(
            1,
            WindowPlacement {
                show_cmd: 2,
                ..Default::default()
            },
        );
        st.detach_runtime_hooks();
        assert!(st.window_placements.lock().unwrap().is_empty());
    }

    #[test]
    fn raw_mouse_placement_updates_camera_geometry_and_visibility() {
        use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "raw-placement",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let windows = Arc::new(WindowRuntime::new());
        let geometry = crate::win64_os_ext::godot_batch3::GodotBatch3State::new();
        geometry.attach_windows(Arc::clone(&windows));
        let h = windows
            .create_window_ex(true, Default::default(), &recorder)
            .unwrap();
        for (show_cmd, active) in [(1, true), (7, false), (0, false), (9, true)] {
            let placement = WindowPlacement {
                length: std::mem::size_of::<WindowPlacement>() as u32,
                show_cmd,
                rc_normal_position: Rect {
                    left: -240,
                    top: 0,
                    right: 400,
                    bottom: 360,
                },
                ..Default::default()
            };
            apply_window_placement(&windows, &geometry, &recorder, h, placement);
            assert_eq!(geometry.window_rect_for(h), Some([-240, 0, 400, 360]));
            assert_eq!(windows.mouse_source_visible(h), active);
        }
    }

    #[test]
    fn raw_queue_status_ignores_paint_and_reports_new_input_once() {
        use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
        let st = Sdl3RaylibWgpuState::new();
        let windows = Arc::new(WindowRuntime::new());
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "raw-queue-status",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let hwnd = windows
            .create_window_ex(true, Default::default(), &recorder)
            .unwrap();
        st.attach_windows(Arc::clone(&windows));
        assert_eq!(st.queue_status(QS_RAWINPUT, true), 0);
        assert!(windows.register_raw_mouse(Some((0, 0))));
        windows.set_visibility(hwnd, true);
        windows.raw_pointer_focus(hwnd, true);
        windows.post_relative_motion(hwnd, 256, 0);
        let current = QS_RAWINPUT << 16;
        assert_eq!(st.queue_status(QS_RAWINPUT, false), current | QS_RAWINPUT);
        assert_eq!(st.queue_status(QS_RAWINPUT, false), current);
        windows.post_relative_motion(hwnd, 256, 0);
        assert_eq!(st.queue_status(QS_RAWINPUT, true), current | QS_RAWINPUT);
        assert_eq!(windows.drain_raw_input(2 * 48).unwrap().len(), 2);
        assert_eq!(st.queue_status(QS_RAWINPUT, true), 0);
    }

    #[test]
    fn all_87_exports_and_oleaut32_ordinal_6_resolve_and_classify() {
        let expected: &[(&str, &str)] = &[
            ("version.dll", "GetFileVersionInfoSizeA"),
            ("version.dll", "GetFileVersionInfoA"),
            ("version.dll", "VerQueryValueA"),
            ("setupapi.dll", "SetupDiGetClassDevsA"),
            ("setupapi.dll", "SetupDiGetDeviceInstanceIdA"),
            ("setupapi.dll", "CM_Locate_DevNodeA"),
            ("setupapi.dll", "CM_Get_Parent"),
            ("setupapi.dll", "CM_Get_Device_IDA"),
            ("imm32.dll", "ImmSetCompositionStringW"),
            ("imm32.dll", "ImmGetCandidateListW"),
            ("imm32.dll", "ImmGetCompositionFontW"),
            ("imm32.dll", "ImmGetIMEFileNameA"),
            ("ole32.dll", "CLSIDFromString"),
            ("shell32.dll", "DragFinish"),
            ("shell32.dll", "DragQueryPoint"),
            ("shell32.dll", "SHBrowseForFolderW"),
            ("shell32.dll", "SHGetPathFromIDListW"),
            ("gdi32.dll", "GetPixelFormat"),
            ("gdi32.dll", "DescribePixelFormat"),
            ("gdi32.dll", "CreateDCW"),
            ("gdi32.dll", "GetDeviceGammaRamp"),
            ("gdi32.dll", "SetDeviceGammaRamp"),
            ("gdi32.dll", "GetICMProfileW"),
            ("gdi32.dll", "GetTextMetricsW"),
            ("gdi32.dll", "GetTextExtentPoint32A"),
            ("gdi32.dll", "SetPixel"),
            ("kernel32.dll", "SetThreadExecutionState"),
            ("kernel32.dll", "SetEndOfFile"),
            ("kernel32.dll", "GetStringTypeW"),
            ("kernel32.dll", "ReadConsoleW"),
            ("kernel32.dll", "LCMapStringW"),
            ("kernel32.dll", "CompareStringW"),
            ("kernel32.dll", "CompareStringA"),
            ("kernel32.dll", "UnhandledExceptionFilter"),
            ("kernel32.dll", "SystemTimeToTzSpecificLocalTime"),
            ("kernel32.dll", "RtlPcToFileHeader"),
            ("kernel32.dll", "GetLocaleInfoA"),
            ("kernel32.dll", "GetSystemPowerStatus"),
            ("kernel32.dll", "GenerateConsoleCtrlEvent"),
            ("kernel32.dll", "IsWow64Process"),
            ("kernel32.dll", "MulDiv"),
            ("kernel32.dll", "FreeLibraryAndExitThread"),
            ("user32.dll", "BringWindowToTop"),
            ("user32.dll", "ChangeDisplaySettingsExW"),
            ("user32.dll", "ChangeWindowMessageFilterEx"),
            ("user32.dll", "CheckMenuItem"),
            ("user32.dll", "CreateIconFromResource"),
            ("user32.dll", "DeleteMenu"),
            ("user32.dll", "DestroyCursor"),
            ("user32.dll", "EnableMenuItem"),
            ("user32.dll", "EnableWindow"),
            ("user32.dll", "EnumClipboardFormats"),
            ("user32.dll", "EnumDisplayDevicesW"),
            ("user32.dll", "EnumDisplaySettingsExW"),
            ("user32.dll", "FlashWindow"),
            ("user32.dll", "GetActiveWindow"),
            ("user32.dll", "GetClassInfoExW"),
            ("user32.dll", "GetClassLongPtrW"),
            ("user32.dll", "GetClipCursor"),
            ("user32.dll", "GetClipboardFormatNameA"),
            ("user32.dll", "GetClipboardSequenceNumber"),
            ("user32.dll", "GetDesktopWindow"),
            ("user32.dll", "GetFocus"),
            ("user32.dll", "GetLayeredWindowAttributes"),
            ("user32.dll", "GetMenu"),
            ("user32.dll", "GetMessagePos"),
            ("user32.dll", "GetQueueStatus"),
            ("user32.dll", "GetWindowPlacement"),
            ("user32.dll", "InsertMenuW"),
            ("user32.dll", "IntersectRect"),
            ("user32.dll", "LoadImageW"),
            ("user32.dll", "MonitorFromPoint"),
            ("user32.dll", "OffsetRect"),
            ("user32.dll", "PtInRect"),
            ("user32.dll", "RegisterClipboardFormatW"),
            ("user32.dll", "RegisterWindowMessageA"),
            ("user32.dll", "RegisterWindowMessageW"),
            ("user32.dll", "SetActiveWindow"),
            ("user32.dll", "SetLayeredWindowAttributes"),
            ("user32.dll", "SetParent"),
            ("user32.dll", "SetRect"),
            ("user32.dll", "SetRectEmpty"),
            ("user32.dll", "SetWindowPlacement"),
            ("user32.dll", "SetWindowsHookExW"),
            ("user32.dll", "TrackPopupMenu"),
            ("user32.dll", "ValidateRect"),
            ("user32.dll", "WaitMessage"),
        ];
        assert_eq!(expected.len(), 87);
        for &(dll, sym) in expected {
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing export for {dll}!{sym}"
            );
            let res = classify_import(
                dll,
                &ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                },
            );
            assert!(
                matches!(
                    res,
                    ImportResolution::HleImplemented | ImportResolution::HleStubbed
                ),
                "unexpected classification {res:?} for {dll}!{sym}"
            );
        }
        assert_eq!(
            resolve_ordinal_symbol("OLEAUT32.dll", 6),
            Some("SysFreeString")
        );
        assert!(lookup_win64_os_export("oleaut32.dll", "SysFreeString").is_some());
    }

    #[test]
    fn gdi_pixel_format_gamma_and_text_metrics_roundtrip() {
        let f_create_dc: win64_fn_ptr!(
            fn(*const u16, *const u16, *const u16, *const c_void) -> *mut c_void
        ) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "CreateDCW").unwrap() as usize)
        };
        let f_set_pf: win64_fn_ptr!(fn(*mut c_void, i32, *const PixelFormatDescriptor) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "SetPixelFormat").unwrap() as usize,
            )
        };
        let f_get_pf: win64_fn_ptr!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetPixelFormat").unwrap() as usize,
            )
        };
        let f_desc_pf: win64_fn_ptr!(fn(*mut c_void, i32, u32, *mut PixelFormatDescriptor) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "DescribePixelFormat").unwrap() as usize,
            )
        };
        let f_get_gamma: win64_fn_ptr!(fn(*mut c_void, *mut u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetDeviceGammaRamp").unwrap() as usize,
            )
        };
        let f_set_gamma: win64_fn_ptr!(fn(*mut c_void, *const u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "SetDeviceGammaRamp").unwrap() as usize,
            )
        };
        let f_tm: win64_fn_ptr!(fn(*mut c_void, *mut TextMetricW) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetTextMetricsW").unwrap() as usize,
            )
        };
        let f_ext_a: win64_fn_ptr!(fn(*mut c_void, *const u8, i32, *mut GdiSize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetTextExtentPoint32A").unwrap() as usize,
            )
        };
        let f_del_dc: win64_fn_ptr!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "DeleteDC").unwrap() as usize)
        };

        unsafe {
            let hdc = f_create_dc(ptr::null(), ptr::null(), ptr::null(), ptr::null());
            assert!(!hdc.is_null());
            let mut pfd = PixelFormatDescriptor::default();
            assert_eq!(f_desc_pf(hdc, 1, 40, &mut pfd), 1);
            assert_eq!(pfd.c_color_bits, 32);
            assert_eq!(pfd.c_depth_bits, 24);
            assert_eq!(f_set_pf(hdc, 1, &pfd), 1);
            assert_eq!(f_get_pf(hdc), 1);

            let mut ramp = [0u16; 768];
            assert_eq!(f_get_gamma(hdc, ramp.as_mut_ptr()), 1);
            assert_eq!(ramp[255], 255 * 257);
            ramp[10] = 0x1234;
            assert_eq!(f_set_gamma(hdc, ramp.as_ptr()), 1);
            let mut ramp2 = [0u16; 768];
            assert_eq!(f_get_gamma(hdc, ramp2.as_mut_ptr()), 1);
            assert_eq!(ramp2[10], 0x1234);

            let mut tm = TextMetricW::default();
            assert_eq!(f_tm(hdc, &mut tm), 1);
            assert_eq!(tm.tm_height, 16);

            let mut sz = GdiSize::default();
            assert_eq!(f_ext_a(hdc, b"hello".as_ptr(), 5, &mut sz), 1);
            assert_eq!(sz, GdiSize { cx: 40, cy: 16 });
            assert_eq!(f_del_dc(hdc), 1);
        }
    }

    #[test]
    fn kernel32_locale_string_time_math_and_ole32_clsid() {
        let f_clsid: win64_fn_ptr!(fn(*const u16, *mut Guid) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "CLSIDFromString").unwrap() as usize,
            )
        };
        let f_cmp_w: win64_fn_ptr!(fn(u32, u32, *const u16, i32, *const u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CompareStringW").unwrap() as usize,
            )
        };
        let f_lcmap_w: win64_fn_ptr!(fn(u32, u32, *const u16, i32, *mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "LCMapStringW").unwrap() as usize,
            )
        };
        let f_ctype: win64_fn_ptr!(fn(u32, *const u16, i32, *mut u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetStringTypeW").unwrap() as usize,
            )
        };
        let f_muldiv: win64_fn_ptr!(fn(i32, i32, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("kernel32.dll", "MulDiv").unwrap() as usize)
        };
        let f_tz: win64_fn_ptr!(fn(*const c_void, *const SystemTime, *mut SystemTime) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SystemTimeToTzSpecificLocalTime").unwrap()
                    as usize,
            )
        };
        let f_loc_a: win64_fn_ptr!(fn(u32, u32, *mut u8, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLocaleInfoA").unwrap() as usize,
            )
        };

        unsafe {
            let w_guid = utf16_z("{01234567-89AB-CDEF-0123-456789ABCDEF}");
            let mut guid = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(f_clsid(w_guid.as_ptr(), &mut guid), S_OK);
            assert_eq!(guid.data1, 0x0123_4567);
            assert_eq!(guid.data2, 0x89AB);
            assert_eq!(guid.data3, 0xCDEF);
            assert_eq!(guid.data4, [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]);

            let w_a = utf16_z("Hello");
            let w_b = utf16_z("hello");
            assert_eq!(
                f_cmp_w(0, NORM_IGNORECASE, w_a.as_ptr(), -1, w_b.as_ptr(), -1),
                CSTR_EQUAL
            );
            let mut lower = [0u16; 8];
            assert_eq!(
                f_lcmap_w(0, LCMAP_LOWERCASE, w_a.as_ptr(), -1, lower.as_mut_ptr(), 8),
                6
            );
            assert_eq!(String::from_utf16_lossy(&lower[..5]), "hello");

            let mut sk_upper = [0u8; 16];
            let mut sk_lower = [0u8; 16];
            let mut sk_banana = [0u8; 16];
            let w_banana = utf16_z("banana");
            let k_u = f_lcmap_w(
                0,
                LCMAP_SORTKEY | NORM_IGNORECASE,
                w_a.as_ptr(),
                -1,
                sk_upper.as_mut_ptr().cast::<u16>(),
                16,
            );
            let k_l = f_lcmap_w(
                0,
                LCMAP_SORTKEY | NORM_IGNORECASE,
                w_b.as_ptr(),
                -1,
                sk_lower.as_mut_ptr().cast::<u16>(),
                16,
            );
            let k_b = f_lcmap_w(
                0,
                LCMAP_SORTKEY | NORM_IGNORECASE,
                w_banana.as_ptr(),
                -1,
                sk_banana.as_mut_ptr().cast::<u16>(),
                16,
            );
            assert_eq!(k_u, 6);
            assert_eq!(k_l, 6);
            assert_eq!(&sk_upper[..k_u as usize], &sk_lower[..k_l as usize]);
            assert!(sk_banana[..k_b as usize] < sk_lower[..k_l as usize]);

            let mut ctypes = [0u16; 5];
            assert_eq!(f_ctype(CT_CTYPE1, w_a.as_ptr(), 5, ctypes.as_mut_ptr()), 1);
            assert_ne!(ctypes[0] & 0x0001, 0); // 'H' is C1_UPPER
            assert_ne!(ctypes[1] & 0x0002, 0); // 'e' is C1_LOWER

            assert_eq!(f_muldiv(3, 1, 2), 2);
            assert_eq!(f_muldiv(-3, 1, 2), -2);
            assert_eq!(f_muldiv(1, 2, 0), -1);

            let utc = SystemTime {
                w_year: 2026,
                w_month: 6,
                w_day_of_week: 0,
                w_day: 15,
                w_hour: 1,
                w_minute: 30,
                w_second: 0,
                w_milliseconds: 250,
            };
            let mut tz_bias = [0u8; 172];
            tz_bias[0..4].copy_from_slice(&120i32.to_le_bytes()); // UTC-2
            let mut local = SystemTime::default();
            assert_eq!(f_tz(tz_bias.as_ptr().cast(), &utc, &mut local), 1);
            assert_eq!(local.w_day, 14);
            assert_eq!(local.w_hour, 23);
            assert_eq!(local.w_minute, 30);
            assert_eq!(local.w_milliseconds, 250);

            let mut loc_buf = [0u8; 32];
            let n = f_loc_a(0x0409, 0x0059, loc_buf.as_mut_ptr(), 32);
            assert!(n > 1);
            assert_eq!(&loc_buf[..(n as usize - 1)], b"en");
        }
    }

    #[test]
    fn user32_display_rect_window_and_setupapi_behaviors() {
        let st = &default_os_ext().sdl3_raylib_wgpu;
        st.register_standalone_window(0x9001);
        st.register_standalone_class("SdlTestWnd", 0xC123, 0x1400_9999);

        let f_set_rect: win64_fn_ptr!(fn(*mut Rect, i32, i32, i32, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "SetRect").unwrap() as usize)
        };
        let f_pt_in: win64_fn_ptr!(fn(*const Rect, Point) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "PtInRect").unwrap() as usize)
        };
        let f_mon_pt: win64_fn_ptr!(fn(Point, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MonitorFromPoint").unwrap() as usize,
            )
        };
        let f_enum_dev: win64_fn_ptr!(fn(*const u16, u32, *mut u8, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EnumDisplayDevicesW").unwrap() as usize,
            )
        };
        let f_enum_set: win64_fn_ptr!(fn(*const u16, u32, *mut u8, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EnumDisplaySettingsExW").unwrap() as usize,
            )
        };
        let f_get_cls: win64_fn_ptr!(fn(*mut c_void, *const u16, *mut WndClassExW) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetClassInfoExW").unwrap() as usize,
            )
        };
        let f_set_dev: win64_fn_ptr!(
            fn(*const c_void, *const u8, *mut c_void, u32) -> *mut c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiGetClassDevsA").unwrap() as usize,
            )
        };
        let f_enum_di: win64_fn_ptr!(fn(*mut c_void, u32, *mut u8) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiEnumDeviceInfo").unwrap() as usize,
            )
        };
        let f_destroy_di: win64_fn_ptr!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiDestroyDeviceInfoList").unwrap()
                    as usize,
            )
        };

        unsafe {
            let mut r = Rect::default();
            assert_eq!(f_set_rect(&mut r, 10, 20, 100, 200), 1);
            assert_eq!(f_pt_in(&r, Point { x: 50, y: 50 }), 1);
            assert_eq!(f_pt_in(&r, Point { x: 100, y: 50 }), 0);
            assert_eq!(
                f_mon_pt(Point { x: 100, y: 100 }, 0) as usize,
                engine_ui_sys::PRIMARY_HMONITOR
            );

            let mut dd = [0u8; DISPLAY_DEVICE_W_BYTES];
            dd[0..4].copy_from_slice(&(DISPLAY_DEVICE_W_BYTES as u32).to_le_bytes());
            assert_eq!(f_enum_dev(ptr::null(), 0, dd.as_mut_ptr(), 0), 1);
            assert_eq!(f_enum_dev(ptr::null(), 1, dd.as_mut_ptr(), 0), 0);

            let mut dm = [0u8; DEVMODE_W_BYTES];
            dm[68..70].copy_from_slice(&(DEVMODE_W_BYTES as u16).to_le_bytes());
            assert_eq!(
                f_enum_set(ptr::null(), ENUM_CURRENT_SETTINGS, dm.as_mut_ptr(), 0),
                1
            );
            assert_eq!(u32::from_le_bytes(dm[172..176].try_into().unwrap()), 1920);
            assert_eq!(u32::from_le_bytes(dm[176..180].try_into().unwrap()), 1080);

            let w_cls = utf16_z("SdlTestWnd");
            let mut wc = WndClassExW::default();
            assert_ne!(f_get_cls(ptr::null_mut(), w_cls.as_ptr(), &mut wc), 0);
            assert_eq!(wc.lpfn_wnd_proc, 0x1400_9999);

            let hdev = f_set_dev(ptr::null(), ptr::null(), ptr::null_mut(), 0);
            assert!(!hdev.is_null());
            let mut devinfo = [0u8; 32];
            devinfo[0..4].copy_from_slice(&32u32.to_le_bytes());
            assert_eq!(f_enum_di(hdev, 0, devinfo.as_mut_ptr()), 0);
            assert_eq!(f_destroy_di(hdev), 1);
        }
    }
}
