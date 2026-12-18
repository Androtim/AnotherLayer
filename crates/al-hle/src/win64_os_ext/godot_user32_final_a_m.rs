//! Sandboxed pure-Rust Win64 HLE extensions for remaining `user32.dll` imports
//! (`A`-`M`) required by Godot 4.8 on Linux: keyboard layouts, ANSI virtual-key mapping,
//! popup menus, modal dialogs, window enumeration, `GetDCEx`/`GetUpdateRect`/`DrawTextW`,
//! `CreateIconFromResourceEx`, clipboard format query, pointer/touch input, thread-input
//! attachment, foreground permission, per-monitor DPI point transform, hook chaining,
//! and system beep.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/

use super::{
    default_os_ext, read_wstr_bounded, ERROR_ACCESS_DENIED, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
};
use crate::window::{WindowRuntime, SW_HIDE, SW_MINIMIZE, SW_SHOWMINIMIZED};
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const USER32_DLL: &str = "user32.dll";

const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_INVALID_MENU_HANDLE: u32 = 1401;
const ERROR_CONTROL_ID_NOT_FOUND: u32 = 1421;
const ERROR_MENU_ITEM_NOT_FOUND: u32 = 1456;

/// `ASFW_ANY` (`0xFFFF_FFFF`) passed to `AllowSetForegroundWindow`.
pub const ASFW_ANY: u32 = u32::MAX;

/// Default US-English keyboard layout handle (`0x0409_0409`).
pub const DEFAULT_HKL: usize = 0x0409_0409;
/// German QWERTZ keyboard layout handle (`0x0407_0407`) for optional layout-aware tests.
pub const GERMAN_HKL: usize = 0x0407_0407;

/// `HKL_PREV` (`0`).
pub const HKL_PREV: usize = 0;
/// `HKL_NEXT` (`1`).
pub const HKL_NEXT: usize = 1;

const KLF_ACTIVATE: u32 = 0x0000_0001;
const KLF_SUBSTITUTE_OK: u32 = 0x0000_0002;
const KLF_UNLOADPREVIOUS: u32 = 0x0000_0004;
const KLF_REORDER: u32 = 0x0000_0008;
const KLF_REPLACELANG: u32 = 0x0000_0010;
const KLF_NOTELLSHELL: u32 = 0x0000_0080;
const KLF_SETFORPROCESS: u32 = 0x0000_0100;
const KLF_SHIFTLOCK: u32 = 0x0001_0000;
const KLF_RESET: u32 = 0x4000_0000;
const KLF_ALLOWED_MASK: u32 = KLF_ACTIVATE
    | KLF_SUBSTITUTE_OK
    | KLF_UNLOADPREVIOUS
    | KLF_REORDER
    | KLF_REPLACELANG
    | KLF_NOTELLSHELL
    | KLF_SETFORPROCESS
    | KLF_SHIFTLOCK
    | KLF_RESET;

/// `MIIM_STATE` (`0x0000_0001`).
pub const MIIM_STATE: u32 = 0x0000_0001;
/// `MIIM_ID` (`0x0000_0002`).
pub const MIIM_ID: u32 = 0x0000_0002;
/// `MIIM_SUBMENU` (`0x0000_0004`).
pub const MIIM_SUBMENU: u32 = 0x0000_0004;
/// `MIIM_CHECKMARKS` (`0x0000_0008`).
pub const MIIM_CHECKMARKS: u32 = 0x0000_0008;
/// `MIIM_TYPE` (`0x0000_0010`).
pub const MIIM_TYPE: u32 = 0x0000_0010;
/// `MIIM_DATA` (`0x0000_0020`).
pub const MIIM_DATA: u32 = 0x0000_0020;
/// `MIIM_STRING` (`0x0000_0040`).
pub const MIIM_STRING: u32 = 0x0000_0040;
/// `MIIM_BITMAP` (`0x0000_0080`).
pub const MIIM_BITMAP: u32 = 0x0000_0080;
/// `MIIM_FTYPE` (`0x0000_0100`).
pub const MIIM_FTYPE: u32 = 0x0000_0100;

/// `MFT_STRING` (`0x0000_0000`).
pub const MFT_STRING: u32 = 0x0000_0000;
/// `MFT_BITMAP` (`0x0000_0004`).
pub const MFT_BITMAP: u32 = 0x0000_0004;
/// `MFT_OWNERDRAW` (`0x0000_0100`).
pub const MFT_OWNERDRAW: u32 = 0x0000_0100;
/// `MFT_SEPARATOR` (`0x0000_0800`).
pub const MFT_SEPARATOR: u32 = 0x0000_0800;
const MFT_NONSTRING_MASK: u32 = MFT_BITMAP | MFT_OWNERDRAW | MFT_SEPARATOR;

/// `DT_WORDBREAK` (`0x0000_0010`).
pub const DT_WORDBREAK: u32 = 0x0000_0010;
/// `DT_SINGLELINE` (`0x0000_0020`).
pub const DT_SINGLELINE: u32 = 0x0000_0020;
/// `DT_CALCRECT` (`0x0000_0400`).
pub const DT_CALCRECT: u32 = 0x0000_0400;
/// `DT_NOPREFIX` (`0x0000_0800`).
pub const DT_NOPREFIX: u32 = 0x0000_0800;

/// `PT_POINTER` (`1`).
pub const PT_POINTER: u32 = 1;
/// `PT_TOUCH` (`2`).
pub const PT_TOUCH: u32 = 2;
/// `PT_PEN` (`3`).
pub const PT_PEN: u32 = 3;
/// `PT_MOUSE` (`4`).
pub const PT_MOUSE: u32 = 4;
/// `PT_TOUCHPAD` (`5`).
pub const PT_TOUCHPAD: u32 = 5;

const MAPVK_VK_TO_VSC: u32 = 0;
const MAPVK_VSC_TO_VK: u32 = 1;
const MAPVK_VK_TO_CHAR: u32 = 2;
const MAPVK_VSC_TO_VK_EX: u32 = 3;
const MAPVK_VK_TO_VSC_EX: u32 = 4;

const WS_CHILD: u32 = 0x4000_0000;
const WM_CLOSE: u32 = 0x0010;
const WM_INITDIALOG: u32 = 0x0110;

const DEFAULT_DPI: u32 = 96;
const MENU_ITEM_WIDTH_PX: i32 = 200;
const MENU_ITEM_HEIGHT_PX: i32 = 22;
const MENU_SEPARATOR_HEIGHT_PX: i32 = 8;

const MENU_HANDLE_BASE: usize = 0x4D4E_0001;
const DIALOG_HWND_BASE: u64 = 0x444C_0001;
const DC_EX_HANDLE_BASE: usize = 0x4443_0001;
const SCREEN_DC_HANDLE: usize = 0x0002_0001;
const RES_ICON_HANDLE_BASE: usize = 0x4952_0001;
const TOUCH_HANDLE_BASE: usize = 0x544F_0001;

const MAX_ICON_RES_BYTES: usize = 16 * 1024 * 1024;
const MENU_INFO_SIZE_V5: u32 = 80;
const MENU_INFO_SIZE_V4: u32 = 72;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `godot_user32_final_a_m` on this thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

/// Optional runtime hooks registered by `al-runtime` for live thread/process/window/paint queries.
pub struct GodotUser32FinalAMRuntimeHooks {
    pub current_thread_id: fn() -> u32,
    pub current_process_id: fn() -> u32,
    pub tracked_hwnds: fn() -> Vec<u64>,
    pub is_dirty_paint: fn(u64) -> bool,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotUser32FinalAMRuntimeHooks>> =
    RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_user32_final_a_m`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotUser32FinalAMRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotUser32FinalAMRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

// ---- Win64 ABI Structs ----

/// Win64 `MENUITEMINFOW` (`80` bytes on x64; `WINVER >= 0x0500`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MenuItemInfoW {
    pub cb_size: u32,
    pub f_mask: u32,
    pub f_type: u32,
    pub f_state: u32,
    pub w_id: u32,
    pub h_sub_menu: *mut c_void,
    pub hbmp_checked: *mut c_void,
    pub hbmp_unchecked: *mut c_void,
    pub dw_item_data: usize,
    pub dw_type_data: *mut u16,
    pub cch: u32,
    pub hbmp_item: *mut c_void,
}

impl Default for MenuItemInfoW {
    fn default() -> Self {
        Self {
            cb_size: std::mem::size_of::<Self>() as u32,
            f_mask: 0,
            f_type: 0,
            f_state: 0,
            w_id: 0,
            h_sub_menu: ptr::null_mut(),
            hbmp_checked: ptr::null_mut(),
            hbmp_unchecked: ptr::null_mut(),
            dw_item_data: 0,
            dw_type_data: ptr::null_mut(),
            cch: 0,
            hbmp_item: ptr::null_mut(),
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<MenuItemInfoW>() == 80);

/// Legacy Win64 `MENUITEMINFOW` (`72` bytes on x64; `WINVER < 0x0500`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MenuItemInfoW72 {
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
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<MenuItemInfoW72>() == 72);

/// Win64 `DLGTEMPLATE` (`18` bytes, packed on 2-byte boundary per `pshpack2.h`).
#[repr(C, packed(2))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DlgTemplate {
    pub style: u32,
    pub dw_extended_style: u32,
    pub cdit: u16,
    pub x: i16,
    pub y: i16,
    pub cx: i16,
    pub cy: i16,
}

const _: () = assert!(std::mem::size_of::<DlgTemplate>() == 18);

/// Win64 `DLGTEMPLATEEX` header (`26` bytes, packed on 2-byte boundary).
#[repr(C, packed(2))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DlgTemplateExHeader {
    dlg_ver: u16,
    signature: u16,
    help_id: u32,
    ex_style: u32,
    style: u32,
    c_dlg_items: u16,
    x: i16,
    y: i16,
    cx: i16,
    cy: i16,
}

const _: () = assert!(std::mem::size_of::<DlgTemplateExHeader>() == 26);

/// Win64 `POINTER_INFO` (`96` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PointerInfo {
    pub pointer_type: u32,
    pub pointer_id: u32,
    pub frame_id: u32,
    pub pointer_flags: u32,
    pub source_device: *mut c_void,
    pub hwnd_target: *mut c_void,
    pub pt_pixel_location: [i32; 2],
    pub pt_himetric_location: [i32; 2],
    pub pt_pixel_location_raw: [i32; 2],
    pub pt_himetric_location_raw: [i32; 2],
    pub dw_time: u32,
    pub history_count: u32,
    pub input_data: i32,
    pub dw_key_states: u32,
    pub performance_count: u64,
    pub button_change_type: u32,
}

impl Default for PointerInfo {
    fn default() -> Self {
        Self {
            pointer_type: PT_POINTER,
            pointer_id: 0,
            frame_id: 0,
            pointer_flags: 0,
            source_device: ptr::null_mut(),
            hwnd_target: ptr::null_mut(),
            pt_pixel_location: [0, 0],
            pt_himetric_location: [0, 0],
            pt_pixel_location_raw: [0, 0],
            pt_himetric_location_raw: [0, 0],
            dw_time: 0,
            history_count: 1,
            input_data: 0,
            dw_key_states: 0,
            performance_count: 0,
            button_change_type: 0,
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<PointerInfo>() == 96);

/// Win64 `POINTER_PEN_INFO` (`120` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PointerPenInfo {
    pub pointer_info: PointerInfo,
    pub pen_flags: u32,
    pub pen_mask: u32,
    pub pressure: u32,
    pub rotation: u32,
    pub tilt_x: i32,
    pub tilt_y: i32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<PointerPenInfo>() == 120);

/// Win64 `TOUCHINPUT` (`48` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TouchInput {
    pub x: i32,
    pub y: i32,
    pub h_source: *mut c_void,
    pub dw_id: u32,
    pub dw_flags: u32,
    pub dw_mask: u32,
    pub dw_time: u32,
    pub dw_extra_info: usize,
    pub cx_contact: u32,
    pub cy_contact: u32,
}

impl Default for TouchInput {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            h_source: ptr::null_mut(),
            dw_id: 0,
            dw_flags: 0,
            dw_mask: 0,
            dw_time: 0,
            dw_extra_info: 0,
            cx_contact: 0,
            cy_contact: 0,
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<TouchInput>() == 48);

// ---- Internal State Models ----

/// Standalone window metadata descriptor used when `WindowRuntime` is not attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StandaloneWindowMeta {
    pub parent: u64,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub dpi: u32,
}

impl Default for StandaloneWindowMeta {
    fn default() -> Self {
        Self {
            parent: 0,
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
            dpi: DEFAULT_DPI,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct MenuItemRecord {
    f_type: u32,
    f_state: u32,
    w_id: u32,
    h_sub_menu: usize,
    hbmp_checked: usize,
    hbmp_unchecked: usize,
    dw_item_data: usize,
    text: String,
    hbmp_item: usize,
}

#[derive(Debug, Default)]
struct MenuRecord {
    items: Vec<MenuItemRecord>,
}

#[derive(Debug, Clone, Copy, Default)]
struct DialogSession {
    parent_hwnd: u64,
    ended: bool,
    result: isize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DcRecord {
    hwnd: u64,
    hrgn_clip: usize,
    flags: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResourceIconRecord {
    is_icon: bool,
    width: u32,
    height: u32,
    hotspot_x: u16,
    hotspot_y: u16,
    flags: u32,
}

#[derive(Debug, Clone, Copy)]
struct StoredPointerPenInfo {
    pointer_type: u32,
    pointer_id: u32,
    frame_id: u32,
    pointer_flags: u32,
    source_device: usize,
    hwnd_target: usize,
    pt_pixel_location: [i32; 2],
    pt_himetric_location: [i32; 2],
    pt_pixel_location_raw: [i32; 2],
    pt_himetric_location_raw: [i32; 2],
    dw_time: u32,
    history_count: u32,
    input_data: i32,
    dw_key_states: u32,
    performance_count: u64,
    button_change_type: u32,
    pen_flags: u32,
    pen_mask: u32,
    pressure: u32,
    rotation: u32,
    tilt_x: i32,
    tilt_y: i32,
}

impl StoredPointerPenInfo {
    fn from_abi(info: PointerPenInfo) -> Self {
        Self {
            pointer_type: info.pointer_info.pointer_type,
            pointer_id: info.pointer_info.pointer_id,
            frame_id: info.pointer_info.frame_id,
            pointer_flags: info.pointer_info.pointer_flags,
            source_device: info.pointer_info.source_device as usize,
            hwnd_target: info.pointer_info.hwnd_target as usize,
            pt_pixel_location: info.pointer_info.pt_pixel_location,
            pt_himetric_location: info.pointer_info.pt_himetric_location,
            pt_pixel_location_raw: info.pointer_info.pt_pixel_location_raw,
            pt_himetric_location_raw: info.pointer_info.pt_himetric_location_raw,
            dw_time: info.pointer_info.dw_time,
            history_count: info.pointer_info.history_count,
            input_data: info.pointer_info.input_data,
            dw_key_states: info.pointer_info.dw_key_states,
            performance_count: info.pointer_info.performance_count,
            button_change_type: info.pointer_info.button_change_type,
            pen_flags: info.pen_flags,
            pen_mask: info.pen_mask,
            pressure: info.pressure,
            rotation: info.rotation,
            tilt_x: info.tilt_x,
            tilt_y: info.tilt_y,
        }
    }

    fn to_abi(self) -> PointerPenInfo {
        PointerPenInfo {
            pointer_info: PointerInfo {
                pointer_type: self.pointer_type,
                pointer_id: self.pointer_id,
                frame_id: self.frame_id,
                pointer_flags: self.pointer_flags,
                source_device: self.source_device as *mut c_void,
                hwnd_target: self.hwnd_target as *mut c_void,
                pt_pixel_location: self.pt_pixel_location,
                pt_himetric_location: self.pt_himetric_location,
                pt_pixel_location_raw: self.pt_pixel_location_raw,
                pt_himetric_location_raw: self.pt_himetric_location_raw,
                dw_time: self.dw_time,
                history_count: self.history_count,
                input_data: self.input_data,
                dw_key_states: self.dw_key_states,
                performance_count: self.performance_count,
                button_change_type: self.button_change_type,
            },
            pen_flags: self.pen_flags,
            pen_mask: self.pen_mask,
            pressure: self.pressure,
            rotation: self.rotation,
            tilt_x: self.tilt_x,
            tilt_y: self.tilt_y,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StoredTouchInput {
    x: i32,
    y: i32,
    h_source: usize,
    dw_id: u32,
    dw_flags: u32,
    dw_mask: u32,
    dw_time: u32,
    dw_extra_info: usize,
    cx_contact: u32,
    cy_contact: u32,
}

impl StoredTouchInput {
    fn from_abi(ti: TouchInput) -> Self {
        Self {
            x: ti.x,
            y: ti.y,
            h_source: ti.h_source as usize,
            dw_id: ti.dw_id,
            dw_flags: ti.dw_flags,
            dw_mask: ti.dw_mask,
            dw_time: ti.dw_time,
            dw_extra_info: ti.dw_extra_info,
            cx_contact: ti.cx_contact,
            cy_contact: ti.cy_contact,
        }
    }

    fn to_abi(self) -> TouchInput {
        TouchInput {
            x: self.x,
            y: self.y,
            h_source: self.h_source as *mut c_void,
            dw_id: self.dw_id,
            dw_flags: self.dw_flags,
            dw_mask: self.dw_mask,
            dw_time: self.dw_time,
            dw_extra_info: self.dw_extra_info,
            cx_contact: self.cx_contact,
            cy_contact: self.cy_contact,
        }
    }
}

/// Thread-safe state container for remaining `A`-`M` `user32.dll` Win64 HLE handlers.
#[derive(Debug)]
pub struct GodotUser32FinalAMState {
    loaded_hkls: Mutex<Vec<usize>>,
    thread_hkls: Mutex<BTreeMap<u32, usize>>,
    active_process_hkl: AtomicUsize,
    allowed_foreground_pid: Mutex<Option<u32>>,
    attached_thread_inputs: Mutex<BTreeSet<(u32, u32)>>,
    hook_chains: Mutex<BTreeMap<usize, usize>>,
    menus: Mutex<BTreeMap<usize, MenuRecord>>,
    next_menu_handle: AtomicUsize,
    standalone_windows: Mutex<BTreeMap<u64, StandaloneWindowMeta>>,
    live_runtime_windows: Mutex<BTreeSet<u64>>,
    window_parents: Mutex<BTreeMap<u64, u64>>,
    window_dpis: Mutex<BTreeMap<u64, u32>>,
    dirty_rects: Mutex<BTreeMap<u64, [i32; 4]>>,
    erased_hwnds: Mutex<BTreeSet<u64>>,
    dialog_items: Mutex<BTreeMap<(u64, i32), u64>>,
    active_dialogs: Mutex<BTreeMap<u64, DialogSession>>,
    next_dialog_hwnd: AtomicU64,
    dcs: Mutex<BTreeMap<usize, DcRecord>>,
    next_dc_handle: AtomicUsize,
    drawn_texts: Mutex<Vec<String>>,
    resource_icons: Mutex<BTreeMap<usize, ResourceIconRecord>>,
    next_icon_handle: AtomicUsize,
    clipboard_formats: Mutex<BTreeSet<u32>>,
    pointers: Mutex<BTreeMap<u32, u32>>,
    pointer_pens: Mutex<BTreeMap<u32, StoredPointerPenInfo>>,
    touch_batches: Mutex<BTreeMap<usize, Vec<StoredTouchInput>>>,
    next_touch_handle: AtomicUsize,
    beep_history: Mutex<Vec<u32>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for GodotUser32FinalAMState {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotUser32FinalAMState {
    /// Creates an isolated, sandboxed state container for `godot_user32_final_a_m` handlers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            loaded_hkls: Mutex::new(vec![DEFAULT_HKL]),
            thread_hkls: Mutex::new(BTreeMap::new()),
            active_process_hkl: AtomicUsize::new(DEFAULT_HKL),
            allowed_foreground_pid: Mutex::new(None),
            attached_thread_inputs: Mutex::new(BTreeSet::new()),
            hook_chains: Mutex::new(BTreeMap::new()),
            menus: Mutex::new(BTreeMap::new()),
            next_menu_handle: AtomicUsize::new(MENU_HANDLE_BASE),
            standalone_windows: Mutex::new(BTreeMap::new()),
            live_runtime_windows: Mutex::new(BTreeSet::new()),
            window_parents: Mutex::new(BTreeMap::new()),
            window_dpis: Mutex::new(BTreeMap::new()),
            dirty_rects: Mutex::new(BTreeMap::new()),
            erased_hwnds: Mutex::new(BTreeSet::new()),
            dialog_items: Mutex::new(BTreeMap::new()),
            active_dialogs: Mutex::new(BTreeMap::new()),
            next_dialog_hwnd: AtomicU64::new(DIALOG_HWND_BASE),
            dcs: Mutex::new(BTreeMap::new()),
            next_dc_handle: AtomicUsize::new(DC_EX_HANDLE_BASE),
            drawn_texts: Mutex::new(Vec::new()),
            resource_icons: Mutex::new(BTreeMap::new()),
            next_icon_handle: AtomicUsize::new(RES_ICON_HANDLE_BASE),
            clipboard_formats: Mutex::new(BTreeSet::new()),
            pointers: Mutex::new(BTreeMap::new()),
            pointer_pens: Mutex::new(BTreeMap::new()),
            touch_batches: Mutex::new(BTreeMap::new()),
            next_touch_handle: AtomicUsize::new(TOUCH_HANDLE_BASE),
            beep_history: Mutex::new(Vec::new()),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
        }
    }

    /// Attaches a [`WindowRuntime`] so window existence, geometry, and parent checks stay live.
    pub fn attach_windows(&self, windows: Arc<WindowRuntime>) {
        *self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(windows);
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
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

    /// Detaches runtime-scoped hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_windows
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

    /// Returns the last Win32 error recorded on this state instance.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Registers an additional keyboard layout handle for layout-switching and mapping tests.
    pub fn register_keyboard_layout(&self, hkl: usize) {
        if hkl == 0 {
            return;
        }
        let mut list = self
            .loaded_hkls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !list.contains(&hkl) {
            list.push(hkl);
        }
    }

    /// Registers a standalone test window without requiring a full `WindowRuntime`.
    pub fn register_standalone_window(&self, hwnd: u64, meta: StandaloneWindowMeta) {
        if hwnd == 0 {
            return;
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, meta);
        self.window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, meta.parent);
        if meta.dpi != 0 {
            self.window_dpis
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, meta.dpi);
        }
    }

    /// Records a newly created runtime window, optional parent, and child control ID if `WS_CHILD`.
    pub fn note_window_created(&self, hwnd: u64, parent_hwnd: u64, h_menu: u64, style: u32) {
        if hwnd == 0 {
            return;
        }
        self.live_runtime_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd);
        self.window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, parent_hwnd);
        if (style & WS_CHILD) != 0 && parent_hwnd != 0 && h_menu != 0 {
            let control_id = (h_menu as usize as isize) as i32;
            self.dialog_items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((parent_hwnd, control_id), hwnd);
        }
    }

    /// Cleans up per-HWND metadata when a window is destroyed.
    pub fn note_window_destroyed(&self, hwnd: u64) {
        if hwnd == 0 {
            return;
        }
        self.live_runtime_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_dpis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.dirty_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.erased_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.active_dialogs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.dialog_items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(parent, _), &mut child| parent != hwnd && child != hwnd);
        self.dcs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, dc| dc.hwnd != hwnd);
    }

    /// Associates a child control HWND with `(parent_hwnd, control_id)` for `GetDlgItem`.
    pub fn register_dialog_item(&self, parent_hwnd: u64, control_id: i32, child_hwnd: u64) {
        if parent_hwnd != 0 && child_hwnd != 0 {
            self.dialog_items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((parent_hwnd, control_id), child_hwnd);
        }
    }

    /// Sets per-window DPI for `LogicalToPhysicalPointForPerMonitorDPI`.
    pub fn set_window_dpi(&self, hwnd: u64, dpi: u32) {
        if hwnd != 0 && dpi != 0 {
            self.window_dpis
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, dpi);
        }
    }

    /// Marks or clears a standalone dirty update rectangle for `GetUpdateRect`.
    pub fn set_update_rect(&self, hwnd: u64, rect: Option<[i32; 4]>) {
        if hwnd == 0 {
            return;
        }
        let mut dirty = self
            .dirty_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match rect {
            Some(r) => {
                dirty.insert(hwnd, r);
            }
            None => {
                dirty.remove(&hwnd);
            }
        }
    }

    /// Registers or clears a chained hook procedure address for `CallNextHookEx` testing.
    pub fn register_next_hook(&self, hhk: usize, next_proc: Option<usize>) {
        let mut map = self
            .hook_chains
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match next_proc {
            Some(proc_addr) => {
                map.insert(hhk, proc_addr);
            }
            None => {
                map.remove(&hhk);
            }
        }
    }

    /// Records or removes availability of a clipboard format for `IsClipboardFormatAvailable`.
    pub fn set_clipboard_format_available(&self, format: u32, available: bool) {
        if format == 0 {
            return;
        }
        let mut fmts = self
            .clipboard_formats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if available {
            fmts.insert(format);
        } else {
            fmts.remove(&format);
        }
    }

    /// Registers a synthetic pointer type (and optional pen info) for `GetPointerType` / `GetPointerPenInfo`.
    pub fn register_pointer(
        &self,
        pointer_id: u32,
        pointer_type: u32,
        pen_info: Option<PointerPenInfo>,
    ) {
        if pointer_id == 0 {
            return;
        }
        self.pointers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(pointer_id, pointer_type);
        if let Some(mut pen) = pen_info {
            pen.pointer_info.pointer_id = pointer_id;
            pen.pointer_info.pointer_type = PT_PEN;
            self.pointer_pens
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(pointer_id, StoredPointerPenInfo::from_abi(pen));
        } else {
            self.pointer_pens
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&pointer_id);
        }
    }

    /// Allocates a tracked `HTOUCHINPUT` handle holding `inputs` for `GetTouchInputInfo` / `CloseTouchInputHandle`.
    pub fn push_touch_input_batch(&self, inputs: Vec<TouchInput>) -> *mut c_void {
        let handle = self.next_touch_handle.fetch_add(1, Ordering::Relaxed);
        let stored: Vec<StoredTouchInput> =
            inputs.into_iter().map(StoredTouchInput::from_abi).collect();
        self.touch_batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, stored);
        handle as *mut c_void
    }

    /// Returns whether `(id_attach, id_attach_to)` is currently attached via `AttachThreadInput`.
    #[must_use]
    pub fn is_thread_input_attached(&self, id_attach: u32, id_attach_to: u32) -> bool {
        self.attached_thread_inputs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&(id_attach, id_attach_to))
    }

    /// Returns the most recent `AllowSetForegroundWindow` target PID, if set.
    #[must_use]
    pub fn allowed_foreground_pid(&self) -> Option<u32> {
        *self
            .allowed_foreground_pid
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns the count of currently live `CreatePopupMenu` handles.
    #[must_use]
    pub fn active_menu_count(&self) -> usize {
        self.menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of currently live `GetDCEx` handles.
    #[must_use]
    pub fn active_dc_count(&self) -> usize {
        self.dcs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of currently live `CreateIconFromResourceEx` handles.
    #[must_use]
    pub fn active_resource_icon_count(&self) -> usize {
        self.resource_icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of active unclosed `HTOUCHINPUT` handles.
    #[must_use]
    pub fn active_touch_handle_count(&self) -> usize {
        self.touch_batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns recorded `MessageBeep` sound types in call order.
    #[must_use]
    pub fn beep_history(&self) -> Vec<u32> {
        self.beep_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns whether `GetUpdateRect(..., bErase = TRUE)` marked `hwnd` erased.
    #[must_use]
    pub fn was_background_erased(&self, hwnd: u64) -> bool {
        self.erased_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hwnd)
    }

    /// Returns the last string passed to `DrawTextW`.
    #[must_use]
    pub fn last_drawn_text(&self) -> Option<String> {
        self.drawn_texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last()
            .cloned()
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

    fn record_call(&self, symbol: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(USER32_DLL, symbol, disp);
        }
    }

    fn windows(&self) -> Option<Arc<WindowRuntime>> {
        self.attached_windows
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn current_tid(&self) -> u32 {
        active_hooks().map_or(1, |hk| (hk.current_thread_id)())
    }

    fn current_pid(&self) -> u32 {
        active_hooks().map_or_else(std::process::id, |hk| (hk.current_process_id)())
    }

    fn is_known_window(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(hwnd) {
                return !st.destroyed;
            }
        }
        if self
            .active_dialogs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
        {
            return true;
        }
        if self
            .live_runtime_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hwnd)
        {
            return true;
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
    }

    fn all_live_hwnds(&self) -> Vec<u64> {
        let mut candidates = BTreeSet::new();
        if let Some(hk) = active_hooks() {
            candidates.extend((hk.tracked_hwnds)());
        }
        {
            let live = self
                .live_runtime_windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            candidates.extend(live.iter().copied());
        }
        {
            let standalone = self
                .standalone_windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            candidates.extend(standalone.keys().copied());
        }
        candidates
            .into_iter()
            .filter(|&h| self.is_known_window(h))
            .collect()
    }

    fn parent_of(&self, hwnd: u64) -> u64 {
        if let Some(&p) = self
            .window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
        {
            return p;
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .map_or(0, |m| m.parent)
    }

    fn window_origin_and_size(&self, hwnd: u64) -> Option<(i32, i32, i32, i32)> {
        if !self.is_known_window(hwnd) {
            return None;
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(hwnd) {
                if !st.destroyed {
                    if st.show_cmd == SW_MINIMIZE || st.show_cmd == SW_SHOWMINIMIZED {
                        return Some((st.x, st.y, 0, 0));
                    }
                    return Some((st.x, st.y, st.width as i32, st.height as i32));
                }
                return None;
            }
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .map(|m| (m.x, m.y, m.width.max(0), m.height.max(0)))
    }

    fn window_dpi(&self, hwnd: u64) -> u32 {
        if let Some(&dpi) = self
            .window_dpis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
        {
            return dpi.max(1);
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .map_or(
                DEFAULT_DPI,
                |m| if m.dpi == 0 { DEFAULT_DPI } else { m.dpi },
            )
    }

    fn is_loaded_hkl(&self, raw_hkl: usize) -> Option<usize> {
        if raw_hkl == 0 {
            return None;
        }
        let list = self
            .loaded_hkls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if list.contains(&raw_hkl) {
            return Some(raw_hkl);
        }
        if (raw_hkl >> 16) == 0 {
            return list
                .iter()
                .copied()
                .find(|&entry| (entry & 0xFFFF) == raw_hkl);
        }
        None
    }

    // ---- Group 1: Keyboard Layout & Virtual Key Mapping ----

    /// `user32.dll!ActivateKeyboardLayout` activating a loaded keyboard layout for the calling thread/process.
    pub fn activate_keyboard_layout(&self, hkl: *mut c_void, flags: u32) -> *mut c_void {
        self.record_call("ActivateKeyboardLayout", HleCallDisposition::Handled);
        if (flags & !KLF_ALLOWED_MASK) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let tid = self.current_tid();
        let prev = self
            .thread_hkls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&tid)
            .copied()
            .unwrap_or_else(|| self.active_process_hkl.load(Ordering::Acquire));

        let raw = hkl as usize;
        let next = {
            let mut list = self
                .loaded_hkls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if list.is_empty() {
                list.push(DEFAULT_HKL);
            }
            let target = match raw {
                HKL_NEXT => {
                    let pos = list.iter().position(|&x| x == prev).unwrap_or(0);
                    list[(pos + 1) % list.len()]
                }
                HKL_PREV => {
                    let pos = list.iter().position(|&x| x == prev).unwrap_or(0);
                    list[(pos + list.len() - 1) % list.len()]
                }
                explicit => {
                    let matched = if list.contains(&explicit) {
                        Some(explicit)
                    } else if (explicit >> 16) == 0 {
                        list.iter()
                            .copied()
                            .find(|&entry| (entry & 0xFFFF) == explicit)
                    } else {
                        None
                    };
                    let Some(found) = matched else {
                        self.set_last_error(ERROR_INVALID_PARAMETER);
                        return ptr::null_mut();
                    };
                    found
                }
            };
            if (flags & KLF_REORDER) != 0 {
                if let Some(pos) = list.iter().position(|&x| x == target) {
                    list.remove(pos);
                    list.insert(0, target);
                }
            }
            target
        };

        if (flags & KLF_SETFORPROCESS) != 0 {
            self.active_process_hkl.store(next, Ordering::Release);
            let mut thread_map = self
                .thread_hkls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for val in thread_map.values_mut() {
                *val = next;
            }
            thread_map.insert(tid, next);
        } else {
            self.thread_hkls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(tid, next);
            self.active_process_hkl.store(next, Ordering::Release);
        }

        self.set_last_error(0);
        prev as *mut c_void
    }

    /// `user32.dll!GetKeyboardLayout` returning the active `HKL` for `id_thread` (`0` = current thread).
    pub fn get_keyboard_layout(&self, id_thread: u32) -> *mut c_void {
        self.record_call("GetKeyboardLayout", HleCallDisposition::Handled);
        let tid = if id_thread == 0 {
            self.current_tid()
        } else {
            id_thread
        };
        let hkl = self
            .thread_hkls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&tid)
            .copied()
            .unwrap_or_else(|| self.active_process_hkl.load(Ordering::Acquire));
        self.set_last_error(0);
        hkl as *mut c_void
    }

    /// `user32.dll!GetKeyboardLayoutList` querying or filling loaded `HKL` handles.
    ///
    /// # Safety
    /// When `n_buff > 0`, `lp_list` must be writable for at least `n_buff` `*mut c_void` entries.
    pub unsafe fn get_keyboard_layout_list(&self, n_buff: i32, lp_list: *mut *mut c_void) -> i32 {
        self.record_call("GetKeyboardLayoutList", HleCallDisposition::Handled);
        if n_buff < 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let layouts = self
            .loaded_hkls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if n_buff == 0 {
            self.set_last_error(0);
            return layouts.len() as i32;
        }
        if !is_valid_guest_ptr(lp_list) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let copy_count = layouts.len().min(n_buff as usize);
        for (idx, &hkl) in layouts.iter().take(copy_count).enumerate() {
            // SAFETY: Caller supplies writable `lp_list` buffer of `n_buff` elements.
            unsafe { ptr::write_unaligned(lp_list.add(idx), hkl as *mut c_void) };
        }
        self.set_last_error(0);
        copy_count as i32
    }

    /// `user32.dll!MapVirtualKeyA` translating virtual keys, scan codes, and ANSI characters.
    pub fn map_virtual_key_a(&self, u_code: u32, u_map_type: u32) -> u32 {
        self.record_call("MapVirtualKeyA", HleCallDisposition::Handled);
        let active = self.active_process_hkl.load(Ordering::Acquire);
        self.set_last_error(0);
        map_virtual_key_ansi_for_hkl(u_code, u_map_type, active)
    }

    /// `user32.dll!MapVirtualKeyExA` translating virtual keys/scan codes against `dwhkl`.
    pub fn map_virtual_key_ex_a(&self, u_code: u32, u_map_type: u32, dwhkl: *mut c_void) -> u32 {
        self.record_call("MapVirtualKeyExA", HleCallDisposition::Handled);
        let hkl = if dwhkl.is_null() {
            self.active_process_hkl.load(Ordering::Acquire)
        } else if let Some(resolved) = self.is_loaded_hkl(dwhkl as usize) {
            resolved
        } else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        self.set_last_error(0);
        map_virtual_key_ansi_for_hkl(u_code, u_map_type, hkl)
    }

    // ---- Group 2: Foreground, Thread Input, Window Enumeration & DPI ----

    /// `user32.dll!AllowSetForegroundWindow` recording foreground activation permission for `dw_process_id`.
    pub fn allow_set_foreground_window(&self, dw_process_id: u32) -> i32 {
        self.record_call("AllowSetForegroundWindow", HleCallDisposition::Handled);
        if dw_process_id == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if dw_process_id != ASFW_ANY && dw_process_id != self.current_pid() {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        *self
            .allowed_foreground_pid
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(dw_process_id);
        self.set_last_error(0);
        1
    }

    /// `user32.dll!AttachThreadInput` attaching or detaching input queues between two thread IDs.
    pub fn attach_thread_input(&self, id_attach: u32, id_attach_to: u32, f_attach: i32) -> i32 {
        self.record_call("AttachThreadInput", HleCallDisposition::Handled);
        if id_attach == 0 || id_attach_to == 0 || id_attach == id_attach_to {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut set = self
            .attached_thread_inputs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if f_attach != 0 {
            set.insert((id_attach, id_attach_to));
            self.set_last_error(0);
            1
        } else if set.remove(&(id_attach, id_attach_to)) {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }

    /// `user32.dll!EnumWindows` enumerating all live top-level windows to `lp_enum_func`.
    ///
    /// # Safety
    /// `lp_enum_func` must be a valid Win64 `WNDENUMPROC` pointer (`>= 0x10000`).
    pub unsafe fn enum_windows(&self, lp_enum_func: usize, l_param: isize) -> i32 {
        self.record_call("EnumWindows", HleCallDisposition::Handled);
        if lp_enum_func < 0x10000 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let top_level: Vec<u64> = self
            .all_live_hwnds()
            .into_iter()
            .filter(|&h| self.parent_of(h) == 0)
            .collect();
        unsafe { self.invoke_enum_callbacks(&top_level, lp_enum_func, l_param) }
    }

    /// `user32.dll!EnumChildWindows` enumerating descendant child windows of `h_wnd_parent`.
    ///
    /// # Safety
    /// `lp_enum_func` must be a valid Win64 `WNDENUMPROC` pointer (`>= 0x10000`).
    pub unsafe fn enum_child_windows(
        &self,
        h_wnd_parent: *mut c_void,
        lp_enum_func: usize,
        l_param: isize,
    ) -> i32 {
        self.record_call("EnumChildWindows", HleCallDisposition::Handled);
        if lp_enum_func < 0x10000 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if h_wnd_parent.is_null() {
            let top_level: Vec<u64> = self
                .all_live_hwnds()
                .into_iter()
                .filter(|&h| self.parent_of(h) == 0)
                .collect();
            return unsafe { self.invoke_enum_callbacks(&top_level, lp_enum_func, l_param) };
        }
        let parent_h = h_wnd_parent as usize as u64;
        if !self.is_known_window(parent_h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        let all = self.all_live_hwnds();
        let mut descendants = Vec::new();
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(parent_h);
        queue.push_back(parent_h);
        while let Some(cur) = queue.pop_front() {
            for &cand in &all {
                if cand != cur && self.parent_of(cand) == cur && visited.insert(cand) {
                    descendants.push(cand);
                    queue.push_back(cand);
                }
            }
        }
        unsafe { self.invoke_enum_callbacks(&descendants, lp_enum_func, l_param) }
    }

    unsafe fn invoke_enum_callbacks(
        &self,
        hwnds: &[u64],
        lp_enum_func: usize,
        l_param: isize,
    ) -> i32 {
        #[cfg(target_arch = "x86_64")]
        type WndEnumProcFn = unsafe extern "win64" fn(*mut c_void, isize) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type WndEnumProcFn = unsafe extern "system" fn(*mut c_void, isize) -> i32;

        // SAFETY: Caller checked `lp_enum_func >= 0x10000` and supplied a valid Win64 callback.
        let cb: WndEnumProcFn = unsafe { std::mem::transmute(lp_enum_func) };
        for &h in hwnds {
            let cont = unsafe { cb(h as usize as *mut c_void, l_param) };
            if cont == 0 {
                return 0;
            }
        }
        self.set_last_error(0);
        1
    }

    /// `user32.dll!LogicalToPhysicalPointForPerMonitorDPI` scaling logical coordinates by window DPI.
    ///
    /// # Safety
    /// `lp_point` must be a valid writable `[i32; 2]` guest pointer.
    pub unsafe fn logical_to_physical_point_for_per_monitor_dpi(
        &self,
        h_wnd: *mut c_void,
        lp_point: *mut [i32; 2],
    ) -> i32 {
        self.record_call(
            "LogicalToPhysicalPointForPerMonitorDPI",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_point) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        let dpi = self.window_dpi(h);
        // SAFETY: `lp_point` is validated non-null >= `0x10000`.
        let mut pt = unsafe { ptr::read_unaligned(lp_point) };
        if dpi != DEFAULT_DPI {
            pt[0] = scale_dpi_coord(pt[0], dpi, DEFAULT_DPI);
            pt[1] = scale_dpi_coord(pt[1], dpi, DEFAULT_DPI);
        }
        // SAFETY: `lp_point` is writable.
        unsafe { ptr::write_unaligned(lp_point, pt) };
        self.set_last_error(0);
        1
    }

    // ---- Group 3: Hooks & Modal Dialogs ----

    /// `user32.dll!CallNextHookEx` forwarding to the next chained hook procedure if registered.
    pub fn call_next_hook_ex(
        &self,
        hhk: *mut c_void,
        n_code: i32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        self.record_call("CallNextHookEx", HleCallDisposition::Handled);
        let key = hhk as usize;
        let next_addr = if key != 0 {
            self.hook_chains
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&key)
                .copied()
        } else {
            None
        };
        if let Some(addr) = next_addr {
            if addr >= 0x10000 {
                #[cfg(target_arch = "x86_64")]
                type HookProcFn = unsafe extern "win64" fn(i32, usize, isize) -> isize;
                #[cfg(not(target_arch = "x86_64"))]
                type HookProcFn = unsafe extern "system" fn(i32, usize, isize) -> isize;

                // SAFETY: `addr` was explicitly registered as a Win64 hook callback >= `0x10000`.
                let proc_fn: HookProcFn = unsafe { std::mem::transmute(addr) };
                return unsafe { proc_fn(n_code, w_param, l_param) };
            }
        }
        0
    }

    /// `user32.dll!DialogBoxIndirectParamW` instantiating a sandboxed modal dialog session.
    ///
    /// # Safety
    /// `h_dialog_template` must point to a readable `DLGTEMPLATE` or `DLGTEMPLATEEX` header, and
    /// `lp_dialog_func` (if non-zero) must be a valid Win64 `DLGPROC` pointer (`>= 0x10000`).
    pub unsafe fn dialog_box_indirect_param_w(
        &self,
        _h_instance: *mut c_void,
        h_dialog_template: *const c_void,
        h_wnd_parent: *mut c_void,
        lp_dialog_func: usize,
        dw_init_param: isize,
    ) -> isize {
        self.record_call("DialogBoxIndirectParamW", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(h_dialog_template)
            || (lp_dialog_func != 0 && lp_dialog_func < 0x10000)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return -1;
        }
        let parent_h = h_wnd_parent as usize as u64;
        if !h_wnd_parent.is_null() && !self.is_known_window(parent_h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return -1;
        }

        // SAFETY: Validated guest pointer; read 18-byte `DLGTEMPLATE` or 26-byte `DLGTEMPLATEEX` header.
        let (x, y, cx, cy) = unsafe { read_dialog_template_dims(h_dialog_template) };
        let dlg_hwnd = self.next_dialog_hwnd.fetch_add(1, Ordering::Relaxed);
        self.active_dialogs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                dlg_hwnd,
                DialogSession {
                    parent_hwnd: parent_h,
                    ended: false,
                    result: 0,
                },
            );
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                dlg_hwnd,
                StandaloneWindowMeta {
                    parent: parent_h,
                    x: i32::from(x),
                    y: i32::from(y),
                    width: i32::from(cx.max(1)) * 2,
                    height: i32::from(cy.max(1)) * 2,
                    dpi: DEFAULT_DPI,
                },
            );
        self.window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(dlg_hwnd, parent_h);

        if lp_dialog_func >= 0x10000 {
            #[cfg(target_arch = "x86_64")]
            type DlgProcFn = unsafe extern "win64" fn(*mut c_void, u32, usize, isize) -> isize;
            #[cfg(not(target_arch = "x86_64"))]
            type DlgProcFn = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;

            // SAFETY: Caller verified `lp_dialog_func >= 0x10000` is a Win64 `DLGPROC`.
            let dlg_proc: DlgProcFn = unsafe { std::mem::transmute(lp_dialog_func) };
            let hwnd_ptr = dlg_hwnd as usize as *mut c_void;
            let _ = unsafe { dlg_proc(hwnd_ptr, WM_INITDIALOG, 0, dw_init_param) };
            let ended_after_init = self
                .active_dialogs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&dlg_hwnd)
                .is_some_and(|s| s.ended);
            if !ended_after_init {
                let _ = unsafe { dlg_proc(hwnd_ptr, WM_CLOSE, 0, 0) };
            }
        }

        let session = self
            .active_dialogs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&dlg_hwnd);
        self.note_window_destroyed(dlg_hwnd);
        self.set_last_error(0);
        session.map_or(0, |s| if s.ended { s.result } else { 0 })
    }

    /// `user32.dll!EndDialog` terminating an active modal dialog with `n_result`.
    pub fn end_dialog(&self, h_dlg: *mut c_void, n_result: isize) -> i32 {
        self.record_call("EndDialog", HleCallDisposition::Handled);
        let h = h_dlg as usize as u64;
        if h == 0 {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        let mut dialogs = self
            .active_dialogs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = dialogs.get_mut(&h) else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        };
        let _ = entry.parent_hwnd;
        entry.ended = true;
        entry.result = n_result;
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetDlgItem` resolving a child control HWND inside dialog or parent `h_dlg`.
    pub fn get_dlg_item(&self, h_dlg: *mut c_void, n_id_dlg_item: i32) -> *mut c_void {
        self.record_call("GetDlgItem", HleCallDisposition::Handled);
        let h = h_dlg as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return ptr::null_mut();
        }
        let found = self
            .dialog_items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h, n_id_dlg_item))
            .copied();
        match found {
            Some(child) if self.is_known_window(child) => {
                self.set_last_error(0);
                child as usize as *mut c_void
            }
            _ => {
                self.set_last_error(ERROR_CONTROL_ID_NOT_FOUND);
                ptr::null_mut()
            }
        }
    }

    // ---- Group 4: Popup & Submenu Lifecycle ----

    /// `user32.dll!CreatePopupMenu` allocating an empty in-memory popup menu handle.
    pub fn create_popup_menu(&self) -> *mut c_void {
        self.record_call("CreatePopupMenu", HleCallDisposition::Handled);
        let handle = self.next_menu_handle.fetch_add(1, Ordering::Relaxed);
        self.menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, MenuRecord::default());
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `user32.dll!DestroyMenu` releasing `h_menu` and any attached submenus recursively.
    pub fn destroy_menu(&self, h_menu: *mut c_void) -> i32 {
        self.record_call("DestroyMenu", HleCallDisposition::Handled);
        let root = h_menu as usize;
        if root == 0 {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        }
        let mut menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !menus.contains_key(&root) {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        }
        let mut queue = VecDeque::new();
        let mut visited = BTreeSet::new();
        queue.push_back(root);
        visited.insert(root);
        while let Some(id) = queue.pop_front() {
            if let Some(record) = menus.remove(&id) {
                for item in record.items {
                    if item.h_sub_menu != 0 && visited.insert(item.h_sub_menu) {
                        queue.push_back(item.h_sub_menu);
                    }
                }
            }
        }
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetMenuItemCount` returning the item count in `h_menu` (`-1` on invalid handle).
    pub fn get_menu_item_count(&self, h_menu: *mut c_void) -> i32 {
        self.record_call("GetMenuItemCount", HleCallDisposition::Handled);
        let key = h_menu as usize;
        let menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(menu) = menus.get(&key) else {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return -1;
        };
        self.set_last_error(0);
        menu.items.len() as i32
    }

    /// `user32.dll!InsertMenuItemW` inserting a menu item at position or command ID `item`.
    ///
    /// # Safety
    /// `lpmi` must point to a readable `MENUITEMINFOW` (`72` or `80` bytes on Win64).
    pub unsafe fn insert_menu_item_w(
        &self,
        h_menu: *mut c_void,
        item: u32,
        f_by_position: i32,
        lpmi: *const MenuItemInfoW,
    ) -> i32 {
        self.record_call("InsertMenuItemW", HleCallDisposition::Handled);
        let key = h_menu as usize;
        if key == 0
            || !self
                .menus
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&key)
        {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        }
        let Some(info) = (unsafe { read_menu_item_info(lpmi) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };

        let mut rec = MenuItemRecord::default();
        if (info.f_mask & (MIIM_TYPE | MIIM_FTYPE)) != 0 {
            rec.f_type = info.f_type;
        }
        if (info.f_mask & MIIM_STATE) != 0 {
            rec.f_state = info.f_state;
        }
        if (info.f_mask & MIIM_ID) != 0 {
            rec.w_id = info.w_id;
        }
        if (info.f_mask & MIIM_SUBMENU) != 0 {
            rec.h_sub_menu = info.h_sub_menu as usize;
        }
        if (info.f_mask & MIIM_CHECKMARKS) != 0 {
            rec.hbmp_checked = info.hbmp_checked as usize;
            rec.hbmp_unchecked = info.hbmp_unchecked as usize;
        }
        if (info.f_mask & MIIM_DATA) != 0 {
            rec.dw_item_data = info.dw_item_data;
        }
        if (info.f_mask & MIIM_BITMAP) != 0 && info.cb_size >= MENU_INFO_SIZE_V5 {
            rec.hbmp_item = info.hbmp_item as usize;
        }
        let wants_string = (info.f_mask & MIIM_STRING) != 0
            || ((info.f_mask & MIIM_TYPE) != 0 && (info.f_type & MFT_NONSTRING_MASK) == 0);
        if wants_string && !info.dw_type_data.is_null() {
            let Some(text) = (unsafe { read_wstr_bounded(info.dw_type_data, 4096) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            rec.text = text;
        }

        let mut menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(menu) = menus.get_mut(&key) else {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        };
        let insert_idx = if f_by_position != 0 {
            (item as usize).min(menu.items.len())
        } else {
            menu.items
                .iter()
                .position(|entry| entry.w_id == item)
                .unwrap_or(menu.items.len())
        };
        menu.items.insert(insert_idx, rec);
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetMenuItemInfoW` reading fields and optional string payload for a menu item.
    ///
    /// # Safety
    /// `lpmii` must point to a writable `MENUITEMINFOW` (`72` or `80` bytes on Win64), and
    /// `dwTypeData` (when non-null with `cch > 0`) must be writable for `cch` `u16` units.
    pub unsafe fn get_menu_item_info_w(
        &self,
        h_menu: *mut c_void,
        item: u32,
        f_by_position: i32,
        lpmii: *mut MenuItemInfoW,
    ) -> i32 {
        self.record_call("GetMenuItemInfoW", HleCallDisposition::Handled);
        let key = h_menu as usize;
        let Some(mut info) = (unsafe { read_menu_item_info(lpmii) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(menu) = menus.get(&key) else {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        };
        let found = if f_by_position != 0 {
            menu.items.get(item as usize)
        } else {
            menu.items.iter().find(|entry| entry.w_id == item)
        };
        let Some(rec) = found else {
            self.set_last_error(ERROR_MENU_ITEM_NOT_FOUND);
            return 0;
        };

        if (info.f_mask & (MIIM_TYPE | MIIM_FTYPE)) != 0 {
            info.f_type = rec.f_type;
        }
        if (info.f_mask & MIIM_STATE) != 0 {
            info.f_state = rec.f_state;
        }
        if (info.f_mask & MIIM_ID) != 0 {
            info.w_id = rec.w_id;
        }
        if (info.f_mask & MIIM_SUBMENU) != 0 {
            info.h_sub_menu = rec.h_sub_menu as *mut c_void;
        }
        if (info.f_mask & MIIM_CHECKMARKS) != 0 {
            info.hbmp_checked = rec.hbmp_checked as *mut c_void;
            info.hbmp_unchecked = rec.hbmp_unchecked as *mut c_void;
        }
        if (info.f_mask & MIIM_DATA) != 0 {
            info.dw_item_data = rec.dw_item_data;
        }
        if (info.f_mask & MIIM_BITMAP) != 0 && info.cb_size >= MENU_INFO_SIZE_V5 {
            info.hbmp_item = rec.hbmp_item as *mut c_void;
        }
        let wants_string = (info.f_mask & MIIM_STRING) != 0
            || ((info.f_mask & MIIM_TYPE) != 0 && (rec.f_type & MFT_NONSTRING_MASK) == 0);
        if wants_string {
            let units: Vec<u16> = rec.text.encode_utf16().collect();
            if info.dw_type_data.is_null() || info.cch == 0 {
                if !info.dw_type_data.is_null() && !is_valid_guest_ptr(info.dw_type_data) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                info.cch = units.len() as u32;
            } else {
                if !is_valid_guest_ptr(info.dw_type_data) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                let copy_len = units.len().min((info.cch as usize).saturating_sub(1));
                // SAFETY: `info.cch > 0` guarantees space for `copy_len` units + NUL.
                unsafe {
                    if copy_len > 0 {
                        ptr::copy_nonoverlapping(units.as_ptr(), info.dw_type_data, copy_len);
                    }
                    *info.dw_type_data.add(copy_len) = 0;
                }
                info.cch = copy_len as u32;
            }
        }
        // SAFETY: `lpmii` was validated writable for `info.cb_size` bytes.
        unsafe { write_menu_item_info(lpmii, &info) };
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetMenuItemRect` computing the screen-space bounding rect of item `u_item`.
    ///
    /// # Safety
    /// `lprc_item` must be a valid writable `[i32; 4]` pointer.
    pub unsafe fn get_menu_item_rect(
        &self,
        h_wnd: *mut c_void,
        h_menu: *mut c_void,
        u_item: u32,
        lprc_item: *mut [i32; 4],
    ) -> i32 {
        self.record_call("GetMenuItemRect", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lprc_item) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let (base_x, base_y) = if h_wnd.is_null() {
            (0, 0)
        } else {
            let Some((wx, wy, _, _)) = self.window_origin_and_size(h_wnd as usize as u64) else {
                self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
                return 0;
            };
            (wx, wy)
        };
        let key = h_menu as usize;
        let menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(menu) = menus.get(&key) else {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        };
        let idx = u_item as usize;
        if idx >= menu.items.len() {
            self.set_last_error(ERROR_MENU_ITEM_NOT_FOUND);
            return 0;
        }
        let mut y_cur = base_y;
        for entry in menu.items.iter().take(idx) {
            y_cur = y_cur.saturating_add(menu_item_row_height(entry));
        }
        let h_px = menu_item_row_height(&menu.items[idx]);
        let rect = [
            base_x,
            y_cur,
            base_x.saturating_add(MENU_ITEM_WIDTH_PX),
            y_cur.saturating_add(h_px),
        ];
        // SAFETY: `lprc_item` is validated writable.
        unsafe { ptr::write_unaligned(lprc_item, rect) };
        self.set_last_error(0);
        1
    }

    // ---- Group 5: GDI / Paint / Icons / Clipboard / Beep ----

    /// `user32.dll!GetDCEx` acquiring a tracked screen or window device context handle.
    pub fn get_dc_ex(&self, h_wnd: *mut c_void, hrgn_clip: *mut c_void, flags: u32) -> *mut c_void {
        self.record_call("GetDCEx", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !h_wnd.is_null() && !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return ptr::null_mut();
        }
        let handle = if h == 0 && hrgn_clip.is_null() && flags == 0 {
            SCREEN_DC_HANDLE
        } else {
            self.next_dc_handle.fetch_add(1, Ordering::Relaxed)
        };
        self.dcs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                DcRecord {
                    hwnd: h,
                    hrgn_clip: hrgn_clip as usize,
                    flags,
                },
            );
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `user32.dll!GetUpdateRect` checking if `h_wnd` has a pending update region and optionally retrieving its rect.
    ///
    /// # Safety
    /// If non-null, `lp_rect` must be a valid writable `[i32; 4]` pointer.
    pub unsafe fn get_update_rect(
        &self,
        h_wnd: *mut c_void,
        lp_rect: *mut [i32; 4],
        b_erase: i32,
    ) -> i32 {
        self.record_call("GetUpdateRect", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if !lp_rect.is_null() && !is_valid_guest_ptr(lp_rect) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let explicit = self
            .dirty_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .copied();
        let runtime_dirty = active_hooks().is_some_and(|hk| (hk.is_dirty_paint)(h));
        let runtime_visible = self
            .windows()
            .and_then(|w| w.window_state(h))
            .is_some_and(|st| st.visible && st.show_cmd != SW_HIDE);

        let dirty_rect = if let Some(r) = explicit {
            if r[2] > r[0] && r[3] > r[1] {
                Some(r)
            } else {
                None
            }
        } else if runtime_dirty && (runtime_visible || active_hooks().is_some()) {
            let (_, _, w, h_px) = self.window_origin_and_size(h).unwrap_or((0, 0, 1280, 720));
            if w > 0 && h_px > 0 {
                Some([0, 0, w, h_px])
            } else {
                None
            }
        } else {
            None
        };

        if let Some(r) = dirty_rect {
            if !lp_rect.is_null() {
                // SAFETY: Validated non-null writable pointer.
                unsafe { ptr::write_unaligned(lp_rect, r) };
            }
            if b_erase != 0 {
                self.erased_hwnds
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(h);
            }
            self.set_last_error(0);
            1
        } else {
            if !lp_rect.is_null() {
                // SAFETY: Validated non-null writable pointer.
                unsafe { ptr::write_unaligned(lp_rect, [0, 0, 0, 0]) };
            }
            self.set_last_error(0);
            0
        }
    }

    /// `user32.dll!DrawTextW` measuring/drawing formatted UTF-16 text within `lprc`.
    ///
    /// # Safety
    /// `hdc` and `lprc` must be valid guest pointers, and `lpch_text` must be readable for
    /// `cch_text` elements (or NUL-terminated when `cch_text == -1`).
    pub unsafe fn draw_text_w(
        &self,
        hdc: *mut c_void,
        lpch_text: *const u16,
        cch_text: i32,
        lprc: *mut [i32; 4],
        format: u32,
    ) -> i32 {
        self.record_call("DrawTextW", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(hdc)
            || !is_valid_guest_ptr(lprc)
            || cch_text < -1
            || (cch_text != 0 && !is_valid_guest_ptr(lpch_text))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if cch_text == 0 {
            if (format & DT_CALCRECT) != 0 {
                // SAFETY: `lprc` validated writable above.
                let mut rect = unsafe { ptr::read_unaligned(lprc) };
                rect[2] = rect[0];
                rect[3] = rect[1];
                unsafe { ptr::write_unaligned(lprc, rect) };
            }
            self.set_last_error(0);
            return 0;
        }

        let text = if cch_text == -1 {
            let Some(s) = (unsafe { read_wstr_bounded(lpch_text, 65536) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            s
        } else {
            let limit = (cch_text as usize).min(65536);
            let mut units = Vec::with_capacity(limit);
            for i in 0..limit {
                // SAFETY: `lpch_text` is validated and caller guarantees `cch_text` units.
                let u = unsafe { ptr::read_unaligned(lpch_text.add(i)) };
                if u == 0 {
                    break;
                }
                units.push(u);
            }
            String::from_utf16_lossy(&units)
        };

        // SAFETY: `lprc` validated readable/writable above.
        let mut rect = unsafe { ptr::read_unaligned(lprc) };
        let avail_w = rect[2].saturating_sub(rect[0]).max(0);
        let (max_w, total_h) = measure_draw_text(&text, avail_w, format);
        self.drawn_texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(text);
        if (format & DT_CALCRECT) != 0 {
            rect[2] = rect[0].saturating_add(max_w);
            rect[3] = rect[1].saturating_add(total_h);
            // SAFETY: `lprc` validated writable above.
            unsafe { ptr::write_unaligned(lprc, rect) };
        }
        self.set_last_error(0);
        total_h
    }

    /// `user32.dll!CreateIconFromResourceEx` creating an icon or cursor handle from resource bytes.
    ///
    /// # Safety
    /// `presbits` must point to at least `dw_res_size` readable bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_icon_from_resource_ex(
        &self,
        presbits: *const u8,
        dw_res_size: u32,
        f_icon: i32,
        dw_ver: u32,
        cx_desired: i32,
        cy_desired: i32,
        flags: u32,
    ) -> *mut c_void {
        self.record_call("CreateIconFromResourceEx", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(presbits)
            || dw_res_size < 4
            || !matches!(dw_ver, 0x0003_0000 | 0x0002_0000)
            || cx_desired < 0
            || cy_desired < 0
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let len = (dw_res_size as usize).min(MAX_ICON_RES_BYTES);
        // SAFETY: Caller supplies readable resource slice of `dw_res_size` bytes.
        let raw = unsafe { std::slice::from_raw_parts(presbits, len) };
        let (hotspot_x, hotspot_y, img) = if f_icon == 0 {
            let hx = u16::from_le_bytes([raw[0], raw[1]]);
            let hy = u16::from_le_bytes([raw[2], raw[3]]);
            (hx, hy, &raw[4..])
        } else {
            (0u16, 0u16, raw)
        };
        let (parsed_w, parsed_h) = parse_icon_dimensions(img);
        let width = if cx_desired > 0 {
            cx_desired as u32
        } else {
            parsed_w.unwrap_or(32)
        };
        let height = if cy_desired > 0 {
            cy_desired as u32
        } else {
            parsed_h.unwrap_or(32)
        };

        let handle = self.next_icon_handle.fetch_add(1, Ordering::Relaxed);
        self.resource_icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                ResourceIconRecord {
                    is_icon: f_icon != 0,
                    width,
                    height,
                    hotspot_x,
                    hotspot_y,
                    flags,
                },
            );
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `user32.dll!IsClipboardFormatAvailable` checking whether `format` is present in sandboxed clipboard state.
    pub fn is_clipboard_format_available(&self, format: u32) -> i32 {
        self.record_call("IsClipboardFormatAvailable", HleCallDisposition::Handled);
        if format == 0 {
            self.set_last_error(0);
            return 0;
        }
        let present = self
            .clipboard_formats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&format);
        self.set_last_error(0);
        i32::from(present)
    }

    /// `user32.dll!MessageBeep` recording a deterministic sandboxed sound notification without host audio side effects.
    pub fn message_beep(&self, u_type: u32) -> i32 {
        self.record_call("MessageBeep", HleCallDisposition::Handled);
        self.beep_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(u_type);
        self.set_last_error(0);
        1
    }

    // ---- Group 6: Pointer & Touch Input ----

    /// `user32.dll!GetPointerType` writing the `POINTER_INPUT_TYPE` for `pointer_id`.
    ///
    /// # Safety
    /// `pointer_type` must be a valid writable `u32` pointer.
    pub unsafe fn get_pointer_type(&self, pointer_id: u32, pointer_type: *mut u32) -> i32 {
        self.record_call("GetPointerType", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(pointer_type) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if pointer_id == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let found = self
            .pointers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&pointer_id)
            .copied();
        let Some(kind) = found else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `pointer_type` validated writable.
        unsafe { ptr::write_unaligned(pointer_type, kind) };
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetPointerPenInfo` retrieving `POINTER_PEN_INFO` for an active pen pointer.
    ///
    /// # Safety
    /// `pen_info` must be a valid writable `PointerPenInfo` (`120`-byte) pointer.
    pub unsafe fn get_pointer_pen_info(
        &self,
        pointer_id: u32,
        pen_info: *mut PointerPenInfo,
    ) -> i32 {
        self.record_call("GetPointerPenInfo", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(pen_info) || pointer_id == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let found = self
            .pointer_pens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&pointer_id)
            .copied();
        let Some(info) = found else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `pen_info` validated writable for `PointerPenInfo`.
        unsafe { ptr::write_unaligned(pen_info, info.to_abi()) };
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetTouchInputInfo` copying `TOUCHINPUT` records from `h_touch_input`.
    ///
    /// # Safety
    /// `p_inputs` must be writable for at least `c_inputs` `TouchInput` structs.
    pub unsafe fn get_touch_input_info(
        &self,
        h_touch_input: *mut c_void,
        c_inputs: u32,
        p_inputs: *mut TouchInput,
        cb_size: i32,
    ) -> i32 {
        self.record_call("GetTouchInputInfo", HleCallDisposition::Handled);
        if cb_size != std::mem::size_of::<TouchInput>() as i32
            || c_inputs == 0
            || !is_valid_guest_ptr(p_inputs)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if h_touch_input.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let batches = self
            .touch_batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entries) = batches.get(&(h_touch_input as usize)) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        if (c_inputs as usize) < entries.len() {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        for (idx, &entry) in entries.iter().enumerate() {
            // SAFETY: `p_inputs` validated writable for `c_inputs >= entries.len()` elements.
            unsafe { ptr::write_unaligned(p_inputs.add(idx), entry.to_abi()) };
        }
        self.set_last_error(0);
        1
    }

    /// `user32.dll!CloseTouchInputHandle` closing and freeing a tracked `HTOUCHINPUT` handle.
    pub fn close_touch_input_handle(&self, h_touch_input: *mut c_void) -> i32 {
        self.record_call("CloseTouchInputHandle", HleCallDisposition::Handled);
        if h_touch_input.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let removed = self
            .touch_batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(h_touch_input as usize))
            .is_some();
        if removed {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

// ---- Shared Pure-Rust Helpers ----

fn menu_item_row_height(item: &MenuItemRecord) -> i32 {
    if (item.f_type & MFT_SEPARATOR) != 0 {
        MENU_SEPARATOR_HEIGHT_PX
    } else {
        MENU_ITEM_HEIGHT_PX
    }
}

unsafe fn read_menu_item_info(ptr: *const MenuItemInfoW) -> Option<MenuItemInfoW> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    // SAFETY: Validated guest pointer; read `cbSize` first to select 72-byte or 80-byte ABI struct.
    let cb_size = unsafe { ptr::read_unaligned(ptr.cast::<u32>()) };
    match cb_size {
        MENU_INFO_SIZE_V5 => Some(unsafe { ptr::read_unaligned(ptr) }),
        MENU_INFO_SIZE_V4 => {
            let v4 = unsafe { ptr::read_unaligned(ptr.cast::<MenuItemInfoW72>()) };
            Some(MenuItemInfoW {
                cb_size: v4.cb_size,
                f_mask: v4.f_mask,
                f_type: v4.f_type,
                f_state: v4.f_state,
                w_id: v4.w_id,
                h_sub_menu: v4.h_sub_menu,
                hbmp_checked: v4.hbmp_checked,
                hbmp_unchecked: v4.hbmp_unchecked,
                dw_item_data: v4.dw_item_data,
                dw_type_data: v4.dw_type_data,
                cch: v4.cch,
                hbmp_item: ptr::null_mut(),
            })
        }
        _ => None,
    }
}

unsafe fn write_menu_item_info(ptr: *mut MenuItemInfoW, info: &MenuItemInfoW) {
    if info.cb_size == MENU_INFO_SIZE_V4 {
        let v4 = MenuItemInfoW72 {
            cb_size: info.cb_size,
            f_mask: info.f_mask,
            f_type: info.f_type,
            f_state: info.f_state,
            w_id: info.w_id,
            h_sub_menu: info.h_sub_menu,
            hbmp_checked: info.hbmp_checked,
            hbmp_unchecked: info.hbmp_unchecked,
            dw_item_data: info.dw_item_data,
            dw_type_data: info.dw_type_data,
            cch: info.cch,
        };
        // SAFETY: Caller verified `cb_size == 72` and `ptr` writable.
        unsafe { ptr::write_unaligned(ptr.cast::<MenuItemInfoW72>(), v4) };
    } else {
        // SAFETY: Caller verified `cb_size == 80` and `ptr` writable.
        unsafe { ptr::write_unaligned(ptr, *info) };
    }
}

unsafe fn read_dialog_template_dims(ptr: *const c_void) -> (i16, i16, i16, i16) {
    // SAFETY: Caller verified `is_valid_guest_ptr(ptr)`.
    let magic = unsafe { ptr::read_unaligned(ptr.cast::<[u16; 2]>()) };
    if magic[0] == 1 && magic[1] == 0xFFFF {
        let ex = unsafe { ptr::read_unaligned(ptr.cast::<DlgTemplateExHeader>()) };
        (ex.x, ex.y, ex.cx, ex.cy)
    } else {
        let std_tpl = unsafe { ptr::read_unaligned(ptr.cast::<DlgTemplate>()) };
        (std_tpl.x, std_tpl.y, std_tpl.cx, std_tpl.cy)
    }
}

fn scale_dpi_coord(val: i32, num_dpi: u32, den_dpi: u32) -> i32 {
    let v = i64::from(val);
    let num = i64::from(num_dpi);
    let den = i64::from(den_dpi.max(1));
    let half = if v >= 0 { den / 2 } else { -(den / 2) };
    ((v * num + half) / den).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

fn strip_mnemonic_prefix(line: &str) -> usize {
    let mut chars = line.chars().peekable();
    let mut count = 0usize;
    while let Some(ch) = chars.next() {
        if ch == '&' {
            if chars.peek() == Some(&'&') {
                let _ = chars.next();
                count += 1;
            }
            continue;
        }
        count += 1;
    }
    count
}

fn measure_draw_text(text: &str, avail_w: i32, format: u32) -> (i32, i32) {
    if text.is_empty() {
        return (0, 0);
    }
    let no_prefix = (format & DT_NOPREFIX) != 0;
    let char_count = |s: &str| -> usize {
        if no_prefix {
            s.chars().count()
        } else {
            strip_mnemonic_prefix(s)
        }
    };

    let mut max_chars = 0usize;
    let mut line_count = 0usize;
    if (format & DT_SINGLELINE) != 0 {
        line_count = 1;
        max_chars = char_count(&text.replace(['\r', '\n'], " "));
    } else {
        let wrap_cols = if (format & DT_WORDBREAK) != 0 && avail_w > 0 {
            Some((avail_w / 8).max(1) as usize)
        } else {
            None
        };
        for raw_line in text.split('\n') {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let len = char_count(line);
            if let Some(cols) = wrap_cols {
                if len == 0 {
                    line_count += 1;
                } else {
                    let wrapped_lines = len.div_ceil(cols);
                    line_count += wrapped_lines;
                    max_chars = max_chars.max(len.min(cols));
                }
            } else {
                line_count += 1;
                max_chars = max_chars.max(len);
            }
        }
    }
    let w_px = (max_chars as i32).saturating_mul(8);
    let h_px = (line_count.max(1) as i32).saturating_mul(16);
    (w_px, h_px)
}

fn parse_icon_dimensions(img: &[u8]) -> (Option<u32>, Option<u32>) {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if img.len() >= 24 && &img[..8] == PNG_SIG {
        let w = u32::from_be_bytes([img[16], img[17], img[18], img[19]]);
        let h = u32::from_be_bytes([img[20], img[21], img[22], img[23]]);
        if w > 0 && h > 0 {
            return (Some(w), Some(h));
        }
    }
    if img.len() >= 40 {
        let bi_size = u32::from_le_bytes([img[0], img[1], img[2], img[3]]);
        if (40..=124).contains(&bi_size) {
            let w = i32::from_le_bytes([img[4], img[5], img[6], img[7]]);
            let h = i32::from_le_bytes([img[8], img[9], img[10], img[11]]);
            let abs_w = w.unsigned_abs();
            // Icon/cursor DIB headers double height to account for XOR + AND masks.
            let abs_h = (h.unsigned_abs() / 2).max(1);
            if abs_w > 0 {
                return (Some(abs_w), Some(abs_h));
            }
        }
    }
    (None, None)
}

#[derive(Clone, Copy)]
struct KeySpec {
    vk: u16,
    vsc: u8,
    extended: bool,
    unshifted: Option<u8>,
}

const KEY_SPECS: &[KeySpec] = &[
    KeySpec {
        vk: 0x1B,
        vsc: 0x01,
        extended: false,
        unshifted: Some(0x1B),
    }, // VK_ESCAPE
    KeySpec {
        vk: b'1' as u16,
        vsc: 0x02,
        extended: false,
        unshifted: Some(b'1'),
    },
    KeySpec {
        vk: b'2' as u16,
        vsc: 0x03,
        extended: false,
        unshifted: Some(b'2'),
    },
    KeySpec {
        vk: b'3' as u16,
        vsc: 0x04,
        extended: false,
        unshifted: Some(b'3'),
    },
    KeySpec {
        vk: b'4' as u16,
        vsc: 0x05,
        extended: false,
        unshifted: Some(b'4'),
    },
    KeySpec {
        vk: b'5' as u16,
        vsc: 0x06,
        extended: false,
        unshifted: Some(b'5'),
    },
    KeySpec {
        vk: b'6' as u16,
        vsc: 0x07,
        extended: false,
        unshifted: Some(b'6'),
    },
    KeySpec {
        vk: b'7' as u16,
        vsc: 0x08,
        extended: false,
        unshifted: Some(b'7'),
    },
    KeySpec {
        vk: b'8' as u16,
        vsc: 0x09,
        extended: false,
        unshifted: Some(b'8'),
    },
    KeySpec {
        vk: b'9' as u16,
        vsc: 0x0A,
        extended: false,
        unshifted: Some(b'9'),
    },
    KeySpec {
        vk: b'0' as u16,
        vsc: 0x0B,
        extended: false,
        unshifted: Some(b'0'),
    },
    KeySpec {
        vk: 0xBD,
        vsc: 0x0C,
        extended: false,
        unshifted: Some(b'-'),
    }, // VK_OEM_MINUS
    KeySpec {
        vk: 0xBB,
        vsc: 0x0D,
        extended: false,
        unshifted: Some(b'='),
    }, // VK_OEM_PLUS
    KeySpec {
        vk: 0x08,
        vsc: 0x0E,
        extended: false,
        unshifted: Some(0x08),
    }, // VK_BACK
    KeySpec {
        vk: 0x09,
        vsc: 0x0F,
        extended: false,
        unshifted: Some(b'\t'),
    }, // VK_TAB
    KeySpec {
        vk: b'Q' as u16,
        vsc: 0x10,
        extended: false,
        unshifted: Some(b'Q'),
    },
    KeySpec {
        vk: b'W' as u16,
        vsc: 0x11,
        extended: false,
        unshifted: Some(b'W'),
    },
    KeySpec {
        vk: b'E' as u16,
        vsc: 0x12,
        extended: false,
        unshifted: Some(b'E'),
    },
    KeySpec {
        vk: b'R' as u16,
        vsc: 0x13,
        extended: false,
        unshifted: Some(b'R'),
    },
    KeySpec {
        vk: b'T' as u16,
        vsc: 0x14,
        extended: false,
        unshifted: Some(b'T'),
    },
    KeySpec {
        vk: b'Y' as u16,
        vsc: 0x15,
        extended: false,
        unshifted: Some(b'Y'),
    },
    KeySpec {
        vk: b'U' as u16,
        vsc: 0x16,
        extended: false,
        unshifted: Some(b'U'),
    },
    KeySpec {
        vk: b'I' as u16,
        vsc: 0x17,
        extended: false,
        unshifted: Some(b'I'),
    },
    KeySpec {
        vk: b'O' as u16,
        vsc: 0x18,
        extended: false,
        unshifted: Some(b'O'),
    },
    KeySpec {
        vk: b'P' as u16,
        vsc: 0x19,
        extended: false,
        unshifted: Some(b'P'),
    },
    KeySpec {
        vk: 0xDB,
        vsc: 0x1A,
        extended: false,
        unshifted: Some(b'['),
    }, // VK_OEM_4
    KeySpec {
        vk: 0xDD,
        vsc: 0x1B,
        extended: false,
        unshifted: Some(b']'),
    }, // VK_OEM_6
    KeySpec {
        vk: 0x0D,
        vsc: 0x1C,
        extended: false,
        unshifted: Some(b'\r'),
    }, // VK_RETURN
    KeySpec {
        vk: 0xA2,
        vsc: 0x1D,
        extended: false,
        unshifted: None,
    }, // VK_LCONTROL
    KeySpec {
        vk: 0xA3,
        vsc: 0x1D,
        extended: true,
        unshifted: None,
    }, // VK_RCONTROL
    KeySpec {
        vk: b'A' as u16,
        vsc: 0x1E,
        extended: false,
        unshifted: Some(b'A'),
    },
    KeySpec {
        vk: b'S' as u16,
        vsc: 0x1F,
        extended: false,
        unshifted: Some(b'S'),
    },
    KeySpec {
        vk: b'D' as u16,
        vsc: 0x20,
        extended: false,
        unshifted: Some(b'D'),
    },
    KeySpec {
        vk: b'F' as u16,
        vsc: 0x21,
        extended: false,
        unshifted: Some(b'F'),
    },
    KeySpec {
        vk: b'G' as u16,
        vsc: 0x22,
        extended: false,
        unshifted: Some(b'G'),
    },
    KeySpec {
        vk: b'H' as u16,
        vsc: 0x23,
        extended: false,
        unshifted: Some(b'H'),
    },
    KeySpec {
        vk: b'J' as u16,
        vsc: 0x24,
        extended: false,
        unshifted: Some(b'J'),
    },
    KeySpec {
        vk: b'K' as u16,
        vsc: 0x25,
        extended: false,
        unshifted: Some(b'K'),
    },
    KeySpec {
        vk: b'L' as u16,
        vsc: 0x26,
        extended: false,
        unshifted: Some(b'L'),
    },
    KeySpec {
        vk: 0xBA,
        vsc: 0x27,
        extended: false,
        unshifted: Some(b';'),
    }, // VK_OEM_1
    KeySpec {
        vk: 0xDE,
        vsc: 0x28,
        extended: false,
        unshifted: Some(b'\''),
    }, // VK_OEM_7
    KeySpec {
        vk: 0xC0,
        vsc: 0x29,
        extended: false,
        unshifted: Some(b'`'),
    }, // VK_OEM_3
    KeySpec {
        vk: 0xA0,
        vsc: 0x2A,
        extended: false,
        unshifted: None,
    }, // VK_LSHIFT
    KeySpec {
        vk: 0xDC,
        vsc: 0x2B,
        extended: false,
        unshifted: Some(b'\\'),
    }, // VK_OEM_5
    KeySpec {
        vk: b'Z' as u16,
        vsc: 0x2C,
        extended: false,
        unshifted: Some(b'Z'),
    },
    KeySpec {
        vk: b'X' as u16,
        vsc: 0x2D,
        extended: false,
        unshifted: Some(b'X'),
    },
    KeySpec {
        vk: b'C' as u16,
        vsc: 0x2E,
        extended: false,
        unshifted: Some(b'C'),
    },
    KeySpec {
        vk: b'V' as u16,
        vsc: 0x2F,
        extended: false,
        unshifted: Some(b'V'),
    },
    KeySpec {
        vk: b'B' as u16,
        vsc: 0x30,
        extended: false,
        unshifted: Some(b'B'),
    },
    KeySpec {
        vk: b'N' as u16,
        vsc: 0x31,
        extended: false,
        unshifted: Some(b'N'),
    },
    KeySpec {
        vk: b'M' as u16,
        vsc: 0x32,
        extended: false,
        unshifted: Some(b'M'),
    },
    KeySpec {
        vk: 0xBC,
        vsc: 0x33,
        extended: false,
        unshifted: Some(b','),
    }, // VK_OEM_COMMA
    KeySpec {
        vk: 0xBE,
        vsc: 0x34,
        extended: false,
        unshifted: Some(b'.'),
    }, // VK_OEM_PERIOD
    KeySpec {
        vk: 0xBF,
        vsc: 0x35,
        extended: false,
        unshifted: Some(b'/'),
    }, // VK_OEM_2
    KeySpec {
        vk: 0x6F,
        vsc: 0x35,
        extended: true,
        unshifted: Some(b'/'),
    }, // VK_DIVIDE
    KeySpec {
        vk: 0xA1,
        vsc: 0x36,
        extended: false,
        unshifted: None,
    }, // VK_RSHIFT
    KeySpec {
        vk: 0x6A,
        vsc: 0x37,
        extended: false,
        unshifted: Some(b'*'),
    }, // VK_MULTIPLY
    KeySpec {
        vk: 0x2C,
        vsc: 0x37,
        extended: true,
        unshifted: None,
    }, // VK_SNAPSHOT
    KeySpec {
        vk: 0xA4,
        vsc: 0x38,
        extended: false,
        unshifted: None,
    }, // VK_LMENU
    KeySpec {
        vk: 0xA5,
        vsc: 0x38,
        extended: true,
        unshifted: None,
    }, // VK_RMENU
    KeySpec {
        vk: 0x20,
        vsc: 0x39,
        extended: false,
        unshifted: Some(b' '),
    }, // VK_SPACE
    KeySpec {
        vk: 0x14,
        vsc: 0x3A,
        extended: false,
        unshifted: None,
    }, // VK_CAPITAL
    KeySpec {
        vk: 0x70,
        vsc: 0x3B,
        extended: false,
        unshifted: None,
    }, // VK_F1
    KeySpec {
        vk: 0x71,
        vsc: 0x3C,
        extended: false,
        unshifted: None,
    }, // VK_F2
    KeySpec {
        vk: 0x72,
        vsc: 0x3D,
        extended: false,
        unshifted: None,
    }, // VK_F3
    KeySpec {
        vk: 0x73,
        vsc: 0x3E,
        extended: false,
        unshifted: None,
    }, // VK_F4
    KeySpec {
        vk: 0x74,
        vsc: 0x3F,
        extended: false,
        unshifted: None,
    }, // VK_F5
    KeySpec {
        vk: 0x75,
        vsc: 0x40,
        extended: false,
        unshifted: None,
    }, // VK_F6
    KeySpec {
        vk: 0x76,
        vsc: 0x41,
        extended: false,
        unshifted: None,
    }, // VK_F7
    KeySpec {
        vk: 0x77,
        vsc: 0x42,
        extended: false,
        unshifted: None,
    }, // VK_F8
    KeySpec {
        vk: 0x78,
        vsc: 0x43,
        extended: false,
        unshifted: None,
    }, // VK_F9
    KeySpec {
        vk: 0x79,
        vsc: 0x44,
        extended: false,
        unshifted: None,
    }, // VK_F10
    KeySpec {
        vk: 0x13,
        vsc: 0x45,
        extended: false,
        unshifted: None,
    }, // VK_PAUSE
    KeySpec {
        vk: 0x90,
        vsc: 0x45,
        extended: true,
        unshifted: None,
    }, // VK_NUMLOCK
    KeySpec {
        vk: 0x91,
        vsc: 0x46,
        extended: false,
        unshifted: None,
    }, // VK_SCROLL
    KeySpec {
        vk: 0x67,
        vsc: 0x47,
        extended: false,
        unshifted: Some(b'7'),
    }, // VK_NUMPAD7
    KeySpec {
        vk: 0x24,
        vsc: 0x47,
        extended: true,
        unshifted: None,
    }, // VK_HOME
    KeySpec {
        vk: 0x68,
        vsc: 0x48,
        extended: false,
        unshifted: Some(b'8'),
    }, // VK_NUMPAD8
    KeySpec {
        vk: 0x26,
        vsc: 0x48,
        extended: true,
        unshifted: None,
    }, // VK_UP
    KeySpec {
        vk: 0x69,
        vsc: 0x49,
        extended: false,
        unshifted: Some(b'9'),
    }, // VK_NUMPAD9
    KeySpec {
        vk: 0x21,
        vsc: 0x49,
        extended: true,
        unshifted: None,
    }, // VK_PRIOR
    KeySpec {
        vk: 0x6D,
        vsc: 0x4A,
        extended: false,
        unshifted: Some(b'-'),
    }, // VK_SUBTRACT
    KeySpec {
        vk: 0x64,
        vsc: 0x4B,
        extended: false,
        unshifted: Some(b'4'),
    }, // VK_NUMPAD4
    KeySpec {
        vk: 0x25,
        vsc: 0x4B,
        extended: true,
        unshifted: None,
    }, // VK_LEFT
    KeySpec {
        vk: 0x65,
        vsc: 0x4C,
        extended: false,
        unshifted: Some(b'5'),
    }, // VK_NUMPAD5
    KeySpec {
        vk: 0x66,
        vsc: 0x4D,
        extended: false,
        unshifted: Some(b'6'),
    }, // VK_NUMPAD6
    KeySpec {
        vk: 0x27,
        vsc: 0x4D,
        extended: true,
        unshifted: None,
    }, // VK_RIGHT
    KeySpec {
        vk: 0x6B,
        vsc: 0x4E,
        extended: false,
        unshifted: Some(b'+'),
    }, // VK_ADD
    KeySpec {
        vk: 0x61,
        vsc: 0x4F,
        extended: false,
        unshifted: Some(b'1'),
    }, // VK_NUMPAD1
    KeySpec {
        vk: 0x23,
        vsc: 0x4F,
        extended: true,
        unshifted: None,
    }, // VK_END
    KeySpec {
        vk: 0x62,
        vsc: 0x50,
        extended: false,
        unshifted: Some(b'2'),
    }, // VK_NUMPAD2
    KeySpec {
        vk: 0x28,
        vsc: 0x50,
        extended: true,
        unshifted: None,
    }, // VK_DOWN
    KeySpec {
        vk: 0x63,
        vsc: 0x51,
        extended: false,
        unshifted: Some(b'3'),
    }, // VK_NUMPAD3
    KeySpec {
        vk: 0x22,
        vsc: 0x51,
        extended: true,
        unshifted: None,
    }, // VK_NEXT
    KeySpec {
        vk: 0x60,
        vsc: 0x52,
        extended: false,
        unshifted: Some(b'0'),
    }, // VK_NUMPAD0
    KeySpec {
        vk: 0x2D,
        vsc: 0x52,
        extended: true,
        unshifted: None,
    }, // VK_INSERT
    KeySpec {
        vk: 0x6E,
        vsc: 0x53,
        extended: false,
        unshifted: Some(b'.'),
    }, // VK_DECIMAL
    KeySpec {
        vk: 0x2E,
        vsc: 0x53,
        extended: true,
        unshifted: None,
    }, // VK_DELETE
    KeySpec {
        vk: 0xE2,
        vsc: 0x56,
        extended: false,
        unshifted: Some(b'\\'),
    }, // VK_OEM_102
    KeySpec {
        vk: 0x7A,
        vsc: 0x57,
        extended: false,
        unshifted: None,
    }, // VK_F11
    KeySpec {
        vk: 0x7B,
        vsc: 0x58,
        extended: false,
        unshifted: None,
    }, // VK_F12
    KeySpec {
        vk: 0x5B,
        vsc: 0x5B,
        extended: true,
        unshifted: None,
    }, // VK_LWIN
    KeySpec {
        vk: 0x5C,
        vsc: 0x5C,
        extended: true,
        unshifted: None,
    }, // VK_RWIN
    KeySpec {
        vk: 0x5D,
        vsc: 0x5D,
        extended: true,
        unshifted: None,
    }, // VK_APPS
];

fn normalize_generic_vk(vk: u16) -> u16 {
    match vk {
        0xA0 | 0xA1 => 0x10, // VK_LSHIFT | VK_RSHIFT -> VK_SHIFT
        0xA2 | 0xA3 => 0x11, // VK_LCONTROL | VK_RCONTROL -> VK_CONTROL
        0xA4 | 0xA5 => 0x12, // VK_LMENU | VK_RMENU -> VK_MENU
        other => other,
    }
}

fn adjust_vk_for_hkl(vk: u16, hkl: usize) -> u16 {
    let lang = hkl & 0xFFFF;
    if lang == 0x0407 {
        return match vk {
            0x59 => b'Z' as u16, // Y <-> Z on QWERTZ
            0x5A => b'Y' as u16,
            other => other,
        };
    }
    vk
}

fn find_key_by_vk(vk: u16, hkl: usize) -> Option<&'static KeySpec> {
    let layout_vk = adjust_vk_for_hkl(vk, hkl);
    let resolved = match layout_vk {
        0x10 => 0xA0, // VK_SHIFT -> VK_LSHIFT
        0x11 => 0xA2, // VK_CONTROL -> VK_LCONTROL
        0x12 => 0xA4, // VK_MENU -> VK_LMENU
        other => other,
    };
    KEY_SPECS.iter().find(|k| k.vk == resolved)
}

fn map_virtual_key_ansi_for_hkl(u_code: u32, u_map_type: u32, hkl: usize) -> u32 {
    match u_map_type {
        MAPVK_VK_TO_VSC => {
            let Ok(vk) = u16::try_from(u_code) else {
                return 0;
            };
            find_key_by_vk(vk, hkl).map_or(0, |k| u32::from(k.vsc))
        }
        MAPVK_VK_TO_VSC_EX => {
            let Ok(vk) = u16::try_from(u_code) else {
                return 0;
            };
            find_key_by_vk(vk, hkl).map_or(0, |k| {
                let prefix = if k.extended { 0xE000u32 } else { 0 };
                prefix | u32::from(k.vsc)
            })
        }
        MAPVK_VSC_TO_VK => {
            let vsc = (u_code & 0xFF) as u8;
            let ext = (u_code & 0xFF00) == 0xE000;
            KEY_SPECS
                .iter()
                .find(|k| k.vsc == vsc && k.extended == ext)
                .or_else(|| KEY_SPECS.iter().find(|k| k.vsc == vsc && !k.extended))
                .map_or(0, |k| {
                    u32::from(adjust_vk_for_hkl(normalize_generic_vk(k.vk), hkl))
                })
        }
        MAPVK_VSC_TO_VK_EX => {
            let vsc = (u_code & 0xFF) as u8;
            let ext = (u_code & 0xFF00) == 0xE000;
            KEY_SPECS
                .iter()
                .find(|k| k.vsc == vsc && k.extended == ext)
                .map_or(0, |k| u32::from(adjust_vk_for_hkl(k.vk, hkl)))
        }
        MAPVK_VK_TO_CHAR => {
            let Ok(vk) = u16::try_from(u_code) else {
                return 0;
            };
            KEY_SPECS
                .iter()
                .find(|k| k.vk == vk)
                .and_then(|k| k.unshifted)
                .map_or(0, u32::from)
        }
        _ => 0,
    }
}

// ---- Win64 ABI Exports (`user32.dll`) ----

win64_abi_fn!(hle_activate_keyboard_layout(hkl: *mut c_void, flags: u32) -> *mut c_void {
    default_os_ext()
        .godot_user32_final_a_m
        .activate_keyboard_layout(hkl, flags)
});

win64_abi_fn!(hle_allow_set_foreground_window(dw_process_id: u32) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .allow_set_foreground_window(dw_process_id)
});

win64_abi_fn!(hle_attach_thread_input(id_attach: u32, id_attach_to: u32, f_attach: i32) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .attach_thread_input(id_attach, id_attach_to, f_attach)
});

win64_abi_fn!(hle_call_next_hook_ex(
    hhk: *mut c_void,
    n_code: i32,
    w_param: usize,
    l_param: isize,
) -> isize {
    default_os_ext()
        .godot_user32_final_a_m
        .call_next_hook_ex(hhk, n_code, w_param, l_param)
});

win64_abi_fn!(hle_close_touch_input_handle(h_touch_input: *mut c_void) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .close_touch_input_handle(h_touch_input)
});

win64_abi_fn!(hle_create_icon_from_resource_ex(
    presbits: *const u8,
    dw_res_size: u32,
    f_icon: i32,
    dw_ver: u32,
    cx_desired: i32,
    cy_desired: i32,
    flags: u32,
) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .create_icon_from_resource_ex(
                presbits,
                dw_res_size,
                f_icon,
                dw_ver,
                cx_desired,
                cy_desired,
                flags,
            )
    }
});

win64_abi_fn!(hle_create_popup_menu() -> *mut c_void {
    default_os_ext()
        .godot_user32_final_a_m
        .create_popup_menu()
});

win64_abi_fn!(hle_destroy_menu(h_menu: *mut c_void) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .destroy_menu(h_menu)
});

win64_abi_fn!(hle_dialog_box_indirect_param_w(
    h_instance: *mut c_void,
    h_dialog_template: *const c_void,
    h_wnd_parent: *mut c_void,
    lp_dialog_func: usize,
    dw_init_param: isize,
) -> isize {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .dialog_box_indirect_param_w(
                h_instance,
                h_dialog_template,
                h_wnd_parent,
                lp_dialog_func,
                dw_init_param,
            )
    }
});

win64_abi_fn!(hle_draw_text_w(
    hdc: *mut c_void,
    lpch_text: *const u16,
    cch_text: i32,
    lprc: *mut [i32; 4],
    format: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .draw_text_w(hdc, lpch_text, cch_text, lprc, format)
    }
});

win64_abi_fn!(hle_end_dialog(h_dlg: *mut c_void, n_result: isize) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .end_dialog(h_dlg, n_result)
});

win64_abi_fn!(hle_enum_child_windows(
    h_wnd_parent: *mut c_void,
    lp_enum_func: usize,
    l_param: isize,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .enum_child_windows(h_wnd_parent, lp_enum_func, l_param)
    }
});

win64_abi_fn!(hle_enum_windows(lp_enum_func: usize, l_param: isize) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .enum_windows(lp_enum_func, l_param)
    }
});

win64_abi_fn!(hle_get_dc_ex(
    h_wnd: *mut c_void,
    hrgn_clip: *mut c_void,
    flags: u32,
) -> *mut c_void {
    default_os_ext()
        .godot_user32_final_a_m
        .get_dc_ex(h_wnd, hrgn_clip, flags)
});

win64_abi_fn!(hle_get_dlg_item(h_dlg: *mut c_void, n_id_dlg_item: i32) -> *mut c_void {
    default_os_ext()
        .godot_user32_final_a_m
        .get_dlg_item(h_dlg, n_id_dlg_item)
});

win64_abi_fn!(hle_get_keyboard_layout(id_thread: u32) -> *mut c_void {
    default_os_ext()
        .godot_user32_final_a_m
        .get_keyboard_layout(id_thread)
});

win64_abi_fn!(hle_get_keyboard_layout_list(n_buff: i32, lp_list: *mut *mut c_void) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_keyboard_layout_list(n_buff, lp_list)
    }
});

win64_abi_fn!(hle_get_menu_item_count(h_menu: *mut c_void) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .get_menu_item_count(h_menu)
});

win64_abi_fn!(hle_get_menu_item_info_w(
    h_menu: *mut c_void,
    item: u32,
    f_by_position: i32,
    lpmii: *mut MenuItemInfoW,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_menu_item_info_w(h_menu, item, f_by_position, lpmii)
    }
});

win64_abi_fn!(hle_get_menu_item_rect(
    h_wnd: *mut c_void,
    h_menu: *mut c_void,
    u_item: u32,
    lprc_item: *mut [i32; 4],
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_menu_item_rect(h_wnd, h_menu, u_item, lprc_item)
    }
});

win64_abi_fn!(hle_get_pointer_pen_info(
    pointer_id: u32,
    pen_info: *mut PointerPenInfo,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_pointer_pen_info(pointer_id, pen_info)
    }
});

win64_abi_fn!(hle_get_pointer_type(pointer_id: u32, pointer_type: *mut u32) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_pointer_type(pointer_id, pointer_type)
    }
});

win64_abi_fn!(hle_get_touch_input_info(
    h_touch_input: *mut c_void,
    c_inputs: u32,
    p_inputs: *mut TouchInput,
    cb_size: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_touch_input_info(h_touch_input, c_inputs, p_inputs, cb_size)
    }
});

win64_abi_fn!(hle_get_update_rect(
    h_wnd: *mut c_void,
    lp_rect: *mut [i32; 4],
    b_erase: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .get_update_rect(h_wnd, lp_rect, b_erase)
    }
});

win64_abi_fn!(hle_insert_menu_item_w(
    h_menu: *mut c_void,
    item: u32,
    f_by_position: i32,
    lpmi: *const MenuItemInfoW,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .insert_menu_item_w(h_menu, item, f_by_position, lpmi)
    }
});

win64_abi_fn!(hle_is_clipboard_format_available(format: u32) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .is_clipboard_format_available(format)
});

win64_abi_fn!(hle_logical_to_physical_point_for_per_monitor_dpi(
    h_wnd: *mut c_void,
    lp_point: *mut [i32; 2],
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_a_m
            .logical_to_physical_point_for_per_monitor_dpi(h_wnd, lp_point)
    }
});

win64_abi_fn!(hle_map_virtual_key_a(u_code: u32, u_map_type: u32) -> u32 {
    default_os_ext()
        .godot_user32_final_a_m
        .map_virtual_key_a(u_code, u_map_type)
});

win64_abi_fn!(hle_map_virtual_key_ex_a(
    u_code: u32,
    u_map_type: u32,
    dwhkl: *mut c_void,
) -> u32 {
    default_os_ext()
        .godot_user32_final_a_m
        .map_virtual_key_ex_a(u_code, u_map_type, dwhkl)
});

win64_abi_fn!(hle_message_beep(u_type: u32) -> i32 {
    default_os_ext()
        .godot_user32_final_a_m
        .message_beep(u_type)
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    if dll != USER32_DLL {
        return None;
    }
    let addr: usize = match sym {
        "ActivateKeyboardLayout" => hle_activate_keyboard_layout as *const () as usize,
        "AllowSetForegroundWindow" => hle_allow_set_foreground_window as *const () as usize,
        "AttachThreadInput" => hle_attach_thread_input as *const () as usize,
        "CallNextHookEx" => hle_call_next_hook_ex as *const () as usize,
        "CloseTouchInputHandle" => hle_close_touch_input_handle as *const () as usize,
        "CreateIconFromResourceEx" => hle_create_icon_from_resource_ex as *const () as usize,
        "CreatePopupMenu" => hle_create_popup_menu as *const () as usize,
        "DestroyMenu" => hle_destroy_menu as *const () as usize,
        "DialogBoxIndirectParamW" => hle_dialog_box_indirect_param_w as *const () as usize,
        "DrawTextW" => hle_draw_text_w as *const () as usize,
        "EndDialog" => hle_end_dialog as *const () as usize,
        "EnumChildWindows" => hle_enum_child_windows as *const () as usize,
        "EnumWindows" => hle_enum_windows as *const () as usize,
        "GetDCEx" => hle_get_dc_ex as *const () as usize,
        "GetDlgItem" => hle_get_dlg_item as *const () as usize,
        "GetKeyboardLayout" => hle_get_keyboard_layout as *const () as usize,
        "GetKeyboardLayoutList" => hle_get_keyboard_layout_list as *const () as usize,
        "GetMenuItemCount" => hle_get_menu_item_count as *const () as usize,
        "GetMenuItemInfoW" => hle_get_menu_item_info_w as *const () as usize,
        "GetMenuItemRect" => hle_get_menu_item_rect as *const () as usize,
        "GetPointerPenInfo" => hle_get_pointer_pen_info as *const () as usize,
        "GetPointerType" => hle_get_pointer_type as *const () as usize,
        "GetTouchInputInfo" => hle_get_touch_input_info as *const () as usize,
        "GetUpdateRect" => hle_get_update_rect as *const () as usize,
        "InsertMenuItemW" => hle_insert_menu_item_w as *const () as usize,
        "IsClipboardFormatAvailable" => hle_is_clipboard_format_available as *const () as usize,
        "LogicalToPhysicalPointForPerMonitorDPI" => {
            hle_logical_to_physical_point_for_per_monitor_dpi as *const () as usize
        }
        "MapVirtualKeyA" => hle_map_virtual_key_a as *const () as usize,
        "MapVirtualKeyExA" => hle_map_virtual_key_ex_a as *const () as usize,
        "MessageBeep" => hle_message_beep as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use crate::window::{CreateWindowDesc, SW_HIDE, SW_SHOW};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;

    static ABI_TEST_LOCK: Mutex<()> = Mutex::new(());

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

    fn read_wide_z_fixed(units: &[u16]) -> String {
        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        String::from_utf16_lossy(&units[..end])
    }

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-godot-user32-final-a-m",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn all_30_user32_a_m_symbols_classify_and_resolve_cleanly() {
        const SYMS: [&str; 30] = [
            "ActivateKeyboardLayout",
            "AllowSetForegroundWindow",
            "AttachThreadInput",
            "CallNextHookEx",
            "CloseTouchInputHandle",
            "CreateIconFromResourceEx",
            "CreatePopupMenu",
            "DestroyMenu",
            "DialogBoxIndirectParamW",
            "DrawTextW",
            "EndDialog",
            "EnumChildWindows",
            "EnumWindows",
            "GetDCEx",
            "GetDlgItem",
            "GetKeyboardLayout",
            "GetKeyboardLayoutList",
            "GetMenuItemCount",
            "GetMenuItemInfoW",
            "GetMenuItemRect",
            "GetPointerPenInfo",
            "GetPointerType",
            "GetTouchInputInfo",
            "GetUpdateRect",
            "InsertMenuItemW",
            "IsClipboardFormatAvailable",
            "LogicalToPhysicalPointForPerMonitorDPI",
            "MapVirtualKeyA",
            "MapVirtualKeyExA",
            "MessageBeep",
        ];

        for sym in SYMS {
            let imp = ImportSymbol::ByName {
                name: sym.to_owned(),
                hint: 0,
            };
            assert_eq!(
                classify_import("user32.dll", &imp),
                ImportResolution::HleImplemented,
                "expected HleImplemented for user32.dll!{sym}"
            );
            assert!(
                lookup_win64_os_export("user32.dll", sym).is_some(),
                "expected non-None lookup_win64_os_export for user32.dll!{sym}"
            );
            assert!(
                lookup_win64_os_export("USER32.dll", sym).is_some(),
                "expected case-insensitive DLL lookup for USER32.dll!{sym}"
            );
        }
        assert_eq!(lookup_export("kernel32.dll", "CreatePopupMenu"), None);
        assert_eq!(lookup_export("user32.dll", "NonExistentUser32Api"), None);
    }

    #[test]
    fn keyboard_layout_and_map_virtual_key_ansi_and_ex_work() {
        let state = GodotUser32FinalAMState::new();
        let rec = Arc::new(test_recorder());
        state.attach_recorder(Arc::clone(&rec));

        assert_eq!(state.get_keyboard_layout(0) as usize, DEFAULT_HKL);
        let mut count_only = unsafe { state.get_keyboard_layout_list(0, ptr::null_mut()) };
        assert_eq!(count_only, 1);

        state.register_keyboard_layout(GERMAN_HKL);
        count_only = unsafe { state.get_keyboard_layout_list(0, ptr::null_mut()) };
        assert_eq!(count_only, 2);

        let mut list = [ptr::null_mut::<c_void>(); 4];
        let copied = unsafe { state.get_keyboard_layout_list(4, list.as_mut_ptr()) };
        assert_eq!(copied, 2);
        assert_eq!(list[0] as usize, DEFAULT_HKL);
        assert_eq!(list[1] as usize, GERMAN_HKL);

        assert_eq!(
            unsafe { state.get_keyboard_layout_list(-1, ptr::null_mut()) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            unsafe { state.get_keyboard_layout_list(2, ptr::null_mut()) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

        // Switch via HKL_NEXT and explicit KLF_REORDER + KLF_SETFORPROCESS.
        let prev = state.activate_keyboard_layout(HKL_NEXT as *mut c_void, 0);
        assert_eq!(prev as usize, DEFAULT_HKL);
        assert_eq!(state.get_keyboard_layout(0) as usize, GERMAN_HKL);

        let prev2 = state
            .activate_keyboard_layout(DEFAULT_HKL as *mut c_void, KLF_REORDER | KLF_SETFORPROCESS);
        assert_eq!(prev2 as usize, GERMAN_HKL);
        assert_eq!(state.get_keyboard_layout(0) as usize, DEFAULT_HKL);

        // Reject invalid flags and unknown HKL.
        assert!(state
            .activate_keyboard_layout(DEFAULT_HKL as *mut c_void, 0x0000_2000)
            .is_null());
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert!(state
            .activate_keyboard_layout(0x0411_0411usize as *mut c_void, 0)
            .is_null());
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

        // MapVirtualKeyA / MapVirtualKeyExA checks.
        assert_eq!(state.map_virtual_key_a(b'A' as u32, MAPVK_VK_TO_VSC), 0x1E);
        assert_eq!(state.map_virtual_key_a(0x1E, MAPVK_VSC_TO_VK), b'A' as u32);
        assert_eq!(
            state.map_virtual_key_a(b'A' as u32, MAPVK_VK_TO_CHAR),
            b'A' as u32
        );
        assert_eq!(state.map_virtual_key_a(0xE048, MAPVK_VSC_TO_VK_EX), 0x26);
        assert_eq!(state.map_virtual_key_a(0x26, MAPVK_VK_TO_VSC_EX), 0xE048);
        // Layout-aware German QWERTZ swaps Y and Z.
        assert_eq!(
            state.map_virtual_key_ex_a(b'Y' as u32, MAPVK_VK_TO_VSC, GERMAN_HKL as *mut c_void),
            0x2C
        );
        assert_eq!(
            state.map_virtual_key_ex_a(b'Y' as u32, MAPVK_VK_TO_VSC, ptr::null_mut()),
            0x15
        );
        // Invalid HKL returns 0 and ERROR_INVALID_PARAMETER.
        assert_eq!(
            state.map_virtual_key_ex_a(
                b'A' as u32,
                MAPVK_VK_TO_VSC,
                0xDEAD_BEEFusize as *mut c_void
            ),
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn popup_menu_insert_query_rect_and_recursive_destroy_work() {
        let state = GodotUser32FinalAMState::new();
        let rec = Arc::new(test_recorder());
        state.attach_recorder(Arc::clone(&rec));

        let parent_hwnd = 0x5100_0001u64;
        state.register_standalone_window(
            parent_hwnd,
            StandaloneWindowMeta {
                x: 100,
                y: 200,
                width: 800,
                height: 600,
                ..StandaloneWindowMeta::default()
            },
        );

        let root_menu = state.create_popup_menu();
        let sub_menu = state.create_popup_menu();
        assert!(!root_menu.is_null());
        assert!(!sub_menu.is_null());
        assert_eq!(state.active_menu_count(), 2);
        assert_eq!(state.get_menu_item_count(root_menu), 0);

        let mut label1 = wide_z("&Open File");
        let mii1 = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_ID | MIIM_STRING | MIIM_DATA | MIIM_STATE,
            f_state: 0x0003,
            w_id: 101,
            dw_item_data: 0xBEEF,
            dw_type_data: label1.as_mut_ptr(),
            cch: 10,
            ..MenuItemInfoW::default()
        };
        assert_eq!(
            unsafe { state.insert_menu_item_w(root_menu, 0, 1, &mii1) },
            1
        );

        let sep = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_FTYPE,
            f_type: MFT_SEPARATOR,
            ..MenuItemInfoW::default()
        };
        assert_eq!(
            unsafe { state.insert_menu_item_w(root_menu, 1, 1, &sep) },
            1
        );

        let mut label2 = wide_z("Recent");
        let sub_item = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_ID | MIIM_STRING | MIIM_SUBMENU,
            w_id: 102,
            h_sub_menu: sub_menu,
            dw_type_data: label2.as_mut_ptr(),
            cch: 6,
            ..MenuItemInfoW::default()
        };
        assert_eq!(
            unsafe { state.insert_menu_item_w(root_menu, 2, 1, &sub_item) },
            1
        );
        assert_eq!(state.get_menu_item_count(root_menu), 3);

        // Two-step string length query + copy by command ID.
        let mut q_len = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_STRING | MIIM_DATA | MIIM_ID,
            ..MenuItemInfoW::default()
        };
        assert_eq!(
            unsafe { state.get_menu_item_info_w(root_menu, 101, 0, &mut q_len) },
            1
        );
        assert_eq!(q_len.cch, 10);
        assert_eq!(q_len.dw_item_data, 0xBEEF);

        let mut out_buf = [0u16; 32];
        let mut q_str = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_STRING | MIIM_SUBMENU,
            dw_type_data: out_buf.as_mut_ptr(),
            cch: out_buf.len() as u32,
            ..MenuItemInfoW::default()
        };
        assert_eq!(
            unsafe { state.get_menu_item_info_w(root_menu, 2, 1, &mut q_str) },
            1
        );
        assert_eq!(read_wide_z_fixed(&out_buf), "Recent");
        assert_eq!(q_str.h_sub_menu, sub_menu);

        // Legacy 72-byte MENUITEMINFOW support.
        let mut v4_buf = [0u8; 72];
        v4_buf[0..4].copy_from_slice(&MENU_INFO_SIZE_V4.to_le_bytes());
        v4_buf[4..8].copy_from_slice(&(MIIM_ID | MIIM_STATE).to_le_bytes());
        assert_eq!(
            unsafe {
                state.get_menu_item_info_w(
                    root_menu,
                    0,
                    1,
                    v4_buf.as_mut_ptr().cast::<MenuItemInfoW>(),
                )
            },
            1
        );
        let read_id = u32::from_le_bytes(v4_buf[16..20].try_into().unwrap());
        assert_eq!(read_id, 101);

        // Menu item rects account for separator height (22px + 8px = 30px offset for index 2).
        let mut rc = [0i32; 4];
        assert_eq!(
            unsafe { state.get_menu_item_rect(parent_hwnd as *mut c_void, root_menu, 2, &mut rc) },
            1
        );
        assert_eq!(rc, [100, 230, 300, 252]);

        // Error cases.
        assert_eq!(state.get_menu_item_count(ptr::null_mut()), -1);
        assert_eq!(state.last_error(), ERROR_INVALID_MENU_HANDLE);
        assert_eq!(
            unsafe { state.get_menu_item_info_w(root_menu, 9999, 0, &mut q_len) },
            0
        );
        assert_eq!(state.last_error(), ERROR_MENU_ITEM_NOT_FOUND);
        assert_eq!(
            unsafe { state.get_menu_item_rect(ptr::null_mut(), root_menu, 9, &mut rc) },
            0
        );
        assert_eq!(state.last_error(), ERROR_MENU_ITEM_NOT_FOUND);

        // DestroyMenu recursively frees attached submenu.
        assert_eq!(state.destroy_menu(root_menu), 1);
        assert_eq!(state.active_menu_count(), 0);
        assert_eq!(state.destroy_menu(sub_menu), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_MENU_HANDLE);
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn enum_windows_child_windows_dialog_and_controls_work() {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn collect_cb(hwnd: *mut c_void, lparam: isize) -> i32 {
            let out = &mut *(lparam as *mut Vec<u64>);
            out.push(hwnd as usize as u64);
            1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn collect_cb(hwnd: *mut c_void, lparam: isize) -> i32 {
            let out = &mut *(lparam as *mut Vec<u64>);
            out.push(hwnd as usize as u64);
            1
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn stop_first_cb(_hwnd: *mut c_void, lparam: isize) -> i32 {
            let count = &mut *(lparam as *mut usize);
            *count += 1;
            0
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn stop_first_cb(_hwnd: *mut c_void, lparam: isize) -> i32 {
            let count = &mut *(lparam as *mut usize);
            *count += 1;
            0
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn dlg_proc_ok(
            hdlg: *mut c_void,
            msg: u32,
            _wparam: usize,
            lparam: isize,
        ) -> isize {
            if msg == WM_INITDIALOG {
                let state = &*(lparam as *const GodotUser32FinalAMState);
                let btn = 0x5200_0099u64;
                state.register_standalone_window(btn, StandaloneWindowMeta::default());
                state.register_dialog_item(hdlg as usize as u64, 1, btn);
                let resolved = state.get_dlg_item(hdlg, 1);
                assert_eq!(resolved as usize as u64, btn);
                assert_eq!(state.end_dialog(hdlg, 42), 1);
                return 1;
            }
            0
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn dlg_proc_ok(
            hdlg: *mut c_void,
            msg: u32,
            _wparam: usize,
            lparam: isize,
        ) -> isize {
            if msg == WM_INITDIALOG {
                let state = &*(lparam as *const GodotUser32FinalAMState);
                let btn = 0x5200_0099u64;
                state.register_standalone_window(btn, StandaloneWindowMeta::default());
                state.register_dialog_item(hdlg as usize as u64, 1, btn);
                let resolved = state.get_dlg_item(hdlg, 1);
                assert_eq!(resolved as usize as u64, btn);
                assert_eq!(state.end_dialog(hdlg, 42), 1);
                return 1;
            }
            0
        }

        let state = GodotUser32FinalAMState::new();
        let top1 = 0x5200_0001u64;
        let top2 = 0x5200_0002u64;
        let child1 = 0x5200_0003u64;
        let grandchild = 0x5200_0004u64;
        state.register_standalone_window(top1, StandaloneWindowMeta::default());
        state.register_standalone_window(top2, StandaloneWindowMeta::default());
        state.register_standalone_window(
            child1,
            StandaloneWindowMeta {
                parent: top1,
                ..StandaloneWindowMeta::default()
            },
        );
        state.register_standalone_window(
            grandchild,
            StandaloneWindowMeta {
                parent: child1,
                ..StandaloneWindowMeta::default()
            },
        );
        state.note_window_created(child1, top1, 77, WS_CHILD);

        let mut tops = Vec::<u64>::new();
        assert_eq!(
            unsafe {
                state.enum_windows(collect_cb as *const () as usize, (&raw mut tops) as isize)
            },
            1
        );
        assert_eq!(tops, vec![top1, top2]);

        let mut children = Vec::<u64>::new();
        assert_eq!(
            unsafe {
                state.enum_child_windows(
                    top1 as *mut c_void,
                    collect_cb as *const () as usize,
                    (&raw mut children) as isize,
                )
            },
            1
        );
        assert_eq!(children, vec![child1, grandchild]);

        // Early stop returns 0 and stops after first element.
        let mut seen = 0usize;
        assert_eq!(
            unsafe {
                state.enum_windows(
                    stop_first_cb as *const () as usize,
                    (&raw mut seen) as isize,
                )
            },
            0
        );
        assert_eq!(seen, 1);

        // GetDlgItem resolves WS_CHILD control ID and rejects unknown IDs / invalid HWND.
        assert_eq!(
            state.get_dlg_item(top1 as *mut c_void, 77) as usize as u64,
            child1
        );
        assert!(state.get_dlg_item(top1 as *mut c_void, 999).is_null());
        assert_eq!(state.last_error(), ERROR_CONTROL_ID_NOT_FOUND);
        assert!(state.get_dlg_item(ptr::null_mut(), 77).is_null());
        assert_eq!(state.last_error(), ERROR_INVALID_WINDOW_HANDLE);

        // DialogBoxIndirectParamW + EndDialog roundtrip.
        let tpl = DlgTemplate {
            style: 0,
            dw_extended_style: 0,
            cdit: 1,
            x: 10,
            y: 20,
            cx: 200,
            cy: 100,
        };
        let res = unsafe {
            state.dialog_box_indirect_param_w(
                ptr::null_mut(),
                (&raw const tpl).cast(),
                top1 as *mut c_void,
                dlg_proc_ok as *const () as usize,
                (&raw const state) as isize,
            )
        };
        assert_eq!(res, 42);
        assert_eq!(state.end_dialog(ptr::null_mut(), 0), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_WINDOW_HANDLE);
    }

    #[test]
    fn gdi_paint_icons_clipboard_dpi_foreground_and_input_apis_work() {
        let state = GodotUser32FinalAMState::new();
        let rec = Arc::new(test_recorder());
        let wins = Arc::new(WindowRuntime::new());
        state.attach_recorder(Arc::clone(&rec));
        state.attach_windows(Arc::clone(&wins));

        let hwnd = wins
            .create_window_ex(
                true,
                CreateWindowDesc {
                    width: 1024,
                    height: 640,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .expect("create window");
        let _ = wins.show_window(hwnd, SW_SHOW, &rec);

        // GetDCEx
        let hdc_win = state.get_dc_ex(hwnd as *mut c_void, ptr::null_mut(), 0x2);
        assert!(!hdc_win.is_null());
        let hdc_screen = state.get_dc_ex(ptr::null_mut(), ptr::null_mut(), 0);
        assert_eq!(hdc_screen as usize, SCREEN_DC_HANDLE);
        assert!(state
            .get_dc_ex(0xDEAD_BEEFu64 as *mut c_void, ptr::null_mut(), 0)
            .is_null());
        assert_eq!(state.last_error(), ERROR_INVALID_WINDOW_HANDLE);

        // GetUpdateRect clean vs dirty + bErase
        let mut ur = [1, 2, 3, 4];
        assert_eq!(
            unsafe { state.get_update_rect(hwnd as *mut c_void, &mut ur, 0) },
            0
        );
        assert_eq!(ur, [0, 0, 0, 0]);
        state.set_update_rect(hwnd, Some([10, 20, 310, 220]));
        assert_eq!(
            unsafe { state.get_update_rect(hwnd as *mut c_void, &mut ur, 1) },
            1
        );
        assert_eq!(ur, [10, 20, 310, 220]);
        assert!(state.was_background_erased(hwnd));
        assert_eq!(
            unsafe { state.get_update_rect(hwnd as *mut c_void, ptr::null_mut(), 0) },
            1
        );
        let _ = wins.show_window(hwnd, SW_HIDE, &rec);

        // DrawTextW DT_CALCRECT & DT_WORDBREAK
        let txt = wide_z("&Hello\nWorld!");
        let mut dt_rc = [10, 20, 10, 20];
        let h_px = unsafe { state.draw_text_w(hdc_win, txt.as_ptr(), -1, &mut dt_rc, DT_CALCRECT) };
        assert_eq!(h_px, 32);
        assert_eq!(dt_rc, [10, 20, 58, 52]);
        assert_eq!(state.last_drawn_text().as_deref(), Some("&Hello\nWorld!"));

        let wrap_txt = wide_z("ABCDEFGHIJ");
        let mut wrap_rc = [0, 0, 32, 0]; // 4 columns -> 3 wrapped lines
        let wrap_h = unsafe {
            state.draw_text_w(
                hdc_win,
                wrap_txt.as_ptr(),
                10,
                &mut wrap_rc,
                DT_CALCRECT | DT_WORDBREAK,
            )
        };
        assert_eq!(wrap_h, 48);

        // CreateIconFromResourceEx (PNG icon + cursor hotspot)
        let mut png_icon = [0u8; 24];
        png_icon[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png_icon[16..20].copy_from_slice(&48u32.to_be_bytes());
        png_icon[20..24].copy_from_slice(&48u32.to_be_bytes());
        let hicon = unsafe {
            state.create_icon_from_resource_ex(
                png_icon.as_ptr(),
                png_icon.len() as u32,
                1,
                0x0003_0000,
                0,
                0,
                0,
            )
        };
        assert!(!hicon.is_null());
        assert_eq!(state.active_resource_icon_count(), 1);
        assert!(unsafe {
            state
                .create_icon_from_resource_ex(png_icon.as_ptr(), 4, 1, 0x0001_0000, 0, 0, 0)
                .is_null()
        });
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

        // IsClipboardFormatAvailable
        assert_eq!(state.is_clipboard_format_available(13), 0);
        state.set_clipboard_format_available(13, true);
        assert_eq!(state.is_clipboard_format_available(13), 1);
        assert_eq!(state.is_clipboard_format_available(0), 0);

        // LogicalToPhysicalPointForPerMonitorDPI
        state.set_window_dpi(hwnd, 144);
        let mut pt = [100, 200];
        assert_eq!(
            unsafe {
                state.logical_to_physical_point_for_per_monitor_dpi(hwnd as *mut c_void, &mut pt)
            },
            1
        );
        assert_eq!(pt, [150, 300]);

        // AllowSetForegroundWindow & AttachThreadInput
        assert_eq!(state.allow_set_foreground_window(ASFW_ANY), 1);
        assert_eq!(state.allowed_foreground_pid(), Some(ASFW_ANY));
        assert_eq!(state.allow_set_foreground_window(0), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

        assert_eq!(state.attach_thread_input(10, 20, 1), 1);
        assert!(state.is_thread_input_attached(10, 20));
        assert_eq!(state.attach_thread_input(10, 10, 1), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(state.attach_thread_input(10, 20, 0), 1);
        assert!(!state.is_thread_input_attached(10, 20));

        // CallNextHookEx & MessageBeep
        assert_eq!(state.call_next_hook_ex(ptr::null_mut(), -1, 0, 0), 0);
        assert_eq!(state.message_beep(0x0040), 1);
        assert_eq!(state.beep_history(), vec![0x0040]);

        // Pointer & Touch APIs
        let pen = PointerPenInfo {
            pressure: 512,
            tilt_x: -12,
            tilt_y: 24,
            ..PointerPenInfo::default()
        };
        state.register_pointer(7, PT_PEN, Some(pen));
        let mut ptype = 0u32;
        assert_eq!(unsafe { state.get_pointer_type(7, &mut ptype) }, 1);
        assert_eq!(ptype, PT_PEN);
        let mut out_pen = PointerPenInfo::default();
        assert_eq!(unsafe { state.get_pointer_pen_info(7, &mut out_pen) }, 1);
        assert_eq!(out_pen.pressure, 512);
        assert_eq!((out_pen.tilt_x, out_pen.tilt_y), (-12, 24));
        assert_eq!(unsafe { state.get_pointer_type(999, &mut ptype) }, 0);
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

        let touch_handle = state.push_touch_input_batch(vec![
            TouchInput {
                x: 1000,
                y: 2000,
                dw_id: 1,
                ..TouchInput::default()
            },
            TouchInput {
                x: 3000,
                y: 4000,
                dw_id: 2,
                ..TouchInput::default()
            },
        ]);
        assert_eq!(state.active_touch_handle_count(), 1);
        let mut one_slot = [TouchInput::default(); 1];
        assert_eq!(
            unsafe { state.get_touch_input_info(touch_handle, 1, one_slot.as_mut_ptr(), 48) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
        let mut two_slots = [TouchInput::default(); 2];
        assert_eq!(
            unsafe { state.get_touch_input_info(touch_handle, 2, two_slots.as_mut_ptr(), 48) },
            1
        );
        assert_eq!((two_slots[0].dw_id, two_slots[1].dw_id), (1, 2));
        assert_eq!(state.close_touch_input_handle(touch_handle), 1);
        assert_eq!(state.active_touch_handle_count(), 0);
        assert_eq!(state.close_touch_input_handle(touch_handle), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_HANDLE);
    }

    #[test]
    fn win64_abi_dispatch_roundtrips_via_lookup_win64_os_export() {
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let create_menu: abi_fn!(fn() -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CreatePopupMenu").unwrap() as usize,
            )
        };
        let insert_item: abi_fn!(fn(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "InsertMenuItemW").unwrap() as usize,
            )
        };
        let get_item_info: abi_fn!(fn(*mut c_void, u32, i32, *mut MenuItemInfoW) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMenuItemInfoW").unwrap() as usize,
            )
        };
        let get_item_rect: abi_fn!(fn(*mut c_void, *mut c_void, u32, *mut [i32; 4]) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMenuItemRect").unwrap() as usize,
            )
        };
        let item_count: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMenuItemCount").unwrap() as usize,
            )
        };
        let destroy_menu: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "DestroyMenu").unwrap() as usize
            )
        };
        let act_hkl: abi_fn!(fn(*mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "ActivateKeyboardLayout").unwrap() as usize,
            )
        };
        let get_hkl: abi_fn!(fn(u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetKeyboardLayout").unwrap() as usize,
            )
        };
        let get_hkl_list: abi_fn!(fn(i32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetKeyboardLayoutList").unwrap() as usize,
            )
        };
        let map_vk: abi_fn!(fn(u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MapVirtualKeyA").unwrap() as usize,
            )
        };
        let map_vk_ex: abi_fn!(fn(u32, u32, *mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MapVirtualKeyExA").unwrap() as usize,
            )
        };
        let allow_fg: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "AllowSetForegroundWindow").unwrap() as usize,
            )
        };
        let attach_tid: abi_fn!(fn(u32, u32, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "AttachThreadInput").unwrap() as usize,
            )
        };
        let call_hook: abi_fn!(fn(*mut c_void, i32, usize, isize) -> isize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CallNextHookEx").unwrap() as usize,
            )
        };
        let dlg_box: abi_fn!(fn(*mut c_void, *const c_void, *mut c_void, usize, isize) -> isize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "DialogBoxIndirectParamW").unwrap() as usize,
            )
        };
        let end_dlg: abi_fn!(fn(*mut c_void, isize) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "EndDialog").unwrap() as usize)
        };
        let get_dlg_item: abi_fn!(fn(*mut c_void, i32) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "GetDlgItem").unwrap() as usize)
        };
        let enum_wins: abi_fn!(fn(usize, isize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EnumWindows").unwrap() as usize
            )
        };
        let enum_child: abi_fn!(fn(*mut c_void, usize, isize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EnumChildWindows").unwrap() as usize,
            )
        };
        let get_dc_ex: abi_fn!(fn(*mut c_void, *mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "GetDCEx").unwrap() as usize)
        };
        let get_update_rect: abi_fn!(fn(*mut c_void, *mut [i32; 4], i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetUpdateRect").unwrap() as usize,
            )
        };
        let draw_text: abi_fn!(fn(*mut c_void, *const u16, i32, *mut [i32; 4], u32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "DrawTextW").unwrap() as usize)
        };
        let create_icon_res: abi_fn!(fn(*const u8, u32, i32, u32, i32, i32, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CreateIconFromResourceEx").unwrap() as usize,
            )
        };
        let is_clip: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "IsClipboardFormatAvailable").unwrap()
                    as usize,
            )
        };
        let log_to_phys: abi_fn!(fn(*mut c_void, *mut [i32; 2]) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "LogicalToPhysicalPointForPerMonitorDPI")
                    .unwrap() as usize,
            )
        };
        let msg_beep: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MessageBeep").unwrap() as usize
            )
        };
        let get_ptr_type: abi_fn!(fn(u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetPointerType").unwrap() as usize,
            )
        };
        let get_pen_info: abi_fn!(fn(u32, *mut PointerPenInfo) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetPointerPenInfo").unwrap() as usize,
            )
        };
        let get_touch_info: abi_fn!(fn(*mut c_void, u32, *mut TouchInput, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetTouchInputInfo").unwrap() as usize,
            )
        };
        let close_touch: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CloseTouchInputHandle").unwrap() as usize,
            )
        };

        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn abi_enum_cb(hwnd: *mut c_void, lparam: isize) -> i32 {
            let out = &mut *(lparam as *mut Vec<u64>);
            out.push(hwnd as usize as u64);
            1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn abi_enum_cb(hwnd: *mut c_void, lparam: isize) -> i32 {
            let out = &mut *(lparam as *mut Vec<u64>);
            out.push(hwnd as usize as u64);
            1
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn abi_dlg_proc(
            hdlg: *mut c_void,
            msg: u32,
            _wparam: usize,
            _lparam: isize,
        ) -> isize {
            if msg == WM_INITDIALOG {
                let end_fn: abi_fn!(fn(*mut c_void, isize) -> i32) = std::mem::transmute(
                    lookup_win64_os_export("user32.dll", "EndDialog").unwrap() as usize,
                );
                let _ = end_fn(hdlg, 77);
                return 1;
            }
            0
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn abi_dlg_proc(
            hdlg: *mut c_void,
            msg: u32,
            _wparam: usize,
            _lparam: isize,
        ) -> isize {
            if msg == WM_INITDIALOG {
                let end_fn: abi_fn!(fn(*mut c_void, isize) -> i32) = std::mem::transmute(
                    lookup_win64_os_export("user32.dll", "EndDialog").unwrap() as usize,
                );
                let _ = end_fn(hdlg, 77);
                return 1;
            }
            0
        }

        let ctx = &default_os_ext().godot_user32_final_a_m;
        let abi_win = 0x5500_0001u64;
        let abi_child = 0x5500_0002u64;
        ctx.register_standalone_window(
            abi_win,
            StandaloneWindowMeta {
                dpi: 192,
                ..StandaloneWindowMeta::default()
            },
        );
        ctx.register_standalone_window(
            abi_child,
            StandaloneWindowMeta {
                parent: abi_win,
                ..StandaloneWindowMeta::default()
            },
        );
        ctx.register_dialog_item(abi_win, 11, abi_child);
        ctx.set_update_rect(abi_win, Some([0, 0, 64, 64]));
        ctx.set_clipboard_format_available(1, true);
        let pen = PointerPenInfo {
            pressure: 700,
            ..PointerPenInfo::default()
        };
        ctx.register_pointer(42, PT_PEN, Some(pen));
        let touch = ctx.push_touch_input_batch(vec![TouchInput {
            x: 500,
            y: 600,
            dw_id: 9,
            ..TouchInput::default()
        }]);

        unsafe {
            let hm = create_menu();
            assert!(!hm.is_null());
            let mut label = wide_z("ABI Item");
            let mii = MenuItemInfoW {
                cb_size: MENU_INFO_SIZE_V5,
                f_mask: MIIM_ID | MIIM_STRING,
                w_id: 501,
                dw_type_data: label.as_mut_ptr(),
                cch: 8,
                ..MenuItemInfoW::default()
            };
            assert_eq!(insert_item(hm, 0, 1, &mii), 1);
            assert_eq!(item_count(hm), 1);
            let mut q_buf = [0u16; 16];
            let mut q_mii = MenuItemInfoW {
                cb_size: MENU_INFO_SIZE_V5,
                f_mask: MIIM_STRING | MIIM_ID,
                dw_type_data: q_buf.as_mut_ptr(),
                cch: 16,
                ..MenuItemInfoW::default()
            };
            assert_eq!(get_item_info(hm, 0, 1, &mut q_mii), 1);
            assert_eq!(read_wide_z_fixed(&q_buf), "ABI Item");
            let mut m_rect = [0i32; 4];
            assert_eq!(get_item_rect(abi_win as *mut c_void, hm, 0, &mut m_rect), 1);
            assert_eq!(m_rect, [0, 0, 200, 22]);
            assert_eq!(destroy_menu(hm), 1);

            assert_eq!(act_hkl(HKL_NEXT as *mut c_void, 0) as usize, DEFAULT_HKL);
            assert_eq!(get_hkl(0) as usize, DEFAULT_HKL);
            assert!(get_hkl_list(0, ptr::null_mut()) >= 1);
            assert_eq!(map_vk(b'S' as u32, MAPVK_VK_TO_VSC), 0x1F);
            assert_eq!(
                map_vk_ex(b'S' as u32, MAPVK_VK_TO_VSC, ptr::null_mut()),
                0x1F
            );

            assert_eq!(allow_fg(ASFW_ANY), 1);
            assert_eq!(attach_tid(101, 102, 1), 1);
            assert_eq!(attach_tid(101, 102, 0), 1);
            assert_eq!(call_hook(ptr::null_mut(), 0, 0, 0), 0);

            let tpl = DlgTemplateExHeader {
                dlg_ver: 1,
                signature: 0xFFFF,
                cx: 120,
                cy: 80,
                ..DlgTemplateExHeader::default()
            };
            assert_eq!(
                dlg_box(
                    ptr::null_mut(),
                    (&raw const tpl).cast(),
                    abi_win as *mut c_void,
                    abi_dlg_proc as *const () as usize,
                    0,
                ),
                77
            );
            assert_eq!(end_dlg(ptr::null_mut(), 0), 0);
            assert_eq!(
                get_dlg_item(abi_win as *mut c_void, 11) as usize as u64,
                abi_child
            );

            let mut enum_list = Vec::<u64>::new();
            assert_eq!(
                enum_wins(
                    abi_enum_cb as *const () as usize,
                    (&raw mut enum_list) as isize
                ),
                1
            );
            assert!(enum_list.contains(&abi_win));
            let mut child_list = Vec::<u64>::new();
            assert_eq!(
                enum_child(
                    abi_win as *mut c_void,
                    abi_enum_cb as *const () as usize,
                    (&raw mut child_list) as isize,
                ),
                1
            );
            assert!(child_list.contains(&abi_child));

            let dc = get_dc_ex(abi_win as *mut c_void, ptr::null_mut(), 0);
            assert!(!dc.is_null());
            let mut ur = [0i32; 4];
            assert_eq!(get_update_rect(abi_win as *mut c_void, &mut ur, 0), 1);
            assert_eq!(ur, [0, 0, 64, 64]);
            let dt_txt = wide_z("Test");
            let mut dt_rc = [0, 0, 0, 0];
            assert_eq!(
                draw_text(dc, dt_txt.as_ptr(), -1, &mut dt_rc, DT_CALCRECT),
                16
            );
            assert_eq!(dt_rc, [0, 0, 32, 16]);

            // Cursor resource (4-byte hotspot + 40-byte BITMAPINFOHEADER)
            let mut cur_res = [0u8; 44];
            cur_res[0..2].copy_from_slice(&4u16.to_le_bytes());
            cur_res[2..4].copy_from_slice(&6u16.to_le_bytes());
            cur_res[4..8].copy_from_slice(&40u32.to_le_bytes());
            cur_res[8..12].copy_from_slice(&24i32.to_le_bytes());
            cur_res[12..16].copy_from_slice(&48i32.to_le_bytes()); // 2 * 24
            let hcur = create_icon_res(
                cur_res.as_ptr(),
                cur_res.len() as u32,
                0,
                0x0003_0000,
                0,
                0,
                0,
            );
            assert!(!hcur.is_null());

            assert_eq!(is_clip(1), 1);
            assert_eq!(is_clip(0), 0);
            let mut pt = [50, -25];
            assert_eq!(log_to_phys(abi_win as *mut c_void, &mut pt), 1);
            assert_eq!(pt, [100, -50]);
            assert_eq!(msg_beep(0), 1);

            let mut ptype = 0u32;
            assert_eq!(get_ptr_type(42, &mut ptype), 1);
            assert_eq!(ptype, PT_PEN);
            let mut out_pen = PointerPenInfo::default();
            assert_eq!(get_pen_info(42, &mut out_pen), 1);
            assert_eq!(out_pen.pressure, 700);

            let mut ti = TouchInput::default();
            assert_eq!(get_touch_info(touch, 1, &mut ti, 48), 1);
            assert_eq!(ti.dw_id, 9);
            assert_eq!(close_touch(touch), 1);
        }

        ctx.set_clipboard_format_available(1, false);
        ctx.note_window_destroyed(abi_child);
        ctx.note_window_destroyed(abi_win);
    }

    #[test]
    fn cyclic_menu_cyclic_parents_hook_chain_and_runtime_dirty_hook_are_safe() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _abi_guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct HooksResetGuard;
        impl Drop for HooksResetGuard {
            fn drop(&mut self) {
                set_runtime_hooks(None);
            }
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn test_hook_proc(
            n_code: i32,
            w_param: usize,
            l_param: isize,
        ) -> isize {
            i32::wrapping_add(n_code, (w_param as i32) + (l_param as i32)) as isize
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn test_hook_proc(
            n_code: i32,
            w_param: usize,
            l_param: isize,
        ) -> isize {
            i32::wrapping_add(n_code, (w_param as i32) + (l_param as i32)) as isize
        }

        let state = GodotUser32FinalAMState::new();

        // Cyclic menu submenu graph terminates safely in DestroyMenu.
        let m1 = state.create_popup_menu();
        let m2 = state.create_popup_menu();
        let link12 = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_SUBMENU,
            h_sub_menu: m2,
            ..MenuItemInfoW::default()
        };
        let link21 = MenuItemInfoW {
            cb_size: MENU_INFO_SIZE_V5,
            f_mask: MIIM_SUBMENU,
            h_sub_menu: m1,
            ..MenuItemInfoW::default()
        };
        assert_eq!(unsafe { state.insert_menu_item_w(m1, 0, 1, &link12) }, 1);
        assert_eq!(unsafe { state.insert_menu_item_w(m2, 0, 1, &link21) }, 1);
        assert_eq!(state.destroy_menu(m1), 1);
        assert_eq!(state.active_menu_count(), 0);

        // Hook chain forwarding.
        let hhk = 0x5600_0001usize;
        state.register_next_hook(hhk, Some(test_hook_proc as *const () as usize));
        assert_eq!(state.call_next_hook_ex(hhk as *mut c_void, 3, 4, 5), 12);
        state.register_next_hook(hhk, None);
        assert_eq!(state.call_next_hook_ex(hhk as *mut c_void, 3, 4, 5), 0);

        // Cyclic parent links do not loop in EnumChildWindows.
        let w_a = 0x5600_0010u64;
        let w_b = 0x5600_0011u64;
        state.register_standalone_window(
            w_a,
            StandaloneWindowMeta {
                parent: w_b,
                ..StandaloneWindowMeta::default()
            },
        );
        state.register_standalone_window(
            w_b,
            StandaloneWindowMeta {
                parent: w_a,
                ..StandaloneWindowMeta::default()
            },
        );
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn count_cb(_hwnd: *mut c_void, lparam: isize) -> i32 {
            let n = &mut *(lparam as *mut usize);
            *n += 1;
            1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn count_cb(_hwnd: *mut c_void, lparam: isize) -> i32 {
            let n = &mut *(lparam as *mut usize);
            *n += 1;
            1
        }
        let mut child_cnt = 0usize;
        assert_eq!(
            unsafe {
                state.enum_child_windows(
                    w_a as *mut c_void,
                    count_cb as *const () as usize,
                    (&raw mut child_cnt) as isize,
                )
            },
            1
        );
        assert_eq!(child_cnt, 1);

        // Runtime hooks drive GetUpdateRect dirty check when attached.
        fn hook_tid() -> u32 {
            77
        }
        fn hook_pid() -> u32 {
            8888
        }
        fn hook_hwnds() -> Vec<u64> {
            vec![0x5600_0099]
        }
        fn hook_dirty(h: u64) -> bool {
            h == 0x5600_0099
        }
        static HOOKS: GodotUser32FinalAMRuntimeHooks = GodotUser32FinalAMRuntimeHooks {
            current_thread_id: hook_tid,
            current_process_id: hook_pid,
            tracked_hwnds: hook_hwnds,
            is_dirty_paint: hook_dirty,
        };
        set_runtime_hooks(Some(&HOOKS));
        let _hooks_guard = HooksResetGuard;
        state.note_window_created(0x5600_0099, 0, 0, 0);
        let mut rect = [0i32; 4];
        let res = unsafe { state.get_update_rect(0x5600_0099usize as *mut c_void, &mut rect, 0) };
        drop(_hooks_guard);
        assert_eq!(res, 1);
        assert_eq!(rect, [0, 0, 1280, 720]);
    }
}
