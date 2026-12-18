//! Sandboxed pure-Rust Win64 HLE extensions for all remaining `user32.dll` imports
//! starting with `N`-`Z` required by Godot 4.8 on Linux (`PhysicalToLogicalPointForPerMonitorDPI`,
//! `PostThreadMessageW`, `RegisterClipboardFormatA`, `RegisterDeviceNotificationW`,
//! `RegisterTouchWindow`, `RemoveMenu`, `SendInput`, `SetMenuInfo`, `SetMenuItemInfoW`,
//! `SetWindowDisplayAffinity`, `SetWindowRgn`, `SetWindowsHookExA`, `SystemParametersInfoA`,
//! `ToUnicodeEx`, `TrackPopupMenuEx`, `UnhookWindowsHookEx`, `UnregisterDeviceNotification`,
//! `WindowFromDC`, and `WindowFromPoint`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dbt/

use super::{default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_INVALID_PARAMETER};
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

const USER32_DLL: &str = "user32.dll";

const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_INVALID_MENU_HANDLE: u32 = 1401;
const ERROR_INVALID_HOOK_HANDLE: u32 = 1404;
const ERROR_INVALID_HOOK_FILTER: u32 = 1426;
const ERROR_INVALID_FILTER_PROC: u32 = 1427;
const ERROR_HOOK_NEEDS_HMOD: u32 = 1428;
const ERROR_INVALID_THREAD_ID: u32 = 1444;
const ERROR_MENU_ITEM_NOT_FOUND: u32 = 1456;
const ERROR_NOT_ENOUGH_QUOTA: u32 = 1816;

const DEFAULT_DPI: u32 = 96;
const MAX_THREAD_QUEUE_DEPTH: usize = 4096;
const MAX_SENT_INPUTS_PER_CALL: u32 = 65_536;
const MAX_SENT_INPUT_LOG: usize = 1024;

const CLIPBOARD_CUSTOM_FORMAT_BASE: u32 = 0xC000;
const CLIPBOARD_CUSTOM_FORMAT_MAX: u32 = 0xFFFF;
const DEVNOTIFY_HANDLE_BASE: usize = 0x444E_0001;
const HOOK_HANDLE_BASE: usize = 0x484B_0001;
const WINDOW_DC_HANDLE_BASE: usize = 0x0002_0100;

/// `DEVICE_NOTIFY_WINDOW_HANDLE` (`0x0000_0000`).
pub const DEVICE_NOTIFY_WINDOW_HANDLE: u32 = 0x0000_0000;
/// `DEVICE_NOTIFY_SERVICE_HANDLE` (`0x0000_0001`).
pub const DEVICE_NOTIFY_SERVICE_HANDLE: u32 = 0x0000_0001;
/// `DEVICE_NOTIFY_ALL_INTERFACE_CLASSES` (`0x0000_0004`).
pub const DEVICE_NOTIFY_ALL_INTERFACE_CLASSES: u32 = 0x0000_0004;
const DEVICE_NOTIFY_ALLOWED_MASK: u32 =
    DEVICE_NOTIFY_SERVICE_HANDLE | DEVICE_NOTIFY_ALL_INTERFACE_CLASSES;

/// `DBT_DEVTYP_DEVICEINTERFACE` (`5`).
pub const DBT_DEVTYP_DEVICEINTERFACE: u32 = 5;

/// `TWF_FINETOUCH` (`0x0000_0001`).
pub const TWF_FINETOUCH: u32 = 0x0000_0001;
/// `TWF_WANTPALM` (`0x0000_0002`).
pub const TWF_WANTPALM: u32 = 0x0000_0002;
const TWF_ALLOWED_MASK: u32 = TWF_FINETOUCH | TWF_WANTPALM;

/// `MIM_MAXHEIGHT` (`0x0000_0001`).
pub const MIM_MAXHEIGHT: u32 = 0x0000_0001;
/// `MIM_BACKGROUND` (`0x0000_0002`).
pub const MIM_BACKGROUND: u32 = 0x0000_0002;
/// `MIM_HELPID` (`0x0000_0004`).
pub const MIM_HELPID: u32 = 0x0000_0004;
/// `MIM_MENUDATA` (`0x0000_0008`).
pub const MIM_MENUDATA: u32 = 0x0000_0008;
/// `MIM_STYLE` (`0x0000_0010`).
pub const MIM_STYLE: u32 = 0x0000_0010;
/// `MIM_APPLYTOSUBMENUS` (`0x8000_0000`).
pub const MIM_APPLYTOSUBMENUS: u32 = 0x8000_0000;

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

const MFT_BITMAP: u32 = 0x0000_0004;
const MFT_OWNERDRAW: u32 = 0x0000_0100;
const MFT_SEPARATOR: u32 = 0x0000_0800;

/// `MF_BYCOMMAND` (`0x0000_0000`).
pub const MF_BYCOMMAND: u32 = 0x0000_0000;
/// `MF_BYPOSITION` (`0x0000_0400`).
pub const MF_BYPOSITION: u32 = 0x0000_0400;

/// `TPM_RETURNCMD` (`0x0100`).
pub const TPM_RETURNCMD: u32 = 0x0100;

const WM_COMMAND: u32 = 0x0111;

/// `INPUT_MOUSE` (`0`).
pub const INPUT_MOUSE: u32 = 0;
/// `INPUT_KEYBOARD` (`1`).
pub const INPUT_KEYBOARD: u32 = 1;
/// `INPUT_HARDWARE` (`2`).
pub const INPUT_HARDWARE: u32 = 2;

/// `KEYEVENTF_KEYUP` (`0x0002`).
pub const KEYEVENTF_KEYUP: u32 = 0x0002;
/// `KEYEVENTF_UNICODE` (`0x0004`).
pub const KEYEVENTF_UNICODE: u32 = 0x0004;

/// `MOUSEEVENTF_MOVE` (`0x0001`).
pub const MOUSEEVENTF_MOVE: u32 = 0x0001;
/// `MOUSEEVENTF_ABSOLUTE` (`0x8000`).
pub const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;

/// `WDA_NONE` (`0x0000_0000`).
pub const WDA_NONE: u32 = 0x0000_0000;
/// `WDA_MONITOR` (`0x0000_0001`).
pub const WDA_MONITOR: u32 = 0x0000_0001;
/// `WDA_EXCLUDEFROMCAPTURE` (`0x0000_0011`).
pub const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

/// `WH_MIN` (`-1`).
pub const WH_MIN: i32 = -1;
/// `WH_JOURNALRECORD` (`0`).
pub const WH_JOURNALRECORD: i32 = 0;
/// `WH_JOURNALPLAYBACK` (`1`).
pub const WH_JOURNALPLAYBACK: i32 = 1;
/// `WH_KEYBOARD_LL` (`13`).
pub const WH_KEYBOARD_LL: i32 = 13;
/// `WH_MOUSE_LL` (`14`).
pub const WH_MOUSE_LL: i32 = 14;
/// `WH_MAX` (`14`).
pub const WH_MAX: i32 = 14;

/// `SPI_GETBEEP` (`0x0001`).
pub const SPI_GETBEEP: u32 = 0x0001;
/// `SPI_SETBEEP` (`0x0002`).
pub const SPI_SETBEEP: u32 = 0x0002;
/// `SPI_GETMOUSE` (`0x0003`).
pub const SPI_GETMOUSE: u32 = 0x0003;
/// `SPI_GETKEYBOARDSPEED` (`0x000A`).
pub const SPI_GETKEYBOARDSPEED: u32 = 0x000A;
/// `SPI_SETKEYBOARDSPEED` (`0x000B`).
pub const SPI_SETKEYBOARDSPEED: u32 = 0x000B;
/// `SPI_GETSCREENSAVEACTIVE` (`0x0010`).
pub const SPI_GETSCREENSAVEACTIVE: u32 = 0x0010;
/// `SPI_SETSCREENSAVEACTIVE` (`0x0011`).
pub const SPI_SETSCREENSAVEACTIVE: u32 = 0x0011;
/// `SPI_GETKEYBOARDDELAY` (`0x0016`).
pub const SPI_GETKEYBOARDDELAY: u32 = 0x0016;
/// `SPI_SETKEYBOARDDELAY` (`0x0017`).
pub const SPI_SETKEYBOARDDELAY: u32 = 0x0017;
/// `SPI_GETMENUDROPALIGNMENT` (`0x001B`).
pub const SPI_GETMENUDROPALIGNMENT: u32 = 0x001B;
/// `SPI_SETDRAGFULLWINDOWS` (`0x0025`).
pub const SPI_SETDRAGFULLWINDOWS: u32 = 0x0025;
/// `SPI_GETDRAGFULLWINDOWS` (`0x0026`).
pub const SPI_GETDRAGFULLWINDOWS: u32 = 0x0026;
/// `SPI_SETWORKAREA` (`0x002F`).
pub const SPI_SETWORKAREA: u32 = 0x002F;
/// `SPI_GETWORKAREA` (`0x0030`).
pub const SPI_GETWORKAREA: u32 = 0x0030;
/// `SPI_GETHIGHCONTRAST` (`0x0042`).
pub const SPI_GETHIGHCONTRAST: u32 = 0x0042;
/// `SPI_GETSCREENREADER` (`0x0046`).
pub const SPI_GETSCREENREADER: u32 = 0x0046;
/// `SPI_GETANIMATION` (`0x0048`).
pub const SPI_GETANIMATION: u32 = 0x0048;
/// `SPI_GETFONTSMOOTHING` (`0x004A`).
pub const SPI_GETFONTSMOOTHING: u32 = 0x004A;
/// `SPI_GETMOUSEHOVERWIDTH` (`0x0062`).
pub const SPI_GETMOUSEHOVERWIDTH: u32 = 0x0062;
/// `SPI_GETMOUSEHOVERHEIGHT` (`0x0064`).
pub const SPI_GETMOUSEHOVERHEIGHT: u32 = 0x0064;
/// `SPI_GETMOUSEHOVERTIME` (`0x0066`).
pub const SPI_GETMOUSEHOVERTIME: u32 = 0x0066;
/// `SPI_GETWHEELSCROLLLINES` (`0x0068`).
pub const SPI_GETWHEELSCROLLLINES: u32 = 0x0068;
/// `SPI_SETWHEELSCROLLLINES` (`0x0069`).
pub const SPI_SETWHEELSCROLLLINES: u32 = 0x0069;
/// `SPI_GETWHEELSCROLLCHARS` (`0x006C`).
pub const SPI_GETWHEELSCROLLCHARS: u32 = 0x006C;
/// `SPI_SETWHEELSCROLLCHARS` (`0x006D`).
pub const SPI_SETWHEELSCROLLCHARS: u32 = 0x006D;
/// `SPI_GETMOUSESPEED` (`0x0070`).
pub const SPI_GETMOUSESPEED: u32 = 0x0070;
/// `SPI_SETMOUSESPEED` (`0x0071`).
pub const SPI_SETMOUSESPEED: u32 = 0x0071;
/// `SPI_GETDESKWALLPAPER` (`0x0073`).
pub const SPI_GETDESKWALLPAPER: u32 = 0x0073;
/// `SPI_GETFLATMENU` (`0x1022`).
pub const SPI_GETFLATMENU: u32 = 0x1022;
/// `SPI_GETCLIENTAREAANIMATION` (`0x1042`).
pub const SPI_GETCLIENTAREAANIMATION: u32 = 0x1042;
/// `SPI_GETCLEARTYPE` (`0x1048`).
pub const SPI_GETCLEARTYPE: u32 = 0x1048;
/// `SPI_GETCARETWIDTH` (`0x2006`).
pub const SPI_GETCARETWIDTH: u32 = 0x2006;
/// `SPI_GETFOCUSBORDERWIDTH` (`0x200E`).
pub const SPI_GETFOCUSBORDERWIDTH: u32 = 0x200E;
/// `SPI_GETFOCUSBORDERHEIGHT` (`0x2010`).
pub const SPI_GETFOCUSBORDERHEIGHT: u32 = 0x2010;

const SWP_NOSIZE: u32 = 0x0001;
const SWP_NOMOVE: u32 = 0x0002;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_SHOWWINDOW: u32 = 0x0040;
const SWP_HIDEWINDOW: u32 = 0x0080;

const VK_BACK: u16 = 0x08;
const VK_TAB: u16 = 0x09;
const VK_RETURN: u16 = 0x0D;
const VK_SHIFT: u16 = 0x10;
const VK_CONTROL: u16 = 0x11;
const VK_MENU: u16 = 0x12;
const VK_CAPITAL: u16 = 0x14;
const VK_ESCAPE: u16 = 0x1B;
const VK_SPACE: u16 = 0x20;
const VK_NUMPAD0: u16 = 0x60;
const VK_NUMPAD9: u16 = 0x69;
const VK_MULTIPLY: u16 = 0x6A;
const VK_ADD: u16 = 0x6B;
const VK_SUBTRACT: u16 = 0x6D;
const VK_DECIMAL: u16 = 0x6E;
const VK_DIVIDE: u16 = 0x6F;
const VK_NUMLOCK: u16 = 0x90;
const VK_LSHIFT: u16 = 0xA0;
const VK_RSHIFT: u16 = 0xA1;
const VK_LCONTROL: u16 = 0xA2;
const VK_RCONTROL: u16 = 0xA3;
const VK_LMENU: u16 = 0xA4;
const VK_RMENU: u16 = 0xA5;
const VK_OEM_1: u16 = 0xBA;
const VK_OEM_PLUS: u16 = 0xBB;
const VK_OEM_COMMA: u16 = 0xBC;
const VK_OEM_MINUS: u16 = 0xBD;
const VK_OEM_PERIOD: u16 = 0xBE;
const VK_OEM_2: u16 = 0xBF;
const VK_OEM_3: u16 = 0xC0;
const VK_OEM_4: u16 = 0xDB;
const VK_OEM_5: u16 = 0xDC;
const VK_OEM_6: u16 = 0xDD;
const VK_OEM_7: u16 = 0xDE;
const VK_OEM_102: u16 = 0xE2;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `godot_user32_final_n_z` on this thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

/// Optional runtime hooks registered by `al-runtime` for thread ID lookup.
pub struct GodotUser32FinalNZRuntimeHooks {
    pub current_thread_id: fn() -> u32,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotUser32FinalNZRuntimeHooks>> =
    RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_user32_final_n_z`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotUser32FinalNZRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotUser32FinalNZRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

// ---- Win64 ABI Structs ----

/// Win64 `POINT` layout (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

const _: () = assert!(std::mem::size_of::<Point>() == 8);

/// Win64 `DEV_BROADCAST_HDR` layout (`12` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DevBroadcastHdr {
    pub dbch_size: u32,
    pub dbch_devicetype: u32,
    pub dbch_reserved: u32,
}

const _: () = assert!(std::mem::size_of::<DevBroadcastHdr>() == 12);

/// Win64 `MENUINFO` layout (`40` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MenuInfo {
    pub cb_size: u32,
    pub f_mask: u32,
    pub dw_style: u32,
    pub cy_max: u32,
    pub hbr_back: usize,
    pub dw_context_help_id: u32,
    pub dw_menu_data: usize,
}

const _: () = assert!(std::mem::size_of::<MenuInfo>() == 40);

/// Win64 `MENUITEMINFOW` layout (`80` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MenuItemInfoW {
    pub cb_size: u32,
    pub f_mask: u32,
    pub f_type: u32,
    pub f_state: u32,
    pub w_id: u32,
    pub h_sub_menu: usize,
    pub hbmp_checked: usize,
    pub hbmp_unchecked: usize,
    pub dw_item_data: usize,
    pub dw_type_data: usize,
    pub cch: u32,
    pub hbmp_item: usize,
}

const _: () = assert!(std::mem::size_of::<MenuItemInfoW>() == 80);

/// Win64 `TPMPARAMS` layout (`20` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TpmParams {
    pub cb_size: u32,
    pub rc_exclude: [i32; 4],
}

const _: () = assert!(std::mem::size_of::<TpmParams>() == 20);

/// Win64 `MOUSEINPUT` layout (`32` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MouseInput {
    pub dx: i32,
    pub dy: i32,
    pub mouse_data: u32,
    pub dw_flags: u32,
    pub time: u32,
    pub dw_extra_info: usize,
}

const _: () = assert!(std::mem::size_of::<MouseInput>() == 32);

/// Win64 `KEYBDINPUT` layout (`24` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeybdInput {
    pub w_vk: u16,
    pub w_scan: u16,
    pub dw_flags: u32,
    pub time: u32,
    pub dw_extra_info: usize,
}

const _: () = assert!(std::mem::size_of::<KeybdInput>() == 24);

/// Win64 `HARDWAREINPUT` layout (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HardwareInput {
    pub u_msg: u32,
    pub w_param_l: u16,
    pub w_param_h: u16,
}

const _: () = assert!(std::mem::size_of::<HardwareInput>() == 8);

/// Payload union inside Win64 `INPUT` (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union InputPayload {
    pub mi: MouseInput,
    pub ki: KeybdInput,
    pub hi: HardwareInput,
    pub raw: [u8; 32],
}

impl Default for InputPayload {
    fn default() -> Self {
        Self { raw: [0; 32] }
    }
}

impl std::fmt::Debug for InputPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // SAFETY: `raw` covers the entire 32-byte union storage.
        let bytes = unsafe { &self.raw };
        f.debug_struct("InputPayload").field("raw", bytes).finish()
    }
}

/// Win64 `INPUT` layout (`40` bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Win64Input {
    pub input_type: u32,
    pub payload: InputPayload,
}

const _: () = assert!(std::mem::size_of::<Win64Input>() == 40);

/// Win64 `HIGHCONTRASTA` layout (`16` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HighContrastA {
    pub cb_size: u32,
    pub dw_flags: u32,
    pub lpsz_default_scheme: usize,
}

const _: () = assert!(std::mem::size_of::<HighContrastA>() == 16);

/// Win64 `ANIMATIONINFO` layout (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnimationInfo {
    pub cb_size: u32,
    pub i_min_animate: i32,
}

const _: () = assert!(std::mem::size_of::<AnimationInfo>() == 8);

// ---- Internal State Models ----

/// Queued message posted via `PostThreadMessageW`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadMessage {
    pub thread_id: u32,
    pub hwnd: u64,
    pub message: u32,
    pub w_param: usize,
    pub l_param: isize,
    pub time_ms: u32,
}

/// Standalone or mirrored window geometry used for `WindowFromPoint` hit-testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackedWindowGeom {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub visible: bool,
    pub parent: u64,
    pub z_order: u64,
    pub is_standalone: bool,
}

impl Default for TrackedWindowGeom {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
            visible: true,
            parent: 0,
            z_order: 0,
            is_standalone: true,
        }
    }
}

/// Tracked item inside an in-memory Win32 menu.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackedMenuItem {
    pub f_type: u32,
    pub f_state: u32,
    pub w_id: u32,
    pub h_sub_menu: usize,
    pub hbmp_checked: usize,
    pub hbmp_unchecked: usize,
    pub dw_item_data: usize,
    pub text: Option<String>,
    pub hbmp_item: usize,
}

/// Snapshot of a tracked menu's header and items.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MenuState {
    pub dw_style: u32,
    pub cy_max: u32,
    pub hbr_back: usize,
    pub dw_context_help_id: u32,
    pub dw_menu_data: usize,
    pub items: Vec<TrackedMenuItem>,
    pub strict_items: bool,
}

/// Recorded `TrackPopupMenuEx` invocation for telemetry and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PopupTrackRecord {
    pub h_menu: usize,
    pub hwnd: u64,
    pub x: i32,
    pub y: i32,
    pub flags: u32,
    pub result: i32,
}

/// Registered device notification handle metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceNotifyEntry {
    pub recipient: usize,
    pub device_type: u32,
    pub flags: u32,
}

/// Registered hook metadata from `SetWindowsHookExA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookEntry {
    pub id_hook: i32,
    pub lpfn: usize,
    pub h_mod: usize,
    pub dw_thread_id: u32,
}

#[derive(Debug, Clone)]
struct SystemParamsState {
    beep: bool,
    mouse_params: [i32; 3],
    keyboard_speed: u32,
    screensave_active: bool,
    keyboard_delay: u32,
    menu_drop_alignment: bool,
    drag_full_windows: bool,
    work_area: [i32; 4],
    screen_reader: bool,
    font_smoothing: bool,
    mouse_hover_width: u32,
    mouse_hover_height: u32,
    mouse_hover_time_ms: u32,
    wheel_scroll_lines: u32,
    wheel_scroll_chars: u32,
    mouse_speed: u32,
    flat_menu: bool,
    client_area_animation: bool,
    cleartype: bool,
    caret_width: u32,
    focus_border_width: u32,
    focus_border_height: u32,
}

impl Default for SystemParamsState {
    fn default() -> Self {
        Self {
            beep: true,
            mouse_params: [6, 10, 1],
            keyboard_speed: 31,
            screensave_active: false,
            keyboard_delay: 1,
            menu_drop_alignment: false,
            drag_full_windows: true,
            work_area: [0, 0, 1920, 1080],
            screen_reader: false,
            font_smoothing: true,
            mouse_hover_width: 4,
            mouse_hover_height: 4,
            mouse_hover_time_ms: 400,
            wheel_scroll_lines: 3,
            wheel_scroll_chars: 3,
            mouse_speed: 10,
            flat_menu: true,
            client_area_animation: true,
            cleartype: true,
            caret_width: 1,
            focus_border_width: 1,
            focus_border_height: 1,
        }
    }
}

/// Thread-safe, sandboxed Win64 HLE state for remaining `user32.dll` (`N`-`Z`) symbols.
#[derive(Debug)]
pub struct GodotUser32FinalNZState {
    epoch: Instant,
    z_order_seq: AtomicU64,
    tracked_windows: Mutex<BTreeMap<u64, TrackedWindowGeom>>,
    window_dpi: Mutex<BTreeMap<u64, u32>>,
    thread_messages: Mutex<BTreeMap<u32, VecDeque<ThreadMessage>>>,
    clipboard_formats: Mutex<BTreeMap<String, u32>>,
    clipboard_format_names: Mutex<BTreeMap<u32, String>>,
    next_clipboard_format: AtomicU32,
    device_notifications: Mutex<BTreeMap<usize, DeviceNotifyEntry>>,
    next_devnotify_handle: AtomicUsize,
    touch_windows: Mutex<BTreeMap<u64, u32>>,
    menus: Mutex<BTreeMap<usize, MenuState>>,
    destroyed_menus: Mutex<BTreeSet<usize>>,
    popup_selections: Mutex<BTreeMap<u64, VecDeque<u32>>>,
    popup_history: Mutex<Vec<PopupTrackRecord>>,
    sent_inputs: Mutex<Vec<Win64Input>>,
    synthetic_keys: Mutex<[u8; 256]>,
    synthetic_cursor: Mutex<(i32, i32)>,
    window_display_affinity: Mutex<BTreeMap<u64, u32>>,
    window_regions: Mutex<BTreeMap<u64, usize>>,
    hooks: Mutex<BTreeMap<usize, HookEntry>>,
    next_hook_handle: AtomicUsize,
    spi: Mutex<SystemParamsState>,
    dc_to_hwnd: Mutex<BTreeMap<usize, u64>>,
    next_dc_handle: AtomicUsize,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for GodotUser32FinalNZState {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotUser32FinalNZState {
    /// Creates an isolated, sandboxed state container for `godot_user32_final_n_z` handlers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            z_order_seq: AtomicU64::new(1),
            tracked_windows: Mutex::new(BTreeMap::new()),
            window_dpi: Mutex::new(BTreeMap::new()),
            thread_messages: Mutex::new(BTreeMap::new()),
            clipboard_formats: Mutex::new(BTreeMap::new()),
            clipboard_format_names: Mutex::new(BTreeMap::new()),
            next_clipboard_format: AtomicU32::new(CLIPBOARD_CUSTOM_FORMAT_BASE),
            device_notifications: Mutex::new(BTreeMap::new()),
            next_devnotify_handle: AtomicUsize::new(DEVNOTIFY_HANDLE_BASE),
            touch_windows: Mutex::new(BTreeMap::new()),
            menus: Mutex::new(BTreeMap::new()),
            destroyed_menus: Mutex::new(BTreeSet::new()),
            popup_selections: Mutex::new(BTreeMap::new()),
            popup_history: Mutex::new(Vec::new()),
            sent_inputs: Mutex::new(Vec::new()),
            synthetic_keys: Mutex::new([0u8; 256]),
            synthetic_cursor: Mutex::new((0, 0)),
            window_display_affinity: Mutex::new(BTreeMap::new()),
            window_regions: Mutex::new(BTreeMap::new()),
            hooks: Mutex::new(BTreeMap::new()),
            next_hook_handle: AtomicUsize::new(HOOK_HANDLE_BASE),
            spi: Mutex::new(SystemParamsState::default()),
            dc_to_hwnd: Mutex::new(BTreeMap::new()),
            next_dc_handle: AtomicUsize::new(WINDOW_DC_HANDLE_BASE),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
        }
    }

    /// Attaches a [`WindowRuntime`] so HWND validation recognizes live runtime windows.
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

    /// Returns the most recent Win32 error recorded on this state instance.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Registers a standalone test window without requiring a full `WindowRuntime`.
    pub fn register_standalone_window(&self, hwnd: u64, mut geom: TrackedWindowGeom) {
        if hwnd == 0 {
            return;
        }
        geom.is_standalone = true;
        if geom.z_order == 0 {
            geom.z_order = self.z_order_seq.fetch_add(1, Ordering::AcqRel);
        }
        self.tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, geom);
    }

    /// Records a newly created runtime window for hit-testing and handle validation.
    #[allow(clippy::too_many_arguments)]
    pub fn note_window_created(
        &self,
        hwnd: u64,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        visible: bool,
        parent: u64,
    ) {
        if hwnd == 0 {
            return;
        }
        let z = self.z_order_seq.fetch_add(1, Ordering::AcqRel);
        self.tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                hwnd,
                TrackedWindowGeom {
                    x,
                    y,
                    width: width.max(0),
                    height: height.max(0),
                    visible,
                    parent,
                    z_order: z,
                    is_standalone: false,
                },
            );
    }

    /// Updates tracked window visibility from `ShowWindow`.
    pub fn note_window_visibility(&self, hwnd: u64, visible: bool) {
        if hwnd == 0 {
            return;
        }
        if let Some(entry) = self
            .tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&hwnd)
        {
            entry.visible = visible;
            if visible {
                entry.z_order = self.z_order_seq.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    /// Updates tracked window position, size, visibility, and z-order from `SetWindowPos`.
    pub fn note_window_pos(&self, hwnd: u64, x: i32, y: i32, cx: i32, cy: i32, flags: u32) {
        if hwnd == 0 {
            return;
        }
        let mut windows = self
            .tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = windows.get_mut(&hwnd) else {
            return;
        };
        if (flags & SWP_NOMOVE) == 0 {
            entry.x = x;
            entry.y = y;
        }
        if (flags & SWP_NOSIZE) == 0 {
            entry.width = cx.max(0);
            entry.height = cy.max(0);
        }
        if (flags & SWP_SHOWWINDOW) != 0 {
            entry.visible = true;
        } else if (flags & SWP_HIDEWINDOW) != 0 {
            entry.visible = false;
        }
        if (flags & SWP_NOZORDER) == 0 {
            entry.z_order = self.z_order_seq.fetch_add(1, Ordering::AcqRel);
        }
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowpos
        if flags & (SWP_SHOWWINDOW | SWP_HIDEWINDOW) != 0 {
            let visible = entry.visible;
            drop(windows);
            if let Some(runtime) = self.windows() {
                runtime.set_visibility(hwnd, visible);
            }
        }
    }

    /// Cleans up per-HWND touch, affinity, region, DPI, geometry, and DC entries on destroy.
    pub fn note_window_destroyed(&self, hwnd: u64) {
        if hwnd == 0 {
            return;
        }
        self.tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_dpi
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.touch_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_display_affinity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.dc_to_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, &mut h| h != hwnd);
    }

    /// Configures a window's effective DPI (default `96`) for DPI coordinate conversion.
    pub fn set_window_dpi(&self, hwnd: u64, dpi: u32) {
        if hwnd != 0 && dpi > 0 {
            self.window_dpi
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, dpi);
        }
    }

    /// Pops or peeks the next matching message queued for `thread_id` via `PostThreadMessageW`.
    pub fn pop_thread_message(
        &self,
        thread_id: u32,
        msg_filter_min: u32,
        msg_filter_max: u32,
        remove: bool,
    ) -> Option<ThreadMessage> {
        if thread_id == 0 {
            return None;
        }
        let has_range = msg_filter_min != 0 || msg_filter_max != 0;
        let range_max = if msg_filter_max == 0 {
            u32::MAX
        } else {
            msg_filter_max
        };
        let mut queues = self
            .thread_messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let queue = queues.get_mut(&thread_id)?;
        let pos = queue
            .iter()
            .position(|m| !has_range || (m.message >= msg_filter_min && m.message <= range_max))?;
        if remove {
            queue.remove(pos)
        } else {
            queue.get(pos).copied()
        }
    }

    /// Returns the number of queued thread messages currently pending for `thread_id`.
    #[must_use]
    pub fn queued_thread_message_count(&self, thread_id: u32) -> usize {
        self.thread_messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&thread_id)
            .map_or(0, VecDeque::len)
    }

    /// Returns the registered clipboard format name for a custom `0xC000..=0xFFFF` ID.
    #[must_use]
    pub fn registered_clipboard_format_name(&self, format_id: u32) -> Option<String> {
        self.clipboard_format_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&format_id)
            .cloned()
    }

    /// Returns the count of currently active `RegisterDeviceNotificationW` handles.
    #[must_use]
    pub fn active_device_notification_count(&self) -> usize {
        self.device_notifications
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the registered `RegisterTouchWindow` flags for `hwnd`, if registered.
    #[must_use]
    pub fn touch_window_flags(&self, hwnd: u64) -> Option<u32> {
        self.touch_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Registers a standalone menu handle with optional pre-populated items (strict lookup mode).
    pub fn register_standalone_menu(&self, h_menu: *mut c_void, items: Vec<TrackedMenuItem>) {
        let raw = h_menu as usize;
        if raw == 0 {
            return;
        }
        self.destroyed_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&raw);
        self.menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                raw,
                MenuState {
                    items,
                    strict_items: true,
                    ..MenuState::default()
                },
            );
    }

    /// Marks a menu handle destroyed so subsequent operations reject it.
    pub fn note_menu_destroyed(&self, h_menu: *mut c_void) {
        let raw = h_menu as usize;
        if raw == 0 {
            return;
        }
        self.menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&raw);
        self.destroyed_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(raw);
    }

    /// Returns a snapshot of the tracked menu state for `h_menu`, if present.
    #[must_use]
    pub fn menu_snapshot(&self, h_menu: *mut c_void) -> Option<MenuState> {
        self.menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h_menu as usize))
            .cloned()
    }

    /// Enqueues a synthetic command ID to be returned by the next `TrackPopupMenuEx` on `hwnd`.
    pub fn queue_popup_menu_selection(&self, hwnd: u64, cmd_id: u32) {
        if hwnd != 0 {
            self.popup_selections
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(hwnd)
                .or_default()
                .push_back(cmd_id);
        }
    }

    /// Returns recorded `TrackPopupMenuEx` invocations.
    #[must_use]
    pub fn popup_history(&self) -> Vec<PopupTrackRecord> {
        self.popup_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the number of synthetic input events recorded via `SendInput`.
    #[must_use]
    pub fn sent_input_count(&self) -> usize {
        self.sent_inputs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns whether synthetic virtual key `vk` is currently pressed due to `SendInput`.
    #[must_use]
    pub fn synthetic_key_down(&self, vk: u8) -> bool {
        (self
            .synthetic_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[vk as usize]
            & 0x80)
            != 0
    }

    /// Returns the current synthetic cursor coordinates updated by `SendInput`.
    #[must_use]
    pub fn synthetic_cursor_pos(&self) -> (i32, i32) {
        *self
            .synthetic_cursor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns the recorded `SetWindowDisplayAffinity` value for `hwnd`, if set.
    #[must_use]
    pub fn window_display_affinity(&self, hwnd: u64) -> Option<u32> {
        self.window_display_affinity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Returns the recorded `SetWindowRgn` handle for `hwnd`, if set.
    #[must_use]
    pub fn window_region(&self, hwnd: u64) -> Option<usize> {
        self.window_regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Returns the number of active hooks registered via `SetWindowsHookExA`.
    #[must_use]
    pub fn active_hook_count(&self) -> usize {
        self.hooks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Allocates and associates a deterministic DC handle with `hwnd` (for `GetDC`/`WindowFromDC`).
    pub fn acquire_window_dc(&self, hwnd: u64) -> *mut c_void {
        if !self.is_known_window(hwnd) {
            return ptr::null_mut();
        }
        let hdc = self.next_dc_handle.fetch_add(1, Ordering::Relaxed);
        self.dc_to_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hdc, hwnd);
        hdc as *mut c_void
    }

    /// Releases a DC handle previously associated via [`Self::acquire_window_dc`].
    pub fn release_window_dc(&self, h_dc: *mut c_void) -> bool {
        if h_dc.is_null() {
            return false;
        }
        self.dc_to_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(h_dc as usize))
            .is_some()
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

    fn is_known_window(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(hwnd) {
                return !st.destroyed;
            }
        }
        self.tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
    }

    fn validate_hwnd(&self, h_wnd: *mut c_void) -> Option<u64> {
        let h = h_wnd as usize as u64;
        if self.is_known_window(h) {
            Some(h)
        } else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            None
        }
    }

    fn is_valid_menu_handle_raw(&self, raw: usize) -> bool {
        if raw == 0 {
            return false;
        }
        if self
            .destroyed_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&raw)
        {
            return false;
        }
        if self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&raw)
        {
            return true;
        }
        // Adopt valid cross-module HMENU handles (>= 0x10000) lazily while rejecting null/low sentinels.
        raw >= 0x10000
    }

    fn with_menu_mut<R>(
        &self,
        h_menu: *mut c_void,
        f: impl FnOnce(&mut MenuState) -> Result<R, u32>,
    ) -> Result<R, u32> {
        let raw = h_menu as usize;
        if !self.is_valid_menu_handle_raw(raw) {
            return Err(ERROR_INVALID_MENU_HANDLE);
        }
        let mut menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let menu = menus.entry(raw).or_default();
        f(menu)
    }

    fn elapsed_ms(&self) -> u32 {
        (self.epoch.elapsed().as_millis() as u32).max(1)
    }

    // ---- 1. PhysicalToLogicalPointForPerMonitorDPI ----

    /// `user32.dll!PhysicalToLogicalPointForPerMonitorDPI` converting physical screen pixels to logical DPI-scaled coordinates.
    ///
    /// # Safety
    /// `lp_point` must point to a readable and writable `Point` (`8` bytes).
    pub unsafe fn physical_to_logical_point_for_per_monitor_dpi(
        &self,
        h_wnd: *mut c_void,
        lp_point: *mut Point,
    ) -> i32 {
        self.record_call(
            "PhysicalToLogicalPointForPerMonitorDPI",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_point) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let dpi = if h_wnd.is_null() {
            DEFAULT_DPI
        } else {
            let Some(h) = self.validate_hwnd(h_wnd) else {
                return 0;
            };
            self.window_dpi
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .copied()
                .unwrap_or(DEFAULT_DPI)
        };
        // SAFETY: Validated guest pointer for 8-byte `POINT`.
        let mut pt = unsafe { ptr::read_unaligned(lp_point) };
        if dpi != DEFAULT_DPI && dpi > 0 {
            pt.x = scale_coord(pt.x, DEFAULT_DPI, dpi);
            pt.y = scale_coord(pt.y, DEFAULT_DPI, dpi);
        }
        // SAFETY: Validated guest pointer for 8-byte `POINT`.
        unsafe { ptr::write_unaligned(lp_point, pt) };
        self.set_last_error(0);
        1
    }

    // ---- 2. PostThreadMessageW ----

    /// `user32.dll!PostThreadMessageW` enqueueing a message onto a thread's message queue.
    pub fn post_thread_message_w(
        &self,
        id_thread: u32,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> i32 {
        self.record_call("PostThreadMessageW", HleCallDisposition::Handled);
        if id_thread == 0 {
            self.set_last_error(ERROR_INVALID_THREAD_ID);
            return 0;
        }
        let time_ms = self.elapsed_ms();
        let mut queues = self
            .thread_messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let queue = queues.entry(id_thread).or_default();
        if queue.len() >= MAX_THREAD_QUEUE_DEPTH {
            self.set_last_error(ERROR_NOT_ENOUGH_QUOTA);
            return 0;
        }
        queue.push_back(ThreadMessage {
            thread_id: id_thread,
            hwnd: 0,
            message: msg,
            w_param,
            l_param,
            time_ms,
        });
        self.set_last_error(0);
        1
    }

    // ---- 3. RegisterClipboardFormatA ----

    /// `user32.dll!RegisterClipboardFormatA` returning a deterministic `0xC000..=0xFFFF` format ID.
    ///
    /// # Safety
    /// `lpsz_format` must point to a NUL-terminated ANSI string.
    pub unsafe fn register_clipboard_format_a(&self, lpsz_format: *const u8) -> u32 {
        self.record_call("RegisterClipboardFormatA", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lpsz_format) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated guest pointer; bounded to 260 bytes.
        let Some(name) = (unsafe { read_cstr_bounded(lpsz_format, 260) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if name.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let key = name.to_ascii_lowercase();
        let mut formats = self
            .clipboard_formats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&existing) = formats.get(&key) {
            self.set_last_error(0);
            return existing;
        }
        let id = self.next_clipboard_format.fetch_add(1, Ordering::Relaxed);
        if id > CLIPBOARD_CUSTOM_FORMAT_MAX {
            self.next_clipboard_format
                .store(CLIPBOARD_CUSTOM_FORMAT_MAX + 1, Ordering::Release);
            self.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        formats.insert(key, id);
        self.clipboard_format_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, name);
        self.set_last_error(0);
        id
    }

    // ---- 4 & 5. RegisterDeviceNotificationW / UnregisterDeviceNotification ----

    /// `user32.dll!RegisterDeviceNotificationW` allocating a tracked `HDEVNOTIFY` registration.
    ///
    /// # Safety
    /// `notification_filter` must point to a readable `DEV_BROADCAST_HDR` (at least `12` bytes).
    pub unsafe fn register_device_notification_w(
        &self,
        h_recipient: *mut c_void,
        notification_filter: *const c_void,
        flags: u32,
    ) -> *mut c_void {
        self.record_call("RegisterDeviceNotificationW", HleCallDisposition::Handled);
        if (flags & !DEVICE_NOTIFY_ALLOWED_MASK) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        if (flags & DEVICE_NOTIFY_SERVICE_HANDLE) != 0 {
            if h_recipient.is_null() {
                self.set_last_error(ERROR_INVALID_HANDLE);
                return ptr::null_mut();
            }
        } else if self.validate_hwnd(h_recipient).is_none() {
            return ptr::null_mut();
        }
        if !is_valid_guest_ptr(notification_filter) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        // SAFETY: Validated guest pointer for 12-byte `DEV_BROADCAST_HDR`.
        let hdr = unsafe { ptr::read_unaligned(notification_filter.cast::<DevBroadcastHdr>()) };
        let min_size = if hdr.dbch_devicetype == DBT_DEVTYP_DEVICEINTERFACE {
            32
        } else {
            12
        };
        if hdr.dbch_size < min_size {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let handle = self.next_devnotify_handle.fetch_add(1, Ordering::Relaxed);
        self.device_notifications
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                DeviceNotifyEntry {
                    recipient: h_recipient as usize,
                    device_type: hdr.dbch_devicetype,
                    flags,
                },
            );
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `user32.dll!UnregisterDeviceNotification` releasing a handle allocated by `RegisterDeviceNotificationW`.
    pub fn unregister_device_notification(&self, handle: *mut c_void) -> i32 {
        self.record_call("UnregisterDeviceNotification", HleCallDisposition::Handled);
        if handle.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let removed = self
            .device_notifications
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(handle as usize))
            .is_some();
        if removed {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }

    // ---- 6. RegisterTouchWindow ----

    /// `user32.dll!RegisterTouchWindow` recording touch registration flags for a window.
    pub fn register_touch_window(&self, hwnd: *mut c_void, ul_flags: u32) -> i32 {
        self.record_call("RegisterTouchWindow", HleCallDisposition::Handled);
        let Some(h) = self.validate_hwnd(hwnd) else {
            return 0;
        };
        if (ul_flags & !TWF_ALLOWED_MASK) != 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.touch_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, ul_flags);
        self.set_last_error(0);
        1
    }

    // ---- 7, 8, 9, 10. Menu subsystem (`SetMenuInfo`, `SetMenuItemInfoW`, `RemoveMenu`, `TrackPopupMenuEx`) ----

    /// `user32.dll!SetMenuInfo` updating tracked menu style, height, brush, help ID, and user data.
    ///
    /// # Safety
    /// `lpcmi` must point to a readable `MENUINFO` (`40` bytes).
    pub unsafe fn set_menu_info(&self, h_menu: *mut c_void, lpcmi: *const MenuInfo) -> i32 {
        self.record_call("SetMenuInfo", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lpcmi) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated guest pointer for 40-byte `MENUINFO`.
        let info = unsafe { ptr::read_unaligned(lpcmi) };
        if info.cb_size as usize != std::mem::size_of::<MenuInfo>() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let raw = h_menu as usize;
        if !self.is_valid_menu_handle_raw(raw) {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        }
        let mut menus = self
            .menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut queue = VecDeque::from([raw]);
        let mut visited = BTreeSet::new();
        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) {
                continue;
            }
            let menu = menus.entry(cur).or_default();
            apply_menu_info(menu, &info);
            if (info.f_mask & MIM_APPLYTOSUBMENUS) != 0 {
                for item in &menu.items {
                    if item.h_sub_menu >= 0x10000 {
                        queue.push_back(item.h_sub_menu);
                    }
                }
            }
        }
        self.set_last_error(0);
        1
    }

    /// `user32.dll!SetMenuItemInfoW` updating a menu item by position or command ID.
    ///
    /// # Safety
    /// `lpmii` must point to a readable `MENUITEMINFOW` (`72` or `80` bytes).
    pub unsafe fn set_menu_item_info_w(
        &self,
        h_menu: *mut c_void,
        item: u32,
        f_by_position: i32,
        lpmii: *const MenuItemInfoW,
    ) -> i32 {
        self.record_call("SetMenuItemInfoW", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lpmii) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated guest pointer; read `cbSize` first to support 72-byte and 80-byte structs.
        let cb_size = unsafe { ptr::read_unaligned(lpmii.cast::<u32>()) };
        let mii = match cb_size {
            80 => {
                // SAFETY: Caller verified `cbSize == 80`.
                unsafe { ptr::read_unaligned(lpmii) }
            }
            72 => {
                // SAFETY: Caller verified `cbSize == 72`; copy 72-byte prefix with zero `hbmp_item`.
                let mut tmp = MenuItemInfoW::default();
                unsafe {
                    ptr::copy_nonoverlapping(lpmii.cast::<u8>(), (&raw mut tmp).cast::<u8>(), 72);
                }
                tmp
            }
            _ => {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };

        let new_text = extract_menu_item_text(&mii);
        let res = self.with_menu_mut(h_menu, |menu| {
            let idx = if f_by_position != 0 {
                let pos = item as usize;
                (pos < menu.items.len()).then_some(pos)
            } else {
                menu.items.iter().position(|it| it.w_id == item)
            };
            if let Some(pos) = idx {
                apply_menu_item_update(&mut menu.items[pos], &mii, new_text);
                Ok(())
            } else if menu.strict_items {
                Err(ERROR_MENU_ITEM_NOT_FOUND)
            } else {
                let mut entry = TrackedMenuItem {
                    w_id: if f_by_position == 0 { item } else { 0 },
                    ..TrackedMenuItem::default()
                };
                apply_menu_item_update(&mut entry, &mii, new_text);
                menu.items.push(entry);
                Ok(())
            }
        });
        match res {
            Ok(()) => {
                self.set_last_error(0);
                1
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    /// `user32.dll!RemoveMenu` detaching a menu item without destroying any attached submenu.
    pub fn remove_menu(&self, h_menu: *mut c_void, u_position: u32, u_flags: u32) -> i32 {
        self.record_call("RemoveMenu", HleCallDisposition::Handled);
        let by_pos = (u_flags & MF_BYPOSITION) != 0;
        let res = self.with_menu_mut(h_menu, |menu| {
            let idx = if by_pos {
                let pos = u_position as usize;
                (pos < menu.items.len()).then_some(pos)
            } else {
                menu.items.iter().position(|it| it.w_id == u_position)
            };
            if let Some(pos) = idx {
                menu.items.remove(pos);
                Ok(())
            } else if menu.strict_items {
                Err(ERROR_MENU_ITEM_NOT_FOUND)
            } else {
                Ok(())
            }
        });
        match res {
            Ok(()) => {
                self.set_last_error(0);
                1
            }
            Err(err) => {
                self.set_last_error(err);
                0
            }
        }
    }

    /// `user32.dll!TrackPopupMenuEx` executing a non-blocking popup menu tracking cycle.
    ///
    /// # Safety
    /// If non-null, `lptpm` must point to a readable `TPMPARAMS` (`20` bytes).
    pub unsafe fn track_popup_menu_ex(
        &self,
        h_menu: *mut c_void,
        u_flags: u32,
        x: i32,
        y: i32,
        hwnd: *mut c_void,
        lptpm: *const TpmParams,
    ) -> i32 {
        self.record_call("TrackPopupMenuEx", HleCallDisposition::Handled);
        if !self.is_valid_menu_handle_raw(h_menu as usize) {
            self.set_last_error(ERROR_INVALID_MENU_HANDLE);
            return 0;
        }
        let Some(h) = self.validate_hwnd(hwnd) else {
            return 0;
        };
        if !lptpm.is_null() {
            if !is_valid_guest_ptr(lptpm) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: Validated guest pointer for 20-byte `TPMPARAMS`.
            let tpm = unsafe { ptr::read_unaligned(lptpm) };
            if tpm.cb_size as usize != std::mem::size_of::<TpmParams>() {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        }
        let selected = self
            .popup_selections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&h)
            .and_then(VecDeque::pop_front);
        let return_cmd = (u_flags & TPM_RETURNCMD) != 0;
        let result = match (selected, return_cmd) {
            (Some(cmd), true) => cmd as i32,
            (Some(cmd), false) => {
                if let Some(wins) = self.windows() {
                    let _ = wins.post_message(h, WM_COMMAND, u64::from(cmd), 0);
                }
                1
            }
            (None, true) => 0,
            (None, false) => 1,
        };
        self.popup_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(PopupTrackRecord {
                h_menu: h_menu as usize,
                hwnd: h,
                x,
                y,
                flags: u_flags,
                result,
            });
        self.set_last_error(0);
        result
    }

    // ---- 11. SendInput ----

    /// `user32.dll!SendInput` processing synthetic Win32 input structs in sandboxed memory.
    ///
    /// # Safety
    /// `p_inputs` must point to at least `c_inputs` contiguous `Win64Input` structs when `c_inputs > 0`.
    pub unsafe fn send_input(
        &self,
        c_inputs: u32,
        p_inputs: *const Win64Input,
        cb_size: i32,
    ) -> u32 {
        self.record_call("SendInput", HleCallDisposition::Handled);
        if cb_size != std::mem::size_of::<Win64Input>() as i32 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if c_inputs == 0 {
            self.set_last_error(0);
            return 0;
        }
        if c_inputs > MAX_SENT_INPUTS_PER_CALL || !is_valid_guest_ptr(p_inputs) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut processed = 0u32;
        for idx in 0..c_inputs as usize {
            // SAFETY: Validated guest array bounds for `idx < c_inputs`.
            let item = unsafe { ptr::read_unaligned(p_inputs.add(idx)) };
            match item.input_type {
                INPUT_MOUSE => {
                    // SAFETY: `input_type == INPUT_MOUSE` selects union field `mi`.
                    let mi = unsafe { item.payload.mi };
                    if (mi.dw_flags & MOUSEEVENTF_MOVE) != 0 {
                        let mut cursor = self
                            .synthetic_cursor
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if (mi.dw_flags & MOUSEEVENTF_ABSOLUTE) != 0 {
                            cursor.0 = (i64::from(mi.dx) * 1920 / 65535) as i32;
                            cursor.1 = (i64::from(mi.dy) * 1080 / 65535) as i32;
                        } else {
                            cursor.0 = cursor.0.saturating_add(mi.dx);
                            cursor.1 = cursor.1.saturating_add(mi.dy);
                        }
                    }
                }
                INPUT_KEYBOARD => {
                    // SAFETY: `input_type == INPUT_KEYBOARD` selects union field `ki`.
                    let ki = unsafe { item.payload.ki };
                    if (ki.dw_flags & KEYEVENTF_UNICODE) == 0 && ki.w_vk != 0 && ki.w_vk < 256 {
                        let mut keys = self
                            .synthetic_keys
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if (ki.dw_flags & KEYEVENTF_KEYUP) != 0 {
                            keys[ki.w_vk as usize] &= !0x80;
                        } else {
                            keys[ki.w_vk as usize] |= 0x80;
                        }
                    }
                }
                INPUT_HARDWARE => {}
                _ => {
                    if processed == 0 {
                        self.set_last_error(ERROR_INVALID_PARAMETER);
                    } else {
                        self.set_last_error(0);
                    }
                    return processed;
                }
            }
            {
                let mut log = self
                    .sent_inputs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if log.len() >= MAX_SENT_INPUT_LOG {
                    log.remove(0);
                }
                log.push(item);
            }
            processed += 1;
        }
        self.set_last_error(0);
        processed
    }

    // ---- 12. SetWindowDisplayAffinity ----

    /// `user32.dll!SetWindowDisplayAffinity` recording display capture protection flags for `h_wnd`.
    pub fn set_window_display_affinity(&self, h_wnd: *mut c_void, dw_affinity: u32) -> i32 {
        self.record_call("SetWindowDisplayAffinity", HleCallDisposition::Handled);
        let Some(h) = self.validate_hwnd(h_wnd) else {
            return 0;
        };
        if !matches!(dw_affinity, WDA_NONE | WDA_MONITOR | WDA_EXCLUDEFROMCAPTURE) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.window_display_affinity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, dw_affinity);
        self.set_last_error(0);
        1
    }

    // ---- 13. SetWindowRgn ----

    /// `user32.dll!SetWindowRgn` attaching or clearing a GDI region handle for `h_wnd`.
    pub fn set_window_rgn(&self, h_wnd: *mut c_void, h_rgn: *mut c_void, _b_redraw: i32) -> i32 {
        self.record_call("SetWindowRgn", HleCallDisposition::Handled);
        let Some(h) = self.validate_hwnd(h_wnd) else {
            return 0;
        };
        let mut regions = self
            .window_regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if h_rgn.is_null() {
            regions.remove(&h);
        } else {
            regions.insert(h, h_rgn as usize);
        }
        self.set_last_error(0);
        1
    }

    // ---- 14 & 15. SetWindowsHookExA / UnhookWindowsHookEx ----

    /// `user32.dll!SetWindowsHookExA` registering a sandboxed Win32 hook procedure handle.
    pub fn set_windows_hook_ex_a(
        &self,
        id_hook: i32,
        lpfn: usize,
        h_mod: *mut c_void,
        dw_thread_id: u32,
    ) -> *mut c_void {
        self.record_call("SetWindowsHookExA", HleCallDisposition::Handled);
        if !(WH_MIN..=WH_MAX).contains(&id_hook) {
            self.set_last_error(ERROR_INVALID_HOOK_FILTER);
            return ptr::null_mut();
        }
        if lpfn < 0x10000 {
            self.set_last_error(ERROR_INVALID_FILTER_PROC);
            return ptr::null_mut();
        }
        let allows_null_hmod = matches!(
            id_hook,
            WH_JOURNALRECORD | WH_JOURNALPLAYBACK | WH_KEYBOARD_LL | WH_MOUSE_LL
        );
        if dw_thread_id == 0 && !allows_null_hmod && h_mod.is_null() {
            self.set_last_error(ERROR_HOOK_NEEDS_HMOD);
            return ptr::null_mut();
        }
        let handle = self.next_hook_handle.fetch_add(1, Ordering::Relaxed);
        self.hooks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                HookEntry {
                    id_hook,
                    lpfn,
                    h_mod: h_mod as usize,
                    dw_thread_id,
                },
            );
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `user32.dll!UnhookWindowsHookEx` removing a hook previously registered with `SetWindowsHookExA`.
    pub fn unhook_windows_hook_ex(&self, hhk: *mut c_void) -> i32 {
        self.record_call("UnhookWindowsHookEx", HleCallDisposition::Handled);
        if hhk.is_null() {
            self.set_last_error(ERROR_INVALID_HOOK_HANDLE);
            return 0;
        }
        let removed = self
            .hooks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(hhk as usize))
            .is_some();
        if removed {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_HOOK_HANDLE);
            0
        }
    }

    // ---- 16. SystemParametersInfoA ----

    /// `user32.dll!SystemParametersInfoA` querying and updating sandboxed desktop/input parameters.
    ///
    /// # Safety
    /// When `ui_action` reads or writes `pv_param`, `pv_param` must point to the required Win32 type.
    pub unsafe fn system_parameters_info_a(
        &self,
        ui_action: u32,
        ui_param: u32,
        pv_param: *mut c_void,
        _f_win_ini: u32,
    ) -> i32 {
        self.record_call("SystemParametersInfoA", HleCallDisposition::Handled);
        let write_u32 = |val: u32| -> i32 {
            if !is_valid_guest_ptr(pv_param) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: Validated guest pointer for 4-byte `UINT`/`BOOL`.
            unsafe { ptr::write_unaligned(pv_param.cast::<u32>(), val) };
            self.set_last_error(0);
            1
        };

        let spi = self
            .spi
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match ui_action {
            SPI_GETBEEP => {
                let v = u32::from(spi.beep);
                drop(spi);
                write_u32(v)
            }
            SPI_SETBEEP => {
                let mut spi = spi;
                spi.beep = ui_param != 0;
                self.set_last_error(0);
                1
            }
            SPI_GETMOUSE => {
                if !is_valid_guest_ptr(pv_param) {
                    drop(spi);
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                let arr = spi.mouse_params;
                drop(spi);
                // SAFETY: Validated guest pointer for `[i32; 3]`.
                unsafe { ptr::write_unaligned(pv_param.cast::<[i32; 3]>(), arr) };
                self.set_last_error(0);
                1
            }
            SPI_GETKEYBOARDSPEED => {
                let v = spi.keyboard_speed;
                drop(spi);
                write_u32(v)
            }
            SPI_SETKEYBOARDSPEED => {
                let mut spi = spi;
                spi.keyboard_speed = ui_param.min(31);
                self.set_last_error(0);
                1
            }
            SPI_GETSCREENSAVEACTIVE => {
                let v = u32::from(spi.screensave_active);
                drop(spi);
                write_u32(v)
            }
            SPI_SETSCREENSAVEACTIVE => {
                let mut spi = spi;
                spi.screensave_active = ui_param != 0;
                self.set_last_error(0);
                1
            }
            SPI_GETKEYBOARDDELAY => {
                let v = spi.keyboard_delay;
                drop(spi);
                write_u32(v)
            }
            SPI_SETKEYBOARDDELAY => {
                let mut spi = spi;
                spi.keyboard_delay = ui_param.min(3);
                self.set_last_error(0);
                1
            }
            SPI_GETMENUDROPALIGNMENT => {
                let v = u32::from(spi.menu_drop_alignment);
                drop(spi);
                write_u32(v)
            }
            SPI_GETDRAGFULLWINDOWS => {
                let v = u32::from(spi.drag_full_windows);
                drop(spi);
                write_u32(v)
            }
            SPI_SETDRAGFULLWINDOWS => {
                let mut spi = spi;
                spi.drag_full_windows = ui_param != 0;
                self.set_last_error(0);
                1
            }
            SPI_GETWORKAREA => {
                if !is_valid_guest_ptr(pv_param) {
                    drop(spi);
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                let rect = spi.work_area;
                drop(spi);
                // SAFETY: Validated guest pointer for 16-byte `RECT`.
                unsafe { ptr::write_unaligned(pv_param.cast::<[i32; 4]>(), rect) };
                self.set_last_error(0);
                1
            }
            SPI_SETWORKAREA => {
                if !is_valid_guest_ptr(pv_param) {
                    drop(spi);
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                // SAFETY: Validated guest pointer for 16-byte `RECT`.
                let rect = unsafe { ptr::read_unaligned(pv_param.cast::<[i32; 4]>()) };
                let mut spi = spi;
                spi.work_area = rect;
                self.set_last_error(0);
                1
            }
            SPI_GETHIGHCONTRAST => {
                drop(spi);
                if !is_valid_guest_ptr(pv_param) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                // SAFETY: Validated guest pointer for `HIGHCONTRASTA`.
                let mut hc = unsafe { ptr::read_unaligned(pv_param.cast::<HighContrastA>()) };
                if hc.cb_size as usize != std::mem::size_of::<HighContrastA>() {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                hc.dw_flags = 0;
                hc.lpsz_default_scheme = 0;
                // SAFETY: Validated guest pointer for `HIGHCONTRASTA`.
                unsafe { ptr::write_unaligned(pv_param.cast::<HighContrastA>(), hc) };
                self.set_last_error(0);
                1
            }
            SPI_GETSCREENREADER => {
                let v = u32::from(spi.screen_reader);
                drop(spi);
                write_u32(v)
            }
            SPI_GETANIMATION => {
                drop(spi);
                if !is_valid_guest_ptr(pv_param) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                // SAFETY: Validated guest pointer for `ANIMATIONINFO`.
                let mut anim = unsafe { ptr::read_unaligned(pv_param.cast::<AnimationInfo>()) };
                if anim.cb_size as usize != std::mem::size_of::<AnimationInfo>() {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                anim.i_min_animate = 0;
                // SAFETY: Validated guest pointer for `ANIMATIONINFO`.
                unsafe { ptr::write_unaligned(pv_param.cast::<AnimationInfo>(), anim) };
                self.set_last_error(0);
                1
            }
            SPI_GETFONTSMOOTHING => {
                let v = u32::from(spi.font_smoothing);
                drop(spi);
                write_u32(v)
            }
            SPI_GETMOUSEHOVERWIDTH => {
                let v = spi.mouse_hover_width;
                drop(spi);
                write_u32(v)
            }
            SPI_GETMOUSEHOVERHEIGHT => {
                let v = spi.mouse_hover_height;
                drop(spi);
                write_u32(v)
            }
            SPI_GETMOUSEHOVERTIME => {
                let v = spi.mouse_hover_time_ms;
                drop(spi);
                write_u32(v)
            }
            SPI_GETWHEELSCROLLLINES => {
                let v = spi.wheel_scroll_lines;
                drop(spi);
                write_u32(v)
            }
            SPI_SETWHEELSCROLLLINES => {
                let mut spi = spi;
                spi.wheel_scroll_lines = ui_param;
                self.set_last_error(0);
                1
            }
            SPI_GETWHEELSCROLLCHARS => {
                let v = spi.wheel_scroll_chars;
                drop(spi);
                write_u32(v)
            }
            SPI_SETWHEELSCROLLCHARS => {
                let mut spi = spi;
                spi.wheel_scroll_chars = ui_param;
                self.set_last_error(0);
                1
            }
            SPI_GETMOUSESPEED => {
                let v = spi.mouse_speed;
                drop(spi);
                write_u32(v)
            }
            SPI_SETMOUSESPEED => {
                let speed = pv_param as usize as u32;
                if !(1..=20).contains(&speed) {
                    drop(spi);
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                let mut spi = spi;
                spi.mouse_speed = speed;
                self.set_last_error(0);
                1
            }
            SPI_GETDESKWALLPAPER => {
                drop(spi);
                if ui_param == 0 || !is_valid_guest_ptr(pv_param) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
                // SAFETY: Validated guest pointer and `ui_param >= 1`.
                unsafe { ptr::write_unaligned(pv_param.cast::<u8>(), 0) };
                self.set_last_error(0);
                1
            }
            SPI_GETFLATMENU => {
                let v = u32::from(spi.flat_menu);
                drop(spi);
                write_u32(v)
            }
            SPI_GETCLIENTAREAANIMATION => {
                let v = u32::from(spi.client_area_animation);
                drop(spi);
                write_u32(v)
            }
            SPI_GETCLEARTYPE => {
                let v = u32::from(spi.cleartype);
                drop(spi);
                write_u32(v)
            }
            SPI_GETCARETWIDTH => {
                let v = spi.caret_width;
                drop(spi);
                write_u32(v)
            }
            SPI_GETFOCUSBORDERWIDTH => {
                let v = spi.focus_border_width;
                drop(spi);
                write_u32(v)
            }
            SPI_GETFOCUSBORDERHEIGHT => {
                let v = spi.focus_border_height;
                drop(spi);
                write_u32(v)
            }
            _ => {
                drop(spi);
                self.set_last_error(0);
                1
            }
        }
    }

    // ---- 17. ToUnicodeEx ----

    /// `user32.dll!ToUnicodeEx` translating a virtual key and 256-byte keyboard state to UTF-16LE.
    ///
    /// # Safety
    /// Caller must pass a readable 256-byte `lp_key_state` and writable `pwsz_buff` of `cch_buff` units.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn to_unicode_ex(
        &self,
        w_virt_key: u32,
        _w_scan_code: u32,
        lp_key_state: *const u8,
        pwsz_buff: *mut u16,
        cch_buff: i32,
        _w_flags: u32,
        _dwhkl: *mut c_void,
    ) -> i32 {
        self.record_call("ToUnicodeEx", HleCallDisposition::Handled);
        if cch_buff <= 0 || !is_valid_guest_ptr(pwsz_buff) || !is_valid_guest_ptr(lp_key_state) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut state = [0u8; 256];
        // SAFETY: Validated guest pointer for 256-byte keyboard state.
        unsafe { ptr::copy_nonoverlapping(lp_key_state, state.as_mut_ptr(), 256) };
        let Some(ch) = translate_vk_to_char(w_virt_key, &state) else {
            self.set_last_error(0);
            return 0;
        };
        let mut utf16 = [0u16; 2];
        let encoded = ch.encode_utf16(&mut utf16);
        let max_out = cch_buff as usize;
        if encoded.len() > max_out {
            self.set_last_error(0);
            return 0;
        }
        // SAFETY: Validated guest pointer and `encoded.len() <= max_out`.
        unsafe {
            ptr::copy_nonoverlapping(encoded.as_ptr(), pwsz_buff, encoded.len());
            if encoded.len() < max_out {
                *pwsz_buff.add(encoded.len()) = 0;
            }
        }
        self.set_last_error(0);
        encoded.len() as i32
    }

    // ---- 18. WindowFromDC ----

    /// `user32.dll!WindowFromDC` returning the window handle associated with `h_dc`.
    pub fn window_from_dc(&self, h_dc: *mut c_void) -> *mut c_void {
        self.record_call("WindowFromDC", HleCallDisposition::Handled);
        if h_dc.is_null() {
            self.set_last_error(0);
            return ptr::null_mut();
        }
        let hwnd = self
            .dc_to_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h_dc as usize))
            .copied()
            .filter(|&h| self.is_known_window(h))
            .unwrap_or(0);
        self.set_last_error(0);
        hwnd as usize as *mut c_void
    }

    // ---- 19. WindowFromPoint ----

    /// `user32.dll!WindowFromPoint` returning the top-most visible window containing `point`.
    pub fn window_from_point(&self, point: Point) -> *mut c_void {
        self.record_call("WindowFromPoint", HleCallDisposition::Handled);
        let mut best: Option<(bool, u64, u64)> = None;
        let wins_rt = self.windows();
        let tracked = self
            .tracked_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        for (&hwnd, geom) in tracked.iter() {
            let mut effective = *geom;
            if let Some(rt) = wins_rt.as_ref() {
                if let Some(st) = rt.window_state(hwnd) {
                    if st.destroyed {
                        continue;
                    }
                    effective.visible = st.visible;
                } else if !effective.is_standalone {
                    continue;
                }
            }
            if !effective.visible || effective.width <= 0 || effective.height <= 0 {
                continue;
            }
            let right = effective.x.saturating_add(effective.width);
            let bottom = effective.y.saturating_add(effective.height);
            if point.x >= effective.x
                && point.x < right
                && point.y >= effective.y
                && point.y < bottom
            {
                let is_child = effective.parent != 0;
                let candidate = (is_child, effective.z_order, hwnd);
                if best.is_none() || best.is_some_and(|cur| candidate > cur) {
                    best = Some(candidate);
                }
            }
        }
        self.set_last_error(0);
        best.map_or(ptr::null_mut(), |(_, _, h)| h as usize as *mut c_void)
    }

    #[allow(dead_code)]
    fn current_tid(&self) -> u32 {
        active_hooks().map_or(1, |hk| (hk.current_thread_id)())
    }
}

// ---- Shared Helpers ----

fn scale_coord(val: i32, numer: u32, denom: u32) -> i32 {
    if denom == 0 || numer == denom {
        return val;
    }
    let scaled = i64::from(val) * i64::from(numer);
    let half = i64::from(denom / 2);
    if scaled >= 0 {
        ((scaled + half) / i64::from(denom)) as i32
    } else {
        ((scaled - half) / i64::from(denom)) as i32
    }
}

fn apply_menu_info(menu: &mut MenuState, info: &MenuInfo) {
    if (info.f_mask & MIM_STYLE) != 0 {
        menu.dw_style = info.dw_style;
    }
    if (info.f_mask & MIM_MAXHEIGHT) != 0 {
        menu.cy_max = info.cy_max;
    }
    if (info.f_mask & MIM_BACKGROUND) != 0 {
        menu.hbr_back = info.hbr_back;
    }
    if (info.f_mask & MIM_HELPID) != 0 {
        menu.dw_context_help_id = info.dw_context_help_id;
    }
    if (info.f_mask & MIM_MENUDATA) != 0 {
        menu.dw_menu_data = info.dw_menu_data;
    }
}

fn extract_menu_item_text(mii: &MenuItemInfoW) -> Option<String> {
    let wants_string = (mii.f_mask & MIIM_STRING) != 0
        || ((mii.f_mask & MIIM_TYPE) != 0
            && (mii.f_type & (MFT_BITMAP | MFT_SEPARATOR | MFT_OWNERDRAW)) == 0);
    if !wants_string || mii.dw_type_data < 0x10000 {
        return None;
    }
    // SAFETY: Caller verified guest pointer >= 0x10000 for UTF-16LE menu item text.
    unsafe { read_wstr_bounded(mii.dw_type_data as *const u16, 512) }
}

fn apply_menu_item_update(item: &mut TrackedMenuItem, mii: &MenuItemInfoW, text: Option<String>) {
    if (mii.f_mask & (MIIM_FTYPE | MIIM_TYPE)) != 0 {
        item.f_type = mii.f_type;
    }
    if (mii.f_mask & MIIM_STATE) != 0 {
        item.f_state = mii.f_state;
    }
    if (mii.f_mask & MIIM_ID) != 0 {
        item.w_id = mii.w_id;
    }
    if (mii.f_mask & MIIM_SUBMENU) != 0 {
        item.h_sub_menu = mii.h_sub_menu;
    }
    if (mii.f_mask & MIIM_CHECKMARKS) != 0 {
        item.hbmp_checked = mii.hbmp_checked;
        item.hbmp_unchecked = mii.hbmp_unchecked;
    }
    if (mii.f_mask & MIIM_DATA) != 0 {
        item.dw_item_data = mii.dw_item_data;
    }
    if (mii.f_mask & MIIM_BITMAP) != 0 {
        item.hbmp_item = mii.hbmp_item;
    }
    if let Some(s) = text {
        item.text = Some(s);
    }
}

fn translate_vk_to_char(w_virt_key: u32, key_state: &[u8; 256]) -> Option<char> {
    let vk = u16::try_from(w_virt_key).ok()?;
    let shift = ((key_state[VK_SHIFT as usize]
        | key_state[VK_LSHIFT as usize]
        | key_state[VK_RSHIFT as usize])
        & 0x80)
        != 0;
    let ctrl = ((key_state[VK_CONTROL as usize]
        | key_state[VK_LCONTROL as usize]
        | key_state[VK_RCONTROL as usize])
        & 0x80)
        != 0;
    let alt = ((key_state[VK_MENU as usize]
        | key_state[VK_LMENU as usize]
        | key_state[VK_RMENU as usize])
        & 0x80)
        != 0;
    let caps = (key_state[VK_CAPITAL as usize] & 0x01) != 0;
    let numlock = (key_state[VK_NUMLOCK as usize] & 0x01) != 0;

    if alt && !ctrl {
        return None;
    }
    if ctrl && !alt {
        if (b'A' as u16..=b'Z' as u16).contains(&vk) {
            return Some(((vk as u8) - b'A' + 1) as char);
        }
        return None;
    }
    if (VK_NUMPAD0..=VK_NUMPAD9).contains(&vk) {
        if !numlock || shift {
            return None;
        }
        return Some(char::from(b'0' + ((vk - VK_NUMPAD0) as u8)));
    }
    if vk == VK_DECIMAL {
        return (numlock && !shift).then_some('.');
    }
    if (b'A' as u16..=b'Z' as u16).contains(&vk) {
        let base = vk as u8;
        let ch = if shift ^ caps {
            base
        } else {
            base.to_ascii_lowercase()
        };
        return Some(char::from(ch));
    }

    let (unshifted, shifted) = match vk {
        0x30 => ('0', ')'),
        0x31 => ('1', '!'),
        0x32 => ('2', '@'),
        0x33 => ('3', '#'),
        0x34 => ('4', '$'),
        0x35 => ('5', '%'),
        0x36 => ('6', '^'),
        0x37 => ('7', '&'),
        0x38 => ('8', '*'),
        0x39 => ('9', '('),
        VK_SPACE => (' ', ' '),
        VK_RETURN => ('\r', '\r'),
        VK_BACK => ('\x08', '\x08'),
        VK_TAB => ('\t', '\t'),
        VK_ESCAPE => ('\x1B', '\x1B'),
        VK_MULTIPLY => ('*', '*'),
        VK_ADD => ('+', '+'),
        VK_SUBTRACT => ('-', '-'),
        VK_DIVIDE => ('/', '/'),
        VK_OEM_1 => (';', ':'),
        VK_OEM_PLUS => ('=', '+'),
        VK_OEM_COMMA => (',', '<'),
        VK_OEM_MINUS => ('-', '_'),
        VK_OEM_PERIOD => ('.', '>'),
        VK_OEM_2 => ('/', '?'),
        VK_OEM_3 => ('`', '~'),
        VK_OEM_4 => ('[', '{'),
        VK_OEM_5 => ('\\', '|'),
        VK_OEM_6 => (']', '}'),
        VK_OEM_7 => ('\'', '"'),
        VK_OEM_102 => ('\\', '|'),
        _ => return None,
    };
    Some(if shift { shifted } else { unshifted })
}

// ---- Win64 ABI Exports (`user32.dll`) ----

win64_abi_fn!(hle_physical_to_logical_point_for_per_monitor_dpi(
    h_wnd: *mut c_void,
    lp_point: *mut Point,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .physical_to_logical_point_for_per_monitor_dpi(h_wnd, lp_point)
    }
});

win64_abi_fn!(hle_post_thread_message_w(
    id_thread: u32,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .post_thread_message_w(id_thread, msg, w_param, l_param)
});

win64_abi_fn!(hle_register_clipboard_format_a(lpsz_format: *const u8) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .register_clipboard_format_a(lpsz_format)
    }
});

win64_abi_fn!(hle_register_device_notification_w(
    h_recipient: *mut c_void,
    notification_filter: *const c_void,
    flags: u32,
) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .register_device_notification_w(h_recipient, notification_filter, flags)
    }
});

win64_abi_fn!(hle_register_touch_window(hwnd: *mut c_void, ul_flags: u32) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .register_touch_window(hwnd, ul_flags)
});

win64_abi_fn!(hle_remove_menu(h_menu: *mut c_void, u_position: u32, u_flags: u32) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .remove_menu(h_menu, u_position, u_flags)
});

win64_abi_fn!(hle_send_input(
    c_inputs: u32,
    p_inputs: *const Win64Input,
    cb_size: i32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .send_input(c_inputs, p_inputs, cb_size)
    }
});

win64_abi_fn!(hle_set_menu_info(h_menu: *mut c_void, lpcmi: *const MenuInfo) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .set_menu_info(h_menu, lpcmi)
    }
});

win64_abi_fn!(hle_set_menu_item_info_w(
    h_menu: *mut c_void,
    item: u32,
    f_by_position: i32,
    lpmii: *const MenuItemInfoW,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .set_menu_item_info_w(h_menu, item, f_by_position, lpmii)
    }
});

win64_abi_fn!(hle_set_window_display_affinity(h_wnd: *mut c_void, dw_affinity: u32) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .set_window_display_affinity(h_wnd, dw_affinity)
});

win64_abi_fn!(hle_set_window_rgn(
    h_wnd: *mut c_void,
    h_rgn: *mut c_void,
    b_redraw: i32,
) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .set_window_rgn(h_wnd, h_rgn, b_redraw)
});

win64_abi_fn!(hle_set_windows_hook_ex_a(
    id_hook: i32,
    lpfn: usize,
    h_mod: *mut c_void,
    dw_thread_id: u32,
) -> *mut c_void {
    default_os_ext()
        .godot_user32_final_n_z
        .set_windows_hook_ex_a(id_hook, lpfn, h_mod, dw_thread_id)
});

win64_abi_fn!(hle_system_parameters_info_a(
    ui_action: u32,
    ui_param: u32,
    pv_param: *mut c_void,
    f_win_ini: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .system_parameters_info_a(ui_action, ui_param, pv_param, f_win_ini)
    }
});

win64_abi_fn!(hle_to_unicode_ex(
    w_virt_key: u32,
    w_scan_code: u32,
    lp_key_state: *const u8,
    pwsz_buff: *mut u16,
    cch_buff: i32,
    w_flags: u32,
    dwhkl: *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext().godot_user32_final_n_z.to_unicode_ex(
            w_virt_key,
            w_scan_code,
            lp_key_state,
            pwsz_buff,
            cch_buff,
            w_flags,
            dwhkl,
        )
    }
});

win64_abi_fn!(hle_track_popup_menu_ex(
    h_menu: *mut c_void,
    u_flags: u32,
    x: i32,
    y: i32,
    hwnd: *mut c_void,
    lptpm: *const TpmParams,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_final_n_z
            .track_popup_menu_ex(h_menu, u_flags, x, y, hwnd, lptpm)
    }
});

win64_abi_fn!(hle_unhook_windows_hook_ex(hhk: *mut c_void) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .unhook_windows_hook_ex(hhk)
});

win64_abi_fn!(hle_unregister_device_notification(handle: *mut c_void) -> i32 {
    default_os_ext()
        .godot_user32_final_n_z
        .unregister_device_notification(handle)
});

win64_abi_fn!(hle_window_from_dc(h_dc: *mut c_void) -> *mut c_void {
    default_os_ext().godot_user32_final_n_z.window_from_dc(h_dc)
});

win64_abi_fn!(hle_window_from_point(point: Point) -> *mut c_void {
    default_os_ext()
        .godot_user32_final_n_z
        .window_from_point(point)
});

/// Resolves an `extern "win64"` export pointer for `(dll, sym)` when `dll == "user32.dll"`.
#[must_use]
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    if dll != USER32_DLL {
        return None;
    }
    let addr: usize = match sym {
        "PhysicalToLogicalPointForPerMonitorDPI" => {
            hle_physical_to_logical_point_for_per_monitor_dpi as *const () as usize
        }
        "PostThreadMessageW" => hle_post_thread_message_w as *const () as usize,
        "RegisterClipboardFormatA" => hle_register_clipboard_format_a as *const () as usize,
        "RegisterDeviceNotificationW" => hle_register_device_notification_w as *const () as usize,
        "RegisterTouchWindow" => hle_register_touch_window as *const () as usize,
        "RemoveMenu" => hle_remove_menu as *const () as usize,
        "SendInput" => hle_send_input as *const () as usize,
        "SetMenuInfo" => hle_set_menu_info as *const () as usize,
        "SetMenuItemInfoW" => hle_set_menu_item_info_w as *const () as usize,
        "SetWindowDisplayAffinity" => hle_set_window_display_affinity as *const () as usize,
        "SetWindowRgn" => hle_set_window_rgn as *const () as usize,
        "SetWindowsHookExA" => hle_set_windows_hook_ex_a as *const () as usize,
        "SystemParametersInfoA" => hle_system_parameters_info_a as *const () as usize,
        "ToUnicodeEx" => hle_to_unicode_ex as *const () as usize,
        "TrackPopupMenuEx" => hle_track_popup_menu_ex as *const () as usize,
        "UnhookWindowsHookEx" => hle_unhook_windows_hook_ex as *const () as usize,
        "UnregisterDeviceNotification" => hle_unregister_device_notification as *const () as usize,
        "WindowFromDC" => hle_window_from_dc as *const () as usize,
        "WindowFromPoint" => hle_window_from_point as *const () as usize,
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

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "godot-user32-final-n-z-tests",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_19_user32_final_n_z_symbols() {
        let expected = [
            "PhysicalToLogicalPointForPerMonitorDPI",
            "PostThreadMessageW",
            "RegisterClipboardFormatA",
            "RegisterDeviceNotificationW",
            "RegisterTouchWindow",
            "RemoveMenu",
            "SendInput",
            "SetMenuInfo",
            "SetMenuItemInfoW",
            "SetWindowDisplayAffinity",
            "SetWindowRgn",
            "SetWindowsHookExA",
            "SystemParametersInfoA",
            "ToUnicodeEx",
            "TrackPopupMenuEx",
            "UnhookWindowsHookEx",
            "UnregisterDeviceNotification",
            "WindowFromDC",
            "WindowFromPoint",
        ];
        assert_eq!(expected.len(), 19);
        for sym in expected {
            assert!(
                matches!(sym.chars().next(), Some('N'..='Z')),
                "symbol {sym} must start with N-Z"
            );
            let res = classify_import(
                "user32.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                },
            );
            assert_eq!(res, ImportResolution::HleImplemented, "user32.dll!{sym}");
            assert!(
                lookup_win64_os_export("user32.dll", sym).is_some(),
                "missing lookup_win64_os_export for user32.dll!{sym}"
            );
        }
    }

    #[test]
    fn physical_to_logical_dpi_and_touch_affinity_rgn_validate_hwnd() {
        let st = GodotUser32FinalNZState::new();
        let hwnd_val = 0x30_0001u64;
        let hwnd = hwnd_val as usize as *mut c_void;
        let bad_hwnd = 0xDEADusize as *mut c_void;
        st.register_standalone_window(hwnd_val, TrackedWindowGeom::default());

        unsafe {
            assert_eq!(
                st.physical_to_logical_point_for_per_monitor_dpi(hwnd, ptr::null_mut()),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            let mut pt = Point { x: 200, y: -100 };
            assert_eq!(
                st.physical_to_logical_point_for_per_monitor_dpi(bad_hwnd, &mut pt),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

            // Null HWND is explicitly optional per Windows SDK and uses 96 DPI identity.
            assert_eq!(
                st.physical_to_logical_point_for_per_monitor_dpi(ptr::null_mut(), &mut pt),
                1
            );
            assert_eq!(pt, Point { x: 200, y: -100 });

            st.set_window_dpi(hwnd_val, 192);
            assert_eq!(
                st.physical_to_logical_point_for_per_monitor_dpi(hwnd, &mut pt),
                1
            );
            assert_eq!(pt, Point { x: 100, y: -50 });
        }

        // RegisterTouchWindow
        assert_eq!(st.register_touch_window(bad_hwnd, TWF_FINETOUCH), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
        assert_eq!(st.register_touch_window(hwnd, 0x100), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            st.register_touch_window(hwnd, TWF_FINETOUCH | TWF_WANTPALM),
            1
        );
        assert_eq!(
            st.touch_window_flags(hwnd_val),
            Some(TWF_FINETOUCH | TWF_WANTPALM)
        );

        // SetWindowDisplayAffinity
        assert_eq!(st.set_window_display_affinity(bad_hwnd, WDA_MONITOR), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
        assert_eq!(st.set_window_display_affinity(hwnd, 0x99), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            st.set_window_display_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE),
            1
        );
        assert_eq!(
            st.window_display_affinity(hwnd_val),
            Some(WDA_EXCLUDEFROMCAPTURE)
        );

        // SetWindowRgn
        let rgn = 0x5247_0001usize as *mut c_void;
        assert_eq!(st.set_window_rgn(bad_hwnd, rgn, 1), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
        assert_eq!(st.set_window_rgn(hwnd, rgn, 1), 1);
        assert_eq!(st.window_region(hwnd_val), Some(rgn as usize));
        assert_eq!(st.set_window_rgn(hwnd, ptr::null_mut(), 1), 1);
        assert_eq!(st.window_region(hwnd_val), None);

        // Destruction cleans up touch/affinity/rgn state.
        assert_eq!(st.set_window_rgn(hwnd, rgn, 1), 1);
        st.note_window_destroyed(hwnd_val);
        assert_eq!(st.touch_window_flags(hwnd_val), None);
        assert_eq!(st.window_display_affinity(hwnd_val), None);
        assert_eq!(st.window_region(hwnd_val), None);
    }

    #[test]
    fn post_thread_message_w_enqueues_filters_and_rejects_tid_zero() {
        let st = GodotUser32FinalNZState::new();
        assert_eq!(st.post_thread_message_w(0, 0x0400, 1, 2), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_THREAD_ID);

        assert_eq!(st.post_thread_message_w(77, 0x0401, 11, -5), 1);
        assert_eq!(st.post_thread_message_w(77, 0x0402, 22, 99), 1);
        assert_eq!(st.queued_thread_message_count(77), 2);

        // Peek without removal leaves message queued.
        let peeked = st.pop_thread_message(77, 0x0402, 0x0402, false).unwrap();
        assert_eq!(peeked.message, 0x0402);
        assert_eq!(peeked.w_param, 22);
        assert_eq!(st.queued_thread_message_count(77), 2);

        let removed = st.pop_thread_message(77, 0x0402, 0x0402, true).unwrap();
        assert_eq!(removed.l_param, 99);
        assert_eq!(st.queued_thread_message_count(77), 1);

        let first = st.pop_thread_message(77, 0, 0, true).unwrap();
        assert_eq!(first.message, 0x0401);
        assert_eq!(st.queued_thread_message_count(77), 0);
    }

    #[test]
    fn clipboard_format_and_device_notification_lifecycle() {
        let st = GodotUser32FinalNZState::new();
        let hwnd_val = 0x30_0002u64;
        let hwnd = hwnd_val as usize as *mut c_void;
        st.register_standalone_window(hwnd_val, TrackedWindowGeom::default());

        unsafe {
            assert_eq!(st.register_clipboard_format_a(ptr::null()), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.register_clipboard_format_a(c"".as_ptr().cast()), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            let fmt1 = st.register_clipboard_format_a(c"CF_GODOT_TEXT".as_ptr().cast());
            let fmt1_ci = st.register_clipboard_format_a(c"cf_godot_text".as_ptr().cast());
            let fmt2 = st.register_clipboard_format_a(c"HTML Format".as_ptr().cast());
            assert!((0xC000..=0xFFFF).contains(&fmt1));
            assert_eq!(fmt1, fmt1_ci);
            assert_ne!(fmt1, fmt2);
            assert_eq!(
                st.registered_clipboard_format_name(fmt1).as_deref(),
                Some("CF_GODOT_TEXT")
            );
        }

        // RegisterDeviceNotificationW / UnregisterDeviceNotification
        let mut filter = [0u8; 32];
        let hdr = DevBroadcastHdr {
            dbch_size: 32,
            dbch_devicetype: DBT_DEVTYP_DEVICEINTERFACE,
            dbch_reserved: 0,
        };
        unsafe {
            ptr::copy_nonoverlapping(
                (&raw const hdr).cast::<u8>(),
                filter.as_mut_ptr(),
                std::mem::size_of::<DevBroadcastHdr>(),
            );

            assert!(st
                .register_device_notification_w(
                    ptr::null_mut(),
                    filter.as_ptr().cast(),
                    DEVICE_NOTIFY_WINDOW_HANDLE,
                )
                .is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

            assert!(st
                .register_device_notification_w(hwnd, ptr::null(), DEVICE_NOTIFY_WINDOW_HANDLE,)
                .is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            assert!(st
                .register_device_notification_w(hwnd, filter.as_ptr().cast(), 0x8000)
                .is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            let h_dev = st.register_device_notification_w(
                hwnd,
                filter.as_ptr().cast(),
                DEVICE_NOTIFY_WINDOW_HANDLE | DEVICE_NOTIFY_ALL_INTERFACE_CLASSES,
            );
            assert!(!h_dev.is_null());
            assert_eq!(st.active_device_notification_count(), 1);

            assert_eq!(st.unregister_device_notification(ptr::null_mut()), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(st.unregister_device_notification(h_dev), 1);
            assert_eq!(st.active_device_notification_count(), 0);
            assert_eq!(st.unregister_device_notification(h_dev), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn menu_info_item_info_remove_and_track_popup_roundtrip() {
        let st = GodotUser32FinalNZState::new();
        let rec = test_recorder();
        let windows = Arc::new(WindowRuntime::new());
        st.attach_windows(Arc::clone(&windows));
        let hwnd_val = windows
            .create_window_ex(false, CreateWindowDesc::default(), &rec)
            .unwrap();
        let hwnd = hwnd_val as usize as *mut c_void;

        let sub_menu = 0x4D4E_0002usize as *mut c_void;
        let h_menu = 0x4D4E_0001usize as *mut c_void;
        st.register_standalone_menu(sub_menu, Vec::new());
        st.register_standalone_menu(
            h_menu,
            vec![
                TrackedMenuItem {
                    w_id: 1001,
                    h_sub_menu: sub_menu as usize,
                    text: Some("Open".to_owned()),
                    ..TrackedMenuItem::default()
                },
                TrackedMenuItem {
                    w_id: 1002,
                    text: Some("Quit".to_owned()),
                    ..TrackedMenuItem::default()
                },
            ],
        );

        let mi = MenuInfo {
            cb_size: std::mem::size_of::<MenuInfo>() as u32,
            f_mask: MIM_STYLE | MIM_MAXHEIGHT | MIM_MENUDATA | MIM_APPLYTOSUBMENUS,
            dw_style: 0x0800_0000,
            cy_max: 240,
            hbr_back: 0,
            dw_context_help_id: 0,
            dw_menu_data: 0xCAFE,
        };
        unsafe {
            assert_eq!(st.set_menu_info(ptr::null_mut(), &mi), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_MENU_HANDLE);
            assert_eq!(st.set_menu_info(h_menu, ptr::null()), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.set_menu_info(h_menu, &mi), 1);
        }
        let snap = st.menu_snapshot(h_menu).unwrap();
        assert_eq!(snap.cy_max, 240);
        assert_eq!(snap.dw_menu_data, 0xCAFE);
        assert_eq!(st.menu_snapshot(sub_menu).unwrap().dw_menu_data, 0xCAFE);

        // SetMenuItemInfoW updates text, state, and ID.
        let new_label = wide_z("Open Project");
        let mii = MenuItemInfoW {
            cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
            f_mask: MIIM_STRING | MIIM_STATE | MIIM_DATA,
            f_state: 0x0008,
            dw_item_data: 0x1234,
            dw_type_data: new_label.as_ptr() as usize,
            cch: 12,
            ..MenuItemInfoW::default()
        };
        unsafe {
            assert_eq!(st.set_menu_item_info_w(h_menu, 1001, 0, &mii), 1);
            assert_eq!(st.set_menu_item_info_w(h_menu, 9999, 0, &mii), 0);
            assert_eq!(st.last_error(), ERROR_MENU_ITEM_NOT_FOUND);
        }
        let snap = st.menu_snapshot(h_menu).unwrap();
        assert_eq!(snap.items[0].text.as_deref(), Some("Open Project"));
        assert_eq!(snap.items[0].f_state, 0x0008);
        assert_eq!(snap.items[0].dw_item_data, 0x1234);

        // TrackPopupMenuEx: non-blocking cancel default + queued selection + WM_COMMAND posting.
        let tpm = TpmParams {
            cb_size: std::mem::size_of::<TpmParams>() as u32,
            rc_exclude: [0, 0, 100, 30],
        };
        unsafe {
            assert_eq!(
                st.track_popup_menu_ex(h_menu, TPM_RETURNCMD, 10, 20, hwnd, &tpm),
                0
            );
            assert_eq!(
                st.track_popup_menu_ex(h_menu, 0, 10, 20, hwnd, ptr::null()),
                1
            );
            st.queue_popup_menu_selection(hwnd_val, 1002);
            assert_eq!(
                st.track_popup_menu_ex(h_menu, TPM_RETURNCMD, 10, 20, hwnd, &tpm),
                1002
            );
            st.queue_popup_menu_selection(hwnd_val, 1001);
            assert_eq!(
                st.track_popup_menu_ex(h_menu, 0, 10, 20, hwnd, ptr::null()),
                1
            );
        }
        let cmd_msg = windows
            .peek_message_a(hwnd_val, WM_COMMAND, WM_COMMAND, 1, &rec)
            .expect("WM_COMMAND queued");
        assert_eq!(cmd_msg.wparam, 1001);

        // RemoveMenu by position removes item without destroying `sub_menu`.
        assert_eq!(st.remove_menu(h_menu, 0, MF_BYPOSITION), 1);
        assert_eq!(st.menu_snapshot(h_menu).unwrap().items.len(), 1);
        assert!(st.menu_snapshot(sub_menu).is_some());
        assert_eq!(st.remove_menu(h_menu, 99, MF_BYPOSITION), 0);
        assert_eq!(st.last_error(), ERROR_MENU_ITEM_NOT_FOUND);

        // Externally created cross-module HMENU (>= 0x10000) is adopted seamlessly.
        let external_menu = 0x4D4E_9999usize as *mut c_void;
        unsafe {
            assert_eq!(st.set_menu_info(external_menu, &mi), 1);
            assert_eq!(st.set_menu_item_info_w(external_menu, 55, 0, &mii), 1);
        }
        assert_eq!(st.remove_menu(external_menu, 55, MF_BYCOMMAND), 1);
        st.note_menu_destroyed(external_menu);
        assert_eq!(st.remove_menu(external_menu, 55, MF_BYCOMMAND), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_MENU_HANDLE);
    }

    #[test]
    fn send_input_hooks_spi_and_to_unicode_ex_work() {
        let st = GodotUser32FinalNZState::new();

        // SendInput
        let inputs = [
            Win64Input {
                input_type: INPUT_KEYBOARD,
                payload: InputPayload {
                    ki: KeybdInput {
                        w_vk: b'A' as u16,
                        w_scan: 0x1E,
                        dw_flags: 0,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            },
            Win64Input {
                input_type: INPUT_MOUSE,
                payload: InputPayload {
                    mi: MouseInput {
                        dx: 32_768,
                        dy: 32_768,
                        mouse_data: 0,
                        dw_flags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            },
        ];
        unsafe {
            assert_eq!(st.send_input(1, inputs.as_ptr(), 24), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.send_input(0, ptr::null(), 40), 0);
            assert_eq!(st.last_error(), 0);
            assert_eq!(st.send_input(2, inputs.as_ptr(), 40), 2);
            assert_eq!(st.sent_input_count(), 2);
            assert!(st.synthetic_key_down(b'A'));
            assert_eq!(st.synthetic_cursor_pos(), (960, 540));

            let keyup = Win64Input {
                input_type: INPUT_KEYBOARD,
                payload: InputPayload {
                    ki: KeybdInput {
                        w_vk: b'A' as u16,
                        w_scan: 0x1E,
                        dw_flags: KEYEVENTF_KEYUP,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            };
            assert_eq!(st.send_input(1, &keyup, 40), 1);
            assert!(!st.synthetic_key_down(b'A'));
        }

        // SetWindowsHookExA / UnhookWindowsHookEx
        let hook_fn = 0x1_4000_1000usize;
        let h_mod = 0x1_4000_0000usize as *mut c_void;
        assert!(st.set_windows_hook_ex_a(99, hook_fn, h_mod, 1).is_null());
        assert_eq!(st.last_error(), ERROR_INVALID_HOOK_FILTER);
        assert!(st
            .set_windows_hook_ex_a(WH_KEYBOARD_LL, 0, h_mod, 0)
            .is_null());
        assert_eq!(st.last_error(), ERROR_INVALID_FILTER_PROC);
        assert!(st
            .set_windows_hook_ex_a(5, hook_fn, ptr::null_mut(), 0)
            .is_null());
        assert_eq!(st.last_error(), ERROR_HOOK_NEEDS_HMOD);

        let hhk = st.set_windows_hook_ex_a(WH_MOUSE_LL, hook_fn, ptr::null_mut(), 0);
        assert!(!hhk.is_null());
        assert_eq!(st.active_hook_count(), 1);
        assert_eq!(st.unhook_windows_hook_ex(hhk), 1);
        assert_eq!(st.active_hook_count(), 0);
        assert_eq!(st.unhook_windows_hook_ex(hhk), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_HOOK_HANDLE);

        // SystemParametersInfoA
        unsafe {
            let mut work = [0i32; 4];
            assert_eq!(
                st.system_parameters_info_a(SPI_GETWORKAREA, 0, work.as_mut_ptr().cast(), 0),
                1
            );
            assert_eq!(work, [0, 0, 1920, 1080]);

            let new_work = [10, 20, 1290, 740];
            assert_eq!(
                st.system_parameters_info_a(
                    SPI_SETWORKAREA,
                    0,
                    new_work.as_ptr().cast_mut().cast(),
                    0
                ),
                1
            );
            assert_eq!(
                st.system_parameters_info_a(SPI_GETWORKAREA, 0, work.as_mut_ptr().cast(), 0),
                1
            );
            assert_eq!(work, new_work);

            let mut lines = 0u32;
            assert_eq!(
                st.system_parameters_info_a(SPI_SETWHEELSCROLLLINES, 6, ptr::null_mut(), 0),
                1
            );
            assert_eq!(
                st.system_parameters_info_a(SPI_GETWHEELSCROLLLINES, 0, (&raw mut lines).cast(), 0),
                1
            );
            assert_eq!(lines, 6);

            let mut mouse_speed = 0u32;
            assert_eq!(
                st.system_parameters_info_a(SPI_SETMOUSESPEED, 0, 14usize as *mut c_void, 0),
                1
            );
            assert_eq!(
                st.system_parameters_info_a(SPI_GETMOUSESPEED, 0, (&raw mut mouse_speed).cast(), 0),
                1
            );
            assert_eq!(mouse_speed, 14);
        }

        // ToUnicodeEx (including Shift, CapsLock, Ctrl+C, NumLock, and invalid buffers)
        let mut ks = [0u8; 256];
        let mut out = [0u16; 8];
        unsafe {
            assert_eq!(
                st.to_unicode_ex(
                    b'A' as u32,
                    0x1E,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    0,
                    0,
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                st.to_unicode_ex(
                    b'A' as u32,
                    0x1E,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    8,
                    0,
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(out[0], u16::from(b'a'));

            ks[VK_CAPITAL as usize] = 0x01;
            assert_eq!(
                st.to_unicode_ex(
                    b'A' as u32,
                    0x1E,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    8,
                    0,
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(out[0], u16::from(b'A'));
            ks[VK_CAPITAL as usize] = 0;

            ks[VK_SHIFT as usize] = 0x80;
            assert_eq!(
                st.to_unicode_ex(
                    b'A' as u32,
                    0x1E,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    8,
                    0,
                    0x0409_0409usize as *mut c_void,
                ),
                1
            );
            assert_eq!(out[0], u16::from(b'A'));
            assert_eq!(
                st.to_unicode_ex(
                    b'2' as u32,
                    0x03,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    8,
                    0,
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(out[0], u16::from(b'@'));
            ks[VK_SHIFT as usize] = 0;

            ks[VK_CONTROL as usize] = 0x80;
            assert_eq!(
                st.to_unicode_ex(
                    b'C' as u32,
                    0x2E,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    8,
                    0,
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(out[0], 3);
            ks[VK_CONTROL as usize] = 0;

            ks[VK_NUMLOCK as usize] = 0x01;
            assert_eq!(
                st.to_unicode_ex(
                    u32::from(VK_NUMPAD0 + 7),
                    0x47,
                    ks.as_ptr(),
                    out.as_mut_ptr(),
                    8,
                    0,
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(out[0], u16::from(b'7'));
        }

        // Additional SPI structs & invalid pointer checks
        unsafe {
            assert_eq!(
                st.system_parameters_info_a(SPI_GETWORKAREA, 0, ptr::null_mut(), 0),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            let mut anim = AnimationInfo {
                cb_size: std::mem::size_of::<AnimationInfo>() as u32,
                i_min_animate: 1,
            };
            assert_eq!(
                st.system_parameters_info_a(SPI_GETANIMATION, 0, (&raw mut anim).cast(), 0),
                1
            );
            assert_eq!(anim.i_min_animate, 0);

            let mut hc = HighContrastA {
                cb_size: std::mem::size_of::<HighContrastA>() as u32,
                dw_flags: 1,
                lpsz_default_scheme: 123,
            };
            assert_eq!(
                st.system_parameters_info_a(SPI_GETHIGHCONTRAST, 0, (&raw mut hc).cast(), 0),
                1
            );
            assert_eq!(hc.dw_flags, 0);
            assert_eq!(hc.lpsz_default_scheme, 0);

            let mut wall = [b'X'; 8];
            assert_eq!(
                st.system_parameters_info_a(SPI_GETDESKWALLPAPER, 8, wall.as_mut_ptr().cast(), 0),
                1
            );
            assert_eq!(wall[0], 0);
        }
    }

    #[test]
    fn window_from_dc_and_window_from_point_and_win64_abi_exports() {
        let st = GodotUser32FinalNZState::new();
        let rec = test_recorder();
        let windows = Arc::new(WindowRuntime::new());
        st.attach_windows(Arc::clone(&windows));

        let parent_id = windows
            .create_window_ex(
                false,
                CreateWindowDesc {
                    x: 100,
                    y: 100,
                    width: 800,
                    height: 600,
                    style: 0x10CF_0000,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .unwrap();
        st.note_window_created(parent_id, 100, 100, 800, 600, true, 0);

        let child_id = windows
            .create_window_ex(
                false,
                CreateWindowDesc {
                    x: 200,
                    y: 200,
                    width: 150,
                    height: 120,
                    style: 0x10CF_0000,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .unwrap();
        st.note_window_created(child_id, 200, 200, 150, 120, true, parent_id);

        // WindowFromDC roundtrip & cleanup
        let hdc = st.acquire_window_dc(parent_id);
        assert!(!hdc.is_null());
        assert_eq!(st.window_from_dc(hdc), parent_id as usize as *mut c_void);
        assert!(st.window_from_dc(ptr::null_mut()).is_null());
        assert!(st.release_window_dc(hdc));
        assert!(st.window_from_dc(hdc).is_null());

        // WindowFromPoint hit-testing, child preference, SetWindowPos update, and visibility
        assert_eq!(
            st.window_from_point(Point { x: 150, y: 150 }),
            parent_id as usize as *mut c_void
        );
        assert_eq!(
            st.window_from_point(Point { x: 250, y: 250 }),
            child_id as usize as *mut c_void
        );
        assert!(st.window_from_point(Point { x: 50, y: 50 }).is_null());

        st.note_window_pos(child_id, 400, 400, 100, 100, 0);
        assert_eq!(
            st.window_from_point(Point { x: 250, y: 250 }),
            parent_id as usize as *mut c_void
        );
        assert_eq!(
            st.window_from_point(Point { x: 450, y: 450 }),
            child_id as usize as *mut c_void
        );

        let keep = SWP_NOMOVE | SWP_NOSIZE;
        st.note_window_pos(child_id, 0, 0, 0, 0, keep | SWP_HIDEWINDOW);
        assert!(!windows.window_state(child_id).unwrap().visible);
        st.note_window_pos(child_id, 0, 0, 0, 0, keep | SWP_SHOWWINDOW);
        assert!(windows.window_state(child_id).unwrap().visible);

        let _ = windows.show_window(child_id, SW_HIDE, &rec);
        st.note_window_visibility(child_id, false);
        assert_eq!(
            st.window_from_point(Point { x: 450, y: 450 }),
            parent_id as usize as *mut c_void
        );
        let _ = windows.show_window(child_id, SW_SHOW, &rec);
        st.note_window_visibility(child_id, true);

        // Win64 ABI dispatch check across ALL 19 exported symbols
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let def = default_os_ext();
        let abi_hwnd_val = 0x88_0001u64;
        let abi_hwnd = abi_hwnd_val as usize as *mut c_void;
        def.godot_user32_final_n_z.register_standalone_window(
            abi_hwnd_val,
            TrackedWindowGeom {
                x: 10,
                y: 20,
                width: 300,
                height: 200,
                visible: true,
                parent: 0,
                z_order: 9999,
                is_standalone: true,
            },
        );
        def.godot_user32_final_n_z.set_window_dpi(abi_hwnd_val, 192);

        let abi_p2l: abi_fn!(fn(*mut c_void, *mut Point) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "PhysicalToLogicalPointForPerMonitorDPI")
                    .unwrap() as usize,
            )
        };
        let abi_post_tid: abi_fn!(fn(u32, u32, usize, isize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "PostThreadMessageW").unwrap() as usize,
            )
        };
        let abi_reg_fmt: abi_fn!(fn(*const u8) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RegisterClipboardFormatA").unwrap() as usize,
            )
        };
        let abi_reg_dev: abi_fn!(fn(*mut c_void, *const c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RegisterDeviceNotificationW").unwrap()
                    as usize,
            )
        };
        let abi_unreg_dev: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "UnregisterDeviceNotification").unwrap()
                    as usize,
            )
        };
        let abi_reg_touch: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RegisterTouchWindow").unwrap() as usize,
            )
        };
        let abi_set_menu_info: abi_fn!(fn(*mut c_void, *const MenuInfo) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetMenuInfo").unwrap() as usize
            )
        };
        let abi_set_menu_item: abi_fn!(fn(*mut c_void, u32, i32, *const MenuItemInfoW) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetMenuItemInfoW").unwrap() as usize,
            )
        };
        let abi_track_menu: abi_fn!(
            fn(*mut c_void, u32, i32, i32, *mut c_void, *const TpmParams) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "TrackPopupMenuEx").unwrap() as usize,
            )
        };
        let abi_remove_menu: abi_fn!(fn(*mut c_void, u32, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "RemoveMenu").unwrap() as usize)
        };
        let abi_send_input: abi_fn!(fn(u32, *const Win64Input, i32) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "SendInput").unwrap() as usize)
        };
        let abi_set_affinity: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetWindowDisplayAffinity").unwrap() as usize,
            )
        };
        let abi_set_rgn: abi_fn!(fn(*mut c_void, *mut c_void, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetWindowRgn").unwrap() as usize,
            )
        };
        let abi_set_hook: abi_fn!(fn(i32, usize, *mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetWindowsHookExA").unwrap() as usize,
            )
        };
        let abi_unhook: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "UnhookWindowsHookEx").unwrap() as usize,
            )
        };
        let abi_spi: abi_fn!(fn(u32, u32, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SystemParametersInfoA").unwrap() as usize,
            )
        };
        let abi_to_unicode_ex: abi_fn!(
            fn(u32, u32, *const u8, *mut u16, i32, u32, *mut c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "ToUnicodeEx").unwrap() as usize
            )
        };
        let abi_win_dc: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "WindowFromDC").unwrap() as usize,
            )
        };
        let abi_win_pt: abi_fn!(fn(Point) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "WindowFromPoint").unwrap() as usize,
            )
        };

        unsafe {
            let mut pt = Point { x: 400, y: 200 };
            assert_eq!(abi_p2l(abi_hwnd, &mut pt), 1);
            assert_eq!(pt, Point { x: 200, y: 100 });

            assert_eq!(abi_post_tid(901, 0x0410, 7, 8), 1);
            assert!(def
                .godot_user32_final_n_z
                .pop_thread_message(901, 0x0410, 0x0410, true)
                .is_some());

            assert!((0xC000..=0xFFFF).contains(&abi_reg_fmt(c"AL_ABI_FMT".as_ptr().cast())));

            let hdr = DevBroadcastHdr {
                dbch_size: 12,
                dbch_devicetype: 0,
                dbch_reserved: 0,
            };
            let hdev = abi_reg_dev(
                abi_hwnd,
                (&raw const hdr).cast(),
                DEVICE_NOTIFY_WINDOW_HANDLE,
            );
            assert!(!hdev.is_null());
            assert_eq!(abi_unreg_dev(hdev), 1);

            assert_eq!(abi_reg_touch(abi_hwnd, TWF_FINETOUCH), 1);

            let abi_menu = 0x4D4E_8801usize as *mut c_void;
            def.godot_user32_final_n_z.register_standalone_menu(
                abi_menu,
                vec![TrackedMenuItem {
                    w_id: 77,
                    text: Some("Item".to_owned()),
                    ..TrackedMenuItem::default()
                }],
            );
            let mi = MenuInfo {
                cb_size: std::mem::size_of::<MenuInfo>() as u32,
                f_mask: MIM_MAXHEIGHT,
                cy_max: 180,
                ..MenuInfo::default()
            };
            assert_eq!(abi_set_menu_info(abi_menu, &mi), 1);
            let mii = MenuItemInfoW {
                cb_size: std::mem::size_of::<MenuItemInfoW>() as u32,
                f_mask: MIIM_STATE,
                f_state: 0x0001,
                ..MenuItemInfoW::default()
            };
            assert_eq!(abi_set_menu_item(abi_menu, 77, 0, &mii), 1);
            assert_eq!(
                abi_track_menu(abi_menu, TPM_RETURNCMD, 10, 20, abi_hwnd, ptr::null()),
                0
            );
            assert_eq!(abi_remove_menu(abi_menu, 77, MF_BYCOMMAND), 1);
            def.godot_user32_final_n_z.note_menu_destroyed(abi_menu);

            let inp = Win64Input {
                input_type: INPUT_KEYBOARD,
                payload: InputPayload {
                    ki: KeybdInput {
                        w_vk: b'Z' as u16,
                        w_scan: 0x2C,
                        dw_flags: 0,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            };
            assert_eq!(abi_send_input(1, &inp, 40), 1);
            assert_eq!(abi_set_affinity(abi_hwnd, WDA_MONITOR), 1);
            assert_eq!(abi_set_rgn(abi_hwnd, 0x5247_0002usize as *mut c_void, 1), 1);

            let hhk = abi_set_hook(WH_KEYBOARD_LL, 0x1_4000_2000, ptr::null_mut(), 0);
            assert!(!hhk.is_null());
            assert_eq!(abi_unhook(hhk), 1);

            let mut lines = 0u32;
            assert_eq!(
                abi_spi(SPI_GETWHEELSCROLLLINES, 0, (&raw mut lines).cast(), 0),
                1
            );
            assert_eq!(lines, 3);

            let ks = [0u8; 256];
            let mut u16_buf = [0u16; 4];
            assert_eq!(
                abi_to_unicode_ex(
                    b'Z' as u32,
                    0x2C,
                    ks.as_ptr(),
                    u16_buf.as_mut_ptr(),
                    4,
                    0,
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(u16_buf[0], u16::from(b'z'));

            assert_eq!(abi_win_pt(Point { x: 100, y: 100 }), abi_hwnd);
            let dc = def.godot_user32_final_n_z.acquire_window_dc(abi_hwnd_val);
            assert_eq!(abi_win_dc(dc), abi_hwnd);
            assert!(def.godot_user32_final_n_z.release_window_dc(dc));
            def.godot_user32_final_n_z
                .note_window_destroyed(abi_hwnd_val);
        }
    }
}
