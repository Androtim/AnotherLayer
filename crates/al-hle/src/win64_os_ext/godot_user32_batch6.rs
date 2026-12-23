//! Sandboxed pure-Rust Win64 HLE extensions for missing `user32.dll` imports
//! required by Godot 4.8 on Linux (`CallWindowProcW`, window properties, input timing,
//! `TrackMouseEvent`, CCD display config, raw input discovery/buffering, caret/icon
//! lifecycle, focus/title/visibility queries, and startup DPI helpers).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/

use super::engine_ui_sys::{raw_buffer_valid, RAW_HEADER_SIZE};
use super::{
    default_os_ext, read_wstr_bounded, ERROR_ACCESS_DENIED, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::window::{WindowRuntime, SW_SHOWMAXIMIZED};
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

const USER32_DLL: &str = "user32.dll";

const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_INVALID_CURSOR_HANDLE: u32 = 1402;
const STATIC_SHARED_ICON_HANDLE: usize = 0x0001_0002;

const WS_MAXIMIZE: u32 = 0x0100_0000;

/// Default double-click interval in milliseconds (`500` ms).
pub const DEFAULT_DOUBLE_CLICK_TIME_MS: u32 = 500;
/// Default hover timeout in milliseconds when `HOVER_DEFAULT` is supplied (`400` ms).
pub const DEFAULT_HOVER_TIME_MS: u32 = 400;
/// `HOVER_DEFAULT` (`0xFFFF_FFFF`).
pub const HOVER_DEFAULT: u32 = 0xFFFF_FFFF;

/// `TME_HOVER` (`0x0000_0001`).
pub const TME_HOVER: u32 = 0x0000_0001;
/// `TME_LEAVE` (`0x0000_0002`).
pub const TME_LEAVE: u32 = 0x0000_0002;
/// `TME_NONCLIENT` (`0x0000_0010`).
pub const TME_NONCLIENT: u32 = 0x0000_0010;
/// `TME_QUERY` (`0x4000_0000`).
pub const TME_QUERY: u32 = 0x4000_0000;
/// `TME_CANCEL` (`0x8000_0000`).
pub const TME_CANCEL: u32 = 0x8000_0000;
const TME_ALLOWED_MASK: u32 = TME_HOVER | TME_LEAVE | TME_NONCLIENT | TME_QUERY | TME_CANCEL;

/// `QDC_ALL_PATHS` (`0x0000_0001`).
pub const QDC_ALL_PATHS: u32 = 0x0000_0001;
/// `QDC_ONLY_ACTIVE_PATHS` (`0x0000_0002`).
pub const QDC_ONLY_ACTIVE_PATHS: u32 = 0x0000_0002;
/// `QDC_DATABASE_CURRENT` (`0x0000_0004`).
pub const QDC_DATABASE_CURRENT: u32 = 0x0000_0004;
/// `QDC_VIRTUAL_MODE_AWARE` (`0x0000_0010`).
pub const QDC_VIRTUAL_MODE_AWARE: u32 = 0x0000_0010;
const QDC_INCLUDE_HMD: u32 = 0x0000_0020;
const QDC_VIRTUAL_REFRESH_RATE_AWARE: u32 = 0x0000_0040;
const QDC_ALLOWED_MASK: u32 = QDC_ALL_PATHS
    | QDC_ONLY_ACTIVE_PATHS
    | QDC_DATABASE_CURRENT
    | QDC_VIRTUAL_MODE_AWARE
    | QDC_INCLUDE_HMD
    | QDC_VIRTUAL_REFRESH_RATE_AWARE;

const DISPLAYCONFIG_PATH_ACTIVE: u32 = 0x0000_0001;
const DISPLAYCONFIG_SOURCE_IN_USE: u32 = 0x0000_0001;
const DISPLAYCONFIG_TARGET_IN_USE: u32 = 0x0000_0001;
const DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EXTERNAL: u32 = 10;
const DISPLAYCONFIG_ROTATION_IDENTITY: u32 = 1;
const DISPLAYCONFIG_SCALING_IDENTITY: u32 = 1;
const DISPLAYCONFIG_SCANLINE_ORDERING_PROGRESSIVE: u32 = 1;
const DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE: u32 = 1;
const DISPLAYCONFIG_MODE_INFO_TYPE_TARGET: u32 = 2;
const DISPLAYCONFIG_PIXELFORMAT_32BPP: u32 = 4;
const DISPLAYCONFIG_TOPOLOGY_EXTERNAL: u32 = 0x0000_0004;
const DISPLAYCONFIG_COLOR_ENCODING_RGB: u32 = 0;

/// `DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME` (`1`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME: u32 = 1;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME` (`2`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME: u32 = 2;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_PREFERRED_MODE` (`3`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_PREFERRED_MODE: u32 = 3;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME` (`4`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME: u32 = 4;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_BASE_TYPE` (`6`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_BASE_TYPE: u32 = 6;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_SUPPORT_VIRTUAL_RESOLUTION` (`7`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_SUPPORT_VIRTUAL_RESOLUTION: u32 = 7;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO` (`9`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO: u32 = 9;
/// `DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL` (`11`).
pub const DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL: u32 = 11;

const PRIMARY_DISPLAY_WIDTH: u32 = 1920;
const PRIMARY_DISPLAY_HEIGHT: u32 = 1080;
const PRIMARY_REFRESH_HZ: u32 = 60;
const PRIMARY_SOURCE_ID: u32 = 0;
const PRIMARY_TARGET_ID: u32 = 0x0100;
const PRIMARY_ADAPTER_LUID: DisplayConfigLuid = DisplayConfigLuid {
    low_part: 0x0000_414C,
    high_part: 0,
};

/// `RIM_TYPEMOUSE` (`0`).
pub const RIM_TYPEMOUSE: u32 = 0;
/// `RIM_TYPEKEYBOARD` (`1`).
pub const RIM_TYPEKEYBOARD: u32 = 1;

/// `RIDI_PREPARSEDDATA` (`0x2000_0005`).
pub const RIDI_PREPARSEDDATA: u32 = 0x2000_0005;
/// `RIDI_DEVICENAME` (`0x2000_0007`).
pub const RIDI_DEVICENAME: u32 = 0x2000_0007;
/// `RIDI_DEVICEINFO` (`0x2000_000B`).
pub const RIDI_DEVICEINFO: u32 = 0x2000_000B;

/// Deterministic virtual raw mouse handle (`0x5249_0001`).
pub const VIRTUAL_RAW_MOUSE_HANDLE: usize = 0x5249_0001;
/// Deterministic virtual raw keyboard handle (`0x5249_0002`).
pub const VIRTUAL_RAW_KEYBOARD_HANDLE: usize = 0x5249_0002;

const VIRTUAL_RAW_MOUSE_NAME: &str =
    r"\\?\HID#VID_046D&PID_C077#AL_MOUSE#{378de44c-56ef-11d1-bc8c-00a0c91405dd}";
const VIRTUAL_RAW_KEYBOARD_NAME: &str =
    r"\\?\HID#VID_046D&PID_C31C#AL_KEYBOARD#{884b96c3-56ef-11d1-bc8c-00a0c91405dd}";

const ICON_HANDLE_BASE: usize = 0x4943_0001;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `godot_user32_batch6` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

/// Optional runtime hooks registered by `al-runtime` for thread ID lookup.
pub struct GodotUser32Batch6RuntimeHooks {
    pub current_thread_id: fn() -> u32,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotUser32Batch6RuntimeHooks>> =
    RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_user32_batch6`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotUser32Batch6RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotUser32Batch6RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

// ---- Win64 ABI Structs ----

/// Win64 `TRACKMOUSEEVENT` layout (`24` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrackMouseEventData {
    pub cb_size: u32,
    pub dw_flags: u32,
    pub hwnd_track: usize,
    pub dw_hover_time: u32,
}

const _: () = assert!(std::mem::size_of::<TrackMouseEventData>() == 24);

/// Win64 `LUID` layout (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigLuid {
    pub low_part: u32,
    pub high_part: i32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigLuid>() == 8);

/// Win64 `DISPLAYCONFIG_RATIONAL` layout (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigRational {
    pub numerator: u32,
    pub denominator: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigRational>() == 8);

/// Win64 `DISPLAYCONFIG_2DREGION` layout (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfig2DRegion {
    pub cx: u32,
    pub cy: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfig2DRegion>() == 8);

/// Win64 `DISPLAYCONFIG_PATH_SOURCE_INFO` layout (`20` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigPathSourceInfo {
    pub adapter_id: DisplayConfigLuid,
    pub id: u32,
    pub mode_info_idx: u32,
    pub status_flags: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigPathSourceInfo>() == 20);

/// Win64 `DISPLAYCONFIG_PATH_TARGET_INFO` layout (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigPathTargetInfo {
    pub adapter_id: DisplayConfigLuid,
    pub id: u32,
    pub mode_info_idx: u32,
    pub output_technology: u32,
    pub rotation: u32,
    pub scaling: u32,
    pub refresh_rate: DisplayConfigRational,
    pub scan_line_ordering: u32,
    pub target_available: i32,
    pub status_flags: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigPathTargetInfo>() == 48);

/// Win64 `DISPLAYCONFIG_PATH_INFO` layout (`72` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigPathInfo {
    pub source_info: DisplayConfigPathSourceInfo,
    pub target_info: DisplayConfigPathTargetInfo,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigPathInfo>() == 72);

/// Win64 `DISPLAYCONFIG_VIDEO_SIGNAL_INFO` / `DISPLAYCONFIG_TARGET_MODE` layout (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigVideoSignalInfo {
    pub pixel_rate: u64,
    pub h_sync_freq: DisplayConfigRational,
    pub v_sync_freq: DisplayConfigRational,
    pub active_size: DisplayConfig2DRegion,
    pub total_size: DisplayConfig2DRegion,
    pub video_standard: u32,
    pub scan_line_ordering: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigVideoSignalInfo>() == 48);

/// Win64 `DISPLAYCONFIG_SOURCE_MODE` layout (`20` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigSourceMode {
    pub width: u32,
    pub height: u32,
    pub pixel_format: u32,
    pub position_x: i32,
    pub position_y: i32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigSourceMode>() == 20);

/// Union payload inside `DISPLAYCONFIG_MODE_INFO` (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union DisplayConfigModeUnion {
    pub target_mode: DisplayConfigVideoSignalInfo,
    pub source_mode: DisplayConfigSourceMode,
    pub raw: [u8; 48],
}

impl Default for DisplayConfigModeUnion {
    fn default() -> Self {
        Self { raw: [0; 48] }
    }
}

/// Win64 `DISPLAYCONFIG_MODE_INFO` layout (`64` bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DisplayConfigModeInfo {
    pub info_type: u32,
    pub id: u32,
    pub adapter_id: DisplayConfigLuid,
    pub mode: DisplayConfigModeUnion,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigModeInfo>() == 64);

/// Win64 `DISPLAYCONFIG_DEVICE_INFO_HEADER` layout (`20` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayConfigDeviceInfoHeader {
    pub info_type: u32,
    pub size: u32,
    pub adapter_id: DisplayConfigLuid,
    pub id: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigDeviceInfoHeader>() == 20);

/// Win64 `DISPLAYCONFIG_SOURCE_DEVICE_NAME` layout (`84` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigSourceDeviceName {
    pub header: DisplayConfigDeviceInfoHeader,
    pub view_gdi_device_name: [u16; 32],
}

const _: () = assert!(std::mem::size_of::<DisplayConfigSourceDeviceName>() == 84);

/// Win64 `DISPLAYCONFIG_TARGET_DEVICE_NAME` layout (`420` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigTargetDeviceName {
    pub header: DisplayConfigDeviceInfoHeader,
    pub flags: u32,
    pub output_technology: u32,
    pub edid_manufacture_id: u16,
    pub edid_product_code_id: u16,
    pub connector_instance: u32,
    pub monitor_friendly_device_name: [u16; 64],
    pub monitor_device_path: [u16; 128],
}

const _: () = assert!(std::mem::size_of::<DisplayConfigTargetDeviceName>() == 420);

/// Win64 `DISPLAYCONFIG_TARGET_PREFERRED_MODE` layout (`80` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigTargetPreferredMode {
    pub header: DisplayConfigDeviceInfoHeader,
    pub width: u32,
    pub height: u32,
    pub target_mode: DisplayConfigVideoSignalInfo,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigTargetPreferredMode>() == 80);

/// Win64 `DISPLAYCONFIG_ADAPTER_NAME` layout (`276` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigAdapterName {
    pub header: DisplayConfigDeviceInfoHeader,
    pub adapter_device_path: [u16; 128],
}

const _: () = assert!(std::mem::size_of::<DisplayConfigAdapterName>() == 276);

/// Win64 `DISPLAYCONFIG_TARGET_BASE_TYPE` layout (`24` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigTargetBaseType {
    pub header: DisplayConfigDeviceInfoHeader,
    pub base_output_technology: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigTargetBaseType>() == 24);

/// Win64 `DISPLAYCONFIG_SUPPORT_VIRTUAL_RESOLUTION` layout (`24` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigSupportVirtualResolution {
    pub header: DisplayConfigDeviceInfoHeader,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigSupportVirtualResolution>() == 24);

/// Win64 `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO` layout (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigGetAdvancedColorInfo {
    pub header: DisplayConfigDeviceInfoHeader,
    pub flags: u32,
    pub color_encoding: u32,
    pub bits_per_color_channel: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigGetAdvancedColorInfo>() == 32);

/// Win64 `DISPLAYCONFIG_SDR_WHITE_LEVEL` layout (`24` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DisplayConfigSdrWhiteLevel {
    pub header: DisplayConfigDeviceInfoHeader,
    pub sdr_white_level: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayConfigSdrWhiteLevel>() == 24);

/// Win64 `RAWINPUTDEVICELIST` layout (`16` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawInputDeviceListEntry {
    pub h_device: usize,
    pub dw_type: u32,
}

const _: () = assert!(std::mem::size_of::<RawInputDeviceListEntry>() == 16);

/// Win64 `RID_DEVICE_INFO_MOUSE` layout (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RidDeviceInfoMouse {
    pub dw_id: u32,
    pub dw_number_of_buttons: u32,
    pub dw_sample_rate: u32,
    pub f_has_horizontal_wheel: i32,
}

const _: () = assert!(std::mem::size_of::<RidDeviceInfoMouse>() == 16);

/// Win64 `RID_DEVICE_INFO_KEYBOARD` layout (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RidDeviceInfoKeyboard {
    pub dw_type: u32,
    pub dw_sub_type: u32,
    pub dw_keyboard_mode: u32,
    pub dw_number_of_function_keys: u32,
    pub dw_number_of_indicators: u32,
    pub dw_number_of_keys_total: u32,
}

const _: () = assert!(std::mem::size_of::<RidDeviceInfoKeyboard>() == 24);

/// Win64 `RID_DEVICE_INFO_HID` layout (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RidDeviceInfoHid {
    pub dw_vendor_id: u32,
    pub dw_product_id: u32,
    pub dw_version_number: u32,
    pub us_usage_page: u16,
    pub us_usage: u16,
}

const _: () = assert!(std::mem::size_of::<RidDeviceInfoHid>() == 16);

/// Union payload inside `RID_DEVICE_INFO` (`24` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union RidDeviceInfoUnion {
    pub mouse: RidDeviceInfoMouse,
    pub keyboard: RidDeviceInfoKeyboard,
    pub hid: RidDeviceInfoHid,
}

/// Win64 `RID_DEVICE_INFO` layout (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RidDeviceInfo {
    pub cb_size: u32,
    pub dw_type: u32,
    pub info: RidDeviceInfoUnion,
}

const _: () = assert!(std::mem::size_of::<RidDeviceInfo>() == 32);

/// Win64 `ICONINFO` layout (`32` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IconInfo {
    pub f_icon: i32,
    pub x_hotspot: u32,
    pub y_hotspot: u32,
    pub hbm_mask: *mut c_void,
    pub hbm_color: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<IconInfo>() == 32);

// ---- Internal State Models ----

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PropKey {
    Atom(u16),
    Name(String),
}

/// Standalone window metadata descriptor used when `WindowRuntime` is not attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandaloneWindowDesc {
    pub title: String,
    pub visible: bool,
    pub maximized: bool,
    pub parent: u64,
    pub thread_id: u32,
}

impl Default for StandaloneWindowDesc {
    fn default() -> Self {
        Self {
            title: String::new(),
            visible: true,
            maximized: false,
            parent: 0,
            thread_id: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackMouseEntry {
    flags: u32,
    hover_time_ms: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CaretState {
    hwnd: u64,
    h_bitmap: usize,
    width: i32,
    height: i32,
    x: i32,
    y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedIcon {
    is_icon: bool,
    x_hotspot: u32,
    y_hotspot: u32,
    hbm_mask: usize,
    hbm_color: usize,
}

/// Thread-safe state for `godot_user32_batch6` `user32.dll` Win64 HLE handlers.
#[derive(Debug)]
pub struct GodotUser32Batch6State {
    epoch: Instant,
    window_props: Mutex<BTreeMap<(u64, PropKey), usize>>,
    standalone_windows: Mutex<BTreeMap<u64, StandaloneWindowDesc>>,
    window_texts: Mutex<BTreeMap<u64, String>>,
    window_parents: Mutex<BTreeMap<u64, u64>>,
    track_mouse: Mutex<BTreeMap<u64, TrackMouseEntry>>,
    raw_input_buffer: Mutex<VecDeque<Vec<u8>>>,
    caret: Mutex<Option<CaretState>>,
    icons: Mutex<BTreeMap<usize, TrackedIcon>>,
    next_icon_handle: AtomicUsize,
    pub(super) focus_hwnd: AtomicU64,
    foreground_hwnd: AtomicU64,
    dpi_aware: AtomicBool,
    ghosting_disabled: AtomicBool,
    message_time_override: Mutex<Option<i32>>,
    message_extra_info: AtomicIsize,
    double_click_time_ms: AtomicU32,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for GodotUser32Batch6State {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotUser32Batch6State {
    /// Creates an isolated, sandboxed state container for `godot_user32_batch6` handlers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            window_props: Mutex::new(BTreeMap::new()),
            standalone_windows: Mutex::new(BTreeMap::new()),
            window_texts: Mutex::new(BTreeMap::new()),
            window_parents: Mutex::new(BTreeMap::new()),
            track_mouse: Mutex::new(BTreeMap::new()),
            raw_input_buffer: Mutex::new(VecDeque::new()),
            caret: Mutex::new(None),
            icons: Mutex::new(BTreeMap::new()),
            next_icon_handle: AtomicUsize::new(ICON_HANDLE_BASE),
            focus_hwnd: AtomicU64::new(0),
            foreground_hwnd: AtomicU64::new(0),
            dpi_aware: AtomicBool::new(false),
            ghosting_disabled: AtomicBool::new(false),
            message_time_override: Mutex::new(None),
            message_extra_info: AtomicIsize::new(0),
            double_click_time_ms: AtomicU32::new(DEFAULT_DOUBLE_CLICK_TIME_MS),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
        }
    }

    /// Attaches a [`WindowRuntime`] so title/visibility/maximized/parent checks see live windows.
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
        self.raw_input_buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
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

    /// Registers a standalone test window without requiring a full `WindowRuntime`.
    pub fn register_standalone_window(&self, hwnd: u64, desc: StandaloneWindowDesc) {
        if hwnd != 0 {
            self.standalone_windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, desc);
        }
    }

    /// Updates cached window title from `SetWindowTextW` / `SetWindowTextA`.
    pub fn note_window_text(&self, hwnd: u64, title: &str) {
        if hwnd == 0 {
            return;
        }
        self.window_texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, title.to_owned());
        if let Some(entry) = self
            .standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&hwnd)
        {
            entry.title = title.to_owned();
        }
    }

    /// Records the parent HWND associated with a newly created window.
    pub fn note_window_parent(&self, hwnd: u64, parent_hwnd: u64) {
        if hwnd != 0 {
            self.window_parents
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, parent_hwnd);
        }
    }

    /// Cleans up per-HWND properties, tracking, caret, and focus when a window is destroyed.
    pub fn note_window_destroyed(&self, hwnd: u64) {
        if hwnd == 0 {
            return;
        }
        self.window_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(h, _), _| h != hwnd);
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.track_mouse
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        {
            let mut caret = self
                .caret
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if caret.is_some_and(|c| c.hwnd == hwnd) {
                *caret = None;
            }
        }
        let _ = self
            .focus_hwnd
            .compare_exchange(hwnd, 0, Ordering::AcqRel, Ordering::Acquire);
        let _ = self
            .foreground_hwnd
            .compare_exchange(hwnd, 0, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Records DPI awareness state from `SetProcessDPIAware` / `SetProcessDpiAwarenessContext`.
    pub fn set_process_dpi_aware(&self, aware: bool) {
        self.dpi_aware.store(aware, Ordering::Release);
    }

    /// Returns whether `DisableProcessWindowsGhosting` has been called on this state.
    #[must_use]
    pub fn is_windows_ghosting_disabled(&self) -> bool {
        self.ghosting_disabled.load(Ordering::Acquire)
    }

    /// Sets or clears an explicit `GetMessageTime` override (used when pumping messages or testing).
    pub fn note_message_time(&self, time_ms: Option<i32>) {
        *self
            .message_time_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = time_ms;
    }

    /// Sets the `GetMessageExtraInfo` value returned by this context.
    pub fn set_message_extra_info(&self, info: isize) {
        self.message_extra_info.store(info, Ordering::Release);
    }

    /// Sets the double-click interval returned by `GetDoubleClickTime`.
    pub fn set_double_click_time(&self, ms: u32) {
        let clamped = if ms == 0 {
            DEFAULT_DOUBLE_CLICK_TIME_MS
        } else {
            ms
        };
        self.double_click_time_ms.store(clamped, Ordering::Release);
    }

    /// Queues a raw input packet for `GetRawInputBuffer` retrieval.
    pub fn push_raw_input_buffer_packet(&self, packet: Vec<u8>) {
        if !packet.is_empty() {
            self.raw_input_buffer
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push_back(packet);
        }
    }

    /// Returns the number of packets currently queued for `GetRawInputBuffer`.
    #[must_use]
    pub fn queued_raw_input_buffer_count(&self) -> usize {
        self.raw_input_buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the current focused HWND tracked by `SetFocus`.
    #[must_use]
    pub fn focus_hwnd(&self) -> u64 {
        self.focus_hwnd.load(Ordering::Acquire)
    }

    /// Returns the current foreground HWND tracked by `SetForegroundWindow`.
    #[must_use]
    pub fn foreground_hwnd(&self) -> u64 {
        self.foreground_hwnd.load(Ordering::Acquire)
    }

    /// Returns the current caret coordinates `(x, y)` if a caret is active.
    #[must_use]
    pub fn caret_pos(&self) -> Option<(i32, i32)> {
        self.caret
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map(|c| (c.x, c.y))
    }

    /// Returns the count of currently live `CreateIconIndirect` handles.
    #[must_use]
    pub fn active_icon_count(&self) -> usize {
        self.icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub(crate) fn set_last_error(&self, code: u32) {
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
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
    }

    pub fn window_title(&self, hwnd: u64) -> Option<String> {
        if !self.is_known_window(hwnd) {
            return None;
        }
        if let Some(title) = self
            .window_texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .cloned()
        {
            return Some(title);
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(hwnd) {
                if !st.destroyed {
                    return Some(st.title);
                }
            }
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .map(|d| d.title.clone())
    }

    fn current_tid(&self) -> u32 {
        active_hooks().map_or(1, |hk| (hk.current_thread_id)())
    }

    // ---- Group 1: Window proc & properties ----

    /// `user32.dll!CallWindowProcW` dispatching to `lp_prev_wnd_func` when valid.
    ///
    /// # Safety
    /// If `lp_prev_wnd_func >= 0x10000`, it must be a valid Win64 `WNDPROC` function pointer.
    pub unsafe fn call_window_proc_w(
        &self,
        lp_prev_wnd_func: usize,
        h_wnd: *mut c_void,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        self.record_call("CallWindowProcW", HleCallDisposition::Handled);
        if lp_prev_wnd_func == 0 {
            self.set_last_error(0);
            return 0;
        }
        if lp_prev_wnd_func < 0x10000 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        #[cfg(target_arch = "x86_64")]
        type WndProcFn = unsafe extern "win64" fn(*mut c_void, u32, usize, isize) -> isize;
        #[cfg(not(target_arch = "x86_64"))]
        type WndProcFn = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;

        self.set_last_error(0);
        // SAFETY: Caller supplies a valid Win64 ABI window procedure pointer.
        let proc_fn: WndProcFn = unsafe { std::mem::transmute(lp_prev_wnd_func) };
        unsafe { proc_fn(h_wnd, msg, w_param, l_param) }
    }

    /// `user32.dll!SetPropW` attaching a named or atom-keyed handle property to `h_wnd`.
    ///
    /// # Safety
    /// `lp_string` must be an integer atom (`1..=0xFFFF`) or NUL-terminated UTF-16LE string.
    pub unsafe fn set_prop_w(
        &self,
        h_wnd: *mut c_void,
        lp_string: *const u16,
        h_data: *mut c_void,
    ) -> i32 {
        self.record_call("SetPropW", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        let Some(key) = (unsafe { parse_prop_key(lp_string) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        self.window_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((h, key), h_data as usize);
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetPropW` retrieving a property handle previously stored on `h_wnd`.
    ///
    /// # Safety
    /// `lp_string` must be an integer atom (`1..=0xFFFF`) or NUL-terminated UTF-16LE string.
    pub unsafe fn get_prop_w(&self, h_wnd: *mut c_void, lp_string: *const u16) -> *mut c_void {
        self.record_call("GetPropW", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return ptr::null_mut();
        }
        let Some(key) = (unsafe { parse_prop_key(lp_string) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        };
        let val = self
            .window_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h, key))
            .copied()
            .unwrap_or(0);
        self.set_last_error(0);
        val as *mut c_void
    }

    /// `user32.dll!RemovePropW` removing and returning a property handle from `h_wnd`.
    ///
    /// # Safety
    /// `lp_string` must be an integer atom (`1..=0xFFFF`) or NUL-terminated UTF-16LE string.
    pub unsafe fn remove_prop_w(&self, h_wnd: *mut c_void, lp_string: *const u16) -> *mut c_void {
        self.record_call("RemovePropW", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return ptr::null_mut();
        }
        let Some(key) = (unsafe { parse_prop_key(lp_string) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        };
        let val = self
            .window_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(h, key))
            .unwrap_or(0);
        self.set_last_error(0);
        val as *mut c_void
    }

    // ---- Group 2: Input timing & mouse tracking ----

    /// `user32.dll!GetMessageTime` returning the last message timestamp in milliseconds.
    #[must_use]
    pub fn get_message_time(&self) -> i32 {
        self.record_call("GetMessageTime", HleCallDisposition::Handled);
        if let Some(ts) = *self
            .message_time_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return ts;
        }
        self.epoch.elapsed().as_millis().saturating_add(1) as i32
    }

    /// `user32.dll!GetMessageExtraInfo` returning extra input event metadata (`LPARAM`).
    #[must_use]
    pub fn get_message_extra_info(&self) -> isize {
        self.record_call("GetMessageExtraInfo", HleCallDisposition::Handled);
        self.message_extra_info.load(Ordering::Acquire)
    }

    /// `user32.dll!GetDoubleClickTime` returning the double-click threshold in milliseconds.
    #[must_use]
    pub fn get_double_click_time(&self) -> u32 {
        self.record_call("GetDoubleClickTime", HleCallDisposition::Handled);
        self.double_click_time_ms.load(Ordering::Acquire)
    }

    /// `user32.dll!TrackMouseEvent` configuring, querying, or canceling hover/leave tracking.
    ///
    /// # Safety
    /// `lp_event_track` must point to a readable/writable `TrackMouseEventData` (`24` bytes).
    pub unsafe fn track_mouse_event(&self, lp_event_track: *mut TrackMouseEventData) -> i32 {
        self.record_call("TrackMouseEvent", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_event_track) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated guest pointer for 24-byte `TRACKMOUSEEVENT`.
        let mut req = unsafe { ptr::read_unaligned(lp_event_track) };
        if req.cb_size != std::mem::size_of::<TrackMouseEventData>() as u32
            || (req.dw_flags & !TME_ALLOWED_MASK) != 0
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = req.hwnd_track as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }

        let mut map = self
            .track_mouse
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if (req.dw_flags & TME_QUERY) != 0 {
            if let Some(entry) = map.get(&h) {
                req.dw_flags = entry.flags;
                req.dw_hover_time = entry.hover_time_ms;
            } else {
                req.dw_flags = 0;
                req.dw_hover_time = 0;
            }
            // SAFETY: Validated writable `TRACKMOUSEEVENT` pointer.
            unsafe { ptr::write_unaligned(lp_event_track, req) };
            self.set_last_error(0);
            return 1;
        }

        if (req.dw_flags & TME_CANCEL) != 0 {
            let cancel_bits = req.dw_flags & (TME_HOVER | TME_LEAVE | TME_NONCLIENT);
            if let Some(entry) = map.get_mut(&h) {
                entry.flags &= !cancel_bits;
                if entry.flags == 0 {
                    map.remove(&h);
                }
            }
            self.set_last_error(0);
            return 1;
        }

        let active_bits = req.dw_flags & (TME_HOVER | TME_LEAVE | TME_NONCLIENT);
        let hover_ms = if req.dw_hover_time == HOVER_DEFAULT || req.dw_hover_time == 0 {
            DEFAULT_HOVER_TIME_MS
        } else {
            req.dw_hover_time
        };
        map.insert(
            h,
            TrackMouseEntry {
                flags: active_bits,
                hover_time_ms: hover_ms,
            },
        );
        self.set_last_error(0);
        1
    }

    // ---- Group 3: Display config / CCD monitor discovery ----

    /// `user32.dll!GetDisplayConfigBufferSizes` reporting 1 path and 2 mode entries (1920x1080@60Hz).
    ///
    /// # Safety
    /// Non-null output pointers must be writable `u32` locations.
    pub unsafe fn get_display_config_buffer_sizes(
        &self,
        flags: u32,
        num_path_array_elements: *mut u32,
        num_mode_info_array_elements: *mut u32,
    ) -> i32 {
        self.record_call("GetDisplayConfigBufferSizes", HleCallDisposition::Handled);
        if !is_valid_qdc_flags(flags)
            || !is_valid_guest_ptr(num_path_array_elements)
            || !is_valid_guest_ptr(num_mode_info_array_elements)
        {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: Validated non-null writable `u32` output pointers.
        unsafe {
            ptr::write_unaligned(num_path_array_elements, 1);
            ptr::write_unaligned(num_mode_info_array_elements, 2);
        }
        ERROR_SUCCESS as i32
    }

    /// `user32.dll!QueryDisplayConfig` returning deterministic primary 1920x1080@60Hz path/modes.
    ///
    /// # Safety
    /// All non-null pointers must refer to guest buffers sized according to `*num_*_array_elements`.
    pub unsafe fn query_display_config(
        &self,
        flags: u32,
        num_path_array_elements: *mut u32,
        path_array: *mut DisplayConfigPathInfo,
        num_mode_info_array_elements: *mut u32,
        mode_info_array: *mut DisplayConfigModeInfo,
        current_topology_id: *mut u32,
    ) -> i32 {
        self.record_call("QueryDisplayConfig", HleCallDisposition::Handled);
        if !is_valid_qdc_flags(flags)
            || !is_valid_guest_ptr(num_path_array_elements)
            || !is_valid_guest_ptr(path_array)
            || !is_valid_guest_ptr(num_mode_info_array_elements)
            || !is_valid_guest_ptr(mode_info_array)
        {
            return ERROR_INVALID_PARAMETER as i32;
        }
        let topology_mode = (flags & 0x0000_0007) == QDC_DATABASE_CURRENT;
        if !topology_mode && !current_topology_id.is_null() {
            return ERROR_INVALID_PARAMETER as i32;
        }
        if topology_mode
            && !current_topology_id.is_null()
            && !is_valid_guest_ptr(current_topology_id)
        {
            return ERROR_INVALID_PARAMETER as i32;
        }

        // SAFETY: Validated count pointers above.
        let path_cap = unsafe { ptr::read_unaligned(num_path_array_elements) };
        let mode_cap = unsafe { ptr::read_unaligned(num_mode_info_array_elements) };
        if path_cap < 1 || mode_cap < 2 {
            return ERROR_INSUFFICIENT_BUFFER as i32;
        }

        let virtual_aware = (flags & QDC_VIRTUAL_MODE_AWARE) != 0;
        let path = build_primary_display_path(virtual_aware);
        let modes = build_primary_display_modes();

        // SAFETY: `path_cap >= 1` and `mode_cap >= 2` validated above.
        unsafe {
            ptr::write_unaligned(path_array, path);
            ptr::write_unaligned(mode_info_array, modes[0]);
            ptr::write_unaligned(mode_info_array.add(1), modes[1]);
            ptr::write_unaligned(num_path_array_elements, 1);
            ptr::write_unaligned(num_mode_info_array_elements, 2);
            if topology_mode && !current_topology_id.is_null() {
                ptr::write_unaligned(current_topology_id, DISPLAYCONFIG_TOPOLOGY_EXTERNAL);
            }
        }
        ERROR_SUCCESS as i32
    }

    /// `user32.dll!DisplayConfigGetDeviceInfo` querying source/target/adapter metadata.
    ///
    /// # Safety
    /// `request_packet` must point to a readable/writable struct starting with `DisplayConfigDeviceInfoHeader`
    /// of at least `header.size` bytes.
    pub unsafe fn display_config_get_device_info(
        &self,
        request_packet: *mut DisplayConfigDeviceInfoHeader,
    ) -> i32 {
        self.record_call("DisplayConfigGetDeviceInfo", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(request_packet) {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: Validated guest pointer for 20-byte header.
        let hdr = unsafe { ptr::read_unaligned(request_packet) };
        if hdr.adapter_id != PRIMARY_ADAPTER_LUID {
            return ERROR_INVALID_PARAMETER as i32;
        }
        match hdr.info_type {
            DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME => {
                let needed = std::mem::size_of::<DisplayConfigSourceDeviceName>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_SOURCE_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigSourceDeviceName>();
                let mut out: DisplayConfigSourceDeviceName = unsafe { ptr::read_unaligned(pkt) };
                write_wide_fixed(&mut out.view_gdi_device_name, r"\\.\DISPLAY1");
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME => {
                let needed = std::mem::size_of::<DisplayConfigTargetDeviceName>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_TARGET_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigTargetDeviceName>();
                let mut out: DisplayConfigTargetDeviceName = unsafe { ptr::read_unaligned(pkt) };
                out.flags = 0x1; // friendlyNameFromEdid
                out.output_technology = DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EXTERNAL;
                out.edid_manufacture_id = 0x058C; // "AL" EDID manufacturer code
                out.edid_product_code_id = 0x1080;
                out.connector_instance = 0;
                write_wide_fixed(
                    &mut out.monitor_friendly_device_name,
                    "AnotherLayer Virtual Display",
                );
                write_wide_fixed(
                    &mut out.monitor_device_path,
                    r"\\?\DISPLAY#ALV1080#1&0000#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}",
                );
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_PREFERRED_MODE => {
                let needed = std::mem::size_of::<DisplayConfigTargetPreferredMode>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_TARGET_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigTargetPreferredMode>();
                let mut out: DisplayConfigTargetPreferredMode = unsafe { ptr::read_unaligned(pkt) };
                out.width = PRIMARY_DISPLAY_WIDTH;
                out.height = PRIMARY_DISPLAY_HEIGHT;
                out.target_mode = primary_video_signal_info();
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME => {
                let needed = std::mem::size_of::<DisplayConfigAdapterName>() as u32;
                if hdr.size < needed {
                    return ERROR_INSUFFICIENT_BUFFER as i32;
                }
                let pkt = request_packet.cast::<DisplayConfigAdapterName>();
                let mut out: DisplayConfigAdapterName = unsafe { ptr::read_unaligned(pkt) };
                write_wide_fixed(
                    &mut out.adapter_device_path,
                    r"\\?\PCI#VEN_10DE&DEV_0000&SUBSYS_00000000&REV_A1#AL#{1ca05180-a699-450a-9a0c-de4fbe3ddd89}",
                );
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_BASE_TYPE => {
                let needed = std::mem::size_of::<DisplayConfigTargetBaseType>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_TARGET_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigTargetBaseType>();
                let mut out: DisplayConfigTargetBaseType = unsafe { ptr::read_unaligned(pkt) };
                out.base_output_technology = DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EXTERNAL;
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_SUPPORT_VIRTUAL_RESOLUTION => {
                let needed = std::mem::size_of::<DisplayConfigSupportVirtualResolution>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_TARGET_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigSupportVirtualResolution>();
                let mut out: DisplayConfigSupportVirtualResolution =
                    unsafe { ptr::read_unaligned(pkt) };
                out.flags = 0;
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO => {
                let needed = std::mem::size_of::<DisplayConfigGetAdvancedColorInfo>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_TARGET_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigGetAdvancedColorInfo>();
                let mut out: DisplayConfigGetAdvancedColorInfo =
                    unsafe { ptr::read_unaligned(pkt) };
                out.flags = 0;
                out.color_encoding = DISPLAYCONFIG_COLOR_ENCODING_RGB;
                out.bits_per_color_channel = 8;
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL => {
                let needed = std::mem::size_of::<DisplayConfigSdrWhiteLevel>() as u32;
                if hdr.size < needed || hdr.id != PRIMARY_TARGET_ID {
                    return if hdr.size < needed {
                        ERROR_INSUFFICIENT_BUFFER as i32
                    } else {
                        ERROR_INVALID_PARAMETER as i32
                    };
                }
                let pkt = request_packet.cast::<DisplayConfigSdrWhiteLevel>();
                let mut out: DisplayConfigSdrWhiteLevel = unsafe { ptr::read_unaligned(pkt) };
                out.sdr_white_level = 1000;
                unsafe { ptr::write_unaligned(pkt, out) };
                ERROR_SUCCESS as i32
            }
            _ => ERROR_NOT_SUPPORTED as i32,
        }
    }

    // ---- Group 4: Raw input discovery & buffered reads ----

    /// `user32.dll!GetRawInputDeviceList` enumerating deterministic mouse + keyboard raw devices.
    ///
    /// # Safety
    /// If non-null, `p_raw_input_device_list` must hold `*pui_num_devices` entries of `cb_size` bytes.
    pub unsafe fn get_raw_input_device_list(
        &self,
        p_raw_input_device_list: *mut RawInputDeviceListEntry,
        pui_num_devices: *mut u32,
        cb_size: u32,
    ) -> u32 {
        self.record_call("GetRawInputDeviceList", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(pui_num_devices)
            || cb_size != std::mem::size_of::<RawInputDeviceListEntry>() as u32
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let entries = [
            RawInputDeviceListEntry {
                h_device: VIRTUAL_RAW_MOUSE_HANDLE,
                dw_type: RIM_TYPEMOUSE,
            },
            RawInputDeviceListEntry {
                h_device: VIRTUAL_RAW_KEYBOARD_HANDLE,
                dw_type: RIM_TYPEKEYBOARD,
            },
        ];
        if p_raw_input_device_list.is_null() {
            // SAFETY: Validated non-null `pui_num_devices`.
            unsafe { ptr::write_unaligned(pui_num_devices, entries.len() as u32) };
            self.set_last_error(0);
            return 0;
        }
        if !is_valid_guest_ptr(p_raw_input_device_list) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        // SAFETY: Validated `pui_num_devices`.
        let cap = unsafe { ptr::read_unaligned(pui_num_devices) };
        unsafe { ptr::write_unaligned(pui_num_devices, entries.len() as u32) };
        if (cap as usize) < entries.len() {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return u32::MAX;
        }
        for (idx, entry) in entries.iter().enumerate() {
            // SAFETY: `cap >= entries.len()` guarantees capacity.
            unsafe { ptr::write_unaligned(p_raw_input_device_list.add(idx), *entry) };
        }
        self.set_last_error(0);
        entries.len() as u32
    }

    /// `user32.dll!GetRawInputDeviceInfoA` querying ANSI device name, info, or preparsed data.
    ///
    /// # Safety
    /// `pcb_size` must be a valid `u32` pointer; `p_data` must hold `*pcb_size` bytes/chars if non-null.
    pub unsafe fn get_raw_input_device_info_a(
        &self,
        h_device: *mut c_void,
        ui_command: u32,
        p_data: *mut c_void,
        pcb_size: *mut u32,
    ) -> u32 {
        self.record_call("GetRawInputDeviceInfoA", HleCallDisposition::Handled);
        unsafe { self.raw_input_device_info_common(h_device, ui_command, p_data, pcb_size, false) }
    }

    /// `user32.dll!GetRawInputDeviceInfoW` querying UTF-16LE device name, info, or preparsed data.
    ///
    /// # Safety
    /// `pcb_size` must be a valid `u32` pointer; `p_data` must hold `*pcb_size` units/bytes if non-null.
    pub unsafe fn get_raw_input_device_info_w(
        &self,
        h_device: *mut c_void,
        ui_command: u32,
        p_data: *mut c_void,
        pcb_size: *mut u32,
    ) -> u32 {
        self.record_call("GetRawInputDeviceInfoW", HleCallDisposition::Handled);
        unsafe { self.raw_input_device_info_common(h_device, ui_command, p_data, pcb_size, true) }
    }

    unsafe fn raw_input_device_info_common(
        &self,
        h_device: *mut c_void,
        ui_command: u32,
        p_data: *mut c_void,
        pcb_size: *mut u32,
        wide: bool,
    ) -> u32 {
        if !is_valid_guest_ptr(pcb_size) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let dev = h_device as usize;
        let (dev_type, dev_name) = match dev {
            VIRTUAL_RAW_MOUSE_HANDLE => (RIM_TYPEMOUSE, VIRTUAL_RAW_MOUSE_NAME),
            VIRTUAL_RAW_KEYBOARD_HANDLE => (RIM_TYPEKEYBOARD, VIRTUAL_RAW_KEYBOARD_NAME),
            _ => {
                self.set_last_error(ERROR_INVALID_HANDLE);
                return u32::MAX;
            }
        };

        match ui_command {
            RIDI_DEVICENAME => {
                let needed_chars = (dev_name.len() + 1) as u32;
                if p_data.is_null() {
                    unsafe { ptr::write_unaligned(pcb_size, needed_chars) };
                    self.set_last_error(0);
                    return 0;
                }
                if !is_valid_guest_ptr(p_data) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return u32::MAX;
                }
                let cap = unsafe { ptr::read_unaligned(pcb_size) };
                unsafe { ptr::write_unaligned(pcb_size, needed_chars) };
                if cap < needed_chars {
                    self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                    return u32::MAX;
                }
                if wide {
                    let units: Vec<u16> =
                        dev_name.encode_utf16().chain(std::iter::once(0)).collect();
                    unsafe {
                        ptr::copy_nonoverlapping(units.as_ptr(), p_data.cast::<u16>(), units.len());
                    }
                } else {
                    let mut bytes = dev_name.as_bytes().to_vec();
                    bytes.push(0);
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), p_data.cast::<u8>(), bytes.len());
                    }
                }
                self.set_last_error(0);
                needed_chars
            }
            RIDI_DEVICEINFO => {
                let needed_bytes = std::mem::size_of::<RidDeviceInfo>() as u32;
                if p_data.is_null() {
                    unsafe { ptr::write_unaligned(pcb_size, needed_bytes) };
                    self.set_last_error(0);
                    return 0;
                }
                if !is_valid_guest_ptr(p_data) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return u32::MAX;
                }
                let cap = unsafe { ptr::read_unaligned(pcb_size) };
                unsafe { ptr::write_unaligned(pcb_size, needed_bytes) };
                if cap < needed_bytes {
                    self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                    return u32::MAX;
                }
                let info = if dev_type == RIM_TYPEMOUSE {
                    RidDeviceInfo {
                        cb_size: needed_bytes,
                        dw_type: RIM_TYPEMOUSE,
                        info: RidDeviceInfoUnion {
                            mouse: RidDeviceInfoMouse {
                                dw_id: 256,
                                dw_number_of_buttons: 5,
                                dw_sample_rate: 1000,
                                f_has_horizontal_wheel: 1,
                            },
                        },
                    }
                } else {
                    RidDeviceInfo {
                        cb_size: needed_bytes,
                        dw_type: RIM_TYPEKEYBOARD,
                        info: RidDeviceInfoUnion {
                            keyboard: RidDeviceInfoKeyboard {
                                dw_type: 81,
                                dw_sub_type: 0,
                                dw_keyboard_mode: 1,
                                dw_number_of_function_keys: 12,
                                dw_number_of_indicators: 3,
                                dw_number_of_keys_total: 104,
                            },
                        },
                    }
                };
                unsafe { ptr::write_unaligned(p_data.cast::<RidDeviceInfo>(), info) };
                self.set_last_error(0);
                needed_bytes
            }
            RIDI_PREPARSEDDATA => {
                unsafe { ptr::write_unaligned(pcb_size, 0) };
                self.set_last_error(0);
                0
            }
            _ => {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                u32::MAX
            }
        }
    }

    /// `user32.dll!GetRawInputBuffer` draining queued `RAWINPUT` structures into `p_data`.
    ///
    /// # Safety
    /// `pcb_size` must be a valid `u32` pointer; if non-null, `p_data` must hold `*pcb_size` bytes.
    pub unsafe fn get_raw_input_buffer(
        &self,
        p_data: *mut c_void,
        pcb_size: *mut u32,
        cb_size_header: u32,
    ) -> u32 {
        self.record_call("GetRawInputBuffer", HleCallDisposition::Handled);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputbuffer
        if !raw_buffer_valid(pcb_size, 4) || cb_size_header != RAW_HEADER_SIZE {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        if let Some(windows) = self.windows() {
            let capacity = if p_data.is_null() {
                0
            } else {
                // SAFETY: For data calls the caller supplies an initialized UINT.
                let cap = unsafe { pcb_size.read_unaligned() } as usize;
                if !raw_buffer_valid(p_data, cap) {
                    self.set_last_error(ERROR_INVALID_PARAMETER);
                    return u32::MAX;
                }
                cap
            };
            if windows.accepts_raw_input() {
                super::godot_batch3::poll_window_input();
            }
            if p_data.is_null() {
                let needed = windows.raw_input_buffer_size();
                // SAFETY: The caller supplies one writable UINT even for a size query.
                unsafe { pcb_size.write_unaligned(needed as u32) };
                self.set_last_error(0);
                return 0;
            }
            let packets = match windows.drain_raw_input(capacity) {
                Ok(packets) => packets,
                Err(needed) => {
                    // SAFETY: The caller supplies one writable UINT.
                    unsafe { pcb_size.write_unaligned(needed as u32) };
                    self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                    return u32::MAX;
                }
            };
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-nextrawinputblock
            // Each supported Win64 packet size already includes any stride padding.
            let mut written = 0;
            for packet in &packets {
                let bytes = packet.as_slice();
                // SAFETY: The queue returned whole packets within capacity.
                // Its snapshot is separate from the caller's writable buffer.
                unsafe {
                    ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        p_data.cast::<u8>().add(written),
                        bytes.len(),
                    );
                }
                written += bytes.len();
            }
            // SAFETY: The caller supplies one writable UINT.
            unsafe { pcb_size.write_unaligned(written as u32) };
            self.set_last_error(0);
            return packets.len() as u32;
        }

        // Synthetic packets are available only in the standalone harness.
        let mut queue = self
            .raw_input_buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if p_data.is_null() {
            let needed = queue.front().map_or(0u32, |pkt| pkt.len() as u32);
            unsafe { ptr::write_unaligned(pcb_size, needed) };
            self.set_last_error(0);
            return 0;
        }
        if !is_valid_guest_ptr(p_data) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let cap = unsafe { ptr::read_unaligned(pcb_size) } as usize;
        let Some(first_len) = queue.front().map(Vec::len) else {
            unsafe { ptr::write_unaligned(pcb_size, 0) };
            self.set_last_error(0);
            return 0;
        };
        if cap < first_len {
            unsafe { ptr::write_unaligned(pcb_size, first_len as u32) };
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return u32::MAX;
        }

        let base = p_data.cast::<u8>();
        let mut offset = 0usize;
        let mut written_count = 0u32;
        while let Some(front) = queue.front() {
            let aligned_off = (offset + 7) & !7;
            if aligned_off.saturating_add(front.len()) > cap {
                break;
            }
            let pkt = queue.pop_front().expect("front was Some");
            // SAFETY: Bounds checked against `cap`.
            unsafe {
                ptr::copy_nonoverlapping(pkt.as_ptr(), base.add(aligned_off), pkt.len());
            }
            offset = aligned_off + pkt.len();
            written_count = written_count.saturating_add(1);
        }
        unsafe { ptr::write_unaligned(pcb_size, offset as u32) };
        self.set_last_error(0);
        written_count
    }

    // ---- Group 5: Startup, DPI, window metadata, focus & hierarchy ----

    /// `user32.dll!DisableProcessWindowsGhosting` marking window ghosting disabled.
    pub fn disable_process_windows_ghosting(&self) {
        self.record_call("DisableProcessWindowsGhosting", HleCallDisposition::Handled);
        self.ghosting_disabled.store(true, Ordering::Release);
        self.set_last_error(0);
    }

    /// `user32.dll!IsProcessDPIAware` returning current process DPI awareness state.
    #[must_use]
    pub fn is_process_dpi_aware(&self) -> i32 {
        self.record_call("IsProcessDPIAware", HleCallDisposition::Handled);
        i32::from(self.dpi_aware.load(Ordering::Acquire))
    }

    /// `user32.dll!GetWindowThreadProcessId` returning thread ID and optional process ID for `h_wnd`.
    ///
    /// # Safety
    /// If non-null, `lpdw_process_id` must be a writable `u32` pointer.
    pub unsafe fn get_window_thread_process_id(
        &self,
        h_wnd: *mut c_void,
        lpdw_process_id: *mut u32,
    ) -> u32 {
        self.record_call("GetWindowThreadProcessId", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if !lpdw_process_id.is_null() {
            if !is_valid_guest_ptr(lpdw_process_id) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: Validated guest pointer for process ID out-parameter.
            unsafe { ptr::write_unaligned(lpdw_process_id, std::process::id()) };
        }
        let tid = self
            .standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .map_or_else(|| self.current_tid(), |d| d.thread_id.max(1));
        self.set_last_error(0);
        tid
    }

    /// `user32.dll!GetWindowTextLengthW` returning the UTF-16 code unit length of `h_wnd`'s title.
    pub fn get_window_text_length_w(&self, h_wnd: *mut c_void) -> i32 {
        self.record_call("GetWindowTextLengthW", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        let title = self.window_title(h).or_else(|| {
            self.windows()
                .and_then(|wins| wins.window_state(h))
                .filter(|st| !st.destroyed)
                .map(|st| st.title)
        });
        let Some(title) = title else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        };
        self.set_last_error(0);
        title.encode_utf16().count() as i32
    }

    /// `user32.dll!GetWindowTextW` copying `h_wnd`'s title into `lp_string` with NUL truncation.
    ///
    /// # Safety
    /// `lp_string` must be writable for `n_max_count` `u16` elements when `n_max_count > 0`.
    pub unsafe fn get_window_text_w(
        &self,
        h_wnd: *mut c_void,
        lp_string: *mut u16,
        n_max_count: i32,
    ) -> i32 {
        self.record_call("GetWindowTextW", HleCallDisposition::Handled);
        if n_max_count <= 0 || !is_valid_guest_ptr(lp_string) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = h_wnd as usize as u64;
        let title = self.window_title(h).or_else(|| {
            self.windows()
                .and_then(|wins| wins.window_state(h))
                .filter(|st| !st.destroyed)
                .map(|st| st.title)
        });
        let Some(title) = title else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        };
        let units: Vec<u16> = title.encode_utf16().collect();
        let copy_len = units.len().min((n_max_count as usize).saturating_sub(1));
        // SAFETY: `n_max_count > 0` guarantees room for `copy_len` units plus trailing NUL.
        unsafe {
            if copy_len > 0 {
                ptr::copy_nonoverlapping(units.as_ptr(), lp_string, copy_len);
            }
            *lp_string.add(copy_len) = 0;
        }
        self.set_last_error(0);
        copy_len as i32
    }

    /// `user32.dll!IsWindowVisible` returning non-zero when `h_wnd` is valid and visible.
    pub fn is_window_visible(&self, h_wnd: *mut c_void) -> i32 {
        self.record_call("IsWindowVisible", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if h == 0 {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(h) {
                if st.destroyed {
                    self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
                    return 0;
                }
                self.set_last_error(0);
                return i32::from(st.visible);
            }
        }
        let map = self
            .standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get(&h) {
            self.set_last_error(0);
            i32::from(entry.visible)
        } else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            0
        }
    }

    /// `user32.dll!IsZoomed` returning non-zero when `h_wnd` is maximized.
    pub fn is_zoomed(&self, h_wnd: *mut c_void) -> i32 {
        self.record_call("IsZoomed", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if h == 0 {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(h) {
                if st.destroyed {
                    self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
                    return 0;
                }
                self.set_last_error(0);
                let zoomed = st.show_cmd == SW_SHOWMAXIMIZED || (st.style & WS_MAXIMIZE) != 0;
                return i32::from(zoomed);
            }
        }
        let map = self
            .standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get(&h) {
            self.set_last_error(0);
            i32::from(entry.maximized)
        } else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            0
        }
    }

    /// `user32.dll!SetFocus` setting keyboard focus to `h_wnd` (or clearing on null) and returning previous HWND.
    pub fn set_focus(&self, h_wnd: *mut c_void) -> *mut c_void {
        self.record_call("SetFocus", HleCallDisposition::Handled);
        if h_wnd.is_null() {
            let prev = self.focus_hwnd.swap(0, Ordering::AcqRel);
            if let Some(wins) = self.windows() {
                wins.post_focus_change(prev, 0);
            }
            self.set_last_error(0);
            return prev as usize as *mut c_void;
        }
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return ptr::null_mut();
        }
        let prev = self.focus_hwnd.swap(h, Ordering::AcqRel);
        if let Some(wins) = self.windows() {
            wins.post_focus_change(prev, h);
        }
        self.set_last_error(0);
        prev as usize as *mut c_void
    }

    /// `user32.dll!SetForegroundWindow` bringing `h_wnd` to the foreground when valid.
    pub fn set_foreground_window(&self, h_wnd: *mut c_void) -> i32 {
        self.record_call("SetForegroundWindow", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        self.foreground_hwnd.store(h, Ordering::Release);
        self.set_last_error(0);
        1
    }

    /// `user32.dll!GetParent` returning the tracked parent HWND of `h_wnd` (null for top-level windows).
    pub fn get_parent(&self, h_wnd: *mut c_void) -> *mut c_void {
        self.record_call("GetParent", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return ptr::null_mut();
        }
        if let Some(&parent) = self
            .window_parents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
        {
            self.set_last_error(0);
            return parent as usize as *mut c_void;
        }
        let parent = self
            .standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .map_or(0, |d| d.parent);
        self.set_last_error(0);
        parent as usize as *mut c_void
    }

    // ---- Group 6: Caret & icon lifecycle ----

    /// `user32.dll!CreateCaret` creating or replacing the active window caret.
    pub fn create_caret(
        &self,
        h_wnd: *mut c_void,
        h_bitmap: *mut c_void,
        n_width: i32,
        n_height: i32,
    ) -> i32 {
        self.record_call("CreateCaret", HleCallDisposition::Handled);
        let h = h_wnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if n_width < 0 || n_height < 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        *self
            .caret
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(CaretState {
            hwnd: h,
            h_bitmap: h_bitmap as usize,
            width: n_width.max(1),
            height: n_height.max(1),
            x: 0,
            y: 0,
        });
        self.set_last_error(0);
        1
    }

    /// `user32.dll!SetCaretPos` updating the active caret's client coordinates.
    pub fn set_caret_pos(&self, x: i32, y: i32) -> i32 {
        self.record_call("SetCaretPos", HleCallDisposition::Handled);
        let mut caret = self
            .caret
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ref mut state) = *caret else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        state.x = x;
        state.y = y;
        self.set_last_error(0);
        1
    }

    /// `user32.dll!DestroyCaret` destroying the currently active caret.
    pub fn destroy_caret(&self) -> i32 {
        self.record_call("DestroyCaret", HleCallDisposition::Handled);
        let prev = self
            .caret
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if prev.is_some() {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            0
        }
    }

    /// `user32.dll!CreateIconIndirect` allocating a tracked icon/cursor handle from `ICONINFO`.
    ///
    /// # Safety
    /// `piconinfo` must point to a readable `IconInfo` (`32` bytes).
    pub unsafe fn create_icon_indirect(&self, piconinfo: *const IconInfo) -> *mut c_void {
        self.record_call("CreateIconIndirect", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(piconinfo) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        // SAFETY: Validated guest pointer for 32-byte `ICONINFO`.
        let info = unsafe { ptr::read_unaligned(piconinfo) };
        if info.hbm_mask.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let handle = self.next_icon_handle.fetch_add(1, Ordering::Relaxed);
        self.icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                TrackedIcon {
                    is_icon: info.f_icon != 0,
                    x_hotspot: info.x_hotspot,
                    y_hotspot: info.y_hotspot,
                    hbm_mask: info.hbm_mask as usize,
                    hbm_color: info.hbm_color as usize,
                },
            );
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `user32.dll!DestroyIcon` releasing a handle allocated by `CreateIconIndirect`.
    pub fn destroy_icon(&self, h_icon: *mut c_void) -> i32 {
        self.record_call("DestroyIcon", HleCallDisposition::Handled);
        if h_icon.is_null() {
            self.set_last_error(ERROR_INVALID_CURSOR_HANDLE);
            return 0;
        }
        let raw = h_icon as usize;
        let removed = self
            .icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&raw)
            .is_some();
        if removed || raw == STATIC_SHARED_ICON_HANDLE {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_CURSOR_HANDLE);
            0
        }
    }
}

// ---- Shared Helpers ----

unsafe fn parse_prop_key(lp_string: *const u16) -> Option<PropKey> {
    let raw = lp_string as usize;
    if raw == 0 {
        return None;
    }
    if raw <= 0xFFFF {
        return Some(PropKey::Atom(raw as u16));
    }
    // SAFETY: Non-atom pointer >= 0x10000 checked below by `read_wstr_bounded`.
    let name = unsafe { read_wstr_bounded(lp_string, 256) }?;
    if name.is_empty() {
        return None;
    }
    Some(PropKey::Name(name.to_ascii_lowercase()))
}

fn is_valid_qdc_flags(flags: u32) -> bool {
    if (flags & !QDC_ALLOWED_MASK) != 0 {
        return false;
    }
    let base = flags & 0x0000_0007;
    base.count_ones() == 1
}

fn primary_video_signal_info() -> DisplayConfigVideoSignalInfo {
    DisplayConfigVideoSignalInfo {
        pixel_rate: 148_500_000,
        h_sync_freq: DisplayConfigRational {
            numerator: 67_500,
            denominator: 1,
        },
        v_sync_freq: DisplayConfigRational {
            numerator: PRIMARY_REFRESH_HZ,
            denominator: 1,
        },
        active_size: DisplayConfig2DRegion {
            cx: PRIMARY_DISPLAY_WIDTH,
            cy: PRIMARY_DISPLAY_HEIGHT,
        },
        total_size: DisplayConfig2DRegion { cx: 2200, cy: 1125 },
        video_standard: 255, // D3DKMDT_VSS_OTHER
        scan_line_ordering: DISPLAYCONFIG_SCANLINE_ORDERING_PROGRESSIVE,
    }
}

fn build_primary_display_path(virtual_aware: bool) -> DisplayConfigPathInfo {
    let source_mode_idx = 0;
    let target_mode_idx = if virtual_aware { 1 << 16 } else { 1 };
    DisplayConfigPathInfo {
        source_info: DisplayConfigPathSourceInfo {
            adapter_id: PRIMARY_ADAPTER_LUID,
            id: PRIMARY_SOURCE_ID,
            mode_info_idx: source_mode_idx,
            status_flags: DISPLAYCONFIG_SOURCE_IN_USE,
        },
        target_info: DisplayConfigPathTargetInfo {
            adapter_id: PRIMARY_ADAPTER_LUID,
            id: PRIMARY_TARGET_ID,
            mode_info_idx: target_mode_idx,
            output_technology: DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EXTERNAL,
            rotation: DISPLAYCONFIG_ROTATION_IDENTITY,
            scaling: DISPLAYCONFIG_SCALING_IDENTITY,
            refresh_rate: DisplayConfigRational {
                numerator: PRIMARY_REFRESH_HZ,
                denominator: 1,
            },
            scan_line_ordering: DISPLAYCONFIG_SCANLINE_ORDERING_PROGRESSIVE,
            target_available: 1,
            status_flags: DISPLAYCONFIG_TARGET_IN_USE,
        },
        flags: DISPLAYCONFIG_PATH_ACTIVE,
    }
}

fn build_primary_display_modes() -> [DisplayConfigModeInfo; 2] {
    let source_mode = DisplayConfigModeInfo {
        info_type: DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE,
        id: PRIMARY_SOURCE_ID,
        adapter_id: PRIMARY_ADAPTER_LUID,
        mode: DisplayConfigModeUnion {
            source_mode: DisplayConfigSourceMode {
                width: PRIMARY_DISPLAY_WIDTH,
                height: PRIMARY_DISPLAY_HEIGHT,
                pixel_format: DISPLAYCONFIG_PIXELFORMAT_32BPP,
                position_x: 0,
                position_y: 0,
            },
        },
    };
    let target_mode = DisplayConfigModeInfo {
        info_type: DISPLAYCONFIG_MODE_INFO_TYPE_TARGET,
        id: PRIMARY_TARGET_ID,
        adapter_id: PRIMARY_ADAPTER_LUID,
        mode: DisplayConfigModeUnion {
            target_mode: primary_video_signal_info(),
        },
    };
    [source_mode, target_mode]
}

fn write_wide_fixed<const N: usize>(dst: &mut [u16; N], text: &str) {
    dst.fill(0);
    for (slot, unit) in dst
        .iter_mut()
        .take(N.saturating_sub(1))
        .zip(text.encode_utf16())
    {
        *slot = unit;
    }
}

// ---- Win64 ABI Exports (`user32.dll`) ----

win64_abi_fn!(hle_call_window_proc_w(
    lp_prev_wnd_func: usize,
    h_wnd: *mut c_void,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .call_window_proc_w(lp_prev_wnd_func, h_wnd, msg, w_param, l_param)
    }
});

win64_abi_fn!(hle_set_prop_w(
    h_wnd: *mut c_void,
    lp_string: *const u16,
    h_data: *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .set_prop_w(h_wnd, lp_string, h_data)
    }
});

win64_abi_fn!(hle_get_prop_w(h_wnd: *mut c_void, lp_string: *const u16) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_prop_w(h_wnd, lp_string)
    }
});

win64_abi_fn!(hle_remove_prop_w(h_wnd: *mut c_void, lp_string: *const u16) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .remove_prop_w(h_wnd, lp_string)
    }
});

win64_abi_fn!(hle_get_message_time() -> i32 {
    default_os_ext().godot_user32_batch6.get_message_time()
});

win64_abi_fn!(hle_get_message_extra_info() -> isize {
    default_os_ext().godot_user32_batch6.get_message_extra_info()
});

win64_abi_fn!(hle_get_double_click_time() -> u32 {
    default_os_ext().godot_user32_batch6.get_double_click_time()
});

win64_abi_fn!(hle_track_mouse_event(lp_event_track: *mut TrackMouseEventData) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .track_mouse_event(lp_event_track)
    }
});

win64_abi_fn!(hle_get_display_config_buffer_sizes(
    flags: u32,
    num_path_array_elements: *mut u32,
    num_mode_info_array_elements: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_display_config_buffer_sizes(
                flags,
                num_path_array_elements,
                num_mode_info_array_elements,
            )
    }
});

win64_abi_fn!(hle_query_display_config(
    flags: u32,
    num_path_array_elements: *mut u32,
    path_array: *mut DisplayConfigPathInfo,
    num_mode_info_array_elements: *mut u32,
    mode_info_array: *mut DisplayConfigModeInfo,
    current_topology_id: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .query_display_config(
                flags,
                num_path_array_elements,
                path_array,
                num_mode_info_array_elements,
                mode_info_array,
                current_topology_id,
            )
    }
});

win64_abi_fn!(hle_display_config_get_device_info(
    request_packet: *mut DisplayConfigDeviceInfoHeader,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .display_config_get_device_info(request_packet)
    }
});

win64_abi_fn!(hle_get_raw_input_device_list(
    p_raw_input_device_list: *mut RawInputDeviceListEntry,
    pui_num_devices: *mut u32,
    cb_size: u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_raw_input_device_list(p_raw_input_device_list, pui_num_devices, cb_size)
    }
});

win64_abi_fn!(hle_get_raw_input_device_info_a(
    h_device: *mut c_void,
    ui_command: u32,
    p_data: *mut c_void,
    pcb_size: *mut u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_raw_input_device_info_a(h_device, ui_command, p_data, pcb_size)
    }
});

win64_abi_fn!(hle_get_raw_input_device_info_w(
    h_device: *mut c_void,
    ui_command: u32,
    p_data: *mut c_void,
    pcb_size: *mut u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_raw_input_device_info_w(h_device, ui_command, p_data, pcb_size)
    }
});

win64_abi_fn!(hle_get_raw_input_buffer(
    p_data: *mut c_void,
    pcb_size: *mut u32,
    cb_size_header: u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_raw_input_buffer(p_data, pcb_size, cb_size_header)
    }
});

win64_abi_fn!(hle_disable_process_windows_ghosting() -> () {
    default_os_ext()
        .godot_user32_batch6
        .disable_process_windows_ghosting();
});

win64_abi_fn!(hle_is_process_dpi_aware() -> i32 {
    default_os_ext().godot_user32_batch6.is_process_dpi_aware()
});

win64_abi_fn!(hle_get_window_thread_process_id(
    h_wnd: *mut c_void,
    lpdw_process_id: *mut u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_window_thread_process_id(h_wnd, lpdw_process_id)
    }
});

win64_abi_fn!(hle_get_window_text_length_w(h_wnd: *mut c_void) -> i32 {
    default_os_ext()
        .godot_user32_batch6
        .get_window_text_length_w(h_wnd)
});

win64_abi_fn!(hle_get_window_text_w(
    h_wnd: *mut c_void,
    lp_string: *mut u16,
    n_max_count: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_window_text_w(h_wnd, lp_string, n_max_count)
    }
});

win64_abi_fn!(hle_is_window_visible(h_wnd: *mut c_void) -> i32 {
    default_os_ext().godot_user32_batch6.is_window_visible(h_wnd)
});

win64_abi_fn!(hle_is_zoomed(h_wnd: *mut c_void) -> i32 {
    default_os_ext().godot_user32_batch6.is_zoomed(h_wnd)
});

win64_abi_fn!(hle_set_focus(h_wnd: *mut c_void) -> *mut c_void {
    let ctx = default_os_ext();
    let prev = ctx.godot_user32_batch6.set_focus(h_wnd);
    let err = ctx.godot_user32_batch6.last_error();
    if err == 0 {
        *ctx.sdl3_raylib_wgpu
            .focused_hwnd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = h_wnd as usize as u64;
    }
    prev
});

win64_abi_fn!(hle_set_foreground_window(h_wnd: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    let res = ctx.godot_user32_batch6.set_foreground_window(h_wnd);
    if res != 0 {
        ctx.engine_ui.note_window_created(h_wnd as usize as u64);
    }
    res
});

win64_abi_fn!(hle_get_parent(h_wnd: *mut c_void) -> *mut c_void {
    default_os_ext().godot_user32_batch6.get_parent(h_wnd)
});

win64_abi_fn!(hle_create_caret(
    h_wnd: *mut c_void,
    h_bitmap: *mut c_void,
    n_width: i32,
    n_height: i32,
) -> i32 {
    default_os_ext()
        .godot_user32_batch6
        .create_caret(h_wnd, h_bitmap, n_width, n_height)
});

win64_abi_fn!(hle_set_caret_pos(x: i32, y: i32) -> i32 {
    default_os_ext().godot_user32_batch6.set_caret_pos(x, y)
});

win64_abi_fn!(hle_destroy_caret() -> i32 {
    default_os_ext().godot_user32_batch6.destroy_caret()
});

win64_abi_fn!(hle_create_icon_indirect(piconinfo: *const IconInfo) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .create_icon_indirect(piconinfo)
    }
});

win64_abi_fn!(hle_destroy_icon(h_icon: *mut c_void) -> i32 {
    default_os_ext().godot_user32_batch6.destroy_icon(h_icon)
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    if dll != USER32_DLL {
        return None;
    }
    let addr: usize = match sym {
        "CallWindowProcW" => hle_call_window_proc_w as *const () as usize,
        "SetPropW" => hle_set_prop_w as *const () as usize,
        "GetPropW" => hle_get_prop_w as *const () as usize,
        "RemovePropW" => hle_remove_prop_w as *const () as usize,
        "GetMessageTime" => hle_get_message_time as *const () as usize,
        "GetMessageExtraInfo" => hle_get_message_extra_info as *const () as usize,
        "GetDoubleClickTime" => hle_get_double_click_time as *const () as usize,
        "TrackMouseEvent" => hle_track_mouse_event as *const () as usize,
        "GetDisplayConfigBufferSizes" => hle_get_display_config_buffer_sizes as *const () as usize,
        "QueryDisplayConfig" => hle_query_display_config as *const () as usize,
        "DisplayConfigGetDeviceInfo" => hle_display_config_get_device_info as *const () as usize,
        "GetRawInputDeviceList" => hle_get_raw_input_device_list as *const () as usize,
        "GetRawInputDeviceInfoA" => hle_get_raw_input_device_info_a as *const () as usize,
        "GetRawInputDeviceInfoW" => hle_get_raw_input_device_info_w as *const () as usize,
        "GetRawInputBuffer" => hle_get_raw_input_buffer as *const () as usize,
        "DisableProcessWindowsGhosting" => {
            hle_disable_process_windows_ghosting as *const () as usize
        }
        "IsProcessDPIAware" => hle_is_process_dpi_aware as *const () as usize,
        "GetWindowThreadProcessId" => hle_get_window_thread_process_id as *const () as usize,
        "GetWindowTextLengthW" => hle_get_window_text_length_w as *const () as usize,
        "GetWindowTextW" => hle_get_window_text_w as *const () as usize,
        "IsWindowVisible" => hle_is_window_visible as *const () as usize,
        "IsZoomed" => hle_is_zoomed as *const () as usize,
        "SetFocus" => hle_set_focus as *const () as usize,
        "SetForegroundWindow" => hle_set_foreground_window as *const () as usize,
        "GetParent" => hle_get_parent as *const () as usize,
        "CreateCaret" => hle_create_caret as *const () as usize,
        "SetCaretPos" => hle_set_caret_pos as *const () as usize,
        "DestroyCaret" => hle_destroy_caret as *const () as usize,
        "CreateIconIndirect" => hle_create_icon_indirect as *const () as usize,
        "DestroyIcon" => hle_destroy_icon as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use crate::window::{CreateWindowDesc, SW_HIDE, SW_SHOWNORMAL};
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

    fn read_wide_z_fixed(units: &[u16]) -> String {
        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        String::from_utf16_lossy(&units[..end])
    }

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "godot-user32-batch6-tests",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn sample_wndproc(
        hwnd: *mut c_void,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        if msg == 0x0401 {
            return (hwnd as isize)
                .wrapping_add(w_param as isize)
                .wrapping_add(l_param);
        }
        42
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn sample_wndproc(
        hwnd: *mut c_void,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        if msg == 0x0401 {
            return (hwnd as isize)
                .wrapping_add(w_param as isize)
                .wrapping_add(l_param);
        }
        42
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_30_user32_batch6_symbols() {
        let expected = [
            "CallWindowProcW",
            "GetPropW",
            "SetPropW",
            "RemovePropW",
            "GetMessageTime",
            "GetMessageExtraInfo",
            "GetDoubleClickTime",
            "TrackMouseEvent",
            "GetDisplayConfigBufferSizes",
            "QueryDisplayConfig",
            "DisplayConfigGetDeviceInfo",
            "GetRawInputDeviceList",
            "GetRawInputDeviceInfoA",
            "GetRawInputDeviceInfoW",
            "GetRawInputBuffer",
            "DisableProcessWindowsGhosting",
            "IsProcessDPIAware",
            "GetWindowThreadProcessId",
            "GetWindowTextLengthW",
            "GetWindowTextW",
            "IsWindowVisible",
            "IsZoomed",
            "SetFocus",
            "SetForegroundWindow",
            "GetParent",
            "CreateCaret",
            "SetCaretPos",
            "DestroyCaret",
            "CreateIconIndirect",
            "DestroyIcon",
        ];
        assert_eq!(expected.len(), 30);
        for sym in expected {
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
    fn call_window_proc_and_window_props_roundtrip_and_validate_hwnd() {
        let st = GodotUser32Batch6State::new();
        let hwnd_val: u64 = 0x10_0001;
        let hwnd = hwnd_val as usize as *mut c_void;
        let bad_hwnd = 0xDEADusize as *mut c_void;
        st.register_standalone_window(hwnd_val, StandaloneWindowDesc::default());

        // CallWindowProcW forwards to valid WndProc and safely handles null/low pointers.
        unsafe {
            assert_eq!(st.call_window_proc_w(0, hwnd, 1, 2, 3), 0);
            assert_eq!(st.last_error(), 0);
            assert_eq!(st.call_window_proc_w(0x123, hwnd, 1, 2, 3), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            let fn_addr = sample_wndproc as *const () as usize;
            let res = st.call_window_proc_w(fn_addr, 100usize as *mut c_void, 0x0401, 20, 5);
            assert_eq!(res, 125);
            assert_eq!(st.last_error(), 0);
        }

        // SetPropW / GetPropW / RemovePropW with string (case-insensitive) and atom keys.
        let prop_upper = wide_z("GodotDisplayPtr");
        let prop_lower = wide_z("godotdisplayptr");
        let payload = 0xCAFE_BABEusize as *mut c_void;
        let atom_key = 0x0042usize as *const u16;
        let atom_val = 0xBEEFusize as *mut c_void;

        unsafe {
            // Null & invalid HWND rejection
            assert_eq!(
                st.set_prop_w(ptr::null_mut(), prop_upper.as_ptr(), payload),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
            assert_eq!(st.set_prop_w(bad_hwnd, prop_upper.as_ptr(), payload), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
            assert!(st
                .get_prop_w(ptr::null_mut(), prop_upper.as_ptr())
                .is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
            assert!(st.remove_prop_w(bad_hwnd, prop_upper.as_ptr()).is_null());
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

            // Invalid key (null / empty)
            assert_eq!(st.set_prop_w(hwnd, ptr::null(), payload), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            let empty_k = wide_z("");
            assert_eq!(st.set_prop_w(hwnd, empty_k.as_ptr(), payload), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            // Round-trip string property (case-insensitive) and atom property
            assert_eq!(st.set_prop_w(hwnd, prop_upper.as_ptr(), payload), 1);
            assert_eq!(st.get_prop_w(hwnd, prop_lower.as_ptr()), payload);
            assert_eq!(st.set_prop_w(hwnd, atom_key, atom_val), 1);
            assert_eq!(st.get_prop_w(hwnd, atom_key), atom_val);

            assert_eq!(st.remove_prop_w(hwnd, prop_lower.as_ptr()), payload);
            assert!(st.get_prop_w(hwnd, prop_upper.as_ptr()).is_null());
            assert!(st.remove_prop_w(hwnd, prop_lower.as_ptr()).is_null());
            assert_eq!(st.remove_prop_w(hwnd, atom_key), atom_val);
        }

        // Win64 ABI dispatch check
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let abi_call: abi_fn!(fn(usize, *mut c_void, u32, usize, isize) -> isize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CallWindowProcW").unwrap() as usize,
            )
        };
        unsafe {
            assert_eq!(
                abi_call(
                    sample_wndproc as *const () as usize,
                    ptr::null_mut(),
                    9,
                    0,
                    0
                ),
                42
            );
        }
    }

    #[test]
    fn input_timing_and_track_mouse_event_roundtrip() {
        let st = GodotUser32Batch6State::new();
        assert!(st.get_message_time() >= 1);
        st.note_message_time(Some(12_345));
        assert_eq!(st.get_message_time(), 12_345);
        st.note_message_time(None);

        assert_eq!(st.get_message_extra_info(), 0);
        st.set_message_extra_info(0xFF51_5700u32 as isize);
        assert_eq!(st.get_message_extra_info(), 0xFF51_5700u32 as isize);

        assert_eq!(st.get_double_click_time(), DEFAULT_DOUBLE_CLICK_TIME_MS);
        st.set_double_click_time(350);
        assert_eq!(st.get_double_click_time(), 350);

        let hwnd_val = 0x20_0001u64;
        st.register_standalone_window(hwnd_val, StandaloneWindowDesc::default());

        let mut tme = TrackMouseEventData {
            cb_size: std::mem::size_of::<TrackMouseEventData>() as u32,
            dw_flags: TME_LEAVE | TME_HOVER,
            hwnd_track: hwnd_val as usize,
            dw_hover_time: HOVER_DEFAULT,
        };
        unsafe {
            assert_eq!(st.track_mouse_event(ptr::null_mut()), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            let mut bad_size = tme;
            bad_size.cb_size = 8;
            assert_eq!(st.track_mouse_event(&mut bad_size), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            let mut bad_hwnd = tme;
            bad_hwnd.hwnd_track = 0;
            assert_eq!(st.track_mouse_event(&mut bad_hwnd), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

            assert_eq!(st.track_mouse_event(&mut tme), 1);

            let mut query = TrackMouseEventData {
                cb_size: std::mem::size_of::<TrackMouseEventData>() as u32,
                dw_flags: TME_QUERY,
                hwnd_track: hwnd_val as usize,
                dw_hover_time: 0,
            };
            assert_eq!(st.track_mouse_event(&mut query), 1);
            assert_eq!(query.dw_flags, TME_LEAVE | TME_HOVER);
            assert_eq!(query.dw_hover_time, DEFAULT_HOVER_TIME_MS);

            let mut cancel = TrackMouseEventData {
                cb_size: std::mem::size_of::<TrackMouseEventData>() as u32,
                dw_flags: TME_CANCEL | TME_HOVER,
                hwnd_track: hwnd_val as usize,
                dw_hover_time: 0,
            };
            assert_eq!(st.track_mouse_event(&mut cancel), 1);
            query.dw_flags = TME_QUERY;
            assert_eq!(st.track_mouse_event(&mut query), 1);
            assert_eq!(query.dw_flags, TME_LEAVE);
        }

        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let abi_dbl: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetDoubleClickTime").unwrap() as usize,
            )
        };
        let abi_time: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMessageTime").unwrap() as usize,
            )
        };
        let abi_extra: abi_fn!(fn() -> isize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMessageExtraInfo").unwrap() as usize,
            )
        };
        unsafe {
            assert_eq!(abi_dbl(), DEFAULT_DOUBLE_CLICK_TIME_MS);
            assert!(abi_time() >= 1);
            assert_eq!(abi_extra(), 0);
        }
    }

    #[test]
    fn display_config_buffer_sizes_query_and_device_info_roundtrip() {
        let st = GodotUser32Batch6State::new();
        let mut n_paths = 0u32;
        let mut n_modes = 0u32;

        unsafe {
            // Parameter validation
            assert_eq!(
                st.get_display_config_buffer_sizes(0, &mut n_paths, &mut n_modes),
                ERROR_INVALID_PARAMETER as i32
            );
            assert_eq!(
                st.get_display_config_buffer_sizes(
                    QDC_ONLY_ACTIVE_PATHS,
                    ptr::null_mut(),
                    &mut n_modes
                ),
                ERROR_INVALID_PARAMETER as i32
            );
            assert_eq!(
                st.get_display_config_buffer_sizes(
                    QDC_ONLY_ACTIVE_PATHS,
                    &mut n_paths,
                    ptr::null_mut()
                ),
                ERROR_INVALID_PARAMETER as i32
            );

            assert_eq!(
                st.get_display_config_buffer_sizes(
                    QDC_ONLY_ACTIVE_PATHS,
                    &mut n_paths,
                    &mut n_modes
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(n_paths, 1);
            assert_eq!(n_modes, 2);

            // Insufficient buffer handling
            let mut small_paths = [DisplayConfigPathInfo::default(); 1];
            let mut small_modes = [DisplayConfigModeInfo::default(); 2];
            let mut cap_p = 0u32;
            let mut cap_m = 2u32;
            assert_eq!(
                st.query_display_config(
                    QDC_ONLY_ACTIVE_PATHS,
                    &mut cap_p,
                    small_paths.as_mut_ptr(),
                    &mut cap_m,
                    small_modes.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                ERROR_INSUFFICIENT_BUFFER as i32
            );

            // Non-null topologyId rejected unless QDC_DATABASE_CURRENT
            let mut topo = 0u32;
            assert_eq!(
                st.query_display_config(
                    QDC_ONLY_ACTIVE_PATHS,
                    &mut n_paths,
                    small_paths.as_mut_ptr(),
                    &mut n_modes,
                    small_modes.as_mut_ptr(),
                    &mut topo,
                ),
                ERROR_INVALID_PARAMETER as i32
            );

            // Full QueryDisplayConfig round-trip with QDC_DATABASE_CURRENT
            assert_eq!(
                st.query_display_config(
                    QDC_DATABASE_CURRENT | QDC_VIRTUAL_MODE_AWARE,
                    &mut n_paths,
                    small_paths.as_mut_ptr(),
                    &mut n_modes,
                    small_modes.as_mut_ptr(),
                    &mut topo,
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(n_paths, 1);
            assert_eq!(n_modes, 2);
            assert_eq!(topo, DISPLAYCONFIG_TOPOLOGY_EXTERNAL);
            assert_eq!(small_paths[0].flags, DISPLAYCONFIG_PATH_ACTIVE);
            assert_eq!(small_paths[0].target_info.refresh_rate.numerator, 60);
            assert_eq!(small_paths[0].target_info.refresh_rate.denominator, 1);
            assert_eq!(
                small_modes[0].info_type,
                DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE
            );
            assert_eq!(small_modes[0].mode.source_mode.width, 1920);
            assert_eq!(small_modes[0].mode.source_mode.height, 1080);
            assert_eq!(
                small_modes[1].info_type,
                DISPLAYCONFIG_MODE_INFO_TYPE_TARGET
            );
            assert_eq!(
                small_modes[1].mode.target_mode.active_size,
                DisplayConfig2DRegion { cx: 1920, cy: 1080 }
            );
            assert_eq!(
                small_modes[1].mode.target_mode.v_sync_freq,
                DisplayConfigRational {
                    numerator: 60,
                    denominator: 1
                }
            );

            // DisplayConfigGetDeviceInfo: source name, target name, preferred mode, adapter name
            let mut src_name = DisplayConfigSourceDeviceName {
                header: DisplayConfigDeviceInfoHeader {
                    info_type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                    size: std::mem::size_of::<DisplayConfigSourceDeviceName>() as u32,
                    adapter_id: small_paths[0].source_info.adapter_id,
                    id: small_paths[0].source_info.id,
                },
                view_gdi_device_name: [0; 32],
            };
            assert_eq!(
                st.display_config_get_device_info((&raw mut src_name.header).cast()),
                ERROR_SUCCESS as i32
            );
            assert_eq!(
                read_wide_z_fixed(&src_name.view_gdi_device_name),
                r"\\.\DISPLAY1"
            );

            let mut tgt_name = DisplayConfigTargetDeviceName {
                header: DisplayConfigDeviceInfoHeader {
                    info_type: DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME,
                    size: std::mem::size_of::<DisplayConfigTargetDeviceName>() as u32,
                    adapter_id: small_paths[0].target_info.adapter_id,
                    id: small_paths[0].target_info.id,
                },
                flags: 0,
                output_technology: 0,
                edid_manufacture_id: 0,
                edid_product_code_id: 0,
                connector_instance: 0,
                monitor_friendly_device_name: [0; 64],
                monitor_device_path: [0; 128],
            };
            assert_eq!(
                st.display_config_get_device_info((&raw mut tgt_name.header).cast()),
                ERROR_SUCCESS as i32
            );
            assert_eq!(
                read_wide_z_fixed(&tgt_name.monitor_friendly_device_name),
                "AnotherLayer Virtual Display"
            );

            let mut pref = DisplayConfigTargetPreferredMode {
                header: DisplayConfigDeviceInfoHeader {
                    info_type: DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_PREFERRED_MODE,
                    size: std::mem::size_of::<DisplayConfigTargetPreferredMode>() as u32,
                    adapter_id: small_paths[0].target_info.adapter_id,
                    id: small_paths[0].target_info.id,
                },
                width: 0,
                height: 0,
                target_mode: DisplayConfigVideoSignalInfo::default(),
            };
            assert_eq!(
                st.display_config_get_device_info((&raw mut pref.header).cast()),
                ERROR_SUCCESS as i32
            );
            assert_eq!((pref.width, pref.height), (1920, 1080));
            assert_eq!(pref.target_mode.v_sync_freq.numerator, 60);

            let mut sdr = DisplayConfigSdrWhiteLevel {
                header: DisplayConfigDeviceInfoHeader {
                    info_type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                    size: std::mem::size_of::<DisplayConfigSdrWhiteLevel>() as u32,
                    adapter_id: small_paths[0].target_info.adapter_id,
                    id: small_paths[0].target_info.id,
                },
                sdr_white_level: 0,
            };
            assert_eq!(
                st.display_config_get_device_info((&raw mut sdr.header).cast()),
                ERROR_SUCCESS as i32
            );
            assert_eq!(sdr.sdr_white_level, 1000);

            // Too-small packet rejected
            sdr.header.size = 16;
            assert_eq!(
                st.display_config_get_device_info((&raw mut sdr.header).cast()),
                ERROR_INSUFFICIENT_BUFFER as i32
            );
        }
    }

    #[test]
    fn raw_buffer_reads_only_complete_packets_in_queue_order() {
        let st = GodotUser32Batch6State::new();
        let windows = Arc::new(WindowRuntime::new());
        let recorder = test_recorder();
        let hwnd = windows
            .create_window_ex(true, Default::default(), &recorder)
            .unwrap();
        st.attach_windows(Arc::clone(&windows));
        assert!(windows.register_raw_mouse(Some((0, 0))));
        windows.set_visibility(hwnd, true);
        windows.raw_pointer_focus(hwnd, true);
        for n in 1..=3 {
            windows.post_relative_motion(hwnd, n * 256, -n * 256);
        }
        let mut size = 0;
        let mut bytes = [u32::MAX; 26];
        // SAFETY: size is writable. Each data call offers at most the array length.
        unsafe {
            assert_eq!(st.get_raw_input_buffer(ptr::null_mut(), &mut size, 24), 0);
            assert_eq!(size, 48);
            size -= 1;
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(size, 48);
            assert_eq!(bytes, [u32::MAX; 26]);
            size = 104;
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                2
            );
            assert_eq!(size, 96);
            assert_eq!((bytes[9], bytes[10] as i32), (1, -1));
            assert_eq!((bytes[21], bytes[22] as i32), (2, -2));
            assert_eq!(bytes[24..], [u32::MAX; 2]);
            bytes.fill(u32::MAX);
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                1
            );
            assert_eq!(size, 48);
            assert_eq!((bytes[9], bytes[10] as i32), (3, -3));
            assert_eq!(bytes[12..], [u32::MAX; 14]);
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                0
            );
            assert_eq!(size, 0);
        }
    }

    #[test]
    fn raw_mouse_and_keyboard_buffer_use_each_record_size() {
        use al_rhi::wsi_presenter::{HostKey, KeyAction};
        let st = GodotUser32Batch6State::new();
        let keyboard = super::super::godot_user32_final_a_m::GodotUser32FinalAMState::new();
        let windows = Arc::new(WindowRuntime::new());
        let hwnd = windows
            .create_window_ex(true, Default::default(), &test_recorder())
            .unwrap();
        st.attach_windows(Arc::clone(&windows));
        let registration = Some(Some((hwnd, 0)));
        assert!(windows.register_raw_devices(registration, registration));
        windows.set_visibility(hwnd, true);
        windows.raw_pointer_focus(hwnd, true);
        let ctrl = HostKey {
            scan: 0xe01d,
            vkey: 163,
            action: KeyAction::Down,
            layout: 0,
            text: None,
            dead: false,
            altgr: false,
            locks: 0,
        };
        let queue = || {
            windows.post_keyboard(hwnd, ctrl, &keyboard);
            windows.post_relative_motion(hwnd, 256, -256);
            windows.post_keyboard(
                hwnd,
                HostKey {
                    action: KeyAction::Up,
                    ..ctrl
                },
                &keyboard,
            );
        };
        queue();

        #[repr(C, align(8))]
        struct AlignedBuffer([u8; 144]);
        let mut storage = AlignedBuffer([0xff; 144]);
        let bytes = &mut storage.0;
        let mut size = 39;
        // SAFETY: size and bytes are writable. No call supplies more than the array length.
        unsafe {
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(size, 40);
            assert_eq!(*bytes, [0xff; 144]);
            // There is room for the first keyboard record and another
            // keyboard record, but not for the mouse at the head of the tail.
            size = 87;
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                1
            );
            assert_eq!(size, 40);
            assert_eq!(&bytes[0..8], &[1, 0, 0, 0, 40, 0, 0, 0]);
            assert_eq!(
                &bytes[8..16],
                &(VIRTUAL_RAW_KEYBOARD_HANDLE as u64).to_le_bytes()
            );
            assert_eq!(&bytes[16..24], &[0; 8]);
            assert_eq!(
                &bytes[24..40],
                &[0x1d, 0, 2, 0, 0, 0, 17, 0, 0, 1, 0, 0, 0, 0, 0, 0]
            );
            assert_eq!(&bytes[40..], &[0xff; 104]);

            assert_eq!(st.get_raw_input_buffer(ptr::null_mut(), &mut size, 24), 0);
            assert_eq!(size, 48);
            size = 88;
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                2
            );
            assert_eq!(size, 88);
            assert_eq!(&bytes[0..8], &[0, 0, 0, 0, 48, 0, 0, 0]);
            assert_eq!(&bytes[48..56], &[1, 0, 0, 0, 40, 0, 0, 0]);
            assert_eq!(
                &bytes[72..88],
                &[0x1d, 0, 3, 0, 0, 0, 17, 0, 1, 1, 0, 0, 0, 0, 0, 0]
            );
            assert_eq!(&bytes[88..], &[0xff; 56]);

            queue();
            let raw = windows
                .peek_message_a(hwnd, 0xff, 0xff, crate::window::PM_REMOVE, &test_recorder())
                .unwrap();
            let packet = windows.raw_input_data(raw.lparam).unwrap();
            assert_eq!(packet.as_slice()[26], 2);
            assert_eq!(
                st.get_raw_input_buffer(bytes.as_mut_ptr().cast(), &mut size, 24),
                2
            );
            assert_eq!(size, 88);
            windows.finish_raw_input(hwnd, raw.lparam);
            assert!(windows.raw_input_data(raw.lparam).is_none());
            assert_eq!(st.get_raw_input_buffer(ptr::null_mut(), &mut size, 24), 0);
            assert_eq!(size, 0);
        }
    }

    #[test]
    fn raw_input_discovery_info_and_buffer_drain_roundtrip() {
        let st = GodotUser32Batch6State::new();
        let mut count = 0u32;
        let entry_sz = std::mem::size_of::<RawInputDeviceListEntry>() as u32;

        unsafe {
            assert_eq!(
                st.get_raw_input_device_list(ptr::null_mut(), &mut count, 4),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                st.get_raw_input_device_list(ptr::null_mut(), &mut count, entry_sz),
                0
            );
            assert_eq!(count, 2);

            let mut small = [RawInputDeviceListEntry::default(); 1];
            count = 1;
            assert_eq!(
                st.get_raw_input_device_list(small.as_mut_ptr(), &mut count, entry_sz),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(count, 2);

            let mut list = [RawInputDeviceListEntry::default(); 2];
            assert_eq!(
                st.get_raw_input_device_list(list.as_mut_ptr(), &mut count, entry_sz),
                2
            );
            assert_eq!(list[0].dw_type, RIM_TYPEMOUSE);
            assert_eq!(list[1].dw_type, RIM_TYPEKEYBOARD);

            // GetRawInputDeviceInfoA / W buffer-size query + copy + invalid handle
            let mouse_h = list[0].h_device as *mut c_void;
            let kbd_h = list[1].h_device as *mut c_void;
            let mut sz = 0u32;
            assert_eq!(
                st.get_raw_input_device_info_a(
                    ptr::null_mut(),
                    RIDI_DEVICENAME,
                    ptr::null_mut(),
                    &mut sz
                ),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INVALID_HANDLE);

            assert_eq!(
                st.get_raw_input_device_info_a(mouse_h, RIDI_DEVICENAME, ptr::null_mut(), &mut sz),
                0
            );
            assert_eq!(sz as usize, VIRTUAL_RAW_MOUSE_NAME.len() + 1);
            let mut a_buf = vec![0u8; sz as usize];
            let copied_a = st.get_raw_input_device_info_a(
                mouse_h,
                RIDI_DEVICENAME,
                a_buf.as_mut_ptr().cast(),
                &mut sz,
            );
            assert_eq!(copied_a, sz);
            assert_eq!(
                &a_buf[..VIRTUAL_RAW_MOUSE_NAME.len()],
                VIRTUAL_RAW_MOUSE_NAME.as_bytes()
            );
            assert_eq!(*a_buf.last().unwrap(), 0);

            let mut w_sz = 0u32;
            assert_eq!(
                st.get_raw_input_device_info_w(kbd_h, RIDI_DEVICENAME, ptr::null_mut(), &mut w_sz),
                0
            );
            let mut w_buf = vec![0u16; w_sz as usize];
            assert_eq!(
                st.get_raw_input_device_info_w(
                    kbd_h,
                    RIDI_DEVICENAME,
                    w_buf.as_mut_ptr().cast(),
                    &mut w_sz
                ),
                w_sz
            );
            assert_eq!(read_wide_z_fixed(&w_buf), VIRTUAL_RAW_KEYBOARD_NAME);

            let mut info = RidDeviceInfo {
                cb_size: std::mem::size_of::<RidDeviceInfo>() as u32,
                dw_type: 0,
                info: RidDeviceInfoUnion {
                    mouse: RidDeviceInfoMouse::default(),
                },
            };
            let mut info_sz = std::mem::size_of::<RidDeviceInfo>() as u32;
            assert_eq!(
                st.get_raw_input_device_info_w(
                    mouse_h,
                    RIDI_DEVICEINFO,
                    (&raw mut info).cast(),
                    &mut info_sz
                ),
                32
            );
            assert_eq!(info.dw_type, RIM_TYPEMOUSE);
            assert_eq!(info.info.mouse.dw_number_of_buttons, 5);

            // GetRawInputBuffer query + drain
            let mut buf_sz = 0u32;
            assert_eq!(
                st.get_raw_input_buffer(ptr::null_mut(), &mut buf_sz, 16),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);

            st.push_raw_input_buffer_packet(vec![0xAA; 32]);
            st.push_raw_input_buffer_packet(vec![0xBB; 32]);
            assert_eq!(st.queued_raw_input_buffer_count(), 2);

            assert_eq!(st.get_raw_input_buffer(ptr::null_mut(), &mut buf_sz, 24), 0);
            assert_eq!(buf_sz, 32);

            let mut tiny = [0u8; 8];
            let mut tiny_sz = 8u32;
            assert_eq!(
                st.get_raw_input_buffer(tiny.as_mut_ptr().cast(), &mut tiny_sz, 24),
                u32::MAX
            );
            assert_eq!(st.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(tiny_sz, 32);

            let mut raw_buf = [0u8; 64];
            let mut raw_sz = 64u32;
            assert_eq!(
                st.get_raw_input_buffer(raw_buf.as_mut_ptr().cast(), &mut raw_sz, 24),
                2
            );
            assert_eq!(raw_sz, 64);
            assert_eq!(st.queued_raw_input_buffer_count(), 0);
            assert_eq!(raw_buf[0], 0xAA);
            assert_eq!(raw_buf[32], 0xBB);
        }
    }

    #[test]
    fn window_queries_focus_caret_icons_and_cleanup_work() {
        let st = GodotUser32Batch6State::new();
        let rec = test_recorder();
        let windows = Arc::new(WindowRuntime::new());
        st.attach_windows(Arc::clone(&windows));
        st.attach_recorder(Arc::new(rec.clone()));

        assert_eq!(st.is_process_dpi_aware(), 0);
        st.set_process_dpi_aware(true);
        assert_eq!(st.is_process_dpi_aware(), 1);
        assert!(!st.is_windows_ghosting_disabled());
        st.disable_process_windows_ghosting();
        assert!(st.is_windows_ghosting_disabled());

        let parent_u64 = windows
            .create_window_ex(
                true,
                CreateWindowDesc {
                    title: "Parent Window".to_owned(),
                    style: 0x10CF_0000 | WS_MAXIMIZE,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .expect("create parent window");
        let child_u64 = windows
            .create_window_ex(
                true,
                CreateWindowDesc {
                    title: "Child Window".to_owned(),
                    style: 0x00CF_0000, // hidden initially
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .expect("create child window");
        st.note_window_parent(child_u64, parent_u64);

        let parent = parent_u64 as usize as *mut c_void;
        let child = child_u64 as usize as *mut c_void;
        let invalid = 0x9999_9999usize as *mut c_void;

        assert_eq!(st.is_window_visible(parent), 1);
        assert_eq!(st.is_window_visible(child), 0);
        assert_eq!(st.is_window_visible(ptr::null_mut()), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

        assert_eq!(st.is_zoomed(parent), 1);
        assert_eq!(st.is_zoomed(child), 0);
        assert_eq!(st.is_zoomed(invalid), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

        assert!(!windows.show_window(child_u64, SW_SHOWNORMAL, &rec));
        assert_eq!(st.is_window_visible(child), 1);
        let _ = windows.show_window(child_u64, SW_HIDE, &rec);
        assert_eq!(st.is_window_visible(child), 0);

        assert_eq!(st.get_parent(parent), ptr::null_mut());
        assert_eq!(st.get_parent(child), parent);
        assert_eq!(st.get_parent(invalid), ptr::null_mut());
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

        // Window title query + truncation + SetWindowText update
        assert_eq!(st.get_window_text_length_w(parent), 13);
        let mut title_buf = [0u16; 32];
        unsafe {
            assert_eq!(st.get_window_text_w(parent, title_buf.as_mut_ptr(), 32), 13);
            assert_eq!(read_wide_z_fixed(&title_buf), "Parent Window");

            let mut trunc_buf = [0u16; 7];
            assert_eq!(st.get_window_text_w(parent, trunc_buf.as_mut_ptr(), 7), 6);
            assert_eq!(read_wide_z_fixed(&trunc_buf), "Parent");

            st.note_window_text(parent_u64, "Updated");
            assert_eq!(st.get_window_text_length_w(parent), 7);
            assert_eq!(st.get_window_text_w(parent, title_buf.as_mut_ptr(), 32), 7);
            assert_eq!(read_wide_z_fixed(&title_buf), "Updated");

            // Invalid HWND & PID/TID check
            let mut pid = 0u32;
            assert_eq!(
                st.get_window_thread_process_id(ptr::null_mut(), &mut pid),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
            let tid = st.get_window_thread_process_id(parent, &mut pid);
            assert_ne!(tid, 0);
            assert_eq!(pid, std::process::id());
        }

        // Focus & foreground window
        assert!(st.set_focus(parent).is_null());
        assert_eq!(st.focus_hwnd(), parent_u64);
        assert_eq!(st.set_focus(child), parent);
        assert_eq!(st.set_focus(invalid), ptr::null_mut());
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
        assert_eq!(st.set_focus(ptr::null_mut()), child);
        assert_eq!(st.focus_hwnd(), 0);

        assert_eq!(st.set_foreground_window(ptr::null_mut()), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
        assert_eq!(st.set_foreground_window(parent), 1);
        assert_eq!(st.foreground_hwnd(), parent_u64);

        // Caret lifecycle
        assert_eq!(st.set_caret_pos(10, 20), 0);
        assert_eq!(st.destroy_caret(), 0);
        assert_eq!(st.create_caret(ptr::null_mut(), ptr::null_mut(), 2, 16), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
        assert_eq!(st.create_caret(parent, ptr::null_mut(), -1, 16), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(st.create_caret(parent, ptr::null_mut(), 2, 16), 1);
        assert_eq!(st.set_caret_pos(48, 96), 1);
        assert_eq!(st.caret_pos(), Some((48, 96)));
        assert_eq!(st.destroy_caret(), 1);
        assert_eq!(st.caret_pos(), None);

        // Icon lifecycle
        let bad_icon = IconInfo {
            f_icon: 1,
            x_hotspot: 0,
            y_hotspot: 0,
            hbm_mask: ptr::null_mut(),
            hbm_color: ptr::null_mut(),
        };
        let good_icon = IconInfo {
            f_icon: 0,
            x_hotspot: 4,
            y_hotspot: 8,
            hbm_mask: 0x1001usize as *mut c_void,
            hbm_color: 0x1002usize as *mut c_void,
        };
        unsafe {
            assert!(st.create_icon_indirect(ptr::null()).is_null());
            assert!(st.create_icon_indirect(&bad_icon).is_null());
            let h_icon = st.create_icon_indirect(&good_icon);
            assert!(!h_icon.is_null());
            assert_eq!(st.active_icon_count(), 1);
            assert_eq!(st.destroy_icon(h_icon), 1);
            assert_eq!(st.active_icon_count(), 0);
            assert_eq!(st.destroy_icon(h_icon), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_CURSOR_HANDLE);
        }

        // Destroy window clears associated state cleanly
        let _ = st.create_caret(parent, ptr::null_mut(), 2, 16);
        let prop = wide_z("CleanupProp");
        unsafe {
            assert_eq!(
                st.set_prop_w(parent, prop.as_ptr(), 0x123usize as *mut c_void),
                1
            );
        }
        st.note_window_destroyed(parent_u64);
        assert!(windows.destroy_window(parent_u64, &rec));
        assert_eq!(st.caret_pos(), None);
        assert_eq!(st.foreground_hwnd(), 0);
        assert_eq!(st.get_window_text_length_w(parent), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
    }

    #[test]
    fn win64_abi_exports_roundtrip_all_remaining_batch6_groups() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ctx = default_os_ext();
        let hwnd_u64 = 0x55_0001u64;
        let hwnd = hwnd_u64 as usize as *mut c_void;
        ctx.godot_user32_batch6.register_standalone_window(
            hwnd_u64,
            StandaloneWindowDesc {
                title: "ABI Window".to_owned(),
                visible: true,
                maximized: false,
                parent: 0,
                thread_id: 77,
            },
        );

        let abi_set_prop: abi_fn!(fn(*mut c_void, *const u16, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "SetPropW").unwrap() as usize)
        };
        let abi_get_prop: abi_fn!(fn(*mut c_void, *const u16) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "GetPropW").unwrap() as usize)
        };
        let abi_rem_prop: abi_fn!(fn(*mut c_void, *const u16) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RemovePropW").unwrap() as usize
            )
        };
        let abi_tme: abi_fn!(fn(*mut TrackMouseEventData) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "TrackMouseEvent").unwrap() as usize,
            )
        };
        let abi_qdc_sizes: abi_fn!(fn(u32, *mut u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetDisplayConfigBufferSizes").unwrap()
                    as usize,
            )
        };
        let abi_qdc: abi_fn!(
            fn(
                u32,
                *mut u32,
                *mut DisplayConfigPathInfo,
                *mut u32,
                *mut DisplayConfigModeInfo,
                *mut u32,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "QueryDisplayConfig").unwrap() as usize,
            )
        };
        let abi_dc_info: abi_fn!(fn(*mut DisplayConfigDeviceInfoHeader) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "DisplayConfigGetDeviceInfo").unwrap()
                    as usize,
            )
        };
        let abi_raw_list: abi_fn!(fn(*mut RawInputDeviceListEntry, *mut u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetRawInputDeviceList").unwrap() as usize,
            )
        };
        let abi_raw_info_a: abi_fn!(fn(*mut c_void, u32, *mut c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetRawInputDeviceInfoA").unwrap() as usize,
            )
        };
        let abi_raw_info_w: abi_fn!(fn(*mut c_void, u32, *mut c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetRawInputDeviceInfoW").unwrap() as usize,
            )
        };
        let abi_raw_buf: abi_fn!(fn(*mut c_void, *mut u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetRawInputBuffer").unwrap() as usize,
            )
        };
        let abi_ghost: abi_fn!(fn()) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "DisableProcessWindowsGhosting").unwrap()
                    as usize,
            )
        };
        let abi_dpi: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "IsProcessDPIAware").unwrap() as usize,
            )
        };
        let abi_pid: abi_fn!(fn(*mut c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetWindowThreadProcessId").unwrap() as usize,
            )
        };
        let abi_text_len: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetWindowTextLengthW").unwrap() as usize,
            )
        };
        let abi_text: abi_fn!(fn(*mut c_void, *mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetWindowTextW").unwrap() as usize,
            )
        };
        let abi_vis: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "IsWindowVisible").unwrap() as usize,
            )
        };
        let abi_zoom: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "IsZoomed").unwrap() as usize)
        };
        let abi_focus: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "SetFocus").unwrap() as usize)
        };
        let abi_fg: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetForegroundWindow").unwrap() as usize,
            )
        };
        let abi_parent: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "GetParent").unwrap() as usize)
        };
        let abi_create_caret: abi_fn!(fn(*mut c_void, *mut c_void, i32, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CreateCaret").unwrap() as usize
            )
        };
        let abi_set_caret: abi_fn!(fn(i32, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetCaretPos").unwrap() as usize
            )
        };
        let abi_destroy_caret: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "DestroyCaret").unwrap() as usize,
            )
        };
        let abi_create_icon: abi_fn!(fn(*const IconInfo) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CreateIconIndirect").unwrap() as usize,
            )
        };
        let abi_destroy_icon: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "DestroyIcon").unwrap() as usize
            )
        };

        unsafe {
            let prop_k = wide_z("AbiProp");
            let prop_v = 0x1122usize as *mut c_void;
            assert_eq!(abi_set_prop(hwnd, prop_k.as_ptr(), prop_v), 1);
            assert_eq!(abi_get_prop(hwnd, prop_k.as_ptr()), prop_v);
            assert_eq!(abi_rem_prop(hwnd, prop_k.as_ptr()), prop_v);

            let mut tme = TrackMouseEventData {
                cb_size: 24,
                dw_flags: TME_LEAVE,
                hwnd_track: hwnd_u64 as usize,
                dw_hover_time: HOVER_DEFAULT,
            };
            assert_eq!(abi_tme(&mut tme), 1);

            let (mut np, mut nm) = (0u32, 0u32);
            assert_eq!(
                abi_qdc_sizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm),
                ERROR_SUCCESS as i32
            );
            let mut paths = [DisplayConfigPathInfo::default(); 1];
            let mut modes = [DisplayConfigModeInfo::default(); 2];
            assert_eq!(
                abi_qdc(
                    QDC_ONLY_ACTIVE_PATHS,
                    &mut np,
                    paths.as_mut_ptr(),
                    &mut nm,
                    modes.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                ERROR_SUCCESS as i32
            );
            let mut adapter = DisplayConfigAdapterName {
                header: DisplayConfigDeviceInfoHeader {
                    info_type: DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
                    size: std::mem::size_of::<DisplayConfigAdapterName>() as u32,
                    adapter_id: paths[0].target_info.adapter_id,
                    id: 0,
                },
                adapter_device_path: [0; 128],
            };
            assert_eq!(
                abi_dc_info((&raw mut adapter.header).cast()),
                ERROR_SUCCESS as i32
            );

            let mut devs = [RawInputDeviceListEntry::default(); 2];
            let mut dev_cnt = 2u32;
            assert_eq!(abi_raw_list(devs.as_mut_ptr(), &mut dev_cnt, 16), 2);
            let mut n_a = 0u32;
            assert_eq!(
                abi_raw_info_a(
                    devs[0].h_device as *mut c_void,
                    RIDI_PREPARSEDDATA,
                    ptr::null_mut(),
                    &mut n_a
                ),
                0
            );
            let mut n_w = 0u32;
            assert_eq!(
                abi_raw_info_w(
                    devs[1].h_device as *mut c_void,
                    RIDI_PREPARSEDDATA,
                    ptr::null_mut(),
                    &mut n_w
                ),
                0
            );
            let mut raw_sz = 0u32;
            assert_eq!(abi_raw_buf(ptr::null_mut(), &mut raw_sz, 24), 0);

            abi_ghost();
            assert!(ctx.godot_user32_batch6.is_windows_ghosting_disabled());
            let _ = abi_dpi();
            let mut pid = 0u32;
            assert_eq!(abi_pid(hwnd, &mut pid), 77);
            assert_eq!(abi_text_len(hwnd), 10);
            let mut wtitle = [0u16; 16];
            assert_eq!(abi_text(hwnd, wtitle.as_mut_ptr(), 16), 10);
            assert_eq!(read_wide_z_fixed(&wtitle), "ABI Window");
            assert_eq!(abi_vis(hwnd), 1);
            assert_eq!(abi_zoom(hwnd), 0);
            let _ = abi_focus(hwnd);
            assert_eq!(abi_focus(ptr::null_mut()), hwnd);
            assert_eq!(abi_fg(hwnd), 1);
            assert_eq!(ctx.engine_ui.foreground_hwnd(), hwnd_u64);
            assert!(abi_parent(hwnd).is_null());

            assert_eq!(abi_create_caret(hwnd, ptr::null_mut(), 2, 16), 1);
            assert_eq!(abi_set_caret(12, 34), 1);
            assert_eq!(abi_destroy_caret(), 1);

            let ii = IconInfo {
                f_icon: 1,
                x_hotspot: 0,
                y_hotspot: 0,
                hbm_mask: 0x2001usize as *mut c_void,
                hbm_color: ptr::null_mut(),
            };
            let h_ico = abi_create_icon(&ii);
            assert!(!h_ico.is_null());
            assert_eq!(abi_destroy_icon(h_ico), 1);
        }

        ctx.engine_ui.note_window_destroyed(hwnd_u64);
        ctx.godot_user32_batch6.note_window_destroyed(hwnd_u64);
    }
}
