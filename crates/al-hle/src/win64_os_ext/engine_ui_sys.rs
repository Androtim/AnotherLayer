//! Sandboxed pure-Rust Win64 UI, display, window-loop, common-dialog, UIAutomation,
//! DPI/DWM, OS-info, and OLE Automation shims (`comdlg32`, `uiautomationcore`, `user32`,
//! `shcore`, `dwmapi`, `kernel32`/`kernelbase`, and `oleaut32`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shellscalingapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dwmapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY,
    E_POINTER, S_OK,
};
use crate::d3d12_com::Guid;
use crate::loader_hle::ERROR_MOD_NOT_FOUND;
use crate::sys_services::GuestSystemInfo;
use crate::threading::{ThreadingRuntime, INFINITE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::canonical_module_name;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

const COMDLG32_DLL: &str = "comdlg32.dll";
const UIA_DLL: &str = "uiautomationcore.dll";
const USER32_DLL: &str = "user32.dll";
const SHCORE_DLL: &str = "shcore.dll";
const DWMAPI_DLL: &str = "dwmapi.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";

/// Deterministic primary monitor handle returned by `MonitorFromWindow` and `EnumDisplayMonitors`.
pub const PRIMARY_HMONITOR: usize = 0x4D4F_0001;

/// `MONITOR_DEFAULTTONULL` (`0`).
pub const MONITOR_DEFAULTTONULL: u32 = 0;
/// `MONITOR_DEFAULTTOPRIMARY` (`1`).
pub const MONITOR_DEFAULTTOPRIMARY: u32 = 1;
/// `MONITOR_DEFAULTTONEAREST` (`2`).
pub const MONITOR_DEFAULTTONEAREST: u32 = 2;

/// `MONITORINFOF_PRIMARY` (`1`).
pub const MONITORINFOF_PRIMARY: u32 = 1;

/// Virtual primary monitor width in pixels (aligned with `GetSystemMetrics`).
pub const VIRTUAL_DISPLAY_WIDTH: i32 = 1920;
/// Virtual primary monitor height in pixels (aligned with `GetSystemMetrics`).
pub const VIRTUAL_DISPLAY_HEIGHT: i32 = 1080;
/// Default DPI returned by `GetDpiForMonitor`.
pub const DEFAULT_MONITOR_DPI: u32 = 96;

/// `USER_TIMER_MINIMUM` (`10` ms).
pub const USER_TIMER_MINIMUM: u32 = 10;
/// `USER_TIMER_MAXIMUM` (`0x7FFF_FFFF` ms).
pub const USER_TIMER_MAXIMUM: u32 = 0x7FFF_FFFF;

const WM_TIMER: u32 = 0x0113;

/// `RID_INPUT` (`0x1000_0003`).
pub const RID_INPUT: u32 = 0x1000_0003;
/// `RID_HEADER` (`0x1000_0005`).
pub const RID_HEADER: u32 = 0x1000_0005;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
const RIDEV_REMOVE: u32 = 0x0000_0001;
pub(crate) const RIDEV_NOLEGACY: u32 = 0x0030;
const RIDEV_INPUTSINK: u32 = 0x0100;
const RIDEV_CAPTUREMOUSE: u32 = 0x0200;
const RIDEV_NOHOTKEYS: u32 = 0x0200;
const RIDEV_APPKEYS: u32 = 0x0400;
const RIDEV_EXINPUTSINK: u32 = 0x1000;
const RIDEV_DEVNOTIFY: u32 = 0x2000;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputheader
pub(super) const RAW_HEADER_SIZE: u32 = 24;

const GW_HWNDFIRST: u32 = 0;
const GW_HWNDLAST: u32 = 1;

const DWMWA_NCRENDERING_ENABLED: u32 = 1;
const DWMWA_CAPTION_BUTTON_BOUNDS: u32 = 5;
const DWMWA_EXTENDED_FRAME_BOUNDS: u32 = 9;
const DWMWA_CLOAKED: u32 = 14;
const DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1: u32 = 19;
const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
const DWMWA_BORDER_COLOR: u32 = 34;
const DWMWA_CAPTION_COLOR: u32 = 35;
const DWMWA_TEXT_COLOR: u32 = 36;
const DWMWA_SYSTEMBACKDROP_TYPE: u32 = 38;
const DWMWA_COLOR_DEFAULT: u32 = 0xFFFF_FFFF;

const E_HANDLE: i32 = 0x8007_0006u32 as i32;
const ERROR_OLD_WIN_VERSION: u32 = 1150;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;

const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x1;
const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x2;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;

const CREATE_EVENT_MANUAL_RESET: u32 = 0x1;
const CREATE_EVENT_INITIAL_SET: u32 = 0x2;

/// `TIME_ZONE_ID_UNKNOWN` (`0`) when DST is disabled (UTC default).
pub const TIME_ZONE_ID_UNKNOWN: u32 = 0;
/// `TIME_ZONE_ID_INVALID` (`0xFFFF_FFFF`).
pub const TIME_ZONE_ID_INVALID: u32 = 0xFFFF_FFFF;

const VER_MINORVERSION: u32 = 0x0000_0001;
const VER_MAJORVERSION: u32 = 0x0000_0002;
const VER_BUILDNUMBER: u32 = 0x0000_0004;
const VER_PLATFORMID: u32 = 0x0000_0008;
const VER_SERVICEPACKMINOR: u32 = 0x0000_0010;
const VER_SERVICEPACKMAJOR: u32 = 0x0000_0020;
const VER_SUITENAME: u32 = 0x0000_0040;
const VER_PRODUCT_TYPE: u32 = 0x0000_0080;

const VER_EQUAL: u8 = 1;
const VER_GREATER: u8 = 2;
const VER_GREATER_EQUAL: u8 = 3;
const VER_LESS: u8 = 4;
const VER_LESS_EQUAL: u8 = 5;
const VER_AND: u8 = 6;
const VER_OR: u8 = 7;

const EMULATED_OS_MAJOR: u32 = 10;
const EMULATED_OS_MINOR: u32 = 0;
const EMULATED_OS_BUILD: u32 = 19045;
const EMULATED_OS_PLATFORM_NT: u32 = 2;
const EMULATED_OS_SP_MAJOR: u16 = 0;
const EMULATED_OS_SP_MINOR: u16 = 0;
const EMULATED_OS_SUITE_MASK: u16 = 0x0100; // VER_SUITE_SINGLEUSERTS
const EMULATED_OS_PRODUCT_WORKSTATION: u8 = 1; // VER_NT_WORKSTATION

const SANDBOX_SYSTEM_DIR: &str = "C:\\Windows\\System32";

const VT_EMPTY: u16 = 0;
const VT_BSTR: u16 = 8;
const VT_BYREF: u16 = 0x4000;

const TOTAL_PHYS_RAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const AVAIL_PHYS_RAM_BYTES: u64 = 12 * 1024 * 1024 * 1024;
const TOTAL_PAGE_FILE_BYTES: u64 = 32 * 1024 * 1024 * 1024;
const AVAIL_PAGE_FILE_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const TOTAL_VIRTUAL_BYTES: u64 = 0x0000_7FFF_FFFE_0000;
const AVAIL_VIRTUAL_BYTES: u64 = 0x0000_7FFE_FFFE_0000;

const DEFAULT_GUEST_IMAGE_BASE: usize = 0x0001_4000_0000;

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[derive(Debug, Clone)]
struct TimerEntry {
    hwnd: u64,
    id: usize,
    elapse_ms: u32,
    timer_proc: usize,
    last_fired: Instant,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RawInputReg {
    page: u16,
    usage: u16,
    flags: u32,
    hwnd_target: u64,
}
const _: () = assert!(std::mem::size_of::<RawInputReg>() == 16);

impl RawInputReg {
    fn valid_foreground_flags(self) -> bool {
        // Accept sink flags for compatibility. Delivery always requires foreground
        // focus. The virtual device does not support hotplug or host capture.
        let (class_flags, needs_no_legacy) = if self.usage == 6 {
            (RIDEV_NOHOTKEYS | RIDEV_APPKEYS, RIDEV_APPKEYS)
        } else {
            (RIDEV_CAPTUREMOUSE, RIDEV_CAPTUREMOUSE)
        };
        let sinks = self.flags & (RIDEV_INPUTSINK | RIDEV_EXINPUTSINK);
        let legacy = self.flags & RIDEV_NOLEGACY;
        self.flags & !(RIDEV_NOLEGACY | class_flags | RIDEV_DEVNOTIFY | sinks) == 0
            && matches!(legacy, 0 | RIDEV_NOLEGACY)
            && (self.flags & needs_no_legacy == 0 || legacy == RIDEV_NOLEGACY)
            && (sinks == 0 || (sinks.is_power_of_two() && self.hwnd_target != 0))
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputdata
// DWORD alignment and address arithmetic only. The caller must supply mapped memory.
pub(super) fn raw_buffer_valid<T>(ptr: *const T, bytes: usize) -> bool {
    is_valid_guest_ptr(ptr)
        && ptr as usize % 4 == 0
        && bytes <= (isize::MAX as usize).saturating_sub(ptr as usize)
}

#[derive(Debug, Clone, Copy)]
struct EnvBlockAlloc {
    ptr: NonNull<u16>,
    layout: Layout,
}

// SAFETY: Allocations live behind `Mutex` and are freed only by `free_environment_strings_w` or drop.
unsafe impl Send for EnvBlockAlloc {}

#[derive(Debug, Clone, Copy)]
struct BstrEntry {
    base_ptr: NonNull<u8>,
    units_len: usize,
}

// SAFETY: BSTR base pointers are allocated via `ComRuntimeState` and tracked behind `Mutex`.
unsafe impl Send for BstrEntry {}

/// Thread-safe state for Win64 UI, display, timer, raw-input, DPI/DWM, OS-info,
/// environment-string, and OLE Automation (`BSTR`/`VARIANT`) shims.
#[derive(Debug)]
pub struct EngineUiSysState {
    foreground_hwnd: AtomicU64,
    capture_hwnd: AtomicU64,
    cursor_x: AtomicI32,
    cursor_y: AtomicI32,
    dpi_awareness: AtomicI32,
    dpi_awareness_context: std::sync::atomic::AtomicIsize,
    next_timer_id: AtomicU64,
    timers: Mutex<BTreeMap<(u64, usize), TimerEntry>>,
    raw_input_devices: Mutex<BTreeMap<(u16, u16), RawInputReg>>,
    raw_input_packets: Mutex<BTreeMap<u64, Vec<u8>>>,
    dwm_attrs: Mutex<BTreeMap<(u64, u32), Vec<u8>>>,
    env_blocks: Mutex<BTreeMap<usize, EnvBlockAlloc>>,
    bstr_allocs: Mutex<BTreeMap<usize, BstrEntry>>,
    attached_threading: RwLock<Option<Arc<ThreadingRuntime>>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    pump_host_events_hook: RwLock<Option<fn()>>,
    last_error_fallback: AtomicU32,
    fallback_threading: Arc<ThreadingRuntime>,
    fallback_recorder: FlightRecorder,
}

impl Default for EngineUiSysState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for EngineUiSysState {
    fn drop(&mut self) {
        let blocks = std::mem::take(
            &mut *self
                .env_blocks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, entry) in blocks {
            // SAFETY: Allocated with `alloc_zeroed(entry.layout)` and not yet freed.
            unsafe {
                dealloc(entry.ptr.as_ptr().cast::<u8>(), entry.layout);
            }
        }
    }
}

impl EngineUiSysState {
    /// Creates an isolated Win64 engine UI & system info state instance.
    #[must_use]
    pub fn new() -> Self {
        let next_handle = Arc::new(AtomicU64::new(0x5200_0000));
        let fallback_recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-engine-ui",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        Self {
            foreground_hwnd: AtomicU64::new(0),
            capture_hwnd: AtomicU64::new(0),
            cursor_x: AtomicI32::new(VIRTUAL_DISPLAY_WIDTH / 2),
            cursor_y: AtomicI32::new(VIRTUAL_DISPLAY_HEIGHT / 2),
            dpi_awareness: AtomicI32::new(-1),
            dpi_awareness_context: std::sync::atomic::AtomicIsize::new(0),
            next_timer_id: AtomicU64::new(0x1001),
            timers: Mutex::new(BTreeMap::new()),
            raw_input_devices: Mutex::new(BTreeMap::new()),
            raw_input_packets: Mutex::new(BTreeMap::new()),
            dwm_attrs: Mutex::new(BTreeMap::new()),
            env_blocks: Mutex::new(BTreeMap::new()),
            bstr_allocs: Mutex::new(BTreeMap::new()),
            attached_threading: RwLock::new(None),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            pump_host_events_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            fallback_threading: Arc::new(ThreadingRuntime::new(next_handle)),
            fallback_recorder,
        }
    }

    /// Attaches an external [`ThreadingRuntime`] so `CreateEventExA` and `MsgWaitForMultipleObjects`
    /// share handles with the active runtime.
    pub fn attach_threading(&self, threading: Arc<ThreadingRuntime>) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(threading);
    }

    /// Attaches an external [`WindowRuntime`] so monitor/focus/DWM queries observe active windows.
    pub fn attach_windows(&self, windows: Arc<WindowRuntime>) {
        self.set_windows(Some(windows));
    }

    fn set_windows(&self, next: Option<Arc<WindowRuntime>>) {
        let mut attached = self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!((&*attached,&next), (Some(old), Some(new)) if Arc::ptr_eq(old,new)) {
            return;
        }
        if let Some(windows) = std::mem::replace(&mut *attached, next) {
            windows.clear_raw_input();
        }
        self.raw_input_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.raw_input_packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback (for PE64 TEB `LastError`).
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Returns the stored `PROCESS_DPI_AWARENESS` value (`-1` when unset).
    #[must_use]
    pub fn dpi_awareness(&self) -> i32 {
        self.dpi_awareness.load(Ordering::Acquire)
    }

    /// Stores `PROCESS_DPI_AWARENESS` (`0`, `1`, or `2`) and syncs its matching context value.
    pub fn set_dpi_awareness(&self, awareness: i32) {
        self.dpi_awareness.store(awareness, Ordering::Release);
        let ctx = match awareness {
            0 => -1,
            1 => -2,
            2 => -3,
            _ => 0,
        };
        if ctx != 0 {
            self.dpi_awareness_context.store(ctx, Ordering::Release);
        }
    }

    /// Returns the active `DPI_AWARENESS_CONTEXT` (`-4` default when unset).
    #[must_use]
    pub fn dpi_awareness_context(&self) -> isize {
        let cur = self.dpi_awareness_context.load(Ordering::Acquire);
        if cur == 0 {
            -4
        } else {
            cur
        }
    }

    /// Sets the active `DPI_AWARENESS_CONTEXT` and returns the previous context.
    pub fn set_dpi_awareness_context(&self, ctx: isize) -> isize {
        let prev = self.dpi_awareness_context();
        if matches!(ctx, -5..=-1) {
            self.dpi_awareness_context.store(ctx, Ordering::Release);
            let awareness = match ctx {
                -1 | -5 => 0,
                -2 => 1,
                -3 | -4 => 2,
                _ => -1,
            };
            if awareness >= 0 {
                self.dpi_awareness.store(awareness, Ordering::Release);
            }
        }
        prev
    }

    /// Resets manifest/process DPI awareness back to unset defaults.
    pub fn reset_dpi_awareness(&self) {
        self.dpi_awareness.store(-1, Ordering::Release);
        self.dpi_awareness_context.store(0, Ordering::Release);
    }

    /// Attaches an optional host event pump callback invoked from `MsgWaitForMultipleObjects`.
    pub fn attach_pump_host_events_hook(&self, hook: Option<fn()>) {
        *self
            .pump_host_events_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
    }

    /// Detaches any runtime-scoped threading, window, recorder, and error hooks.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.set_windows(None);
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .pump_host_events_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Records creation of a top-level window so `GetForegroundWindow` returns it.
    pub fn note_window_created(&self, hwnd: u64) {
        if hwnd != 0 {
            self.foreground_hwnd.store(hwnd, Ordering::Release);
        }
    }

    /// Clears foreground/capture references when a window is destroyed.
    pub fn note_window_destroyed(&self, hwnd: u64) {
        if hwnd != 0 {
            self.raw_input_devices
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|&key, dev| !matches!(key, (1, 2 | 6)) || dev.hwnd_target != hwnd);
        }
        let _ = self
            .foreground_hwnd
            .compare_exchange(hwnd, 0, Ordering::AcqRel, Ordering::Acquire);
        let _ = self
            .capture_hwnd
            .compare_exchange(hwnd, 0, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Returns the current foreground window handle.
    #[must_use]
    pub fn foreground_hwnd(&self) -> u64 {
        self.foreground_hwnd.load(Ordering::Acquire)
    }

    /// Returns the current mouse-capture window handle.
    #[must_use]
    pub fn capture_hwnd(&self) -> u64 {
        self.capture_hwnd.load(Ordering::Acquire)
    }

    /// Returns the current virtual cursor coordinates `(x, y)`.
    #[must_use]
    pub fn cursor_pos(&self) -> (i32, i32) {
        (
            self.cursor_x.load(Ordering::Acquire),
            self.cursor_y.load(Ordering::Acquire),
        )
    }

    /// Returns the count of currently active `SetTimer` timers.
    #[must_use]
    pub fn active_timer_count(&self) -> usize {
        self.timers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of registered raw input device entries.
    #[must_use]
    pub fn registered_raw_input_count(&self) -> usize {
        self.raw_input_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of outstanding `GetEnvironmentStringsW` blocks not yet freed.
    #[must_use]
    pub fn active_env_block_count(&self) -> usize {
        self.env_blocks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of live `SysAllocString` BSTR allocations.
    #[must_use]
    pub fn active_bstr_count(&self) -> usize {
        self.bstr_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Registers a synthetic raw input packet for `GetRawInputData` testing/dispatch.
    pub fn push_raw_input_packet(&self, handle: u64, bytes: Vec<u8>) {
        self.raw_input_packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, bytes);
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

    /// Returns the last Win32 error recorded on this state instance (when no external hook is active).
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn active_threading(&self) -> Arc<ThreadingRuntime> {
        self.attached_threading
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or_else(|| Arc::clone(&self.fallback_threading), Arc::clone)
    }

    pub(super) fn active_windows(&self) -> Option<Arc<WindowRuntime>> {
        self.attached_windows
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(super) fn active_recorder(&self) -> FlightRecorder {
        self.attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or_else(|| self.fallback_recorder.clone(), |r| (**r).clone())
    }

    fn record_call(&self, dll: &str, symbol: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, symbol, disp);
        }
    }

    fn poll_due_timers_and_messages(&self) -> bool {
        let now = Instant::now();
        let mut fired_hwnds = Vec::new();
        {
            let mut timers = self
                .timers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for entry in timers.values_mut() {
                if now.duration_since(entry.last_fired)
                    >= Duration::from_millis(u64::from(entry.elapse_ms))
                {
                    entry.last_fired = now;
                    fired_hwnds.push((entry.hwnd, entry.id, entry.timer_proc));
                }
            }
        }
        let pump_hook = *self
            .pump_host_events_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pump) = pump_hook {
            pump();
        }
        let wins = self.active_windows();
        let mut message_ready = !fired_hwnds.is_empty();
        if let Some(ref w) = wins {
            let rec = self.active_recorder();
            if super::wgl_linux_bridge::forward_pending_wgl_events(w, &rec) > 0 {
                message_ready = true;
            }
            for (hwnd, id, proc_addr) in fired_hwnds {
                if hwnd != 0 {
                    let _ = w.post_message(hwnd, WM_TIMER, id as u64, proc_addr as u64);
                }
            }
            let fg = self.foreground_hwnd();
            if (fg != 0
                && (w.window_state(fg).is_some_and(|st| st.pending_messages > 0)
                    || super::godot_user32_final_a_m::is_dirty_paint_via_hook(fg)))
                || super::godot_user32_final_a_m::any_dirty_paint_via_hook()
            {
                message_ready = true;
            }
        }
        message_ready
    }

    /// Collects any due `SetTimer` timers and posts `WM_TIMER` messages directly to
    /// their target virtual windows without invoking `pump_host_events_hook`.
    pub fn fire_due_timers(&self) -> usize {
        let now = Instant::now();
        let mut fired_hwnds = Vec::new();
        {
            let mut timers = self
                .timers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for entry in timers.values_mut() {
                if now.duration_since(entry.last_fired)
                    >= Duration::from_millis(u64::from(entry.elapse_ms))
                {
                    entry.last_fired = now;
                    fired_hwnds.push((entry.hwnd, entry.id, entry.timer_proc));
                }
            }
        }
        let mut posted = 0usize;
        if !fired_hwnds.is_empty() {
            if let Some(ref w) = self.active_windows() {
                for (hwnd, id, proc_addr) in fired_hwnds {
                    if hwnd != 0 {
                        let _ = w.post_message(hwnd, WM_TIMER, id as u64, proc_addr as u64);
                        posted += 1;
                    }
                }
            }
        }
        posted
    }

    /// `user32.dll!MonitorFromWindow`.
    pub fn monitor_from_window(&self, hwnd: *mut c_void, dw_flags: u32) -> *mut c_void {
        self.record_call(USER32_DLL, "MonitorFromWindow", HleCallDisposition::Handled);
        let default_primary_or_nearest =
            (dw_flags & (MONITOR_DEFAULTTOPRIMARY | MONITOR_DEFAULTTONEAREST)) != 0;
        if hwnd.is_null() {
            return if default_primary_or_nearest {
                PRIMARY_HMONITOR as *mut c_void
            } else {
                std::ptr::null_mut()
            };
        }
        if let Some(wins) = self.active_windows() {
            if wins.active_window_count() > 0 {
                let live = wins
                    .window_state(hwnd as usize as u64)
                    .is_some_and(|st| !st.destroyed);
                if live || default_primary_or_nearest {
                    return PRIMARY_HMONITOR as *mut c_void;
                }
                return std::ptr::null_mut();
            }
        }
        PRIMARY_HMONITOR as *mut c_void
    }

    /// `user32.dll!SetTimer`.
    pub fn set_timer(
        &self,
        hwnd: *mut c_void,
        n_id_event: usize,
        u_elapse: u32,
        lp_timer_func: *const c_void,
    ) -> usize {
        self.record_call(USER32_DLL, "SetTimer", HleCallDisposition::Handled);
        let hwnd_u64 = hwnd as usize as u64;
        let elapse_ms = u_elapse.clamp(USER_TIMER_MINIMUM, USER_TIMER_MAXIMUM);
        let timer_id = if hwnd_u64 != 0 && n_id_event != 0 {
            n_id_event
        } else {
            self.next_timer_id.fetch_add(1, Ordering::Relaxed) as usize
        };
        let entry = TimerEntry {
            hwnd: hwnd_u64,
            id: timer_id,
            elapse_ms,
            timer_proc: lp_timer_func as usize,
            last_fired: Instant::now(),
        };
        self.timers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((hwnd_u64, timer_id), entry);
        timer_id
    }

    /// `user32.dll!KillTimer`.
    pub fn kill_timer(&self, hwnd: *mut c_void, u_id_event: usize) -> i32 {
        self.record_call(USER32_DLL, "KillTimer", HleCallDisposition::Handled);
        let removed = self
            .timers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(hwnd as usize as u64, u_id_event))
            .is_some();
        if removed {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }

    /// `kernel32.dll!GetEnvironmentStringsW` (allocated & tracked for `FreeEnvironmentStringsW`).
    pub fn get_environment_strings_w(&self) -> *mut u16 {
        self.record_call(
            KERNEL32_DLL,
            "GetEnvironmentStringsW",
            HleCallDisposition::Handled,
        );
        let cpus = GuestSystemInfo::host_default().number_of_processors;
        let vars = [
            "PATH=C:\\Windows\\System32",
            "SystemRoot=C:\\Windows",
            "WINDIR=C:\\Windows",
            "TEMP=C:\\Users\\AnotherLayer\\AppData\\Local\\Temp",
            "TMP=C:\\Users\\AnotherLayer\\AppData\\Local\\Temp",
            "USERNAME=AnotherLayer",
            "COMPUTERNAME=ANOTHERLAYER",
            &format!("NUMBER_OF_PROCESSORS={cpus}"),
        ];
        let mut units = Vec::new();
        for var in vars {
            units.extend(var.encode_utf16());
            units.push(0);
        }
        units.push(0);
        let Ok(layout) = Layout::array::<u16>(units.len()) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `units` has at least two elements, so `layout.size() > 0` and align is 2.
        let raw = unsafe { alloc_zeroed(layout) }.cast::<u16>();
        let Some(nn) = NonNull::new(raw) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `raw` owns `units.len()` `u16` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), raw, units.len());
        }
        self.env_blocks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(raw as usize, EnvBlockAlloc { ptr: nn, layout });
        self.set_last_error(0);
        raw
    }

    /// `kernel32.dll!FreeEnvironmentStringsW`.
    pub fn free_environment_strings_w(&self, block: *mut u16) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "FreeEnvironmentStringsW",
            HleCallDisposition::Handled,
        );
        if block.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let removed = self
            .env_blocks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(block as usize));
        if let Some(entry) = removed {
            // SAFETY: `entry.ptr` was allocated with `entry.layout` and just removed from map.
            unsafe {
                dealloc(entry.ptr.as_ptr().cast::<u8>(), entry.layout);
            }
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }

    /// `oleaut32.dll!SysAllocString` backed by `ComRuntimeState`'s tracked allocator.
    ///
    /// # Safety
    /// If non-null, `psz` must point to a valid NUL-terminated UTF-16LE string.
    pub unsafe fn sys_alloc_string(
        &self,
        com: &super::ole32::ComRuntimeState,
        psz: *const u16,
    ) -> *mut u16 {
        self.record_call(OLEAUT32_DLL, "SysAllocString", HleCallDisposition::Handled);
        if psz.is_null() {
            return std::ptr::null_mut();
        }
        if !is_valid_guest_ptr(psz) {
            return std::ptr::null_mut();
        }
        let mut units = Vec::new();
        for i in 0..1_048_576usize {
            // SAFETY: Caller provides a NUL-terminated UTF-16LE pointer.
            let ch = unsafe { std::ptr::read_unaligned(psz.add(i)) };
            if ch == 0 {
                break;
            }
            units.push(ch);
        }
        let str_bytes = units.len().saturating_mul(2);
        let Ok(str_bytes_u32) = u32::try_from(str_bytes) else {
            return std::ptr::null_mut();
        };
        // Reserve 8-byte header (`[0..4]=0, [4..8]=byte_len`) so the returned BSTR is 8-byte aligned
        // and `(bstr as *const u32).sub(1)` holds the exact Win32 byte length prefix.
        let total_bytes = 8usize.saturating_add(str_bytes).saturating_add(2);
        let raw = com.task_mem_alloc(total_bytes, None).cast::<u8>();
        let Some(base_ptr) = NonNull::new(raw) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `raw` points to `total_bytes` writable zeroed bytes.
        let bstr = unsafe {
            std::ptr::copy_nonoverlapping(str_bytes_u32.to_le_bytes().as_ptr(), raw.add(4), 4);
            let dst = raw.add(8).cast::<u16>();
            if !units.is_empty() {
                std::ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
            }
            *dst.add(units.len()) = 0;
            dst
        };
        self.bstr_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                bstr as usize,
                BstrEntry {
                    base_ptr,
                    units_len: units.len(),
                },
            );
        bstr
    }

    /// `oleaut32.dll!SysFreeString`.
    pub fn sys_free_string(&self, com: &super::ole32::ComRuntimeState, bstr: *mut u16) {
        self.record_call(OLEAUT32_DLL, "SysFreeString", HleCallDisposition::Handled);
        if bstr.is_null() {
            return;
        }
        let removed = self
            .bstr_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(bstr as usize));
        if let Some(entry) = removed {
            com.task_mem_free(entry.base_ptr.as_ptr().cast::<c_void>(), None);
        }
    }

    /// `oleaut32.dll!SysStringLen`.
    #[must_use]
    pub fn sys_string_len(&self, bstr: *const u16) -> u32 {
        self.record_call(OLEAUT32_DLL, "SysStringLen", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(bstr) {
            return 0;
        }
        let tracked = self
            .bstr_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(bstr as usize))
            .copied();
        if let Some(entry) = tracked {
            return entry.units_len as u32;
        }
        0
    }

    /// Reads exact UTF-16LE code units of a `BSTR`, honoring `bstr_allocs` first and
    /// falling back to the standard Win32 `u32` byte-length prefix at `bstr - 4` bytes.
    ///
    /// # Safety
    /// If non-null, `bstr` must be a valid `BSTR` pointer with a readable 4-byte length prefix.
    unsafe fn read_bstr_units(&self, bstr: *const u16) -> Vec<u16> {
        const MAX_BSTR_UNITS: usize = 8 * 1024 * 1024;
        if bstr.is_null() || !is_valid_guest_ptr(bstr) {
            return Vec::new();
        }
        let tracked_len = self
            .bstr_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(bstr as usize))
            .map(|entry| entry.units_len);
        let units_len = if let Some(len) = tracked_len {
            len.min(MAX_BSTR_UNITS)
        } else if (bstr as usize) >= 0x10004 {
            // SAFETY: Caller provides a valid Win32 BSTR whose 4-byte byte length precedes `bstr`.
            let byte_len = unsafe {
                std::ptr::read_unaligned((bstr as *const u8).sub(4).cast::<u32>()) as usize
            };
            (byte_len / 2).min(MAX_BSTR_UNITS)
        } else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(units_len);
        for i in 0..units_len {
            // SAFETY: `bstr` has at least `units_len` readable UTF-16LE code units.
            out.push(unsafe { std::ptr::read_unaligned(bstr.add(i)) });
        }
        out
    }

    /// Allocates a tracked `BSTR` from exact UTF-16LE code units (preserving embedded NULs).
    fn sys_alloc_string_units(
        &self,
        com: &super::ole32::ComRuntimeState,
        units: &[u16],
    ) -> *mut u16 {
        let str_bytes = units.len().saturating_mul(2);
        let Ok(str_bytes_u32) = u32::try_from(str_bytes) else {
            return std::ptr::null_mut();
        };
        let total_bytes = 8usize.saturating_add(str_bytes).saturating_add(2);
        let raw = com.task_mem_alloc(total_bytes, None).cast::<u8>();
        let Some(base_ptr) = NonNull::new(raw) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `raw` points to `total_bytes` writable zeroed bytes.
        let bstr = unsafe {
            std::ptr::copy_nonoverlapping(str_bytes_u32.to_le_bytes().as_ptr(), raw.add(4), 4);
            let dst = raw.add(8).cast::<u16>();
            if !units.is_empty() {
                std::ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
            }
            *dst.add(units.len()) = 0;
            dst
        };
        self.bstr_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                bstr as usize,
                BstrEntry {
                    base_ptr,
                    units_len: units.len(),
                },
            );
        bstr
    }

    /// `oleaut32.dll!VarBstrCat` (ordinal `#313`).
    ///
    /// # Safety
    /// If non-null, `bstr_left` and `bstr_right` must be valid `BSTR` pointers; `pbstr_result`
    /// must be writable when valid.
    pub unsafe fn var_bstr_cat(
        &self,
        com: &super::ole32::ComRuntimeState,
        bstr_left: *const u16,
        bstr_right: *const u16,
        pbstr_result: *mut *mut u16,
    ) -> i32 {
        self.record_call(OLEAUT32_DLL, "VarBstrCat", HleCallDisposition::Handled);
        if pbstr_result.is_null() || !is_valid_guest_ptr(pbstr_result) {
            return E_POINTER;
        }
        // SAFETY: Caller provides a valid writable `LPBSTR`.
        unsafe { std::ptr::write_unaligned(pbstr_result, std::ptr::null_mut()) };
        // SAFETY: Null pointers are handled safely inside `read_bstr_units`.
        let mut combined = unsafe { self.read_bstr_units(bstr_left) };
        let right = unsafe { self.read_bstr_units(bstr_right) };
        combined.extend_from_slice(&right);
        let out = self.sys_alloc_string_units(com, &combined);
        if out.is_null() {
            return E_OUTOFMEMORY;
        }
        // SAFETY: Caller provides a valid writable `LPBSTR`.
        unsafe { std::ptr::write_unaligned(pbstr_result, out) };
        S_OK
    }

    /// `oleaut32.dll!VarBstrCmp` (ordinal `#314`).
    ///
    /// # Safety
    /// If non-null, `bstr_left` and `bstr_right` must be valid `BSTR` pointers.
    pub unsafe fn var_bstr_cmp(
        &self,
        bstr_left: *const u16,
        bstr_right: *const u16,
        _lcid: u32,
        dw_flags: u32,
    ) -> i32 {
        const VARCMP_LT: i32 = 0;
        const VARCMP_EQ: i32 = 1;
        const VARCMP_GT: i32 = 2;
        const NORM_IGNORECASE: u32 = 0x0000_0001;

        self.record_call(OLEAUT32_DLL, "VarBstrCmp", HleCallDisposition::Handled);
        // SAFETY: Null pointers are treated as empty strings per Microsoft VarBstrCmp contract.
        let left = unsafe { self.read_bstr_units(bstr_left) };
        let right = unsafe { self.read_bstr_units(bstr_right) };
        let ord = if (dw_flags & NORM_IGNORECASE) != 0 {
            let ls = String::from_utf16_lossy(&left);
            let rs = String::from_utf16_lossy(&right);
            ls.chars()
                .flat_map(char::to_lowercase)
                .cmp(rs.chars().flat_map(char::to_lowercase))
        } else {
            left.cmp(&right)
        };
        match ord {
            std::cmp::Ordering::Less => VARCMP_LT,
            std::cmp::Ordering::Equal => VARCMP_EQ,
            std::cmp::Ordering::Greater => VARCMP_GT,
        }
    }

    /// `oleaut32.dll!VariantInit`.
    ///
    /// # Safety
    /// If non-null, `pvarg` must point to 24 writable bytes of Win64 `VARIANT`.
    pub unsafe fn variant_init(&self, pvarg: *mut c_void) {
        self.record_call(OLEAUT32_DLL, "VariantInit", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(pvarg) {
            return;
        }
        // SAFETY: Caller provides a 24-byte Win64 `VARIANT`.
        unsafe {
            std::ptr::write_bytes(pvarg.cast::<u8>(), 0, 24);
        }
    }

    /// `oleaut32.dll!VariantClear`.
    ///
    /// # Safety
    /// If non-null, `pvarg` must point to 24 readable/writable bytes of Win64 `VARIANT`.
    pub unsafe fn variant_clear(
        &self,
        com: &super::ole32::ComRuntimeState,
        pvarg: *mut c_void,
    ) -> i32 {
        self.record_call(OLEAUT32_DLL, "VariantClear", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(pvarg) {
            return E_INVALIDARG;
        }
        let base = pvarg.cast::<u8>();
        // SAFETY: Caller provides a 24-byte Win64 `VARIANT`.
        let vt = unsafe { u16::from_le_bytes([*base, *base.add(1)]) };
        if (vt & VT_BYREF) == 0 && vt == VT_BSTR {
            // SAFETY: Offset 8 holds `BSTR bstrVal` in Win64 `VARIANT`.
            let bstr_val = unsafe { std::ptr::read_unaligned(base.add(8).cast::<usize>()) };
            if bstr_val != 0 {
                self.sys_free_string(com, bstr_val as *mut u16);
            }
        }
        // SAFETY: Reset full 24-byte `VARIANT` cleanly (`vt = VT_EMPTY`).
        unsafe {
            std::ptr::write_bytes(base, 0, 24);
        }
        let _ = VT_EMPTY;
        S_OK
    }
}

// ---- Shared Pure-Rust Helpers ----

fn write_monitor_info_common(h_monitor: *mut c_void, lpmi: *mut c_void, wide: bool) -> i32 {
    if (h_monitor as usize) != PRIMARY_HMONITOR || !is_valid_guest_ptr(lpmi) {
        return 0;
    }
    // SAFETY: Caller passed a valid `MONITORINFO*` with `cbSize` at offset 0.
    let cb_size = unsafe { std::ptr::read_unaligned(lpmi.cast::<u32>()) };
    if cb_size < 40 {
        return 0;
    }
    let base = lpmi.cast::<u8>();
    let rect: [i32; 4] = [0, 0, VIRTUAL_DISPLAY_WIDTH, VIRTUAL_DISPLAY_HEIGHT];
    // SAFETY: `cb_size >= 40` guarantees room for `MONITORINFO` (`4 + 16 + 16 + 4 = 40` bytes).
    unsafe {
        for (idx, val) in rect.iter().enumerate() {
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), base.add(4 + idx * 4), 4);
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), base.add(20 + idx * 4), 4);
        }
        std::ptr::copy_nonoverlapping(MONITORINFOF_PRIMARY.to_le_bytes().as_ptr(), base.add(36), 4);
    }
    if wide && cb_size >= 104 {
        // SAFETY: `cb_size >= 104` guarantees `szDevice[32]` (`u16`) at offset 40..104.
        unsafe {
            std::ptr::write_bytes(base.add(40), 0, 64);
            let dev: Vec<u16> = "\\\\.\\DISPLAY1\0".encode_utf16().collect();
            std::ptr::copy_nonoverlapping(dev.as_ptr(), base.add(40).cast::<u16>(), dev.len());
        }
    } else if !wide && cb_size >= 72 {
        // SAFETY: `cb_size >= 72` guarantees `szDevice[32]` (`u8`) at offset 40..72.
        unsafe {
            std::ptr::write_bytes(base.add(40), 0, 32);
            let dev = b"\\\\.\\DISPLAY1\0";
            std::ptr::copy_nonoverlapping(dev.as_ptr(), base.add(40), dev.len());
        }
    }
    1
}

fn fill_time_zone_info_common(state: &EngineUiSysState, dst: *mut c_void, dynamic: bool) -> u32 {
    if !is_valid_guest_ptr(dst) {
        state.set_last_error(ERROR_INVALID_PARAMETER);
        return TIME_ZONE_ID_INVALID;
    }
    let total_len = if dynamic { 432 } else { 172 };
    let base = dst.cast::<u8>();
    // SAFETY: Caller supplies `TIME_ZONE_INFORMATION` (172 bytes) or `DYNAMIC_TIME_ZONE_INFORMATION` (432 bytes).
    unsafe {
        std::ptr::write_bytes(base, 0, total_len);
        let tz_name: Vec<u16> = "UTC\0".encode_utf16().collect();
        std::ptr::copy_nonoverlapping(tz_name.as_ptr(), base.add(4).cast::<u16>(), tz_name.len());
        std::ptr::copy_nonoverlapping(tz_name.as_ptr(), base.add(88).cast::<u16>(), tz_name.len());
        if dynamic {
            std::ptr::copy_nonoverlapping(
                tz_name.as_ptr(),
                base.add(172).cast::<u16>(),
                tz_name.len(),
            );
            *base.add(428) = 1; // DynamicDaylightTimeDisabled = TRUE (UTC)
        }
    }
    state.set_last_error(0);
    TIME_ZONE_ID_UNKNOWN
}

fn get_system_directory_common(
    state: &EngineUiSysState,
    buf: *mut c_void,
    u_size: u32,
    wide: bool,
) -> u32 {
    let char_count = SANDBOX_SYSTEM_DIR.len() as u32; // ASCII path: 19 chars, 20 with NUL
    let needed_with_nul = char_count + 1;
    if buf.is_null() {
        if u_size == 0 {
            state.set_last_error(0);
            return needed_with_nul;
        }
        state.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !is_valid_guest_ptr(buf) {
        state.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if u_size < needed_with_nul {
        state.set_last_error(0);
        return needed_with_nul;
    }
    if wide {
        let units: Vec<u16> = SANDBOX_SYSTEM_DIR
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `u_size >= needed_with_nul` guarantees space for `units.len()` `u16`s.
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), buf.cast::<u16>(), units.len());
        }
    } else {
        let mut bytes = SANDBOX_SYSTEM_DIR.as_bytes().to_vec();
        bytes.push(0);
        // SAFETY: `u_size >= needed_with_nul` guarantees space for `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), bytes.len());
        }
    }
    state.set_last_error(0);
    char_count
}

fn compare_u32_with_cond(actual: u32, req: u32, cond: u8) -> Option<bool> {
    Some(match cond {
        VER_EQUAL => actual == req,
        VER_GREATER => actual > req,
        VER_GREATER_EQUAL => actual >= req,
        VER_LESS => actual < req,
        VER_LESS_EQUAL => actual <= req,
        _ => return None,
    })
}

fn compare_version_tuple(
    type_mask: u32,
    cond_mask: u64,
    req: (u32, u32, u16, u16),
) -> Option<bool> {
    let checks: [(u32, usize, u32, u32); 4] = [
        (VER_MAJORVERSION, 3, EMULATED_OS_MAJOR, req.0),
        (VER_MINORVERSION, 0, EMULATED_OS_MINOR, req.1),
        (
            VER_SERVICEPACKMAJOR,
            15,
            u32::from(EMULATED_OS_SP_MAJOR),
            u32::from(req.2),
        ),
        (
            VER_SERVICEPACKMINOR,
            12,
            u32::from(EMULATED_OS_SP_MINOR),
            u32::from(req.3),
        ),
    ];
    let mut active_cond: Option<u8> = None;
    for (flag, shift, _, _) in checks {
        if (type_mask & flag) != 0 {
            let cond = ((cond_mask >> shift) & 0x7) as u8;
            if !(VER_EQUAL..=VER_LESS_EQUAL).contains(&cond) {
                return None;
            }
            active_cond.get_or_insert(cond);
        }
    }
    let Some(_) = active_cond else {
        return Some(true);
    };
    for (flag, shift, actual, target) in checks {
        if (type_mask & flag) == 0 {
            continue;
        }
        let cond = ((cond_mask >> shift) & 0x7) as u8;
        match cond {
            VER_EQUAL => {
                if actual != target {
                    return Some(false);
                }
            }
            VER_GREATER | VER_GREATER_EQUAL => {
                if actual > target {
                    return Some(true);
                }
                if actual < target {
                    return Some(false);
                }
            }
            VER_LESS | VER_LESS_EQUAL => {
                if actual < target {
                    return Some(true);
                }
                if actual > target {
                    return Some(false);
                }
            }
            _ => return None,
        }
    }
    // Reached end of tuple with all checked fields equal: `>=`, `<=`, `==` pass; `>`, `<` fail.
    let last_cond = checks
        .iter()
        .rev()
        .find(|&&(flag, _, _, _)| (type_mask & flag) != 0)
        .map(|&(_, shift, _, _)| ((cond_mask >> shift) & 0x7) as u8)
        .unwrap_or(VER_EQUAL);
    Some(matches!(
        last_cond,
        VER_EQUAL | VER_GREATER_EQUAL | VER_LESS_EQUAL
    ))
}

fn synthetic_module_handle_for_name(name: &str) -> Option<*mut c_void> {
    let canonical = canonical_module_name(name);
    let known = [
        "kernel32.dll",
        "kernelbase.dll",
        "ntdll.dll",
        "user32.dll",
        "gdi32.dll",
        "msvcrt.dll",
        "ucrtbase.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "advapi32.dll",
        "bcrypt.dll",
        "ole32.dll",
        "combase.dll",
        "oleaut32.dll",
        "shell32.dll",
        "shlwapi.dll",
        "shcore.dll",
        "dwmapi.dll",
        "comdlg32.dll",
        "uiautomationcore.dll",
        "mfplat.dll",
        "ws2_32.dll",
        "dxgi.dll",
        "d3d12.dll",
    ];
    known
        .iter()
        .position(|&m| m == canonical)
        .map(|idx| (0x7FFE_4000_0000usize + idx * 0x1_0000) as *mut c_void)
}

fn get_module_handle_ex_common(
    state: &EngineUiSysState,
    dw_flags: u32,
    name_opt: Option<&str>,
    raw_name_ptr: usize,
    ph_module: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_ptr(ph_module) {
        state.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let valid_mask = GET_MODULE_HANDLE_EX_FLAG_PIN
        | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT
        | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS;
    if (dw_flags & !valid_mask) != 0
        || ((dw_flags & GET_MODULE_HANDLE_EX_FLAG_PIN) != 0
            && (dw_flags & GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT) != 0)
    {
        // SAFETY: `ph_module` was validated above.
        unsafe { *ph_module = std::ptr::null_mut() };
        state.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
        if raw_name_ptr < 0x10000 {
            // SAFETY: `ph_module` was validated above.
            unsafe { *ph_module = std::ptr::null_mut() };
            state.set_last_error(ERROR_MOD_NOT_FOUND);
            return 0;
        }
        // SAFETY: `ph_module` was validated above.
        unsafe { *ph_module = DEFAULT_GUEST_IMAGE_BASE as *mut c_void };
        state.set_last_error(0);
        return 1;
    }
    if raw_name_ptr == 0 {
        // SAFETY: `ph_module` was validated above.
        unsafe { *ph_module = DEFAULT_GUEST_IMAGE_BASE as *mut c_void };
        state.set_last_error(0);
        return 1;
    }
    if let Some(hmod) = name_opt.and_then(synthetic_module_handle_for_name) {
        // SAFETY: `ph_module` was validated above.
        unsafe { *ph_module = hmod };
        state.set_last_error(0);
        return 1;
    }
    // SAFETY: `ph_module` was validated above.
    unsafe { *ph_module = std::ptr::null_mut() };
    state.set_last_error(ERROR_MOD_NOT_FOUND);
    0
}

// ---- Win64 ABI Exports: comdlg32.dll ----

win64_abi_fn!(hle_get_open_file_name_a(_lpofn: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(COMDLG32_DLL, "GetOpenFileNameA", HleCallDisposition::Stubbed);
    ctx.engine_ui.set_last_error(0);
    0
});

win64_abi_fn!(hle_get_save_file_name_a(_lpofn: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(COMDLG32_DLL, "GetSaveFileNameA", HleCallDisposition::Stubbed);
    ctx.engine_ui.set_last_error(0);
    0
});

// ---- Win64 ABI Exports: uiautomationcore.dll ----

win64_abi_fn!(hle_uia_host_provider_from_hwnd(
    _hwnd: *mut c_void,
    pp_provider: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(UIA_DLL, "UiaHostProviderFromHwnd", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(pp_provider) {
        return E_INVALIDARG;
    }
    unsafe { *pp_provider = std::ptr::null_mut() };
    E_NOTIMPL
});

win64_abi_fn!(hle_uia_lookup_id(_id_type: i32, _p_guid: *const Guid) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(UIA_DLL, "UiaLookupId", HleCallDisposition::Stubbed);
    0
});

win64_abi_fn!(hle_uia_raise_automation_event(_p_provider: *mut c_void, _id: i32) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(UIA_DLL, "UiaRaiseAutomationEvent", HleCallDisposition::Stubbed);
    S_OK
});

win64_abi_fn!(hle_uia_raise_automation_property_changed_event(
    _p_provider: *mut c_void,
    _id: i32,
    _old_value: *const c_void,
    _new_value: *const c_void,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        UIA_DLL,
        "UiaRaiseAutomationPropertyChangedEvent",
        HleCallDisposition::Stubbed,
    );
    S_OK
});

win64_abi_fn!(hle_uia_return_raw_element_provider(
    _hwnd: *mut c_void,
    _w_param: usize,
    _l_param: isize,
    _el: *mut c_void,
) -> isize {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        UIA_DLL,
        "UiaReturnRawElementProvider",
        HleCallDisposition::Stubbed,
    );
    0
});

win64_abi_fn!(hle_uia_get_reserved_mixed_attribute_value(pp_unk: *mut *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        UIA_DLL,
        "UiaGetReservedMixedAttributeValue",
        HleCallDisposition::Stubbed,
    );
    if !is_valid_guest_ptr(pp_unk) {
        return E_INVALIDARG;
    }
    unsafe { *pp_unk = std::ptr::null_mut() };
    E_NOTIMPL
});

win64_abi_fn!(hle_uia_get_reserved_not_supported_value(pp_unk: *mut *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        UIA_DLL,
        "UiaGetReservedNotSupportedValue",
        HleCallDisposition::Stubbed,
    );
    if !is_valid_guest_ptr(pp_unk) {
        return E_INVALIDARG;
    }
    unsafe { *pp_unk = std::ptr::null_mut() };
    E_NOTIMPL
});

// ---- Win64 ABI Exports: user32.dll ----

win64_abi_fn!(hle_monitor_from_window(hwnd: *mut c_void, dw_flags: u32) -> *mut c_void {
    default_os_ext().engine_ui.monitor_from_window(hwnd, dw_flags)
});

win64_abi_fn!(hle_get_monitor_info_w(h_monitor: *mut c_void, lpmi: *mut c_void) -> i32 {
    default_os_ext()
        .engine_ui
        .record_call(USER32_DLL, "GetMonitorInfoW", HleCallDisposition::Handled);
    write_monitor_info_common(h_monitor, lpmi, true)
});

win64_abi_fn!(hle_get_monitor_info_a(h_monitor: *mut c_void, lpmi: *mut c_void) -> i32 {
    default_os_ext()
        .engine_ui
        .record_call(USER32_DLL, "GetMonitorInfoA", HleCallDisposition::Handled);
    write_monitor_info_common(h_monitor, lpmi, false)
});

win64_abi_fn!(hle_enum_display_monitors(
    hdc: *mut c_void,
    lprc_clip: *const [i32; 4],
    lpfn_enum: *const c_void,
    dw_data: isize,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "EnumDisplayMonitors", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lpfn_enum) {
        return 0;
    }
    let mut rect = [0i32, 0, VIRTUAL_DISPLAY_WIDTH, VIRTUAL_DISPLAY_HEIGHT];
    if is_valid_guest_ptr(lprc_clip) {
        let clip = unsafe { std::ptr::read_unaligned(lprc_clip) };
        rect[0] = rect[0].max(clip[0]);
        rect[1] = rect[1].max(clip[1]);
        rect[2] = rect[2].min(clip[2]);
        rect[3] = rect[3].min(clip[3]);
        if rect[0] >= rect[2] || rect[1] >= rect[3] {
            return 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    type MonitorEnumProc =
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut [i32; 4], isize) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type MonitorEnumProc =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *mut [i32; 4], isize) -> i32;
    let cb: MonitorEnumProc = unsafe { std::mem::transmute(lpfn_enum) };
    let _ = unsafe { cb(PRIMARY_HMONITOR as *mut c_void, hdc, &raw mut rect, dw_data) };
    1
});

win64_abi_fn!(hle_get_foreground_window() -> *mut c_void {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "GetForegroundWindow", HleCallDisposition::Handled);
    ctx.engine_ui.foreground_hwnd() as usize as *mut c_void
});

win64_abi_fn!(hle_msg_wait_for_multiple_objects(
    n_count: u32,
    p_handles: *const *mut c_void,
    f_wait_all: i32,
    dw_milliseconds: u32,
    dw_wake_mask: u32,
) -> u32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        USER32_DLL,
        "MsgWaitForMultipleObjects",
        HleCallDisposition::Handled,
    );
    if n_count > 63 {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let mut handles = Vec::with_capacity(n_count as usize);
    if n_count > 0 {
        if !is_valid_guest_ptr(p_handles) {
            ui.set_last_error(ERROR_INVALID_PARAMETER);
            return WAIT_FAILED;
        }
        for i in 0..n_count as usize {
            let h = unsafe { std::ptr::read_unaligned(p_handles.add(i)) };
            handles.push(h as usize as u64);
        }
    }

    if n_count == 0 {
        if dw_wake_mask != 0 && ui.poll_due_timers_and_messages() {
            return WAIT_OBJECT_0;
        }
        if dw_milliseconds == 0 {
            return WAIT_TIMEOUT;
        }
        if dw_milliseconds == INFINITE {
            std::thread::sleep(Duration::from_millis(1));
            let _ = ui.poll_due_timers_and_messages();
            return WAIT_OBJECT_0;
        }
        let step = Duration::from_millis(u64::from(dw_milliseconds.min(50)));
        std::thread::sleep(step);
        if dw_wake_mask != 0 && ui.poll_due_timers_and_messages() {
            return WAIT_OBJECT_0;
        }
        return WAIT_TIMEOUT;
    }

    let thr = ui.active_threading();
    let rec = ui.active_recorder();
    if f_wait_all == 0 && dw_wake_mask != 0 {
        let quick = thr.wait_for_multiple_objects(&handles, false, 0, &rec);
        if quick != WAIT_TIMEOUT {
            return quick;
        }
        if ui.poll_due_timers_and_messages() {
            return WAIT_OBJECT_0 + n_count;
        }
        if dw_milliseconds == 0 {
            return WAIT_TIMEOUT;
        }
        let start = Instant::now();
        loop {
            let slice_ms = if dw_milliseconds == INFINITE {
                16
            } else {
                let elapsed_ms = start.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                let rem = dw_milliseconds.saturating_sub(elapsed_ms);
                if rem == 0 {
                    return WAIT_TIMEOUT;
                }
                rem.min(16)
            };
            let res = thr.wait_for_multiple_objects(&handles, false, slice_ms, &rec);
            if res != WAIT_TIMEOUT {
                return res;
            }
            if ui.poll_due_timers_and_messages() {
                return WAIT_OBJECT_0 + n_count;
            }
        }
    }
    thr.wait_for_multiple_objects(&handles, f_wait_all != 0, dw_milliseconds, &rec)
});

win64_abi_fn!(hle_set_timer(
    hwnd: *mut c_void,
    n_id_event: usize,
    u_elapse: u32,
    lp_timer_func: *const c_void,
) -> usize {
    default_os_ext()
        .engine_ui
        .set_timer(hwnd, n_id_event, u_elapse, lp_timer_func)
});

win64_abi_fn!(hle_kill_timer(hwnd: *mut c_void, u_id_event: usize) -> i32 {
    default_os_ext().engine_ui.kill_timer(hwnd, u_id_event)
});

impl EngineUiSysState {
    fn register_raw_devices(&self, updates: &[RawInputReg]) -> bool {
        // Lock order: attached session, registrations, then the window queue.
        let attached = self
            .attached_windows
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut devs = self
            .raw_input_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (mut mouse, mut keyboard) = (None, None);
        for &dev in updates {
            let remove = dev.flags & RIDEV_REMOVE != 0;
            if remove && (dev.flags != RIDEV_REMOVE || dev.hwnd_target != 0) {
                return false;
            }
            // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-raw-input
            let registration = match (dev.page, dev.usage) {
                (1, 2) => &mut mouse,
                (1, 6) => &mut keyboard,
                _ => continue,
            };
            if !remove && !dev.valid_foreground_flags() {
                return false;
            }
            if dev.hwnd_target != 0
                && attached.as_ref().is_some_and(|windows| {
                    !windows
                        .window_state(dev.hwnd_target)
                        .is_some_and(|w| !w.destroyed)
                })
            {
                return false;
            }
            *registration = Some((!remove).then_some((dev.hwnd_target, dev.flags)));
        }
        // The last entry per class wins. WindowRuntime rechecks both final
        // targets under the same queue lock before applying either change.
        if (mouse.is_some() || keyboard.is_some())
            && attached
                .as_ref()
                .is_some_and(|windows| !windows.register_raw_devices(mouse, keyboard))
        {
            return false;
        }
        for &dev in updates {
            let key = (dev.page, dev.usage);
            if dev.flags == RIDEV_REMOVE {
                devs.remove(&key);
            } else {
                devs.insert(key, dev);
            }
        }
        true
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getregisteredrawinputdevices
    pub(super) unsafe fn get_registered_raw_input_devices(
        &self,
        devices: *mut c_void,
        count: *mut u32,
        cb_size: u32,
    ) -> u32 {
        self.record_call(
            USER32_DLL,
            "GetRegisteredRawInputDevices",
            HleCallDisposition::Handled,
        );
        let entry_size = std::mem::size_of::<RawInputReg>();
        if cb_size as usize != entry_size || !raw_buffer_valid(count, std::mem::size_of::<u32>()) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let capacity = (!devices.is_null()).then(|| {
            // SAFETY: For a non-null array, the caller provides a readable and writable UINT.
            unsafe { count.read_unaligned() as usize }
        });
        if capacity == Some(0) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let (required, snapshot) = {
            // Match registration's lock order. Direct runtime teardown can
            // retire a target without the User32 destruction notification.
            let attached = self
                .attached_windows
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut registrations = self
                .raw_input_devices
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(windows) = attached.as_ref() {
                registrations.retain(|&key, dev| {
                    !matches!(key, (1, 2 | 6))
                        || dev.hwnd_target == 0
                        || windows.is_live_window(dev.hwnd_target)
                });
            }
            let required = registrations.len();
            let snapshot = capacity
                .filter(|&capacity| capacity >= required)
                .map(|_| registrations.values().copied().collect::<Vec<_>>());
            (required, snapshot)
        };
        let Ok(required) = u32::try_from(required) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        };
        let Some(snapshot) = snapshot else {
            // SAFETY: Both size queries and short-buffer calls provide a writable UINT.
            unsafe { count.write_unaligned(required) };
            if devices.is_null() {
                // Unlike Microsoft Learn, native Windows 11 returns 0 and preserves LastError.
                // https://github.com/Androtim/AnotherLayer/pull/91#issuecomment-7914392818
                return 0;
            }
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return u32::MAX;
        };
        let Some(bytes) = snapshot.len().checked_mul(entry_size) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        };
        if !raw_buffer_valid(devices, bytes) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        // SAFETY: The caller provides enough mapped space for the entries.
        // Copy as bytes so the array only needs the DWORD alignment required by Win32.
        unsafe {
            std::ptr::copy_nonoverlapping(snapshot.as_ptr().cast::<u8>(), devices.cast(), bytes);
        }
        required
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputdata
    unsafe fn raw_input_data(
        &self,
        handle: u64,
        command: u32,
        data: *mut c_void,
        size: *mut u32,
        header: u32,
    ) -> u32 {
        if !raw_buffer_valid(size, 4)
            || header != RAW_HEADER_SIZE
            || !matches!(command, RID_INPUT | RID_HEADER)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        let (live, synthetic);
        let bytes = if let Some(windows) = self.active_windows() {
            live = windows.raw_input_data(handle);
            live.as_ref().map(|packet| packet.as_slice())
        } else {
            // Standalone test packets never enter a live session.
            synthetic = self
                .raw_input_packets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&handle)
                .cloned();
            synthetic.as_deref()
        };
        let Some(packet) = bytes.filter(|_| handle != 0) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return u32::MAX;
        };
        let len = if command == RID_HEADER {
            packet.len().min(RAW_HEADER_SIZE as usize)
        } else {
            packet.len()
        };
        if data.is_null() {
            // SAFETY: A size query provides a writable UINT and requires no input value.
            unsafe { size.write_unaligned(len as u32) };
            self.set_last_error(0);
            return 0;
        }
        if !raw_buffer_valid(data, len) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return u32::MAX;
        }
        // SAFETY: The caller provides a readable and writable UINT for a data request.
        let capacity = unsafe { size.replace(len as u32) } as usize;
        if capacity < len {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return u32::MAX;
        }
        // SAFETY: The caller provides capacity bytes separate from our packet snapshot.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), data.cast::<u8>(), len) };
        self.set_last_error(0);
        len as u32
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registerrawinputdevices
win64_abi_fn!(hle_register_raw_input_devices(
    p_raw_input_devices: *const c_void,
    ui_num_devices: u32,
    cb_size: u32,
) -> i32 {
    let ui = &default_os_ext().engine_ui;
    ui.record_call(USER32_DLL, "RegisterRawInputDevices", HleCallDisposition::Handled);
    if cb_size != 16 || !(1..=256).contains(&ui_num_devices)
        || !raw_buffer_valid(p_raw_input_devices, ui_num_devices as usize * 16)
    {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let base = p_raw_input_devices.cast::<RawInputReg>();
    let updates: Vec<_> = (0..ui_num_devices as usize).map(|i| {
        // SAFETY: The caller supplies ui_num_devices 16-byte records, aligned to DWORD only.
        unsafe { base.add(i).read_unaligned() }
    }).collect();
    let live = ui.active_windows().is_some_and(|windows| windows.accepts_raw_input());
    if live && updates.iter().any(|device| matches!((device.page, device.usage), (1, 2 | 6))) {
        // Present can already have dispatched input. Route it with the old
        // registration before taking any session or registration locks.
        super::godot_batch3::poll_window_input();
    }
    if !ui.register_raw_devices(&updates) {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if live && updates.iter().any(|device| (device.page, device.usage) == (1, 2)) {
        super::godot_batch3::sync_pointer_lock();
    }
    ui.set_last_error(0);
    1
});

win64_abi_fn!(hle_get_raw_input_data(
    h_raw_input: *mut c_void,
    ui_command: u32,
    p_data: *mut c_void,
    pcb_size: *mut u32,
    cb_size_header: u32,
) -> u32 {
    let ui = &default_os_ext().engine_ui;
    ui.record_call(USER32_DLL, "GetRawInputData", HleCallDisposition::Handled);
    // SAFETY: The Win64 caller supplies a size pointer and an optional output buffer.
    unsafe { ui.raw_input_data(h_raw_input as u64, ui_command, p_data, pcb_size, cb_size_header) }
});

win64_abi_fn!(hle_client_to_screen(hwnd: *mut c_void, lp_point: *mut [i32; 2]) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "ClientToScreen", HleCallDisposition::Handled);
    if hwnd.is_null() || !is_valid_guest_ptr(lp_point) {
        ctx.engine_ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = hwnd as usize as u64;
    if let Some((ox, oy)) = ctx.godot_batch3.window_screen_origin(h) {
        let mut pt = unsafe { std::ptr::read_unaligned(lp_point) };
        pt[0] = pt[0].saturating_add(ox);
        pt[1] = pt[1].saturating_add(oy);
        unsafe { std::ptr::write_unaligned(lp_point, pt) };
        ctx.engine_ui.set_last_error(0);
        return 1;
    }
    if ctx
        .engine_ui
        .active_windows()
        .is_some_and(|w| w.window_state(h).is_some_and(|st| st.destroyed))
    {
        ctx.engine_ui.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    ctx.engine_ui.set_last_error(0);
    1
});

win64_abi_fn!(hle_get_window(hwnd: *mut c_void, u_cmd: u32) -> *mut c_void {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "GetWindow", HleCallDisposition::Handled);
    if hwnd.is_null() {
        return std::ptr::null_mut();
    }
    match u_cmd {
        GW_HWNDFIRST | GW_HWNDLAST => hwnd,
        _ => std::ptr::null_mut(),
    }
});

win64_abi_fn!(hle_set_capture(hwnd: *mut c_void) -> *mut c_void {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "SetCapture", HleCallDisposition::Handled);
    let prev = ctx
        .engine_ui
        .capture_hwnd
        .swap(hwnd as usize as u64, Ordering::AcqRel);
    prev as usize as *mut c_void
});

win64_abi_fn!(hle_release_capture() -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "ReleaseCapture", HleCallDisposition::Handled);
    ctx.engine_ui.capture_hwnd.store(0, Ordering::Release);
    ctx.engine_ui.set_last_error(0);
    1
});

win64_abi_fn!(hle_set_cursor_pos(x: i32, y: i32) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "SetCursorPos", HleCallDisposition::Handled);
    let (clamped_x, clamped_y) = if let Some(clip) = ctx.godot_batch3.clip_rect() {
        let max_x = if clip[2] > clip[0] {
            clip[2] - 1
        } else {
            clip[0]
        };
        let max_y = if clip[3] > clip[1] {
            clip[3] - 1
        } else {
            clip[1]
        };
        (x.clamp(clip[0], max_x), y.clamp(clip[1], max_y))
    } else {
        (x, y)
    };
    ctx.engine_ui.cursor_x.store(clamped_x, Ordering::Release);
    ctx.engine_ui.cursor_y.store(clamped_y, Ordering::Release);
    ctx.engine_ui.set_last_error(0);
    1
});

win64_abi_fn!(hle_wait_for_input_idle(h_process: *mut c_void, _dw_milliseconds: u32) -> u32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "WaitForInputIdle", HleCallDisposition::Stubbed);
    if h_process.is_null() {
        ctx.engine_ui.set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    }
    ctx.engine_ui.set_last_error(0);
    0
});

win64_abi_fn!(hle_fill_rect(
    hdc: *mut c_void,
    lprc: *const [i32; 4],
    hbr: *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(USER32_DLL, "FillRect", HleCallDisposition::Handled);
    if hdc.is_null() || hbr.is_null() || !is_valid_guest_ptr(lprc) {
        return 0;
    }
    let rect = unsafe { std::ptr::read_unaligned(lprc) };
    let colorref = super::godot_batch4::lookup_brush_colorref(hbr).unwrap_or(0);
    let _ = super::gdi_framebuffer::GdiFramebufferStore::global().fill_rect(
        hdc as usize,
        rect[0],
        rect[1],
        rect[2],
        rect[3],
        colorref,
    );
    1
});

// ---- Win64 ABI Exports: shcore.dll & dwmapi.dll ----

win64_abi_fn!(hle_get_dpi_for_monitor(
    hmonitor: *mut c_void,
    dpi_type: i32,
    dpi_x: *mut u32,
    dpi_y: *mut u32,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui
        .record_call(SHCORE_DLL, "GetDpiForMonitor", HleCallDisposition::Handled);
    if (hmonitor as usize) != PRIMARY_HMONITOR
        || !(0..=2).contains(&dpi_type)
        || !is_valid_guest_ptr(dpi_x)
        || !is_valid_guest_ptr(dpi_y)
    {
        return E_INVALIDARG;
    }
    unsafe {
        std::ptr::write_unaligned(dpi_x, DEFAULT_MONITOR_DPI);
        std::ptr::write_unaligned(dpi_y, DEFAULT_MONITOR_DPI);
    }
    S_OK
});

win64_abi_fn!(hle_set_process_dpi_awareness(value: i32) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        SHCORE_DLL,
        "SetProcessDpiAwareness",
        HleCallDisposition::Handled,
    );
    if !(0..=2).contains(&value) {
        return E_INVALIDARG;
    }
    ctx.engine_ui.set_dpi_awareness(value);
    S_OK
});

win64_abi_fn!(hle_get_process_dpi_awareness(_hprocess: *mut c_void, value: *mut i32) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        SHCORE_DLL,
        "GetProcessDpiAwareness",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(value) {
        return E_INVALIDARG;
    }
    let stored = ctx.engine_ui.dpi_awareness();
    let out = if (0..=2).contains(&stored) { stored } else { 0 };
    unsafe {
        std::ptr::write_unaligned(value, out);
    }
    S_OK
});

win64_abi_fn!(hle_dwm_get_window_attribute(
    hwnd: *mut c_void,
    dw_attribute: u32,
    pv_attribute: *mut c_void,
    cb_attribute: u32,
) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        DWMAPI_DLL,
        "DwmGetWindowAttribute",
        HleCallDisposition::Handled,
    );
    if hwnd.is_null() {
        return E_HANDLE;
    }
    if !is_valid_guest_ptr(pv_attribute) || cb_attribute == 0 {
        return E_INVALIDARG;
    }
    let hwnd_u64 = hwnd as usize as u64;
    if let Some(stored) = ui
        .dwm_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(hwnd_u64, dw_attribute))
        .cloned()
    {
        if (cb_attribute as usize) < stored.len() {
            return E_INVALIDARG;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(stored.as_ptr(), pv_attribute.cast::<u8>(), stored.len());
        }
        return S_OK;
    }

    match dw_attribute {
        DWMWA_NCRENDERING_ENABLED => {
            if cb_attribute < 4 {
                return E_INVALIDARG;
            }
            unsafe { std::ptr::write_unaligned(pv_attribute.cast::<u32>(), 1) };
            S_OK
        }
        DWMWA_CAPTION_BUTTON_BOUNDS | DWMWA_EXTENDED_FRAME_BOUNDS => {
            if cb_attribute < 16 {
                return E_INVALIDARG;
            }
            let (w, h) = ui
                .active_windows()
                .and_then(|wins| wins.window_state(hwnd_u64))
                .map_or((1280i32, 720i32), |st| (st.width as i32, st.height as i32));
            let rect = [0i32, 0, w, h];
            unsafe { std::ptr::write_unaligned(pv_attribute.cast::<[i32; 4]>(), rect) };
            S_OK
        }
        DWMWA_CLOAKED
        | DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1
        | DWMWA_USE_IMMERSIVE_DARK_MODE
        | DWMWA_WINDOW_CORNER_PREFERENCE
        | DWMWA_SYSTEMBACKDROP_TYPE => {
            if cb_attribute < 4 {
                return E_INVALIDARG;
            }
            unsafe { std::ptr::write_unaligned(pv_attribute.cast::<u32>(), 0) };
            S_OK
        }
        DWMWA_BORDER_COLOR | DWMWA_CAPTION_COLOR | DWMWA_TEXT_COLOR => {
            if cb_attribute < 4 {
                return E_INVALIDARG;
            }
            unsafe {
                std::ptr::write_unaligned(pv_attribute.cast::<u32>(), DWMWA_COLOR_DEFAULT);
            }
            S_OK
        }
        _ => E_INVALIDARG,
    }
});

win64_abi_fn!(hle_dwm_set_window_attribute(
    hwnd: *mut c_void,
    dw_attribute: u32,
    pv_attribute: *const c_void,
    cb_attribute: u32,
) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        DWMAPI_DLL,
        "DwmSetWindowAttribute",
        HleCallDisposition::Handled,
    );
    if hwnd.is_null() {
        return E_HANDLE;
    }
    if !is_valid_guest_ptr(pv_attribute) || cb_attribute == 0 || cb_attribute > 256 {
        return E_INVALIDARG;
    }
    let mut bytes = vec![0u8; cb_attribute as usize];
    unsafe {
        std::ptr::copy_nonoverlapping(pv_attribute.cast::<u8>(), bytes.as_mut_ptr(), bytes.len());
    }
    ui.dwm_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((hwnd as usize as u64, dw_attribute), bytes);
    S_OK
});

// ---- Win64 ABI Exports: kernel32.dll / kernelbase.dll ----

win64_abi_fn!(hle_get_module_handle_ex_w(
    dw_flags: u32,
    lp_module_name: *const u16,
    ph_module: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "GetModuleHandleExW",
        HleCallDisposition::Handled,
    );
    let name_opt = if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) == 0 {
        unsafe { read_wstr_bounded(lp_module_name, 512) }
    } else {
        None
    };
    get_module_handle_ex_common(
        &ctx.engine_ui,
        dw_flags,
        name_opt.as_deref(),
        lp_module_name as usize,
        ph_module,
    )
});

win64_abi_fn!(hle_get_module_handle_ex_a(
    dw_flags: u32,
    lp_module_name: *const u8,
    ph_module: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "GetModuleHandleExA",
        HleCallDisposition::Handled,
    );
    let name_opt = if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) == 0 {
        unsafe { read_cstr_bounded(lp_module_name, 512) }
    } else {
        None
    };
    get_module_handle_ex_common(
        &ctx.engine_ui,
        dw_flags,
        name_opt.as_deref(),
        lp_module_name as usize,
        ph_module,
    )
});

win64_abi_fn!(hle_create_event_ex_a(
    _lp_event_attributes: *mut c_void,
    _lp_name: *const u8,
    dw_flags: u32,
    _dw_desired_access: u32,
) -> *mut c_void {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(KERNEL32_DLL, "CreateEventExA", HleCallDisposition::Handled);
    if (dw_flags & !(CREATE_EVENT_MANUAL_RESET | CREATE_EVENT_INITIAL_SET)) != 0 {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let manual_reset = (dw_flags & CREATE_EVENT_MANUAL_RESET) != 0;
    let initial_state = (dw_flags & CREATE_EVENT_INITIAL_SET) != 0;
    let rec = ui.active_recorder();
    let h = ui.active_threading().create_event(manual_reset, initial_state, &rec);
    ui.set_last_error(0);
    h as usize as *mut c_void
});

win64_abi_fn!(hle_ver_set_condition_mask(
    condition_mask: u64,
    type_mask: u32,
    condition: u8,
) -> u64 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "VerSetConditionMask",
        HleCallDisposition::Handled,
    );
    let cond_bits = u64::from(condition & 0x7);
    let mut out = condition_mask;
    for bit in 0..8usize {
        if (type_mask & (1u32 << bit)) != 0 {
            let shift = bit * 3;
            out = (out & !(0x7u64 << shift)) | (cond_bits << shift);
        }
    }
    out
});

fn verify_version_info_common(
    ui: &EngineUiSysState,
    lp_version_information: *mut c_void,
    dw_type_mask: u32,
    dwl_condition_mask: u64,
    wide: bool,
) -> i32 {
    if !is_valid_guest_ptr(lp_version_information) || dw_type_mask == 0 {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let base = lp_version_information.cast::<u8>();
    let size = unsafe { std::ptr::read_unaligned(base.cast::<u32>()) };
    let (min_size, sp_major_off, sp_minor_off, suite_off, product_off) = if wide {
        (284u32, 276usize, 278usize, 280usize, 282usize)
    } else {
        (156u32, 148usize, 150usize, 152usize, 154usize)
    };
    if size < min_size {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let req_major = unsafe { std::ptr::read_unaligned(base.add(4).cast::<u32>()) };
    let req_minor = unsafe { std::ptr::read_unaligned(base.add(8).cast::<u32>()) };
    let req_build = unsafe { std::ptr::read_unaligned(base.add(12).cast::<u32>()) };
    let req_platform = unsafe { std::ptr::read_unaligned(base.add(16).cast::<u32>()) };
    let req_sp_major = unsafe { std::ptr::read_unaligned(base.add(sp_major_off).cast::<u16>()) };
    let req_sp_minor = unsafe { std::ptr::read_unaligned(base.add(sp_minor_off).cast::<u16>()) };
    let req_suite = unsafe { std::ptr::read_unaligned(base.add(suite_off).cast::<u16>()) };
    let req_product = unsafe { *base.add(product_off) };

    let Some(tuple_ok) = compare_version_tuple(
        dw_type_mask,
        dwl_condition_mask,
        (req_major, req_minor, req_sp_major, req_sp_minor),
    ) else {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !tuple_ok {
        ui.set_last_error(ERROR_OLD_WIN_VERSION);
        return 0;
    }

    if (dw_type_mask & VER_BUILDNUMBER) != 0 {
        let cond = ((dwl_condition_mask >> 6) & 0x7) as u8;
        let Some(ok) = compare_u32_with_cond(EMULATED_OS_BUILD, req_build, cond) else {
            ui.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if !ok {
            ui.set_last_error(ERROR_OLD_WIN_VERSION);
            return 0;
        }
    }
    if (dw_type_mask & VER_PLATFORMID) != 0 {
        let cond = ((dwl_condition_mask >> 9) & 0x7) as u8;
        let Some(ok) = compare_u32_with_cond(EMULATED_OS_PLATFORM_NT, req_platform, cond) else {
            ui.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if !ok {
            ui.set_last_error(ERROR_OLD_WIN_VERSION);
            return 0;
        }
    }
    if (dw_type_mask & VER_SUITENAME) != 0 {
        let cond = ((dwl_condition_mask >> 18) & 0x7) as u8;
        let ok = match cond {
            VER_AND => (EMULATED_OS_SUITE_MASK & req_suite) == req_suite,
            VER_OR => req_suite == 0 || (EMULATED_OS_SUITE_MASK & req_suite) != 0,
            _ => {
                ui.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };
        if !ok {
            ui.set_last_error(ERROR_OLD_WIN_VERSION);
            return 0;
        }
    }
    if (dw_type_mask & VER_PRODUCT_TYPE) != 0 {
        let cond = ((dwl_condition_mask >> 21) & 0x7) as u8;
        let Some(ok) = compare_u32_with_cond(
            u32::from(EMULATED_OS_PRODUCT_WORKSTATION),
            u32::from(req_product),
            cond,
        ) else {
            ui.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if !ok {
            ui.set_last_error(ERROR_OLD_WIN_VERSION);
            return 0;
        }
    }

    ui.set_last_error(0);
    1
}

win64_abi_fn!(hle_verify_version_info_w(
    lp_version_information: *mut c_void,
    dw_type_mask: u32,
    dwl_condition_mask: u64,
) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        KERNEL32_DLL,
        "VerifyVersionInfoW",
        HleCallDisposition::Handled,
    );
    verify_version_info_common(ui, lp_version_information, dw_type_mask, dwl_condition_mask, true)
});

win64_abi_fn!(hle_verify_version_info_a(
    lp_version_information: *mut c_void,
    dw_type_mask: u32,
    dwl_condition_mask: u64,
) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        KERNEL32_DLL,
        "VerifyVersionInfoA",
        HleCallDisposition::Handled,
    );
    verify_version_info_common(
        ui,
        lp_version_information,
        dw_type_mask,
        dwl_condition_mask,
        false,
    )
});

win64_abi_fn!(hle_get_environment_strings_w() -> *mut u16 {
    default_os_ext().engine_ui.get_environment_strings_w()
});

win64_abi_fn!(hle_free_environment_strings_w(penv: *mut u16) -> i32 {
    default_os_ext().engine_ui.free_environment_strings_w(penv)
});

win64_abi_fn!(hle_get_time_zone_information(lp_time_zone_information: *mut c_void) -> u32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "GetTimeZoneInformation",
        HleCallDisposition::Handled,
    );
    fill_time_zone_info_common(&ctx.engine_ui, lp_time_zone_information, false)
});

win64_abi_fn!(hle_get_dynamic_time_zone_information(p_time_zone_information: *mut c_void) -> u32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "GetDynamicTimeZoneInformation",
        HleCallDisposition::Handled,
    );
    fill_time_zone_info_common(&ctx.engine_ui, p_time_zone_information, true)
});

win64_abi_fn!(hle_get_time_zone_information_for_year(
    _w_year: u16,
    pdtzi: *const c_void,
    ptzi: *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        KERNEL32_DLL,
        "GetTimeZoneInformationForYear",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(ptzi) {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !pdtzi.is_null() {
        if !is_valid_guest_ptr(pdtzi) {
            ui.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `DYNAMIC_TIME_ZONE_INFORMATION` begins with 172-byte `TIME_ZONE_INFORMATION`.
        unsafe { std::ptr::copy_nonoverlapping(pdtzi.cast::<u8>(), ptzi.cast::<u8>(), 172) };
        ui.set_last_error(0);
        return 1;
    }
    i32::from(fill_time_zone_info_common(ui, ptzi, false) != TIME_ZONE_ID_INVALID)
});

win64_abi_fn!(hle_global_memory_status_ex(lp_buffer: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        KERNEL32_DLL,
        "GlobalMemoryStatusEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_buffer) {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let base = lp_buffer.cast::<u8>();
    let dw_len = unsafe { std::ptr::read_unaligned(base.cast::<u32>()) };
    if dw_len != 64 {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        std::ptr::write_unaligned(base.add(4).cast::<u32>(), 25); // 25% load
        std::ptr::write_unaligned(base.add(8).cast::<u64>(), TOTAL_PHYS_RAM_BYTES);
        std::ptr::write_unaligned(base.add(16).cast::<u64>(), AVAIL_PHYS_RAM_BYTES);
        std::ptr::write_unaligned(base.add(24).cast::<u64>(), TOTAL_PAGE_FILE_BYTES);
        std::ptr::write_unaligned(base.add(32).cast::<u64>(), AVAIL_PAGE_FILE_BYTES);
        std::ptr::write_unaligned(base.add(40).cast::<u64>(), TOTAL_VIRTUAL_BYTES);
        std::ptr::write_unaligned(base.add(48).cast::<u64>(), AVAIL_VIRTUAL_BYTES);
        std::ptr::write_unaligned(base.add(56).cast::<u64>(), 0);
    }
    ui.set_last_error(0);
    1
});

win64_abi_fn!(hle_get_system_directory_a(lp_buffer: *mut u8, u_size: u32) -> u32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "GetSystemDirectoryA",
        HleCallDisposition::Handled,
    );
    get_system_directory_common(&ctx.engine_ui, lp_buffer.cast::<c_void>(), u_size, false)
});

win64_abi_fn!(hle_get_system_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    let ctx = default_os_ext();
    ctx.engine_ui.record_call(
        KERNEL32_DLL,
        "GetSystemDirectoryW",
        HleCallDisposition::Handled,
    );
    get_system_directory_common(&ctx.engine_ui, lp_buffer.cast::<c_void>(), u_size, true)
});

win64_abi_fn!(hle_get_thread_group_affinity(
    h_thread: *mut c_void,
    group_affinity: *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(
        KERNEL32_DLL,
        "GetThreadGroupAffinity",
        HleCallDisposition::Handled,
    );
    if h_thread.is_null() {
        ui.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(group_affinity) {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mask = GuestSystemInfo::host_default().active_processor_mask;
    let base = group_affinity.cast::<u8>();
    unsafe {
        std::ptr::write_bytes(base, 0, 16);
        std::ptr::write_unaligned(base.cast::<u64>(), mask);
    }
    ui.set_last_error(0);
    1
});

win64_abi_fn!(hle_virtual_unlock(lp_address: *mut c_void, dw_size: usize) -> i32 {
    let ctx = default_os_ext();
    let ui = &ctx.engine_ui;
    ui.record_call(KERNEL32_DLL, "VirtualUnlock", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_address) || dw_size == 0 {
        ui.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ui.set_last_error(0);
    1
});

// ---- Win64 ABI Exports: oleaut32.dll ----

win64_abi_fn!(hle_sys_alloc_string(psz: *const u16) -> *mut u16 {
    let ctx = default_os_ext();
    unsafe { ctx.engine_ui.sys_alloc_string(&ctx.com, psz) }
});

win64_abi_fn!(hle_sys_free_string(bstr_string: *mut u16) -> () {
    let ctx = default_os_ext();
    ctx.engine_ui.sys_free_string(&ctx.com, bstr_string);
});

win64_abi_fn!(hle_sys_string_len(pbstr: *const u16) -> u32 {
    default_os_ext().engine_ui.sys_string_len(pbstr)
});

win64_abi_fn!(hle_var_bstr_cat(
    bstr_left: *const u16,
    bstr_right: *const u16,
    pbstr_result: *mut *mut u16,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.engine_ui
            .var_bstr_cat(&ctx.com, bstr_left, bstr_right, pbstr_result)
    }
});

win64_abi_fn!(hle_var_bstr_cmp(
    bstr_left: *const u16,
    bstr_right: *const u16,
    lcid: u32,
    dw_flags: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .engine_ui
            .var_bstr_cmp(bstr_left, bstr_right, lcid, dw_flags)
    }
});

win64_abi_fn!(hle_variant_init(pvarg: *mut c_void) -> () {
    let ctx = default_os_ext();
    unsafe { ctx.engine_ui.variant_init(pvarg) };
});

win64_abi_fn!(hle_variant_clear(pvarg: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    unsafe { ctx.engine_ui.variant_clear(&ctx.com, pvarg) }
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (COMDLG32_DLL, "GetOpenFileNameA") => hle_get_open_file_name_a as *const () as usize,
        (COMDLG32_DLL, "GetSaveFileNameA") => hle_get_save_file_name_a as *const () as usize,
        (UIA_DLL, "UiaHostProviderFromHwnd") => {
            hle_uia_host_provider_from_hwnd as *const () as usize
        }
        (UIA_DLL, "UiaLookupId") => hle_uia_lookup_id as *const () as usize,
        (UIA_DLL, "UiaRaiseAutomationEvent") => {
            hle_uia_raise_automation_event as *const () as usize
        }
        (UIA_DLL, "UiaRaiseAutomationPropertyChangedEvent") => {
            hle_uia_raise_automation_property_changed_event as *const () as usize
        }
        (UIA_DLL, "UiaReturnRawElementProvider") => {
            hle_uia_return_raw_element_provider as *const () as usize
        }
        (UIA_DLL, "UiaGetReservedMixedAttributeValue") => {
            hle_uia_get_reserved_mixed_attribute_value as *const () as usize
        }
        (UIA_DLL, "UiaGetReservedNotSupportedValue") => {
            hle_uia_get_reserved_not_supported_value as *const () as usize
        }
        (USER32_DLL, "MonitorFromWindow") => hle_monitor_from_window as *const () as usize,
        (USER32_DLL, "GetMonitorInfoW") => hle_get_monitor_info_w as *const () as usize,
        (USER32_DLL, "GetMonitorInfoA") => hle_get_monitor_info_a as *const () as usize,
        (USER32_DLL, "EnumDisplayMonitors") => hle_enum_display_monitors as *const () as usize,
        (USER32_DLL, "GetForegroundWindow") => hle_get_foreground_window as *const () as usize,
        (USER32_DLL, "MsgWaitForMultipleObjects") => {
            hle_msg_wait_for_multiple_objects as *const () as usize
        }
        (USER32_DLL, "SetTimer") => hle_set_timer as *const () as usize,
        (USER32_DLL, "KillTimer") => hle_kill_timer as *const () as usize,
        (USER32_DLL, "RegisterRawInputDevices") => {
            hle_register_raw_input_devices as *const () as usize
        }
        (USER32_DLL, "GetRawInputData") => hle_get_raw_input_data as *const () as usize,
        (USER32_DLL, "ClientToScreen") => hle_client_to_screen as *const () as usize,
        (USER32_DLL, "GetWindow") => hle_get_window as *const () as usize,
        (USER32_DLL, "SetCapture") => hle_set_capture as *const () as usize,
        (USER32_DLL, "ReleaseCapture") => hle_release_capture as *const () as usize,
        (USER32_DLL, "SetCursorPos") => hle_set_cursor_pos as *const () as usize,
        (USER32_DLL, "WaitForInputIdle") => hle_wait_for_input_idle as *const () as usize,
        (USER32_DLL, "FillRect") => hle_fill_rect as *const () as usize,
        (SHCORE_DLL, "GetDpiForMonitor") => hle_get_dpi_for_monitor as *const () as usize,
        (SHCORE_DLL, "GetProcessDpiAwareness") => {
            hle_get_process_dpi_awareness as *const () as usize
        }
        (SHCORE_DLL, "SetProcessDpiAwareness") => {
            hle_set_process_dpi_awareness as *const () as usize
        }
        (DWMAPI_DLL, "DwmGetWindowAttribute") => hle_dwm_get_window_attribute as *const () as usize,
        (DWMAPI_DLL, "DwmSetWindowAttribute") => hle_dwm_set_window_attribute as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetModuleHandleExW") => {
            hle_get_module_handle_ex_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetModuleHandleExA") => {
            hle_get_module_handle_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateEventExA") => {
            hle_create_event_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VerifyVersionInfoW") => {
            hle_verify_version_info_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VerifyVersionInfoA") => {
            hle_verify_version_info_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VerSetConditionMask") => {
            hle_ver_set_condition_mask as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetEnvironmentStringsW") => {
            hle_get_environment_strings_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FreeEnvironmentStringsW") => {
            hle_free_environment_strings_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTimeZoneInformation") => {
            hle_get_time_zone_information as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDynamicTimeZoneInformation") => {
            hle_get_dynamic_time_zone_information as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTimeZoneInformationForYear") => {
            hle_get_time_zone_information_for_year as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GlobalMemoryStatusEx") => {
            hle_global_memory_status_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetSystemDirectoryA") => {
            hle_get_system_directory_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetSystemDirectoryW") => {
            hle_get_system_directory_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetThreadGroupAffinity") => {
            hle_get_thread_group_affinity as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VirtualUnlock") => {
            hle_virtual_unlock as *const () as usize
        }
        (OLEAUT32_DLL, "SysAllocString") => hle_sys_alloc_string as *const () as usize,
        (OLEAUT32_DLL, "SysFreeString") => hle_sys_free_string as *const () as usize,
        (OLEAUT32_DLL, "SysStringLen") => hle_sys_string_len as *const () as usize,
        (OLEAUT32_DLL, "VarBstrCat" | "#313") => hle_var_bstr_cat as *const () as usize,
        (OLEAUT32_DLL, "VarBstrCmp" | "#314") => hle_var_bstr_cmp as *const () as usize,
        (OLEAUT32_DLL, "VariantInit") => hle_variant_init as *const () as usize,
        (OLEAUT32_DLL, "VariantClear") => hle_variant_clear as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::ole32::ComRuntimeState;
    use crate::win64_os_ext::{lookup_win64_os_export, E_NOTIMPL, S_OK};
    use al_loader::ImportSymbol;
    use std::sync::atomic::AtomicUsize;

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

    #[test]
    fn resolver_and_export_lookup_cover_all_top20_engine_symbols() {
        let catalog: &[(&str, &[(&str, ImportResolution)])] = &[
            (
                "comdlg32.dll",
                &[
                    ("GetOpenFileNameA", ImportResolution::HleImplemented),
                    ("GetSaveFileNameA", ImportResolution::HleImplemented),
                ],
            ),
            (
                "uiautomationcore.dll",
                &[
                    ("UiaHostProviderFromHwnd", ImportResolution::HleStubbed),
                    ("UiaLookupId", ImportResolution::HleStubbed),
                    ("UiaRaiseAutomationEvent", ImportResolution::HleStubbed),
                    (
                        "UiaRaiseAutomationPropertyChangedEvent",
                        ImportResolution::HleStubbed,
                    ),
                    ("UiaReturnRawElementProvider", ImportResolution::HleStubbed),
                    (
                        "UiaGetReservedMixedAttributeValue",
                        ImportResolution::HleStubbed,
                    ),
                    (
                        "UiaGetReservedNotSupportedValue",
                        ImportResolution::HleStubbed,
                    ),
                ],
            ),
            (
                "user32.dll",
                &[
                    ("MonitorFromWindow", ImportResolution::HleImplemented),
                    ("GetMonitorInfoW", ImportResolution::HleImplemented),
                    ("GetMonitorInfoA", ImportResolution::HleImplemented),
                    ("EnumDisplayMonitors", ImportResolution::HleImplemented),
                    ("GetForegroundWindow", ImportResolution::HleImplemented),
                    (
                        "MsgWaitForMultipleObjects",
                        ImportResolution::HleImplemented,
                    ),
                    ("SetTimer", ImportResolution::HleImplemented),
                    ("KillTimer", ImportResolution::HleImplemented),
                    ("RegisterRawInputDevices", ImportResolution::HleImplemented),
                    ("GetRawInputData", ImportResolution::HleImplemented),
                    ("ClientToScreen", ImportResolution::HleImplemented),
                    ("GetWindow", ImportResolution::HleImplemented),
                    ("SetCapture", ImportResolution::HleImplemented),
                    ("ReleaseCapture", ImportResolution::HleImplemented),
                    ("SetCursorPos", ImportResolution::HleImplemented),
                    ("WaitForInputIdle", ImportResolution::HleStubbed),
                    ("FillRect", ImportResolution::HleImplemented),
                ],
            ),
            (
                "shcore.dll",
                &[
                    ("GetDpiForMonitor", ImportResolution::HleImplemented),
                    ("GetProcessDpiAwareness", ImportResolution::HleImplemented),
                    ("SetProcessDpiAwareness", ImportResolution::HleImplemented),
                ],
            ),
            (
                "dwmapi.dll",
                &[
                    ("DwmGetWindowAttribute", ImportResolution::HleImplemented),
                    ("DwmSetWindowAttribute", ImportResolution::HleImplemented),
                ],
            ),
            (
                "kernel32.dll",
                &[
                    ("GetModuleHandleExW", ImportResolution::HleImplemented),
                    ("GetModuleHandleExA", ImportResolution::HleImplemented),
                    ("CreateEventExA", ImportResolution::HleImplemented),
                    ("VerifyVersionInfoW", ImportResolution::HleImplemented),
                    ("VerSetConditionMask", ImportResolution::HleImplemented),
                    ("GetEnvironmentStringsW", ImportResolution::HleImplemented),
                    ("FreeEnvironmentStringsW", ImportResolution::HleImplemented),
                    ("GetTimeZoneInformation", ImportResolution::HleImplemented),
                    (
                        "GetDynamicTimeZoneInformation",
                        ImportResolution::HleImplemented,
                    ),
                    ("GlobalMemoryStatusEx", ImportResolution::HleImplemented),
                    ("GetSystemDirectoryA", ImportResolution::HleImplemented),
                    ("GetSystemDirectoryW", ImportResolution::HleImplemented),
                    ("GetThreadGroupAffinity", ImportResolution::HleImplemented),
                    ("VirtualUnlock", ImportResolution::HleImplemented),
                ],
            ),
            (
                "oleaut32.dll",
                &[
                    ("SysAllocString", ImportResolution::HleImplemented),
                    ("SysFreeString", ImportResolution::HleImplemented),
                    ("SysStringLen", ImportResolution::HleImplemented),
                    ("VariantInit", ImportResolution::HleImplemented),
                    ("VariantClear", ImportResolution::HleImplemented),
                ],
            ),
        ];

        for &(dll, syms) in catalog {
            for &(sym, expected) in syms {
                let actual = classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                );
                assert_eq!(actual, expected, "resolver mismatch for {dll}!{sym}");
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing win64_os_ext export for {dll}!{sym}"
                );
            }
        }

        // Unknown symbols in comdlg32/uiautomationcore stay Unsupported (no silent masking).
        assert_eq!(
            classify_import(
                "comdlg32.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "NonExistentDialogApi".to_owned(),
                }
            ),
            ImportResolution::Unsupported
        );
        assert_eq!(
            classify_import(
                "uiautomationcore.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "NonExistentUiaApi".to_owned(),
                }
            ),
            ImportResolution::Unsupported
        );
    }

    #[test]
    fn bstr_alloc_len_free_and_variant_lifecycle_zero_leaks() {
        let ui = EngineUiSysState::new();
        let com = ComRuntimeState::new();

        let src = wide_z("AnotherLayer BSTR");
        let bstr = unsafe { ui.sys_alloc_string(&com, src.as_ptr()) };
        assert!(!bstr.is_null());
        assert_eq!(ui.active_bstr_count(), 1);
        assert_eq!(com.active_alloc_count(), 1);
        assert_eq!(ui.sys_string_len(bstr), 17);

        // Verify Win32 BSTR 4-byte byte-length prefix immediately preceding the pointer.
        let prefix_bytes = unsafe {
            let p = bstr.cast::<u8>().sub(4);
            u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
        };
        assert_eq!(prefix_bytes, 34);
        let read_back = unsafe { std::slice::from_raw_parts(bstr, 18) };
        assert_eq!(read_back, src.as_slice());

        // VariantInit sets vt = VT_EMPTY, VariantClear frees VT_BSTR safely.
        let mut variant = [0xAAu8; 24];
        unsafe {
            ui.variant_init(variant.as_mut_ptr().cast::<c_void>());
        }
        assert_eq!(u16::from_le_bytes([variant[0], variant[1]]), VT_EMPTY);
        variant[0..2].copy_from_slice(&VT_BSTR.to_le_bytes());
        variant[8..16].copy_from_slice(&(bstr as usize as u64).to_le_bytes());
        let hr = unsafe { ui.variant_clear(&com, variant.as_mut_ptr().cast::<c_void>()) };
        assert_eq!(hr, S_OK);
        assert_eq!(u16::from_le_bytes([variant[0], variant[1]]), VT_EMPTY);
        assert_eq!(ui.active_bstr_count(), 0);
        assert_eq!(com.active_alloc_count(), 0);

        // Null and empty BSTR edge cases plus Win64 ABI entrypoints.
        assert!(unsafe { ui.sys_alloc_string(&com, std::ptr::null()) }.is_null());
        assert_eq!(ui.sys_string_len(std::ptr::null()), 0);
        ui.sys_free_string(&com, std::ptr::null_mut());

        let abi_alloc: abi_fn!(fn(*const u16) -> *mut u16) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SysAllocString").unwrap() as usize,
            )
        };
        let abi_len: abi_fn!(fn(*const u16) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SysStringLen").unwrap() as usize,
            )
        };
        let abi_free: abi_fn!(fn(*mut u16)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SysFreeString").unwrap() as usize,
            )
        };
        let abi_vinit: abi_fn!(fn(*mut c_void)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "VariantInit").unwrap() as usize,
            )
        };
        let abi_vclear: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "VariantClear").unwrap() as usize,
            )
        };

        let base_bstrs = default_os_ext().engine_ui.active_bstr_count();
        let empty = wide_z("");
        let abi_bstr = unsafe { abi_alloc(empty.as_ptr()) };
        assert!(!abi_bstr.is_null());
        assert_eq!(unsafe { abi_len(abi_bstr) }, 0);
        unsafe { abi_free(abi_bstr) };
        assert_eq!(default_os_ext().engine_ui.active_bstr_count(), base_bstrs);

        let mut v_abi = [0x55u8; 24];
        unsafe {
            abi_vinit(v_abi.as_mut_ptr().cast::<c_void>());
            assert_eq!(u16::from_le_bytes([v_abi[0], v_abi[1]]), 0);
            assert_eq!(abi_vclear(v_abi.as_mut_ptr().cast::<c_void>()), S_OK);
            assert_eq!(abi_vclear(std::ptr::null_mut()), E_INVALIDARG);
        }
    }

    #[test]
    fn global_memory_status_ex_and_version_info_and_sysinfo_apis() {
        let mem_fn: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GlobalMemoryStatusEx").unwrap() as usize,
            )
        };
        let mut mem = [0u8; 64];
        // Unset dwLength must fail cleanly.
        assert_eq!(unsafe { mem_fn(mem.as_mut_ptr().cast::<c_void>()) }, 0);
        mem[0..4].copy_from_slice(&64u32.to_le_bytes());
        assert_eq!(unsafe { mem_fn(mem.as_mut_ptr().cast::<c_void>()) }, 1);
        let load = u32::from_le_bytes(mem[4..8].try_into().unwrap());
        let total_phys = u64::from_le_bytes(mem[8..16].try_into().unwrap());
        let avail_phys = u64::from_le_bytes(mem[16..24].try_into().unwrap());
        let total_virt = u64::from_le_bytes(mem[40..48].try_into().unwrap());
        assert!(load > 0 && load < 100);
        assert_eq!(total_phys, TOTAL_PHYS_RAM_BYTES);
        assert_eq!(avail_phys, AVAIL_PHYS_RAM_BYTES);
        assert!(avail_phys <= total_phys);
        assert_eq!(total_virt, TOTAL_VIRTUAL_BYTES);

        // VerifyVersionInfoW + VerSetConditionMask (Windows 8.1 check passes, Windows 11 check fails).
        let ver_mask_fn: abi_fn!(fn(u64, u32, u8) -> u64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "VerSetConditionMask").unwrap() as usize,
            )
        };
        let ver_info_fn: abi_fn!(fn(*mut c_void, u32, u64) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "VerifyVersionInfoW").unwrap() as usize,
            )
        };
        let mut mask = 0u64;
        mask = unsafe { ver_mask_fn(mask, VER_MAJORVERSION, VER_GREATER_EQUAL) };
        mask = unsafe { ver_mask_fn(mask, VER_MINORVERSION, VER_GREATER_EQUAL) };
        mask = unsafe { ver_mask_fn(mask, VER_SERVICEPACKMAJOR, VER_GREATER_EQUAL) };

        let mut osvi = [0u8; 284];
        osvi[0..4].copy_from_slice(&284u32.to_le_bytes());
        osvi[4..8].copy_from_slice(&6u32.to_le_bytes()); // Win 8.1: 6.3
        osvi[8..12].copy_from_slice(&3u32.to_le_bytes());
        let flags = VER_MAJORVERSION | VER_MINORVERSION | VER_SERVICEPACKMAJOR;
        assert_eq!(
            unsafe { ver_info_fn(osvi.as_mut_ptr().cast::<c_void>(), flags, mask) },
            1
        );
        // Require major >= 11 -> must return 0.
        osvi[4..8].copy_from_slice(&11u32.to_le_bytes());
        osvi[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            unsafe { ver_info_fn(osvi.as_mut_ptr().cast::<c_void>(), flags, mask) },
            0
        );

        // GetSystemDirectoryA / W
        let sysdir_a: abi_fn!(fn(*mut u8, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetSystemDirectoryA").unwrap() as usize,
            )
        };
        let sysdir_w: abi_fn!(fn(*mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetSystemDirectoryW").unwrap() as usize,
            )
        };
        assert_eq!(unsafe { sysdir_a(std::ptr::null_mut(), 0) }, 20);
        let mut buf_a = [0u8; 64];
        let len_a = unsafe { sysdir_a(buf_a.as_mut_ptr(), 64) };
        assert_eq!(len_a, 19);
        assert_eq!(&buf_a[..19], b"C:\\Windows\\System32");
        let mut buf_w = [0u16; 64];
        let len_w = unsafe { sysdir_w(buf_w.as_mut_ptr(), 64) };
        assert_eq!(len_w, 19);
        assert_eq!(
            String::from_utf16_lossy(&buf_w[..19]),
            "C:\\Windows\\System32"
        );

        // GetThreadGroupAffinity + VirtualUnlock + GetModuleHandleExA/W
        let tga: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetThreadGroupAffinity").unwrap() as usize,
            )
        };
        let mut affinity = [0u8; 16];
        assert_eq!(
            unsafe { tga((!1usize) as *mut c_void, affinity.as_mut_ptr().cast()) },
            1
        );
        assert_ne!(u64::from_le_bytes(affinity[0..8].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(affinity[8..10].try_into().unwrap()), 0);

        let vunlock: abi_fn!(fn(*mut c_void, usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "VirtualUnlock").unwrap() as usize,
            )
        };
        assert_eq!(unsafe { vunlock(buf_a.as_mut_ptr().cast(), 64) }, 1);
        assert_eq!(unsafe { vunlock(std::ptr::null_mut(), 64) }, 0);

        let gmh_w: abi_fn!(fn(u32, *const u16, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetModuleHandleExW").unwrap() as usize,
            )
        };
        let gmh_a: abi_fn!(fn(u32, *const u8, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetModuleHandleExA").unwrap() as usize,
            )
        };
        let mut hmod: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { gmh_w(0, std::ptr::null(), &mut hmod) }, 1);
        assert!(!hmod.is_null());
        assert_eq!(
            unsafe {
                gmh_a(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                    buf_a.as_ptr(),
                    &mut hmod,
                )
            },
            1
        );
        assert!(!hmod.is_null());
    }

    #[test]
    fn raw_input_registration_validates_the_whole_batch_before_commit() {
        let ui = EngineUiSysState::new();
        let windows = Arc::new(WindowRuntime::new());
        let target = windows
            .create_window_ex(true, Default::default(), &ui.active_recorder())
            .unwrap();
        ui.attach_windows(Arc::clone(&windows));
        let mouse = |flags, hwnd_target| RawInputReg {
            page: 1,
            usage: 2,
            flags,
            hwnd_target,
        };
        let keyboard = RawInputReg {
            usage: 6,
            ..mouse(0, 0)
        };
        let chosen = mouse(RIDEV_NOLEGACY | RIDEV_CAPTUREMOUSE, target);
        assert!(ui.register_raw_devices(&[keyboard, mouse(0, 0), chosen]));
        for invalid in [
            mouse(RIDEV_REMOVE, target),
            mouse(RIDEV_REMOVE | RIDEV_NOLEGACY, 0),
            mouse(0x10, 0),
            mouse(0x20, 0),
            mouse(RIDEV_CAPTUREMOUSE, 0),
            mouse(RIDEV_INPUTSINK, 0),
            mouse(RIDEV_EXINPUTSINK, 0),
            mouse(RIDEV_INPUTSINK | RIDEV_EXINPUTSINK, target),
            mouse(0x8000, 0),
            mouse(0, target + 1),
        ] {
            assert!(!ui.register_raw_devices(&[mouse(RIDEV_REMOVE, 0), invalid]));
            let devices = ui.raw_input_devices.lock().unwrap();
            assert_eq!(devices[&(1, 2)], chosen);
            assert_eq!(devices[&(1, 6)], keyboard);
        }
        for flags in [RIDEV_INPUTSINK, RIDEV_EXINPUTSINK, RIDEV_DEVNOTIFY] {
            assert!(ui.register_raw_devices(&[mouse(flags, target)]));
        }
        assert!(windows.destroy_window(target, &ui.active_recorder()));
        assert!(!ui.register_raw_devices(&[mouse(0, target)]));
        assert!(ui.register_raw_devices(&[mouse(RIDEV_REMOVE, 0)]));
        assert_eq!(ui.registered_raw_input_count(), 1);
        assert!(ui.register_raw_devices(&[mouse(0, 0)]));
        ui.detach_runtime_hooks();
        ui.attach_windows(Arc::new(WindowRuntime::new()));
        assert_eq!(ui.registered_raw_input_count(), 0);
    }

    #[test]
    fn raw_input_data_retries_preserve_guards_and_reject_stale_handles() {
        let ui = EngineUiSysState::new();
        ui.push_raw_input_packet(7, vec![0x21; 48]);
        let mut size = 0;
        let mut out = [u64::MAX; 8];
        let null = std::ptr::null_mut();
        // SAFETY: size points to a UINT. data points at six writable words plus a guard.
        unsafe {
            for (command, len) in [(RID_HEADER, 24), (RID_INPUT, 48), (RID_INPUT, 48)] {
                assert_eq!(ui.raw_input_data(7, command, null, &mut size, 24), 0);
                assert_eq!(size, len);
                out.fill(u64::MAX);
                let data = out[1..].as_mut_ptr().cast();
                size -= 1;
                assert_eq!(ui.raw_input_data(7, command, data, &mut size, 24), u32::MAX);
                assert_eq!(ui.last_error(), ERROR_INSUFFICIENT_BUFFER);
                assert_eq!(size, len);
                assert_eq!(out, [u64::MAX; 8]);
                assert_eq!(ui.raw_input_data(7, command, data, &mut size, 24), len);
                assert_eq!(size, len);
                assert_eq!(ui.last_error(), 0);
                let mut expected = [u64::MAX; 8];
                expected[1..=len as usize / 8].fill(0x2121_2121_2121_2121);
                assert_eq!(out, expected);
            }
            for (command, header) in [(0, 24), (RID_INPUT, 16)] {
                assert_eq!(
                    ui.raw_input_data(7, command, null, &mut size, header),
                    u32::MAX
                );
                assert_eq!(ui.last_error(), ERROR_INVALID_PARAMETER);
            }
            ui.attach_windows(Arc::new(WindowRuntime::new()));
            for handle in [0, 7, 9] {
                assert_eq!(
                    ui.raw_input_data(handle, RID_INPUT, null, &mut size, 24),
                    u32::MAX
                );
                assert_eq!(ui.last_error(), ERROR_INVALID_HANDLE);
            }
        }
    }

    #[test]
    fn monitor_info_enum_dpi_dwm_and_user32_window_helpers() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = entry315_ui_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mon_from_win: abi_fn!(fn(*mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MonitorFromWindow").unwrap() as usize,
            )
        };
        let mon_info_w: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMonitorInfoW").unwrap() as usize,
            )
        };
        let mon_info_a: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetMonitorInfoA").unwrap() as usize,
            )
        };
        let enum_mon: abi_fn!(fn(*mut c_void, *const [i32; 4], *const c_void, isize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EnumDisplayMonitors").unwrap() as usize,
            )
        };

        assert!(unsafe { mon_from_win(std::ptr::null_mut(), MONITOR_DEFAULTTONULL) }.is_null());
        let hmon = unsafe { mon_from_win(std::ptr::null_mut(), MONITOR_DEFAULTTOPRIMARY) };
        assert_eq!(hmon as usize, PRIMARY_HMONITOR);

        let mut mi_w = [0u8; 104];
        mi_w[0..4].copy_from_slice(&104u32.to_le_bytes());
        assert_eq!(
            unsafe { mon_info_w(hmon, mi_w.as_mut_ptr().cast::<c_void>()) },
            1
        );
        assert_eq!(i32::from_le_bytes(mi_w[12..16].try_into().unwrap()), 1920);
        assert_eq!(i32::from_le_bytes(mi_w[16..20].try_into().unwrap()), 1080);
        assert_eq!(
            u32::from_le_bytes(mi_w[36..40].try_into().unwrap()),
            MONITORINFOF_PRIMARY
        );
        let dev_units: Vec<u16> = mi_w[40..66]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        assert_eq!(String::from_utf16_lossy(&dev_units), "\\\\.\\DISPLAY1");

        let mut mi_a = [0u8; 72];
        mi_a[0..4].copy_from_slice(&72u32.to_le_bytes());
        assert_eq!(
            unsafe { mon_info_a(hmon, mi_a.as_mut_ptr().cast::<c_void>()) },
            1
        );
        assert_eq!(i32::from_le_bytes(mi_a[28..32].try_into().unwrap()), 1920);
        assert_eq!(&mi_a[40..52], b"\\\\.\\DISPLAY1");
        // Invalid cbSize must fail.
        mi_a[0..4].copy_from_slice(&12u32.to_le_bytes());
        assert_eq!(
            unsafe { mon_info_a(hmon, mi_a.as_mut_ptr().cast::<c_void>()) },
            0
        );

        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn enum_cb(
            hm: *mut c_void,
            _hdc: *mut c_void,
            rect: *mut [i32; 4],
            data: isize,
        ) -> i32 {
            assert_eq!(hm as usize, PRIMARY_HMONITOR);
            let r = unsafe { *rect };
            assert_eq!(r, [0, 0, 1920, 1080]);
            let ctr = unsafe { &*(data as *const AtomicUsize) };
            ctr.fetch_add(1, Ordering::Relaxed);
            1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn enum_cb(
            hm: *mut c_void,
            _hdc: *mut c_void,
            rect: *mut [i32; 4],
            data: isize,
        ) -> i32 {
            assert_eq!(hm as usize, PRIMARY_HMONITOR);
            let r = unsafe { *rect };
            assert_eq!(r, [0, 0, 1920, 1080]);
            let ctr = unsafe { &*(data as *const AtomicUsize) };
            ctr.fetch_add(1, Ordering::Relaxed);
            1
        }

        let hits = AtomicUsize::new(0);
        assert_eq!(
            unsafe {
                enum_mon(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    enum_cb as *const c_void,
                    (&raw const hits) as isize,
                )
            },
            1
        );
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        // GetDpiForMonitor + SetProcessDpiAwareness
        let dpi_fn: abi_fn!(fn(*mut c_void, i32, *mut u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shcore.dll", "GetDpiForMonitor").unwrap() as usize,
            )
        };
        let aware_fn: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shcore.dll", "SetProcessDpiAwareness").unwrap() as usize,
            )
        };
        let (mut dx, mut dy) = (0u32, 0u32);
        assert_eq!(unsafe { dpi_fn(hmon, 0, &mut dx, &mut dy) }, S_OK);
        assert_eq!((dx, dy), (96, 96));
        assert_eq!(unsafe { dpi_fn(hmon, 99, &mut dx, &mut dy) }, E_INVALIDARG);
        assert_eq!(unsafe { aware_fn(2) }, S_OK);
        assert_eq!(unsafe { aware_fn(7) }, E_INVALIDARG);
        default_os_ext().engine_ui.reset_dpi_awareness();

        // DwmSetWindowAttribute / DwmGetWindowAttribute roundtrip
        let dwm_set: abi_fn!(fn(*mut c_void, u32, *const c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dwmapi.dll", "DwmSetWindowAttribute").unwrap() as usize,
            )
        };
        let dwm_get: abi_fn!(fn(*mut c_void, u32, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dwmapi.dll", "DwmGetWindowAttribute").unwrap() as usize,
            )
        };
        let fake_hwnd = 0x0001_0042usize as *mut c_void;
        let dark: u32 = 1;
        let mut dark_out: u32 = 0;
        assert_eq!(
            unsafe {
                dwm_set(
                    fake_hwnd,
                    DWMWA_USE_IMMERSIVE_DARK_MODE,
                    (&raw const dark).cast::<c_void>(),
                    4,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                dwm_get(
                    fake_hwnd,
                    DWMWA_USE_IMMERSIVE_DARK_MODE,
                    (&raw mut dark_out).cast::<c_void>(),
                    4,
                )
            },
            S_OK
        );
        assert_eq!(dark_out, 1);

        // RawInput, ClientToScreen, GetWindow, SetCapture/ReleaseCapture, SetCursorPos, WaitForInputIdle, FillRect
        let reg_raw: abi_fn!(fn(*const c_void, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RegisterRawInputDevices").unwrap() as usize,
            )
        };
        let get_raw: abi_fn!(fn(*mut c_void, u32, *mut c_void, *mut u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetRawInputData").unwrap() as usize,
            )
        };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
        let rid = [0x0002_0001_u64, fake_hwnd as u64]; // Generic Desktop, Mouse, flags 0
        assert_eq!(unsafe { reg_raw(rid.as_ptr().cast(), 1, 16) }, 1);
        assert_eq!(unsafe { reg_raw(rid.as_ptr().cast(), 1, 8) }, 0);

        default_os_ext()
            .engine_ui
            .push_raw_input_packet(0xBEEF, vec![0x11; 48]);
        let mut cb = 0u32;
        assert_eq!(
            unsafe {
                get_raw(
                    0xBEEFusize as *mut c_void,
                    RID_INPUT,
                    std::ptr::null_mut(),
                    &mut cb,
                    24,
                )
            },
            0
        );
        assert_eq!(cb, 48);
        let mut raw_buf = [0u32; 12];
        assert_eq!(
            unsafe {
                get_raw(
                    0xBEEFusize as *mut c_void,
                    RID_INPUT,
                    raw_buf.as_mut_ptr().cast(),
                    &mut cb,
                    24,
                )
            },
            48
        );
        assert_eq!(raw_buf[0], 0x1111_1111);

        let cts: abi_fn!(fn(*mut c_void, *mut [i32; 2]) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "ClientToScreen").unwrap() as usize,
            )
        };
        let get_win: abi_fn!(fn(*mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "GetWindow").unwrap() as usize)
        };
        let set_cap: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "SetCapture").unwrap() as usize)
        };
        let rel_cap: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "ReleaseCapture").unwrap() as usize,
            )
        };
        let set_cur: abi_fn!(fn(i32, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetCursorPos").unwrap() as usize,
            )
        };
        let wait_idle: abi_fn!(fn(*mut c_void, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "WaitForInputIdle").unwrap() as usize,
            )
        };
        let fill_rect: abi_fn!(fn(*mut c_void, *const [i32; 4], *mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "FillRect").unwrap() as usize)
        };

        let mut pt = [100, 200];
        assert_eq!(unsafe { cts(fake_hwnd, &mut pt) }, 1);
        assert_eq!(pt, [100, 200]);
        assert!(unsafe { get_win(fake_hwnd, 2) }.is_null());
        assert_eq!(unsafe { get_win(fake_hwnd, 0) }, fake_hwnd);

        assert_eq!(unsafe { set_cap(fake_hwnd) }, std::ptr::null_mut());
        assert_eq!(unsafe { set_cap(std::ptr::null_mut()) }, fake_hwnd);
        assert_eq!(unsafe { rel_cap() }, 1);
        assert_eq!(unsafe { set_cur(640, 360) }, 1);
        assert_eq!(default_os_ext().engine_ui.cursor_pos(), (640, 360));
        assert_eq!(unsafe { wait_idle((!0usize) as *mut c_void, 100) }, 0);
        assert_eq!(unsafe { wait_idle(std::ptr::null_mut(), 100) }, WAIT_FAILED);
        let rc = [0, 0, 100, 100];
        assert_eq!(
            unsafe { fill_rect(1usize as *mut c_void, &rc, 5usize as *mut c_void) },
            1
        );
    }

    #[test]
    fn set_timer_kill_timer_and_msg_wait_and_create_event_ex_a() {
        let ui = EngineUiSysState::new();
        let h1 = ui.set_timer(0x1111usize as *mut c_void, 7, 16, std::ptr::null());
        assert_eq!(h1, 7);
        let h2 = ui.set_timer(std::ptr::null_mut(), 0, 1, std::ptr::null());
        assert_ne!(h2, 0);
        assert_eq!(ui.active_timer_count(), 2);
        assert_eq!(ui.kill_timer(0x1111usize as *mut c_void, 7), 1);
        assert_eq!(ui.kill_timer(0x1111usize as *mut c_void, 7), 0);
        assert_eq!(ui.kill_timer(std::ptr::null_mut(), h2), 1);
        assert_eq!(ui.active_timer_count(), 0);

        let set_timer_fn: abi_fn!(fn(*mut c_void, usize, u32, *const c_void) -> usize) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "SetTimer").unwrap() as usize)
        };
        let kill_timer_fn: abi_fn!(fn(*mut c_void, usize) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "KillTimer").unwrap() as usize)
        };
        let tid = unsafe { set_timer_fn(0x2222usize as *mut c_void, 99, 25, std::ptr::null()) };
        assert_eq!(tid, 99);
        assert_eq!(unsafe { kill_timer_fn(0x2222usize as *mut c_void, 99) }, 1);

        let create_ev_exa: abi_fn!(fn(*mut c_void, *const u8, u32, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CreateEventExA").unwrap() as usize,
            )
        };
        let msg_wait: abi_fn!(fn(u32, *const *mut c_void, i32, u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MsgWaitForMultipleObjects").unwrap() as usize,
            )
        };
        let ev_sig = unsafe {
            create_ev_exa(
                std::ptr::null_mut(),
                std::ptr::null(),
                CREATE_EVENT_MANUAL_RESET | CREATE_EVENT_INITIAL_SET,
                0x001F_0003,
            )
        };
        assert!(!ev_sig.is_null());
        assert!(
            unsafe { create_ev_exa(std::ptr::null_mut(), std::ptr::null(), 0x80, 0) }.is_null()
        );
        let handles = [ev_sig];
        assert_eq!(
            unsafe { msg_wait(1, handles.as_ptr(), 0, 5, 0x04FF) },
            WAIT_OBJECT_0
        );
        assert_eq!(
            unsafe { msg_wait(0, std::ptr::null(), 0, 0, 0x04FF) },
            WAIT_TIMEOUT
        );
    }

    #[test]
    fn get_and_free_environment_strings_w_and_timezone_and_stubs() {
        let ui = EngineUiSysState::new();
        let block = ui.get_environment_strings_w();
        assert!(!block.is_null());
        assert_eq!(ui.active_env_block_count(), 1);
        let mut units = Vec::new();
        let mut idx = 0usize;
        loop {
            let u = unsafe { *block.add(idx) };
            units.push(u);
            if u == 0 && idx > 0 && units[idx - 1] == 0 {
                break;
            }
            idx += 1;
            assert!(idx < 4096);
        }
        let joined = String::from_utf16_lossy(&units);
        assert!(joined.contains("SystemRoot=C:\\Windows"));
        assert_eq!(ui.free_environment_strings_w(block), 1);
        assert_eq!(ui.active_env_block_count(), 0);
        assert_eq!(ui.free_environment_strings_w(std::ptr::null_mut()), 0);

        // comdlg32 stubs
        let get_open: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("comdlg32.dll", "GetOpenFileNameA").unwrap() as usize,
            )
        };
        let get_save: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("comdlg32.dll", "GetSaveFileNameA").unwrap() as usize,
            )
        };
        let mut ofn = [0u8; 152];
        assert_eq!(unsafe { get_open(ofn.as_mut_ptr().cast()) }, 0);
        assert_eq!(unsafe { get_save(ofn.as_mut_ptr().cast()) }, 0);

        // uiautomationcore stubs
        let uia_host: abi_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uiautomationcore.dll", "UiaHostProviderFromHwnd").unwrap()
                    as usize,
            )
        };
        let uia_lookup: abi_fn!(fn(i32, *const Guid) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uiautomationcore.dll", "UiaLookupId").unwrap() as usize,
            )
        };
        let uia_ev: abi_fn!(fn(*mut c_void, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uiautomationcore.dll", "UiaRaiseAutomationEvent").unwrap()
                    as usize,
            )
        };
        let uia_prop: abi_fn!(fn(*mut c_void, i32, *const c_void, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export(
                    "uiautomationcore.dll",
                    "UiaRaiseAutomationPropertyChangedEvent",
                )
                .unwrap() as usize,
            )
        };
        let uia_ret: abi_fn!(fn(*mut c_void, usize, isize, *mut c_void) -> isize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uiautomationcore.dll", "UiaReturnRawElementProvider")
                    .unwrap() as usize,
            )
        };
        let uia_mixed: abi_fn!(fn(*mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uiautomationcore.dll", "UiaGetReservedMixedAttributeValue")
                    .unwrap() as usize,
            )
        };
        let uia_nosup: abi_fn!(fn(*mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uiautomationcore.dll", "UiaGetReservedNotSupportedValue")
                    .unwrap() as usize,
            )
        };
        let mut out_ptr = 1usize as *mut c_void;
        assert_eq!(
            unsafe { uia_host(0x1001usize as *mut c_void, &mut out_ptr) },
            E_NOTIMPL
        );
        assert!(out_ptr.is_null());
        assert_eq!(unsafe { uia_lookup(0, std::ptr::null()) }, 0);
        assert_eq!(unsafe { uia_ev(std::ptr::null_mut(), 1) }, S_OK);
        assert_eq!(
            unsafe { uia_prop(std::ptr::null_mut(), 1, std::ptr::null(), std::ptr::null()) },
            S_OK
        );
        assert_eq!(
            unsafe { uia_ret(0x1001usize as *mut c_void, 0, 0, std::ptr::null_mut()) },
            0
        );
        out_ptr = 1usize as *mut c_void;
        assert_eq!(unsafe { uia_mixed(&mut out_ptr) }, E_NOTIMPL);
        assert!(out_ptr.is_null());
        out_ptr = 1usize as *mut c_void;
        assert_eq!(unsafe { uia_nosup(&mut out_ptr) }, E_NOTIMPL);
        assert!(out_ptr.is_null());

        // GetTimeZoneInformation + GetDynamicTimeZoneInformation
        let tz_fn: abi_fn!(fn(*mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetTimeZoneInformation").unwrap() as usize,
            )
        };
        let dtz_fn: abi_fn!(fn(*mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetDynamicTimeZoneInformation").unwrap()
                    as usize,
            )
        };
        let mut tzi = [0xAAu8; 172];
        assert_eq!(
            unsafe { tz_fn(tzi.as_mut_ptr().cast()) },
            TIME_ZONE_ID_UNKNOWN
        );
        assert_eq!(i32::from_le_bytes(tzi[0..4].try_into().unwrap()), 0);
        let std_name: Vec<u16> = tzi[4..12]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        assert_eq!(String::from_utf16_lossy(&std_name), "UTC");

        let mut dtzi = [0xBBu8; 432];
        assert_eq!(
            unsafe { dtz_fn(dtzi.as_mut_ptr().cast()) },
            TIME_ZONE_ID_UNKNOWN
        );
        let key_name: Vec<u16> = dtzi[172..180]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        assert_eq!(String::from_utf16_lossy(&key_name), "UTC");
        assert_eq!(dtzi[428], 1);
        assert_eq!(unsafe { tz_fn(std::ptr::null_mut()) }, TIME_ZONE_ID_INVALID);
    }

    fn entry315_ui_test_lock() -> &'static Mutex<()> {
        static LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    #[test]
    fn entry315_client_to_screen_cursor_clip_focus_clipboard_and_wgl_forwarding() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = entry315_ui_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        use crate::win64_os_ext::godot_batch3::hle_clip_cursor;
        use crate::win64_os_ext::wgl_linux_bridge::forward_wgl_events_into;
        use crate::win64_os_ext::wgl_wsi_linux::WglWindowEvent;
        use crate::window::{
            CreateWindowDesc, PM_REMOVE, WM_CLIPBOARDUPDATE, WM_CLOSE, WM_KILLFOCUS, WM_SETFOCUS,
            WM_SIZE,
        };

        let ctx = default_os_ext();
        let rec = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "test-entry315-wsi",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        let wins = Arc::new(WindowRuntime::new());
        let h1 = wins
            .create_window_ex(
                true,
                CreateWindowDesc {
                    x: 120,
                    y: 80,
                    width: 640,
                    height: 480,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .unwrap();
        let h2 = wins
            .create_window_ex(
                true,
                CreateWindowDesc {
                    x: 40,
                    y: 20,
                    width: 320,
                    height: 240,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .unwrap();

        ctx.engine_ui.attach_windows(Arc::clone(&wins));
        ctx.engine_ui.attach_recorder(Arc::clone(&rec));
        ctx.godot_batch3.attach_windows(Arc::clone(&wins));
        ctx.godot_user32_batch6.attach_windows(Arc::clone(&wins));
        ctx.sdl3_raylib_wgpu.attach_windows(Arc::clone(&wins));

        // 1. ClientToScreen <-> ScreenToClient round-trip on moved window, invalid HWND fails.
        let mut pt = [15i32, 25i32];
        assert_eq!(
            unsafe { hle_client_to_screen(h1 as usize as *mut c_void, &mut pt) },
            1
        );
        assert_eq!(pt, [135, 105]);
        assert_eq!(
            unsafe {
                ctx.godot_batch3
                    .screen_to_client(h1 as usize as *mut c_void, &mut pt)
            },
            1
        );
        assert_eq!(pt, [15, 25]);
        assert_eq!(
            unsafe { hle_client_to_screen(std::ptr::null_mut(), &mut pt) },
            0
        );
        let h_gone = wins
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        assert!(wins.destroy_window(h_gone, &rec));
        assert_eq!(
            unsafe { hle_client_to_screen(h_gone as usize as *mut c_void, &mut pt) },
            0
        );

        // 2. SetCursorPos clamps against ClipCursor and releases when cleared.
        let clip = [10i32, 20, 110, 220];
        assert_eq!(unsafe { hle_clip_cursor(&clip) }, 1);
        assert_eq!(unsafe { hle_set_cursor_pos(500, -50) }, 1);
        assert_eq!(ctx.engine_ui.cursor_pos(), (109, 20));
        assert_eq!(unsafe { hle_clip_cursor(std::ptr::null()) }, 1);
        assert_eq!(unsafe { hle_set_cursor_pos(500, -50) }, 1);
        assert_eq!(ctx.engine_ui.cursor_pos(), (500, -50));

        // 3. SetFocus / GetFocus / SetActiveWindow sync and post WM_KILLFOCUS / WM_SETFOCUS.
        let set_focus_fn: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export(USER32_DLL, "SetFocus").unwrap() as usize)
        };
        let get_focus_fn: abi_fn!(fn() -> *mut c_void) = unsafe {
            std::mem::transmute(lookup_win64_os_export(USER32_DLL, "GetFocus").unwrap() as usize)
        };
        let set_active_fn: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export(USER32_DLL, "SetActiveWindow").unwrap() as usize,
            )
        };
        unsafe { set_focus_fn(h1 as usize as *mut c_void) };
        assert_eq!(unsafe { get_focus_fn() } as usize as u64, h1);
        unsafe { set_active_fn(h2 as usize as *mut c_void) };
        assert_eq!(ctx.godot_user32_batch6.focus_hwnd(), h2);
        assert_eq!(unsafe { get_focus_fn() } as usize as u64, h2);
        assert_eq!(
            wins.peek_message_a(h1, WM_KILLFOCUS, WM_KILLFOCUS, PM_REMOVE, &rec)
                .unwrap()
                .wparam,
            h2
        );
        assert_eq!(
            wins.peek_message_a(h2, WM_SETFOCUS, WM_SETFOCUS, PM_REMOVE, &rec)
                .unwrap()
                .wparam,
            h1
        );

        // 4. UTF-16 clipboard synthesis + WM_CLIPBOARDUPDATE listener delivery.
        ctx.godot_batch3.reset_clipboard_for_test();
        assert_eq!(
            ctx.godot_batch3
                .add_clipboard_format_listener(h1 as usize as *mut c_void),
            1
        );
        assert_eq!(
            ctx.godot_batch3.open_clipboard(h1 as usize as *mut c_void),
            1
        );
        let wide_src: Vec<u16> = "Hello \u{1F680}!"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        assert!(!unsafe {
            ctx.godot_batch3
                .set_clipboard_data(13, wide_src.as_ptr() as *mut c_void)
        }
        .is_null());
        let ansi_ptr = ctx.godot_batch3.get_clipboard_data(1).cast::<u8>();
        assert!(!ansi_ptr.is_null());
        let ansi_len = (0..64)
            .position(|i| unsafe { *ansi_ptr.add(i) } == 0)
            .unwrap();
        let ansi = unsafe { std::slice::from_raw_parts(ansi_ptr, ansi_len) };
        assert_eq!(std::str::from_utf8(ansi).unwrap(), "Hello \u{1F680}!");
        assert_eq!(ctx.godot_batch3.empty_clipboard(), 1);
        assert_eq!(ctx.godot_batch3.close_clipboard(), 1);
        assert_eq!(
            wins.peek_message_a(h1, WM_CLIPBOARDUPDATE, WM_CLIPBOARDUPDATE, PM_REMOVE, &rec)
                .unwrap()
                .message,
            WM_CLIPBOARDUPDATE
        );
        assert_eq!(
            wins.peek_message_a(h1, WM_CLIPBOARDUPDATE, WM_CLIPBOARDUPDATE, PM_REMOVE, &rec)
                .unwrap()
                .message,
            WM_CLIPBOARDUPDATE
        );

        // 5. WGL Wayland/X11 event forwarding into Win32 WM_SIZE / WM_CLOSE.
        let n = forward_wgl_events_into(
            [
                WglWindowEvent::Resized {
                    hwnd: h1,
                    width: 1024,
                    height: 768,
                },
                WglWindowEvent::CloseRequested { hwnd: h1 },
            ],
            &wins,
            &rec,
        );
        assert_eq!(n, 2);
        let mut saw_1024x768 = false;
        while let Some(m) = wins.peek_message_a(h1, WM_SIZE, WM_SIZE, PM_REMOVE, &rec) {
            if m.lparam == ((768u64 << 16) | 1024u64) {
                saw_1024x768 = true;
            }
        }
        assert!(saw_1024x768, "WM_SIZE 1024x768 should be queued");
        assert_eq!(
            wins.peek_message_a(h1, WM_CLOSE, WM_CLOSE, PM_REMOVE, &rec)
                .unwrap()
                .message,
            WM_CLOSE
        );

        // Cleanup global state so parallel tests remain isolated.
        ctx.godot_batch3.reset_clipboard_for_test();
        ctx.engine_ui.detach_runtime_hooks();
        ctx.godot_batch3.detach_runtime_hooks();
        ctx.godot_user32_batch6.detach_runtime_hooks();
        ctx.sdl3_raylib_wgpu.detach_runtime_hooks();
    }

    #[test]
    fn entry707_oleaut32_var_bstr_cat_and_cmp_work_by_name_and_ordinal() {
        for sym in ["VarBstrCat", "#313", "VarBstrCmp", "#314"] {
            assert_eq!(
                classify_import(
                    "OLEAUT32.dll",
                    &al_loader::ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "classify failed for {sym}"
            );
            assert!(
                lookup_win64_os_export("oleaut32.dll", sym).is_some(),
                "lookup failed for {sym}"
            );
        }

        let ui = EngineUiSysState::new();
        let com = ComRuntimeState::new();
        let w_left: Vec<u16> = "Hello".encode_utf16().chain(Some(0)).collect();
        let w_right: Vec<u16> = "DXC".encode_utf16().chain(Some(0)).collect();
        let w_upper: Vec<u16> = "hello".encode_utf16().chain(Some(0)).collect();
        // SAFETY: All pointers reference valid stack arrays or BSTRs allocated by `ui`.
        unsafe {
            let b_left = ui.sys_alloc_string(&com, w_left.as_ptr());
            let b_right = ui.sys_alloc_string(&com, w_right.as_ptr());
            let b_lower = ui.sys_alloc_string(&com, w_upper.as_ptr());
            assert_eq!(ui.var_bstr_cmp(b_left, b_left, 0, 0), 1);
            assert_eq!(ui.var_bstr_cmp(b_left, b_right, 0, 0), 2);
            assert_eq!(ui.var_bstr_cmp(b_right, b_left, 0, 0), 0);
            assert_eq!(ui.var_bstr_cmp(b_left, b_lower, 0, 0), 0);
            assert_eq!(ui.var_bstr_cmp(b_left, b_lower, 0, 1), 1);
            assert_eq!(ui.var_bstr_cmp(std::ptr::null(), std::ptr::null(), 0, 0), 1);
            assert_eq!(ui.var_bstr_cmp(std::ptr::null(), b_right, 0, 0), 0);
            assert_eq!(ui.var_bstr_cmp(b_right, std::ptr::null(), 0, 0), 2);

            let mut out: *mut u16 = std::ptr::null_mut();
            assert_eq!(
                ui.var_bstr_cat(&com, b_left, b_right, std::ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(ui.var_bstr_cat(&com, b_left, b_right, &mut out), S_OK);
            assert_eq!(ui.sys_string_len(out), 8);
            assert_eq!(
                String::from_utf16_lossy(std::slice::from_raw_parts(out, 8)),
                "HelloDXC"
            );
            ui.sys_free_string(&com, out);

            let mut out_null_cat: *mut u16 = std::ptr::null_mut();
            assert_eq!(
                ui.var_bstr_cat(&com, std::ptr::null(), b_right, &mut out_null_cat),
                S_OK
            );
            assert_eq!(ui.var_bstr_cmp(out_null_cat, b_right, 0, 0), 1);
            ui.sys_free_string(&com, out_null_cat);

            // Untracked guest BSTR with standard 4-byte byte-length prefix.
            let mut raw = [0u8; 4 + 6 + 2];
            raw[..4].copy_from_slice(&6u32.to_le_bytes());
            let chars: [u16; 3] = [b'D' as u16, b'X' as u16, b'C' as u16];
            for (i, ch) in chars.iter().enumerate() {
                raw[4 + i * 2..4 + i * 2 + 2].copy_from_slice(&ch.to_le_bytes());
            }
            let untracked = raw.as_ptr().add(4).cast::<u16>();
            assert_eq!(ui.var_bstr_cmp(untracked, b_right, 0, 0), 1);

            ui.sys_free_string(&com, b_left);
            ui.sys_free_string(&com, b_right);
            ui.sys_free_string(&com, b_lower);
        }
        assert_eq!(ui.active_bstr_count(), 0);
    }
}
