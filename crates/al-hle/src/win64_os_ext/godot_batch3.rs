//! Sandboxed pure-Rust Win64 HLE extensions for `kernel32.dll` and `user32.dll`
//! targeting Godot 4.8 and 3D desktop runtime requirements on Linux.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/namedpipeapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/

use super::{
    default_os_ext, read_wstr_bounded, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
};
use crate::vfs::{VfsHandle, VfsRouter};
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard};

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `godot_batch3` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const USER32_DLL: &str = "user32.dll";

const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_INVALID_FLAGS: u32 = 1004;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_CLIPBOARD_NOT_OPEN: u32 = 1418;
const INVALID_HANDLE_PTR: *mut c_void = usize::MAX as *mut c_void;

// ---- kernel32 constants ----

const VOLUME_NAME_DOS: u32 = 0x0;
const VOLUME_NAME_GUID: u32 = 0x1;
const VOLUME_NAME_NT: u32 = 0x2;
const VOLUME_NAME_NONE: u32 = 0x4;
const FILE_NAME_OPENED: u32 = 0x8;

/// Simulated sandbox total capacity returned by `GetDiskFreeSpaceExW` (256 GiB).
pub const SANDBOX_DISK_TOTAL_BYTES: u64 = 256 * 1024 * 1024 * 1024;
/// Simulated sandbox free space returned by `GetDiskFreeSpaceExW` (128 GiB).
pub const SANDBOX_DISK_FREE_BYTES: u64 = 128 * 1024 * 1024 * 1024;

const SANDBOX_WORKING_SET_BYTES: usize = 64 * 1024 * 1024;

const DLL_DIR_COOKIE_BASE: usize = 0x444C_0001;
const ANON_PIPE_HANDLE_BASE: usize = 0x5049_0001;
const POWER_REQ_HANDLE_BASE: usize = 0x5057_0001;

const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
const MOVEFILE_COPY_ALLOWED: u32 = 0x0000_0002;
const MOVEFILE_DELAY_UNTIL_REBOOT: u32 = 0x0000_0004;
const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
const MOVEFILE_CREATE_HARDLINK: u32 = 0x0000_0010;
const MOVEFILE_FAIL_IF_NOT_TRACKABLE: u32 = 0x0000_0020;

const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;
const LOCALE_DEFAULT_USER_NAME: &str = "en-US";

const POWER_REQUEST_CONTEXT_VERSION: u32 = 0;
const POWER_REQUEST_CONTEXT_SIMPLE_STRING: u32 = 0x0000_0001;
const POWER_REQUEST_CONTEXT_DETAILED_STRING: u32 = 0x0000_0002;
/// `PowerRequestDisplayRequired` (`0`).
pub const POWER_REQUEST_DISPLAY_REQUIRED: u32 = 0;
/// `PowerRequestSystemRequired` (`1`).
pub const POWER_REQUEST_SYSTEM_REQUIRED: u32 = 1;
const POWER_REQUEST_MAX_TYPE: u32 = 3;

// ---- user32 constants ----

/// Standard Win32 `CF_TEXT` clipboard format (`1`).
pub const CF_TEXT: u32 = 1;
/// Standard Win32 `CF_OEMTEXT` clipboard format (`7`).
pub const CF_OEMTEXT: u32 = 7;
/// Standard Win32 `CF_DIB` clipboard format (`8`).
pub const CF_DIB: u32 = 8;
/// Standard Win32 `CF_UNICODETEXT` clipboard format (`13`).
pub const CF_UNICODETEXT: u32 = 13;

const CURSOR_HANDLE_BASE: usize = 0x4355_0000;
const NAMED_CURSOR_HANDLE_BASE: usize = 0x4356_0001;

#[cfg(test)]
const MAPVK_VK_TO_VSC: u32 = 0;
#[cfg(test)]
const MAPVK_VSC_TO_VK: u32 = 1;
#[cfg(test)]
const MAPVK_VK_TO_CHAR: u32 = 2;

#[cfg(test)]
const MAPVK_VK_TO_VSC_EX: u32 = 4;

const VK_BACK: u16 = 0x08;
const VK_TAB: u16 = 0x09;
const VK_RETURN: u16 = 0x0D;
const VK_SHIFT: u16 = 0x10;
const VK_CONTROL: u16 = 0x11;
const VK_MENU: u16 = 0x12;
const VK_PAUSE: u16 = 0x13;
const VK_CAPITAL: u16 = 0x14;
const VK_ESCAPE: u16 = 0x1B;
const VK_SPACE: u16 = 0x20;
const VK_PRIOR: u16 = 0x21;
const VK_NEXT: u16 = 0x22;
const VK_END: u16 = 0x23;
const VK_HOME: u16 = 0x24;
const VK_LEFT: u16 = 0x25;
const VK_UP: u16 = 0x26;
const VK_RIGHT: u16 = 0x27;
const VK_DOWN: u16 = 0x28;
const VK_SNAPSHOT: u16 = 0x2C;
const VK_INSERT: u16 = 0x2D;
const VK_DELETE: u16 = 0x2E;
const VK_LWIN: u16 = 0x5B;
const VK_RWIN: u16 = 0x5C;
const VK_APPS: u16 = 0x5D;
const VK_NUMPAD0: u16 = 0x60;
const VK_NUMPAD1: u16 = 0x61;
const VK_NUMPAD2: u16 = 0x62;
const VK_NUMPAD3: u16 = 0x63;
const VK_NUMPAD4: u16 = 0x64;
const VK_NUMPAD5: u16 = 0x65;
const VK_NUMPAD6: u16 = 0x66;
const VK_NUMPAD7: u16 = 0x67;
const VK_NUMPAD8: u16 = 0x68;
const VK_NUMPAD9: u16 = 0x69;
const VK_MULTIPLY: u16 = 0x6A;
const VK_ADD: u16 = 0x6B;
const VK_SUBTRACT: u16 = 0x6D;
const VK_DECIMAL: u16 = 0x6E;
const VK_DIVIDE: u16 = 0x6F;
const VK_NUMLOCK: u16 = 0x90;
const VK_SCROLL: u16 = 0x91;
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

const SWP_NOSIZE: u32 = 0x0001;
const SWP_NOMOVE: u32 = 0x0002;

const GWL_STYLE: i32 = -16;
const GWL_EXSTYLE: i32 = -20;
/// `GWLP_USERDATA` (`-21`).
pub const GWLP_USERDATA: i32 = -21;

const VIRTUAL_SCREEN_WIDTH: i32 = 1920;
const VIRTUAL_SCREEN_HEIGHT: i32 = 1080;
const DEFAULT_DPI: u32 = 96;

/// Win64 `PROCESS_MEMORY_COUNTERS` layout (`72` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemoryCounters {
    pub cb: u32,
    pub page_fault_count: u32,
    pub peak_working_set_size: usize,
    pub working_set_size: usize,
    pub quota_peak_paged_pool_usage: usize,
    pub quota_paged_pool_usage: usize,
    pub quota_peak_non_paged_pool_usage: usize,
    pub quota_non_paged_pool_usage: usize,
    pub pagefile_usage: usize,
    pub peak_pagefile_usage: usize,
}

const _: () = assert!(std::mem::size_of::<ProcessMemoryCounters>() == 72);

/// Win64 `FLASHWINFO` layout (`32` bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FlashWindowInfo {
    pub cb_size: u32,
    pub hwnd: *mut c_void,
    pub dw_flags: u32,
    pub u_count: u32,
    pub dw_timeout: u32,
}

const _: () = assert!(std::mem::size_of::<FlashWindowInfo>() == 32);

/// Optional runtime hooks registered by `al-runtime` so `GetFinalPathNameByHandleW`,
/// `CreatePipe`, `SetClipboardData`, and `GetKeyboardState` share handles and heap
/// metadata with the active Linux PE64 execution environment.
pub struct GodotBatch3RuntimeHooks {
    pub resolve_open_file_path: fn(handle: u64) -> Option<PathBuf>,
    pub is_open_pipe_handle: fn(handle: u64) -> bool,
    pub create_pipe_handles: fn() -> Option<(u64, u64)>,
    pub heap_alloc_size: fn(ptr: *const c_void) -> Option<usize>,
    pub poll_window_input: fn(),
    pub sync_pointer_lock: fn(),
}

/// Optional callback resolving a window's cumulative screen-space client origin `(x, y)`.
pub type ScreenOriginHookFn = fn(u64) -> Option<(i32, i32)>;

static ACTIVE_SCREEN_ORIGIN_HOOK: RwLock<Option<ScreenOriginHookFn>> = RwLock::new(None);

/// Installs or clears the optional screen-origin lookup hook for child window hierarchies.
pub fn set_screen_origin_hook(hook: Option<ScreenOriginHookFn>) {
    *ACTIVE_SCREEN_ORIGIN_HOOK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotBatch3RuntimeHooks>> = RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_batch3`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotBatch3RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotBatch3RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn poll_window_input() {
    // active_hooks copies the static reference. Its read guard must not span dispatch.
    if let Some(hooks) = active_hooks() {
        (hooks.poll_window_input)();
    }
}

pub(super) fn sync_pointer_lock() {
    if let Some(hooks) = active_hooks() {
        (hooks.sync_pointer_lock)();
    }
}

const MAX_CLIPBOARD_FORMATS: usize = 256;
const MAX_CLIPBOARD_LISTENERS: usize = 1_024;

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && super::is_canonical_user_ptr(ptr as usize)
}

#[derive(Debug)]
struct ClipboardEntry {
    pinned: Pin<Box<[u8]>>,
}

#[derive(Debug, Default)]
struct ClipboardState {
    is_open: bool,
    owner_hwnd: u64,
    sequence_number: u32,
    formats: BTreeMap<u32, Option<ClipboardEntry>>,
    synthesized: BTreeMap<u32, ClipboardEntry>,
    listeners: BTreeSet<usize>,
    listener_updates: u64,
}

#[derive(Debug, Default)]
struct PowerRequestEntry {
    reason: String,
    counts: [u32; 4],
}

#[derive(Debug, Clone)]
struct AnonPipeState {
    buffer: Arc<Mutex<VecDeque<u8>>>,
}

#[derive(Debug, Default)]
struct CursorState {
    display_count: i32,
    clip: Option<[i32; 4]>,
}

/// Thread-safe state for `godot_batch3` `kernel32` and `user32` Win64 HLE handlers.
#[derive(Debug)]
pub struct GodotBatch3State {
    keyboard: Arc<super::godot_user32_final_a_m::GodotUser32FinalAMState>,
    dll_directories: Mutex<BTreeMap<usize, String>>,
    next_dll_cookie: AtomicUsize,
    anon_pipes: Mutex<BTreeMap<u64, AnonPipeState>>,
    next_pipe_handle: AtomicUsize,
    power_requests: Mutex<BTreeMap<usize, PowerRequestEntry>>,
    next_power_handle: AtomicUsize,
    pending_reboot_deletes: Mutex<Vec<String>>,
    clipboard: Mutex<ClipboardState>,
    named_cursors: Mutex<BTreeMap<String, usize>>,
    next_named_cursor: AtomicUsize,
    current_cursor: AtomicUsize,
    cursor: Mutex<CursorState>,
    key_overrides: Mutex<[u8; 256]>,
    window_long_ptrs: Mutex<BTreeMap<(u64, i32), isize>>,
    window_positions: Mutex<BTreeMap<u64, (i32, i32)>>,
    window_rects: Mutex<BTreeMap<u64, [i32; 4]>>,
    flash_states: Mutex<BTreeMap<u64, bool>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    fallback_recorder: FlightRecorder,
}

impl Default for GodotBatch3State {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotBatch3State {
    /// Creates an isolated, sandboxed state container for `godot_batch3` handlers.
    #[must_use]
    pub fn new() -> Self {
        Self::with_keyboard(Arc::default())
    }
    pub(super) fn with_keyboard(
        keyboard: Arc<super::godot_user32_final_a_m::GodotUser32FinalAMState>,
    ) -> Self {
        let mut keys = [0u8; 256];
        keys[VK_NUMLOCK as usize] = 0x01;
        let fallback_recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-godot-batch3",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        Self {
            keyboard,
            dll_directories: Mutex::new(BTreeMap::new()),
            next_dll_cookie: AtomicUsize::new(DLL_DIR_COOKIE_BASE),
            anon_pipes: Mutex::new(BTreeMap::new()),
            next_pipe_handle: AtomicUsize::new(ANON_PIPE_HANDLE_BASE),
            power_requests: Mutex::new(BTreeMap::new()),
            next_power_handle: AtomicUsize::new(POWER_REQ_HANDLE_BASE),
            pending_reboot_deletes: Mutex::new(Vec::new()),
            clipboard: Mutex::new(ClipboardState::default()),
            named_cursors: Mutex::new(BTreeMap::new()),
            next_named_cursor: AtomicUsize::new(NAMED_CURSOR_HANDLE_BASE),
            current_cursor: AtomicUsize::new(CURSOR_HANDLE_BASE + 32512),
            cursor: Mutex::default(),
            key_overrides: Mutex::new(keys),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            window_positions: Mutex::new(BTreeMap::new()),
            window_rects: Mutex::new(BTreeMap::new()),
            flash_states: Mutex::new(BTreeMap::new()),
            attached_vfs: RwLock::new(None),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            fallback_recorder,
        }
    }

    /// Attaches a sandboxed [`VfsRouter`] for `GetFinalPathNameByHandleW` and `MoveFileExW`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches a [`WindowRuntime`] for window geometry, long-pointer, and origin lookups.
    pub fn attach_windows(&self, windows: Arc<WindowRuntime>) {
        self.set_windows(Some(windows));
    }

    fn set_windows(&self, next: Option<Arc<WindowRuntime>>) {
        let mut attached = self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!((&*attached, &next), (Some(old), Some(new)) if Arc::ptr_eq(old, new)) {
            return;
        }
        *attached = next;
        // A new guest can reuse an HWND without a preceding DestroyWindow.
        self.window_positions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        *self
            .cursor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = CursorState::default();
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
            .attached_vfs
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
    }

    /// Returns the last Win32 error recorded on this state instance.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Number of active DLL search directories registered via `AddDllDirectory`.
    #[must_use]
    pub fn dll_directory_count(&self) -> usize {
        self.dll_directories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of active standalone anonymous pipes created via `CreatePipe`.
    #[must_use]
    pub fn anon_pipe_count(&self) -> usize {
        self.anon_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of active power requests created via `PowerCreateRequest`.
    #[must_use]
    pub fn power_request_count(&self) -> usize {
        self.power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the reason string recorded when `PowerCreateRequest` created `handle`.
    #[must_use]
    pub fn power_request_reason(&self, handle: *mut c_void) -> Option<String> {
        self.power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(handle as usize))
            .map(|e| e.reason.clone())
    }

    /// Returns the reference count of a specific power request type on a request handle.
    #[must_use]
    pub fn power_request_refcount(&self, handle: *mut c_void, request_type: u32) -> Option<u32> {
        let idx = usize::try_from(request_type).ok()?;
        let map = self
            .power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.get(&(handle as usize))?;
        entry.counts.get(idx).copied()
    }

    /// Closes a power request handle (called by runtime `CloseHandle`).
    pub fn close_power_request_handle(&self, handle: u64) -> bool {
        let Ok(key) = usize::try_from(handle) else {
            return false;
        };
        self.power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
            .is_some()
    }

    /// Records a window position/size update from `SetWindowPos` for `GetWindowRect` and `ScreenToClient`.
    pub fn note_window_pos(&self, hwnd: u64, x: i32, y: i32, cx: i32, cy: i32, flags: u32) {
        if hwnd == 0 {
            return;
        }
        let base_rect = self.window_rect_for(hwnd).unwrap_or([0, 0, 1280, 720]);
        let (nx, ny) = if (flags & SWP_NOMOVE) == 0 {
            (x, y)
        } else {
            (base_rect[0], base_rect[1])
        };
        let (nw, nh) = if (flags & SWP_NOSIZE) == 0 {
            (cx.max(0), cy.max(0))
        } else {
            (
                base_rect[2].saturating_sub(base_rect[0]).max(0),
                base_rect[3].saturating_sub(base_rect[1]).max(0),
            )
        };
        if (flags & SWP_NOMOVE) == 0 {
            let Some(_session) = self.cursor_session() else {
                return;
            };
            self.window_positions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, (nx, ny));
        }
        let mut rects = self
            .window_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if rects.contains_key(&hwnd) || self.windows().is_none() {
            rects.insert(hwnd, [nx, ny, nx.saturating_add(nw), ny.saturating_add(nh)]);
        }
    }

    /// Clears per-HWND cached state when a window is destroyed.
    pub fn note_window_destroyed(&self, hwnd: u64) {
        self.window_positions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
        self.window_long_ptrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(h, _), _| h != hwnd);
        self.flash_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
    }

    /// Returns the tracked screen-space window rectangle `[left, top, right, bottom]`, if known.
    #[must_use]
    pub fn window_rect_for(&self, hwnd: u64) -> Option<[i32; 4]> {
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_geometry(hwnd) {
                if !st.destroyed {
                    let (x, y) = self
                        .window_positions
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get(&hwnd)
                        .copied()
                        .unwrap_or((st.x, st.y));
                    return Some([
                        x,
                        y,
                        x.saturating_add(st.width as i32),
                        y.saturating_add(st.height as i32),
                    ]);
                }
                return None;
            }
        }
        self.window_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    // Lock the session before its cursor so a detached worker cannot change
    // the next guest's clip or counter. The runtime hook runs with neither lock.
    fn cursor_session(&self) -> Option<RwLockReadGuard<'_, Option<Arc<WindowRuntime>>>> {
        let attached = self
            .attached_windows
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if attached
            .as_ref()
            .is_some_and(|windows| !windows.accepts_raw_input())
        {
            return None;
        }
        Some(attached)
    }

    fn cursor_for_caller(&self) -> Option<(bool, MutexGuard<'_, CursorState>)> {
        let attached = self.cursor_session()?;
        let cursor = self
            .cursor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some((attached.is_some(), cursor))
    }

    fn change_cursor(&self, change: impl FnOnce(&mut CursorState) -> i32) -> i32 {
        let Some((live, mut cursor)) = self.cursor_for_caller() else {
            return 0;
        };
        let result = change(&mut cursor);
        drop(cursor);
        if live {
            sync_pointer_lock();
        }
        result
    }

    /// Returns the cursor counter and clip rectangle from the same instant.
    #[must_use]
    pub fn cursor_state(&self) -> (i32, Option<[i32; 4]>) {
        self.cursor_for_caller()
            .map_or((0, None), |(_, cursor)| (cursor.display_count, cursor.clip))
    }

    /// Returns the current cursor clip rectangle, if active.
    #[must_use]
    pub fn clip_rect(&self) -> Option<[i32; 4]> {
        self.cursor_state().1
    }

    /// Returns the current Win32 `ShowCursor` display counter (`0` initially).
    #[must_use]
    pub fn cursor_display_count(&self) -> i32 {
        self.cursor_state().0
    }

    /// Sets synthetic key state byte (`0x80` = pressed, `0x01` = toggled) for CPU unit testing.
    pub fn set_synthetic_key_state(&self, vk: u8, state_byte: u8) {
        self.key_overrides
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[vk as usize] = state_byte;
    }

    /// Registers a standalone test window rect `[left, top, right, bottom]` without `WindowRuntime`.
    pub fn register_standalone_window(&self, hwnd: u64, rect: [i32; 4]) {
        if hwnd != 0 {
            self.window_rects
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, rect);
        }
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

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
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
        self.window_rects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
    }

    // ---- kernel32 stateful implementations ----

    /// `GetFinalPathNameByHandleW` implementation against attached runtime files or `VfsRouter`.
    ///
    /// # Safety
    /// Caller must supply a valid guest buffer when `cch_file_path > 0`.
    pub unsafe fn get_final_path_name_by_handle_w(
        &self,
        h_file: *mut c_void,
        lpsz_file_path: *mut u16,
        cch_file_path: u32,
        dw_flags: u32,
    ) -> u32 {
        self.record_call(
            KERNEL32_DLL,
            "GetFinalPathNameByHandleW",
            HleCallDisposition::Handled,
        );
        let allowed_mask = VOLUME_NAME_DOS
            | VOLUME_NAME_GUID
            | VOLUME_NAME_NT
            | VOLUME_NAME_NONE
            | FILE_NAME_OPENED;
        let vol_mode = dw_flags & 0x7;
        if (dw_flags & !allowed_mask) != 0
            || !matches!(
                vol_mode,
                VOLUME_NAME_DOS | VOLUME_NAME_GUID | VOLUME_NAME_NT | VOLUME_NAME_NONE
            )
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if cch_file_path > 0 && !is_valid_guest_ptr(lpsz_file_path) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = h_file as usize as u64;
        if h_file.is_null() || h == u64::MAX {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let is_pipe = active_hooks().is_some_and(|hk| (hk.is_open_pipe_handle)(h))
            || self
                .anon_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&h);
        if is_pipe {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }

        let host_path = active_hooks()
            .and_then(|hk| (hk.resolve_open_file_path)(h))
            .or_else(|| {
                self.vfs()
                    .and_then(|vfs| vfs.resolve_open_handle(VfsHandle(h)).ok().map(|(p, _)| p))
            });
        let Some(host_path) = host_path else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };

        let formatted = format_final_path_for_win32(&host_path, vol_mode);
        let units: Vec<u16> = formatted.encode_utf16().collect();
        let needed_with_nul = units.len().saturating_add(1);
        if lpsz_file_path.is_null() || (cch_file_path as usize) < needed_with_nul {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return needed_with_nul as u32;
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), lpsz_file_path, units.len());
            *lpsz_file_path.add(units.len()) = 0;
        }
        self.set_last_error(0);
        units.len() as u32
    }

    /// `GetDiskFreeSpaceExW` returning deterministic sandboxed capacity without host leaks.
    ///
    /// # Safety
    /// Caller must provide valid guest pointers for non-null parameters.
    pub unsafe fn get_disk_free_space_ex_w(
        &self,
        lp_directory_name: *const u16,
        lp_free_bytes_available_to_caller: *mut u64,
        lp_total_number_of_bytes: *mut u64,
        lp_total_number_of_free_bytes: *mut u64,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "GetDiskFreeSpaceExW",
            HleCallDisposition::Handled,
        );
        if !lp_directory_name.is_null() {
            if !is_valid_guest_ptr(lp_directory_name) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let Some(dir) = (unsafe { read_wstr_bounded(lp_directory_name, 1024) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if dir.trim().is_empty() {
                self.set_last_error(ERROR_PATH_NOT_FOUND);
                return 0;
            }
        }
        for ptr in [
            lp_free_bytes_available_to_caller,
            lp_total_number_of_bytes,
            lp_total_number_of_free_bytes,
        ] {
            if !ptr.is_null() && !is_valid_guest_ptr(ptr) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        }
        if !lp_free_bytes_available_to_caller.is_null() {
            unsafe {
                ptr::write_unaligned(lp_free_bytes_available_to_caller, SANDBOX_DISK_FREE_BYTES)
            };
        }
        if !lp_total_number_of_bytes.is_null() {
            unsafe { ptr::write_unaligned(lp_total_number_of_bytes, SANDBOX_DISK_TOTAL_BYTES) };
        }
        if !lp_total_number_of_free_bytes.is_null() {
            unsafe { ptr::write_unaligned(lp_total_number_of_free_bytes, SANDBOX_DISK_FREE_BYTES) };
        }
        self.set_last_error(0);
        1
    }

    /// `K32GetProcessMemoryInfo` writing bounded `PROCESS_MEMORY_COUNTERS`.
    ///
    /// # Safety
    /// Caller must pass a writable guest buffer of at least `cb` bytes.
    pub unsafe fn k32_get_process_memory_info(
        &self,
        process: *mut c_void,
        ppsmem_counters: *mut c_void,
        cb: u32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "K32GetProcessMemoryInfo",
            HleCallDisposition::Handled,
        );
        if process.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !is_valid_guest_ptr(ppsmem_counters) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let min_cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if cb < min_cb {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        let counters = ProcessMemoryCounters {
            cb,
            page_fault_count: 0,
            peak_working_set_size: SANDBOX_WORKING_SET_BYTES,
            working_set_size: SANDBOX_WORKING_SET_BYTES,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: SANDBOX_WORKING_SET_BYTES,
            peak_pagefile_usage: SANDBOX_WORKING_SET_BYTES,
        };
        unsafe {
            ptr::write_bytes(ppsmem_counters.cast::<u8>(), 0, (cb as usize).min(96));
            ptr::write_unaligned(ppsmem_counters.cast::<ProcessMemoryCounters>(), counters);
            if cb >= 80 {
                ptr::write_unaligned(
                    ppsmem_counters.cast::<u8>().add(72).cast::<usize>(),
                    SANDBOX_WORKING_SET_BYTES,
                );
            }
            if cb >= 96 {
                ptr::write_unaligned(
                    ppsmem_counters.cast::<u8>().add(80).cast::<usize>(),
                    SANDBOX_WORKING_SET_BYTES,
                );
            }
        }
        self.set_last_error(0);
        1
    }

    /// `AddDllDirectory` registering a sandboxed DLL search directory cookie.
    ///
    /// # Safety
    /// Caller must provide a valid NUL-terminated UTF-16LE directory string.
    pub unsafe fn add_dll_directory(&self, new_directory: *const u16) -> *mut c_void {
        self.record_call(KERNEL32_DLL, "AddDllDirectory", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(new_directory) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let Some(dir) = (unsafe { read_wstr_bounded(new_directory, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        };
        let trimmed = dir.trim();
        if trimmed.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        if has_unsafe_path_escape(trimmed) {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return std::ptr::null_mut();
        }
        let cookie = self.next_dll_cookie.fetch_add(1, Ordering::Relaxed);
        self.dll_directories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(cookie, trimmed.to_owned());
        self.set_last_error(0);
        cookie as *mut c_void
    }

    /// `RemoveDllDirectory` unregistering a cookie previously returned by `AddDllDirectory`.
    pub fn remove_dll_directory(&self, cookie: *mut c_void) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "RemoveDllDirectory",
            HleCallDisposition::Handled,
        );
        if cookie.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let removed = self
            .dll_directories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(cookie as usize))
            .is_some();
        if removed {
            self.set_last_error(0);
            1
        } else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }

    /// `CreatePipe` creating paired anonymous read and write pipe handles.
    ///
    /// # Safety
    /// Caller must provide valid writable `PHANDLE` pointers for `h_read_pipe` and `h_write_pipe`.
    pub unsafe fn create_pipe(
        &self,
        h_read_pipe: *mut *mut c_void,
        h_write_pipe: *mut *mut c_void,
        _lp_pipe_attributes: *mut c_void,
        _n_size: u32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "CreatePipe", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(h_read_pipe) || !is_valid_guest_ptr(h_write_pipe) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let (r_h, w_h) =
            if let Some((r, w)) = active_hooks().and_then(|hk| (hk.create_pipe_handles)()) {
                (r, w)
            } else {
                let shared = Arc::new(Mutex::new(VecDeque::new()));
                let r = self.next_pipe_handle.fetch_add(1, Ordering::Relaxed) as u64;
                let w = self.next_pipe_handle.fetch_add(1, Ordering::Relaxed) as u64;
                let mut pipes = self
                    .anon_pipes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pipes.insert(
                    r,
                    AnonPipeState {
                        buffer: Arc::clone(&shared),
                    },
                );
                pipes.insert(w, AnonPipeState { buffer: shared });
                (r, w)
            };
        unsafe {
            ptr::write_unaligned(h_read_pipe, r_h as usize as *mut c_void);
            ptr::write_unaligned(h_write_pipe, w_h as usize as *mut c_void);
        }
        self.set_last_error(0);
        1
    }

    /// Writes bytes to a standalone pipe handle created by `CreatePipe`.
    pub fn write_standalone_pipe(&self, handle: *mut c_void, bytes: &[u8]) -> bool {
        let map = self
            .anon_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(pipe) = map.get(&(handle as usize as u64)) else {
            return false;
        };
        pipe.buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(bytes);
        true
    }

    /// Reads up to `out.len()` bytes from a standalone pipe handle created by `CreatePipe`.
    pub fn read_standalone_pipe(&self, handle: *mut c_void, out: &mut [u8]) -> Option<usize> {
        let map = self
            .anon_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pipe = map.get(&(handle as usize as u64))?;
        let mut buf = pipe
            .buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = buf.len().min(out.len());
        for slot in &mut out[..n] {
            *slot = buf.pop_front().unwrap_or(0);
        }
        Some(n)
    }

    /// `GetUserDefaultLocaleName` returning `"en-US"`.
    ///
    /// # Safety
    /// Caller must provide a valid writable buffer when `cch_locale_name > 0`.
    pub unsafe fn get_user_default_locale_name(
        &self,
        lp_locale_name: *mut u16,
        cch_locale_name: i32,
    ) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "GetUserDefaultLocaleName",
            HleCallDisposition::Handled,
        );
        if cch_locale_name < 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let units: Vec<u16> = LOCALE_DEFAULT_USER_NAME.encode_utf16().collect();
        let needed_with_nul = (units.len() + 1) as i32;
        if cch_locale_name == 0 {
            self.set_last_error(0);
            return needed_with_nul;
        }
        if !is_valid_guest_ptr(lp_locale_name) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if cch_locale_name < needed_with_nul {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), lp_locale_name, units.len());
            *lp_locale_name.add(units.len()) = 0;
        }
        self.set_last_error(0);
        needed_with_nul
    }

    /// `GetLocaleInfoEx` querying deterministic `en-US` or `LOCALE_NAME_INVARIANT` metadata.
    ///
    /// # Safety
    /// Caller must provide valid guest string/output buffers when non-null.
    pub unsafe fn get_locale_info_ex(
        &self,
        lp_locale_name: *const u16,
        lc_type: u32,
        lp_lc_data: *mut u16,
        cch_data: i32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "GetLocaleInfoEx", HleCallDisposition::Handled);
        if cch_data < 0 || (cch_data > 0 && !is_valid_guest_ptr(lp_lc_data)) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let locale_tag = if lp_locale_name.is_null() {
            "en-US".to_owned()
        } else {
            if !is_valid_guest_ptr(lp_locale_name) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let Some(name) = (unsafe { read_wstr_bounded(lp_locale_name, 128) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if name.is_empty() {
                String::new()
            } else if name.eq_ignore_ascii_case("!x-sys-default-locale")
                || name.eq_ignore_ascii_case("en-US")
            {
                "en-US".to_owned()
            } else if is_valid_bcp47_tag(&name) {
                name
            } else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };

        let base_type = lc_type & 0x0FFF_FFFF;
        if (lc_type & LOCALE_RETURN_NUMBER) != 0 {
            let Some(val) = locale_number_value(&locale_tag, base_type) else {
                self.set_last_error(ERROR_INVALID_FLAGS);
                return 0;
            };
            if cch_data == 0 {
                self.set_last_error(0);
                return 2;
            }
            if cch_data < 2 {
                self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            unsafe { ptr::write_unaligned(lp_lc_data.cast::<u32>(), val) };
            self.set_last_error(0);
            return 2;
        }

        let Some(text) = locale_string_value(&locale_tag, base_type) else {
            self.set_last_error(ERROR_INVALID_FLAGS);
            return 0;
        };
        let units: Vec<u16> = text.encode_utf16().collect();
        let needed_with_nul = (units.len() + 1) as i32;
        if cch_data == 0 {
            self.set_last_error(0);
            return needed_with_nul;
        }
        if cch_data < needed_with_nul {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), lp_lc_data, units.len());
            *lp_lc_data.add(units.len()) = 0;
        }
        self.set_last_error(0);
        needed_with_nul
    }

    /// `MoveFileExW` moving or renaming files strictly inside mounted `VfsRouter` roots.
    ///
    /// # Safety
    /// Caller must provide valid NUL-terminated UTF-16LE pointers for path arguments.
    pub unsafe fn move_file_ex_w(
        &self,
        lp_existing_file_name: *const u16,
        lp_new_file_name: *const u16,
        dw_flags: u32,
    ) -> i32 {
        self.record_call(KERNEL32_DLL, "MoveFileExW", HleCallDisposition::Handled);
        let allowed_flags = MOVEFILE_REPLACE_EXISTING
            | MOVEFILE_COPY_ALLOWED
            | MOVEFILE_DELAY_UNTIL_REBOOT
            | MOVEFILE_WRITE_THROUGH
            | MOVEFILE_CREATE_HARDLINK
            | MOVEFILE_FAIL_IF_NOT_TRACKABLE;
        if (dw_flags & !allowed_flags) != 0 || !is_valid_guest_ptr(lp_existing_file_name) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(src_raw) = (unsafe { read_wstr_bounded(lp_existing_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if src_raw.trim().is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(vfs) = self.vfs() else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Some(src_stripped) = super::human_cpp_batch18::unwrap_local_path_or_none(&src_raw)
        else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, src_host)) = vfs.resolve_guest_path(src_stripped) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };

        if lp_new_file_name.is_null() {
            if (dw_flags & MOVEFILE_DELAY_UNTIL_REBOOT) == 0 {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if !src_host.exists() {
                self.set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            self.pending_reboot_deletes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(src_raw);
            self.set_last_error(0);
            return 1;
        }

        if !is_valid_guest_ptr(lp_new_file_name) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(dst_raw) = (unsafe { read_wstr_bounded(lp_new_file_name, 1024) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if dst_raw.trim().is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(dst_stripped) = super::human_cpp_batch18::unwrap_local_path_or_none(&dst_raw)
        else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };
        let Ok((_, dst_host)) = vfs.resolve_guest_path(dst_stripped) else {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        };

        if !src_host.exists() {
            self.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        }
        if dst_host.exists() && (dw_flags & MOVEFILE_REPLACE_EXISTING) == 0 {
            self.set_last_error(ERROR_ALREADY_EXISTS);
            return 0;
        }

        match fs::rename(&src_host, &dst_host) {
            Ok(()) => {
                self.set_last_error(0);
                1
            }
            Err(err) => {
                if (dw_flags & MOVEFILE_COPY_ALLOWED) != 0
                    && src_host.is_file()
                    && fs::copy(&src_host, &dst_host).is_ok()
                    && fs::remove_file(&src_host).is_ok()
                {
                    self.set_last_error(0);
                    return 1;
                }
                self.set_last_error(io_err_to_win32(&err));
                0
            }
        }
    }

    /// `PowerCreateRequest` validating `REASON_CONTEXT` and returning a tracked handle.
    ///
    /// # Safety
    /// Caller must provide a valid `REASON_CONTEXT` pointer.
    pub unsafe fn power_create_request(&self, context: *const c_void) -> *mut c_void {
        self.record_call(
            KERNEL32_DLL,
            "PowerCreateRequest",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(context) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_PTR;
        }
        let base = context.cast::<u8>();
        let version = unsafe { std::ptr::read_unaligned(base.cast::<u32>()) };
        let flags = unsafe { std::ptr::read_unaligned(base.add(4).cast::<u32>()) };
        if version != POWER_REQUEST_CONTEXT_VERSION
            || (flags != POWER_REQUEST_CONTEXT_SIMPLE_STRING
                && flags != POWER_REQUEST_CONTEXT_DETAILED_STRING)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_PTR;
        }
        let reason = if flags == POWER_REQUEST_CONTEXT_SIMPLE_STRING {
            let str_ptr = unsafe { std::ptr::read_unaligned(base.add(8).cast::<*const u16>()) };
            if !is_valid_guest_ptr(str_ptr) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_PTR;
            }
            unsafe { read_wstr_bounded(str_ptr, 512) }.unwrap_or_default()
        } else {
            "detailed".to_owned()
        };

        let handle = self.next_power_handle.fetch_add(1, Ordering::Relaxed);
        self.power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                PowerRequestEntry {
                    reason,
                    counts: [0; 4],
                },
            );
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `PowerSetRequest` incrementing the active refcount for `request_type`.
    pub fn power_set_request(&self, power_request: *mut c_void, request_type: u32) -> i32 {
        self.record_call(KERNEL32_DLL, "PowerSetRequest", HleCallDisposition::Handled);
        if request_type > POWER_REQUEST_MAX_TYPE {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if power_request.is_null() || power_request == INVALID_HANDLE_PTR {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let mut reqs = self
            .power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = reqs.get_mut(&(power_request as usize)) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        let slot = &mut entry.counts[request_type as usize];
        *slot = slot.saturating_add(1);
        self.set_last_error(0);
        1
    }

    /// `PowerClearRequest` decrementing the active refcount for `request_type`.
    pub fn power_clear_request(&self, power_request: *mut c_void, request_type: u32) -> i32 {
        self.record_call(
            KERNEL32_DLL,
            "PowerClearRequest",
            HleCallDisposition::Handled,
        );
        if request_type > POWER_REQUEST_MAX_TYPE {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if power_request.is_null() || power_request == INVALID_HANDLE_PTR {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let mut reqs = self
            .power_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = reqs.get_mut(&(power_request as usize)) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        let slot = &mut entry.counts[request_type as usize];
        if *slot == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        *slot -= 1;
        self.set_last_error(0);
        1
    }

    // ---- user32 stateful implementations ----

    /// `OpenClipboard` opening the isolated in-memory clipboard (never touches host clipboard).
    pub fn open_clipboard(&self, h_wnd_new_owner: *mut c_void) -> i32 {
        self.record_call(USER32_DLL, "OpenClipboard", HleCallDisposition::Handled);
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cb.is_open {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        cb.is_open = true;
        cb.owner_hwnd = h_wnd_new_owner as usize as u64;
        self.set_last_error(0);
        1
    }

    /// `CloseClipboard` closing the in-memory clipboard.
    pub fn close_clipboard(&self) -> i32 {
        self.record_call(USER32_DLL, "CloseClipboard", HleCallDisposition::Handled);
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !cb.is_open {
            self.set_last_error(ERROR_CLIPBOARD_NOT_OPEN);
            return 0;
        }
        cb.is_open = false;
        self.set_last_error(0);
        1
    }

    /// `EmptyClipboard` clearing all stored formats in the in-memory clipboard.
    pub fn empty_clipboard(&self) -> i32 {
        self.record_call(USER32_DLL, "EmptyClipboard", HleCallDisposition::Handled);
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !cb.is_open {
            self.set_last_error(ERROR_CLIPBOARD_NOT_OPEN);
            return 0;
        }
        cb.formats.clear();
        cb.synthesized.clear();
        cb.sequence_number = cb.sequence_number.wrapping_add(1);
        let notify = if !cb.listeners.is_empty() {
            cb.listener_updates = cb.listener_updates.wrapping_add(1);
            cb.listeners.iter().copied().collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        drop(cb);
        if !notify.is_empty() {
            if let Some(wins) = self.windows() {
                for hwnd in notify {
                    let _ = wins.post_message(hwnd as u64, crate::window::WM_CLIPBOARDUPDATE, 0, 0);
                }
            }
        }
        self.set_last_error(0);
        1
    }

    /// `GetClipboardData` retrieving a pinned pointer for `u_format` from the in-memory clipboard,
    /// with automatic ANSI <-> UTF-16 synthesis between `CF_TEXT` (1) and `CF_UNICODETEXT` (13).
    pub fn get_clipboard_data(&self, u_format: u32) -> *mut c_void {
        self.record_call(USER32_DLL, "GetClipboardData", HleCallDisposition::Handled);
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !cb.is_open {
            self.set_last_error(ERROR_CLIPBOARD_NOT_OPEN);
            return std::ptr::null_mut();
        }
        if let Some(entry_opt) = cb.formats.get(&u_format) {
            self.set_last_error(0);
            return entry_opt
                .as_ref()
                .map_or(std::ptr::null_mut(), |e| e.pinned.as_ptr() as *mut c_void);
        }
        if let Some(synth) = cb.synthesized.get(&u_format) {
            self.set_last_error(0);
            return synth.pinned.as_ptr() as *mut c_void;
        }
        // Automatic CF_TEXT <-> CF_UNICODETEXT synthesis.
        let synth_bytes = match u_format {
            CF_TEXT => cb
                .formats
                .get(&CF_UNICODETEXT)
                .and_then(|e| e.as_ref())
                .map(|e| utf16le_bytes_to_ansi_z(&e.pinned)),
            CF_UNICODETEXT => cb
                .formats
                .get(&CF_TEXT)
                .and_then(|e| e.as_ref())
                .map(|e| ansi_bytes_to_utf16le_z(&e.pinned)),
            _ => None,
        };
        if let Some(bytes) = synth_bytes {
            let pinned = Pin::new(bytes.into_boxed_slice());
            let ptr = pinned.as_ptr() as *mut c_void;
            cb.synthesized.insert(u_format, ClipboardEntry { pinned });
            self.set_last_error(0);
            return ptr;
        }
        self.set_last_error(0);
        std::ptr::null_mut()
    }

    /// `SetClipboardData` copying guest data for `u_format` into the isolated in-memory clipboard.
    ///
    /// # Safety
    /// Caller must provide a valid `h_mem` pointer matching `u_format` or a `GlobalAlloc` block.
    pub unsafe fn set_clipboard_data(&self, u_format: u32, h_mem: *mut c_void) -> *mut c_void {
        self.record_call(USER32_DLL, "SetClipboardData", HleCallDisposition::Handled);
        if u_format == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        if h_mem.is_null() {
            let mut cb = self
                .clipboard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !cb.is_open {
                self.set_last_error(ERROR_CLIPBOARD_NOT_OPEN);
                return std::ptr::null_mut();
            }
            if !cb.formats.contains_key(&u_format) && cb.formats.len() >= MAX_CLIPBOARD_FORMATS {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return std::ptr::null_mut();
            }
            cb.formats.insert(u_format, None);
            cb.synthesized.clear();
            cb.sequence_number = cb.sequence_number.wrapping_add(1);
            let notify = if !cb.listeners.is_empty() {
                cb.listener_updates = cb.listener_updates.wrapping_add(1);
                cb.listeners.iter().copied().collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            drop(cb);
            if !notify.is_empty() {
                if let Some(wins) = self.windows() {
                    for hwnd in notify {
                        let _ =
                            wins.post_message(hwnd as u64, crate::window::WM_CLIPBOARDUPDATE, 0, 0);
                    }
                }
            }
            self.set_last_error(0);
            return std::ptr::null_mut();
        }
        if !is_valid_guest_ptr(h_mem) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let Some(bytes) = (unsafe { read_clipboard_payload(u_format, h_mem) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        };
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !cb.is_open {
            self.set_last_error(ERROR_CLIPBOARD_NOT_OPEN);
            return std::ptr::null_mut();
        }
        if !cb.formats.contains_key(&u_format) && cb.formats.len() >= MAX_CLIPBOARD_FORMATS {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let pinned = Pin::new(bytes.into_boxed_slice());
        cb.formats.insert(u_format, Some(ClipboardEntry { pinned }));
        if u_format == CF_TEXT || u_format == CF_UNICODETEXT {
            cb.synthesized.remove(&CF_TEXT);
            cb.synthesized.remove(&CF_UNICODETEXT);
        }
        cb.sequence_number = cb.sequence_number.wrapping_add(1);
        let notify = if !cb.listeners.is_empty() {
            cb.listener_updates = cb.listener_updates.wrapping_add(1);
            cb.listeners.iter().copied().collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        drop(cb);
        if !notify.is_empty() {
            if let Some(wins) = self.windows() {
                for hwnd in notify {
                    let _ = wins.post_message(hwnd as u64, crate::window::WM_CLIPBOARDUPDATE, 0, 0);
                }
            }
        }
        self.set_last_error(0);
        h_mem
    }

    /// `GetClipboardOwner` returning the HWND that owns the current clipboard contents.
    pub fn get_clipboard_owner(&self) -> *mut c_void {
        self.record_call(USER32_DLL, "GetClipboardOwner", HleCallDisposition::Handled);
        let cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cb.owner_hwnd as usize as *mut c_void
    }

    /// `GetOpenClipboardWindow` returning the HWND that currently holds the clipboard open.
    pub fn get_open_clipboard_window(&self) -> *mut c_void {
        self.record_call(
            USER32_DLL,
            "GetOpenClipboardWindow",
            HleCallDisposition::Handled,
        );
        let cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cb.is_open {
            cb.owner_hwnd as usize as *mut c_void
        } else {
            std::ptr::null_mut()
        }
    }

    /// `AddClipboardFormatListener` registering an HWND for clipboard update notifications.
    pub fn add_clipboard_format_listener(&self, hwnd: *mut c_void) -> i32 {
        self.record_call(
            USER32_DLL,
            "AddClipboardFormatListener",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cb.listeners.len() >= MAX_CLIPBOARD_LISTENERS || !cb.listeners.insert(hwnd as usize) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.set_last_error(0);
        1
    }

    /// `RemoveClipboardFormatListener` unregistering an HWND from clipboard notifications.
    pub fn remove_clipboard_format_listener(&self, hwnd: *mut c_void) -> i32 {
        self.record_call(
            USER32_DLL,
            "RemoveClipboardFormatListener",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !cb.listeners.remove(&(hwnd as usize)) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.set_last_error(0);
        1
    }

    /// Returns the unified clipboard sequence number.
    #[must_use]
    pub fn clipboard_sequence_number(&self) -> u32 {
        self.clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sequence_number
    }

    /// Returns whether `format` is available directly or via `CF_TEXT` <-> `CF_UNICODETEXT` synthesis.
    #[must_use]
    pub fn clipboard_has_format(&self, format: u32) -> bool {
        if format == 0 {
            return false;
        }
        let cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cb.formats.contains_key(&format) {
            return true;
        }
        match format {
            CF_TEXT => cb.formats.contains_key(&CF_UNICODETEXT),
            CF_UNICODETEXT => cb.formats.contains_key(&CF_TEXT),
            _ => false,
        }
    }

    /// Returns all sorted clipboard formats available directly or via synthesis.
    #[must_use]
    pub fn clipboard_available_formats(&self) -> Vec<u32> {
        let cb = self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut set: BTreeSet<u32> = cb.formats.keys().copied().collect();
        if set.contains(&CF_UNICODETEXT) {
            set.insert(CF_TEXT);
        }
        if set.contains(&CF_TEXT) {
            set.insert(CF_UNICODETEXT);
        }
        set.into_iter().collect()
    }

    /// Returns the number of update notifications recorded for registered listeners.
    #[must_use]
    pub fn clipboard_listener_updates(&self) -> u64 {
        self.clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .listener_updates
    }

    /// Resets clipboard state for isolated unit tests.
    #[cfg(test)]
    pub(crate) fn reset_clipboard_for_test(&self) {
        *self
            .clipboard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = ClipboardState::default();
    }

    /// `LoadCursorW` mapping system resource IDs and named cursor strings to deterministic handles.
    ///
    /// # Safety
    /// Caller must pass an `MAKEINTRESOURCEW` integer ID (`<= 0xFFFF`) or a valid UTF-16LE string.
    pub unsafe fn load_cursor_w(
        &self,
        _h_instance: *mut c_void,
        lp_cursor_name: *const u16,
    ) -> *mut c_void {
        self.record_call(USER32_DLL, "LoadCursorW", HleCallDisposition::Handled);
        if lp_cursor_name.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let raw = lp_cursor_name as usize;
        if raw <= 0xFFFF {
            self.set_last_error(0);
            return (CURSOR_HANDLE_BASE + raw) as *mut c_void;
        }
        let Some(name) = (unsafe { read_wstr_bounded(lp_cursor_name, 256) }) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        };
        if name.is_empty() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let mut map = self
            .named_cursors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let handle = *map
            .entry(name)
            .or_insert_with(|| self.next_named_cursor.fetch_add(1, Ordering::Relaxed));
        self.set_last_error(0);
        handle as *mut c_void
    }

    /// `SetCursor` replacing the active cursor handle and returning the previous cursor handle.
    pub fn set_cursor(&self, h_cursor: *mut c_void) -> *mut c_void {
        self.record_call(USER32_DLL, "SetCursor", HleCallDisposition::Handled);
        self.current_cursor
            .swap(h_cursor as usize, Ordering::AcqRel) as *mut c_void
    }

    /// `GetCursor` returning the handle most recently passed to `SetCursor`.
    pub fn get_cursor(&self) -> *mut c_void {
        self.record_call(USER32_DLL, "GetCursor", HleCallDisposition::Handled);
        self.current_cursor.load(Ordering::Acquire) as *mut c_void
    }

    /// `ShowCursor` updating and returning the Win32 cursor display counter (`0` initially).
    pub fn show_cursor(&self, b_show: i32) -> i32 {
        self.record_call(USER32_DLL, "ShowCursor", HleCallDisposition::Handled);
        let delta = if b_show != 0 { 1 } else { -1 };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showcursor
        self.change_cursor(|cursor| {
            cursor.display_count = cursor.display_count.saturating_add(delta);
            cursor.display_count
        })
    }

    /// `ClipCursor` storing or clearing the virtual cursor confinement rectangle.
    ///
    /// # Safety
    /// Caller must provide a valid `[i32; 4]` pointer when non-null.
    pub unsafe fn clip_cursor(&self, lp_rect: *const [i32; 4]) -> i32 {
        self.record_call(USER32_DLL, "ClipCursor", HleCallDisposition::Handled);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-clipcursor
        let clip = if lp_rect.is_null() {
            None
        } else {
            if !is_valid_guest_ptr(lp_rect) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: The caller supplies one readable RECT for a non-null request.
            let rect = unsafe { std::ptr::read_unaligned(lp_rect) };
            if rect[0] > rect[2] || rect[1] > rect[3] {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            Some(rect)
        };
        let result = self.change_cursor(|cursor| {
            cursor.clip = clip;
            1
        });
        self.set_last_error(if result == 0 { ERROR_ACCESS_DENIED } else { 0 });
        result
    }

    /// `GetKeyNameTextW` translating a `WM_KEYDOWN` `lParam` scan code into a key name.
    ///
    /// # Safety
    /// Caller must pass a writable UTF-16LE buffer of at least `cch_size` elements.
    pub unsafe fn get_key_name_text_w(
        &self,
        l_param: i32,
        lp_string: *mut u16,
        cch_size: i32,
    ) -> i32 {
        self.record_call(USER32_DLL, "GetKeyNameTextW", HleCallDisposition::Handled);
        if cch_size <= 0 || !is_valid_guest_ptr(lp_string) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let vsc = ((l_param >> 16) & 0xFF) as u8;
        let extended = (l_param & (1 << 24)) != 0;
        let dont_care = (l_param & (1 << 25)) != 0;
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeynametextw
        // Letter names follow the current VK even on layouts where the
        // same position used to carry punctuation (French M).
        let layout = self.keyboard.current_layout(self.keyboard.current_tid());
        let scan = u16::from(vsc) | if extended { 0xe000 } else { 0 };
        let vk = layout.virtual_key(scan);
        let printable = vk.and_then(|vk| layout.key_name(scan, vk));
        let mut buf = [0; 4];
        let name: &str = if printable == Some(' ') && scan == 0x39 {
            "Space"
        } else if let Some(c) = printable {
            c.encode_utf8(&mut buf)
        } else if layout.profile.is_some()
            && al_rhi::wsi_presenter::KeyboardProfile::is_printable_scan(scan)
        {
            self.set_last_error(0);
            return 0;
        } else if extended && vk == Some(13) {
            "Num Enter"
        } else if let Some(f @ 0x7c..=0x87) = vk {
            [
                "F13", "F14", "F15", "F16", "F17", "F18", "F19", "F20", "F21", "F22", "F23", "F24",
            ][usize::from(f - 0x7c)]
        } else if let Some(name) = key_name_from_scancode(vsc, extended, dont_care) {
            name
        } else {
            self.set_last_error(0);
            return 0;
        };
        let mut copy_len = 0;
        for c in name.chars() {
            if copy_len + c.len_utf16() >= cch_size as usize {
                break;
            }
            for &mut unit in c.encode_utf16(&mut [0; 2]) {
                // SAFETY: Each write stays inside the caller's declared buffer.
                unsafe { *lp_string.add(copy_len) = unit };
                copy_len += 1;
            }
        }
        // SAFETY: The loop reserves the last unit for the terminator.
        unsafe { *lp_string.add(copy_len) = 0 };
        self.set_last_error(0);
        copy_len as i32
    }

    /// `MapVirtualKeyW` converting between virtual keys, scan codes, and unshifted characters.
    pub fn map_virtual_key_w(&self, u_code: u32, u_map_type: u32) -> u32 {
        self.record_call(USER32_DLL, "MapVirtualKeyW", HleCallDisposition::Handled);
        let layout = self.keyboard.current_layout(self.keyboard.current_tid());
        super::keyboard::map(u_code, u_map_type, &layout)
    }

    /// `VkKeyScanW` translating a UTF-16 character to a virtual-key code and shift state.
    pub fn vk_key_scan_w(&self, ch: u16) -> i16 {
        self.record_call(USER32_DLL, "VkKeyScanW", HleCallDisposition::Handled);
        let layout = self.keyboard.current_layout(self.keyboard.current_tid());
        super::keyboard::scan_character(ch, &layout, false)
    }

    /// `ToUnicode` translating a virtual key and 256-byte keyboard state to UTF-16LE output.
    ///
    /// # Safety
    /// Caller must provide a readable 256-byte `lp_key_state` and writable `pwsz_buff`.
    pub unsafe fn to_unicode(
        &self,
        w_virt_key: u32,
        w_scan_code: u32,
        lp_key_state: *const u8,
        pwsz_buff: *mut u16,
        cch_buff: i32,
        w_flags: u32,
    ) -> i32 {
        self.record_call(USER32_DLL, "ToUnicode", HleCallDisposition::Handled);
        if cch_buff <= 0 || !is_valid_guest_ptr(pwsz_buff) || !is_valid_guest_ptr(lp_key_state) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.set_last_error(0);
        // SAFETY: Both pointers and the positive output capacity were checked above.
        unsafe {
            self.keyboard.unicode(
                w_virt_key,
                w_scan_code,
                lp_key_state,
                pwsz_buff,
                cch_buff,
                w_flags,
                0,
            )
        }
    }

    /// `GetKeyboardState` filling a 256-byte virtual key state snapshot.
    ///
    /// # Safety
    /// Caller must provide a writable 256-byte buffer in `lp_key_state`.
    pub unsafe fn get_keyboard_state(&self, lp_key_state: *mut u8) -> i32 {
        self.record_call(USER32_DLL, "GetKeyboardState", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_key_state) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        poll_window_input();
        let mut out = *self
            .key_overrides
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(windows) = self.windows() {
            out = windows.keyboard_state();
        }
        if ((out[VK_LSHIFT as usize] | out[VK_RSHIFT as usize]) & 0x80) != 0 {
            out[VK_SHIFT as usize] |= 0x80;
        }
        if ((out[VK_LCONTROL as usize] | out[VK_RCONTROL as usize]) & 0x80) != 0 {
            out[VK_CONTROL as usize] |= 0x80;
        }
        if ((out[VK_LMENU as usize] | out[VK_RMENU as usize]) & 0x80) != 0 {
            out[VK_MENU as usize] |= 0x80;
        }
        unsafe {
            ptr::copy_nonoverlapping(out.as_ptr(), lp_key_state, 256);
        }
        self.set_last_error(0);
        1
    }

    /// `GetWindowLongPtrW` reading per-window properties and styles.
    pub fn get_window_long_ptr_w(&self, hwnd: *mut c_void, n_index: i32) -> isize {
        self.record_call(USER32_DLL, "GetWindowLongPtrW", HleCallDisposition::Handled);
        let h = hwnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if let Some(&val) = self
            .window_long_ptrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h, n_index))
        {
            self.set_last_error(0);
            return val;
        }
        self.set_last_error(0);
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(h) {
                return match n_index {
                    GWL_STYLE => st.style as isize,
                    GWL_EXSTYLE => st.ex_style as isize,
                    _ => 0,
                };
            }
        }
        0
    }

    /// `SetWindowLongPtrW` storing per-window properties and returning the previous value.
    pub fn set_window_long_ptr_w(
        &self,
        hwnd: *mut c_void,
        n_index: i32,
        dw_new_long: isize,
    ) -> isize {
        self.record_call(USER32_DLL, "SetWindowLongPtrW", HleCallDisposition::Handled);
        let h = hwnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        let prev = self
            .window_long_ptrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((h, n_index), dw_new_long)
            .unwrap_or_else(|| {
                self.windows()
                    .and_then(|w| w.window_state(h))
                    .map_or(0, |st| match n_index {
                        GWL_STYLE => st.style as isize,
                        GWL_EXSTYLE => st.ex_style as isize,
                        _ => 0,
                    })
            });
        self.set_last_error(0);
        prev
    }

    /// `SetWindowPos` updating window position and size.
    pub fn set_window_pos(
        &self,
        hwnd: *mut c_void,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        u_flags: u32,
    ) -> i32 {
        self.record_call(USER32_DLL, "SetWindowPos", HleCallDisposition::Handled);
        let h = hwnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        self.note_window_pos(h, x, y, cx, cy, u_flags);
        if (u_flags & SWP_NOSIZE) == 0 && cx > 0 && cy > 0 {
            if let Some(wins) = self.windows() {
                let rec = self
                    .attached_recorder
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let applied = wins.request_client_resize(
                    h,
                    cx as u32,
                    cy as u32,
                    rec.as_deref().unwrap_or(&self.fallback_recorder),
                );
                #[cfg(target_os = "linux")]
                if applied && wins.owns_virtual_windows() {
                    al_rhi::update_linux_virtual_hwnd_extent(h, cx as u32, cy as u32);
                }
                #[cfg(not(target_os = "linux"))]
                let _ = applied;
            }
        }
        self.set_last_error(0);
        1
    }

    /// `GetClientRect` writing `[0, 0, width, height]` for `hwnd`.
    ///
    /// # Safety
    /// Caller must provide a valid writable `[i32; 4]` pointer.
    pub unsafe fn get_client_rect(&self, hwnd: *mut c_void, lp_rect: *mut [i32; 4]) -> i32 {
        self.record_call(USER32_DLL, "GetClientRect", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_rect) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = hwnd as usize as u64;
        if !self.is_known_window(h) {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        if let Some(wins) = self.windows() {
            if let Some(st) = wins.window_state(h) {
                if st.minimized {
                    unsafe { ptr::write_unaligned(lp_rect, [0, 0, 0, 0]) };
                    self.set_last_error(0);
                    return 1;
                }
            }
        }
        if let Some((w, h_px)) = al_rhi::query_external_hwnd_client_extent(h) {
            unsafe { ptr::write_unaligned(lp_rect, [0, 0, w as i32, h_px as i32]) };
            self.set_last_error(0);
            return 1;
        }
        let Some(rect) = self.window_rect_for(h) else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        };
        let w = rect[2].saturating_sub(rect[0]).max(0);
        let h_px = rect[3].saturating_sub(rect[1]).max(0);
        unsafe { ptr::write_unaligned(lp_rect, [0, 0, w, h_px]) };
        self.set_last_error(0);
        1
    }

    /// `GetWindowRect` writing `[left, top, right, bottom]` in screen coordinates for `hwnd`.
    ///
    /// # Safety
    /// Caller must provide a valid writable `[i32; 4]` pointer.
    pub unsafe fn get_window_rect(&self, hwnd: *mut c_void, lp_rect: *mut [i32; 4]) -> i32 {
        self.record_call(USER32_DLL, "GetWindowRect", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_rect) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = hwnd as usize as u64;
        let Some(rect) = self.window_rect_for(h) else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        };
        unsafe { ptr::write_unaligned(lp_rect, rect) };
        self.set_last_error(0);
        1
    }

    /// Returns the cumulative screen-space client origin `(x, y)` for `hwnd`, if known.
    #[must_use]
    pub fn window_screen_origin(&self, hwnd: u64) -> Option<(i32, i32)> {
        let hook = *ACTIVE_SCREEN_ORIGIN_HOOK
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(f) = hook {
            if let Some(origin) = f(hwnd) {
                return Some(origin);
            }
        }
        self.window_rect_for(hwnd).map(|r| (r[0], r[1]))
    }

    /// `ScreenToClient` converting screen coordinates in `*lp_point` relative to `hwnd`'s origin.
    ///
    /// # Safety
    /// Caller must provide a valid writable `[i32; 2]` pointer.
    pub unsafe fn screen_to_client(&self, hwnd: *mut c_void, lp_point: *mut [i32; 2]) -> i32 {
        self.record_call(USER32_DLL, "ScreenToClient", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(lp_point) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let h = hwnd as usize as u64;
        let Some((ox, oy)) = self.window_screen_origin(h) else {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        };
        let mut pt = unsafe { ptr::read_unaligned(lp_point) };
        pt[0] = pt[0].saturating_sub(ox);
        pt[1] = pt[1].saturating_sub(oy);
        unsafe { ptr::write_unaligned(lp_point, pt) };
        self.set_last_error(0);
        1
    }

    /// `FlashWindowEx` updating tracked window flash state and returning prior state.
    ///
    /// # Safety
    /// Caller must pass a readable `FLASHWINFO` pointer.
    pub unsafe fn flash_window_ex(&self, pfwi: *const c_void) -> i32 {
        self.record_call(USER32_DLL, "FlashWindowEx", HleCallDisposition::Handled);
        if !is_valid_guest_ptr(pfwi) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let info = unsafe { ptr::read_unaligned(pfwi.cast::<FlashWindowInfo>()) };
        if info.cb_size != std::mem::size_of::<FlashWindowInfo>() as u32
            || (info.dw_flags & !0x0000_000F) != 0
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if info.hwnd.is_null() {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return 0;
        }
        let active = (info.dw_flags & 0x3) != 0;
        let prev = self
            .flash_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(info.hwnd as usize as u64, active)
            .unwrap_or(false);
        self.set_last_error(0);
        i32::from(prev)
    }

    /// `GetSystemMetrics` returning virtual display and chrome metrics at default 96 DPI.
    pub fn get_system_metrics(&self, n_index: i32) -> i32 {
        self.record_call(USER32_DLL, "GetSystemMetrics", HleCallDisposition::Handled);
        system_metrics_for_dpi_impl(n_index, DEFAULT_DPI)
    }

    /// `GetSystemMetricsForDpi` scaling DPI-sensitive system metrics against `dpi`.
    pub fn get_system_metrics_for_dpi(&self, n_index: i32, dpi: u32) -> i32 {
        self.record_call(
            USER32_DLL,
            "GetSystemMetricsForDpi",
            HleCallDisposition::Handled,
        );
        if dpi == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.set_last_error(0);
        system_metrics_for_dpi_impl(n_index, dpi)
    }
}

// ---- Helper functions ----

fn has_unsafe_path_escape(path: &str) -> bool {
    super::human_cpp_batch18::is_unsafe_win32_path(path)
}

fn format_final_path_for_win32(host_path: &std::path::Path, vol_mode: u32) -> String {
    let raw = host_path.to_string_lossy();
    let stripped = super::human_cpp_batch20::strip_final_path_prefix(&raw);
    let win_slashes = stripped.replace('/', "\\");
    let has_drive = win_slashes.len() >= 2
        && win_slashes.as_bytes()[0].is_ascii_alphabetic()
        && win_slashes.as_bytes()[1] == b':';
    let rel_leading_backslash = if has_drive {
        let no_drive = &win_slashes[2..];
        if no_drive.starts_with('\\') {
            no_drive.to_owned()
        } else {
            format!("\\{no_drive}")
        }
    } else if win_slashes.starts_with('\\') {
        win_slashes.clone()
    } else {
        format!("\\{win_slashes}")
    };

    match vol_mode {
        VOLUME_NAME_GUID => {
            format!(r"\\?\Volume{{00000000-0000-0000-0000-000000000001}}{rel_leading_backslash}")
        }
        VOLUME_NAME_NT => format!(r"\Device\HarddiskVolume1{rel_leading_backslash}"),
        VOLUME_NAME_NONE => rel_leading_backslash,
        // Preserve unmapped host POSIX paths under `\\?\` (e.g. `\\?\\tmp\file`) instead of
        // synthesizing an unmounted `Z:` drive letter so `CreateFileW` round-trips cleanly.
        _ if has_drive => format!(r"\\?\{win_slashes}"),
        _ => format!(r"\\?\{rel_leading_backslash}"),
    }
}

fn io_err_to_win32(err: &std::io::Error) -> u32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        _ => ERROR_INVALID_PARAMETER,
    }
}

fn is_valid_bcp47_tag(tag: &str) -> bool {
    if tag.len() > 85 || tag.is_empty() {
        return false;
    }
    tag.split('-').all(|seg| {
        !seg.is_empty() && seg.len() <= 8 && seg.bytes().all(|b| b.is_ascii_alphanumeric())
    })
}

fn locale_number_value(locale_tag: &str, base_type: u32) -> Option<u32> {
    let is_neutral = locale_tag.is_empty();
    match base_type {
        0x0001 => Some(if is_neutral { 0x007F } else { 0x0409 }), // LOCALE_ILANGUAGE
        0x000B => Some(437),                                      // LOCALE_IDEFAULTCODEPAGE
        0x1004 => Some(1252),                                     // LOCALE_IDEFAULTANSICODEPAGE
        0x100C => Some(6),                                        // LOCALE_IFIRSTDAYOFWEEK (Sunday)
        0x000D => Some(u32::from(!is_neutral)),                   // LOCALE_IMEASURE
        0x0070 => Some(0),                                        // LOCALE_IREADINGLAYOUT (LTR)
        0x100B => Some(2),                                        // LOCALE_IDIGITS
        0x0011 => Some(1),                                        // LOCALE_INEGNUMBER
        _ => None,
    }
}

fn locale_string_value(locale_tag: &str, base_type: u32) -> Option<String> {
    if locale_tag.is_empty() {
        return match base_type {
            0x005C => Some(String::new()),
            0x0059 => Some("iv".to_owned()),
            0x005A => Some(String::new()),
            0x0002 | 0x005E | 0x1001 => Some("Invariant Language".to_owned()),
            0x1002 => Some("Invariant Country".to_owned()),
            0x0001 => Some("007F".to_owned()),
            0x000B => Some("437".to_owned()),
            0x1004 => Some("1252".to_owned()),
            0x000C | 0x000F => Some(",".to_owned()),
            0x000D => Some("0".to_owned()),
            0x000E => Some(".".to_owned()),
            0x0014 => Some("¤".to_owned()),
            0x001D => Some("/".to_owned()),
            0x001E => Some(":".to_owned()),
            0x001F => Some("MM/dd/yyyy".to_owned()),
            0x0020 => Some("dddd, dd MMMM yyyy".to_owned()),
            0x1003 => Some("HH:mm:ss".to_owned()),
            0x0079 => Some("HH:mm".to_owned()),
            0x100C => Some("6".to_owned()),
            0x0070 => Some("0".to_owned()),
            _ => None,
        };
    }

    let (lang, region) = match locale_tag.split_once('-') {
        Some((l, r)) => (l, r),
        None => (locale_tag, "US"),
    };
    let res = match base_type {
        0x005C => locale_tag.to_owned(),       // LOCALE_SNAME
        0x0059 => lang.to_ascii_lowercase(),   // LOCALE_SISO639LANGNAME
        0x005A => region.to_ascii_uppercase(), // LOCALE_SISO3166CTRYNAME
        0x0002 | 0x005E => "English (United States)".to_owned(), // LOCALE_SLOCALIZEDDISPLAYNAME
        0x1001 | 0x0004 => "English".to_owned(), // LOCALE_SENGLISHLANGUAGENAME
        0x1002 | 0x0008 => "United States".to_owned(), // LOCALE_SENGLISHCOUNTRYNAME
        0x0001 => "0409".to_owned(),           // LOCALE_ILANGUAGE
        0x000B => "437".to_owned(),            // LOCALE_IDEFAULTCODEPAGE
        0x1004 => "1252".to_owned(),           // LOCALE_IDEFAULTANSICODEPAGE
        0x000C | 0x000F => ",".to_owned(),     // LOCALE_SLIST / LOCALE_STHOUSAND
        0x000D => "1".to_owned(),              // LOCALE_IMEASURE
        0x000E => ".".to_owned(),              // LOCALE_SDECIMAL
        0x0014 => "$".to_owned(),              // LOCALE_SCURRENCY
        0x001D => "/".to_owned(),              // LOCALE_SDATE
        0x001E => ":".to_owned(),              // LOCALE_STIME
        0x001F => "M/d/yyyy".to_owned(),       // LOCALE_SSHORTDATE
        0x0020 => "dddd, MMMM d, yyyy".to_owned(), // LOCALE_SLONGDATE
        0x1003 => "h:mm:ss tt".to_owned(),     // LOCALE_STIMEFORMAT
        0x0079 => "h:mm tt".to_owned(),        // LOCALE_SSHORTTIME
        0x100C => "6".to_owned(),              // LOCALE_IFIRSTDAYOFWEEK
        0x0070 => "0".to_owned(),              // LOCALE_IREADINGLAYOUT
        0x002A..=0x0030 => {
            const DAYS: [&str; 7] = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ];
            DAYS[(base_type - 0x002A) as usize].to_owned()
        }
        0x0038..=0x0043 => {
            const MONTHS: [&str; 12] = [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ];
            MONTHS[(base_type - 0x0038) as usize].to_owned()
        }
        _ => return None,
    };
    Some(res)
}

unsafe fn read_clipboard_payload(u_format: u32, h_mem: *mut c_void) -> Option<Vec<u8>> {
    if let Some(sz) = active_hooks().and_then(|hk| (hk.heap_alloc_size)(h_mem.cast_const())) {
        let clamped = sz.min(16 * 1024 * 1024);
        let mut out = vec![0u8; clamped];
        unsafe {
            ptr::copy_nonoverlapping(h_mem.cast::<u8>(), out.as_mut_ptr(), clamped);
        }
        return Some(out);
    }
    match u_format {
        CF_UNICODETEXT => {
            let mut out = Vec::new();
            let p = h_mem.cast::<u16>();
            for i in 0..(2 * 1024 * 1024) {
                let u = unsafe { ptr::read_unaligned(p.add(i)) };
                out.extend_from_slice(&u.to_le_bytes());
                if u == 0 {
                    return Some(out);
                }
            }
            None
        }
        CF_TEXT | CF_OEMTEXT => {
            let mut out = Vec::new();
            let p = h_mem.cast::<u8>();
            for i in 0..(4 * 1024 * 1024) {
                let b = unsafe { ptr::read_unaligned(p.add(i)) };
                out.push(b);
                if b == 0 {
                    return Some(out);
                }
            }
            None
        }
        CF_DIB => {
            let p = h_mem.cast::<u8>();
            let bi_size = unsafe { ptr::read_unaligned(p.cast::<u32>()) } as usize;
            if !(40..=1024).contains(&bi_size) {
                return None;
            }
            let img_size = unsafe { ptr::read_unaligned(p.add(20).cast::<u32>()) } as usize;
            let total = bi_size.saturating_add(img_size).min(16 * 1024 * 1024);
            let mut out = vec![0u8; total];
            unsafe {
                ptr::copy_nonoverlapping(p, out.as_mut_ptr(), total);
            }
            Some(out)
        }
        0xC000..=0xFFFF => {
            let mut out = Vec::new();
            let p = h_mem.cast::<u8>();
            for i in 0..(1024 * 1024) {
                let b = unsafe { ptr::read_unaligned(p.add(i)) };
                out.push(b);
                if b == 0 {
                    return Some(out);
                }
            }
            None
        }
        _ => None,
    }
}

fn utf16le_bytes_to_ansi_z(src: &[u8]) -> Vec<u8> {
    let mut units = Vec::with_capacity(src.len() / 2);
    for chunk in src.chunks_exact(2) {
        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    let text = String::from_utf16_lossy(&units);
    let mut out = text.into_bytes();
    out.push(0);
    out
}

fn ansi_bytes_to_utf16le_z(src: &[u8]) -> Vec<u8> {
    let nul = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    let text = String::from_utf8_lossy(&src[..nul]);
    let mut out = Vec::with_capacity((text.len() + 1) * 2);
    for u in text.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[derive(Clone, Copy)]
struct KeySpec {
    vk: u16,
    vsc: u8,
    extended: bool,
    unshifted: Option<char>,
    shifted: Option<char>,
    name: &'static str,
}

const KEY_SPECS: &[KeySpec] = &[
    KeySpec {
        vk: VK_ESCAPE,
        vsc: 0x01,
        extended: false,
        unshifted: Some('\x1B'),
        shifted: Some('\x1B'),
        name: "Esc",
    },
    KeySpec {
        vk: b'1' as u16,
        vsc: 0x02,
        extended: false,
        unshifted: Some('1'),
        shifted: Some('!'),
        name: "1",
    },
    KeySpec {
        vk: b'2' as u16,
        vsc: 0x03,
        extended: false,
        unshifted: Some('2'),
        shifted: Some('@'),
        name: "2",
    },
    KeySpec {
        vk: b'3' as u16,
        vsc: 0x04,
        extended: false,
        unshifted: Some('3'),
        shifted: Some('#'),
        name: "3",
    },
    KeySpec {
        vk: b'4' as u16,
        vsc: 0x05,
        extended: false,
        unshifted: Some('4'),
        shifted: Some('$'),
        name: "4",
    },
    KeySpec {
        vk: b'5' as u16,
        vsc: 0x06,
        extended: false,
        unshifted: Some('5'),
        shifted: Some('%'),
        name: "5",
    },
    KeySpec {
        vk: b'6' as u16,
        vsc: 0x07,
        extended: false,
        unshifted: Some('6'),
        shifted: Some('^'),
        name: "6",
    },
    KeySpec {
        vk: b'7' as u16,
        vsc: 0x08,
        extended: false,
        unshifted: Some('7'),
        shifted: Some('&'),
        name: "7",
    },
    KeySpec {
        vk: b'8' as u16,
        vsc: 0x09,
        extended: false,
        unshifted: Some('8'),
        shifted: Some('*'),
        name: "8",
    },
    KeySpec {
        vk: b'9' as u16,
        vsc: 0x0A,
        extended: false,
        unshifted: Some('9'),
        shifted: Some('('),
        name: "9",
    },
    KeySpec {
        vk: b'0' as u16,
        vsc: 0x0B,
        extended: false,
        unshifted: Some('0'),
        shifted: Some(')'),
        name: "0",
    },
    KeySpec {
        vk: VK_OEM_MINUS,
        vsc: 0x0C,
        extended: false,
        unshifted: Some('-'),
        shifted: Some('_'),
        name: "-",
    },
    KeySpec {
        vk: VK_OEM_PLUS,
        vsc: 0x0D,
        extended: false,
        unshifted: Some('='),
        shifted: Some('+'),
        name: "=",
    },
    KeySpec {
        vk: VK_BACK,
        vsc: 0x0E,
        extended: false,
        unshifted: Some('\x08'),
        shifted: Some('\x08'),
        name: "Backspace",
    },
    KeySpec {
        vk: VK_TAB,
        vsc: 0x0F,
        extended: false,
        unshifted: Some('\t'),
        shifted: Some('\t'),
        name: "Tab",
    },
    KeySpec {
        vk: b'Q' as u16,
        vsc: 0x10,
        extended: false,
        unshifted: Some('q'),
        shifted: Some('Q'),
        name: "Q",
    },
    KeySpec {
        vk: b'W' as u16,
        vsc: 0x11,
        extended: false,
        unshifted: Some('w'),
        shifted: Some('W'),
        name: "W",
    },
    KeySpec {
        vk: b'E' as u16,
        vsc: 0x12,
        extended: false,
        unshifted: Some('e'),
        shifted: Some('E'),
        name: "E",
    },
    KeySpec {
        vk: b'R' as u16,
        vsc: 0x13,
        extended: false,
        unshifted: Some('r'),
        shifted: Some('R'),
        name: "R",
    },
    KeySpec {
        vk: b'T' as u16,
        vsc: 0x14,
        extended: false,
        unshifted: Some('t'),
        shifted: Some('T'),
        name: "T",
    },
    KeySpec {
        vk: b'Y' as u16,
        vsc: 0x15,
        extended: false,
        unshifted: Some('y'),
        shifted: Some('Y'),
        name: "Y",
    },
    KeySpec {
        vk: b'U' as u16,
        vsc: 0x16,
        extended: false,
        unshifted: Some('u'),
        shifted: Some('U'),
        name: "U",
    },
    KeySpec {
        vk: b'I' as u16,
        vsc: 0x17,
        extended: false,
        unshifted: Some('i'),
        shifted: Some('I'),
        name: "I",
    },
    KeySpec {
        vk: b'O' as u16,
        vsc: 0x18,
        extended: false,
        unshifted: Some('o'),
        shifted: Some('O'),
        name: "O",
    },
    KeySpec {
        vk: b'P' as u16,
        vsc: 0x19,
        extended: false,
        unshifted: Some('p'),
        shifted: Some('P'),
        name: "P",
    },
    KeySpec {
        vk: VK_OEM_4,
        vsc: 0x1A,
        extended: false,
        unshifted: Some('['),
        shifted: Some('{'),
        name: "[",
    },
    KeySpec {
        vk: VK_OEM_6,
        vsc: 0x1B,
        extended: false,
        unshifted: Some(']'),
        shifted: Some('}'),
        name: "]",
    },
    KeySpec {
        vk: VK_RETURN,
        vsc: 0x1C,
        extended: false,
        unshifted: Some('\r'),
        shifted: Some('\r'),
        name: "Enter",
    },
    KeySpec {
        vk: VK_LCONTROL,
        vsc: 0x1D,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Ctrl",
    },
    KeySpec {
        vk: VK_RCONTROL,
        vsc: 0x1D,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Right Ctrl",
    },
    KeySpec {
        vk: b'A' as u16,
        vsc: 0x1E,
        extended: false,
        unshifted: Some('a'),
        shifted: Some('A'),
        name: "A",
    },
    KeySpec {
        vk: b'S' as u16,
        vsc: 0x1F,
        extended: false,
        unshifted: Some('s'),
        shifted: Some('S'),
        name: "S",
    },
    KeySpec {
        vk: b'D' as u16,
        vsc: 0x20,
        extended: false,
        unshifted: Some('d'),
        shifted: Some('D'),
        name: "D",
    },
    KeySpec {
        vk: b'F' as u16,
        vsc: 0x21,
        extended: false,
        unshifted: Some('f'),
        shifted: Some('F'),
        name: "F",
    },
    KeySpec {
        vk: b'G' as u16,
        vsc: 0x22,
        extended: false,
        unshifted: Some('g'),
        shifted: Some('G'),
        name: "G",
    },
    KeySpec {
        vk: b'H' as u16,
        vsc: 0x23,
        extended: false,
        unshifted: Some('h'),
        shifted: Some('H'),
        name: "H",
    },
    KeySpec {
        vk: b'J' as u16,
        vsc: 0x24,
        extended: false,
        unshifted: Some('j'),
        shifted: Some('J'),
        name: "J",
    },
    KeySpec {
        vk: b'K' as u16,
        vsc: 0x25,
        extended: false,
        unshifted: Some('k'),
        shifted: Some('K'),
        name: "K",
    },
    KeySpec {
        vk: b'L' as u16,
        vsc: 0x26,
        extended: false,
        unshifted: Some('l'),
        shifted: Some('L'),
        name: "L",
    },
    KeySpec {
        vk: VK_OEM_1,
        vsc: 0x27,
        extended: false,
        unshifted: Some(';'),
        shifted: Some(':'),
        name: ";",
    },
    KeySpec {
        vk: VK_OEM_7,
        vsc: 0x28,
        extended: false,
        unshifted: Some('\''),
        shifted: Some('"'),
        name: "'",
    },
    KeySpec {
        vk: VK_OEM_3,
        vsc: 0x29,
        extended: false,
        unshifted: Some('`'),
        shifted: Some('~'),
        name: "`",
    },
    KeySpec {
        vk: VK_LSHIFT,
        vsc: 0x2A,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Shift",
    },
    KeySpec {
        vk: VK_OEM_5,
        vsc: 0x2B,
        extended: false,
        unshifted: Some('\\'),
        shifted: Some('|'),
        name: "\\",
    },
    KeySpec {
        vk: b'Z' as u16,
        vsc: 0x2C,
        extended: false,
        unshifted: Some('z'),
        shifted: Some('Z'),
        name: "Z",
    },
    KeySpec {
        vk: b'X' as u16,
        vsc: 0x2D,
        extended: false,
        unshifted: Some('x'),
        shifted: Some('X'),
        name: "X",
    },
    KeySpec {
        vk: b'C' as u16,
        vsc: 0x2E,
        extended: false,
        unshifted: Some('c'),
        shifted: Some('C'),
        name: "C",
    },
    KeySpec {
        vk: b'V' as u16,
        vsc: 0x2F,
        extended: false,
        unshifted: Some('v'),
        shifted: Some('V'),
        name: "V",
    },
    KeySpec {
        vk: b'B' as u16,
        vsc: 0x30,
        extended: false,
        unshifted: Some('b'),
        shifted: Some('B'),
        name: "B",
    },
    KeySpec {
        vk: b'N' as u16,
        vsc: 0x31,
        extended: false,
        unshifted: Some('n'),
        shifted: Some('N'),
        name: "N",
    },
    KeySpec {
        vk: b'M' as u16,
        vsc: 0x32,
        extended: false,
        unshifted: Some('m'),
        shifted: Some('M'),
        name: "M",
    },
    KeySpec {
        vk: VK_OEM_COMMA,
        vsc: 0x33,
        extended: false,
        unshifted: Some(','),
        shifted: Some('<'),
        name: ",",
    },
    KeySpec {
        vk: VK_OEM_PERIOD,
        vsc: 0x34,
        extended: false,
        unshifted: Some('.'),
        shifted: Some('>'),
        name: ".",
    },
    KeySpec {
        vk: VK_OEM_2,
        vsc: 0x35,
        extended: false,
        unshifted: Some('/'),
        shifted: Some('?'),
        name: "/",
    },
    KeySpec {
        vk: VK_DIVIDE,
        vsc: 0x35,
        extended: true,
        unshifted: Some('/'),
        shifted: Some('/'),
        name: "Num /",
    },
    KeySpec {
        vk: VK_RSHIFT,
        vsc: 0x36,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Right Shift",
    },
    KeySpec {
        vk: VK_MULTIPLY,
        vsc: 0x37,
        extended: false,
        unshifted: Some('*'),
        shifted: Some('*'),
        name: "Num *",
    },
    KeySpec {
        vk: VK_SNAPSHOT,
        vsc: 0x37,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Prnt Scrn",
    },
    KeySpec {
        vk: VK_LMENU,
        vsc: 0x38,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Alt",
    },
    KeySpec {
        vk: VK_RMENU,
        vsc: 0x38,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Right Alt",
    },
    KeySpec {
        vk: VK_SPACE,
        vsc: 0x39,
        extended: false,
        unshifted: Some(' '),
        shifted: Some(' '),
        name: "Space",
    },
    KeySpec {
        vk: VK_CAPITAL,
        vsc: 0x3A,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Caps Lock",
    },
    KeySpec {
        vk: 0x70,
        vsc: 0x3B,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F1",
    },
    KeySpec {
        vk: 0x71,
        vsc: 0x3C,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F2",
    },
    KeySpec {
        vk: 0x72,
        vsc: 0x3D,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F3",
    },
    KeySpec {
        vk: 0x73,
        vsc: 0x3E,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F4",
    },
    KeySpec {
        vk: 0x74,
        vsc: 0x3F,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F5",
    },
    KeySpec {
        vk: 0x75,
        vsc: 0x40,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F6",
    },
    KeySpec {
        vk: 0x76,
        vsc: 0x41,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F7",
    },
    KeySpec {
        vk: 0x77,
        vsc: 0x42,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F8",
    },
    KeySpec {
        vk: 0x78,
        vsc: 0x43,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F9",
    },
    KeySpec {
        vk: 0x79,
        vsc: 0x44,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F10",
    },
    KeySpec {
        vk: VK_PAUSE,
        vsc: 0x45,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Pause",
    },
    KeySpec {
        vk: VK_NUMLOCK,
        vsc: 0x45,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Num Lock",
    },
    KeySpec {
        vk: VK_SCROLL,
        vsc: 0x46,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "Scroll Lock",
    },
    KeySpec {
        vk: VK_NUMPAD7,
        vsc: 0x47,
        extended: false,
        unshifted: Some('7'),
        shifted: None,
        name: "Num 7",
    },
    KeySpec {
        vk: VK_HOME,
        vsc: 0x47,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Home",
    },
    KeySpec {
        vk: VK_NUMPAD8,
        vsc: 0x48,
        extended: false,
        unshifted: Some('8'),
        shifted: None,
        name: "Num 8",
    },
    KeySpec {
        vk: VK_UP,
        vsc: 0x48,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Up",
    },
    KeySpec {
        vk: VK_NUMPAD9,
        vsc: 0x49,
        extended: false,
        unshifted: Some('9'),
        shifted: None,
        name: "Num 9",
    },
    KeySpec {
        vk: VK_PRIOR,
        vsc: 0x49,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Page Up",
    },
    KeySpec {
        vk: VK_SUBTRACT,
        vsc: 0x4A,
        extended: false,
        unshifted: Some('-'),
        shifted: Some('-'),
        name: "Num -",
    },
    KeySpec {
        vk: VK_NUMPAD4,
        vsc: 0x4B,
        extended: false,
        unshifted: Some('4'),
        shifted: None,
        name: "Num 4",
    },
    KeySpec {
        vk: VK_LEFT,
        vsc: 0x4B,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Left",
    },
    KeySpec {
        vk: VK_NUMPAD5,
        vsc: 0x4C,
        extended: false,
        unshifted: Some('5'),
        shifted: None,
        name: "Num 5",
    },
    KeySpec {
        vk: VK_NUMPAD6,
        vsc: 0x4D,
        extended: false,
        unshifted: Some('6'),
        shifted: None,
        name: "Num 6",
    },
    KeySpec {
        vk: VK_RIGHT,
        vsc: 0x4D,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Right",
    },
    KeySpec {
        vk: VK_ADD,
        vsc: 0x4E,
        extended: false,
        unshifted: Some('+'),
        shifted: Some('+'),
        name: "Num +",
    },
    KeySpec {
        vk: VK_NUMPAD1,
        vsc: 0x4F,
        extended: false,
        unshifted: Some('1'),
        shifted: None,
        name: "Num 1",
    },
    KeySpec {
        vk: VK_END,
        vsc: 0x4F,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "End",
    },
    KeySpec {
        vk: VK_NUMPAD2,
        vsc: 0x50,
        extended: false,
        unshifted: Some('2'),
        shifted: None,
        name: "Num 2",
    },
    KeySpec {
        vk: VK_DOWN,
        vsc: 0x50,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Down",
    },
    KeySpec {
        vk: VK_NUMPAD3,
        vsc: 0x51,
        extended: false,
        unshifted: Some('3'),
        shifted: None,
        name: "Num 3",
    },
    KeySpec {
        vk: VK_NEXT,
        vsc: 0x51,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Page Down",
    },
    KeySpec {
        vk: VK_NUMPAD0,
        vsc: 0x52,
        extended: false,
        unshifted: Some('0'),
        shifted: None,
        name: "Num 0",
    },
    KeySpec {
        vk: VK_INSERT,
        vsc: 0x52,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Insert",
    },
    KeySpec {
        vk: VK_DECIMAL,
        vsc: 0x53,
        extended: false,
        unshifted: Some('.'),
        shifted: None,
        name: "Num Del",
    },
    KeySpec {
        vk: VK_DELETE,
        vsc: 0x53,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Delete",
    },
    KeySpec {
        vk: VK_OEM_102,
        vsc: 0x56,
        extended: false,
        unshifted: Some('\\'),
        shifted: Some('|'),
        name: "\\",
    },
    KeySpec {
        vk: 0x7A,
        vsc: 0x57,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F11",
    },
    KeySpec {
        vk: 0x7B,
        vsc: 0x58,
        extended: false,
        unshifted: None,
        shifted: None,
        name: "F12",
    },
    KeySpec {
        vk: VK_LWIN,
        vsc: 0x5B,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Left Windows",
    },
    KeySpec {
        vk: VK_RWIN,
        vsc: 0x5C,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Right Windows",
    },
    KeySpec {
        vk: VK_APPS,
        vsc: 0x5D,
        extended: true,
        unshifted: None,
        shifted: None,
        name: "Application",
    },
];

pub(crate) fn normalize_generic_vk(vk: u16) -> u16 {
    match vk {
        VK_LSHIFT | VK_RSHIFT => VK_SHIFT,
        VK_LCONTROL | VK_RCONTROL => VK_CONTROL,
        VK_LMENU | VK_RMENU => VK_MENU,
        other => other,
    }
}

fn find_key_by_vk(vk: u16) -> Option<&'static KeySpec> {
    let resolved = match vk {
        VK_SHIFT => VK_LSHIFT,
        VK_CONTROL => VK_LCONTROL,
        VK_MENU => VK_LMENU,
        other => other,
    };
    KEY_SPECS.iter().find(|k| k.vk == resolved)
}

fn key_name_from_scancode(vsc: u8, extended: bool, dont_care: bool) -> Option<&'static str> {
    if dont_care && vsc == 0x36 {
        return Some("Shift");
    }
    if dont_care && extended && matches!(vsc, 0x1D | 0x38) {
        return KEY_SPECS
            .iter()
            .find(|k| k.vsc == vsc && !k.extended)
            .map(|k| k.name);
    }
    KEY_SPECS
        .iter()
        .find(|k| k.vsc == vsc && k.extended == extended)
        .map(|k| k.name)
}

pub(super) fn translate_vk_to_char(w_virt_key: u32, key_state: &[u8; 256]) -> Option<char> {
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

    if ctrl && !alt {
        if (b'A' as u16..=b'Z' as u16).contains(&vk) {
            let code = (vk as u8) - b'A' + 1;
            return Some(code as char);
        }
        return None;
    }
    if (VK_NUMPAD0..=VK_NUMPAD9).contains(&vk) || vk == VK_DECIMAL {
        if !numlock || shift {
            return None;
        }
        return find_key_by_vk(vk).and_then(|k| k.unshifted);
    }
    let spec = find_key_by_vk(vk)?;
    if (b'A' as u16..=b'Z' as u16).contains(&vk) {
        return if shift ^ caps {
            spec.shifted
        } else {
            spec.unshifted
        };
    }
    if shift {
        spec.shifted
    } else {
        spec.unshifted
    }
}

fn scale_metric_for_dpi(base: i32, dpi: u32) -> i32 {
    if dpi == DEFAULT_DPI {
        base
    } else {
        ((i64::from(base) * i64::from(dpi) + i64::from(DEFAULT_DPI / 2)) / i64::from(DEFAULT_DPI))
            as i32
    }
}

fn system_metrics_for_dpi_impl(n_index: i32, dpi: u32) -> i32 {
    match n_index {
        0 => VIRTUAL_SCREEN_WIDTH,            // SM_CXSCREEN
        1 => VIRTUAL_SCREEN_HEIGHT,           // SM_CYSCREEN
        2 => scale_metric_for_dpi(17, dpi),   // SM_CXVSCROLL
        3 => scale_metric_for_dpi(17, dpi),   // SM_CYHSCROLL
        4 => scale_metric_for_dpi(23, dpi),   // SM_CYCAPTION
        5 => 1,                               // SM_CXBORDER
        6 => 1,                               // SM_CYBORDER
        7 => scale_metric_for_dpi(3, dpi),    // SM_CXFIXEDFRAME
        8 => scale_metric_for_dpi(3, dpi),    // SM_CYFIXEDFRAME
        11 => scale_metric_for_dpi(32, dpi),  // SM_CXICON
        12 => scale_metric_for_dpi(32, dpi),  // SM_CYICON
        13 => scale_metric_for_dpi(32, dpi),  // SM_CXCURSOR
        14 => scale_metric_for_dpi(32, dpi),  // SM_CYCURSOR
        15 => scale_metric_for_dpi(20, dpi),  // SM_CYMENU
        16 => VIRTUAL_SCREEN_WIDTH,           // SM_CXFULLSCREEN
        17 => VIRTUAL_SCREEN_HEIGHT,          // SM_CYFULLSCREEN
        19 => 1,                              // SM_MOUSEPRESENT
        23 => 0,                              // SM_SWAPBUTTON
        28 => scale_metric_for_dpi(136, dpi), // SM_CXMIN
        29 => scale_metric_for_dpi(39, dpi),  // SM_CYMIN
        30 => scale_metric_for_dpi(36, dpi),  // SM_CXSIZE
        31 => scale_metric_for_dpi(30, dpi),  // SM_CYSIZE
        32 => scale_metric_for_dpi(8, dpi),   // SM_CXFRAME / SM_CXSIZEFRAME
        33 => scale_metric_for_dpi(8, dpi),   // SM_CYFRAME / SM_CYSIZEFRAME
        34 => scale_metric_for_dpi(136, dpi), // SM_CXMINTRACK
        35 => scale_metric_for_dpi(39, dpi),  // SM_CYMINTRACK
        36 => 4,                              // SM_CXDOUBLECLK
        37 => 4,                              // SM_CYDOUBLECLK
        38 => scale_metric_for_dpi(75, dpi),  // SM_CXICONSPACING
        39 => scale_metric_for_dpi(75, dpi),  // SM_CYICONSPACING
        68 => 4,                              // SM_CXDRAG
        69 => 4,                              // SM_CYDRAG
        75 => 1,                              // SM_MOUSEWHEELPRESENT
        76 => 0,                              // SM_XVIRTUALSCREEN
        77 => 0,                              // SM_YVIRTUALSCREEN
        78 => VIRTUAL_SCREEN_WIDTH,           // SM_CXVIRTUALSCREEN
        79 => VIRTUAL_SCREEN_HEIGHT,          // SM_CYVIRTUALSCREEN
        80 => 1,                              // SM_CMONITORS
        81 => 1,                              // SM_SAMEDISPLAYFORMAT
        91 => 1,                              // SM_MOUSEHORIZONTALWHEELPRESENT
        92 => scale_metric_for_dpi(4, dpi),   // SM_CXPADDEDBORDER
        _ => 0,
    }
}

// ---- Win64 ABI Exports: kernel32.dll ----

win64_abi_fn!(hle_get_final_path_name_by_handle_w(
    h_file: *mut c_void,
    lpsz_file_path: *mut u16,
    cch_file_path: u32,
    dw_flags: u32,
) -> u32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .get_final_path_name_by_handle_w(h_file, lpsz_file_path, cch_file_path, dw_flags)
    }
});

win64_abi_fn!(hle_get_disk_free_space_ex_w(
    lp_directory_name: *const u16,
    lp_free_bytes_available_to_caller: *mut u64,
    lp_total_number_of_bytes: *mut u64,
    lp_total_number_of_free_bytes: *mut u64,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .get_disk_free_space_ex_w(
                lp_directory_name,
                lp_free_bytes_available_to_caller,
                lp_total_number_of_bytes,
                lp_total_number_of_free_bytes,
            )
    }
});

win64_abi_fn!(hle_k32_get_process_memory_info(
    process: *mut c_void,
    ppsmem_counters: *mut c_void,
    cb: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .k32_get_process_memory_info(process, ppsmem_counters, cb)
    }
});

win64_abi_fn!(hle_add_dll_directory(new_directory: *const u16) -> *mut c_void {
    unsafe { default_os_ext().godot_batch3.add_dll_directory(new_directory) }
});

win64_abi_fn!(hle_remove_dll_directory(cookie: *mut c_void) -> i32 {
    default_os_ext().godot_batch3.remove_dll_directory(cookie)
});

win64_abi_fn!(hle_create_pipe(
    h_read_pipe: *mut *mut c_void,
    h_write_pipe: *mut *mut c_void,
    lp_pipe_attributes: *mut c_void,
    n_size: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .create_pipe(h_read_pipe, h_write_pipe, lp_pipe_attributes, n_size)
    }
});

win64_abi_fn!(hle_get_locale_info_ex(
    lp_locale_name: *const u16,
    lc_type: u32,
    lp_lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .get_locale_info_ex(lp_locale_name, lc_type, lp_lc_data, cch_data)
    }
});

win64_abi_fn!(hle_get_user_default_locale_name(
    lp_locale_name: *mut u16,
    cch_locale_name: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .get_user_default_locale_name(lp_locale_name, cch_locale_name)
    }
});

win64_abi_fn!(hle_move_file_ex_w(
    lp_existing_file_name: *const u16,
    lp_new_file_name: *const u16,
    dw_flags: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .move_file_ex_w(lp_existing_file_name, lp_new_file_name, dw_flags)
    }
});

win64_abi_fn!(hle_power_create_request(context: *const c_void) -> *mut c_void {
    unsafe { default_os_ext().godot_batch3.power_create_request(context) }
});

win64_abi_fn!(hle_power_set_request(power_request: *mut c_void, request_type: u32) -> i32 {
    default_os_ext()
        .godot_batch3
        .power_set_request(power_request, request_type)
});

win64_abi_fn!(hle_power_clear_request(power_request: *mut c_void, request_type: u32) -> i32 {
    default_os_ext()
        .godot_batch3
        .power_clear_request(power_request, request_type)
});

// ---- Win64 ABI Exports: user32.dll ----

win64_abi_fn!(hle_open_clipboard(h_wnd_new_owner: *mut c_void) -> i32 {
    default_os_ext().godot_batch3.open_clipboard(h_wnd_new_owner)
});

win64_abi_fn!(hle_close_clipboard() -> i32 {
    default_os_ext().godot_batch3.close_clipboard()
});

win64_abi_fn!(hle_empty_clipboard() -> i32 {
    default_os_ext().godot_batch3.empty_clipboard()
});

win64_abi_fn!(hle_get_clipboard_data(u_format: u32) -> *mut c_void {
    default_os_ext().godot_batch3.get_clipboard_data(u_format)
});

win64_abi_fn!(hle_set_clipboard_data(u_format: u32, h_mem: *mut c_void) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_batch3
            .set_clipboard_data(u_format, h_mem)
    }
});

win64_abi_fn!(hle_load_cursor_w(h_instance: *mut c_void, lp_cursor_name: *const u16) -> *mut c_void {
    unsafe {
        default_os_ext()
            .godot_batch3
            .load_cursor_w(h_instance, lp_cursor_name)
    }
});

win64_abi_fn!(hle_set_cursor(h_cursor: *mut c_void) -> *mut c_void {
    default_os_ext().godot_batch3.set_cursor(h_cursor)
});

win64_abi_fn!(hle_get_cursor() -> *mut c_void {
    default_os_ext().godot_batch3.get_cursor()
});

win64_abi_fn!(hle_show_cursor(b_show: i32) -> i32 {
    default_os_ext().godot_batch3.show_cursor(b_show)
});

win64_abi_fn!(hle_clip_cursor(lp_rect: *const [i32; 4]) -> i32 {
    unsafe { default_os_ext().godot_batch3.clip_cursor(lp_rect) }
});

win64_abi_fn!(hle_get_key_name_text_w(
    l_param: i32,
    lp_string: *mut u16,
    cch_size: i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .get_key_name_text_w(l_param, lp_string, cch_size)
    }
});

win64_abi_fn!(hle_map_virtual_key_w(u_code: u32, u_map_type: u32) -> u32 {
    default_os_ext()
        .godot_batch3
        .map_virtual_key_w(u_code, u_map_type)
});

win64_abi_fn!(hle_vk_key_scan_w(ch: u16) -> i16 {
    default_os_ext().godot_batch3.vk_key_scan_w(ch)
});

win64_abi_fn!(hle_to_unicode(
    w_virt_key: u32,
    w_scan_code: u32,
    lp_key_state: *const u8,
    pwsz_buff: *mut u16,
    cch_buff: i32,
    w_flags: u32,
) -> i32 {
    unsafe {
        default_os_ext().godot_batch3.to_unicode(
            w_virt_key,
            w_scan_code,
            lp_key_state,
            pwsz_buff,
            cch_buff,
            w_flags,
        )
    }
});

win64_abi_fn!(hle_get_keyboard_state(lp_key_state: *mut u8) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch3
            .get_keyboard_state(lp_key_state)
    }
});

win64_abi_fn!(hle_get_window_long_ptr_w(hwnd: *mut c_void, n_index: i32) -> isize {
    default_os_ext()
        .godot_batch3
        .get_window_long_ptr_w(hwnd, n_index)
});

win64_abi_fn!(hle_set_window_long_ptr_w(
    hwnd: *mut c_void,
    n_index: i32,
    dw_new_long: isize,
) -> isize {
    default_os_ext()
        .godot_batch3
        .set_window_long_ptr_w(hwnd, n_index, dw_new_long)
});

win64_abi_fn!(hle_set_window_pos(
    hwnd: *mut c_void,
    _hwnd_insert_after: *mut c_void,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    u_flags: u32,
) -> i32 {
    default_os_ext()
        .godot_batch3
        .set_window_pos(hwnd, x, y, cx, cy, u_flags)
});

win64_abi_fn!(hle_get_client_rect(hwnd: *mut c_void, lp_rect: *mut [i32; 4]) -> i32 {
    unsafe { default_os_ext().godot_batch3.get_client_rect(hwnd, lp_rect) }
});

win64_abi_fn!(hle_get_window_rect(hwnd: *mut c_void, lp_rect: *mut [i32; 4]) -> i32 {
    unsafe { default_os_ext().godot_batch3.get_window_rect(hwnd, lp_rect) }
});

win64_abi_fn!(hle_screen_to_client(hwnd: *mut c_void, lp_point: *mut [i32; 2]) -> i32 {
    unsafe { default_os_ext().godot_batch3.screen_to_client(hwnd, lp_point) }
});

win64_abi_fn!(hle_flash_window_ex(pfwi: *const c_void) -> i32 {
    unsafe { default_os_ext().godot_batch3.flash_window_ex(pfwi) }
});

win64_abi_fn!(hle_get_system_metrics(n_index: i32) -> i32 {
    default_os_ext().godot_batch3.get_system_metrics(n_index)
});

win64_abi_fn!(hle_get_system_metrics_for_dpi(n_index: i32, dpi: u32) -> i32 {
    default_os_ext()
        .godot_batch3
        .get_system_metrics_for_dpi(n_index, dpi)
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "GetFinalPathNameByHandleW") => {
            hle_get_final_path_name_by_handle_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDiskFreeSpaceExW") => {
            hle_get_disk_free_space_ex_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetProcessMemoryInfo") => {
            hle_k32_get_process_memory_info as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "AddDllDirectory") => {
            hle_add_dll_directory as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "RemoveDllDirectory") => {
            hle_remove_dll_directory as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreatePipe") => hle_create_pipe as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLocaleInfoEx") => {
            hle_get_locale_info_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetUserDefaultLocaleName") => {
            hle_get_user_default_locale_name as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "MoveFileExW") => hle_move_file_ex_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "PowerCreateRequest") => {
            hle_power_create_request as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PowerSetRequest") => {
            hle_power_set_request as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PowerClearRequest") => {
            hle_power_clear_request as *const () as usize
        }
        (USER32_DLL, "OpenClipboard") => hle_open_clipboard as *const () as usize,
        (USER32_DLL, "CloseClipboard") => hle_close_clipboard as *const () as usize,
        (USER32_DLL, "EmptyClipboard") => hle_empty_clipboard as *const () as usize,
        (USER32_DLL, "GetClipboardData") => hle_get_clipboard_data as *const () as usize,
        (USER32_DLL, "SetClipboardData") => hle_set_clipboard_data as *const () as usize,
        (USER32_DLL, "LoadCursorW") => hle_load_cursor_w as *const () as usize,
        (USER32_DLL, "SetCursor") => hle_set_cursor as *const () as usize,
        (USER32_DLL, "GetCursor") => hle_get_cursor as *const () as usize,
        (USER32_DLL, "ShowCursor") => hle_show_cursor as *const () as usize,
        (USER32_DLL, "ClipCursor") => hle_clip_cursor as *const () as usize,
        (USER32_DLL, "GetKeyNameTextW") => hle_get_key_name_text_w as *const () as usize,
        (USER32_DLL, "MapVirtualKeyW") => hle_map_virtual_key_w as *const () as usize,
        (USER32_DLL, "VkKeyScanW") => hle_vk_key_scan_w as *const () as usize,
        (USER32_DLL, "ToUnicode") => hle_to_unicode as *const () as usize,
        (USER32_DLL, "GetKeyboardState") => hle_get_keyboard_state as *const () as usize,
        (USER32_DLL, "GetWindowLongPtrW") => hle_get_window_long_ptr_w as *const () as usize,
        (USER32_DLL, "SetWindowLongPtrW") => hle_set_window_long_ptr_w as *const () as usize,
        (USER32_DLL, "SetWindowPos") => hle_set_window_pos as *const () as usize,
        (USER32_DLL, "GetClientRect") => hle_get_client_rect as *const () as usize,
        (USER32_DLL, "GetWindowRect") => hle_get_window_rect as *const () as usize,
        (USER32_DLL, "ScreenToClient") => hle_screen_to_client as *const () as usize,
        (USER32_DLL, "FlashWindowEx") => hle_flash_window_ex as *const () as usize,
        (USER32_DLL, "GetSystemMetrics") => hle_get_system_metrics as *const () as usize,
        (USER32_DLL, "GetSystemMetricsForDpi") => {
            hle_get_system_metrics_for_dpi as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use crate::window::CreateWindowDesc;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;
    use std::sync::atomic::AtomicU64;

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

    fn read_wide_z_slice(ptr: *const u16, max_units: usize) -> String {
        let mut out = Vec::new();
        for i in 0..max_units {
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            out.push(u);
        }
        String::from_utf16_lossy(&out)
    }

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "godot-batch3-tests",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_34_godot_batch3_symbols() {
        let expected: &[(&str, &str)] = &[
            ("kernel32.dll", "GetFinalPathNameByHandleW"),
            ("kernel32.dll", "GetDiskFreeSpaceExW"),
            ("kernel32.dll", "K32GetProcessMemoryInfo"),
            ("kernel32.dll", "AddDllDirectory"),
            ("kernel32.dll", "RemoveDllDirectory"),
            ("kernel32.dll", "CreatePipe"),
            ("kernel32.dll", "GetLocaleInfoEx"),
            ("kernel32.dll", "GetUserDefaultLocaleName"),
            ("kernel32.dll", "MoveFileExW"),
            ("kernel32.dll", "PowerCreateRequest"),
            ("kernel32.dll", "PowerSetRequest"),
            ("kernel32.dll", "PowerClearRequest"),
            ("user32.dll", "OpenClipboard"),
            ("user32.dll", "CloseClipboard"),
            ("user32.dll", "EmptyClipboard"),
            ("user32.dll", "GetClipboardData"),
            ("user32.dll", "SetClipboardData"),
            ("user32.dll", "LoadCursorW"),
            ("user32.dll", "SetCursor"),
            ("user32.dll", "ShowCursor"),
            ("user32.dll", "ClipCursor"),
            ("user32.dll", "GetKeyNameTextW"),
            ("user32.dll", "MapVirtualKeyW"),
            ("user32.dll", "VkKeyScanW"),
            ("user32.dll", "ToUnicode"),
            ("user32.dll", "GetKeyboardState"),
            ("user32.dll", "GetWindowLongPtrW"),
            ("user32.dll", "SetWindowLongPtrW"),
            ("user32.dll", "SetWindowPos"),
            ("user32.dll", "GetClientRect"),
            ("user32.dll", "GetWindowRect"),
            ("user32.dll", "ScreenToClient"),
            ("user32.dll", "FlashWindowEx"),
            ("user32.dll", "GetSystemMetrics"),
            ("user32.dll", "GetSystemMetricsForDpi"),
        ];
        assert_eq!(expected.len(), 35);
        for &(dll, sym) in expected {
            let res = classify_import(
                dll,
                &ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                },
            );
            assert_eq!(res, ImportResolution::HleImplemented, "{dll}!{sym}");
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export for {dll}!{sym}"
            );
        }
        assert_eq!(
            classify_import(
                "api-ms-win-core-localization-l1-2-0.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "GetUserDefaultLocaleName".to_owned(),
                }
            ),
            ImportResolution::HleImplemented
        );
        assert_eq!(
            classify_import(
                "api-ms-win-power-base-l1-1-0.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "PowerCreateRequest".to_owned(),
                }
            ),
            ImportResolution::HleImplemented
        );
    }

    #[test]
    fn in_memory_clipboard_roundtrip_and_isolation_never_reads_host() {
        let cb_a = GodotBatch3State::new();
        let cb_b = GodotBatch3State::new();

        // Must fail when closed and start empty without reading any host clipboard.
        assert_eq!(cb_a.empty_clipboard(), 0);
        assert_eq!(cb_a.last_error(), ERROR_CLIPBOARD_NOT_OPEN);
        assert!(cb_a.get_clipboard_data(CF_UNICODETEXT).is_null());
        assert_eq!(cb_a.last_error(), ERROR_CLIPBOARD_NOT_OPEN);

        assert_eq!(cb_a.open_clipboard(0x1001usize as *mut c_void), 1);
        assert_eq!(cb_a.open_clipboard(0x1002usize as *mut c_void), 0);
        assert_eq!(cb_a.last_error(), ERROR_ACCESS_DENIED);
        assert!(cb_a.get_clipboard_data(CF_UNICODETEXT).is_null());
        assert!(cb_a.get_clipboard_data(CF_TEXT).is_null());

        let payload_w = wide_z("Godot 4.8 Sandbox Text");
        let payload_a = b"ANSI text\0";
        unsafe {
            assert!(!cb_a
                .set_clipboard_data(CF_UNICODETEXT, payload_w.as_ptr() as *mut c_void)
                .is_null());
            assert!(!cb_a
                .set_clipboard_data(CF_TEXT, payload_a.as_ptr() as *mut c_void)
                .is_null());
        }
        assert_eq!(cb_a.close_clipboard(), 1);

        // Separate state instance stays isolated and empty.
        assert_eq!(cb_b.open_clipboard(std::ptr::null_mut()), 1);
        assert!(cb_b.get_clipboard_data(CF_UNICODETEXT).is_null());
        assert!(cb_b.get_clipboard_data(CF_TEXT).is_null());
        assert_eq!(cb_b.close_clipboard(), 1);

        // Re-open A and verify data survived close/reopen even if original stack buffer changed.
        assert_eq!(cb_a.open_clipboard(std::ptr::null_mut()), 1);
        let got_w = cb_a.get_clipboard_data(CF_UNICODETEXT);
        assert!(!got_w.is_null());
        assert_eq!(
            read_wide_z_slice(got_w.cast::<u16>(), 128),
            "Godot 4.8 Sandbox Text"
        );
        let got_a = cb_a.get_clipboard_data(CF_TEXT);
        assert!(!got_a.is_null());
        let got_a_bytes =
            unsafe { std::slice::from_raw_parts(got_a.cast::<u8>(), payload_a.len()) };
        assert_eq!(got_a_bytes, payload_a);

        // EmptyClipboard clears all formats.
        assert_eq!(cb_a.empty_clipboard(), 1);
        assert!(cb_a.get_clipboard_data(CF_UNICODETEXT).is_null());
        assert!(cb_a.get_clipboard_data(CF_TEXT).is_null());
        assert_eq!(cb_a.close_clipboard(), 1);
        assert_eq!(cb_a.close_clipboard(), 0);
        assert_eq!(cb_a.last_error(), ERROR_CLIPBOARD_NOT_OPEN);

        // Win64 ABI round-trip via lookup_win64_os_export.
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let abi_open: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "OpenClipboard").unwrap() as usize,
            )
        };
        let abi_empty: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EmptyClipboard").unwrap() as usize,
            )
        };
        let abi_set: abi_fn!(fn(u32, *mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "SetClipboardData").unwrap() as usize,
            )
        };
        let abi_get: abi_fn!(fn(u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetClipboardData").unwrap() as usize,
            )
        };
        let abi_close: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "CloseClipboard").unwrap() as usize,
            )
        };
        unsafe {
            assert_eq!(abi_open(std::ptr::null_mut()), 1);
            assert_eq!(abi_empty(), 1);
            assert!(abi_get(CF_UNICODETEXT).is_null());
            let w_abi = wide_z("ABI Clipboard");
            assert!(!abi_set(CF_UNICODETEXT, w_abi.as_ptr() as *mut c_void).is_null());
            let ret = abi_get(CF_UNICODETEXT);
            assert!(!ret.is_null());
            assert_eq!(read_wide_z_slice(ret.cast::<u16>(), 64), "ABI Clipboard");
            assert_eq!(abi_empty(), 1);
            assert_eq!(abi_close(), 1);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cursor_session_rejects_a_foreign_guest_and_resets_on_detach() {
        use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
        let input = Arc::new(crate::InputRuntime::new());
        let st = GodotBatch3State::new();
        let _owner = GuestThreadGuard::enter(&input, true);
        let windows = Arc::new(WindowRuntime::for_linux_guest(&input));
        let hwnd = windows
            .create_window_ex(true, Default::default(), &test_recorder())
            .unwrap();
        st.attach_windows(windows);
        let original = st.window_rect_for(hwnd);
        let clip = [0, 0, 800, 600];
        // SAFETY: clip is a readable RECT. NULL releases the constraint.
        unsafe {
            assert_eq!(st.show_cursor(0), -1);
            assert_eq!(st.clip_cursor(&clip), 1);
            {
                let other = Arc::new(crate::InputRuntime::new());
                let _foreign = GuestThreadGuard::enter(&other, false);
                assert_eq!((st.cursor_display_count(), st.clip_rect()), (0, None));
                assert_eq!(st.show_cursor(1), 0);
                assert_eq!(st.clip_cursor(std::ptr::null()), 0);
                st.note_window_pos(hwnd, 40, 60, 800, 600, 0);
            }
            assert_eq!(st.window_rect_for(hwnd), original);
            assert_eq!(
                (st.cursor_display_count(), st.clip_rect()),
                (-1, Some(clip))
            );
        }
        st.detach_runtime_hooks();
        st.attach_windows(Arc::new(WindowRuntime::new()));
        assert_eq!((st.cursor_display_count(), st.clip_rect()), (0, None));
    }

    #[test]
    fn cursor_session_starts_with_new_window_coordinates() {
        let st = GodotBatch3State::new();
        let recorder = test_recorder();
        let open = || {
            let windows = Arc::new(WindowRuntime::new());
            let desc = crate::window::CreateWindowDesc {
                x: 10,
                y: 20,
                width: 800,
                height: 600,
                ..Default::default()
            };
            let hwnd = windows.create_window_ex(true, desc, &recorder).unwrap();
            st.attach_windows(windows);
            hwnd
        };
        let hwnd = open();
        st.note_window_pos(hwnd, 40, 60, 800, 600, 0);
        assert_eq!(st.window_rect_for(hwnd), Some([40, 60, 840, 660]));
        assert!(st.windows().unwrap().destroy_window(hwnd, &recorder));
        assert_eq!(st.window_rect_for(hwnd), None);
        st.detach_runtime_hooks();
        assert_eq!(open(), hwnd);
        assert_eq!(st.window_rect_for(hwnd), Some([10, 20, 810, 620]));
    }

    #[test]
    fn show_cursor_counter_and_cursor_clip_semantics() {
        let st = GodotBatch3State::new();
        assert_eq!(st.cursor_display_count(), 0);
        assert_eq!(st.show_cursor(1), 1);
        assert_eq!(st.show_cursor(1), 2);
        assert_eq!(st.show_cursor(0), 1);
        assert_eq!(st.show_cursor(0), 0);
        assert_eq!(st.show_cursor(0), -1);
        assert_eq!(st.show_cursor(0), -2);
        assert_eq!(st.show_cursor(1), -1);
        assert_eq!(st.show_cursor(1), 0);

        let cur_arrow = unsafe { st.load_cursor_w(std::ptr::null_mut(), 32512usize as *const u16) };
        let cur_hand = unsafe { st.load_cursor_w(std::ptr::null_mut(), 32649usize as *const u16) };
        assert!(!cur_arrow.is_null());
        assert!(!cur_hand.is_null());
        assert_ne!(cur_arrow, cur_hand);
        let prev = st.set_cursor(cur_hand);
        assert_eq!(prev, cur_arrow);
        assert_eq!(st.set_cursor(std::ptr::null_mut()), cur_hand);
        assert!(st.set_cursor(cur_arrow).is_null());

        let valid_clip = [10i32, 20, 650, 500];
        let bad_clip = [500i32, 20, 100, 500];
        unsafe {
            assert_eq!(st.clip_cursor(&bad_clip), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.clip_cursor(&valid_clip), 1);
            assert_eq!(st.clip_rect(), Some(valid_clip));
            assert_eq!(st.clip_cursor(std::ptr::null()), 1);
            assert_eq!(st.clip_rect(), None);
        }

        // Verify ABI ShowCursor entrypoint restores counter cleanly.
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let abi_show: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("user32.dll", "ShowCursor").unwrap() as usize)
        };
        let base = unsafe { abi_show(1) };
        assert_eq!(unsafe { abi_show(0) }, base - 1);
    }

    #[test]
    fn locale_apis_return_en_us_and_validate_buffers() {
        let abi_user_loc: abi_fn!(fn(*mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetUserDefaultLocaleName").unwrap()
                    as usize,
            )
        };
        let abi_loc_info: abi_fn!(fn(*const u16, u32, *mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLocaleInfoEx").unwrap() as usize,
            )
        };
        unsafe {
            assert_eq!(abi_user_loc(std::ptr::null_mut(), 0), 6);
            let mut too_small = [0u16; 3];
            assert_eq!(abi_user_loc(too_small.as_mut_ptr(), 3), 0);
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);

            let mut buf = [0u16; 32];
            let written = abi_user_loc(buf.as_mut_ptr(), 32);
            assert_eq!(written, 6);
            assert_eq!(read_wide_z_slice(buf.as_ptr(), 32), "en-US");

            // GetLocaleInfoEx string and numeric queries.
            let loc_w = wide_z("en-US");
            let n = abi_loc_info(loc_w.as_ptr(), 0x005C, buf.as_mut_ptr(), 32); // LOCALE_SNAME
            assert_eq!(n, 6);
            assert_eq!(read_wide_z_slice(buf.as_ptr(), 32), "en-US");

            let n_lang = abi_loc_info(std::ptr::null(), 0x0059, buf.as_mut_ptr(), 32); // LOCALE_SISO639LANGNAME
            assert_eq!(n_lang, 3);
            assert_eq!(read_wide_z_slice(buf.as_ptr(), 32), "en");

            let mut num_words = [0u16; 2];
            let n_cp = abi_loc_info(
                loc_w.as_ptr(),
                LOCALE_RETURN_NUMBER | 0x1004,
                num_words.as_mut_ptr(),
                2,
            );
            assert_eq!(n_cp, 2);
            assert_eq!(
                u32::from(num_words[0]) | (u32::from(num_words[1]) << 16),
                1252
            );
        }
    }

    #[test]
    fn disk_free_space_ex_and_process_memory_info_return_bounded_values() {
        let abi_disk: abi_fn!(fn(*const u16, *mut u64, *mut u64, *mut u64) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetDiskFreeSpaceExW").unwrap() as usize,
            )
        };
        let abi_mem: abi_fn!(fn(*mut c_void, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetProcessMemoryInfo").unwrap() as usize,
            )
        };
        let dir = wide_z("C:\\");
        let empty = wide_z("");
        let mut avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        unsafe {
            assert_eq!(
                abi_disk(empty.as_ptr(), &mut avail, &mut total, &mut total_free),
                0
            );
            assert_eq!(thread_last_error(), ERROR_PATH_NOT_FOUND);
            assert_eq!(
                abi_disk(dir.as_ptr(), &mut avail, &mut total, &mut total_free),
                1
            );
            assert_eq!(total, SANDBOX_DISK_TOTAL_BYTES);
            assert_eq!(avail, SANDBOX_DISK_FREE_BYTES);
            assert_eq!(total_free, SANDBOX_DISK_FREE_BYTES);
            assert_eq!(
                abi_disk(
                    std::ptr::null(),
                    &mut avail,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                1
            );

            let mut pmc = ProcessMemoryCounters::default();
            assert_eq!(
                abi_mem(INVALID_HANDLE_PTR, (&raw mut pmc).cast::<c_void>(), 16,),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(
                abi_mem(
                    INVALID_HANDLE_PTR,
                    (&raw mut pmc).cast::<c_void>(),
                    std::mem::size_of::<ProcessMemoryCounters>() as u32,
                ),
                1
            );
            assert_eq!(pmc.cb, 72);
            assert_eq!(pmc.working_set_size, SANDBOX_WORKING_SET_BYTES);
            assert!(pmc.working_set_size <= pmc.peak_working_set_size);
        }
    }

    #[test]
    fn power_request_lifecycle_and_refcounting() {
        let st = GodotBatch3State::new();
        let reason = wide_z("3D render loop");
        #[repr(C)]
        struct SimpleReasonCtx {
            version: u32,
            flags: u32,
            reason: *const u16,
        }
        let mut ctx = SimpleReasonCtx {
            version: POWER_REQUEST_CONTEXT_VERSION,
            flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            reason: reason.as_ptr(),
        };
        unsafe {
            assert_eq!(
                st.power_create_request(std::ptr::null()),
                INVALID_HANDLE_PTR
            );
            let h = st.power_create_request((&raw const ctx).cast::<c_void>());
            assert_ne!(h, INVALID_HANDLE_PTR);
            assert_eq!(st.power_request_count(), 1);
            assert_eq!(
                st.power_request_reason(h).as_deref(),
                Some("3D render loop")
            );

            assert_eq!(st.power_set_request(h, POWER_REQUEST_DISPLAY_REQUIRED), 1);
            assert_eq!(st.power_set_request(h, POWER_REQUEST_DISPLAY_REQUIRED), 1);
            assert_eq!(
                st.power_request_refcount(h, POWER_REQUEST_DISPLAY_REQUIRED),
                Some(2)
            );
            assert_eq!(st.power_clear_request(h, POWER_REQUEST_DISPLAY_REQUIRED), 1);
            assert_eq!(
                st.power_request_refcount(h, POWER_REQUEST_DISPLAY_REQUIRED),
                Some(1)
            );
            assert_eq!(st.power_clear_request(h, POWER_REQUEST_DISPLAY_REQUIRED), 1);
            assert_eq!(
                st.power_request_refcount(h, POWER_REQUEST_DISPLAY_REQUIRED),
                Some(0)
            );
            // Clearing when count is already 0 fails cleanly.
            assert_eq!(st.power_clear_request(h, POWER_REQUEST_DISPLAY_REQUIRED), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(st.power_set_request(h, 99), 0);
            assert!(st.close_power_request_handle(h as usize as u64));
            assert_eq!(st.power_request_count(), 0);

            // Invalid context version fails cleanly.
            ctx.version = 9;
            assert_eq!(
                st.power_create_request((&raw const ctx).cast::<c_void>()),
                INVALID_HANDLE_PTR
            );
        }

        // Also test via Win64 ABI exports.
        let abi_create: abi_fn!(fn(*const c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "PowerCreateRequest").unwrap() as usize,
            )
        };
        let abi_set: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "PowerSetRequest").unwrap() as usize,
            )
        };
        let abi_clear: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "PowerClearRequest").unwrap() as usize,
            )
        };
        ctx.version = POWER_REQUEST_CONTEXT_VERSION;
        unsafe {
            let h = abi_create((&raw const ctx).cast::<c_void>());
            assert_ne!(h, INVALID_HANDLE_PTR);
            assert_eq!(abi_set(h, POWER_REQUEST_SYSTEM_REQUIRED), 1);
            assert_eq!(abi_clear(h, POWER_REQUEST_SYSTEM_REQUIRED), 1);
            assert!(default_os_ext()
                .godot_batch3
                .close_power_request_handle(h as usize as u64));
        }
    }

    #[test]
    fn window_long_ptr_geometry_and_screen_to_client_behave_per_spec() {
        let st = GodotBatch3State::new();
        let rec = test_recorder();
        let windows = Arc::new(WindowRuntime::new());
        st.attach_windows(Arc::clone(&windows));
        st.attach_recorder(Arc::new(rec.clone()));

        let hwnd_u64 = windows
            .create_window_ex(
                true,
                CreateWindowDesc {
                    x: 120,
                    y: 80,
                    width: 800,
                    height: 600,
                    style: 0x10CF_0000,
                    ex_style: 0x0004_0000,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .expect("create window");
        let hwnd = hwnd_u64 as usize as *mut c_void;

        // GetWindowLongPtrW / SetWindowLongPtrW round-trip and style defaults.
        assert_eq!(st.get_window_long_ptr_w(hwnd, GWL_STYLE), 0x10CF_0000);
        assert_eq!(st.get_window_long_ptr_w(hwnd, GWL_EXSTYLE), 0x0004_0000);
        assert_eq!(
            st.set_window_long_ptr_w(hwnd, GWLP_USERDATA, 0x1234_5678),
            0
        );
        assert_eq!(st.last_error(), 0);
        assert_eq!(st.get_window_long_ptr_w(hwnd, GWLP_USERDATA), 0x1234_5678);
        assert_eq!(
            st.set_window_long_ptr_w(hwnd, GWLP_USERDATA, 0x7788_99AA),
            0x1234_5678
        );
        assert_eq!(
            st.get_window_long_ptr_w(std::ptr::null_mut(), GWLP_USERDATA),
            0
        );
        assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);

        // ScreenToClient & GetWindowRect / GetClientRect before and after SetWindowPos.
        let mut pt = [200i32, 150];
        let mut rect = [0i32; 4];
        unsafe {
            assert_eq!(st.get_window_rect(hwnd, &mut rect), 1);
            assert_eq!(rect, [120, 80, 920, 680]);
            assert_eq!(st.get_client_rect(hwnd, &mut rect), 1);
            assert_eq!(rect, [0, 0, 800, 600]);
            assert_eq!(st.screen_to_client(hwnd, &mut pt), 1);
            assert_eq!(pt, [80, 70]);

            assert_eq!(st.set_window_pos(hwnd, 300, 200, 1024, 768, 0), 1);
            assert_eq!(st.get_window_rect(hwnd, &mut rect), 1);
            assert_eq!(rect, [300, 200, 1324, 968]);
            assert_eq!(st.get_client_rect(hwnd, &mut rect), 1);
            assert_eq!(rect, [0, 0, 1024, 768]);

            let mut pt2 = [345i32, 265];
            assert_eq!(st.screen_to_client(hwnd, &mut pt2), 1);
            assert_eq!(pt2, [45, 65]);
            assert_eq!(st.screen_to_client(std::ptr::null_mut(), &mut pt2), 0);
        }

        // FlashWindowEx tracks previous flash state cleanly.
        let mut fwi = FlashWindowInfo {
            cb_size: std::mem::size_of::<FlashWindowInfo>() as u32,
            hwnd,
            dw_flags: 3, // FLASHW_ALL
            u_count: 2,
            dw_timeout: 0,
        };
        unsafe {
            assert_eq!(st.flash_window_ex((&raw const fwi).cast::<c_void>()), 0);
            fwi.dw_flags = 0; // FLASHW_STOP
            assert_eq!(st.flash_window_ex((&raw const fwi).cast::<c_void>()), 1);
            assert_eq!(st.flash_window_ex((&raw const fwi).cast::<c_void>()), 0);
        }
    }

    #[test]
    fn vfs_final_path_move_file_dll_dir_pipe_keyboard_and_metrics_work() {
        let st = GodotBatch3State::new();
        let rec = test_recorder();
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x7000))));
        let tmp_dir = std::env::temp_dir().join(format!("al_gb3_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp vfs root");
        let src_host = tmp_dir.join("hello.txt");
        fs::write(&src_host, b"godot-batch3").expect("write vfs test file");
        vfs.mount_root("T:\\", &tmp_dir).expect("mount T:\\");
        st.attach_vfs(Arc::clone(&vfs));

        let vh = vfs
            .create_file("T:\\hello.txt", true, &rec)
            .expect("open vfs file");
        let h_file = vh.0 as usize as *mut c_void;
        let mut path_buf = [0u16; 512];
        unsafe {
            let n = st.get_final_path_name_by_handle_w(
                h_file,
                path_buf.as_mut_ptr(),
                path_buf.len() as u32,
                VOLUME_NAME_DOS,
            );
            assert!(n > 0);
            let final_path = read_wide_z_slice(path_buf.as_ptr(), path_buf.len());
            assert!(final_path.starts_with(r"\\?\"));
            assert!(final_path.ends_with("hello.txt"));

            let n_none = st.get_final_path_name_by_handle_w(
                h_file,
                path_buf.as_mut_ptr(),
                path_buf.len() as u32,
                VOLUME_NAME_NONE,
            );
            assert!(n_none > 0);
            assert!(read_wide_z_slice(path_buf.as_ptr(), path_buf.len()).starts_with('\\'));

            let n_guid = st.get_final_path_name_by_handle_w(
                h_file,
                path_buf.as_mut_ptr(),
                path_buf.len() as u32,
                VOLUME_NAME_GUID,
            );
            assert!(n_guid > 0);
            assert!(
                read_wide_z_slice(path_buf.as_ptr(), path_buf.len()).starts_with(r"\\?\Volume{")
            );

            let n_nt = st.get_final_path_name_by_handle_w(
                h_file,
                path_buf.as_mut_ptr(),
                path_buf.len() as u32,
                VOLUME_NAME_NT,
            );
            assert!(n_nt > 0);
            assert!(read_wide_z_slice(path_buf.as_ptr(), path_buf.len())
                .starts_with(r"\Device\HarddiskVolume1\"));

            // Too-small buffer returns required WCHAR count including terminating NUL.
            let mut tiny = [0u16; 2];
            let req =
                st.get_final_path_name_by_handle_w(h_file, tiny.as_mut_ptr(), 2, VOLUME_NAME_DOS);
            assert_eq!(req, n + 1);
            assert_eq!(st.last_error(), ERROR_INSUFFICIENT_BUFFER);
        }
        assert!(vfs.close_handle(vh, &rec));

        // MoveFileExW succeeds inside VFS, enforces MOVEFILE_REPLACE_EXISTING, and rejects host escapes.
        let src_w = wide_z("T:\\hello.txt");
        let dst_w = wide_z("T:\\moved.txt");
        let dst2_w = wide_z("T:\\moved2.txt");
        let esc_w = wide_z("T:\\..\\outside.txt");
        let host_w = wide_z("C:\\Windows\\System32\\kernel32.dll");
        unsafe {
            assert_eq!(st.move_file_ex_w(src_w.as_ptr(), esc_w.as_ptr(), 0), 0);
            assert_eq!(st.last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(st.move_file_ex_w(src_w.as_ptr(), host_w.as_ptr(), 0), 0);
            assert_eq!(st.last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(st.move_file_ex_w(src_w.as_ptr(), dst_w.as_ptr(), 0), 1);
            assert!(tmp_dir.join("moved.txt").exists());
            assert!(!src_host.exists());

            fs::write(tmp_dir.join("moved2.txt"), b"existing").expect("write second vfs file");
            assert_eq!(st.move_file_ex_w(dst_w.as_ptr(), dst2_w.as_ptr(), 0), 0);
            assert_eq!(st.last_error(), ERROR_ALREADY_EXISTS);
            assert_eq!(
                st.move_file_ex_w(dst_w.as_ptr(), dst2_w.as_ptr(), MOVEFILE_REPLACE_EXISTING),
                1
            );
            assert_eq!(
                fs::read(tmp_dir.join("moved2.txt")).expect("read replaced file"),
                b"godot-batch3"
            );
        }
        let _ = fs::remove_dir_all(&tmp_dir);

        // AddDllDirectory / RemoveDllDirectory
        let dll_dir = wide_z("T:\\bin");
        let bad_dir = wide_z("T:\\..\\etc");
        unsafe {
            assert!(st.add_dll_directory(bad_dir.as_ptr()).is_null());
            let cookie = st.add_dll_directory(dll_dir.as_ptr());
            assert!(!cookie.is_null());
            assert_eq!(st.dll_directory_count(), 1);
            assert_eq!(st.remove_dll_directory(cookie), 1);
            assert_eq!(st.dll_directory_count(), 0);
            assert_eq!(st.remove_dll_directory(cookie), 0);
        }

        // CreatePipe standalone round-trip
        let mut r_pipe = std::ptr::null_mut();
        let mut w_pipe = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                st.create_pipe(&mut r_pipe, &mut w_pipe, std::ptr::null_mut(), 4096),
                1
            );
        }
        assert_eq!(st.anon_pipe_count(), 2);
        assert!(st.write_standalone_pipe(w_pipe, b"pipe-msg"));
        let mut read_buf = [0u8; 16];
        assert_eq!(st.read_standalone_pipe(r_pipe, &mut read_buf), Some(8));
        assert_eq!(&read_buf[..8], b"pipe-msg");

        // Keyboard & SystemMetricsForDpi
        assert_eq!(st.map_virtual_key_w(b'A' as u32, MAPVK_VK_TO_VSC), 0x1E);
        assert_eq!(st.map_virtual_key_w(0x1E, MAPVK_VSC_TO_VK), b'A' as u32);
        assert_eq!(st.map_virtual_key_w(0x70, MAPVK_VK_TO_CHAR), 0); // VK_F1
        assert_eq!(
            st.map_virtual_key_w(u32::from(VK_NUMPAD1), MAPVK_VK_TO_CHAR),
            u32::from(b'1')
        );
        assert_eq!(
            st.map_virtual_key_w(b'A' as u32, MAPVK_VK_TO_CHAR),
            u32::from(b'A')
        );
        assert_eq!(
            st.map_virtual_key_w(u32::from(VK_RIGHT), MAPVK_VK_TO_VSC_EX),
            0xE04D
        );
        let mut key_name = [0u16; 32];
        unsafe {
            let kn_len = st.get_key_name_text_w(0x001E << 16, key_name.as_mut_ptr(), 32);
            assert_eq!(kn_len, 1);
            assert_eq!(read_wide_z_slice(key_name.as_ptr(), 32), "A");

            let ext_len =
                st.get_key_name_text_w((0x004D << 16) | (1 << 24), key_name.as_mut_ptr(), 32);
            assert_eq!(ext_len, 5);
            assert_eq!(read_wide_z_slice(key_name.as_ptr(), 32), "Right");

            let mut trunc_name = [0u16; 4];
            let trunc_len =
                st.get_key_name_text_w((0x004D << 16) | (1 << 24), trunc_name.as_mut_ptr(), 4);
            assert_eq!(trunc_len, 3);
            assert_eq!(read_wide_z_slice(trunc_name.as_ptr(), 4), "Rig");

            let mut kstate = [0u8; 256];
            st.set_synthetic_key_state(VK_LSHIFT as u8, 0x80);
            assert_eq!(st.get_keyboard_state(kstate.as_mut_ptr()), 1);
            assert_ne!(kstate[VK_SHIFT as usize] & 0x80, 0);

            let mut out_u = [0u16; 4];
            assert_eq!(
                st.to_unicode(b'A' as u32, 0x1E, kstate.as_ptr(), out_u.as_mut_ptr(), 4, 0),
                1
            );
            assert_eq!(out_u[0], u16::from(b'A'));
            assert_eq!(
                st.to_unicode(b'1' as u32, 0x02, kstate.as_ptr(), out_u.as_mut_ptr(), 4, 0),
                1
            );
            assert_eq!(out_u[0], u16::from(b'!'));
        }

        assert_eq!(st.get_system_metrics(0), 1920);
        assert_eq!(st.get_system_metrics(1), 1080);
        assert_eq!(st.get_system_metrics(80), 1);
        assert_eq!(st.get_system_metrics_for_dpi(4, 192), 46);
        assert_eq!(st.get_system_metrics_for_dpi(0, 192), 1920);
        assert_eq!(st.get_system_metrics_for_dpi(4, 0), 0);
        assert_eq!(st.last_error(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn format_final_path_preserves_unmapped_posix_and_win32_drives() {
        let posix = std::path::Path::new("/tmp/sample_cross.txt");
        assert_eq!(
            format_final_path_for_win32(posix, VOLUME_NAME_DOS),
            r"\\?\\tmp\sample_cross.txt"
        );
        assert_eq!(
            format_final_path_for_win32(posix, VOLUME_NAME_NONE),
            r"\tmp\sample_cross.txt"
        );
        assert_eq!(
            format_final_path_for_win32(posix, VOLUME_NAME_NT),
            r"\Device\HarddiskVolume1\tmp\sample_cross.txt"
        );
        assert_eq!(
            format_final_path_for_win32(posix, VOLUME_NAME_GUID),
            r"\\?\Volume{00000000-0000-0000-0000-000000000001}\tmp\sample_cross.txt"
        );

        let win32 = std::path::Path::new(r"C:\work\hello.txt");
        assert_eq!(
            format_final_path_for_win32(win32, VOLUME_NAME_DOS),
            r"\\?\C:\work\hello.txt"
        );
        assert_eq!(
            format_final_path_for_win32(win32, VOLUME_NAME_NONE),
            r"\work\hello.txt"
        );
    }
}
