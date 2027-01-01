//! Stateful Win32 window lifecycle shims (`CreateWindowExA`, `CreateWindowExW`,
//! `ShowWindow`, `DestroyWindow`, `PeekMessageA`) with message queueing and
//! swapchain resize bridging into `al_rhi::SwapchainBridge`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-createwindowexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-peekmessagea

use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use al_rhi::{SwapchainBridge, SwapchainState};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::win64_os_ext::godot_user32_final_a_m::guest_tid;
mod host_keys;
mod keyboard;
mod raw_mouse;
pub use raw_mouse::WM_INPUT;
use raw_mouse::{system_input, RawMouse};

const USER32_DLL: &str = "user32.dll";
const MAX_LIVE_WINDOWS: usize = 512;
const MAX_TOTAL_WINDOW_ENTRIES: usize = 1_024;
const MAX_WINDOW_CLASS_NAME_BYTES: usize = 256;
const MAX_WINDOW_TITLE_BYTES: usize = 4_096;
const MAX_WINDOW_EXTENT: u32 = 16_384;
const MAX_WINDOW_MESSAGES: usize = 4_096;
const MAX_INTERNAL_WINDOW_MESSAGES: usize = MAX_WINDOW_MESSAGES + 64;
const MAX_PENDING_RESIZES: usize = 64;

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Sentinel coordinate/dimension used by Win32 `CreateWindowEx*` (`CW_USEDEFAULT`).
pub const CW_USEDEFAULT: i32 = i32::MIN;

// Standard Win32 window message identifiers.
pub const WM_CREATE: u32 = 0x0001;
pub const WM_DESTROY: u32 = 0x0002;
pub const WM_SIZE: u32 = 0x0005;
pub const WM_ACTIVATE: u32 = 0x0006;
pub const WM_SETFOCUS: u32 = 0x0007;
pub const WM_KILLFOCUS: u32 = 0x0008;
pub const WM_CLOSE: u32 = 0x0010;
pub const WM_QUIT: u32 = 0x0012;
pub const WM_SHOWWINDOW: u32 = 0x0018;
pub const WM_COPYDATA: u32 = 0x004A;
pub const WM_NCCREATE: u32 = 0x0081;
pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_KEYUP: u32 = 0x0101;
pub const WM_CHAR: u32 = 0x0102;
pub const WM_TIMER: u32 = 0x0113;
pub const WM_MOUSEWHEEL: u32 = 0x020A;
pub const WM_MOUSEHWHEEL: u32 = 0x020E;
pub const WM_DPICHANGED: u32 = 0x02E0;
pub const WM_CLIPBOARDUPDATE: u32 = 0x031D;

/// Standard notch step for `WM_MOUSEWHEEL` / `WM_MOUSEHWHEEL` deltas.
pub const WHEEL_DELTA: i16 = 120;

thread_local! {
    static WNDPROC_DISPATCH_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// RAII scope guard tracking active synchronous `WndProc` execution on the current thread.
///
/// Used to prevent re-entrant lifecycle message delivery that breaks `winit` 0.30's
/// `RefCell<EventLoopRunner>` borrow during window creation and event dispatch.
#[derive(Debug)]
pub struct WndProcDispatchGuard {
    _private: (),
}

impl WndProcDispatchGuard {
    /// Enters a synchronous `WndProc` dispatch scope on the current thread.
    #[must_use]
    pub fn enter() -> Self {
        WNDPROC_DISPATCH_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self { _private: () }
    }
}

impl Drop for WndProcDispatchGuard {
    fn drop(&mut self) {
        WNDPROC_DISPATCH_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Returns the current thread's nested `WndProc` dispatch depth.
#[must_use]
pub fn wndproc_dispatch_depth() -> u32 {
    WNDPROC_DISPATCH_DEPTH.with(std::cell::Cell::get)
}

/// Maximum nested synchronous `WndProc` dispatch depth before re-entrancy guards trip.
pub const MAX_WNDPROC_DISPATCH_DEPTH: u32 = 64;

/// Returns `true` when the current thread is already inside a synchronous `WndProc` call.
#[must_use]
pub fn is_in_wndproc_dispatch() -> bool {
    wndproc_dispatch_depth() > 0
}

/// Returns `true` when the current thread has reached [`MAX_WNDPROC_DISPATCH_DEPTH`].
#[must_use]
pub fn is_wndproc_depth_exceeded() -> bool {
    wndproc_dispatch_depth() >= MAX_WNDPROC_DISPATCH_DEPTH
}

/// Returns `true` for pointer-free Win32 lifecycle messages that can safely be deferred
/// to the message queue when a `WndProc` is already active on the current thread.
///
/// Messages carrying caller-stack pointers (`WM_NCCREATE`, `WM_CREATE`, `WM_DPICHANGED`)
/// are intentionally excluded so queued `lParam` values never dangle.
#[must_use]
pub const fn should_defer_wndproc_lifecycle_message(msg: u32) -> bool {
    matches!(
        msg,
        WM_SIZE | WM_ACTIVATE | WM_SETFOCUS | WM_KILLFOCUS | WM_SHOWWINDOW
    )
}

// `WM_SIZE` `wParam` resize reason codes.
pub const SIZE_RESTORED: u64 = 0;
pub const SIZE_MINIMIZED: u64 = 1;

// `PeekMessageA` removal flags.
pub const PM_NOREMOVE: u32 = 0x0000;
pub const PM_REMOVE: u32 = 0x0001;

// `ShowWindow` visibility commands.
pub const SW_HIDE: i32 = 0;
pub const SW_SHOWNORMAL: i32 = 1;
pub const SW_SHOWMINIMIZED: i32 = 2;
pub const SW_SHOWMAXIMIZED: i32 = 3;
pub const SW_SHOW: i32 = 5;
pub const SW_MINIMIZE: i32 = 6;
pub const SW_RESTORE: i32 = 9;

/// Queued Win32 window message matching `MSG` essentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowMessage {
    pub hwnd: u64,
    pub message: u32,
    pub wparam: u64,
    pub lparam: u64,
    pub time_ms: u32,
}

/// Position and extent without copying the window title and class on each poll.
pub(crate) struct WindowGeometry {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub destroyed: bool,
}

/// Public snapshot of a tracked Win32 window's lifecycle state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowState {
    pub hwnd: u64,
    pub class_name: String,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub style: u32,
    pub ex_style: u32,
    pub visible: bool,
    pub show_cmd: i32,
    pub minimized: bool,
    pub destroyed: bool,
    pub pending_messages: usize,
}

// A millisecond timestamp cannot order a key and raw mouse packet that
// arrived in the same dispatch but went to different windows.
#[derive(Debug, Default, Clone)]
struct Messages(VecDeque<(u64, WindowMessage)>);

impl Messages {
    fn next_order() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }

    fn push_back(&mut self, message: WindowMessage) {
        if self.0.len() >= MAX_INTERNAL_WINDOW_MESSAGES {
            if let Some(pos) = self.0.iter().position(|(_, m)| {
                !system_input(m.message, m.lparam) && !(0x100..=0x109).contains(&m.message)
            }) {
                self.0.remove(pos);
            } else {
                return;
            }
        }
        self.0.push_back((Self::next_order(), message));
    }

    fn retain(&mut self, keep: impl Fn(&WindowMessage) -> bool) {
        self.0.retain(|(_, msg)| keep(msg));
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showwindow
fn minimized(cmd: i32) -> bool {
    const SW_SHOWMINNOACTIVE: i32 = 7;
    const SW_FORCEMINIMIZE: i32 = 11;
    matches!(
        cmd,
        SW_MINIMIZE | SW_SHOWMINIMIZED | SW_SHOWMINNOACTIVE | SW_FORCEMINIMIZE
    )
}

#[derive(Debug, Clone)]
struct WindowEntry {
    wide: bool,
    streams: keyboard::CharacterStreams,
    keyboard: host_keys::Keyboard,
    queued_keys: usize,
    guest_tid: u32,
    owner: std::thread::ThreadId,
    hwnd: u64,
    class_name: String,
    title: String,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    style: u32,
    ex_style: u32,
    visible: bool,
    show_cmd: i32,
    minimized: bool,
    pending_placement: bool,
    destroyed: bool,
    messages: Messages,
    pending_resizes: VecDeque<(u32, u32)>,
}

impl WindowEntry {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/winmsg/wm-size
    fn queue_size(&mut self, width: u32, height: u32, time_ms: u32, maximized: bool) {
        const SIZE_MAXIMIZED: u64 = 2;
        if self.pending_resizes.len() >= MAX_PENDING_RESIZES {
            self.pending_resizes.pop_front();
        }
        self.pending_resizes.push_back((width, height));
        self.messages.push_back(WindowMessage {
            hwnd: self.hwnd,
            message: WM_SIZE,
            wparam: if width == 0 || height == 0 {
                SIZE_MINIMIZED
            } else if maximized {
                SIZE_MAXIMIZED
            } else {
                SIZE_RESTORED
            },
            lparam: ((u64::from(height) & 0xffff) << 16) | (u64::from(width) & 0xffff),
            time_ms,
        });
    }

    fn take_placement(&mut self, time_ms: u32) -> Option<(u32, u32)> {
        if !self.pending_placement
            || !self.visible
            || self.minimized
            || self.width == 0
            || self.height == 0
        {
            return None;
        }
        self.pending_placement = false;
        self.queue_size(
            self.width,
            self.height,
            time_ms,
            self.show_cmd == SW_SHOWMAXIMIZED,
        );
        Some((self.width, self.height))
    }

    fn to_state(&self) -> WindowState {
        WindowState {
            hwnd: self.hwnd,
            class_name: self.class_name.clone(),
            title: self.title.clone(),
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
            style: self.style,
            ex_style: self.ex_style,
            visible: self.visible,
            show_cmd: self.show_cmd,
            minimized: self.minimized,
            destroyed: self.destroyed,
            pending_messages: self.messages.0.len(),
        }
    }
}

/// Parameters for `CreateWindowExA` / `CreateWindowExW` dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateWindowDesc {
    pub ex_style: u32,
    pub class_name: String,
    pub title: String,
    pub style: u32,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Default for CreateWindowDesc {
    fn default() -> Self {
        Self {
            ex_style: 0,
            class_name: "AlWindowClass".to_owned(),
            title: "AnotherLayer".to_owned(),
            style: 0x00CF_0000, // WS_OVERLAPPEDWINDOW
            x: CW_USEDEFAULT,
            y: CW_USEDEFAULT,
            width: 1280,
            height: 720,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct KeySnapshot {
    keys: [u8; 256],
    right_alt_level: bool,
    shift_after_alt: [bool; 2],
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeyboardstate
// A thread may remove messages out of order via HWND or message filters.
// Its newest applied snapshot spans all windows on that thread.
#[derive(Debug)]
struct SyncKeys {
    hwnd: u64,
    order: u64,
    snapshot: KeySnapshot,
}

#[derive(Default, Debug)]
struct WindowQueues {
    entries: BTreeMap<u64, WindowEntry>,
    raw: RawMouse,
    sync_keys: std::collections::HashMap<std::thread::ThreadId, SyncKeys>,
}

impl WindowQueues {
    fn clear_keys(&mut self, hwnd: u64) {
        // Keep the order when retiring a snapshot. Older packets from a
        // different HWND must not resurrect this thread's previous state.
        let Some(win) = self.entries.get(&hwnd) else {
            return;
        };
        let owner = win.owner;
        if !self.sync_keys.contains_key(&owner) {
            return;
        }
        if win.destroyed
            && !self
                .entries
                .values()
                .any(|w| !w.destroyed && w.owner == owner)
        {
            self.sync_keys.remove(&owner);
        } else if let Some(state) = self.sync_keys.get_mut(&owner).filter(|s| s.hwnd == hwnd) {
            state.snapshot.keys.fill(0);
            state.snapshot.right_alt_level = false;
            state.snapshot.shift_after_alt = [false; 2];
        }
    }
}

/// Thread-safe Win32 window handle registry, message queue, and `SwapchainBridge` resize router.
#[derive(Debug)]
pub struct WindowRuntime {
    epoch: Instant,
    next_hwnd: AtomicU64,
    #[cfg(target_os = "linux")]
    guest: Option<std::sync::Weak<crate::InputRuntime>>,
    windows: Mutex<WindowQueues>,
    swapchain: Mutex<Option<Arc<Mutex<SwapchainBridge>>>>,
}

impl Default for WindowRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowRuntime {
    /// Creates an empty `WindowRuntime` issuing non-zero handles starting at `0x0001_0001`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            #[cfg(target_os = "linux")]
            guest: None,
            next_hwnd: AtomicU64::new(0x0001_0001),
            windows: Mutex::default(),
            swapchain: Mutex::new(None),
        }
    }

    fn queues(&self) -> std::sync::MutexGuard<'_, WindowQueues> {
        self.windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn elapsed_ms(&self) -> u32 {
        self.epoch.elapsed().as_millis() as u32
    }

    /// Attaches a `SwapchainBridge` so window creation and resize events automatically
    /// drive swapchain resize / minimize transitions.
    pub fn attach_swapchain_bridge(&self, bridge: Arc<Mutex<SwapchainBridge>>) {
        let mut guard = self
            .swapchain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(bridge);
    }

    /// Creates a new tracked Win32 window and returns its unique non-zero `HWND` handle.
    pub fn create_window_ex(
        &self,
        is_wide: bool,
        desc: CreateWindowDesc,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        self.create_window_for_class(is_wide, is_wide, desc, recorder)
    }

    /// The entry point selects the recorded API. The registered class
    /// independently selects the character format delivered to its procedure.
    pub fn create_window_for_class(
        &self,
        is_wide: bool,
        class_wide: bool,
        desc: CreateWindowDesc,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let hwnd = self.next_hwnd.fetch_add(1, Ordering::Relaxed);
        debug_assert!(hwnd != 0);

        let class_name = if desc.class_name.trim().is_empty() {
            "AlWindowClass".to_owned()
        } else {
            truncate_utf8_bytes(&desc.class_name, MAX_WINDOW_CLASS_NAME_BYTES).to_owned()
        };
        let title = truncate_utf8_bytes(&desc.title, MAX_WINDOW_TITLE_BYTES).to_owned();
        let x = if desc.x == CW_USEDEFAULT { 0 } else { desc.x };
        let y = if desc.y == CW_USEDEFAULT { 0 } else { desc.y };
        let width = if desc.width == CW_USEDEFAULT {
            1280
        } else {
            desc.width.clamp(0, MAX_WINDOW_EXTENT as i32) as u32
        };
        let height = if desc.height == CW_USEDEFAULT {
            720
        } else {
            desc.height.clamp(0, MAX_WINDOW_EXTENT as i32) as u32
        };
        // `WS_VISIBLE` is bit 0x1000_0000.
        let initial_visible = (desc.style & 0x1000_0000) != 0;
        let now_ms = self.elapsed_ms();
        let lparam_size = ((u64::from(height) & 0xFFFF) << 16) | (u64::from(width) & 0xFFFF);

        let mut messages = Messages::default();
        messages.push_back(WindowMessage {
            hwnd,
            message: WM_CREATE,
            wparam: 0,
            lparam: 0,
            time_ms: now_ms,
        });
        messages.push_back(WindowMessage {
            hwnd,
            message: WM_SIZE,
            wparam: if width == 0 || height == 0 {
                SIZE_MINIMIZED
            } else {
                SIZE_RESTORED
            },
            lparam: lparam_size,
            time_ms: now_ms,
        });

        let mut pending_resizes = VecDeque::new();
        if width > 0 && height > 0 {
            pending_resizes.push_back((width, height));
        }

        let entry = WindowEntry {
            wide: class_wide,
            streams: Default::default(),
            keyboard: Default::default(),
            queued_keys: 0,
            guest_tid: guest_tid(),
            owner: std::thread::current().id(),
            hwnd,
            class_name: class_name.clone(),
            title: title.clone(),
            x,
            y,
            width,
            height,
            style: desc.style,
            ex_style: desc.ex_style,
            visible: initial_visible,
            pending_placement: false,
            // Spec: https://learn.microsoft.com/en-us/windows/win32/winmsg/window-styles
            minimized: desc.style & 0x2000_0000 != 0, // WS_MINIMIZE
            show_cmd: if initial_visible {
                SW_SHOWNORMAL
            } else {
                SW_HIDE
            },
            destroyed: false,
            messages,
            pending_resizes,
        };

        {
            let mut windows = self.queues();
            let live_count = windows.entries.values().filter(|w| !w.destroyed).count();
            if live_count >= MAX_LIVE_WINDOWS {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::window",
                    "active window limit reached",
                ));
            }
            if windows.entries.len() >= MAX_TOTAL_WINDOW_ENTRIES {
                let stale: Vec<u64> = windows
                    .entries
                    .iter()
                    .filter(|(_, w)| w.destroyed && w.messages.0.is_empty())
                    .map(|(&id, _)| id)
                    .collect();
                for id in stale {
                    windows.entries.remove(&id);
                }
                if windows.entries.len() >= MAX_TOTAL_WINDOW_ENTRIES {
                    if let Some((&oldest_destroyed, _)) =
                        windows.entries.iter().find(|(_, w)| w.destroyed)
                    {
                        windows.entries.remove(&oldest_destroyed);
                    }
                }
            }
            windows.entries.insert(hwnd, entry);
        }

        if width > 0 && height > 0 {
            self.forward_resize_to_attached_bridge(width, height, recorder)?;
        }

        let api_name = if is_wide {
            "CreateWindowExW"
        } else {
            "CreateWindowExA"
        };
        recorder.record_hle_call(USER32_DLL, api_name, HleCallDisposition::Handled);

        let mut fields = BTreeMap::new();
        fields.insert("hwnd".to_owned(), TelemetryValue::U64(hwnd));
        fields.insert("class".to_owned(), TelemetryValue::Str(class_name));
        fields.insert("title".to_owned(), TelemetryValue::Str(title));
        fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
        fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
        fields.insert("visible".to_owned(), TelemetryValue::Bool(initial_visible));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.window_create",
            None,
            format!("{api_name} -> hwnd=0x{hwnd:x} ({width}x{height})"),
            fields,
        );

        Ok(hwnd)
    }

    /// SetWindowPos changes visibility without changing the last ShowWindow command.
    pub(crate) fn set_visibility(&self, hwnd: u64, visible: bool) {
        let mut windows = self.queues();
        if let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) {
            let was_active = win.visible && !win.minimized;
            win.visible = visible;
            let focused = visible && !win.minimized;
            let size = win.take_placement(self.elapsed_ms());
            if !visible {
                windows.raw.reset_source_motion(hwnd);
            }
            drop(windows);
            self.publish_visibility(hwnd, was_active, focused, size);
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn owns_virtual_windows(&self) -> bool {
        self.guest.is_some() && self.accepts_raw_input()
    }

    fn publish_visibility(
        &self,
        hwnd: u64,
        was_active: bool,
        visible: bool,
        size: Option<(u32, u32)>,
    ) {
        #[cfg(target_os = "linux")]
        if self.owns_virtual_windows() {
            if let Some((w, h)) = size {
                al_rhi::update_linux_virtual_hwnd_extent(hwnd, w, h);
            }
            al_rhi::wsi_presenter::set_linux_virtual_hwnd_keyboard_visible(hwnd, visible);
            if !visible {
                let mut queues = self.queues();
                if let Some(win) = queues.entries.get_mut(&hwnd) {
                    win.end_focus(
                        &crate::win64_os_ext::default_os_ext().godot_user32_final_a_m,
                        true,
                    );
                    queues.clear_keys(hwnd);
                }
            } else if !was_active {
                // The first active poll carries the focused host's current
                // layout and LEDs. Drain it before non-pumping HKL queries.
                // Both the window queue and registry locks are released.
                crate::win64_os_ext::godot_batch3::poll_window_input();
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (hwnd, was_active, visible, size);
    }

    /// Updates visibility for `hwnd` (`ShowWindow`), returning its prior visibility state.
    pub fn show_window(&self, hwnd: u64, n_cmd_show: i32, recorder: &FlightRecorder) -> bool {
        self.show_with_placement(hwnd, n_cmd_show, None, recorder)
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showwindow
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-windowplacement
    pub(crate) fn show_with_placement(
        &self,
        hwnd: u64,
        n_cmd_show: i32,
        normal_size: Option<(u32, u32)>,
        recorder: &FlightRecorder,
    ) -> bool {
        const SW_SHOWNOACTIVATE: i32 = 4;
        let now_ms = self.elapsed_ms();
        let new_visible = n_cmd_show != SW_HIDE;
        let (prev_visible, was_active, active, resize_dim) = {
            let mut windows = self.queues();
            let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
                return false;
            };
            let prev = win.visible;
            let was_minimized = win.minimized;
            // Preserve the project's raw mouse contract: SW_SHOW resumes
            // virtual input. SW_HIDE and SW_SHOWNA retain minimization.
            if minimized(n_cmd_show) {
                win.minimized = true;
            } else if matches!(
                n_cmd_show,
                SW_SHOWNORMAL | SW_SHOWMAXIMIZED | SW_SHOWNOACTIVATE | SW_RESTORE | SW_SHOW
            ) {
                win.minimized = false;
            }
            if let Some((width, height)) = normal_size {
                win.width = width.min(MAX_WINDOW_EXTENT);
                win.height = height.min(MAX_WINDOW_EXTENT);
                win.pending_placement = true;
            }
            win.visible = new_visible;
            win.show_cmd = n_cmd_show;
            win.messages.push_back(WindowMessage {
                hwnd,
                message: WM_SHOWWINDOW,
                wparam: u64::from(new_visible),
                lparam: 0,
                time_ms: now_ms,
            });
            let active = new_visible && !win.minimized;
            // A virtual minimize leaves the saved client dimensions intact.
            // A native resize, including an actual zero extent, replaces them.
            let resize_dim = if minimized(n_cmd_show) {
                win.queue_size(0, 0, now_ms, false);
                Some((0, 0))
            } else {
                win.pending_placement |= was_minimized && !win.minimized;
                win.take_placement(now_ms)
            };
            if !active {
                windows.raw.reset_source_motion(hwnd);
            }
            (prev, prev && !was_minimized, active, resize_dim)
        };

        self.publish_visibility(hwnd, was_active, active, resize_dim);
        if let Some((w, h)) = resize_dim {
            let _ = self.forward_resize_to_attached_bridge(w, h, recorder);
        }

        recorder.record_hle_call(USER32_DLL, "ShowWindow", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("hwnd".to_owned(), TelemetryValue::U64(hwnd));
        fields.insert(
            "cmd_show".to_owned(),
            TelemetryValue::I64(i64::from(n_cmd_show)),
        );
        fields.insert("visible".to_owned(), TelemetryValue::Bool(new_visible));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.window_show",
            None,
            format!("ShowWindow(hwnd=0x{hwnd:x}, cmd={n_cmd_show}) -> visible={new_visible}"),
            fields,
        );

        prev_visible
    }

    /// Return whether the guest's SetWindowPos size should reach the
    /// virtual HWND now. Minimized windows only change their saved size.
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowpos
    pub fn request_client_resize(
        &self,
        hwnd: u64,
        width: u32,
        height: u32,
        recorder: &FlightRecorder,
    ) -> bool {
        if !self.accepts_raw_input() {
            return false;
        }
        let width = width.min(MAX_WINDOW_EXTENT);
        let height = height.min(MAX_WINDOW_EXTENT);
        let mut windows = self.queues();
        let Some(win) = windows.entries.get_mut(&hwnd).filter(|win| !win.destroyed) else {
            return false;
        };
        win.width = width;
        win.height = height;
        if win.minimized {
            return false;
        }
        win.pending_placement = false;
        win.queue_size(width, height, self.elapsed_ms(), false);
        drop(windows);
        let _ = self.report_resize(hwnd, width, height, recorder);
        true
    }

    /// Applies a resize event to `hwnd`, queues `WM_SIZE`, and updates any attached `SwapchainBridge`.
    pub fn resize_window(
        &self,
        hwnd: u64,
        width: u32,
        height: u32,
        recorder: &FlightRecorder,
    ) -> Result<Option<SwapchainState>, AlError> {
        let width = width.min(MAX_WINDOW_EXTENT);
        let height = height.min(MAX_WINDOW_EXTENT);
        let now_ms = self.elapsed_ms();
        {
            let mut windows = self.queues();
            let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
                return Err(AlError::invalid_input(
                    "hle::window",
                    format!("unknown or destroyed window handle 0x{hwnd:x}"),
                ));
            };
            win.width = width;
            win.height = height;
            win.pending_placement = false;
            win.queue_size(width, height, now_ms, false);
        }

        self.report_resize(hwnd, width, height, recorder)
    }

    fn report_resize(
        &self,
        hwnd: u64,
        width: u32,
        height: u32,
        recorder: &FlightRecorder,
    ) -> Result<Option<SwapchainState>, AlError> {
        let swapchain_state = self.forward_resize_to_attached_bridge(width, height, recorder)?;

        let mut fields = BTreeMap::new();
        fields.insert("hwnd".to_owned(), TelemetryValue::U64(hwnd));
        fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
        fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.window_resize",
            None,
            format!("WM_SIZE(hwnd=0x{hwnd:x}, {width}x{height})"),
            fields,
        );

        Ok(swapchain_state)
    }

    fn forward_resize_to_attached_bridge(
        &self,
        width: u32,
        height: u32,
        recorder: &FlightRecorder,
    ) -> Result<Option<SwapchainState>, AlError> {
        let bridge_opt = {
            self.swapchain
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        };
        let Some(bridge) = bridge_opt else {
            return Ok(None);
        };
        let mut guard = bridge
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let already_minimized =
            guard.state() == SwapchainState::Minimized && (width == 0 || height == 0);
        let already_same_active =
            guard.state() == SwapchainState::Active && guard.dimensions() == (width, height);
        if !already_minimized && !already_same_active {
            guard.resize(width, height, Ok, Some(recorder))?;
        }
        Ok(Some(guard.state()))
    }

    /// Drains any pending resize events recorded for `hwnd` into `bridge`.
    pub fn sync_swapchain_bridge(
        &self,
        hwnd: u64,
        bridge: &mut SwapchainBridge,
        recorder: Option<&FlightRecorder>,
    ) -> Result<usize, AlError> {
        let pending: Vec<(u32, u32)> = {
            let mut windows = self.queues();
            let Some(win) = windows.entries.get_mut(&hwnd) else {
                return Err(AlError::invalid_input(
                    "hle::window",
                    format!("unknown window handle 0x{hwnd:x}"),
                ));
            };
            win.pending_resizes.drain(..).collect()
        };
        let count = pending.len();
        for (w, h) in pending {
            bridge.resize(w, h, Ok, recorder)?;
        }
        Ok(count)
    }

    /// Inspects or pops the next matching message from the window message queue (`PeekMessageA`).
    pub fn peek_message_a(
        &self,
        hwnd_filter: u64,
        msg_filter_min: u32,
        msg_filter_max: u32,
        remove_flags: u32,
        recorder: &FlightRecorder,
    ) -> Option<WindowMessage> {
        self.peek_message(
            false,
            hwnd_filter,
            msg_filter_min,
            msg_filter_max,
            remove_flags,
            recorder,
        )
        .map(|(msg, _)| msg)
    }
    /// Retrieve the next eligible message with the caller's character format.
    pub fn peek_message(
        &self,
        wide: bool,
        hwnd_filter: u64,
        msg_filter_min: u32,
        msg_filter_max: u32,
        remove_flags: u32,
        recorder: &FlightRecorder,
    ) -> Option<(WindowMessage, u32)> {
        recorder.record_hle_call(
            USER32_DLL,
            if wide { "PeekMessageW" } else { "PeekMessageA" },
            HleCallDisposition::Handled,
        );
        self.poll_message(
            wide,
            hwnd_filter,
            msg_filter_min,
            msg_filter_max,
            remove_flags,
        )
    }

    /// Read the queue without attributing internal retries to a guest API call.
    pub fn poll_message(
        &self,
        wide: bool,
        hwnd_filter: u64,
        msg_filter_min: u32,
        msg_filter_max: u32,
        remove_flags: u32,
    ) -> Option<(WindowMessage, u32)> {
        let remove = (remove_flags & PM_REMOVE) != 0;
        let has_range = msg_filter_min != 0 || msg_filter_max != 0;
        let range_max = if msg_filter_max == 0 {
            u32::MAX
        } else {
            msg_filter_max
        };

        let accepts_raw = self.accepts_raw_input();
        let caller = guest_tid();
        {
            let mut windows = self.queues();
            let owner = std::thread::current().id();
            // Raw Input requires the entire merged read to belong to the caller.
            let merge = hwnd_filter == 0
                && accepts_raw
                && (msg_filter_min..=range_max).contains(&WM_INPUT)
                && windows.raw.has_pending(owner);
            let mut first = None;
            for (&hwnd, win) in &windows.entries {
                if (hwnd_filter != 0 && hwnd != hwnd_filter) || (merge && win.owner != owner) {
                    continue;
                }
                if let Some((pos, &(order, candidate))) =
                    win.messages.0.iter().enumerate().find(|(_, (_, msg))| {
                        (!has_range || (msg_filter_min..=range_max).contains(&msg.message))
                            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-peekmessagew
                            && (!(0x100..=0x109).contains(&msg.message)
                                || (accepts_raw && win.owner == owner && caller==win.guest_tid))
                            && (!system_input(msg.message, msg.lparam)
                                || (accepts_raw && win.owner == owner))
                    })
                {
                    // Preserve HWND order for unrelated messages. Compare queue
                    // sequence only between eligible input heads or on a raw read.
                    let input = matches!(candidate.message,0x100..=0x109|0x200..=0x20e);
                    if !merge && !input {
                        if first.is_none() {
                            first = Some((order, hwnd, pos));
                            break;
                        }
                        continue;
                    }
                    if !matches!(first, Some((prior, _, _)) if prior <= order) {
                        first = Some((order, hwnd, pos));
                    }
                }
            }
            let mut tag = 0;
            let picked = first.and_then(|(_, hwnd, pos)| {
                let win = windows.entries.get_mut(&hwnd)?;
                let (order, msg) = win.messages.0[pos];
                if keyboard::character(msg.message) {
                    return Some(win.read_char(pos, msg, wide, remove));
                }
                if remove {
                    win.messages.0.remove(pos);
                }
                if (0x100..=0x109).contains(&msg.message) {
                    if let Some((id, state)) = win.keyboard.dequeue(order, remove) {
                        tag = id;
                        if let Some(snapshot) = state {
                            if windows
                                .sync_keys
                                .get(&owner)
                                .map_or(true, |s| order > s.order)
                            {
                                windows.sync_keys.insert(
                                    owner,
                                    SyncKeys {
                                        hwnd,
                                        order,
                                        snapshot,
                                    },
                                );
                            }
                        }
                    } else if remove {
                        win.queued_keys = win.queued_keys.saturating_sub(1);
                    }
                }
                Some(msg)
            });
            if let Some(msg) = picked.filter(|m| system_input(m.message, m.lparam)) {
                windows.raw.status(true);
                if remove {
                    windows.raw.remove(msg.lparam);
                } else {
                    windows.raw.protect(msg.lparam);
                }
            }
            picked.map(|msg| (msg, tag))
        }
    }

    /// Enqueues an arbitrary Win32 message into `hwnd`'s message queue.
    pub fn post_message(&self, hwnd: u64, message: u32, wparam: u64, lparam: u64) -> bool {
        // Spec: `WM_COPYDATA` carries a caller-stack `COPYDATASTRUCT` pointer and
        // may only be sent synchronously (`SendMessage`), never queued via `PostMessage`.
        if message == WM_COPYDATA {
            return false;
        }
        // Only the packet store can post a message in its handle namespace.
        if system_input(message, lparam) {
            return false;
        }
        let now_ms = self.elapsed_ms();
        let mut windows = self.queues();
        let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
            return false;
        };
        if win.messages.0.len() >= MAX_WINDOW_MESSAGES {
            return false;
        }
        if (0x100..=0x109).contains(&message) {
            if win.queued_keys >= keyboard::KEY_LIMIT {
                return false;
            }
            win.queued_keys += 1;
        }
        win.messages.push_back(WindowMessage {
            hwnd,
            message,
            wparam,
            lparam,
            time_ms: now_ms,
        });
        true
    }

    /// Queues a `WM_CLOSE` (`0x0010`) request on a live window.
    pub fn post_close_request(&self, hwnd: u64) -> bool {
        self.post_message(hwnd, WM_CLOSE, 0, 0)
    }

    /// Posts `WM_KILLFOCUS` to `prev_hwnd` and `WM_SETFOCUS` to `next_hwnd` when focus changes.
    pub fn post_focus_change(&self, prev_hwnd: u64, next_hwnd: u64) {
        if prev_hwnd == next_hwnd {
            return;
        }
        if prev_hwnd != 0 {
            let _ = self.post_message(prev_hwnd, WM_KILLFOCUS, next_hwnd, 0);
        }
        if next_hwnd != 0 {
            let _ = self.post_message(next_hwnd, WM_SETFOCUS, prev_hwnd, 0);
        }
    }

    /// Queues a `WM_MOUSEWHEEL` (vertical) or `WM_MOUSEHWHEEL` (horizontal) message.
    ///
    /// Packs `wParam = (delta << 16) | key_flags` and `lParam = (screen_y << 16) | screen_x`
    /// per Win32 specification.
    pub fn post_mouse_wheel(
        &self,
        hwnd: u64,
        horizontal: bool,
        delta: i16,
        key_flags: u16,
        screen_x: i16,
        screen_y: i16,
    ) -> bool {
        let message = if horizontal {
            WM_MOUSEHWHEEL
        } else {
            WM_MOUSEWHEEL
        };
        let wparam = (u64::from(delta as u16) << 16) | u64::from(key_flags);
        let lparam = (u64::from(screen_y as u16) << 16) | u64::from(screen_x as u16);
        self.post_message(hwnd, message, wparam, lparam)
    }

    /// Queues a `WM_DPICHANGED` (`0x02E0`) notification with packed `(dpi_x, dpi_y)`.
    pub fn post_dpi_changed(
        &self,
        hwnd: u64,
        dpi_x: u16,
        dpi_y: u16,
        suggested_rect_ptr: u64,
    ) -> bool {
        let wparam = (u64::from(dpi_y) << 16) | u64::from(dpi_x);
        self.post_message(hwnd, WM_DPICHANGED, wparam, suggested_rect_ptr)
    }

    /// Destroys a live window handle (`DestroyWindow`), queueing `WM_DESTROY` + `WM_QUIT`.
    pub fn destroy_window(&self, hwnd: u64, recorder: &FlightRecorder) -> bool {
        let now_ms = self.elapsed_ms();
        let destroyed = {
            let mut windows = self.queues();
            let other_live_visible_toplevel = windows.entries.iter().any(|(&id, w)| {
                id != hwnd && !w.destroyed && w.visible && (w.style & 0x4000_0000) == 0
            });
            let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
                return false;
            };
            let is_child = (win.style & 0x4000_0000) != 0;
            win.messages.retain(|m| {
                !system_input(m.message, m.lparam) && !(0x100..=0x109).contains(&m.message)
            });
            #[cfg(target_os = "linux")]
            if self.guest.is_some() {
                crate::win64_os_ext::default_os_ext()
                    .godot_user32_final_a_m
                    .cancel_accent(win.guest_tid, hwnd);
            }
            win.keyboard = Default::default();
            win.queued_keys = 0;
            win.pending_resizes.clear();
            win.destroyed = true;
            win.visible = false;
            win.messages.push_back(WindowMessage {
                hwnd,
                message: WM_DESTROY,
                wparam: 0,
                lparam: 0,
                time_ms: now_ms,
            });
            if !is_child && !other_live_visible_toplevel {
                win.messages.push_back(WindowMessage {
                    hwnd,
                    message: WM_QUIT,
                    wparam: 0,
                    lparam: 0,
                    time_ms: now_ms,
                });
            }
            windows.clear_keys(hwnd);
            windows.destroy_raw_input(hwnd, now_ms);
            true
        };

        recorder.record_hle_call(USER32_DLL, "DestroyWindow", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("hwnd".to_owned(), TelemetryValue::U64(hwnd));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.window_destroy",
            None,
            format!("DestroyWindow(hwnd=0x{hwnd:x})"),
            fields,
        );

        destroyed
    }

    /// Check lifetime without cloning window properties across a guest callback.
    pub fn is_live_window(&self, hwnd: u64) -> bool {
        self.queues()
            .entries
            .get(&hwnd)
            .is_some_and(|win| !win.destroyed)
    }

    /// Returns a snapshot of the tracked window's current state, if known.
    #[must_use]
    pub fn window_state(&self, hwnd: u64) -> Option<WindowState> {
        let windows = self.queues();
        windows.entries.get(&hwnd).map(WindowEntry::to_state)
    }

    pub(crate) fn window_geometry(&self, hwnd: u64) -> Option<WindowGeometry> {
        self.queues().entries.get(&hwnd).map(|w| WindowGeometry {
            x: w.x,
            y: w.y,
            width: w.width,
            height: w.height,
            destroyed: w.destroyed,
        })
    }

    /// Number of currently live (non-destroyed) windows tracked by this runtime.
    #[must_use]
    pub fn active_window_count(&self) -> usize {
        let windows = self.queues();
        windows.entries.values().filter(|w| !w.destroyed).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::{SwapchainCapabilities, SwapchainConfig};

    pub(super) fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-window",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn keyboard_merge_preserves_non_input_selection() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();
        let a = rt
            .create_window_ex(false, CreateWindowDesc::default(), &rec)
            .unwrap();
        let b = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        for msg in [0x12, 0x0f, 0x401] {
            assert!(rt.post_message(b, msg, 1, 1));
            assert!(rt.post_message(a, msg, 2, 1));
            assert_eq!(
                rt.peek_message_a(0, msg, msg, PM_REMOVE, &rec)
                    .unwrap()
                    .hwnd,
                a
            );
            assert_eq!(
                rt.peek_message_a(0, msg, msg, PM_REMOVE, &rec)
                    .unwrap()
                    .hwnd,
                b
            );
        }
    }

    #[test]
    fn keyboard_filter_preview_and_foreign_thread() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();
        let a = rt
            .create_window_ex(false, CreateWindowDesc::default(), &rec)
            .unwrap();
        let b = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        assert!(rt.post_message(b, 0x100, 65, 1));
        assert!(rt.post_message(a, 0x102, 97, 1));
        let peek = |hwnd, remove| rt.peek_message_a(hwnd, 0x100, 0x107, remove, &rec);
        let first = peek(0, 0).unwrap();
        assert_eq!(first.hwnd, b);
        assert_eq!(peek(0, 0), Some(first));
        std::thread::scope(|s| {
            s.spawn(|| {
                assert_eq!(peek(a, 0), None);
                assert_eq!(peek(b, PM_REMOVE), None);
            })
            .join()
            .unwrap()
        });
        assert_eq!(peek(a, PM_REMOVE).unwrap().wparam, 97);
        assert_eq!(peek(0, PM_REMOVE), Some(first));
        assert_eq!(peek(0, 0), None);
    }

    #[test]
    fn window_lifecycle_tracks_handles_visibility_messages_and_destroy() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();

        let h1 = rt
            .create_window_ex(
                false,
                CreateWindowDesc {
                    title: "Main Window".to_owned(),
                    width: 1280,
                    height: 720,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .expect("create h1");
        let h2 = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .expect("create h2");
        assert_ne!(h1, 0);
        assert_ne!(h2, 0);
        assert_ne!(h1, h2);
        assert_eq!(rt.active_window_count(), 2);

        let st1 = rt.window_state(h1).expect("h1 state");
        assert_eq!(st1.title, "Main Window");
        assert_eq!((st1.width, st1.height), (1280, 720));
        assert!(!st1.visible);

        // ShowWindow returns prior visibility (false) and transitions visible -> true.
        assert!(!rt.show_window(h1, SW_SHOW, &rec));
        assert!(rt.show_window(h1, SW_SHOW, &rec));
        assert!(rt.window_state(h1).unwrap().visible);

        // PeekMessageA with PM_NOREMOVE leaves WM_CREATE in the queue, PM_REMOVE pops it.
        let peeked = rt
            .peek_message_a(h1, 0, 0, PM_NOREMOVE, &rec)
            .expect("WM_CREATE peek");
        assert_eq!(peeked.message, WM_CREATE);
        let popped = rt
            .peek_message_a(h1, 0, 0, PM_REMOVE, &rec)
            .expect("WM_CREATE pop");
        assert_eq!(popped.message, WM_CREATE);

        let next = rt
            .peek_message_a(h1, 0, 0, PM_REMOVE, &rec)
            .expect("WM_SIZE pop");
        assert_eq!(next.message, WM_SIZE);
        assert_eq!(next.lparam, ((720u64) << 16) | 1280u64);

        let show_msg = rt
            .peek_message_a(h1, WM_SHOWWINDOW, WM_SHOWWINDOW, PM_REMOVE, &rec)
            .expect("WM_SHOWWINDOW filtered pop");
        assert_eq!(show_msg.message, WM_SHOWWINDOW);

        assert!(rt.destroy_window(h1, &rec));
        assert!(!rt.destroy_window(h1, &rec), "double destroy returns false");
        assert_eq!(rt.active_window_count(), 1);
        assert!(rt.window_state(h1).unwrap().destroyed);

        // WM_DESTROY & WM_QUIT queued cleanly on destroy.
        let d_msg = rt
            .peek_message_a(h1, WM_DESTROY, WM_QUIT, PM_REMOVE, &rec)
            .expect("WM_DESTROY");
        assert_eq!(d_msg.message, WM_DESTROY);
        let q_msg = rt
            .peek_message_a(h1, WM_DESTROY, WM_QUIT, PM_REMOVE, &rec)
            .expect("WM_QUIT");
        assert_eq!(q_msg.message, WM_QUIT);

        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn window_resize_bridges_directly_to_swapchain_bridge_including_minimized_0x0() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();
        let bridge = Arc::new(Mutex::new(
            SwapchainBridge::new(
                SwapchainConfig {
                    width: 1280,
                    height: 720,
                    ..SwapchainConfig::default()
                },
                SwapchainCapabilities::default(),
                Some(&rec),
            )
            .expect("swapchain"),
        ));
        rt.attach_swapchain_bridge(Arc::clone(&bridge));

        let hwnd = rt
            .create_window_ex(false, CreateWindowDesc::default(), &rec)
            .expect("create window");

        let min_state = rt
            .resize_window(hwnd, 0, 0, &rec)
            .expect("minimize")
            .expect("attached swapchain state");
        assert_eq!(min_state, SwapchainState::Minimized);
        assert_eq!(bridge.lock().unwrap().state(), SwapchainState::Minimized);

        let active_state = rt
            .resize_window(hwnd, 1920, 1080, &rec)
            .expect("restore")
            .expect("attached swapchain state");
        assert_eq!(active_state, SwapchainState::Active);
        assert_eq!(bridge.lock().unwrap().dimensions(), (1920, 1080));
        assert_eq!(bridge.lock().unwrap().resize_count(), 2);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }
    #[test]
    fn guest_posts_cannot_impersonate_system_input() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();
        let h = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-input
        assert!(!rt.post_message(h, 0xff, 0, 0x5241_0000_0000_0001));
        assert!(rt.peek_message_a(h, 0xff, 0xff, PM_REMOVE, &rec).is_none());
    }

    #[test]
    fn interactive_desktop_messages_pack_wheel_dpi_focus_close_and_keys() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();
        let h1 = rt
            .create_window_ex(
                true,
                CreateWindowDesc {
                    x: 120,
                    y: 80,
                    width: 800,
                    height: 600,
                    ..CreateWindowDesc::default()
                },
                &rec,
            )
            .unwrap();
        let h2 = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();

        // Focus transitions post WM_KILLFOCUS to prev and WM_SETFOCUS to next.
        rt.post_focus_change(h1, h2);
        rt.post_focus_change(h2, h2); // no-op
        let kf = rt
            .peek_message_a(h1, WM_KILLFOCUS, WM_KILLFOCUS, PM_REMOVE, &rec)
            .expect("WM_KILLFOCUS");
        assert_eq!(kf.wparam, h2);
        let sf = rt
            .peek_message_a(h2, WM_SETFOCUS, WM_SETFOCUS, PM_REMOVE, &rec)
            .expect("WM_SETFOCUS");
        assert_eq!(sf.wparam, h1);
        assert!(rt
            .peek_message_a(h2, WM_KILLFOCUS, WM_KILLFOCUS, PM_REMOVE, &rec)
            .is_none());

        // Vertical & horizontal mouse wheel pack signed deltas and screen coordinates.
        assert!(rt.post_mouse_wheel(h1, false, -WHEEL_DELTA, 0x0008, -12, 340));
        let vw = rt
            .peek_message_a(h1, WM_MOUSEWHEEL, WM_MOUSEWHEEL, PM_REMOVE, &rec)
            .expect("WM_MOUSEWHEEL");
        assert_eq!((vw.wparam >> 16) as u16 as i16, -WHEEL_DELTA);
        assert_eq!((vw.wparam & 0xFFFF) as u16, 0x0008);
        assert_eq!((vw.lparam & 0xFFFF) as u16 as i16, -12);
        assert_eq!((vw.lparam >> 16) as u16 as i16, 340);

        assert!(rt.post_mouse_wheel(h1, true, WHEEL_DELTA, 0x0004, 64, 96));
        let hw = rt
            .peek_message_a(h1, WM_MOUSEHWHEEL, WM_MOUSEHWHEEL, PM_REMOVE, &rec)
            .expect("WM_MOUSEHWHEEL");
        assert_eq!((hw.wparam >> 16) as u16 as i16, WHEEL_DELTA);
        assert_eq!((hw.wparam & 0xFFFF) as u16, 0x0004);

        // WM_DPICHANGED packs (dpi_y << 16) | dpi_x.
        assert!(rt.post_dpi_changed(h1, 144, 192, 0x1234_5678));
        let dpi = rt
            .peek_message_a(h1, WM_DPICHANGED, WM_DPICHANGED, PM_REMOVE, &rec)
            .expect("WM_DPICHANGED");
        assert_eq!(dpi.wparam, (192u64 << 16) | 144u64);
        assert_eq!(dpi.lparam, 0x1234_5678);

        // WM_KEYDOWN + WM_CHAR round-trip via wide peek.
        assert!(rt.post_message(h1, WM_KEYDOWN, u64::from(b'A'), 1));
        assert!(rt.post_message(h1, WM_CHAR, u64::from(b'a'), 1));
        assert_eq!(
            rt.peek_message_a(h1, WM_KEYDOWN, WM_KEYDOWN, PM_REMOVE, &rec)
                .unwrap()
                .wparam,
            u64::from(b'A')
        );
        assert_eq!(
            rt.peek_message(true, h1, WM_CHAR, WM_CHAR, PM_REMOVE, &rec)
                .unwrap()
                .0
                .wparam,
            u64::from(b'a')
        );

        // WM_CLOSE request queued on live window, rejected after destroy.
        assert!(rt.post_close_request(h1));
        assert_eq!(
            rt.peek_message_a(h1, WM_CLOSE, WM_CLOSE, PM_REMOVE, &rec)
                .unwrap()
                .message,
            WM_CLOSE
        );
        assert!(rt.destroy_window(h1, &rec));
        assert!(!rt.post_close_request(h1));
    }

    #[test]
    fn entry341_wndproc_reentrancy_defers_lifecycle_messages() {
        use std::cell::RefCell;

        let rt = WindowRuntime::new();
        let rec = test_recorder();
        let hwnd = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .expect("create window");

        // Drain initial queued messages from CreateWindowExW.
        while rt.peek_message_a(hwnd, 0, 0, PM_REMOVE, &rec).is_some() {}

        // Simulate winit 0.30's RefCell<EventLoopRunner> held mutably during WndProc.
        let runner = RefCell::new(Vec::<u32>::new());
        let send_msg = |msg: u32, wparam: u64, lparam: u64| {
            if is_in_wndproc_dispatch() && should_defer_wndproc_lifecycle_message(msg) {
                assert!(rt.post_message(hwnd, msg, wparam, lparam));
                return;
            }
            let _guard = WndProcDispatchGuard::enter();
            let mut state = runner
                .try_borrow_mut()
                .expect("winit EventLoopRunner RefCell must not be re-entrantly borrowed");
            state.push(msg);
            if msg == WM_CREATE {
                // Nested lifecycle notifications must defer instead of re-entering.
                assert!(rt.post_message(hwnd, WM_ACTIVATE, 1, 0));
            }
        };

        assert!(!is_in_wndproc_dispatch());
        assert_eq!(wndproc_dispatch_depth(), 0);
        assert!(!should_defer_wndproc_lifecycle_message(WM_NCCREATE));
        assert!(!should_defer_wndproc_lifecycle_message(WM_CREATE));
        assert!(!should_defer_wndproc_lifecycle_message(WM_DPICHANGED));
        assert!(should_defer_wndproc_lifecycle_message(WM_SIZE));
        assert!(should_defer_wndproc_lifecycle_message(WM_ACTIVATE));
        assert!(should_defer_wndproc_lifecycle_message(WM_SETFOCUS));
        assert!(should_defer_wndproc_lifecycle_message(WM_KILLFOCUS));
        assert!(should_defer_wndproc_lifecycle_message(WM_SHOWWINDOW));

        {
            let _outer = WndProcDispatchGuard::enter();
            assert!(is_in_wndproc_dispatch());
            assert_eq!(wndproc_dispatch_depth(), 1);
            // Inside active WndProc, these defer cleanly without double-borrowing `runner`.
            let _borrowed = runner.borrow_mut();
            send_msg(WM_SIZE, SIZE_RESTORED, ((720u64) << 16) | 1280u64);
            send_msg(WM_ACTIVATE, 1, 0);
            send_msg(WM_SETFOCUS, 0, 0);
            send_msg(WM_KILLFOCUS, 0, 0);
            send_msg(WM_SHOWWINDOW, 1, 0);
        }
        assert!(!is_in_wndproc_dispatch());
        assert_eq!(wndproc_dispatch_depth(), 0);

        // Once outside the outer WndProc, queued lifecycle messages drain in FIFO order.
        let mut drained = Vec::new();
        while let Some(m) = rt.peek_message_a(hwnd, 0, 0, PM_REMOVE, &rec) {
            drained.push(m.message);
            send_msg(m.message, m.wparam, m.lparam);
        }
        assert_eq!(
            drained,
            vec![
                WM_SIZE,
                WM_ACTIVATE,
                WM_SETFOCUS,
                WM_KILLFOCUS,
                WM_SHOWWINDOW
            ]
        );
        assert_eq!(
            *runner.borrow(),
            vec![
                WM_SIZE,
                WM_ACTIVATE,
                WM_SETFOCUS,
                WM_KILLFOCUS,
                WM_SHOWWINDOW
            ]
        );
    }
}
