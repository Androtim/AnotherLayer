//! Stateful Win32 window lifecycle shims (`CreateWindowExA`, `CreateWindowExW`,
//! `ShowWindow`, `DestroyWindow`, `PeekMessageA`) with message queueing and
//! swapchain resize bridging into `al_rhi::SwapchainBridge`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-createwindowexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-peekmessagea

use al_core::{AlError, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_rhi::{SwapchainBridge, SwapchainState};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod raw_mouse;
pub use raw_mouse::WM_INPUT;
use raw_mouse::{system_input, RawMouse};

const USER32_DLL: &str = "user32.dll";

/// Sentinel coordinate/dimension used by Win32 `CreateWindowEx*` (`CW_USEDEFAULT`).
pub const CW_USEDEFAULT: i32 = i32::MIN;

// Standard Win32 window message identifiers.
pub const WM_CREATE: u32 = 0x0001;
pub const WM_DESTROY: u32 = 0x0002;
pub const WM_SIZE: u32 = 0x0005;
pub const WM_QUIT: u32 = 0x0012;
pub const WM_SHOWWINDOW: u32 = 0x0018;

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
    pub destroyed: bool,
    pub pending_messages: usize,
}

// A millisecond timestamp cannot order a key and raw mouse packet that
// arrived in the same dispatch but went to different windows.
#[derive(Debug, Default, Clone)]
struct Messages(VecDeque<(u64, WindowMessage)>);

impl Messages {
    fn push_back(&mut self, message: WindowMessage) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        self.0
            .push_back((NEXT.fetch_add(1, Ordering::Relaxed), message));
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
    destroyed: bool,
    messages: Messages,
    pending_resizes: VecDeque<(u32, u32)>,
}

impl WindowEntry {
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

#[derive(Default, Debug)]
struct WindowQueues {
    entries: BTreeMap<u64, WindowEntry>,
    raw: RawMouse,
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
        let hwnd = self.next_hwnd.fetch_add(1, Ordering::Relaxed);
        debug_assert!(hwnd != 0);

        let class_name = if desc.class_name.trim().is_empty() {
            "AlWindowClass".to_owned()
        } else {
            desc.class_name
        };
        let x = if desc.x == CW_USEDEFAULT { 0 } else { desc.x };
        let y = if desc.y == CW_USEDEFAULT { 0 } else { desc.y };
        let width = if desc.width == CW_USEDEFAULT {
            1280
        } else {
            desc.width.max(0) as u32
        };
        let height = if desc.height == CW_USEDEFAULT {
            720
        } else {
            desc.height.max(0) as u32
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
            owner: std::thread::current().id(),
            hwnd,
            class_name: class_name.clone(),
            title: desc.title.clone(),
            x,
            y,
            width,
            height,
            style: desc.style,
            ex_style: desc.ex_style,
            visible: initial_visible,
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
        fields.insert("title".to_owned(), TelemetryValue::Str(desc.title));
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
            win.visible = visible;
            if !visible {
                windows.raw.reset_source_motion(hwnd);
            }
        }
    }

    /// Updates visibility for `hwnd` (`ShowWindow`), returning its prior visibility state.
    pub fn show_window(&self, hwnd: u64, n_cmd_show: i32, recorder: &FlightRecorder) -> bool {
        let now_ms = self.elapsed_ms();
        let (found, prev_visible, new_visible, resize_dim) = {
            let mut windows = self.queues();
            let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
                return false;
            };
            let prev = win.visible;
            let next = n_cmd_show != SW_HIDE;
            win.visible = next;
            win.show_cmd = n_cmd_show;
            win.messages.push_back(WindowMessage {
                hwnd,
                message: WM_SHOWWINDOW,
                wparam: u64::from(next),
                lparam: 0,
                time_ms: now_ms,
            });
            let resize_dim = if n_cmd_show == SW_MINIMIZE || n_cmd_show == SW_SHOWMINIMIZED {
                win.pending_resizes.push_back((0, 0));
                win.messages.push_back(WindowMessage {
                    hwnd,
                    message: WM_SIZE,
                    wparam: SIZE_MINIMIZED,
                    lparam: 0,
                    time_ms: now_ms,
                });
                Some((0, 0))
            } else if n_cmd_show == SW_RESTORE && win.width > 0 && win.height > 0 {
                win.pending_resizes.push_back((win.width, win.height));
                win.messages.push_back(WindowMessage {
                    hwnd,
                    message: WM_SIZE,
                    wparam: SIZE_RESTORED,
                    lparam: ((u64::from(win.height) & 0xFFFF) << 16)
                        | (u64::from(win.width) & 0xFFFF),
                    time_ms: now_ms,
                });
                Some((win.width, win.height))
            } else {
                None
            };
            if !next || minimized(n_cmd_show) {
                windows.raw.reset_source_motion(hwnd);
            }
            (true, prev, next, resize_dim)
        };

        if !found {
            return false;
        }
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

    /// Applies a resize event to `hwnd`, queues `WM_SIZE`, and updates any attached `SwapchainBridge`.
    pub fn resize_window(
        &self,
        hwnd: u64,
        width: u32,
        height: u32,
        recorder: &FlightRecorder,
    ) -> Result<Option<SwapchainState>, AlError> {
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
            let minimized = width == 0 || height == 0;
            let lparam_size = ((u64::from(height) & 0xFFFF) << 16) | (u64::from(width) & 0xFFFF);
            win.messages.push_back(WindowMessage {
                hwnd,
                message: WM_SIZE,
                wparam: if minimized {
                    SIZE_MINIMIZED
                } else {
                    SIZE_RESTORED
                },
                lparam: lparam_size,
                time_ms: now_ms,
            });
            win.pending_resizes.push_back((width, height));
        }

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
        let remove = (remove_flags & PM_REMOVE) != 0;
        let has_range = msg_filter_min != 0 || msg_filter_max != 0;
        let range_max = if msg_filter_max == 0 {
            u32::MAX
        } else {
            msg_filter_max
        };

        let accepts_raw = self.accepts_raw_input();
        let found = {
            let mut windows = self.queues();
            let owner = std::thread::current().id();
            // Only merge queues for a read which can include this thread's
            // pending raw input. Preserve the existing selection otherwise.
            let merge = hwnd_filter == 0
                && accepts_raw
                && (msg_filter_min..=range_max).contains(&WM_INPUT)
                && windows.raw.has_pending(owner);
            let mut first = None;
            for (&hwnd, win) in &windows.entries {
                if (hwnd_filter != 0 && hwnd != hwnd_filter) || (merge && win.owner != owner) {
                    continue;
                }
                if let Some((pos, &(order, _))) =
                    win.messages.0.iter().enumerate().find(|(_, (_, msg))| {
                        (!has_range || (msg_filter_min..=range_max).contains(&msg.message))
                            && (!system_input(msg.message, msg.lparam)
                                || (accepts_raw && win.owner == owner))
                    })
                {
                    if !matches!(first, Some((prior, _, _)) if prior <= order) {
                        first = Some((order, hwnd, pos));
                    }
                    if !merge {
                        break;
                    }
                }
            }
            let picked = first
                .and_then(|(_, hwnd, pos)| {
                    let queue = &mut windows.entries.get_mut(&hwnd)?.messages.0;
                    if remove {
                        queue.remove(pos)
                    } else {
                        queue.get(pos).copied()
                    }
                })
                .map(|(_, msg)| msg);
            if let Some(msg) = picked.filter(|m| system_input(m.message, m.lparam)) {
                windows.raw.status(true);
                if remove {
                    windows.raw.remove(msg.lparam);
                } else {
                    windows.raw.protect(msg.lparam);
                }
            }
            picked
        };

        recorder.record_hle_call(USER32_DLL, "PeekMessageA", HleCallDisposition::Handled);
        found
    }

    /// Enqueues an arbitrary Win32 message into `hwnd`'s message queue.
    pub fn post_message(&self, hwnd: u64, message: u32, wparam: u64, lparam: u64) -> bool {
        // Only the packet store can post a message in its handle namespace.
        if system_input(message, lparam) {
            return false;
        }
        let now_ms = self.elapsed_ms();
        let mut windows = self.queues();
        let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
            return false;
        };
        win.messages.push_back(WindowMessage {
            hwnd,
            message,
            wparam,
            lparam,
            time_ms: now_ms,
        });
        true
    }

    /// Destroys a live window handle (`DestroyWindow`), queueing `WM_DESTROY` + `WM_QUIT`.
    pub fn destroy_window(&self, hwnd: u64, recorder: &FlightRecorder) -> bool {
        let now_ms = self.elapsed_ms();
        let destroyed = {
            let mut windows = self.queues();
            let Some(win) = windows.entries.get_mut(&hwnd).filter(|w| !w.destroyed) else {
                return false;
            };
            win.messages.retain(|m| !system_input(m.message, m.lparam));
            win.destroyed = true;
            win.visible = false;
            win.messages.push_back(WindowMessage {
                hwnd,
                message: WM_DESTROY,
                wparam: 0,
                lparam: 0,
                time_ms: now_ms,
            });
            win.messages.push_back(WindowMessage {
                hwnd,
                message: WM_QUIT,
                wparam: 0,
                lparam: 0,
                time_ms: now_ms,
            });
            windows.raw.destroy(hwnd);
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

    /// Returns a snapshot of the tracked window's current state, if known.
    #[must_use]
    pub fn window_state(&self, hwnd: u64) -> Option<WindowState> {
        let windows = self.queues();
        windows.entries.get(&hwnd).map(WindowEntry::to_state)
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
}
