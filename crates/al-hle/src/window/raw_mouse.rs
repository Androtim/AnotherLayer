//! The window queue and its packet store share one lock. A guest call never runs
//! with that lock held. Each PE64 thread runs on its own host thread.
use super::{WindowMessage, WindowQueues, WindowRuntime};
use crate::win64_os_ext::godot_user32_batch6::VIRTUAL_RAW_MOUSE_HANDLE;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, ThreadId};

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-input
pub const WM_INPUT: u32 = 0xff;
// Keep about one second at 1 kHz, plus a separate grace period for callers
// that remove messages but skip DefWindowProc. Never reuse a session's IDs.
const MAX_PENDING: usize = 1024;
const MAX_DELIVERED: usize = 128;
const RAW_TAG: u64 = 0x5241;
static NEXT_ID: AtomicU64 = AtomicU64::new(RAW_TAG << 48);

#[derive(Debug)]
struct Packet {
    owner: ThreadId,
    target: u64,
    id: u64,
    bytes: [u8; 48],
}

#[derive(Default, Debug)]
pub(super) struct RawMouse {
    registration: Option<(u64, u32)>,
    source: Option<u64>,
    remainder: [i64; 2],
    pending: VecDeque<Packet>,
    delivered: VecDeque<Packet>,
}

pub(super) fn system_input(message: u32, lparam: u64) -> bool {
    message == WM_INPUT && lparam >> 48 == RAW_TAG
}

impl RawMouse {
    pub(super) fn destroy(&mut self, hwnd: u64) {
        if self.source == Some(hwnd) {
            self.source = None;
            self.remainder = [0; 2];
        }
        if self.registration.is_some_and(|(target, _)| target == hwnd) {
            self.registration = None;
            self.remainder = [0; 2];
        }
        self.pending.retain(|p| p.target != hwnd);
        self.delivered.retain(|p| p.target != hwnd);
    }

    pub(super) fn remove(&mut self, id: u64) {
        if let Some(i) = self.pending.iter().position(|p| p.id == id) {
            if self.delivered.len() == MAX_DELIVERED {
                self.delivered.pop_front();
            }
            self.delivered.push_back(self.pending.remove(i).unwrap());
        }
    }

    fn destination(&self, source: u64) -> Option<(u64, u32)> {
        let (target, flags) = self.registration?;
        (self.source == Some(source)).then_some((if target == 0 { source } else { target }, flags))
    }
}

impl WindowQueues {
    fn enqueue(&mut self, target: u64, time_ms: u32, x: i32, y: i32) {
        if self.raw.pending.len() == MAX_PENDING {
            return;
        }
        let Some(win) = self.entries.get_mut(&target).filter(|win| !win.destroyed) else {
            return;
        };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputheader
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
        // Win64: two 24-byte records. RIM_TYPEMOUSE, RIM_INPUT, relative
        // movement, unused fields and alignment padding all have value zero.
        let mut bytes = [0; 48];
        bytes[4..8].copy_from_slice(&48u32.to_le_bytes());
        bytes[8..16].copy_from_slice(&(VIRTUAL_RAW_MOUSE_HANDLE as u64).to_le_bytes());
        bytes[36..40].copy_from_slice(&x.to_le_bytes());
        bytes[40..44].copy_from_slice(&y.to_le_bytes());
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        self.raw.pending.push_back(Packet {
            owner: win.owner,
            target,
            id,
            bytes,
        });
        win.messages.push_back(WindowMessage {
            hwnd: target,
            message: WM_INPUT,
            wparam: 0,
            lparam: id,
            time_ms,
        });
    }
}

impl WindowRuntime {
    /// Keep a late worker from registering or reading input in the next guest.
    #[cfg(target_os = "linux")]
    pub fn for_linux_guest(input: &std::sync::Arc<crate::InputRuntime>) -> Self {
        Self {
            guest: Some(std::sync::Arc::downgrade(input)),
            ..Self::new()
        }
    }

    pub(crate) fn accepts_raw_input(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(guest) = &self.guest {
            use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
            return guest
                .upgrade()
                .is_some_and(|input| GuestThreadGuard::owns(&input) && !input.output_closed());
        }
        true
    }

    pub(crate) fn register_raw_mouse(&self, registration: Option<(u64, u32)>) -> bool {
        if !self.accepts_raw_input() {
            return false;
        }
        let mut q = self.queues();
        if let Some((target, _)) = registration {
            if target != 0 && !q.entries.get(&target).is_some_and(|w| !w.destroyed) {
                return false;
            }
        }
        q.raw.registration = registration;
        q.raw.remainder = [0; 2];
        true
    }

    pub(crate) fn clear_raw_input(&self) {
        let mut q = self.queues();
        for win in q.entries.values_mut() {
            win.messages.retain(|m| !system_input(m.message, m.lparam));
        }
        q.raw = RawMouse::default();
    }

    /// The presenter reports pointer focus and protocol availability in input order.
    pub fn raw_pointer_focus(&self, hwnd: u64, active: bool) {
        let mut q = self.queues();
        if active && q.entries.get(&hwnd).is_some_and(|w| !w.destroyed) {
            q.raw.source = Some(hwnd);
        } else if q.raw.source == Some(hwnd) {
            q.raw.source = None;
        } else {
            return;
        }
        q.raw.remainder = [0; 2];
    }

    /// Convert signed Wayland fixed-point deltas without rounding away from zero.
    pub fn post_relative_motion(&self, hwnd: u64, dx: i32, dy: i32) {
        let mut q = self.queues();
        let Some((target, _)) = q.raw.destination(hwnd) else {
            return;
        };
        // Spec: https://wayland.freedesktop.org/docs/html/ch04.html#sect-Protocol-wire
        let mut axis = |i: usize, delta: i32| {
            let sum = q.raw.remainder[i] + i64::from(delta);
            q.raw.remainder[i] = sum % 256;
            (sum / 256) as i32
        };
        let (x, y) = (axis(0, dx), axis(1, dy));
        if x != 0 || y != 0 {
            q.enqueue(target, self.elapsed_ms(), x, y);
        }
    }

    pub(crate) fn raw_input_data(&self, id: u64) -> Option<[u8; 48]> {
        if !self.accepts_raw_input() {
            return None;
        }
        let q = self.queues();
        let owner = thread::current().id();
        q.raw
            .delivered
            .iter()
            .rev()
            .chain(&q.raw.pending)
            .find(|p| p.id == id && p.owner == owner)
            .map(|p| p.bytes)
    }

    /// DefWindowProc can retire a removed message, never a queued one.
    pub fn finish_raw_input(&self, hwnd: u64, id: u64) {
        if !self.accepts_raw_input() {
            return;
        }
        let owner = thread::current().id();
        self.queues()
            .raw
            .delivered
            .retain(|p| p.id != id || p.target != hwnd || p.owner != owner);
    }
}

#[cfg(test)]
mod tests;
