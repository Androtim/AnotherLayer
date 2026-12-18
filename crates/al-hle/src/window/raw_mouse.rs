//! The window queue and its packet store share one lock. A guest call never runs
//! with that lock held. Each PE64 thread runs on its own host thread.
use super::{WindowMessage, WindowQueues, WindowRuntime};
use crate::win64_os_ext::{
    engine_ui_sys::RIDEV_NOLEGACY, godot_user32_batch6::VIRTUAL_RAW_MOUSE_HANDLE,
    sdl3_raylib_wgpu::QS_RAWINPUT,
};
use std::collections::{BTreeSet, VecDeque};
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
    changed: bool,
    observed: bool,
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
    held: u16,
    legacy: u16,
    pending: VecDeque<Packet>,
    delivered: VecDeque<Packet>,
}

pub(super) fn system_input(message: u32, lparam: u64) -> bool {
    message == WM_INPUT && lparam >> 48 == RAW_TAG
}

impl RawMouse {
    fn reset_delivery(&mut self) {
        self.remainder = [0; 2];
        self.held = 0;
        self.legacy = 0;
    }

    pub(super) fn destroy(&mut self, hwnd: u64) {
        if self.source == Some(hwnd) {
            self.source = None;
            self.reset_delivery();
        }
        if self.registration.is_some_and(|(target, _)| target == hwnd) {
            self.registration = None;
            self.reset_delivery();
        }
        self.pending.retain(|p| p.target != hwnd);
        self.delivered.retain(|p| p.target != hwnd);
    }

    pub(super) fn reset_source_motion(&mut self, hwnd: u64) {
        if self.source == Some(hwnd) {
            self.reset_delivery();
        }
    }

    pub(super) fn has_pending(&self, owner: ThreadId) -> bool {
        self.pending.iter().any(|p| p.owner == owner)
    }

    pub(super) fn protect(&mut self, id: u64) {
        if let Some(p) = self.pending.iter_mut().find(|p| p.id == id) {
            p.observed = true;
        }
    }

    pub(super) fn status(&mut self, clear_changed: bool) -> u32 {
        let owner = thread::current().id();
        let mut bits = 0;
        for packet in self.pending.iter_mut().filter(|p| p.owner == owner) {
            bits |= QS_RAWINPUT << 16;
            if packet.changed {
                bits |= QS_RAWINPUT;
                packet.changed = !clear_changed;
            }
        }
        bits
    }

    pub(super) fn remove(&mut self, id: u64) {
        if let Some(i) = self.pending.iter().position(|p| p.id == id) {
            if self.delivered.len() == MAX_DELIVERED {
                self.delivered.pop_front();
            }
            self.delivered.push_back(self.pending.remove(i).unwrap());
        }
    }
}

impl WindowQueues {
    fn destination(&self, source: u64) -> Option<(u64, u32)> {
        let (target, flags) = self.raw.registration?;
        let win = self.entries.get(&source)?;
        (self.raw.source == Some(source) && win.visible && !super::minimized(win.show_cmd))
            .then_some((if target == 0 { source } else { target }, flags))
    }

    // Reclaim only unobserved packets for this target. Remove their messages
    // under the same queue lock. Never discard half of a button sequence.
    fn make_button_room(&mut self, target: u64) -> bool {
        let mut down = [None; 3];
        let mut pair = None;
        let mut discard = None;
        for (i, p) in self.raw.pending.iter().enumerate() {
            if p.target != target || p.observed {
                continue;
            }
            let flag = p.bytes[28];
            if flag == 0 {
                discard = Some(i); // motion or wheel
                break;
            }
            let bit = flag.trailing_zeros() as usize;
            if bit % 2 == 0 {
                down[bit / 2] = Some(i);
            } else if let Some(press) = down[bit / 2].take() {
                pair = Some((press, i));
            }
        }
        let (one, two) = if let Some(i) = discard {
            (i, None)
        } else if let Some((press, release)) = pair {
            (release, Some(press))
        } else {
            return false;
        };
        let queue = &mut self.entries.get_mut(&target).unwrap().messages;
        for i in [Some(one), two].into_iter().flatten() {
            let id = self.raw.pending.remove(i).unwrap().id;
            queue.retain(|m| m.message != WM_INPUT || m.lparam != id);
        }
        true
    }

    fn enqueue(
        &mut self,
        target: u64,
        time_ms: u32,
        (x, y): (i32, i32),
        buttons: u16,
        data: u16,
    ) -> bool {
        // Reserve the last 64 entries for transitions. A button can also
        // displace unobserved motion or a complete click at capacity.
        if matches!(buttons, 1..=0x20) {
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
            // A release flag is the corresponding press flag shifted left once.
            // Reserve room for every admitted press's eventual release, even
            // when older packets for other targets occupy the whole queue.
            let down = matches!(buttons, 1 | 4 | 16);
            let held = if down {
                self.raw.legacy &= !buttons;
                self.raw.held | buttons
            } else {
                let press = buttons >> 1;
                if self.raw.legacy & press != 0 {
                    self.raw.legacy &= !press;
                    return false;
                }
                self.raw.held & !press
            };
            while self.raw.pending.len() >= MAX_PENDING - held.count_ones() as usize {
                if !self.make_button_room(target) {
                    if down {
                        self.raw.legacy |= buttons;
                    }
                    return false;
                }
            }
            self.raw.held = held;
        } else if self.raw.pending.len() >= MAX_PENDING - 64 {
            return false;
        }
        let Some(win) = self.entries.get_mut(&target).filter(|win| !win.destroyed) else {
            return false;
        };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputheader
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
        // Win64: two 24-byte records. RIM_TYPEMOUSE, RIM_INPUT, relative
        // movement, unused fields and alignment padding all have value zero.
        let mut bytes = [0; 48];
        bytes[4..8].copy_from_slice(&48u32.to_le_bytes());
        bytes[8..16].copy_from_slice(&(VIRTUAL_RAW_MOUSE_HANDLE as u64).to_le_bytes());
        bytes[28..30].copy_from_slice(&buttons.to_le_bytes());
        bytes[30..32].copy_from_slice(&data.to_le_bytes());
        bytes[36..40].copy_from_slice(&x.to_le_bytes());
        bytes[40..44].copy_from_slice(&y.to_le_bytes());
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        self.raw.pending.push_back(Packet {
            changed: true,
            observed: false,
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
        true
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
        if q.raw.registration != registration {
            q.raw.registration = registration;
            q.raw.reset_delivery();
        }
        true
    }

    pub(crate) fn clear_raw_input(&self) {
        let mut q = self.queues();
        for win in q.entries.values_mut() {
            win.messages.retain(|m| !system_input(m.message, m.lparam));
        }
        q.raw = RawMouse::default();
    }

    /// Raw input and camera mode share the same source visibility policy.
    pub fn mouse_source_visible(&self, hwnd: u64) -> bool {
        self.queues()
            .entries
            .get(&hwnd)
            .is_some_and(|w| w.visible && !super::minimized(w.show_cmd))
    }

    /// Only a focus-following or matching explicit registration can request a lock.
    /// The Wayland window checks actual focus and protocol availability.
    pub fn raw_mouse_targets(&self, hwnd: u64) -> bool {
        self.queues()
            .raw
            .registration
            .is_some_and(|(target, _)| target == 0 || target == hwnd)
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
        q.raw.reset_delivery();
    }

    /// Convert signed Wayland fixed-point deltas without rounding away from zero.
    pub fn post_relative_motion(&self, hwnd: u64, dx: i32, dy: i32) {
        let mut q = self.queues();
        let Some((target, _)) = q.destination(hwnd) else {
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
            q.enqueue(target, self.elapsed_ms(), (x, y), 0, 0);
        }
    }

    /// Return true to suppress the legacy message. The presenter already
    /// resolved discrete/continuous wheel pairs and the sign of each axis.
    pub fn route_mouse_message(&self, hwnd: u64, message: u32, wparam: u32) -> bool {
        let mut q = self.queues();
        let Some((target, flags)) = q.destination(hwnd) else {
            return false;
        };
        let no_legacy = flags & RIDEV_NOLEGACY == RIDEV_NOLEGACY;
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/mouse-input-notifications
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
        let (buttons, data) = match message {
            0x0200 => return no_legacy, // Never derive motion from absolute coordinates.
            0x0201 => (1, 0),
            0x0202 => (2, 0),
            0x0204 => (4, 0),
            0x0205 => (8, 0),
            0x0207 => (16, 0),
            0x0208 => (32, 0),
            0x020a => (0x0400, (wparam >> 16) as u16),
            0x020e => (0x0800, (wparam >> 16) as u16),
            _ => return false,
        };
        q.enqueue(target, self.elapsed_ms(), (0, 0), buttons, data) && no_legacy
    }

    pub(crate) fn raw_queue_status(&self, clear_changed: bool) -> u32 {
        if !self.accepts_raw_input() {
            return 0;
        }
        self.queues().raw.status(clear_changed)
    }

    /// Take whole packets in arrival order, across all windows of this thread.
    /// No guest memory access or callbacks under the queue lock.
    pub(crate) fn drain_raw_input(&self, max_packets: usize) -> Vec<[u8; 48]> {
        if !self.accepts_raw_input() || max_packets == 0 {
            return Vec::new();
        }
        let owner = thread::current().id();
        let mut q = self.queues();
        let mut ids = BTreeSet::new();
        let mut packets = Vec::new();
        q.raw.pending.retain(|p| {
            if p.owner != owner || packets.len() >= max_packets {
                return true;
            }
            ids.insert(p.id);
            packets.push(p.bytes);
            false
        });
        if !ids.is_empty() {
            for win in q.entries.values_mut().filter(|w| w.owner == owner) {
                win.messages
                    .retain(|m| m.message != WM_INPUT || !ids.contains(&m.lparam));
            }
        }
        packets
    }

    pub(crate) fn raw_input_data(&self, id: u64) -> Option<[u8; 48]> {
        if !self.accepts_raw_input() {
            return None;
        }
        let mut q = self.queues();
        let owner = thread::current().id();
        if let Some(p) = q
            .raw
            .delivered
            .iter()
            .rev()
            .find(|p| p.id == id && p.owner == owner)
        {
            return Some(p.bytes);
        }
        let p = q
            .raw
            .pending
            .iter_mut()
            .find(|p| p.id == id && p.owner == owner)?;
        p.observed = true;
        Some(p.bytes)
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
