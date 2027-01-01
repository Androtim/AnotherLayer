//! The window queue and its packet store share one lock. A guest call never runs
//! with that lock held. Each PE64 thread runs on its own host thread.
use super::{WindowMessage, WindowQueues, WindowRuntime};
use crate::win64_os_ext::{
    engine_ui_sys::RIDEV_NOLEGACY,
    godot_batch3::normalize_generic_vk,
    godot_user32_batch6::{
        RIM_TYPEKEYBOARD, VIRTUAL_RAW_KEYBOARD_HANDLE, VIRTUAL_RAW_MOUSE_HANDLE,
    },
    sdl3_raylib_wgpu::QS_RAWINPUT,
};
use al_rhi::wsi_presenter::{HostKey, KeyAction};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, ThreadId};

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-input
pub const WM_INPUT: u32 = 0xff;
// Keep about one second at 1 kHz, plus a separate grace period for callers
// that remove messages but skip DefWindowProc. Never reuse a session's IDs.
const MAX_PENDING: usize = 1024;
const MAX_DELIVERED: usize = 128;
const RAW_TAG: u64 = 0x5241;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputheader
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawkeyboard
// A 24-byte Win64 header followed by the device data. Both sizes are aligned to 8 bytes.
const MOUSE_PACKET_SIZE: usize = 48;
const KEYBOARD_PACKET_SIZE: usize = 40;
static NEXT_ID: AtomicU64 = AtomicU64::new(RAW_TAG << 48);

#[derive(Debug, Clone, Copy)]
enum PacketKind {
    MouseMotion,
    MouseDown(usize),
    MouseUp { button: usize, press: Option<u64> },
    Keyboard,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RawInputPacket {
    bytes: [u8; MOUSE_PACKET_SIZE],
    kind: PacketKind,
}

impl RawInputPacket {
    pub(crate) fn as_slice(&self) -> &[u8] {
        let size = match self.kind {
            PacketKind::Keyboard => KEYBOARD_PACKET_SIZE,
            _ => MOUSE_PACKET_SIZE,
        };
        &self.bytes[..size]
    }

    fn keyboard(scan: u16, vkey: u16, up: bool, message: u32) -> Self {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawkeyboard
        let flags: u16 = u16::from(up)
            | match scan >> 8 {
                0xe0 => 2,
                0xe1 => 4,
                _ => 0,
            };
        let mut bytes = [0; MOUSE_PACKET_SIZE];
        bytes[..4].copy_from_slice(&RIM_TYPEKEYBOARD.to_le_bytes());
        bytes[4..8].copy_from_slice(&(KEYBOARD_PACKET_SIZE as u32).to_le_bytes());
        bytes[8..16].copy_from_slice(&(VIRTUAL_RAW_KEYBOARD_HANDLE as u64).to_le_bytes());
        bytes[24..26].copy_from_slice(&(scan & 255).to_le_bytes());
        bytes[26..28].copy_from_slice(&flags.to_le_bytes());
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
        // Legacy VKs share the generic modifier value. The scan identifies the side.
        bytes[30..32].copy_from_slice(&normalize_generic_vk(vkey).to_le_bytes());
        bytes[32..36].copy_from_slice(&message.to_le_bytes());
        Self {
            bytes,
            kind: PacketKind::Keyboard,
        }
    }
}

#[derive(Debug)]
struct KeyPress {
    target: u64,
    vkey: u16,
    no_legacy: bool,
    break_message: u32,
}

#[derive(Debug)]
struct Packet {
    changed: bool,
    observed: bool,
    owner: ThreadId,
    target: u64,
    id: u64,
    data: RawInputPacket,
}

#[derive(Default, Debug)]
pub(super) struct RawMouse {
    registration: Option<(u64, u32)>,
    source: Option<u64>,
    remainder: [i64; 2],
    held: [Option<u64>; 3],
    legacy: u16,
    keyboard_registration: Option<(u64, u32)>,
    keys: BTreeMap<(u64, u16), KeyPress>,
    pending: VecDeque<Packet>,
    delivered: VecDeque<Packet>,
}

pub(super) fn system_input(message: u32, lparam: u64) -> bool {
    message == WM_INPUT && lparam >> 48 == RAW_TAG
}

impl RawMouse {
    fn reset_delivery(&mut self) {
        self.remainder = [0; 2];
        self.held = [None; 3];
        self.legacy = 0;
    }

    fn destroy_target(&mut self, hwnd: u64) {
        if self.source == Some(hwnd) {
            self.source = None;
            self.reset_delivery();
        }
        if self.registration.is_some_and(|(target, _)| target == hwnd) {
            self.registration = None;
            self.reset_delivery();
        }
        if self
            .keyboard_registration
            .is_some_and(|(target, _)| target == hwnd)
        {
            self.keyboard_registration = None;
        }
        self.keys.retain(|_, press| press.target != hwnd);
        self.pending.retain(|p| p.target != hwnd);
        self.delivered.retain(|p| p.target != hwnd);
    }

    pub(super) fn reset_source_motion(&mut self, hwnd: u64) {
        if self.source == Some(hwnd) {
            self.reset_delivery();
        }
    }

    pub(super) fn reset_keyboard(&mut self, source: u64) {
        self.keys.retain(|&(hwnd, _), _| hwnd != source);
    }

    fn reserved_releases(&self) -> usize {
        self.held.iter().flatten().count() + self.keys.len()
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
    pub(super) fn destroy_raw_input(&mut self, hwnd: u64, time_ms: u32) {
        self.raw.destroy_target(hwnd);

        // A destroyed source cannot deliver later host releases. Transfer
        // each live recipient's existing reservation to a single break.
        let mut releases = Vec::new();
        self.raw.keys.retain(|&(source, scan), press| {
            if source != hwnd {
                return true;
            }
            releases.push((press.target, scan, press.vkey, press.break_message));
            false
        });
        for (target, scan, vkey, message) in releases {
            if self.entries.get(&target).is_some_and(|win| !win.destroyed) {
                self.enqueue(
                    target,
                    time_ms,
                    RawInputPacket::keyboard(scan, vkey, true, message),
                );
            }
        }
    }

    fn destination(&self, source: u64) -> Option<(u64, u32)> {
        let (target, flags) = self.raw.registration?;
        let win = self.entries.get(&source)?;
        (self.raw.source == Some(source) && win.visible && !win.minimized)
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
            match p.data.kind {
                PacketKind::MouseMotion => {
                    discard = Some(i);
                    break;
                }
                PacketKind::MouseDown(button) => down[button] = Some((i, p.id)),
                PacketKind::MouseUp { button, press } => {
                    if let Some((index, id)) = down[button].take() {
                        if press == Some(id) {
                            pair = Some((index, i));
                        }
                    }
                }
                PacketKind::Keyboard => {}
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

    fn enqueue_mouse(
        &mut self,
        target: u64,
        time_ms: u32,
        (x, y): (i32, i32),
        buttons: u16,
        data: u16,
    ) -> bool {
        if !self.entries.get(&target).is_some_and(|win| !win.destroyed) {
            return false;
        }
        let reserved = self.raw.reserved_releases();
        let kind = if matches!(buttons, 1..=0x20) {
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
            // A release flag is the corresponding press flag shifted left once.
            let bit = buttons.trailing_zeros() as usize;
            let button = bit / 2;
            let down = bit % 2 == 0;
            let mask = 1 << (button * 2);
            let press = self.raw.held[button];
            if down {
                self.raw.legacy &= !mask;
            } else if self.raw.legacy & mask != 0 {
                self.raw.legacy &= !mask;
                return false;
            }
            let reserved = reserved
                .saturating_sub(usize::from(press.is_some()))
                .saturating_add(usize::from(down));
            while self.raw.pending.len() >= MAX_PENDING.saturating_sub(reserved) {
                if !self.make_button_room(target) {
                    if down && press.is_none() {
                        self.raw.legacy |= mask;
                    }
                    return false;
                }
            }
            if down {
                PacketKind::MouseDown(button)
            } else {
                PacketKind::MouseUp { button, press }
            }
        } else {
            // Preserve the last 64 entries for edges without using a slot
            // already reserved by any admitted press in this guest.
            if self.raw.pending.len() >= MAX_PENDING.saturating_sub(reserved.max(64)) {
                return false;
            }
            PacketKind::MouseMotion
        };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
        // RIM_TYPEMOUSE, RIM_INPUT, relative motion and unused fields are zero.
        let mut bytes = [0; MOUSE_PACKET_SIZE];
        bytes[4..8].copy_from_slice(&(MOUSE_PACKET_SIZE as u32).to_le_bytes());
        bytes[8..16].copy_from_slice(&(VIRTUAL_RAW_MOUSE_HANDLE as u64).to_le_bytes());
        bytes[28..30].copy_from_slice(&buttons.to_le_bytes());
        bytes[30..32].copy_from_slice(&data.to_le_bytes());
        bytes[36..40].copy_from_slice(&x.to_le_bytes());
        bytes[40..44].copy_from_slice(&y.to_le_bytes());
        let id = self.enqueue(target, time_ms, RawInputPacket { bytes, kind });
        match kind {
            PacketKind::MouseDown(button) => self.raw.held[button] = Some(id),
            PacketKind::MouseUp { button, .. } => self.raw.held[button] = None,
            _ => {}
        }
        true
    }

    fn keyboard_destination(&self, source: u64) -> Option<(u64, bool)> {
        let (target, flags) = self.raw.keyboard_registration?;
        let win = self.entries.get(&source)?;
        (!win.destroyed && win.visible && !win.minimized).then_some((
            if target == 0 { source } else { target },
            flags & RIDEV_NOLEGACY == RIDEV_NOLEGACY,
        ))
    }

    pub(super) fn keyboard_suppresses_legacy(&self, source: u64) -> bool {
        self.keyboard_destination(source)
            .is_some_and(|(_, no_legacy)| no_legacy)
    }

    // Only the ordered guest-window keyboard path calls this. The host
    // bridge reports focus loss as matching Ups followed by Reset.
    pub(super) fn route_raw_keyboard(
        &mut self,
        source: u64,
        key: HostKey,
        time_ms: u32,
        message: u32,
    ) -> bool {
        let identity = (source, key.scan);
        if key.action == KeyAction::Up {
            // Use the admitted make even after a layout change or a visibility
            // request. Its target stays live until removal, change or Reset.
            let Some(press) = self.raw.keys.remove(&identity) else {
                return false;
            };
            self.enqueue(
                press.target,
                time_ms,
                RawInputPacket::keyboard(key.scan, press.vkey, true, message),
            );
            return press.no_legacy;
        }
        let Some((target, no_legacy)) = self.keyboard_destination(source) else {
            return false;
        };
        if let Some(press) = self.raw.keys.get(&identity) {
            if matches!(key.action, KeyAction::Down | KeyAction::Repeat) {
                let (target, no_legacy) = (press.target, press.no_legacy);
                if self.raw.pending.len()
                    < MAX_PENDING.saturating_sub(self.raw.reserved_releases().max(64))
                {
                    self.enqueue(
                        target,
                        time_ms,
                        RawInputPacket::keyboard(key.scan, press.vkey, false, message),
                    );
                }
                return no_legacy;
            }
            return false;
        }
        if key.action != KeyAction::Down
            || self
                .raw
                .pending
                .len()
                .saturating_add(self.raw.reserved_releases())
                .saturating_add(2)
                > MAX_PENDING
        {
            return false;
        }
        self.enqueue(
            target,
            time_ms,
            RawInputPacket::keyboard(key.scan, key.vkey, false, message),
        );
        self.raw.keys.insert(
            identity,
            KeyPress {
                target,
                vkey: key.vkey,
                no_legacy,
                // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
                // WM_KEYDOWN and WM_SYSKEYDOWN precede their matching up IDs.
                break_message: message.saturating_add(1),
            },
        );
        no_legacy
    }

    // The target was validated under this lock by registration or routing.
    fn enqueue(&mut self, target: u64, time_ms: u32, data: RawInputPacket) -> u64 {
        let win = self.entries.get_mut(&target).unwrap();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        self.raw.pending.push_back(Packet {
            changed: true,
            observed: false,
            owner: win.owner,
            target,
            id,
            data,
        });
        win.messages.push_back(WindowMessage {
            hwnd: target,
            message: WM_INPUT,
            wparam: 0,
            lparam: id,
            time_ms,
        });
        id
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

    #[cfg(test)]
    pub(crate) fn register_raw_mouse(&self, registration: Option<(u64, u32)>) -> bool {
        self.register_raw_devices(Some(registration), None)
    }

    pub(crate) fn register_raw_devices(
        &self,
        mouse: Option<Option<(u64, u32)>>,
        keyboard: Option<Option<(u64, u32)>>,
    ) -> bool {
        if !self.accepts_raw_input() {
            return false;
        }
        let mut q = self.queues();
        for (target, _) in [mouse, keyboard].into_iter().flatten().flatten() {
            if target != 0 && !q.entries.get(&target).is_some_and(|w| !w.destroyed) {
                return false;
            }
        }
        if let Some(registration) = mouse.filter(|&value| value != q.raw.registration) {
            q.raw.registration = registration;
            q.raw.reset_delivery();
        }
        if let Some(registration) = keyboard.filter(|&value| value != q.raw.keyboard_registration) {
            q.raw.keyboard_registration = registration;
            q.raw.keys.retain(|&(source, _), press| match registration {
                Some((0, _)) => press.target == source,
                Some((target, _)) => press.target == target,
                None => false,
            });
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
            .is_some_and(|w| w.visible && !w.minimized)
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
            q.enqueue_mouse(target, self.elapsed_ms(), (x, y), 0, 0);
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
        q.enqueue_mouse(target, self.elapsed_ms(), (0, 0), buttons, data) && no_legacy
    }

    pub(crate) fn raw_queue_status(&self, clear_changed: bool) -> u32 {
        if !self.accepts_raw_input() {
            return 0;
        }
        self.queues().raw.status(clear_changed)
    }

    pub(crate) fn raw_input_buffer_size(&self) -> usize {
        if !self.accepts_raw_input() {
            return 0;
        }
        let owner = thread::current().id();
        self.queues()
            .raw
            .pending
            .iter()
            .find(|p| p.owner == owner)
            .map_or(0, |p| p.data.as_slice().len())
    }

    /// Take whole packets in arrival order, across all windows of this thread.
    /// If the first packet cannot fit, report its size without removing it.
    pub(crate) fn drain_raw_input(&self, capacity: usize) -> Result<Vec<RawInputPacket>, usize> {
        if !self.accepts_raw_input() {
            return Ok(Vec::new());
        }
        let owner = thread::current().id();
        let mut q = self.queues();
        let mut ids = BTreeSet::new();
        let mut packets = Vec::new();
        let mut remaining = capacity;
        for packet in q.raw.pending.iter().filter(|p| p.owner == owner) {
            let size = packet.data.as_slice().len();
            if size > remaining {
                if packets.is_empty() {
                    return Err(size);
                }
                break;
            }
            remaining -= size;
            ids.insert(packet.id);
            packets.push(packet.data);
        }
        if !ids.is_empty() {
            q.raw.pending.retain(|p| !ids.contains(&p.id));
            for win in q.entries.values_mut().filter(|w| w.owner == owner) {
                win.messages
                    .retain(|m| m.message != WM_INPUT || !ids.contains(&m.lparam));
            }
        }
        Ok(packets)
    }

    pub(crate) fn raw_input_data(&self, id: u64) -> Option<RawInputPacket> {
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
            return Some(p.data);
        }
        let p = q
            .raw
            .pending
            .iter_mut()
            .find(|p| p.id == id && p.owner == owner)?;
        p.observed = true;
        Some(p.data)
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
