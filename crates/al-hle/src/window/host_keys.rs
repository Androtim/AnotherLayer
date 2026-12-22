//! Host state advances at dispatch. The caller's synchronous keyboard
//! state advances on removal. Each packet retains its own translation.
use super::*;
use crate::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMState;
use crate::win64_os_ext::{godot_batch3::normalize_generic_vk, keyboard::LayoutId};
use al_rhi::wsi_presenter::{HostKey, KeyAction, KeyboardProfile};

#[derive(Debug, Clone)]
struct Packet {
    order: u64,
    snapshot: KeySnapshot,
    input: Input,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-keydown
// Bits 16..23 hold the eight-bit scan and bit 24 marks extended keys.
const SCANS: usize = 512;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeyboardstate
// Each of the 256 virtual keys can also be tracked independently.
const IDENTITIES: usize = SCANS + 256;

impl Packet {
    // Use the guest-visible make and E0 flag, including the shared
    // synthetic/physical left Ctrl and the distinct Pause/Num Lock scans.
    // Also protect each VK: filtered reads may observe two layouts'
    // downs for the same scan before either release is removed.
    fn identities(&self) -> [usize; 2] {
        let msg = self.input.message;
        [
            ((msg.lparam >> 16) & 0x1ff) as usize,
            SCANS + msg.wparam as usize,
        ]
    }

    fn release(&self) -> bool {
        self.input.message.lparam & (1 << 31) != 0
    }
}

#[derive(Debug, Clone)]
pub(super) struct Input {
    pub composition: Arc<crate::win64_os_ext::keyboard::Composition>,
    pub message: WindowMessage,
    pub layout: LayoutId,
    pub symbol: Option<(char, bool)>,
    pub epoch: u64,
}

#[derive(Debug, Clone, Copy)]
struct HeldKey {
    vk: u16,
    suppress_legacy: bool,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Keyboard {
    held: BTreeMap<u16, HeldKey>,
    recent_press: [u64; 4],
    locks: u8,
    // The guest may still need a left Ctrl release even after switching
    // to a layout where right Alt no longer supplies the Ctrl modifier.
    owes_ctrl: bool,
    // The classic Ctrl packet can be suppressed independently of polling state.
    owes_legacy_ctrl: bool,
    right_alt_level: bool,
    shift_after_alt: [bool; 2],
    awaiting_reset: bool,
    pending: VecDeque<Packet>,
    // At most one entry per observed scan or VK. Retain capacity across taps.
    observed: Vec<(usize, u64)>,
    recent: VecDeque<(u32, Input)>,
    pub epoch: u64,
}

impl Keyboard {
    fn state(&self, level_layout: bool) -> [u8; 256] {
        let mut keys = [0; 256];
        for &HeldKey { vk, .. } in self.held.values() {
            keys[usize::from(vk)] = 128;
            keys[usize::from(normalize_generic_vk(vk))] = 128;
        }
        if self.owes_ctrl && level_layout {
            keys[17] = 128;
            keys[162] = 128;
        }
        for (bit, vk) in [20, 144, 145].into_iter().enumerate() {
            keys[vk] |= (self.locks >> bit) & 1;
        }
        keys
    }

    fn snapshot(&self, keys: [u8; 256]) -> KeySnapshot {
        KeySnapshot {
            keys,
            right_alt_level: self.right_alt_level,
            shift_after_alt: self.shift_after_alt,
        }
    }

    pub(super) fn captured(&self, tag: u32, msg: WindowMessage) -> Option<Input> {
        self.recent
            .iter()
            .rev()
            .find(|(t, k)| *t == tag && k.message == msg)
            .map(|p| p.1.clone())
            .or_else(|| {
                self.pending
                    .iter()
                    .find(|k| k.order as u32 == tag && k.input.message == msg)
                    .map(|k| k.input.clone())
            })
    }

    pub(super) fn dequeue(
        &mut self,
        order: u64,
        remove: bool,
    ) -> Option<(u32, Option<KeySnapshot>)> {
        let pos = self.pending.iter().position(|k| k.order == order)?;
        let tag = order as u32;
        if !remove {
            return Some((tag, None));
        }
        let packet = self.pending.remove(pos)?;
        // A removed repeat can be the first down the guest sees. A
        // filtered read can also remove a newer down before an older up.
        for position in packet.identities() {
            if let Some(i) = self.observed.iter().position(|&(p, _)| p == position) {
                if order > self.observed[i].1 {
                    if packet.release() {
                        self.observed.swap_remove(i);
                    } else {
                        self.observed[i].1 = order;
                    }
                }
            } else if !packet.release() {
                self.observed.push((position, order));
            }
        }
        if self.recent.len() == 128 {
            self.recent.pop_front();
        }
        let current = !self.awaiting_reset && packet.input.epoch == self.epoch;
        self.recent.push_back((tag, packet.input));
        Some((tag, current.then_some(packet.snapshot)))
    }
}

impl WindowEntry {
    // Held positions and LED changes have no messages of their own.
    // Attach them to the last pending edge unless it has already been
    // superseded by a filtered read or a focus reset.
    fn publish_snapshot(
        &mut self,
        sync_keys: &mut std::collections::HashMap<std::thread::ThreadId, SyncKeys>,
        level_layout: bool,
    ) {
        let snapshot = self.keyboard.snapshot(self.keyboard.state(level_layout));
        let epoch = self.keyboard.epoch;
        if let Some(packet) = self.keyboard.pending.back_mut().filter(|k| {
            k.input.epoch == epoch
                && sync_keys
                    .get(&self.owner)
                    .map_or(true, |s| k.order > s.order)
        }) {
            packet.snapshot = snapshot;
        } else {
            sync_keys.insert(
                self.owner,
                SyncKeys {
                    hwnd: self.hwnd,
                    order: Messages::next_order(),
                    snapshot,
                },
            );
        }
    }

    pub(super) fn end_focus(&mut self, api: &GodotUser32FinalAMState, awaiting_reset: bool) {
        api.cancel_accent(self.guest_tid, self.hwnd);
        let keyboard = &mut self.keyboard;
        // A visibility request immediately retires polling state. Preserve
        // the make-to-VK associations until the ordered RHI releases arrive.
        keyboard.awaiting_reset = awaiting_reset;
        if !awaiting_reset {
            keyboard.held.clear();
            keyboard.shift_after_alt = [false; 2];
            keyboard.owes_ctrl = false;
            keyboard.owes_legacy_ctrl = false;
            keyboard.right_alt_level = false;
        }
        keyboard.recent_press.fill(0);
        keyboard.epoch = keyboard.epoch.wrapping_add(1);
        // Discard pending repeats only, never another window's packets.
        let repeat = |packet: &Packet| packet.input.message.lparam & 0xc0000000 == 0x40000000;
        self.messages.0.retain(|(n, _)| {
            !keyboard
                .pending
                .binary_search_by_key(n, |k| k.order)
                .is_ok_and(|idx| repeat(&keyboard.pending[idx]))
        });
        keyboard.pending.retain(|p| !repeat(p));
    }

    fn reserve_transition(&mut self, count: usize) {
        let pending = &mut self.keyboard.pending;
        if pending.len() + count <= keyboard::KEY_LIMIT {
            return;
        }

        // Keep the first release owed to each observed scan or VK, even
        // across a focus change or another overflow. At most 768 survive,
        // leaving room for both halves of an AltGr transition.
        const { assert!(IDENTITIES + 2 <= keyboard::KEY_LIMIT) };
        let mut after = [u64::MAX; IDENTITIES];
        for &(position, order) in &self.keyboard.observed {
            after[position] = order;
        }
        let mut keep = [false; keyboard::KEY_LIMIT];
        for (i, packet) in pending.iter().enumerate() {
            if !packet.release() {
                continue;
            }
            for position in packet.identities() {
                if packet.order > after[position] {
                    keep[i] = true;
                    after[position] = u64::MAX;
                }
            }
        }
        // Filter the same physical packets out of both queues without
        // disturbing posted messages or the original sequence numbers.
        self.messages.0.retain(|(n, _)| {
            pending
                .binary_search_by_key(n, |p| p.order)
                .map_or(true, |i| keep[i])
        });
        let mut flags = keep.into_iter();
        pending.retain(|_| flags.next().unwrap());
    }

    fn queue_key(
        &mut self,
        api: &GodotUser32FinalAMState,
        key: HostKey,
        time_ms: u32,
        keys: [u8; 256],
        alt: bool,
        layout: LayoutId,
    ) {
        use KeyAction::*;
        let up = key.action == Up;
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-syskeydown
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-keyup
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
        let make = crate::win64_os_ext::keyboard::legacy_make(key.scan);
        let message = WindowMessage {
            hwnd: self.hwnd,
            message: key_message_id(key, alt),
            wparam: u64::from(normalize_generic_vk(key.vkey)),
            lparam: 1
                | (u64::from(make) << 16)
                | (u64::from(key.scan >> 8 == 0xe0) << 24)
                | (u64::from(alt) << 29)
                | (u64::from(up || key.action == Repeat) << 30)
                | (u64::from(up) << 31),
            time_ms,
        };
        self.messages.push_back(message);
        let order = self.messages.0.back().unwrap().0;
        self.keyboard.pending.push_back(Packet {
            order,
            snapshot: self.keyboard.snapshot(keys),
            input: Input {
                composition: api.composition(self.guest_tid, self.hwnd),
                message,
                layout,
                symbol: key.text.map(|c| (c, key.dead)),
                epoch: self.keyboard.epoch,
            },
        });
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-syskeydown
fn key_message_id(key: HostKey, alt: bool) -> u32 {
    0x100 + 4 * u32::from(alt || key.vkey == 121) + u32::from(key.action == KeyAction::Up)
}

impl WindowRuntime {
    /// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeyboardstate
    pub fn keyboard_state(&self) -> [u8; 256] {
        if !self.accepts_raw_input() {
            return [0; 256];
        }
        let q = self.queues();
        let mut keys = q
            .sync_keys
            .get(&std::thread::current().id())
            .map_or([0; 256], |s| s.snapshot.keys);
        drop(q);
        for vk in [1, 2, 4, 5, 6] {
            if al_rhi::linux_virtual_hwnd_key_down(None, vk) {
                keys[vk as usize] = 128;
            }
        }
        keys
    }

    /// Read one synchronous state byte without polling unrelated mouse buttons.
    pub fn key_state(&self, vk: u8) -> u8 {
        if !self.accepts_raw_input() {
            return 0;
        }
        if matches!(vk, 1 | 2 | 4..=6) {
            return u8::from(al_rhi::linux_virtual_hwnd_key_down(None, vk.into())) << 7;
        }
        self.queues()
            .sync_keys
            .get(&std::thread::current().id())
            .map_or(0, |s| s.snapshot.keys[vk as usize])
    }

    /// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getasynckeystate
    /// The physical make-to-VK association was fixed on the original press.
    /// Use it even if the guest selected another layout in the meantime.
    pub fn async_key_state(&self, vk: u8) -> i16 {
        if !self.accepts_raw_input() {
            return 0;
        }
        if matches!(vk, 1 | 2 | 4..=6) {
            return al_rhi::linux_virtual_hwnd_async_key_state(None, vk.into());
        }
        let vk = u16::from(vk);
        let mut result = 0;
        for win in self
            .queues()
            .entries
            .values_mut()
            .filter(|w| !w.destroyed && !w.keyboard.awaiting_reset)
        {
            let recent = &mut win.keyboard.recent_press[(vk / 64) as usize];
            let bit = 1 << (vk % 64);
            if *recent & bit != 0 {
                *recent &= !bit;
                result |= 1;
            }
            if win
                .keyboard
                .held
                .values()
                .any(|held| held.vk == vk || normalize_generic_vk(held.vk) == vk)
            {
                result |= i16::MIN;
            }
        }
        result
    }

    /// Apply a transition without a profile. For XKB layout queries, use
    /// [`Self::post_profiled_keyboard`] with the profile returned by
    /// [`al_rhi::wsi_presenter::drain_profiled_input_events`].
    pub fn post_keyboard(&self, hwnd: u64, key: HostKey, api: &GodotUser32FinalAMState) {
        self.post_profiled_keyboard(hwnd, key, None, api);
    }

    /// Apply a transition with the host layout captured alongside the event.
    pub fn post_profiled_keyboard(
        &self,
        hwnd: u64,
        mut key: HostKey,
        profile: Option<Arc<KeyboardProfile>>,
        api: &GodotUser32FinalAMState,
    ) {
        use KeyAction::*;
        if !self.accepts_raw_input() {
            return;
        }
        let mut q = self.queues();
        let WindowQueues {
            entries,
            raw,
            sync_keys,
        } = &mut *q;
        let Some(win) = entries.get_mut(&hwnd).filter(|win| !win.destroyed) else {
            return;
        };
        let keyboard = &mut win.keyboard;
        if keyboard.awaiting_reset && !matches!(key.action, Reset | Up) {
            if !win.visible || win.minimized {
                return;
            }
            // A bridge with no prior keyboard did not need to send Reset.
            keyboard.held.clear();
            raw.reset_keyboard(hwnd);
            keyboard.shift_after_alt = [false; 2];
            keyboard.owes_ctrl = false;
            keyboard.owes_legacy_ctrl = false;
            keyboard.right_alt_level = false;
            keyboard.awaiting_reset = false;
        }
        // A release carries the original make's layout. Only current reports
        // advance the owning guest thread's selection.
        if matches!(key.action, Layout | Down | Repeat | Locks | Held) {
            api.host_layout(
                win.guest_tid,
                key.layout,
                key.altgr,
                profile,
                key.action == Layout,
            );
        }
        let layout = api.current_layout(win.guest_tid);
        let level_layout = layout.altgr();
        match key.action {
            Reset => {
                win.end_focus(api, false);
                raw.reset_keyboard(hwnd);
                q.clear_keys(hwnd);
                return;
            }
            Layout | Locks => {
                keyboard.locks = key.locks;
                win.publish_snapshot(sync_keys, level_layout);
                return;
            }
            _ if key.vkey >= 256 => return,
            _ => {}
        }
        let has_map = key.layout != 0 || layout.profile.is_some();
        if layout.explicit {
            key.vkey = layout.virtual_key(key.scan).unwrap_or(key.vkey);
            key.text = None;
            key.dead = false;
            key.altgr = false;
        }
        let mapped_vk = key.vkey;
        let time = self.elapsed_ms();
        let up = key.action == Up;
        let original = if up {
            let Some(original) = keyboard.held.remove(&key.scan) else {
                return;
            };
            key.vkey = original.vk;
            Some(original)
        } else {
            if has_map {
                keyboard.locks = key.locks;
            }
            let original = keyboard.held.get(&key.scan).copied();
            if let Some(original) = original {
                key.vkey = original.vk;
                if key.action != Held {
                    key.action = Repeat;
                }
            }
            original
        };
        let new_key = original.is_none();
        let was_suppressed = original.is_some_and(|held| held.suppress_legacy);
        // A physical release still reaches raw input even if classic messages
        // share a single Ctrl release between the physical key and AltGr.
        let shared_ctrl_release = up && key.vkey == 162 && keyboard.owes_legacy_ctrl;
        if key.action == Down {
            for vk in [key.vkey, normalize_generic_vk(key.vkey)] {
                keyboard.recent_press[(vk / 64) as usize] |= 1 << (vk % 64);
            }
            keyboard.locks ^= match key.vkey {
                20 => 1,
                144 => 2,
                145 => 4,
                _ => 0,
            };
        }
        let mut ctrl_state = keyboard.state(level_layout);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-syskeyup
        // AltGr supplies a synthetic Ctrl only if no real Ctrl was held.
        let right_alt_make = key.vkey == 165 && new_key && matches!(key.action, Down | Held);
        // A Shift action lasts until its own release, even if right Alt
        // is released or pressed again first.
        if matches!(key.vkey, 160 | 161) && matches!(key.action, Down | Held | Up) {
            keyboard.shift_after_alt[usize::from(key.vkey - 160)] = match key.action {
                Held if layout.profile.is_some() => key.altgr,
                Up => false,
                _ => keyboard.right_alt_level,
            };
        }
        if right_alt_make {
            // A restored press can carry a newer group's profile. Keep the
            // original action here. Keyboard::state gates Ctrl on the active group.
            keyboard.right_alt_level = if layout.profile.is_some() {
                key.altgr
            } else {
                level_layout
            };
        }
        let synth = if up && key.vkey == 165 {
            keyboard.owes_ctrl
        } else {
            right_alt_make && keyboard.right_alt_level && ctrl_state[17] == 0
        };
        if synth {
            keyboard.owes_ctrl = !up;
            ctrl_state = keyboard.state(level_layout);
        }
        let emit_ctrl = if up && key.vkey == 165 {
            std::mem::take(&mut keyboard.owes_legacy_ctrl)
                && !keyboard
                    .held
                    .values()
                    .any(|held| held.vk == 162 && !held.suppress_legacy)
        } else {
            synth
        };
        if !up {
            keyboard.held.insert(
                key.scan,
                HeldKey {
                    vk: key.vkey,
                    suppress_legacy: was_suppressed,
                },
            );
        } else if key.vkey == 165 {
            keyboard.right_alt_level = false;
        }
        let state = win.keyboard.state(level_layout);
        // A genuine level selector remains active after an overlapping
        // physical Ctrl goes up. Keep modifier releases distinct.
        let level = state[165] != 0
            && state[164] == 0
            && level_layout
            && (layout.profile.is_none() || win.keyboard.right_alt_level)
            && !matches!(key.vkey, 160..=165);
        let alt = !level
            && (state[18] != 0 || matches!(key.vkey, 164 | 165))
            && state[17] == 0
            && (!key.altgr || up);
        // The presenter emits physical edges only from its focused keyboard.
        // Queue routing checks visibility and the matching press for releases.
        let raw_suppresses_legacy = match key.action {
            Held => new_key && q.keyboard_suppresses_legacy(hwnd),
            // A snapshot or a repeat with no known make must not create
            // a new raw press, but it can restore a suppressed held state.
            Repeat if new_key => q.keyboard_suppresses_legacy(hwnd),
            _ => q.route_raw_keyboard(hwnd, key, time, key_message_id(key, alt)),
        };
        let WindowQueues {
            entries, sync_keys, ..
        } = &mut *q;
        let win = entries
            .get_mut(&hwnd)
            .expect("routing keeps the source window");
        let suppress_legacy = if new_key {
            win.keyboard
                .held
                .get_mut(&key.scan)
                .unwrap()
                .suppress_legacy = raw_suppresses_legacy;
            raw_suppresses_legacy
        } else {
            was_suppressed
        };
        if synth && !up {
            win.keyboard.owes_legacy_ctrl = !suppress_legacy;
        }
        if key.action == Held || suppress_legacy || shared_ctrl_release {
            if !win.keyboard.awaiting_reset && (!shared_ctrl_release || !level_layout) {
                win.publish_snapshot(sync_keys, level_layout);
            }
            return;
        }
        win.reserve_transition(1 + usize::from(emit_ctrl));
        if emit_ctrl {
            let ctrl = HostKey {
                vkey: 162,
                scan: 29,
                text: None,
                ..key
            };
            // This intermediate snapshot precedes the right Alt up.
            if up {
                ctrl_state[18] = 128;
                ctrl_state[165] = 128;
            }
            win.queue_key(api, ctrl, time, ctrl_state, false, layout.id());
        }
        // A repeat keeps the original VK for polling and messages. Resolve
        // text once at the current position, including a silent result.
        if up {
            key.text = None;
        } else if key.text.is_none() && !layout.uses_host_text() {
            // XKB also owns silent controls and keypad keys. Only legacy
            // packets, missing maps and guest overrides can need a lookup.
            let fallback = layout.explicit
                || key.layout == 0
                || key.vkey < 32
                || (state[17] != 0 && !key.altgr);
            if fallback {
                let vk = if key.action == Repeat {
                    layout.virtual_key(key.scan).unwrap_or(mapped_vk)
                } else {
                    mapped_vk
                };
                if let Some((c, dead)) = layout.symbol(vk.into(), &state) {
                    key.text = Some(c);
                    key.dead = dead;
                }
            }
        }
        win.queue_key(api, key, time, state, alt, layout.id());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::Win64OsExtContext;
    use crate::window::tests::test_recorder;

    fn sample(c: char) -> HostKey {
        HostKey {
            vkey: 65,
            scan: 30,
            action: KeyAction::Down,
            layout: 0x409,
            text: Some(c),
            dead: false,
            altgr: false,
            locks: 0,
        }
    }

    fn tap_queue(rt: &WindowRuntime, api: &GodotUser32FinalAMState, w: u64, count: usize) {
        use KeyAction::*;
        for i in 0..count {
            rt.post_keyboard(
                w,
                HostKey {
                    action: if i % 2 == 0 { Down } else { Up },
                    ..sample('a')
                },
                api,
            );
        }
    }

    #[test]
    fn keyboard_overflow_reserves_both_altgr_packets() {
        use KeyAction::*;
        for action in [Up, Down] {
            let rt = WindowRuntime::new();
            let api = GodotUser32FinalAMState::new();
            let rec = test_recorder();
            let w = rt
                .create_window_ex(true, CreateWindowDesc::default(), &rec)
                .unwrap();
            let menu = HostKey {
                layout: 0x407,
                altgr: true,
                vkey: 165,
                scan: 0xe038,
                text: None,
                ..sample('a')
            };
            let take = || {
                rt.peek_message(true, w, 256, 261, PM_REMOVE, &rec)
                    .map(|(m, _)| (m.message, m.wparam, (m.lparam >> 16) & 0x1ff))
            };
            if action == Up {
                rt.post_keyboard(w, menu, &api);
                assert_eq!(take(), Some((256, 17, 0x1d)));
                assert_eq!(take(), Some((256, 18, 0x138)));
            }
            tap_queue(&rt, &api, w, keyboard::KEY_LIMIT - 1);
            rt.post_keyboard(w, HostKey { action, ..menu }, &api);
            assert_eq!(
                take(),
                Some((if action == Up { 257 } else { 256 }, 17, 0x1d))
            );
            assert_eq!(
                take(),
                Some((if action == Up { 261 } else { 256 }, 18, 0x138))
            );
            assert!(take().is_none());
        }
    }

    #[test]
    fn keyboard_overflow_retains_removed_repeats_and_releases() {
        use KeyAction::*;
        let rt = WindowRuntime::new();
        let api = GodotUser32FinalAMState::new();
        let rec = test_recorder();
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        let other = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        let pause = HostKey {
            vkey: 19,
            scan: 0xe11d,
            text: None,
            ..sample('a')
        };
        let num = HostKey {
            vkey: 144,
            scan: 0xe045,
            ..pause
        };
        let take = |hwnd| {
            rt.peek_message(true, hwnd, 256, 261, PM_REMOVE, &rec)
                .map(|(m, _)| (m.message, m.wparam, (m.lparam >> 16) & 0x1ff))
        };
        rt.post_keyboard(other, pause, &api);
        rt.post_keyboard(w, pause, &api);
        assert_eq!(take(w), Some((256, 19, 0x45)));
        // A held position can produce a repeat without an observed make.
        for action in [Held, Repeat] {
            rt.post_keyboard(w, HostKey { action, ..num }, &api);
        }
        assert_eq!(take(w), Some((256, 144, 0x145)));
        tap_queue(&rt, &api, w, keyboard::KEY_LIMIT - 2);
        for key in [num, pause] {
            rt.post_keyboard(w, HostKey { action: Up, ..key }, &api);
        }
        rt.post_keyboard(
            w,
            HostKey {
                action: Reset,
                ..pause
            },
            &api,
        );
        tap_queue(&rt, &api, w, 2 * keyboard::KEY_LIMIT);
        rt.post_keyboard(
            w,
            HostKey {
                action: Locks,
                locks: 7,
                ..pause
            },
            &api,
        );
        assert_eq!(take(w), Some((257, 144, 0x145)));
        assert_eq!(take(w), Some((257, 19, 0x45)));
        assert_eq!(rt.key_state(19), 0);
        while let Some((_, vk, _)) = take(w) {
            assert_eq!(vk, 65);
        }
        assert_eq!(rt.key_state(65), 0);
        for vk in [20, 144, 145] {
            assert_eq!(rt.key_state(vk), 1);
        }
        assert_eq!(take(other), Some((256, 19, 0x45)));
    }

    #[test]
    fn keyboard_overflow_respects_filtered_reads_and_previews() {
        use KeyAction::*;
        for remove_first in [true, false] {
            let rt = WindowRuntime::new();
            let api = GodotUser32FinalAMState::new();
            let rec = test_recorder();
            let w = rt
                .create_window_ex(true, CreateWindowDesc::default(), &rec)
                .unwrap();
            let read = |id, flags| {
                rt.peek_message(true, w, id, id, flags, &rec)
                    .map(|(m, _)| m.wparam)
            };
            let y = HostKey {
                vkey: 89,
                scan: 21,
                ..sample('y')
            };
            let z = HostKey {
                layout: 0x407,
                vkey: 90,
                ..y
            };
            for key in [y, z] {
                rt.post_keyboard(w, key, &api);
                assert_eq!(read(256, PM_REMOVE), Some(key.vkey.into()));
                rt.post_keyboard(w, HostKey { action: Up, ..key }, &api);
            }
            // Removing the older release cannot clear the second obligation.
            if remove_first {
                assert_eq!(read(257, PM_REMOVE), Some(89));
            }
            let b = HostKey {
                vkey: 66,
                scan: 48,
                ..sample('b')
            };
            rt.post_keyboard(w, b, &api);
            assert_eq!(read(256, 0), Some(66));
            rt.post_keyboard(w, HostKey { action: Up, ..b }, &api);
            assert!(rt.post_message(w, 257, 99, 0));
            tap_queue(&rt, &api, w, keyboard::KEY_LIMIT - 2);
            if !remove_first {
                assert_eq!(read(257, PM_REMOVE), Some(89));
            }
            assert_eq!(read(257, PM_REMOVE), Some(90));
            assert_eq!(read(257, PM_REMOVE), Some(99));
            assert_eq!(read(257, PM_REMOVE), Some(65));
            assert_eq!(read(257, PM_REMOVE), None);
        }
    }

    #[test]
    fn keyboard_overflow_keeps_one_shared_left_control_release() {
        use KeyAction::*;
        let rt = WindowRuntime::new();
        let api = GodotUser32FinalAMState::new();
        let rec = test_recorder();
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        let menu = HostKey {
            layout: 0x407,
            altgr: true,
            vkey: 165,
            scan: 0xe038,
            text: None,
            ..sample('a')
        };
        let left = HostKey {
            vkey: 162,
            scan: 29,
            ..sample('a')
        };
        let take = || {
            rt.peek_message(true, w, 256, 261, PM_REMOVE, &rec)
                .map(|(m, _)| (m.message, m.wparam))
        };
        for key in [menu, left] {
            rt.post_keyboard(w, key, &api);
        }
        for vk in [17, 18, 17] {
            assert_eq!(take(), Some((256, vk)));
        }
        for key in [left, menu] {
            rt.post_keyboard(w, HostKey { action: Up, ..key }, &api);
        }
        tap_queue(&rt, &api, w, keyboard::KEY_LIMIT * 2);
        assert_eq!(take(), Some((257, 17)));
        assert_eq!(take(), Some((261, 18)));
        while let Some((_, vk)) = take() {
            assert_eq!(vk, 65);
        }
        assert_eq!(rt.key_state(17), 0);
        assert_eq!(rt.async_key_state(162) & i16::MIN, 0);
    }

    #[test]
    fn keyboard_filtered_state_retires_with_last_owner_window() {
        use KeyAction::*;
        let rt = WindowRuntime::new();
        let rec = test_recorder();
        let api = GodotUser32FinalAMState::new();
        let create = || {
            rt.create_window_ex(true, CreateWindowDesc::default(), &rec)
                .unwrap()
        };
        let old = create();
        let current = create();
        let a = sample('a');
        rt.post_keyboard(old, a, &api);
        rt.post_keyboard(
            current,
            HostKey {
                action: Held,
                vkey: 160,
                scan: 42,
                ..a
            },
            &api,
        );
        assert!(rt.destroy_window(current, &rec));
        assert_eq!(rt.queues().sync_keys.len(), 1);
        assert!(rt
            .peek_message(true, old, 256, 256, PM_REMOVE, &rec)
            .is_some());
        assert_eq!(rt.key_state(65), 0);
        assert!(rt.destroy_window(old, &rec));
        assert!(rt.queues().sync_keys.is_empty());
    }

    #[test]
    fn keyboard_filtered_pending_release_cannot_hide_new_leds_or_held_keys() {
        use KeyAction::*;
        let rt = WindowRuntime::new();
        let rec = test_recorder();
        let api = GodotUser32FinalAMState::new();
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        let a = sample('a');
        for key in [
            a,
            HostKey { action: Up, ..a },
            HostKey {
                vkey: 160,
                scan: 42,
                ..a
            },
        ] {
            rt.post_keyboard(w, key, &api);
        }
        for vk in [65, 16] {
            assert_eq!(
                rt.peek_message(true, w, 256, 256, PM_REMOVE, &rec)
                    .unwrap()
                    .0
                    .wparam,
                vk
            );
        }
        rt.post_keyboard(
            w,
            HostKey {
                action: Locks,
                locks: 2,
                ..a
            },
            &api,
        );
        rt.post_keyboard(
            w,
            HostKey {
                action: Held,
                locks: 2,
                vkey: 163,
                scan: 0xe01d,
                ..a
            },
            &api,
        );
        assert_eq!(rt.key_state(144), 1);
        assert_eq!(rt.key_state(163), 128);
        assert!(rt
            .peek_message(true, w, 257, 257, PM_REMOVE, &rec)
            .is_some());
        assert_eq!(rt.key_state(144), 1);
        assert_eq!(rt.key_state(163), 128);
        assert_eq!(rt.key_state(160), 128);
    }

    #[test]
    fn keyboard_copied_equal_messages_preserve_both_snapshots() {
        let rec = test_recorder();
        let rt = WindowRuntime::new();
        let api = GodotUser32FinalAMState::new();
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        {
            let mut queues = rt.queues();
            let win = queues.entries.get_mut(&w).unwrap();
            for c in ['a', 'A'] {
                win.queue_key(
                    &api,
                    sample(c),
                    17,
                    [0; 256],
                    false,
                    LayoutId::Static(0x0409_0409),
                );
            }
        }
        let take = || {
            rt.peek_message(true, w, 0x100, 0x107, PM_REMOVE, &rec)
                .unwrap()
        };
        let (a, t1) = take();
        let (b, t2) = take();
        assert_eq!(a, b);
        assert_ne!(t1, t2);
        for (msg, tag) in [(b, t2), (a, t1), (a, t1)] {
            assert!(rt.translate_key(&api, msg, tag));
        }
        for c in [65, 97, 97] {
            assert_eq!(take().0.wparam, c);
        }
    }

    #[test]
    fn keyboard_backlog_keeps_release_and_atomic_utf16() {
        let rec = test_recorder();
        let rt = Arc::new(WindowRuntime::new());
        let context = Win64OsExtContext::new();
        context.godot_batch3.attach_windows(Arc::clone(&rt));
        let api = &context.godot_user32_final_a_m;
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        let key = sample('😀');
        let start = Instant::now();
        rt.post_keyboard(w, key, api);
        for _ in 1..9999 {
            rt.post_keyboard(
                w,
                HostKey {
                    action: KeyAction::Repeat,
                    ..key
                },
                api,
            );
        }
        rt.post_keyboard(
            w,
            HostKey {
                action: KeyAction::Up,
                ..key
            },
            api,
        );
        let pending = rt.window_state(w).unwrap().pending_messages;
        eprintln!("10000 host transitions: {:?}, {} pending messages incl. two lifecycle messages, {} bytes per packet",start.elapsed(),pending,std::mem::size_of::<Packet>());
        assert!(pending <= keyboard::KEY_LIMIT + 2);
        let mut last = None;
        while let Some((msg, tag)) = rt.peek_message(true, w, 256, 257, PM_REMOVE, &rec) {
            assert!(rt.translate_key(api, msg, tag));
            last = Some(msg);
        }
        assert_eq!(last.unwrap().message, 257);
        let mut keys = [0; 256];
        // SAFETY: The entire 256-byte array is writable.
        assert_eq!(
            unsafe { context.godot_batch3.get_keyboard_state(keys.as_mut_ptr()) },
            1
        );
        assert_eq!(keys[65], 0);
        let mut units = 0;
        while let Some((msg, _)) = rt.peek_message(true, w, 258, 258, PM_REMOVE, &rec) {
            assert_eq!(msg.wparam, [0xd83d, 0xde00][units % 2]);
            units += 1;
        }
        assert_eq!(units, keyboard::KEY_LIMIT);
        let mut queues = rt.queues();
        let win = queues.entries.get_mut(&w).unwrap();
        assert_eq!(win.keyboard.recent.len(), 128);
        assert!(win.keyboard.pending.is_empty());
        assert_eq!(win.queued_keys, 0);
    }
}

#[test]
fn keyboard_translate_captured_burst() {
    let rt = WindowRuntime::new();
    let api = GodotUser32FinalAMState::new();
    let rec = crate::window::tests::test_recorder();
    let w = rt
        .create_window_ex(true, CreateWindowDesc::default(), &rec)
        .unwrap();
    let key = HostKey {
        vkey: 65,
        scan: 30,
        action: KeyAction::Down,
        layout: 0x409,
        text: Some('a'),
        dead: false,
        altgr: false,
        locks: 0,
    };
    rt.post_keyboard(w, key, &api);
    let (msg, tag) = rt.peek_message(true, w, 256, 256, PM_REMOVE, &rec).unwrap();
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..10000 {
            assert!(rt.translate_key(&api, msg, tag));
        }
        eprintln!(
            "10000 captured translations, bounded guest queue: {:?}",
            start.elapsed()
        );
        let mut count = 0;
        while rt
            .peek_message(true, w, 258, 258, PM_REMOVE, &rec)
            .is_some()
        {
            count += 1;
        }
        assert_eq!(count, keyboard::KEY_LIMIT);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn keyboard_guest_switch_does_not_consume_or_merge_state() {
    use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
    let input = Arc::new(crate::InputRuntime::new());
    let rt = WindowRuntime::for_linux_guest(&input);
    let _active = GuestThreadGuard::enter(&input, true);
    let api = GodotUser32FinalAMState::new();
    let rec = crate::window::tests::test_recorder();
    let w = rt
        .create_window_ex(true, CreateWindowDesc::default(), &rec)
        .unwrap();
    let key = HostKey {
        vkey: 65,
        scan: 30,
        action: KeyAction::Down,
        layout: 0x409,
        text: Some('a'),
        dead: false,
        altgr: false,
        locks: 0,
    };
    rt.post_keyboard(w, key, &api);
    let (msg, tag) = rt.peek_message(true, w, 256, 256, PM_REMOVE, &rec).unwrap();
    {
        let other = Arc::new(crate::InputRuntime::new());
        let next = WindowRuntime::for_linux_guest(&other);
        let _foreign = GuestThreadGuard::enter(&other, true);
        assert_eq!(
            next.create_window_ex(true, CreateWindowDesc::default(), &rec)
                .unwrap(),
            w
        );
        assert_eq!(rt.async_key_state(65), 0);
        assert_eq!(rt.key_state(65), 0);
        assert_eq!(rt.keyboard_state()[65], 0);
        assert_eq!(next.async_key_state(65), 0);
        assert!(next.translate_key(&GodotUser32FinalAMState::new(), msg, tag));
        assert!(next.peek_message(true, w, 258, 258, 0, &rec).is_none());
    }
    assert_eq!(rt.async_key_state(65) as u16, 0x8001);
    assert_eq!(rt.key_state(65), 128);
}

#[cfg(target_os = "linux")]
#[test]
fn keyboard_hide_keeps_final_release_with_original_layout() {
    use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
    let input = Arc::new(crate::InputRuntime::new());
    let rt = WindowRuntime::for_linux_guest(&input);
    let _active = GuestThreadGuard::enter(&input, true);
    // No bridge is registered for this synthetic window.
    rt.next_hwnd.store(u64::MAX - 1, Ordering::Relaxed);
    let api = GodotUser32FinalAMState::new();
    let rec = crate::window::tests::test_recorder();
    let w = rt
        .create_window_ex(
            true,
            CreateWindowDesc {
                style: 0x10000000,
                ..Default::default()
            },
            &rec,
        )
        .unwrap();
    let key = HostKey {
        vkey: 90,
        scan: 21,
        action: KeyAction::Down,
        layout: 0x407,
        text: Some('z'),
        dead: false,
        altgr: false,
        locks: 0,
    };
    api.activate_keyboard_layout(0x04090409usize as _, 0);
    rt.post_keyboard(w, key, &api);
    assert_eq!(
        rt.peek_message(true, w, 256, 256, PM_REMOVE, &rec)
            .unwrap()
            .0
            .wparam,
        89
    );
    rt.show_window(w, SW_HIDE, &rec);
    assert_eq!(rt.async_key_state(89), 0);
    assert_eq!(rt.key_state(89), 0);
    api.activate_keyboard_layout(0x04070407usize as _, 0);
    rt.post_keyboard(
        w,
        HostKey {
            action: KeyAction::Up,
            ..key
        },
        &api,
    );
    rt.post_keyboard(
        w,
        HostKey {
            action: KeyAction::Reset,
            ..key
        },
        &api,
    );
    assert_eq!(
        rt.peek_message(true, w, 257, 257, PM_REMOVE, &rec)
            .unwrap()
            .0
            .wparam,
        89
    );
}
