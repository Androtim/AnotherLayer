//! Translate only key messages the guest explicitly passes back.
//! Queue UTF-16 internally. ANSI conversion belongs at the API boundary.
use super::*;
use crate::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMState;

// Keep space for normal bursts without letting an unresponsive guest
// accumulate text indefinitely. Reserve each complete translation together.
pub(super) const KEY_LIMIT: usize = 1024;

impl WindowRuntime {
    /// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-translatemessage
    pub fn translate_key(
        &self,
        api: &GodotUser32FinalAMState,
        msg: WindowMessage,
        tag: u32,
    ) -> bool {
        match msg.message {
            0x101 | 0x105 => return true,
            0x100 | 0x104 => {}
            _ => return false,
        }
        if !self.accepts_raw_input() {
            return true;
        }
        let mut queues = self.queues();
        let WindowQueues {
            entries, sync_keys, ..
        } = &mut *queues;
        let Some(win) = entries.get_mut(&msg.hwnd).filter(|win| {
            !win.destroyed
                && win.owner == std::thread::current().id()
                && win.guest_tid == guest_tid()
        }) else {
            return true;
        };
        let (layout, input, composition) = if let Some(captured) = win.keyboard.captured(tag, msg) {
            (captured.layout, captured.symbol, captured.composition)
        } else if tag == 0 {
            let layout = api.current_layout(win.guest_tid);
            let snapshot = sync_keys.get(&win.owner).map(|s| &s.snapshot);
            let keys = snapshot.map_or(&[0; 256], |s| &s.keys);
            let right_alt_level = snapshot
                .filter(|s| s.keys[165] & 128 != 0)
                .map(|s| s.right_alt_level);
            let shift_after_alt = snapshot.map_or([false; 2], |s| s.shift_after_alt);
            (
                layout.id(),
                layout.symbol_with_altgr(msg.wparam as u32, keys, right_alt_level, shift_after_alt),
                api.composition(win.guest_tid, msg.hwnd),
            )
        } else {
            return true;
        };
        let Some(input) = input else { return true };
        let mut units = [0; 4];
        let available = KEY_LIMIT.saturating_sub(win.queued_keys).min(units.len());
        let n = composition.translate(layout, input, false, &mut units[..available]);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
        for &unit in &units[..n.unsigned_abs() as usize] {
            win.messages.push_back(WindowMessage {
                message: msg.message + 2 + u32::from(n < 0),
                wparam: u64::from(unit),
                time_ms: self.elapsed_ms(),
                ..msg
            });
            win.queued_keys += 1;
        }
        true
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-char
// The runtime reports CP_UTF8. Keep the UTF-16 message queued until the
// last byte is consumed. A W read during a partial A read sees the scalar
// from its first UTF-16 unit. Message filters have independent offsets.
#[derive(Clone, Debug, Default)]
pub(super) struct CharacterStreams {
    offset: [u8; 8],
    posted: [Utf8; 8],
    dispatched: [Utf8; 8],
    high: [Option<u16>; 8],
}

#[derive(Clone, Debug, Default)]
struct Utf8 {
    bytes: [u8; 4],
    len: usize,
}

impl Utf8 {
    // A malformed prefix and the new byte can each produce one scalar.
    // Retry an independent starter without the incomplete prefix.
    fn push(&mut self, byte: u8) -> [Option<char>; 2] {
        let mut result = [None; 2];
        for slot in &mut result {
            self.bytes[self.len] = byte;
            self.len += 1;
            match std::str::from_utf8(&self.bytes[..self.len]) {
                Ok(text) => {
                    *slot = text.chars().next();
                    self.len = 0;
                    break;
                }
                Err(e) if e.error_len().is_none() => break,
                Err(_) => {
                    *slot = Some(char::REPLACEMENT_CHARACTER);
                    let retry = self.len > 1;
                    self.len = 0;
                    if !retry {
                        break;
                    }
                }
            }
        }
        result
    }
}

pub(super) fn character(id: u32) -> bool {
    matches!(id, 0x102 | 0x103 | 0x106 | 0x107)
}

impl WindowEntry {
    pub(super) fn read_char(
        &mut self,
        pos: usize,
        mut msg: WindowMessage,
        wide: bool,
        remove: bool,
    ) -> WindowMessage {
        let index = (msg.message & 7) as usize;
        let offset = &mut self.streams.offset[index];
        let mut count = 1;
        if !wide {
            let first = msg.wparam as u16;
            let next = self.messages.0.get(pos + 1).map(|(_, m)| m).filter(|m| {
                m.message == msg.message
                    && (0xd800..=0xdbff).contains(&first)
                    && (0xdc00..=0xdfff).contains(&m.wparam)
            });
            count += usize::from(next.is_some());
            let scalar = char::decode_utf16([first, next.map_or(0, |m| m.wparam as u16)])
                .next()
                .unwrap()
                .unwrap_or(char::REPLACEMENT_CHARACTER);
            let mut buf = [0; 4];
            let bytes = scalar.encode_utf8(&mut buf).as_bytes();
            msg.wparam = u64::from(bytes[usize::from(*offset)]);
            if remove && usize::from(*offset) + 1 < bytes.len() {
                *offset += 1;
                return msg;
            }
        }
        if remove {
            *offset = 0;
            self.messages.0.drain(pos..pos + count);
            self.queued_keys -= count;
        }
        msg
    }
}

impl WindowRuntime {
    /// Decode PostMessageA character bytes before entering the Unicode queue.
    pub fn post_ansi(&self, hwnd: u64, message: u32, wparam: u64, lparam: u64) -> bool {
        if !character(message) {
            return self.post_message(hwnd, message, wparam, lparam);
        }
        let mut queues = self.queues();
        let Some(win) = queues.entries.get_mut(&hwnd).filter(|win| !win.destroyed) else {
            return false;
        };
        let stream = &mut win.streams.posted[(message & 7) as usize];
        let mut next = stream.clone();
        let chars = next.push(wparam as u8);
        let needed = chars.iter().flatten().map(|c| c.len_utf16()).sum::<usize>();
        // Commit decoder progress only if both outputs fit, so the caller
        // can retry the same byte after draining a full queue.
        if win.queued_keys + needed > KEY_LIMIT {
            return false;
        }
        *stream = next;
        let time_ms = self.elapsed_ms();
        for c in chars.into_iter().flatten() {
            for &unit in c.encode_utf16(&mut [0; 2]).iter() {
                win.messages.push_back(WindowMessage {
                    hwnd,
                    message,
                    wparam: unit as u64,
                    lparam,
                    time_ms,
                });
                win.queued_keys += 1;
            }
        }
        true
    }

    /// Convert between the dispatch API and the registered procedure.
    /// Release the window lock before the first guest call.
    pub fn dispatch_char(
        &self,
        hwnd: u64,
        id: u32,
        value: u64,
        wide: bool,
        out: &mut [u64; 6],
    ) -> usize {
        out[0] = value;
        if !character(id) {
            return 1;
        }
        let mut queues = self.queues();
        let Some(win) = queues.entries.get_mut(&hwnd) else {
            return 0;
        };
        if wide == win.wide {
            return 1;
        }
        let index = (id & 7) as usize;
        let mut n = 0;
        if wide {
            // A dangling high surrogate plus a BMP unit can require
            // three replacement bytes followed by three UTF-8 bytes.
            let high = &mut win.streams.high[index];
            let previous = high.take();
            let unit = value as u16;
            let current = if (0xd800..=0xdbff).contains(&unit) {
                *high = Some(unit);
                None
            } else {
                Some(unit)
            };
            for scalar in char::decode_utf16(previous.into_iter().chain(current)) {
                let c = scalar.unwrap_or(char::REPLACEMENT_CHARACTER);
                for &byte in c.encode_utf8(&mut [0; 4]).as_bytes() {
                    out[n] = u64::from(byte);
                    n += 1;
                }
            }
        } else {
            for c in win.streams.dispatched[index]
                .push(value as u8)
                .into_iter()
                .flatten()
            {
                for &unit in c.encode_utf16(&mut [0; 2]).iter() {
                    out[n] = u64::from(unit);
                    n += 1;
                }
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::tests::test_recorder;

    #[test]
    fn keyboard_recover_posted_utf8_atomically() {
        let rt = WindowRuntime::new();
        let rec = test_recorder();
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .unwrap();
        let take = || {
            rt.peek_message(true, w, 258, 258, PM_REMOVE, &rec)
                .map(|p| p.0.wparam)
        };
        for _ in 1..KEY_LIMIT {
            assert!(rt.post_ansi(w, 258, 65, 1));
        }
        assert!(rt.post_ansi(w, 258, 0xe2, 1));
        assert!(!rt.post_ansi(w, 258, 66, 1));
        for _ in 1..KEY_LIMIT {
            assert_eq!(take(), Some(65));
        }
        assert_eq!(take(), None);
        for byte in [66, 0xe2, 0xc3, 0xbc] {
            assert!(rt.post_ansi(w, 258, byte, 1));
        }
        for c in [0xfffd, 66, 0xfffd, 0xfc] {
            assert_eq!(take(), Some(c));
        }
        assert_eq!(take(), None);
    }

    #[test]
    fn keyboard_recover_dispatch_utf16() {
        let rt = WindowRuntime::new();
        let w = rt
            .create_window_ex(false, CreateWindowDesc::default(), &test_recorder())
            .unwrap();
        let mut bytes = Vec::new();
        for unit in [0xd83d, 65, 0xd83d, 0x20ac, 0xd83d, 0xd83d, 0xde00] {
            let mut out = [0; 6];
            let n = rt.dispatch_char(w, 258, unit, true, &mut out);
            bytes.extend(out[..n].iter().map(|&v| v as u8));
        }
        assert_eq!(bytes, "�A�€�😀".as_bytes());
    }

    #[test]
    fn keyboard_recover_dispatch_utf8() {
        let rt = WindowRuntime::new();
        let w = rt
            .create_window_ex(true, CreateWindowDesc::default(), &test_recorder())
            .unwrap();
        let mut units = Vec::new();
        for byte in [
            0xe2, 65, 0xe2, 0xc3, 0xbc, 0xe2, 0x82, 0xf0, 0x9f, 0x98, 0x80,
        ] {
            let mut out = [0; 6];
            let n = rt.dispatch_char(w, 258, byte, false, &mut out);
            units.extend(out[..n].iter().map(|&v| v as u16));
        }
        assert_eq!(String::from_utf16(&units).unwrap(), "�A�ü�😀");
    }
}
