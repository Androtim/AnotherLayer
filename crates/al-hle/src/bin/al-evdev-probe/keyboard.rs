//! Explicit, read-only keyboard control smoke test. Never retain or print keystrokes.

use al_hle::{
    capability_has_bit,
    evdev::{EV_KEY, EV_SYN, SYN_DROPPED, SYN_REPORT},
    parse_capability_bitmap, EvdevReader, LinuxInputEvent, XInputGamepad, XINPUT_GAMEPAD_A,
    XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT,
    XINPUT_GAMEPAD_DPAD_RIGHT, XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_START,
};
use std::path::Path;

// Spec: https://docs.kernel.org/input/event-codes.html#ev-key (Linux KEY_* codes)
const KEY_SPACE: u16 = 57;
const KEY_ENTER: u16 = 28;

#[derive(Default)]
struct Controls {
    pending: u16,
    published: u16,
}

impl Controls {
    // Spec: https://docs.kernel.org/input/event-codes.html#ev-syn
    fn apply(
        &mut self,
        event: LinuxInputEvent,
        report: &mut dyn FnMut(XInputGamepad),
    ) -> Result<usize, String> {
        match (event.event_type, event.code) {
            (EV_SYN, SYN_DROPPED) => {
                return Err("keyboard lost synchronization; release controls and restart".into())
            }
            (EV_SYN, SYN_REPORT) if self.pending != self.published => {
                self.published = self.pending;
                report(XInputGamepad {
                    buttons: self.published,
                    ..Default::default()
                });
            }
            (EV_KEY, key) => {
                // Spec: https://docs.kernel.org/input/event-codes.html#ev-key
                let bit = match key {
                    103 => XINPUT_GAMEPAD_DPAD_UP,
                    108 => XINPUT_GAMEPAD_DPAD_DOWN,
                    105 => XINPUT_GAMEPAD_DPAD_LEFT,
                    106 => XINPUT_GAMEPAD_DPAD_RIGHT,
                    KEY_SPACE => XINPUT_GAMEPAD_A,
                    1 => XINPUT_GAMEPAD_B, // Escape
                    KEY_ENTER => XINPUT_GAMEPAD_START,
                    _ => return Ok(0),
                };
                match event.value {
                    1 => self.pending |= bit,
                    0 => self.pending &= !bit,
                    _ => return Ok(0), // Includes auto-repeat.
                }
                return Ok(1);
            }
            _ => {}
        }
        Ok(0)
    }
}

pub(super) fn run(node: &Path, seconds: u64) -> Result<(), String> {
    let n = node
        .to_str()
        .and_then(|path| path.strip_prefix("/dev/input/event"))
        .and_then(|n| n.parse::<u32>().ok())
        .filter(|n| node == Path::new(&format!("/dev/input/event{n}")))
        .ok_or("replace N in /dev/input/eventN with the keyboard event number. See docs/evdev.md for device names")?;
    // Spec: https://docs.kernel.org/input/event-codes.html (device capabilities)
    let caps =
        std::fs::read_to_string(format!("/sys/class/input/event{n}/device/capabilities/key"))
            .map_err(|e| format!("cannot read keyboard capabilities for event{n}: {e}. Check the event number in docs/evdev.md"))?;
    let keys = parse_capability_bitmap(&caps).map_err(|e| e.to_string())?;
    if !capability_has_bit(&keys, KEY_SPACE) || !capability_has_bit(&keys, KEY_ENTER) {
        return Err("expected a keyboard with Space and Enter".into());
    }
    eprintln!("[keyboard] {} reads system-wide input for {seconds}s, even without focus. Avoid sensitive input. Start with controls released.", node.display());
    let mut reader = EvdevReader::open(node).map_err(|e| super::open_error(node, e))?;
    let mut controls = Controls::default();
    println!(
        "[keyboard] arrows=D-pad Space=A Esc=B Enter=Start; counting mapped presses/releases only"
    );
    super::probe(seconds, super::Source::Keyboard, |report| {
        let mut count = 0;
        for event in reader.poll().map_err(|e| e.to_string())? {
            count += controls.apply(event, report)?;
        }
        Ok(count)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_mapped_transitions_publish_at_sync_and_loss_aborts() {
        let mut controls = Controls::default();
        let mut states = vec![];
        let mut send = |event_type, code, value| {
            let event = LinuxInputEvent {
                time_sec: 0,
                time_usec: 0,
                event_type,
                code,
                value,
            };
            controls.apply(event, &mut |pad| states.push(pad.buttons))
        };
        assert_eq!(send(EV_KEY, 30, 1).unwrap(), 0);
        send(EV_SYN, SYN_REPORT, 0).unwrap();
        assert_eq!(send(EV_KEY, KEY_SPACE, 1).unwrap(), 1);
        send(EV_KEY, 105, 1).unwrap();
        send(EV_SYN, SYN_REPORT, 0).unwrap();
        assert_eq!(send(EV_KEY, KEY_SPACE, 2).unwrap(), 0);
        send(EV_SYN, SYN_REPORT, 0).unwrap();
        send(EV_KEY, KEY_SPACE, 0).unwrap();
        send(EV_SYN, SYN_REPORT, 0).unwrap();
        send(EV_KEY, KEY_ENTER, 1).unwrap();
        assert!(send(EV_SYN, SYN_DROPPED, 0).is_err());
        assert_eq!(
            states,
            [
                XINPUT_GAMEPAD_DPAD_LEFT | XINPUT_GAMEPAD_A,
                XINPUT_GAMEPAD_DPAD_LEFT
            ]
        );
    }
}
