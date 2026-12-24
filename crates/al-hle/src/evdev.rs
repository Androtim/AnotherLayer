//! Pure Linux evdev `struct input_event` parser and gamepad state tracker.
//!
//! The parser works on plain bytes, so it is unit-testable on any host without input
//! hardware or `/dev/input` access. Records are decoded as little-endian 64-bit
//! `struct input_event` (x86_64 / aarch64 Linux). To seed a tracker from device
//! state, see [`crate::evdev_device::EvdevReader::gamepad_snapshot`].

use al_core::AlError;

/// Size of one 64-bit Linux `struct input_event` record: `timeval` (2 x i64), `type` (u16),
/// `code` (u16), `value` (i32).
// Spec: https://www.kernel.org/doc/html/latest/input/input.html#event-interface
pub const LINUX_INPUT_EVENT_BYTES: usize = 24;

/// Hard upper bound on events decoded in a single [`parse_input_events`] call.
pub const MAX_INPUT_EVENTS_PER_PARSE: usize = 65_536;

// Spec: https://www.kernel.org/doc/html/latest/input/event-codes.html (event types)
pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_ABS: u16 = 0x03;
// Spec: https://www.kernel.org/doc/html/latest/input/event-codes.html (SYN_REPORT)
pub const SYN_REPORT: u16 = 0;
// Spec: https://docs.kernel.org/input/event-codes.html#ev-syn
pub const SYN_DROPPED: u16 = 3;

// Spec: https://www.kernel.org/doc/html/latest/input/gamepad.html (gamepad button codes)
pub const BTN_SOUTH: u16 = 0x130;
pub const BTN_EAST: u16 = 0x131;
pub const BTN_NORTH: u16 = 0x133;
pub const BTN_WEST: u16 = 0x134;
pub const BTN_TL: u16 = 0x136;
pub const BTN_TR: u16 = 0x137;
pub const BTN_TL2: u16 = 0x138;
pub const BTN_TR2: u16 = 0x139;
pub const BTN_DPAD_UP: u16 = 0x220;
pub const BTN_DPAD_DOWN: u16 = 0x221;
pub const BTN_DPAD_LEFT: u16 = 0x222;
pub const BTN_DPAD_RIGHT: u16 = 0x223;
pub const BTN_SELECT: u16 = 0x13a;
pub const BTN_START: u16 = 0x13b;
pub const BTN_MODE: u16 = 0x13c;
pub const BTN_THUMBL: u16 = 0x13d;
pub const BTN_THUMBR: u16 = 0x13e;

// Spec: https://www.kernel.org/doc/html/latest/input/gamepad.html (gamepad axis codes)
pub const ABS_X: u16 = 0x00;
pub const ABS_Y: u16 = 0x01;
pub const ABS_Z: u16 = 0x02;
pub const ABS_RX: u16 = 0x03;
pub const ABS_RY: u16 = 0x04;
pub const ABS_RZ: u16 = 0x05;
pub const ABS_HAT0X: u16 = 0x10;
pub const ABS_HAT0Y: u16 = 0x11;
// Spec: https://docs.kernel.org/input/gamepad.html#events
pub const ABS_HAT2X: u16 = 0x14;
pub const ABS_HAT2Y: u16 = 0x15;

/// Selected lower trigger sources, shared by snapshot acquisition and live reports.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TriggerAxes {
    pub left: u16,
    pub right: u16,
}

impl Default for TriggerAxes {
    fn default() -> Self {
        Self {
            left: ABS_Z,
            right: ABS_RZ,
        }
    }
}

/// One decoded Linux input event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinuxInputEvent {
    pub time_sec: i64,
    pub time_usec: i64,
    pub event_type: u16,
    pub code: u16,
    pub value: i32,
}

/// Decodes a byte buffer of back-to-back 64-bit `struct input_event` records.
///
/// Fails if the buffer is not a whole number of records, because a partial trailing record
/// means the reader lost framing and every later event would be misaligned.
pub fn parse_input_events(bytes: &[u8]) -> Result<Vec<LinuxInputEvent>, AlError> {
    if bytes.len() % LINUX_INPUT_EVENT_BYTES != 0 {
        return Err(AlError::parse(
            "hle::evdev",
            format!(
                "input event buffer of {} bytes is not a multiple of {LINUX_INPUT_EVENT_BYTES}",
                bytes.len()
            ),
        ));
    }
    let count = bytes.len() / LINUX_INPUT_EVENT_BYTES;
    if count > MAX_INPUT_EVENTS_PER_PARSE {
        return Err(AlError::parse(
            "hle::evdev",
            format!(
                "input event buffer has {count} records, exceeding cap of {MAX_INPUT_EVENTS_PER_PARSE}"
            ),
        ));
    }
    Ok(bytes
        .chunks_exact(LINUX_INPUT_EVENT_BYTES)
        .map(|r| LinuxInputEvent {
            time_sec: i64::from_le_bytes(r[0..8].try_into().expect("8 bytes")),
            time_usec: i64::from_le_bytes(r[8..16].try_into().expect("8 bytes")),
            event_type: u16::from_le_bytes(r[16..18].try_into().expect("2 bytes")),
            code: u16::from_le_bytes(r[18..20].try_into().expect("2 bytes")),
            value: i32::from_le_bytes(r[20..24].try_into().expect("4 bytes")),
        })
        .collect())
}

/// Raw snapshot in device units. [`crate::evdev_map::EvdevCalibration::map`] converts it to XInput.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvdevGamepadState {
    /// Bit `n` is set while button `BTN_SOUTH + n` (codes `0x130..=0x13f`) is held.
    pub buttons: u16,
    pub left_x: i32,
    pub left_y: i32,
    pub right_x: i32,
    pub right_y: i32,
    pub left_trigger: i32,
    pub right_trigger: i32,
    pub hat_x: i32,
    pub hat_y: i32,
}

impl EvdevGamepadState {
    /// Returns whether the gamepad button with the given `BTN_*` code is held.
    #[must_use]
    pub const fn is_pressed(&self, btn_code: u16) -> bool {
        if btn_code < BTN_SOUTH || btn_code > BTN_SOUTH + 15 {
            return false;
        }
        self.buttons & (1 << (btn_code - BTN_SOUTH)) != 0
    }
}

/// Accumulates events and publishes a consistent [`EvdevGamepadState`] on each `SYN_REPORT`,
/// so readers never observe a half-applied packet.
#[derive(Debug, Default)]
pub struct EvdevGamepadTracker {
    pending: EvdevGamepadState,
    committed: EvdevGamepadState,
    reports: u64,
    digital_pad: u8,
    pub(crate) triggers: TriggerAxes,
}

impl EvdevGamepadTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Applies one event; returns `true` when it completed a report (`SYN_REPORT`).
    pub fn apply(&mut self, ev: &LinuxInputEvent) -> bool {
        match ev.event_type {
            EV_KEY if (BTN_SOUTH..=BTN_SOUTH + 15).contains(&ev.code) => {
                let bit = 1u16 << (ev.code - BTN_SOUTH);
                // value: 0 = release, 1 = press, 2 = autorepeat (still held)
                if ev.value == 0 {
                    self.pending.buttons &= !bit;
                } else {
                    self.pending.buttons |= bit;
                }
            }
            EV_KEY if (BTN_DPAD_UP..=BTN_DPAD_RIGHT).contains(&ev.code) => {
                let bit = 1 << (ev.code - BTN_DPAD_UP);
                if ev.value == 0 {
                    self.digital_pad &= !bit;
                } else {
                    self.digital_pad |= bit;
                }
            }
            EV_ABS => match ev.code {
                ABS_X => self.pending.left_x = ev.value,
                ABS_Y => self.pending.left_y = ev.value,
                code if code == self.triggers.left => self.pending.left_trigger = ev.value,
                ABS_RX => self.pending.right_x = ev.value,
                ABS_RY => self.pending.right_y = ev.value,
                code if code == self.triggers.right => self.pending.right_trigger = ev.value,
                ABS_HAT0X => self.pending.hat_x = ev.value,
                ABS_HAT0Y => self.pending.hat_y = ev.value,
                _ => {}
            },
            EV_SYN if ev.code == SYN_REPORT => {
                self.commit();
                self.reports = self.reports.saturating_add(1);
                return true;
            }
            _ => {}
        }
        false
    }

    // A snapshot seeds both states without fabricating a SYN_REPORT. Keep the
    // raw hats separate so releasing digital directions restores their values.
    pub(crate) fn commit(&mut self) {
        self.committed = self.pending;
        let held = |code| i32::from(self.digital_pad & (1u8 << (code - BTN_DPAD_UP)) != 0);
        if held(BTN_DPAD_LEFT) + held(BTN_DPAD_RIGHT) > 0 {
            self.committed.hat_x = held(BTN_DPAD_RIGHT) - held(BTN_DPAD_LEFT);
        }
        if held(BTN_DPAD_UP) + held(BTN_DPAD_DOWN) > 0 {
            self.committed.hat_y = held(BTN_DPAD_DOWN) - held(BTN_DPAD_UP);
        }
    }

    /// Last state published by a `SYN_REPORT`.
    #[must_use]
    pub const fn state(&self) -> EvdevGamepadState {
        self.committed
    }

    #[must_use]
    pub const fn report_count(&self) -> u64 {
        self.reports
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(event_type: u16, code: u16, value: i32) -> [u8; LINUX_INPUT_EVENT_BYTES] {
        let mut r = [0u8; LINUX_INPUT_EVENT_BYTES];
        r[0..8].copy_from_slice(&7i64.to_le_bytes());
        r[8..16].copy_from_slice(&250_000i64.to_le_bytes());
        r[16..18].copy_from_slice(&event_type.to_le_bytes());
        r[18..20].copy_from_slice(&code.to_le_bytes());
        r[20..24].copy_from_slice(&value.to_le_bytes());
        r
    }

    fn stream(events: &[(u16, u16, i32)]) -> Vec<u8> {
        events
            .iter()
            .flat_map(|&(t, c, v)| record(t, c, v))
            .collect()
    }

    #[test]
    fn parses_records_and_rejects_partial_trailing_record() {
        let bytes = stream(&[(EV_KEY, BTN_SOUTH, 1), (EV_SYN, SYN_REPORT, 0)]);
        let evs = parse_input_events(&bytes).expect("parse");
        assert_eq!(evs.len(), 2);
        assert_eq!(
            evs[0],
            LinuxInputEvent {
                time_sec: 7,
                time_usec: 250_000,
                event_type: EV_KEY,
                code: BTN_SOUTH,
                value: 1
            }
        );
        assert!(parse_input_events(&bytes[..bytes.len() - 1]).is_err());
        assert!(parse_input_events(&[]).expect("empty").is_empty());
    }

    #[test]
    fn state_only_changes_on_syn_report() {
        let mut t = EvdevGamepadTracker::new();
        let evs = parse_input_events(&stream(&[
            (EV_KEY, BTN_SOUTH, 1),
            (EV_ABS, ABS_X, -1200),
            (EV_ABS, ABS_RZ, 255),
        ]))
        .unwrap();
        for e in &evs {
            assert!(!t.apply(e));
        }
        assert_eq!(
            t.state(),
            EvdevGamepadState::default(),
            "no half-applied packet"
        );

        let syn = parse_input_events(&record(EV_SYN, SYN_REPORT, 0)).unwrap();
        assert!(t.apply(&syn[0]));
        let s = t.state();
        assert!(s.is_pressed(BTN_SOUTH));
        assert!(!s.is_pressed(BTN_EAST));
        assert_eq!((s.left_x, s.right_trigger), (-1200, 255));
        assert_eq!(t.report_count(), 1);
    }

    #[test]
    fn release_autorepeat_and_unrelated_codes() {
        let mut t = EvdevGamepadTracker::new();
        let feed = |t: &mut EvdevGamepadTracker, events: &[(u16, u16, i32)]| {
            for e in parse_input_events(&stream(events)).unwrap() {
                t.apply(&e);
            }
        };
        feed(
            &mut t,
            &[
                (EV_KEY, BTN_START, 1),
                (EV_KEY, BTN_TL, 1),
                (EV_SYN, SYN_REPORT, 0),
            ],
        );
        assert!(t.state().is_pressed(BTN_START) && t.state().is_pressed(BTN_TL));

        // Autorepeat (2) keeps the button held; release (0) clears only that button.
        feed(
            &mut t,
            &[
                (EV_KEY, BTN_START, 2),
                (EV_KEY, BTN_TL, 0),
                (EV_KEY, 0x1ff, 1), // outside the gamepad range: ignored
                (EV_ABS, 0x2f, 9),  // unmapped axis: ignored
                (EV_ABS, ABS_HAT0X, -1),
                (EV_SYN, SYN_REPORT, 0),
            ],
        );
        let s = t.state();
        assert!(s.is_pressed(BTN_START) && !s.is_pressed(BTN_TL));
        assert_eq!(s.hat_x, -1);
        assert!(!s.is_pressed(0x1ff));
    }
}
