//! Pure mapping from a Linux evdev gamepad snapshot to the XInput state the HLE layer serves.
//!
//! Layout follows the kernel gamepad convention (`BTN_SOUTH/EAST/WEST/NORTH` are the bottom /
//! right / left / top face buttons), which lines up with the Xbox `A/B/X/Y` layout.

use crate::evdev::{
    EvdevGamepadState, BTN_EAST, BTN_NORTH, BTN_SELECT, BTN_SOUTH, BTN_START, BTN_THUMBL,
    BTN_THUMBR, BTN_TL, BTN_TR, BTN_WEST,
};
use crate::input::{
    XInputGamepad, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
    XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
    XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
    XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
    XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y,
};

/// Inclusive value range of one evdev absolute axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisRange {
    pub min: i32,
    pub max: i32,
}

impl AxisRange {
    /// Rescales `value` from this range onto `0..=out_max`, clamping out-of-range input.
    fn scale_unsigned(self, value: i32, out_max: i64) -> i64 {
        let span = i64::from(self.max) - i64::from(self.min);
        if span <= 0 {
            return 0;
        }
        let v = i64::from(value).clamp(i64::from(self.min), i64::from(self.max));
        (v - i64::from(self.min)) * out_max / span
    }
}

/// Per-device axis ranges. A real device reports its own (`EVIOCGABS`); the defaults are the
/// Xbox-class (`xpad`) ranges: sticks `-32768..=32767`, triggers `0..=255`.
// Spec: https://www.kernel.org/doc/html/latest/input/gamepad.html (axis ranges are device-defined)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvdevAxisRanges {
    pub stick: AxisRange,
    pub trigger: AxisRange,
}

impl Default for EvdevAxisRanges {
    fn default() -> Self {
        Self {
            stick: AxisRange {
                min: -32768,
                max: 32767,
            },
            trigger: AxisRange { min: 0, max: 255 },
        }
    }
}

/// Maps a stick axis onto the XInput `i16` range. `invert` flips the sign, because evdev reports
/// "up" as negative Y while XInput reports it as positive.
fn map_stick(range: AxisRange, value: i32, invert: bool) -> i16 {
    if range.max <= range.min {
        return 0; // degenerate range: report centred rather than a full deflection
    }
    let scaled = range.scale_unsigned(value, 65535) - 32768;
    let scaled = if invert { -1 - scaled } else { scaled };
    i16::try_from(scaled.clamp(i64::from(i16::MIN), i64::from(i16::MAX))).unwrap_or(0)
}

fn map_trigger(range: AxisRange, value: i32) -> u8 {
    u8::try_from(range.scale_unsigned(value, 255)).unwrap_or(u8::MAX)
}

/// Converts an evdev snapshot into an `XINPUT_GAMEPAD`. The D-pad comes from `ABS_HAT0X/Y`
/// (negative = left / up, positive = right / down, per the kernel gamepad doc).
#[must_use]
pub fn evdev_to_xinput(state: &EvdevGamepadState, ranges: &EvdevAxisRanges) -> XInputGamepad {
    const BUTTONS: [(u16, u16); 10] = [
        (BTN_SOUTH, XINPUT_GAMEPAD_A),
        (BTN_EAST, XINPUT_GAMEPAD_B),
        (BTN_WEST, XINPUT_GAMEPAD_X),
        (BTN_NORTH, XINPUT_GAMEPAD_Y),
        (BTN_TL, XINPUT_GAMEPAD_LEFT_SHOULDER),
        (BTN_TR, XINPUT_GAMEPAD_RIGHT_SHOULDER),
        (BTN_SELECT, XINPUT_GAMEPAD_BACK),
        (BTN_START, XINPUT_GAMEPAD_START),
        (BTN_THUMBL, XINPUT_GAMEPAD_LEFT_THUMB),
        (BTN_THUMBR, XINPUT_GAMEPAD_RIGHT_THUMB),
    ];
    let mut buttons = 0u16;
    for (btn, mask) in BUTTONS {
        if state.is_pressed(btn) {
            buttons |= mask;
        }
    }
    if state.hat_x < 0 {
        buttons |= XINPUT_GAMEPAD_DPAD_LEFT;
    } else if state.hat_x > 0 {
        buttons |= XINPUT_GAMEPAD_DPAD_RIGHT;
    }
    if state.hat_y < 0 {
        buttons |= XINPUT_GAMEPAD_DPAD_UP;
    } else if state.hat_y > 0 {
        buttons |= XINPUT_GAMEPAD_DPAD_DOWN;
    }
    XInputGamepad {
        buttons,
        left_trigger: map_trigger(ranges.trigger, state.left_trigger),
        right_trigger: map_trigger(ranges.trigger, state.right_trigger),
        thumb_lx: map_stick(ranges.stick, state.left_x, false),
        thumb_ly: map_stick(ranges.stick, state.left_y, true),
        thumb_rx: map_stick(ranges.stick, state.right_x, false),
        thumb_ry: map_stick(ranges.stick, state.right_y, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evdev::{
        parse_input_events, EvdevGamepadTracker, ABS_HAT0Y, ABS_RZ, ABS_X, ABS_Y, EV_ABS, EV_KEY,
        EV_SYN, SYN_REPORT,
    };
    use crate::input::InputRuntime;
    use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn tracker_state(events: &[(u16, u16, i32)]) -> EvdevGamepadState {
        let mut bytes = Vec::new();
        for &(t, c, v) in events {
            let mut r = [0u8; 24];
            r[16..18].copy_from_slice(&t.to_le_bytes());
            r[18..20].copy_from_slice(&c.to_le_bytes());
            r[20..24].copy_from_slice(&v.to_le_bytes());
            bytes.extend_from_slice(&r);
        }
        let mut tracker = EvdevGamepadTracker::new();
        for ev in parse_input_events(&bytes).unwrap() {
            tracker.apply(&ev);
        }
        tracker.state()
    }

    #[test]
    fn face_shoulder_menu_and_thumb_buttons_map_to_xinput_masks() {
        let s = tracker_state(&[
            (EV_KEY, BTN_SOUTH, 1),
            (EV_KEY, BTN_NORTH, 1),
            (EV_KEY, BTN_TL, 1),
            (EV_KEY, BTN_START, 1),
            (EV_KEY, BTN_THUMBR, 1),
            (EV_SYN, SYN_REPORT, 0),
        ]);
        let pad = evdev_to_xinput(&s, &EvdevAxisRanges::default());
        assert_eq!(
            pad.buttons,
            XINPUT_GAMEPAD_A
                | XINPUT_GAMEPAD_Y
                | XINPUT_GAMEPAD_LEFT_SHOULDER
                | XINPUT_GAMEPAD_START
                | XINPUT_GAMEPAD_RIGHT_THUMB
        );
        // BTN_WEST is X (left face button), BTN_EAST is B.
        let s = tracker_state(&[
            (EV_KEY, BTN_WEST, 1),
            (EV_KEY, BTN_EAST, 1),
            (EV_SYN, SYN_REPORT, 0),
        ]);
        let pad = evdev_to_xinput(&s, &EvdevAxisRanges::default());
        assert_eq!(pad.buttons, XINPUT_GAMEPAD_X | XINPUT_GAMEPAD_B);
    }

    #[test]
    fn sticks_triggers_and_hat_scale_to_xinput_ranges() {
        let s = tracker_state(&[
            (EV_ABS, ABS_X, 32767),
            (EV_ABS, ABS_Y, -32768), // evdev "up"
            (EV_ABS, ABS_RZ, 255),
            (EV_ABS, ABS_HAT0Y, 1),
            (EV_SYN, SYN_REPORT, 0),
        ]);
        let pad = evdev_to_xinput(&s, &EvdevAxisRanges::default());
        assert_eq!(pad.thumb_lx, i16::MAX);
        assert_eq!(pad.thumb_ly, i16::MAX, "up is positive in XInput");
        assert_eq!(pad.right_trigger, 255);
        assert_eq!(pad.left_trigger, 0);
        assert_eq!(pad.buttons, XINPUT_GAMEPAD_DPAD_DOWN);

        // Centre stays (almost) centred; out-of-range input clamps instead of wrapping.
        let centre = evdev_to_xinput(&EvdevGamepadState::default(), &EvdevAxisRanges::default());
        assert!(centre.thumb_lx.abs() <= 1 && centre.thumb_ly.abs() <= 1);
        let wild = EvdevGamepadState {
            left_x: i32::MAX,
            left_trigger: -50,
            ..EvdevGamepadState::default()
        };
        let pad = evdev_to_xinput(&wild, &EvdevAxisRanges::default());
        assert_eq!((pad.thumb_lx, pad.left_trigger), (i16::MAX, 0));
    }

    #[test]
    fn custom_device_ranges_and_degenerate_range_are_handled() {
        let ranges = EvdevAxisRanges {
            stick: AxisRange { min: 0, max: 255 },
            trigger: AxisRange { min: 0, max: 1023 },
        };
        let s = EvdevGamepadState {
            left_x: 255,
            left_trigger: 1023,
            ..EvdevGamepadState::default()
        };
        let pad = evdev_to_xinput(&s, &ranges);
        assert_eq!((pad.thumb_lx, pad.left_trigger), (i16::MAX, 255));
        let flat = EvdevAxisRanges {
            stick: AxisRange { min: 5, max: 5 },
            ..EvdevAxisRanges::default()
        };
        assert_eq!(evdev_to_xinput(&s, &flat).thumb_lx, 0);
    }

    #[test]
    fn mapped_state_reaches_the_input_runtime() {
        let runtime = InputRuntime::new();
        assert!(runtime.set_connected(0, true));
        let s = tracker_state(&[(EV_KEY, BTN_EAST, 1), (EV_SYN, SYN_REPORT, 0)]);
        let pad = evdev_to_xinput(&s, &EvdevAxisRanges::default());
        runtime.push_input(0, pad).expect("slot 0 connected");
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "test-evdev-map",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let state = runtime.xinput_get_state(0, &recorder).expect("connected");
        assert_eq!(state.gamepad.buttons, XINPUT_GAMEPAD_B);
    }
}
