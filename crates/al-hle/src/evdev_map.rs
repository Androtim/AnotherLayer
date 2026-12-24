//! Pure mapping from a Linux evdev gamepad snapshot to the XInput state the HLE layer serves.
//!
//! Face buttons follow the kernel position convention unless the device is known to report
//! Xbox letter aliases instead.

use crate::evdev::{
    EvdevGamepadState, TriggerAxes, ABS_HAT0X, ABS_HAT0Y, ABS_HAT2X, ABS_HAT2Y, ABS_RX, ABS_RY,
    ABS_RZ, ABS_X, ABS_Y, ABS_Z, BTN_EAST, BTN_NORTH, BTN_SELECT, BTN_SOUTH, BTN_START, BTN_THUMBL,
    BTN_THUMBR, BTN_TL, BTN_TL2, BTN_TR, BTN_TR2, BTN_WEST,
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
    /// Returns `true` when the axis range is strictly ordered (`min < max`).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.min < self.max
    }

    /// Rescales `value` from this range onto `0..=out_max`, clamping out-of-range input.
    fn scale_unsigned(self, value: i32, out_max: i64) -> i64 {
        if out_max <= 0 {
            return 0;
        }
        let span = i128::from(self.max) - i128::from(self.min);
        if span <= 0 {
            return 0;
        }
        let v = i128::from(value).clamp(i128::from(self.min), i128::from(self.max));
        let scaled = ((v - i128::from(self.min)) * i128::from(out_max)) / span;
        i64::try_from(scaled).unwrap_or(out_max).clamp(0, out_max)
    }

    /// Maps `value` onto the XInput signed 16-bit stick range, optionally inverting sign.
    #[must_use]
    pub fn map_stick(self, value: i32, invert: bool) -> i16 {
        map_stick(self, value, invert)
    }

    /// Maps `value` onto the XInput unsigned 8-bit trigger range.
    #[must_use]
    pub fn map_trigger(self, value: i32) -> u8 {
        map_trigger(self, value)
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
    // Preserve exact neutral for an absent Y axis under the default calibration.
    let scaled = if invert && scaled != 0 {
        -1 - scaled
    } else {
        scaled
    };
    i16::try_from(scaled.clamp(i64::from(i16::MIN), i64::from(i16::MAX))).unwrap_or(0)
}

fn map_trigger(range: AxisRange, value: i32) -> u8 {
    u8::try_from(range.scale_unsigned(value, 255)).unwrap_or(u8::MAX)
}

/// Independent Linux axis ranges. Missing or invalid ranges use Xbox defaults.
#[derive(Debug, Clone, Copy, Default)]
pub struct EvdevCalibration {
    pub(crate) ranges: [Option<AxisRange>; 8],
    pub(crate) triggers: TriggerAxes,
    pub(crate) xbox_letters: bool,
}

pub(crate) const AXES: [u16; 8] = [
    ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, ABS_HAT0X, ABS_HAT0Y,
];

impl EvdevCalibration {
    fn range(&self, index: usize) -> AxisRange {
        let defaults = EvdevAxisRanges::default();
        self.ranges[index].unwrap_or(match AXES[index] {
            ABS_Z | ABS_RZ => defaults.trigger,
            ABS_HAT0X | ABS_HAT0Y => AxisRange { min: -1, max: 1 },
            _ => defaults.stick,
        })
    }

    /// Convert one committed report, preferring analog over duplicate digital triggers.
    #[must_use]
    pub fn map(&self, state: &EvdevGamepadState) -> XInputGamepad {
        let trigger = |index: usize, code, value| {
            if self.ranges[index].is_none() && state.is_pressed(code) {
                u8::MAX
            } else {
                map_trigger(self.range(index), value)
            }
        };
        XInputGamepad {
            buttons: map_buttons(state, self.xbox_letters),
            left_trigger: trigger(2, BTN_TL2, state.left_trigger),
            right_trigger: trigger(5, BTN_TR2, state.right_trigger),
            thumb_lx: map_stick(self.range(0), state.left_x, false),
            thumb_ly: map_stick(self.range(1), state.left_y, true),
            thumb_rx: map_stick(self.range(3), state.right_x, false),
            thumb_ry: map_stick(self.range(4), state.right_y, true),
        }
    }
}

impl std::fmt::Display for EvdevCalibration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let layout = if self.xbox_letters {
            "xbox-letters"
        } else {
            "positional"
        };
        write!(f, "layout={layout}")?;
        let left = if self.triggers.left == ABS_HAT2Y {
            "HAT2Y"
        } else {
            "Z"
        };
        let right = if self.triggers.right == ABS_HAT2X {
            "HAT2X"
        } else {
            "RZ"
        };
        for (i, label) in ["X", "Y", left, "RX", "RY", right, "HAT0X", "HAT0Y"]
            .iter()
            .enumerate()
        {
            let AxisRange { min, max } = self.range(i);
            let source = if self.ranges[i].is_some() {
                "EVIOCGABS"
            } else {
                "fallback"
            };
            write!(f, " ABS_{label}={min}..={max}({source})")?;
        }
        Ok(())
    }
}

/// Convert using shared stick and trigger ranges for legacy callers.
#[must_use]
pub fn evdev_to_xinput(state: &EvdevGamepadState, ranges: &EvdevAxisRanges) -> XInputGamepad {
    EvdevCalibration {
        ranges: AXES.map(|axis| match axis {
            ABS_Z | ABS_RZ => Some(ranges.trigger),
            ABS_HAT0X | ABS_HAT0Y => None,
            _ => Some(ranges.stick),
        }),
        ..EvdevCalibration::default()
    }
    .map(state)
}

fn map_buttons(state: &EvdevGamepadState, xbox_letters: bool) -> u16 {
    // Spec: https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input-event-codes.h
    // BTN_X aliases BTN_NORTH and BTN_Y aliases BTN_WEST.
    let (x, y) = if xbox_letters {
        (BTN_NORTH, BTN_WEST)
    } else {
        (BTN_WEST, BTN_NORTH)
    };
    let buttons_by_code = [
        (BTN_SOUTH, XINPUT_GAMEPAD_A),
        (BTN_EAST, XINPUT_GAMEPAD_B),
        (x, XINPUT_GAMEPAD_X),
        (y, XINPUT_GAMEPAD_Y),
        (BTN_TL, XINPUT_GAMEPAD_LEFT_SHOULDER),
        (BTN_TR, XINPUT_GAMEPAD_RIGHT_SHOULDER),
        (BTN_SELECT, XINPUT_GAMEPAD_BACK),
        (BTN_START, XINPUT_GAMEPAD_START),
        (BTN_THUMBL, XINPUT_GAMEPAD_LEFT_THUMB),
        (BTN_THUMBR, XINPUT_GAMEPAD_RIGHT_THUMB),
    ];
    let mut buttons = 0u16;
    for (btn, mask) in buttons_by_code {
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
    buttons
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
