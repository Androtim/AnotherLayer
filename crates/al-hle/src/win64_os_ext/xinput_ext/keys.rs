//! Each bit in the result of `pressed` selects one entry in `KEYS`.

use crate::input::{
    XInputGamepad, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE,
    XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE,
    XINPUT_GAMEPAD_TRIGGER_THRESHOLD,
};

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_keystroke
// Spec: https://docs.rs/windows-sys/0.61.2/windows_sys/Win32/UI/Input/XboxController/constant.VK_PAD_LTHUMB_RIGHT.html
// VK_PAD codes form four banks of eight keys. Each stick lists right before
// left, whereas the D-pad lists left before right.
#[rustfmt::skip]
pub(super) const KEYS: [u16; 32] = [
    0x5800, 0x5801, 0x5802, 0x5803, 0x5804, 0x5805, 0x5806, 0x5807, // face, shoulders, triggers
    0x5810, 0x5811, 0x5812, 0x5813, 0x5814, 0x5815, 0x5816, 0x5817, // D-pad, Start, Back, clicks
    0x5820, 0x5821, 0x5822, 0x5823, 0x5824, 0x5825, 0x5826, 0x5827, // left stick
    0x5830, 0x5831, 0x5832, 0x5833, 0x5834, 0x5835, 0x5836, 0x5837, // right stick
];

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_gamepad
pub(super) fn pressed(pad: &XInputGamepad) -> u32 {
    // The high nibble and low byte each follow VK order. The shoulder bits
    // are reversed. Leave the two reserved bits out of the result.
    let face = u32::from(pad.buttons >> 12);
    let buttons = u32::from(pad.buttons & 0xff);
    face | (u32::from(pad.buttons & XINPUT_GAMEPAD_RIGHT_SHOULDER != 0) << 4)
        | (u32::from(pad.buttons & XINPUT_GAMEPAD_LEFT_SHOULDER != 0) << 5)
        | (u32::from(pad.left_trigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD) << 6)
        | (u32::from(pad.right_trigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD) << 7)
        | (buttons << 8)
        | (direction(
            pad.thumb_lx,
            pad.thumb_ly,
            XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE,
        ) << 16)
        | (direction(
            pad.thumb_rx,
            pad.thumb_ry,
            XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE,
        ) << 24)
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/xinput/getting-started-with-xinput#dead-zone
// Outside the circular dead zone, choose the nearest of eight directions.
fn direction(x: i16, y: i16, deadzone: i16) -> u32 {
    let (x, y) = (i64::from(x), i64::from(y));
    if x * x + y * y <= i64::from(deadzone).pow(2) {
        return 0;
    }

    // Compare the projection onto the diagonal (|x| + |y|) / sqrt(2)
    // with the larger axial projection. Squaring keeps the comparison exact.
    let (ax, ay) = (x.abs(), y.abs());
    let offset = if (ax + ay).pow(2) > 2 * ax.max(ay).pow(2) {
        match (x > 0, y > 0) {
            (false, true) => 4,  // up left
            (true, true) => 5,   // up right
            (true, false) => 6,  // down right
            (false, false) => 7, // down left
        }
    } else if ay > ax {
        u32::from(y < 0) // up, down
    } else {
        2 + u32::from(x < 0) // right, left
    };
    1 << offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::*;

    fn codes(pad: XInputGamepad) -> Vec<u16> {
        let bits = pressed(&pad);
        KEYS.into_iter()
            .enumerate()
            .filter_map(|(i, vk)| (bits & (1 << i) != 0).then_some(vk))
            .collect()
    }

    #[test]
    fn each_digital_button_has_one_key_and_reserved_bits_have_none() {
        let mut pad = XInputGamepad::default();
        for (button, vk) in [
            (XINPUT_GAMEPAD_A, 0x5800),
            (XINPUT_GAMEPAD_B, 0x5801),
            (XINPUT_GAMEPAD_X, 0x5802),
            (XINPUT_GAMEPAD_Y, 0x5803),
            (XINPUT_GAMEPAD_RIGHT_SHOULDER, 0x5804),
            (XINPUT_GAMEPAD_LEFT_SHOULDER, 0x5805),
            (XINPUT_GAMEPAD_DPAD_UP, 0x5810),
            (XINPUT_GAMEPAD_DPAD_DOWN, 0x5811),
            (XINPUT_GAMEPAD_DPAD_LEFT, 0x5812),
            (XINPUT_GAMEPAD_DPAD_RIGHT, 0x5813),
            (XINPUT_GAMEPAD_START, 0x5814),
            (XINPUT_GAMEPAD_BACK, 0x5815),
            (XINPUT_GAMEPAD_LEFT_THUMB, 0x5816),
            (XINPUT_GAMEPAD_RIGHT_THUMB, 0x5817),
        ] {
            pad.buttons = button;
            assert_eq!(codes(pad), [vk]);
        }
        pad.buttons = 0x0c00;
        assert!(codes(pad).is_empty());
    }

    #[test]
    fn analog_keys_use_independent_thresholds_and_coexist_with_digital_keys() {
        let mut pad = XInputGamepad {
            left_trigger: 30,
            right_trigger: 30,
            thumb_lx: -7849,
            thumb_ry: 8689,
            ..Default::default()
        };
        assert!(codes(pad).is_empty());
        pad.left_trigger += 1;
        pad.thumb_lx -= 1;
        assert_eq!(codes(pad), [0x5806, 0x5823]);
        pad.right_trigger += 1;
        pad.thumb_ry += 1;
        pad.buttons = XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_LEFT | XINPUT_GAMEPAD_DPAD_UP;
        assert_eq!(
            codes(pad),
            [0x5800, 0x5806, 0x5807, 0x5810, 0x5812, 0x5823, 0x5830]
        );
    }

    #[test]
    fn each_stick_selects_exactly_one_direction_outside_its_circular_dead_zone() {
        for (x, y, left, right) in [
            (0, i16::MAX, 0x5820, 0x5830),
            (0, i16::MIN, 0x5821, 0x5831),
            (10000, 4142, 0x5822, 0x5832),
            (i16::MIN, 0, 0x5823, 0x5833),
            (-6200, 6200, 0x5824, 0x5834),
            (10000, 4143, 0x5825, 0x5835),
            (i16::MAX, i16::MIN, 0x5826, 0x5836),
            (i16::MIN, i16::MIN, 0x5827, 0x5837),
        ] {
            let pad = XInputGamepad {
                thumb_lx: x,
                thumb_ly: y,
                thumb_rx: x,
                thumb_ry: y,
                ..Default::default()
            };
            assert_eq!(codes(pad), [left, right]);
        }
    }
}
