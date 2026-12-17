//! Read-only Linux evdev queries on little-endian 64-bit hosts.
use super::{capability_has_bit, is_gamepad, EvdevReader};
use crate::evdev::{
    EvdevGamepadTracker, LinuxInputEvent, ABS_HAT2X, ABS_HAT2Y, ABS_RZ, ABS_Z, BTN_DPAD_RIGHT,
    BTN_DPAD_UP, BTN_SOUTH, EV_ABS, EV_KEY,
};
use crate::evdev_map::{AxisRange, EvdevCalibration, AXES};
use al_core::AlError;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;

// Spec: https://docs.kernel.org/userspace-api/ioctl/ioctl-decoding.html
// Spec: https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input.h
pub(super) fn query<const N: usize>(file: &File, number: u16) -> io::Result<[u8; N]> {
    use std::ffi::{c_int, c_ulong};
    extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }
    let mut bytes = [0; N];
    // _IOR('E', number, bytes) for EVIOCG* requests.
    assert!(number < 256 && N < 1 << 14);
    let request =
        (2 << 30) | ((N as c_ulong) << 16) | (c_ulong::from(b'E') << 8) | c_ulong::from(number);
    super::rumble::retry(|| {
        // SAFETY: File owns the fd throughout. These output-only evdev
        // requests encode the exact capacity of the live writable buffer.
        if unsafe { ioctl(file.as_raw_fd(), request, bytes.as_mut_ptr()) } >= 0 {
            return Ok(bytes);
        }
        Err(io::Error::last_os_error())
    })
}

// Nine 64-bit words include BTN_DPAD_RIGHT.
fn keys(file: &File, number: u16) -> io::Result<[u64; 9]> {
    let bytes = query::<72>(file, number)?;
    Ok(std::array::from_fn(|i| {
        u64::from_ne_bytes(bytes[i * 8..][..8].try_into().unwrap())
    }))
}

// Spec: https://docs.kernel.org/input/event-codes.html#ev-abs
// EVIOCGABS returns six signed 32-bit fields: value, minimum, maximum, fuzz, flat, resolution.
fn axis(file: &File, code: u16) -> io::Result<(i32, AxisRange)> {
    let bytes = query::<24>(file, 0x40 + code)?;
    let field = |i: usize| i32::from_ne_bytes(bytes[i..][..4].try_into().unwrap());
    Ok((
        field(0),
        AxisRange {
            min: field(4),
            max: field(8),
        },
    ))
}

// Spec: https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input.h
// EVIOCGID returns bus, vendor, product and version as native u16 fields.
fn xbox_letters(id: [u8; 8]) -> bool {
    let bus = u16::from_ne_bytes([id[0], id[1]]);
    let vendor = u16::from_ne_bytes([id[2], id[3]]);
    let product = u16::from_ne_bytes([id[4], id[5]]);
    // Spec: specs/linux-evdev-045e-0b12.md
    (vendor, product) == (0x045e, 0x0b12)
        // Spec: https://usb-ids.gowdy.us/read/UD/045e/028e
        // Assume the Xbox 360 USB controller also uses the UAPI BTN_X/Y aliases.
        || (bus, vendor, product) == (0x03, 0x045e, 0x028e)
}

pub(super) fn gamepad_axes(file: &File) -> io::Result<u64> {
    // Spec: https://docs.kernel.org/input/event-codes.html (EVIOCGBIT, EVIOCGKEY)
    let supported = keys(file, 0x20 + EV_KEY)?;
    let abs = match query(file, 0x20 + EV_ABS) {
        Ok(bits) => u64::from_ne_bytes(bits),
        Err(e) if e.kind() == io::ErrorKind::InvalidInput => 0,
        Err(e) => return Err(e),
    };
    validate_gamepad(&supported, abs)
}

pub(super) fn validate_gamepad(supported: &[u64], abs: u64) -> io::Result<u64> {
    if !is_gamepad(supported, &[abs]) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a gamepad without keyboard controls",
        ));
    }
    Ok(abs)
}

impl EvdevReader {
    /// Validate capabilities and seed a fresh tracker at startup or after SYN_DROPPED.
    pub fn gamepad_snapshot(&self) -> Result<(EvdevGamepadTracker, EvdevCalibration), AlError> {
        let abs = gamepad_axes(&self.file)?;
        let held = keys(&self.file, 0x18)?;
        let (tracker, mut calibration) = snapshot(&held, abs, |code| axis(&self.file, code))?;
        calibration.xbox_letters = xbox_letters(query(&self.file, 0x02)?);
        Ok((tracker, calibration))
    }
}

fn snapshot(
    held: &[u64],
    abs: u64,
    read: impl Fn(u16) -> io::Result<(i32, AxisRange)>,
) -> Result<(EvdevGamepadTracker, EvdevCalibration), AlError> {
    let mut tracker = EvdevGamepadTracker::new();
    let mut calibration = EvdevCalibration::default();
    // Spec: https://docs.kernel.org/input/gamepad.html#events
    // Prefer the specified lower triggers independently, retaining Z/RZ on legacy pads.
    if capability_has_bit(&[abs], ABS_HAT2Y) {
        tracker.triggers.left = ABS_HAT2Y;
    }
    if capability_has_bit(&[abs], ABS_HAT2X) {
        tracker.triggers.right = ABS_HAT2X;
    }
    calibration.triggers = tracker.triggers;
    let mut seed = |event_type, code, value| {
        tracker.apply(&LinuxInputEvent {
            time_sec: 0,
            time_usec: 0,
            event_type,
            code,
            value,
        });
    };
    for code in (BTN_SOUTH..=BTN_SOUTH + 15).chain(BTN_DPAD_UP..=BTN_DPAD_RIGHT) {
        if capability_has_bit(held, code) {
            seed(EV_KEY, code, 1);
        }
    }
    for (i, code) in AXES.into_iter().enumerate() {
        let code = match code {
            ABS_Z => calibration.triggers.left,
            ABS_RZ => calibration.triggers.right,
            other => other,
        };
        if !capability_has_bit(&[abs], code) {
            continue;
        }
        match read(code) {
            Ok((value, range)) if range.min < range.max => {
                calibration.ranges[i] = Some(range);
                seed(EV_ABS, code, value);
            }
            // Unusable metadata: leave this axis neutral until its first event.
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::InvalidInput => {}
            Err(e) => return Err(e.into()),
        }
    }
    tracker.commit();
    Ok((tracker, calibration))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evdev::*;
    use crate::input::{XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_UP};

    #[test]
    fn held_controls_and_independent_ranges_seed_the_first_report() {
        let mut keys = [0; 9];
        for code in [BTN_SOUTH, BTN_TL2, BTN_TR2, BTN_DPAD_UP] {
            keys[usize::from(code / 64)] |= 1 << (code % 64);
        }
        let (mut tracker, calibration) = snapshot(&keys, 0x3003f, |code| {
            let (value, min, max) = match code {
                ABS_X => (255, 0, 255),
                ABS_Y => (-20, -20, 400),
                ABS_RX => (512, 0, 1024),
                ABS_RY => (12345, 99, 99),
                ABS_Z => (500, -100, 1100),
                ABS_RZ => return Err(io::ErrorKind::InvalidInput.into()),
                ABS_HAT0X => (-1, -1, 1),
                ABS_HAT0Y => (0, -1, 1),
                _ => unreachable!(),
            };
            Ok((value, AxisRange { min, max }))
        })
        .unwrap();
        assert_eq!(tracker.report_count(), 0);
        let pad = calibration.map(&tracker.state());
        assert_eq!(
            pad.buttons,
            XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_LEFT | XINPUT_GAMEPAD_DPAD_UP
        );
        assert_eq!((pad.left_trigger, pad.right_trigger), (127, 255));
        assert_eq!((pad.thumb_lx, pad.thumb_ly), (i16::MAX, i16::MAX));
        assert!(pad.thumb_rx.abs() <= 1 && pad.thumb_ry.abs() <= 1);
        assert!(calibration
            .to_string()
            .contains("ABS_Z=-100..=1100(EVIOCGABS)"));
        assert!(calibration
            .to_string()
            .contains("ABS_RY=-32768..=32767(fallback)"));

        for (event_type, code) in [(EV_KEY, BTN_DPAD_UP), (EV_SYN, SYN_REPORT)] {
            tracker.apply(&LinuxInputEvent {
                time_sec: 0,
                time_usec: 0,
                event_type,
                code,
                value: 0,
            });
        }
        let next = calibration.map(&tracker.state());
        assert_eq!(next.buttons, XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_LEFT);
        assert_eq!(next.thumb_lx, i16::MAX);
    }

    #[test]
    fn xbox_ten_bit_triggers_do_not_saturate_at_255() {
        let mut keys = [0; 9];
        keys[usize::from(BTN_SOUTH / 64)] = 1 << (BTN_SOUTH % 64);
        let (mut tracker, calibration) = snapshot(&keys, 0x3f, |code| match code {
            ABS_Z | ABS_RZ => Ok((1023, AxisRange { min: 0, max: 1023 })),
            _ => Ok((0, crate::EvdevAxisRanges::default().stick)),
        })
        .unwrap();
        let event = |event_type, code, value| LinuxInputEvent {
            time_sec: 0,
            time_usec: 0,
            event_type,
            code,
            value,
        };
        let held = calibration.map(&tracker.state());
        assert_eq!(
            (held.buttons, held.left_trigger, held.right_trigger),
            (XINPUT_GAMEPAD_A, 255, 255)
        );
        tracker.apply(&event(EV_KEY, BTN_SOUTH, 0));
        tracker.apply(&event(EV_ABS, ABS_X, 16000));
        for (left, right, expected) in [
            (0, 1023, (0, 255)),
            (255, 512, (63, 127)),
            (512, 255, (127, 63)),
            (1023, 0, (255, 0)),
        ] {
            let previous = tracker.state();
            tracker.apply(&event(EV_ABS, ABS_Z, left));
            tracker.apply(&event(EV_ABS, ABS_RZ, right));
            assert_eq!(tracker.state(), previous);
            tracker.apply(&event(EV_SYN, SYN_REPORT, 0));
            let pad = calibration.map(&tracker.state());
            assert_eq!((pad.left_trigger, pad.right_trigger), expected);
            assert_eq!((pad.buttons, pad.thumb_lx), (0, 16000));
        }
    }

    #[test]
    fn only_known_xbox_uses_letter_aliases() {
        use crate::input::{XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y};
        let calibration = |id| EvdevCalibration {
            xbox_letters: xbox_letters(id),
            ..Default::default()
        };
        let xbox = calibration([6, 0, 0x5e, 4, 0x12, 0x0b, 0, 0]);
        let usb_360 = calibration([3, 0, 0x5e, 4, 0x8e, 2, 0, 0]);
        let other_bus = calibration([5, 0, 0x5e, 4, 0x8e, 2, 0, 0]);
        let other_product = calibration([3, 0, 0x5e, 4, 0x13, 0x0b, 0, 0]);
        assert!(xbox.to_string().contains("layout=xbox-letters"));
        assert!(usb_360.to_string().contains("layout=xbox-letters"));
        for (code, letter, position) in [
            (0x133u16, XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y),
            (0x134, XINPUT_GAMEPAD_Y, XINPUT_GAMEPAD_X),
        ] {
            let state = EvdevGamepadState {
                buttons: 1 << (code - BTN_SOUTH),
                ..Default::default()
            };
            assert_eq!(xbox.map(&state).buttons, letter);
            assert_eq!(usb_360.map(&state).buttons, letter);
            assert_eq!(other_bus.map(&state).buttons, position);
            assert_eq!(other_product.map(&state).buttons, position);
            assert_eq!(EvdevCalibration::default().map(&state).buttons, position);
            assert_eq!(
                crate::evdev_to_xinput(&state, &Default::default()).buttons,
                position
            );
        }
    }

    #[test]
    fn hat2_triggers_keep_their_own_ranges_and_ignore_duplicate_z_axes() {
        let abs = (1 << ABS_HAT2X) | (1 << ABS_HAT2Y) | (1 << ABS_Z) | (1 << ABS_RZ);
        let (mut tracker, calibration) = snapshot(&[], abs, |code| match code {
            ABS_HAT2Y => Ok((100, AxisRange { min: 0, max: 200 })),
            ABS_HAT2X => Ok((800, AxisRange { min: 0, max: 800 })),
            _ => unreachable!(),
        })
        .unwrap();
        let initial = calibration.map(&tracker.state());
        assert_eq!((initial.left_trigger, initial.right_trigger), (127, 255));
        assert!(calibration.to_string().contains("ABS_HAT2Y=0..=200"));
        for (event_type, code, value) in [
            (EV_ABS, ABS_HAT2X, 200),
            (EV_ABS, ABS_HAT2Y, 0),
            (EV_ABS, ABS_Z, 255),
            (EV_ABS, ABS_RZ, 0),
            (EV_SYN, SYN_REPORT, 0),
        ] {
            tracker.apply(&LinuxInputEvent {
                time_sec: 0,
                time_usec: 0,
                event_type,
                code,
                value,
            });
        }
        let next = calibration.map(&tracker.state());
        assert_eq!((next.left_trigger, next.right_trigger), (0, 63));
    }

    #[test]
    fn absent_axes_are_skipped_and_device_errors_propagate() {
        let (tracker, calibration) = snapshot(&[], 0, |_| unreachable!()).unwrap();
        assert_eq!(tracker.state(), EvdevGamepadState::default());
        assert_eq!(
            calibration.map(&tracker.state()),
            crate::XInputGamepad::default()
        );
        assert!(snapshot(&[], 1, |_| Err(io::ErrorKind::NotConnected.into())).is_err());
    }
}
