//! Input history for one Linux guest controller. The runtime slot lock protects
//! both the current state and its transitions, including reports read by GameInput.
use super::{
    keys::{pressed, KEYS},
    XInputGamepad, MAX_QUEUED_KEYSTROKES_PER_SLOT, XINPUT_KEYSTROKE, XINPUT_KEYSTROKE_KEYDOWN,
    XINPUT_KEYSTROKE_KEYUP, XINPUT_KEYSTROKE_REPEAT,
};
use std::collections::VecDeque;
use std::time::Duration;

// Local repeat policy. XInput specifies the flags but no interval.
const DELAY: Duration = Duration::from_millis(500);
const PERIOD: Duration = Duration::from_millis(100);

#[derive(Debug, Default)]
pub(crate) struct Keystrokes {
    held: u32,
    delivered: u32,
    repeat_at: [Duration; KEYS.len()],
    edges: VecDeque<(Duration, usize)>,
}

impl Keystrokes {
    pub(crate) fn report(&mut self, pad: &XInputGamepad, now: Duration) {
        let new = pressed(pad);
        let changes = (new ^ self.held).count_ones() as usize;
        if self.edges.len() + changes > MAX_QUEUED_KEYSTROKES_PER_SLOT {
            // Reconcile with what the guest actually saw. Dropping just the
            // oldest event could lose a release and leave a key stuck.
            self.edges.clear();
            self.held = self.delivered;
        }
        // Release the previous direction before pressing the next one.
        for mut bits in [self.held & !new, new & !self.held] {
            while bits != 0 {
                let key = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.edges.push_back((now, key));
                self.repeat_at[key] = now + DELAY;
            }
        }
        self.held = new;
    }

    fn repeat(&self, now: Duration) -> Option<usize> {
        if self.held == 0 {
            return None;
        }
        (0..KEYS.len())
            .filter(|&i| self.held & (1 << i) != 0 && self.repeat_at[i] <= now)
            .min_by_key(|&i| self.repeat_at[i])
    }

    pub(crate) fn next_time(&self, now: Duration) -> Option<Duration> {
        self.edges
            .front()
            .map(|edge| edge.0)
            .or_else(|| self.repeat(now).map(|i| self.repeat_at[i]))
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_keystroke
    pub(crate) fn pop(&mut self, user_index: u8, now: Duration) -> Option<XINPUT_KEYSTROKE> {
        let (virtual_key, flags) = if let Some((_, key)) = self.edges.pop_front() {
            self.delivered ^= 1 << key;
            let down = self.delivered & (1 << key) != 0;
            (
                KEYS[key],
                if down {
                    XINPUT_KEYSTROKE_KEYDOWN
                } else {
                    XINPUT_KEYSTROKE_KEYUP
                },
            )
        } else {
            // Coalesce missed repeats. They never displace a real press or release.
            let i = self.repeat(now)?;
            self.repeat_at[i] = now + PERIOD;
            (KEYS[i], XINPUT_KEYSTROKE_KEYDOWN | XINPUT_KEYSTROKE_REPEAT)
        };
        Some(XINPUT_KEYSTROKE {
            virtual_key,
            flags,
            user_index,
            unicode: 0,
            hid_code: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B};

    fn pad(buttons: u16) -> XInputGamepad {
        XInputGamepad {
            buttons,
            ..Default::default()
        }
    }

    #[test]
    fn held_keys_repeat_independently_without_replaying_missed_intervals() {
        let mut keys = Keystrokes::default();
        keys.report(&pad(XINPUT_GAMEPAD_A), Duration::ZERO);
        keys.report(&pad(XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_B), PERIOD);
        keys.report(&pad(XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_B), 2 * PERIOD);
        let mut next = |at| keys.pop(0, at).map(|e| (e.virtual_key, e.flags));
        assert_eq!(next(2 * PERIOD), Some((0x5800, 1)));
        assert_eq!(next(2 * PERIOD), Some((0x5801, 1)));
        assert_eq!(next(DELAY - Duration::from_micros(1)), None);
        assert_eq!(next(DELAY), Some((0x5800, 5)));
        assert_eq!(next(DELAY), None);
        assert_eq!(next(DELAY + PERIOD), Some((0x5800, 5)));
        assert_eq!(next(DELAY + PERIOD), Some((0x5801, 5)));
        let later = Duration::from_secs(30);
        assert_eq!(next(later), Some((0x5800, 5)));
        assert_eq!(next(later), Some((0x5801, 5)));
        assert_eq!(next(later), None);
        keys.report(&pad(0), later);
        assert_eq!(keys.pop(0, later).unwrap().flags, XINPUT_KEYSTROKE_KEYUP);
        assert_eq!(keys.pop(0, later).unwrap().flags, XINPUT_KEYSTROKE_KEYUP);
        assert_eq!(keys.pop(0, later + DELAY), None);
    }

    #[test]
    fn changing_direction_releases_old_key_first_even_when_new_vk_is_lower() {
        let mut keys = Keystrokes::default();
        for x in [i16::MIN, i16::MAX, 0] {
            keys.report(
                &XInputGamepad {
                    thumb_lx: x,
                    ..Default::default()
                },
                Duration::ZERO,
            );
        }
        let mut next = || keys.pop(0, DELAY).map(|e| (e.virtual_key, e.flags));
        assert_eq!(next(), Some((0x5823, 1)));
        assert_eq!(next(), Some((0x5823, 2)));
        assert_eq!(next(), Some((0x5822, 1)));
        assert_eq!(next(), Some((0x5822, 2)));
        assert_eq!(next(), None);
    }

    #[test]
    fn overflow_preserves_the_release_of_an_already_delivered_press() {
        let mut keys = Keystrokes::default();
        keys.report(&pad(XINPUT_GAMEPAD_A), Duration::ZERO);
        assert_eq!(
            keys.pop(0, Duration::ZERO).unwrap().flags,
            XINPUT_KEYSTROKE_KEYDOWN
        );
        keys.report(&pad(0), PERIOD);
        for _ in 0..MAX_QUEUED_KEYSTROKES_PER_SLOT / 2 {
            keys.report(&pad(XINPUT_GAMEPAD_B), PERIOD);
            keys.report(&pad(0), PERIOD);
        }
        let release = keys.pop(0, PERIOD).unwrap();
        assert_eq!(
            (release.virtual_key, release.flags),
            (0x5800, XINPUT_KEYSTROKE_KEYUP)
        );
        assert_eq!(keys.pop(0, PERIOD), None);
    }
}
