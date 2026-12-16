//! Non-blocking, report-oriented Linux gamepad input for GameInput and diagnostics.

use crate::evdev::{EvdevGamepadTracker, LinuxInputEvent, EV_SYN, SYN_DROPPED, SYN_REPORT};
use crate::{discover_gamepads, EvdevCalibration, EvdevReader, XInputGamepad};
use al_core::AlError;
use std::path::Path;

#[derive(Debug)]
struct Reports {
    tracker: EvdevGamepadTracker,
    calibration: EvdevCalibration,
    dropped: bool,
}

impl Reports {
    // Spec: https://www.kernel.org/doc/html/latest/input/event-codes.html#ev-syn
    fn consume(
        &mut self,
        events: &[LinuxInputEvent],
        snapshot: impl FnOnce() -> Result<(EvdevGamepadTracker, EvdevCalibration), AlError>,
        mut on_report: impl FnMut(XInputGamepad),
    ) -> Result<usize, AlError> {
        for event in events {
            if self.dropped {
                if (event.event_type, event.code) != (EV_SYN, SYN_REPORT) {
                    continue;
                }
                (self.tracker, self.calibration) = snapshot()?;
                self.dropped = false;
                on_report(self.calibration.map(&self.tracker.state()));
                // The snapshot is newer than the whole batch, including events after this sync.
                break;
            }
            if (event.event_type, event.code) == (EV_SYN, SYN_DROPPED) {
                self.dropped = true;
            } else if self.tracker.apply(event) {
                on_report(self.calibration.map(&self.tracker.state()));
            }
        }
        Ok(events.len())
    }
}

/// A calibrated evdev gamepad with an initial snapshot and complete live reports.
#[derive(Debug)]
pub struct EvdevGamepad {
    reader: EvdevReader,
    reports: Reports,
}

impl EvdevGamepad {
    /// Accept only a gamepad node listed by [`discover_gamepads`].
    pub fn open(node: &Path) -> Result<Self, AlError> {
        if !discover_gamepads().iter().any(|info| info.node == node) {
            return Err(AlError::invalid_input(
                "hle::evdev_poll",
                "not a discovered gamepad",
            ));
        }
        Self::open_discovered(node)
    }

    fn open_discovered(node: &Path) -> Result<Self, AlError> {
        let reader = EvdevReader::open(node)?;
        let (tracker, calibration) = reader.gamepad_snapshot()?;
        Ok(Self {
            reader,
            reports: Reports {
                tracker,
                calibration,
                dropped: false,
            },
        })
    }

    #[must_use]
    pub fn calibration(&self) -> &EvdevCalibration {
        &self.reports.calibration
    }

    /// The initial snapshot or latest complete report.
    #[must_use]
    pub fn state(&self) -> XInputGamepad {
        self.calibration().map(&self.reports.tracker.state())
    }

    /// Emit complete reports, returning the raw event count including any discarded
    /// after a queue overrun. A fresh snapshot supersedes the rest of that batch.
    pub fn poll(&mut self, on_report: impl FnMut(XInputGamepad)) -> Result<usize, AlError> {
        let events = self.reader.poll()?;
        self.reports
            .consume(&events, || self.reader.gamepad_snapshot(), on_report)
    }
}

#[cfg(target_os = "linux")]
pub(crate) use live::EvdevPoller;

#[cfg(any(target_os = "linux", test))]
mod live {
    use super::*;
    use crate::{EvdevDeviceInfo, InputRuntime, XINPUT_MAX_SLOTS};
    use std::time::{Duration, Instant};

    struct Binding<D> {
        event_number: u32,
        device: D,
        packet: u32,
    }

    pub(crate) struct EvdevPoller<D = EvdevGamepad> {
        slots: [Option<Binding<D>>; XINPUT_MAX_SLOTS],
        next_scan: Option<Instant>,
        pub(crate) discover: fn() -> Vec<EvdevDeviceInfo>,
    }

    impl<D> Default for EvdevPoller<D> {
        fn default() -> Self {
            Self {
                slots: Default::default(),
                next_scan: None,
                discover: discover_gamepads,
            }
        }
    }

    #[cfg(target_os = "linux")]
    impl EvdevPoller {
        pub(crate) fn poll_into(&mut self, input: &InputRuntime) {
            self.refresh(
                input,
                Instant::now(),
                |node| {
                    let pad = EvdevGamepad::open_discovered(node).ok()?;
                    let state = pad.state();
                    Some((pad, state))
                },
                |pad, report| pad.poll(report),
            );
        }
    }

    impl<D> EvdevPoller<D> {
        fn refresh(
            &mut self,
            input: &InputRuntime,
            now: Instant,
            mut open: impl FnMut(&Path) -> Option<(D, XInputGamepad)>,
            mut poll: impl FnMut(&mut D, &mut dyn FnMut(XInputGamepad)) -> Result<usize, AlError>,
        ) {
            let publish = |slot, state| {
                input.push_input(slot, state).or_else(|_| {
                    input.set_connected(slot, true);
                    input.push_input(slot, state)
                })
            };
            for (index, slot) in self.slots.iter_mut().enumerate() {
                let Some(binding) = slot else { continue };
                let index = index as u32;
                let result = poll(&mut binding.device, &mut |state| {
                    if let Ok(packet) = publish(index, state) {
                        binding.packet = packet;
                    }
                });
                if result.is_err() {
                    input.set_connected_if_packet(index, false, Some(binding.packet));
                    *slot = None;
                }
            }

            // Preserve slot assignments across hotplug and transient sysfs failures.
            if self.next_scan.is_some_and(|deadline| now < deadline)
                || self.slots.iter().all(Option::is_some)
            {
                return;
            }
            self.next_scan = Some(now + Duration::from_secs(1));
            for info in (self.discover)() {
                let Some(index) = self.slots.iter().position(Option::is_none) else {
                    break;
                };
                if self
                    .slots
                    .iter()
                    .flatten()
                    .any(|b| b.event_number == info.event_number)
                {
                    continue;
                }
                let Some((device, state)) = open(&info.node) else {
                    continue;
                };
                if let Ok(packet) = publish(index as u32, state) {
                    self.slots[index] = Some(Binding {
                        event_number: info.event_number,
                        device,
                        packet,
                    });
                }
            }
        }
    }

    #[test]
    fn stable_slots_retry_and_disconnect_only_own_packets() {
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "evdev-poll",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let input = InputRuntime::new();
        let state = |slot| input.xinput_get_state(slot, &recorder).unwrap();
        let pad = |buttons| XInputGamepad {
            buttons,
            ..Default::default()
        };
        fn discover() -> Vec<EvdevDeviceInfo> {
            (0..6)
                .map(|event_number| EvdevDeviceInfo {
                    event_number,
                    name: String::new(),
                    node: event_number.to_string().into(),
                })
                .collect()
        }
        let open = |node: &Path| {
            let id = node.to_str().unwrap().parse::<u16>().unwrap();
            (id != 0).then_some((id, pad(id)))
        };
        let mut poller = EvdevPoller::<u16>::default();
        let now = Instant::now();
        input.push_input(0, pad(42)).unwrap();
        poller.discover = Vec::new;
        poller.refresh(&input, now, open, |_, _| unreachable!());
        assert_eq!(state(0).gamepad, pad(42));
        poller.discover = || panic!("scan throttled");
        poller.refresh(&input, now, open, |_, _| unreachable!());
        let next = now + Duration::from_secs(1);
        poller.discover = discover;
        poller.refresh(&input, next, open, |_, _| unreachable!());
        assert_eq!(state(0).gamepad, pad(1));
        assert_eq!(state(3).gamepad, pad(4));
        let idle = state(2);
        input.push_input(3, pad(43)).unwrap();
        input.set_connected(1, false); // The next physical report should reclaim this slot.
        poller.refresh(&input, next, open, |id, report| match id {
            1 | 4 => Err(AlError::invalid_input("test", "unplugged")),
            2 => {
                report(pad(22));
                Ok(2)
            }
            _ => Ok(0),
        });
        assert!(!input.is_connected(0));
        assert_eq!(state(1).gamepad, pad(22));
        assert_eq!(state(2), idle);
        assert_eq!(state(3).gamepad, pad(43));
        poller.discover = || discover().into_iter().skip(2).collect();
        poller.refresh(&input, next + Duration::from_secs(1), open, |_, _| Ok(0));
        assert_eq!(state(0).gamepad, pad(4));
        assert_eq!(state(1).gamepad, pad(22));
        assert_eq!(state(2), idle);
        assert_eq!(state(3).gamepad, pad(5));
    }
}

#[test]
fn split_and_dropped_reports_wait_for_sync_then_replace_pending_state() {
    use crate::evdev::{BTN_EAST, BTN_SOUTH, EV_KEY};
    use crate::{XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B};
    let event = |event_type, code| LinuxInputEvent {
        time_sec: 0,
        time_usec: 0,
        event_type,
        code,
        value: 1,
    };
    let sync = event(EV_SYN, SYN_REPORT);
    let a = event(EV_KEY, BTN_SOUTH);
    let b = event(EV_KEY, BTN_EAST);
    let mut reports = Reports {
        tracker: EvdevGamepadTracker::new(),
        calibration: EvdevCalibration::default(),
        dropped: false,
    };
    let mut buttons = vec![];
    let mut emit = |state: XInputGamepad| buttons.push(state.buttons);
    assert_eq!(
        reports.consume(&[a], || unreachable!(), &mut emit).unwrap(),
        1
    );
    reports
        .consume(
            &[sync, b, event(EV_SYN, SYN_DROPPED)],
            || unreachable!(),
            &mut emit,
        )
        .unwrap();
    let stale = [a, sync, a, sync];
    let count = reports
        .consume(
            &stale,
            || Ok((EvdevGamepadTracker::new(), EvdevCalibration::default())),
            &mut emit,
        )
        .unwrap();
    assert_eq!(count, stale.len());
    reports.consume(&[], || unreachable!(), &mut emit).unwrap();
    assert_eq!(buttons, [XINPUT_GAMEPAD_A, 0]);
    assert!(!reports.tracker.state().is_pressed(BTN_SOUTH));

    let mut emit = |state: XInputGamepad| buttons.push(state.buttons);
    reports
        .consume(&[b, sync], || unreachable!(), &mut emit)
        .unwrap();
    assert!(reports
        .consume(
            &[event(EV_SYN, SYN_DROPPED), sync, a, sync],
            || Err(AlError::invalid_input("test", "snapshot failed")),
            &mut emit,
        )
        .is_err());
    assert!(reports.dropped);
    assert_eq!(buttons, [XINPUT_GAMEPAD_A, 0, XINPUT_GAMEPAD_B]);
}
