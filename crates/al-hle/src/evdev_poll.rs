//! Non-blocking, report-oriented Linux gamepad input for GameInput and diagnostics.

use crate::evdev::{EvdevGamepadTracker, LinuxInputEvent, EV_SYN, SYN_DROPPED, SYN_REPORT};
use crate::{discover_gamepads, EvdevCalibration, EvdevReader, XInputGamepad};
use al_core::AlError;
use std::path::Path;

/// Maximum raw evdev events processed in a single poll batch before forcing a snapshot resync.
pub const MAX_EVDEV_POLL_BATCH_EVENTS: usize = 4_096;
/// Maximum discovered evdev device nodes examined per hotplug scan.
#[cfg(any(target_os = "linux", test))]
const MAX_EVDEV_DISCOVERED_DEVICES: usize = 64;

#[derive(Debug)]
struct Reports {
    tracker: EvdevGamepadTracker,
    calibration: EvdevCalibration,
    dropped: bool,
    has_input: bool,
}

impl Reports {
    // Spec: https://www.kernel.org/doc/html/latest/input/event-codes.html#ev-syn
    fn consume(
        &mut self,
        events: &[LinuxInputEvent],
        snapshot: impl FnOnce() -> Result<(EvdevGamepadTracker, EvdevCalibration), AlError>,
        mut on_report: impl FnMut(XInputGamepad),
    ) -> Result<usize, AlError> {
        let truncated = events.len() > MAX_EVDEV_POLL_BATCH_EVENTS;
        let batch = &events[..events.len().min(MAX_EVDEV_POLL_BATCH_EVENTS)];
        let mut resynced = false;
        for event in batch {
            if self.dropped {
                if (event.event_type, event.code) != (EV_SYN, SYN_REPORT) {
                    continue;
                }
                (self.tracker, self.calibration) = snapshot()?;
                self.dropped = false;
                on_report(self.calibration.map(&self.tracker.state()));
                // The snapshot is newer than the whole batch, including events after this sync.
                resynced = true;
                break;
            }
            if (event.event_type, event.code) == (EV_SYN, SYN_DROPPED) {
                self.dropped = true;
                self.has_input = false;
            } else {
                // FF status notifications can end in SYN_REPORT and span reads.
                // Only publish frames containing actual controller input.
                self.has_input |= matches!(
                    event.event_type,
                    crate::evdev::EV_KEY | crate::evdev::EV_ABS
                );
                if self.tracker.apply(event) && std::mem::take(&mut self.has_input) {
                    on_report(self.calibration.map(&self.tracker.state()));
                }
            }
        }
        if truncated && !resynced {
            self.dropped = true;
            self.has_input = false;
        }
        Ok(batch.len())
    }
}

/// Cross-platform report accumulator wrapping the evdev `SYN_REPORT` / `SYN_DROPPED`
/// state machine so callers and tests can drive calibrated reports without `/dev/input`.
#[derive(Debug)]
pub struct EvdevReportAccumulator {
    reports: Reports,
}

impl EvdevReportAccumulator {
    #[must_use]
    pub fn new(tracker: EvdevGamepadTracker, calibration: EvdevCalibration) -> Self {
        Self {
            reports: Reports {
                tracker,
                calibration,
                dropped: false,
                has_input: false,
            },
        }
    }

    pub fn consume(
        &mut self,
        events: &[LinuxInputEvent],
        snapshot: impl FnOnce() -> Result<(EvdevGamepadTracker, EvdevCalibration), AlError>,
        on_report: impl FnMut(XInputGamepad),
    ) -> Result<usize, AlError> {
        self.reports.consume(events, snapshot, on_report)
    }

    #[must_use]
    pub fn state(&self) -> XInputGamepad {
        self.reports.calibration.map(&self.reports.tracker.state())
    }

    #[must_use]
    pub fn calibration(&self) -> &EvdevCalibration {
        &self.reports.calibration
    }

    #[must_use]
    pub const fn is_dropped(&self) -> bool {
        self.reports.dropped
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
        Self::from_reader(EvdevReader::open(node)?)
    }

    fn from_reader(reader: EvdevReader) -> Result<Self, AlError> {
        let (tracker, calibration) = reader.gamepad_snapshot()?;
        Ok(Self {
            reader,
            reports: Reports {
                tracker,
                calibration,
                dropped: false,
                has_input: false,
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

    #[cfg(target_os = "linux")]
    use crate::{evdev_device::RumbleDevice, evdev_output::Motor, XInputVibration};
    #[cfg(target_os = "linux")]
    use std::sync::mpsc::Sender;

    enum Source {
        ReadOnly,
        #[cfg(target_os = "linux")]
        Simulated(Sender<XInputVibration>),
        #[cfg(target_os = "linux")]
        Writable(RumbleDevice, String),
        #[cfg(target_os = "linux")]
        InputOnly(String),
    }

    #[cfg(target_os = "linux")]
    impl Source {
        // Only construct an unarmed handle here. No device I/O under the slot lock.
        fn motor(&self) -> Option<Box<dyn Motor>> {
            match self {
                Self::ReadOnly | Self::InputOnly(_) => None,
                Self::Writable(device, _) => Some(Box::new(device.fresh_owner())),
                Self::Simulated(tx) => Some(Box::new(SimulatedMotor(
                    tx.clone(),
                    XInputVibration::default(),
                ))),
            }
        }
    }

    #[cfg(target_os = "linux")]
    impl Motor for RumbleDevice {
        fn upload(&mut self, left: u16, right: u16, ms: u16) -> std::io::Result<()> {
            self.upload(left, right, ms)
        }
        fn start(&mut self) -> std::io::Result<()> {
            self.start()
        }
        fn stop(&mut self) -> std::io::Result<()> {
            self.stop()
        }
        fn release(&mut self) -> std::io::Result<()> {
            self.release()
        }
    }

    #[cfg(target_os = "linux")]
    struct SimulatedMotor(Sender<XInputVibration>, XInputVibration);

    #[cfg(target_os = "linux")]
    impl Motor for SimulatedMotor {
        fn upload(&mut self, left: u16, right: u16, _: u16) -> std::io::Result<()> {
            self.1 = XInputVibration {
                left_motor_speed: left,
                right_motor_speed: right,
            };
            Ok(())
        }
        fn start(&mut self) -> std::io::Result<()> {
            self.0
                .send(self.1)
                .map_err(|_| std::io::ErrorKind::BrokenPipe.into())
        }
        fn stop(&mut self) -> std::io::Result<()> {
            self.0
                .send(XInputVibration::default())
                .map_err(|_| std::io::ErrorKind::BrokenPipe.into())
        }
        fn release(&mut self) -> std::io::Result<()> {
            self.stop()
        }
    }

    struct Binding<D> {
        device: D,
        owner: Owner,
    }

    struct Owner {
        event_number: u32,
        packet: u32,
        #[cfg(target_os = "linux")]
        source: Source,
        #[cfg(target_os = "linux")]
        generation: Option<u64>,
    }

    impl Owner {
        fn publish(&mut self, input: &InputRuntime, index: usize, state: XInputGamepad) {
            #[cfg(target_os = "linux")]
            {
                let previous = self.generation;
                self.packet =
                    input.publish_evdev(index, state, &mut self.generation, || self.source.motor());
                if let Some(generation) = self.generation.filter(|_| previous != self.generation) {
                    let detail = match &self.source {
                        Source::InputOnly(reason) => reason.as_str(),
                        Source::Writable(_, identity) if input.trace_rumble => identity.as_str(),
                        Source::Simulated(_) if input.trace_rumble => "simulated motor",
                        Source::ReadOnly if input.trace_rumble => "input only",
                        _ => return,
                    };
                    input.rumble_diagnostic(format_args!(
                        "evdev /dev/input/event{}: bound slot={index} generation={generation} {detail}",
                        self.event_number
                    ));
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                if index >= XINPUT_MAX_SLOTS {
                    return;
                }
                let index = index as u32;
                if !input.is_connected(index) {
                    input.set_connected(index, true);
                }
                if let Ok(packet) = input.push_input(index, state) {
                    self.packet = packet;
                }
            }
        }
    }

    pub(crate) struct EvdevPoller<D = Option<EvdevGamepad>> {
        slots: [Option<Binding<D>>; XINPUT_MAX_SLOTS],
        next_scan: Option<Instant>,
        #[cfg(target_os = "linux")]
        failures: std::collections::BTreeMap<u32, String>,
        #[cfg(target_os = "linux")]
        simulation: Option<(XInputGamepad, Option<Sender<XInputVibration>>)>,
        pub(crate) discover: fn() -> Vec<EvdevDeviceInfo>,
    }

    impl<D> Default for EvdevPoller<D> {
        fn default() -> Self {
            Self {
                slots: Default::default(),
                next_scan: None,
                #[cfg(target_os = "linux")]
                failures: Default::default(),
                #[cfg(target_os = "linux")]
                simulation: None,
                discover: discover_gamepads,
            }
        }
    }

    #[cfg(target_os = "linux")]
    impl EvdevPoller {
        pub(crate) fn simulate(
            &mut self,
            state: XInputGamepad,
            output: Option<Sender<XInputVibration>>,
        ) {
            self.simulation = Some((state, output));
            self.discover = || {
                vec![EvdevDeviceInfo {
                    event_number: 0,
                    name: "simulated".into(),
                    node: Default::default(),
                }]
            };
        }

        pub(crate) fn detach_all(&mut self, input: &InputRuntime) {
            for (index, slot) in self.slots.iter_mut().enumerate() {
                if let Some(binding) = slot.take() {
                    input.set_connected_if_packet(index as u32, false, Some(binding.owner.packet));
                }
            }
        }

        pub(crate) fn poll_into(&mut self, input: &InputRuntime, guest_output: bool) {
            if input.output_closed() {
                return;
            }
            let simulation = self.simulation.clone();
            self.refresh(
                input,
                Instant::now(),
                |node| {
                    if let Some((state, tx)) = &simulation {
                        return Ok((
                            None,
                            *state,
                            tx.clone().map_or(Source::ReadOnly, Source::Simulated),
                        ));
                    }
                    if !guest_output {
                        let pad = EvdevGamepad::open_discovered(node)
                            .map_err(|e| format!("open failed: {e}"))?;
                        let state = pad.state();
                        return Ok((Some(pad), state, Source::ReadOnly));
                    }
                    let (reader, output) =
                        EvdevReader::open_runtime(node).map_err(|e| format!("open failed: {e}"))?;
                    let pad = EvdevGamepad::from_reader(reader)
                        .map_err(|e| format!("snapshot failed: {e}"))?;
                    let state = pad.state();
                    let source = match output {
                        Ok(device) => {
                            // Cache the opened identity for subsequent takeovers of this same file.
                            let identity = if input.trace_rumble {
                                device
                                    .identity()
                                    .unwrap_or_else(|e| format!("identity failed: {e}"))
                            } else {
                                String::new()
                            };
                            Source::Writable(device, identity)
                        }
                        Err(reason) => Source::InputOnly(format!("input only ({reason})")),
                    };
                    Ok((Some(pad), state, source))
                },
                |pad, report| match pad {
                    Some(pad) => pad.poll(report),
                    None => Ok(0),
                },
            );
        }
    }

    impl<D> EvdevPoller<D> {
        fn refresh(
            &mut self,
            input: &InputRuntime,
            now: Instant,
            mut open: impl FnMut(&Path) -> Result<(D, XInputGamepad, Source), String>,
            mut poll: impl FnMut(&mut D, &mut dyn FnMut(XInputGamepad)) -> Result<usize, AlError>,
        ) {
            for (index, slot) in self.slots.iter_mut().enumerate() {
                let Some(binding) = slot else { continue };
                let result = poll(&mut binding.device, &mut |state| {
                    binding.owner.publish(input, index, state);
                });
                if result.is_err() {
                    input.set_connected_if_packet(index as u32, false, Some(binding.owner.packet));
                    *slot = None;
                }
            }

            // Preserve slot assignments across hotplug and transient sysfs failures.
            if self.next_scan.is_some_and(|deadline| now < deadline)
                || self.slots.iter().all(Option::is_some)
            {
                return;
            }
            self.next_scan = now.checked_add(Duration::from_secs(1));
            // Only keep failures from the most recent scan. Disappearing nodes and
            // successful binds reset suppression, even if an event number is reused.
            #[cfg(target_os = "linux")]
            let previous = std::mem::take(&mut self.failures);
            for info in (self.discover)()
                .into_iter()
                .take(MAX_EVDEV_DISCOVERED_DEVICES)
            {
                let Some(index) = self.slots.iter().position(Option::is_none) else {
                    break;
                };
                if self
                    .slots
                    .iter()
                    .flatten()
                    .any(|b| b.owner.event_number == info.event_number)
                {
                    continue;
                }
                let (device, state, source) = match open(&info.node) {
                    Ok(opened) => opened,
                    Err(reason) => {
                        #[cfg(target_os = "linux")]
                        if input.trace_rumble {
                            if previous.get(&info.event_number) != Some(&reason) {
                                input.rumble_diagnostic(format_args!(
                                    "evdev {}: {reason}",
                                    info.node.display()
                                ));
                            }
                            if self.failures.len() < MAX_EVDEV_DISCOVERED_DEVICES {
                                self.failures.insert(info.event_number, reason);
                            }
                        }
                        #[cfg(not(target_os = "linux"))]
                        let _ = reason;
                        continue;
                    }
                };
                #[cfg(not(target_os = "linux"))]
                let _ = source;
                let mut binding = Binding {
                    device,
                    owner: Owner {
                        event_number: info.event_number,
                        packet: 0,
                        #[cfg(target_os = "linux")]
                        source,
                        #[cfg(target_os = "linux")]
                        generation: None,
                    },
                };
                binding.owner.publish(input, index, state);
                self.slots[index] = Some(binding);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn trace_suppresses_repeated_failures_and_tracks_virtual_and_reclaimed_slots() {
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "evdev-poll",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let mut input = InputRuntime::new();
        let (tx, rx) = std::sync::mpsc::sync_channel(16);
        input.trace_rumble = true;
        input.test_diagnostics = Some(tx);
        let mut poller = EvdevPoller::<()> {
            discover: || {
                vec![EvdevDeviceInfo {
                    event_number: 7,
                    name: String::new(),
                    node: "/dev/input/event7".into(),
                }]
            },
            ..Default::default()
        };
        let now = Instant::now();
        let pad = XInputGamepad::default();
        let scan = |poller: &mut EvdevPoller<()>, second, failure: Option<&str>| {
            poller.refresh(
                &input,
                now + Duration::from_secs(second),
                |_| match failure {
                    Some(reason) => Err(reason.into()),
                    None => Ok(((), pad, Source::ReadOnly)),
                },
                |_, emit| {
                    emit(pad);
                    Ok(1)
                },
            );
        };
        let set = |value| input.xinput_set_state(0, value, 0, &rec).unwrap();
        let line = || rx.try_recv().unwrap();
        let denied = "open failed: permission denied";
        scan(&mut poller, 0, Some(denied));
        assert_eq!(
            line(),
            "evdev /dev/input/event7: open failed: permission denied"
        );
        scan(&mut poller, 1, Some(denied));
        set(0);
        assert!(rx.try_recv().is_err());
        set(42);
        set(43);
        set(0);
        set(44);
        assert_eq!(line(), "evdev slot=0: virtual slot, no physical output");
        assert!(rx.try_recv().is_err());
        scan(&mut poller, 2, Some("snapshot failed: gone"));
        assert!(line().contains("snapshot failed: gone"));
        let discover = poller.discover;
        poller.discover = Vec::new;
        scan(&mut poller, 3, None);
        assert!(poller.failures.is_empty());
        poller.discover = discover;
        scan(&mut poller, 4, Some("snapshot failed: gone"));
        assert!(line().contains("snapshot failed: gone"));
        scan(&mut poller, 5, None);
        assert!(poller.failures.is_empty());
        assert!(line().contains("event7: bound slot=0 generation=1"));
        scan(&mut poller, 6, None);
        assert!(rx.try_recv().is_err());
        input.push_input(0, pad).unwrap();
        set(45);
        assert!(line().contains("virtual slot"));
        scan(&mut poller, 7, None);
        assert!(line().contains("event7: bound slot=0 generation=2"));
        assert!(rx.try_recv().is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn isolated_motors_rebind_after_synthetic_takeover_and_event_reuse() {
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use std::sync::mpsc::channel;
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "evdev-poll",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let input = InputRuntime::new();
        let now = Instant::now();
        let pad = XInputGamepad::default();
        let off = XInputVibration::default();
        let set = |index, left| input.xinput_set_state(index, left, 0, &rec).unwrap();
        let mut poller = EvdevPoller::<usize> {
            discover: || {
                (0..2)
                    .map(|event_number| EvdevDeviceInfo {
                        event_number,
                        name: "same name".into(),
                        node: event_number.to_string().into(),
                    })
                    .collect()
            },
            ..Default::default()
        };
        let (a, first) = channel();
        let (b, second) = channel();
        let (c, replacement) = channel();
        let recv =
            |rx: &std::sync::mpsc::Receiver<_>| rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // A virtual request cannot be inherited by a physical slot.
        set(0, 7);
        poller.refresh(
            &input,
            now,
            |node| {
                let id = node.to_str().unwrap().parse().unwrap();
                let tx = if id == 0 { &a } else { &b };
                Ok((id, pad, Source::Simulated(tx.clone())))
            },
            |_, _| unreachable!(),
        );
        input.flush_output();
        assert_eq!(input.current_vibration(0), Ok(off));
        let requested = set(1, 1234);
        assert_eq!(recv(&second), requested);
        assert!(first.try_recv().is_err());
        let report = |_: &mut usize, emit: &mut dyn FnMut(XInputGamepad)| {
            emit(pad);
            Ok(1)
        };
        poller.refresh(&input, now, |_| unreachable!(), report);
        assert_eq!(input.current_vibration(1), Ok(requested));

        let stale = input.evdev_generation(1);
        input.push_input(1, pad).unwrap();
        assert_eq!(
            input.set_for_generation(1, stale, 55, 66, &rec),
            Err(crate::input::ERROR_DEVICE_NOT_CONNECTED)
        );
        assert_eq!(recv(&second), off);
        set(1, 88);
        poller.refresh(&input, now, |_| unreachable!(), report);
        input.flush_output();
        assert_eq!(input.current_vibration(1), Ok(off));
        assert!(second.try_recv().is_err());
        assert_eq!(
            input.set_for_generation(1, stale, 55, 66, &rec),
            Err(crate::input::ERROR_DEVICE_NOT_CONNECTED)
        );
        let reclaimed = input.evdev_generation(1);
        assert_ne!(stale, reclaimed);
        let next = set(1, 99);
        assert_eq!(recv(&second), next);

        // Replace event1 in one refresh while the other pad is still present.
        poller.refresh(
            &input,
            now + Duration::from_secs(1),
            |node| {
                assert_eq!(node, Path::new("1"));
                Ok((1, pad, Source::Simulated(c.clone())))
            },
            |id, _| {
                if *id == 1 {
                    Err(AlError::invalid_input("test", "unplugged"))
                } else {
                    Ok(0)
                }
            },
        );
        input.flush_output();
        assert_eq!(recv(&second), off);
        assert_eq!(input.current_vibration(1), Ok(off));
        assert_eq!(
            input.set_for_generation(1, reclaimed, 55, 66, &rec),
            Err(crate::input::ERROR_DEVICE_NOT_CONNECTED)
        );
        assert!(replacement.try_recv().is_err());
        let new = set(1, 42);
        assert_eq!(recv(&replacement), new);
        input.set_connected(1, false);
        assert_eq!(recv(&replacement), off);
        assert!(first.try_recv().is_err());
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
            (id != 0)
                .then_some((id, pad(id), Source::ReadOnly))
                .ok_or_else(|| "open failed".into())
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

#[cfg(target_os = "linux")]
#[test]
fn xinput_keystrokes_keep_short_taps_and_reconcile_dropped_reports() {
    use crate::evdev::{BTN_EAST, BTN_SOUTH, EV_KEY};
    use crate::win64_os_ext::xinput_ext::ERROR_EMPTY;
    let input = crate::InputRuntime::new();
    let mut reports = Reports {
        tracker: EvdevGamepadTracker::new(),
        calibration: EvdevCalibration::default(),
        dropped: false,
        has_input: false,
    };
    let event = |event_type, code, value| LinuxInputEvent {
        time_sec: 0,
        time_usec: 0,
        event_type,
        code,
        value,
    };
    let sync = event(EV_SYN, SYN_REPORT, 0);
    let a = event(EV_KEY, BTN_SOUTH, 1);
    let b = event(EV_KEY, BTN_EAST, 1);
    let mut owner = None;
    let mut publish = |pad| {
        input.publish_evdev(0, pad, &mut owner, || None);
    };
    let next = || {
        input
            .xinput_get_keystroke(0)
            .map(|k| (k.virtual_key, k.flags))
    };
    reports
        .consume(&[a], || unreachable!(), &mut publish)
        .unwrap();
    assert_eq!(next(), Err(ERROR_EMPTY));
    reports
        .consume(
            &[
                sync,
                event(EV_KEY, BTN_SOUTH, 2),
                sync,
                event(EV_KEY, BTN_SOUTH, 0),
                sync,
                b,
                sync,
                event(EV_SYN, SYN_DROPPED, 0),
                sync,
                a,
                sync,
            ],
            || Ok((EvdevGamepadTracker::new(), EvdevCalibration::default())),
            publish,
        )
        .unwrap();
    assert_eq!(next(), Ok((0x5800, 1)));
    assert_eq!(next(), Ok((0x5800, 2)));
    assert_eq!(next(), Ok((0x5801, 1)));
    assert_eq!(next(), Ok((0x5801, 2)));
    assert_eq!(next(), Err(ERROR_EMPTY));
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
    // Spec: https://github.com/torvalds/linux/blob/master/include/uapi/linux/input-event-codes.h
    let status = event(0x17, 0); // EV_FF_STATUS
    let a = event(EV_KEY, BTN_SOUTH);
    let b = event(EV_KEY, BTN_EAST);
    let mut reports = Reports {
        tracker: EvdevGamepadTracker::new(),
        calibration: EvdevCalibration::default(),
        dropped: false,
        has_input: false,
    };
    reports
        .consume(&[status], || unreachable!(), |_| panic!("FF status"))
        .unwrap();
    reports
        .consume(
            &[sync, status, sync],
            || unreachable!(),
            |_| panic!("FF-only report"),
        )
        .unwrap();
    let mut buttons = vec![];
    let mut emit = |state: XInputGamepad| buttons.push(state.buttons);
    assert_eq!(
        reports.consume(&[a], || unreachable!(), &mut emit).unwrap(),
        1
    );
    reports
        .consume(
            &[status, sync, b, event(EV_SYN, SYN_DROPPED)],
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
