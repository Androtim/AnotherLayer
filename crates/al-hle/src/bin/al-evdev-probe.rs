//! Linux gamepad input smoke probe (`al-evdev-probe`).
//!
//! Runs a hardware-free self-test of the whole evdev path (byte stream -> framing ->
//! state tracker -> XInput mapping -> `InputRuntime`). Gamepad mode lists devices in
//! `/sys/class/input`. With `--live <seconds>` it also opens the first gamepad (or `--device
//! <path>`) and reports what it read. Live runs require read access to that node.

#[path = "al-evdev-probe/keyboard.rs"]
mod keyboard;
#[path = "al-evdev-probe/rumble.rs"]
mod rumble;

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::{
    discover_gamepads, evdev_to_xinput, EvdevAxisRanges, EvdevGamepad, EvdevGamepadTracker,
    EvdevStreamDecoder, InputRuntime, XInputGamepad, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_DPAD_LEFT,
};
use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const MAX_LIVE_SECONDS: u64 = 86_400;

const USAGE: &str = "Usage: al-evdev-probe [--live <seconds> [--device /dev/input/eventN]]
       al-evdev-probe --keyboard --device /dev/input/eventN --live <seconds>
       al-evdev-probe --rumble --device /dev/input/eventN
       al-evdev-probe -h | --help

Run the portable synthetic self-test and list gamepads with no arguments.
Live gamepads require little-endian 64-bit x86_64 or aarch64 Linux.
Use --live with positive whole seconds to test the first or specified gamepad.
Example: ./al-evdev-probe --live 10
Exit status: 0 success (including idle), 1 test or device failure, 2 usage error.

Rumble requires read/write access and interactive confirmation in a terminal.
It pulses left, right and both at 25% for 250 ms each. Cancellation returns 1.

Keyboard mode reads system-wide input from one explicit device, even without focus.
Start with controls released. Only arrows, Space, Escape and Enter map to buttons.
Avoid sensitive input during the test. See docs/evdev.md for details.";

#[derive(Debug)]
enum Options {
    Help,
    Rumble {
        node: PathBuf,
    },
    Gamepad {
        live_seconds: Option<u64>,
        device: Option<PathBuf>,
    },
    Keyboard {
        seconds: u64,
        node: PathBuf,
    },
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<Options, String> {
    let mut args = args.into_iter().map(|arg| {
        arg.into_string()
            .map_err(|_| "arguments must be valid UTF-8")
    });
    let (mut live_seconds, mut device, mut keyboard) = (None, None, false);
    let mut rumble = false;
    while let Some(arg) = args.next() {
        match arg?.as_str() {
            "-h" | "--help" => {
                if rumble
                    || keyboard
                    || live_seconds.is_some()
                    || device.is_some()
                    || args.next().is_some()
                {
                    return Err("use --help on its own".into());
                }
                return Ok(Options::Help);
            }
            "--rumble" if rumble => return Err("duplicate --rumble".into()),
            "--rumble" => rumble = true,
            "--keyboard" if keyboard => return Err("duplicate --keyboard".into()),
            "--keyboard" => keyboard = true,
            "--live" if live_seconds.is_some() => return Err("duplicate --live".into()),
            "--live" => {
                let v = args.next().ok_or("--live requires a number of seconds")??;
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err("--live expects whole seconds".into());
                }
                let seconds: u64 = v.parse().map_err(|_| "--live expects whole seconds")?;
                if seconds == 0
                    || seconds > MAX_LIVE_SECONDS
                    || Instant::now()
                        .checked_add(Duration::from_secs(seconds))
                        .is_none()
                {
                    return Err("--live requires a positive, representable duration".into());
                }
                live_seconds = Some(seconds);
            }
            "--device" if device.is_some() => return Err("duplicate --device".into()),
            "--device" => {
                let path = args.next().ok_or("--device requires a path")??;
                if path.trim().is_empty()
                    || path.starts_with('-')
                    || path.chars().any(char::is_control)
                {
                    return Err("--device requires a path like /dev/input/eventN".into());
                }
                device = Some(PathBuf::from(path));
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if rumble {
        if keyboard || live_seconds.is_some() {
            return Err("--rumble cannot be combined with --keyboard or --live".into());
        }
        let node = device
            .filter(|path| {
                path.to_str()
                    .and_then(|s| s.strip_prefix("/dev/input/event"))
                    .is_some_and(|n| n.parse::<u32>().is_ok_and(|v| v.to_string() == n))
            })
            .ok_or("--rumble requires --device /dev/input/eventN with a numeric event number")?;
        return Ok(Options::Rumble { node });
    }
    match (keyboard, live_seconds, device) {
        (true, Some(seconds), Some(node)) => Ok(Options::Keyboard { seconds, node }),
        (true, _, _) => Err("--keyboard requires both --device and --live".into()),
        (false, None, Some(_)) => Err("--device requires --live <seconds> or --rumble".into()),
        (false, live_seconds, device) => Ok(Options::Gamepad {
            live_seconds,
            device,
        }),
    }
}

fn record(event_type: u16, code: u16, value: i32) -> [u8; 24] {
    let mut r = [0u8; 24];
    r[16..18].copy_from_slice(&event_type.to_le_bytes());
    r[18..20].copy_from_slice(&code.to_le_bytes());
    r[20..24].copy_from_slice(&value.to_le_bytes());
    r
}

fn recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "evdev-probe",
        "AnotherLayer",
        "evdev-probe-live",
        HostCpuFeatures::default(),
        false,
        RunKind::LiveHardware,
    ))
}

/// Pushes a synthetic "A pressed + hat left" packet, split mid-record, through the full path.
fn self_test() -> Result<(), String> {
    // Spec: https://www.kernel.org/doc/html/latest/input/event-codes.html (EV_KEY/EV_ABS/EV_SYN)
    const EV_SYN: u16 = 0;
    const EV_KEY: u16 = 1;
    const EV_ABS: u16 = 3;
    const BTN_SOUTH: u16 = 0x130;
    const ABS_HAT0X: u16 = 0x10;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&record(EV_KEY, BTN_SOUTH, 1));
    bytes.extend_from_slice(&record(EV_ABS, ABS_HAT0X, -1));
    bytes.extend_from_slice(&record(EV_SYN, 0, 0));

    let mut decoder = EvdevStreamDecoder::new();
    let mut tracker = EvdevGamepadTracker::new();
    let mut reports = 0;
    for chunk in bytes.chunks(7) {
        for ev in decoder.push(chunk) {
            if tracker.apply(&ev) {
                reports += 1;
            }
        }
    }
    if reports != 1 || decoder.pending_bytes() != 0 {
        return Err(format!(
            "framing: {reports} reports, {} bytes pending",
            decoder.pending_bytes()
        ));
    }
    let pad = evdev_to_xinput(&tracker.state(), &EvdevAxisRanges::default());
    let want = XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_LEFT;
    if pad.buttons != want {
        return Err(format!(
            "mapping: buttons {:#06x}, want {want:#06x}",
            pad.buttons
        ));
    }
    let runtime = InputRuntime::new();
    runtime.set_connected(0, true);
    runtime
        .push_input(0, pad)
        .map_err(|e| format!("push_input failed: {e}"))?;
    let state = runtime
        .xinput_get_state(0, &recorder())
        .map_err(|e| format!("xinput_get_state failed: {e}"))?;
    if state.gamepad.buttons != want {
        return Err("InputRuntime returned a different state".to_owned());
    }
    Ok(())
}

const AXES: [&str; 6] = ["lx", "ly", "rx", "ry", "lt", "rt"];

fn axes(pad: XInputGamepad) -> [i16; 6] {
    [
        pad.thumb_lx,
        pad.thumb_ly,
        pad.thumb_rx,
        pad.thumb_ry,
        pad.left_trigger.into(),
        pad.right_trigger.into(),
    ]
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_gamepad
fn button_changes(previous: u16, current: u16) -> impl Iterator<Item = String> {
    use al_hle::input::*;
    [
        (XINPUT_GAMEPAD_A, "A"),
        (XINPUT_GAMEPAD_B, "B"),
        (XINPUT_GAMEPAD_X, "X"),
        (XINPUT_GAMEPAD_Y, "Y"),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, "LB"),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, "RB"),
        (XINPUT_GAMEPAD_LEFT_THUMB, "Left stick"),
        (XINPUT_GAMEPAD_RIGHT_THUMB, "Right stick"),
        (XINPUT_GAMEPAD_BACK, "Back"),
        (XINPUT_GAMEPAD_START, "Start"),
        (XINPUT_GAMEPAD_DPAD_UP, "D-pad Up"),
        (XINPUT_GAMEPAD_DPAD_DOWN, "D-pad Down"),
        (XINPUT_GAMEPAD_DPAD_LEFT, "D-pad Left"),
        (XINPUT_GAMEPAD_DPAD_RIGHT, "D-pad Right"),
    ]
    .into_iter()
    .filter(move |(bit, _)| (previous ^ current) & bit != 0)
    .map(move |(bit, name)| {
        let action = if current & bit == 0 { "up" } else { "down" };
        format!("{name} {action} ({bit:#06x})")
    })
}

#[derive(Clone, Copy)]
enum Source {
    Gamepad(XInputGamepad),
    Keyboard,
}

/// Include the startup snapshot in extrema but keep it separate from report counts.
struct Activity {
    previous_buttons: Option<u16>,
    reports: u64,
    buttons_seen: u16,
    ranges: [(i16, i16); 6],
}

impl Activity {
    fn new(source: Source) -> Self {
        let (initial, previous_buttons) = match source {
            Source::Gamepad(pad) => (pad, Some(pad.buttons)),
            Source::Keyboard => (XInputGamepad::default(), None),
        };
        Self {
            previous_buttons,
            reports: 0,
            buttons_seen: initial.buttons,
            ranges: axes(initial).map(|v| (v, v)),
        }
    }

    fn observe(&mut self, pad: XInputGamepad, mut emit: impl FnMut(String)) {
        self.reports = self.reports.saturating_add(1);
        self.buttons_seen |= pad.buttons;
        let Some(previous) = &mut self.previous_buttons else {
            return;
        };
        if *previous != pad.buttons {
            for change in button_changes(*previous, pad.buttons) {
                emit(change);
            }
            *previous = pad.buttons;
        }
        for ((lo, hi), value) in self.ranges.iter_mut().zip(axes(pad)) {
            *lo = (*lo).min(value);
            *hi = (*hi).max(value);
        }
    }

    fn summary(&self) -> String {
        if self.reports == 0 {
            return "no complete reports received".into();
        }
        if self.previous_buttons.is_none() {
            return format!("buttons_seen={:#06x}", self.buttons_seen);
        }
        let ranges = AXES
            .iter()
            .zip(self.ranges)
            .map(|(name, (lo, hi))| format!("{name}={lo}..{hi}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!("buttons_seen={:#06x} {ranges}", self.buttons_seen)
    }
}

fn probe(
    seconds: u64,
    source: Source,
    mut poll: impl FnMut(&mut dyn FnMut(XInputGamepad)) -> Result<usize, String>,
) -> Result<(), String> {
    let runtime = InputRuntime::new();
    runtime.set_connected(0, true);
    let push = |pad| {
        runtime
            .push_input(0, pad)
            .map_err(|e| format!("push_input: {e}"))
    };
    match source {
        Source::Gamepad(initial) => {
            push(initial)?;
            println!("[initial] {initial:?}");
        }
        Source::Keyboard => {
            push(XInputGamepad::default())?;
        }
    }
    let mut activity = Activity::new(source);
    let mut events = 0u64;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(seconds) {
        let mut result = Ok(());
        let polled = poll(&mut |pad| {
            activity.observe(pad, |change| println!("[button] {change}"));
            if result.is_ok() {
                result = push(pad).map(|_| ());
            }
        })? as u64;
        events = events.saturating_add(polled);
        result?;
        std::thread::sleep(Duration::from_millis(8));
    }
    let state = runtime
        .xinput_get_state(0, &recorder())
        .map_err(|e| format!("xinput_get_state: {e}"))?;
    let axes = match source {
        Source::Keyboard => String::new(),
        Source::Gamepad(_) => {
            let [lx, ly, rx, ry, lt, rt] = axes(state.gamepad);
            format!(" lx={lx} ly={ly} rx={rx} ry={ry} lt={lt} rt={rt}")
        }
    };
    println!(
        "[live] events={events} reports={} packet={} buttons={:#06x}{axes}",
        activity.reports, state.packet_number, state.gamepad.buttons
    );
    println!("[observed] {}", activity.summary());
    Ok(())
}

fn open_error(node: &Path, error: al_core::AlError) -> String {
    let hint = match error.kind() {
        al_core::ErrorKind::InvalidInput if error.context() == "hle::evdev_poll" => "run al-evdev-probe without arguments and choose a listed gamepad",
        al_core::ErrorKind::Io => "check that the node is still connected. For permission errors, check its per-device read ACL",
        _ => "check device support in docs/evdev.md",
    };
    format!("cannot open {}: {error}\nhint: {hint}", node.display())
}

fn run_live(node: &Path, seconds: u64) -> Result<(), String> {
    let mut pad = EvdevGamepad::open(node).map_err(|e| open_error(node, e))?;
    println!("[calibration] {}", pad.calibration());
    println!(
        "[live] reading {} for {seconds}s - press buttons / move sticks",
        node.display()
    );
    probe(seconds, Source::Gamepad(pad.state()), |report| {
        pad.poll(report).map_err(|e| e.to_string())
    })
}

fn main() -> ExitCode {
    let opts = match parse_args(env::args_os().skip(1)) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if !matches!(opts, Options::Help) {
        if let Err(e) = self_test() {
            eprintln!("[self-test] FAIL: {e}");
            return ExitCode::FAILURE;
        }
        println!(
            "[self-test] PASS: synthetic bytes -> framing -> tracker -> XInput -> InputRuntime"
        );
    }
    let (live_seconds, device) = match opts {
        Options::Help => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Options::Rumble { node } => return rumble::run(&node),
        Options::Gamepad {
            live_seconds,
            device,
        } => (live_seconds, device),
        Options::Keyboard { node, seconds } => {
            return match keyboard::run(&node, seconds) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("[keyboard] FAIL: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    };
    gamepads(live_seconds, device, &discover_gamepads())
}

fn live_command(executable: Option<&Path>, event_number: u32) -> String {
    let args = format!("--live 10 --device /dev/input/event{event_number}");
    let Some(path) = executable
        .and_then(Path::to_str)
        .filter(|s| !s.contains(char::is_control))
    else {
        return format!("Run this probe again with {args}");
    };
    // Escape single quotes by ending and reopening the POSIX shell literal.
    format!("'{}' {args}", path.replace('\'', "'\\''"))
}

fn gamepads(
    live_seconds: Option<u64>,
    device: Option<PathBuf>,
    pads: &[al_hle::EvdevDeviceInfo],
) -> ExitCode {
    println!("[discover] {} gamepad(s) in /sys/class/input", pads.len());
    for p in pads {
        println!(
            "  event{} {:?} -> {}",
            p.event_number,
            p.name,
            p.node.display()
        );
    }
    if let Some(seconds) = live_seconds {
        let node = device.or_else(|| pads.first().map(|p| p.node.clone()));
        match node {
            Some(node) => {
                if let Err(e) = run_live(&node, seconds) {
                    eprintln!("[live] FAIL: {e}");
                    return ExitCode::FAILURE;
                }
            }
            None => {
                eprintln!("[live] FAIL: no accessible gamepad found. Check /sys/class/input and device access.");
                return ExitCode::FAILURE;
            }
        }
    } else if let Some(first) = pads.first() {
        println!(
            "[next] {}",
            live_command(env::current_exe().ok().as_deref(), first.event_number)
        );
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_test_passes_without_hardware() {
        self_test().expect("synthetic evdev path");
    }

    #[test]
    fn rejects_invalid_durations_before_opening_a_device() {
        for value in ["0", "-1", "1.5", "18446744073709551615"] {
            assert!(parse_args(["--live".into(), value.into()]).is_err());
        }
    }

    #[test]
    fn summary_retains_transient_reports_and_separates_startup() {
        let mut activity = Activity::new(Source::Gamepad(XInputGamepad {
            thumb_ly: -50,
            buttons: XINPUT_GAMEPAD_DPAD_LEFT,
            ..Default::default()
        }));
        assert_eq!(activity.summary(), "no complete reports received");
        activity.observe(
            XInputGamepad {
                buttons: XINPUT_GAMEPAD_A,
                thumb_ly: 400,
                right_trigger: 255,
                ..Default::default()
            },
            |_| {},
        );
        activity.observe(XInputGamepad::default(), |_| {});
        assert_eq!(activity.reports, 2);
        assert_eq!(
            activity.buttons_seen,
            XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_LEFT
        );
        assert!(activity.summary().contains("ly=-50..400"));
        assert!(activity.summary().contains("rt=0..255"));
    }

    #[test]
    fn only_gamepads_emit_named_edges_and_axis_ranges() {
        use al_hle::{XINPUT_GAMEPAD_X as X, XINPUT_GAMEPAD_Y as Y};
        let run = |source| {
            let mut activity = Activity::new(source);
            let mut lines = Vec::new();
            for (buttons, thumb_lx) in [(X, 10), (X, 20), (Y, 20), (0, 0), (0, 0)] {
                activity.observe(
                    XInputGamepad {
                        buttons,
                        thumb_lx,
                        ..Default::default()
                    },
                    |s| lines.push(s),
                );
            }
            (lines, activity.summary())
        };
        let (lines, summary) = run(Source::Gamepad(XInputGamepad::default()));
        assert_eq!(
            lines,
            [
                "X down (0x4000)",
                "X up (0x4000)",
                "Y down (0x8000)",
                "Y up (0x8000)"
            ]
        );
        assert!(summary.contains("lx=0..20"));
        let (lines, summary) = run(Source::Keyboard);
        assert!(lines.is_empty());
        assert_eq!(summary, "buttons_seen=0xc000");
    }

    #[test]
    fn standalone_hint_quotes_shell_metacharacters_and_uses_the_discovered_number() {
        let path = Path::new("/test/it's a $(demo); $probe");
        assert_eq!(
            live_command(Some(path), 42),
            r"'/test/it'\''s a $(demo); $probe' --live 10 --device /dev/input/event42"
        );
        assert_eq!(
            live_command(Some(Path::new("/test/\nprobe")), 42),
            "Run this probe again with --live 10 --device /dev/input/event42"
        );
    }

    #[test]
    fn discovery_only_can_succeed_without_a_device_and_idle_is_valid() {
        assert_eq!(gamepads(None, None, &[]), ExitCode::SUCCESS);
        assert_eq!(gamepads(Some(1), None, &[]), ExitCode::FAILURE);
        let mut polled = false;
        probe(1, Source::Gamepad(XInputGamepad::default()), |_| {
            polled = true;
            Ok(0)
        })
        .unwrap();
        assert!(polled);
    }

    fn parse(args: &str) -> Result<Options, String> {
        parse_args(args.split_whitespace().map(OsString::from))
    }

    #[test]
    fn help_and_no_arguments_are_distinct_successful_modes() {
        for flag in ["--help", "-h"] {
            assert!(matches!(parse(flag), Ok(Options::Help)));
        }
        assert!(matches!(
            parse(""),
            Ok(Options::Gamepad {
                live_seconds: None,
                device: None
            })
        ));
        assert!(matches!(
            parse("--device /dev/input/event1 --live 5"),
            Ok(Options::Gamepad {
                live_seconds: Some(5),
                device: Some(_)
            })
        ));
    }

    #[test]
    fn rejects_incomplete_and_duplicate_flags() {
        for args in [
            "--device /dev/input/event1",
            "--live 1 --device",
            "--live 1 --device --keyboard",
            "--device -h --live 2",
            "--live 1 --live 2",
            "--device a --device b --live 1",
            "--keyboard --keyboard --device a --live 1",
            "--help --help",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
        assert!(parse_args(["--live", "2", "--device", ""].map(OsString::from)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn invalid_utf8_is_a_usage_error() {
        use std::os::unix::ffi::OsStringExt;
        let err = parse_args(["--device".into(), OsString::from_vec(vec![0xff])]).unwrap_err();
        assert!(err.contains("UTF-8"));
    }

    #[test]
    fn keyboard_cannot_fall_back_to_discovery() {
        assert!(parse("--keyboard --live 1").is_err());
        assert!(parse("--keyboard --device /dev/input/event5").is_err());
        assert!(matches!(
            parse("--keyboard --device /dev/input/event5 --live 1"),
            Ok(Options::Keyboard { seconds: 1, .. })
        ));
        let err = keyboard::run(Path::new("/dev/input/eventN"), 1).unwrap_err();
        assert!(err.contains("number") && err.contains("docs/evdev.md"));
    }

    #[test]
    fn missing_gamepad_and_access_errors_have_different_hints() {
        let node = Path::new("/definitely/not/a/node");
        let err = run_live(node, 0).unwrap_err();
        assert!(
            err.contains("listed gamepad") && !err.contains("ACL"),
            "{err}"
        );
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let err = open_error(node, denied.into());
        assert!(
            err.contains("per-device read ACL") && !err.contains("listed gamepad"),
            "{err}"
        );
    }

    #[test]
    fn entry840_evdev_probe_hardening_rejects_signed_huge_durations_control_paths_and_saturates() {
        // Signed positive integers and durations above MAX_LIVE_SECONDS must be rejected.
        for bad_dur in ["+1", "+10", " 5", "5 ", "86401", "999999999999"] {
            assert!(
                parse_args(["--live".into(), bad_dur.into()]).is_err(),
                "must reject duration {bad_dur:?}"
            );
        }
        assert!(matches!(
            parse_args(["--live".into(), MAX_LIVE_SECONDS.to_string().into()]),
            Ok(Options::Gamepad {
                live_seconds: Some(s),
                device: None
            }) if s == MAX_LIVE_SECONDS
        ));

        // Control characters (NUL, LF, CR, ESC, DEL) in --device must be rejected.
        for bad_dev in [
            "/dev/input/event0\0",
            "/dev/input/event0\n",
            "/dev/input/event0\r",
            "/dev/input/\x1b[31mevent0",
            "/dev/input/event0\x7f",
        ] {
            assert!(
                parse_args([
                    "--live".into(),
                    "1".into(),
                    "--device".into(),
                    bad_dev.into(),
                ])
                .is_err(),
                "must reject control-char device {bad_dev:?}"
            );
        }

        // Activity report counter saturates cleanly at u64::MAX instead of wrapping/panicking.
        let mut activity = Activity::new(Source::Gamepad(XInputGamepad::default()));
        activity.reports = u64::MAX;
        activity.observe(
            XInputGamepad {
                buttons: XINPUT_GAMEPAD_A,
                ..Default::default()
            },
            |_| {},
        );
        assert_eq!(activity.reports, u64::MAX);
    }
}
