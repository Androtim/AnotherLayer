//! Linux gamepad input smoke probe (`rexs-evdev-probe`).
//!
//! Always runs a hardware-free self-test of the whole evdev path (byte stream -> framing ->
//! state tracker -> XInput mapping -> `InputRuntime`), then lists the gamepads found in
//! `/sys/class/input`. With `--live <seconds>` it also opens the first gamepad (or `--device
//! <path>`) and reports what it read. Std only; reading `/dev/input/event*` needs the `input`
//! group.

use rexs_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use rexs_hle::{
    discover_gamepads, evdev_to_xinput, EvdevAxisRanges, EvdevGamepadTracker, EvdevReader,
    EvdevStreamDecoder, InputRuntime, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_DPAD_LEFT,
};
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "Usage: rexs-evdev-probe [--live <seconds>] [--device /dev/input/eventN]";

struct Options {
    live_seconds: Option<u64>,
    device: Option<PathBuf>,
}

fn parse_args() -> Result<Options, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut opts = Options {
        live_seconds: None,
        device: None,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Err(USAGE.to_owned()),
            "--live" => {
                i += 1;
                let v = args.get(i).ok_or("--live requires a number of seconds")?;
                opts.live_seconds = Some(v.parse().map_err(|_| "--live expects whole seconds")?);
            }
            "--device" => {
                i += 1;
                opts.device = Some(PathBuf::from(
                    args.get(i).ok_or("--device requires a path")?,
                ));
            }
            other => return Err(format!("unknown argument {other:?}\n{USAGE}")),
        }
        i += 1;
    }
    Ok(opts)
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
        "ReXS",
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

fn run_live(node: &std::path::Path, seconds: u64) -> Result<(), String> {
    let mut reader = EvdevReader::open(node).map_err(|e| {
        format!(
            "cannot open {}: {e}\nhint: reading /dev/input/event* needs the `input` group",
            node.display()
        )
    })?;
    let runtime = InputRuntime::new();
    runtime.set_connected(0, true);
    let rec = recorder();
    let mut tracker = EvdevGamepadTracker::new();
    let ranges = EvdevAxisRanges::default();
    let (mut events, mut reports) = (0u64, 0u64);
    let deadline = Instant::now() + Duration::from_secs(seconds);
    println!(
        "[live] reading {} for {seconds}s - press buttons / move sticks",
        node.display()
    );
    while Instant::now() < deadline {
        for ev in reader.poll().map_err(|e| e.to_string())? {
            events += 1;
            if tracker.apply(&ev) {
                reports += 1;
                let pad = evdev_to_xinput(&tracker.state(), &ranges);
                runtime
                    .push_input(0, pad)
                    .map_err(|e| format!("push_input: {e}"))?;
            }
        }
        std::thread::sleep(Duration::from_millis(8));
    }
    let state = runtime
        .xinput_get_state(0, &rec)
        .map_err(|e| format!("xinput_get_state: {e}"))?;
    println!(
        "[live] events={events} reports={reports} packet={} buttons={:#06x} lx={} ly={} rx={} ry={} lt={} rt={}",
        state.packet_number,
        state.gamepad.buttons,
        state.gamepad.thumb_lx,
        state.gamepad.thumb_ly,
        state.gamepad.thumb_rx,
        state.gamepad.thumb_ry,
        state.gamepad.left_trigger,
        state.gamepad.right_trigger
    );
    Ok(())
}

fn main() -> ExitCode {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match self_test() {
        Ok(()) => {
            println!("[self-test] PASS: bytes -> framing -> tracker -> XInput -> InputRuntime")
        }
        Err(e) => {
            eprintln!("[self-test] FAIL: {e}");
            return ExitCode::FAILURE;
        }
    }
    let pads = discover_gamepads();
    println!("[discover] {} gamepad(s) in /sys/class/input", pads.len());
    for p in &pads {
        println!(
            "  event{} {:?} -> {}",
            p.event_number,
            p.name,
            p.node.display()
        );
    }
    if let Some(seconds) = opts.live_seconds {
        let node = opts
            .device
            .clone()
            .or_else(|| pads.first().map(|p| p.node.clone()));
        match node {
            Some(node) => {
                if let Err(e) = run_live(&node, seconds) {
                    eprintln!("[live] FAIL: {e}");
                    return ExitCode::FAILURE;
                }
            }
            None => println!("[live] SKIP: no gamepad connected"),
        }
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
    fn live_run_on_a_missing_node_reports_a_hint() {
        let err = run_live(std::path::Path::new("/definitely/not/a/node"), 0).unwrap_err();
        assert!(err.contains("input` group"), "{err}");
    }
}
