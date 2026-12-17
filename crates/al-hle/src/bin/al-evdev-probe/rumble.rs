//! Interactive, bounded motor check. Never fall back to a discovered device.

use al_hle::evdev_device::RumbleDevice;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

pub(super) fn run(node: &Path) -> ExitCode {
    let (input, output) = (io::stdin(), io::stdout());
    if !input.is_terminal() || !output.is_terminal() {
        eprintln!("--rumble requires an interactive terminal for both input and output");
        return ExitCode::from(2);
    }
    let result = RumbleDevice::open(node).and_then(|mut device| {
        let identity = format!("{} {}", node.display(), device.identity()?);
        check(
            &identity,
            input.lock(),
            output.lock(),
            |command| match command {
                Command::Upload(left, right, ms) => device.upload(left, right, ms),
                Command::Start => device.start(),
                Command::Stop => device.stop(),
                Command::Release => device.release(),
            },
            std::thread::sleep,
        )
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[rumble] {}: {e}", node.display());
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Command {
    Upload(u16, u16, u16),
    Start,
    Stop,
    Release,
}

fn check(
    identity: &str,
    input: impl BufRead,
    mut output: impl Write,
    mut send: impl FnMut(Command) -> io::Result<()>,
    mut wait: impl FnMut(Duration),
) -> io::Result<()> {
    writeln!(output, "[rumble] opened {identity}")?;
    writeln!(
        output,
        "Hold this pad. Left, right, then both at 25% for 250 ms each."
    )?;
    write!(
        output,
        "Type yes and press Enter to start, or press Enter to cancel: "
    )?;
    output.flush()?;
    let mut reply = String::new();
    input.take(5).read_line(&mut reply)?;
    if reply != "yes\n" {
        return Err(io::Error::other("cancelled before upload"));
    }

    const LEVEL: u16 = 16_384;
    const MS: u16 = 250;
    let epoch = Instant::now();
    let pulses = [
        ("left", LEVEL, 0),
        ("right", 0, LEVEL),
        ("both", LEVEL, LEVEL),
    ];
    let result = pulses
        .into_iter()
        .enumerate()
        .try_for_each(|(index, (label, left, right))| {
            if index != 0 {
                wait(Duration::from_millis(500));
            }
            writeln!(
                output,
                "[rumble] {label} left={left} right={right} duration={MS}ms"
            )?;
            output.flush()?;
            let mut issue = |command| {
                send(command)
                    .map_err(|e| io::Error::other(format!("{label} {command:?} failed: {e}")))
            };
            issue(Command::Upload(left, right, MS))?;
            issue(Command::Start)?;
            let start = epoch.elapsed().as_millis();
            // Keep terminal I/O out of the interval between start and explicit stop.
            wait(Duration::from_millis(MS.into()));
            issue(Command::Stop)?;
            let stop = epoch.elapsed().as_millis();
            writeln!(
                output,
                "[rumble] {label} start=+{start}ms stop=+{stop}ms OK"
            )
        });
    match (result, send(Command::Release)) {
        (Err(e), Err(cleanup)) => Err(io::Error::other(format!("{e}; release failed: {cleanup}"))),
        (Err(e), _) => Err(e),
        (_, Err(e)) => Err(io::Error::other(format!("release failed: {e}"))),
        _ => writeln!(output, "[rumble] release OK. Verify that the pad is still."),
    }
}

#[cfg(test)]
mod tests {
    use super::Command::*;
    use super::*;
    use crate::{parse_args, Options};
    use std::cell::Cell;

    #[test]
    fn only_explicit_numeric_event_nodes_and_no_other_modes() {
        for args in [
            "--rumble --device /dev/input/event0",
            "--device /dev/input/event123 --rumble",
        ] {
            assert!(matches!(
                parse_args(args.split_whitespace().map(Into::into)),
                Ok(Options::Rumble { .. })
            ));
        }
        for args in [
            "--rumble",
            "--rumble --device event1",
            "--rumble --device /dev/input/eventN",
            "--rumble --device /dev/input/event",
            "--rumble --device /dev/input/event+2",
            "--rumble --device /dev/input/event1/../event2",
            "--rumble --device /dev/input/event1 --keyboard",
            "--live 1 --rumble --device /dev/input/event1",
            "--rumble --device /dev/input/event1 --rumble",
            "--rumble --device /dev/input/event1 --help",
        ] {
            assert!(
                parse_args(args.split_whitespace().map(Into::into)).is_err(),
                "{args}"
            );
        }
    }

    #[test]
    fn replacement_identity_shown_before_refusal_or_eof_without_upload() {
        for reply in ["no\n", "", "yes", "\n", "yes!\n"] {
            let mut output = Vec::new();
            check(
                "Replacement VID:PID=1234:abcd",
                reply.as_bytes(),
                &mut output,
                |_| panic!("unexpected command"),
                |_| panic!("unexpected wait"),
            )
            .unwrap_err();
            let text = String::from_utf8(output).unwrap();
            assert!(text.starts_with("[rumble] opened Replacement VID:PID=1234:abcd\n"));
            assert!(text.contains("Type yes"));
        }
    }

    #[test]
    fn explicit_stops_and_half_second_pauses() {
        let time = Cell::new(0);
        let mut calls = Vec::new();
        check(
            "pad",
            &b"yes\n"[..],
            io::sink(),
            |cmd| {
                calls.push((time.get(), cmd));
                Ok(())
            },
            |d| time.set(time.get() + d.as_millis()),
        )
        .unwrap();
        assert_eq!(
            calls,
            [
                (0, Upload(16384, 0, 250)),
                (0, Start),
                (250, Stop),
                (750, Upload(0, 16384, 250)),
                (750, Start),
                (1000, Stop),
                (1500, Upload(16384, 16384, 250)),
                (1500, Start),
                (1750, Stop),
                (1750, Release)
            ]
        );
    }

    #[test]
    fn first_failure_aborts_sequence_and_attempts_cleanup() {
        for failure in [Upload(16384, 0, 250), Start, Stop, Release] {
            let mut calls = Vec::new();
            let err = check(
                "pad",
                &b"yes\n"[..],
                io::sink(),
                |cmd| {
                    calls.push(cmd);
                    if cmd == failure {
                        Err(io::Error::other("unplugged"))
                    } else {
                        Ok(())
                    }
                },
                |_| {},
            )
            .unwrap_err();
            assert!(err.to_string().contains("unplugged"));
            assert_eq!(calls.last(), Some(&Release));
            if failure != Release {
                assert_eq!(calls[calls.len() - 2], failure);
                assert!(calls.len() <= 4);
            }
        }
    }
}
