//! One lazy output worker per input session. The mailbox owns only unused motors.
//! The worker owns every uploaded effect and never takes an input or poller lock.
use crate::{input::XINPUT_MAX_SLOTS as N, XInputVibration as Value};
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// A slow terminal must never delay a stop or guest exit. One detached writer
/// drains the process-wide queue. Drop messages on overflow or writer failure.
pub(crate) fn diagnostic(message: std::fmt::Arguments<'_>) {
    use std::io::Write;
    use std::sync::{mpsc, OnceLock};

    static SINK: OnceLock<Option<mpsc::SyncSender<String>>> = OnceLock::new();
    let sender = SINK.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<String>(64);
        thread::Builder::new()
            .name("evdev-log".into())
            .spawn(move || {
                for mut line in rx {
                    line.push('\n');
                    if io::stderr().write_all(line.as_bytes()).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(tx)
    });
    if let Some(tx) = sender {
        let _ = tx.try_send(message.to_string());
    }
}

#[cfg(test)]
mod tests;
mod worker;

pub(crate) trait Motor: Send {
    fn upload(&mut self, left: u16, right: u16, duration_ms: u16) -> io::Result<()>;
    fn start(&mut self) -> io::Result<()>;
    fn stop(&mut self) -> io::Result<()>;
    fn release(&mut self) -> io::Result<()>;
}

const WAIT: Duration = Duration::from_millis(150);

#[derive(Default)]
struct Slot {
    generation: u64,
    pending: Option<Box<dyn Motor>>,
    available: bool,
    desired: Value,
    // Preserve a stop even if a new request replaces desired before the worker runs.
    stop: u64,
    ack: u64,
    timed_out: bool,
}

impl Slot {
    fn cancel(&mut self) {
        self.stop = self.stop.saturating_add(1);
    }

    fn invalidate(&mut self) {
        self.available = false;
        self.desired = Value::default();
        self.pending = None;
        self.cancel();
    }
}

#[derive(Default)]
struct State {
    slots: [Slot; N],
    generation: u64,
    disabled: bool,
    closed: bool,
    running: bool,
    handle: Option<JoinHandle<()>>,
}

impl State {
    fn accepts(&self, index: usize, generation: u64) -> bool {
        let Some(slot) = self.slots.get(index) else {
            return false;
        };
        !self.closed && slot.available && slot.generation == generation
    }
}

#[derive(Default)]
struct Mailbox {
    state: Mutex<State>,
    wake: Condvar,
}

impl Mailbox {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Default)]
pub(crate) struct Output(Arc<Mailbox>);

impl std::fmt::Debug for Output {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Output").finish_non_exhaustive()
    }
}

impl Output {
    pub(crate) fn bind(&self, index: usize, motor: Option<Box<dyn Motor>>) -> u64 {
        let mut state = self.0.lock();
        if index >= state.slots.len() {
            return 0;
        }
        state.generation = state.generation.saturating_add(1);
        let generation = state.generation;
        let live = !state.closed;
        let slot = &mut state.slots[index];
        slot.invalidate();
        slot.generation = generation;
        slot.timed_out = false;
        if live {
            slot.available = motor.is_some();
            slot.pending = motor;
        }
        self.0.wake.notify_all();
        generation
    }

    pub(crate) fn unbind(&self, index: usize, generation: u64) {
        let mut state = self.0.lock();
        let Some(slot) = state.slots.get_mut(index) else {
            return;
        };
        if slot.generation == generation {
            slot.invalidate();
            self.0.wake.notify_all();
        }
    }

    pub(crate) fn request(&self, index: usize, generation: u64, value: Value) {
        let mut state = self.0.lock();
        if !state.accepts(index, generation) {
            return;
        }
        let disabled = state.disabled;
        let Some(slot) = state.slots.get_mut(index) else {
            return;
        };
        // Disable has already queued its own stop. Preserve that barrier and
        // remember only the last request, including zero, until enable.
        if disabled {
            slot.desired = value;
            return;
        }
        if slot.desired != value {
            slot.desired = value;
            if value == Value::default() {
                slot.cancel();
            }
            self.0.wake.notify_all();
        }
    }

    pub(crate) fn enable(&self, enabled: bool) {
        let mut state = self.0.lock();
        if state.closed || state.disabled != enabled {
            return;
        }
        state.disabled = !enabled;
        if !enabled {
            for slot in &mut state.slots {
                slot.cancel();
            }
        }
        self.0.wake.notify_all();
    }

    pub(crate) fn available(&self, index: usize, generation: u64) -> bool {
        self.0.lock().accepts(index, generation)
    }
    pub(crate) fn enabled(&self) -> bool {
        !self.0.lock().disabled
    }
    pub(crate) fn closed(&self) -> bool {
        self.0.lock().closed
    }

    /// Call only after releasing input and polling locks. Starts never need an acknowledgement.
    pub(crate) fn flush(&self) {
        self.flush_with(|| {
            let mailbox = self.0.clone();
            thread::Builder::new()
                .name("evdev-output".into())
                .spawn(move || worker::run(mailbox))
        });
    }

    fn flush_with(&self, spawn: impl FnOnce() -> io::Result<JoinHandle<()>>) {
        let mut state = self.0.lock();
        if state.closed {
            return;
        }
        if !state.running {
            // No worker has ever owned these bindings.
            for slot in &mut state.slots {
                slot.ack = slot.stop;
            }
            if state.disabled
                || !state
                    .slots
                    .iter()
                    .any(|s| s.available && s.desired != Value::default())
            {
                return;
            }
            state.running = true;
            drop(state);
            let result = spawn();
            state = self.0.lock();
            match result {
                Ok(handle) if !state.running => {
                    drop(state);
                    let _ = handle.join();
                    return;
                }
                Ok(handle) => state.handle = Some(handle),
                Err(e) => {
                    state.running = false;
                    for slot in &mut state.slots {
                        slot.invalidate();
                    }
                    self.0.wake.notify_all();
                    drop(state);
                    diagnostic(format_args!("evdev output thread failed: {e}"));
                    return;
                }
            }
        }
        let targets = state.slots.each_ref().map(|s| (s.stop, s.generation));
        let waiting = |state: &mut State| {
            !state.closed
                && state.running
                && state
                    .slots
                    .iter()
                    .zip(targets)
                    .any(|(s, (stop, generation))| {
                        s.generation == generation && !s.timed_out && s.ack < stop
                    })
        };
        let (mut state, _) = self
            .0
            .wake
            .wait_timeout_while(state, WAIT, waiting)
            .unwrap_or_else(|e| e.into_inner());
        if waiting(&mut state) {
            let mut failed = [None; N];
            for (index, (slot, (stop, generation))) in
                state.slots.iter_mut().zip(targets).enumerate()
            {
                if slot.ack < stop && slot.generation == generation && !slot.timed_out {
                    // Stop waiting for this binding without claiming an acknowledgement.
                    slot.timed_out = true;
                    slot.invalidate();
                    failed[index] = Some(generation);
                }
            }
            self.0.wake.notify_all();
            drop(state);
            for (index, binding) in failed.into_iter().enumerate() {
                if let Some(generation) = binding {
                    diagnostic(format_args!(
                        "evdev output slot={index} generation={generation} stop timed out, binding disabled"
                    ));
                }
            }
        }
    }

    pub(crate) fn shutdown(&self) {
        let mut state = self.0.lock();
        if state.closed && state.running {
            return;
        }
        if !state.closed {
            state.closed = true;
            for slot in &mut state.slots {
                slot.invalidate();
            }
            self.0.wake.notify_all();
        }
        let (mut state, _) = self
            .0
            .wake
            .wait_timeout_while(state, WAIT, |s| s.running)
            .unwrap_or_else(|e| e.into_inner());
        if state.running {
            drop(state);
            diagnostic(format_args!("evdev output shutdown timed out"));
        } else if let Some(handle) = state.handle.take() {
            drop(state);
            let _ = handle.join();
        }
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn out_of_range_slot_indices_never_panic() {
        let out = Output::default();
        for bad in [N, N + 1, 64, usize::MAX] {
            assert_eq!(out.bind(bad, None), 0);
            assert!(!out.available(bad, 0));
            assert!(!out.available(bad, 1));
            out.request(
                bad,
                1,
                Value {
                    left_motor_speed: u16::MAX,
                    right_motor_speed: u16::MAX,
                },
            );
            out.unbind(bad, 1);
        }
        out.shutdown();
    }
}
