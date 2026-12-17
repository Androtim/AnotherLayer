use super::*;

// Spec: https://docs.kernel.org/input/ff.html (replay length, playback and erase)
const LENGTH_MS: u16 = 1000;
const RENEW: Duration = Duration::from_millis(500);
const RETRY: Duration = Duration::from_millis(15);

struct Active {
    generation: u64,
    motor: Box<dyn Motor>,
    uploaded: Value,
    playing: Value,
    renew: Instant,
    retry: Option<Instant>,
    failures: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Release,
    Stop,
    Play(Value),
}

struct Job {
    index: usize,
    stop: u64,
    action: Action,
}

struct Worker {
    active: [Option<Active>; N],
    cursor: usize,
    trace: Option<Instant>,
}

impl Worker {
    fn new(trace: bool) -> Self {
        Self {
            active: Default::default(),
            cursor: 0,
            trace: trace.then(Instant::now),
        }
    }

    // Decide and sleep under the same mutex so no notification can be lost.
    fn next(&mut self, state: &mut State, now: Instant) -> Result<Job, Option<Instant>> {
        let mut wake: Option<Instant> = None;
        for offset in 0..N {
            let index = (self.cursor + offset) % N;
            let slot = &mut state.slots[index];
            let entry = &mut self.active[index];
            if entry.is_none() {
                slot.ack = slot.stop;
                if !slot.available || state.disabled || slot.desired == Value::default() {
                    continue;
                }
                let Some(motor) = slot.pending.take() else {
                    continue;
                };
                *entry = Some(Active {
                    generation: slot.generation,
                    motor,
                    uploaded: Value::default(),
                    playing: Value::default(),
                    renew: now,
                    retry: None,
                    failures: 0,
                });
            }
            let active = entry.as_ref().unwrap();
            let action = if !slot.available || slot.generation != active.generation {
                Action::Release
            } else if slot.ack != slot.stop {
                Action::Stop
            } else if state.disabled || slot.desired == Value::default() {
                continue;
            } else {
                Action::Play(slot.desired)
            };
            let deadline =
                match action {
                    Action::Release | Action::Stop => active.retry.unwrap_or(now),
                    Action::Play(value) => active.retry.unwrap_or(
                        if value == active.playing && value == active.uploaded {
                            active.renew
                        } else {
                            now
                        },
                    ),
                };
            if deadline > now {
                wake = Some(wake.map_or(deadline, |prior| prior.min(deadline)));
                continue;
            }
            self.cursor = (index + 1) % N;
            return Ok(Job {
                index,
                stop: slot.stop,
                action,
            });
        }
        Err(wake)
    }

    fn execute(
        &mut self,
        mailbox: &Mailbox,
        job: Job,
        now: Instant,
        emit: impl Fn(std::fmt::Arguments<'_>),
    ) {
        let Job {
            index,
            stop,
            action,
        } = job;
        let active = self.active[index].as_mut().unwrap();
        let generation = active.generation;
        // The mailbox may already describe a replacement at this index.
        let log = |action: std::fmt::Arguments<'_>| {
            if let Some(epoch) = self.trace {
                emit(format_args!(
                    "evdev +{}ms slot={index} generation={generation} {action}",
                    epoch.elapsed().as_millis()
                ));
            }
        };
        let mut label = "stop";
        let result = match action {
            Action::Release => {
                label = "stop + erase";
                active.motor.release()
            }
            Action::Stop => active.motor.stop(),
            Action::Play(value) => {
                label = if value == active.playing {
                    "renew"
                } else {
                    "start"
                };
                let upload = if active.uploaded == value {
                    Ok(())
                } else {
                    active
                        .motor
                        .upload(value.left_motor_speed, value.right_motor_speed, LENGTH_MS)
                };
                if upload.is_ok() {
                    active.uploaded = value;
                    // Upload may block while a newer request, disable or hotplug arrives.
                    let state = mailbox.lock();
                    let slot = &state.slots[index];
                    if !state.accepts(index, generation)
                        || state.disabled
                        || slot.stop != stop
                        || slot.desired != value
                    {
                        return;
                    }
                    drop(state);
                    active.motor.start()
                } else {
                    label = "upload";
                    upload
                }
            }
        };
        match result {
            Ok(()) => {
                active.retry = None;
                active.failures = 0;
                match action {
                    Action::Play(value) => {
                        active.playing = value;
                        active.renew = now + RENEW;
                    }
                    Action::Stop => active.playing = Value::default(),
                    Action::Release => self.active[index] = None,
                }
                if let Action::Play(value) = action {
                    log(format_args!(
                        "{label} left={} right={}",
                        value.left_motor_speed, value.right_motor_speed
                    ));
                } else {
                    log(format_args!("{label}"));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock && active.failures < 3 => {
                active.failures += 1;
                active.retry = Some(now + RETRY);
                return;
            }
            Err(e) => {
                // Disable before cleanup, which can itself take time. A new generation
                // owns a different motor and must survive the old binding's error.
                {
                    let mut state = mailbox.lock();
                    if state.accepts(index, generation) {
                        state.slots[index].invalidate();
                    }
                }
                // Linux ENOSPC for EVIOCSFF concerns the device's effect table.
                let hint = if label == "upload" && e.raw_os_error() == Some(28) {
                    " (all effect slots may be occupied)"
                } else {
                    ""
                };
                emit(format_args!(
                    "evdev output slot={index} generation={generation} {label} failed: {e}{hint}"
                ));
                log(format_args!("{label} failed"));
                if let Some(mut old) = self.active[index].take() {
                    match old.motor.release() {
                        Ok(()) => log(format_args!("cleanup complete")),
                        Err(e) => emit(format_args!(
                            "evdev output slot={index} generation={generation} cleanup failed: {e}"
                        )),
                    }
                }
            }
        }
        if matches!(action, Action::Play(_)) {
            return;
        }
        let mut state = mailbox.lock();
        state.slots[index].ack = stop;
        mailbox.wake.notify_all();
    }
}

#[cfg(test)]
mod tests;

pub(super) fn run(mailbox: Arc<Mailbox>) {
    let mut worker = Worker::new(std::env::var_os("AL_RUMBLE_TRACE").is_some_and(|v| v == "1"));
    let mut state = mailbox.lock();
    loop {
        let now = Instant::now();
        let next = worker.next(&mut state, now);
        mailbox.wake.notify_all();
        state = match next {
            Ok(job) => {
                drop(state);
                worker.execute(&mailbox, job, now, diagnostic);
                mailbox.lock()
            }
            Err(None) if state.closed => {
                state.running = false;
                mailbox.wake.notify_all();
                return;
            }
            Err(None) => mailbox.wake.wait(state).unwrap_or_else(|e| e.into_inner()),
            Err(Some(deadline)) => {
                mailbox
                    .wake
                    .wait_timeout(state, deadline.saturating_duration_since(Instant::now()))
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
        };
    }
}
