use super::*;
use std::sync::mpsc;

pub(super) const LEFT: Value = Value {
    left_motor_speed: 65535,
    right_motor_speed: 0,
};
pub(super) const RIGHT: Value = Value {
    left_motor_speed: 0,
    right_motor_speed: 1,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Call {
    Upload(Value),
    Start,
    Stop,
    Release,
}
use Call::*;

pub(super) type Log = Arc<Mutex<Vec<Call>>>;

#[derive(Default)]
pub(super) struct Fake {
    pub log: Log,
    pub fail: Option<(Call, io::ErrorKind)>,
    pub upload_errno: Option<i32>,
    pub during_upload: Option<Box<dyn FnOnce() + Send>>,
    pub signal: Option<mpsc::Sender<Call>>,
    pub block_stop: Option<mpsc::Receiver<()>>,
}

impl Fake {
    fn record(&mut self, call: Call) -> io::Result<()> {
        self.log.lock().unwrap().push(call);
        if let Some(tx) = &self.signal {
            tx.send(call).unwrap();
        }
        if let Some((target, error)) = self.fail {
            if target == call {
                self.fail = None;
                return Err(error.into());
            }
        }
        Ok(())
    }
}

impl Motor for Fake {
    fn upload(&mut self, left: u16, right: u16, duration: u16) -> io::Result<()> {
        assert_eq!(duration, 1000);
        self.record(Upload(Value {
            left_motor_speed: left,
            right_motor_speed: right,
        }))?;
        if let Some(errno) = self.upload_errno {
            return Err(io::Error::from_raw_os_error(errno));
        }
        if let Some(callback) = self.during_upload.take() {
            callback();
        }
        Ok(())
    }
    fn start(&mut self) -> io::Result<()> {
        self.record(Start)
    }
    fn stop(&mut self) -> io::Result<()> {
        self.record(Stop)?;
        if let Some(rx) = self.block_stop.take() {
            rx.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        Ok(())
    }
    fn release(&mut self) -> io::Result<()> {
        self.record(Release)
    }
}

#[test]
fn failed_spawn_and_shutdown_during_spawn_fail_closed() {
    let output = Output::default();
    let gen = output.bind(0, Some(Box::<Fake>::default()));
    output.flush_with(|| panic!("idle binding must not spawn a thread"));
    output.request(0, gen, LEFT);
    output.flush_with(|| Err(io::Error::other("simulated spawn failure")));
    assert!(!output.available(0, gen));
    output.flush_with(|| panic!("no retry loop"));

    let output = Arc::new(Output::default());
    let fake = Fake::default();
    let log = fake.log.clone();
    let gen = output.bind(0, Some(Box::new(fake)));
    output.request(0, gen, LEFT);
    let mut shutdown = None;
    output.flush_with(|| {
        let session = output.clone();
        shutdown = Some(thread::spawn(move || session.shutdown()));
        while !output.closed() {
            thread::yield_now();
        }
        let mailbox = output.0.clone();
        thread::Builder::new().spawn(move || worker::run(mailbox))
    });
    shutdown.unwrap().join().unwrap();
    assert!(log.lock().unwrap().is_empty());
    assert!(!output.0.lock().running);
}

#[test]
fn late_stop_ack_disables_the_binding_and_blocks_restart() {
    let output = Output::default();
    let (tx, rx) = mpsc::channel();
    let (resume, wait) = mpsc::channel();
    let fake = Fake {
        signal: Some(tx),
        block_stop: Some(wait),
        ..Default::default()
    };
    let gen = output.bind(0, Some(Box::new(fake)));
    let call = || rx.recv_timeout(Duration::from_secs(3)).unwrap();
    output.request(0, gen, LEFT);
    output.flush();
    assert_eq!(call(), Upload(LEFT));
    assert_eq!(call(), Start);
    output.request(0, gen, Value::default());
    assert_eq!(call(), Stop);
    output.request(0, gen, RIGHT);
    output.flush();
    assert!(!output.available(0, gen));
    {
        let state = output.0.lock();
        let slot = &state.slots[0];
        assert!(slot.timed_out && slot.ack < slot.stop);
    }
    output.flush();
    resume.send(()).unwrap();
    assert_eq!(call(), Release);
    output.shutdown();
    assert!(rx.try_recv().is_err());
}

#[test]
fn concurrent_requests_spawn_one_worker_and_stop_before_restarting() {
    let output = Arc::new(Output::default());
    let barrier = Arc::new(std::sync::Barrier::new(N));
    let mut clients = Vec::new();
    for index in 0..N {
        let session = output.clone();
        let gate = barrier.clone();
        clients.push(thread::spawn(move || {
            let (tx, rx) = mpsc::channel();
            let fake = Fake {
                signal: Some(tx),
                ..Default::default()
            };
            let gen = session.bind(index, Some(Box::new(fake)));
            let call = || rx.recv_timeout(Duration::from_secs(3)).unwrap();
            gate.wait();
            session.request(index, gen, LEFT);
            session.flush();
            assert_eq!(call(), Upload(LEFT));
            assert_eq!(call(), Start);
            session.request(index, gen, Value::default());
            session.request(index, gen, RIGHT);
            session.flush();
            assert_eq!(call(), Stop);
            assert_eq!(call(), Upload(RIGHT));
            assert_eq!(call(), Start);
            session.unbind(index, gen);
            session.flush();
            assert_eq!(call(), Release);
        }));
    }
    for client in clients {
        client.join().unwrap();
    }
    output.shutdown();
    assert!(!output.0.lock().running);
}

#[test]
fn blocked_stderr_cannot_delay_stop_or_cleanup() {
    use std::process::Command;

    // Isolate both stderr and the process-wide trace switch from concurrent tests.
    const CHILD: &str = "AL_TEST_BLOCKED_EVDEV_LOG";
    if std::env::var_os(CHILD).is_some() {
        // Keep stderr unavailable until all motor work and shutdown have finished.
        let (ready, locked) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let blocker = thread::spawn(move || {
            let _guard = io::stderr().lock();
            ready.send(()).unwrap();
            let _ = wait.recv();
        });
        locked.recv().unwrap();
        let trace = std::env::var("AL_RUMBLE_TRACE").unwrap() == "1";
        let output = Output::default();
        let (tx, rx) = mpsc::channel();
        let fake = Fake {
            signal: Some(tx),
            fail: (!trace).then_some((Start, io::ErrorKind::BrokenPipe)),
            ..Default::default()
        };
        let gen = output.bind(0, Some(Box::new(fake)));
        output.request(0, gen, LEFT);
        output.flush();
        assert_eq!(rx.recv().unwrap(), Upload(LEFT));
        assert_eq!(rx.recv().unwrap(), Start);
        if trace {
            output.enable(false);
            output.flush();
            assert!(output.available(0, gen));
            assert_eq!(rx.recv().unwrap(), Stop);
        } else {
            assert_eq!(rx.recv().unwrap(), Release);
            assert!(!output.available(0, gen));
        }
        // Saturate the queue too. Neither the caller nor shutdown may wait for space.
        for _ in 0..128 {
            diagnostic(format_args!("overflow"));
        }
        output.shutdown();
        assert!(!output.0.lock().running);
        if trace {
            assert_eq!(rx.recv().unwrap(), Release);
        }
        release.send(()).unwrap();
        blocker.join().unwrap();
        println!("cleanup completed");
        return;
    }
    for trace in ["0", "1"] {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "evdev_output::tests::blocked_stderr_cannot_delay_stop_or_cleanup",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("AL_RUMBLE_TRACE", trace)
            .stderr(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("blocked stderr stalled the child with trace={trace}");
            }
            thread::sleep(Duration::from_millis(10));
        }
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success());
        assert!(String::from_utf8_lossy(&result.stdout).contains("cleanup completed"));
    }
}
