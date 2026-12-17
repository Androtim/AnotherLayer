use super::super::tests::{Call::*, Fake, LEFT, RIGHT};
use super::*;

fn step(worker: &mut Worker, output: &Output, now: Instant) {
    let job = worker.next(&mut output.0.lock(), now).expect("work due");
    worker.execute(&output.0, job, now, diagnostic);
}

#[test]
fn controlled_clock_renewal_coalescing_and_ordered_stops() {
    let output = Output::default();
    let mut worker = Worker::new(false);
    let t = Instant::now();
    let fake = Fake::default();
    let log = fake.log.clone();
    let gen = output.bind(0, Some(Box::new(fake)));
    output.request(0, gen, LEFT);
    step(&mut worker, &output, t);
    output.request(0, gen, LEFT);
    assert_eq!(
        worker.next(&mut output.0.lock(), t).err(),
        Some(Some(t + RENEW))
    );
    step(&mut worker, &output, t + RENEW);
    output.request(0, gen, Value::default());
    output.request(0, gen, RIGHT);
    step(&mut worker, &output, t + RENEW);
    step(&mut worker, &output, t + RENEW);
    output.enable(false);
    assert!(!output.enabled());
    output.request(0, gen, LEFT);
    output.enable(true);
    assert!(output.enabled());
    step(&mut worker, &output, t + RENEW);
    step(&mut worker, &output, t + RENEW);
    output.enable(false);
    assert!(!output.enabled());
    output.request(0, gen, Value::default());
    output.enable(true);
    assert!(output.enabled());
    step(&mut worker, &output, t + RENEW);
    assert_eq!(
        worker.next(&mut output.0.lock(), t + RENEW * 10).err(),
        Some(None)
    );
    assert_eq!(
        *log.lock().unwrap(),
        [
            Upload(LEFT),
            Start,
            Start,
            Stop,
            Upload(RIGHT),
            Start,
            Stop,
            Upload(LEFT),
            Start,
            Stop
        ]
    );
}

#[test]
fn stale_upload_reverts_immediately_and_never_starts_after_unbind() {
    let output = Arc::new(Output::default());
    let mut worker = Worker::new(false);
    let t = Instant::now();
    let fake = Fake::default();
    let log = fake.log.clone();
    let gen = output.bind(0, Some(Box::new(fake)));
    output.request(0, gen, LEFT);
    step(&mut worker, &output, t);
    output.request(0, gen, RIGHT);
    let job = worker.next(&mut output.0.lock(), t).unwrap();
    output.request(0, gen, LEFT);
    worker.execute(&output.0, job, t, diagnostic);
    step(&mut worker, &output, t);
    assert_eq!(
        *log.lock().unwrap(),
        [Upload(LEFT), Start, Upload(RIGHT), Upload(LEFT), Start]
    );

    let session = output.clone();
    let fake = Fake {
        during_upload: Some(Box::new(move || {
            session.bind(0, None);
        })),
        ..Default::default()
    };
    let other = fake.log.clone();
    let gen = output.bind(0, Some(Box::new(fake)));
    output.request(0, gen, LEFT);
    for _ in 0..3 {
        step(&mut worker, &output, t);
    }
    assert_eq!(*other.lock().unwrap(), [Upload(LEFT), Release]);
    assert!(!output.available(0, gen));
}

#[test]
fn four_slots_remain_independent_across_hotplug() {
    let output = Output::default();
    let mut worker = Worker::new(false);
    let t = Instant::now();
    let mut records = Vec::new();
    for index in 0..N {
        let fake = Fake::default();
        let log = fake.log.clone();
        let gen = output.bind(index, Some(Box::new(fake)));
        records.push((gen, log));
        output.request(index, gen, LEFT);
    }
    for _ in 0..N {
        step(&mut worker, &output, t);
    }
    let replacement = Fake::default();
    let log = replacement.log.clone();
    let gen = output.bind(2, Some(Box::new(replacement)));
    output.request(2, records[2].0, RIGHT);
    output.unbind(2, records[2].0);
    step(&mut worker, &output, t);
    for _ in 0..3 {
        step(&mut worker, &output, t + RENEW);
    }
    assert!(log.lock().unwrap().is_empty());
    assert!(output.available(2, gen));
    for (i, (_, events)) in records.iter().enumerate() {
        assert_eq!(
            *events.lock().unwrap(),
            [Upload(LEFT), Start, if i == 2 { Release } else { Start }]
        );
    }
}

#[test]
fn transient_errors_respect_backoff_and_permanent_errors_clean_up() {
    for call in [Upload(LEFT), Start, Stop, Release] {
        for transient in [true, false] {
            let output = Output::default();
            let mut worker = Worker::new(false);
            let t = Instant::now();
            let error = if transient {
                io::ErrorKind::WouldBlock
            } else {
                io::ErrorKind::Other
            };
            let fake = Fake {
                fail: Some((call, error)),
                ..Default::default()
            };
            let log = fake.log.clone();
            let gen = output.bind(0, Some(Box::new(fake)));
            output.request(0, gen, LEFT);
            step(&mut worker, &output, t);
            if call == Stop || call == Release {
                if call == Stop {
                    output.request(0, gen, Value::default());
                } else {
                    output.unbind(0, gen);
                }
                step(&mut worker, &output, t);
            }
            if transient {
                assert_eq!(
                    worker.next(&mut output.0.lock(), t).err(),
                    Some(Some(t + RETRY))
                );
                step(&mut worker, &output, t + RETRY);
                assert_eq!(output.available(0, gen), call != Release);
            } else {
                assert!(!output.available(0, gen));
                assert_eq!(log.lock().unwrap().last(), Some(&Release));
                assert_eq!(
                    worker.next(&mut output.0.lock(), t + RENEW).err(),
                    Some(None)
                );
            }
        }
    }
}

#[test]
fn occupied_effect_slots_and_persistent_eagain_disable_only_this_binding() {
    // Linux ENOSPC and EAGAIN
    for (errno, attempts) in [(28, 1), (11, 4)] {
        let output = Output::default();
        let mut worker = Worker::new(false);
        let t = Instant::now();
        let fake = Fake {
            upload_errno: Some(errno),
            ..Default::default()
        };
        let log = fake.log.clone();
        let gen = output.bind(0, Some(Box::new(fake)));
        output.request(0, gen, LEFT);
        let error = std::cell::RefCell::new(String::new());
        for i in 0..attempts {
            let now = t + RETRY * i;
            let job = worker.next(&mut output.0.lock(), now).unwrap();
            worker.execute(&output.0, job, now, |line| {
                diagnostic(line);
                *error.borrow_mut() = line.to_string()
            });
        }
        let message = error.into_inner();
        assert!(message.contains(&format!("slot=0 generation={gen} upload failed")));
        assert!(message.contains(&io::Error::from_raw_os_error(errno).to_string()));
        assert_eq!(message.contains("effect slots"), errno == 28);
        assert!(!output.available(0, gen));
        let events = log.lock().unwrap();
        assert_eq!(events.len(), attempts as usize + 1);
        assert!(events[..attempts as usize]
            .iter()
            .all(|e| *e == Upload(LEFT)));
        assert_eq!(events.last(), Some(&Release));
        let gen = output.bind(0, Some(Box::<Fake>::default()));
        assert!(output.available(0, gen));
    }
}

#[test]
fn disabled_requests_only_replace_the_saved_value_even_before_stop_ack() {
    for last in [Value::default(), RIGHT] {
        let output = Output::default();
        let mut worker = Worker::new(false);
        let t = Instant::now();
        let fake = Fake::default();
        let log = fake.log.clone();
        let gen = output.bind(0, Some(Box::new(fake)));
        output.request(0, gen, LEFT);
        step(&mut worker, &output, t);
        output.enable(false);
        let stop = worker.next(&mut output.0.lock(), t).unwrap();
        output.request(0, gen, Value::default());
        output.request(0, gen, RIGHT);
        worker.execute(&output.0, stop, t, diagnostic);
        for value in [LEFT, Value::default(), RIGHT, Value::default(), last] {
            output.request(0, gen, value);
            assert_eq!(worker.next(&mut output.0.lock(), t).err(), Some(None));
        }
        assert_eq!(*log.lock().unwrap(), [Upload(LEFT), Start, Stop]);
        output.enable(true);
        if last == RIGHT {
            step(&mut worker, &output, t);
            assert_eq!(
                *log.lock().unwrap(),
                [Upload(LEFT), Start, Stop, Upload(RIGHT), Start]
            );
        } else {
            assert_eq!(worker.next(&mut output.0.lock(), t).err(), Some(None));
        }
    }
}

#[test]
fn trace_keeps_the_old_generation_through_renewal_and_late_cleanup() {
    let output = Output::default();
    let mut worker = Worker::new(true);
    let t = Instant::now();
    let old = output.bind(2, Some(Box::<Fake>::default()));
    output.request(2, old, LEFT);
    let mut check = |now, generation, label| {
        let job = worker.next(&mut output.0.lock(), now).unwrap();
        let line = std::cell::RefCell::new(String::new());
        worker.execute(&output.0, job, now, |message| {
            *line.borrow_mut() = message.to_string()
        });
        assert!(line
            .into_inner()
            .contains(&format!("slot=2 generation={generation} {label}")));
    };
    check(t, old, "start");
    check(t + RENEW, old, "renew");
    let new = output.bind(2, Some(Box::<Fake>::default()));
    output.request(2, new, RIGHT);
    check(t + RENEW, old, "stop + erase");
    check(t + RENEW, new, "start");
}
