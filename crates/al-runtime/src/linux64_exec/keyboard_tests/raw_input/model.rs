use super::*;
use std::collections::VecDeque;

#[test]
fn keyboard_raw_model() {
    const DEFAULT_SEED: u64 = 20261222;
    const STEPS: usize = 160;
    let seed = std::env::var("AL_RAW_TEST_SEED").map_or(DEFAULT_SEED, |value| {
        value
            .parse()
            .expect("AL_RAW_TEST_SEED must be a decimal u64")
    });
    let mut random = seed;
    let mut next = || {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
        random >> 32
    };

    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(2, 0, 0), device(6, 0, 0)]), 1);
        env.windows.raw_pointer_focus(hwnd, true);
        let mut pending = VecDeque::new();
        let mut held = false;
        for step in 0..STEPS {
            let action = if pending.len() >= 8 { 5 } else { next() % 6 };
            match action {
                0 => {
                    let edge = if held { Up } else { Down };
                    send(env, hwnd, a(), edge);
                    pending.push_back(key(0x1e, if held { BREAK } else { 0 }, 0x41));
                    held = !held;
                }
                1 if held => {
                    send(env, hwnd, a(), Repeat);
                    pending.push_back(key(0x1e, 0, 0x41));
                }
                2 => {
                    let x = 1 + (next() % 5) as i32;
                    let y = -(next() as i32 & 3);
                    env.windows.post_relative_motion(hwnd, x * 256, y * 256);
                    pending.push_back(motion(x, y));
                }
                3 | 4 => {
                    let remove = action == 4;
                    let actual = api
                        .raw(hwnd, if remove { PM_REMOVE } else { 0 })
                        .map(|msg| api.read(msg.l_param));
                    let expected = if remove {
                        pending.pop_front()
                    } else {
                        pending.front().copied()
                    };
                    assert_eq!(
                        actual, expected,
                        "seed {seed}, step {step}, remove {remove}"
                    );
                }
                5 => {
                    let capacity = 48 + (next() % 3) as u32 * 40;
                    let mut remaining = capacity;
                    let mut expected = Vec::new();
                    while let Some(record) =
                        pending.front().filter(|record| record.bytes() <= remaining)
                    {
                        remaining -= record.bytes();
                        expected.push(pending.pop_front().unwrap());
                    }
                    assert_eq!(
                        api.drain(capacity),
                        expected,
                        "seed {seed}, step {step}, buffer"
                    );
                }
                _ => {}
            }
            assert_eq!(
                api.next_size(),
                pending.front().copied().map_or(0, Record::bytes),
                "seed {seed}, step {step}, next record size"
            );
        }
        if held {
            send(env, hwnd, a(), Up);
            pending.push_back(key(0x1e, BREAK, 0x41));
        }
        assert_eq!(
            api.drain(496),
            Vec::from(pending),
            "seed {seed}, final drain"
        );
        assert!(api.raw(hwnd, PM_REMOVE).is_none());
        eprintln!("Win64 raw input model matched {STEPS} steps with seed {seed}.");
    });
}
