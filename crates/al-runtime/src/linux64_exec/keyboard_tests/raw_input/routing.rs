use super::*;

#[test]
fn keyboard_raw_registration_routes_and_retires_targets() {
    raw_fixture(|env, source, api| {
        let rec = &env.recorder;
        let target = env
            .windows
            .create_window_ex(true, CreateWindowDesc::default(), rec)
            .unwrap();
        let press = key(0x1e, 0, 0x41);
        let release = key(0x1e, BREAK, 0x41);

        assert_eq!(api.register(&[device(6, 0, target)]), 1);
        send(env, source, a(), Down);
        assert!(api.raw(source, 0).is_none());
        let next = api.raw(target, PM_REMOVE).unwrap();
        assert_eq!((next.hwnd, api.read(next.l_param)), (target, press));

        // A rejected mouse update rolls back the proposed keyboard retargeting.
        assert_eq!(
            api.register(&[device(6, 0, source), device(2, APPKEYS, 0)]),
            0
        );
        send(env, source, a(), Up);
        assert!(api.raw(source, 0).is_none());
        let next = api.raw(target, PM_REMOVE).unwrap();
        assert_eq!(api.read(next.l_param), release);

        assert_eq!(api.register(&[device(6, 0, target), device(6, 0, 0)]), 1);
        tap(env, source, a());
        assert!(api.raw(target, 0).is_none());
        assert_eq!(api.raw(source, 0).unwrap().hwnd, source);
        assert_eq!(api.drain(80), [press, release]);

        assert_eq!(api.register(&[device(6, REMOVE, 0)]), 1);
        tap(env, source, a());
        assert_eq!(api.next_size(), 0);

        assert_eq!(api.register(&[device(6, 0, target)]), 1);
        send(env, source, a(), Down);
        let doomed = api.raw(target, PM_REMOVE).unwrap();
        // SAFETY: target is a live window belonging to the active synthetic guest.
        assert_eq!(unsafe { hle_destroy_window(target as _) }, 1);
        send(env, source, a(), Up);
        assert_eq!(api.next_size(), 0);
        let mut size = 0;
        assert_eq!(
            api.data(doomed.l_param, RID_INPUT, None, &mut size),
            u32::MAX
        );
        assert_eq!(api.register(&[device(6, 0, target)]), 0);
        tap(env, source, a());
        assert_eq!(api.next_size(), 0);
    });
}

#[derive(Clone, Copy)]
enum SourceDestroy {
    RemovedMake,
    PendingMake,
    Released,
}

fn check_source_destroy(mode: SourceDestroy) {
    raw_fixture(|env, source, api| {
        let target = env
            .windows
            .create_window_ex(true, CreateWindowDesc::default(), &env.recorder)
            .unwrap();
        assert_eq!(api.register(&[device(6, NOLEGACY, target)]), 1);
        send(env, source, a(), Down);
        let make = key(0x1e, 0, 0x41);
        let release = key(0x1e, BREAK, 0x41);
        let expected = match mode {
            SourceDestroy::RemovedMake => {
                let msg = api.raw(target, PM_REMOVE).unwrap();
                assert_eq!(api.read(msg.l_param), make);
                api.finish(&msg);
                vec![release]
            }
            SourceDestroy::PendingMake => vec![make, release],
            SourceDestroy::Released => {
                send(env, source, a(), Up);
                vec![make, release]
            }
        };
        // SAFETY: source belongs to the active synthetic guest and target is a separate window.
        assert_eq!(unsafe { hle_destroy_window(source as _) }, 1);
        assert!(api.raw(source, PM_REMOVE).is_none());
        assert_eq!(api.raw(target, 0).unwrap().hwnd, target);
        assert_eq!(api.drain(120), expected);
        assert!(api.raw(target, PM_REMOVE).is_none());
        assert_eq!(api.next_size(), 0);
    });
}

#[test]
fn keyboard_raw_source_destroy_after_removed_make() {
    check_source_destroy(SourceDestroy::RemovedMake);
}

#[test]
fn keyboard_raw_source_destroy_with_pending_make() {
    check_source_destroy(SourceDestroy::PendingMake);
}

#[test]
fn keyboard_raw_source_destroy_after_release() {
    check_source_destroy(SourceDestroy::Released);
}

#[test]
fn keyboard_raw_registration_does_not_outlive_window() {
    raw_fixture(|env, _, api| {
        type Query = unsafe extern "win64" fn(*mut c_void, *mut u32, u32) -> u32;
        let address = hle_target_addr_for_symbol("user32.dll", "GetRegisteredRawInputDevices")
            .unwrap() as usize;
        // SAFETY: address resolves to the User32 export with the stated Win64 ABI.
        let query = unsafe { std::mem::transmute::<usize, Query>(address) };
        let count = || {
            let mut size = u32::MAX;
            // SAFETY: NULL requests a count, and size is one writable UINT.
            assert_eq!(
                unsafe { query(ptr::null_mut(), &mut size, size_of::<Device>() as u32) },
                0
            );
            size
        };
        assert_eq!(api.register(&[device(2, 0, 0)]), 1);
        for direct in [true, false] {
            let hwnd = env
                .windows
                .create_window_ex(true, CreateWindowDesc::default(), &env.recorder)
                .unwrap();
            let keyboard = || device(6, NOLEGACY, hwnd);

            if direct {
                // Force the old interleaving without depending on thread timing:
                // early notification, registration of the live target, then teardown.
                default_os_ext().engine_ui.note_window_destroyed(hwnd);
            }
            assert_eq!(api.register(&[keyboard()]), 1);
            assert_eq!(count(), 2);

            if direct {
                assert!(env.windows.destroy_window(hwnd, &env.recorder));
            } else {
                // SAFETY: hwnd belongs to this active synthetic guest.
                assert_eq!(unsafe { hle_destroy_window(hwnd as _) }, 1);
            }
            assert_eq!(
                count(),
                1,
                "the focus-following mouse is the only registration left"
            );
            assert_eq!(api.register(&[keyboard()]), 0);
            assert_eq!(count(), 1);
        }
    });
}

fn classic_move(env: &LinuxExecEnv, hwnd: u64) {
    post_virtual_mouse_message(
        &env.windows,
        &default_os_ext().godot_batch3,
        hwnd,
        WM_MOUSEMOVE,
        0,
        (3, 5),
    );
}

fn key_polling(down: bool) {
    // SAFETY: Both User32 calls read the active synthetic guest's A state.
    let (sync, asynchronous) = unsafe { (hle_get_key_state(0x41), hle_get_async_key_state(0x41)) };
    assert_eq!(sync < 0, down, "GetKeyState(A)");
    assert_eq!(asynchronous < 0, down, "GetAsyncKeyState(A)");
}

#[test]
fn keyboard_raw_full_queue_keeps_classic_fallback_until_release() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(6, NOLEGACY, 0)]), 1);
        const PENDING_RECORDS: usize = 1024;
        const RECORDS_PER_READ: usize = 12;
        let b = host(0x42, 0x30, Some('b'));
        for _ in 0..PENDING_RECORDS / 2 {
            tap(env, hwnd, b);
        }

        let classic_make = |repeat| {
            let msg = api.peek(hwnd, WM_KEYDOWN, WM_KEYUP, PM_REMOVE).unwrap();
            let bits = if repeat { 0x401e_0001 } else { 0x001e_0001 };
            assert_eq!(
                (msg.message, msg.w_param, msg.l_param),
                (WM_KEYDOWN, 0x41, bits)
            );
            key_polling(true);
            // SAFETY: msg is an initialized classic key message from this guest.
            assert_ne!(unsafe { hle_translate_message(&msg) }, 0);
            let ch = api.peek(hwnd, WM_CHAR, WM_CHAR, PM_REMOVE).unwrap();
            assert_eq!(ch.w_param, u64::from(b'a'));
        };
        send(env, hwnd, a(), Down);
        classic_make(false);

        let records = (0..PENDING_RECORDS)
            .step_by(RECORDS_PER_READ)
            .flat_map(|_| api.drain(RECORDS_PER_READ as u32 * 40))
            .collect::<Vec<_>>();
        assert_eq!(records.len(), PENDING_RECORDS);
        assert!(records
            .chunks_exact(2)
            .all(|pair| pair == [key(0x30, 0, 0x42), key(0x30, BREAK, 0x42)]));
        send(env, hwnd, a(), Repeat);
        classic_make(true);
        send(env, hwnd, a(), Up);
        let up = api.peek(hwnd, WM_KEYDOWN, WM_KEYUP, PM_REMOVE).unwrap();
        assert_eq!(
            (up.message, up.w_param, up.l_param),
            (WM_KEYUP, 0x41, 0xc01e_0001)
        );
        key_polling(false);
        assert_eq!(api.next_size(), 0);
        assert!(api.raw(hwnd, PM_REMOVE).is_none());

        tap(env, hwnd, a());
        assert_eq!(api.drain(80), [key(0x1e, 0, 0x41), key(0x1e, BREAK, 0x41)]);
        assert!(api.peek(hwnd, WM_KEYDOWN, 0x109, PM_REMOVE).is_none());
    });
}

#[test]
fn keyboard_raw_orphan_repeat_respects_nolegacy() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(6, NOLEGACY, 0)]), 1);
        for (action, down) in [(Repeat, true), (Up, false)] {
            send(env, hwnd, a(), action);
            key_polling(down);
            assert!(api.peek(hwnd, WM_KEYDOWN, 0x109, PM_REMOVE).is_none());
            assert!(api.raw(hwnd, PM_REMOVE).is_none());
            assert_eq!(api.next_size(), 0);
        }
    });
}

#[test]
fn keyboard_raw_nolegacy_stays_with_each_press_and_device_class() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(2, 0, 0), device(6, NOLEGACY, 0)]), 1);
        env.windows.raw_pointer_focus(hwnd, true);
        let no_classic_key = || assert!(api.peek(hwnd, WM_KEYDOWN, 0x109, PM_REMOVE).is_none());
        let has_classic_move = || {
            api.peek(hwnd, WM_MOUSEMOVE, WM_MOUSEMOVE, PM_REMOVE)
                .is_some()
        };

        send(env, hwnd, a(), Down);
        key_polling(true);
        classic_move(env, hwnd);
        assert!(has_classic_move());
        no_classic_key();
        let raw_press = api.raw(hwnd, PM_REMOVE).unwrap();
        assert_eq!(api.read(raw_press.l_param), key(0x1e, 0, 0x41));
        api.finish(&raw_press);
        assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        send(env, hwnd, a(), Repeat);
        send(env, hwnd, a(), Up);
        key_polling(false);
        no_classic_key();
        assert_eq!(api.drain(120), [key(0x1e, 0, 0x41), key(0x1e, BREAK, 0x41)]);

        assert_eq!(api.register(&[device(2, NOLEGACY, 0)]), 1);
        classic_move(env, hwnd);
        assert!(!has_classic_move());
        send(env, hwnd, a(), Down);
        let press = api.peek(hwnd, WM_KEYDOWN, WM_KEYUP, PM_REMOVE).unwrap();
        assert_eq!((press.message, press.w_param), (WM_KEYDOWN, 0x41));
        key_polling(true);
        // SAFETY: press is the initialized legacy key MSG just removed from this guest.
        assert_ne!(unsafe { hle_translate_message(&press) }, 0);
        assert_eq!(
            api.peek(hwnd, WM_CHAR, WM_CHAR, PM_REMOVE).unwrap().w_param,
            u64::from(b'a')
        );
        let raw_press = api.raw(hwnd, PM_REMOVE).unwrap();
        assert_eq!(api.read(raw_press.l_param), key(0x1e, 0, 0x41));
        api.finish(&raw_press);
        assert_eq!(api.register(&[device(6, NOLEGACY, hwnd)]), 1);
        for (action, message) in [(Repeat, WM_KEYDOWN), (Up, WM_KEYUP)] {
            send(env, hwnd, a(), action);
            let next = api.peek(hwnd, WM_KEYDOWN, WM_KEYUP, PM_REMOVE).unwrap();
            assert_eq!((next.message, next.w_param), (message, 0x41));
        }
        key_polling(false);
        no_classic_key();
        assert_eq!(api.drain(120), [key(0x1e, 0, 0x41), key(0x1e, BREAK, 0x41)]);

        send(env, hwnd, a(), Held);
        key_polling(true);
        send(env, hwnd, a(), Repeat);
        send(env, hwnd, a(), Up);
        key_polling(false);
        assert_eq!(api.next_size(), 0);
        no_classic_key();
        send(env, hwnd, a(), Held);
        send(env, hwnd, a(), Reset);
        key_polling(false);
        assert_eq!(api.next_size(), 0);
        no_classic_key();
    });
}

#[test]
fn keyboard_raw_extended_and_layout_press_identity() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        tap(env, hwnd, host(163, 0xe01d, None));
        tap(env, hwnd, host(97, 0x004f, Some('1')));
        tap(env, hwnd, host(19, 0xe11d, None));
        assert_eq!(
            api.drain(240),
            [
                key(0x1d, E0, 17),
                key(0x1d, E0 | BREAK, 17),
                key(0x4f, 0, 97),
                key(0x4f, BREAK, 97),
                key(0x1d, E1, 19),
                key(0x1d, E1 | BREAK, 19),
            ]
        );

        let z = HostKey {
            layout: 0x407,
            ..host(90, 21, Some('z'))
        };
        let y = host(89, 21, Some('y'));
        send(env, hwnd, z, Down);
        send(env, hwnd, y, Layout);
        send(env, hwnd, y, Repeat);
        send(env, hwnd, y, Up);
        assert_eq!(
            api.drain(120),
            [key(21, 0, 90), key(21, 0, 90), key(21, BREAK, 90)]
        );
        tap(env, hwnd, y);
        assert_eq!(api.drain(80), [key(21, 0, 89), key(21, BREAK, 89)]);
    });
}

#[test]
fn keyboard_raw_altgr_reports_only_physical_edges() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        let altgr = HostKey {
            layout: 0x407,
            altgr: true,
            ..host(165, 0xe038, None)
        };
        let ctrl = HostKey {
            layout: 0x407,
            ..host(162, 0x1d, None)
        };
        for ctrl_first in [true, false] {
            send(env, hwnd, altgr, Down);
            send(env, hwnd, ctrl, Down);
            let releases = if ctrl_first {
                [ctrl, altgr]
            } else {
                [altgr, ctrl]
            };
            for released in releases {
                send(env, hwnd, released, Up);
            }
            let mut alt_release = key(0x38, E0 | BREAK, 18);
            if ctrl_first {
                // Alt becomes the system key again after the physical Ctrl release.
                alt_release = Record::Key {
                    scan: 0x38,
                    flags: E0 | BREAK,
                    vk: 18,
                    message: 0x105,
                };
            }
            let ctrl_release = key(0x1d, BREAK, 17);
            let tail = if ctrl_first {
                [ctrl_release, alt_release]
            } else {
                [alt_release, ctrl_release]
            };
            assert_eq!(
                api.drain(160),
                [key(0x38, E0, 18), key(0x1d, 0, 17), tail[0], tail[1]]
            );
            assert_eq!(
                api.next_size(),
                0,
                "a synthetic Ctrl must not become a raw event"
            );
        }
    });
}

#[test]
fn keyboard_raw_focus_visibility_and_guest_change() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        send(env, hwnd, a(), Down);
        let press = api.raw(hwnd, PM_REMOVE).unwrap();
        assert_eq!(api.read(press.l_param), key(0x1e, 0, 0x41));
        // SAFETY: hwnd belongs to the active synthetic guest, and zero means SW_HIDE.
        assert_ne!(unsafe { hle_show_window(hwnd as _, 0) }, 0);
        send(env, hwnd, a(), Up);
        send(env, hwnd, a(), Reset);
        tap(env, hwnd, a());
        assert_eq!(api.drain(80), [key(0x1e, BREAK, 0x41)]);

        // SAFETY: hwnd is still a live synthetic window, and 5 means SW_SHOW.
        unsafe { hle_show_window(hwnd as _, 5) };
        tap(env, hwnd, a());
        assert_eq!(api.drain(80), [key(0x1e, 0, 0x41), key(0x1e, BREAK, 0x41)]);

        default_os_ext().attach_windows(Arc::new(WindowRuntime::new()));
        let mut size = 0;
        assert_eq!(
            api.data(press.l_param, RID_INPUT, None, &mut size),
            u32::MAX
        );
        assert_eq!(api.next_size(), 0);
        default_os_ext().attach_windows(Arc::clone(&env.windows));
        tap(env, hwnd, a());
        assert_eq!(
            api.next_size(),
            0,
            "reattached guest has no keyboard registration"
        );
    });
}

#[test]
fn keyboard_raw_altgr_classic_ctrl_release_survives_registration_change() {
    raw_fixture(|env, hwnd, api| {
        let altgr = HostKey {
            layout: 0x407,
            altgr: true,
            ..host(165, 0xe038, None)
        };
        let ctrl = HostKey {
            layout: 0x407,
            ..host(162, 0x1d, None)
        };
        let classic = || {
            std::iter::from_fn(|| api.peek(hwnd, WM_KEYDOWN, 0x105, PM_REMOVE))
                .map(|msg| (msg.message, msg.w_param))
                .collect::<Vec<_>>()
        };
        assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        send(env, hwnd, altgr, Down);
        assert_eq!(classic(), [(WM_KEYDOWN, 17), (WM_KEYDOWN, 18)]);
        let raw_press = api.raw(hwnd, PM_REMOVE).unwrap();
        assert_eq!(api.read(raw_press.l_param), key(0x38, E0, 18));
        api.finish(&raw_press);
        assert_eq!(api.register(&[device(6, NOLEGACY, 0)]), 1);
        send(env, hwnd, ctrl, Down);
        assert!(classic().is_empty());
        send(env, hwnd, altgr, Up);
        assert_eq!(classic(), [(WM_KEYUP, 17), (WM_KEYUP, 18)]);
        send(env, hwnd, ctrl, Up);
        assert!(classic().is_empty());
        assert_eq!(
            api.drain(160),
            [
                key(0x1d, 0, 17),
                key(0x38, E0 | BREAK, 18),
                key(0x1d, BREAK, 17)
            ]
        );

        send(env, hwnd, altgr, Down);
        assert!(classic().is_empty());
        let raw_press = api.raw(hwnd, PM_REMOVE).unwrap();
        assert_eq!(api.read(raw_press.l_param), key(0x38, E0, 18));
        api.finish(&raw_press);
        assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        send(env, hwnd, ctrl, Down);
        send(env, hwnd, ctrl, Up);
        assert_eq!(classic(), [(WM_KEYDOWN, 17), (WM_KEYUP, 17)]);
        send(env, hwnd, altgr, Up);
        assert!(classic().is_empty());
        let altgr_break = Record::Key {
            scan: 0x38,
            flags: E0 | BREAK,
            vk: 18,
            message: 0x105,
        };
        assert_eq!(
            api.drain(160),
            [key(0x1d, 0, 17), key(0x1d, BREAK, 17), altgr_break]
        );
    });
}
