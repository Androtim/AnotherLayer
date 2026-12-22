use super::*;

#[test]
fn keyboard_translation_requires_an_explicit_call() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (env, _arena) = tests::xinput_catalog_fixture(AudioInputComBridge::new);
    *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
    let _active = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    let _thread = GuestThreadGuard::enter(&env.input_runtime, true);
    let hwnd = env
        .windows
        .create_window_ex(true, CreateWindowDesc::default(), &env.recorder)
        .unwrap();
    let peek = |lo, hi, flags| {
        let mut out = std::mem::MaybeUninit::uninit();
        // SAFETY: Peek writes the entire MSG when it succeeds.
        unsafe {
            (hle_peek_message_w(out.as_mut_ptr(), hwnd as _, lo, hi, flags) != 0)
                .then(|| out.assume_init())
        }
    };
    for translate in [false, true] {
        assert!(env.windows.post_message(hwnd, 0x100, 65, 0x1e0001));
        assert!(env.windows.post_message(hwnd, 0x101, 65, 0xc01e0001));
        for id in [0x100, 0x101] {
            assert_eq!(peek(id, id, 0).unwrap().w_param, 65);
            assert_eq!(peek(id, id, 0).unwrap().message, id);
            let key = peek(id, id, PM_REMOVE).unwrap();
            // SAFETY: Pointers refer to initialized messages for the call.
            unsafe {
                hle_dispatch_message_w(&key);
                if translate {
                    let copy = ptr::read(&key);
                    assert_ne!(hle_translate_message(&copy), 0);
                    assert_eq!(
                        (copy.hwnd, copy.message, copy.w_param, copy.l_param),
                        (hwnd, id, 65, key.l_param)
                    );
                }
            }
        }
        if translate {
            let text = peek(0x102, 0x102, PM_REMOVE).unwrap();
            assert_eq!(
                (text.hwnd, text.w_param, text.l_param),
                (hwnd, 97, 0x1e0001)
            );
            // SAFETY: The MSG remains valid for the call.
            assert_eq!(unsafe { hle_translate_message(&text) }, 0);
        }
        assert!(peek(0x100, 0x107, 0).is_none());
    }
    for (id, vk) in [
        (0x100, 37),
        (0x100, 112),
        (0x104, 121),
        (0x105, 121),
        (0x104, 66),
    ] {
        assert!(env.windows.post_message(hwnd, id, vk, 0x20300001));
        let key = peek(id, id, PM_REMOVE).unwrap();
        // SAFETY: The call only reads the local MSG.
        assert_ne!(unsafe { hle_translate_message(&key) }, 0);
    }
    assert_eq!(peek(0x100, 0x107, PM_REMOVE).unwrap().w_param, 98);
    assert!(peek(0x100, 0x107, 0).is_none());
}

#[test]
fn keyboard_ansi_roundtrip() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (env, _arena) = tests::xinput_catalog_fixture(AudioInputComBridge::new);
    *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
    let _active = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    let _thread = GuestThreadGuard::enter(&env.input_runtime, true);
    let hwnd = env
        .windows
        .create_window_ex(false, CreateWindowDesc::default(), &env.recorder)
        .unwrap();
    for unicode in ['€', 'ü', 'A', '☯', '😀'] {
        for &unit in unicode.encode_utf16(&mut [0; 2]).iter() {
            assert!(env.windows.post_message(hwnd, 0x102, unit as u64, 1));
        }
        for &byte in unicode.encode_utf8(&mut [0; 4]).as_bytes() {
            for flags in [0, 0, PM_REMOVE] {
                let mut out = std::mem::MaybeUninit::uninit();
                // SAFETY: Successful PeekMessageA writes one entire MSG.
                unsafe {
                    assert_ne!(
                        hle_peek_message_a(out.as_mut_ptr(), hwnd as _, 0x102, 0x102, flags),
                        0
                    );
                    assert_eq!(out.assume_init().w_param, u64::from(byte));
                }
            }
        }
        assert!(env
            .windows
            .peek_message_a(hwnd, 0x102, 0x102, 0, &env.recorder)
            .is_none());
    }
}

use al_rhi::wsi_presenter::{HostKey, KeyAction::*};

fn host(vkey: u16, scan: u16, text: Option<char>) -> HostKey {
    HostKey {
        vkey,
        scan,
        action: Down,
        layout: 0x409,
        text,
        dead: false,
        altgr: false,
        locks: 0,
    }
}

fn run_keyboard(test: impl FnOnce(&LinuxExecEnv, u64)) {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (env, _arena) = tests::xinput_catalog_fixture(AudioInputComBridge::new);
    *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
    let _active = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    let _thread = GuestThreadGuard::enter(&env.input_runtime, true);
    let hwnd = env
        .windows
        .create_window_ex(
            true,
            CreateWindowDesc {
                style: 0x10000000,
                ..Default::default()
            },
            &env.recorder,
        )
        .unwrap();
    struct ResetLayout;
    impl Drop for ResetLayout {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_final_a_m
                .detach_runtime_hooks();
        }
    }
    let _reset = ResetLayout;
    test(&env, hwnd);
}

fn get(hwnd: u64, flags: u32) -> Option<Win64Msg> {
    let mut msg = std::mem::MaybeUninit::uninit();
    // SAFETY: Successful PeekMessageW initializes a complete MSG.
    unsafe {
        (hle_peek_message_w(msg.as_mut_ptr(), hwnd as _, 0x100, 0x109, flags) != 0)
            .then(|| msg.assume_init())
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
#[repr(C)]
struct RawKeyboardRegistration {
    usage_page: u16,
    usage: u16,
    flags: u32,
    target: u64,
}

fn check_keyboard_raw_a_edges(registered: bool) {
    use al_hle::{
        win64_os_ext::{default_os_ext, godot_user32_batch6::VIRTUAL_RAW_KEYBOARD_HANDLE},
        window::WM_INPUT,
    };

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputheader
    const HEADER_BYTES: u32 = 24;
    const RIM_TYPEKEYBOARD: u32 = 1;
    const RIM_INPUT: u64 = 0;
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawkeyboard
    const KEYBOARD_BYTES: u32 = 16;
    const RI_KEY_BREAK: u16 = 1;
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputdata
    const RID_INPUT: u32 = 0x1000_0003;
    const PACKET_BYTES: u32 = HEADER_BYTES + KEYBOARD_BYTES;
    const WM_CHAR: u32 = 0x0102;

    run_keyboard(|env, hwnd| {
        let ui = &default_os_ext().engine_ui;
        ui.attach_windows(Arc::clone(&env.windows));
        struct DetachRawInput;
        impl Drop for DetachRawInput {
            fn drop(&mut self) {
                default_os_ext().engine_ui.detach_runtime_hooks();
            }
        }
        let _detach = DetachRawInput;

        let resolve = |symbol| hle_target_addr_for_symbol("user32.dll", symbol).unwrap();
        // SAFETY: Each address resolves to the named User32 export with the stated Win64 ABI.
        let register: unsafe extern "win64" fn(*const c_void, u32, u32) -> i32 =
            unsafe { std::mem::transmute(resolve("RegisterRawInputDevices")) };
        let peek: unsafe extern "win64" fn(*mut Win64Msg, *mut c_void, u32, u32, u32) -> i32 =
            unsafe { std::mem::transmute(resolve("PeekMessageW")) };
        let translate: unsafe extern "win64" fn(*const Win64Msg) -> i32 =
            unsafe { std::mem::transmute(resolve("TranslateMessage")) };
        let raw_data: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *mut c_void,
            *mut u32,
            u32,
        ) -> u32 = unsafe { std::mem::transmute(resolve("GetRawInputData")) };
        if registered {
            let keyboard = RawKeyboardRegistration {
                usage_page: 1,
                usage: 6,
                flags: 0,
                target: 0,
            };
            // SAFETY: The record is one aligned Win64 RAWINPUTDEVICE with a valid size.
            let status = unsafe {
                register(
                    (&keyboard as *const RawKeyboardRegistration).cast(),
                    1,
                    std::mem::size_of::<RawKeyboardRegistration>() as u32,
                )
            };
            assert_ne!(status, 0, "keyboard registration failed");
            eprintln!("RegisterRawInputDevices returned {status} for the foreground keyboard");
        }

        let a = host(0x41, 0x1e, Some('a'));
        post_keyboard(env, hwnd, a);
        post_keyboard(env, hwnd, HostKey { action: Up, ..a });

        let next = |first, last| {
            let mut out = std::mem::MaybeUninit::uninit();
            // SAFETY: Successful PeekMessageW initializes a complete MSG in out.
            unsafe {
                (peek(out.as_mut_ptr(), hwnd as _, first, last, PM_REMOVE) != 0)
                    .then(|| out.assume_init())
            }
        };
        let down = next(WM_KEYDOWN, WM_KEYUP).expect("classic A key down");
        let up = next(WM_KEYDOWN, WM_KEYUP).expect("classic A key up");
        assert_eq!(
            (down.hwnd, down.message, down.w_param, down.l_param),
            (hwnd, WM_KEYDOWN, 0x41, 0x001e_0001)
        );
        assert_eq!(
            (up.hwnd, up.message, up.w_param, up.l_param),
            (hwnd, WM_KEYUP, 0x41, 0xc01e_0001)
        );
        // SAFETY: The local MSG is initialized and belongs to the active guest.
        assert_ne!(unsafe { translate(&down) }, 0);
        let ch = next(WM_CHAR, WM_CHAR).expect("classic translated A character");
        assert_eq!(
            (ch.hwnd, ch.w_param, ch.l_param),
            (hwnd, u64::from(b'a'), 0x001e_0001)
        );
        eprintln!(
            "registered={registered}: classic WM_KEYDOWN A, WM_KEYUP A and WM_CHAR a delivered"
        );

        let mut handles = Vec::new();
        while let Some(message) = next(WM_INPUT, WM_INPUT) {
            assert_eq!(message.hwnd, hwnd);
            assert_eq!(message.w_param, RIM_INPUT);
            assert_ne!(message.l_param, 0);
            handles.push(message.l_param);
        }
        eprintln!(
            "registered={registered}: {} WM_INPUT messages",
            handles.len()
        );
        assert_eq!(handles.len(), if registered { 2 } else { 0 });
        assert!(handles.windows(2).all(|pair| pair[0] != pair[1]));
        for (handle, (message, flags)) in handles
            .into_iter()
            .zip([(WM_KEYDOWN, 0), (WM_KEYUP, RI_KEY_BREAK)])
        {
            let handle = handle as *mut c_void;
            let mut size = 0;
            // SAFETY: A NULL output buffer queries the size of the live raw-input handle.
            assert_eq!(
                unsafe { raw_data(handle, RID_INPUT, ptr::null_mut(), &mut size, HEADER_BYTES) },
                0
            );
            assert_eq!(size, PACKET_BYTES);

            #[repr(align(8))]
            struct AlignedPacket([u8; PACKET_BYTES as usize]);
            let mut packet = AlignedPacket([0xa5; PACKET_BYTES as usize]);
            // SAFETY: packet is aligned and has the queried capacity.
            assert_eq!(
                unsafe {
                    raw_data(
                        handle,
                        RID_INPUT,
                        packet.0.as_mut_ptr().cast(),
                        &mut size,
                        HEADER_BYTES,
                    )
                },
                PACKET_BYTES
            );
            let bytes = packet.0;
            let u16_at = |offset| u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
            let u32_at = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let u64_at = |offset| u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            assert_eq!(
                (u32_at(0), u32_at(4), u64_at(8), u64_at(16)),
                (
                    RIM_TYPEKEYBOARD,
                    PACKET_BYTES,
                    VIRTUAL_RAW_KEYBOARD_HANDLE as u64,
                    RIM_INPUT
                ),
                "RAWINPUTHEADER for message {message:#x}"
            );
            assert_eq!(
                (
                    u16_at(24),
                    u16_at(26),
                    u16_at(28),
                    u16_at(30),
                    u32_at(32),
                    u32_at(36)
                ),
                (0x1e, flags, 0, 0x41, message, 0),
                "RAWKEYBOARD for message {message:#x}"
            );
        }
    });
}

#[test]
fn keyboard_raw_registered_a_edges() {
    check_keyboard_raw_a_edges(true);
}

#[test]
fn keyboard_raw_unregistered_a_edges() {
    check_keyboard_raw_a_edges(false);
}

#[test]
fn keyboard_host_snapshot_and_dequeue() {
    run_keyboard(|env, w| {
        let shift = host(160, 42, None);
        let a = host(65, 30, Some('A'));
        for k in [
            shift,
            a,
            HostKey { action: Up, ..a },
            HostKey {
                action: Up,
                ..shift
            },
        ] {
            post_keyboard(env, w, k)
        }
        // SAFETY: These ABI calls read only local messages and the active guest.
        unsafe {
            for _ in 0..2 {
                assert_eq!(get(w, 0).unwrap().w_param, 16);
                assert_eq!(hle_get_key_state(16), 0);
            }
            assert_eq!(get(w, 1).unwrap().w_param, 16);
            assert!(hle_get_key_state(16) < 0);
            let mut first = std::mem::MaybeUninit::uninit();
            assert_ne!(
                hle_get_message_w(first.as_mut_ptr(), w as _, 0x100, 0x100),
                0
            );
            let first = first.assume_init();
            assert_eq!(first.w_param, 65);
            assert!(hle_get_key_state(160) < 0);
            assert!(hle_get_key_state(65) < 0);
            for _ in 0..2 {
                assert_eq!(get(w, 1).unwrap().message, 0x101);
            }
            assert_eq!(hle_get_key_state(16), 0);
            assert_eq!(hle_get_key_state(65), 0);
            assert!(get(w, 1).is_none());
            assert_ne!(hle_translate_message(&first), 0);
            assert_eq!(get(w, 1).unwrap().w_param, 65);
            assert!(get(w, 1).is_none());
        }
    })
}

#[test]
fn keyboard_host_system_and_unicode() {
    run_keyboard(|env, w| {
        let alt = host(164, 56, None);
        let b = host(66, 48, Some('b'));
        for k in [
            alt,
            b,
            HostKey { action: Up, ..b },
            HostKey { action: Up, ..alt },
            host(121, 68, None),
        ] {
            post_keyboard(env, w, k)
        }
        for (msg, bits) in [
            (0x104, 0x20380001),
            (0x104, 0x20300001),
            (0x105, 0xe0300001),
            (0x105, 0xe0380001),
            (0x104, 0x440001),
        ] {
            let key = get(w, 1).unwrap();
            assert_eq!((key.message, key.l_param), (msg, bits));
            // SAFETY: The local MSG is valid for this call.
            assert_ne!(unsafe { hle_translate_message(&key) }, 0);
        }
        let text = get(w, 1).unwrap();
        assert_eq!((text.message, text.w_param), (0x106, 98));
        post_keyboard(env, w, host(65, 30, Some('😀')));
        let key = get(w, 1).unwrap();
        // SAFETY: The local MSG is valid for this call.
        assert_ne!(unsafe { hle_translate_message(&key) }, 0);
        assert_eq!(get(w, 1).unwrap().w_param, 0xd83d);
        assert_eq!(get(w, 1).unwrap().w_param, 0xde00);
    })
}

#[test]
fn keyboard_host_layout_and_activation() {
    run_keyboard(|env, w| {
        let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
        let de = HostKey {
            layout: 0x407,
            ..host(90, 21, Some('z'))
        };
        post_keyboard(
            env,
            w,
            HostKey {
                action: Layout,
                ..de
            },
        );
        assert_eq!(api.get_keyboard_layout(0) as usize, 0x04070407);
        assert_eq!(
            api.activate_keyboard_layout(0x04090409usize as _, 0) as usize,
            0x04070407
        );
        post_keyboard(env, w, de);
        let y = get(w, 1).unwrap();
        assert_eq!(y.w_param, 89);
        // SAFETY: MSG is readable; the guest has an explicit US override.
        assert_ne!(unsafe { hle_translate_message(&y) }, 0);
        assert_eq!(get(w, 1).unwrap().w_param, 121);
    })
}

#[test]
fn keyboard_layout_queries_follow_host_until_activation() {
    run_keyboard(|env, w| {
        use al_hle::win64_os_ext::{default_os_ext, godot_user32_batch6};

        let api = &default_os_ext().godot_user32_final_a_m;
        let scan_addr = hle_target_addr_for_symbol("user32.dll", "VkKeyScanExW").unwrap();
        let name_addr = hle_target_addr_for_symbol("user32.dll", "GetKeyboardLayoutNameW").unwrap();
        // SAFETY: These resolved User32 exports have the corresponding Win64 signatures.
        let scan: unsafe extern "win64" fn(u16, *mut c_void) -> i16 =
            unsafe { std::mem::transmute(scan_addr) };
        let name: unsafe extern "win64" fn(*mut u16) -> i32 =
            unsafe { std::mem::transmute(name_addr) };
        let check = |hkl, expected: Option<&[u8; 9]>, mapped| {
            assert_eq!(api.get_keyboard_layout(0) as usize, hkl);
            let mut klid = [0xAAAA; 9];
            // SAFETY: The buffer has nine writable UTF-16 units.
            let status = unsafe { name(klid.as_mut_ptr()) };
            if let Some(expected) = expected {
                assert_eq!(status, 1);
                assert_eq!(klid, expected.map(u16::from));
            } else {
                assert_eq!(status, 0);
                assert_eq!(godot_user32_batch6::thread_last_error(), 1168);
                assert_eq!(klid, [0xAAAA; 9]);
            }
            // SAFETY: A NULL HKL selects the calling guest's active layout.
            assert_eq!(unsafe { scan('@' as u16, ptr::null_mut()) }, mapped);
        };
        let report_layout = |layout| {
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Layout,
                    layout,
                    ..host(0, 0, None)
                },
            );
        };

        check(0x0409_0409, Some(b"00000409\0"), 0x0132);
        for unknown in [0, u16::MAX] {
            report_layout(0x0407);
            check(0x0407_0407, Some(b"00000407\0"), 0x0651);
            report_layout(unknown);
            check(0, None, -1);
            // SAFETY: The explicit DE HKL is an opaque handle.
            assert_eq!(unsafe { scan('@' as u16, 0x0407_0407usize as _) }, 0x0651);
        }
        report_layout(0x0407);
        check(0x0407_0407, Some(b"00000407\0"), 0x0651);
        assert_eq!(
            api.activate_keyboard_layout(0x040C_040Cusize as _, 0) as usize,
            0x0407_0407
        );
        check(0x040C_040C, Some(b"0000040C\0"), 0x0630);
        report_layout(0x0409);
        check(0x040C_040C, Some(b"0000040C\0"), 0x0630);
    });
}

#[test]
fn keyboard_host_reset_discards_accent_and_repeat() {
    run_keyboard(|env, w| {
        let dead = HostKey {
            dead: true,
            layout: 0x407,
            ..host(0xdd, 13, Some('´'))
        };
        post_keyboard(env, w, dead);
        // SAFETY: Every MSG reference lives through the call.
        unsafe {
            hle_translate_message(&get(w, 1).unwrap());
            assert_eq!(get(w, 1).unwrap().message, 0x103);
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Reset,
                    ..dead
                },
            );
            let e = HostKey {
                layout: 0x407,
                ..host(69, 18, Some('e'))
            };
            post_keyboard(env, w, e);
            hle_translate_message(&get(w, 1).unwrap());
            assert_eq!(get(w, 1).unwrap().w_param, 101);
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Repeat,
                    ..e
                },
            );
            post_keyboard(env, w, HostKey { action: Reset, ..e });
            assert!(get(w, 1).is_none());
        }
    })
}

#[test]
fn keyboard_host_locks_follow_dequeue() {
    run_keyboard(|env, w| {
        for (vk, scan, bit) in [(20, 58, 1), (144, 69, 2), (145, 70, 4)] {
            let key = HostKey {
                locks: bit - 1,
                ..host(vk, scan, None)
            };
            post_keyboard(env, w, key);
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Locks,
                    locks: bit * 2 - 1,
                    ..key
                },
            );
            post_keyboard(env, w, HostKey { action: Up, ..key });
            // SAFETY: ABI reads the active guest snapshot.
            unsafe {
                assert_eq!(hle_get_key_state(vk.into()) & 1, 0);
                assert_eq!(get(w, 1).unwrap().w_param, u64::from(vk));
                assert_eq!(hle_get_key_state(vk.into()) as u16, 0x8001);
                assert_eq!(get(w, 1).unwrap().message, 0x101);
                assert_eq!(hle_get_key_state(vk.into()), 1);
            }
        }
        let a = HostKey {
            locks: 7,
            layout: 0,
            ..host(65, 30, None)
        };
        let shift = HostKey {
            locks: 7,
            ..host(161, 54, None)
        };
        for key in [a, HostKey { action: Up, ..a }, shift, a] {
            post_keyboard(env, w, key)
        }
        for _ in 0..4 {
            // SAFETY: Message remains readable for the call.
            unsafe {
                hle_translate_message(&get(w, 1).unwrap());
            }
        }
        assert_eq!(get(w, 1).unwrap().w_param, 65);
        assert_eq!(get(w, 1).unwrap().w_param, 97);
    })
}

#[test]
fn keyboard_host_old_epoch_composes_without_affecting_new_focus() {
    run_keyboard(|env, w| {
        let dead = HostKey {
            dead: true,
            layout: 0x407,
            ..host(0xdd, 13, Some('´'))
        };
        let e = HostKey {
            layout: 0x407,
            ..host(69, 18, Some('e'))
        };
        for key in [
            dead,
            e,
            HostKey { action: Reset, ..e },
            dead,
            HostKey {
                action: Layout,
                ..e
            },
            e,
        ] {
            post_keyboard(env, w, key)
        }
        for _ in 0..4 {
            // SAFETY: Local MSG remains readable for this call.
            unsafe {
                hle_translate_message(&get(w, 1).unwrap());
            }
        }
        for unit in [180, 233, 180, 101] {
            assert_eq!(get(w, 1).unwrap().w_param, unit);
        }
    })
}

#[test]
fn keyboard_host_duplicate_scans_and_modifiers() {
    run_keyboard(|env, w| {
        for (a, b, generic) in [
            (host(160, 42, None), host(161, 54, None), 16),
            (host(162, 29, None), host(163, 0xe01d, None), 17),
            (host(13, 28, None), host(13, 0xe01c, None), 13),
            (
                HostKey {
                    layout: 0x407,
                    ..host(90, 21, None)
                },
                host(90, 44, None),
                90,
            ),
        ] {
            for k in [
                a,
                b,
                HostKey { action: Up, ..a },
                HostKey { action: Up, ..b },
            ] {
                post_keyboard(env, w, k)
            }
            for (i, key) in [a, b, a, b].into_iter().enumerate() {
                let msg = get(w, 1).unwrap();
                assert_eq!(msg.w_param, generic);
                assert_eq!((msg.l_param >> 16) & 255, i64::from(key.scan & 255));
                assert_eq!((msg.l_param >> 24) & 1, i64::from(key.scan > 255));
                // SAFETY: Queries inspect only the active guest.
                unsafe {
                    assert_eq!(hle_get_key_state(generic as i32) < 0, i != 3);
                    assert_eq!(
                        hle_get_key_state(b.vkey.into()) < 0,
                        i != 3 && (i >= 1 || b.vkey == a.vkey)
                    );
                }
            }
        }
    })
}

#[test]
fn keyboard_host_altgr_and_real_control() {
    run_keyboard(|env, w| {
        let menu = HostKey {
            layout: 0x407,
            altgr: true,
            ..host(165, 0xe038, None)
        };
        let euro = HostKey {
            layout: 0x407,
            altgr: true,
            ..host(69, 18, Some('€'))
        };
        for key in [
            menu,
            euro,
            HostKey { action: Up, ..euro },
            HostKey { action: Up, ..menu },
        ] {
            post_keyboard(env, w, key)
        }
        for (id, vk) in [
            (256, 17),
            (256, 18),
            (256, 69),
            (257, 69),
            (257, 17),
            (261, 18),
        ] {
            let msg = get(w, 1).unwrap();
            assert_eq!((msg.message, msg.w_param), (id, vk));
            // SAFETY: The local MSG is valid for this call.
            unsafe {
                hle_translate_message(&msg);
            }
        }
        let text = get(w, 1).unwrap();
        assert_eq!((text.message, text.w_param), (258, 0x20ac));
        let ctrl = host(163, 0xe01d, None);
        for key in [ctrl, menu, HostKey { action: Up, ..menu }] {
            post_keyboard(env, w, key)
        }
        for vk in [17, 18, 18] {
            assert_eq!(get(w, 1).unwrap().w_param, vk);
        }
        assert!(get(w, 0).is_none());
        // SAFETY: The original physical Ctrl is still held.
        unsafe {
            assert!(hle_get_key_state(163) < 0 && hle_get_key_state(17) < 0);
        }
    })
}

#[test]
fn keyboard_host_async_follows_press_layout_and_guard() {
    run_keyboard(|env, w| {
        let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
        let z = HostKey {
            layout: 0x407,
            ..host(90, 21, Some('z'))
        };
        post_keyboard(
            env,
            w,
            HostKey {
                action: Layout,
                ..z
            },
        );
        assert_ne!(
            api.activate_keyboard_layout(0x04090409usize as _, 0) as usize,
            0
        );
        post_keyboard(env, w, z);
        assert_ne!(
            api.activate_keyboard_layout(0x04070407usize as _, 0) as usize,
            0
        );
        // SAFETY: ABI calls inspect only the active guest's key state.
        unsafe {
            std::thread::scope(|s| {
                s.spawn(|| {
                    assert_eq!(hle_get_async_key_state(89), 0);
                })
                .join()
                .unwrap()
            });
            assert_eq!(hle_get_async_key_state(89) as u16, 0x8001);
            assert_eq!(hle_get_async_key_state(90), 0);
            assert_eq!(hle_get_key_state(89), 0);
            assert_eq!(get(w, 1).unwrap().w_param, 89);
            assert!(hle_get_key_state(89) < 0);
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Repeat,
                    ..z
                },
            );
            assert_eq!(hle_get_async_key_state(89), i16::MIN);
            post_keyboard(env, w, HostKey { action: Up, ..z });
            assert_eq!(hle_get_async_key_state(89), 0);
            assert_eq!(get(w, 1).unwrap().w_param, 89);
            assert_eq!(get(w, 1).unwrap().w_param, 89);
            assert_eq!(hle_get_key_state(89), 0);
            post_keyboard(env, w, z);
            post_keyboard(env, w, HostKey { action: Up, ..z });
            assert_eq!(hle_get_async_key_state(90), 1);
            assert_eq!(hle_get_async_key_state(90), 0);
            post_keyboard(env, w, HostKey { action: Held, ..z });
            assert_eq!(hle_get_async_key_state(90), i16::MIN);
            post_keyboard(env, w, HostKey { action: Reset, ..z });
            assert_eq!(hle_get_async_key_state(90), 0);
        }
    })
}

#[test]
fn keyboard_host_pause_numlock_messages() {
    run_keyboard(|env, w| {
        for (vk, make, expected) in [(19, 0xe11d, 0x45), (144, 0xe045, 0x145)] {
            let key = host(vk, make, None);
            post_keyboard(env, w, key);
            post_keyboard(env, w, HostKey { action: Up, ..key });
            for msg in [256, 257] {
                let key = get(w, 1).unwrap();
                assert_eq!(
                    (key.message, key.w_param, (key.l_param >> 16) & 511),
                    (msg, u64::from(vk), expected)
                );
            }
        }
    })
}

#[test]
fn keyboard_dispatch_stops_after_reentrant_destroy() {
    thread_local! {
        static CALLS:std::cell::RefCell<Vec<(u32,u64)>>=const{std::cell::RefCell::new(Vec::new())};
    }
    unsafe extern "win64" fn destroy_first(hwnd: u64, id: u32, value: u64, _: i64) -> isize {
        CALLS.with(|calls| calls.borrow_mut().push((id, value)));
        if id == 258 {
            // SAFETY: hwnd belongs to this thread's synthetic guest.
            unsafe {
                hle_destroy_window(hwnd as _);
            }
        }
        value as isize
    }
    run_keyboard(|env, w| {
        let a = env
            .windows
            .create_window_ex(false, CreateWindowDesc::default(), &env.recorder)
            .unwrap();
        for (hwnd, wide, units, first) in [
            (a, true, &[0x20ac][..], 0xe2),
            (w, false, &[0xf0, 0x9f, 0x98, 0x80][..], 0xd83d),
        ] {
            env.hwnd_procs
                .lock()
                .unwrap()
                .insert(hwnd, destroy_first as *const () as usize);
            for &w_param in units {
                let msg = Win64Msg {
                    hwnd,
                    message: 258,
                    w_param,
                    l_param: 1,
                    time: 0,
                    pt_x: 0,
                    pt_y: 0,
                    _pad0: 0,
                    _pad1: 0,
                };
                // SAFETY: The MSG is initialized and the registered procedure has the Win64 ABI.
                unsafe {
                    dispatch_message(&msg, wide);
                }
            }
            assert_eq!(
                CALLS.with(|calls| calls.take()),
                [(258, first), (WM_DESTROY, 0)]
            );
        }
    })
}

#[test]
fn keyboard_host_compacted_release_and_repress() {
    // Model the bridge's compacted stream. The original scan stays mapped
    // to Y until its Up. Only a new press may inherit the changed HKL.
    for lost_focus in [true, false] {
        run_keyboard(|env, w| {
            let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
            let z = HostKey {
                layout: 0x407,
                ..host(90, 21, Some('z'))
            };
            api.activate_keyboard_layout(0x04090409usize as _, 0);
            post_keyboard(env, w, z);
            assert_eq!(get(w, 1).unwrap().w_param, 89);
            api.activate_keyboard_layout(0x04070407usize as _, 0);
            post_keyboard(env, w, HostKey { action: Up, ..z });
            if lost_focus {
                post_keyboard(env, w, HostKey { action: Reset, ..z });
            }
            let y = HostKey {
                layout: 0x40c,
                locks: 3,
                ..host(89, 21, None)
            };
            for action in [Layout, Held] {
                post_keyboard(env, w, HostKey { action, ..y });
            }
            assert_eq!(api.get_keyboard_layout(0) as usize, 0x04070407);
            let old = get(w, 1).unwrap();
            assert_eq!((old.message, old.w_param), (0x101, 89));
            assert!(get(w, 1).is_none());
            // SAFETY: ABI calls read only the current guest's keyboard.
            unsafe {
                assert_eq!(hle_get_async_key_state(90), i16::MIN);
                assert_eq!(hle_get_key_state(89), 0);
                assert_eq!(hle_get_key_state(90), i16::MIN);
                assert_eq!(hle_get_key_state(20), 1);
                assert_eq!(hle_get_key_state(144), 1);
                post_keyboard(env, w, HostKey { action: Up, ..y });
                let up = get(w, 1).unwrap();
                assert_eq!((up.message, up.w_param), (0x101, 90));
                assert_eq!(hle_get_async_key_state(90), 0);
                assert_eq!(hle_get_key_state(90), 0);
            }
        });
    }
}

#[test]
fn keyboard_host_altgr_pairs_left_control_release() {
    let menu = HostKey {
        layout: 0x407,
        altgr: true,
        ..host(165, 0xe038, None)
    };
    for menu_first in [false, true] {
        for ctrl in [host(162, 29, None), host(163, 0xe01d, None)] {
            run_keyboard(|env, w| {
                // Keep the guest on DE even when the Ctrl fixture reports US.
                al_hle::win64_os_ext::default_os_ext()
                    .godot_user32_final_a_m
                    .activate_keyboard_layout(0x04070407usize as _, 0);
                let right = ctrl.vkey == 163;
                let scan = if right { 0x11d } else { 0x1d };
                let expect = |id, vk, make| {
                    let msg = get(w, 1).unwrap();
                    assert_eq!(
                        (msg.message, msg.w_param, (msg.l_param >> 16) & 0x1ff),
                        (id, vk, make)
                    );
                };
                if menu_first {
                    post_keyboard(env, w, menu);
                    expect(256, 17, 0x1d);
                    expect(256, 18, 0x138);
                }
                post_keyboard(env, w, ctrl);
                expect(256, 17, scan);
                if !menu_first {
                    post_keyboard(env, w, menu);
                    expect(256, 18, 0x138);
                }
                assert_eq!(env.windows.key_state(162) != 0, menu_first || !right);
                post_keyboard(env, w, HostKey { action: Up, ..menu });
                let poll = |held| {
                    for (vk, down) in [(17, held), (162, held && !right), (163, held && right)] {
                        assert_eq!(env.windows.key_state(vk) != 0, down);
                        assert_eq!(env.windows.async_key_state(vk) < 0, down);
                    }
                };
                if menu_first && right {
                    expect(257, 17, 0x1d);
                    poll(true);
                }
                expect(257, 18, 0x138);
                poll(true);
                post_keyboard(env, w, HostKey { action: Up, ..ctrl });
                expect(257, 17, scan);
                poll(false);
                assert!(get(w, 1).is_none());
            });
        }
    }
}

#[test]
fn keyboard_host_physical_left_control_released_before_altgr() {
    run_keyboard(|env, w| {
        // Keep the guest on DE even when the Ctrl fixture reports US.
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_a_m
            .activate_keyboard_layout(0x04070407usize as _, 0);
        let menu = HostKey {
            layout: 0x407,
            altgr: true,
            ..host(165, 0xe038, None)
        };
        let left = host(162, 29, None);
        post_keyboard(env, w, menu);
        post_keyboard(env, w, left);
        for (vk, scan) in [(17, 0x1d), (18, 0x138), (17, 0x1d)] {
            let msg = get(w, 1).unwrap();
            assert_eq!(
                (msg.message, msg.w_param, (msg.l_param >> 16) & 0x1ff),
                (256, vk, scan)
            );
            assert_eq!(msg.l_param & (1 << 30), 0);
        }
        assert_eq!(env.windows.async_key_state(162) as u16, 0x8001);
        post_keyboard(env, w, HostKey { action: Up, ..left });
        assert_eq!(env.windows.async_key_state(162), 0);
        assert_eq!(env.windows.key_state(162), 128);
        assert_eq!(env.windows.key_state(17), 128);
        assert!(get(w, 0).is_none());
        post_keyboard(env, w, HostKey { action: Up, ..menu });
        let release = get(w, 1).unwrap();
        assert_eq!(
            (release.message, release.w_param, release.l_param as u32),
            (257, 17, 0xc01d0001)
        );
        assert_eq!(env.windows.key_state(162), 0);
        assert_eq!(env.windows.key_state(17), 0);
        let alt = get(w, 1).unwrap();
        assert_eq!((alt.message, alt.w_param), (261, 18));
        assert!(get(w, 1).is_none());
    });
}

#[test]
fn keyboard_host_filtered_release_cannot_rewind_shift() {
    for separate in [false, true] {
        run_keyboard(|env, w| {
            let target = if separate {
                env.windows
                    .create_window_ex(true, CreateWindowDesc::default(), &env.recorder)
                    .unwrap()
            } else {
                w
            };
            let ctx = al_hle::win64_os_ext::Win64OsExtContext::new();
            ctx.godot_batch3.attach_windows(Arc::clone(&env.windows));
            let a = host(65, 30, Some('a'));
            let shift = HostKey {
                locks: 2,
                ..host(160, 42, None)
            };
            post_keyboard(env, w, a);
            post_keyboard(env, w, HostKey { action: Up, ..a });
            post_keyboard(env, target, shift);
            // SAFETY: Each filtered read has a matching message. The state
            // buffer has room for all 256 bytes and both MSGs are local.
            unsafe {
                let down = |hwnd: u64| {
                    let mut msg = std::mem::MaybeUninit::uninit();
                    assert_ne!(hle_get_message_w(msg.as_mut_ptr(), hwnd as _, 256, 256), 0);
                    msg.assume_init()
                };
                let original = down(w);
                assert_eq!(original.w_param, 65);
                assert_eq!(down(target).w_param, 16);
                assert!(hle_get_key_state(16) < 0);
                assert_eq!(get(w, 1).unwrap().message, 257);
                let mut keys = [0; 256];
                assert_ne!(ctx.godot_batch3.get_keyboard_state(keys.as_mut_ptr()), 0);
                assert_eq!((keys[16], keys[160], keys[144], keys[65]), (128, 128, 1, 0));
                assert!(hle_get_key_state(16) < 0 && hle_get_async_key_state(160) < 0);
                assert_ne!(hle_post_message_w(target as _, 256, 66, 1), 0);
                hle_translate_message(&down(target));
                assert_eq!(get(target, 1).unwrap().w_param, 66);
                hle_translate_message(&original);
                assert_eq!(get(w, 1).unwrap().w_param, 97);
                post_keyboard(
                    env,
                    target,
                    HostKey {
                        action: Up,
                        ..shift
                    },
                );
                assert_eq!(get(target, 1).unwrap().w_param, 16);
                assert_eq!(hle_get_key_state(160), 0);
                assert_eq!(hle_get_key_state(16), 0);
            }
        });
    }
}

#[test]
fn keyboard_host_explicit_altgr_after_control_release() {
    for (layout, right, vk, scan, text, system) in [
        (0x407, true, 81, 16, '@', false),
        (0, true, 69, 18, '€', false),
        (0x407, true, 69, 18, '€', false),
        (0x40c, true, 69, 18, '€', false),
        (0x407, false, 81, 16, 'q', true),
        (0x409, true, 69, 18, 'e', true),
    ] {
        run_keyboard(|env, w| {
            let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
            let hkl = layout as usize * 0x10001;
            if layout != 0 {
                api.activate_keyboard_layout(hkl as _, 0);
            }
            let ctrl = host(163, 0xe01d, None);
            let menu = if right {
                host(165, 0xe038, None)
            } else {
                host(164, 56, None)
            };
            let key = HostKey {
                layout: 0x407,
                altgr: right,
                ..host(vk, scan, Some('€'))
            };
            for k in [ctrl, menu, HostKey { action: Up, ..ctrl }] {
                post_keyboard(env, w, k);
            }
            for (id, v) in [(256, 17), (256, 18), (261, 17)] {
                let msg = get(w, 1).unwrap();
                assert_eq!((msg.message, msg.w_param), (id, v));
            }
            assert_eq!(env.windows.key_state(17), 0);
            assert_eq!(env.windows.key_state(menu.vkey as u8), 128);
            let id = if system { 260 } else { 256 };
            for action in [Down, Repeat, Up] {
                post_keyboard(env, w, HostKey { action, ..key });
                let msg = get(w, 1).unwrap();
                assert_eq!(msg.message, id + u32::from(action == Up));
                assert_eq!(msg.l_param & (1 << 29) != 0, system);
                if action != Up {
                    // SAFETY: The local message was initialized by PeekMessageW.
                    unsafe {
                        hle_translate_message(&msg);
                    }
                    let ch = get(w, 1).unwrap();
                    assert_eq!((ch.message, ch.w_param), (id + 2, text as u64));
                }
            }
            post_keyboard(env, w, HostKey { action: Up, ..menu });
            assert_eq!(get(w, 1).unwrap().message, 261);
            assert!(get(w, 1).is_none());
        });
    }
}

#[test]
fn keyboard_host_layout_change_with_altgr_held() {
    for (explicit, physical, held) in [
        (true, 0, false),
        (false, 0, false),
        (false, 162, false),
        (false, 163, true),
        (true, 162, false),
        (true, 163, false),
        (true, 162, true),
        (true, 163, true),
    ] {
        run_keyboard(|env, w| {
            let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
            let menu = HostKey {
                layout: 0x407,
                altgr: true,
                ..host(165, 0xe038, None)
            };
            let ctrl = host(physical, if physical == 163 { 0xe01d } else { 29 }, None);
            let q = host(81, 16, Some('q'));
            let take = |vk, scan| {
                let msg = get(w, 1).unwrap();
                assert_eq!((msg.w_param, (msg.l_param >> 16) & 511), (vk, scan));
                msg
            };
            post_keyboard(env, w, menu);
            assert_eq!(take(17, 29).message, 256);
            assert_eq!(take(18, 0x138).message, 256);
            let make = if physical == 163 { 0x11d } else { 29 };
            if physical != 0 {
                post_keyboard(
                    env,
                    w,
                    HostKey {
                        layout: if explicit { 0x407 } else { 0x409 },
                        ..ctrl
                    },
                );
                assert_eq!(take(17, make).message, 256);
                if !explicit {
                    assert_eq!(env.windows.key_state(162) != 0, physical == 162);
                }
            }
            if explicit {
                api.activate_keyboard_layout(0x04090409usize as _, 0);
            } else if physical == 0 {
                post_keyboard(
                    env,
                    w,
                    HostKey {
                        action: Layout,
                        ..q
                    },
                );
            }
            if physical != 0 && !held {
                post_keyboard(env, w, HostKey { action: Up, ..ctrl });
                if physical == 163 {
                    assert_eq!(take(17, make).message, 261);
                }
            }
            let down = if held { 256 } else { 260 };
            for action in [Down, Repeat, Up] {
                post_keyboard(env, w, HostKey { action, ..q });
                let msg = take(81, 16);
                assert_eq!(msg.message, down + u32::from(action == Up));
                assert_eq!(msg.l_param & (1 << 29) != 0, !held);
                assert_eq!(msg.l_param & (1 << 30) != 0, action != Down);
                for vk in [17, 162, 163] {
                    assert_eq!(
                        env.windows.key_state(vk) != 0,
                        held && (vk == 17 || u16::from(vk) == physical)
                    );
                }
                if action != Up {
                    // SAFETY: The MSG is a complete local copy from PeekMessageW.
                    unsafe {
                        hle_translate_message(&msg);
                    }
                    let ch = get(w, 1).unwrap();
                    assert_eq!((ch.message, ch.w_param), (down + 2, 113));
                    assert_eq!(ch.l_param & (1 << 29) != 0, !held);
                }
            }
            if held {
                post_keyboard(env, w, HostKey { action: Up, ..ctrl });
                if physical == 163 {
                    assert_eq!(take(17, make).message, 261);
                }
            }
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Up,
                    layout: 0x409,
                    altgr: false,
                    ..menu
                },
            );
            assert_eq!(take(17, 29).message, 257);
            assert_eq!(take(18, 0x138).message, 261);
            assert!(get(w, 1).is_none());
            for vk in [17, 18, 162, 163, 164, 165] {
                assert_eq!(env.windows.key_state(vk), 0);
                assert!(env.windows.async_key_state(vk) >= 0);
            }
        });
    }
}

#[test]
fn keyboard_key_name_export_tracks_layout() {
    run_keyboard(|_, _| {
        let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
        let addr = hle_target_addr_for_symbol("user32.dll", "GetKeyNameTextW").unwrap();
        // SAFETY: The registered GetKeyNameTextW export has this Win64 signature.
        let name: unsafe extern "win64" fn(i32, *mut u16, i32) -> i32 =
            unsafe { std::mem::transmute(addr) };
        let check = |scan: i32, expected: &str| {
            let mut out = [0xaaaa; 24];
            // SAFETY: The destination holds the declared number of UTF-16 units.
            let n = unsafe { name(scan << 16, out.as_mut_ptr(), 24) };
            assert_eq!(n as usize, expected.encode_utf16().count());
            assert_eq!(String::from_utf16(&out[..n as usize]).unwrap(), expected);
            assert_eq!(out[n as usize], 0);
        };
        for (hkl, letters) in [
            (0x04070407usize, "ZYQAW"),
            (0x04090409, "YZQAW"),
            (0x040c040c, "YWAQZ"),
        ] {
            api.activate_keyboard_layout(hkl as _, 0);
            for (scan, c) in [0x15, 0x2c, 0x10, 0x1e, 0x11]
                .into_iter()
                .zip(letters.chars())
            {
                check(scan, &c.to_string());
            }
            if hkl == 0x04070407 {
                check(26, "ü");
                check(53, "-");
            }
            check(0x11d, "Right Ctrl");
            check(0x31d, "Ctrl");
            check(0x36, "Right Shift");
            check(0x236, "Shift");
        }
        check(39, "M");
        check(50, ",");
        let mut out = [1u16; 2];
        // SAFETY: Both calls provide at most one unit of the two-unit buffer.
        unsafe {
            assert_eq!(name(0x10 << 16, out.as_mut_ptr(), 0), 0);
            assert_eq!(out, [1, 1]);
            assert_eq!(name(0x10 << 16, out.as_mut_ptr(), 1), 0);
            assert_eq!(out, [0, 1]);
        }
    });
}

#[test]
fn keyboard_host_old_release_keeps_current_altgr_level() {
    for active in [false, true] {
        run_keyboard(|env, w| {
            let menu = HostKey {
                layout: 0x407,
                altgr: true,
                ..host(165, 0xe038, None)
            };
            let old = HostKey {
                layout: 0x407,
                altgr: true,
                ..host(69, 18, Some('€'))
            };
            let q = HostKey {
                altgr: active,
                ..host(81, 16, Some('q'))
            };
            for key in [
                menu,
                old,
                HostKey {
                    action: Layout,
                    ..q
                },
                q,
                HostKey { action: Up, ..q },
            ] {
                post_keyboard(env, w, key);
            }
            for vk in [17, 18, 69, 81, 81] {
                assert_eq!(get(w, 1).unwrap().w_param, vk);
            }
            assert_eq!(env.windows.key_state(162) != 0, active);
            // The Linux bridge sends the original make metadata on release.
            post_keyboard(env, w, HostKey { action: Up, ..old });
            let up = get(w, 1).unwrap();
            assert_eq!(up.w_param, 69);
            assert_eq!(env.windows.key_state(162) != 0, active);
            assert_eq!(up.message, if active { 257 } else { 261 });
            post_keyboard(env, w, HostKey { action: Up, ..menu });
            assert_eq!(get(w, 1).unwrap().w_param, 17);
            assert_eq!(get(w, 1).unwrap().w_param, 18);
            assert_eq!(env.windows.key_state(17), 0);
            assert!(get(w, 1).is_none());
        });
    }
}

fn with_virtual_window(test: impl FnOnce(&LinuxExecEnv, u64)) {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut env, _arena) = tests::xinput_catalog_fixture(AudioInputComBridge::new);
    let windows = Arc::new(WindowRuntime::for_linux_guest(&env.input_runtime));
    Arc::get_mut(&mut env).unwrap().windows = Arc::clone(&windows);
    *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
    let _active = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    let _thread = GuestThreadGuard::enter(&env.input_runtime, true);
    let w = windows
        .create_window_ex(
            true,
            CreateWindowDesc {
                style: 0x10000000,
                width: 640,
                height: 360,
                ..Default::default()
            },
            &env.recorder,
        )
        .unwrap();
    register_linux_virtual_hwnd(w, "keyboard restore", 640, 360, false);
    env.tracked_hwnds.lock().unwrap().push(w);
    let placement = &al_hle::win64_os_ext::default_os_ext().sdl3_raylib_wgpu;
    let user = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_n_z;
    user.attach_windows(Arc::clone(&windows));
    user.note_window_created(w, 0, 0, 640, 360, true, 0);
    placement.attach_windows(windows);
    placement.attach_recorder(Arc::new(env.recorder.clone()));
    struct Cleanup(u64);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            // SAFETY: Cleanup runs while this synthetic guest is still active.
            unsafe {
                hle_destroy_window(self.0 as _);
            }
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_final_n_z
                .detach_runtime_hooks();
            al_hle::win64_os_ext::default_os_ext()
                .sdl3_raylib_wgpu
                .detach_runtime_hooks();
        }
    }
    let _cleanup = Cleanup(w);
    test(&env, w);
}

#[test]
fn keyboard_restore_show_window_client_extent() {
    with_virtual_window(|env, w| {
        let extent = || al_rhi::query_external_hwnd_client_extent(w).unwrap();
        // SAFETY: The HWND belongs to the active synthetic guest.
        let show = |cmd| unsafe { hle_show_window(w as _, cmd) };
        let next_size = || {
            env.windows
                .peek_message_a(
                    w,
                    al_hle::WM_SIZE,
                    al_hle::WM_SIZE,
                    PM_REMOVE,
                    &env.recorder,
                )
                .map(|m| m.wparam)
        };
        assert_eq!(next_size(), Some(0));
        for (minimize, restore) in [(6, 1), (6, 3), (2, 4), (7, 9), (11, 1), (6, 5)] {
            show(minimize);
            assert_eq!(next_size(), Some(1));
            assert_eq!(extent(), (0, 0));
            assert!(!env.windows.mouse_source_visible(w));
            show(restore);
            assert_eq!(next_size(), Some(if restore == 3 { 2 } else { 0 }));
            assert_eq!(extent(), (640, 360));
            assert!(env.windows.mouse_source_visible(w));
            assert!(env.dirty_paint_hwnds.lock().unwrap().contains(&w));
        }
    });
}

#[test]
fn keyboard_restore_placement_client_extent() {
    use al_hle::win64_os_ext::sdl3_raylib_wgpu::{Rect, WindowPlacement};
    with_virtual_window(|env, w| {
        let addr = hle_target_addr_for_symbol("user32.dll", "SetWindowPlacement").unwrap();
        // SAFETY: The export has the Win64 SetWindowPlacement signature.
        let set: unsafe extern "win64" fn(*mut c_void, *const WindowPlacement) -> i32 =
            unsafe { std::mem::transmute(addr) };
        let place = |cmd, width| {
            let wp = WindowPlacement {
                length: std::mem::size_of::<WindowPlacement>() as u32,
                show_cmd: cmd,
                rc_normal_position: Rect {
                    left: 0,
                    top: 0,
                    right: width,
                    bottom: 400,
                },
                ..Default::default()
            };
            // SAFETY: Both the synthetic handle and complete placement are valid.
            assert_eq!(unsafe { set(w as _, &wp) }, 1);
        };
        let extent = || al_rhi::query_external_hwnd_client_extent(w).unwrap();
        // SAFETY: The HWND belongs to the active synthetic guest.
        unsafe {
            hle_show_window(w as _, 6);
        }
        assert_eq!(extent(), (0, 0));
        place(9, 720);
        assert_eq!(extent(), (720, 400));
        place(2, 800);
        assert_eq!(extent(), (0, 0));
        place(0, 820);
        assert_eq!(extent(), (0, 0));
        assert!(!env.windows.mouse_source_visible(w));
        place(1, 840);
        assert_eq!(extent(), (840, 400));
        let mut sizes = Vec::new();
        while let Some(m) = env.windows.peek_message_a(
            w,
            al_hle::WM_SIZE,
            al_hle::WM_SIZE,
            PM_REMOVE,
            &env.recorder,
        ) {
            sizes.push((m.wparam, m.lparam & 65535, m.lparam >> 16));
        }
        assert_eq!(
            sizes,
            [
                (0, 640, 360),
                (1, 0, 0),
                (0, 720, 400),
                (1, 0, 0),
                (0, 840, 400)
            ]
        );
        // A hidden placement replaces an actual zero size but must not
        // reactivate input until the next normal show.
        al_rhi::update_linux_virtual_hwnd_extent(w, 0, 360);
        env.windows.resize_window(w, 0, 360, &env.recorder).unwrap();
        place(0, 860);
        assert_eq!(extent(), (0, 360));
        // SAFETY: This fixture owns the active virtual HWND.
        unsafe {
            hle_show_window(w as _, 1);
        }
        assert_eq!(extent(), (860, 400));
    });
}

#[test]
fn keyboard_restore_preserves_minimize_through_hide() {
    with_virtual_window(|env, w| {
        let extent = || al_rhi::query_external_hwnd_client_extent(w).unwrap();
        // SAFETY: The HWND belongs to the active synthetic guest.
        let show = |cmd| unsafe { hle_show_window(w as _, cmd) };
        for cmd in [6, 0, 8] {
            show(cmd);
            assert_eq!(extent(), (0, 0));
            assert!(!env.windows.mouse_source_visible(w));
        }
        show(5);
        assert_eq!(extent(), (640, 360));
        show(6);
        al_rhi::update_linux_virtual_hwnd_extent(w, 0, 360);
        env.windows.resize_window(w, 0, 360, &env.recorder).unwrap();
        show(9);
        assert_eq!(extent(), (0, 360));
        al_rhi::update_linux_virtual_hwnd_extent(w, 720, 400);
        env.windows
            .resize_window(w, 720, 400, &env.recorder)
            .unwrap();
        show(5);
        assert_eq!(extent(), (720, 400));
    });
}

#[test]
fn keyboard_restore_position_preserves_minimized_state() {
    with_virtual_window(|env, w| {
        // SAFETY: All calls refer to this synthetic guest's live HWND.
        unsafe {
            hle_show_window(w as _, 6);
            for flags in [0x81, 0x41, 0x40] {
                hle_set_window_pos(w as _, ptr::null_mut(), 5, 10, 720, 410, flags);
                assert!(!env.windows.mouse_source_visible(w));
                assert_eq!(hle_is_iconic(w as _), 1);
                assert_eq!(al_rhi::query_external_hwnd_client_extent(w), Some((0, 0)));
            }
            hle_show_window(w as _, 3);
            assert_eq!(hle_is_iconic(w as _), 0);
            assert_eq!(
                al_rhi::query_external_hwnd_client_extent(w),
                Some((720, 410))
            );
        }
    });
}

#[test]
fn keyboard_restore_godot_position_requires_owning_guest() {
    with_virtual_window(|env, w| {
        let ctx = al_hle::win64_os_ext::Win64OsExtContext::new();
        let api = &ctx.godot_batch3;
        let size = |width| assert_eq!(api.set_window_pos(w as _, 0, 0, width, 410, 0), 1);
        api.attach_windows(Arc::clone(&env.windows));
        size(700);
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(w),
            Some((700, 410))
        );
        env.windows.show_window(w, 6, &env.recorder);
        size(710);
        assert_eq!(al_rhi::query_external_hwnd_client_extent(w), Some((0, 0)));
        env.windows.show_window(w, 5, &env.recorder);
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(w),
            Some((710, 410))
        );
        let isolated = Arc::new(WindowRuntime::new());
        assert_eq!(
            isolated
                .create_window_ex(true, Default::default(), &env.recorder)
                .unwrap(),
            w
        );
        api.attach_windows(isolated);
        size(720);
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(w),
            Some((710, 410))
        );
    });
}

fn check_keyboard_reactivation(explicit: bool) {
    use al_hle::win64_os_ext::godot_batch3::{set_runtime_hooks, GodotBatch3RuntimeHooks};
    thread_local! {
        static POLLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    // Model the first active bridge poll. The old releases precede the
    // reset and the current layout. No physical make is needed.
    fn poll() {
        let Some(env) =
            LinuxExecEnv::get_env().filter(|e| GuestThreadGuard::owns(&e.input_runtime))
        else {
            return;
        };
        let w = env.tracked_hwnds.lock().unwrap()[0];
        if !env.windows.mouse_source_visible(w) {
            return;
        }
        POLLS.with(|n| n.set(n.get() + 1));
        for key in [
            HostKey {
                action: Up,
                layout: 0x407,
                altgr: true,
                ..host(165, 0xe038, None)
            },
            HostKey {
                action: Reset,
                ..host(0, 0, None)
            },
            HostKey {
                action: Layout,
                locks: 7,
                ..host(0, 0, None)
            },
        ] {
            post_keyboard(&env, w, key);
        }
    }
    static HOOKS: GodotBatch3RuntimeHooks = GodotBatch3RuntimeHooks {
        poll_window_input: poll,
        ..LINUX_GODOT_BATCH3_HOOKS
    };
    with_virtual_window(|env, w| {
        struct ResetLayout;
        impl Drop for ResetLayout {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext()
                    .godot_user32_final_a_m
                    .detach_runtime_hooks();
            }
        }
        let _reset = ResetLayout;
        let api = &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m;
        post_keyboard(
            env,
            w,
            HostKey {
                layout: 0x407,
                altgr: true,
                ..host(165, 0xe038, None)
            },
        );
        assert_eq!(get(w, 1).unwrap().w_param, 17);
        assert_eq!(get(w, 1).unwrap().w_param, 18);
        assert_eq!(api.get_keyboard_layout(0) as usize, 0x04070407);
        if explicit {
            api.activate_keyboard_layout(0x040c040cusize as _, 0);
        }
        POLLS.with(|n| n.set(0));
        set_runtime_hooks(Some(&HOOKS));
        let _hooks = LinuxGodotBatch3HooksGuard;
        // SAFETY: This fixture owns the active virtual HWND.
        let show = |cmd| unsafe { hle_show_window(w as _, cmd) };
        show(if explicit { 0 } else { 6 });
        assert_eq!(env.windows.key_state(17), 0);
        if explicit {
            // SAFETY: SWP_SHOWWINDOW with no move or size on the fixture HWND.
            unsafe {
                hle_set_window_pos(w as _, ptr::null_mut(), 0, 0, 0, 0, 0x43);
            }
        } else {
            show(9);
        }
        // No PeekMessage or other input pump before these observations.
        assert_eq!(
            api.get_keyboard_layout(0) as usize,
            if explicit { 0x040c040c } else { 0x04090409 }
        );
        let check = || {
            let keys = env.windows.keyboard_state();
            assert_eq!((keys[20], keys[144], keys[145]), (1, 1, 1));
            assert_eq!((keys[17], keys[162], keys[18], keys[165]), (0, 0, 0, 0));
        };
        check();
        show(1);
        assert_eq!(POLLS.with(|n| n.get()), 1);
        drop(_hooks);
        for vk in [17, 18] {
            assert_eq!(get(w, 1).unwrap().w_param, vk);
            check();
        }
        assert!(get(w, 1).is_none());
        assert!(env.windows.post_message(w, 256, 65, 1));
        let a = get(w, 1).unwrap();
        // SAFETY: PeekMessage populated this local MSG.
        unsafe {
            hle_translate_message(&a);
        }
        assert_eq!(get(w, 1).unwrap().w_param, 65);
    });
}

#[test]
fn keyboard_restore_immediate_host_layout() {
    check_keyboard_reactivation(false);
}

#[test]
fn keyboard_restore_immediate_explicit_layout_and_locks() {
    check_keyboard_reactivation(true);
}

// The project models AltGr as two ordered messages. Physical polling
// observes the host release immediately, independent of message removal.
fn check_altgr_release(physical: Option<u16>, reverse: bool, switch_us: bool, pressure: bool) {
    run_keyboard(|env, w| {
        let ctx = al_hle::win64_os_ext::Win64OsExtContext::new();
        ctx.godot_batch3.attach_windows(Arc::clone(&env.windows));
        let menu = HostKey {
            layout: 0x407,
            altgr: true,
            ..host(165, 0xe038, None)
        };
        let ctrl = physical.map(|vk| HostKey {
            layout: 0x407,
            ..host(vk, if vk == 162 { 29 } else { 0xe01d }, None)
        });
        post_keyboard(env, w, menu);
        for vk in [17, 18] {
            assert_eq!(get(w, 1).unwrap().w_param, vk);
        }
        if let Some(key) = ctrl {
            post_keyboard(env, w, key);
            assert_eq!(get(w, 1).unwrap().w_param, 17);
        }
        if switch_us {
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_final_a_m
                .activate_keyboard_layout(0x04090409usize as _, 0);
        }
        if pressure {
            let a = HostKey {
                layout: 0x407,
                ..host(65, 30, None)
            };
            for i in 0..1023 {
                post_keyboard(
                    env,
                    w,
                    HostKey {
                        action: if i % 2 == 0 { Down } else { Up },
                        ..a
                    },
                );
            }
        }
        post_keyboard(env, w, HostKey { action: Up, ..menu });
        let check = |synthetic: bool, alt: bool, real: Option<u16>| {
            let mut keys = [0; 256];
            // SAFETY: The buffer has 256 writable bytes. Polling reads only
            // this fixture's active guest.
            unsafe {
                assert_ne!(ctx.godot_batch3.get_keyboard_state(keys.as_mut_ptr()), 0);
                for (vk, down) in [
                    (18, alt),
                    (165, alt),
                    (164, false),
                    (17, synthetic || real.is_some()),
                    (162, synthetic || real == Some(162)),
                    (163, real == Some(163)),
                ] {
                    let hardware = real.is_some() && (vk == 17 || Some(vk) == real);
                    assert_eq!(
                        hle_get_async_key_state(vk.into()) < 0,
                        hardware,
                        "asynchronous VK {vk}"
                    );
                    assert_eq!(
                        (
                            hle_get_key_state(vk.into()) < 0,
                            keys[vk as usize] & 128 != 0
                        ),
                        (down, down),
                        "synchronous VK {vk}"
                    );
                }
            }
        };
        let pair = physical != Some(162);
        let alt_id = if physical.is_some() { 257 } else { 261 };
        let read = |flags| {
            let msg = get(w, flags).unwrap();
            (msg.message, msg.w_param, (msg.l_param >> 16) & 511)
        };
        let alt_up = (alt_id, 18, 0x138);
        let ctrl_up = (257, 17, 29);
        for _ in 0..2 {
            assert_eq!(read(0), if pair { ctrl_up } else { alt_up });
            check(true, true, physical);
        }
        if reverse {
            let msg = env
                .windows
                .peek_message_a(w, 261, 261, PM_REMOVE, &env.recorder)
                .unwrap();
            assert_eq!(msg.wparam, 18);
            check(false, false, None);
            assert_eq!(read(1), ctrl_up);
        } else {
            if pair {
                assert_eq!(read(1), ctrl_up);
                check(false, true, physical);
                assert_eq!(read(0), alt_up);
                check(false, true, physical);
            }
            assert_eq!(read(1), alt_up);
        }
        check(false, false, physical);
        if let Some(key) = ctrl {
            post_keyboard(env, w, HostKey { action: Up, ..key });
            assert_eq!(read(1), (257, 17, if key.vkey == 163 { 0x11d } else { 29 }));
            check(false, false, None);
        }
        assert!(get(w, 0).is_none());
    });
}

#[test]
fn keyboard_altgr_release_intermediate_state() {
    check_altgr_release(None, false, false, false);
}

#[test]
fn keyboard_altgr_release_right_ctrl_overlap() {
    check_altgr_release(Some(163), false, false, false);
}

#[test]
fn keyboard_altgr_release_filter_and_left_ctrl() {
    check_altgr_release(None, true, false, false);
    check_altgr_release(Some(162), false, false, false);
}

#[test]
fn keyboard_altgr_release_after_layout_change() {
    check_altgr_release(None, false, true, false);
}

#[test]
fn keyboard_altgr_release_under_pressure() {
    check_altgr_release(None, false, false, true);
}

fn keyboard_map_export(symbol: &str, vk: u32, mode: u32) -> u32 {
    let addr = hle_target_addr_for_symbol("user32.dll", symbol).unwrap();
    // SAFETY: Each export is called with its own Win64 signature.
    unsafe {
        match symbol {
            "MapVirtualKeyA" | "MapVirtualKeyW" => {
                let map: unsafe extern "win64" fn(u32, u32) -> u32 = std::mem::transmute(addr);
                map(vk, mode)
            }
            "MapVirtualKeyExA" | "MapVirtualKeyExW" => {
                let map: unsafe extern "win64" fn(u32, u32, *mut c_void) -> u32 =
                    std::mem::transmute(addr);
                map(vk, mode, 0x04090409usize as _)
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn keyboard_map_pause_name_and_extended_scans() {
    run_keyboard(|_, _| {
        let addr = hle_target_addr_for_symbol("user32.dll", "GetKeyNameTextW").unwrap();
        // SAFETY: Registered GetKeyNameTextW ABI.
        let name: unsafe extern "win64" fn(i32, *mut u16, i32) -> i32 =
            unsafe { std::mem::transmute(addr) };
        for symbol in [
            "MapVirtualKeyA",
            "MapVirtualKeyW",
            "MapVirtualKeyExA",
            "MapVirtualKeyExW",
        ] {
            for (vk, legacy, full, expected) in [
                (162, 0x1d, 0x1d, "Ctrl"),
                (144, 0x45, 0xe045, "Num Lock"),
                (19, 0x45, 0xe11d, "Pause"),
            ] {
                let scan = keyboard_map_export(symbol, vk, 0);
                assert_eq!(keyboard_map_export(symbol, vk, 4), full);
                let param = (scan << 16) | (u32::from(full >> 8 == 0xe0) << 24);
                let mut out = [0; 24];
                // SAFETY: Writable UTF-16 buffer of the declared length.
                let n = unsafe { name(param as i32, out.as_mut_ptr(), 24) };
                let label = String::from_utf16(&out[..n as usize]).unwrap();
                assert_eq!((scan, label.as_str()), (legacy, expected), "{symbol}");
            }
        }
    });
}

#[test]
fn keyboard_map_pause_reverse() {
    run_keyboard(|_, _| {
        for symbol in [
            "MapVirtualKeyA",
            "MapVirtualKeyW",
            "MapVirtualKeyExA",
            "MapVirtualKeyExW",
        ] {
            for mode in [1, 3] {
                for (scan, vk) in [(0xe11d, 19), (0xe045, 144), (0x45, 19)] {
                    assert_eq!(
                        keyboard_map_export(symbol, scan, mode),
                        vk,
                        "{symbol} mode {mode} scan {scan:x}"
                    );
                }
            }
        }
    });
}

#[test]
fn keyboard_map_extended_names() {
    run_keyboard(|_, _| {
        let addr = hle_target_addr_for_symbol("user32.dll", "GetKeyNameTextW").unwrap();
        // SAFETY: Registered GetKeyNameTextW ABI.
        let name: unsafe extern "win64" fn(i32, *mut u16, i32) -> i32 =
            unsafe { std::mem::transmute(addr) };
        let mut missing = Vec::new();
        for (make, expected) in [
            (0x11c, "Num Enter".to_owned()),
            (0x135, "Num /".to_owned()),
            (0x137, "Prnt Scrn".to_owned()),
        ]
        .into_iter()
        .chain((13..=24).map(|n| (if n == 24 { 0x76 } else { 0x64 + n - 13 }, format!("F{n}"))))
        {
            let mut out = [0; 24];
            // SAFETY: Writable UTF-16 buffer of the declared length.
            let n = unsafe { name(make << 16, out.as_mut_ptr(), 24) };
            let actual = String::from_utf16(&out[..n as usize]).unwrap();
            if expected != actual {
                missing.push((expected, actual));
            }
        }
        assert!(missing.is_empty(), "{missing:?}");
    });
}

#[test]
fn keyboard_record_actual_exports() {
    run_keyboard(|env, w| {
        let os = al_hle::win64_os_ext::default_os_ext();
        let recorder = Arc::new(env.recorder.clone());
        os.godot_batch3.attach_recorder(Arc::clone(&recorder));
        os.godot_user32_final_a_m
            .attach_recorder(Arc::clone(&recorder));
        os.alacritty_ext.attach_recorder(Arc::clone(&recorder));
        struct Cleanup;
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let os = al_hle::win64_os_ext::default_os_ext();
                os.godot_batch3.detach_runtime_hooks();
                os.alacritty_ext.detach_runtime_hooks();
            }
        }
        let _cleanup = Cleanup;
        let mut errors = Vec::new();
        let mut atoms = [0u16; 2];
        unsafe extern "win64" fn proc(_: u64, _: u32, _: u64, _: i64) -> isize {
            1
        }
        for symbol in [
            "RegisterClassA",
            "RegisterClassW",
            "RegisterClassExA",
            "RegisterClassExW",
            "CreateWindowExA",
            "CreateWindowExW",
            "PeekMessageA",
            "PeekMessageW",
            "DispatchMessageA",
            "DispatchMessageW",
            "GetMessageA",
            "GetMessageW",
            "MapVirtualKeyA",
            "MapVirtualKeyW",
            "MapVirtualKeyExA",
            "MapVirtualKeyExW",
        ] {
            let addr = hle_target_addr_for_symbol("user32.dll", symbol).unwrap();
            let input = if symbol.starts_with("Dispatch") {
                assert!(env.windows.post_message(w, 256, 65, 1));
                get(w, 1)
            } else {
                None
            };
            let mut created = ptr::null_mut();
            let before = recorder.snapshot(0).hle.per_symbol_calls;
            let mut out = std::mem::MaybeUninit::uninit();
            // SAFETY: Registered Win64 signatures. Peek/Get write the MSG and
            // dispatch reads only the initialized output of a successful Peek.
            unsafe {
                match symbol {
                    "RegisterClassA" | "RegisterClassW" | "RegisterClassExA"
                    | "RegisterClassExW" => {
                        // SAFETY: The 80-byte record includes a Win64 procedure at
                        // 0x08 and a live, terminated class name at 0x40 in both layouts.
                        let register: unsafe extern "win64" fn(*const u8) -> u16 =
                            std::mem::transmute(addr);
                        let mut wc = [0usize; 10];
                        let wide = symbol.ends_with('W');
                        let name = to_wide_z(symbol);
                        let ansi = std::ffi::CString::new(symbol).unwrap();
                        wc[0] = 80;
                        wc[1] = proc as *const () as usize;
                        wc[8] = if wide {
                            name.as_ptr() as usize
                        } else {
                            ansi.as_ptr() as usize
                        };
                        let atom = register(wc.as_ptr().cast());
                        assert_ne!(atom, 0);
                        atoms[wide as usize] = atom;
                    }
                    "CreateWindowExA" | "CreateWindowExW" => {
                        // SAFETY: Both atoms refer to the live procedure above. Use
                        // the opposite class width to isolate the entry point label.
                        let null = ptr::null_mut();
                        created = if symbol.ends_with('A') {
                            hle_create_window_ex_a(
                                0,
                                atoms[1] as usize as _,
                                ptr::null(),
                                0,
                                0,
                                0,
                                16,
                                16,
                                null,
                                null,
                                null,
                                null,
                            )
                        } else {
                            hle_create_window_ex_w(
                                0,
                                atoms[0] as usize as _,
                                ptr::null(),
                                0,
                                0,
                                0,
                                16,
                                16,
                                null,
                                null,
                                null,
                                null,
                            )
                        };
                        assert!(!created.is_null());
                    }
                    "PeekMessageA" | "PeekMessageW" => {
                        let peek: unsafe extern "win64" fn(
                            *mut Win64Msg,
                            *mut c_void,
                            u32,
                            u32,
                            u32,
                        ) -> i32 = std::mem::transmute(addr);
                        assert_eq!(peek(out.as_mut_ptr(), w as _, 256, 256, 0), 0);
                    }
                    "DispatchMessageA" | "DispatchMessageW" => {
                        let dispatch: unsafe extern "win64" fn(*const Win64Msg) -> isize =
                            std::mem::transmute(addr);
                        dispatch(&input.unwrap());
                    }
                    "GetMessageA" | "GetMessageW" => {
                        let read: unsafe extern "win64" fn(
                            *mut Win64Msg,
                            *mut c_void,
                            u32,
                            u32,
                        ) -> i32 = std::mem::transmute(addr);
                        std::thread::scope(|scope| {
                            let (tx, rx) = std::sync::mpsc::channel();
                            let writer = scope.spawn(move || {
                                std::thread::sleep(Duration::from_millis(10));
                                if !env.windows.post_message(w, 256, 65, 1)
                                    || rx.recv_timeout(Duration::from_secs(3)).is_err()
                                {
                                    env.guest_exited.store(true, Ordering::Release);
                                }
                            });
                            let result = read(out.as_mut_ptr(), w as _, 256, 256);
                            let _ = tx.send(());
                            writer.join().unwrap();
                            assert_eq!(result, 1);
                        });
                    }
                    _ => assert_eq!(keyboard_map_export(symbol, 65, 0), 30),
                }
            }
            let changes: Vec<_> = recorder
                .snapshot(0)
                .hle
                .per_symbol_calls
                .into_iter()
                .filter_map(|(name, count)| {
                    let delta = count.handled - before.get(&name).map_or(0, |c| c.handled);
                    (delta != 0).then_some((name, delta))
                })
                .collect();
            if !created.is_null() {
                // SAFETY: This fixture owns the live test window.
                unsafe {
                    hle_destroy_window(created);
                }
            }
            if changes != [(format!("user32.dll!{symbol}"), 1)] {
                errors.push((symbol, changes));
            }
        }
        assert!(errors.is_empty(), "{errors:?}");
    });
}

#[test]
fn keyboard_repeat_text_follows_layout_while_vk_stays_held() {
    // The host can report the original VK again, even after the guest
    // switches HKL. Its symbol is ignored under an explicit selection.
    let mut failures = Vec::new();
    for (scan, original, current, modifier, expected, next) in [
        (27, 0xdd, 0xbb, None, Some((258, '+')), 'e'),
        (26, 0xdb, 0xba, None, Some((258, 'ü')), 'e'),
        (21, 89, 90, None, Some((258, 'z')), 'e'),
        (21, 89, 90, Some((160, 42)), Some((258, 'Z')), 'e'),
        (21, 89, 90, Some((162, 29)), Some((258, '\u{1a}')), 'e'),
        // AltGr + ü has no local mapping. Reinterpreting US VK_DB as
        // German VK_DB would incorrectly fall back to a backslash.
        (26, 0xdb, 0xba, Some((165, 0xe038)), None, 'e'),
        (13, 0xbb, 0xdd, None, Some((259, '´')), 'é'),
    ] {
        run_keyboard(|env, w| {
            let activate =
                hle_target_addr_for_symbol("user32.dll", "ActivateKeyboardLayout").unwrap();
            // SAFETY: The export takes a layout handle and flags, returning the previous handle.
            let activate: unsafe extern "win64" fn(*mut c_void, u32) -> *mut c_void =
                unsafe { std::mem::transmute(activate) };
            let select = |layout: usize| {
                // SAFETY: Both standard layouts are supported by this guest.
                assert!(!unsafe { activate(layout as _, 0) }.is_null());
            };
            let translate = |msg: &Win64Msg| {
                // SAFETY: PeekMessageW initialized the supplied MSG.
                assert_ne!(unsafe { hle_translate_message(msg) }, 0);
                get(w, 1).map(|m| (m.message, char::from_u32(m.w_param as u32).unwrap()))
            };
            let check = |action, down: bool| {
                post_keyboard(
                    env,
                    w,
                    HostKey {
                        action,
                        ..host(original, scan, Some(']'))
                    },
                );
                let msg = get(w, 1).unwrap();
                assert_eq!(
                    (msg.message, msg.w_param),
                    (if down { 256 } else { 257 }, original.into())
                );
                assert_eq!((msg.l_param >> 16) & 511, i64::from(scan));
                assert_eq!(msg.l_param & (1 << 30) != 0, action != Down);
                // SAFETY: Scalar queries on this fixture's active guest.
                unsafe {
                    for (vk, held) in [(original, down), (current, false)] {
                        assert_eq!(hle_get_key_state(vk.into()) < 0, held);
                        assert_eq!(hle_get_async_key_state(vk.into()) < 0, held);
                    }
                }
                msg
            };
            let modify = |action| {
                if let Some((vk, make)) = modifier {
                    post_keyboard(
                        env,
                        w,
                        HostKey {
                            action,
                            ..host(vk, make, None)
                        },
                    );
                    while get(w, 1).is_some() {}
                }
            };
            select(0x04090409);
            check(Down, true);
            select(0x04070407);
            modify(Down);
            let translated = translate(&check(Repeat, true));
            check(Up, false);
            modify(Up);
            post_keyboard(env, w, host(69, 18, Some('e')));
            let after = translate(&get(w, 1).unwrap());
            assert!(get(w, 1).is_none());
            if (translated, after) != (expected, Some((258, next))) {
                failures.push((scan, modifier, translated, after));
            }
        });
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn keyboard_repeat_xkb_and_unmapped_fallback() {
    for (layout, text, expected) in [(0x409, Some('ø'), 'ø'), (0, None, 'y')] {
        run_keyboard(|env, w| {
            let key = HostKey {
                layout: 0x407,
                ..host(90, 21, Some('z'))
            };
            post_keyboard(env, w, key);
            assert_eq!(get(w, 1).unwrap().w_param, 90);
            post_keyboard(
                env,
                w,
                HostKey {
                    action: Repeat,
                    layout,
                    text,
                    ..key
                },
            );
            let msg = get(w, 1).unwrap();
            assert_eq!(msg.w_param, 90);
            // SAFETY: The returned message is initialized and belongs to this window.
            unsafe {
                hle_translate_message(&msg);
            }
            let ch = get(w, 1).unwrap();
            assert_eq!((ch.message, ch.w_param), (258, expected as u64));
        });
    }
}

#[path = "xkb_tests.rs"]
mod xkb_tests;
