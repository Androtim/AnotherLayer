use super::*;
use al_rhi::wsi_presenter::{unregister_linux_virtual_hwnd, KeyboardProfile, TestKeyboard};

const US: usize = 0x0409_0409;
const DE: usize = 0x0407_0407;
const FR: usize = 0x040C_040C;
const SHIFT: u32 = 1;
const MOD1: u32 = 1 << 3;
const MOD3: u32 = 1 << 5;
const MOD4: u32 = 1 << 6;
const MOD5: u32 = 1 << 7;

type ToUnicodeEx =
    unsafe extern "win64" fn(u32, u32, *const u8, *mut u16, i32, u32, *mut c_void) -> i32;

type LayoutFn = unsafe extern "win64" fn(u32) -> *mut c_void;
type ActivateFn = unsafe extern "win64" fn(*mut c_void, u32) -> *mut c_void;
type NameFn = unsafe extern "win64" fn(*mut u16) -> i32;
type ScanFn = unsafe extern "win64" fn(u16, *mut c_void) -> i16;
type MapFn = unsafe extern "win64" fn(u32, u32, *mut c_void) -> u32;
type KeyNameFn = unsafe extern "win64" fn(i32, *mut u16, i32) -> i32;
type PostFn = unsafe extern "win64" fn(*mut c_void, u32, u64, i64) -> i32;

struct Exports {
    layout: LayoutFn,
    activate: ActivateFn,
    name: NameFn,
    scan: ScanFn,
    unicode: ToUnicodeEx,
    map: MapFn,
    key_name: KeyNameFn,
    post: PostFn,
}

impl Exports {
    fn resolve() -> Self {
        let user = |name| hle_target_addr_for_symbol("user32.dll", name).unwrap();
        // SAFETY: Each address resolves the User32 export with the declared Win64 signature.
        unsafe {
            Self {
                layout: std::mem::transmute::<u64, LayoutFn>(user("GetKeyboardLayout")),
                activate: std::mem::transmute::<u64, ActivateFn>(user("ActivateKeyboardLayout")),
                name: std::mem::transmute::<u64, NameFn>(user("GetKeyboardLayoutNameW")),
                scan: std::mem::transmute::<u64, ScanFn>(user("VkKeyScanExW")),
                unicode: std::mem::transmute::<u64, ToUnicodeEx>(user("ToUnicodeEx")),
                map: std::mem::transmute::<u64, MapFn>(user("MapVirtualKeyExW")),
                key_name: std::mem::transmute::<u64, KeyNameFn>(user("GetKeyNameTextW")),
                post: std::mem::transmute::<u64, PostFn>(user("PostMessageW")),
            }
        }
    }

    fn assert_layout(&self, hkl: usize) {
        use al_hle::win64_os_ext::godot_user32_batch6::thread_last_error;
        let mut name = [0xAAAA; 9];
        // SAFETY: The export writes at most nine UTF-16 units.
        unsafe {
            assert_eq!((self.layout)(0) as usize, hkl);
            if hkl == 0 {
                assert_eq!((self.name)(name.as_mut_ptr()), 0);
                assert_eq!(thread_last_error(), 1168);
                assert_eq!(name, [0xAAAA; 9]);
            } else {
                assert_eq!((self.name)(name.as_mut_ptr()), 1);
                assert_eq!(name, to_wide_z(&format!("{:08X}", hkl & 0xFFFF))[..]);
            }
        }
    }

    fn scan(&self, ch: char, hkl: usize) -> i16 {
        let unit = u16::try_from(u32::from(ch)).unwrap();
        // SAFETY: HKL is an opaque handle.
        unsafe { (self.scan)(unit, hkl as _) }
    }

    fn map(&self, code: u32, mode: u32, hkl: usize) -> u32 {
        // SAFETY: HKL is an opaque handle.
        unsafe { (self.map)(code, mode, hkl as _) }
    }

    fn post_key(&self, hwnd: u64, vk: u64, scan: u16) -> Win64Msg {
        // SAFETY: The fixture owns the target HWND and posts a valid key message.
        unsafe {
            assert_ne!(
                (self.post)(hwnd as _, 0x100, vk, (i64::from(scan) << 16) | 1),
                0
            );
        }
        take(hwnd, 0x100, vk, scan)
    }

    fn unicode(&self, combination: i16, scan: u32, flags: u32, hkl: usize) -> (i32, [u16; 2]) {
        let mut keys = [0; 256];
        for (bit, vk) in [0x10, 0x11, 0x12].into_iter().enumerate() {
            if combination >> (8 + bit) & 1 != 0 {
                keys[vk] = 128;
            }
        }
        self.unicode_with_state((combination & 255) as u32, scan, flags, hkl, &keys)
    }

    fn unicode_with_state(
        &self,
        vk: u32,
        scan: u32,
        flags: u32,
        hkl: usize,
        keys: &[u8; 256],
    ) -> (i32, [u16; 2]) {
        let mut out = [0xAAAA; 2];
        // SAFETY: Both buffers have the declared lengths.
        let count = unsafe {
            (self.unicode)(
                vk,
                scan,
                keys.as_ptr(),
                out.as_mut_ptr(),
                out.len() as i32,
                flags,
                hkl as _,
            )
        };
        (count, out)
    }
}

struct VirtualKeyboardWindow(u64);

impl VirtualKeyboardWindow {
    fn register(env: &LinuxExecEnv, hwnd: u64) -> Self {
        register_linux_virtual_hwnd(hwnd, "XKB guest ABI", 320, 200, false);
        env.tracked_hwnds.lock().unwrap().push(hwnd);
        Self(hwnd)
    }
}

impl Drop for VirtualKeyboardWindow {
    fn drop(&mut self) {
        unregister_linux_virtual_hwnd(self.0);
    }
}

fn send(
    host: &mut TestKeyboard,
    env: &LinuxExecEnv,
    hwnd: u64,
    masks: [u32; 4],
    keys: &[(u32, bool)],
) {
    host.send(hwnd, masks, keys);
    pump_virtual_hwnd_events(env);
}

fn take(hwnd: u64, msg: u32, vk: u64, scan: u16) -> Win64Msg {
    let key = get(hwnd, PM_REMOVE).expect("key transition");
    assert_eq!(
        (key.message, key.w_param, (key.l_param >> 16) & 0x1FF),
        (msg, vk, i64::from(scan))
    );
    key
}

fn text(hwnd: u64, key: &Win64Msg, message: u32, expected: char) {
    // SAFETY: PeekMessageW initialized the MSG.
    assert_ne!(unsafe { hle_translate_message(key) }, 0);
    for &unit in expected.encode_utf16(&mut [0; 2]).iter() {
        let ch = get(hwnd, PM_REMOVE).expect("translated UTF-16 unit");
        assert_eq!((ch.message, ch.w_param), (message, u64::from(unit)));
    }
}

fn assert_focus_modifier(vk: i32, down: bool, physical: bool) {
    // SAFETY: Scalar state queries on the active guest.
    unsafe {
        assert_eq!(hle_get_key_state(vk) < 0, down, "VK {vk:#x}");
        assert_eq!(
            hle_get_async_key_state(vk),
            if physical { i16::MIN } else { 0 },
            "VK {vk:#x} should have no new press"
        );
    }
}

fn check_round_trips(api: &Exports, name: &str, profile: &KeyboardProfile, hkl: usize) {
    let mut candidates = BTreeMap::<_, Vec<_>>::new();
    for scan in 1..=86 {
        let Some(vk) = profile.virtual_key(scan) else {
            continue;
        };
        for mask in [0, 1, 6, 7] {
            if mask >= 6 && !profile.altgr {
                continue;
            }
            if let Some(Some((ch, false))) = profile.symbol(vk, mask & 1 != 0, false, mask >= 6) {
                if u32::from(ch) <= 0xFFFF && !ch.is_control() {
                    let combination = (mask << 8) | vk as i16;
                    candidates.entry(ch).or_default().push((combination, scan));
                }
            }
        }
    }
    let mut checked = 0;
    for (&ch, choices) in &candidates {
        let &[(expected, expected_scan)] = choices.as_slice() else {
            continue;
        };
        let combination = api.scan(ch, 0);
        assert_eq!(combination, expected, "{name} {ch:?}");
        let scan = api.map((combination & 255) as u32, 4, 0);
        assert_eq!(scan, u32::from(expected_scan), "{name} {ch:?}");
        assert_eq!(
            api.unicode(combination, scan, 4, 0),
            (1, [ch as u16, 0xAAAA]),
            "{name} {ch:?}"
        );
        // A nonmutating query keeps the active layout, including an anonymous one.
        // SAFETY: Zero queries the current guest thread's HKL.
        assert_eq!(unsafe { (api.layout)(0) } as usize, hkl);
        checked += 1;
    }
    assert!(
        checked > 0,
        "{name}: no unique BMP characters reached the ABI"
    );
    eprintln!(
        "{name}: {checked}/{checked} unique BMP ABI round trips, {} ambiguous characters excluded",
        candidates.len() - checked
    );
}

#[test]
fn keyboard_xkb_guest_abi_round_trips() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        // These reference positions are fixed independently of the projection.
        for (name, hkl, ch, modifier, evdev, combination) in [
            ("gb", 0, '£', SHIFT, 4, 0x0133),
            ("es", 0, 'ñ', 0, 39, 0x00BA),
            ("pl", 0, 'ł', MOD5, 38, 0x064C),
            ("ru", 0, 'й', 0, 16, 0x0051),
            ("gr", 0, 'α', 0, 30, 0x0041),
            ("us(dvorak)", 0, 'e', 0, 32, 0x0045),
            ("us", US, '#', SHIFT, 4, 0x0133),
            ("de", DE, 'z', 0, 21, 0x005A),
            ("fr", FR, 'a', 0, 16, 0x0041),
        ] {
            let mut host = TestKeyboard::new(name);
            send(&mut host, env, hwnd, [0; 4], &[]);
            api.assert_layout(hkl);
            check_round_trips(&api, name, &host.profile(), hkl);

            let modifier_key = match modifier {
                SHIFT => Some(42),
                MOD5 => Some(100),
                _ => None,
            };
            if let Some(key) = modifier_key {
                send(&mut host, env, hwnd, [modifier, 0, 0, 0], &[(key, true)]);
                if modifier == MOD5 {
                    take(hwnd, 0x100, 17, 29);
                    take(hwnd, 0x100, 18, 0x138);
                } else {
                    take(hwnd, 0x100, 16, 42);
                }
            }
            assert_eq!(api.scan(ch, 0), combination, "{name} {ch:?}");
            if hkl == DE {
                for selection in [0, DE] {
                    assert_eq!(api.scan('@', selection), 0x0651);
                    assert_eq!(
                        api.unicode(0x0651, 16, 4, selection),
                        (1, [b'@' as u16, 0xAAAA])
                    );
                }
            }
            if modifier == MOD5 {
                assert_eq!(api.scan('Ł', 0), 0x074C);
                assert_eq!(api.unicode(0x074C, 38, 4, 0), (1, [0x0141, 0xAAAA]));
            }
            let vk = u64::from((combination & 255) as u16);
            send(&mut host, env, hwnd, [modifier, 0, 0, 0], &[(evdev, true)]);
            text(hwnd, &take(hwnd, 0x100, vk, evdev as u16), 0x102, ch);
            send(&mut host, env, hwnd, [modifier, 0, 0, 0], &[(evdev, false)]);
            take(hwnd, 0x101, vk, evdev as u16);
            if let Some(key) = modifier_key {
                send(&mut host, env, hwnd, [0; 4], &[(key, false)]);
                while get(hwnd, PM_REMOVE).is_some() {}
            }
            assert!(get(hwnd, PM_REMOVE).is_none());
        }
    });
}

#[test]
fn keyboard_xkb_posted_and_queued_across_group_switch() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let mut host = TestKeyboard::new("gb+us:2+ru:3");
        send(&mut host, env, hwnd, [0; 4], &[]);
        api.assert_layout(0);
        assert_eq!(api.scan('£', 0), 0x0133);
        assert_eq!(api.scan('£', US), -1);
        assert_eq!(api.scan('#', 0x1234_0409), -1);
        assert_eq!(api.unicode(0x0133, 4, 4, 0), (1, [0xA3, 0xAAAA]));

        send(&mut host, env, hwnd, [SHIFT, 0, 0, 0], &[(42, true)]);
        take(hwnd, 0x100, 16, 42);
        // SAFETY: The fixture owns this window and posts a WM_KEYDOWN for VK_3.
        unsafe { assert_ne!((api.post)(hwnd as _, 0x100, 0x33, 0x40001), 0) };
        text(hwnd, &take(hwnd, 0x100, 0x33, 4), 0x102, '£');

        send(&mut host, env, hwnd, [SHIFT, 0, 0, 0], &[(4, true)]);
        send(&mut host, env, hwnd, [SHIFT, 0, 0, 1], &[]);
        api.assert_layout(US);
        assert_eq!(api.scan('#', 0), 0x0133);
        assert_eq!(api.scan('#', US), 0x0133);
        text(hwnd, &take(hwnd, 0x100, 0x33, 4), 0x102, '£');

        send(&mut host, env, hwnd, [SHIFT, 0, 0, 1], &[(4, true)]);
        let repeat = take(hwnd, 0x100, 0x33, 4);
        assert_ne!(repeat.l_param & (1 << 30), 0);
        text(hwnd, &repeat, 0x102, '#');
        send(&mut host, env, hwnd, [SHIFT, 0, 0, 2], &[(4, false)]);
        api.assert_layout(0);
        assert_eq!(api.scan('й', 0), 0x0051);
        take(hwnd, 0x101, 0x33, 4);
        send(&mut host, env, hwnd, [0, 0, 0, 2], &[(42, false)]);
        take(hwnd, 0x101, 16, 42);
        assert!(get(hwnd, PM_REMOVE).is_none());
    });
}

#[test]
fn keyboard_xkb_dvorak_polling_and_guest_override() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let mut host = TestKeyboard::new("us(dvorak)+us:2");
        send(&mut host, env, hwnd, [0; 4], &[]);
        assert_eq!(api.map(32, 3, 0), b'E' as u32);
        assert_eq!(api.map(b'E' as u32, 4, 0), 32);
        assert_eq!(api.map(32, 3, US), b'D' as u32);
        let mut label = [0; 8];
        // SAFETY: The output buffer has eight writable UTF-16 units.
        assert_eq!(
            unsafe { (api.key_name)(32 << 16, label.as_mut_ptr(), 8) },
            1
        );
        assert_eq!(&label[..2], &[b'E' as u16, 0]);

        send(&mut host, env, hwnd, [0; 4], &[(32, true)]);
        let down = take(hwnd, 0x100, u64::from(b'E'), 32);
        // SAFETY: Scalar polling calls against the active guest.
        unsafe {
            assert!(hle_get_key_state(b'E'.into()) < 0);
            assert!(hle_get_async_key_state(b'E'.into()) < 0);
            assert!(hle_get_key_state(b'D'.into()) >= 0);
            assert!(hle_get_async_key_state(b'D'.into()) >= 0);
        }
        text(hwnd, &down, 0x102, 'e');

        send(&mut host, env, hwnd, [0, 0, 0, 1], &[(32, true)]);
        api.assert_layout(US);
        assert_eq!(api.map(32, 3, 0), b'D' as u32);
        let repeat = take(hwnd, 0x100, u64::from(b'E'), 32);
        assert_ne!(repeat.l_param & (1 << 30), 0);
        text(hwnd, &repeat, 0x102, 'd');
        send(&mut host, env, hwnd, [0, 0, 0, 1], &[(32, false)]);
        take(hwnd, 0x101, u64::from(b'E'), 32);
        // SAFETY: Scalar state queries on the active guest after releasing AC03.
        unsafe {
            assert!(hle_get_key_state(b'E'.into()) >= 0);
            assert!(hle_get_async_key_state(b'E'.into()) >= 0);
        }
        // US right Alt acts as regular Alt, with Mod1 on the wire and no Ctrl.
        send(&mut host, env, hwnd, [1 << 3, 0, 0, 1], &[(100, true)]);
        take(hwnd, 0x104, 18, 0x138);
        // SAFETY: Scalar state queries on the active guest with right Alt down.
        unsafe {
            assert!(hle_get_key_state(18) < 0);
            assert!(hle_get_key_state(17) >= 0);
        }
        send(&mut host, env, hwnd, [0, 0, 0, 1], &[(100, false)]);
        take(hwnd, 0x105, 18, 0x138);
        assert!(get(hwnd, PM_REMOVE).is_none());
        // SAFETY: DE is a supported opaque HKL.
        assert_eq!(unsafe { (api.activate)(DE as _, 0) } as usize, US);
        api.assert_layout(DE);
        send(&mut host, env, hwnd, [0; 4], &[]);
        api.assert_layout(DE);
        assert_eq!(api.map(32, 3, 0), b'D' as u32);
        send(&mut host, env, hwnd, [0; 4], &[(21, true)]);
        text(hwnd, &take(hwnd, 0x100, u64::from(b'Z'), 21), 0x102, 'z');
    });
}

#[test]
fn keyboard_xkb_reload_clears_accent_and_handles_supplementary_text() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let mut host = TestKeyboard::new("de");
        send(&mut host, env, hwnd, [0; 4], &[]);
        api.assert_layout(DE);
        assert_eq!(api.unicode(0xDD, 13, 0, 0), (-1, [0xB4, 0xAAAA]));
        assert_eq!(api.unicode(0x45, 18, 0, 0), (1, [0xE9, 0xAAAA]));
        assert_eq!(api.unicode(0xDD, 13, 0, 0), (-1, [0xB4, 0xAAAA]));

        // Keep the installed US group name, while redefining its actual positions.
        let mut host = TestKeyboard::with_symbols(
            "us",
            r#"
            replace key <AC03> { [ f, F ] };
            replace key <AC04> { [ d, D ] };
            replace key <LSGT> { [ U1F600 ] };
            "#,
        );
        send(&mut host, env, hwnd, [0; 4], &[]);
        api.assert_layout(0);
        assert_eq!(api.map(32, 3, 0), b'F' as u32);
        assert_eq!(api.map(33, 3, 0), b'D' as u32);
        assert_eq!(api.unicode(0x45, 18, 0, 0), (1, [0x65, 0xAAAA]));
        check_round_trips(&api, "modified us", &host.profile(), 0);

        send(&mut host, env, hwnd, [0; 4], &[(86, true)]);
        let key = take(hwnd, 0x100, 0xE2, 86);
        text(hwnd, &key, 0x102, '😀');
        assert_eq!(api.unicode(0xE2, 86, 0, 0), (2, [0xD83D, 0xDE00]));
    });
}

#[test]
fn keyboard_xkb_guest_tid_selection_and_process_override() {
    use al_hle::win64_os_ext::godot_user32_final_a_m::{
        set_runtime_hooks, GodotUser32FinalAMRuntimeHooks,
    };
    thread_local! {
        static TID: std::cell::Cell<u32> = const { std::cell::Cell::new(1) };
    }
    static HOOKS: GodotUser32FinalAMRuntimeHooks = GodotUser32FinalAMRuntimeHooks {
        current_thread_id: || TID.get(),
        ..LINUX_GODOT_USER32_FINAL_A_M_HOOKS
    };
    run_keyboard(|env, hwnd| {
        set_runtime_hooks(Some(&HOOKS));
        let _hooks = LinuxGodotUser32FinalAMHooksGuard;
        TID.set(1);
        let create = || {
            env.windows
                .create_window_ex(
                    true,
                    CreateWindowDesc {
                        style: 0x10000000,
                        ..Default::default()
                    },
                    &env.recorder,
                )
                .unwrap()
        };
        let same_tid = create();
        TID.set(2);
        let other_tid = create();
        let _windows = [hwnd, same_tid, other_tid].map(|w| VirtualKeyboardWindow::register(env, w));

        let api = Exports::resolve();
        let mut uk = TestKeyboard::new("gb");
        let mut ru = TestKeyboard::new("ru");
        send(&mut uk, env, hwnd, [0; 4], &[]);
        send(&mut ru, env, other_tid, [0; 4], &[]);
        assert_eq!(api.scan('й', 0), 0x0051);
        TID.set(1);
        assert_eq!(api.scan('£', 0), 0x0133);
        assert_eq!(api.map(32, 3, 0), b'D' as u32);
        let mut dvorak = TestKeyboard::new("us(dvorak)");
        send(&mut dvorak, env, same_tid, [0; 4], &[]);
        assert_eq!(api.map(32, 3, 0), b'E' as u32);
        // SAFETY: DE is supported. A NULL previous HKL is expected for Dvorak.
        unsafe { assert!((api.activate)(DE as _, 0).is_null()) };
        send(&mut dvorak, env, same_tid, [0; 4], &[(21, true)]);
        api.assert_layout(DE);
        text(
            same_tid,
            &take(same_tid, 0x100, u64::from(b'Z'), 21),
            0x102,
            'z',
        );
        TID.set(2);
        assert_eq!(api.scan('й', 0), 0x0051);
        send(&mut ru, env, other_tid, [0; 4], &[(16, true)]);
        text(
            other_tid,
            &take(other_tid, 0x100, u64::from(b'Q'), 16),
            0x102,
            'й',
        );
        // SAFETY: KLF_SETFORPROCESS activates the opaque US HKL for this guest process.
        unsafe { assert!((api.activate)(US as _, 0x0100).is_null()) };
        api.assert_layout(US);
        TID.set(1);
        api.assert_layout(US);
        let mut ru = TestKeyboard::new("ru");
        send(&mut ru, env, hwnd, [0; 4], &[(16, true)]);
        text(hwnd, &take(hwnd, 0x100, u64::from(b'Q'), 16), 0x102, 'q');
    });
}

#[test]
fn keyboard_xkb_overflow_group_round_trip_separates_accents() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let mut host = TestKeyboard::new("de+us:2");
        send(&mut host, env, hwnd, [0; 4], &[(13, true)]);
        text(hwnd, &take(hwnd, 0x100, 0xDD, 13), 0x103, '´');
        send(&mut host, env, hwnd, [0; 4], &[(13, false)]);
        take(hwnd, 0x101, 0xDD, 13);
        // Keep this E in the guest queue with its original composition context.
        send(&mut host, env, hwnd, [0; 4], &[(18, true), (18, false)]);

        // Both Layout events and all complete taps are still in the RHI queue.
        // The last E triggers compaction, leaving DE as the final group.
        host.send(hwnd, [0, 0, 0, 1], &[]);
        host.send(hwnd, [0; 4], &[]);
        let taps: Vec<_> = (0..4095).flat_map(|_| [(30, true), (30, false)]).collect();
        host.send(hwnd, [0; 4], &taps);
        send(&mut host, env, hwnd, [0; 4], &[(18, true)]);

        let old_e = take(hwnd, 0x100, 0x45, 18);
        take(hwnd, 0x101, 0x45, 18);
        let new_e = take(hwnd, 0x100, 0x45, 18);
        // Translate the new E first, while the old accent is still pending.
        text(hwnd, &new_e, 0x102, 'e');
        text(hwnd, &old_e, 0x102, 'é');
        assert!(get(hwnd, PM_REMOVE).is_none());
    });
}

#[test]
fn keyboard_xkb_reorder_changes_list_and_next_layout() {
    use al_hle::win64_os_ext::godot_user32_final_a_m::HKL_NEXT;

    const KLF_REORDER: u32 = 0x0008;
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let addr = hle_target_addr_for_symbol("user32.dll", "GetKeyboardLayoutList").unwrap();
        type ListFn = unsafe extern "win64" fn(i32, *mut *mut c_void) -> i32;
        // SAFETY: The resolved export has the declared Win64 signature.
        let list = unsafe { std::mem::transmute::<u64, ListFn>(addr) };
        let check_list = |expected: &[usize]| {
            let count = expected.len() as i32;
            let mut list_out = [ptr::null_mut(); 3];
            // SAFETY: Zero capacity queries the count. The other call can
            // write up to three handles to the provided three-slot buffer.
            unsafe {
                assert_eq!(list(0, ptr::null_mut()), count);
                assert_eq!(list(list_out.len() as i32, list_out.as_mut_ptr()), count);
            }
            assert_eq!(
                list_out.map(|hkl| hkl as usize)[..expected.len()],
                *expected
            );
        };

        let mut host = TestKeyboard::new("gb");
        send(&mut host, env, hwnd, [0; 4], &[]);
        api.assert_layout(0);
        check_list(&[US]);
        // SAFETY: DE and FR are supported opaque HKLs. HKL_NEXT cycles the loaded list.
        unsafe {
            assert!((api.activate)(DE as _, 0).is_null());
            assert_eq!((api.activate)(FR as _, 0) as usize, DE);
            check_list(&[US, DE, FR]);
            assert_eq!((api.activate)(DE as _, KLF_REORDER) as usize, FR);
            check_list(&[DE, US, FR]);
            assert_eq!((api.activate)(HKL_NEXT as _, 0) as usize, DE);
        }
        api.assert_layout(US);
        check_list(&[DE, US, FR]);
    });
}

#[test]
fn keyboard_xkb_failed_projection_keeps_live_text_and_silence() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let mut host = TestKeyboard::with_symbols("es", "replace key <AC01> { [ NoSymbol ] };");
        host.disable_projection();
        send(&mut host, env, hwnd, [0; 4], &[]);
        api.assert_layout(0);
        assert_eq!(api.unicode(65, 30, 0, 0), (0, [0xAAAA; 2]));
        assert_eq!(api.unicode(65, 30, 0, US), (1, [97, 0xAAAA]));
        // SAFETY: Post a VK_A down to the fixture window.
        unsafe { assert_ne!((api.post)(hwnd as _, 0x100, 65, 0x1e0001), 0) };
        let posted = take(hwnd, 0x100, 65, 30);
        // SAFETY: PeekMessageW initialized the MSG.
        unsafe { hle_translate_message(&posted) };
        assert!(get(hwnd, PM_REMOVE).is_none());
        send(&mut host, env, hwnd, [0; 4], &[(39, true)]);
        text(hwnd, &take(hwnd, 0x100, 0xba, 39), 0x102, 'ñ');
        send(&mut host, env, hwnd, [0; 4], &[(39, false)]);
        take(hwnd, 0x101, 0xba, 39);
        send(
            &mut host,
            env,
            hwnd,
            [12, 0, 0, 0],
            &[(29, true), (56, true), (30, true)],
        );
        take(hwnd, 0x100, 17, 29);
        take(hwnd, 0x100, 18, 56);
        let silent = take(hwnd, 0x100, 65, 30);
        // SAFETY: PeekMessageW initialized the MSG.
        unsafe { hle_translate_message(&silent) };
        assert!(get(hwnd, PM_REMOVE).is_none());
        let mut replacement = TestKeyboard::new("es");
        send(&mut replacement, env, hwnd, [0; 4], &[]);
        assert_eq!(api.scan('ñ', 0), 0xba);
    });
}

#[test]
fn keyboard_xkb_keypad_keeps_native_text_and_silence() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        // XKB's Num Lock action uses the core Mod2 bit in the fixture.
        let num_lock = [0, 0, 1 << 4, 0];
        for project in [true, false] {
            let mut host = TestKeyboard::with_symbols(
                "us",
                "replace key <KPAD> { [ NoSymbol ] }; replace key <TAB> { [ NoSymbol ] };",
            );
            if !project {
                host.disable_projection();
            }
            send(&mut host, env, hwnd, [0; 4], &[]);
            api.assert_layout(if project { US } else { 0 });
            for (evdev, vk, scan, masks, expected) in [
                (15, 9, 15, [0; 4], None),
                (28, 13, 28, [0; 4], Some('\r')),
                (12, 0xBD, 12, [0; 4], Some('-')),
                (78, 0x6B, 0x4E, [0; 4], None),
                (78, 0x6B, 0x4E, num_lock, None),
                (74, 0x6D, 0x4A, [0; 4], Some('-')),
                (79, 0x61, 0x4F, [0; 4], None),
                (79, 0x61, 0x4F, num_lock, Some('1')),
                (69, 0x90, 0x145, [0; 4], None),
            ] {
                let check_text = |down: &Win64Msg| {
                    if let Some(ch) = expected {
                        text(hwnd, down, 0x102, ch);
                    } else {
                        // SAFETY: PeekMessageW initialized the MSG.
                        assert_ne!(unsafe { hle_translate_message(down) }, 0);
                    }
                    assert!(
                        get(hwnd, PM_REMOVE).is_none(),
                        "unexpected text for VK {vk:#x}"
                    );
                };

                send(&mut host, env, hwnd, masks, &[(evdev, true)]);
                check_text(&take(hwnd, 0x100, vk, scan));
                send(&mut host, env, hwnd, masks, &[(evdev, false)]);
                let up = take(hwnd, 0x101, vk, scan);
                // SAFETY: PeekMessageW initialized the MSG.
                assert_ne!(unsafe { hle_translate_message(&up) }, 0);
                assert!(get(hwnd, PM_REMOVE).is_none());

                if project || matches!(vk, 9 | 0x6B) {
                    let mut keys = [0; 256];
                    keys[0x90] = u8::from(masks == num_lock);
                    let wanted = expected.map_or((0, [0xAAAA; 2]), |ch| (1, [ch as u16, 0xAAAA]));
                    let make = if scan == 0x145 {
                        0xE045
                    } else {
                        u32::from(scan)
                    };
                    assert_eq!(api.unicode_with_state(vk as u32, make, 4, 0, &keys), wanted);
                    // SAFETY: The fixture owns the target HWND and posts a valid key message.
                    unsafe {
                        assert_ne!(
                            (api.post)(hwnd as _, 0x100, vk, 1 | (i64::from(scan) << 16)),
                            0
                        );
                    }
                    check_text(&take(hwnd, 0x100, vk, scan));
                }
            }
        }
    });
}

const POLISH_SHIFT_SELECTS_ALT: &str = r#"
    replace key <RALT> { type="TWO_LEVEL", [ ISO_Level3_Shift, Alt_R ],
        actions[Group1]=[ SetMods(modifiers=Mod5), SetMods(modifiers=Mod1) ] };
"#;

fn polish_shift_selects_alt() -> TestKeyboard {
    TestKeyboard::with_symbols("pl", POLISH_SHIFT_SELECTS_ALT)
}

fn polish_with_menu(menu: &str) -> TestKeyboard {
    TestKeyboard::from_keymap(&format!(
        r#"xkb_keymap {{
            xkb_keycodes {{ include "evdev" }};
            xkb_types {{
                include "complete"
                type "CTRL_MENU" {{ modifiers=Control; map[Control]=Level2; }};
            }};
            xkb_compatibility {{ include "complete" }};
            xkb_symbols {{
                include "pc+pl"
                {POLISH_SHIFT_SELECTS_ALT}
                replace key <MENU> {{ {menu} }};
            }};
        }};"#
    ))
}

#[test]
fn keyboard_xkb_right_alt_action_depends_on_press_order() {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let post_l = |expected| text(hwnd, &api.post_key(hwnd, 76, 38), 0x102, expected);
        let ordinary_alt = [MOD1, 0, 0, 0];
        let mut host = polish_shift_selects_alt();
        send(&mut host, env, hwnd, [0; 4], &[(42, true)]);
        take(hwnd, 0x100, 16, 42);
        send(&mut host, env, hwnd, [SHIFT, 0, 0, 0], &[(100, true)]);
        take(hwnd, 0x104, 18, 0x138);
        // A fresh mask 7 is ambiguous. With Shift first the host chose
        // ordinary Alt, so both paths must still produce a plain capital L.
        assert_eq!(api.scan('Ł', 0), -1);
        let shifted_alt = [SHIFT | MOD1, 0, 0, 0];
        send(&mut host, env, hwnd, shifted_alt, &[(38, true)]);
        text(hwnd, &take(hwnd, 0x104, 76, 38), 0x106, 'L');
        send(&mut host, env, hwnd, shifted_alt, &[(38, false)]);
        take(hwnd, 0x105, 76, 38);
        post_l('L');
        send(&mut host, env, hwnd, ordinary_alt, &[(42, false)]);
        take(hwnd, 0x105, 16, 42);

        // Releasing Shift must not turn this ordinary right Alt into AltGr.
        send(&mut host, env, hwnd, ordinary_alt, &[(38, true)]);
        text(hwnd, &take(hwnd, 0x104, 76, 38), 0x106, 'l');
        send(&mut host, env, hwnd, ordinary_alt, &[(38, false)]);
        take(hwnd, 0x105, 76, 38);
        post_l('l');
        assert_eq!(api.unicode(0x064c, 38, 4, 0), (1, ['ł' as u16, 0xAAAA]));

        // Actual Ctrl overlapping ordinary right Alt still does not select AltGr.
        send(&mut host, env, hwnd, ordinary_alt, &[(29, true)]);
        take(hwnd, 0x100, 17, 29);
        post_l('l');
        send(&mut host, env, hwnd, ordinary_alt, &[(29, false)]);
        take(hwnd, 0x105, 17, 29);
        send(&mut host, env, hwnd, [0; 4], &[(100, false)]);
        take(hwnd, 0x105, 18, 0x138);
        send(&mut host, env, hwnd, [0; 4], &[(100, true)]);
        take(hwnd, 0x100, 17, 29);
        take(hwnd, 0x100, 18, 0x138);
        post_l('ł');
        send(&mut host, env, hwnd, [MOD5, 0, 0, 0], &[(42, true)]);
        take(hwnd, 0x100, 16, 42);
        // AltGr first keeps its action. A posted L sees the same held
        // modifiers as a physical L even though the reverse query fails.
        let shifted_level = [MOD5 | SHIFT, 0, 0, 0];
        send(&mut host, env, hwnd, shifted_level, &[(38, true)]);
        text(hwnd, &take(hwnd, 0x100, 76, 38), 0x102, 'Ł');
        send(&mut host, env, hwnd, shifted_level, &[(38, false)]);
        take(hwnd, 0x101, 76, 38);
        assert_eq!(api.scan('Ł', 0), -1);
        post_l('Ł');
        send(&mut host, env, hwnd, [SHIFT, 0, 0, 0], &[(100, false)]);
        take(hwnd, 0x101, 17, 29);
        take(hwnd, 0x105, 18, 0x138);
        assert!(get(hwnd, PM_REMOVE).is_none());
    });
}

#[test]
fn keyboard_xkb_focus_restores_right_alt_action() {
    for (mask, altgr, expected) in [
        (MOD1, false, 'l'),
        (SHIFT | MOD5, true, 'Ł'),
        (MOD5, true, 'ł'),
        (SHIFT | MOD1, false, 'L'),
    ] {
        run_keyboard(|env, hwnd| {
            let _window = VirtualKeyboardWindow::register(env, hwnd);
            let api = Exports::resolve();
            let mut host = polish_shift_selects_alt();
            let shift = mask & SHIFT;
            let held: &[u32] = if shift != 0 { &[42, 100] } else { &[100] };
            let masks = [mask, 0, 0, 0];
            host.enter_held(hwnd, masks, held);
            pump_virtual_hwnd_events(env);
            assert!(get(hwnd, PM_REMOVE).is_none());
            assert_focus_modifier(16, shift != 0, shift != 0);
            assert_focus_modifier(17, altgr, false);
            assert_focus_modifier(165, true, true);

            let (down, up, character) = if altgr {
                (0x100, 0x101, 0x102)
            } else {
                (0x104, 0x105, 0x106)
            };
            send(&mut host, env, hwnd, masks, &[(38, true)]);
            text(hwnd, &take(hwnd, down, 76, 38), character, expected);
            send(&mut host, env, hwnd, masks, &[(38, false)]);
            take(hwnd, up, 76, 38);
            text(hwnd, &api.post_key(hwnd, 76, 38), 0x102, expected);
            assert!(get(hwnd, PM_REMOVE).is_none());

            send(&mut host, env, hwnd, [shift, 0, 0, 0], &[(100, false)]);
            if altgr {
                take(hwnd, 0x101, 17, 29);
            }
            take(hwnd, 0x105, 18, 0x138);
            assert_focus_modifier(17, false, false);
            assert_focus_modifier(165, false, false);
            if shift != 0 {
                send(&mut host, env, hwnd, [0; 4], &[(42, false)]);
                take(hwnd, 0x101, 16, 42);
            }
            assert_focus_modifier(16, false, false);
            assert!(get(hwnd, PM_REMOVE).is_none());
        });
    }
}

#[test]
fn keyboard_xkb_focus_distinguishes_selector_from_gated_menu() {
    for (mask, altgr) in [(MOD1 | MOD5, false), (MOD5, true)] {
        for held in [[100, 127], [127, 100]] {
            run_keyboard(|env, hwnd| {
                let _window = VirtualKeyboardWindow::register(env, hwnd);
                let mut host = polish_with_menu(
                    r#"type="CTRL_MENU", [ Menu, ISO_Level3_Shift ],
                        actions[Group1]=[ NoAction(), SetMods(modifiers=Mod5) ]"#,
                );
                host.enter_held(hwnd, [mask, 0, 0, 0], &held);
                pump_virtual_hwnd_events(env);
                assert!(get(hwnd, PM_REMOVE).is_none());
                assert_focus_modifier(17, altgr, false);
                assert_focus_modifier(165, true, true);

                let remaining = if altgr { 0 } else { MOD5 };
                send(&mut host, env, hwnd, [remaining, 0, 0, 0], &[(100, false)]);
                if altgr {
                    take(hwnd, 0x101, 17, 29);
                }
                take(hwnd, 0x105, 18, 0x138);
                assert_focus_modifier(17, false, false);
                assert_focus_modifier(165, false, false);
                send(&mut host, env, hwnd, [0; 4], &[(127, false)]);
                take(hwnd, 0x101, 0x5D, 0x15D);
                assert_focus_modifier(0x5D, false, false);
                assert!(get(hwnd, PM_REMOVE).is_none());
            });
        }
    }
}

fn check_altgr_while_releasing_menu(menu: &str, mask: u32) {
    for held in [[100, 127], [127, 100]] {
        run_keyboard(|env, hwnd| {
            let _window = VirtualKeyboardWindow::register(env, hwnd);
            let api = Exports::resolve();
            let mut host = polish_with_menu(menu);
            host.enter_held(hwnd, [mask, 0, 0, 0], &held);
            pump_virtual_hwnd_events(env);
            assert!(get(hwnd, PM_REMOVE).is_none());
            assert_focus_modifier(0x5D, true, true);

            let compare_l = |host: &mut TestKeyboard, mask| {
                assert_focus_modifier(17, true, false);
                assert_focus_modifier(165, true, true);
                let masks = [mask, 0, 0, 0];
                send(host, env, hwnd, masks, &[(38, true)]);
                text(hwnd, &take(hwnd, 0x100, 76, 38), 0x102, 'ł');
                send(host, env, hwnd, masks, &[(38, false)]);
                take(hwnd, 0x101, 76, 38);
                text(hwnd, &api.post_key(hwnd, 76, 38), 0x102, 'ł');
                assert!(get(hwnd, PM_REMOVE).is_none());
            };
            compare_l(&mut host, mask);
            send(&mut host, env, hwnd, [MOD5, 0, 0, 0], &[(127, false)]);
            take(hwnd, 0x101, 0x5D, 0x15D);
            assert_focus_modifier(0x5D, false, false);
            compare_l(&mut host, MOD5);

            send(&mut host, env, hwnd, [0; 4], &[(100, false)]);
            take(hwnd, 0x101, 17, 29);
            take(hwnd, 0x105, 18, 0x138);
            assert_focus_modifier(17, false, false);
            assert_focus_modifier(165, false, false);
            assert!(get(hwnd, PM_REMOVE).is_none());
        });
    }
}

#[test]
fn keyboard_xkb_focus_restores_altgr_alongside_fixed_menu_selector() {
    check_altgr_while_releasing_menu(
        r#"type="ONE_LEVEL", [ ISO_Level3_Shift ],
            actions[Group1]=[ SetMods(modifiers=Mod5) ]"#,
        MOD5,
    );
}

#[test]
fn keyboard_xkb_focus_restores_altgr_alongside_menu_mod1() {
    // MENU retains Mod1 from a Ctrl-selected action after Ctrl goes up.
    check_altgr_while_releasing_menu(
        r#"type="CTRL_MENU", [ Menu, Alt_L ],
            actions[Group1]=[ NoAction(), SetMods(modifiers=Mod1) ]"#,
        MOD1 | MOD5,
    );
}

#[test]
fn keyboard_xkb_focus_keeps_menu_actions_mutually_exclusive() {
    // Only Menu can supply Mod4. Its Mod5 action is on a different
    // level, so right Alt must be the selector in this snapshot.
    check_altgr_while_releasing_menu(
        r#"type="CTRL_MENU", [ Alt_L, ISO_Level3_Shift ],
            actions[Group1]=[ SetMods(modifiers=Mod1+Mod4), SetMods(modifiers=Mod5) ]"#,
        MOD1 | MOD4 | MOD5,
    );
}

fn shift_mod3_keymap(selector: &str, action: &str, menu: &str) -> TestKeyboard {
    TestKeyboard::from_keymap(&format!(
        r#"xkb_keymap {{
                    xkb_keycodes {{
                        minimum=8; maximum=255;
                        <AC01>=38; <LFSH>=50; <RALT>=108; <MENU>=135;
                    }};
                    xkb_types {{
                        type "ONE" {{ modifiers=None; }};
                        type "MOD3_LEVELS" {{
                            modifiers=Shift+Mod3;
                            map[Shift]=Level2;
                            map[Mod3]=Level3;
                            map[Shift+Mod3]=Level4;
                        }};
                    }};
                    xkb_compatibility {{
                        interpret Shift_L {{ action=SetMods(modifiers=Shift); }};
                    }};
                    xkb_symbols {{
                        key <AC01> {{ type="MOD3_LEVELS", [ a, A, NoSymbol, U2603 ] }};
                        key <LFSH> {{ type="ONE", [ Shift_L ] }};
                        key <RALT> {{ type="ONE", [ {selector} ], actions[Group1]=[ {action} ] }};
                        {menu}
                    }};
                }};"#
    ))
}

#[test]
fn keyboard_xkb_guest_shift_mod3_requires_right_alt_selector() {
    const SNOWMAN: char = '☃';
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        for (selector, action, ralt_mask, menu) in [
            ("ISO_Level3_Shift", "SetMods(modifiers=Mod3)", MOD3, ""),
            ("ISO_Level3_Shift", "NoAction()", 0, ""),
            (
                "Alt_R",
                "SetMods(modifiers=Mod1)",
                MOD1,
                r#"key <MENU> { type="ONE", [ ISO_Level3_Shift ],
                    actions[Group1]=[ SetMods(modifiers=Mod3) ] };"#,
            ),
        ] {
            let mut host = shift_mod3_keymap(selector, action, menu);
            let altgr = ralt_mask == MOD3;
            send(&mut host, env, hwnd, [0; 4], &[(42, true)]);
            take(hwnd, 0x100, 16, 42);
            assert_eq!(api.scan(SNOWMAN, 0), if altgr { 0x0741 } else { -1 });
            let expected = (1, [SNOWMAN as u16, 0xAAAA]);
            let unicode = api.unicode(0x0741, 30, 4, 0);
            if altgr {
                assert_eq!(unicode, expected);
            } else {
                assert_ne!(unicode, expected);
            }

            send(&mut host, env, hwnd, [SHIFT, 0, 0, 0], &[(100, true)]);
            if altgr {
                take(hwnd, 0x100, 17, 29);
            }
            take(hwnd, if altgr { 0x100 } else { 0x104 }, 18, 0x138);
            // SAFETY: Scalar state queries on the active guest with right Alt held.
            assert_eq!(unsafe { hle_get_key_state(17) } < 0, altgr);
            if altgr {
                send(&mut host, env, hwnd, [SHIFT | MOD3, 0, 0, 0], &[(30, true)]);
                text(hwnd, &take(hwnd, 0x100, 65, 30), 0x102, SNOWMAN);
                send(
                    &mut host,
                    env,
                    hwnd,
                    [SHIFT | MOD3, 0, 0, 0],
                    &[(30, false)],
                );
                take(hwnd, 0x101, 65, 30);
            }
            send(
                &mut host,
                env,
                hwnd,
                [SHIFT | ralt_mask, 0, 0, 0],
                &[(100, false)],
            );
            if altgr {
                take(hwnd, 0x101, 17, 29);
            }
            take(hwnd, 0x105, 18, 0x138);

            if ralt_mask == MOD1 {
                // A different physical selector can still enter the live text.
                send(&mut host, env, hwnd, [SHIFT, 0, 0, 0], &[(127, true)]);
                take(hwnd, 0x100, 0x5D, 0x15D);
                send(&mut host, env, hwnd, [SHIFT | MOD3, 0, 0, 0], &[(30, true)]);
                text(hwnd, &take(hwnd, 0x100, 65, 30), 0x102, SNOWMAN);
                send(
                    &mut host,
                    env,
                    hwnd,
                    [SHIFT | MOD3, 0, 0, 0],
                    &[(30, false), (127, false)],
                );
                take(hwnd, 0x101, 65, 30);
                take(hwnd, 0x101, 0x5D, 0x15D);
            }
            send(&mut host, env, hwnd, [0; 4], &[(42, false)]);
            take(hwnd, 0x101, 16, 42);
            assert!(get(hwnd, PM_REMOVE).is_none());
        }
    });
}

#[test]
fn keyboard_xkb_focus_keeps_rejected_right_alt_ordinary() {
    for restore in [false, true] {
        run_keyboard(|env, hwnd| {
            let _window = VirtualKeyboardWindow::register(env, hwnd);
            let api = Exports::resolve();
            // Mod3 selects third levels. This right Alt action only sets Mod1.
            let mut host = shift_mod3_keymap("ISO_Level3_Shift", "SetMods(modifiers=Mod1)", "");
            assert!(!host.profile().altgr);
            let masks = [MOD1, 0, 0, 0];
            if restore {
                host.enter_held(hwnd, masks, &[100]);
                pump_virtual_hwnd_events(env);
            } else {
                send(&mut host, env, hwnd, [0; 4], &[(100, true)]);
                take(hwnd, 0x104, 18, 0x138);
                // SAFETY: Scalar state query on the active guest.
                assert_eq!(unsafe { hle_get_async_key_state(165) }, i16::MIN | 1);
            }
            assert!(get(hwnd, PM_REMOVE).is_none());
            assert_focus_modifier(17, false, false);
            assert_focus_modifier(165, true, true);

            send(&mut host, env, hwnd, masks, &[(30, true)]);
            text(hwnd, &take(hwnd, 0x104, 65, 30), 0x106, 'a');
            send(&mut host, env, hwnd, masks, &[(30, false)]);
            take(hwnd, 0x105, 65, 30);
            text(hwnd, &api.post_key(hwnd, 65, 30), 0x102, 'a');

            // The one expected release is right Alt. Ctrl never went down.
            send(&mut host, env, hwnd, [0; 4], &[(100, false)]);
            take(hwnd, 0x105, 18, 0x138);
            assert_focus_modifier(17, false, false);
            assert_focus_modifier(165, false, false);
            assert!(get(hwnd, PM_REMOVE).is_none());
        });
    }
}

#[test]
fn keyboard_xkb_restore_right_alt_across_non_selector_group() {
    const MOD3: u32 = 1 << 5;
    const MOD1: u32 = 1 << 3;
    for (selector, overflow, inspect_middle) in [
        (true, false, false),
        (false, false, false),
        (false, true, false),
        (true, true, false),
        (true, false, true),
        (false, false, true),
        (true, true, true),
    ] {
        run_keyboard(|env, hwnd| {
            let _window = VirtualKeyboardWindow::register(env, hwnd);
            let api = Exports::resolve();
            let mut host = TestKeyboard::from_keymap(
                r#"xkb_keymap {
                xkb_keycodes {
                    minimum=8; maximum=255;
                    <AC01>=38; <AC02>=39; <LFSH>=50; <RALT>=108;
                };
                xkb_types {
                    type "ONE" { modifiers=None; };
                    type "EXTRA" {
                        modifiers=Shift+Mod3;
                        map[Shift]=Level2;
                        map[Mod3]=Level3;
                        map[Shift+Mod3]=Level4;
                    };
                };
                xkb_compatibility {
                    interpret Shift_L { action=SetMods(modifiers=Shift); };
                    interpret ISO_Level3_Shift { action=SetMods(modifiers=Mod3); };
                };
                xkb_symbols {
                    name[Group1]="Custom";
                    name[Group2]="Custom";
                    key <AC01> { type="EXTRA", [a,A,NoSymbol,U2603] };
                    key <AC02> { type="EXTRA", [s,S,U2602,U2601] };
                    key <LFSH> { type="ONE", [Shift_L] };
                    key <RALT> { type="ONE", symbols[Group1]=[ISO_Level3_Shift],
                        symbols[Group2]=[Alt_R], actions[Group2]=[SetMods(modifiers=Mod1)] };
                };
            };"#,
            );
            let mask = if selector { MOD3 } else { MOD1 };
            let first = [0, 0, 0, u32::from(!selector)];
            send(&mut host, env, hwnd, first, &[]);
            assert_eq!(host.profile().altgr, selector);
            host.send(hwnd, first, &[(100, true)]);
            host.send(hwnd, [mask, 0, 0, 1], &[]);
            assert!(!host.profile().altgr);
            let translated = |key: Win64Msg| {
                // SAFETY: The guest just retrieved this key message.
                assert_ne!(unsafe { hle_translate_message(&key) }, 0);
                get(hwnd, PM_REMOVE).map(|m| m.w_param)
            };
            if overflow {
                // Trigger compaction on the return to the first group or
                // during the taps if the guest reads the middle group.
                let count = if inspect_middle {
                    4100
                } else if selector {
                    4095
                } else {
                    4096
                };
                let taps: Vec<_> = (0..count).flat_map(|_| [(31, true), (31, false)]).collect();
                host.send(hwnd, [mask, 0, 0, 1], &taps);
            }
            if inspect_middle {
                // A held selector can still affect a key with only one XKB
                // group. A new press in this group cannot select that level.
                pump_virtual_hwnd_events(env);
                while get(hwnd, PM_REMOVE).is_some() {}
                assert!(unsafe { hle_get_key_state(17) } >= 0);
                assert_eq!(api.scan('☂', 0), -1);
                assert_eq!(api.scan('☃', 0), -1);
                for (vk, scan, expected) in [(65, 30, None), (83, 31, Some('☂'))] {
                    let expected = if selector {
                        expected
                    } else {
                        char::from_u32(vk + 32)
                    };
                    // SAFETY: Post a key to the fixture window.
                    unsafe {
                        assert_ne!(
                            (api.post)(hwnd as _, 0x100, vk as _, (scan << 16 | 1) as _),
                            0
                        )
                    };
                    let posted = translated(take(hwnd, 0x100, vk.into(), scan as u16));
                    send(&mut host, env, hwnd, [mask, 0, 0, 1], &[(scan, true)]);
                    let physical = get(hwnd, PM_REMOVE).unwrap();
                    assert_eq!(physical.w_param, u64::from(vk));
                    let live = translated(physical);
                    eprintln!("middle VK={vk} selector={selector} overflow={overflow} posted={posted:?} physical={live:?}");
                    assert_eq!(live, expected.map(u64::from));
                    assert_eq!(posted, live, "in group 1, VK={vk}, selector={selector}");
                    send(&mut host, env, hwnd, [mask, 0, 0, 1], &[(scan, false)]);
                    assert_eq!(get(hwnd, PM_REMOVE).unwrap().w_param, u64::from(vk));
                }
            }
            send(&mut host, env, hwnd, [mask, 0, 0, 0], &[]);
            assert!(host.profile().altgr);
            while get(hwnd, PM_REMOVE).is_some() {}
            // SAFETY: Query the active guest and post VK_A to the test window.
            let ctrl = unsafe { hle_get_key_state(17) } < 0;
            assert!(unsafe { hle_get_key_state(165) } < 0);
            unsafe { assert_ne!((api.post)(hwnd as _, 0x100, 65, 0x1e0001), 0) };
            let posted = translated(take(hwnd, 0x100, 65, 30));
            send(&mut host, env, hwnd, [mask, 0, 0, 0], &[(30, true)]);
            let physical = get(hwnd, PM_REMOVE).unwrap();
            assert_eq!(physical.w_param, 65);
            let physical_msg = physical.message;
            let live = translated(physical);
            send(
                &mut host,
                env,
                hwnd,
                [mask, 0, 0, 0],
                &[(30, false), (100, false)],
            );
            let mut releases = Vec::new();
            while let Some(m) = get(hwnd, PM_REMOVE) {
                releases.push(m.w_param);
            }
            eprintln!("selector={selector} overflow={overflow} ctrl={ctrl} posted={posted:?} physical={live:?} msg={physical_msg:#x} releases={releases:?}");
            assert!(unsafe { hle_get_key_state(165) } >= 0);
            assert!(unsafe { hle_get_key_state(17) } >= 0);
            let expected = (!selector).then_some(97);
            assert_eq!(live, expected);
            assert_eq!(posted, expected, "selector={selector} overflow={overflow}");
            assert_eq!(ctrl, selector);
            assert_eq!(physical_msg, if selector { 0x100 } else { 0x104 });
            assert_eq!(
                releases,
                if selector {
                    vec![65, 17, 18]
                } else {
                    vec![65, 18]
                }
            );
        });
    }
}

const SHIFT_KEYS: [(&str, u32); 2] = [("LFSH", 42), ("RTSH", 54)];
const SHIFT_TO_MOD4: &str = "SetMods(modifiers=Mod4)";

fn gated_shift(
    (name, code): (&str, u32),
    alternate_action: &str,
    ordinary: Option<(&str, u32)>,
) -> TestKeyboard {
    // Holding AltGr first selects an alternate action for the Shift position.
    let xcode = code + 8;
    let (ordinary_keycode, ordinary_symbol) = ordinary.map_or_else(
        || (String::new(), String::new()),
        |(name, code)| {
            (
                format!("<{name}>={};", code + 8),
                format!(
                    r#"key <{name}> {{ type="ONE", [Shift_L],
                        actions[Group1]=[SetMods(modifiers=Shift)] }};"#
                ),
            )
        },
    );
    TestKeyboard::from_keymap(&format!(
        r#"xkb_keymap {{
                    xkb_keycodes {{
                        minimum=8; maximum=255;
                        <AC01>=38; <AC02>=39; <{name}>={xcode}; <RALT>=108;
                        {ordinary_keycode}
                    }};
                    xkb_types {{
                        type "ONE" {{ modifiers=None; }};
                        type "GATED_SHIFT" {{ modifiers=Mod3; map[Mod3]=Level2; }};
                        type "ALT" {{ modifiers=Shift+Mod3;
                            map[Shift]=Level2; map[Mod3]=Level3; map[Shift+Mod3]=Level4; }};
                        type "OTHER" {{ modifiers=Mod4; map[Mod4]=Level2; }};
                    }};
                    xkb_compatibility {{}};
                    xkb_symbols {{
                        key <AC01> {{ type="ALT", [a,A,NoSymbol,U1F600] }};
                        key <AC02> {{ type="OTHER", [s,U2602] }};
                        key <{name}> {{ type="GATED_SHIFT", [Shift_L, Shift_L],
                            actions[Group1]=[SetMods(modifiers=Shift), {alternate_action}] }};
                        {ordinary_symbol}
                        key <RALT> {{ type="ONE", [ISO_Level3_Shift],
                            actions[Group1]=[SetMods(modifiers=Mod3)] }};
                    }};
                }};"#
    ))
}

fn compare_shift_text(
    host: &mut TestKeyboard,
    env: &LinuxExecEnv,
    hwnd: u64,
    api: &Exports,
    mask: u32,
    a: Option<char>,
    other: char,
) {
    let masks = [mask, 0, 0, 0];
    for (scan, vk, expected) in [(30u16, 65, a), (31, 83, Some(other))] {
        let compare = |msg: Win64Msg| {
            if let Some(ch) = expected {
                text(hwnd, &msg, 0x102, ch);
            } else {
                // SAFETY: Translate the fixture's own key.
                assert_ne!(unsafe { hle_translate_message(&msg) }, 0);
            }
            assert!(
                get(hwnd, PM_REMOVE).is_none(),
                "unexpected text for VK {vk:#x} at mask {mask:#x}"
            );
        };
        send(host, env, hwnd, masks, &[(u32::from(scan), true)]);
        compare(take(hwnd, 0x100, vk, scan));
        send(host, env, hwnd, masks, &[(u32::from(scan), false)]);
        take(hwnd, 0x101, vk, scan);
        compare(api.post_key(hwnd, vk, scan));
    }
}

fn check_shift_focus(
    mut host: TestKeyboard,
    code: u32,
    mask: u32,
    held: &[u32],
    a: Option<char>,
    other: char,
) {
    run_keyboard(|env, hwnd| {
        let _window = VirtualKeyboardWindow::register(env, hwnd);
        let api = Exports::resolve();
        let altgr = held.contains(&100);
        host.enter_held(hwnd, [mask, 0, 0, 0], held);
        pump_virtual_hwnd_events(env);
        assert!(get(hwnd, PM_REMOVE).is_none());
        let shift_vk = if code == 42 { 160 } else { 161 };
        assert_focus_modifier(16, true, true);
        assert_focus_modifier(shift_vk, true, true);
        assert_focus_modifier(17, altgr, false);
        assert_focus_modifier(165, altgr, altgr);
        compare_shift_text(&mut host, env, hwnd, &api, mask, a, other);

        if altgr {
            let remaining = mask & !MOD3;
            send(&mut host, env, hwnd, [remaining, 0, 0, 0], &[(100, false)]);
            take(hwnd, 0x101, 17, 29);
            take(hwnd, 0x105, 18, 0x138);
            assert_focus_modifier(shift_vk, true, true);
            let a = if remaining & SHIFT != 0 { 'A' } else { 'a' };
            compare_shift_text(&mut host, env, hwnd, &api, remaining, Some(a), other);
        }
        send(&mut host, env, hwnd, [0; 4], &[(code, false)]);
        take(hwnd, 0x101, 16, code as u16);
        for vk in [16, shift_vk, 17, 165] {
            assert_focus_modifier(vk, false, false);
        }
        assert!(get(hwnd, PM_REMOVE).is_none());
    });
}

#[test]
fn keyboard_xkb_focus_restores_shift_before_altgr() {
    // The mask records the selected action, regardless of the array order.
    for (name, code) in SHIFT_KEYS {
        for held in [[code, 100], [100, code]] {
            // A Mod3+Mod4 alternate action would also require Mod4 in the mask.
            for action in [SHIFT_TO_MOD4, "SetMods(modifiers=Mod3+Mod4)"] {
                check_shift_focus(
                    gated_shift((name, code), action, None),
                    code,
                    SHIFT | MOD3,
                    &held,
                    Some('😀'),
                    's',
                );
            }
        }
    }
}

#[test]
fn keyboard_xkb_focus_restores_shift_after_altgr_release() {
    // AltGr was released outside the window. Shift still activates Mod4.
    for (name, code) in SHIFT_KEYS {
        check_shift_focus(
            gated_shift((name, code), SHIFT_TO_MOD4, None),
            code,
            MOD4,
            &[code],
            Some('a'),
            '☂',
        );
    }
}

#[test]
fn keyboard_xkb_focus_restores_suppressed_shift_with_altgr() {
    // Shift adds no depressed bits when the selected action is NoAction().
    for (name, code) in SHIFT_KEYS {
        for held in [[code, 100], [100, code]] {
            check_shift_focus(
                gated_shift((name, code), "NoAction()", None),
                code,
                MOD3,
                &held,
                None,
                's',
            );
        }
    }
}

#[test]
fn keyboard_xkb_focus_restores_suppressed_shift_after_altgr_release() {
    for (name, code) in SHIFT_KEYS {
        for (mask, expected) in [(0, 'a'), (SHIFT, 'A')] {
            check_shift_focus(
                gated_shift((name, code), "NoAction()", None),
                code,
                mask,
                &[code],
                Some(expected),
                's',
            );
        }
    }
}

#[test]
fn keyboard_xkb_focus_restores_custom_and_ordinary_shift_together() {
    for (gated, ordinary) in [
        (SHIFT_KEYS[0], SHIFT_KEYS[1]),
        (SHIFT_KEYS[1], SHIFT_KEYS[0]),
    ] {
        run_keyboard(|env, hwnd| {
            let _window = VirtualKeyboardWindow::register(env, hwnd);
            let api = Exports::resolve();
            let mut host = gated_shift(gated, SHIFT_TO_MOD4, Some(ordinary));
            let (gated_vk, ordinary_vk) = if gated.1 == 42 {
                (160, 161)
            } else {
                (161, 160)
            };
            // AltGr went up while the custom Shift was held. The ordinary
            // Shift was pressed outside the window before focus returned.
            host.enter_held(hwnd, [MOD4 | SHIFT, 0, 0, 0], &[gated.1, ordinary.1]);
            pump_virtual_hwnd_events(env);
            assert!(get(hwnd, PM_REMOVE).is_none());
            assert_focus_modifier(gated_vk, true, true);
            assert_focus_modifier(ordinary_vk, true, true);
            compare_shift_text(&mut host, env, hwnd, &api, MOD4 | SHIFT, Some('A'), '☂');

            send(
                &mut host,
                env,
                hwnd,
                [MOD4, 0, 0, 0],
                &[(ordinary.1, false)],
            );
            take(hwnd, 0x101, 16, ordinary.1 as u16);
            assert_focus_modifier(gated_vk, true, true);
            assert_focus_modifier(ordinary_vk, false, false);
            compare_shift_text(&mut host, env, hwnd, &api, MOD4, Some('a'), '☂');

            send(&mut host, env, hwnd, [0; 4], &[(gated.1, false)]);
            take(hwnd, 0x101, 16, gated.1 as u16);
            assert_focus_modifier(gated_vk, false, false);
            assert_focus_modifier(16, false, false);
            assert!(get(hwnd, PM_REMOVE).is_none());
        });
    }
}

#[test]
fn keyboard_xkb_shift_action_after_altgr() {
    for (name, code) in SHIFT_KEYS {
        for (alt_first, alt_up_first) in
            [(true, true), (true, false), (false, true), (false, false)]
        {
            run_keyboard(|env, hwnd| {
                let _window = VirtualKeyboardWindow::register(env, hwnd);
                let api = Exports::resolve();
                let mut host = gated_shift((name, code), SHIFT_TO_MOD4, None);
                let shift = |host: &mut TestKeyboard, mask| {
                    send(host, env, hwnd, [mask, 0, 0, 0], &[(code, true)]);
                    take(hwnd, 0x100, 16, code as u16);
                };
                let alt = |host: &mut TestKeyboard, mask| {
                    send(host, env, hwnd, [mask, 0, 0, 0], &[(100, true)]);
                    take(hwnd, 0x100, 17, 29);
                    take(hwnd, 0x100, 18, 0x138);
                };
                let mask = if alt_first {
                    alt(&mut host, 0);
                    shift(&mut host, 32);
                    32 | 64
                } else {
                    shift(&mut host, 0);
                    alt(&mut host, 1);
                    32 | 1
                };
                assert_eq!(host.profile().symbol(65, true, false, true), Some(None));
                let compare_keys = |host: &mut TestKeyboard, mask, a, other| {
                    compare_shift_text(host, env, hwnd, &api, mask, a, other);
                };
                let other = if alt_first { '☂' } else { 's' };
                compare_keys(&mut host, mask, (!alt_first).then_some('😀'), other);
                if alt_up_first {
                    // Releasing AltGr first must not change the Shift action.
                    let remaining = if alt_first { 64 } else { 1 };
                    send(&mut host, env, hwnd, [remaining, 0, 0, 0], &[(100, false)]);
                    take(hwnd, 0x101, 17, 29);
                    take(hwnd, 0x105, 18, 0x138);
                    assert!(unsafe { hle_get_key_state(16) } < 0);
                    assert!(unsafe { hle_get_key_state(165) } >= 0);
                    compare_keys(
                        &mut host,
                        remaining,
                        Some(if alt_first { 'a' } else { 'A' }),
                        other,
                    );
                    send(&mut host, env, hwnd, [0; 4], &[(code, false)]);
                } else {
                    send(&mut host, env, hwnd, [32, 0, 0, 0], &[(code, false)]);
                    take(hwnd, 0x101, 16, code as u16);
                    compare_keys(&mut host, 32, None, 's');
                    send(&mut host, env, hwnd, [0; 4], &[(100, false)]);
                }
                while get(hwnd, PM_REMOVE).is_some() {}
                // Compact the queue once or twice before the guest sees
                // either modifier. Only Shift survives the completed Alt tap.
                if alt_first {
                    host.send(hwnd, [0; 4], &[(100, true)]);
                    host.send(hwnd, [32, 0, 0, 0], &[(code, true)]);
                } else {
                    host.send(hwnd, [0; 4], &[(code, true)]);
                    host.send(hwnd, [1, 0, 0, 0], &[(100, true)]);
                }
                host.send(hwnd, [mask, 0, 0, 0], &[(100, false)]);
                let remaining = if alt_first { 64 } else { 1 };
                let count = if alt_up_first { 4100 } else { 8200 };
                let taps: Vec<_> = (0..count).flat_map(|_| [(31, true), (31, false)]).collect();
                host.send(hwnd, [remaining, 0, 0, 0], &taps);
                pump_virtual_hwnd_events(env);
                let mut messages = 0;
                while let Some(msg) = get(hwnd, PM_REMOVE) {
                    assert_eq!(msg.w_param, 83);
                    messages += 1;
                }
                assert!(messages < 64);
                assert!(unsafe { hle_get_key_state(16) } < 0);
                assert!(unsafe { hle_get_key_state(17) } >= 0);
                assert!(unsafe { hle_get_key_state(165) } >= 0);
                compare_keys(
                    &mut host,
                    remaining,
                    Some(if alt_first { 'a' } else { 'A' }),
                    other,
                );
                send(&mut host, env, hwnd, [0; 4], &[(code, false)]);
                take(hwnd, 0x101, 16, code as u16);
                // A new Shift press without AltGr is ordinary Shift again.
                shift(&mut host, 0);
                compare_keys(&mut host, 1, Some('A'), 's');
                send(&mut host, env, hwnd, [0; 4], &[(code, false)]);
                take(hwnd, 0x101, 16, code as u16);
                assert!(unsafe { hle_get_key_state(16) } >= 0);
                assert!(unsafe { hle_get_key_state(165) } >= 0);
            });
        }
    }
}
