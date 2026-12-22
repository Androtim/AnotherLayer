use super::*;
use crate::window::{tests::test_recorder, CreateWindowDesc, PM_NOREMOVE, PM_REMOVE};
use std::sync::Arc;

fn window(rt: &WindowRuntime) -> u64 {
    rt.create_window_ex(
        true,
        CreateWindowDesc {
            style: 0x10cf0000,
            ..Default::default()
        },
        &test_recorder(),
    )
    .unwrap()
}

fn next(rt: &WindowRuntime, remove: u32) -> Option<WindowMessage> {
    rt.peek_message_a(0, WM_INPUT, WM_INPUT, remove, &test_recorder())
}

fn delta(packet: &RawInputPacket) -> (i32, i32) {
    let bytes = packet.as_slice();
    (
        i32::from_le_bytes(bytes[36..40].try_into().unwrap()),
        i32::from_le_bytes(bytes[40..44].try_into().unwrap()),
    )
}

#[test]
fn raw_mouse_signed_fraction_and_packet_layout() {
    let rt = WindowRuntime::new();
    let h = window(&rt);
    assert!(rt.register_raw_mouse(Some((0, 0))));
    rt.post_relative_motion(h, 256, -256);
    rt.raw_pointer_focus(h, true);
    for (x, y) in [
        (192, -192),
        (-192, 192),
        (-255, 255),
        (255, -255),
        (64, -64),
        (64, -64),
        (64, -64),
    ] {
        rt.post_relative_motion(h, x, y);
        assert!(next(&rt, PM_NOREMOVE).is_none());
    }
    rt.post_relative_motion(h, 64, -64);
    let msg = next(&rt, PM_NOREMOVE).unwrap();
    assert_eq!((msg.hwnd, msg.wparam), (h, 0));
    rt.finish_raw_input(h, msg.lparam);
    assert_eq!(next(&rt, PM_REMOVE), Some(msg));
    let packet = rt.raw_input_data(msg.lparam).unwrap();
    let bytes = packet.as_slice();
    assert_eq!(&bytes[..8], &[0, 0, 0, 0, 48, 0, 0, 0]);
    assert_eq!(
        &bytes[8..16],
        &(VIRTUAL_RAW_MOUSE_HANDLE as u64).to_le_bytes()
    );
    assert_eq!(&bytes[16..36], &[0; 20]);
    assert_eq!(delta(&packet), (1, -1));
    assert_eq!(&bytes[44..], &[0; 4]);
    rt.finish_raw_input(h, msg.lparam);
    assert!(rt.raw_input_data(msg.lparam).is_none());

    for (x, y) in [(i32::MAX, i32::MIN), (i32::MIN, i32::MAX)] {
        rt.raw_pointer_focus(h, true);
        rt.post_relative_motion(h, x, y);
        rt.post_relative_motion(h, x, y);
        let mut sum = (0, 0);
        for _ in 0..2 {
            let pair = delta(
                &rt.raw_input_data(next(&rt, PM_REMOVE).unwrap().lparam)
                    .unwrap(),
            );
            sum.0 += pair.0;
            sum.1 += pair.1;
        }
        assert_eq!(sum, (x / 128, y / 128));
    }
}

#[test]
fn raw_mouse_focus_and_registration_reset_fractions() {
    let rt = WindowRuntime::new();
    let (a, b) = (window(&rt), window(&rt));
    rt.raw_pointer_focus(a, true);
    rt.post_relative_motion(a, 256, 256);
    assert!(rt.register_raw_mouse(Some((0, 0))));
    for change in 0..3 {
        rt.post_relative_motion(a, 192, -192);
        match change {
            0 => {
                rt.raw_pointer_focus(a, false);
                rt.raw_pointer_focus(a, true);
            }
            1 => {
                assert!(rt.register_raw_mouse(None));
                assert!(rt.register_raw_mouse(Some((0, 0))));
            }
            _ => {
                assert!(rt.register_raw_mouse(Some((b, 0))));
            }
        }
        rt.post_relative_motion(a, 64, -64);
        assert!(next(&rt, PM_REMOVE).is_none());
        rt.raw_pointer_focus(a, false);
        rt.raw_pointer_focus(a, true);
    }
    assert!(!rt.register_raw_mouse(Some((999, 0))));
    rt.post_relative_motion(a, 256, 0);
    let msg = next(&rt, PM_REMOVE).unwrap();
    assert_eq!(msg.hwnd, b);
    rt.finish_raw_input(a, msg.lparam);
    assert!(rt.raw_input_data(msg.lparam).is_some());
    rt.post_relative_motion(a, 256, 0);
    rt.destroy_window(b, &test_recorder());
    assert!(rt.raw_input_data(msg.lparam).is_none());
    rt.post_relative_motion(a, 256, 0);
    assert!(next(&rt, PM_REMOVE).is_none());
}

#[test]
fn raw_mouse_target_thread_owns_removed_handles() {
    let rt = Arc::new(WindowRuntime::new());
    let a = window(&rt);
    rt.raw_pointer_focus(a, true);
    let worker = Arc::clone(&rt);
    let (send, recv) = std::sync::mpsc::channel();
    let (ack, resume) = std::sync::mpsc::channel();
    let timeout = std::time::Duration::from_secs(5);
    let thread = thread::spawn(move || {
        let b = window(&worker);
        assert!(worker.register_raw_mouse(Some((b, 0))));
        worker.post_relative_motion(a, 256, 0);
        let msg = next(&worker, PM_NOREMOVE).unwrap();
        send.send(msg).unwrap();
        resume.recv_timeout(timeout).unwrap();
        assert_eq!(next(&worker, PM_REMOVE), Some(msg));
        send.send(msg).unwrap();
        resume.recv_timeout(timeout).unwrap();
        assert!(worker.raw_input_data(msg.lparam).is_some());
    });
    for _ in 0..2 {
        let msg = recv.recv_timeout(timeout).unwrap();
        assert!(next(&rt, PM_REMOVE).is_none());
        assert!(rt.raw_input_data(msg.lparam).is_none());
        assert!(rt.drain_raw_input(MOUSE_PACKET_SIZE).unwrap().is_empty());
        assert_eq!(rt.raw_queue_status(true), 0);
        rt.finish_raw_input(msg.hwnd, msg.lparam);
        ack.send(()).unwrap();
    }
    thread.join().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn raw_mouse_guest_switch_invalidates_handles_and_remainders() {
    use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
    let input = Arc::new(crate::InputRuntime::new());
    let rt = WindowRuntime::for_linux_guest(&input);
    let _owner = GuestThreadGuard::enter(&input, true);
    let h = window(&rt);
    rt.raw_pointer_focus(h, true);
    assert!(rt.register_raw_mouse(Some((h, 0))));
    rt.post_relative_motion(h, 448, 0);
    let msg = next(&rt, PM_NOREMOVE).unwrap();
    {
        let other = Arc::new(crate::InputRuntime::new());
        let _foreign = GuestThreadGuard::enter(&other, true);
        assert!(!rt.register_raw_mouse(None));
        assert!(rt.raw_input_data(msg.lparam).is_none());
        assert!(next(&rt, PM_REMOVE).is_none());
    }
    assert!(rt.raw_input_data(msg.lparam).is_some());
    rt.clear_raw_input();
    rt.raw_pointer_focus(h, true);
    assert!(rt.register_raw_mouse(Some((0, 0))));
    rt.post_relative_motion(h, 64, 0);
    assert!(rt.raw_input_data(msg.lparam).is_none());
    assert!(next(&rt, PM_REMOVE).is_none());
    rt.post_relative_motion(h, 192, 0);
    assert_ne!(next(&rt, PM_REMOVE).unwrap().lparam, msg.lparam);
}

#[test]
fn raw_mouse_mixed_reads_preserve_other_messages_and_window_order() {
    let rt = WindowRuntime::new();
    let (a, b) = (window(&rt), window(&rt));
    rt.raw_pointer_focus(a, true);
    assert!(rt.register_raw_mouse(Some((0, 0))));
    rt.post_relative_motion(a, 256, -256);
    let first = next(&rt, PM_NOREMOVE).unwrap();
    assert_eq!(next(&rt, PM_NOREMOVE), Some(first));
    assert!(!rt.post_message(a, WM_INPUT, 0, first.lparam));
    assert!(rt.post_message(a, 0x401, 0, first.lparam));
    assert!(rt.post_message(a, WM_INPUT, 0, 9));
    assert!(rt.register_raw_mouse(Some((b, 0))));
    rt.post_relative_motion(a, 512, -512);
    assert!(rt.register_raw_mouse(Some((a, 0))));
    rt.post_relative_motion(a, 768, -768);
    assert_eq!(next(&rt, PM_REMOVE), Some(first));
    let buffer = rt.drain_raw_input(2 * MOUSE_PACKET_SIZE).unwrap();
    assert_eq!(
        buffer.iter().map(delta).collect::<Vec<_>>(),
        [(2, -2), (3, -3)]
    );
    assert_eq!(delta(&rt.raw_input_data(first.lparam).unwrap()), (1, -1));
    assert_eq!(rt.raw_queue_status(true), 0);
    assert_eq!(next(&rt, PM_REMOVE).unwrap().lparam, 9);
    assert_eq!(
        rt.peek_message_a(0, 0x401, 0x401, PM_REMOVE, &test_recorder())
            .unwrap()
            .lparam,
        first.lparam
    );
    assert!(next(&rt, PM_REMOVE).is_none());
    rt.finish_raw_input(a, first.lparam);
    assert!(rt.raw_input_data(first.lparam).is_none());
}

#[test]
fn raw_mouse_buttons_wheels_and_legacy_fallback() {
    let rt = WindowRuntime::new();
    let h = window(&rt);
    for legacy in [0, RIDEV_NOLEGACY] {
        assert!(rt.register_raw_mouse(Some((h, legacy))));
        rt.raw_pointer_focus(h, false);
        assert!(!rt.route_mouse_message(h, 0x201, 0));
        rt.raw_pointer_focus(h, true);
        assert_eq!(rt.route_mouse_message(h, 0x200, 0), legacy != 0);
        for (msg, flag, value) in [
            (0x201, 1, 0),
            (0x202, 2, 0),
            (0x204, 4, 0),
            (0x205, 8, 0),
            (0x207, 16, 0),
            (0x208, 32, 0),
            (0x20a, 1024, -120),
            (0x20e, 2048, 60),
        ] {
            assert_eq!(
                rt.route_mouse_message(h, msg, ((value as u32) << 16) | 9),
                legacy != 0
            );
            let batch = rt.drain_raw_input(2 * MOUSE_PACKET_SIZE).unwrap();
            assert_eq!(batch.len(), 1);
            let pkt = batch[0].as_slice();
            assert_eq!(u16::from_le_bytes(pkt[28..30].try_into().unwrap()), flag);
            assert_eq!(i16::from_le_bytes(pkt[30..32].try_into().unwrap()), value);
            assert_eq!(&pkt[32..], &[0; 16]);
        }
    }
}

#[test]
fn raw_mouse_slow_or_absent_reader_preserves_buttons_and_bounds_handles() {
    for slow in [false, true] {
        let rt = WindowRuntime::new();
        let h = window(&rt);
        assert!(rt.register_raw_mouse(Some((h, RIDEV_NOLEGACY))));
        rt.raw_pointer_focus(h, true);
        let rec = test_recorder();
        let initial = rt.window_state(h).unwrap().pending_messages;
        let mut buttons = Vec::new();
        let mut handles = Vec::new();
        let mut read = || {
            let msg = rt.peek_message_a(h, WM_INPUT, WM_INPUT, PM_REMOVE, &rec)?;
            let packet = rt.raw_input_data(msg.lparam).unwrap();
            let bytes = packet.as_slice();
            handles.push(msg.lparam);
            if bytes[28] != 0 {
                buttons.push(bytes[28]);
            } else {
                assert!(matches!(delta(&packet), (1, -1) | (-1, 1)));
            }
            Some(())
        };
        for i in 0..10_000 {
            let dx = if i % 2 == 0 { 256 } else { -256 };
            rt.post_relative_motion(h, dx, -dx);
            if i == 5000 || i == 9000 {
                assert!(rt.route_mouse_message(h, if i == 5000 { 0x201 } else { 0x202 }, 0));
            }
            if slow && i % 10 == 0 {
                read().unwrap();
            }
        }
        let pending = rt.window_state(h).unwrap().pending_messages - initial;
        assert!(pending <= MAX_PENDING);
        while read().is_some() {}
        assert_eq!(buttons, [1, 2]);
        assert!(handles.len() > MAX_DELIVERED);
        assert_eq!(
            handles
                .into_iter()
                .filter(|&id| rt.raw_input_data(id).is_some())
                .count(),
            MAX_DELIVERED
        );
        assert_eq!(rt.raw_queue_status(true), 0);
    }
}

#[test]
fn raw_mouse_peek_and_buffer_agree_on_arrival_after_retargeting() {
    let rt = WindowRuntime::new();
    let (a, b) = (window(&rt), window(&rt));
    rt.raw_pointer_focus(a, true);
    for (n, target) in [(1, b), (2, a), (3, b)] {
        assert!(rt.register_raw_mouse(Some((target, 0))));
        rt.post_relative_motion(a, n * 256, 0);
    }
    // A later key release on A must not skip the two older mouse packets.
    assert!(rt.post_message(a, 0x101, 0x11, 0));
    let first = next(&rt, PM_NOREMOVE).unwrap();
    assert_eq!(
        rt.peek_message_a(0, WM_INPUT, 0x101, PM_NOREMOVE, &test_recorder()),
        Some(first)
    );
    assert_eq!(first.hwnd, b);
    assert_eq!(next(&rt, PM_REMOVE), Some(first));
    assert_eq!(delta(&rt.raw_input_data(first.lparam).unwrap()), (1, 0));
    let rest = rt.drain_raw_input(2 * MOUSE_PACKET_SIZE).unwrap();
    assert_eq!(rest.iter().map(delta).collect::<Vec<_>>(), [(2, 0), (3, 0)]);
    assert!(next(&rt, PM_REMOVE).is_none());
}

#[test]
fn raw_mouse_hidden_source_and_duplicate_registration() {
    use crate::window::{SW_HIDE, SW_MINIMIZE, SW_SHOW};
    let rt = WindowRuntime::new();
    let (a, b) = (window(&rt), window(&rt));
    let rec = test_recorder();
    let register = || assert!(rt.register_raw_mouse(Some((b, 0))));
    register();
    rt.raw_pointer_focus(a, true);
    rt.show_window(b, SW_HIDE, &rec);
    for cmd in [SW_HIDE, SW_MINIMIZE, 7, 11] {
        rt.post_relative_motion(a, 192, -192);
        rt.show_window(a, cmd, &rec);
        rt.post_relative_motion(a, 256, -256);
        assert!(next(&rt, PM_REMOVE).is_none());
        rt.show_window(a, SW_SHOW, &rec);
        rt.post_relative_motion(a, 64, -64);
        assert!(next(&rt, PM_REMOVE).is_none());
        register();
        rt.post_relative_motion(a, 192, -192);
        let msg = next(&rt, PM_REMOVE).unwrap();
        assert_eq!(msg.hwnd, b);
        assert_eq!(delta(&rt.raw_input_data(msg.lparam).unwrap()), (1, -1));
    }
}

#[test]
fn raw_mouse_order_includes_modifiers_on_the_source_window() {
    for reverse in [false, true] {
        let rt = WindowRuntime::new();
        let rec = test_recorder();
        let (a, b) = (window(&rt), window(&rt));
        let (source, target) = if reverse { (b, a) } else { (a, b) };
        assert!(rt.register_raw_mouse(Some((target, RIDEV_NOLEGACY))));
        rt.raw_pointer_focus(source, true);
        assert!(rt.post_message(source, 0x100, 0x11, 0));
        rt.post_relative_motion(source, 256, 0);
        assert!(rt.route_mouse_message(source, 0x201, 0));
        assert!(rt.post_message(source, 0x101, 0x11, 0));
        let peek = |remove| {
            rt.peek_message_a(0, WM_INPUT, 0x201, remove, &rec)
                .unwrap()
                .message
        };
        assert_eq!(peek(PM_NOREMOVE), 0x100);
        for id in [0x100, WM_INPUT, WM_INPUT, 0x101] {
            assert_eq!(peek(PM_REMOVE), id);
        }
    }
}

#[test]
fn raw_mouse_overflow_preserves_press_release_pairs_and_peeked_handle() {
    for (motion, clicks) in [(959, 33), (0, 600)] {
        let rt = WindowRuntime::new();
        let h = window(&rt);
        assert!(rt.register_raw_mouse(Some((h, RIDEV_NOLEGACY))));
        rt.raw_pointer_focus(h, true);
        for _ in 0..motion {
            rt.post_relative_motion(h, 256, 0);
        }
        let mut first = None;
        for _ in 0..clicks {
            assert!(rt.route_mouse_message(h, 0x201, 1));
            if first.is_none() {
                first = next(&rt, PM_NOREMOVE);
            }
            assert!(rt.route_mouse_message(h, 0x202, 0));
        }
        assert_eq!(next(&rt, PM_NOREMOVE), first);
        assert!(rt.raw_input_data(first.unwrap().lparam).is_some());
        let packets = rt.drain_raw_input(usize::MAX).unwrap();
        assert!(packets.len() <= MAX_PENDING);
        let edges: Vec<_> = packets
            .iter()
            .map(|p| p.as_slice()[28])
            .filter(|&b| b != 0)
            .collect();
        assert_eq!(edges.len(), (2 * clicks).min(MAX_PENDING));
        assert!(edges.chunks(2).all(|pair| pair == [1, 2]));
        assert!(next(&rt, PM_REMOVE).is_none());
    }
}

#[test]
fn raw_mouse_overflow_cannot_split_a_new_targets_click() {
    let rt = WindowRuntime::new();
    let (a, b) = (window(&rt), window(&rt));
    rt.raw_pointer_focus(a, true);
    assert!(rt.register_raw_mouse(Some((a, RIDEV_NOLEGACY))));
    for _ in 0..MAX_PENDING / 2 {
        assert!(rt.route_mouse_message(a, 0x201, 1));
        assert!(rt.route_mouse_message(a, 0x202, 0));
    }
    assert_eq!(rt.drain_raw_input(MOUSE_PACKET_SIZE).unwrap().len(), 1);
    assert!(rt.register_raw_mouse(Some((b, RIDEV_NOLEGACY))));
    let down = rt.route_mouse_message(a, 0x201, 1);
    let up = rt.route_mouse_message(a, 0x202, 0);
    assert_eq!(down, up);
    let p = rt.drain_raw_input(usize::MAX).unwrap();
    assert_eq!(p.last().unwrap().as_slice()[28], 2);
}

fn raw_key(rt: &WindowRuntime, hwnd: u64, scan: u16, vkey: u16, action: KeyAction) -> bool {
    let key = HostKey {
        vkey,
        scan,
        action,
        layout: 0,
        text: None,
        dead: false,
        altgr: false,
        locks: 0,
    };
    rt.queues().route_raw_keyboard(
        hwnd,
        key,
        123,
        if action == KeyAction::Up {
            0x101
        } else {
            0x100
        },
    )
}

#[test]
fn raw_mouse_keyboard_reservations_survive_mixed_pressure() {
    use KeyAction::*;
    let rt = WindowRuntime::new();
    let hwnd = window(&rt);
    let registration = Some(Some((hwnd, RIDEV_NOLEGACY)));
    assert!(rt.register_raw_devices(registration, registration));
    rt.raw_pointer_focus(hwnd, true);
    assert!(raw_key(&rt, hwnd, 0x1e, 65, Down));
    let observed = next(&rt, PM_NOREMOVE).unwrap();
    // Alternate motion and repeats until the queue begins rejecting them.
    for _ in 0..MAX_PENDING {
        rt.post_relative_motion(hwnd, 256, -256);
        assert!(raw_key(&rt, hwnd, 0x1e, 65, Repeat));
    }
    assert_eq!(rt.queues().raw.pending.len(), MAX_PENDING - 64);

    let scans = 0x20..0x3f;
    for scan in scans.clone() {
        assert!(raw_key(&rt, hwnd, scan, scan, Down));
    }
    // A click can evict an unread mouse motion. It must still reserve
    // space for its release and respect the existing keyboard reservations.
    assert!(rt.route_mouse_message(hwnd, 0x0201, 0));
    assert!(!raw_key(&rt, hwnd, 0x2a, 0x2a, Held));
    assert!(!raw_key(&rt, hwnd, 0x40, 0x40, Down));
    assert!(!raw_key(&rt, hwnd, 0x40, 0x40, Repeat));
    assert!(!raw_key(&rt, hwnd, 0x40, 0x40, Up));
    {
        let q = rt.queues();
        assert_eq!(q.raw.pending.len() + q.raw.reserved_releases(), MAX_PENDING);
    }

    assert!(rt.route_mouse_message(hwnd, 0x0202, 0));
    for scan in scans {
        assert!(raw_key(&rt, hwnd, scan, scan, Up));
    }
    assert!(rt.register_raw_devices(None, registration));
    // A prescribed Up can still leave the queue after the source hides,
    // with the VK fixed by the admitted make even if the layout changed.
    rt.set_visibility(hwnd, false);
    assert!(raw_key(&rt, hwnd, 0x1e, 90, Up));
    assert_eq!(next(&rt, PM_REMOVE), Some(observed));
    let first = rt.raw_input_data(observed.lparam).unwrap();
    assert_eq!(first.as_slice().len(), KEYBOARD_PACKET_SIZE);
    assert_eq!(first.as_slice()[30], 65);
    let packets = rt.drain_raw_input(usize::MAX).unwrap();
    assert_eq!(packets.len(), MAX_PENDING - 1);
    let last = packets.last().unwrap().as_slice();
    assert_eq!(&last[24..32], &[0x1e, 0, 1, 0, 0, 0, 65, 0]);
    assert!(next(&rt, PM_REMOVE).is_none());
    assert_eq!(rt.queues().raw.reserved_releases(), 0);
}

#[test]
fn raw_mouse_keyboard_reset_releases_only_source_reservations() {
    use KeyAction::*;
    let rt = WindowRuntime::new();
    let (a, b) = (window(&rt), window(&rt));
    assert!(rt.register_raw_devices(None, Some(Some((0, RIDEV_NOLEGACY)))));
    for hwnd in [a, b] {
        assert!(raw_key(&rt, hwnd, 0x1e, 65, Down));
    }
    rt.queues().raw.reset_keyboard(a);
    assert_eq!(rt.queues().raw.reserved_releases(), 1);
    assert!(!raw_key(&rt, a, 0x1e, 65, Up));
    assert!(raw_key(&rt, b, 0x1e, 65, Up));
    assert_eq!(rt.queues().raw.reserved_releases(), 0);
    assert!(raw_key(&rt, a, 0x1e, 65, Down));
    rt.destroy_window(a, &test_recorder());
    assert_eq!(rt.queues().raw.reserved_releases(), 0);
    let packets = rt.drain_raw_input(usize::MAX).unwrap();
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].as_slice()[26], 0);
    assert_eq!(packets[1].as_slice()[26], 1);
}

#[test]
fn raw_mouse_cannot_evict_release_of_observed_click() {
    let rt = WindowRuntime::new();
    let hwnd = window(&rt);
    assert!(rt.register_raw_mouse(Some((hwnd, RIDEV_NOLEGACY))));
    rt.raw_pointer_focus(hwnd, true);
    assert!(rt.route_mouse_message(hwnd, 0x0201, 0));
    let first = next(&rt, PM_NOREMOVE).unwrap();
    for _ in 0..MAX_PENDING / 2 {
        assert!(rt.route_mouse_message(hwnd, 0x0202, 0));
        assert!(rt.route_mouse_message(hwnd, 0x0201, 0));
    }
    assert!(rt.route_mouse_message(hwnd, 0x0202, 0));
    assert_eq!(next(&rt, PM_REMOVE), Some(first));
    let packets = rt.drain_raw_input(usize::MAX).unwrap();
    assert_eq!(packets.len(), MAX_PENDING - 1);
    assert_eq!(packets[0].as_slice()[28], 2);
    assert!(packets[1..]
        .chunks_exact(2)
        .all(|pair| { pair[0].as_slice()[28] == 1 && pair[1].as_slice()[28] == 2 }));
}

#[test]
fn raw_mouse_keyboard_equivalent_retargeting_keeps_press() {
    use crate::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMState;

    let key = HostKey {
        vkey: 65,
        scan: 0x1e,
        action: KeyAction::Down,
        layout: 0,
        text: Some('a'),
        dead: false,
        altgr: false,
        locks: 0,
    };
    for initially_suppressed in [false, true] {
        let rt = WindowRuntime::new();
        let api = GodotUser32FinalAMState::new();
        let source = window(&rt);
        let explicit = Some(Some((source, RIDEV_NOLEGACY)));
        let follows_focus = Some(Some((0, 0)));
        let (initial, changed) = if initially_suppressed {
            (explicit, follows_focus)
        } else {
            (follows_focus, explicit)
        };
        let legacy = || rt.peek_message_a(source, 0x100, 0x101, PM_REMOVE, &test_recorder());
        assert!(rt.register_raw_devices(None, initial));
        rt.post_keyboard(source, key, &api);
        let make = next(&rt, PM_REMOVE).unwrap();
        assert_eq!(make.hwnd, source);
        assert_eq!(legacy().is_none(), initially_suppressed);

        assert!(rt.register_raw_devices(None, changed));
        for action in [KeyAction::Repeat, KeyAction::Up] {
            rt.post_keyboard(source, HostKey { action, ..key }, &api);
            assert_eq!(legacy().is_none(), initially_suppressed);
        }
        let packets = rt.drain_raw_input(2 * KEYBOARD_PACKET_SIZE).unwrap();
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].as_slice()[26], 0);
        assert_eq!(packets[1].as_slice()[26], 1);
        assert_eq!(rt.raw_input_data(make.lparam).unwrap().as_slice()[26], 0);
        assert!(next(&rt, PM_REMOVE).is_none());
    }
}

#[test]
fn raw_mouse_source_destruction_delivers_reserved_system_break_once() {
    for (remove_make, remove_break) in [(false, false), (true, false), (true, true)] {
        let rt = WindowRuntime::new();
        let (source, target) = (window(&rt), window(&rt));
        let registration = Some(Some((target, RIDEV_NOLEGACY)));
        assert!(rt.register_raw_devices(registration, registration));
        rt.raw_pointer_focus(source, true);
        let alt = HostKey {
            scan: 0xe038,
            vkey: 165,
            action: KeyAction::Down,
            layout: 0,
            text: None,
            dead: false,
            altgr: false,
            locks: 0,
        };
        assert!(rt.queues().route_raw_keyboard(source, alt, 10, 0x104));
        let make = remove_make.then(|| next(&rt, PM_REMOVE).unwrap());
        if remove_break {
            let up = HostKey {
                action: KeyAction::Up,
                ..alt
            };
            assert!(rt.queues().route_raw_keyboard(source, up, 11, 0x105));
            assert_eq!(
                rt.raw_input_data(next(&rt, PM_REMOVE).unwrap().lparam)
                    .unwrap()
                    .as_slice()[26],
                3
            );
        }
        // Use the unreserved queue space before destroying the source.
        for _ in 0..MAX_PENDING {
            rt.post_relative_motion(source, 256, -256);
        }
        for _ in 0..32 {
            assert!(rt.route_mouse_message(source, 0x0201, 0));
            assert!(rt.route_mouse_message(source, 0x0202, 0));
        }
        {
            let q = rt.queues();
            assert_eq!(q.raw.pending.len() + q.raw.reserved_releases(), MAX_PENDING);
        }
        assert!(rt.destroy_window(source, &test_recorder()));
        assert!(!rt.destroy_window(source, &test_recorder()));

        if let Some(make) = make {
            assert_eq!(make.hwnd, target);
            assert_eq!(rt.raw_input_data(make.lparam).unwrap().as_slice()[26], 2);
        }
        if remove_break {
            let packets = rt.drain_raw_input(usize::MAX).unwrap();
            assert_eq!(packets.len(), MAX_PENDING);
            assert!(packets
                .iter()
                .all(|p| p.as_slice().len() == MOUSE_PACKET_SIZE));
            continue;
        }
        if !remove_make {
            let make = next(&rt, PM_REMOVE).unwrap();
            assert_eq!(make.hwnd, target);
            assert_eq!(rt.raw_input_data(make.lparam).unwrap().as_slice()[26], 2);
        }
        let motion_and_clicks = rt
            .drain_raw_input((MAX_PENDING - 1 - usize::from(!remove_make)) * MOUSE_PACKET_SIZE)
            .unwrap();
        assert!(motion_and_clicks
            .iter()
            .all(|p| p.as_slice().len() == MOUSE_PACKET_SIZE));
        let release = next(&rt, PM_REMOVE).unwrap();
        assert_eq!(release.hwnd, target);
        rt.finish_raw_input(source, release.lparam);
        let packet = rt.raw_input_data(release.lparam).unwrap();
        assert_eq!(
            &packet.as_slice()[24..36],
            &[0x38, 0, 3, 0, 0, 0, 18, 0, 5, 1, 0, 0]
        );
        rt.finish_raw_input(target, release.lparam);
        assert!(rt.raw_input_data(release.lparam).is_none());
        assert!(next(&rt, PM_REMOVE).is_none());
        assert_eq!(rt.queues().raw.reserved_releases(), 0);
    }
}
