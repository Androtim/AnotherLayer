use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::win64_os_ext::{default_os_ext, lookup_win64_os_export};
use al_hle::window::WindowRuntime;

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),*) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),*) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
}

const ENTRY_BYTES: usize = 16;
const GUARD_BYTES: usize = 4;
const SENTINEL_BYTE: u8 = 0xa5;
const ERROR_SENTINEL: u32 = 0xfeed_beef;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_INVALID_PARAMETER: u32 = 87;
const RIDEV_REMOVE: u32 = 1;
const RIDEV_NOLEGACY: u32 = 0x30;
const RIDEV_INPUTSINK: u32 = 0x100;
const RIDEV_NOHOTKEYS: u32 = 0x200;
const RIDEV_APPKEYS: u32 = 0x400;
const RIDEV_EXINPUTSINK: u32 = 0x1000;
const RIDEV_DEVNOTIFY: u32 = 0x2000;
const MOUSE_HWND: u64 = 0x1234_5678_90ab_cdef;
const KEYBOARD_HWND: u64 = 0x7654_3210_abcd_ef01;
static LAST_ERROR: AtomicU32 = AtomicU32::new(ERROR_SENTINEL);

fn capture_last_error(error: u32) {
    LAST_ERROR.store(error, Ordering::Relaxed);
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct DeviceBytes([u8; ENTRY_BYTES]);

fn device(usage: u16, flags: u32, hwnd: u64) -> DeviceBytes {
    let mut bytes = [0; ENTRY_BYTES];
    bytes[0..2].copy_from_slice(&1u16.to_le_bytes());
    bytes[2..4].copy_from_slice(&usage.to_le_bytes());
    bytes[4..8].copy_from_slice(&flags.to_le_bytes());
    bytes[8..16].copy_from_slice(&hwnd.to_le_bytes());
    DeviceBytes(bytes)
}

const EMPTY_OUTPUT: [u8; 3 * ENTRY_BYTES + 2 * GUARD_BYTES] =
    [SENTINEL_BYTE; 3 * ENTRY_BYTES + 2 * GUARD_BYTES];

#[repr(align(8))]
struct GuardedOutput([u8; EMPTY_OUTPUT.len()]);

impl GuardedOutput {
    fn device_ptr(&mut self) -> *mut c_void {
        self.0[GUARD_BYTES..].as_mut_ptr().cast()
    }
}

#[test]
fn registered_raw_input_devices_follow_registration_and_window_lifetime() {
    type Register = abi_fn!(fn(*const c_void, u32, u32) -> i32);
    type Query = abi_fn!(fn(*mut c_void, *mut u32, u32) -> u32);
    let resolve = |name| lookup_win64_os_export("user32.dll", name).unwrap() as usize;
    // SAFETY: Both addresses are User32 HLE exports with the Win64 SDK signatures.
    let register_fn: Register = unsafe { std::mem::transmute(resolve("RegisterRawInputDevices")) };
    let query_fn: Query = unsafe { std::mem::transmute(resolve("GetRegisteredRawInputDevices")) };
    let ui = &default_os_ext().engine_ui;
    ui.attach_last_error_setter(Some(capture_last_error));

    let register = |entries: &[DeviceBytes]| {
        LAST_ERROR.store(ERROR_SENTINEL, Ordering::Relaxed);
        // SAFETY: The slice holds the specified number of DWORD-aligned 16-byte Win64 records.
        let result = unsafe {
            register_fn(
                entries.as_ptr().cast(),
                entries.len() as u32,
                ENTRY_BYTES as u32,
            )
        };
        (result, LAST_ERROR.load(Ordering::Relaxed))
    };
    let query = |output, count, size| {
        LAST_ERROR.store(ERROR_SENTINEL, Ordering::Relaxed);
        // SAFETY: All test pointers use initialized, adequately sized local storage or NULL.
        // Deliberately misaligned pointers stay inside their allocations.
        let result = unsafe { query_fn(output, count, size) };
        (result, LAST_ERROR.load(Ordering::Relaxed))
    };
    let assert_read = |capacity, expected: &[DeviceBytes]| {
        let mut output = GuardedOutput(EMPTY_OUTPUT);
        let devices = output.device_ptr();
        assert_eq!(devices as usize % 8, 4);
        let mut count = capacity;
        let written = expected.len() as u32;
        assert_eq!(
            query(devices, &mut count, ENTRY_BYTES as u32),
            (written, ERROR_SENTINEL)
        );
        assert_eq!(count, capacity);
        let end = GUARD_BYTES + expected.len() * ENTRY_BYTES;
        let records = output.0[GUARD_BYTES..end].chunks_exact(ENTRY_BYTES);
        for entry in expected {
            assert!(
                records.clone().any(|record| record == entry.0),
                "missing registered device bytes {:02x?} in {:02x?}",
                entry.0,
                &output.0[GUARD_BYTES..end]
            );
        }
        assert_eq!(output.0[..GUARD_BYTES], EMPTY_OUTPUT[..GUARD_BYTES]);
        assert_eq!(output.0[end..], EMPTY_OUTPUT[end..]);
    };
    let assert_size_query = |input_count, expected| {
        let mut count = input_count;
        assert_eq!(
            query(ptr::null_mut(), &mut count, ENTRY_BYTES as u32),
            (0, ERROR_SENTINEL),
            "size query with {expected} registrations"
        );
        assert_eq!(count, expected);
        count
    };
    let assert_short_buffer = |capacity| {
        let mut output = GuardedOutput(EMPTY_OUTPUT);
        let mut count = capacity;
        assert_eq!(
            query(output.device_ptr(), &mut count, ENTRY_BYTES as u32),
            (u32::MAX, ERROR_INSUFFICIENT_BUFFER)
        );
        assert_eq!(count, 2);
        assert_eq!(output.0, EMPTY_OUTPUT);
        count
    };
    let assert_zero_capacity = |expected_callback_error| {
        let mut output = GuardedOutput(EMPTY_OUTPUT);
        let mut count = 0;
        assert_eq!(
            query(output.device_ptr(), &mut count, ENTRY_BYTES as u32),
            (u32::MAX, expected_callback_error)
        );
        assert_eq!(count, 0);
        assert_eq!(output.0, EMPTY_OUTPUT);
    };

    let mouse = device(2, 0, 0);
    let keyboard = device(6, RIDEV_INPUTSINK, KEYBOARD_HWND);
    assert_eq!(register(&[mouse, keyboard]), (1, 0));
    assert_size_query(1234, 2);
    assert_read(2, &[mouse, keyboard]);
    assert_zero_capacity(ERROR_INVALID_PARAMETER);
    let required = assert_short_buffer(1);
    assert_read(required, &[mouse, keyboard]);

    let updated_mouse = device(2, RIDEV_INPUTSINK | RIDEV_DEVNOTIFY, MOUSE_HWND);
    assert_eq!(register(&[updated_mouse]), (1, 0));
    assert_read(2, &[updated_mouse, keyboard]);
    assert_read(3, &[updated_mouse, keyboard]);
    let remove_mouse = device(2, RIDEV_REMOVE, 0);
    let invalid_remove_keyboard = device(6, RIDEV_REMOVE, KEYBOARD_HWND);
    assert_eq!(
        register(&[remove_mouse, invalid_remove_keyboard]),
        (0, ERROR_INVALID_PARAMETER)
    );
    assert_read(2, &[updated_mouse, keyboard]);

    let mut output = GuardedOutput(EMPTY_OUTPUT);
    let mut count = 3;
    let invalid = (u32::MAX, ERROR_INVALID_PARAMETER);
    assert_eq!(
        query(output.device_ptr(), &mut count, (ENTRY_BYTES - 1) as u32),
        invalid
    );
    assert_eq!(count, 3);
    assert_eq!(
        query(ptr::null_mut(), &mut count, (ENTRY_BYTES - 1) as u32),
        invalid
    );
    assert_eq!(count, 3);
    assert_eq!(
        query(output.device_ptr(), ptr::null_mut(), ENTRY_BYTES as u32),
        invalid
    );
    let mut misaligned_count = GuardedOutput(EMPTY_OUTPUT);
    assert_eq!(
        query(
            output.device_ptr(),
            misaligned_count.0[1..].as_mut_ptr().cast(),
            ENTRY_BYTES as u32,
        ),
        invalid
    );
    assert_eq!(misaligned_count.0, EMPTY_OUTPUT);
    assert_eq!(
        query(
            output.0[GUARD_BYTES + 1..].as_mut_ptr().cast(),
            &mut count,
            ENTRY_BYTES as u32,
        ),
        invalid
    );
    assert_eq!(count, 3);
    assert_eq!(output.0, EMPTY_OUTPUT);
    assert_read(2, &[updated_mouse, keyboard]);

    assert_eq!(register(&[remove_mouse]), (1, 0));
    assert_read(2, &[keyboard]);
    assert_read(2, &[keyboard]);

    // Registration growth makes the previous size query insufficient.
    let old_count = assert_size_query(0, 1);
    assert_eq!(register(&[updated_mouse]), (1, 0));
    let required = assert_short_buffer(old_count);
    assert_read(required, &[updated_mouse, keyboard]);

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "registered-raw-input-devices",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let windows = Arc::new(WindowRuntime::new());
    ui.attach_windows(Arc::clone(&windows));

    // The device list exposes two virtual devices even with no registrations.
    use al_hle::win64_os_ext::godot_user32_batch6::RawInputDeviceListEntry;
    type List = abi_fn!(fn(*mut RawInputDeviceListEntry, *mut u32, u32) -> u32);
    // SAFETY: This address is the User32 HLE export with the Win64 SDK signature.
    let list_fn: List = unsafe { std::mem::transmute(resolve("GetRawInputDeviceList")) };
    let mut available = 0;
    // SAFETY: A NULL list is a size query and available points to a writable UINT.
    let listed = unsafe { list_fn(ptr::null_mut(), &mut available, ENTRY_BYTES as u32) };
    assert_eq!(listed, 0);
    assert_eq!(available, 2);
    assert_size_query(1234, 0);
    assert_read(3, &[]);
    assert_zero_capacity(ERROR_INVALID_PARAMETER);

    let hwnd = windows
        .create_window_ex(true, Default::default(), &recorder)
        .unwrap();
    let live_mouse = device(2, RIDEV_INPUTSINK, hwnd);
    let live_keyboard = device(6, 0, 0);
    let targeted_keyboard = device(6, RIDEV_NOLEGACY | RIDEV_APPKEYS, hwnd);
    assert_eq!(
        register(&[live_mouse, live_keyboard, targeted_keyboard]),
        (1, 0)
    );
    assert_read(2, &[live_mouse, targeted_keyboard]);
    for rejected_keyboard in [
        device(6, RIDEV_REMOVE, hwnd),
        device(6, RIDEV_APPKEYS, hwnd),
        device(6, RIDEV_INPUTSINK, 0),
        device(6, RIDEV_EXINPUTSINK, 0),
        device(6, RIDEV_INPUTSINK | RIDEV_EXINPUTSINK, hwnd),
        device(6, 0x10, hwnd),
        device(6, 0x20, hwnd),
        device(6, 0x8000, hwnd),
        device(6, 0, hwnd + 1),
    ] {
        assert_eq!(
            register(&[remove_mouse, rejected_keyboard]),
            (0, ERROR_INVALID_PARAMETER)
        );
        assert_read(2, &[live_mouse, targeted_keyboard]);
    }

    // The same bit requires NOLEGACY for mouse capture but is valid
    // on its own for keyboard application hotkeys.
    let no_hotkeys = device(6, RIDEV_NOHOTKEYS, hwnd);
    let invalid_capture_mouse = device(2, RIDEV_NOHOTKEYS, hwnd);
    assert_eq!(
        register(&[no_hotkeys, invalid_capture_mouse]),
        (0, ERROR_INVALID_PARAMETER)
    );
    assert_read(2, &[live_mouse, targeted_keyboard]);
    assert_eq!(register(&[no_hotkeys]), (1, 0));
    assert_read(2, &[live_mouse, no_hotkeys]);
    assert!(windows.destroy_window(hwnd, &recorder));
    // Direct WindowRuntime teardown can precede the User32 notification.
    assert_size_query(1234, 0);
    ui.note_window_destroyed(hwnd);
    assert_size_query(1234, 0);
    assert_eq!(register(&[targeted_keyboard]), (0, ERROR_INVALID_PARAMETER));
    assert_eq!(register(&[live_keyboard]), (1, 0));
    assert_read(2, &[live_keyboard]);
    assert_eq!(register(&[device(6, RIDEV_REMOVE, 0)]), (1, 0));
    assert_size_query(1234, 0);

    assert_eq!(register(&[mouse, live_keyboard]), (1, 0));
    assert_read(2, &[mouse, live_keyboard]);
    ui.attach_windows(Arc::new(WindowRuntime::new()));
    assert_read(3, &[]);

    assert_eq!(register(&[live_keyboard]), (1, 0));
    ui.detach_runtime_hooks();
    assert_zero_capacity(ERROR_SENTINEL);
    assert_eq!(ui.last_error(), ERROR_INVALID_PARAMETER);
    assert_read(1, &[]);
    assert_eq!(ui.last_error(), ERROR_INVALID_PARAMETER);
}
