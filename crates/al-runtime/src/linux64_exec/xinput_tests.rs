//! Run only the catalog's synthetic thunks. No PE entry point or device discovery.
use super::*;
use al_hle::win64_os_ext::{
    default_os_ext, lookup_win64_os_export,
    xinput_ext::{ERROR_EMPTY, XINPUT_STATE, XINPUT_VIBRATION, XUSER_INDEX_ANY},
};
use al_hle::{XInputGamepad, XInputVibration, ERROR_DEVICE_NOT_CONNECTED};
use std::sync::{mpsc, Barrier};

const DLLS: [&str; 3] = ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"];
const LEFT: XInputVibration = XInputVibration {
    left_motor_speed: u16::MAX,
    right_motor_speed: 0,
};
const RIGHT: XInputVibration = XInputVibration {
    left_motor_speed: 0,
    right_motor_speed: u16::MAX,
};
const STOP: XInputVibration = XInputVibration {
    left_motor_speed: 0,
    right_motor_speed: 0,
};

struct Session {
    env: Arc<LinuxExecEnv>,
    _thread: GuestThreadGuard,
    _active: ActiveGuestGuard,
    _arena: ExecutableThunkArena,
    events: mpsc::Receiver<XInputVibration>,
}

impl Session {
    fn new(writable: bool) -> Self {
        let (send, events) = mpsc::channel();
        let (env, arena) = tests::xinput_catalog_fixture(|recorder, input| {
            AudioInputComBridge::with_simulated_gamepad(
                recorder,
                input,
                XInputGamepad {
                    buttons: 0x1000,
                    thumb_lx: i16::MAX,
                    ..Default::default()
                },
                writable.then_some(send),
            )
        });
        *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
        default_os_ext()
            .xinput_ext
            .attach_linux_guest(Arc::clone(&env.audio_input_com), env.recorder.clone());
        Self {
            _thread: GuestThreadGuard::enter(&env.input_runtime, true),
            _active: ActiveGuestGuard(Arc::clone(&env.input_runtime)),
            env,
            _arena: arena,
            events,
        }
    }

    fn expect(&self, value: XInputVibration) {
        assert_eq!(self.events.recv_timeout(Duration::from_secs(2)), Ok(value));
    }

    fn api(&self, dll: &str) -> Api {
        let name = std::ffi::CString::new(dll).unwrap();
        // SAFETY: Names are terminated and the fixture keeps the thunk arena alive.
        unsafe {
            let module = hle_load_library_a(name.as_ptr().cast());
            assert!(!module.is_null());
            let lookup = |sym: &str| {
                let name = std::ffi::CString::new(sym).unwrap();
                let addr = hle_get_proc_address(module, name.as_ptr().cast());
                assert_eq!(Some(addr as u64), self.env.hle_thunk_exact_for(dll, sym));
                assert_eq!(
                    hle_target_addr_for(&self.env, dll, sym),
                    lookup_win64_os_export(dll, sym)
                );
                addr
            };
            Api {
                set: std::mem::transmute::<*const c_void, Setter>(lookup("XInputSetState")),
                get: std::mem::transmute::<*const c_void, Getter>(lookup("XInputGetState")),
                caps: std::mem::transmute::<*const c_void, Caps>(lookup("XInputGetCapabilities")),
                enable: std::mem::transmute::<*const c_void, Enable>(lookup("XInputEnable")),
                key: std::mem::transmute::<*const c_void, Keystroke>(lookup("XInputGetKeystroke")),
            }
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.env.input_runtime.shutdown_output();
        default_os_ext().detach_runtime_hooks();
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/xinput/xinput-reference
type Setter = unsafe extern "win64" fn(u32, *const u8) -> u32;
type Getter = unsafe extern "win64" fn(u32, *mut XINPUT_STATE) -> u32;
type Caps = unsafe extern "win64" fn(u32, u32, *mut u8) -> u32;
type Enable = unsafe extern "win64" fn(i32);
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/nf-xinput-xinputgetkeystroke
type Keystroke = unsafe extern "win64" fn(u32, u32, *mut u8) -> u32;

struct Api {
    set: Setter,
    get: Getter,
    caps: Caps,
    enable: Enable,
    key: Keystroke,
}

impl Api {
    fn key(&self, user: u32) -> Result<[u8; 8], u32> {
        let mut bytes = [0xaa; 10];
        // SAFETY: Eight writable bytes, with a sentinel on each side.
        let code = unsafe { (self.key)(user, 0, bytes.as_mut_ptr().add(1)) };
        assert_eq!((bytes[0], bytes[9]), (0xaa, 0xaa));
        if code != 0 {
            assert_eq!(bytes, [0xaa; 10]);
            return Err(code);
        }
        Ok(bytes[1..9].try_into().unwrap())
    }

    fn set(&self, value: XInputVibration) {
        let mut bytes = [0xaa; 6];
        bytes[1..3].copy_from_slice(&value.left_motor_speed.to_le_bytes());
        bytes[3..5].copy_from_slice(&value.right_motor_speed.to_le_bytes());
        let before = bytes;
        // SAFETY: Four readable bytes plus a guard on each side.
        assert_eq!(unsafe { (self.set)(0, bytes.as_ptr().add(1)) }, 0);
        assert_eq!(bytes, before);
    }

    fn check_caps(&self, supported: bool) {
        let mut bytes = [0xaa; 22];
        // SAFETY: Exactly 20 writable bytes between the guard bytes.
        assert_eq!(unsafe { (self.caps)(0, 1, bytes.as_mut_ptr().add(1)) }, 0);
        assert_eq!((bytes[0], bytes[21]), (0xaa, 0xaa));
        assert_eq!(&bytes[17..21], &[if supported { 0xff } else { 0 }; 4]);
    }

    fn read(&self) -> XINPUT_STATE {
        let mut state = XINPUT_STATE::default();
        // SAFETY: The fixture owns the complete 16-byte output buffer.
        assert_eq!(unsafe { (self.get)(0, &mut state) }, 0);
        state
    }

    fn enabled(&self, on: bool) {
        // SAFETY: This catalog thunk takes a single BOOL.
        unsafe { (self.enable)(i32::from(on)) };
    }
}

#[test]
fn xinput_keystroke_polls_first_and_shares_one_queue_across_dlls() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let session = Session::new(false);
    let a = session.api(DLLS[0]);
    let b = session.api(DLLS[1]);
    // SAFETY: Null output is rejected before polling.
    assert_eq!(unsafe { (a.key)(0, 0, ptr::null_mut()) }, 87);
    assert_eq!(a.key(4), Err(ERROR_DEVICE_NOT_CONNECTED));
    assert!(!session.env.input_runtime.is_connected(0));
    // The initial snapshot holds A and the left stick to the right.
    assert_eq!(a.key(XUSER_INDEX_ANY), Ok([0, 0x58, 0, 0, 1, 0, 0, 0]));
    let state = a.read();
    assert_eq!(b.key(0), Ok([0x22, 0x58, 0, 0, 1, 0, 0, 0]));
    assert_eq!(b.key(3), Err(ERROR_DEVICE_NOT_CONNECTED));
    assert_eq!(a.read(), state);
    a.enabled(false);
    assert_eq!(b.key(XUSER_INDEX_ANY), Err(ERROR_EMPTY));
    a.enabled(true);
    assert_eq!(b.key(0), Ok([0, 0x58, 0, 0, 1, 0, 0, 0]));
    session.env.input_runtime.shutdown_output();
    assert_eq!(a.key(0), Err(ERROR_DEVICE_NOT_CONNECTED));
}

#[test]
fn xinput_all_dlls_bind_on_first_call_and_preserve_read_only_input() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for dll in DLLS {
        for writable in [false, true] {
            for first in ["set", "caps", "get"] {
                let session = Session::new(writable);
                let api = session.api(dll);
                let input = &session.env.input_runtime;
                assert!(!input.is_connected(0));
                // SAFETY: Null pointers exercise validation. Other calls supply valid buffers.
                unsafe {
                    assert_eq!((api.get)(0, ptr::null_mut()), 87);
                    assert_eq!((api.set)(0, ptr::null()), 87);
                    assert_eq!((api.caps)(0, 0, ptr::null_mut()), 87);
                    assert_eq!((api.set)(4, [1; 4].as_ptr()), ERROR_DEVICE_NOT_CONNECTED);
                }
                assert!(!input.is_connected(0));
                let advertised = writable || dll == "xinput9_1_0.dll";
                match first {
                    "set" => api.set(LEFT),
                    "caps" => api.check_caps(advertised),
                    _ => assert_eq!(api.read().gamepad.w_buttons, 0x1000),
                }
                assert!(input.is_connected(0));
                // SAFETY: Slot 3 is valid but disconnected. The setter has four readable bytes.
                assert_eq!(
                    unsafe { (api.set)(3, [1; 4].as_ptr()) },
                    ERROR_DEVICE_NOT_CONNECTED
                );
                let state = api.read();
                assert_eq!(state.gamepad.s_thumb_lx, i16::MAX);
                api.check_caps(advertised);
                if first != "set" {
                    api.set(LEFT);
                }
                if writable {
                    session.expect(LEFT);
                }
                assert_eq!(api.read(), state);
                let bridge = &session.env.audio_input_com;
                let id = bridge.game_input_get_current_reading_handle(0).unwrap();
                assert_eq!(
                    bridge
                        .reading_get_gamepad_state(id)
                        .unwrap()
                        .left_thumbstick_x,
                    1.0
                );
                api.set(STOP);
                if writable {
                    session.expect(STOP);
                } else {
                    assert!(session.events.try_recv().is_err());
                }
            }
        }
    }
}

#[test]
fn xinput_disable_and_resume_across_dlls_and_direct_os_calls() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let session = Session::new(true);
    let a = session.api(DLLS[0]);
    let b = session.api(DLLS[1]);
    let c = session.api(DLLS[2]);
    a.set(LEFT);
    session.expect(LEFT);
    b.enabled(false);
    session.expect(STOP);
    assert_eq!(c.read().gamepad, Default::default());
    let ext = &default_os_ext().xinput_ext;
    assert!(!ext.is_enabled());
    a.set(LEFT);
    b.set(STOP);
    // SAFETY: The reference is live for the complete call.
    assert_eq!(
        unsafe { ext.set_state(0, &XINPUT_VIBRATION::from_input(RIGHT)) },
        0
    );
    assert_eq!(session.env.input_runtime.current_vibration(0), Ok(RIGHT));
    assert_eq!(session.events.try_recv(), Err(mpsc::TryRecvError::Empty));
    c.enabled(true);
    session.expect(RIGHT);
    assert_eq!(a.read().gamepad.w_buttons, 0x1000);
    ext.enable(0);
    session.expect(STOP);
    b.set(LEFT);
    c.set(STOP);
    assert_eq!(session.env.input_runtime.current_vibration(0), Ok(STOP));
    assert_eq!(session.events.try_recv(), Err(mpsc::TryRecvError::Empty));
    a.enabled(true);
    assert_eq!(session.events.try_recv(), Err(mpsc::TryRecvError::Empty));
    a.set(RIGHT);
    session.expect(RIGHT);
    LinuxExecEnv::record_exit_and_clean_env(Arc::clone(&session.env), 0, "ExitProcess");
    session.expect(STOP);
    assert!(session.env.input_runtime.output_closed());
    rejected_game_input_create();
    // SAFETY: The four bytes remain readable even though this session has ended.
    assert_eq!(
        unsafe { (a.set)(0, [1; 4].as_ptr()) },
        ERROR_DEVICE_NOT_CONNECTED
    );
}

// Spec: https://learn.microsoft.com/en-us/gaming/gdk/docs/reference/input/gameinput/interfaces/igameinput/igameinput
// The fixture holds the owning COM reference until both callers finish.
unsafe fn game_input_read(object: *mut c_void) -> i32 {
    type Read = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> i32;
    // SAFETY: The fixture supplies a live IGameInput. Slot 4 is GetCurrentReading.
    unsafe {
        let vtable = (*object.cast::<al_hle::AudioInputComObject>()).lp_vtbl;
        let read: Read = std::mem::transmute(*vtable.add(4));
        let mut reading = object;
        let hr = read(object, 0, ptr::null_mut(), &mut reading);
        if hr == 0 {
            assert!(!reading.is_null());
            release_input_object(reading);
        } else {
            assert!(reading.is_null());
        }
        hr
    }
}

unsafe fn release_input_object(object: *mut c_void) {
    // SAFETY: Both IGameInput and IGameInputReading have IUnknown::Release at slot 2.
    unsafe {
        let vtable = (*object.cast::<al_hle::AudioInputComObject>()).lp_vtbl;
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtable.add(2));
        release(object);
    }
}

fn rejected_game_input_create() {
    let mut object = ptr::NonNull::<c_void>::dangling().as_ptr();
    // SAFETY: A valid output slot seeded with a non-null sentinel.
    assert_eq!(
        unsafe { hle_gameinput_create(&mut object) },
        al_hle::d3d12_com::E_FAIL
    );
    assert!(object.is_null());
}

#[test]
fn xinput_old_worker_cannot_control_or_exit_next_guest() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let first = Session::new(true);
    let a = first.api(DLLS[0]);
    a.set(LEFT);
    first.expect(LEFT);
    let old = Arc::clone(&first.env.input_runtime);
    let barrier = Arc::new(Barrier::new(2));
    let gate = Arc::clone(&barrier);
    let (send_object, receive_object) = mpsc::channel::<usize>();
    let (checked, done) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let _worker = GuestThreadGuard::enter(&old, false);
        gate.wait();
        let object = receive_object.recv().unwrap() as *mut c_void;
        let current = LinuxExecEnv::get_env().unwrap();
        assert!(!GuestThreadGuard::owns(&current.input_runtime));
        rejected_game_input_create();
        assert_eq!(
            current
                .audio_input_com
                .game_input_get_current_reading_handle(0),
            Err(al_hle::d3d12_com::E_FAIL)
        );
        // SAFETY: B owns this reference and waits for us before releasing it.
        assert_eq!(
            unsafe { game_input_read(object) },
            al_hle::d3d12_com::E_FAIL
        );
        checked.send(()).unwrap();
        gate.wait();
        let ext = &default_os_ext().xinput_ext;
        // SAFETY: Live, aligned vibration structure for this call.
        assert_eq!(
            unsafe { ext.set_state(0, &XINPUT_VIBRATION::from_input(LEFT)) },
            ERROR_DEVICE_NOT_CONNECTED
        );
        ext.enable(0);
        extern "win64" fn noop(_arg: u64) -> u32 {
            0
        }
        // SAFETY: Valid synthetic thread function with no arguments to dereference.
        let child = unsafe {
            hle_create_thread(
                ptr::null_mut(),
                0,
                noop as *const c_void,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        assert!(child.is_null());
        LinuxExecEnv::record_exit_and_clean_env(current, 1, "late worker");
    });
    barrier.wait();
    GuestThreadGuard::stop_main_thread_output();
    first.expect(STOP);
    drop(first);
    let second = Session::new(true);
    let b = second.api(DLLS[1]);
    assert!(second.env.input_runtime.xinput_enabled());
    assert!(!second.env.input_runtime.is_connected(0));
    let mut object = ptr::null_mut();
    // SAFETY: Null and low pointers are rejected before writes. The last call uses a writable slot.
    unsafe {
        assert_eq!(
            hle_gameinput_create(ptr::null_mut()),
            al_hle::d3d12_com::E_POINTER
        );
        assert_eq!(
            hle_gameinput_create(ptr::NonNull::<*mut c_void>::dangling().as_ptr()),
            al_hle::d3d12_com::E_POINTER
        );
        assert_eq!(hle_gameinput_create(&mut object), 0);
    }
    assert!(!object.is_null());
    send_object.send(object as usize).unwrap();
    done.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(!second.env.input_runtime.is_connected(0));
    // SAFETY: A finished its read attempts. B still owns this reference.
    unsafe {
        assert_eq!(game_input_read(object), 0);
        assert!(second.env.input_runtime.is_connected(0));
        b.enabled(false);
        assert_eq!(game_input_read(object), 0);
        b.enabled(true);
        release_input_object(object);
    }
    b.set(RIGHT);
    second.expect(RIGHT);
    barrier.wait();
    worker.join().unwrap();
    second.expect(RIGHT); // renewal after the old worker tried to disable output
    assert!(second.env.input_runtime.xinput_enabled());
    assert_eq!(second.env.input_runtime.current_vibration(0), Ok(RIGHT));
    assert!(!second.env.guest_exited.load(Ordering::Acquire));
    assert_eq!(b.read().gamepad.w_buttons, 0x1000);
    b.set(STOP);
    second.expect(STOP);
}

#[test]
fn xinput_missing_token_cannot_bind_and_early_cleanup_stops_output() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let guest = Session::new(true);
    let api = guest.api(DLLS[2]);
    std::thread::spawn(move || {
        let ext = &default_os_ext().xinput_ext;
        rejected_game_input_create();
        // SAFETY: The caller owns a valid input buffer but has no guest identity.
        assert_eq!(
            unsafe { ext.set_state(0, &XINPUT_VIBRATION::from_input(LEFT)) },
            ERROR_DEVICE_NOT_CONNECTED
        );
        ext.enable(0);
    })
    .join()
    .unwrap();
    assert!(!guest.env.input_runtime.is_connected(0));
    assert!(guest.env.input_runtime.xinput_enabled());
    api.set(LEFT);
    guest.expect(LEFT);
    let guard = ActiveGuestGuard(Arc::clone(&guest.env.input_runtime));
    drop(guard);
    guest.expect(STOP);
    assert!(LinuxExecEnv::get_env().is_none());
    assert!(guest.env.input_runtime.output_closed());
}

#[test]
fn xinput_worker_exit_preserves_output_until_main_returns_or_faults() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (outcome, via) in [
        (GuestCallOutcome::Returned(42), "EntryReturn"),
        (GuestCallOutcome::ExitedViaJump(42), "SignalFault"),
    ] {
        let session = Session::new(true);
        let api = session.api(DLLS[0]);
        api.set(LEFT);
        session.expect(LEFT);
        let input = Arc::clone(&session.env.input_runtime);
        std::thread::spawn(move || {
            let _guard = GuestThreadGuard::enter(&input, false);
            // SAFETY: Call the ExitThread shim under the runtime jump guard. The
            // synthetic environment has no guest TLS callbacks or mapped PE.
            let result =
                unsafe { call_win64_with_exit_guard(hle_exit_thread as *const () as u64, 21) };
            assert!(matches!(result, GuestCallOutcome::ExitedViaJump(21)));
            assert!(!input.output_closed());
        })
        .join()
        .unwrap();
        api.set(RIGHT);
        session.expect(RIGHT);
        assert_eq!(session.env.finish_main(outcome), 42);
        session.expect(STOP);
        assert_eq!(*session.env.exit_via.lock().unwrap(), via);
        assert!(session.env.input_runtime.output_closed());
    }
}

#[test]
fn xinput_detached_worker_cannot_fall_through_to_standalone_input() {
    let standalone = al_hle::win64_os_ext::xinput_ext::XInputExtState::new();
    let synthetic = Arc::new(InputRuntime::new());
    standalone.attach_input(Arc::clone(&synthetic));
    let old = Arc::new(InputRuntime::new());
    {
        let _worker = GuestThreadGuard::enter(&old, false);
        old.shutdown_output();
        drop(old); // The stale token stays present even after the allocation expires.
        let mut state = XINPUT_STATE::default();
        let mut caps = Default::default();
        // SAFETY: All structures are valid for the duration of their calls.
        unsafe {
            assert_eq!(
                standalone.get_keystroke(0, 0, &mut Default::default()),
                ERROR_DEVICE_NOT_CONNECTED
            );
            assert_eq!(
                standalone.set_state(0, &XINPUT_VIBRATION::from_input(LEFT)),
                ERROR_DEVICE_NOT_CONNECTED
            );
            assert_eq!(
                standalone.get_state(0, &mut state),
                ERROR_DEVICE_NOT_CONNECTED
            );
            assert_eq!(
                standalone.get_capabilities(0, 0, &mut caps),
                ERROR_DEVICE_NOT_CONNECTED
            );
        }
        assert_eq!(synthetic.current_vibration(0), Ok(STOP));
        standalone.enable(0);
    }
    assert!(standalone.is_enabled());
    // SAFETY: The guard is gone. The same standalone setter now works normally.
    assert_eq!(
        unsafe { standalone.set_state(0, &XINPUT_VIBRATION::from_input(LEFT)) },
        0
    );
    assert_eq!(synthetic.current_vibration(0), Ok(LEFT));
}
