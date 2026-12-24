//! Dynamic Win32 `XInput` physical controller poller (`xinput1_4.dll` -> `xinput9_1_0.dll` fallback).
//!
//! Zero link-time dependency and zero external crates: uses `LoadLibraryW` + `GetProcAddress`
//! on `x86_64` Windows and provides a safe cross-platform stub on non-Windows targets.
// Spec: https://learn.microsoft.com/en-us/windows/win32/xinput/getting-started-with-xinput

use crate::input::{
    InputRuntime, XInputGamepad, XInputVibration, ERROR_DEVICE_NOT_CONNECTED, ERROR_SUCCESS,
    XINPUT_MAX_SLOTS,
};
use std::sync::Mutex;

/// Summary returned by a single [`Win32XInputPoller::poll_into`] pass across slots `0..4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XInputPollSummary {
    pub library_name: &'static str,
    pub connected_mask: u8,
    pub connected_slots: usize,
    pub updated_slots: usize,
    pub rumble_updates: usize,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win32_ffi {
    use super::{XInputGamepad, XInputVibration, ERROR_DEVICE_NOT_CONNECTED, ERROR_SUCCESS};
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub(super) struct RawXInputGamepad {
        pub w_buttons: u16,
        pub b_left_trigger: u8,
        pub b_right_trigger: u8,
        pub s_thumb_lx: i16,
        pub s_thumb_ly: i16,
        pub s_thumb_rx: i16,
        pub s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub(super) struct RawXInputState {
        pub dw_packet_number: u32,
        pub gamepad: RawXInputGamepad,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub(super) struct RawXInputVibration {
        pub w_left_motor_speed: u16,
        pub w_right_motor_speed: u16,
    }

    pub(super) type FnXInputGetState = unsafe extern "system" fn(u32, *mut RawXInputState) -> u32;
    pub(super) type FnXInputSetState =
        unsafe extern "system" fn(u32, *const RawXInputVibration) -> u32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    #[derive(Clone, Copy)]
    pub(super) struct LoadedXInputDll {
        pub _hmodule: *mut c_void,
        pub library_name: &'static str,
        pub get_state: FnXInputGetState,
        pub set_state: FnXInputSetState,
    }

    unsafe impl Send for LoadedXInputDll {}
    unsafe impl Sync for LoadedXInputDll {}

    static XINPUT_DLL: std::sync::OnceLock<Result<LoadedXInputDll, String>> =
        std::sync::OnceLock::new();

    impl LoadedXInputDll {
        pub(super) fn load() -> Result<Self, String> {
            XINPUT_DLL
                .get_or_init(|| {
                    for candidate in ["xinput1_4.dll", "xinput9_1_0.dll"] {
                        let wide: Vec<u16> = candidate.encode_utf16().chain(Some(0)).collect();
                        let hmod = unsafe { LoadLibraryW(wide.as_ptr()) };
                        if hmod.is_null() {
                            continue;
                        }
                        let f_get =
                            unsafe { GetProcAddress(hmod, c"XInputGetState".as_ptr().cast()) };
                        let f_set =
                            unsafe { GetProcAddress(hmod, c"XInputSetState".as_ptr().cast()) };
                        if f_get.is_null() || f_set.is_null() {
                            unsafe {
                                let _ = FreeLibrary(hmod);
                            }
                            continue;
                        }
                        let get_state: FnXInputGetState = unsafe { std::mem::transmute(f_get) };
                        let set_state: FnXInputSetState = unsafe { std::mem::transmute(f_set) };
                        return Ok(Self {
                            _hmodule: hmod,
                            library_name: candidate,
                            get_state,
                            set_state,
                        });
                    }
                    Err("neither xinput1_4.dll nor xinput9_1_0.dll could be loaded".to_owned())
                })
                .clone()
        }

        pub(super) fn read_slot(&self, user_index: u32) -> Result<XInputGamepad, u32> {
            if user_index >= super::XINPUT_MAX_SLOTS as u32 {
                return Err(ERROR_DEVICE_NOT_CONNECTED);
            }
            let mut raw = RawXInputState::default();
            let status = unsafe { (self.get_state)(user_index, &mut raw) };
            if status == ERROR_SUCCESS {
                Ok(XInputGamepad {
                    buttons: raw.gamepad.w_buttons,
                    left_trigger: raw.gamepad.b_left_trigger,
                    right_trigger: raw.gamepad.b_right_trigger,
                    thumb_lx: raw.gamepad.s_thumb_lx,
                    thumb_ly: raw.gamepad.s_thumb_ly,
                    thumb_rx: raw.gamepad.s_thumb_rx,
                    thumb_ry: raw.gamepad.s_thumb_ry,
                })
            } else {
                Err(status)
            }
        }

        pub(super) fn write_rumble(&self, user_index: u32, vib: XInputVibration) -> u32 {
            if user_index >= super::XINPUT_MAX_SLOTS as u32 {
                return ERROR_DEVICE_NOT_CONNECTED;
            }
            let raw = RawXInputVibration {
                w_left_motor_speed: vib.left_motor_speed,
                w_right_motor_speed: vib.right_motor_speed,
            };
            unsafe { (self.set_state)(user_index, &raw) }
        }
    }
}

enum XInputBackend {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    Win32(win32_ffi::LoadedXInputDll),
    Stub,
}

/// Physical Win32 `XInput` poller bridging connected hardware controllers (`0..4`)
/// and rumble motor updates directly with [`InputRuntime`].
pub struct Win32XInputPoller {
    backend: XInputBackend,
    last_rumble: Mutex<[Option<XInputVibration>; XINPUT_MAX_SLOTS]>,
}

impl Win32XInputPoller {
    /// Dynamically loads `xinput1_4.dll` (falling back to `xinput9_1_0.dll`) on `x86_64` Windows.
    /// Returns an `Err` on non-Windows platforms or if no XInput DLL is available.
    pub fn open() -> Result<Self, String> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            let dll = win32_ffi::LoadedXInputDll::load()?;
            Ok(Self {
                backend: XInputBackend::Win32(dll),
                last_rumble: Mutex::new([None; XINPUT_MAX_SLOTS]),
            })
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            Err("Win32 XInput polling is only available on x86_64 Windows".to_owned())
        }
    }

    /// Returns a live [`Win32XInputPoller`] when available, or a safe no-op cross-platform
    /// stub on Linux/non-Windows or headless environments without XInput DLLs.
    #[must_use]
    pub fn open_or_stub() -> Self {
        Self::open().unwrap_or_else(|_| Self::stub())
    }

    /// Creates a safe no-op cross-platform stub poller.
    #[must_use]
    pub fn stub() -> Self {
        Self {
            backend: XInputBackend::Stub,
            last_rumble: Mutex::new([None; XINPUT_MAX_SLOTS]),
        }
    }

    /// Active backend DLL name (`"xinput1_4.dll"`, `"xinput9_1_0.dll"`, or `"stub"`).
    #[must_use]
    pub fn library_name(&self) -> &'static str {
        match &self.backend {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            XInputBackend::Win32(dll) => dll.library_name,
            XInputBackend::Stub => "stub",
        }
    }

    /// Polls all 4 controller slots (`0..4`) into `runtime`, updating connection state,
    /// gamepad axis/button readings, and forwarding any changed `XInputSetState` rumble motors.
    pub fn poll_into(&self, runtime: &InputRuntime) -> XInputPollSummary {
        self.poll_with_ops(
            runtime,
            |_slot| match &self.backend {
                #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                XInputBackend::Win32(dll) => dll.read_slot(_slot),
                XInputBackend::Stub => Err(ERROR_DEVICE_NOT_CONNECTED),
            },
            |_slot, _vib| match &self.backend {
                #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                XInputBackend::Win32(dll) => dll.write_rumble(_slot, _vib),
                XInputBackend::Stub => ERROR_DEVICE_NOT_CONNECTED,
            },
        )
    }

    /// Forwards `runtime.current_vibration(user_index)` directly to `XInputSetState`.
    pub fn forward_rumble(&self, runtime: &InputRuntime, user_index: u32) -> Result<u32, u32> {
        if user_index >= XINPUT_MAX_SLOTS as u32 {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        let vib = runtime.current_vibration(user_index)?;
        let status = match &self.backend {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            XInputBackend::Win32(dll) => dll.write_rumble(user_index, vib),
            XInputBackend::Stub => ERROR_DEVICE_NOT_CONNECTED,
        };
        if status == ERROR_SUCCESS {
            if let Ok(idx) = usize::try_from(user_index) {
                if idx < XINPUT_MAX_SLOTS {
                    let mut cache = self
                        .last_rumble
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    cache[idx] = Some(vib);
                }
            }
        }
        Ok(status)
    }

    /// Runs one deterministic poll pass using caller-provided slot read and rumble write hooks.
    pub fn poll_with_ops<FRead, FRumble>(
        &self,
        runtime: &InputRuntime,
        mut read_slot: FRead,
        mut write_rumble: FRumble,
    ) -> XInputPollSummary
    where
        FRead: FnMut(u32) -> Result<XInputGamepad, u32>,
        FRumble: FnMut(u32, XInputVibration) -> u32,
    {
        let mut connected_mask = 0u8;
        let mut connected_slots = 0usize;
        let mut updated_slots = 0usize;
        let mut rumble_updates = 0usize;

        let mut cache = self
            .last_rumble
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        for slot_idx in 0..XINPUT_MAX_SLOTS {
            let slot = slot_idx as u32;
            match read_slot(slot) {
                Ok(gamepad) => {
                    let _ = runtime.set_connected(slot, true);
                    if runtime.push_input(slot, gamepad).is_ok() {
                        updated_slots += 1;
                    }
                    if slot < 8 {
                        connected_mask |= 1u8 << slot;
                    }
                    connected_slots += 1;

                    if let Ok(target_vib) = runtime.current_vibration(slot) {
                        if cache[slot_idx] != Some(target_vib)
                            && write_rumble(slot, target_vib) == ERROR_SUCCESS
                        {
                            cache[slot_idx] = Some(target_vib);
                            rumble_updates += 1;
                        }
                    }
                }
                Err(_) => {
                    let _ = runtime.set_connected(slot, false);
                    cache[slot_idx] = None;
                }
            }
        }

        XInputPollSummary {
            library_name: self.library_name(),
            connected_mask,
            connected_slots,
            updated_slots,
            rumble_updates,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_START};
    use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-input-win32",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn poll_cycle_handles_zero_to_four_slots_and_forwards_rumble() {
        let rec = test_recorder();
        let runtime = InputRuntime::new();
        let poller = Win32XInputPoller::stub();

        // Pass 1: slots 0 and 2 connected, slots 1 and 3 disconnected.
        let mut sent_rumbles: Vec<(u32, XInputVibration)> = Vec::new();
        let s1 = poller.poll_with_ops(
            &runtime,
            |slot| match slot {
                0 => Ok(XInputGamepad {
                    buttons: XINPUT_GAMEPAD_A,
                    left_trigger: 120,
                    thumb_lx: 16_000,
                    ..XInputGamepad::default()
                }),
                2 => Ok(XInputGamepad {
                    buttons: XINPUT_GAMEPAD_START,
                    right_trigger: 255,
                    ..XInputGamepad::default()
                }),
                _ => Err(ERROR_DEVICE_NOT_CONNECTED),
            },
            |slot, vib| {
                sent_rumbles.push((slot, vib));
                ERROR_SUCCESS
            },
        );

        assert_eq!(s1.connected_mask, 0b0101);
        assert_eq!(s1.connected_slots, 2);
        assert_eq!(s1.updated_slots, 2);
        assert_eq!(s1.rumble_updates, 2);
        assert!(runtime.is_connected(0));
        assert!(!runtime.is_connected(1));
        assert!(runtime.is_connected(2));
        assert!(!runtime.is_connected(3));
        assert_eq!(
            runtime.xinput_get_state(0, &rec).unwrap().gamepad.buttons,
            XINPUT_GAMEPAD_A
        );
        assert_eq!(
            runtime.xinput_get_state(2, &rec).unwrap().gamepad.buttons,
            XINPUT_GAMEPAD_START
        );

        // Apply rumble on slot 0 -> next poll must forward updated vibration once.
        runtime
            .xinput_set_state(0, 32_768, 16_384, &rec)
            .expect("set slot 0 vibration");
        sent_rumbles.clear();
        let s2 = poller.poll_with_ops(
            &runtime,
            |slot| match slot {
                0 | 2 => Ok(XInputGamepad::default()),
                _ => Err(ERROR_DEVICE_NOT_CONNECTED),
            },
            |slot, vib| {
                sent_rumbles.push((slot, vib));
                ERROR_SUCCESS
            },
        );
        assert_eq!(s2.rumble_updates, 1);
        assert_eq!(
            sent_rumbles,
            vec![(
                0,
                XInputVibration {
                    left_motor_speed: 32_768,
                    right_motor_speed: 16_384,
                }
            )]
        );

        // Pass 3: all 4 slots disconnected safely.
        let s3 = poller.poll_into(&runtime);
        assert_eq!(s3.connected_slots, 0);
        for slot in 0..4 {
            assert!(!runtime.is_connected(slot));
        }
        assert_eq!(rec.snapshot(16).rows_lost, 0);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn live_win32_xinput_dll_loads_and_polls_safely() {
        let poller = Win32XInputPoller::open().expect("xinput1_4 or xinput9_1_0 present");
        assert!(matches!(
            poller.library_name(),
            "xinput1_4.dll" | "xinput9_1_0.dll"
        ));
        let runtime = InputRuntime::new();
        let summary = poller.poll_into(&runtime);
        assert!(summary.connected_slots <= XINPUT_MAX_SLOTS);
    }
}
