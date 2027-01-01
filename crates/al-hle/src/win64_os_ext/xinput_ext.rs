//! Pure-Rust Win64 ABI HLE shims for `xinput1_4.dll`, `xinput1_3.dll`, and `xinput9_1_0.dll`
//! (`XInputGetState`, `XInputSetState`, `XInputGetCapabilities`, `XInputEnable`,
//! `XInputGetBatteryInformation`, `XInputGetKeystroke`, `XInputGetAudioDeviceIds`),
//! built from public Windows SDK XInput specifications with zero external crates.
// Spec: https://learn.microsoft.com/en-us/windows/win32/xinput/xinput-reference

use super::default_os_ext;
use crate::input::{
    InputRuntime, XInputCapabilities, XInputGamepad, XInputState, XInputVibration,
    XINPUT_DEVSUBTYPE_GAMEPAD as INPUT_DEVSUBTYPE_GAMEPAD,
    XINPUT_DEVTYPE_GAMEPAD as INPUT_DEVTYPE_GAMEPAD,
};
use al_core::{
    FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
    SubsystemDomain, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[cfg(target_os = "linux")]
mod keys;
#[cfg(target_os = "linux")]
pub(crate) mod keystrokes;

const XINPUT_DLL: &str = "xinput1_4.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;
const MAX_QUEUED_KEYSTROKES_PER_SLOT: usize = 64;

/// Maximum virtual controller slots supported by XInput (`0..4`).
pub const XUSER_MAX_COUNT: usize = 4;
/// Wildcard user index accepted by `XInputGetKeystroke` (`0x000000FF`).
pub const XUSER_INDEX_ANY: u32 = 0x0000_00FF;

/// Win32 status code returned on success (`0`).
pub const ERROR_SUCCESS: u32 = 0;
/// Win32 status code returned for null or invalid pointer/parameter arguments (`87`).
pub const ERROR_INVALID_PARAMETER: u32 = 87;
/// Win32 status code returned when an output wide-char buffer is too small (`122`).
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
/// Win32 status code returned when a controller slot is disconnected or `>= 4` (`1167`).
pub const ERROR_DEVICE_NOT_CONNECTED: u32 = 1167;
/// Win32 status code returned by `XInputGetKeystroke` when no event is queued (`4306`).
pub const ERROR_EMPTY: u32 = 4306;

/// `XINPUT_DEVTYPE_GAMEPAD` (`0x01`).
pub const XINPUT_DEVTYPE_GAMEPAD: u8 = INPUT_DEVTYPE_GAMEPAD;
/// `XINPUT_DEVSUBTYPE_GAMEPAD` (`0x01`).
pub const XINPUT_DEVSUBTYPE_GAMEPAD: u8 = INPUT_DEVSUBTYPE_GAMEPAD;
/// `XINPUT_FLAG_GAMEPAD` (`0x00000001`).
pub const XINPUT_FLAG_GAMEPAD: u32 = 0x0000_0001;

/// `XINPUT_CAPS_FFB_SUPPORTED` (`0x0001`).
pub const XINPUT_CAPS_FFB_SUPPORTED: u16 = 0x0001;
/// `XINPUT_CAPS_WIRELESS` (`0x0002`).
pub const XINPUT_CAPS_WIRELESS: u16 = 0x0002;
/// `XINPUT_CAPS_VOICE_SUPPORTED` (`0x0004`).
pub const XINPUT_CAPS_VOICE_SUPPORTED: u16 = 0x0004;
/// `XINPUT_CAPS_PMD_SUPPORTED` (`0x0008`).
pub const XINPUT_CAPS_PMD_SUPPORTED: u16 = 0x0008;
/// `XINPUT_CAPS_NO_NAVIGATION` (`0x0010`).
pub const XINPUT_CAPS_NO_NAVIGATION: u16 = 0x0010;

/// Battery device type query for the controller (`BATTERY_DEVTYPE_GAMEPAD`).
pub const BATTERY_DEVTYPE_GAMEPAD: u8 = 0x00;
/// Battery device type query for an attached headset (`BATTERY_DEVTYPE_HEADSET`).
pub const BATTERY_DEVTYPE_HEADSET: u8 = 0x01;

/// `BATTERY_TYPE_DISCONNECTED` (`0x00`).
pub const BATTERY_TYPE_DISCONNECTED: u8 = 0x00;
/// `BATTERY_TYPE_WIRED` (`0x01`).
pub const BATTERY_TYPE_WIRED: u8 = 0x01;
/// `BATTERY_TYPE_ALKALINE` (`0x02`).
pub const BATTERY_TYPE_ALKALINE: u8 = 0x02;
/// `BATTERY_TYPE_NIMH` (`0x03`).
pub const BATTERY_TYPE_NIMH: u8 = 0x03;
/// `BATTERY_TYPE_UNKNOWN` (`0xFF`).
pub const BATTERY_TYPE_UNKNOWN: u8 = 0xFF;

/// `BATTERY_LEVEL_EMPTY` (`0x00`).
pub const BATTERY_LEVEL_EMPTY: u8 = 0x00;
/// `BATTERY_LEVEL_LOW` (`0x01`).
pub const BATTERY_LEVEL_LOW: u8 = 0x01;
/// `BATTERY_LEVEL_MEDIUM` (`0x02`).
pub const BATTERY_LEVEL_MEDIUM: u8 = 0x02;
/// `BATTERY_LEVEL_FULL` (`0x03`).
pub const BATTERY_LEVEL_FULL: u8 = 0x03;

/// `XINPUT_KEYSTROKE_KEYDOWN` (`0x0001`).
pub const XINPUT_KEYSTROKE_KEYDOWN: u16 = 0x0001;
/// `XINPUT_KEYSTROKE_KEYUP` (`0x0002`).
pub const XINPUT_KEYSTROKE_KEYUP: u16 = 0x0002;
/// `XINPUT_KEYSTROKE_REPEAT` (`0x0004`).
pub const XINPUT_KEYSTROKE_REPEAT: u16 = 0x0004;

/// C-ABI `XINPUT_GAMEPAD` structure (12 bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XINPUT_GAMEPAD {
    pub w_buttons: u16,
    pub b_left_trigger: u8,
    pub b_right_trigger: u8,
    pub s_thumb_lx: i16,
    pub s_thumb_ly: i16,
    pub s_thumb_rx: i16,
    pub s_thumb_ry: i16,
}

impl XINPUT_GAMEPAD {
    /// Converts from [`crate::input::XInputGamepad`].
    #[must_use]
    pub const fn from_input(gp: XInputGamepad) -> Self {
        Self {
            w_buttons: gp.buttons,
            b_left_trigger: gp.left_trigger,
            b_right_trigger: gp.right_trigger,
            s_thumb_lx: gp.thumb_lx,
            s_thumb_ly: gp.thumb_ly,
            s_thumb_rx: gp.thumb_rx,
            s_thumb_ry: gp.thumb_ry,
        }
    }

    /// Converts into [`crate::input::XInputGamepad`].
    #[must_use]
    pub const fn to_input(self) -> XInputGamepad {
        XInputGamepad {
            buttons: self.w_buttons,
            left_trigger: self.b_left_trigger,
            right_trigger: self.b_right_trigger,
            thumb_lx: self.s_thumb_lx,
            thumb_ly: self.s_thumb_ly,
            thumb_rx: self.s_thumb_rx,
            thumb_ry: self.s_thumb_ry,
        }
    }
}

/// C-ABI `XINPUT_STATE` structure (16 bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XINPUT_STATE {
    pub dw_packet_number: u32,
    pub gamepad: XINPUT_GAMEPAD,
}

impl XINPUT_STATE {
    /// Converts from [`crate::input::XInputState`].
    #[must_use]
    pub const fn from_input(st: XInputState) -> Self {
        Self {
            dw_packet_number: st.packet_number,
            gamepad: XINPUT_GAMEPAD::from_input(st.gamepad),
        }
    }
}

/// C-ABI `XINPUT_VIBRATION` structure (4 bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XINPUT_VIBRATION {
    pub w_left_motor_speed: u16,
    pub w_right_motor_speed: u16,
}

impl XINPUT_VIBRATION {
    /// Converts from [`crate::input::XInputVibration`].
    #[must_use]
    pub const fn from_input(vib: XInputVibration) -> Self {
        Self {
            w_left_motor_speed: vib.left_motor_speed,
            w_right_motor_speed: vib.right_motor_speed,
        }
    }
}

/// C-ABI `XINPUT_CAPABILITIES` structure (20 bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XINPUT_CAPABILITIES {
    pub dev_type: u8,
    pub sub_type: u8,
    pub flags: u16,
    pub gamepad: XINPUT_GAMEPAD,
    pub vibration: XINPUT_VIBRATION,
}

impl Default for XINPUT_CAPABILITIES {
    fn default() -> Self {
        Self::from_input(XInputCapabilities::default())
    }
}

impl XINPUT_CAPABILITIES {
    /// Converts from [`crate::input::XInputCapabilities`].
    #[must_use]
    pub const fn from_input(caps: XInputCapabilities) -> Self {
        Self {
            dev_type: caps.dev_type,
            sub_type: caps.sub_type,
            flags: caps.flags,
            gamepad: XINPUT_GAMEPAD::from_input(caps.gamepad),
            vibration: XINPUT_VIBRATION::from_input(caps.vibration),
        }
    }
}

/// C-ABI `XINPUT_BATTERY_INFORMATION` structure (2 bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XINPUT_BATTERY_INFORMATION {
    pub battery_type: u8,
    pub battery_level: u8,
}

/// C-ABI `XINPUT_KEYSTROKE` structure (8 bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XINPUT_KEYSTROKE {
    pub virtual_key: u16,
    pub unicode: u16,
    pub flags: u16,
    pub user_index: u8,
    pub hid_code: u8,
}

const _: () = assert!(std::mem::size_of::<XINPUT_GAMEPAD>() == 12);
const _: () = assert!(std::mem::size_of::<XINPUT_STATE>() == 16);
const _: () = assert!(std::mem::size_of::<XINPUT_VIBRATION>() == 4);
const _: () = assert!(std::mem::size_of::<XINPUT_CAPABILITIES>() == 20);
const _: () = assert!(std::mem::size_of::<XINPUT_BATTERY_INFORMATION>() == 2);
const _: () = assert!(std::mem::size_of::<XINPUT_KEYSTROKE>() == 8);

#[inline]
fn is_valid_guest_range(addr: usize, len: usize) -> bool {
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
        && addr
            .checked_add(len)
            .is_some_and(|end| end <= MAX_VALID_GUEST_PTR)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    is_valid_guest_range(ptr as usize, std::mem::size_of::<T>())
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_guest_range(ptr as usize, std::mem::size_of::<T>())
}

#[inline]
fn slot_index(user_index: u32) -> Option<usize> {
    usize::try_from(user_index)
        .ok()
        .filter(|&i| i < XUSER_MAX_COUNT)
}

#[derive(Debug, Clone)]
struct XInputSlotState {
    connected: bool,
    packet_number: u32,
    gamepad: XINPUT_GAMEPAD,
    vibration: XINPUT_VIBRATION,
    capabilities: XINPUT_CAPABILITIES,
    battery_gamepad: XINPUT_BATTERY_INFORMATION,
    battery_headset: XINPUT_BATTERY_INFORMATION,
    keystrokes: VecDeque<XINPUT_KEYSTROKE>,
    render_audio_id: Option<String>,
    capture_audio_id: Option<String>,
}

impl Default for XInputSlotState {
    fn default() -> Self {
        Self {
            connected: false,
            packet_number: 0,
            gamepad: XINPUT_GAMEPAD::default(),
            vibration: XINPUT_VIBRATION::default(),
            capabilities: XINPUT_CAPABILITIES::default(),
            battery_gamepad: XINPUT_BATTERY_INFORMATION {
                battery_type: BATTERY_TYPE_WIRED,
                battery_level: BATTERY_LEVEL_FULL,
            },
            battery_headset: XINPUT_BATTERY_INFORMATION {
                battery_type: BATTERY_TYPE_DISCONNECTED,
                battery_level: BATTERY_LEVEL_EMPTY,
            },
            keystrokes: VecDeque::new(),
            render_audio_id: None,
            capture_audio_id: None,
        }
    }
}

// ACTIVE_ENV identifies the running guest, not the origin of a caller. A
// worker can outlive the 250 ms join window. Its Weak preserves allocation
// identity without keeping the controller session alive.
#[cfg(target_os = "linux")]
mod origin {
    use super::*;
    use std::{cell::RefCell, marker::PhantomData, rc::Rc, sync::Weak};

    thread_local! {
        static CURRENT: RefCell<Option<Thread>> = const { RefCell::new(None) };
    }

    struct Thread {
        input: Weak<InputRuntime>,
        main: bool,
    }

    /// Scoped to one guest thread, including its TLS callbacks. Must be
    /// dropped on that same host thread, outside any guest exit jump.
    #[must_use]
    pub struct GuestThreadGuard(Option<Thread>, PhantomData<Rc<()>>);

    impl GuestThreadGuard {
        pub fn enter(input: &Arc<InputRuntime>, main: bool) -> Self {
            let thread = Thread {
                input: Arc::downgrade(input),
                main,
            };
            Self(CURRENT.with(|slot| slot.replace(Some(thread))), PhantomData)
        }

        pub fn owns(input: &Arc<InputRuntime>) -> bool {
            CURRENT.with(|slot| {
                slot.borrow()
                    .as_ref()
                    .is_some_and(|thread| thread.input.ptr_eq(&Arc::downgrade(input)))
            })
        }

        pub(super) fn present() -> bool {
            CURRENT.with(|slot| slot.borrow().is_some())
        }

        /// ExitThread ends the guest only on its main thread.
        pub fn stop_main_thread_output() {
            let input = CURRENT.with(|slot| {
                slot.borrow()
                    .as_ref()
                    .filter(|thread| thread.main)?
                    .input
                    .upgrade()
            });
            if let Some(input) = input {
                input.shutdown_output();
            }
        }
    }

    impl Drop for GuestThreadGuard {
        fn drop(&mut self) {
            CURRENT.with(|slot| slot.replace(self.0.take()));
        }
    }
}

#[cfg(target_os = "linux")]
pub use origin::GuestThreadGuard;

// A Linux guest never uses the standalone attachment. Keep its bridge, recorder
// and runtime together so a session switch cannot mix them up.
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct LinuxGuest {
    bridge: Arc<crate::AudioInputComBridge>,
    recorder: FlightRecorder,
}

#[cfg(target_os = "linux")]
impl LinuxGuest {
    fn input(&self) -> Option<Arc<InputRuntime>> {
        let input = self.bridge.input_runtime();
        (GuestThreadGuard::owns(&input) && !input.output_closed()).then_some(input)
    }

    fn poll(&self, slot: u32) -> Option<Arc<InputRuntime>> {
        slot_index(slot)?;
        let input = self.input()?;
        self.bridge.sync_live_hardware_non_clobbering();
        (!input.output_closed()).then_some(input)
    }
}

/// Thread-safe Win64 `xinput1_4.dll` / `xinput1_3.dll` / `xinput9_1_0.dll` controller state.
///
/// All 4 virtual slots (`0..4`) default to disconnected (`ERROR_DEVICE_NOT_CONNECTED`) and can be
/// populated via injection helpers or backed by an attached [`crate::input::InputRuntime`].
#[derive(Debug)]
pub struct XInputExtState {
    #[cfg(target_os = "linux")]
    guest: RwLock<Option<Arc<LinuxGuest>>>,
    enabled: AtomicBool,
    slots: Mutex<[XInputSlotState; XUSER_MAX_COUNT]>,
    attached_input: RwLock<Option<Arc<InputRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    fallback_recorder: FlightRecorder,
}

impl Default for XInputExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl XInputExtState {
    /// Creates an isolated XInput extension state with all 4 slots disconnected and enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            guest: RwLock::new(None),
            enabled: AtomicBool::new(true),
            slots: Mutex::new(std::array::from_fn(|_| XInputSlotState::default())),
            attached_input: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            fallback_recorder: FlightRecorder::new(ProvenanceMetadata::new(
                "win64-os-ext-xinput",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        }
    }

    /// Installs the Linux execution session, independent of standalone test inputs.
    #[cfg(target_os = "linux")]
    pub fn attach_linux_guest(
        &self,
        bridge: Arc<crate::AudioInputComBridge>,
        recorder: FlightRecorder,
    ) {
        bridge.enable_guest_output();
        let guest = Arc::new(LinuxGuest { bridge, recorder });
        let old = self
            .guest
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace(guest);
        drop(old);
    }

    #[cfg(target_os = "linux")]
    fn linux_guest(&self) -> Option<Arc<LinuxGuest>> {
        self.guest
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    // Accessory queries need the live connection flags too. Keep this helper
    // separate from the standalone setter and enable paths.
    fn accessory_input(&self) -> Option<Arc<InputRuntime>> {
        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            return guest.input();
        }
        self.attached_input()
    }

    /// Attaches an optional [`InputRuntime`] for live controller state/rumble delegation.
    pub fn attach_input(&self, input: Arc<InputRuntime>) {
        *self
            .attached_input
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(input);
    }

    /// Detaches any currently attached [`InputRuntime`].
    pub fn clear_input(&self) {
        *self
            .attached_input
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Attaches an optional [`FlightRecorder`] for Win64 ABI HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Detaches runtime-scoped [`InputRuntime`] and [`FlightRecorder`] hooks.
    pub fn detach_runtime_hooks(&self) {
        #[cfg(target_os = "linux")]
        {
            let old = self
                .guest
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            drop(old);
        }
        *self
            .attached_input
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets all 4 internal slots to disconnected, clears queues/rumble, and enables XInput.
    pub fn reset(&self) {
        #[cfg(target_os = "linux")]
        if let Some(input) = self.attached_input() {
            input.restart_keystrokes();
        }
        self.enabled.store(true, Ordering::Release);
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in guard.iter_mut() {
            *slot = XInputSlotState::default();
        }
    }

    /// Returns whether XInput input/vibration reporting is currently enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            return guest.input().is_some_and(|input| input.xinput_enabled());
        }
        self.enabled.load(Ordering::Acquire)
    }

    fn attached_input(&self) -> Option<Arc<InputRuntime>> {
        self.attached_input
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn attached_recorder(&self) -> Option<Arc<FlightRecorder>> {
        self.attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn record_call(&self, symbol: &str, detail: String, status: u32) {
        let Some(rec) = self.attached_recorder() else {
            return;
        };
        rec.record_hle_call(XINPUT_DLL, symbol, HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
        fields.insert(
            "error_code".to_owned(),
            TelemetryValue::U64(u64::from(status)),
        );
        rec.emit_event(SubsystemDomain::Hle, "hle.xinput", None, detail, fields);
    }

    /// Connects or disconnects slot `user_index` (`0..4`).
    pub fn set_connected(&self, user_index: u32, connected: bool) -> bool {
        if let Some(input) = self.attached_input() {
            return input.set_connected(user_index, connected);
        }
        let Some(idx) = slot_index(user_index) else {
            return false;
        };
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[idx].connected = connected;
        guard[idx].packet_number = guard[idx].packet_number.wrapping_add(1);
        if !connected {
            guard[idx].gamepad = XINPUT_GAMEPAD::default();
            guard[idx].vibration = XINPUT_VIBRATION::default();
            guard[idx].keystrokes.clear();
        }
        true
    }

    /// Returns `true` if `user_index < 4` and that slot is connected.
    #[must_use]
    pub fn is_connected(&self, user_index: u32) -> bool {
        if let Some(input) = self.attached_input() {
            return input.is_connected(user_index);
        }
        let Some(idx) = slot_index(user_index) else {
            return false;
        };
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[idx].connected
    }

    /// Injects controller input into a connected slot (`0..4`), advancing `dw_packet_number`.
    pub fn push_input(&self, user_index: u32, gamepad: XINPUT_GAMEPAD) -> Result<u32, u32> {
        if let Some(input) = self.attached_input() {
            return input.push_input(user_index, gamepad.to_input());
        }
        let idx = slot_index(user_index).ok_or(ERROR_DEVICE_NOT_CONNECTED)?;
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard[idx].connected {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        guard[idx].gamepad = gamepad;
        guard[idx].packet_number = guard[idx].packet_number.wrapping_add(1);
        Ok(guard[idx].packet_number)
    }

    /// Reads the active motor vibration values for a connected slot (`0..4`).
    pub fn current_vibration(&self, user_index: u32) -> Result<XINPUT_VIBRATION, u32> {
        if let Some(input) = self.attached_input() {
            return input
                .current_vibration(user_index)
                .map(XINPUT_VIBRATION::from_input);
        }
        let idx = slot_index(user_index).ok_or(ERROR_DEVICE_NOT_CONNECTED)?;
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard[idx].connected {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        Ok(guard[idx].vibration)
    }

    /// Sets custom capabilities reported by `XInputGetCapabilities` for slot `user_index` (`0..4`).
    pub fn set_capabilities(&self, user_index: u32, caps: XINPUT_CAPABILITIES) -> bool {
        let Some(idx) = slot_index(user_index) else {
            return false;
        };
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[idx].capabilities = caps;
        true
    }

    /// Configures battery status reported by `XInputGetBatteryInformation` for slot `user_index` (`0..4`).
    pub fn set_battery_info(
        &self,
        user_index: u32,
        dev_type: u8,
        info: XINPUT_BATTERY_INFORMATION,
    ) -> bool {
        let Some(idx) = slot_index(user_index) else {
            return false;
        };
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match dev_type {
            BATTERY_DEVTYPE_GAMEPAD => {
                guard[idx].battery_gamepad = info;
                true
            }
            BATTERY_DEVTYPE_HEADSET => {
                guard[idx].battery_headset = info;
                true
            }
            _ => false,
        }
    }

    /// Enqueues a synthetic keystroke event returned by `XInputGetKeystroke`.
    pub fn push_keystroke(&self, user_index: u32, mut keystroke: XINPUT_KEYSTROKE) -> bool {
        let Some(idx) = slot_index(user_index) else {
            return false;
        };
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard[idx].connected {
            return false;
        }
        keystroke.user_index = idx as u8;
        if guard[idx].keystrokes.len() >= MAX_QUEUED_KEYSTROKES_PER_SLOT {
            guard[idx].keystrokes.pop_front();
        }
        guard[idx].keystrokes.push_back(keystroke);
        true
    }

    /// Configures optional Core Audio render/capture device IDs for `XInputGetAudioDeviceIds`.
    pub fn set_audio_device_ids(
        &self,
        user_index: u32,
        render_id: Option<&str>,
        capture_id: Option<&str>,
    ) -> bool {
        let Some(idx) = slot_index(user_index) else {
            return false;
        };
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[idx].render_audio_id = render_id.map(str::to_owned);
        guard[idx].capture_audio_id = capture_id.map(str::to_owned);
        true
    }

    /// `XInputGetState(dwUserIndex, pState)`.
    ///
    /// # Safety
    /// `p_state` must be null or point to 16 writable bytes for [`XINPUT_STATE`].
    pub unsafe fn get_state(&self, dw_user_index: u32, p_state: *mut XINPUT_STATE) -> u32 {
        if !is_valid_guest_mut_ptr(p_state) {
            self.record_call(
                "XInputGetState",
                format!("XInputGetState(slot={dw_user_index}, invalid pState) -> ERROR_INVALID_PARAMETER"),
                ERROR_INVALID_PARAMETER,
            );
            return ERROR_INVALID_PARAMETER;
        }

        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            let Some(input) = guest.poll(dw_user_index) else {
                return ERROR_DEVICE_NOT_CONNECTED;
            };
            return match input.xinput_get_state(dw_user_index, &guest.recorder) {
                Ok(state) => {
                    // SAFETY: The caller provides 16 writable bytes. Alignment is optional.
                    unsafe { ptr::write_unaligned(p_state, XINPUT_STATE::from_input(state)) };
                    ERROR_SUCCESS
                }
                Err(code) => code,
            };
        } else if GuestThreadGuard::present() {
            // A late worker must not fall through to a standalone attachment.
            return ERROR_DEVICE_NOT_CONNECTED;
        }

        let enabled = self.is_enabled();
        let res = if let Some(input) = self.attached_input() {
            let rec_holder = self.attached_recorder();
            let rec = rec_holder.as_deref().unwrap_or(&self.fallback_recorder);
            input.xinput_get_state(dw_user_index, rec).map(|st| {
                let mut raw = XINPUT_STATE::from_input(st);
                if !enabled {
                    raw.gamepad = XINPUT_GAMEPAD::default();
                }
                raw
            })
        } else {
            let guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot_index(dw_user_index)
                .filter(|&i| guard[i].connected)
                .map(|i| XINPUT_STATE {
                    dw_packet_number: guard[i].packet_number,
                    gamepad: if enabled {
                        guard[i].gamepad
                    } else {
                        XINPUT_GAMEPAD::default()
                    },
                })
                .ok_or(ERROR_DEVICE_NOT_CONNECTED)
        };

        match res {
            Ok(state) => {
                // SAFETY: `p_state` passed `is_valid_guest_mut_ptr` validation above.
                unsafe { ptr::write_unaligned(p_state, state) };
                self.record_call(
                    "XInputGetState",
                    format!(
                        "XInputGetState(slot={dw_user_index}, enabled={enabled}) -> pkt={}",
                        state.dw_packet_number
                    ),
                    ERROR_SUCCESS,
                );
                ERROR_SUCCESS
            }
            Err(err) => {
                self.record_call(
                    "XInputGetState",
                    format!("XInputGetState(slot={dw_user_index}) -> err={err}"),
                    err,
                );
                err
            }
        }
    }

    /// `XInputSetState(dwUserIndex, pVibration)`.
    ///
    /// # Safety
    /// `p_vibration` must be null or point to 4 readable bytes for [`XINPUT_VIBRATION`].
    pub unsafe fn set_state(
        &self,
        dw_user_index: u32,
        p_vibration: *const XINPUT_VIBRATION,
    ) -> u32 {
        if !is_valid_guest_ptr(p_vibration) {
            self.record_call(
                "XInputSetState",
                format!("XInputSetState(slot={dw_user_index}, invalid pVibration) -> ERROR_INVALID_PARAMETER"),
                ERROR_INVALID_PARAMETER,
            );
            return ERROR_INVALID_PARAMETER;
        }

        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            if slot_index(dw_user_index).is_none() || guest.input().is_none() {
                return ERROR_DEVICE_NOT_CONNECTED;
            }
            // SAFETY: The caller provides four readable bytes, possibly unaligned.
            let value = unsafe { ptr::read_unaligned(p_vibration) };
            // The bridge snapshots the addressed generation before it polls.
            return guest
                .bridge
                .xinput_set_state(
                    dw_user_index,
                    value.w_left_motor_speed.into(),
                    value.w_right_motor_speed.into(),
                    &guest.recorder,
                )
                .map_or_else(|code| code, |_| ERROR_SUCCESS);
        } else if GuestThreadGuard::present() {
            // A late worker must not fall through to a standalone attachment.
            return ERROR_DEVICE_NOT_CONNECTED;
        }

        // SAFETY: `p_vibration` passed `is_valid_guest_ptr` validation above.
        let requested = unsafe { ptr::read_unaligned(p_vibration) };
        let enabled = self.is_enabled();
        let applied = if enabled {
            requested
        } else {
            XINPUT_VIBRATION::default()
        };

        let status = if let Some(input) = self.attached_input() {
            let rec_holder = self.attached_recorder();
            let rec = rec_holder.as_deref().unwrap_or(&self.fallback_recorder);
            match input.xinput_set_state(
                dw_user_index,
                u32::from(applied.w_left_motor_speed),
                u32::from(applied.w_right_motor_speed),
                rec,
            ) {
                Ok(_) => ERROR_SUCCESS,
                Err(code) => code,
            }
        } else {
            let mut guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match slot_index(dw_user_index).filter(|&i| guard[i].connected) {
                Some(idx) => {
                    guard[idx].vibration = applied;
                    ERROR_SUCCESS
                }
                None => ERROR_DEVICE_NOT_CONNECTED,
            }
        };

        self.record_call(
            "XInputSetState",
            format!(
                "XInputSetState(slot={dw_user_index}, L={}, R={}, enabled={enabled}) -> {status}",
                applied.w_left_motor_speed, applied.w_right_motor_speed
            ),
            status,
        );
        status
    }

    /// `XInputGetCapabilities(dwUserIndex, dwFlags, pCapabilities)`.
    ///
    /// # Safety
    /// `p_capabilities` must be null or point to 20 writable bytes for [`XINPUT_CAPABILITIES`].
    pub unsafe fn get_capabilities(
        &self,
        dw_user_index: u32,
        dw_flags: u32,
        p_capabilities: *mut XINPUT_CAPABILITIES,
    ) -> u32 {
        if !is_valid_guest_mut_ptr(p_capabilities) {
            self.record_call(
                "XInputGetCapabilities",
                format!(
                    "XInputGetCapabilities(slot={dw_user_index}, invalid pCapabilities) -> ERROR_INVALID_PARAMETER"
                ),
                ERROR_INVALID_PARAMETER,
            );
            return ERROR_INVALID_PARAMETER;
        }

        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            let Some(input) = guest.poll(dw_user_index) else {
                return ERROR_DEVICE_NOT_CONNECTED;
            };
            return match input.xinput_get_capabilities(dw_user_index, dw_flags, &guest.recorder) {
                Ok(caps) => {
                    // SAFETY: The caller provides 20 writable bytes. Alignment is optional.
                    unsafe {
                        ptr::write_unaligned(p_capabilities, XINPUT_CAPABILITIES::from_input(caps))
                    };
                    ERROR_SUCCESS
                }
                Err(code) => code,
            };
        } else if GuestThreadGuard::present() {
            // A late worker must not fall through to a standalone attachment.
            return ERROR_DEVICE_NOT_CONNECTED;
        }

        let res = if let Some(input) = self.attached_input() {
            let rec_holder = self.attached_recorder();
            let rec = rec_holder.as_deref().unwrap_or(&self.fallback_recorder);
            input
                .xinput_get_capabilities(dw_user_index, dw_flags, rec)
                .map(XINPUT_CAPABILITIES::from_input)
        } else {
            let guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot_index(dw_user_index)
                .filter(|&i| guard[i].connected)
                .map(|i| guard[i].capabilities)
                .ok_or(ERROR_DEVICE_NOT_CONNECTED)
        };

        match res {
            Ok(caps) => {
                // SAFETY: `p_capabilities` passed `is_valid_guest_mut_ptr` validation above.
                unsafe { ptr::write_unaligned(p_capabilities, caps) };
                self.record_call(
                    "XInputGetCapabilities",
                    format!(
                        "XInputGetCapabilities(slot={dw_user_index}, flags=0x{dw_flags:x}) -> type={}, sub={}",
                        caps.dev_type, caps.sub_type
                    ),
                    ERROR_SUCCESS,
                );
                ERROR_SUCCESS
            }
            Err(err) => {
                self.record_call(
                    "XInputGetCapabilities",
                    format!("XInputGetCapabilities(slot={dw_user_index}, flags=0x{dw_flags:x}) -> err={err}"),
                    err,
                );
                err
            }
        }
    }

    /// `XInputEnable(enable)`: toggles controller input reporting and zeroes active rumble when disabled.
    pub fn enable(&self, enable: i32) {
        let on = enable != 0;
        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            if let Some(input) = guest.input() {
                if on {
                    // Invalidate unplugged bindings before resuming a saved request.
                    guest.bridge.sync_live_hardware_non_clobbering();
                }
                input.xinput_enable(on);
                guest.recorder.record_hle_call(
                    XINPUT_DLL,
                    "XInputEnable",
                    HleCallDisposition::Handled,
                );
            }
            return;
        } else if GuestThreadGuard::present() {
            // A late worker must not fall through to a standalone attachment.
            return;
        }
        #[cfg(target_os = "linux")]
        if on && !self.enabled.load(Ordering::Acquire) {
            if let Some(input) = self.attached_input() {
                input.restart_keystrokes();
            }
        }
        self.enabled.store(on, Ordering::Release);
        if !on {
            {
                let mut guard = self
                    .slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for slot in guard.iter_mut() {
                    slot.vibration = XINPUT_VIBRATION::default();
                }
            }
            if let Some(input) = self.attached_input() {
                let rec_holder = self.attached_recorder();
                let rec = rec_holder.as_deref().unwrap_or(&self.fallback_recorder);
                for slot in 0..(XUSER_MAX_COUNT as u32) {
                    if input.is_connected(slot) {
                        let _ = input.xinput_set_state(slot, 0, 0, rec);
                    }
                }
            }
        }
        self.record_call(
            "XInputEnable",
            format!("XInputEnable(enable={on})"),
            ERROR_SUCCESS,
        );
    }

    /// `XInputGetBatteryInformation(dwUserIndex, devType, pBatteryInformation)`.
    ///
    /// # Safety
    /// `p_battery_information` must be null or point to 2 writable bytes for
    /// [`XINPUT_BATTERY_INFORMATION`].
    pub unsafe fn get_battery_information(
        &self,
        dw_user_index: u32,
        dev_type: u8,
        p_battery_information: *mut XINPUT_BATTERY_INFORMATION,
    ) -> u32 {
        if !is_valid_guest_mut_ptr(p_battery_information) {
            self.record_call(
                "XInputGetBatteryInformation",
                format!(
                    "XInputGetBatteryInformation(slot={dw_user_index}, invalid out ptr) -> ERROR_INVALID_PARAMETER"
                ),
                ERROR_INVALID_PARAMETER,
            );
            return ERROR_INVALID_PARAMETER;
        }

        let Some(idx) = slot_index(dw_user_index) else {
            self.record_call(
                "XInputGetBatteryInformation",
                format!("XInputGetBatteryInformation(slot={dw_user_index}) -> ERROR_DEVICE_NOT_CONNECTED"),
                ERROR_DEVICE_NOT_CONNECTED,
            );
            return ERROR_DEVICE_NOT_CONNECTED;
        };

        let connected_via_input = self
            .accessory_input()
            .map(|input| input.is_connected(dw_user_index));

        let info = {
            let guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let is_conn = connected_via_input.unwrap_or(guard[idx].connected);
            if !is_conn {
                Err(ERROR_DEVICE_NOT_CONNECTED)
            } else {
                match dev_type {
                    BATTERY_DEVTYPE_GAMEPAD => Ok(guard[idx].battery_gamepad),
                    BATTERY_DEVTYPE_HEADSET => Ok(guard[idx].battery_headset),
                    _ => Err(ERROR_INVALID_PARAMETER),
                }
            }
        };

        match info {
            Ok(bat) => {
                // SAFETY: `p_battery_information` passed `is_valid_guest_mut_ptr` validation above.
                unsafe { ptr::write_unaligned(p_battery_information, bat) };
                self.record_call(
                    "XInputGetBatteryInformation",
                    format!(
                        "XInputGetBatteryInformation(slot={dw_user_index}, dev={dev_type}) -> type={}, level={}",
                        bat.battery_type, bat.battery_level
                    ),
                    ERROR_SUCCESS,
                );
                ERROR_SUCCESS
            }
            Err(err) => {
                self.record_call(
                    "XInputGetBatteryInformation",
                    format!(
                        "XInputGetBatteryInformation(slot={dw_user_index}, dev={dev_type}) -> err={err}"
                    ),
                    err,
                );
                err
            }
        }
    }

    /// `XInputGetKeystroke(dwUserIndex, dwReserved, pKeystroke)`.
    ///
    /// # Safety
    /// `p_keystroke` must be null or point to 8 writable bytes for [`XINPUT_KEYSTROKE`].
    pub unsafe fn get_keystroke(
        &self,
        dw_user_index: u32,
        _dw_reserved: u32,
        p_keystroke: *mut XINPUT_KEYSTROKE,
    ) -> u32 {
        if !is_valid_guest_mut_ptr(p_keystroke) {
            self.record_call(
                "XInputGetKeystroke",
                format!("XInputGetKeystroke(slot={dw_user_index}, invalid out ptr) -> ERROR_INVALID_PARAMETER"),
                ERROR_INVALID_PARAMETER,
            );
            return ERROR_INVALID_PARAMETER;
        }

        #[cfg(target_os = "linux")]
        if let Some(guest) = self.linux_guest() {
            // A poll services all four pads. Validate a specific user before discovery.
            if dw_user_index != XUSER_INDEX_ANY && slot_index(dw_user_index).is_none() {
                return ERROR_DEVICE_NOT_CONNECTED;
            }
            let Some(input) = guest.input() else {
                return ERROR_DEVICE_NOT_CONNECTED;
            };
            guest.bridge.sync_live_hardware_non_clobbering();
            guest.recorder.record_hle_call(
                XINPUT_DLL,
                "XInputGetKeystroke",
                HleCallDisposition::Handled,
            );
            return match input.xinput_get_keystroke(dw_user_index) {
                Ok(event) => {
                    // SAFETY: The caller provides eight writable bytes, possibly unaligned.
                    unsafe { ptr::write_unaligned(p_keystroke, event) };
                    ERROR_SUCCESS
                }
                Err(code) => code,
            };
        } else if GuestThreadGuard::present() {
            return ERROR_DEVICE_NOT_CONNECTED;
        }

        let enabled = self.is_enabled();
        let attached_input = self.attached_input();

        let outcome = {
            let mut guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot_is_connected = |idx: usize| -> bool {
                attached_input
                    .as_ref()
                    .map_or(guard[idx].connected, |inp| inp.is_connected(idx as u32))
            };

            if dw_user_index == XUSER_INDEX_ANY {
                let any_connected = (0..XUSER_MAX_COUNT).any(slot_is_connected);
                if !any_connected {
                    Err(ERROR_DEVICE_NOT_CONNECTED)
                } else if !enabled {
                    Err(ERROR_EMPTY)
                } else {
                    let mut popped = None;
                    for (idx, slot) in guard.iter_mut().enumerate() {
                        let conn = attached_input
                            .as_ref()
                            .map_or(slot.connected, |inp| inp.is_connected(idx as u32));
                        if conn {
                            if let Some(ev) = slot.keystrokes.pop_front() {
                                popped = Some(ev);
                                break;
                            }
                        }
                    }
                    popped.ok_or(ERROR_EMPTY)
                }
            } else if let Some(idx) = slot_index(dw_user_index) {
                if !slot_is_connected(idx) {
                    Err(ERROR_DEVICE_NOT_CONNECTED)
                } else if !enabled {
                    Err(ERROR_EMPTY)
                } else {
                    guard[idx].keystrokes.pop_front().ok_or(ERROR_EMPTY)
                }
            } else {
                Err(ERROR_DEVICE_NOT_CONNECTED)
            }
        };

        // Standalone harnesses can supply explicit events. When that queue
        // is empty, the attached Linux runtime still has its report history.
        #[cfg(target_os = "linux")]
        let outcome = match (&attached_input, outcome) {
            (Some(input), Err(ERROR_EMPTY)) if enabled => input.xinput_get_keystroke(dw_user_index),
            (_, result) => result,
        };
        match outcome {
            Ok(ev) => {
                // SAFETY: `p_keystroke` passed `is_valid_guest_mut_ptr` validation above.
                unsafe { ptr::write_unaligned(p_keystroke, ev) };
                self.record_call(
                    "XInputGetKeystroke",
                    format!(
                        "XInputGetKeystroke(slot={dw_user_index}) -> vk=0x{:04x}",
                        ev.virtual_key
                    ),
                    ERROR_SUCCESS,
                );
                ERROR_SUCCESS
            }
            Err(err) => {
                self.record_call(
                    "XInputGetKeystroke",
                    format!("XInputGetKeystroke(slot={dw_user_index}) -> err={err}"),
                    err,
                );
                err
            }
        }
    }

    /// `XInputGetAudioDeviceIds(dwUserIndex, pRenderDeviceId, pRenderCount, pCaptureDeviceId, pCaptureCount)`.
    ///
    /// # Safety
    /// Non-null pointers must obey Win64 writable buffer contracts matching their paired `*Count`
    /// wide-char capacities.
    pub unsafe fn get_audio_device_ids(
        &self,
        dw_user_index: u32,
        p_render_device_id: *mut u16,
        p_render_count: *mut u32,
        p_capture_device_id: *mut u16,
        p_capture_count: *mut u32,
    ) -> u32 {
        let bad_ptr = (!p_render_device_id.is_null()
            && !is_valid_guest_mut_ptr(p_render_device_id))
            || (!p_render_count.is_null() && !is_valid_guest_mut_ptr(p_render_count))
            || (!p_capture_device_id.is_null() && !is_valid_guest_mut_ptr(p_capture_device_id))
            || (!p_capture_count.is_null() && !is_valid_guest_mut_ptr(p_capture_count))
            || (!p_render_device_id.is_null() && p_render_count.is_null())
            || (!p_capture_device_id.is_null() && p_capture_count.is_null())
            || (p_render_count.is_null() && p_capture_count.is_null());

        if bad_ptr {
            self.record_call(
                "XInputGetAudioDeviceIds",
                format!(
                    "XInputGetAudioDeviceIds(slot={dw_user_index}, invalid ptrs) -> ERROR_INVALID_PARAMETER"
                ),
                ERROR_INVALID_PARAMETER,
            );
            return ERROR_INVALID_PARAMETER;
        }

        let Some(idx) = slot_index(dw_user_index) else {
            self.record_call(
                "XInputGetAudioDeviceIds",
                format!(
                    "XInputGetAudioDeviceIds(slot={dw_user_index}) -> ERROR_DEVICE_NOT_CONNECTED"
                ),
                ERROR_DEVICE_NOT_CONNECTED,
            );
            return ERROR_DEVICE_NOT_CONNECTED;
        };

        let attached_input = self.accessory_input();
        let (connected, render_id, capture_id) = {
            let guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let conn = attached_input
                .as_ref()
                .map_or(guard[idx].connected, |inp| inp.is_connected(dw_user_index));
            (
                conn,
                guard[idx].render_audio_id.clone(),
                guard[idx].capture_audio_id.clone(),
            )
        };

        if !connected {
            self.record_call(
                "XInputGetAudioDeviceIds",
                format!(
                    "XInputGetAudioDeviceIds(slot={dw_user_index}) -> ERROR_DEVICE_NOT_CONNECTED"
                ),
                ERROR_DEVICE_NOT_CONNECTED,
            );
            return ERROR_DEVICE_NOT_CONNECTED;
        }

        // SAFETY: All non-null pointers and paired counts were validated above.
        let ok_render =
            unsafe { write_audio_id_out(p_render_device_id, p_render_count, render_id.as_deref()) };
        // SAFETY: All non-null pointers and paired counts were validated above.
        let ok_capture = unsafe {
            write_audio_id_out(p_capture_device_id, p_capture_count, capture_id.as_deref())
        };

        let status = if ok_render && ok_capture {
            ERROR_SUCCESS
        } else {
            ERROR_INSUFFICIENT_BUFFER
        };
        self.record_call(
            "XInputGetAudioDeviceIds",
            format!("XInputGetAudioDeviceIds(slot={dw_user_index}) -> {status}"),
            status,
        );
        status
    }
}

unsafe fn write_audio_id_out(p_id: *mut u16, p_count: *mut u32, configured: Option<&str>) -> bool {
    if p_count.is_null() {
        return true;
    }
    let Some(text) = configured else {
        // SAFETY: `p_count` was validated by `is_valid_guest_mut_ptr`.
        let avail = unsafe { ptr::read_unaligned(p_count) };
        if !p_id.is_null() && avail > 0 {
            // SAFETY: `p_id` was validated and caller declared `avail >= 1` wide chars.
            unsafe { ptr::write_unaligned(p_id, 0) };
        }
        // SAFETY: `p_count` was validated by `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(p_count, 0) };
        return true;
    };

    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let needed = u32::try_from(units.len()).unwrap_or(u32::MAX);
    // SAFETY: `p_count` was validated by `is_valid_guest_mut_ptr`.
    let avail = unsafe { ptr::read_unaligned(p_count) };
    // SAFETY: `p_count` was validated by `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(p_count, needed) };

    if p_id.is_null() {
        return true;
    }
    if avail < needed {
        return false;
    }
    let byte_len = match units.len().checked_mul(std::mem::size_of::<u16>()) {
        Some(n) => n,
        None => return false,
    };
    if !is_valid_guest_range(p_id as usize, byte_len) {
        return false;
    }
    for (i, &unit) in units.iter().enumerate() {
        // SAFETY: `p_id` was validated and `avail >= needed == units.len()`.
        unsafe { ptr::write_unaligned(p_id.add(i), unit) };
    }
    true
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_xinput_get_state(dw_user_index: u32, p_state: *mut XINPUT_STATE) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `XInputExtState::get_state`.
    unsafe { ctx.xinput_ext.get_state(dw_user_index, p_state) }
});

win64_abi_fn!(hle_xinput_set_state(
    dw_user_index: u32,
    p_vibration: *const XINPUT_VIBRATION,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `XInputExtState::set_state`.
    unsafe { ctx.xinput_ext.set_state(dw_user_index, p_vibration) }
});

win64_abi_fn!(hle_xinput_get_capabilities(
    dw_user_index: u32,
    dw_flags: u32,
    p_capabilities: *mut XINPUT_CAPABILITIES,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `XInputExtState::get_capabilities`.
    unsafe {
        ctx.xinput_ext
            .get_capabilities(dw_user_index, dw_flags, p_capabilities)
    }
});

// Spec: https://learn.microsoft.com/en-us/windows/win32/xinput/xinput-versions
// 9.1.0 always reports the fixed gamepad profile for a connected slot.
#[cfg(target_os = "linux")]
win64_abi_fn!(hle_xinput_get_capabilities_910(slot: u32, flags: u32, out: *mut XINPUT_CAPABILITIES) -> u32 {
    let ext = &default_os_ext().xinput_ext;
    if let Some(guest) = ext.linux_guest() {
        if !is_valid_guest_mut_ptr(out) {
            return ERROR_INVALID_PARAMETER;
        }
        let Some(input) = guest.poll(slot) else {
            return ERROR_DEVICE_NOT_CONNECTED;
        };
        return match input.xinput_get_capabilities(slot, flags, &guest.recorder) {
            Ok(_) => {
                // SAFETY: The guest provides a 20-byte writable capability structure.
                unsafe { ptr::write_unaligned(out, XINPUT_CAPABILITIES::default()) };
                ERROR_SUCCESS
            }
            Err(code) => code,
        };
    }
    // SAFETY: The regular helper performs the same guest pointer checks.
    unsafe { ext.get_capabilities(slot, flags, out) }
});

win64_abi_fn!(hle_xinput_enable(enable: i32) -> () {
    default_os_ext().xinput_ext.enable(enable);
});

win64_abi_fn!(hle_xinput_get_battery_information(
    dw_user_index: u32,
    dev_type: u8,
    p_battery_information: *mut XINPUT_BATTERY_INFORMATION,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `XInputExtState::get_battery_information`.
    unsafe {
        ctx.xinput_ext
            .get_battery_information(dw_user_index, dev_type, p_battery_information)
    }
});

win64_abi_fn!(hle_xinput_get_keystroke(
    dw_user_index: u32,
    dw_reserved: u32,
    p_keystroke: *mut XINPUT_KEYSTROKE,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `XInputExtState::get_keystroke`.
    unsafe {
        ctx.xinput_ext
            .get_keystroke(dw_user_index, dw_reserved, p_keystroke)
    }
});

win64_abi_fn!(hle_xinput_get_audio_device_ids(
    dw_user_index: u32,
    p_render_device_id: *mut u16,
    p_render_count: *mut u32,
    p_capture_device_id: *mut u16,
    p_capture_count: *mut u32,
) -> u32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers validated inside `XInputExtState::get_audio_device_ids`.
    unsafe {
        ctx.xinput_ext.get_audio_device_ids(
            dw_user_index,
            p_render_device_id,
            p_render_count,
            p_capture_device_id,
            p_capture_count,
        )
    }
});

pub(super) fn lookup_export(_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "XInputGetState" | "#2" => hle_xinput_get_state as *const () as usize,
        "XInputSetState" | "#3" => hle_xinput_set_state as *const () as usize,
        #[cfg(target_os = "linux")]
        "XInputGetCapabilities" | "#4" if _dll == "xinput9_1_0.dll" => {
            hle_xinput_get_capabilities_910 as *const () as usize
        }
        "XInputGetCapabilities" | "#4" => hle_xinput_get_capabilities as *const () as usize,
        "XInputEnable" | "#5" => hle_xinput_enable as *const () as usize,
        "XInputGetBatteryInformation" | "#7" => {
            hle_xinput_get_battery_information as *const () as usize
        }
        "XInputGetKeystroke" | "#8" => hle_xinput_get_keystroke as *const () as usize,
        "XInputGetAudioDeviceIds" | "#10" => hle_xinput_get_audio_device_ids as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export};
    use super::*;
    use crate::input::{XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_START};
    use crate::resolver::{classify_import, ImportResolution};
    use al_loader::ImportSymbol;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::{Mutex, MutexGuard};

    static XINPUT_ABI_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct GlobalXInputGuard<'a> {
        _os_ext_lock: MutexGuard<'static, ()>,
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> GlobalXInputGuard<'a> {
        fn acquire() -> Self {
            let os_ext_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
            let lock = XINPUT_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().xinput_ext;
            ext.detach_runtime_hooks();
            ext.reset();
            Self {
                _os_ext_lock: os_ext_lock,
                _lock: lock,
            }
        }
    }

    impl Drop for GlobalXInputGuard<'_> {
        fn drop(&mut self) {
            let ext = &default_os_ext().xinput_ext;
            ext.detach_runtime_hooks();
            ext.reset();
        }
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn test_recorder() -> Arc<FlightRecorder> {
        Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "test-xinput-ext",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )))
    }

    #[test]
    fn xinput_c_abi_struct_sizes_and_offsets_match_windows_sdk() {
        assert_eq!(size_of::<XINPUT_GAMEPAD>(), 12);
        assert_eq!(align_of::<XINPUT_GAMEPAD>(), 2);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, w_buttons), 0);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, b_left_trigger), 2);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, b_right_trigger), 3);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, s_thumb_lx), 4);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, s_thumb_ly), 6);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, s_thumb_rx), 8);
        assert_eq!(offset_of!(XINPUT_GAMEPAD, s_thumb_ry), 10);

        assert_eq!(size_of::<XINPUT_STATE>(), 16);
        assert_eq!(align_of::<XINPUT_STATE>(), 4);
        assert_eq!(offset_of!(XINPUT_STATE, dw_packet_number), 0);
        assert_eq!(offset_of!(XINPUT_STATE, gamepad), 4);

        assert_eq!(size_of::<XINPUT_VIBRATION>(), 4);
        assert_eq!(align_of::<XINPUT_VIBRATION>(), 2);
        assert_eq!(offset_of!(XINPUT_VIBRATION, w_left_motor_speed), 0);
        assert_eq!(offset_of!(XINPUT_VIBRATION, w_right_motor_speed), 2);

        assert_eq!(size_of::<XINPUT_CAPABILITIES>(), 20);
        assert_eq!(align_of::<XINPUT_CAPABILITIES>(), 2);
        assert_eq!(offset_of!(XINPUT_CAPABILITIES, dev_type), 0);
        assert_eq!(offset_of!(XINPUT_CAPABILITIES, sub_type), 1);
        assert_eq!(offset_of!(XINPUT_CAPABILITIES, flags), 2);
        assert_eq!(offset_of!(XINPUT_CAPABILITIES, gamepad), 4);
        assert_eq!(offset_of!(XINPUT_CAPABILITIES, vibration), 16);

        assert_eq!(size_of::<XINPUT_BATTERY_INFORMATION>(), 2);
        assert_eq!(align_of::<XINPUT_BATTERY_INFORMATION>(), 1);
        assert_eq!(offset_of!(XINPUT_BATTERY_INFORMATION, battery_type), 0);
        assert_eq!(offset_of!(XINPUT_BATTERY_INFORMATION, battery_level), 1);

        assert_eq!(size_of::<XINPUT_KEYSTROKE>(), 8);
        assert_eq!(align_of::<XINPUT_KEYSTROKE>(), 2);
    }

    #[test]
    fn resolver_and_win64_export_lookup_cover_all_7_xinput_symbols_across_all_dlls() {
        let syms = [
            "XInputGetState",
            "XInputSetState",
            "XInputGetCapabilities",
            "XInputEnable",
            "XInputGetBatteryInformation",
            "XInputGetKeystroke",
            "XInputGetAudioDeviceIds",
        ];

        for dll in ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"] {
            for sym in syms {
                assert_eq!(
                    classify_win64_os_symbol(dll, sym),
                    Some(ImportResolution::HleImplemented),
                    "classify_win64_os_symbol mismatch for {dll}!{sym}"
                );
                assert_eq!(
                    classify_import(
                        dll,
                        &ImportSymbol::ByName {
                            hint: 0,
                            name: sym.to_owned(),
                        },
                    ),
                    ImportResolution::HleImplemented,
                    "classify_import mismatch for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing lookup_win64_os_export for {dll}!{sym}"
                );
            }
            assert!(lookup_win64_os_export(dll, "XInputNonExistentSymbol").is_none());
            assert_eq!(
                classify_win64_os_symbol(dll, "XInputNonExistentSymbol"),
                None
            );
        }
    }

    #[test]
    fn disconnected_slots_and_out_of_range_user_indices_return_1167() {
        let state = XInputExtState::new();
        let mut st = XINPUT_STATE::default();
        let vib = XINPUT_VIBRATION {
            w_left_motor_speed: 12_000,
            w_right_motor_speed: 24_000,
        };
        let mut caps = XINPUT_CAPABILITIES::default();
        let mut bat = XINPUT_BATTERY_INFORMATION::default();
        let mut ks = XINPUT_KEYSTROKE::default();
        let mut r_cnt = 16u32;
        let mut c_cnt = 16u32;
        let mut r_buf = [0u16; 16];
        let mut c_buf = [0u16; 16];

        unsafe {
            // All 4 slots default to disconnected.
            for slot in 0..4u32 {
                assert!(!state.is_connected(slot));
                assert_eq!(state.get_state(slot, &mut st), ERROR_DEVICE_NOT_CONNECTED);
                assert_eq!(state.set_state(slot, &vib), ERROR_DEVICE_NOT_CONNECTED);
                assert_eq!(
                    state.get_capabilities(slot, XINPUT_FLAG_GAMEPAD, &mut caps),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(
                    state.get_battery_information(slot, BATTERY_DEVTYPE_GAMEPAD, &mut bat),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(
                    state.get_keystroke(slot, 0, &mut ks),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(
                    state.get_audio_device_ids(
                        slot,
                        r_buf.as_mut_ptr(),
                        &mut r_cnt,
                        c_buf.as_mut_ptr(),
                        &mut c_cnt,
                    ),
                    ERROR_DEVICE_NOT_CONNECTED
                );
            }

            assert_eq!(
                state.get_keystroke(XUSER_INDEX_ANY, 0, &mut ks),
                ERROR_DEVICE_NOT_CONNECTED
            );

            // Out-of-range user_index >= 4 must cleanly return ERROR_DEVICE_NOT_CONNECTED.
            for bad_slot in [4u32, 5, 254, u32::MAX] {
                assert!(!state.set_connected(bad_slot, true));
                assert!(!state.is_connected(bad_slot));
                assert_eq!(
                    state.get_state(bad_slot, &mut st),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(state.set_state(bad_slot, &vib), ERROR_DEVICE_NOT_CONNECTED);
                assert_eq!(
                    state.get_capabilities(bad_slot, 0, &mut caps),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(
                    state.get_battery_information(bad_slot, BATTERY_DEVTYPE_GAMEPAD, &mut bat),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(
                    state.get_keystroke(bad_slot, 0, &mut ks),
                    ERROR_DEVICE_NOT_CONNECTED
                );
                assert_eq!(
                    state.get_audio_device_ids(
                        bad_slot,
                        r_buf.as_mut_ptr(),
                        &mut r_cnt,
                        c_buf.as_mut_ptr(),
                        &mut c_cnt,
                    ),
                    ERROR_DEVICE_NOT_CONNECTED
                );
            }
        }
    }

    #[test]
    fn null_and_low_guest_pointers_return_invalid_parameter_safely() {
        let state = XInputExtState::new();
        assert!(state.set_connected(0, true));

        let mut render_buf = [0u16; 8];
        let mut capture_buf = [0u16; 8];
        let mut render_cnt = 8u32;
        let mut capture_cnt = 8u32;

        unsafe {
            assert_eq!(state.get_state(0, ptr::null_mut()), ERROR_INVALID_PARAMETER);
            assert_eq!(
                state.get_state(0, 0x100usize as *mut XINPUT_STATE),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(state.set_state(0, ptr::null()), ERROR_INVALID_PARAMETER);
            assert_eq!(
                state.set_state(0, 0x200usize as *const XINPUT_VIBRATION),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_capabilities(0, 0, ptr::null_mut()),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_capabilities(0, 0, 0x300usize as *mut XINPUT_CAPABILITIES),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_battery_information(0, BATTERY_DEVTYPE_GAMEPAD, ptr::null_mut()),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_battery_information(
                    0,
                    BATTERY_DEVTYPE_GAMEPAD,
                    0x400usize as *mut XINPUT_BATTERY_INFORMATION,
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_keystroke(0, 0, ptr::null_mut()),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_keystroke(0, 0, 0x500usize as *mut XINPUT_KEYSTROKE),
                ERROR_INVALID_PARAMETER
            );

            // XInputGetAudioDeviceIds null-pair and low-address checks:
            assert_eq!(
                state.get_audio_device_ids(
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_audio_device_ids(
                    0,
                    render_buf.as_mut_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_audio_device_ids(
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    capture_buf.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_audio_device_ids(
                    0,
                    0x600usize as *mut u16,
                    &mut render_cnt,
                    capture_buf.as_mut_ptr(),
                    &mut capture_cnt,
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                state.get_audio_device_ids(
                    0,
                    render_buf.as_mut_ptr(),
                    0x700usize as *mut u32,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_INVALID_PARAMETER
            );
        }
    }

    #[test]
    fn win64_abi_injection_packet_increment_vibration_capabilities_and_enable_disable() {
        let _guard = GlobalXInputGuard::acquire();
        let ext = &default_os_ext().xinput_ext;
        let rec = test_recorder();
        ext.attach_recorder(Arc::clone(&rec));

        let fn_get_state: abi_fn!(fn(u32, *mut XINPUT_STATE) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput1_4.dll", "XInputGetState").unwrap() as usize,
            )
        };
        let fn_set_state: abi_fn!(fn(u32, *const XINPUT_VIBRATION) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput1_3.dll", "XInputSetState").unwrap() as usize,
            )
        };
        let fn_get_caps: abi_fn!(fn(u32, u32, *mut XINPUT_CAPABILITIES) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput9_1_0.dll", "XInputGetCapabilities").unwrap()
                    as usize,
            )
        };
        let fn_enable: abi_fn!(fn(i32) -> ()) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput1_4.dll", "XInputEnable").unwrap() as usize,
            )
        };
        let fn_get_bat: abi_fn!(fn(u32, u8, *mut XINPUT_BATTERY_INFORMATION) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput1_4.dll", "XInputGetBatteryInformation").unwrap()
                    as usize,
            )
        };
        let fn_get_ks: abi_fn!(fn(u32, u32, *mut XINPUT_KEYSTROKE) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput1_4.dll", "XInputGetKeystroke").unwrap() as usize,
            )
        };
        let fn_get_audio: abi_fn!(fn(u32, *mut u16, *mut u32, *mut u16, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("xinput1_4.dll", "XInputGetAudioDeviceIds").unwrap()
                    as usize,
            )
        };

        unsafe {
            // Default disconnected
            let mut st = XINPUT_STATE::default();
            assert_eq!(fn_get_state(0, &mut st), ERROR_DEVICE_NOT_CONNECTED);

            // Connect slot 0 and inject 2 distinct inputs -> packet number increments monotonically
            assert!(ext.set_connected(0, true));
            let gp1 = XINPUT_GAMEPAD {
                w_buttons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_UP,
                b_left_trigger: 128,
                b_right_trigger: 64,
                s_thumb_lx: 16_384,
                s_thumb_ly: -8_192,
                s_thumb_rx: 4_096,
                s_thumb_ry: 32_767,
            };
            let pkt1 = ext.push_input(0, gp1).expect("slot 0 connected");
            assert_eq!(fn_get_state(0, &mut st), ERROR_SUCCESS);
            assert_eq!(st.dw_packet_number, pkt1);
            assert_eq!(st.gamepad, gp1);

            let gp2 = XINPUT_GAMEPAD {
                w_buttons: XINPUT_GAMEPAD_START,
                b_left_trigger: 255,
                b_right_trigger: 0,
                s_thumb_lx: -32_768,
                s_thumb_ly: 0,
                s_thumb_rx: 0,
                s_thumb_ry: 0,
            };
            let pkt2 = ext.push_input(0, gp2).expect("slot 0 connected");
            assert!(pkt2 > pkt1);
            assert_eq!(fn_get_state(0, &mut st), ERROR_SUCCESS);
            assert_eq!(st.dw_packet_number, pkt2);
            assert_eq!(st.gamepad, gp2);

            // Vibration round-trip
            let vib = XINPUT_VIBRATION {
                w_left_motor_speed: 50_000,
                w_right_motor_speed: 25_000,
            };
            assert_eq!(fn_set_state(0, &vib), ERROR_SUCCESS);
            assert_eq!(ext.current_vibration(0), Ok(vib));

            // Capabilities check
            let mut caps = std::mem::zeroed::<XINPUT_CAPABILITIES>();
            assert_eq!(
                fn_get_caps(0, XINPUT_FLAG_GAMEPAD, &mut caps),
                ERROR_SUCCESS
            );
            assert_eq!(caps.dev_type, XINPUT_DEVTYPE_GAMEPAD);
            assert_eq!(caps.sub_type, XINPUT_DEVSUBTYPE_GAMEPAD);
            assert_eq!(caps.gamepad.w_buttons, 0xF3FF);
            assert_eq!(caps.vibration.w_left_motor_speed, u16::MAX);
            assert_eq!(caps.vibration.w_right_motor_speed, u16::MAX);

            // XInputEnable(0): zeroes input returned by XInputGetState AND zeroes vibration
            fn_enable(0);
            assert!(!ext.is_enabled());
            assert_eq!(ext.current_vibration(0), Ok(XINPUT_VIBRATION::default()));

            let mut disabled_st = XINPUT_STATE::default();
            assert_eq!(fn_get_state(0, &mut disabled_st), ERROR_SUCCESS);
            assert_eq!(disabled_st.gamepad, XINPUT_GAMEPAD::default());

            // Vibration writes while disabled remain zeroed
            let suppressed_vib = XINPUT_VIBRATION {
                w_left_motor_speed: 65_535,
                w_right_motor_speed: 65_535,
            };
            assert_eq!(fn_set_state(0, &suppressed_vib), ERROR_SUCCESS);
            assert_eq!(ext.current_vibration(0), Ok(XINPUT_VIBRATION::default()));

            // Capabilities remain readable even when XInput reporting is disabled
            assert_eq!(fn_get_caps(0, 0, &mut caps), ERROR_SUCCESS);
            assert_eq!(caps.dev_type, XINPUT_DEVTYPE_GAMEPAD);

            // XInputEnable(1): restores input and vibration reporting
            fn_enable(1);
            assert!(ext.is_enabled());
            let mut restored_st = XINPUT_STATE::default();
            assert_eq!(fn_get_state(0, &mut restored_st), ERROR_SUCCESS);
            assert_eq!(restored_st.gamepad, gp2);
            assert_eq!(fn_set_state(0, &vib), ERROR_SUCCESS);
            assert_eq!(ext.current_vibration(0), Ok(vib));

            // Battery information (default wired gamepad + disconnected headset + custom + invalid devType)
            let mut bat = XINPUT_BATTERY_INFORMATION::default();
            assert_eq!(
                fn_get_bat(0, BATTERY_DEVTYPE_GAMEPAD, &mut bat),
                ERROR_SUCCESS
            );
            assert_eq!(bat.battery_type, BATTERY_TYPE_WIRED);
            assert_eq!(bat.battery_level, BATTERY_LEVEL_FULL);
            assert_eq!(
                fn_get_bat(0, BATTERY_DEVTYPE_HEADSET, &mut bat),
                ERROR_SUCCESS
            );
            assert_eq!(bat.battery_type, BATTERY_TYPE_DISCONNECTED);
            assert_eq!(bat.battery_level, BATTERY_LEVEL_EMPTY);
            assert!(ext.set_battery_info(
                0,
                BATTERY_DEVTYPE_GAMEPAD,
                XINPUT_BATTERY_INFORMATION {
                    battery_type: BATTERY_TYPE_NIMH,
                    battery_level: BATTERY_LEVEL_MEDIUM,
                },
            ));
            assert_eq!(
                fn_get_bat(0, BATTERY_DEVTYPE_GAMEPAD, &mut bat),
                ERROR_SUCCESS
            );
            assert_eq!(bat.battery_type, BATTERY_TYPE_NIMH);
            assert_eq!(bat.battery_level, BATTERY_LEVEL_MEDIUM);
            assert_eq!(fn_get_bat(0, 99, &mut bat), ERROR_INVALID_PARAMETER);

            // Keystrokes (empty -> push -> FIFO -> XUSER_INDEX_ANY)
            let mut ks = XINPUT_KEYSTROKE::default();
            assert_eq!(fn_get_ks(0, 0, &mut ks), ERROR_EMPTY);
            assert!(ext.push_keystroke(
                0,
                XINPUT_KEYSTROKE {
                    virtual_key: 0x5800,
                    unicode: 0,
                    flags: XINPUT_KEYSTROKE_KEYDOWN,
                    user_index: 99,
                    hid_code: 0x01,
                },
            ));
            assert_eq!(fn_get_ks(XUSER_INDEX_ANY, 0, &mut ks), ERROR_SUCCESS);
            assert_eq!(ks.virtual_key, 0x5800);
            assert_eq!(ks.user_index, 0);
            assert_eq!(fn_get_ks(0, 0, &mut ks), ERROR_EMPTY);

            // Audio device IDs (none by default -> 0 counts; configured -> size query + buffer check + copy)
            let mut r_buf = [0xFFFFu16; 32];
            let mut c_buf = [0xFFFFu16; 32];
            let mut r_cnt = 32u32;
            let mut c_cnt = 32u32;
            assert_eq!(
                fn_get_audio(
                    0,
                    r_buf.as_mut_ptr(),
                    &mut r_cnt,
                    c_buf.as_mut_ptr(),
                    &mut c_cnt
                ),
                ERROR_SUCCESS
            );
            assert_eq!(r_cnt, 0);
            assert_eq!(c_cnt, 0);
            assert_eq!(r_buf[0], 0);
            assert_eq!(c_buf[0], 0);

            assert!(ext.set_audio_device_ids(0, Some("AL-Render-0"), Some("AL-Cap-0")));
            r_cnt = 0;
            c_cnt = 0;
            assert_eq!(
                fn_get_audio(0, ptr::null_mut(), &mut r_cnt, ptr::null_mut(), &mut c_cnt),
                ERROR_SUCCESS
            );
            assert_eq!(r_cnt, 12);
            assert_eq!(c_cnt, 9);

            r_cnt = 4; // too small
            assert_eq!(
                fn_get_audio(
                    0,
                    r_buf.as_mut_ptr(),
                    &mut r_cnt,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert_eq!(r_cnt, 12);

            c_cnt = 32;
            assert_eq!(
                fn_get_audio(
                    0,
                    r_buf.as_mut_ptr(),
                    &mut r_cnt,
                    c_buf.as_mut_ptr(),
                    &mut c_cnt
                ),
                ERROR_SUCCESS
            );
            assert_eq!(
                String::from_utf16_lossy(&r_buf[..(r_cnt as usize - 1)]),
                "AL-Render-0"
            );
            assert_eq!(
                String::from_utf16_lossy(&c_buf[..(c_cnt as usize - 1)]),
                "AL-Cap-0"
            );

            // Disconnect clears state/vibration/keystrokes and returns ERROR_DEVICE_NOT_CONNECTED
            assert!(ext.push_keystroke(
                0,
                XINPUT_KEYSTROKE {
                    virtual_key: 0x5801,
                    unicode: 0,
                    flags: XINPUT_KEYSTROKE_KEYUP,
                    user_index: 0,
                    hid_code: 0x02,
                },
            ));
            assert!(ext.set_connected(0, false));
            assert_eq!(fn_get_state(0, &mut st), ERROR_DEVICE_NOT_CONNECTED);
            assert_eq!(fn_set_state(0, &vib), ERROR_DEVICE_NOT_CONNECTED);
            assert_eq!(fn_get_ks(0, 0, &mut ks), ERROR_DEVICE_NOT_CONNECTED);
        }

        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn delegates_cleanly_to_attached_input_runtime_and_lossless_telemetry() {
        let rec = test_recorder();
        let input_rt = Arc::new(InputRuntime::new());
        input_rt
            .push_input(
                0,
                XInputGamepad {
                    buttons: XINPUT_GAMEPAD_A,
                    left_trigger: 200,
                    right_trigger: 50,
                    thumb_lx: 12_345,
                    thumb_ly: -12_345,
                    thumb_rx: 0,
                    thumb_ry: 0,
                },
            )
            .expect("slot 0 connected in InputRuntime");

        let ext = XInputExtState::new();
        ext.attach_recorder(Arc::clone(&rec));
        ext.attach_input(Arc::clone(&input_rt));

        // Verify Win64OsExtContext defaults all 4 slots to disconnected and supports attach_input.
        let ctx = super::super::Win64OsExtContext::new();
        for slot in 0..4u32 {
            assert!(!ctx.xinput_ext.is_connected(slot));
        }
        ctx.attach_input(Arc::clone(&input_rt));
        assert!(ctx.xinput_ext.is_connected(0));
        ctx.detach_runtime_hooks();
        assert!(!ctx.xinput_ext.is_connected(0));

        let mut st = XINPUT_STATE::default();
        let mut caps = XINPUT_CAPABILITIES::default();
        let vib = XINPUT_VIBRATION {
            w_left_motor_speed: 10_000,
            w_right_motor_speed: 20_000,
        };

        unsafe {
            assert_eq!(ext.get_state(0, &mut st), ERROR_SUCCESS);
            assert_eq!(st.gamepad.w_buttons, XINPUT_GAMEPAD_A);
            assert_eq!(st.gamepad.b_left_trigger, 200);
            assert_eq!(st.gamepad.s_thumb_lx, 12_345);
            assert_eq!(ext.get_state(1, &mut st), ERROR_DEVICE_NOT_CONNECTED);

            assert_eq!(ext.set_state(0, &vib), ERROR_SUCCESS);
            assert_eq!(
                input_rt.current_vibration(0),
                Ok(XInputVibration {
                    left_motor_speed: 10_000,
                    right_motor_speed: 20_000,
                })
            );

            ext.enable(0);
            assert_eq!(
                input_rt.current_vibration(0),
                Ok(XInputVibration::default())
            );
            assert_eq!(ext.get_state(0, &mut st), ERROR_SUCCESS);
            assert_eq!(st.gamepad, XINPUT_GAMEPAD::default());

            ext.enable(1);
            assert_eq!(ext.get_capabilities(0, 0, &mut caps), ERROR_SUCCESS);
            assert_eq!(caps.dev_type, XINPUT_DEVTYPE_GAMEPAD);
        }

        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn attached_linux_runtime_keeps_taps_and_drops_disabled_input() {
        let ext = XInputExtState::new();
        let input = Arc::new(InputRuntime::new());
        ext.attach_input(Arc::clone(&input));
        let tap = || {
            input
                .push_input(
                    0,
                    XInputGamepad {
                        buttons: XINPUT_GAMEPAD_A,
                        ..Default::default()
                    },
                )
                .unwrap();
            input.push_input(0, XInputGamepad::default()).unwrap();
        };
        let next = || {
            let mut key = XINPUT_KEYSTROKE::default();
            // SAFETY: The local output is writable for the entire call.
            let code = unsafe { ext.get_keystroke(XUSER_INDEX_ANY, 0, &mut key) };
            (code, key.virtual_key, key.flags)
        };
        tap();
        assert_eq!(next(), (ERROR_SUCCESS, 0x5800, XINPUT_KEYSTROKE_KEYDOWN));
        assert_eq!(next(), (ERROR_SUCCESS, 0x5800, XINPUT_KEYSTROKE_KEYUP));
        ext.enable(0);
        tap();
        assert_eq!(next(), (ERROR_EMPTY, 0, 0));
        ext.enable(1);
        assert_eq!(next(), (ERROR_EMPTY, 0, 0));
        tap();
        input
            .push_input(
                0,
                XInputGamepad {
                    buttons: crate::input::XINPUT_GAMEPAD_B,
                    ..Default::default()
                },
            )
            .unwrap();
        ext.reset();
        input.push_input(0, XInputGamepad::default()).unwrap();
        assert_eq!(next(), (ERROR_SUCCESS, 0x5801, XINPUT_KEYSTROKE_KEYDOWN));
        assert_eq!(next(), (ERROR_SUCCESS, 0x5801, XINPUT_KEYSTROKE_KEYUP));
        assert_eq!(next(), (ERROR_EMPTY, 0, 0));
    }
}
