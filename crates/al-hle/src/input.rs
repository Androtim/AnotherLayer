//! Win64 `XInput` (`xinput1_4.dll` / `xinput9_1_0.dll`) & `GameInput` controller
//! runtime shims with 4 virtual controller slots, circular thumbstick deadzone
//! normalization, analog trigger scaling, vibration motor clamping, and lossless
//! `FlightRecorder` telemetry.
// Spec: https://learn.microsoft.com/en-us/windows/win32/xinput/getting-started-with-xinput
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/input/overviews/input-overview

#[cfg(target_os = "linux")]
use crate::win64_os_ext::xinput_ext::{
    keystrokes::Keystrokes, ERROR_EMPTY, XINPUT_KEYSTROKE, XUSER_INDEX_ANY,
};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const XINPUT_DLL: &str = "xinput1_4.dll";
const GAMEINPUT_DLL: &str = "gameinput.dll";

/// Maximum concurrent virtual controller slots supported by XInput.
pub const XINPUT_MAX_SLOTS: usize = 4;

/// Win32 status code returned when a controller slot is connected and valid.
pub const ERROR_SUCCESS: u32 = 0;
/// Win32 status code returned when a controller slot is disconnected or out of range (`>= 4`).
pub const ERROR_DEVICE_NOT_CONNECTED: u32 = 1167;

/// Standard XInput left thumbstick deadzone radius.
pub const XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE: i16 = 7849;
/// Standard XInput right thumbstick deadzone radius.
pub const XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE: i16 = 8689;
/// Standard XInput analog trigger activation threshold (`0..=255`).
pub const XINPUT_GAMEPAD_TRIGGER_THRESHOLD: u8 = 30;

/// XInput capability device type (`XINPUT_DEVTYPE_GAMEPAD`).
pub const XINPUT_DEVTYPE_GAMEPAD: u8 = 0x01;
/// XInput capability subtype (`XINPUT_DEVSUBTYPE_GAMEPAD`).
pub const XINPUT_DEVSUBTYPE_GAMEPAD: u8 = 0x01;

// Standard XInput digital button bitmasks (`XINPUT_GAMEPAD_*`).
pub const XINPUT_GAMEPAD_DPAD_UP: u16 = 0x0001;
pub const XINPUT_GAMEPAD_DPAD_DOWN: u16 = 0x0002;
pub const XINPUT_GAMEPAD_DPAD_LEFT: u16 = 0x0004;
pub const XINPUT_GAMEPAD_DPAD_RIGHT: u16 = 0x0008;
pub const XINPUT_GAMEPAD_START: u16 = 0x0010;
pub const XINPUT_GAMEPAD_BACK: u16 = 0x0020;
pub const XINPUT_GAMEPAD_LEFT_THUMB: u16 = 0x0040;
pub const XINPUT_GAMEPAD_RIGHT_THUMB: u16 = 0x0080;
pub const XINPUT_GAMEPAD_LEFT_SHOULDER: u16 = 0x0100;
pub const XINPUT_GAMEPAD_RIGHT_SHOULDER: u16 = 0x0200;
pub const XINPUT_GAMEPAD_A: u16 = 0x1000;
pub const XINPUT_GAMEPAD_B: u16 = 0x2000;
pub const XINPUT_GAMEPAD_X: u16 = 0x4000;
pub const XINPUT_GAMEPAD_Y: u16 = 0x8000;

/// Raw Win32 `XINPUT_GAMEPAD` state payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputGamepad {
    pub buttons: u16,
    pub left_trigger: u8,
    pub right_trigger: u8,
    pub thumb_lx: i16,
    pub thumb_ly: i16,
    pub thumb_rx: i16,
    pub thumb_ry: i16,
}

/// Complete Win32 `XINPUT_STATE` snapshot returned by `XInputGetState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputState {
    pub packet_number: u32,
    pub gamepad: XInputGamepad,
}

/// Rumble motor intensities (`0..=65535`) matching `XINPUT_VIBRATION`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputVibration {
    pub left_motor_speed: u16,
    pub right_motor_speed: u16,
}

impl XInputVibration {
    /// Clamps raw `u32` motor intensities cleanly into `[0, 65535]`.
    #[must_use]
    pub fn from_u32_clamped(left_motor: u32, right_motor: u32) -> Self {
        Self {
            left_motor_speed: left_motor.min(u32::from(u16::MAX)) as u16,
            right_motor_speed: right_motor.min(u32::from(u16::MAX)) as u16,
        }
    }

    /// Clamps normalized floating-point motor intensities (`[0.0, 1.0]`, NaN/Inf-safe)
    /// into `[0, 65535]`.
    #[must_use]
    pub fn from_normalized_clamped(left_motor: f32, right_motor: f32) -> Self {
        let clamp_one = |v: f32| -> u16 {
            if !v.is_finite() {
                return 0;
            }
            let c = v.clamp(0.0, 1.0);
            (f64::from(c) * f64::from(u16::MAX)).round() as u16
        };
        Self {
            left_motor_speed: clamp_one(left_motor),
            right_motor_speed: clamp_one(right_motor),
        }
    }
}

/// Controller hardware capabilities returned by `XInputGetCapabilities`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XInputCapabilities {
    pub dev_type: u8,
    pub sub_type: u8,
    pub flags: u16,
    pub gamepad: XInputGamepad,
    pub vibration: XInputVibration,
}

impl Default for XInputCapabilities {
    fn default() -> Self {
        Self {
            dev_type: XINPUT_DEVTYPE_GAMEPAD,
            sub_type: XINPUT_DEVSUBTYPE_GAMEPAD,
            flags: 0,
            gamepad: XInputGamepad {
                buttons: 0xF3FF,
                left_trigger: u8::MAX,
                right_trigger: u8::MAX,
                thumb_lx: i16::MAX,
                thumb_ly: i16::MAX,
                thumb_rx: i16::MAX,
                thumb_ry: i16::MAX,
            },
            vibration: XInputVibration {
                left_motor_speed: u16::MAX,
                right_motor_speed: u16::MAX,
            },
        }
    }
}

/// Normalized circular-deadzone thumbstick reading (`[-1.0, 1.0]` axes, `[0.0, 1.0]` magnitude).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NormalizedStick {
    pub x: f32,
    pub y: f32,
    pub magnitude: f32,
}

/// `GameInput`-style timestamped and deadzone-normalized controller reading.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GameInputReading {
    pub timestamp_us: u64,
    pub slot: u32,
    pub packet_number: u32,
    pub buttons: u16,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_stick: NormalizedStick,
    pub right_stick: NormalizedStick,
}

/// Applies circular deadzone scaling to raw signed 16-bit thumbstick axes.
///
/// Magnitudes at or below `deadzone` return `(0.0, 0.0, 0.0)`. Beyond `deadzone`,
/// direction is preserved while magnitude scales smoothly across `[0.0, 1.0]`.
#[must_use]
pub fn normalize_thumbstick_circular(raw_x: i16, raw_y: i16, deadzone: i16) -> NormalizedStick {
    let fx = f64::from(raw_x);
    let fy = f64::from(raw_y);
    let mag = fx.hypot(fy);
    let dz = f64::from(deadzone.max(0));

    if mag <= dz || mag <= 0.0 {
        return NormalizedStick::default();
    }

    let nx = fx / mag;
    let ny = fy / mag;
    let max_axis = f64::from(i16::MAX);
    let clamped_mag = mag.min(max_axis);
    let denom = (max_axis - dz).max(1.0);
    let norm = ((clamped_mag - dz) / denom).clamp(0.0, 1.0);

    NormalizedStick {
        x: (nx * norm) as f32,
        y: (ny * norm) as f32,
        magnitude: norm as f32,
    }
}

/// Scales an 8-bit analog trigger (`0..=255`) using `threshold` into `[0.0, 1.0]`.
#[must_use]
pub fn normalize_trigger(raw: u8, threshold: u8) -> f32 {
    if raw <= threshold {
        return 0.0;
    }
    let span = f32::from(u8::MAX.saturating_sub(threshold).max(1));
    (f32::from(raw - threshold) / span).clamp(0.0, 1.0)
}

#[derive(Debug, Default)]
struct ControllerSlotState {
    #[cfg(target_os = "linux")]
    keys: Keystrokes,
    connected: bool,
    packet_number: u32,
    // XInputEnable changes visible state without publishing a GameInput report.
    #[cfg(target_os = "linux")]
    xinput_offset: u32,
    timestamp_us: u64,
    gamepad: XInputGamepad,
    vibration: XInputVibration,
    capabilities: XInputCapabilities,
    #[cfg(target_os = "linux")]
    generation: Option<u64>,
    #[cfg(target_os = "linux")]
    virtual_reported: bool,
}

/// Thread-safe Win64 `XInput` + `GameInput` virtual controller subsystem supporting
/// up to 4 concurrent slots.
#[derive(Debug)]
pub struct InputRuntime {
    epoch: Instant,
    last_timestamp_us: AtomicU64,
    next_gameinput_handle: AtomicU64,
    created_instances: AtomicU64,
    slots: Mutex<[ControllerSlotState; XINPUT_MAX_SLOTS]>,
    #[cfg(target_os = "linux")]
    output: crate::evdev_output::Output,
    #[cfg(target_os = "linux")]
    pub(crate) trace_rumble: bool,
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) test_diagnostics: Option<std::sync::mpsc::SyncSender<String>>,
}

impl Default for InputRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "linux")]
impl InputRuntime {
    // Lock order: poller -> slots -> output mailbox. The worker never takes the
    // first two locks. Flush only after releasing both of them.
    fn detach(&self, index: usize, slot: &mut ControllerSlotState) -> bool {
        if let Some(generation) = slot.generation.take() {
            self.output.unbind(index, generation);
            slot.virtual_reported = false;
            slot.vibration = XInputVibration::default();
            true
        } else {
            false
        }
    }

    pub(crate) fn publish_evdev(
        &self,
        index: usize,
        gamepad: XInputGamepad,
        owner: &mut Option<u64>,
        motor: impl FnOnce() -> Option<Box<dyn crate::evdev_output::Motor>>,
    ) -> u32 {
        if index >= XINPUT_MAX_SLOTS {
            return 0;
        }
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = &mut slots[index];
        if owner.is_none() || slot.generation != *owner {
            self.detach(index, slot);
            slot.keys = Keystrokes::default();
            *owner = Some(self.output.bind(index, motor()));
            slot.generation = *owner;
            slot.vibration = XInputVibration::default();
        }
        slot.connected = true;
        slot.gamepad = gamepad;
        slot.packet_number = slot.packet_number.wrapping_add(1);
        slot.timestamp_us = self.monotonic_timestamp_us();
        self.report_keys(slot);
        slot.packet_number
    }

    fn report_keys(&self, slot: &mut ControllerSlotState) {
        if slot.connected && self.output.enabled() {
            slot.keys.report(&slot.gamepad, self.epoch.elapsed());
        }
    }

    pub(crate) fn restart_keystrokes(&self) {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in slots.iter_mut() {
            slot.keys = Keystrokes::default();
            self.report_keys(slot);
        }
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/nf-xinput-xinputgetkeystroke
    pub(crate) fn xinput_get_keystroke(&self, user: u32) -> Result<XINPUT_KEYSTROKE, u32> {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.output.closed() {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        // A GameInput timestamp can advance on every query. Repeat deadlines
        // use elapsed time directly and never advance the packet clock.
        let now = self.epoch.elapsed();
        let index = if user == XUSER_INDEX_ANY {
            if !slots.iter().any(|slot| slot.connected) {
                return Err(ERROR_DEVICE_NOT_CONNECTED);
            }
            slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| slot.connected)
                .filter_map(|(i, slot)| slot.keys.next_time(now).map(|time| (time, i)))
                .min()
                .map(|(_, i)| i)
                .ok_or(ERROR_EMPTY)?
        } else {
            let i = user as usize;
            if !slots.get(i).is_some_and(|slot| slot.connected) {
                return Err(ERROR_DEVICE_NOT_CONNECTED);
            }
            i
        };
        slots[index].keys.pop(index as u8, now).ok_or(ERROR_EMPTY)
    }

    pub(crate) fn evdev_generation(&self, user_index: u32) -> Option<u64> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(user_index as usize)
            .and_then(|s| s.generation)
    }

    pub(crate) fn rumble_diagnostic(&self, message: std::fmt::Arguments<'_>) {
        #[cfg(test)]
        if let Some(tx) = &self.test_diagnostics {
            let _ = tx.try_send(message.to_string());
            return;
        }
        crate::evdev_output::diagnostic(message);
    }

    pub(crate) fn flush_output(&self) {
        self.output.flush();
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/nf-xinput-xinputenable
    pub fn xinput_enable(&self, enabled: bool) {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = self.output.enabled();
        self.output.enable(enabled);
        if self.output.enabled() != before {
            for slot in slots.iter_mut() {
                slot.keys = Keystrokes::default();
                if slot.connected && slot.gamepad != XInputGamepad::default() {
                    if enabled {
                        slot.keys.report(&slot.gamepad, self.epoch.elapsed());
                    }
                    slot.xinput_offset = slot.xinput_offset.wrapping_add(1);
                }
            }
        }
        drop(slots);
        self.output.flush();
    }

    #[must_use]
    pub fn xinput_enabled(&self) -> bool {
        self.output.enabled()
    }

    pub fn shutdown_output(&self) {
        self.output.shutdown();
    }

    #[must_use]
    pub fn output_closed(&self) -> bool {
        self.output.closed()
    }
}

impl InputRuntime {
    /// Creates an `InputRuntime` with slot `0` connected by default and slots `1..4` disconnected.
    #[must_use]
    pub fn new() -> Self {
        let mut slots = std::array::from_fn(|_| ControllerSlotState::default());
        slots[0].connected = true;
        slots[0].packet_number = 1;
        slots[0].timestamp_us = 1;
        Self {
            epoch: Instant::now(),
            last_timestamp_us: AtomicU64::new(1),
            next_gameinput_handle: AtomicU64::new(0x4749_0001),
            created_instances: AtomicU64::new(0),
            slots: Mutex::new(slots),
            #[cfg(target_os = "linux")]
            output: Default::default(),
            #[cfg(target_os = "linux")]
            trace_rumble: std::env::var_os("AL_RUMBLE_TRACE").is_some_and(|v| v == "1"),
            #[cfg(all(test, target_os = "linux"))]
            test_diagnostics: None,
        }
    }

    /// Creates a live `IGameInput` singleton/instance handle (`GameInput.dll` ordinal `#1` /
    /// `GameInputCreate`), returning a valid non-zero handle.
    pub fn game_input_create(&self, recorder: &FlightRecorder) -> u64 {
        let mut handle = self.next_gameinput_handle.fetch_add(1, Ordering::Relaxed);
        if handle == 0 {
            handle = self.next_gameinput_handle.fetch_add(1, Ordering::Relaxed);
            if handle == 0 {
                handle = 1;
            }
        }
        let count = self
            .created_instances
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);

        recorder.record_hle_call(
            GAMEINPUT_DLL,
            "GameInputCreate",
            HleCallDisposition::Handled,
        );

        let mut fields = BTreeMap::new();
        fields.insert("handle".to_owned(), TelemetryValue::U64(handle));
        fields.insert("instance_count".to_owned(), TelemetryValue::U64(count));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.gameinput_create",
            None,
            format!("GameInputCreate() -> 0x{handle:x} (instances={count})"),
            fields,
        );

        handle
    }

    /// Number of `GameInputCreate` instances issued by this runtime.
    #[must_use]
    pub fn game_input_instance_count(&self) -> u64 {
        self.created_instances.load(Ordering::Relaxed)
    }

    pub(crate) fn monotonic_timestamp_us(&self) -> u64 {
        let elapsed = (self.epoch.elapsed().as_micros() as u64).max(1);
        let mut prev = self.last_timestamp_us.load(Ordering::Relaxed);
        loop {
            let next = elapsed.max(prev.saturating_add(1));
            match self.last_timestamp_us.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(actual) => prev = actual,
            }
        }
    }

    /// Connects or disconnects a virtual controller slot (`0..4`).
    /// Returns `true` if `user_index < 4`, `false` otherwise.
    pub fn set_connected(&self, user_index: u32, connected: bool) -> bool {
        let changed = self.set_connected_if_packet(user_index, connected, None);
        #[cfg(target_os = "linux")]
        self.output.flush();
        changed
    }

    /// With an expected packet, leave newer input (e.g. a synthetic override) intact.
    pub(crate) fn set_connected_if_packet(
        &self,
        user_index: u32,
        connected: bool,
        expected: Option<u32>,
    ) -> bool {
        let Ok(idx) = usize::try_from(user_index) else {
            return false;
        };
        if idx >= XINPUT_MAX_SLOTS {
            return false;
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if expected.is_some_and(|packet| guard[idx].packet_number != packet) {
            return false;
        }
        let ts = self.monotonic_timestamp_us().max(guard[idx].timestamp_us);
        #[cfg(target_os = "linux")]
        {
            if self.detach(idx, &mut guard[idx]) || !connected {
                guard[idx].keys = Keystrokes::default();
            }
        }
        guard[idx].connected = connected;
        guard[idx].packet_number = guard[idx].packet_number.wrapping_add(1);
        guard[idx].timestamp_us = ts;
        if !connected {
            #[cfg(target_os = "linux")]
            {
                guard[idx].virtual_reported = false;
            }
            guard[idx].gamepad = XInputGamepad::default();
            guard[idx].vibration = XInputVibration::default();
        }
        true
    }

    /// Returns `true` when `user_index < 4` and that slot is currently connected.
    #[must_use]
    pub fn is_connected(&self, user_index: u32) -> bool {
        let Ok(idx) = usize::try_from(user_index) else {
            return false;
        };
        if idx >= XINPUT_MAX_SLOTS {
            return false;
        }
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[idx].connected
    }

    /// Injects a new controller input state into slot `user_index`, advancing its packet counter
    /// and monotonic `GameInput` timestamp.
    pub fn push_input(&self, user_index: u32, gamepad: XInputGamepad) -> Result<u32, u32> {
        let idx = usize::try_from(user_index)
            .ok()
            .filter(|&i| i < XINPUT_MAX_SLOTS)
            .ok_or(ERROR_DEVICE_NOT_CONNECTED)?;
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard[idx].connected {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        let ts = self.monotonic_timestamp_us().max(guard[idx].timestamp_us);
        #[cfg(target_os = "linux")]
        let detached = self.detach(idx, &mut guard[idx]);
        #[cfg(target_os = "linux")]
        if detached {
            guard[idx].keys = Keystrokes::default();
        }
        guard[idx].gamepad = gamepad;
        #[cfg(target_os = "linux")]
        self.report_keys(&mut guard[idx]);
        guard[idx].packet_number = guard[idx].packet_number.wrapping_add(1);
        guard[idx].timestamp_us = ts;
        let packet = guard[idx].packet_number;
        drop(guard);
        #[cfg(target_os = "linux")]
        if detached {
            self.output.flush();
        }
        Ok(packet)
    }

    /// Reads the last applied vibration setting for slot `user_index`.
    pub fn current_vibration(&self, user_index: u32) -> Result<XInputVibration, u32> {
        let idx = usize::try_from(user_index)
            .ok()
            .filter(|&i| i < XINPUT_MAX_SLOTS)
            .ok_or(ERROR_DEVICE_NOT_CONNECTED)?;
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard[idx].connected {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        Ok(guard[idx].vibration)
    }

    /// Polls `XInputGetState` for `user_index` (`0..4`) and logs lossless telemetry.
    pub fn xinput_get_state(
        &self,
        user_index: u32,
        recorder: &FlightRecorder,
    ) -> Result<XInputState, u32> {
        let result = {
            let guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            usize::try_from(user_index)
                .ok()
                .filter(|&i| i < XINPUT_MAX_SLOTS)
                .and_then(|i| {
                    let s = &guard[i];
                    if s.connected {
                        Some(XInputState {
                            #[cfg(target_os = "linux")]
                            packet_number: s.packet_number.wrapping_add(s.xinput_offset),
                            #[cfg(not(target_os = "linux"))]
                            packet_number: s.packet_number,
                            #[cfg(target_os = "linux")]
                            gamepad: if self.output.enabled() {
                                s.gamepad
                            } else {
                                XInputGamepad::default()
                            },
                            #[cfg(not(target_os = "linux"))]
                            gamepad: s.gamepad,
                        })
                    } else {
                        None
                    }
                })
                .ok_or(ERROR_DEVICE_NOT_CONNECTED)
        };

        recorder.record_hle_call(XINPUT_DLL, "XInputGetState", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert(
            "slot".to_owned(),
            TelemetryValue::U64(u64::from(user_index)),
        );
        match result {
            Ok(state) => {
                fields.insert("connected".to_owned(), TelemetryValue::Bool(true));
                fields.insert(
                    "error_code".to_owned(),
                    TelemetryValue::U64(u64::from(ERROR_SUCCESS)),
                );
                fields.insert(
                    "packet_number".to_owned(),
                    TelemetryValue::U64(u64::from(state.packet_number)),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xinput_get_state",
                    None,
                    format!(
                        "XInputGetState(slot={user_index}) -> packet={}",
                        state.packet_number
                    ),
                    fields,
                );
                Ok(state)
            }
            Err(err_code) => {
                fields.insert("connected".to_owned(), TelemetryValue::Bool(false));
                fields.insert(
                    "error_code".to_owned(),
                    TelemetryValue::U64(u64::from(err_code)),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xinput_get_state",
                    None,
                    format!("XInputGetState(slot={user_index}) -> ERROR_DEVICE_NOT_CONNECTED"),
                    fields,
                );
                Err(err_code)
            }
        }
    }

    /// Applies clamped rumble/haptic motor speeds (`XInputSetState`) for `user_index`.
    pub fn xinput_set_state(
        &self,
        user_index: u32,
        left_motor: u32,
        right_motor: u32,
        recorder: &FlightRecorder,
    ) -> Result<XInputVibration, u32> {
        #[cfg(target_os = "linux")]
        let generation = self.evdev_generation(user_index);
        #[cfg(not(target_os = "linux"))]
        let generation = None;
        self.set_for_generation(user_index, generation, left_motor, right_motor, recorder)
    }

    pub(crate) fn set_for_generation(
        &self,
        user_index: u32,
        _expected: Option<u64>,
        left_motor: u32,
        right_motor: u32,
        recorder: &FlightRecorder,
    ) -> Result<XInputVibration, u32> {
        let clamped = XInputVibration::from_u32_clamped(left_motor, right_motor);
        #[cfg(target_os = "linux")]
        let mut report_virtual = false;
        let result = {
            let mut guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            usize::try_from(user_index)
                .ok()
                .filter(|&i| i < XINPUT_MAX_SLOTS)
                .and_then(|i| {
                    if guard[i].connected {
                        #[cfg(target_os = "linux")]
                        if guard[i].generation != _expected || self.output.closed() {
                            return None;
                        }
                        guard[i].vibration = clamped;
                        #[cfg(target_os = "linux")]
                        if let Some(generation) = guard[i].generation {
                            self.output.request(i, generation, clamped);
                        } else if self.trace_rumble
                            && clamped != XInputVibration::default()
                            && !guard[i].virtual_reported
                        {
                            guard[i].virtual_reported = true;
                            report_virtual = true;
                        }
                        Some(clamped)
                    } else {
                        None
                    }
                })
                .ok_or(ERROR_DEVICE_NOT_CONNECTED)
        };

        #[cfg(target_os = "linux")]
        {
            self.output.flush();
            if report_virtual {
                self.rumble_diagnostic(format_args!(
                    "evdev slot={user_index}: virtual slot, no physical output"
                ));
            }
        }
        recorder.record_hle_call(XINPUT_DLL, "XInputSetState", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert(
            "slot".to_owned(),
            TelemetryValue::U64(u64::from(user_index)),
        );
        fields.insert(
            "left_motor_speed".to_owned(),
            TelemetryValue::U64(u64::from(clamped.left_motor_speed)),
        );
        fields.insert(
            "right_motor_speed".to_owned(),
            TelemetryValue::U64(u64::from(clamped.right_motor_speed)),
        );
        match result {
            Ok(vib) => {
                fields.insert(
                    "error_code".to_owned(),
                    TelemetryValue::U64(u64::from(ERROR_SUCCESS)),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xinput_set_state",
                    None,
                    format!(
                        "XInputSetState(slot={user_index}, L={}, R={})",
                        vib.left_motor_speed, vib.right_motor_speed
                    ),
                    fields,
                );
                Ok(vib)
            }
            Err(err_code) => {
                fields.insert(
                    "error_code".to_owned(),
                    TelemetryValue::U64(u64::from(err_code)),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xinput_set_state",
                    None,
                    format!("XInputSetState(slot={user_index}) -> ERROR_DEVICE_NOT_CONNECTED"),
                    fields,
                );
                Err(err_code)
            }
        }
    }

    /// Queries controller hardware capabilities (`XInputGetCapabilities`).
    pub fn xinput_get_capabilities(
        &self,
        user_index: u32,
        flags: u32,
        recorder: &FlightRecorder,
    ) -> Result<XInputCapabilities, u32> {
        let result = {
            let guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            usize::try_from(user_index)
                .ok()
                .filter(|&i| i < XINPUT_MAX_SLOTS)
                .and_then(|i| {
                    if guard[i].connected {
                        #[cfg(target_os = "linux")]
                        if let Some(generation) = guard[i].generation {
                            if !self.output.available(i, generation) {
                                return Some(XInputCapabilities {
                                    vibration: XInputVibration::default(),
                                    ..guard[i].capabilities
                                });
                            }
                        }
                        Some(guard[i].capabilities)
                    } else {
                        None
                    }
                })
                .ok_or(ERROR_DEVICE_NOT_CONNECTED)
        };

        recorder.record_hle_call(
            XINPUT_DLL,
            "XInputGetCapabilities",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "slot".to_owned(),
            TelemetryValue::U64(u64::from(user_index)),
        );
        fields.insert("flags".to_owned(), TelemetryValue::U64(u64::from(flags)));
        match result {
            Ok(caps) => {
                fields.insert(
                    "error_code".to_owned(),
                    TelemetryValue::U64(u64::from(ERROR_SUCCESS)),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xinput_get_capabilities",
                    None,
                    format!(
                        "XInputGetCapabilities(slot={user_index}, type={}, sub={})",
                        caps.dev_type, caps.sub_type
                    ),
                    fields,
                );
                Ok(caps)
            }
            Err(err_code) => {
                fields.insert(
                    "error_code".to_owned(),
                    TelemetryValue::U64(u64::from(err_code)),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xinput_get_capabilities",
                    None,
                    format!(
                        "XInputGetCapabilities(slot={user_index}) -> ERROR_DEVICE_NOT_CONNECTED"
                    ),
                    fields,
                );
                Err(err_code)
            }
        }
    }

    /// Reads a `GameInput`-style timestamped and deadzone-normalized controller snapshot.
    pub fn game_input_get_current_reading(
        &self,
        user_index: u32,
        recorder: &FlightRecorder,
    ) -> Result<GameInputReading, u32> {
        let snapshot = {
            let mut guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            usize::try_from(user_index)
                .ok()
                .filter(|&i| i < XINPUT_MAX_SLOTS)
                .and_then(|i| {
                    if guard[i].connected {
                        if guard[i].timestamp_us == 0 {
                            guard[i].timestamp_us = self.monotonic_timestamp_us();
                        }
                        let slot = &guard[i];
                        Some((slot.timestamp_us, slot.packet_number, slot.gamepad))
                    } else {
                        None
                    }
                })
                .ok_or(ERROR_DEVICE_NOT_CONNECTED)
        };

        recorder.record_hle_call(
            GAMEINPUT_DLL,
            "GameInputGetCurrentReading",
            HleCallDisposition::Handled,
        );

        let (ts, packet_number, gamepad) = snapshot?;

        let reading = GameInputReading {
            timestamp_us: ts,
            slot: user_index,
            packet_number,
            buttons: gamepad.buttons,
            left_trigger: normalize_trigger(gamepad.left_trigger, XINPUT_GAMEPAD_TRIGGER_THRESHOLD),
            right_trigger: normalize_trigger(
                gamepad.right_trigger,
                XINPUT_GAMEPAD_TRIGGER_THRESHOLD,
            ),
            left_stick: normalize_thumbstick_circular(
                gamepad.thumb_lx,
                gamepad.thumb_ly,
                XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE,
            ),
            right_stick: normalize_thumbstick_circular(
                gamepad.thumb_rx,
                gamepad.thumb_ry,
                XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE,
            ),
        };

        let mut fields = BTreeMap::new();
        fields.insert(
            "slot".to_owned(),
            TelemetryValue::U64(u64::from(user_index)),
        );
        fields.insert(
            "timestamp_us".to_owned(),
            TelemetryValue::U64(reading.timestamp_us),
        );
        fields.insert(
            "packet_number".to_owned(),
            TelemetryValue::U64(u64::from(reading.packet_number)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.gameinput_reading",
            None,
            format!(
                "GameInputGetCurrentReading(slot={user_index}, ts={}us, pkt={})",
                reading.timestamp_us, reading.packet_number
            ),
            fields,
        );
        Ok(reading)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::sync::Arc;
    use std::thread;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-input",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn circular_deadzone_and_trigger_scaling_are_smooth_and_bounded() {
        // Inside circular deadzone -> strictly zeroed
        let inside = normalize_thumbstick_circular(5000, 5000, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE);
        assert_eq!(inside, NormalizedStick::default());

        // Diagonal outside deadzone preserves 45-degree symmetry and scales smoothly
        let diag =
            normalize_thumbstick_circular(18_000, 18_000, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE);
        assert!(diag.magnitude > 0.0 && diag.magnitude <= 1.0);
        assert!((diag.x - diag.y).abs() < 1e-6);

        // Full deflection including i16::MIN (-32768) clamps cleanly to magnitude 1.0
        let full_neg =
            normalize_thumbstick_circular(i16::MIN, 0, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE);
        assert!((full_neg.x + 1.0).abs() < 1e-6);
        assert!((full_neg.magnitude - 1.0).abs() < 1e-6);

        // Trigger threshold & full-pull scaling
        assert_eq!(
            normalize_trigger(
                XINPUT_GAMEPAD_TRIGGER_THRESHOLD,
                XINPUT_GAMEPAD_TRIGGER_THRESHOLD
            ),
            0.0
        );
        assert!((normalize_trigger(255, XINPUT_GAMEPAD_TRIGGER_THRESHOLD) - 1.0).abs() < 1e-6);
        let half = normalize_trigger(142, XINPUT_GAMEPAD_TRIGGER_THRESHOLD);
        assert!(half > 0.45 && half < 0.55);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn xinput_keystrokes_follow_slot_ownership_and_publication_order() {
        let input = InputRuntime::new();
        let next = |user| {
            input
                .xinput_get_keystroke(user)
                .map(|k| (k.user_index, k.virtual_key, k.flags))
        };
        let a = XInputGamepad {
            buttons: XINPUT_GAMEPAD_A,
            ..Default::default()
        };
        let b = XInputGamepad {
            buttons: XINPUT_GAMEPAD_B,
            ..Default::default()
        };
        let idle = XInputGamepad::default();
        input.set_connected(0, false);
        assert_eq!(next(XUSER_INDEX_ANY), Err(ERROR_DEVICE_NOT_CONNECTED));
        let mut pad = None;
        input.publish_evdev(3, a, &mut pad, || None);
        input.publish_evdev(0, b, &mut None, || None);
        input.publish_evdev(3, idle, &mut pad, || None);
        assert_eq!(next(XUSER_INDEX_ANY), Ok((3, 0x5800, 1)));
        assert_eq!(next(3), Ok((3, 0x5800, 2)));
        assert_eq!(next(3), Err(ERROR_EMPTY));
        assert_eq!(next(XUSER_INDEX_ANY), Ok((0, 0x5801, 1)));

        input.publish_evdev(3, b, &mut pad, || None);
        input.publish_evdev(3, a, &mut None, || None);
        assert_eq!(next(3), Ok((3, 0x5800, 1)));
        input.push_input(3, b).unwrap();
        assert_eq!(next(3), Ok((3, 0x5801, 1)));
        input.push_input(3, idle).unwrap();
        input.set_connected(3, false);
        assert_eq!(next(3), Err(ERROR_DEVICE_NOT_CONNECTED));
        input.set_connected(3, true);
        assert_eq!(next(3), Err(ERROR_EMPTY));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn xinput_disable_discards_transient_keys_but_gameinput_stays_live() {
        let input = InputRuntime::new();
        let rec = test_recorder();
        let mut pad = None;
        let mut report = |buttons| {
            input.publish_evdev(
                0,
                XInputGamepad {
                    buttons,
                    ..Default::default()
                },
                &mut pad,
                || None,
            )
        };
        report(XINPUT_GAMEPAD_A);
        input.xinput_enable(false);
        report(0);
        report(XINPUT_GAMEPAD_X);
        report(XINPUT_GAMEPAD_B);
        assert_eq!(input.xinput_get_keystroke(0), Err(ERROR_EMPTY));
        let reading = input.game_input_get_current_reading(0, &rec).unwrap();
        assert_eq!(reading.buttons, XINPUT_GAMEPAD_B);
        input.xinput_enable(true);
        input.xinput_enable(true);
        report(0);
        let next = || {
            input
                .xinput_get_keystroke(0)
                .map(|k| (k.virtual_key, k.flags))
        };
        assert_eq!(next(), Ok((0x5801, 1)));
        assert_eq!(next(), Ok((0x5801, 2)));
        assert_eq!(next(), Err(ERROR_EMPTY));
    }

    #[test]
    fn rumble_motor_clamping_handles_overflow_and_non_finite_values() {
        let clamped_u32 = XInputVibration::from_u32_clamped(90_000, 12_345);
        assert_eq!(clamped_u32.left_motor_speed, u16::MAX);
        assert_eq!(clamped_u32.right_motor_speed, 12_345);

        let clamped_f32 = XInputVibration::from_normalized_clamped(1.75, -0.4);
        assert_eq!(clamped_f32.left_motor_speed, u16::MAX);
        assert_eq!(clamped_f32.right_motor_speed, 0);

        let nan_safe = XInputVibration::from_normalized_clamped(f32::NAN, f32::INFINITY);
        assert_eq!(nan_safe.left_motor_speed, 0);
        assert_eq!(nan_safe.right_motor_speed, 0);
    }

    #[test]
    fn disconnected_and_out_of_range_slots_return_error_device_not_connected() {
        let rec = test_recorder();
        let input = InputRuntime::new();

        assert!(input.is_connected(0));
        assert!(!input.is_connected(1));
        assert_eq!(
            input.xinput_get_state(1, &rec),
            Err(ERROR_DEVICE_NOT_CONNECTED)
        );
        assert_eq!(
            input.xinput_get_state(4, &rec),
            Err(ERROR_DEVICE_NOT_CONNECTED)
        );
        assert_eq!(
            input.xinput_set_state(2, 1000, 1000, &rec),
            Err(ERROR_DEVICE_NOT_CONNECTED)
        );
        assert_eq!(
            input.xinput_get_capabilities(3, 0, &rec),
            Err(ERROR_DEVICE_NOT_CONNECTED)
        );

        assert!(input.set_connected(1, true));
        assert!(input.is_connected(1));
        assert!(input.xinput_get_capabilities(1, 0, &rec).is_ok());

        let vib = input
            .xinput_set_state(1, 100_000, 32_768, &rec)
            .expect("connected slot rumble");
        assert_eq!(vib.left_motor_speed, u16::MAX);
        assert_eq!(vib.right_motor_speed, 32_768);
        assert_eq!(input.current_vibration(1), Ok(vib));

        assert!(input.set_connected(1, false));
        assert_eq!(
            input.xinput_get_state(1, &rec),
            Err(ERROR_DEVICE_NOT_CONNECTED)
        );
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn concurrent_reads_and_updates_preserve_monotonic_packets_and_lossless_telemetry() {
        let rec = Arc::new(test_recorder());
        let input = Arc::new(InputRuntime::new());

        let writer_input = Arc::clone(&input);
        let writer = thread::spawn(move || {
            for step in 1..=32u16 {
                writer_input
                    .push_input(
                        0,
                        XInputGamepad {
                            buttons: XINPUT_GAMEPAD_A | (step & 0x000F),
                            left_trigger: (step * 7).min(255) as u8,
                            right_trigger: (step * 5).min(255) as u8,
                            thumb_lx: (step as i16) * 900,
                            thumb_ly: 0,
                            thumb_rx: 0,
                            thumb_ry: -(step as i16) * 800,
                        },
                    )
                    .expect("slot 0 connected");
            }
        });

        let mut readers = Vec::new();
        for _ in 0..4 {
            let r_in = Arc::clone(&input);
            let r_rec = Arc::clone(&rec);
            readers.push(thread::spawn(move || {
                let mut prev_pkt = 0u32;
                let mut prev_ts = 0u64;
                for _ in 0..24 {
                    let st = r_in.xinput_get_state(0, &r_rec).expect("slot 0 state");
                    assert!(st.packet_number >= prev_pkt);
                    prev_pkt = st.packet_number;

                    let gi = r_in
                        .game_input_get_current_reading(0, &r_rec)
                        .expect("slot 0 gameinput");
                    assert!(gi.timestamp_us >= prev_ts);
                    assert!(gi.left_stick.magnitude >= 0.0 && gi.left_stick.magnitude <= 1.0);
                    assert!(gi.right_stick.magnitude >= 0.0 && gi.right_stick.magnitude <= 1.0);
                    assert!(gi.left_trigger >= 0.0 && gi.left_trigger <= 1.0);
                    assert!(gi.right_trigger >= 0.0 && gi.right_trigger <= 1.0);
                    prev_ts = gi.timestamp_us;
                }
            }));
        }

        writer.join().expect("writer join");
        for r in readers {
            r.join().expect("reader join");
        }

        let snap = rec.snapshot(64);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.hle.import_calls_handled, 192);
    }
}
