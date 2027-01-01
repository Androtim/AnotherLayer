//! Real Win64 COM `lpVtbl` bridges for `IXAudio2` (`xaudio2_9.dll`) and
//! `IGameInput` (`gameinput.dll`), with atomic `IUnknown` refcounting (`0` leaks),
//! live [`AudioMixerEngine`] 48 kHz mixing (`0` underruns), and live [`InputRuntime`]
//! controller polling.
// Specs:
// - Windows SDK xaudio2.h (`#pragma pack(push, 1)` + COM vtable offsets)
// - Microsoft GameInput SDK (`IGameInput` / `IGameInputReading` vtable ABI)

use crate::audio_apu::{
    AudioMixerEngine, AudioMixerStats, MixerRenderStats, MixerVoiceDesc, MixerVoiceHandle,
    MixerVoicePcm, AUDIO_MIXER_SAMPLE_RATE_HZ,
};
use crate::input::{
    GameInputReading, InputRuntime, XInputGamepad, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B,
    XINPUT_GAMEPAD_BACK, XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT,
    XINPUT_GAMEPAD_DPAD_RIGHT, XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER,
    XINPUT_GAMEPAD_LEFT_THUMB, XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB,
    XINPUT_GAMEPAD_START, XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y,
};
#[cfg(all(windows, target_arch = "x86_64"))]
use crate::input_win32::Win32XInputPoller;
use al_core::{AlError, FlightRecorder, HleCallDisposition};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const COM_MAGIC: u32 = 0x4149_434F; // "AICO"
const S_OK: i32 = 0;
const E_FAIL: i32 = -2147467259i32; // 0x80004005
const E_INVALIDARG: i32 = -2147024809i32; // 0x80070057
const E_OUTOFMEMORY: i32 = -2147024882i32; // 0x8007000E
const E_NOTIMPL: i32 = -2147467263i32; // 0x80004001
const E_POINTER: i32 = -2147467261i32; // 0x80004003

const MAX_GUEST_USER_ADDR: usize = 0x0000_7FFF_FFFF_FFFF;
const MAX_SOURCE_VOICES: usize = 256;
const MAX_GAME_INPUT_READINGS: usize = 4_096;
const MAX_SOURCE_BUFFER_BYTES: usize = 16 * 1024 * 1024;
const MAX_RESAMPLED_FRAMES: usize = 48_000 * 10;
const MAX_PENDING_VOICE_SAMPLES: usize = MAX_RESAMPLED_FRAMES * 2;
const MIN_VOICE_SAMPLE_RATE: u32 = 8_000;
const MAX_VOICE_SAMPLE_RATE: u32 = 384_000;

#[inline]
fn is_valid_guest_addr(addr: usize) -> bool {
    (0x10000..=MAX_GUEST_USER_ADDR).contains(&addr)
}

#[inline]
fn is_valid_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    let size = std::mem::size_of::<T>().max(1);
    addr >= 0x10000
        && addr
            .checked_add(size)
            .is_some_and(|end| end <= MAX_GUEST_USER_ADDR)
}

#[inline]
fn is_valid_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_ptr(ptr as *const T)
}

#[inline]
fn saturating_add_ref(ref_count: &AtomicU32) -> u32 {
    let mut cur = ref_count.load(Ordering::Relaxed);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match ref_count.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

#[inline]
fn checked_sub_ref(ref_count: &AtomicU32) -> Option<u32> {
    let mut cur = ref_count.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return None;
        }
        let next = cur - 1;
        match ref_count.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(next),
            Err(actual) => cur = actual,
        }
    }
}

/// `GameInputKind::GameInputKindGamepad` (`0x00040000`).
pub const GAMEINPUT_KIND_GAMEPAD: u32 = 0x0004_0000;

/// Microsoft `GameInputGamepadButtons` flags matching `GameInput.h`.
pub const GAMEINPUT_GAMEPAD_MENU: u32 = 0x0000_0001;
pub const GAMEINPUT_GAMEPAD_VIEW: u32 = 0x0000_0002;
pub const GAMEINPUT_GAMEPAD_A: u32 = 0x0000_0004;
pub const GAMEINPUT_GAMEPAD_B: u32 = 0x0000_0008;
pub const GAMEINPUT_GAMEPAD_X: u32 = 0x0000_0010;
pub const GAMEINPUT_GAMEPAD_Y: u32 = 0x0000_0020;
pub const GAMEINPUT_GAMEPAD_DPAD_UP: u32 = 0x0000_0040;
pub const GAMEINPUT_GAMEPAD_DPAD_DOWN: u32 = 0x0000_0080;
pub const GAMEINPUT_GAMEPAD_DPAD_LEFT: u32 = 0x0000_0100;
pub const GAMEINPUT_GAMEPAD_DPAD_RIGHT: u32 = 0x0000_0200;
pub const GAMEINPUT_GAMEPAD_LEFT_SHOULDER: u32 = 0x0000_0400;
pub const GAMEINPUT_GAMEPAD_RIGHT_SHOULDER: u32 = 0x0000_0800;
pub const GAMEINPUT_GAMEPAD_LEFT_THUMBSTICK: u32 = 0x0000_1000;
pub const GAMEINPUT_GAMEPAD_RIGHT_THUMBSTICK: u32 = 0x0000_2000;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const SPEAKER_STEREO_MASK: u32 = 0x0000_0003;

/// Packed `WAVEFORMATEX` matching Windows `xaudio2.h` (`#pragma pack(push, 1)`).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaveFormatEx {
    pub format_tag: u16,
    pub channels: u16,
    pub samples_per_sec: u32,
    pub avg_bytes_per_sec: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub cb_size: u16,
}

/// Packed `XAUDIO2_VOICE_DETAILS` matching Windows `xaudio2.h` (`#pragma pack(push, 1)`).
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2VoiceDetails {
    pub creation_flags: u32,
    pub active_flags: u32,
    pub input_channels: u32,
    pub input_sample_rate: u32,
}

/// Packed `XAUDIO2_BUFFER` (x64, `#pragma pack(push, 1)`) matching Windows `xaudio2.h`.
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2Buffer {
    pub flags: u32,
    pub audio_bytes: u32,
    pub p_audio_data: u64,
    pub play_begin: u32,
    pub play_length: u32,
    pub loop_begin: u32,
    pub loop_length: u32,
    pub loop_count: u32,
    pub p_context: u64,
}

/// Packed `XAUDIO2_VOICE_STATE` (x64, `#pragma pack(push, 1)`) matching Windows `xaudio2.h`.
#[repr(C, packed(1))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2VoiceState {
    pub p_current_buffer_context: u64,
    pub buffers_queued: u32,
    pub samples_played: u64,
}

/// Binary ABI layout for `GameInputGamepadState` (28 bytes) matching `GameInput.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GameInputGamepadState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_thumbstick_x: f32,
    pub left_thumbstick_y: f32,
    pub right_thumbstick_x: f32,
    pub right_thumbstick_y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioInputComKind {
    XAudio2Engine,
    XAudio2MasteringVoice,
    XAudio2SourceVoice,
    GameInput,
    GameInputReading,
}

/// Live Win64 COM instance allocated by [`AudioInputComBridge`].
///
/// The first field is `lp_vtbl`, matching C++ COM ABI layouts on `x86_64` Windows.
#[repr(C)]
pub struct AudioInputComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u32,
    kind: AudioInputComKind,
    ref_count: AtomicU32,
    handle_id: u64,
    bridge: *const AudioInputComBridge,
}

unsafe impl Send for AudioInputComObject {}
unsafe impl Sync for AudioInputComObject {}

/// Telemetry snapshot summarizing live COM ownership, audio mixer frames, and GameInput polls.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioInputComStats {
    pub live_com_objects: u64,
    pub total_com_created: u64,
    pub total_com_released: u64,
    pub xaudio2_instances_created: u64,
    pub mastering_voices_created: u64,
    pub source_voices_created: u64,
    pub buffers_submitted: u64,
    pub samples_queued: u64,
    pub engine_started: bool,
    pub mixer_stats: AudioMixerStats,
    pub latest_mix_peak_abs: f32,
    pub latest_mix_rms_left: f32,
    pub latest_mix_rms_right: f32,
    pub game_input_instances_created: u64,
    pub game_input_readings_created: u64,
    pub gamepad_state_queries: u64,
}

impl Default for AudioInputComStats {
    fn default() -> Self {
        Self {
            live_com_objects: 0,
            total_com_created: 0,
            total_com_released: 0,
            xaudio2_instances_created: 0,
            mastering_voices_created: 0,
            source_voices_created: 0,
            buffers_submitted: 0,
            samples_queued: 0,
            engine_started: false,
            mixer_stats: zero_audio_mixer_stats(),
            latest_mix_peak_abs: 0.0,
            latest_mix_rms_left: 0.0,
            latest_mix_rms_right: 0.0,
            game_input_instances_created: 0,
            game_input_readings_created: 0,
            gamepad_state_queries: 0,
        }
    }
}

const fn zero_audio_mixer_stats() -> AudioMixerStats {
    AudioMixerStats {
        sample_rate_hz: AUDIO_MIXER_SAMPLE_RATE_HZ,
        capacity_frames: 0,
        available_frames: 0,
        underrun_count: 0,
        overrun_count: 0,
        total_frames_mixed: 0,
        total_frames_consumed: 0,
        clipped_samples: 0,
        active_voices: 0,
    }
}

const fn zero_mixer_render_stats() -> MixerRenderStats {
    MixerRenderStats {
        frames_requested: 0,
        frames_written: 0,
        active_voices: 0,
        clipped_samples: 0,
        overrun_events: 0,
        peak_abs: 0.0,
        rms_left: 0.0,
        rms_right: 0.0,
    }
}

#[derive(Debug, Clone)]
struct MasteringVoiceState {
    channels: u32,
    sample_rate: u32,
    volume: f32,
    destroyed: bool,
}

#[derive(Debug, Clone)]
struct SourceVoiceState {
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    format_tag: u16,
    volume: f32,
    freq_ratio: f32,
    started: bool,
    destroyed: bool,
    buffers_submitted: u64,
    buffers_queued: u32,
    samples_played: u64,
    last_context: u64,
    pending_stereo_48k: Vec<f32>,
    mixer_handle: Option<MixerVoiceHandle>,
}

#[derive(Debug, Clone)]
struct ReadingEntry {
    reading: GameInputReading,
    gamepad_state: GameInputGamepadState,
}

struct BridgeState {
    next_id: u64,
    xaudio2_instances: BTreeMap<u64, ()>,
    mastering_voices: BTreeMap<u64, MasteringVoiceState>,
    source_voices: BTreeMap<u64, SourceVoiceState>,
    game_inputs: BTreeMap<u64, ()>,
    readings: BTreeMap<u64, ReadingEntry>,
    mixer: AudioMixerEngine,
    engine_started: bool,
    xaudio2_instances_created: u64,
    mastering_voices_created: u64,
    source_voices_created: u64,
    buffers_submitted: u64,
    samples_queued: u64,
    latest_mix: MixerRenderStats,
    game_input_instances_created: u64,
    game_input_readings_created: u64,
    gamepad_state_queries: u64,
    pinned_com_ptrs: BTreeMap<usize, u64>,
}

/// Bridges real Win64 `IXAudio2` and `IGameInput` COM vtables to [`AudioMixerEngine`]
/// and [`InputRuntime`] with strict atomic `IUnknown` / voice lifecycle tracking.
pub struct AudioInputComBridge {
    state: Mutex<BridgeState>,
    input: Arc<InputRuntime>,
    recorder: FlightRecorder,
    live_com_objects: AtomicU64,
    total_com_created: AtomicU64,
    total_com_released: AtomicU64,
    #[cfg(all(windows, target_arch = "x86_64"))]
    xinput_poller: Option<Win32XInputPoller>,
    #[cfg(target_os = "linux")]
    evdev_poller: Option<Mutex<crate::evdev_poll::EvdevPoller>>,
    #[cfg(target_os = "linux")]
    guest_output: std::sync::atomic::AtomicBool,
}

// Bridge pointers stored inside `AudioInputComObject` remain valid as long as `Arc<AudioInputComBridge>` lives.
unsafe impl Send for AudioInputComBridge {}
unsafe impl Sync for AudioInputComBridge {}

impl std::fmt::Debug for AudioInputComBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioInputComBridge")
            .field(
                "live_com_objects",
                &self.live_com_objects.load(Ordering::Relaxed),
            )
            .field(
                "total_com_created",
                &self.total_com_created.load(Ordering::Relaxed),
            )
            .field(
                "total_com_released",
                &self.total_com_released.load(Ordering::Relaxed),
            )
            .finish()
    }
}

#[cfg(target_os = "linux")]
impl Drop for AudioInputComBridge {
    fn drop(&mut self) {
        // InputRuntime may outlive its bridge. Retire only this poller's bindings.
        if let Some(poller) = &mut self.evdev_poller {
            poller
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .detach_all(&self.input);
            self.input.flush_output();
        }
    }
}

impl AudioInputComBridge {
    /// Creates a new audio + input COM bridge backed by `input` and `AudioMixerEngine`.
    #[must_use]
    pub fn new(recorder: FlightRecorder, input: Arc<InputRuntime>) -> Arc<Self> {
        Self::with_hardware_polling(recorder, input, true)
    }

    /// Like [`Self::new`], but with `poll_hardware == false` readings come only from `input`, so a
    /// controller plugged into the host cannot overwrite synthetic state.
    #[must_use]
    pub fn with_hardware_polling(
        recorder: FlightRecorder,
        input: Arc<InputRuntime>,
        poll_hardware: bool,
    ) -> Arc<Self> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        let xinput_poller = poll_hardware
            .then(Win32XInputPoller::open)
            .and_then(Result::ok);
        #[cfg(not(any(target_os = "linux", all(windows, target_arch = "x86_64"))))]
        let _ = poll_hardware;
        Arc::new(Self {
            state: Mutex::new(BridgeState {
                next_id: 1,
                xaudio2_instances: BTreeMap::new(),
                mastering_voices: BTreeMap::new(),
                source_voices: BTreeMap::new(),
                game_inputs: BTreeMap::new(),
                readings: BTreeMap::new(),
                mixer: AudioMixerEngine::new(32_768),
                engine_started: false,
                xaudio2_instances_created: 0,
                mastering_voices_created: 0,
                source_voices_created: 0,
                buffers_submitted: 0,
                samples_queued: 0,
                latest_mix: zero_mixer_render_stats(),
                game_input_instances_created: 0,
                game_input_readings_created: 0,
                gamepad_state_queries: 0,
                pinned_com_ptrs: BTreeMap::new(),
            }),
            input,
            recorder,
            live_com_objects: AtomicU64::new(0),
            total_com_created: AtomicU64::new(0),
            total_com_released: AtomicU64::new(0),
            #[cfg(all(windows, target_arch = "x86_64"))]
            xinput_poller,
            #[cfg(target_os = "linux")]
            evdev_poller: poll_hardware.then(Mutex::default),
            #[cfg(target_os = "linux")]
            guest_output: Default::default(),
        })
    }

    /// Opt in before the first guest scan. Existing read-only bindings are never reopened.
    #[cfg(target_os = "linux")]
    pub fn enable_guest_output(&self) {
        self.guest_output.store(true, Ordering::Release);
    }

    // Only attached bridges require provenance, even when hardware polling is off.
    // Return the checked mode so a concurrent attach cannot upgrade an in-flight poll.
    #[cfg(target_os = "linux")]
    fn input_access(&self) -> Result<bool, i32> {
        use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
        let guest = self.guest_output.load(Ordering::Acquire);
        if guest && (!GuestThreadGuard::owns(&self.input) || self.input.output_closed()) {
            return Err(E_FAIL);
        }
        Ok(guest)
    }

    /// Keep a setter tied to the pad addressed before polling. A first call can
    /// discover a pad, but a hotplug during refresh must not redirect a command.
    #[cfg(target_os = "linux")]
    pub fn xinput_set_state(
        &self,
        user_index: u32,
        left_motor: u32,
        right_motor: u32,
        recorder: &FlightRecorder,
    ) -> Result<crate::XInputVibration, u32> {
        if user_index >= crate::XINPUT_MAX_SLOTS as u32 || self.input.output_closed() {
            return Err(crate::input::ERROR_DEVICE_NOT_CONNECTED);
        }
        let guest = self
            .input_access()
            .map_err(|_| crate::input::ERROR_DEVICE_NOT_CONNECTED)?;
        let expected = self.evdev_poller.as_ref().and_then(|poller| {
            let previous = self.input.evdev_generation(user_index);
            let mut poller = poller
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            poller.poll_into(&self.input, guest);
            previous.or_else(|| self.input.evdev_generation(user_index))
        });
        // set_for_generation also flushes the poller's pending stops outside its lock.
        self.input
            .set_for_generation(user_index, expected, left_motor, right_motor, recorder)
    }

    /// Exercise the Linux poller without discovery or access to host devices.
    /// The first sync publishes the pad. A missing channel models read-only input.
    #[cfg(target_os = "linux")]
    #[doc(hidden)]
    #[must_use]
    pub fn with_simulated_gamepad(
        recorder: FlightRecorder,
        input: Arc<InputRuntime>,
        state: XInputGamepad,
        output: Option<std::sync::mpsc::Sender<crate::XInputVibration>>,
    ) -> Arc<Self> {
        let bridge = Self::with_hardware_polling(recorder, input, true);
        bridge
            .evdev_poller
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .simulate(state, output);
        bridge
    }

    /// Returns a shared handle to the underlying [`InputRuntime`].
    #[must_use]
    pub fn input_runtime(&self) -> Arc<InputRuntime> {
        Arc::clone(&self.input)
    }

    /// Returns a point-in-time snapshot of COM ownership, XAudio2 mixing, and GameInput telemetry.
    #[must_use]
    pub fn stats(&self) -> AudioInputComStats {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        AudioInputComStats {
            live_com_objects: self.live_com_objects.load(Ordering::Acquire),
            total_com_created: self.total_com_created.load(Ordering::Acquire),
            total_com_released: self.total_com_released.load(Ordering::Acquire),
            xaudio2_instances_created: g.xaudio2_instances_created,
            mastering_voices_created: g.mastering_voices_created,
            source_voices_created: g.source_voices_created,
            buffers_submitted: g.buffers_submitted,
            samples_queued: g.samples_queued,
            engine_started: g.engine_started,
            mixer_stats: g.mixer.stats(),
            latest_mix_peak_abs: g.latest_mix.peak_abs,
            latest_mix_rms_left: g.latest_mix.rms_left,
            latest_mix_rms_right: g.latest_mix.rms_right,
            game_input_instances_created: g.game_input_instances_created,
            game_input_readings_created: g.game_input_readings_created,
            gamepad_state_queries: g.gamepad_state_queries,
        }
    }

    /// Allocates a real `IXAudio2` COM pointer (`AddRef` = 1) for Win64 guests.
    pub fn alloc_xaudio2_com(self: &Arc<Self>) -> *mut AudioInputComObject {
        let id = self.create_xaudio2();
        self.alloc_com_object(AudioInputComKind::XAudio2Engine, id)
    }

    /// Allocates a real `IGameInput` COM pointer (`AddRef` = 1) for Win64 guests.
    pub fn alloc_game_input_com(self: &Arc<Self>) -> *mut AudioInputComObject {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return ptr::null_mut();
        }
        let id = self.create_game_input();
        if id == 0 {
            return ptr::null_mut();
        }
        self.alloc_com_object(AudioInputComKind::GameInput, id)
    }

    fn alloc_com_object(
        &self,
        kind: AudioInputComKind,
        handle_id: u64,
    ) -> *mut AudioInputComObject {
        let vtbl = match kind {
            AudioInputComKind::XAudio2Engine => VTBL_XAUDIO2.0.as_ptr(),
            AudioInputComKind::XAudio2MasteringVoice => VTBL_MASTERING_VOICE.0.as_ptr(),
            AudioInputComKind::XAudio2SourceVoice => VTBL_SOURCE_VOICE.0.as_ptr(),
            AudioInputComKind::GameInput => VTBL_GAME_INPUT.0.as_ptr(),
            AudioInputComKind::GameInputReading => VTBL_GAME_INPUT_READING.0.as_ptr(),
        };
        let obj = Box::new(AudioInputComObject {
            lp_vtbl: vtbl,
            magic: COM_MAGIC,
            kind,
            ref_count: AtomicU32::new(1),
            handle_id,
            bridge: (self as *const Self),
        });
        let raw = Box::into_raw(obj);
        self.live_com_objects.fetch_add(1, Ordering::AcqRel);
        self.total_com_created.fetch_add(1, Ordering::AcqRel);
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.pinned_com_ptrs.insert(raw as usize, handle_id);
        raw
    }

    fn release_com_ptr(&self, raw: *mut AudioInputComObject) -> u32 {
        if !is_valid_mut_ptr(raw) || !raw.is_aligned() {
            return 0;
        }
        // SAFETY: Validated canonical, aligned, and matched against `COM_MAGIC`.
        let obj = unsafe { &*raw };
        if obj.magic != COM_MAGIC {
            return 0;
        }
        match checked_sub_ref(&obj.ref_count) {
            Some(0) => {
                let kind = obj.kind;
                let handle_id = obj.handle_id;
                self.cleanup_handle(kind, handle_id, raw as usize);
                // SAFETY: Last reference reached 0; clear magic and reclaim box.
                unsafe {
                    (*raw).magic = 0;
                    drop(Box::from_raw(raw));
                }
                self.live_com_objects.fetch_sub(1, Ordering::AcqRel);
                self.total_com_released.fetch_add(1, Ordering::AcqRel);
                0
            }
            Some(remaining) => remaining,
            None => 0,
        }
    }

    fn cleanup_handle(&self, kind: AudioInputComKind, id: u64, addr: usize) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.pinned_com_ptrs.remove(&addr);
        match kind {
            AudioInputComKind::XAudio2Engine => {
                g.xaudio2_instances.remove(&id);
            }
            AudioInputComKind::XAudio2MasteringVoice => {
                g.mastering_voices.remove(&id);
            }
            AudioInputComKind::XAudio2SourceVoice => {
                if let Some(sv) = g.source_voices.remove(&id) {
                    if let Some(mh) = sv.mixer_handle {
                        let _ = g.mixer.remove_voice(mh);
                    }
                }
            }
            AudioInputComKind::GameInput => {
                g.game_inputs.remove(&id);
            }
            AudioInputComKind::GameInputReading => {
                g.readings.remove(&id);
            }
        }
    }

    // ---- Cross-Platform + Bridge Core Operations ----

    /// Creates a new `IXAudio2` handle.
    pub fn create_xaudio2(&self) -> u64 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = g.next_id;
        g.next_id += 1;
        g.xaudio2_instances.insert(id, ());
        g.xaudio2_instances_created += 1;
        self.recorder.record_hle_call(
            "xaudio2_9.dll",
            "XAudio2Create",
            HleCallDisposition::Handled,
        );
        id
    }

    /// Creates a new `IXAudio2MasteringVoice` handle attached to `xaudio2_id`.
    pub fn xaudio2_create_mastering_voice(
        &self,
        _xaudio2_id: u64,
        input_channels: u32,
        input_sample_rate: u32,
    ) -> u64 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = g.next_id;
        g.next_id += 1;
        let channels = if input_channels == 0 {
            2
        } else {
            input_channels.clamp(1, 8)
        };
        let sample_rate = if input_sample_rate == 0 {
            AUDIO_MIXER_SAMPLE_RATE_HZ
        } else {
            input_sample_rate.clamp(MIN_VOICE_SAMPLE_RATE, MAX_VOICE_SAMPLE_RATE)
        };
        g.mastering_voices.insert(
            id,
            MasteringVoiceState {
                channels,
                sample_rate,
                volume: 1.0,
                destroyed: false,
            },
        );
        g.mastering_voices_created += 1;
        self.recorder.record_hle_call(
            "xaudio2_9.dll",
            "IXAudio2::CreateMasteringVoice",
            HleCallDisposition::Handled,
        );
        id
    }

    /// Creates a new `IXAudio2SourceVoice` handle matching `format`.
    pub fn xaudio2_create_source_voice(
        &self,
        _xaudio2_id: u64,
        format: WaveFormatEx,
    ) -> Result<u64, AlError> {
        let channels = if format.channels == 0 {
            1
        } else {
            format.channels
        };
        let sample_rate = if format.samples_per_sec == 0 {
            AUDIO_MIXER_SAMPLE_RATE_HZ
        } else {
            format
                .samples_per_sec
                .clamp(MIN_VOICE_SAMPLE_RATE, MAX_VOICE_SAMPLE_RATE)
        };
        if channels > 2 {
            return Err(AlError::new(
                al_core::ErrorKind::Unsupported,
                "hle::audio_input_com",
                format!("XAudio2 SourceVoice expects 1 or 2 channels, got {channels}"),
            ));
        }
        let format_tag = format.format_tag;
        if format_tag != WAVE_FORMAT_PCM && format_tag != WAVE_FORMAT_IEEE_FLOAT {
            return Err(AlError::new(
                al_core::ErrorKind::Unsupported,
                "hle::audio_input_com",
                format!(
                    "XAudio2 SourceVoice supports PCM/IEEE float formats, got tag {format_tag}"
                ),
            ));
        }
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.source_voices.len() >= MAX_SOURCE_VOICES {
            return Err(AlError::new(
                al_core::ErrorKind::BudgetExhausted,
                "hle::audio_input_com",
                "XAudio2 source voice limit reached",
            ));
        }
        let id = g.next_id;
        g.next_id += 1;
        g.source_voices.insert(
            id,
            SourceVoiceState {
                channels,
                sample_rate,
                bits_per_sample: format.bits_per_sample,
                format_tag: format.format_tag,
                volume: 1.0,
                freq_ratio: 1.0,
                started: false,
                destroyed: false,
                buffers_submitted: 0,
                buffers_queued: 0,
                samples_played: 0,
                last_context: 0,
                pending_stereo_48k: Vec::new(),
                mixer_handle: None,
            },
        );
        g.source_voices_created += 1;
        self.recorder.record_hle_call(
            "xaudio2_9.dll",
            "IXAudio2::CreateSourceVoice",
            HleCallDisposition::Handled,
        );
        Ok(id)
    }

    /// Starts the `IXAudio2` mixing engine and pumps any ready source voice audio.
    pub fn xaudio2_start_engine(&self, _xaudio2_id: u64) -> MixerRenderStats {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.engine_started = true;
        self.pump_active_voices_locked(&mut g)
    }

    /// Stops the `IXAudio2` mixing engine.
    pub fn xaudio2_stop_engine(&self, _xaudio2_id: u64) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.engine_started = false;
    }

    /// Queries voice details (`IXAudio2Voice::GetVoiceDetails`).
    #[must_use]
    pub fn voice_get_details(&self, kind: AudioInputComKind, id: u64) -> XAudio2VoiceDetails {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match kind {
            AudioInputComKind::XAudio2MasteringVoice => {
                g.mastering_voices
                    .get(&id)
                    .map_or_else(XAudio2VoiceDetails::default, |m| XAudio2VoiceDetails {
                        creation_flags: 0,
                        active_flags: 0,
                        input_channels: m.channels,
                        input_sample_rate: m.sample_rate,
                    })
            }
            AudioInputComKind::XAudio2SourceVoice => {
                g.source_voices
                    .get(&id)
                    .map_or_else(XAudio2VoiceDetails::default, |s| XAudio2VoiceDetails {
                        creation_flags: 0,
                        active_flags: u32::from(s.started),
                        input_channels: u32::from(s.channels),
                        input_sample_rate: s.sample_rate,
                    })
            }
            _ => XAudio2VoiceDetails::default(),
        }
    }

    /// Sets voice gain (`IXAudio2Voice::SetVolume`).
    pub fn voice_set_volume(&self, kind: AudioInputComKind, id: u64, volume: f32) -> i32 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let vol = if volume.is_finite() {
            volume.clamp(0.0, 4.0)
        } else {
            1.0
        };
        match kind {
            AudioInputComKind::XAudio2MasteringVoice => {
                if let Some(m) = g.mastering_voices.get_mut(&id).filter(|m| !m.destroyed) {
                    m.volume = vol;
                    return S_OK;
                }
            }
            AudioInputComKind::XAudio2SourceVoice => {
                let mut found = false;
                let mixer_handle =
                    if let Some(s) = g.source_voices.get_mut(&id).filter(|s| !s.destroyed) {
                        found = true;
                        s.volume = vol;
                        s.mixer_handle
                    } else {
                        None
                    };
                if let Some(mh) = mixer_handle {
                    let _ = g.mixer.set_voice_gain_pan(mh, vol, 0.0);
                }
                if found {
                    return S_OK;
                }
            }
            _ => {}
        }
        E_INVALIDARG
    }

    /// Gets current voice gain (`IXAudio2Voice::GetVolume`).
    #[must_use]
    pub fn voice_get_volume(&self, kind: AudioInputComKind, id: u64) -> f32 {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match kind {
            AudioInputComKind::XAudio2MasteringVoice => {
                g.mastering_voices.get(&id).map_or(1.0, |m| m.volume)
            }
            AudioInputComKind::XAudio2SourceVoice => {
                g.source_voices.get(&id).map_or(1.0, |s| s.volume)
            }
            _ => 1.0,
        }
    }

    /// Destroys a voice handle (`IXAudio2Voice::DestroyVoice`).
    pub fn voice_destroy(&self, kind: AudioInputComKind, id: u64) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match kind {
            AudioInputComKind::XAudio2MasteringVoice => {
                if let Some(m) = g.mastering_voices.get_mut(&id) {
                    m.destroyed = true;
                }
            }
            AudioInputComKind::XAudio2SourceVoice => {
                if let Some(s) = g.source_voices.get_mut(&id) {
                    s.destroyed = true;
                    s.started = false;
                    s.pending_stereo_48k.clear();
                    if let Some(mh) = s.mixer_handle.take() {
                        let _ = g.mixer.remove_voice(mh);
                    }
                }
            }
            _ => {}
        }
    }

    /// Submits raw byte PCM buffer into a source voice and forwards converted `48 kHz`
    /// stereo frames into [`AudioMixerEngine`].
    pub fn source_voice_submit_bytes(
        &self,
        id: u64,
        raw_bytes: &[u8],
        context: u64,
    ) -> Result<(), AlError> {
        if raw_bytes.len() > MAX_SOURCE_BUFFER_BYTES {
            return Err(AlError::new(
                al_core::ErrorKind::BudgetExhausted,
                "hle::audio_input_com",
                "XAudio2 source buffer exceeds maximum allowed size",
            ));
        }
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (channels, sample_rate, bits_per_sample, format_tag, started, volume, freq_ratio) = {
            let sv = g.source_voices.get(&id).ok_or_else(|| {
                AlError::invalid_input("hle::audio_input_com", "unknown source voice id")
            })?;
            if sv.destroyed {
                return Err(AlError::invalid_input(
                    "hle::audio_input_com",
                    "cannot submit buffer to destroyed source voice",
                ));
            }
            (
                sv.channels,
                sv.sample_rate,
                sv.bits_per_sample,
                sv.format_tag,
                sv.started,
                sv.volume,
                sv.freq_ratio,
            )
        };
        let stereo_48k = decode_pcm_to_stereo_48k(
            raw_bytes,
            channels,
            sample_rate,
            bits_per_sample,
            format_tag,
            freq_ratio,
        )?;
        let frame_count = stereo_48k.len() / 2;
        if let Some(sv) = g.source_voices.get_mut(&id) {
            if sv.pending_stereo_48k.len().saturating_add(stereo_48k.len())
                > MAX_PENDING_VOICE_SAMPLES
            {
                return Err(AlError::new(
                    al_core::ErrorKind::BudgetExhausted,
                    "hle::audio_input_com",
                    "XAudio2 source voice pending sample queue full",
                ));
            }
            sv.buffers_submitted = sv.buffers_submitted.saturating_add(1);
            sv.buffers_queued = sv.buffers_queued.saturating_add(1);
            sv.last_context = context;
            sv.pending_stereo_48k.extend_from_slice(&stereo_48k);
        }
        g.buffers_submitted += 1;
        g.samples_queued += frame_count as u64;

        // Spec: XAudio2 only mixes submitted buffers when both the mastering engine and the
        // source voice are running; queued buffers accumulate in FIFO order rather than
        // replacing previously queued buffers.
        if g.engine_started && started {
            let _ = self.pump_active_voices_locked(&mut g);
        }
        let _ = volume;
        Ok(())
    }

    /// Starts playback on a source voice (`IXAudio2SourceVoice::Start`) and mixes queued frames.
    pub fn source_voice_start(&self, id: u64) -> i32 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(sv) = g.source_voices.get_mut(&id).filter(|sv| !sv.destroyed) {
            sv.started = true;
            sv.buffers_queued = 0;
        } else {
            return E_INVALIDARG;
        }
        let _ = self.pump_active_voices_locked(&mut g);
        S_OK
    }

    /// Stops playback on a source voice (`IXAudio2SourceVoice::Stop`).
    pub fn source_voice_stop(&self, id: u64) -> i32 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(sv) = g.source_voices.get_mut(&id).filter(|sv| !sv.destroyed) {
            sv.started = false;
            S_OK
        } else {
            E_INVALIDARG
        }
    }

    /// Flushes queued buffers from a source voice (`IXAudio2SourceVoice::FlushSourceBuffers`).
    pub fn source_voice_flush(&self, id: u64) -> i32 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(sv) = g.source_voices.get_mut(&id).filter(|sv| !sv.destroyed) {
            sv.buffers_queued = 0;
            sv.pending_stereo_48k.clear();
            if let Some(mh) = sv.mixer_handle.take() {
                let _ = g.mixer.remove_voice(mh);
            }
            S_OK
        } else {
            E_INVALIDARG
        }
    }

    /// Reads voice playback state (`IXAudio2SourceVoice::GetState`).
    #[must_use]
    pub fn source_voice_get_state(&self, id: u64) -> XAudio2VoiceState {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.source_voices
            .get(&id)
            .map_or_else(XAudio2VoiceState::default, |s| XAudio2VoiceState {
                p_current_buffer_context: s.last_context,
                buffers_queued: s.buffers_queued,
                samples_played: s.samples_played,
            })
    }

    /// Updates playback frequency ratio (`IXAudio2SourceVoice::SetFrequencyRatio`).
    pub fn source_voice_set_frequency_ratio(&self, id: u64, ratio: f32) -> i32 {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(sv) = g.source_voices.get_mut(&id).filter(|sv| !sv.destroyed) {
            sv.freq_ratio = if ratio.is_finite() {
                ratio.clamp(0.125, 4.0)
            } else {
                1.0
            };
            S_OK
        } else {
            E_INVALIDARG
        }
    }

    /// Returns playback frequency ratio (`IXAudio2SourceVoice::GetFrequencyRatio`).
    #[must_use]
    pub fn source_voice_get_frequency_ratio(&self, id: u64) -> f32 {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.source_voices.get(&id).map_or(1.0, |s| s.freq_ratio)
    }

    /// Reads interleaved stereo `48 kHz` mixed frames from [`AudioMixerEngine`].
    pub fn read_mixed_output_frames(&self, out_interleaved_lr: &mut [f32]) -> usize {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.mixer.read_output_frames(out_interleaved_lr)
    }

    fn pump_active_voices_locked(&self, g: &mut BridgeState) -> MixerRenderStats {
        if !g.engine_started {
            return g.latest_mix;
        }
        let mut max_frames = 0usize;
        let ids: Vec<u64> = g.source_voices.keys().copied().collect();
        for id in ids {
            let pending_submit = if let Some(sv) = g.source_voices.get_mut(&id) {
                if sv.started && !sv.pending_stereo_48k.is_empty() {
                    let pcm = std::mem::take(&mut sv.pending_stereo_48k);
                    let frames = pcm.len() / 2;
                    max_frames = max_frames.max(frames);
                    sv.samples_played += frames as u64;
                    sv.buffers_queued = 0;
                    Some((pcm, sv.volume, sv.mixer_handle.take()))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((pcm, gain, old_handle)) = pending_submit {
                if let Some(old) = old_handle {
                    let _ = g.mixer.remove_voice(old);
                }
                if let Ok(handle) = g.mixer.submit_voice(MixerVoiceDesc {
                    pcm: MixerVoicePcm::StereoInterleaved(pcm),
                    gain,
                    pan: 0.0,
                    looping: false,
                }) {
                    if let Some(sv) = g.source_voices.get_mut(&id) {
                        sv.mixer_handle = Some(handle);
                    }
                }
            }
        }
        if max_frames == 0 {
            return g.latest_mix;
        }
        // Mix in <= 4096-frame chunks so buffers longer than 4096 frames (~85 ms) are never truncated.
        let mut remaining = max_frames;
        let mut stats = g.latest_mix;
        while remaining > 0 {
            let chunk = remaining.min(4096);
            stats = g.mixer.mix_frames(chunk, Some(&self.recorder));
            remaining -= chunk;
        }
        g.latest_mix = stats;
        stats
    }

    // ---- IGameInput + IGameInputReading ----

    /// Creates a new `IGameInput` handle backed by [`InputRuntime`].
    pub fn create_game_input(&self) -> u64 {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return 0;
        }
        let handle = self.input.game_input_create(&self.recorder);
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = g.next_id;
        g.next_id += 1;
        g.game_inputs.insert(id, ());
        g.game_input_instances_created += 1;
        let _ = handle;
        id
    }

    fn current_gamepad_slot(&self) -> u32 {
        #[cfg(target_os = "linux")]
        if self.evdev_poller.is_some() {
            return (0..crate::XINPUT_MAX_SLOTS as u32)
                .find(|&slot| self.input.is_connected(slot))
                .unwrap_or(0);
        }
        0
    }

    /// Returns a monotonic microsecond timestamp (`IGameInput::GetCurrentTimestamp`).
    #[must_use]
    pub fn game_input_current_timestamp(&self) -> u64 {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return 0;
        }
        #[cfg(target_os = "linux")]
        if self.evdev_poller.is_some() {
            // Switching to an idle controller can expose an older reading timestamp.
            return self.input.monotonic_timestamp_us();
        }
        let ts = self
            .input
            .game_input_get_current_reading(0, &self.recorder)
            .map_or(1, |r| r.timestamp_us);
        ts.max(1)
    }

    /// Captures a new `IGameInputReading` handle from the current [`InputRuntime`] slot.
    pub fn game_input_get_current_reading_handle(&self, input_kind: u32) -> Result<u64, i32> {
        if (input_kind & GAMEINPUT_KIND_GAMEPAD) == 0 && input_kind != 0 {
            return Err(E_INVALIDARG);
        }
        #[cfg(target_os = "linux")]
        self.input_access()?;
        self.sync_live_hardware_non_clobbering();
        let reading = self
            .input
            .game_input_get_current_reading(self.current_gamepad_slot(), &self.recorder)
            .map_err(|_| E_FAIL)?;
        let gamepad_state = reading_to_gameinput_gamepad(&reading);
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.readings.len() >= MAX_GAME_INPUT_READINGS {
            return Err(E_OUTOFMEMORY);
        }
        let id = g.next_id;
        g.next_id += 1;
        g.readings.insert(
            id,
            ReadingEntry {
                reading,
                gamepad_state,
            },
        );
        g.game_input_readings_created += 1;
        Ok(id)
    }

    /// Allocates an `IGameInputReading` COM object (`AddRef` = 1) for Win64 callers.
    pub fn alloc_game_input_reading_com(
        self: &Arc<Self>,
        input_kind: u32,
    ) -> Result<*mut AudioInputComObject, i32> {
        let id = self.game_input_get_current_reading_handle(input_kind)?;
        Ok(self.alloc_com_object(AudioInputComKind::GameInputReading, id))
    }

    /// Queries input kind bitmask on an `IGameInputReading`.
    #[must_use]
    pub fn reading_get_input_kind(&self, id: u64) -> u32 {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return 0;
        }
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.readings.contains_key(&id) {
            GAMEINPUT_KIND_GAMEPAD
        } else {
            0
        }
    }

    /// Queries microsecond timestamp on an `IGameInputReading`.
    #[must_use]
    pub fn reading_get_timestamp(&self, id: u64) -> u64 {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return 0;
        }
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.readings.get(&id).map_or(0, |r| r.reading.timestamp_us)
    }

    /// Queries packet sequence number on an `IGameInputReading`.
    #[must_use]
    pub fn reading_get_sequence_number(&self, id: u64) -> u64 {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return 0;
        }
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.readings
            .get(&id)
            .map_or(0, |r| u64::from(r.reading.packet_number))
    }

    /// Reads [`GameInputGamepadState`] from an `IGameInputReading`.
    pub fn reading_get_gamepad_state(&self, id: u64) -> Option<GameInputGamepadState> {
        #[cfg(target_os = "linux")]
        if self.input_access().is_err() {
            return None;
        }
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = g.readings.get(&id).cloned() {
            g.gamepad_state_queries += 1;
            Some(entry.gamepad_state)
        } else {
            None
        }
    }

    /// Refresh physical controllers (`evdev` on Linux, `XInput` on Windows) without clobbering synthetic slots.
    pub fn sync_live_hardware_non_clobbering(&self) {
        #[cfg(target_os = "linux")]
        if let Some(poller) = &self.evdev_poller {
            let Ok(guest) = self.input_access() else {
                return;
            };
            poller
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .poll_into(&self.input, guest);
            self.input.flush_output();
        }
        #[cfg(all(windows, target_arch = "x86_64"))]
        if let Some(poller) = &self.xinput_poller {
            let probe = InputRuntime::new();
            let summary = poller.poll_into(&probe);
            if summary.connected_mask != 0 {
                for slot in 0..4u32 {
                    if probe.is_connected(slot) {
                        if let Ok(st) = probe.xinput_get_state(slot, &self.recorder) {
                            let _ = self.input.set_connected(slot, true);
                            let _ = self.input.push_input(slot, st.gamepad);
                        }
                    }
                }
            }
        }
    }
}

fn map_xinput_buttons_to_gameinput(raw_buttons: u16) -> u32 {
    let mut buttons = 0u32;
    let pairs = [
        (XINPUT_GAMEPAD_START, GAMEINPUT_GAMEPAD_MENU),
        (XINPUT_GAMEPAD_BACK, GAMEINPUT_GAMEPAD_VIEW),
        (XINPUT_GAMEPAD_A, GAMEINPUT_GAMEPAD_A),
        (XINPUT_GAMEPAD_B, GAMEINPUT_GAMEPAD_B),
        (XINPUT_GAMEPAD_X, GAMEINPUT_GAMEPAD_X),
        (XINPUT_GAMEPAD_Y, GAMEINPUT_GAMEPAD_Y),
        (XINPUT_GAMEPAD_DPAD_UP, GAMEINPUT_GAMEPAD_DPAD_UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, GAMEINPUT_GAMEPAD_DPAD_DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, GAMEINPUT_GAMEPAD_DPAD_LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, GAMEINPUT_GAMEPAD_DPAD_RIGHT),
        (
            XINPUT_GAMEPAD_LEFT_SHOULDER,
            GAMEINPUT_GAMEPAD_LEFT_SHOULDER,
        ),
        (
            XINPUT_GAMEPAD_RIGHT_SHOULDER,
            GAMEINPUT_GAMEPAD_RIGHT_SHOULDER,
        ),
        (XINPUT_GAMEPAD_LEFT_THUMB, GAMEINPUT_GAMEPAD_LEFT_THUMBSTICK),
        (
            XINPUT_GAMEPAD_RIGHT_THUMB,
            GAMEINPUT_GAMEPAD_RIGHT_THUMBSTICK,
        ),
    ];
    for (xbit, gibit) in pairs {
        if (raw_buttons & xbit) != 0 {
            buttons |= gibit;
        }
    }
    buttons
}

/// Converts a deadzone-normalized [`GameInputReading`] into [`GameInputGamepadState`].
#[must_use]
pub fn reading_to_gameinput_gamepad(reading: &GameInputReading) -> GameInputGamepadState {
    GameInputGamepadState {
        buttons: map_xinput_buttons_to_gameinput(reading.buttons),
        left_trigger: reading.left_trigger,
        right_trigger: reading.right_trigger,
        left_thumbstick_x: reading.left_stick.x,
        left_thumbstick_y: reading.left_stick.y,
        right_thumbstick_x: reading.right_stick.x,
        right_thumbstick_y: reading.right_stick.y,
    }
}

/// Converts [`XInputGamepad`] into normalized [`GameInputGamepadState`].
#[must_use]
pub fn xinput_to_gameinput_gamepad(gp: &XInputGamepad) -> GameInputGamepadState {
    let norm_axis = |v: i16| -> f32 {
        if v >= 0 {
            (f32::from(v) / 32767.0).clamp(-1.0, 1.0)
        } else {
            (f32::from(v) / 32768.0).clamp(-1.0, 1.0)
        }
    };
    GameInputGamepadState {
        buttons: map_xinput_buttons_to_gameinput(gp.buttons),
        left_trigger: f32::from(gp.left_trigger) / 255.0,
        right_trigger: f32::from(gp.right_trigger) / 255.0,
        left_thumbstick_x: norm_axis(gp.thumb_lx),
        left_thumbstick_y: norm_axis(gp.thumb_ly),
        right_thumbstick_x: norm_axis(gp.thumb_rx),
        right_thumbstick_y: norm_axis(gp.thumb_ry),
    }
}

fn decode_pcm_to_stereo_48k(
    raw_bytes: &[u8],
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    format_tag: u16,
    freq_ratio: f32,
) -> Result<Vec<f32>, AlError> {
    let ch = usize::from(channels.max(1));
    let samples: Vec<f32> = match (format_tag, bits_per_sample) {
        (WAVE_FORMAT_PCM, 16) => {
            if raw_bytes.len() < 2 {
                return Err(AlError::invalid_input(
                    "hle::audio_input_com",
                    "PCM16 buffer too small",
                ));
            }
            raw_bytes
                .chunks_exact(2)
                .map(|c| {
                    let s = i16::from_le_bytes([c[0], c[1]]);
                    f32::from(s) / 32768.0
                })
                .collect()
        }
        (WAVE_FORMAT_IEEE_FLOAT, 32) => {
            if raw_bytes.len() < 4 {
                return Err(AlError::invalid_input(
                    "hle::audio_input_com",
                    "float32 PCM buffer too small",
                ));
            }
            raw_bytes
                .chunks_exact(4)
                .map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect()
        }
        _ => {
            return Err(AlError::new(
                al_core::ErrorKind::Unsupported,
                "hle::audio_input_com",
                format!(
                    "unsupported XAudio2 sample format tag={format_tag} bits={bits_per_sample}"
                ),
            ));
        }
    };
    let in_frames = samples.len() / ch;
    if in_frames == 0 {
        return Err(AlError::invalid_input(
            "hle::audio_input_com",
            "XAudio2 buffer has 0 complete frames",
        ));
    }
    if in_frames > MAX_RESAMPLED_FRAMES {
        return Err(AlError::new(
            al_core::ErrorKind::BudgetExhausted,
            "hle::audio_input_com",
            "XAudio2 buffer frame count exceeds maximum allowed limit",
        ));
    }
    let mut stereo_src = Vec::with_capacity(in_frames * 2);
    for f in 0..in_frames {
        let l = samples[f * ch];
        let r = if ch >= 2 { samples[f * ch + 1] } else { l };
        stereo_src.push(l);
        stereo_src.push(r);
    }

    let safe_ratio = if freq_ratio.is_finite() {
        freq_ratio.clamp(0.125, 4.0)
    } else {
        1.0
    };
    let eff_rate = (sample_rate.clamp(MIN_VOICE_SAMPLE_RATE, MAX_VOICE_SAMPLE_RATE) as f64)
        * f64::from(safe_ratio);
    if (eff_rate - f64::from(AUDIO_MIXER_SAMPLE_RATE_HZ)).abs() < 1.0 {
        return Ok(stereo_src);
    }

    // Linear resampling into 48 kHz stereo output timeline.
    let raw_out_frames = ((in_frames as f64) * f64::from(AUDIO_MIXER_SAMPLE_RATE_HZ) / eff_rate)
        .round()
        .max(1.0);
    if !raw_out_frames.is_finite() || raw_out_frames > MAX_RESAMPLED_FRAMES as f64 {
        return Err(AlError::new(
            al_core::ErrorKind::BudgetExhausted,
            "hle::audio_input_com",
            "resampled XAudio2 buffer exceeds maximum allowed frame count",
        ));
    }
    let out_frames = raw_out_frames as usize;
    let mut out = Vec::with_capacity(out_frames * 2);
    let step = eff_rate / f64::from(AUDIO_MIXER_SAMPLE_RATE_HZ);
    for i in 0..out_frames {
        let src_pos = (i as f64) * step;
        let idx0 = (src_pos.floor() as usize).min(in_frames - 1);
        let idx1 = (idx0 + 1).min(in_frames - 1);
        let frac = (src_pos - (idx0 as f64)) as f32;
        let l = stereo_src[idx0 * 2] * (1.0 - frac) + stereo_src[idx1 * 2] * frac;
        let r = stereo_src[idx0 * 2 + 1] * (1.0 - frac) + stereo_src[idx1 * 2 + 1] * frac;
        out.push(l);
        out.push(r);
    }
    Ok(out)
}

// ---- Win64 COM VTable Methods ----

unsafe fn as_com<'a>(
    this: *mut c_void,
) -> Option<(&'a AudioInputComObject, &'a AudioInputComBridge)> {
    let raw = this as *const AudioInputComObject;
    if !is_valid_ptr(raw) || !raw.is_aligned() {
        return None;
    }
    let obj = &*raw;
    if obj.magic != COM_MAGIC || !is_valid_ptr(obj.bridge) || !obj.bridge.is_aligned() {
        return None;
    }
    Some((obj, &*obj.bridge))
}

unsafe fn arc_bridge_from_ptr(bridge_ptr: *const AudioInputComBridge) -> Arc<AudioInputComBridge> {
    // SAFETY: Caller only destroys voices / objects while `Arc<AudioInputComBridge>` in `RuntimeEnv` is alive;
    // increment and wrap carefully, OR access borrowed `&AudioInputComBridge` directly when no Arc clone needed.
    Arc::increment_strong_count(bridge_ptr);
    Arc::from_raw(bridge_ptr)
}

unsafe extern "win64" fn com_query_interface(
    this: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return if ppv.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if let Some((obj, _)) = as_com(this) {
        let _ = saturating_add_ref(&obj.ref_count);
        ptr::write_unaligned(ppv, this);
        S_OK
    } else {
        ptr::write_unaligned(ppv, ptr::null_mut());
        E_POINTER
    }
}

unsafe extern "win64" fn com_add_ref(this: *mut c_void) -> u32 {
    if let Some((obj, _)) = as_com(this) {
        saturating_add_ref(&obj.ref_count)
    } else {
        0
    }
}

unsafe extern "win64" fn com_release(this: *mut c_void) -> u32 {
    if let Some((obj, bridge)) = as_com(this) {
        let raw = this as *mut AudioInputComObject;
        let _ = obj;
        bridge.release_com_ptr(raw)
    } else {
        0
    }
}

unsafe extern "win64" fn xa2_register_callbacks(_this: *mut c_void, _cb: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "win64" fn xa2_unregister_callbacks(_this: *mut c_void, _cb: *mut c_void) {}

unsafe extern "win64" fn xa2_create_source_voice(
    this: *mut c_void,
    pp_source_voice: *mut *mut c_void,
    p_source_format: *const WaveFormatEx,
    _flags: u32,
    _max_freq_ratio: f32,
    _p_callback: *mut c_void,
    _p_send_list: *const c_void,
    _p_effect_chain: *const c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_source_voice) || !is_valid_ptr(p_source_format) {
        if is_valid_mut_ptr(pp_source_voice) {
            ptr::write_unaligned(pp_source_voice, ptr::null_mut());
        }
        return if pp_source_voice.is_null() || p_source_format.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_source_voice, ptr::null_mut());
    let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::XAudio2Engine)
    else {
        return E_INVALIDARG;
    };
    let fmt = ptr::read_unaligned(p_source_format);
    let Ok(id) = bridge.xaudio2_create_source_voice(obj.handle_id, fmt) else {
        return E_INVALIDARG;
    };
    let arc = arc_bridge_from_ptr(obj.bridge);
    let voice = arc.alloc_com_object(AudioInputComKind::XAudio2SourceVoice, id);
    ptr::write_unaligned(pp_source_voice, voice as *mut c_void);
    S_OK
}

unsafe extern "win64" fn xa2_create_submix_voice_unimpl(
    _this: *mut c_void,
    pp: *mut *mut c_void,
    _c: u32,
    _r: u32,
    _f: u32,
    _p: u32,
    _s: *const c_void,
    _e: *const c_void,
) -> i32 {
    if !pp.is_null() && is_valid_mut_ptr(pp) {
        ptr::write_unaligned(pp, ptr::null_mut());
    }
    E_NOTIMPL
}

unsafe extern "win64" fn xa2_create_mastering_voice(
    this: *mut c_void,
    pp_mastering_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    _flags: u32,
    _sz_device_id: *const c_void,
    _p_effect_chain: *const c_void,
    _stream_category: u32,
) -> i32 {
    if !is_valid_mut_ptr(pp_mastering_voice) {
        return if pp_mastering_voice.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_mastering_voice, ptr::null_mut());
    let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::XAudio2Engine)
    else {
        return E_INVALIDARG;
    };
    let id =
        bridge.xaudio2_create_mastering_voice(obj.handle_id, input_channels, input_sample_rate);
    let arc = arc_bridge_from_ptr(obj.bridge);
    let voice = arc.alloc_com_object(AudioInputComKind::XAudio2MasteringVoice, id);
    ptr::write_unaligned(pp_mastering_voice, voice as *mut c_void);
    S_OK
}

unsafe extern "win64" fn xa2_start_engine(this: *mut c_void) -> i32 {
    if let Some((obj, bridge)) = as_com(this) {
        let _ = bridge.xaudio2_start_engine(obj.handle_id);
        S_OK
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn xa2_stop_engine(this: *mut c_void) {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.xaudio2_stop_engine(obj.handle_id);
    }
}

unsafe extern "win64" fn xa2_commit_changes(_this: *mut c_void, _op_set: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn xa2_get_perf_data(_this: *mut c_void, _p_perf: *mut c_void) {}

// `IXAudio2Voice` slots (NOTE: NO `IUnknown` prefix on XAudio2 voices per Microsoft SDK ABI!)

unsafe extern "win64" fn voice_get_details(this: *mut c_void, p_details: *mut XAudio2VoiceDetails) {
    if !is_valid_mut_ptr(p_details) {
        return;
    }
    if let Some((obj, bridge)) = as_com(this) {
        let details = bridge.voice_get_details(obj.kind, obj.handle_id);
        ptr::write_unaligned(p_details, details);
    }
}

unsafe extern "win64" fn voice_noop_hresult_4(
    _this: *mut c_void,
    _a: *const c_void,
    _b: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_noop_ptr_out(
    _this: *mut c_void,
    _a: *const c_void,
    _b: *mut c_void,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_noop_effect(_this: *mut c_void, _idx: u32, _op_set: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_noop_void_ptr(_this: *mut c_void, _a: u32, _b: *mut c_void) {}

unsafe extern "win64" fn voice_noop_set_matrix(
    _this: *mut c_void,
    _dst: *mut c_void,
    _src_ch: u32,
    _dst_ch: u32,
    _mat: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn voice_set_volume(
    this: *mut c_void,
    volume: f32,
    _operation_set: u32,
) -> i32 {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.voice_set_volume(obj.kind, obj.handle_id, volume)
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn voice_get_volume(this: *mut c_void, p_volume: *mut f32) {
    if !is_valid_mut_ptr(p_volume) {
        return;
    }
    if let Some((obj, bridge)) = as_com(this) {
        ptr::write_unaligned(p_volume, bridge.voice_get_volume(obj.kind, obj.handle_id));
    }
}

unsafe extern "win64" fn voice_destroy_voice(this: *mut c_void) {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.voice_destroy(obj.kind, obj.handle_id);
        let _ = bridge.release_com_ptr(this as *mut AudioInputComObject);
    }
}

unsafe extern "win64" fn mv_get_channel_mask(_this: *mut c_void, p_channel_mask: *mut u32) -> i32 {
    if !is_valid_mut_ptr(p_channel_mask) {
        return if p_channel_mask.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(p_channel_mask, SPEAKER_STEREO_MASK);
    S_OK
}

unsafe extern "win64" fn sv_start(this: *mut c_void, _flags: u32, _operation_set: u32) -> i32 {
    if let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::XAudio2SourceVoice)
    {
        bridge.source_voice_start(obj.handle_id)
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn sv_stop(this: *mut c_void, _flags: u32, _operation_set: u32) -> i32 {
    if let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::XAudio2SourceVoice)
    {
        bridge.source_voice_stop(obj.handle_id)
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn sv_submit_source_buffer(
    this: *mut c_void,
    p_buffer: *const XAudio2Buffer,
    _p_buffer_wma: *const c_void,
) -> i32 {
    if !is_valid_ptr(p_buffer) {
        return if p_buffer.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::XAudio2SourceVoice)
    else {
        return E_INVALIDARG;
    };
    let buf = ptr::read_unaligned(p_buffer);
    let data_addr = usize::try_from(buf.p_audio_data).unwrap_or(0);
    let data_len = buf.audio_bytes as usize;
    if !is_valid_guest_addr(data_addr)
        || data_len == 0
        || data_len > MAX_SOURCE_BUFFER_BYTES
        || data_addr
            .checked_add(data_len)
            .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
    {
        return E_INVALIDARG;
    }
    let bytes = std::slice::from_raw_parts(data_addr as *const u8, data_len);
    if bridge
        .source_voice_submit_bytes(obj.handle_id, bytes, buf.p_context)
        .is_ok()
    {
        S_OK
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn sv_flush_source_buffers(this: *mut c_void) -> i32 {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.source_voice_flush(obj.handle_id)
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn sv_discontinuity(_this: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "win64" fn sv_exit_loop(_this: *mut c_void, _operation_set: u32) -> i32 {
    S_OK
}

unsafe extern "win64" fn sv_get_state(
    this: *mut c_void,
    p_voice_state: *mut XAudio2VoiceState,
    _flags: u32,
) {
    if !is_valid_mut_ptr(p_voice_state) {
        return;
    }
    if let Some((obj, bridge)) = as_com(this) {
        let st = bridge.source_voice_get_state(obj.handle_id);
        ptr::write_unaligned(p_voice_state, st);
    }
}

unsafe extern "win64" fn sv_set_frequency_ratio(
    this: *mut c_void,
    ratio: f32,
    _operation_set: u32,
) -> i32 {
    if let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::XAudio2SourceVoice)
    {
        bridge.source_voice_set_frequency_ratio(obj.handle_id, ratio)
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn sv_get_frequency_ratio(this: *mut c_void, p_ratio: *mut f32) {
    if !is_valid_mut_ptr(p_ratio) {
        return;
    }
    if let Some((obj, bridge)) = as_com(this) {
        ptr::write_unaligned(
            p_ratio,
            bridge.source_voice_get_frequency_ratio(obj.handle_id),
        );
    }
}

unsafe extern "win64" fn sv_set_source_sample_rate(
    _this: *mut c_void,
    _new_sample_rate: u32,
) -> i32 {
    S_OK
}

// ---- IGameInput & IGameInputReading ----

unsafe extern "win64" fn gi_get_current_timestamp(this: *mut c_void) -> u64 {
    if let Some((_obj, bridge)) = as_com(this) {
        bridge.game_input_current_timestamp()
    } else {
        0
    }
}

unsafe extern "win64" fn gi_get_current_reading(
    this: *mut c_void,
    input_kind: u32,
    _device: *mut c_void,
    pp_reading: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_reading) {
        return if pp_reading.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_reading, ptr::null_mut());
    let Some((obj, bridge)) = as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::GameInput)
    else {
        return E_INVALIDARG;
    };
    let _ = bridge;
    let arc = arc_bridge_from_ptr(obj.bridge);
    match arc.alloc_game_input_reading_com(input_kind) {
        Ok(reading_ptr) => {
            ptr::write_unaligned(pp_reading, reading_ptr as *mut c_void);
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe extern "win64" fn gir_get_input_kind(this: *mut c_void) -> u32 {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.reading_get_input_kind(obj.handle_id)
    } else {
        0
    }
}

unsafe extern "win64" fn gir_get_sequence_number(this: *mut c_void, _input_kind: u32) -> u64 {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.reading_get_sequence_number(obj.handle_id)
    } else {
        0
    }
}

unsafe extern "win64" fn gir_get_timestamp(this: *mut c_void) -> u64 {
    if let Some((obj, bridge)) = as_com(this) {
        bridge.reading_get_timestamp(obj.handle_id)
    } else {
        0
    }
}

unsafe extern "win64" fn xa2_set_debug_configuration(
    _this: *mut c_void,
    _p_debug_configuration: *const c_void,
    _p_reserved: *mut c_void,
) {
}

unsafe extern "win64" fn gi_stub_e_notimpl(_this: *mut c_void) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn gi_stub_void(_this: *mut c_void) {}

unsafe extern "win64" fn gi_stub_false(_this: *mut c_void) -> u8 {
    0
}

unsafe extern "win64" fn gir_get_device(_this: *mut c_void, p_device: *mut *mut c_void) {
    if is_valid_mut_ptr(p_device) {
        ptr::write_unaligned(p_device, ptr::null_mut());
    }
}

unsafe extern "win64" fn gir_stub_false(_this: *mut c_void, _out: *mut c_void) -> u8 {
    0
}

unsafe extern "win64" fn gir_stub_zero_u32(_this: *mut c_void) -> u32 {
    0
}

unsafe extern "win64" fn gir_stub_state_count_zero(
    _this: *mut c_void,
    _state_array_count: u32,
    _state_array: *mut c_void,
) -> u32 {
    0
}

unsafe extern "win64" fn gir_get_gamepad_state(
    this: *mut c_void,
    p_state: *mut GameInputGamepadState,
) -> u8 {
    if !is_valid_mut_ptr(p_state) {
        return 0;
    }
    let Some((obj, bridge)) =
        as_com(this).filter(|(o, _)| o.kind == AudioInputComKind::GameInputReading)
    else {
        return 0;
    };
    if let Some(st) = bridge.reading_get_gamepad_state(obj.handle_id) {
        ptr::write_unaligned(p_state, st);
        1
    } else {
        0
    }
}

struct ComVTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for ComVTable<N> {}

// Spec: Windows SDK `xaudio2.h` `IXAudio2` vtable (13 slots, 0..=12 including SetDebugConfiguration).
static VTBL_XAUDIO2: ComVTable<13> = ComVTable([
    com_query_interface as *const () as *const c_void, // 0
    com_add_ref as *const () as *const c_void,         // 1
    com_release as *const () as *const c_void,         // 2
    xa2_register_callbacks as *const () as *const c_void, // 3
    xa2_unregister_callbacks as *const () as *const c_void, // 4
    xa2_create_source_voice as *const () as *const c_void, // 5
    xa2_create_submix_voice_unimpl as *const () as *const c_void, // 6
    xa2_create_mastering_voice as *const () as *const c_void, // 7
    xa2_start_engine as *const () as *const c_void,    // 8
    xa2_stop_engine as *const () as *const c_void,     // 9
    xa2_commit_changes as *const () as *const c_void,  // 10
    xa2_get_perf_data as *const () as *const c_void,   // 11
    xa2_set_debug_configuration as *const () as *const c_void, // 12 SetDebugConfiguration
]);

static VTBL_MASTERING_VOICE: ComVTable<20> = ComVTable([
    voice_get_details as *const () as *const c_void, // 0
    voice_noop_hresult_4 as *const () as *const c_void, // 1 SetOutputVoices
    voice_noop_hresult_4 as *const () as *const c_void, // 2 SetEffectChain
    voice_noop_effect as *const () as *const c_void, // 3 EnableEffect
    voice_noop_effect as *const () as *const c_void, // 4 DisableEffect
    voice_noop_void_ptr as *const () as *const c_void, // 5 GetEffectState
    voice_noop_ptr_out as *const () as *const c_void, // 6 SetEffectParameters
    voice_noop_ptr_out as *const () as *const c_void, // 7 GetEffectParameters
    voice_noop_ptr_out as *const () as *const c_void, // 8 SetFilterParameters
    voice_noop_void_ptr as *const () as *const c_void, // 9 GetFilterParameters
    voice_noop_ptr_out as *const () as *const c_void, // 10 SetOutputFilterParameters
    voice_noop_void_ptr as *const () as *const c_void, // 11 GetOutputFilterParameters
    voice_set_volume as *const () as *const c_void,  // 12 SetVolume
    voice_get_volume as *const () as *const c_void,  // 13 GetVolume
    voice_noop_hresult_4 as *const () as *const c_void, // 14 SetChannelVolumes
    voice_noop_void_ptr as *const () as *const c_void, // 15 GetChannelVolumes
    voice_noop_set_matrix as *const () as *const c_void, // 16 SetOutputMatrix
    voice_noop_ptr_out as *const () as *const c_void, // 17 GetOutputMatrix
    voice_destroy_voice as *const () as *const c_void, // 18 DestroyVoice
    mv_get_channel_mask as *const () as *const c_void, // 19 GetChannelMask
]);

static VTBL_SOURCE_VOICE: ComVTable<29> = ComVTable([
    voice_get_details as *const () as *const c_void, // 0
    voice_noop_hresult_4 as *const () as *const c_void, // 1
    voice_noop_hresult_4 as *const () as *const c_void, // 2
    voice_noop_effect as *const () as *const c_void, // 3
    voice_noop_effect as *const () as *const c_void, // 4
    voice_noop_void_ptr as *const () as *const c_void, // 5
    voice_noop_ptr_out as *const () as *const c_void, // 6
    voice_noop_ptr_out as *const () as *const c_void, // 7
    voice_noop_ptr_out as *const () as *const c_void, // 8
    voice_noop_void_ptr as *const () as *const c_void, // 9
    voice_noop_ptr_out as *const () as *const c_void, // 10
    voice_noop_void_ptr as *const () as *const c_void, // 11
    voice_set_volume as *const () as *const c_void,  // 12
    voice_get_volume as *const () as *const c_void,  // 13
    voice_noop_hresult_4 as *const () as *const c_void, // 14
    voice_noop_void_ptr as *const () as *const c_void, // 15
    voice_noop_set_matrix as *const () as *const c_void, // 16
    voice_noop_ptr_out as *const () as *const c_void, // 17
    voice_destroy_voice as *const () as *const c_void, // 18
    sv_start as *const () as *const c_void,          // 19 Start
    sv_stop as *const () as *const c_void,           // 20 Stop
    sv_submit_source_buffer as *const () as *const c_void, // 21 SubmitSourceBuffer
    sv_flush_source_buffers as *const () as *const c_void, // 22 FlushSourceBuffers
    sv_discontinuity as *const () as *const c_void,  // 23 Discontinuity
    sv_exit_loop as *const () as *const c_void,      // 24 ExitLoop
    sv_get_state as *const () as *const c_void,      // 25 GetState
    sv_set_frequency_ratio as *const () as *const c_void, // 26 SetFrequencyRatio
    sv_get_frequency_ratio as *const () as *const c_void, // 27 GetFrequencyRatio
    sv_set_source_sample_rate as *const () as *const c_void, // 28 SetSourceSampleRate
]);

// Spec: Windows SDK `GameInput.h` `IGameInput` vtable (22 slots, 0..=21).
static VTBL_GAME_INPUT: ComVTable<22> = ComVTable([
    com_query_interface as *const () as *const c_void, // 0 QueryInterface
    com_add_ref as *const () as *const c_void,         // 1 AddRef
    com_release as *const () as *const c_void,         // 2 Release
    gi_get_current_timestamp as *const () as *const c_void, // 3 GetCurrentTimestamp
    gi_get_current_reading as *const () as *const c_void, // 4 GetCurrentReading
    gi_stub_e_notimpl as *const () as *const c_void,   // 5 GetNextReading
    gi_stub_e_notimpl as *const () as *const c_void,   // 6 GetPreviousReading
    gi_stub_e_notimpl as *const () as *const c_void,   // 7 GetTemporalReading
    gi_stub_e_notimpl as *const () as *const c_void,   // 8 RegisterReadingCallback
    gi_stub_e_notimpl as *const () as *const c_void,   // 9 RegisterDeviceCallback
    gi_stub_e_notimpl as *const () as *const c_void,   // 10 RegisterSystemButtonCallback
    gi_stub_e_notimpl as *const () as *const c_void,   // 11 RegisterKeyboardLayoutCallback
    gi_stub_void as *const () as *const c_void,        // 12 StopCallback
    gi_stub_false as *const () as *const c_void,       // 13 UnregisterCallback
    gi_stub_e_notimpl as *const () as *const c_void,   // 14 CreateDispatcher
    gi_stub_e_notimpl as *const () as *const c_void,   // 15 CreateAggregateDevice
    gi_stub_e_notimpl as *const () as *const c_void,   // 16 FindDeviceFromId
    gi_stub_e_notimpl as *const () as *const c_void,   // 17 FindDeviceFromObject
    gi_stub_e_notimpl as *const () as *const c_void,   // 18 FindDeviceFromPlatformHandle
    gi_stub_e_notimpl as *const () as *const c_void,   // 19 FindDeviceFromPlatformString
    gi_stub_e_notimpl as *const () as *const c_void,   // 20 EnableOemDeviceSupport
    gi_stub_void as *const () as *const c_void,        // 21 SetFocusPolicy
]);

// Spec: Windows SDK `GameInput.h` `IGameInputReading` vtable (25 slots, 0..=24).
static VTBL_GAME_INPUT_READING: ComVTable<25> = ComVTable([
    com_query_interface as *const () as *const c_void, // 0
    com_add_ref as *const () as *const c_void,         // 1
    com_release as *const () as *const c_void,         // 2
    gir_get_input_kind as *const () as *const c_void,  // 3
    gir_get_sequence_number as *const () as *const c_void, // 4
    gir_get_timestamp as *const () as *const c_void,   // 5
    gir_get_device as *const () as *const c_void,      // 6 GetDevice
    gir_stub_false as *const () as *const c_void,      // 7 GetRawReport
    gir_stub_zero_u32 as *const () as *const c_void,   // 8 GetControllerAxisCount
    gir_stub_state_count_zero as *const () as *const c_void, // 9 GetControllerAxisState -> uint32_t
    gir_stub_zero_u32 as *const () as *const c_void,   // 10 GetControllerButtonCount
    gir_stub_state_count_zero as *const () as *const c_void, // 11 GetControllerButtonState -> uint32_t
    gir_stub_zero_u32 as *const () as *const c_void,         // 12 GetControllerSwitchCount
    gir_stub_state_count_zero as *const () as *const c_void, // 13 GetControllerSwitchState -> uint32_t
    gir_stub_zero_u32 as *const () as *const c_void,         // 14 GetKeyCount
    gir_stub_state_count_zero as *const () as *const c_void, // 15 GetKeyState -> uint32_t
    gir_stub_false as *const () as *const c_void,            // 16 GetMouseState
    gir_stub_zero_u32 as *const () as *const c_void,         // 17 GetTouchCount
    gir_stub_state_count_zero as *const () as *const c_void, // 18 GetTouchState -> uint32_t
    gir_stub_false as *const () as *const c_void,            // 19 GetMotionState
    gir_stub_false as *const () as *const c_void,            // 20 GetSensorsState
    gir_stub_false as *const () as *const c_void,            // 21 GetArcadeStickState
    gir_get_gamepad_state as *const () as *const c_void,     // 22 GetGamepadState
    gir_stub_false as *const () as *const c_void,            // 23 GetRacingWheelState
    gir_stub_false as *const () as *const c_void,            // 24 GetUiNavigationState
]);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn xaudio2_and_gameinput_abi_layouts_match_windows_sdk() {
        assert_eq!(size_of::<WaveFormatEx>(), 18);
        assert_eq!(size_of::<XAudio2VoiceDetails>(), 16);
        assert_eq!(size_of::<XAudio2Buffer>(), 44);
        assert_eq!(offset_of!(XAudio2Buffer, p_audio_data), 8);
        assert_eq!(offset_of!(XAudio2Buffer, p_context), 36);
        assert_eq!(size_of::<XAudio2VoiceState>(), 20);
        assert_eq!(offset_of!(XAudio2VoiceState, buffers_queued), 8);
        assert_eq!(offset_of!(XAudio2VoiceState, samples_played), 12);
        assert_eq!(size_of::<GameInputGamepadState>(), 28);
    }

    fn test_recorder() -> FlightRecorder {
        use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

        FlightRecorder::new(ProvenanceMetadata::new(
            "audio-input-com-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn evdev_attached_bridge_blocks_missing_stale_and_closed_readers() {
        use crate::win64_os_ext::xinput_ext::GuestThreadGuard;
        let input = Arc::new(InputRuntime::new());
        input.set_connected(0, false);
        let rec = test_recorder();
        let bridge = AudioInputComBridge::with_simulated_gamepad(
            rec.clone(),
            input.clone(),
            XInputGamepad::default(),
            None,
        );
        bridge.enable_guest_output();
        let blocked = || {
            bridge.sync_live_hardware_non_clobbering();
            assert!(bridge.alloc_game_input_com().is_null());
            assert_eq!(bridge.game_input_get_current_reading_handle(0), Err(E_FAIL));
            assert_eq!(bridge.game_input_current_timestamp(), 0);
            assert_eq!(
                bridge.xinput_set_state(0, 1, 2, &rec),
                Err(crate::input::ERROR_DEVICE_NOT_CONNECTED)
            );
        };
        blocked();
        let other = Arc::new(InputRuntime::new());
        let _foreign = GuestThreadGuard::enter(&other, false);
        blocked();
        assert!(!input.is_connected(0));
        let id = {
            let _current = GuestThreadGuard::enter(&input, true);
            let id = bridge.game_input_get_current_reading_handle(0).unwrap();
            assert!(input.is_connected(0));
            assert!(bridge.reading_get_gamepad_state(id).is_some());
            id
        };
        blocked();
        assert!(bridge.reading_get_gamepad_state(id).is_none());
        let _current = GuestThreadGuard::enter(&input, true);
        input.shutdown_output();
        blocked();
        assert!(bridge.reading_get_gamepad_state(id).is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn evdev_gameinput_stays_live_during_disable_and_bridge_drop_stops_output() {
        use std::time::Duration;
        let input = Arc::new(InputRuntime::new());
        let rec = test_recorder();
        let (tx, rx) = std::sync::mpsc::channel();
        let pad = XInputGamepad {
            buttons: XINPUT_GAMEPAD_A,
            ..Default::default()
        };
        let bridge =
            AudioInputComBridge::with_simulated_gamepad(rec.clone(), input.clone(), pad, Some(tx));
        bridge.enable_guest_output();
        let _guest = crate::win64_os_ext::xinput_ext::GuestThreadGuard::enter(&input, true);
        let read = || {
            let id = bridge
                .game_input_get_current_reading_handle(GAMEINPUT_KIND_GAMEPAD)
                .unwrap();
            assert_eq!(
                bridge.reading_get_gamepad_state(id).unwrap().buttons,
                GAMEINPUT_GAMEPAD_A
            );
            bridge.reading_get_sequence_number(id)
        };
        let set = |l, r| bridge.xinput_set_state(0, l, r, &rec).unwrap();
        let recv = || rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let off = crate::XInputVibration::default();
        let state = || input.xinput_get_state(0, &rec).unwrap();
        assert_eq!(state().gamepad, XInputGamepad::default());
        let value = set(0, 65535); // First call discovers and starts the simulated pad.
        let initial = state();
        assert_eq!(initial.gamepad, pad);
        assert_eq!(recv(), value);
        let sequence = read();
        assert_eq!(state(), initial);
        input.xinput_enable(false);
        assert_eq!(recv(), off);
        let neutral = state();
        assert_eq!(neutral.gamepad, XInputGamepad::default());
        assert_ne!(neutral.packet_number, initial.packet_number);
        assert_eq!(read(), sequence);
        input.xinput_enable(false);
        set(32, 0);
        set(0, 0);
        assert_eq!(state(), neutral);
        assert!(rx.try_recv().is_err());
        input.xinput_enable(true);
        assert_eq!(input.current_vibration(0), Ok(off));
        let restored = state();
        assert_eq!(restored.gamepad, pad);
        assert_ne!(restored.packet_number, neutral.packet_number);
        assert_eq!(read(), sequence);
        input.xinput_enable(true);
        assert!(rx.try_recv().is_err());
        let again = set(1, 0);
        assert_eq!(recv(), again);
        assert_eq!(state(), restored);
        input.xinput_enable(false);
        assert_eq!(recv(), off);
        set(0, 0);
        let next = set(1, 2);
        assert!(rx.try_recv().is_err());
        input.xinput_enable(true);
        assert_eq!(recv(), next);
        drop(bridge);
        assert_eq!(recv(), off);
        assert!(!input.is_connected(0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn evdev_read_only_pad_has_input_and_compatibility_setter_without_motor_caps() {
        let rec = test_recorder();
        let input = Arc::new(InputRuntime::new());
        let pad = XInputGamepad {
            buttons: XINPUT_GAMEPAD_B,
            ..Default::default()
        };
        let bridge =
            AudioInputComBridge::with_simulated_gamepad(rec.clone(), input.clone(), pad, None);
        let caps = || input.xinput_get_capabilities(0, 0, &rec).unwrap().vibration;
        let virtual_caps = caps();
        bridge.sync_live_hardware_non_clobbering();
        assert_eq!(caps(), crate::XInputVibration::default());
        assert!(input.xinput_set_state(0, 1, 2, &rec).is_ok());
        assert_eq!(input.xinput_get_state(0, &rec).unwrap().gamepad, pad);
        input.push_input(0, XInputGamepad::default()).unwrap();
        drop(bridge);
        assert_eq!(caps(), virtual_caps);
        assert_eq!(
            input.current_vibration(0),
            Ok(crate::XInputVibration::default())
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn evdev_gameinput_follows_first_connected_slot_only_with_polling_enabled() {
        let input = Arc::new(InputRuntime::new());
        let live = AudioInputComBridge::new(test_recorder(), Arc::clone(&input));
        live.evdev_poller.as_ref().unwrap().lock().unwrap().discover = Vec::new;
        input.set_connected(1, true);
        input
            .push_input(
                1,
                XInputGamepad {
                    buttons: XINPUT_GAMEPAD_A,
                    ..Default::default()
                },
            )
            .unwrap();
        let read = || {
            let id = live
                .game_input_get_current_reading_handle(GAMEINPUT_KIND_GAMEPAD)
                .unwrap();
            live.reading_get_gamepad_state(id).unwrap().buttons
        };
        input.push_input(0, XInputGamepad::default()).unwrap();
        assert_eq!(read(), 0);
        let before = live.game_input_current_timestamp();
        input.set_connected(0, false);
        assert_eq!(read(), GAMEINPUT_GAMEPAD_A);
        assert!(live.game_input_current_timestamp() >= before);
        assert!(!input.is_connected(0));
        let synthetic = AudioInputComBridge::with_hardware_polling(test_recorder(), input, false);
        synthetic.enable_guest_output();
        assert!(synthetic.evdev_poller.is_none());
        assert_eq!(
            synthetic.game_input_get_current_reading_handle(GAMEINPUT_KIND_GAMEPAD),
            Err(E_FAIL)
        );
    }

    #[test]
    fn xaudio2_and_gameinput_com_vtables_mix_48khz_audio_poll_gamepad_and_zero_leak() {
        let rec = test_recorder();
        let input = Arc::new(InputRuntime::new());
        let _ = input.set_connected(0, true);
        let _ = input.push_input(
            0,
            XInputGamepad {
                buttons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START,
                left_trigger: 128,
                right_trigger: 255,
                thumb_lx: 16384,
                thumb_ly: -16384,
                thumb_rx: 0,
                thumb_ry: 32767,
            },
        );
        let bridge = AudioInputComBridge::with_hardware_polling(rec, Arc::clone(&input), false);
        #[cfg(target_os = "linux")]
        assert!(bridge.evdev_poller.is_none());

        // 1. Direct Win64 COM pointer lifecycle test (same calls Win64 PE64 makes via lpVtbl)
        let xa2 = bridge.alloc_xaudio2_com() as *mut c_void;
        let gi = bridge.alloc_game_input_com() as *mut c_void;
        assert!(!xa2.is_null() && !gi.is_null());

        let mut mv: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                xa2_create_mastering_voice(xa2, &mut mv, 2, 48_000, 0, ptr::null(), ptr::null(), 0)
            },
            S_OK
        );
        assert!(!mv.is_null());
        let mut mask = 0u32;
        assert_eq!(unsafe { mv_get_channel_mask(mv, &mut mask) }, S_OK);
        assert_eq!(mask, SPEAKER_STEREO_MASK);

        let fmt = WaveFormatEx {
            format_tag: WAVE_FORMAT_PCM,
            channels: 1,
            samples_per_sec: 48_000,
            avg_bytes_per_sec: 96_000,
            block_align: 2,
            bits_per_sample: 16,
            cb_size: 0,
        };
        let mut sv: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                xa2_create_source_voice(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                )
            },
            S_OK
        );
        assert!(!sv.is_null());
        assert_eq!(unsafe { xa2_start_engine(xa2) }, S_OK);

        // Generate 480 mono 440 Hz PCM16 frames (10 ms @ 48 kHz)
        let mut pcm_bytes = Vec::with_capacity(480 * 2);
        for i in 0..480 {
            let phase = (i as f32) * std::f32::consts::TAU * 440.0 / 48_000.0;
            let sample = (phase.sin() * 16_000.0) as i16;
            pcm_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        let xbuf = XAudio2Buffer {
            flags: 0x0040, // XAUDIO2_END_OF_STREAM
            audio_bytes: pcm_bytes.len() as u32,
            p_audio_data: pcm_bytes.as_ptr() as usize as u64,
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: 0xABCD_1234,
        };
        assert_eq!(
            unsafe { sv_submit_source_buffer(sv, &xbuf, ptr::null()) },
            S_OK
        );
        assert_eq!(unsafe { voice_set_volume(sv, 0.75, 0) }, S_OK);
        assert_eq!(unsafe { sv_set_frequency_ratio(sv, 1.0, 0) }, S_OK);
        assert_eq!(unsafe { sv_start(sv, 0, 0) }, S_OK);

        let mut vstate = XAudio2VoiceState::default();
        unsafe { sv_get_state(sv, &mut vstate, 0) };
        let played = { vstate.samples_played };
        let ctx = { vstate.p_current_buffer_context };
        assert_eq!(played, 480);
        assert_eq!(ctx, 0xABCD_1234);

        let mut out_stereo = vec![0.0f32; 480 * 2];
        let popped = bridge.read_mixed_output_frames(&mut out_stereo);
        assert_eq!(popped, 480);
        assert!(out_stereo.iter().any(|&s| s.abs() > 0.05));

        assert_eq!(unsafe { sv_stop(sv, 0, 0) }, S_OK);
        unsafe { xa2_stop_engine(xa2) };
        unsafe { voice_destroy_voice(sv) };
        unsafe { voice_destroy_voice(mv) };
        assert_eq!(unsafe { com_release(xa2) }, 0);

        // 2. GameInput COM vtable polling test
        assert!(unsafe { gi_get_current_timestamp(gi) } >= 1);
        let mut reading: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                gi_get_current_reading(gi, GAMEINPUT_KIND_GAMEPAD, ptr::null_mut(), &mut reading)
            },
            S_OK
        );
        assert!(!reading.is_null());
        assert_eq!(
            unsafe { gir_get_input_kind(reading) },
            GAMEINPUT_KIND_GAMEPAD
        );
        assert!(unsafe { gir_get_timestamp(reading) } >= 1);
        let mut gp_state = GameInputGamepadState::default();
        assert_eq!(unsafe { gir_get_gamepad_state(reading, &mut gp_state) }, 1);
        assert_ne!(gp_state.buttons & GAMEINPUT_GAMEPAD_A, 0);
        assert_ne!(gp_state.buttons & GAMEINPUT_GAMEPAD_MENU, 0);
        assert!((gp_state.right_trigger - 1.0).abs() < 1e-4);
        assert!((gp_state.right_thumbstick_y - 1.0).abs() < 1e-4);

        // AddRef / Release balance
        assert_eq!(unsafe { com_add_ref(reading) }, 2);
        assert_eq!(unsafe { com_release(reading) }, 1);
        assert_eq!(unsafe { com_release(reading) }, 0);
        assert_eq!(unsafe { com_release(gi) }, 0);

        let final_stats = bridge.stats();
        assert_eq!(final_stats.live_com_objects, 0);
        assert_eq!(final_stats.total_com_created, 5);
        assert_eq!(final_stats.total_com_released, 5);
        assert_eq!(final_stats.mixer_stats.underrun_count, 0);
        assert!(final_stats.latest_mix_rms_left > 0.05);
        assert_eq!(final_stats.gamepad_state_queries, 1);
    }

    #[test]
    fn vtables_cover_full_sdk_slots_and_xaudio2_queues_multiple_buffers_cleanly() {
        assert_eq!(VTBL_XAUDIO2.0.len(), 13);
        assert_eq!(VTBL_GAME_INPUT.0.len(), 22);
        assert_eq!(VTBL_GAME_INPUT_READING.0.len(), 25);

        let mut dev_out = 0xDEAD_BEEFusize as *mut c_void;
        unsafe {
            gir_get_device(ptr::null_mut(), &mut dev_out);
        }
        assert!(dev_out.is_null(), "GetDevice must zero out-pointer");

        let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "xa2-queue-unit",
            "AnotherLayer",
            "dev",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        let input = Arc::new(InputRuntime::new());
        let bridge = AudioInputComBridge::new(rec, input);
        let xa2 = bridge.alloc_xaudio2_com() as *mut c_void;
        let fmt = WaveFormatEx {
            format_tag: WAVE_FORMAT_PCM,
            channels: 2,
            samples_per_sec: 48_000,
            avg_bytes_per_sec: 48_000 * 4,
            block_align: 4,
            bits_per_sample: 16,
            cb_size: 0,
        };
        let mut sv: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                xa2_create_source_voice(
                    xa2,
                    &mut sv,
                    &fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                )
            },
            S_OK
        );
        unsafe {
            xa2_stop_engine(xa2);
        }
        // Submit two 2048-frame stereo 16-bit buffers while engine is stopped: neither should mix yet.
        let buf = vec![0x10u8; 2048 * 4];
        let xbuf = XAudio2Buffer {
            flags: 0,
            audio_bytes: buf.len() as u32,
            p_audio_data: buf.as_ptr() as usize as u64,
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: 1,
        };
        assert_eq!(
            unsafe { sv_submit_source_buffer(sv, &xbuf, ptr::null()) },
            S_OK
        );
        assert_eq!(
            unsafe { sv_submit_source_buffer(sv, &xbuf, ptr::null()) },
            S_OK
        );
        let mut st_before = XAudio2VoiceState::default();
        unsafe {
            sv_get_state(sv, &mut st_before, 0);
        }
        assert_eq!({ st_before.buffers_queued }, 2);
        assert_eq!({ st_before.samples_played }, 0);

        // Start engine + voice: both queued buffers (4096 frames total) must be played without dropping buffer 1.
        assert_eq!(unsafe { xa2_start_engine(xa2) }, S_OK);
        assert_eq!(unsafe { sv_start(sv, 0, 0) }, S_OK);
        let mut st_after = XAudio2VoiceState::default();
        unsafe {
            sv_get_state(sv, &mut st_after, 0);
        }
        assert_eq!({ st_after.samples_played }, 4096);
        assert_eq!({ st_after.buffers_queued }, 0);
        unsafe {
            voice_destroy_voice(sv);
        }
        assert_eq!(unsafe { com_release(xa2) }, 0);
    }
}
