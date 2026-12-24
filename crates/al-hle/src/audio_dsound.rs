//! Built-from-scratch, sandboxed DirectSound (`dsound.dll`) COM implementation
//! (`IDirectSound` / `IDirectSound8`, `IDirectSoundBuffer` / `IDirectSoundBuffer8`,
//! `IDirectSoundCapture` / `IDirectSoundCapture8`, `IDirectSoundCaptureBuffer` /
//! `IDirectSoundCaptureBuffer8`) backed by the cross-platform [`AudioSink`]
//! (live ALSA on Linux, WASAPI on Windows, or deterministic [`CaptureAudioSink`]
//! under `AL_AUDIO_SINK=null` / headless CI).
//!
//! Written strictly from public Microsoft `dsound.h` specifications using Rust `std` only.

use crate::audio_wasapi::{
    decode_pcm_to_f32, mix_to_stereo_48k, open_default_audio_sink, parse_wave_format_ex, AudioSink,
    ParsedWaveFormat,
};
use crate::d3d12_com::{
    Guid, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

fn dsound_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AL_DSOUND_TRACE")
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "FALSE"))
    })
}

// ---- HRESULT / DirectSound constants (public dsound.h) ----

pub const DS_OK: i32 = S_OK;
pub const DSERR_INVALIDPARAM: i32 = E_INVALIDARG;
pub const DSERR_INVALIDCALL: i32 = 0x8878_0032u32 as i32;
pub const DSERR_BADFORMAT: i32 = 0x8878_0064u32 as i32;
pub const DSERR_OUTOFMEMORY: i32 = E_OUTOFMEMORY;
pub const DSERR_NODRIVER: i32 = 0x8878_0078u32 as i32;
pub const DSERR_NOINTERFACE: i32 = E_NOINTERFACE;
pub const DSERR_UNSUPPORTED: i32 = E_NOTIMPL;
pub const DSERR_CONTROLUNAVAIL: i32 = 0x8878_001Eu32 as i32;

const DSBCAPS_PRIMARYBUFFER: u32 = 0x0000_0001;
const DSBPLAY_LOOPING: u32 = 0x0000_0001;
const DSBSTATUS_PLAYING: u32 = 0x0000_0001;
const DSBSTATUS_LOOPING: u32 = 0x0000_0004;
const DSBLOCK_FROMWRITECURSOR: u32 = 0x0000_0001;
const DSBLOCK_ENTIREBUFFER: u32 = 0x0000_0002;
const DSCBSTART_LOOPING: u32 = 0x0000_0001;
const DSCBSTATUS_CAPTURING: u32 = 0x0000_0001;
const DSCBSTATUS_LOOPING: u32 = 0x0000_0002;

const DSSPEAKER_STEREO: u32 = 0x0000_0002;
const DS_CERTIFIED: u32 = 0x0000_0000;
const DSFX_LOCHARDWARE: u32 = 0x0000_0001;

const DSBSIZE_MIN: usize = 4;
const DSBSIZE_MAX: usize = 0x0FFF_FFFF;
const MAX_SANDBOX_BUFFER_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_PRIMARY_BUFFER_BYTES: usize = 65_536;
const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

/// Maximum number of DirectSound effect slots accepted in `SetFX` / `AcquireResources` / `GetFXStatus`.
pub const MAX_DSOUND_FX_COUNT: u32 = 64;
/// Maximum number of live playback sound buffers allowed per `IDirectSound` device.
pub const MAX_DSOUND_BUFFERS_PER_DEVICE: usize = 256;
/// Maximum number of live capture buffers allowed per `IDirectSoundCapture` device.
pub const MAX_DSOUND_CAPTURE_BUFFERS_PER_DEVICE: usize = 64;

const DSOUND_COM_MAGIC: u64 = 0x414C_4453_4E44_3038; // "ALDSND08"

// ---- Public DirectSound GUIDs (dsound.h) ----

pub const IID_IDIRECTSOUND: Guid = Guid::new(
    0x279A_FA83,
    0x4981,
    0x11CE,
    [0xA5, 0x21, 0x00, 0x20, 0xAF, 0x0B, 0xE5, 0x60],
);
pub const IID_IDIRECTSOUND8: Guid = Guid::new(
    0xC50A_7E93,
    0xF395,
    0x4834,
    [0x9E, 0xF6, 0x7F, 0xA9, 0x9D, 0xE5, 0x09, 0x66],
);
pub const IID_IDIRECTSOUNDBUFFER: Guid = Guid::new(
    0x279A_FA85,
    0x4981,
    0x11CE,
    [0xA5, 0x21, 0x00, 0x20, 0xAF, 0x0B, 0xE5, 0x60],
);
pub const IID_IDIRECTSOUNDBUFFER8: Guid = Guid::new(
    0x6825_A449,
    0x7524,
    0x4D82,
    [0x92, 0x0F, 0x50, 0xE3, 0x6A, 0xB3, 0xAB, 0x1E],
);
pub const IID_IDIRECTSOUNDCAPTURE: Guid = Guid::new(
    0xB021_0781,
    0x89CD,
    0x11D0,
    [0xAF, 0x08, 0x00, 0xA0, 0xC9, 0x25, 0xCD, 0x16],
);
pub const IID_IDIRECTSOUNDCAPTURE8: Guid = Guid::new(
    0xB021_0781,
    0x89CD,
    0x11D0,
    [0xAF, 0x08, 0x00, 0xA0, 0xC9, 0x25, 0xCD, 0x16],
);
pub const IID_IDIRECTSOUNDCAPTUREBUFFER: Guid = Guid::new(
    0xB021_0782,
    0x89CD,
    0x11D0,
    [0xAF, 0x08, 0x00, 0xA0, 0xC9, 0x25, 0xCD, 0x16],
);
pub const IID_IDIRECTSOUNDCAPTUREBUFFER8: Guid = Guid::new(
    0x0099_0DF4,
    0x0DBB,
    0x4872,
    [0x83, 0x3E, 0x6D, 0x30, 0x3E, 0x80, 0xAE, 0xB6],
);

pub const DSDEVID_DEFAULT_PLAYBACK: Guid = Guid::new(
    0xDEF0_0000,
    0x9C6D,
    0x47ED,
    [0xAA, 0xF1, 0x4D, 0xDA, 0x8F, 0x2B, 0x5C, 0x03],
);
pub const DSDEVID_DEFAULT_CAPTURE: Guid = Guid::new(
    0xDEF0_0001,
    0x9C6D,
    0x47ED,
    [0xAA, 0xF1, 0x4D, 0xDA, 0x8F, 0x2B, 0x5C, 0x03],
);
pub const DSDEVID_DEFAULT_VOICE_PLAYBACK: Guid = Guid::new(
    0xDEF0_0002,
    0x9C6D,
    0x47ED,
    [0xAA, 0xF1, 0x4D, 0xDA, 0x8F, 0x2B, 0x5C, 0x03],
);
pub const DSDEVID_DEFAULT_VOICE_CAPTURE: Guid = Guid::new(
    0xDEF0_0003,
    0x9C6D,
    0x47ED,
    [0xAA, 0xF1, 0x4D, 0xDA, 0x8F, 0x2B, 0x5C, 0x03],
);

/// Stable concrete endpoint GUID returned for the default playback device.
pub const AL_DEFAULT_PLAYBACK_GUID: Guid = Guid::new(
    0x414C_504C,
    0x4159,
    0x424B,
    [0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01],
);
/// Stable concrete endpoint GUID returned for the default capture device.
pub const AL_DEFAULT_CAPTURE_GUID: Guid = Guid::new(
    0x414C_4341,
    0x5054,
    0x5552,
    [0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02],
);

// ---- Telemetry counters ----

static LIVE_COM_OBJECTS: AtomicI64 = AtomicI64::new(0);
static TOTAL_BUFFERS_CREATED: AtomicUsize = AtomicUsize::new(0);
static TOTAL_BYTES_UNLOCKED: AtomicUsize = AtomicUsize::new(0);
static TOTAL_UNLOCK_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Returns the number of live DirectSound COM objects currently allocated.
#[must_use]
pub fn live_com_object_count() -> i64 {
    LIVE_COM_OBJECTS.load(Ordering::Relaxed)
}

/// Returns `(buffers_created, unlock_calls, bytes_unlocked)` telemetry.
#[must_use]
pub fn dsound_telemetry() -> (usize, usize, usize) {
    (
        TOTAL_BUFFERS_CREATED.load(Ordering::Relaxed),
        TOTAL_UNLOCK_CALLS.load(Ordering::Relaxed),
        TOTAL_BYTES_UNLOCKED.load(Ordering::Relaxed),
    )
}

#[inline]
fn valid_ptr<T>(p: *const T) -> bool {
    let addr = p as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn valid_mut_ptr<T>(p: *mut T) -> bool {
    let addr = p as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

unsafe fn parse_dsound_wave_format(fmt_ptr: *const c_void) -> Result<ParsedWaveFormat, i32> {
    if !valid_ptr(fmt_ptr) {
        return Err(DSERR_INVALIDPARAM);
    }
    parse_wave_format_ex(fmt_ptr).map_err(|_| DSERR_BADFORMAT)
}

struct BufferCountGuard {
    counter: Arc<AtomicUsize>,
}

impl BufferCountGuard {
    fn try_acquire(counter: &Arc<AtomicUsize>, max: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Relaxed);
        loop {
            if cur >= max {
                return None;
            }
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for BufferCountGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

// ---- Win64 COM callback typedefs ----

type DsEnumCallbackW = unsafe extern "win64" fn(
    lp_guid: *mut Guid,
    lpcstr_desc: *const u16,
    lpcstr_mod: *const u16,
    ctx: *mut c_void,
) -> i32;
type DsEnumCallbackA = unsafe extern "win64" fn(
    lp_guid: *mut Guid,
    lpcstr_desc: *const u8,
    lpcstr_mod: *const u8,
    ctx: *mut c_void,
) -> i32;

// ---- Structures (public dsound.h) ----

#[repr(C)]
#[derive(Clone, Copy)]
struct DsBufferDesc {
    dw_size: u32,
    dw_flags: u32,
    dw_buffer_bytes: u32,
    dw_reserved: u32,
    lpwfx_format: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DscBufferDesc {
    dw_size: u32,
    dw_flags: u32,
    dw_buffer_bytes: u32,
    dw_reserved: u32,
    lpwfx_format: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DsCaps {
    dw_size: u32,
    dw_flags: u32,
    dw_min_secondary_sample_rate: u32,
    dw_max_secondary_sample_rate: u32,
    dw_primary_buffers: u32,
    dw_max_hw_mixing_all_buffers: u32,
    dw_max_hw_mixing_static_buffers: u32,
    dw_max_hw_mixing_streaming_buffers: u32,
    dw_free_hw_mixing_all_buffers: u32,
    dw_free_hw_mixing_static_buffers: u32,
    dw_free_hw_mixing_streaming_buffers: u32,
    dw_max_hw_3d_all_buffers: u32,
    dw_max_hw_3d_static_buffers: u32,
    dw_max_hw_3d_streaming_buffers: u32,
    dw_free_hw_3d_all_buffers: u32,
    dw_free_hw_3d_static_buffers: u32,
    dw_free_hw_3d_streaming_buffers: u32,
    dw_total_hw_mem_bytes: u32,
    dw_free_hw_mem_bytes: u32,
    dw_max_contiguous_free_hw_mem_bytes: u32,
    dw_unlock_transfer_rate_hw_buffers: u32,
    dw_play_cpu_overhead_sw_buffers: u32,
    dw_reserved1: u32,
    dw_reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DsBcaps {
    dw_size: u32,
    dw_flags: u32,
    dw_buffer_bytes: u32,
    dw_unlock_transfer_rate: u32,
    dw_play_cpu_overhead: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DscCaps {
    dw_size: u32,
    dw_flags: u32,
    dw_formats: u32,
    dw_channels: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DscBcaps {
    dw_size: u32,
    dw_flags: u32,
    dw_buffer_bytes: u32,
    dw_reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawWaveFormatEx {
    w_format_tag: u16,
    n_channels: u16,
    n_samples_per_sec: u32,
    n_avg_bytes_per_sec: u32,
    n_block_align: u16,
    w_bits_per_sample: u16,
    cb_size: u16,
}

fn write_wave_format(
    dst: *mut c_void,
    alloc_bytes: u32,
    written: *mut u32,
    fmt: ParsedWaveFormat,
) -> i32 {
    let needed = std::mem::size_of::<RawWaveFormatEx>() as u32;
    if valid_mut_ptr(written) {
        unsafe {
            ptr::write_unaligned(written, needed);
        }
    }
    if dst.is_null() {
        return DS_OK;
    }
    if !valid_mut_ptr(dst) || alloc_bytes < 16 {
        return DSERR_INVALIDPARAM;
    }
    let avg_bytes = fmt
        .sample_rate_hz
        .saturating_mul(u32::from(fmt.block_align));
    let raw = RawWaveFormatEx {
        w_format_tag: fmt.format_tag,
        n_channels: fmt.channels,
        n_samples_per_sec: fmt.sample_rate_hz,
        n_avg_bytes_per_sec: avg_bytes,
        n_block_align: fmt.block_align,
        w_bits_per_sample: fmt.bits_per_sample,
        cb_size: 0,
    };
    let n = (alloc_bytes as usize).min(std::mem::size_of::<RawWaveFormatEx>());
    unsafe {
        ptr::copy_nonoverlapping(
            (&raw as *const RawWaveFormatEx).cast::<u8>(),
            dst.cast::<u8>(),
            n,
        );
    }
    DS_OK
}

// ---- COM Object Wrapper ----

enum DsObjectPayload {
    Device(Mutex<DsDeviceState>),
    Buffer(Mutex<DsBufferState>),
    CaptureDevice(Mutex<DsCaptureDeviceState>),
    CaptureBuffer(Mutex<DsCaptureBufferState>),
}

#[repr(C)]
struct DsComObject {
    vtable: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: DsObjectPayload,
}

struct DsDeviceState {
    coop_level: u32,
    speaker_config: u32,
    primary_format: ParsedWaveFormat,
    live_buffers: Arc<AtomicUsize>,
    initialized: bool,
}

struct PendingLock {
    ptr1: usize,
    off1: usize,
    len1: usize,
    ptr2: usize,
    off2: usize,
    len2: usize,
}

struct DsBufferState {
    flags: u32,
    is_primary: bool,
    format: ParsedWaveFormat,
    data: Vec<u8>,
    playing: bool,
    looping: bool,
    play_start: Option<Instant>,
    base_cursor: usize,
    volume_mb: i32,
    pan_mb: i32,
    freq_hz: u32,
    sink: Option<Box<dyn AudioSink>>,
    pending_locks: Vec<PendingLock>,
    decode_scratch: Vec<f32>,
    mix_scratch: Vec<f32>,
    _count_guard: BufferCountGuard,
    initialized: bool,
}

struct DsCaptureDeviceState {
    live_buffers: Arc<AtomicUsize>,
    initialized: bool,
}

struct DsCaptureBufferState {
    flags: u32,
    format: ParsedWaveFormat,
    data: Vec<u8>,
    capturing: bool,
    looping: bool,
    start_time: Option<Instant>,
    base_cursor: usize,
    _count_guard: BufferCountGuard,
    initialized: bool,
}

impl DsBufferState {
    fn byte_rate(&self) -> f64 {
        let rate = if self.freq_hz > 0 {
            self.freq_hz
        } else {
            self.format.sample_rate_hz
        };
        f64::from(rate) * f64::from(self.format.block_align.max(1))
    }

    fn current_cursors(&mut self) -> (u32, u32) {
        let total = self.data.len();
        if total == 0 {
            return (0, 0);
        }
        let mut play_pos = self.base_cursor % total;
        if self.playing {
            if let Some(started) = self.play_start {
                let elapsed = started.elapsed().as_secs_f64();
                let rate = self.byte_rate();
                let raw_adv =
                    if elapsed.is_finite() && elapsed >= 0.0 && rate.is_finite() && rate > 0.0 {
                        (elapsed * rate).min(usize::MAX as f64) as usize
                    } else {
                        0
                    };
                let align = usize::from(self.format.block_align.max(1));
                let aligned_advance = (raw_adv / align) * align;
                if self.looping {
                    let rem = aligned_advance % total;
                    play_pos = (play_pos + rem) % total;
                } else {
                    let next = self.base_cursor.saturating_add(aligned_advance);
                    if next >= total {
                        self.base_cursor = 0;
                        self.playing = false;
                        self.play_start = None;
                        play_pos = 0;
                    } else {
                        play_pos = next;
                    }
                }
            }
        }
        let lead_f = self.byte_rate() * 0.015;
        let lead = if lead_f.is_finite() && lead_f >= 0.0 {
            (lead_f.min(usize::MAX as f64) as usize).min(total / 4)
        } else {
            0
        };
        let align = usize::from(self.format.block_align.max(1));
        let aligned_lead = (lead / align) * align;
        let write_pos = if self.playing {
            (play_pos + aligned_lead) % total
        } else {
            play_pos
        };
        (play_pos as u32, write_pos as u32)
    }

    fn linear_gain(&self) -> f32 {
        if self.volume_mb <= -10_000 {
            return 0.0;
        }
        let db = (self.volume_mb.min(0) as f32) / 100.0;
        10.0f32.powf(db / 20.0)
    }

    fn pump_slice_to_sink(&mut self, start: usize, len: usize) {
        if len == 0 || start >= self.data.len() {
            return;
        }
        let end = start.saturating_add(len).min(self.data.len());
        let chunk = &self.data[start..end];
        let align = usize::from(self.format.block_align.max(1));
        let usable = (chunk.len() / align) * align;
        if usable == 0 {
            return;
        }
        if self.sink.is_none() {
            return;
        }
        if decode_pcm_to_f32(
            &chunk[..usable],
            self.format.format_tag,
            self.format.bits_per_sample,
            &mut self.decode_scratch,
        )
        .is_err()
        {
            return;
        }
        let gain = self.linear_gain();
        if (gain - 1.0).abs() > 1.0e-5 {
            for s in &mut self.decode_scratch {
                *s *= gain;
            }
        }
        let effective_rate = if self.freq_hz > 0 {
            self.freq_hz
        } else {
            self.format.sample_rate_hz
        };
        mix_to_stereo_48k(
            &self.decode_scratch,
            usize::from(self.format.channels),
            effective_rate,
            &mut self.mix_scratch,
        );
        if let Some(sink) = self.sink.as_mut() {
            let _ = sink.write_stereo_f32(&self.mix_scratch);
        }
    }
}

impl DsCaptureBufferState {
    fn current_cursor(&self) -> u32 {
        let total = self.data.len();
        if total == 0 {
            return 0;
        }
        let mut pos = self.base_cursor % total;
        if self.capturing {
            if let Some(started) = self.start_time {
                let elapsed = started.elapsed().as_secs_f64();
                let rate = f64::from(self.format.sample_rate_hz)
                    * f64::from(self.format.block_align.max(1));
                let adv = if elapsed.is_finite() && elapsed >= 0.0 && rate.is_finite() && rate > 0.0
                {
                    (elapsed * rate).min(usize::MAX as f64) as usize
                } else {
                    0
                };
                let align = usize::from(self.format.block_align.max(1));
                let aligned = (adv / align) * align;
                pos = if self.looping {
                    (pos + (aligned % total)) % total
                } else {
                    self.base_cursor
                        .saturating_add(aligned)
                        .min(total.saturating_sub(1))
                };
            }
        }
        pos as u32
    }
}

unsafe fn as_ds_obj<'a>(this: *mut c_void) -> Option<&'a DsComObject> {
    if !valid_ptr(this) || (this as usize) % std::mem::align_of::<DsComObject>() != 0 {
        return None;
    }
    let typed = this.cast::<DsComObject>();
    let magic = ptr::read_unaligned(ptr::addr_of!((*typed).magic));
    if magic != DSOUND_COM_MAGIC {
        return None;
    }
    Some(&*typed)
}

fn alloc_ds_obj(vtable: *const *const c_void, payload: DsObjectPayload) -> *mut c_void {
    LIVE_COM_OBJECTS.fetch_add(1, Ordering::Relaxed);
    Box::into_raw(Box::new(DsComObject {
        vtable,
        magic: DSOUND_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
    }))
    .cast::<c_void>()
}

// ---- Shared IUnknown methods ----

#[inline]
fn saturating_add_ref(ref_count: &AtomicU32) -> u32 {
    let mut cur = ref_count.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(1) else {
            return u32::MAX;
        };
        match ref_count.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

unsafe extern "win64" fn ds_add_ref(this: *mut c_void) -> u32 {
    let Some(obj) = as_ds_obj(this) else {
        return 0;
    };
    saturating_add_ref(&obj.ref_count)
}

unsafe extern "win64" fn ds_release(this: *mut c_void) -> u32 {
    let Some(obj) = as_ds_obj(this) else {
        return 0;
    };
    let mut cur = obj.ref_count.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            return 0;
        }
        let next = cur - 1;
        match obj
            .ref_count
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
        {
            Ok(_) => {
                if next == 0 {
                    let mut boxed = Box::from_raw(this.cast::<DsComObject>());
                    boxed.magic = 0;
                    drop(boxed);
                    LIVE_COM_OBJECTS.fetch_sub(1, Ordering::Relaxed);
                    return 0;
                }
                return next;
            }
            Err(actual) => cur = actual,
        }
    }
}

unsafe extern "win64" fn ds_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    *ppv = ptr::null_mut();
    let (Some(obj), true) = (as_ds_obj(this), valid_ptr(riid)) else {
        return E_INVALIDARG;
    };
    let iid = ptr::read_unaligned(riid);
    let ok = iid == IID_IUNKNOWN
        || match &obj.payload {
            DsObjectPayload::Device(_) => iid == IID_IDIRECTSOUND || iid == IID_IDIRECTSOUND8,
            DsObjectPayload::Buffer(_) => {
                iid == IID_IDIRECTSOUNDBUFFER || iid == IID_IDIRECTSOUNDBUFFER8
            }
            DsObjectPayload::CaptureDevice(_) => {
                iid == IID_IDIRECTSOUNDCAPTURE || iid == IID_IDIRECTSOUNDCAPTURE8
            }
            DsObjectPayload::CaptureBuffer(_) => {
                iid == IID_IDIRECTSOUNDCAPTUREBUFFER || iid == IID_IDIRECTSOUNDCAPTUREBUFFER8
            }
        };
    if ok {
        let _ = saturating_add_ref(&obj.ref_count);
        ptr::write_unaligned(ppv, this);
        DS_OK
    } else {
        DSERR_NOINTERFACE
    }
}

// ---- IDirectSound8 methods ----

unsafe extern "win64" fn ds_create_sound_buffer(
    this: *mut c_void,
    desc_ptr: *const DsBufferDesc,
    pp_buf: *mut *mut c_void,
    p_unk_outer: *mut c_void,
) -> i32 {
    if !valid_mut_ptr(pp_buf) {
        return E_POINTER;
    }
    *pp_buf = ptr::null_mut();
    if !p_unk_outer.is_null() {
        return DSERR_INVALIDPARAM;
    }
    let (Some(obj), true) = (as_ds_obj(this), valid_ptr(desc_ptr)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Device(dev_mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let desc = ptr::read_unaligned(desc_ptr);
    if desc.dw_size < 20 {
        return DSERR_INVALIDPARAM;
    }
    let is_primary = (desc.dw_flags & DSBCAPS_PRIMARYBUFFER) != 0;
    let (primary_fmt, live_buffers) = {
        let dev = dev_mtx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (dev.primary_format, Arc::clone(&dev.live_buffers))
    };
    let (format, buf_bytes) = if is_primary {
        let fmt = if desc.lpwfx_format.is_null() {
            primary_fmt
        } else {
            match parse_dsound_wave_format(desc.lpwfx_format) {
                Ok(f) => f,
                Err(hr) => return hr,
            }
        };
        (fmt, DEFAULT_PRIMARY_BUFFER_BYTES)
    } else {
        let fmt = match parse_dsound_wave_format(desc.lpwfx_format) {
            Ok(f) => f,
            Err(hr) => return hr,
        };
        let requested = desc.dw_buffer_bytes as usize;
        if !(DSBSIZE_MIN..=DSBSIZE_MAX).contains(&requested) {
            return DSERR_INVALIDPARAM;
        }
        (fmt, requested.min(MAX_SANDBOX_BUFFER_BYTES))
    };
    let Some(count_guard) =
        BufferCountGuard::try_acquire(&live_buffers, MAX_DSOUND_BUFFERS_PER_DEVICE)
    else {
        return DSERR_OUTOFMEMORY;
    };

    let silence_byte = if format.format_tag == 1 && format.bits_per_sample == 8 {
        0x80u8
    } else {
        0x00u8
    };
    let freq_hz = format.sample_rate_hz;
    let buf_obj = alloc_ds_obj(
        ds_buffer_vtable(),
        DsObjectPayload::Buffer(Mutex::new(DsBufferState {
            flags: desc.dw_flags,
            is_primary,
            format,
            data: vec![silence_byte; buf_bytes],
            playing: false,
            looping: false,
            play_start: None,
            base_cursor: 0,
            volume_mb: 0,
            pan_mb: 0,
            freq_hz,
            sink: None,
            pending_locks: Vec::new(),
            decode_scratch: Vec::new(),
            mix_scratch: Vec::new(),
            _count_guard: count_guard,
            initialized: true,
        })),
    );
    TOTAL_BUFFERS_CREATED.fetch_add(1, Ordering::Relaxed);
    if dsound_trace_enabled() {
        eprintln!(
            "[dsound] CreateSoundBuffer primary={is_primary} rate={} ch={} bits={} tag={} bytes={buf_bytes}",
            format.sample_rate_hz, format.channels, format.bits_per_sample, format.format_tag
        );
    }
    *pp_buf = buf_obj;
    DS_OK
}

unsafe extern "win64" fn ds_get_caps(this: *mut c_void, caps_ptr: *mut DsCaps) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(caps_ptr)) else {
        return DSERR_INVALIDPARAM;
    };
    if !matches!(obj.payload, DsObjectPayload::Device(_)) {
        return DSERR_INVALIDCALL;
    }
    let size = ptr::read_unaligned(&(*caps_ptr).dw_size);
    if size < std::mem::size_of::<DsCaps>() as u32 {
        return DSERR_INVALIDPARAM;
    }
    let caps = DsCaps {
        dw_size: size,
        dw_flags: 0x0000_0001 | 0x0000_0020 | 0x0000_0100 | 0x0000_0200,
        dw_min_secondary_sample_rate: 100,
        dw_max_secondary_sample_rate: 200_000,
        dw_primary_buffers: 1,
        dw_max_hw_mixing_all_buffers: 64,
        dw_max_hw_mixing_static_buffers: 64,
        dw_max_hw_mixing_streaming_buffers: 64,
        dw_free_hw_mixing_all_buffers: 64,
        dw_free_hw_mixing_static_buffers: 64,
        dw_free_hw_mixing_streaming_buffers: 64,
        dw_total_hw_mem_bytes: 16 * 1024 * 1024,
        dw_free_hw_mem_bytes: 16 * 1024 * 1024,
        dw_max_contiguous_free_hw_mem_bytes: 16 * 1024 * 1024,
        ..DsCaps::default()
    };
    ptr::write_unaligned(caps_ptr, caps);
    DS_OK
}

unsafe extern "win64" fn ds_duplicate_sound_buffer(
    this: *mut c_void,
    src_buf: *mut c_void,
    pp_dst: *mut *mut c_void,
) -> i32 {
    if !valid_mut_ptr(pp_dst) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_dst, ptr::null_mut());
    let Some(dev_obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Device(dev_mtx) = &dev_obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let Some(src_obj) = as_ds_obj(src_buf) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &src_obj.payload else {
        return DSERR_INVALIDPARAM;
    };
    let live_buffers = Arc::clone(
        &dev_mtx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .live_buffers,
    );
    let st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.is_primary {
        return DSERR_INVALIDCALL;
    }
    let Some(count_guard) =
        BufferCountGuard::try_acquire(&live_buffers, MAX_DSOUND_BUFFERS_PER_DEVICE)
    else {
        return DSERR_OUTOFMEMORY;
    };
    let dup = alloc_ds_obj(
        ds_buffer_vtable(),
        DsObjectPayload::Buffer(Mutex::new(DsBufferState {
            flags: st.flags,
            is_primary: false,
            format: st.format,
            data: st.data.clone(),
            playing: false,
            looping: false,
            play_start: None,
            base_cursor: 0,
            volume_mb: st.volume_mb,
            pan_mb: st.pan_mb,
            freq_hz: st.freq_hz,
            sink: None,
            pending_locks: Vec::new(),
            decode_scratch: Vec::new(),
            mix_scratch: Vec::new(),
            _count_guard: count_guard,
            initialized: true,
        })),
    );
    TOTAL_BUFFERS_CREATED.fetch_add(1, Ordering::Relaxed);
    ptr::write_unaligned(pp_dst, dup);
    DS_OK
}

unsafe extern "win64" fn ds_set_cooperative_level(
    this: *mut c_void,
    _hwnd: *mut c_void,
    level: u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Device(dev_mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    if level == 0 || level > 4 {
        return DSERR_INVALIDPARAM;
    }
    dev_mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .coop_level = level;
    DS_OK
}

unsafe extern "win64" fn ds_compact(this: *mut c_void) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    if matches!(obj.payload, DsObjectPayload::Device(_)) {
        DS_OK
    } else {
        DSERR_INVALIDCALL
    }
}

unsafe extern "win64" fn ds_get_speaker_config(this: *mut c_void, out: *mut u32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Device(dev_mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let cfg = dev_mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .speaker_config;
    ptr::write_unaligned(out, cfg);
    DS_OK
}

unsafe extern "win64" fn ds_set_speaker_config(this: *mut c_void, cfg: u32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Device(dev_mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    dev_mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .speaker_config = cfg;
    DS_OK
}

unsafe extern "win64" fn ds_initialize(this: *mut c_void, _guid: *const Guid) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Device(dev_mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    dev_mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .initialized = true;
    DS_OK
}

unsafe extern "win64" fn ds_verify_certification(this: *mut c_void, out: *mut u32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    if !matches!(obj.payload, DsObjectPayload::Device(_)) {
        return DSERR_INVALIDCALL;
    }
    ptr::write_unaligned(out, DS_CERTIFIED);
    DS_OK
}

// ---- IDirectSoundBuffer8 methods ----

unsafe extern "win64" fn dsb_get_caps(this: *mut c_void, out: *mut DsBcaps) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let size = ptr::read_unaligned(&(*out).dw_size);
    if size < std::mem::size_of::<DsBcaps>() as u32 {
        return DSERR_INVALIDPARAM;
    }
    let st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ptr::write_unaligned(
        out,
        DsBcaps {
            dw_size: size,
            dw_flags: st.flags,
            dw_buffer_bytes: st.data.len() as u32,
            dw_unlock_transfer_rate: 0,
            dw_play_cpu_overhead: 0,
        },
    );
    DS_OK
}

unsafe extern "win64" fn dsb_get_current_position(
    this: *mut c_void,
    play_out: *mut u32,
    write_out: *mut u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (play_pos, write_pos) = st.current_cursors();
    if valid_mut_ptr(play_out) {
        ptr::write_unaligned(play_out, play_pos);
    }
    if valid_mut_ptr(write_out) {
        ptr::write_unaligned(write_out, write_pos);
    }
    DS_OK
}

unsafe extern "win64" fn dsb_get_format(
    this: *mut c_void,
    fmt_out: *mut c_void,
    alloc_bytes: u32,
    written: *mut u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let fmt = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .format;
    write_wave_format(fmt_out, alloc_bytes, written, fmt)
}

unsafe extern "win64" fn dsb_get_volume(this: *mut c_void, out: *mut i32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let vol = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .volume_mb;
    ptr::write_unaligned(out, vol);
    DS_OK
}

unsafe extern "win64" fn dsb_get_pan(this: *mut c_void, out: *mut i32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let pan = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pan_mb;
    ptr::write_unaligned(out, pan);
    DS_OK
}

unsafe extern "win64" fn dsb_get_frequency(this: *mut c_void, out: *mut u32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let freq = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .freq_hz;
    ptr::write_unaligned(out, freq);
    DS_OK
}

unsafe extern "win64" fn dsb_get_status(this: *mut c_void, out: *mut u32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = st.current_cursors();
    let mut status = 0u32;
    if st.playing {
        status |= DSBSTATUS_PLAYING;
        if st.looping {
            status |= DSBSTATUS_LOOPING;
        }
    }
    ptr::write_unaligned(out, status);
    DS_OK
}

unsafe extern "win64" fn dsb_initialize(
    this: *mut c_void,
    _ds: *mut c_void,
    _desc: *const DsBufferDesc,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    mtx.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .initialized = true;
    DS_OK
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn dsb_lock(
    this: *mut c_void,
    offset: u32,
    bytes: u32,
    pp1: *mut *mut c_void,
    plen1: *mut u32,
    pp2: *mut *mut c_void,
    plen2: *mut u32,
    flags: u32,
) -> i32 {
    if !valid_mut_ptr(pp1) || !valid_mut_ptr(plen1) {
        return DSERR_INVALIDPARAM;
    }
    if (!pp2.is_null() && !valid_mut_ptr(pp2)) || (!plen2.is_null() && !valid_mut_ptr(plen2)) {
        return DSERR_INVALIDPARAM;
    }
    ptr::write_unaligned(pp1, ptr::null_mut());
    ptr::write_unaligned(plen1, 0);
    if valid_mut_ptr(pp2) {
        ptr::write_unaligned(pp2, ptr::null_mut());
    }
    if valid_mut_ptr(plen2) {
        ptr::write_unaligned(plen2, 0);
    }
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let total = st.data.len();
    if total == 0 {
        return DSERR_INVALIDCALL;
    }
    let start = if (flags & DSBLOCK_FROMWRITECURSOR) != 0 {
        let (_, write_pos) = st.current_cursors();
        (write_pos as usize) % total
    } else {
        let off = offset as usize;
        if off >= total {
            return DSERR_INVALIDPARAM;
        }
        off
    };
    let req = if (flags & DSBLOCK_ENTIREBUFFER) != 0 {
        total
    } else {
        let b = bytes as usize;
        if b == 0 || b > total {
            return DSERR_INVALIDPARAM;
        }
        b
    };
    let len1 = req.min(total - start);
    let len2 = req - len1;
    let base = st.data.as_mut_ptr();
    let ptr1 = base.add(start) as usize;
    let ptr2 = if len2 > 0 && valid_mut_ptr(pp2) {
        base as usize
    } else {
        0
    };
    ptr::write_unaligned(pp1, ptr1 as *mut c_void);
    ptr::write_unaligned(plen1, len1 as u32);
    if len2 > 0 && valid_mut_ptr(pp2) {
        ptr::write_unaligned(pp2, ptr2 as *mut c_void);
        if valid_mut_ptr(plen2) {
            ptr::write_unaligned(plen2, len2 as u32);
        }
    }
    st.pending_locks.push(PendingLock {
        ptr1,
        off1: start,
        len1,
        ptr2,
        off2: 0,
        len2: if ptr2 != 0 { len2 } else { 0 },
    });
    if st.pending_locks.len() > 64 {
        st.pending_locks.remove(0);
    }
    DS_OK
}

unsafe extern "win64" fn dsb_play(
    this: *mut c_void,
    _reserved1: u32,
    _priority: u32,
    flags: u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !st.is_primary && st.sink.is_none() {
        let sink = open_default_audio_sink();
        if dsound_trace_enabled() {
            eprintln!(
                "[dsound] Play opened audio sink backend={}",
                sink.backend_name()
            );
        }
        st.sink = Some(sink);
    }
    if !st.playing {
        st.play_start = Some(Instant::now());
        st.playing = true;
    }
    st.looping = (flags & DSBPLAY_LOOPING) != 0;
    DS_OK
}

unsafe extern "win64" fn dsb_set_current_position(this: *mut c_void, new_pos: u32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.data.is_empty() {
        return DSERR_INVALIDCALL;
    }
    if (new_pos as usize) >= st.data.len() {
        return DSERR_INVALIDPARAM;
    }
    st.base_cursor = new_pos as usize;
    if st.playing {
        st.play_start = Some(Instant::now());
    }
    DS_OK
}

unsafe extern "win64" fn dsb_set_format(this: *mut c_void, fmt_ptr: *const c_void) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let parsed = match parse_dsound_wave_format(fmt_ptr) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.format = parsed;
    st.freq_hz = parsed.sample_rate_hz;
    DS_OK
}

unsafe extern "win64" fn dsb_set_volume(this: *mut c_void, volume_mb: i32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    if !(-10_000..=0).contains(&volume_mb) {
        return DSERR_INVALIDPARAM;
    }
    mtx.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .volume_mb = volume_mb;
    DS_OK
}

unsafe extern "win64" fn dsb_set_pan(this: *mut c_void, pan_mb: i32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    if !(-10_000..=10_000).contains(&pan_mb) {
        return DSERR_INVALIDPARAM;
    }
    mtx.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pan_mb = pan_mb;
    DS_OK
}

unsafe extern "win64" fn dsb_set_frequency(this: *mut c_void, freq_hz: u32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if freq_hz == 0 {
        st.freq_hz = st.format.sample_rate_hz;
        return DS_OK;
    }
    if !(100..=384_000).contains(&freq_hz) {
        return DSERR_INVALIDPARAM;
    }
    st.freq_hz = freq_hz;
    DS_OK
}

unsafe extern "win64" fn dsb_stop(this: *mut c_void) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.playing {
        let (play_pos, _) = st.current_cursors();
        st.base_cursor = play_pos as usize;
        st.playing = false;
        st.play_start = None;
    }
    DS_OK
}

unsafe extern "win64" fn dsb_unlock(
    this: *mut c_void,
    ptr1: *mut c_void,
    bytes1: u32,
    ptr2: *mut c_void,
    bytes2: u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::Buffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let p1 = ptr1 as usize;
    let p2 = ptr2 as usize;
    let matched = st
        .pending_locks
        .iter()
        .rposition(|l| l.ptr1 == p1)
        .map(|idx| st.pending_locks.remove(idx));
    let (off1, len1, off2, len2) = if let Some(lock) = matched {
        (
            lock.off1,
            (bytes1 as usize).min(lock.len1),
            lock.off2,
            if p2 == lock.ptr2 {
                (bytes2 as usize).min(lock.len2)
            } else {
                0
            },
        )
    } else {
        let base = st.data.as_ptr() as usize;
        let total = st.data.len();
        let Some(end) = base.checked_add(total) else {
            return DSERR_INVALIDPARAM;
        };
        if p1 >= base && p1 < end {
            let o1 = p1 - base;
            let l1 = (bytes1 as usize).min(total - o1);
            let (o2, l2) = if p2 >= base && p2 < end {
                let o = p2 - base;
                (o, (bytes2 as usize).min(total - o))
            } else {
                (0, 0)
            };
            (o1, l1, o2, l2)
        } else {
            return DSERR_INVALIDPARAM;
        }
    };
    let total_bytes = len1.saturating_add(len2);
    let unlocks = TOTAL_UNLOCK_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let total_unlocked =
        TOTAL_BYTES_UNLOCKED.fetch_add(total_bytes, Ordering::Relaxed) + total_bytes;
    if dsound_trace_enabled() && (unlocks <= 4 || unlocks % 50 == 0) {
        eprintln!(
            "[dsound] Unlock #{unlocks} bytes={total_bytes} (total={total_unlocked}) playing={} primary={}",
            st.playing, st.is_primary
        );
    }
    if !st.is_primary && st.playing {
        st.pump_slice_to_sink(off1, len1);
        if len2 > 0 {
            st.pump_slice_to_sink(off2, len2);
        }
    }
    DS_OK
}

unsafe extern "win64" fn dsb_restore(this: *mut c_void) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    if matches!(obj.payload, DsObjectPayload::Buffer(_)) {
        DS_OK
    } else {
        DSERR_INVALIDCALL
    }
}

unsafe extern "win64" fn dsb_set_fx(
    this: *mut c_void,
    count: u32,
    desc: *const c_void,
    result_codes: *mut u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    if !matches!(obj.payload, DsObjectPayload::Buffer(_)) {
        return DSERR_INVALIDCALL;
    }
    if count > MAX_DSOUND_FX_COUNT {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && !valid_ptr(desc) {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && !result_codes.is_null() && !valid_mut_ptr(result_codes) {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && valid_mut_ptr(result_codes) {
        for i in 0..count as usize {
            ptr::write_unaligned(result_codes.add(i), DSFX_LOCHARDWARE);
        }
    }
    DS_OK
}

unsafe extern "win64" fn dsb_acquire_resources(
    this: *mut c_void,
    _flags: u32,
    count: u32,
    result_codes: *mut u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    if !matches!(obj.payload, DsObjectPayload::Buffer(_)) {
        return DSERR_INVALIDCALL;
    }
    if count > MAX_DSOUND_FX_COUNT {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && !result_codes.is_null() && !valid_mut_ptr(result_codes) {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && valid_mut_ptr(result_codes) {
        for i in 0..count as usize {
            ptr::write_unaligned(result_codes.add(i), 0);
        }
    }
    DS_OK
}

unsafe extern "win64" fn dsb_get_object_in_path(
    _this: *mut c_void,
    _rguid_obj: *const Guid,
    _index: u32,
    _rguid_iface: *const Guid,
    pp_obj: *mut *mut c_void,
) -> i32 {
    if valid_mut_ptr(pp_obj) {
        *pp_obj = ptr::null_mut();
    }
    DSERR_CONTROLUNAVAIL
}

// ---- IDirectSoundCapture8 methods ----

unsafe extern "win64" fn dsc_create_capture_buffer(
    this: *mut c_void,
    desc_ptr: *const DscBufferDesc,
    pp_buf: *mut *mut c_void,
    p_unk_outer: *mut c_void,
) -> i32 {
    if !valid_mut_ptr(pp_buf) {
        return E_POINTER;
    }
    *pp_buf = ptr::null_mut();
    if !p_unk_outer.is_null() {
        return DSERR_INVALIDPARAM;
    }
    let (Some(obj), true) = (as_ds_obj(this), valid_ptr(desc_ptr)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureDevice(cap_mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let desc = ptr::read_unaligned(desc_ptr);
    if desc.dw_size < 20 {
        return DSERR_INVALIDPARAM;
    }
    let fmt = match parse_dsound_wave_format(desc.lpwfx_format) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    let req = desc.dw_buffer_bytes as usize;
    if !(DSBSIZE_MIN..=DSBSIZE_MAX).contains(&req) {
        return DSERR_INVALIDPARAM;
    }
    let live_buffers = Arc::clone(
        &cap_mtx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .live_buffers,
    );
    let Some(count_guard) =
        BufferCountGuard::try_acquire(&live_buffers, MAX_DSOUND_CAPTURE_BUFFERS_PER_DEVICE)
    else {
        return DSERR_OUTOFMEMORY;
    };
    let silence_byte = if fmt.format_tag == 1 && fmt.bits_per_sample == 8 {
        0x80u8
    } else {
        0x00u8
    };
    ptr::write_unaligned(
        pp_buf,
        alloc_ds_obj(
            ds_capture_buffer_vtable(),
            DsObjectPayload::CaptureBuffer(Mutex::new(DsCaptureBufferState {
                flags: desc.dw_flags,
                format: fmt,
                data: vec![silence_byte; req.min(MAX_SANDBOX_BUFFER_BYTES)],
                capturing: false,
                looping: false,
                start_time: None,
                base_cursor: 0,
                _count_guard: count_guard,
                initialized: true,
            })),
        ),
    );
    DS_OK
}

unsafe extern "win64" fn dsc_get_caps(this: *mut c_void, out: *mut DscCaps) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    if !matches!(obj.payload, DsObjectPayload::CaptureDevice(_)) {
        return DSERR_INVALIDCALL;
    }
    let size = ptr::read_unaligned(&(*out).dw_size);
    if size < std::mem::size_of::<DscCaps>() as u32 {
        return DSERR_INVALIDPARAM;
    }
    ptr::write_unaligned(
        out,
        DscCaps {
            dw_size: size,
            dw_flags: 0,
            dw_formats: 0x0000_0FFF,
            dw_channels: 2,
        },
    );
    DS_OK
}

unsafe extern "win64" fn dsc_initialize(this: *mut c_void, _guid: *const Guid) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureDevice(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    mtx.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .initialized = true;
    DS_OK
}

// ---- IDirectSoundCaptureBuffer8 methods ----

unsafe extern "win64" fn dscb_get_caps(this: *mut c_void, out: *mut DscBcaps) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let size = ptr::read_unaligned(&(*out).dw_size);
    if size < std::mem::size_of::<DscBcaps>() as u32 {
        return DSERR_INVALIDPARAM;
    }
    let st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ptr::write_unaligned(
        out,
        DscBcaps {
            dw_size: size,
            dw_flags: st.flags,
            dw_buffer_bytes: st.data.len() as u32,
            dw_reserved: 0,
        },
    );
    DS_OK
}

unsafe extern "win64" fn dscb_get_current_position(
    this: *mut c_void,
    cap_out: *mut u32,
    read_out: *mut u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pos = st.current_cursor();
    if valid_mut_ptr(cap_out) {
        ptr::write_unaligned(cap_out, pos);
    }
    if valid_mut_ptr(read_out) {
        ptr::write_unaligned(read_out, pos);
    }
    DS_OK
}

unsafe extern "win64" fn dscb_get_format(
    this: *mut c_void,
    fmt_out: *mut c_void,
    alloc_bytes: u32,
    written: *mut u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let fmt = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .format;
    write_wave_format(fmt_out, alloc_bytes, written, fmt)
}

unsafe extern "win64" fn dscb_get_status(this: *mut c_void, out: *mut u32) -> i32 {
    let (Some(obj), true) = (as_ds_obj(this), valid_mut_ptr(out)) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut flags = 0u32;
    if st.capturing {
        flags |= DSCBSTATUS_CAPTURING;
        if st.looping {
            flags |= DSCBSTATUS_LOOPING;
        }
    }
    ptr::write_unaligned(out, flags);
    DS_OK
}

unsafe extern "win64" fn dscb_initialize(
    this: *mut c_void,
    _cap: *mut c_void,
    _desc: *const DscBufferDesc,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    mtx.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .initialized = true;
    DS_OK
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn dscb_lock(
    this: *mut c_void,
    offset: u32,
    bytes: u32,
    pp1: *mut *mut c_void,
    plen1: *mut u32,
    pp2: *mut *mut c_void,
    plen2: *mut u32,
    flags: u32,
) -> i32 {
    if !valid_mut_ptr(pp1) || !valid_mut_ptr(plen1) {
        return DSERR_INVALIDPARAM;
    }
    if (!pp2.is_null() && !valid_mut_ptr(pp2)) || (!plen2.is_null() && !valid_mut_ptr(plen2)) {
        return DSERR_INVALIDPARAM;
    }
    ptr::write_unaligned(pp1, ptr::null_mut());
    ptr::write_unaligned(plen1, 0);
    if valid_mut_ptr(pp2) {
        ptr::write_unaligned(pp2, ptr::null_mut());
    }
    if valid_mut_ptr(plen2) {
        ptr::write_unaligned(plen2, 0);
    }
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let total = st.data.len();
    if total == 0 {
        return DSERR_INVALIDCALL;
    }
    let start = offset as usize;
    if start >= total {
        return DSERR_INVALIDPARAM;
    }
    let req = if (flags & DSBLOCK_ENTIREBUFFER) != 0 {
        total
    } else {
        let b = bytes as usize;
        if b == 0 || b > total {
            return DSERR_INVALIDPARAM;
        }
        b
    };
    let len1 = req.min(total - start);
    let len2 = req - len1;
    let base = st.data.as_mut_ptr();
    ptr::write_unaligned(pp1, base.add(start).cast::<c_void>());
    ptr::write_unaligned(plen1, len1 as u32);
    if len2 > 0 && valid_mut_ptr(pp2) {
        ptr::write_unaligned(pp2, base.cast::<c_void>());
        if valid_mut_ptr(plen2) {
            ptr::write_unaligned(plen2, len2 as u32);
        }
    }
    DS_OK
}

unsafe extern "win64" fn dscb_start(this: *mut c_void, flags: u32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.capturing = true;
    st.looping = (flags & DSCBSTART_LOOPING) != 0;
    st.start_time = Some(Instant::now());
    DS_OK
}

unsafe extern "win64" fn dscb_stop(this: *mut c_void) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let mut st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.capturing {
        st.base_cursor = st.current_cursor() as usize;
        st.capturing = false;
        st.start_time = None;
    }
    DS_OK
}

unsafe extern "win64" fn dscb_unlock(
    this: *mut c_void,
    p1: *mut c_void,
    l1: u32,
    p2: *mut c_void,
    l2: u32,
) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    let DsObjectPayload::CaptureBuffer(mtx) = &obj.payload else {
        return DSERR_INVALIDCALL;
    };
    let st = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let base = st.data.as_ptr() as usize;
    let total = st.data.len();
    let Some(end) = base.checked_add(total) else {
        return DSERR_INVALIDPARAM;
    };
    let p1_addr = p1 as usize;
    if !(p1_addr >= base && p1_addr < end) || (l1 as usize) > total {
        return DSERR_INVALIDPARAM;
    }
    if !p2.is_null() {
        let p2_addr = p2 as usize;
        if !(p2_addr >= base && p2_addr < end) || (l2 as usize) > total {
            return DSERR_INVALIDPARAM;
        }
    }
    DS_OK
}

unsafe extern "win64" fn dscb_get_fx_status(this: *mut c_void, count: u32, out: *mut u32) -> i32 {
    let Some(obj) = as_ds_obj(this) else {
        return DSERR_INVALIDPARAM;
    };
    if !matches!(obj.payload, DsObjectPayload::CaptureBuffer(_)) {
        return DSERR_INVALIDCALL;
    }
    if count > MAX_DSOUND_FX_COUNT {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && !out.is_null() && !valid_mut_ptr(out) {
        return DSERR_INVALIDPARAM;
    }
    if count > 0 && valid_mut_ptr(out) {
        for i in 0..count as usize {
            ptr::write_unaligned(out.add(i), 0);
        }
    }
    DS_OK
}

// ---- Vtables ----

fn ds_device_vtable() -> *const *const c_void {
    static VTABLE: std::sync::OnceLock<[usize; 12]> = std::sync::OnceLock::new();
    let t = VTABLE.get_or_init(|| {
        [
            ds_query_interface as *const () as usize,
            ds_add_ref as *const () as usize,
            ds_release as *const () as usize,
            ds_create_sound_buffer as *const () as usize,
            ds_get_caps as *const () as usize,
            ds_duplicate_sound_buffer as *const () as usize,
            ds_set_cooperative_level as *const () as usize,
            ds_compact as *const () as usize,
            ds_get_speaker_config as *const () as usize,
            ds_set_speaker_config as *const () as usize,
            ds_initialize as *const () as usize,
            ds_verify_certification as *const () as usize,
        ]
    });
    t.as_ptr().cast()
}

fn ds_buffer_vtable() -> *const *const c_void {
    static VTABLE: std::sync::OnceLock<[usize; 24]> = std::sync::OnceLock::new();
    let t = VTABLE.get_or_init(|| {
        [
            ds_query_interface as *const () as usize,
            ds_add_ref as *const () as usize,
            ds_release as *const () as usize,
            dsb_get_caps as *const () as usize,
            dsb_get_current_position as *const () as usize,
            dsb_get_format as *const () as usize,
            dsb_get_volume as *const () as usize,
            dsb_get_pan as *const () as usize,
            dsb_get_frequency as *const () as usize,
            dsb_get_status as *const () as usize,
            dsb_initialize as *const () as usize,
            dsb_lock as *const () as usize,
            dsb_play as *const () as usize,
            dsb_set_current_position as *const () as usize,
            dsb_set_format as *const () as usize,
            dsb_set_volume as *const () as usize,
            dsb_set_pan as *const () as usize,
            dsb_set_frequency as *const () as usize,
            dsb_stop as *const () as usize,
            dsb_unlock as *const () as usize,
            dsb_restore as *const () as usize,
            dsb_set_fx as *const () as usize,
            dsb_acquire_resources as *const () as usize,
            dsb_get_object_in_path as *const () as usize,
        ]
    });
    t.as_ptr().cast()
}

fn ds_capture_device_vtable() -> *const *const c_void {
    static VTABLE: std::sync::OnceLock<[usize; 6]> = std::sync::OnceLock::new();
    let t = VTABLE.get_or_init(|| {
        [
            ds_query_interface as *const () as usize,
            ds_add_ref as *const () as usize,
            ds_release as *const () as usize,
            dsc_create_capture_buffer as *const () as usize,
            dsc_get_caps as *const () as usize,
            dsc_initialize as *const () as usize,
        ]
    });
    t.as_ptr().cast()
}

fn ds_capture_buffer_vtable() -> *const *const c_void {
    static VTABLE: std::sync::OnceLock<[usize; 14]> = std::sync::OnceLock::new();
    let t = VTABLE.get_or_init(|| {
        [
            ds_query_interface as *const () as usize,
            ds_add_ref as *const () as usize,
            ds_release as *const () as usize,
            dscb_get_caps as *const () as usize,
            dscb_get_current_position as *const () as usize,
            dscb_get_format as *const () as usize,
            dscb_get_status as *const () as usize,
            dscb_initialize as *const () as usize,
            dscb_lock as *const () as usize,
            dscb_start as *const () as usize,
            dscb_stop as *const () as usize,
            dscb_unlock as *const () as usize,
            dsb_get_object_in_path as *const () as usize,
            dscb_get_fx_status as *const () as usize,
        ]
    });
    t.as_ptr().cast()
}

// ---- Public DLL entrypoints (dsound.dll) ----

/// `dsound.dll!DirectSoundCreate` / `DirectSoundCreate8`.
///
/// # Safety
/// `pp_ds` must be a valid writable pointer if non-null.
pub unsafe extern "win64" fn hle_direct_sound_create(
    _guid: *const Guid,
    pp_ds: *mut *mut c_void,
    p_unk_outer: *mut c_void,
) -> i32 {
    if !valid_mut_ptr(pp_ds) {
        return E_POINTER;
    }
    *pp_ds = ptr::null_mut();
    if !p_unk_outer.is_null() {
        return DSERR_INVALIDPARAM;
    }
    ptr::write_unaligned(
        pp_ds,
        alloc_ds_obj(
            ds_device_vtable(),
            DsObjectPayload::Device(Mutex::new(DsDeviceState {
                coop_level: 1,
                speaker_config: DSSPEAKER_STEREO,
                primary_format: ParsedWaveFormat::stereo_48k_f32(),
                live_buffers: Arc::new(AtomicUsize::new(0)),
                initialized: true,
            })),
        ),
    );
    DS_OK
}

/// `dsound.dll!DirectSoundCaptureCreate` / `DirectSoundCaptureCreate8`.
///
/// # Safety
/// `pp_dsc` must be a valid writable pointer if non-null.
pub unsafe extern "win64" fn hle_direct_sound_capture_create(
    _guid: *const Guid,
    pp_dsc: *mut *mut c_void,
    p_unk_outer: *mut c_void,
) -> i32 {
    if !valid_mut_ptr(pp_dsc) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_dsc, ptr::null_mut());
    if !p_unk_outer.is_null() {
        return DSERR_INVALIDPARAM;
    }
    ptr::write_unaligned(
        pp_dsc,
        alloc_ds_obj(
            ds_capture_device_vtable(),
            DsObjectPayload::CaptureDevice(Mutex::new(DsCaptureDeviceState {
                live_buffers: Arc::new(AtomicUsize::new(0)),
                initialized: true,
            })),
        ),
    );
    DS_OK
}

/// `dsound.dll!GetDeviceID`.
///
/// # Safety
/// `src` and `dst` must be valid readable/writable GUID pointers if non-null.
pub unsafe extern "win64" fn hle_get_device_id(src: *const Guid, dst: *mut Guid) -> i32 {
    if !valid_ptr(src) || !valid_mut_ptr(dst) {
        return DSERR_INVALIDPARAM;
    }
    let g = ptr::read_unaligned(src);
    let resolved = if g == DSDEVID_DEFAULT_PLAYBACK || g == DSDEVID_DEFAULT_VOICE_PLAYBACK {
        AL_DEFAULT_PLAYBACK_GUID
    } else if g == DSDEVID_DEFAULT_CAPTURE || g == DSDEVID_DEFAULT_VOICE_CAPTURE {
        AL_DEFAULT_CAPTURE_GUID
    } else {
        g
    };
    ptr::write_unaligned(dst, resolved);
    DS_OK
}

fn to_wide_z(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

/// `dsound.dll!DirectSoundEnumerateW`.
///
/// # Safety
/// `cb` must be a valid Win64 callback pointer if non-null.
pub unsafe extern "win64" fn hle_direct_sound_enumerate_w(
    cb: Option<DsEnumCallbackW>,
    ctx: *mut c_void,
) -> i32 {
    let Some(func) = cb else {
        return DSERR_INVALIDPARAM;
    };
    let empty = [0u16];
    let primary = to_wide_z("Primary Sound Driver");
    if func(ptr::null_mut(), primary.as_ptr(), empty.as_ptr(), ctx) == 0 {
        return DS_OK;
    }
    let mut guid = AL_DEFAULT_PLAYBACK_GUID;
    let name = to_wide_z("AnotherLayer Default Playback");
    let module = to_wide_z("dsound.dll");
    let _ = func(&mut guid, name.as_ptr(), module.as_ptr(), ctx);
    DS_OK
}

/// `dsound.dll!DirectSoundEnumerateA`.
///
/// # Safety
/// `cb` must be a valid Win64 callback pointer if non-null.
pub unsafe extern "win64" fn hle_direct_sound_enumerate_a(
    cb: Option<DsEnumCallbackA>,
    ctx: *mut c_void,
) -> i32 {
    let Some(func) = cb else {
        return DSERR_INVALIDPARAM;
    };
    let empty = b"\0";
    let primary = b"Primary Sound Driver\0";
    if func(ptr::null_mut(), primary.as_ptr(), empty.as_ptr(), ctx) == 0 {
        return DS_OK;
    }
    let mut guid = AL_DEFAULT_PLAYBACK_GUID;
    let name = b"AnotherLayer Default Playback\0";
    let module = b"dsound.dll\0";
    let _ = func(&mut guid, name.as_ptr(), module.as_ptr(), ctx);
    DS_OK
}

/// `dsound.dll!DirectSoundCaptureEnumerateW`.
///
/// # Safety
/// `cb` must be a valid Win64 callback pointer if non-null.
pub unsafe extern "win64" fn hle_direct_sound_capture_enumerate_w(
    cb: Option<DsEnumCallbackW>,
    ctx: *mut c_void,
) -> i32 {
    let Some(func) = cb else {
        return DSERR_INVALIDPARAM;
    };
    let empty = [0u16];
    let primary = to_wide_z("Primary Sound Capture Driver");
    if func(ptr::null_mut(), primary.as_ptr(), empty.as_ptr(), ctx) == 0 {
        return DS_OK;
    }
    let mut guid = AL_DEFAULT_CAPTURE_GUID;
    let name = to_wide_z("AnotherLayer Default Capture");
    let module = to_wide_z("dsound.dll");
    let _ = func(&mut guid, name.as_ptr(), module.as_ptr(), ctx);
    DS_OK
}

/// `dsound.dll!DirectSoundCaptureEnumerateA`.
///
/// # Safety
/// `cb` must be a valid Win64 callback pointer if non-null.
pub unsafe extern "win64" fn hle_direct_sound_capture_enumerate_a(
    cb: Option<DsEnumCallbackA>,
    ctx: *mut c_void,
) -> i32 {
    let Some(func) = cb else {
        return DSERR_INVALIDPARAM;
    };
    let empty = b"\0";
    let primary = b"Primary Sound Capture Driver\0";
    if func(ptr::null_mut(), primary.as_ptr(), empty.as_ptr(), ctx) == 0 {
        return DS_OK;
    }
    let mut guid = AL_DEFAULT_CAPTURE_GUID;
    let name = b"AnotherLayer Default Capture\0";
    let module = b"dsound.dll\0";
    let _ = func(&mut guid, name.as_ptr(), module.as_ptr(), ctx);
    DS_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_wasapi::CaptureAudioSink;

    #[test]
    fn dsound_get_device_id_maps_defaults_and_passthrough() {
        let mut out = Guid::new(0, 0, 0, [0; 8]);
        unsafe {
            assert_eq!(
                hle_get_device_id(&DSDEVID_DEFAULT_PLAYBACK, &mut out),
                DS_OK
            );
            assert_eq!(out, AL_DEFAULT_PLAYBACK_GUID);
            assert_eq!(hle_get_device_id(&DSDEVID_DEFAULT_CAPTURE, &mut out), DS_OK);
            assert_eq!(out, AL_DEFAULT_CAPTURE_GUID);
            let custom = Guid::new(0x1122_3344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(hle_get_device_id(&custom, &mut out), DS_OK);
            assert_eq!(out, custom);
        }
    }

    #[test]
    fn dsound_create_buffer_lock_unlock_play_stop_no_leaks() {
        let before_live = live_com_object_count();
        unsafe {
            let mut ds: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_direct_sound_create(ptr::null(), &mut ds, ptr::null_mut()),
                DS_OK
            );
            assert!(!ds.is_null());

            assert_eq!(ds_set_cooperative_level(ds, ptr::null_mut(), 1), DS_OK);

            let mut caps = DsCaps {
                dw_size: std::mem::size_of::<DsCaps>() as u32,
                ..DsCaps::default()
            };
            assert_eq!(ds_get_caps(ds, &mut caps), DS_OK);
            assert_eq!(caps.dw_primary_buffers, 1);

            let wfmt = RawWaveFormatEx {
                w_format_tag: 1,
                n_channels: 2,
                n_samples_per_sec: 48_000,
                n_avg_bytes_per_sec: 48_000 * 4,
                n_block_align: 4,
                w_bits_per_sample: 16,
                cb_size: 0,
            };
            let desc = DsBufferDesc {
                dw_size: std::mem::size_of::<DsBufferDesc>() as u32,
                dw_flags: 0x0000_0080 | 0x0000_8000,
                dw_buffer_bytes: 16_384,
                dw_reserved: 0,
                lpwfx_format: (&wfmt as *const RawWaveFormatEx).cast::<c_void>(),
            };
            let mut buf: *mut c_void = ptr::null_mut();
            assert_eq!(
                ds_create_sound_buffer(ds, &desc, &mut buf, ptr::null_mut()),
                DS_OK
            );
            assert!(!buf.is_null());

            // Inject deterministic capture sink so tests stay headless and silent.
            let obj = as_ds_obj(buf).expect("valid buffer object");
            let DsObjectPayload::Buffer(mtx) = &obj.payload else {
                panic!("expected buffer");
            };
            let cap_sink = CaptureAudioSink::new(48_000);
            mtx.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sink = Some(Box::new(cap_sink));

            assert_eq!(dsb_play(buf, 0, 0, DSBPLAY_LOOPING), DS_OK);
            let mut status = 0u32;
            assert_eq!(dsb_get_status(buf, &mut status), DS_OK);
            assert_eq!(status, DSBSTATUS_PLAYING | DSBSTATUS_LOOPING);

            // Test wrap-around Lock + Unlock.
            let mut p1: *mut c_void = ptr::null_mut();
            let mut l1 = 0u32;
            let mut p2: *mut c_void = ptr::null_mut();
            let mut l2 = 0u32;
            assert_eq!(
                dsb_lock(buf, 16_000, 1_024, &mut p1, &mut l1, &mut p2, &mut l2, 0),
                DS_OK
            );
            assert_eq!(l1, 384);
            assert_eq!(l2, 640);
            assert!(!p1.is_null() && !p2.is_null());
            ptr::write_bytes(p1.cast::<u8>(), 0x10, l1 as usize);
            ptr::write_bytes(p2.cast::<u8>(), 0x10, l2 as usize);
            assert_eq!(dsb_unlock(buf, p1, l1, p2, l2), DS_OK);

            let mut play_pos = 0u32;
            let mut write_pos = 0u32;
            assert_eq!(
                dsb_get_current_position(buf, &mut play_pos, &mut write_pos),
                DS_OK
            );
            assert!(play_pos < 16_384 && write_pos < 16_384);

            assert_eq!(dsb_stop(buf), DS_OK);
            assert_eq!(dsb_get_status(buf, &mut status), DS_OK);
            assert_eq!(status, 0);

            assert_eq!(ds_release(buf), 0);
            assert_eq!(ds_release(ds), 0);
        }
        assert_eq!(live_com_object_count(), before_live);
    }
}
