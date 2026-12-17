//! Cross-platform `AudioSink` trait, deterministic `CaptureAudioSink`, and live
//! Windows `WASAPI` shared-mode 48 kHz stereo `f32` audio output (`ole32.dll` COM vtable FFI).
// Spec: https://learn.microsoft.com/en-us/windows/win32/coreaudio/wasapi

use std::collections::VecDeque;

/// Canonical output sample rate (48 kHz) matching `AudioMixerEngine`.
pub const WASAPI_SAMPLE_RATE_HZ: u32 = 48_000;
/// Stereo channel count (`Left`, `Right`).
pub const WASAPI_CHANNELS: usize = 2;

/// Cross-platform audio output sink interface driven by `AudioMixerEngine`.
pub trait AudioSink: Send {
    /// Configured output sample rate in Hz (48,000 Hz).
    fn sample_rate_hz(&self) -> u32;
    /// Output channel count (2 for interleaved stereo).
    fn channels(&self) -> usize;
    /// Writes interleaved stereo `f32` samples (`len % 2 == 0`) to the sink,
    /// returning the number of stereo frames accepted.
    fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String>;
    /// Total sink buffer underruns observed since creation.
    fn underrun_count(&self) -> u64;
    /// Total stereo frames accepted by the sink.
    fn frames_written(&self) -> u64;
    /// Active audio backend identifier (`"wasapi"`, `"alsa"` or `"capture_ring"`).
    fn backend_name(&self) -> &'static str {
        "capture_ring"
    }
}

/// Deterministic cross-platform ring sink used on Linux, headless CI, and unit tests.
#[derive(Debug, Clone)]
pub struct CaptureAudioSink {
    sample_rate_hz: u32,
    capacity_frames: usize,
    ring: VecDeque<f32>,
    frames_written: u64,
    underrun_count: u64,
    overrun_count: u64,
    peak_abs: f32,
}

impl CaptureAudioSink {
    /// Creates a bounded 48 kHz stereo `CaptureAudioSink` holding `capacity_frames` stereo frames.
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        let cap = capacity_frames.max(1);
        Self {
            sample_rate_hz: WASAPI_SAMPLE_RATE_HZ,
            capacity_frames: cap,
            ring: VecDeque::with_capacity(cap * WASAPI_CHANNELS),
            frames_written: 0,
            underrun_count: 0,
            overrun_count: 0,
            peak_abs: 0.0,
        }
    }

    /// Number of stereo frames currently buffered in the capture ring.
    #[must_use]
    pub fn available_frames(&self) -> usize {
        self.ring.len() / WASAPI_CHANNELS
    }

    /// Peak absolute sample amplitude seen across all accepted frames.
    #[must_use]
    pub fn peak_abs(&self) -> f32 {
        self.peak_abs
    }

    /// Total write overruns observed when writes exceeded `capacity_frames`.
    #[must_use]
    pub fn overrun_count(&self) -> u64 {
        self.overrun_count
    }

    /// Computes `(rms_left, rms_right)` across the currently buffered stereo frames.
    #[must_use]
    pub fn buffered_rms(&self) -> (f32, f32) {
        let frames = self.available_frames();
        if frames == 0 {
            return (0.0, 0.0);
        }
        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        for i in 0..frames {
            let l = f64::from(self.ring[i * 2]);
            let r = f64::from(self.ring[i * 2 + 1]);
            sum_l += l * l;
            sum_r += r * r;
        }
        let n = frames as f64;
        ((sum_l / n).sqrt() as f32, (sum_r / n).sqrt() as f32)
    }

    /// Drains up to `max_frames` interleaved stereo samples from the capture ring,
    /// recording an underrun if fewer than `max_frames` are available.
    pub fn drain_frames(&mut self, max_frames: usize) -> Vec<f32> {
        let avail = self.available_frames();
        let to_read = max_frames.min(avail);
        if to_read < max_frames {
            self.underrun_count = self.underrun_count.saturating_add(1);
        }
        let mut out = Vec::with_capacity(to_read * WASAPI_CHANNELS);
        for _ in 0..(to_read * WASAPI_CHANNELS) {
            if let Some(s) = self.ring.pop_front() {
                out.push(s);
            }
        }
        out
    }

    /// Explicitly clears all buffered frames without counting an underrun.
    pub fn clear(&mut self) {
        self.ring.clear();
    }
}

impl AudioSink for CaptureAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn channels(&self) -> usize {
        WASAPI_CHANNELS
    }

    fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String> {
        if samples.len() % WASAPI_CHANNELS != 0 {
            return Err(format!(
                "stereo sample slice length {} must be even",
                samples.len()
            ));
        }
        let requested_frames = samples.len() / WASAPI_CHANNELS;
        if requested_frames == 0 {
            return Ok(0);
        }
        let free_frames = self.capacity_frames.saturating_sub(self.available_frames());
        let to_write = requested_frames.min(free_frames);
        if to_write < requested_frames {
            self.overrun_count = self.overrun_count.saturating_add(1);
        }
        for frame in 0..to_write {
            let l = sanitize_and_clamp(samples[frame * 2]);
            let r = sanitize_and_clamp(samples[frame * 2 + 1]);
            self.peak_abs = self.peak_abs.max(l.abs()).max(r.abs());
            self.ring.push_back(l);
            self.ring.push_back(r);
        }
        self.frames_written = self.frames_written.saturating_add(to_write as u64);
        Ok(to_write)
    }

    fn underrun_count(&self) -> u64 {
        self.underrun_count
    }

    fn frames_written(&self) -> u64 {
        self.frames_written
    }
}

#[inline]
fn sanitize_and_clamp(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Opens the default live OS audio sink when available, gracefully falling back to
/// [`CaptureAudioSink`] on headless CI machines with no audio output endpoint.
#[must_use]
pub fn open_default_audio_sink() -> Box<dyn AudioSink> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        if let Ok(sink) = WasapiAudioSink::try_open_default() {
            return Box::new(sink);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(sink) = crate::audio_alsa::AlsaAudioSink::try_open_default() {
            return Box::new(sink);
        }
    }
    Box::new(CaptureAudioSink::new(4096))
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win32_wasapi {
    use super::{sanitize_and_clamp, AudioSink, WASAPI_CHANNELS, WASAPI_SAMPLE_RATE_HZ};
    use std::ffi::c_void;
    use std::ptr;

    type Hresult = i32;

    const S_OK: Hresult = 0;
    const S_FALSE: Hresult = 1;
    const RPC_E_CHANGED_MODE: Hresult = 0x8001_0106u32 as i32;
    const COINIT_MULTITHREADED: u32 = 0x0;
    const CLSCTX_ALL: u32 = 23;
    const E_RENDER: u32 = 0;
    const E_CONSOLE: u32 = 0;
    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
    const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
    const AUDCLNT_E_BUFFER_ERROR: Hresult = 0x8889_0018u32 as i32;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const SPEAKER_FRONT_LEFT_RIGHT: u32 = 0x0000_0003;
    const HNS_PER_100MS: i64 = 1_000_000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid {
        data1: 0xBCDE_0395,
        data2: 0xE52F,
        data3: 0x467C,
        data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    };
    const IID_IMMDEVICE_ENUMERATOR: Guid = Guid {
        data1: 0xA956_64D2,
        data2: 0x9614,
        data3: 0x4F35,
        data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    };
    const IID_IAUDIO_CLIENT: Guid = Guid {
        data1: 0x1CB9_AD4C,
        data2: 0xDBFA,
        data3: 0x4C32,
        data4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    };
    const IID_IAUDIO_RENDER_CLIENT: Guid = Guid {
        data1: 0xF294_ACFC,
        data2: 0x3146,
        data3: 0x4483,
        data4: [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    };
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid {
        data1: 0x0000_0003,
        data2: 0x0000,
        data3: 0x0010,
        data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    };

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatExtensible {
        format: WaveFormatEx,
        w_valid_bits_per_sample: u16,
        dw_channel_mask: u32,
        sub_format: Guid,
    }

    #[repr(C)]
    struct ComObj {
        vtbl: *const *const c_void,
    }

    #[inline]
    unsafe fn vtbl_slot<T: Copy>(obj: *mut ComObj, index: usize) -> T {
        let slot_ptr = (*obj).vtbl.add(index);
        std::ptr::read(slot_ptr.cast::<T>())
    }

    #[inline]
    unsafe fn com_release(obj: *mut ComObj) {
        if !obj.is_null() {
            type FnRelease = unsafe extern "system" fn(*mut ComObj) -> u32;
            let f: FnRelease = vtbl_slot(obj, 2);
            let _ = f(obj);
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    type FnCoInitializeEx = unsafe extern "system" fn(*mut c_void, u32) -> Hresult;
    type FnCoUninitialize = unsafe extern "system" fn();
    type FnCoCreateInstance = unsafe extern "system" fn(
        *const Guid,
        *mut c_void,
        u32,
        *const Guid,
        *mut *mut ComObj,
    ) -> Hresult;

    /// Live Windows `WASAPI` shared-mode 48 kHz stereo `f32` audio output sink via
    /// pure-Rust COM vtable FFI against `ole32.dll`.
    pub struct WasapiAudioSink {
        ole32: *mut c_void,
        co_uninitialize: FnCoUninitialize,
        should_uninit_com: bool,
        enumerator: *mut ComObj,
        device: *mut ComObj,
        audio_client: *mut ComObj,
        render_client: *mut ComObj,
        buffer_frames: u32,
        started: bool,
        frames_written: u64,
        underrun_count: u64,
    }

    unsafe impl Send for WasapiAudioSink {}

    impl WasapiAudioSink {
        /// Attempts to open and start the default Windows audio playback device in
        /// shared-mode 48 kHz stereo IEEE `f32`.
        ///
        /// Returns an informative `Err` on headless machines with no audio device.
        pub fn try_open_default() -> Result<Self, String> {
            let ole32_wide: Vec<u16> = "ole32.dll\0".encode_utf16().collect();
            let ole32 = unsafe { LoadLibraryW(ole32_wide.as_ptr()) };
            if ole32.is_null() {
                return Err("LoadLibraryW(ole32.dll) failed".to_owned());
            }

            let f_init = unsafe { GetProcAddress(ole32, c"CoInitializeEx".as_ptr().cast()) };
            let f_uninit = unsafe { GetProcAddress(ole32, c"CoUninitialize".as_ptr().cast()) };
            let f_create = unsafe { GetProcAddress(ole32, c"CoCreateInstance".as_ptr().cast()) };
            if f_init.is_null() || f_uninit.is_null() || f_create.is_null() {
                unsafe { FreeLibrary(ole32) };
                return Err("ole32.dll missing COM entrypoints".to_owned());
            }

            let co_initialize_ex: FnCoInitializeEx = unsafe { std::mem::transmute(f_init) };
            let co_uninitialize: FnCoUninitialize = unsafe { std::mem::transmute(f_uninit) };
            let co_create_instance: FnCoCreateInstance = unsafe { std::mem::transmute(f_create) };

            let hr_init = unsafe { co_initialize_ex(ptr::null_mut(), COINIT_MULTITHREADED) };
            let should_uninit_com = if hr_init == S_OK || hr_init == S_FALSE {
                true
            } else if hr_init == RPC_E_CHANGED_MODE {
                false
            } else {
                unsafe { FreeLibrary(ole32) };
                return Err(format!("CoInitializeEx failed: 0x{hr_init:08x}"));
            };

            let mut sink = Self {
                ole32,
                co_uninitialize,
                should_uninit_com,
                enumerator: ptr::null_mut(),
                device: ptr::null_mut(),
                audio_client: ptr::null_mut(),
                render_client: ptr::null_mut(),
                buffer_frames: 0,
                started: false,
                frames_written: 0,
                underrun_count: 0,
            };

            let hr_enum = unsafe {
                co_create_instance(
                    &CLSID_MMDEVICE_ENUMERATOR,
                    ptr::null_mut(),
                    CLSCTX_ALL,
                    &IID_IMMDEVICE_ENUMERATOR,
                    &mut sink.enumerator,
                )
            };
            if hr_enum < 0 || sink.enumerator.is_null() {
                return Err(format!(
                    "CoCreateInstance(MMDeviceEnumerator) failed: 0x{hr_enum:08x}"
                ));
            }

            type FnGetDefaultAudioEndpoint =
                unsafe extern "system" fn(*mut ComObj, u32, u32, *mut *mut ComObj) -> Hresult;
            let get_default: FnGetDefaultAudioEndpoint = unsafe { vtbl_slot(sink.enumerator, 4) };
            let hr_dev =
                unsafe { get_default(sink.enumerator, E_RENDER, E_CONSOLE, &mut sink.device) };
            if hr_dev < 0 || sink.device.is_null() {
                return Err(format!(
                    "IMMDeviceEnumerator::GetDefaultAudioEndpoint failed: 0x{hr_dev:08x}"
                ));
            }

            type FnActivate = unsafe extern "system" fn(
                *mut ComObj,
                *const Guid,
                u32,
                *mut c_void,
                *mut *mut ComObj,
            ) -> Hresult;
            let activate: FnActivate = unsafe { vtbl_slot(sink.device, 3) };
            let hr_client = unsafe {
                activate(
                    sink.device,
                    &IID_IAUDIO_CLIENT,
                    CLSCTX_ALL,
                    ptr::null_mut(),
                    &mut sink.audio_client,
                )
            };
            if hr_client < 0 || sink.audio_client.is_null() {
                return Err(format!(
                    "IMMDevice::Activate(IAudioClient) failed: 0x{hr_client:08x}"
                ));
            }

            let format = WaveFormatExtensible {
                format: WaveFormatEx {
                    w_format_tag: WAVE_FORMAT_EXTENSIBLE,
                    n_channels: WASAPI_CHANNELS as u16,
                    n_samples_per_sec: WASAPI_SAMPLE_RATE_HZ,
                    n_avg_bytes_per_sec: WASAPI_SAMPLE_RATE_HZ * (WASAPI_CHANNELS as u32) * 4,
                    n_block_align: (WASAPI_CHANNELS as u16) * 4,
                    w_bits_per_sample: 32,
                    cb_size: 22,
                },
                w_valid_bits_per_sample: 32,
                dw_channel_mask: SPEAKER_FRONT_LEFT_RIGHT,
                sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };

            type FnInitialize = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                u32,
                i64,
                i64,
                *const WaveFormatExtensible,
                *const Guid,
            ) -> Hresult;
            let initialize: FnInitialize = unsafe { vtbl_slot(sink.audio_client, 3) };
            let hr_ac_init = unsafe {
                initialize(
                    sink.audio_client,
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                    HNS_PER_100MS,
                    0,
                    &format,
                    ptr::null(),
                )
            };
            if hr_ac_init < 0 {
                return Err(format!(
                    "IAudioClient::Initialize(48kHz stereo f32) failed: 0x{hr_ac_init:08x}"
                ));
            }

            type FnGetBufferSize = unsafe extern "system" fn(*mut ComObj, *mut u32) -> Hresult;
            let get_buf_size: FnGetBufferSize = unsafe { vtbl_slot(sink.audio_client, 4) };
            let hr_buf = unsafe { get_buf_size(sink.audio_client, &mut sink.buffer_frames) };
            if hr_buf < 0 || sink.buffer_frames == 0 {
                return Err(format!(
                    "IAudioClient::GetBufferSize failed: 0x{hr_buf:08x}"
                ));
            }

            type FnGetService =
                unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
            let get_service: FnGetService = unsafe { vtbl_slot(sink.audio_client, 14) };
            let hr_svc = unsafe {
                get_service(
                    sink.audio_client,
                    &IID_IAUDIO_RENDER_CLIENT,
                    &mut sink.render_client,
                )
            };
            if hr_svc < 0 || sink.render_client.is_null() {
                return Err(format!(
                    "IAudioClient::GetService(IAudioRenderClient) failed: 0x{hr_svc:08x}"
                ));
            }

            type FnStart = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            let start: FnStart = unsafe { vtbl_slot(sink.audio_client, 10) };
            let hr_start = unsafe { start(sink.audio_client) };
            if hr_start < 0 {
                return Err(format!("IAudioClient::Start failed: 0x{hr_start:08x}"));
            }
            sink.started = true;
            Ok(sink)
        }

        /// Total WASAPI shared-mode ring buffer capacity in stereo frames.
        #[must_use]
        pub fn buffer_frames(&self) -> u32 {
            self.buffer_frames
        }
    }

    impl AudioSink for WasapiAudioSink {
        fn sample_rate_hz(&self) -> u32 {
            WASAPI_SAMPLE_RATE_HZ
        }

        fn channels(&self) -> usize {
            WASAPI_CHANNELS
        }

        fn backend_name(&self) -> &'static str {
            "wasapi"
        }

        fn write_stereo_f32(&mut self, samples: &[f32]) -> Result<usize, String> {
            if samples.len() % WASAPI_CHANNELS != 0 {
                return Err(format!(
                    "stereo sample slice length {} must be even",
                    samples.len()
                ));
            }
            let requested_frames = samples.len() / WASAPI_CHANNELS;
            if requested_frames == 0 {
                return Ok(0);
            }

            type FnGetCurrentPadding = unsafe extern "system" fn(*mut ComObj, *mut u32) -> Hresult;
            let get_padding: FnGetCurrentPadding = unsafe { vtbl_slot(self.audio_client, 6) };
            let mut padding_frames: u32 = 0;
            let hr_pad = unsafe { get_padding(self.audio_client, &mut padding_frames) };
            if hr_pad < 0 {
                return Err(format!(
                    "IAudioClient::GetCurrentPadding failed: 0x{hr_pad:08x}"
                ));
            }

            if self.frames_written > 0 && padding_frames == 0 {
                self.underrun_count = self.underrun_count.saturating_add(1);
            }

            let avail_frames = self.buffer_frames.saturating_sub(padding_frames) as usize;
            let to_write = requested_frames.min(avail_frames);
            if to_write == 0 {
                return Ok(0);
            }

            type FnGetBuffer = unsafe extern "system" fn(*mut ComObj, u32, *mut *mut u8) -> Hresult;
            type FnReleaseBuffer = unsafe extern "system" fn(*mut ComObj, u32, u32) -> Hresult;
            let get_buffer: FnGetBuffer = unsafe { vtbl_slot(self.render_client, 3) };
            let release_buffer: FnReleaseBuffer = unsafe { vtbl_slot(self.render_client, 4) };

            let mut dst_ptr: *mut u8 = ptr::null_mut();
            let hr_gb = unsafe { get_buffer(self.render_client, to_write as u32, &mut dst_ptr) };
            if hr_gb < 0 || dst_ptr.is_null() {
                if hr_gb == AUDCLNT_E_BUFFER_ERROR {
                    self.underrun_count = self.underrun_count.saturating_add(1);
                }
                return Err(format!(
                    "IAudioRenderClient::GetBuffer failed: 0x{hr_gb:08x}"
                ));
            }

            let dst_f32 = unsafe {
                std::slice::from_raw_parts_mut(dst_ptr.cast::<f32>(), to_write * WASAPI_CHANNELS)
            };
            for (dst, &src) in dst_f32
                .iter_mut()
                .zip(&samples[..to_write * WASAPI_CHANNELS])
            {
                *dst = sanitize_and_clamp(src);
            }

            let hr_rb = unsafe { release_buffer(self.render_client, to_write as u32, 0) };
            if hr_rb < 0 {
                return Err(format!(
                    "IAudioRenderClient::ReleaseBuffer failed: 0x{hr_rb:08x}"
                ));
            }

            self.frames_written = self.frames_written.saturating_add(to_write as u64);
            Ok(to_write)
        }

        fn underrun_count(&self) -> u64 {
            self.underrun_count
        }

        fn frames_written(&self) -> u64 {
            self.frames_written
        }
    }

    impl Drop for WasapiAudioSink {
        fn drop(&mut self) {
            unsafe {
                if self.started && !self.audio_client.is_null() {
                    type FnStop = unsafe extern "system" fn(*mut ComObj) -> Hresult;
                    let stop: FnStop = vtbl_slot(self.audio_client, 11);
                    let _ = stop(self.audio_client);
                }
                com_release(self.render_client);
                com_release(self.audio_client);
                com_release(self.device);
                com_release(self.enumerator);
                if self.should_uninit_com {
                    (self.co_uninitialize)();
                }
                if !self.ole32.is_null() {
                    let _ = FreeLibrary(self.ole32);
                }
            }
        }
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub use win32_wasapi::WasapiAudioSink;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sink_accepts_silence_with_or_without_a_device() {
        let mut sink = open_default_audio_sink();
        assert_eq!((sink.sample_rate_hz(), sink.channels()), (48_000, 2));
        assert!(sink.write_stereo_f32(&[0.0; 960]).is_ok());
    }

    #[test]
    fn capture_audio_sink_tracks_frames_rms_overruns_and_underruns() {
        let mut sink = CaptureAudioSink::new(8);
        assert_eq!(sink.sample_rate_hz(), 48_000);
        assert_eq!(sink.channels(), 2);

        let samples = vec![0.5f32, -0.5, f32::NAN, 2.5, 0.25, -0.25, -0.25, 0.25];
        let written = sink.write_stereo_f32(&samples).expect("write 4 frames");
        assert_eq!(written, 4);
        assert_eq!(sink.frames_written(), 4);
        assert_eq!(sink.available_frames(), 4);
        assert!((sink.peak_abs() - 1.0).abs() < 1e-6);

        let (rms_l, rms_r) = sink.buffered_rms();
        assert!(rms_l > 0.2 && rms_r > 0.5);

        let drained = sink.drain_frames(4);
        assert_eq!(drained.len(), 8);
        assert_eq!(drained[2], 0.0); // NaN sanitized
        assert_eq!(drained[3], 1.0); // >1.0 clamped
        assert_eq!(sink.underrun_count(), 0);

        // Draining empty sink increments underrun_count cleanly.
        let empty = sink.drain_frames(2);
        assert!(empty.is_empty());
        assert_eq!(sink.underrun_count(), 1);
    }

    #[test]
    fn open_default_audio_sink_is_safe_with_or_without_audio_endpoint() {
        let mut sink = open_default_audio_sink();
        assert_eq!(sink.sample_rate_hz(), 48_000);
        assert_eq!(sink.channels(), 2);

        // Write 480 frames (10 ms) of quiet 48 kHz stereo sine (0.01 amplitude) cleanly.
        let frames = 480usize;
        let mut pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = 0.01 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin();
            pcm.push(s);
            pcm.push(s);
        }
        let written = sink.write_stereo_f32(&pcm).expect("write 10ms stereo");
        assert!(written > 0);
        assert_eq!(sink.frames_written(), written as u64);
    }
}
