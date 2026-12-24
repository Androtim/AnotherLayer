//! Safe video playback lifecycle state machine (`Bink2Scarlett.dll`).
//!
//! Models standard Bink2 video playback, frame buffer registration, async worker
//! thread management, seek/keyframe queries, and audio volume/loop controls without
//! requiring external codec binaries.
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/

use al_core::{
    sha256_hex, AlError, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};

const BINK_DLL: &str = "Bink2Scarlett.dll";
/// Maximum supported video width or height in pixels (8K class).
pub const MAX_VIDEO_DIM: u32 = 8_192;
/// Maximum decoded RGBA8 frame size in bytes (160 MiB; covers 8K 7680x4320x4).
pub const MAX_VIDEO_RGBA_BYTES: usize = 160 * 1024 * 1024;
/// Maximum simultaneous open Bink video sessions.
pub const MAX_BINK_SESSIONS: usize = 128;
/// Maximum decoded frames buffered per session PTS queue.
pub const MAX_QUEUED_VIDEO_FRAMES: usize = 64;
/// Maximum active async worker threads tracked by [`VideoBridgeRuntime`].
const MAX_BINK_ASYNC_THREADS: usize = 16;
/// Maximum stored session label length in bytes.
const MAX_BINK_LABEL_BYTES: usize = 256;

fn truncate_label(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

/// Opaque handle to an open Bink video playback session (`HBINK`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BinkHandle(pub u64);

/// Platform capability summary returned by `BinkGetPlatformInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinkPlatformInfo {
    pub worker_thread_count: u32,
    pub max_async_threads: u32,
    pub simd_avx2: bool,
    pub gpu_upload_supported: bool,
}

/// Planar YUVA frame buffer layout returned by `BinkGetFrameBuffersInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinkFrameBuffersInfo {
    pub width: u32,
    pub height: u32,
    pub y_plane_bytes: u64,
    pub cr_plane_bytes: u64,
    pub cb_plane_bytes: u64,
    pub a_plane_bytes: u64,
    pub total_bytes: u64,
    pub frame_buffer_count: u32,
}

/// Options for opening a video stream (`BinkOpen` / `BinkOpenWithOptions`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinkOpenOptions {
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub total_frames: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub has_alpha: bool,
    pub flags: u64,
}

impl Default for BinkOpenOptions {
    fn default() -> Self {
        Self {
            label: "stream".to_owned(),
            width: 1920,
            height: 1080,
            total_frames: 120,
            fps_num: 30,
            fps_den: 1,
            has_alpha: false,
            flags: 0,
        }
    }
}

/// Public snapshot of an active Bink playback session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinkSessionSnapshot {
    pub handle: BinkHandle,
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub current_frame: u32,
    pub total_frames: u32,
    pub paused: bool,
    pub will_loop: bool,
    pub volume: i32,
    pub async_in_flight: bool,
    pub registered_frame_buffers: bool,
}

/// Semi-planar 4:2:0 `NV12` frame (full-resolution Y plane + interleaved 2x2 UV plane).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nv12Frame {
    pub width: u32,
    pub height: u32,
    pub y_stride: usize,
    pub uv_stride: usize,
    pub pts_us: u64,
    pub y_plane: Vec<u8>,
    pub uv_plane: Vec<u8>,
}

/// Planar 4:2:0 `YUV420p` frame (separate Y, U/Cb, and V/Cr planes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Yuv420pFrame {
    pub width: u32,
    pub height: u32,
    pub y_stride: usize,
    pub u_stride: usize,
    pub v_stride: usize,
    pub pts_us: u64,
    pub y_plane: Vec<u8>,
    pub u_plane: Vec<u8>,
    pub v_plane: Vec<u8>,
}

/// Decoded `RGBA8` video frame with presentation timestamp and deterministic SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRgba8Frame {
    pub width: u32,
    pub height: u32,
    pub pts_us: u64,
    pub rgba8: Vec<u8>,
    pub sha256_hex: String,
}

/// Converts a single studio-range BT.709 `(Y, Cb/U, Cr/V)` sample into `[R, G, B, 255]`
/// using exact 16-bit fixed-point arithmetic and strict `[0, 255]` clamping.
#[must_use]
#[inline]
pub fn bt709_studio_yuv_to_rgba8(y: u8, u: u8, v: u8) -> [u8; 4] {
    let c = i32::from(y) - 16;
    let d = i32::from(u) - 128;
    let e = i32::from(v) - 128;

    // 16-bit fixed-point studio BT.709 coefficients:
    // 255/219 * 65536 = 76309, 1.792741 * 65536 = 117489,
    // 0.213249 * 65536 = 13975, 0.532909 * 65536 = 34925, 2.112402 * 65536 = 138438
    let y_term = 76_309 * c + 32_768;
    let r = ((y_term + 117_489 * e) >> 16).clamp(0, 255) as u8;
    let g = ((y_term - 13_975 * d - 34_925 * e) >> 16).clamp(0, 255) as u8;
    let b = ((y_term + 138_438 * d) >> 16).clamp(0, 255) as u8;
    [r, g, b, 255]
}

fn validate_420_dimensions(width: u32, height: u32) -> Result<(usize, usize, usize), AlError> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            format!("4:2:0 frame dimensions {width}x{height} must be non-zero and even"),
        ));
    }
    if width > MAX_VIDEO_DIM || height > MAX_VIDEO_DIM {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            format!("4:2:0 frame dimensions {width}x{height} exceed max {MAX_VIDEO_DIM}"),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let rgba_len = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "RGBA8 frame size overflow"))?;
    if rgba_len > MAX_VIDEO_RGBA_BYTES {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            format!("RGBA8 frame size {rgba_len} B exceeds max {MAX_VIDEO_RGBA_BYTES} B"),
        ));
    }
    Ok((w, h, rgba_len))
}

/// Decodes a studio-range BT.709 `NV12` frame into tightly packed `RGBA8` (`width * height * 4`).
pub fn decode_nv12_bt709_to_rgba8(frame: &Nv12Frame) -> Result<DecodedRgba8Frame, AlError> {
    let (w, h, rgba_len) = validate_420_dimensions(frame.width, frame.height)?;
    if frame.y_stride < w || frame.uv_stride < w {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            format!(
                "NV12 stride too small for width {w}: y_stride={}, uv_stride={}",
                frame.y_stride, frame.uv_stride
            ),
        ));
    }
    let min_y_len = frame
        .y_stride
        .checked_mul(h)
        .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "NV12 Y stride overflow"))?;
    let min_uv_len = frame
        .uv_stride
        .checked_mul(h / 2)
        .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "NV12 UV stride overflow"))?;
    if frame.y_plane.len() < min_y_len || frame.uv_plane.len() < min_uv_len {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            "NV12 plane buffer shorter than required stride * height",
        ));
    }

    let mut rgba8 = vec![0u8; rgba_len];
    for row in 0..h {
        let y_row = &frame.y_plane[row * frame.y_stride..row * frame.y_stride + w];
        let uv_row_off = (row / 2) * frame.uv_stride;
        let uv_row = &frame.uv_plane[uv_row_off..uv_row_off + w];
        let dst_row = &mut rgba8[row * w * 4..(row + 1) * w * 4];
        for (col, &y_val) in y_row.iter().enumerate().take(w) {
            let uv_idx = col & !1;
            let px = bt709_studio_yuv_to_rgba8(y_val, uv_row[uv_idx], uv_row[uv_idx + 1]);
            let out_off = col * 4;
            dst_row[out_off..out_off + 4].copy_from_slice(&px);
        }
    }

    let digest = sha256_hex(&rgba8);
    Ok(DecodedRgba8Frame {
        width: frame.width,
        height: frame.height,
        pts_us: frame.pts_us,
        rgba8,
        sha256_hex: digest,
    })
}

/// Decodes a studio-range BT.709 `YUV420p` frame into tightly packed `RGBA8`.
pub fn decode_yuv420p_bt709_to_rgba8(frame: &Yuv420pFrame) -> Result<DecodedRgba8Frame, AlError> {
    let (w, h, rgba_len) = validate_420_dimensions(frame.width, frame.height)?;
    let cw = w / 2;
    let ch = h / 2;
    if frame.y_stride < w || frame.u_stride < cw || frame.v_stride < cw {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            "YUV420p stride smaller than active plane width",
        ));
    }
    let min_y_len = frame
        .y_stride
        .checked_mul(h)
        .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "YUV420p Y stride overflow"))?;
    let min_u_len = frame
        .u_stride
        .checked_mul(ch)
        .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "YUV420p U stride overflow"))?;
    let min_v_len = frame
        .v_stride
        .checked_mul(ch)
        .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "YUV420p V stride overflow"))?;
    if frame.y_plane.len() < min_y_len
        || frame.u_plane.len() < min_u_len
        || frame.v_plane.len() < min_v_len
    {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            "YUV420p plane buffer shorter than required stride * height",
        ));
    }

    let mut rgba8 = vec![0u8; rgba_len];
    for row in 0..h {
        let y_row = &frame.y_plane[row * frame.y_stride..row * frame.y_stride + w];
        let u_row = &frame.u_plane[(row / 2) * frame.u_stride..(row / 2) * frame.u_stride + cw];
        let v_row = &frame.v_plane[(row / 2) * frame.v_stride..(row / 2) * frame.v_stride + cw];
        let dst_row = &mut rgba8[row * w * 4..(row + 1) * w * 4];
        for (col, &y_val) in y_row.iter().enumerate().take(w) {
            let chroma_col = col / 2;
            let px = bt709_studio_yuv_to_rgba8(y_val, u_row[chroma_col], v_row[chroma_col]);
            let out_off = col * 4;
            dst_row[out_off..out_off + 4].copy_from_slice(&px);
        }
    }

    let digest = sha256_hex(&rgba8);
    Ok(DecodedRgba8Frame {
        width: frame.width,
        height: frame.height,
        pts_us: frame.pts_us,
        rgba8,
        sha256_hex: digest,
    })
}

/// Encodes tightly packed `RGBA8` pixels into studio-range BT.709 `NV12` (2x2 box-averaged chroma).
pub fn encode_rgba8_to_nv12_bt709(
    rgba8: &[u8],
    width: u32,
    height: u32,
    pts_us: u64,
) -> Result<Nv12Frame, AlError> {
    let (w, h, expected_rgba_len) = validate_420_dimensions(width, height)?;
    if rgba8.len() != expected_rgba_len {
        return Err(AlError::invalid_input(
            "hle::video_bridge",
            format!(
                "RGBA8 buffer length {} does not match {}x{}x4",
                rgba8.len(),
                w,
                h
            ),
        ));
    }

    let mut y_plane = vec![16u8; w * h];
    let mut uv_plane = vec![128u8; w * (h / 2)];

    for row in 0..h {
        for col in 0..w {
            let off = (row * w + col) * 4;
            let r = f64::from(rgba8[off]);
            let g = f64::from(rgba8[off + 1]);
            let b = f64::from(rgba8[off + 2]);
            let y_f = 16.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * (219.0 / 255.0);
            y_plane[row * w + col] = y_f.round().clamp(16.0, 235.0) as u8;
        }
    }

    for by in 0..(h / 2) {
        for bx in 0..(w / 2) {
            let mut sum_r = 0.0f64;
            let mut sum_g = 0.0f64;
            let mut sum_b = 0.0f64;
            for dy in 0..2 {
                for dx in 0..2 {
                    let off = ((by * 2 + dy) * w + (bx * 2 + dx)) * 4;
                    sum_r += f64::from(rgba8[off]);
                    sum_g += f64::from(rgba8[off + 1]);
                    sum_b += f64::from(rgba8[off + 2]);
                }
            }
            let r = sum_r * 0.25;
            let g = sum_g * 0.25;
            let b = sum_b * 0.25;
            let y_norm = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let cb = 128.0 + ((b - y_norm) / 1.8556) * (224.0 / 255.0);
            let cr = 128.0 + ((r - y_norm) / 1.5748) * (224.0 / 255.0);
            let uv_off = by * w + bx * 2;
            uv_plane[uv_off] = cb.round().clamp(16.0, 240.0) as u8;
            uv_plane[uv_off + 1] = cr.round().clamp(16.0, 240.0) as u8;
        }
    }

    Ok(Nv12Frame {
        width,
        height,
        y_stride: w,
        uv_stride: w,
        pts_us,
        y_plane,
        uv_plane,
    })
}

#[derive(Debug, Clone)]
struct BinkSessionState {
    label: String,
    width: u32,
    height: u32,
    current_frame: u32,
    total_frames: u32,
    has_alpha: bool,
    paused: bool,
    will_loop: bool,
    volume: i32,
    async_in_flight: bool,
    registered_frame_buffers: bool,
    pts_queue: VecDeque<DecodedRgba8Frame>,
}

/// Stateful `Bink2Scarlett.dll` video playback bridge.
#[derive(Debug)]
pub struct VideoBridgeRuntime {
    next_id: u64,
    custom_allocator_set: bool,
    os_file_callbacks_set: bool,
    sound_system_set: bool,
    async_threads_active: Vec<u32>,
    sessions: BTreeMap<BinkHandle, BinkSessionState>,
}

impl Default for VideoBridgeRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoBridgeRuntime {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            custom_allocator_set: false,
            os_file_callbacks_set: false,
            sound_system_set: false,
            async_threads_active: Vec::new(),
            sessions: BTreeMap::new(),
        }
    }

    pub fn set_memory(&mut self, recorder: &FlightRecorder) {
        self.custom_allocator_set = true;
        recorder.record_hle_call(BINK_DLL, "BinkSetMemory", HleCallDisposition::Handled);
    }

    pub fn set_os_file_callbacks(&mut self, recorder: &FlightRecorder) {
        self.os_file_callbacks_set = true;
        recorder.record_hle_call(
            BINK_DLL,
            "BinkSetOSFileCallbacks",
            HleCallDisposition::Handled,
        );
    }

    pub fn set_sound_system(&mut self, recorder: &FlightRecorder) {
        self.sound_system_set = true;
        recorder.record_hle_call(BINK_DLL, "BinkSetSoundSystem", HleCallDisposition::Handled);
    }

    #[must_use]
    pub fn get_platform_info(&self, recorder: &FlightRecorder) -> BinkPlatformInfo {
        recorder.record_hle_call(BINK_DLL, "BinkGetPlatformInfo", HleCallDisposition::Handled);
        BinkPlatformInfo {
            worker_thread_count: self.async_threads_active.len() as u32,
            max_async_threads: 4,
            simd_avx2: true,
            gpu_upload_supported: true,
        }
    }

    pub fn start_async_thread(&mut self, thread_index: u32, recorder: &FlightRecorder) -> bool {
        if !self.async_threads_active.contains(&thread_index) {
            if self.async_threads_active.len() >= MAX_BINK_ASYNC_THREADS {
                recorder.record_hle_call(
                    BINK_DLL,
                    "BinkStartAsyncThread",
                    HleCallDisposition::Handled,
                );
                return false;
            }
            self.async_threads_active.push(thread_index);
        }
        recorder.record_hle_call(
            BINK_DLL,
            "BinkStartAsyncThread",
            HleCallDisposition::Handled,
        );
        true
    }

    pub fn request_stop_async_threads_multi(&mut self, recorder: &FlightRecorder) {
        recorder.record_hle_call(
            BINK_DLL,
            "BinkRequestStopAsyncThreadsMulti",
            HleCallDisposition::Handled,
        );
    }

    pub fn wait_stop_async_threads_multi(&mut self, recorder: &FlightRecorder) {
        self.async_threads_active.clear();
        recorder.record_hle_call(
            BINK_DLL,
            "BinkWaitStopAsyncThreadsMulti",
            HleCallDisposition::Handled,
        );
    }

    pub fn open_with_options(
        &mut self,
        opts: BinkOpenOptions,
        recorder: &FlightRecorder,
    ) -> Result<BinkHandle, AlError> {
        if opts.width == 0 || opts.height == 0 || opts.total_frames == 0 {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                "BinkOpen requires non-zero dimensions and total_frames",
            ));
        }
        if opts.width > MAX_VIDEO_DIM || opts.height > MAX_VIDEO_DIM {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!(
                    "BinkOpen dimensions {}x{} exceed max {MAX_VIDEO_DIM}",
                    opts.width, opts.height
                ),
            ));
        }
        if opts.fps_den == 0 {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                "BinkOpen requires non-zero fps_den",
            ));
        }
        if self.sessions.len() >= MAX_BINK_SESSIONS {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!("BinkOpen active session cap {MAX_BINK_SESSIONS} reached"),
            ));
        }
        let mut id = self.next_id;
        if id == 0 {
            id = 1;
        }
        while self.sessions.contains_key(&BinkHandle(id)) {
            id = id.wrapping_add(1);
            if id == 0 {
                id = 1;
            }
        }
        let handle = BinkHandle(id);
        self.next_id = id.wrapping_add(1).max(1);
        let label = truncate_label(&opts.label, MAX_BINK_LABEL_BYTES);
        self.sessions.insert(
            handle,
            BinkSessionState {
                label: label.clone(),
                width: opts.width,
                height: opts.height,
                current_frame: 1,
                total_frames: opts.total_frames,
                has_alpha: opts.has_alpha,
                paused: false,
                will_loop: false,
                volume: 32768,
                async_in_flight: false,
                registered_frame_buffers: false,
                pts_queue: VecDeque::new(),
            },
        );
        recorder.record_hle_call(BINK_DLL, "BinkOpenWithOptions", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("bink_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "resolution".to_owned(),
            TelemetryValue::Str(format!("{}x{}", opts.width, opts.height)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.bink_open",
            None,
            format!(
                "BinkOpenWithOptions({label}, {}x{}, {} frames) -> handle={}",
                opts.width, opts.height, opts.total_frames, handle.0
            ),
            fields,
        );
        Ok(handle)
    }

    pub fn get_frame_buffers_info(
        &self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<BinkFrameBuffersInfo, AlError> {
        let s = self.sessions.get(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        let y_bytes = u64::from(s.width)
            .checked_mul(u64::from(s.height))
            .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "Y plane size overflow"))?;
        let chroma_bytes = y_bytes / 4;
        let alpha_bytes = if s.has_alpha { y_bytes } else { 0 };
        let frame_count = 2u32;
        let per_frame = y_bytes
            .checked_add(chroma_bytes.saturating_mul(2))
            .and_then(|v| v.checked_add(alpha_bytes))
            .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "frame buffer overflow"))?;
        let total = per_frame
            .checked_mul(u64::from(frame_count))
            .ok_or_else(|| AlError::invalid_input("hle::video_bridge", "total buffer overflow"))?;
        recorder.record_hle_call(
            BINK_DLL,
            "BinkGetFrameBuffersInfo",
            HleCallDisposition::Handled,
        );
        Ok(BinkFrameBuffersInfo {
            width: s.width,
            height: s.height,
            y_plane_bytes: y_bytes,
            cr_plane_bytes: chroma_bytes,
            cb_plane_bytes: chroma_bytes,
            a_plane_bytes: alpha_bytes,
            total_bytes: total,
            frame_buffer_count: frame_count,
        })
    }

    pub fn register_frame_buffers(
        &mut self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.registered_frame_buffers = true;
        recorder.record_hle_call(
            BINK_DLL,
            "BinkRegisterFrameBuffers",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    pub fn do_frame(
        &mut self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if !self.sessions.contains_key(&handle) {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(BINK_DLL, "BinkDoFrame", HleCallDisposition::Handled);
        Ok(())
    }

    pub fn do_frame_async_multi(
        &mut self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<bool, AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.async_in_flight = true;
        recorder.record_hle_call(
            BINK_DLL,
            "BinkDoFrameAsyncMulti",
            HleCallDisposition::Handled,
        );
        Ok(true)
    }

    pub fn do_frame_async_wait(
        &mut self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<bool, AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.async_in_flight = false;
        recorder.record_hle_call(
            BINK_DLL,
            "BinkDoFrameAsyncWait",
            HleCallDisposition::Handled,
        );
        Ok(true)
    }

    pub fn next_frame(
        &mut self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<u32, AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        if !s.paused {
            if s.current_frame < s.total_frames {
                s.current_frame += 1;
            } else if s.will_loop {
                s.current_frame = 1;
            }
        }
        recorder.record_hle_call(BINK_DLL, "BinkNextFrame", HleCallDisposition::Handled);
        Ok(s.current_frame)
    }

    pub fn goto_frame(
        &mut self,
        handle: BinkHandle,
        frame: u32,
        recorder: &FlightRecorder,
    ) -> Result<u32, AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.current_frame = frame.clamp(1, s.total_frames);
        recorder.record_hle_call(BINK_DLL, "BinkGoto", HleCallDisposition::Handled);
        Ok(s.current_frame)
    }

    pub fn get_key_frame(
        &self,
        handle: BinkHandle,
        frame: u32,
        recorder: &FlightRecorder,
    ) -> Result<u32, AlError> {
        let s = self.sessions.get(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        let clamped = frame.clamp(1, s.total_frames);
        // Keyframes aligned to 15-frame GOP boundaries starting at frame 1.
        let kf = ((clamped - 1) / 15) * 15 + 1;
        recorder.record_hle_call(BINK_DLL, "BinkGetKeyFrame", HleCallDisposition::Handled);
        Ok(kf)
    }

    pub fn pause(
        &mut self,
        handle: BinkHandle,
        pause: bool,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.paused = pause;
        recorder.record_hle_call(BINK_DLL, "BinkPause", HleCallDisposition::Handled);
        Ok(())
    }

    pub fn set_volume(
        &mut self,
        handle: BinkHandle,
        volume: i32,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.volume = volume.clamp(0, 65536);
        recorder.record_hle_call(BINK_DLL, "BinkSetVolume", HleCallDisposition::Handled);
        Ok(())
    }

    pub fn set_will_loop(
        &mut self,
        handle: BinkHandle,
        will_loop: bool,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        s.will_loop = will_loop;
        recorder.record_hle_call(BINK_DLL, "BinkSetWillLoop", HleCallDisposition::Handled);
        Ok(())
    }

    pub fn should_skip(
        &self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<bool, AlError> {
        if !self.sessions.contains_key(&handle) {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(BINK_DLL, "BinkShouldSkip", HleCallDisposition::Handled);
        Ok(false)
    }

    pub fn wait(&self, handle: BinkHandle, recorder: &FlightRecorder) -> Result<bool, AlError> {
        if !self.sessions.contains_key(&handle) {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(BINK_DLL, "BinkWait", HleCallDisposition::Handled);
        Ok(false)
    }

    pub fn close(&mut self, handle: BinkHandle, recorder: &FlightRecorder) -> Result<(), AlError> {
        if self.sessions.remove(&handle).is_none() {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(BINK_DLL, "BinkClose", HleCallDisposition::Handled);
        Ok(())
    }

    pub fn free_globals(&mut self, recorder: &FlightRecorder) {
        self.sessions.clear();
        self.async_threads_active.clear();
        recorder.record_hle_call(BINK_DLL, "BinkFreeGlobals", HleCallDisposition::Handled);
    }

    /// Decodes an `NV12` frame using studio-range BT.709 and inserts it into the
    /// session's PTS-ordered presentation queue, returning its `RGBA8` SHA-256 hex digest.
    pub fn submit_nv12_frame(
        &mut self,
        handle: BinkHandle,
        frame: &Nv12Frame,
        recorder: &FlightRecorder,
    ) -> Result<String, AlError> {
        let decoded = decode_nv12_bt709_to_rgba8(frame)?;
        self.enqueue_decoded_frame(handle, decoded, recorder)
    }

    /// Decodes a `YUV420p` frame using studio-range BT.709 and inserts it into the
    /// session's PTS-ordered presentation queue, returning its `RGBA8` SHA-256 hex digest.
    pub fn submit_yuv420p_frame(
        &mut self,
        handle: BinkHandle,
        frame: &Yuv420pFrame,
        recorder: &FlightRecorder,
    ) -> Result<String, AlError> {
        let decoded = decode_yuv420p_bt709_to_rgba8(frame)?;
        self.enqueue_decoded_frame(handle, decoded, recorder)
    }

    fn enqueue_decoded_frame(
        &mut self,
        handle: BinkHandle,
        decoded: DecodedRgba8Frame,
        recorder: &FlightRecorder,
    ) -> Result<String, AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        if decoded.width != s.width || decoded.height != s.height {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!(
                    "decoded frame {}x{} does not match session {}x{}",
                    decoded.width, decoded.height, s.width, s.height
                ),
            ));
        }
        if s.pts_queue.len() >= MAX_QUEUED_VIDEO_FRAMES {
            return Err(AlError::invalid_input(
                "hle::video_bridge",
                format!(
                    "video session {} PTS queue cap {MAX_QUEUED_VIDEO_FRAMES} reached",
                    handle.0
                ),
            ));
        }

        let sha = decoded.sha256_hex.clone();
        let pts_us = decoded.pts_us;
        let insert_idx = s
            .pts_queue
            .iter()
            .position(|existing| existing.pts_us > pts_us)
            .unwrap_or(s.pts_queue.len());
        s.pts_queue.insert(insert_idx, decoded);

        recorder.record_hle_call(BINK_DLL, "BinkDoFrame", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("bink_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert("pts_us".to_owned(), TelemetryValue::U64(pts_us));
        fields.insert("sha256_hex".to_owned(), TelemetryValue::Str(sha.clone()));
        let sha_short = sha.get(..16).unwrap_or(&sha);
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.video_frame_decoded",
            None,
            format!(
                "BT.709 decoded {}x{} pts={}us sha256={sha_short}",
                s.width, s.height, pts_us
            ),
            fields,
        );
        Ok(sha)
    }

    /// Pops the earliest queued decoded `RGBA8` frame whose `pts_us <= playback_pts_us`.
    pub fn pop_ready_frame(
        &mut self,
        handle: BinkHandle,
        playback_pts_us: u64,
        recorder: &FlightRecorder,
    ) -> Result<Option<DecodedRgba8Frame>, AlError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        if s.paused {
            return Ok(None);
        }
        let ready = s
            .pts_queue
            .front()
            .is_some_and(|front| front.pts_us <= playback_pts_us);
        if !ready {
            return Ok(None);
        }
        let frame = s.pts_queue.pop_front();
        if s.current_frame < s.total_frames {
            s.current_frame += 1;
        } else if s.will_loop {
            s.current_frame = 1;
        }
        recorder.record_hle_call(BINK_DLL, "BinkCopyToBuffer", HleCallDisposition::Handled);
        Ok(frame)
    }

    /// Number of decoded `RGBA8` frames buffered in the PTS queue for `handle`.
    pub fn queued_frame_count(&self, handle: BinkHandle) -> Result<usize, AlError> {
        self.sessions
            .get(&handle)
            .map(|s| s.pts_queue.len())
            .ok_or_else(|| {
                AlError::invalid_input(
                    "hle::video_bridge",
                    format!("unknown BinkHandle {}", handle.0),
                )
            })
    }

    #[must_use]
    pub fn session_snapshot(&self, handle: BinkHandle) -> Option<BinkSessionSnapshot> {
        self.sessions.get(&handle).map(|s| BinkSessionSnapshot {
            handle,
            label: s.label.clone(),
            width: s.width,
            height: s.height,
            current_frame: s.current_frame,
            total_frames: s.total_frames,
            paused: s.paused,
            will_loop: s.will_loop,
            volume: s.volume,
            async_in_flight: s.async_in_flight,
            registered_frame_buffers: s.registered_frame_buffers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-video-bridge",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn bink_video_lifecycle_frame_advance_async_and_cleanup() {
        let rec = test_recorder();
        let mut vb = VideoBridgeRuntime::new();

        vb.set_memory(&rec);
        vb.set_os_file_callbacks(&rec);
        vb.set_sound_system(&rec);
        assert!(vb.start_async_thread(0, &rec));
        let info = vb.get_platform_info(&rec);
        assert_eq!(info.worker_thread_count, 1);

        let h = vb
            .open_with_options(
                BinkOpenOptions {
                    label: "intro".to_owned(),
                    width: 1280,
                    height: 720,
                    total_frames: 3,
                    ..BinkOpenOptions::default()
                },
                &rec,
            )
            .expect("open video");

        let fb_info = vb.get_frame_buffers_info(h, &rec).expect("fb info");
        assert!(fb_info.total_bytes > 0);
        vb.register_frame_buffers(h, &rec).expect("register fbs");
        vb.set_will_loop(h, true, &rec).expect("loop");
        vb.set_volume(h, 24000, &rec).expect("volume");

        vb.do_frame_async_multi(h, &rec).expect("async multi");
        assert!(vb.do_frame_async_wait(h, &rec).expect("async wait"));
        assert!(!vb.should_skip(h, &rec).expect("should skip"));
        assert!(!vb.wait(h, &rec).expect("wait"));
        assert_eq!(vb.next_frame(h, &rec).expect("next 2"), 2);
        assert_eq!(vb.next_frame(h, &rec).expect("next 3"), 3);
        assert_eq!(vb.next_frame(h, &rec).expect("loop 1"), 1);
        assert_eq!(vb.get_key_frame(h, 20, &rec).expect("keyframe"), 1);
        assert_eq!(vb.goto_frame(h, 2, &rec).expect("goto"), 2);

        vb.pause(h, true, &rec).expect("pause");
        assert_eq!(vb.next_frame(h, &rec).expect("paused"), 2);

        vb.close(h, &rec).expect("close");
        vb.request_stop_async_threads_multi(&rec);
        vb.wait_stop_async_threads_multi(&rec);
        vb.free_globals(&rec);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn bt709_studio_yuv_to_rgba8_clamping_and_primaries() {
        // Studio black (16, 128, 128) -> (0, 0, 0, 255)
        assert_eq!(bt709_studio_yuv_to_rgba8(16, 128, 128), [0, 0, 0, 255]);
        // Studio white (235, 128, 128) -> (255, 255, 255, 255)
        assert_eq!(
            bt709_studio_yuv_to_rgba8(235, 128, 128),
            [255, 255, 255, 255]
        );
        // Out-of-range footroom/headroom clamp strictly to [0, 255]
        assert_eq!(bt709_studio_yuv_to_rgba8(0, 0, 0), [0, 77, 0, 255]);
        assert_eq!(bt709_studio_yuv_to_rgba8(0, 128, 128), [0, 0, 0, 255]);
        assert_eq!(
            bt709_studio_yuv_to_rgba8(255, 128, 128),
            [255, 255, 255, 255]
        );
        assert_eq!(
            bt709_studio_yuv_to_rgba8(255, 255, 255),
            [255, 184, 255, 255]
        );
    }

    #[test]
    fn nv12_and_yuv420p_bt709_decode_color_bars_with_pts_pacing_and_sha256() {
        let rec = test_recorder();
        let mut vb = VideoBridgeRuntime::new();
        let w = 16u32;
        let h = 8u32;
        let handle = vb
            .open_with_options(
                BinkOpenOptions {
                    label: "colorbar_seq".to_owned(),
                    width: w,
                    height: h,
                    total_frames: 3,
                    ..BinkOpenOptions::default()
                },
                &rec,
            )
            .expect("open colorbar video");

        // Build 8 vertical SMPTE-style color bars (each 2px wide -> exact 4:2:0 alignment!)
        let bars: [[u8; 4]; 8] = [
            [255, 255, 255, 255], // White
            [255, 255, 0, 255],   // Yellow
            [0, 255, 255, 255],   // Cyan
            [0, 255, 0, 255],     // Green
            [255, 0, 255, 255],   // Magenta
            [255, 0, 0, 255],     // Red
            [0, 0, 255, 255],     // Blue
            [0, 0, 0, 255],       // Black
        ];
        let mut ref_bars_rgba = vec![0u8; (w * h * 4) as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                let bar = bars[col / 2];
                let off = (row * w as usize + col) * 4;
                ref_bars_rgba[off..off + 4].copy_from_slice(&bar);
            }
        }

        let nv12_bars = encode_rgba8_to_nv12_bt709(&ref_bars_rgba, w, h, 33_333).expect("encode");
        // Verify padded strides (y_stride=24, uv_stride=20) decode identically to tight strides.
        let mut padded_y = vec![0xAAu8; 24 * h as usize];
        let mut padded_uv = vec![0x55u8; 20 * (h as usize / 2)];
        for r in 0..h as usize {
            padded_y[r * 24..r * 24 + w as usize]
                .copy_from_slice(&nv12_bars.y_plane[r * w as usize..(r + 1) * w as usize]);
        }
        for r in 0..(h as usize / 2) {
            padded_uv[r * 20..r * 20 + w as usize]
                .copy_from_slice(&nv12_bars.uv_plane[r * w as usize..(r + 1) * w as usize]);
        }
        let padded_nv12 = Nv12Frame {
            width: w,
            height: h,
            y_stride: 24,
            uv_stride: 20,
            pts_us: 33_333,
            y_plane: padded_y,
            uv_plane: padded_uv,
        };

        let decoded_tight = decode_nv12_bt709_to_rgba8(&nv12_bars).expect("decode tight");
        let decoded_padded = decode_nv12_bt709_to_rgba8(&padded_nv12).expect("decode padded");
        assert_eq!(decoded_tight.sha256_hex, decoded_padded.sha256_hex);
        assert_eq!(decoded_tight.rgba8, decoded_padded.rgba8);

        for (got, expected) in decoded_tight.rgba8.iter().zip(&ref_bars_rgba) {
            assert!(
                got.abs_diff(*expected) <= 2,
                "BT.709 color bar roundtrip drift: got={got}, expected={expected}"
            );
        }

        // Convert NV12 frame into planar YUV420p and confirm bit-exact SHA-256 parity.
        let mut u_plane = Vec::with_capacity((w as usize / 2) * (h as usize / 2));
        let mut v_plane = Vec::with_capacity((w as usize / 2) * (h as usize / 2));
        for pair in nv12_bars.uv_plane.chunks_exact(2) {
            u_plane.push(pair[0]);
            v_plane.push(pair[1]);
        }
        let yuv420 = Yuv420pFrame {
            width: w,
            height: h,
            y_stride: w as usize,
            u_stride: (w / 2) as usize,
            v_stride: (w / 2) as usize,
            pts_us: 66_666,
            y_plane: nv12_bars.y_plane.clone(),
            u_plane,
            v_plane,
        };
        let decoded_yuv420 = decode_yuv420p_bt709_to_rgba8(&yuv420).expect("decode yuv420p");
        assert_eq!(decoded_yuv420.sha256_hex, decoded_tight.sha256_hex);

        // Build frame 0 gradient and submit frames out-of-order (PTS 66_666, 0, 33_333)
        let mut grad_rgba = vec![0u8; (w * h * 4) as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                let off = (row * w as usize + col) * 4;
                grad_rgba[off] = (col * 16) as u8;
                grad_rgba[off + 1] = (row * 32) as u8;
                grad_rgba[off + 2] = 128;
                grad_rgba[off + 3] = 255;
            }
        }
        let nv12_f0 = encode_rgba8_to_nv12_bt709(&grad_rgba, w, h, 0).expect("encode f0");

        let sha_f2 = vb
            .submit_yuv420p_frame(handle, &yuv420, &rec)
            .expect("submit f2");
        let sha_f0 = vb
            .submit_nv12_frame(handle, &nv12_f0, &rec)
            .expect("submit f0");
        let sha_f1 = vb
            .submit_nv12_frame(handle, &padded_nv12, &rec)
            .expect("submit f1");
        assert_eq!(sha_f1, sha_f2);
        assert_ne!(sha_f0, sha_f1);
        assert_eq!(vb.queued_frame_count(handle).unwrap(), 3);

        // PTS pacing queue pops strictly in presentation-timestamp order: 0 -> 33_333 -> 66_666.
        let p0 = vb.pop_ready_frame(handle, 10_000, &rec).unwrap().unwrap();
        assert_eq!(p0.pts_us, 0);
        assert_eq!(p0.sha256_hex, sha_f0);
        assert!(vb.pop_ready_frame(handle, 10_000, &rec).unwrap().is_none());

        let p1 = vb.pop_ready_frame(handle, 40_000, &rec).unwrap().unwrap();
        assert_eq!(p1.pts_us, 33_333);
        assert_eq!(p1.sha256_hex, sha_f1);

        let p2 = vb.pop_ready_frame(handle, 70_000, &rec).unwrap().unwrap();
        assert_eq!(p2.pts_us, 66_666);
        assert_eq!(p2.sha256_hex, sha_f2);
        assert_eq!(vb.queued_frame_count(handle).unwrap(), 0);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }
}
