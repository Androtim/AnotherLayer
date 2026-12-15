//! Safe video playback lifecycle state machine (`Bink2Scarlett.dll`).
//!
//! Models standard Bink2 video playback, frame buffer registration, async worker
//! thread management, seek/keyframe queries, and audio volume/loop controls without
//! requiring external codec binaries.
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/

use rexs_core::{FlightRecorder, HleCallDisposition, RexsError, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;

const BINK_DLL: &str = "Bink2Scarlett.dll";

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
}

/// Stateful `Bink2Scarlett.dll` video playback bridge.
#[derive(Debug, Default)]
pub struct VideoBridgeRuntime {
    next_id: u64,
    custom_allocator_set: bool,
    os_file_callbacks_set: bool,
    sound_system_set: bool,
    async_threads_active: Vec<u32>,
    sessions: BTreeMap<BinkHandle, BinkSessionState>,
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
    ) -> Result<BinkHandle, RexsError> {
        if opts.width == 0 || opts.height == 0 || opts.total_frames == 0 {
            return Err(RexsError::invalid_input(
                "hle::video_bridge",
                "BinkOpen requires non-zero dimensions and total_frames",
            ));
        }
        let handle = BinkHandle(self.next_id);
        self.next_id += 1;
        let label = opts.label.clone();
        self.sessions.insert(
            handle,
            BinkSessionState {
                label: opts.label,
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
    ) -> Result<BinkFrameBuffersInfo, RexsError> {
        let s = self.sessions.get(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            )
        })?;
        let y_bytes = u64::from(s.width) * u64::from(s.height);
        let chroma_bytes = y_bytes / 4;
        let alpha_bytes = if s.has_alpha { y_bytes } else { 0 };
        let frame_count = 2u32;
        let total = (y_bytes + chroma_bytes * 2 + alpha_bytes) * u64::from(frame_count);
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
    ) -> Result<(), RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<(), RexsError> {
        if !self.sessions.contains_key(&handle) {
            return Err(RexsError::invalid_input(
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
    ) -> Result<bool, RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<bool, RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<u32, RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<u32, RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<u32, RexsError> {
        let s = self.sessions.get(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<(), RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<(), RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<(), RexsError> {
        let s = self.sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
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
    ) -> Result<bool, RexsError> {
        if !self.sessions.contains_key(&handle) {
            return Err(RexsError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(BINK_DLL, "BinkShouldSkip", HleCallDisposition::Handled);
        Ok(false)
    }

    pub fn wait(&self, handle: BinkHandle, recorder: &FlightRecorder) -> Result<bool, RexsError> {
        if !self.sessions.contains_key(&handle) {
            return Err(RexsError::invalid_input(
                "hle::video_bridge",
                format!("unknown BinkHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(BINK_DLL, "BinkWait", HleCallDisposition::Handled);
        Ok(false)
    }

    pub fn close(
        &mut self,
        handle: BinkHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        if self.sessions.remove(&handle).is_none() {
            return Err(RexsError::invalid_input(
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
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-video-bridge",
            "ReXS",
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
}
