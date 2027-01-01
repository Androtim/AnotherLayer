//! Entry #894: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! WASAPI `IAudioCaptureClient` (PR #105) and XAudio2 multi-rate resampling.

use al_hle::audio_wasapi::guest_wasapi::{
    create_audio_client_with_sink, push_capture_stereo_48k, IID_IAUDIO_CAPTURE_CLIENT,
};
use al_hle::audio_wasapi::{
    decode_pcm_to_f32, mix_to_stereo_48k, parse_wave_format_ex, CaptureAudioSink,
};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_POINTER, S_OK};
use al_hle::xaudio2_com::{
    self, XAudio2Buffer, XAudio2SendDescriptor, XAudio2VoiceSends, XAudio2WaveFormatEx,
    WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, XAUDIO2_COMMIT_NOW, XAUDIO2_DEFAULT_PROCESSOR,
    XAUDIO2_E_INVALID_CALL,
};
use std::ffi::c_void;
use std::ptr;

const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
const AUDCLNT_E_BUFFER_OPERATION_PENDING: i32 = 0x8889_000Bu32 as i32;
const AUDCLNT_E_INVALID_SIZE: i32 = 0x8889_0004u32 as i32;
const AUDCLNT_E_OUT_OF_ORDER: i32 = 0x8889_0007u32 as i32;
const AUDCLNT_S_BUFFER_EMPTY: i32 = 0x0889_0001;
const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008u32 as i32;

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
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

fn make_wfx(tag: u16, ch: u16, sr: u32, bits: u16) -> RawWaveFormatEx {
    let align = ch.saturating_mul(bits / 8);
    RawWaveFormatEx {
        w_format_tag: tag,
        n_channels: ch,
        n_samples_per_sec: sr,
        n_avg_bytes_per_sec: sr.saturating_mul(u32::from(align)),
        n_block_align: align,
        w_bits_per_sample: bits,
        cb_size: 0,
    }
}

unsafe fn vtbl_fn(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = *(obj.cast::<*const *const c_void>());
    *vtbl.add(slot)
}

unsafe fn com_release(obj: *mut c_void) -> u32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(vtbl_fn(obj, 2));
    f(obj)
}

unsafe fn ac_initialize(
    client: *mut c_void,
    share_mode: u32,
    stream_flags: u32,
    duration_hns: i64,
    periodicity_hns: i64,
    fmt: *const c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        i64,
        i64,
        *const c_void,
        *const Guid,
    ) -> i32 = std::mem::transmute(vtbl_fn(client, 3));
    f(
        client,
        share_mode,
        stream_flags,
        duration_hns,
        periodicity_hns,
        fmt,
        ptr::null(),
    )
}

unsafe fn ac_reset(client: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> i32 = std::mem::transmute(vtbl_fn(client, 12));
    f(client)
}

unsafe fn ac_get_service(client: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_fn(client, 14));
    f(client, iid, out)
}

unsafe fn cc_get_buffer(
    cap: *mut c_void,
    pp_data: *mut *mut u8,
    p_frames: *mut u32,
    p_flags: *mut u32,
    p_dev_pos: *mut u64,
    p_qpc_pos: *mut u64,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut u8,
        *mut u32,
        *mut u32,
        *mut u64,
        *mut u64,
    ) -> i32 = std::mem::transmute(vtbl_fn(cap, 3));
    f(cap, pp_data, p_frames, p_flags, p_dev_pos, p_qpc_pos)
}

unsafe fn cc_release_buffer(cap: *mut c_void, num_frames: u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32) -> i32 = std::mem::transmute(vtbl_fn(cap, 4));
    f(cap, num_frames)
}

unsafe fn cc_get_next_packet_size(cap: *mut c_void, p_frames: *mut u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 =
        std::mem::transmute(vtbl_fn(cap, 5));
    f(cap, p_frames)
}

unsafe fn create_xaudio2() -> *mut c_void {
    let create_addr = xaudio2_com::lookup_export("XAudio2Create").expect("XAudio2Create export");
    let create_fn: unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32 =
        std::mem::transmute(create_addr);
    let mut xa2: *mut c_void = ptr::null_mut();
    let hr = create_fn(&mut xa2, 0, XAUDIO2_DEFAULT_PROCESSOR);
    assert_eq!(hr, S_OK);
    assert!(!xa2.is_null());
    xa2
}

unsafe fn xa2_create_mastering(xa2: *mut c_void, ch: u32, sr: u32, out: *mut *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        *const u16,
        *const c_void,
        u32,
    ) -> i32 = std::mem::transmute(vtbl_fn(xa2, 7));
    f(xa2, out, ch, sr, 0, ptr::null(), ptr::null(), 0)
}

unsafe fn xa2_create_submix(
    xa2: *mut c_void,
    ch: u32,
    sr: u32,
    stage: u32,
    sends: *const XAudio2VoiceSends,
    out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *const XAudio2VoiceSends,
        *const c_void,
    ) -> i32 = std::mem::transmute(vtbl_fn(xa2, 6));
    f(xa2, out, ch, sr, 0, stage, sends, ptr::null())
}

unsafe fn xa2_create_source(
    xa2: *mut c_void,
    fmt: *const XAudio2WaveFormatEx,
    max_ratio: f32,
    sends: *const XAudio2VoiceSends,
    out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        *const XAudio2WaveFormatEx,
        u32,
        f32,
        *mut c_void,
        *const XAudio2VoiceSends,
        *const c_void,
    ) -> i32 = std::mem::transmute(vtbl_fn(xa2, 5));
    f(
        xa2,
        out,
        fmt,
        0,
        max_ratio,
        ptr::null_mut(),
        sends,
        ptr::null(),
    )
}

unsafe fn voice_destroy(voice: *mut c_void) {
    let f: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(vtbl_fn(voice, 18));
    f(voice);
}

unsafe fn src_start(voice: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32 =
        std::mem::transmute(vtbl_fn(voice, 19));
    f(voice, 0, XAUDIO2_COMMIT_NOW)
}

unsafe fn src_submit(voice: *mut c_void, buf: *const XAudio2Buffer) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32 =
        std::mem::transmute(vtbl_fn(voice, 21));
    f(voice, buf, ptr::null())
}

unsafe fn src_set_freq_ratio(voice: *mut c_void, ratio: f32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32 =
        std::mem::transmute(vtbl_fn(voice, 26));
    f(voice, ratio, XAUDIO2_COMMIT_NOW)
}

#[test]
fn wasapi_capture_rejects_noncanonical_and_bogus_pointers_cleanly() {
    let bogus_ptrs: &[usize] = &[
        0,
        0x10,
        0xFFFF,
        0x0000_8000_0000_0000,
        0xDEAD_BEEF_DEAD_BEEF,
        usize::MAX,
    ];
    for &raw in bogus_ptrs {
        unsafe {
            assert!(parse_wave_format_ex(raw as *const c_void).is_err());
            assert_eq!(
                push_capture_stereo_48k(raw as *mut c_void, &[0.25, -0.25], false),
                E_INVALIDARG
            );
        }
    }

    let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(1024)));
    let wfx = make_wfx(WAVE_FORMAT_IEEE_FLOAT, 2, 48_000, 32);
    unsafe {
        assert_eq!(
            ac_initialize(
                client,
                AUDCLNT_SHAREMODE_SHARED,
                0,
                1_000_000,
                0,
                usize::MAX as *const c_void,
            ),
            AUDCLNT_E_UNSUPPORTED_FORMAT
        );
        assert_eq!(
            ac_initialize(
                client,
                AUDCLNT_SHAREMODE_SHARED,
                0,
                1_000_000,
                0,
                (&raw const wfx).cast(),
            ),
            S_OK
        );
        let mut cap: *mut c_void = ptr::null_mut();
        assert_eq!(
            ac_get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
            S_OK
        );
        assert!(!cap.is_null());

        let mut data: *mut u8 = ptr::null_mut();
        let mut frames = 0u32;
        let mut flags = 0u32;
        for &raw in bogus_ptrs {
            assert_eq!(
                cc_get_buffer(
                    cap,
                    raw as *mut *mut u8,
                    &mut frames,
                    &mut flags,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                E_POINTER
            );
            assert_eq!(cc_get_next_packet_size(cap, raw as *mut u32), E_POINTER);
        }
        assert_eq!(
            cc_get_buffer(
                cap,
                &mut data,
                &mut frames,
                &mut flags,
                usize::MAX as *mut u64,
                0xDEAD_BEEF_DEAD_BEEFu64 as usize as *mut u64,
            ),
            AUDCLNT_S_BUFFER_EMPTY
        );

        com_release(cap);
        com_release(client);
    }
}

#[test]
fn wasapi_reset_rejects_pending_capture_buffer_preventing_uaf() {
    let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(1024)));
    let wfx = make_wfx(WAVE_FORMAT_IEEE_FLOAT, 2, 48_000, 32);
    unsafe {
        assert_eq!(
            ac_initialize(
                client,
                AUDCLNT_SHAREMODE_SHARED,
                0,
                1_000_000,
                0,
                (&raw const wfx).cast(),
            ),
            S_OK
        );
        let mut cap: *mut c_void = ptr::null_mut();
        assert_eq!(
            ac_get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
            S_OK
        );

        let samples = vec![0.5f32; 128];
        assert_eq!(push_capture_stereo_48k(client, &samples, false), S_OK);

        let mut data: *mut u8 = ptr::null_mut();
        let mut frames = 0u32;
        let mut flags = 0u32;
        assert_eq!(
            cc_get_buffer(
                cap,
                &mut data,
                &mut frames,
                &mut flags,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(frames, 64);
        assert!(!data.is_null());

        // Reset while a capture buffer is acquired MUST fail with BUFFER_OPERATION_PENDING.
        assert_eq!(ac_reset(client), AUDCLNT_E_BUFFER_OPERATION_PENDING);

        // Buffer must remain live and readable after the rejected Reset.
        let first_f32 = ptr::read_unaligned(data.cast::<f32>());
        assert!((first_f32 - 0.5).abs() < 1e-4);

        assert_eq!(cc_release_buffer(cap, frames), S_OK);
        assert_eq!(ac_reset(client), S_OK);

        com_release(cap);
        com_release(client);
    }
}

#[test]
fn wasapi_capture_release_mismatch_double_release_and_zero_requeue() {
    let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(1024)));
    let wfx = make_wfx(WAVE_FORMAT_PCM, 1, 24_000, 16);
    unsafe {
        assert_eq!(
            ac_initialize(
                client,
                AUDCLNT_SHAREMODE_SHARED,
                0,
                1_000_000,
                0,
                (&raw const wfx).cast(),
            ),
            S_OK
        );
        let mut cap: *mut c_void = ptr::null_mut();
        assert_eq!(
            ac_get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
            S_OK
        );

        // Release before GetBuffer -> OUT_OF_ORDER.
        assert_eq!(cc_release_buffer(cap, 0), AUDCLNT_E_OUT_OF_ORDER);

        let samples = vec![0.25f32; 96]; // 48 frames @ 48 kHz -> 24 frames @ 24 kHz mono
        assert_eq!(push_capture_stereo_48k(client, &samples, false), S_OK);

        let mut next_sz = 0u32;
        assert_eq!(cc_get_next_packet_size(cap, &mut next_sz), S_OK);
        assert_eq!(next_sz, 24);

        let mut data: *mut u8 = ptr::null_mut();
        let mut frames = 0u32;
        let mut flags = 0u32;
        assert_eq!(
            cc_get_buffer(
                cap,
                &mut data,
                &mut frames,
                &mut flags,
                ptr::null_mut(),
                ptr::null_mut()
            ),
            S_OK
        );
        assert_eq!(frames, 24);

        // Mismatched frame count -> INVALID_SIZE, packet stays acquired.
        assert_eq!(cc_release_buffer(cap, 10), AUDCLNT_E_INVALID_SIZE);
        assert_eq!(cc_release_buffer(cap, u32::MAX), AUDCLNT_E_INVALID_SIZE);

        // ReleaseBuffer(0) returns packet to front of ring.
        assert_eq!(cc_release_buffer(cap, 0), S_OK);
        assert_eq!(cc_get_next_packet_size(cap, &mut next_sz), S_OK);
        assert_eq!(next_sz, 24);

        // Re-acquire and consume cleanly.
        assert_eq!(
            cc_get_buffer(
                cap,
                &mut data,
                &mut frames,
                &mut flags,
                ptr::null_mut(),
                ptr::null_mut()
            ),
            S_OK
        );
        assert_eq!(cc_release_buffer(cap, frames), S_OK);
        // Double release -> OUT_OF_ORDER.
        assert_eq!(cc_release_buffer(cap, frames), AUDCLNT_E_OUT_OF_ORDER);

        com_release(cap);
        com_release(client);
    }
}

#[test]
fn xaudio2_multi_rate_resampling_and_extreme_parameters_regression() {
    unsafe {
        let xa2 = create_xaudio2();
        let mut master: *mut c_void = ptr::null_mut();
        // Extreme invalid sample rates / channels rejected cleanly.
        assert_eq!(
            xa2_create_mastering(xa2, 2, 1, &mut master),
            XAUDIO2_E_INVALID_CALL
        );
        assert_eq!(
            xa2_create_mastering(xa2, 2, u32::MAX, &mut master),
            XAUDIO2_E_INVALID_CALL
        );
        assert_eq!(xa2_create_mastering(xa2, 2, 48_000, &mut master), S_OK);

        // Submix at extreme low valid rate (1000 Hz) routed to 48 kHz mastering (48x upsample).
        let mut sub_low: *mut c_void = ptr::null_mut();
        assert_eq!(
            xa2_create_submix(xa2, 2, 1_000, 0, ptr::null(), &mut sub_low),
            S_OK
        );
        // Submix at extreme high valid rate (200_000 Hz) routed to 48 kHz mastering.
        let mut sub_high: *mut c_void = ptr::null_mut();
        assert_eq!(
            xa2_create_submix(xa2, 2, 200_000, 0, ptr::null(), &mut sub_high),
            S_OK
        );

        let send_desc = [
            XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_low,
            },
            XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub_high,
            },
        ];
        let sends = XAudio2VoiceSends {
            send_count: 2,
            p_sends: send_desc.as_ptr(),
        };
        let src_fmt = XAudio2WaveFormatEx {
            w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
            n_channels: 2,
            n_samples_per_sec: 44_100,
            n_avg_bytes_per_sec: 44_100 * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 0,
        };
        let mut src: *mut c_void = ptr::null_mut();
        assert_eq!(
            xa2_create_source(xa2, &src_fmt, 4.0, &sends, &mut src),
            S_OK
        );

        // Negative, zero, NaN, Inf frequency ratios must all be rejected cleanly.
        for bad_ratio in [
            0.0f32,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            5.0,
        ] {
            assert_eq!(src_set_freq_ratio(src, bad_ratio), XAUDIO2_E_INVALID_CALL);
        }

        // Submit buffer containing NaN/Inf/extreme floats and verify finite clamped mix.
        let pcm: Vec<f32> = vec![f32::NAN, f32::INFINITY, -f32::INFINITY, 1e9, 0.25, -0.25]
            .into_iter()
            .cycle()
            .take(512)
            .collect();
        let buf = XAudio2Buffer {
            flags: 0,
            audio_bytes: (pcm.len() * 4) as u32,
            p_audio_data: pcm.as_ptr().cast::<u8>(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ptr::null_mut(),
        };
        assert_eq!(src_submit(src, &buf), S_OK);
        assert_eq!(src_start(src), S_OK);

        let mut out = vec![0.0f32; 512];
        let rendered = xaudio2_com::render_frames(xa2, &mut out);
        assert_eq!(rendered, 256);
        assert!(out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

        voice_destroy(src);
        voice_destroy(sub_low);
        voice_destroy(sub_high);
        voice_destroy(master);
        com_release(xa2);
    }
}

#[test]
fn fuzz_wasapi_capture_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry894-wasapi-fuzz", || {
        let mut rng = XorShift64(0xE894_1050_5741_5341);
        let rates: &[u32] = &[
            0,
            1,
            99,
            100,
            8_000,
            22_050,
            44_100,
            48_000,
            96_000,
            384_000,
            u32::MAX,
        ];
        let channels_list: &[u16] = &[0, 1, 2, 4, 6, 8, 9, u16::MAX];
        let bits_list: &[u16] = &[0, 8, 16, 24, 32, 64, 128];
        let tags: &[u16] = &[0, WAVE_FORMAT_PCM, WAVE_FORMAT_IEEE_FLOAT, 0xFFFE, 0xFFFF];

        // Reusable live client for high-speed capture ring + GetBuffer/ReleaseBuffer/Reset fuzzing.
        let client = create_audio_client_with_sink(Box::new(CaptureAudioSink::new(512)));
        let init_wfx = make_wfx(WAVE_FORMAT_IEEE_FLOAT, 2, 48_000, 32);
        let mut cap: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                ac_initialize(
                    client,
                    AUDCLNT_SHAREMODE_SHARED,
                    0,
                    200_000,
                    0,
                    (&raw const init_wfx).cast(),
                ),
                S_OK
            );
            assert_eq!(
                ac_get_service(client, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap),
                S_OK
            );
        }

        let mut decoded = Vec::new();
        let mut mixed = Vec::new();
        let mut held_frames: Option<u32> = None;

        for case in 0..1_000usize {
            let tag = tags[rng.next_usize(tags.len())];
            let ch = channels_list[rng.next_usize(channels_list.len())];
            let sr = rates[rng.next_usize(rates.len())];
            let bits = bits_list[rng.next_usize(bits_list.len())];
            let mut raw = make_wfx(tag, ch, sr, bits);
            if (rng.next_u32() & 3) == 0 {
                raw.n_block_align = rng.next_u32() as u16;
            }
            unsafe {
                let _ = parse_wave_format_ex((&raw const raw).cast());
            }

            let byte_len = rng.next_usize(64);
            let mut raw_bytes = vec![0u8; byte_len];
            for b in &mut raw_bytes {
                *b = rng.next_u32() as u8;
            }
            if decode_pcm_to_f32(&raw_bytes, tag, bits, &mut decoded).is_ok() {
                mix_to_stereo_48k(&decoded, usize::from(ch), sr, &mut mixed);
                assert!(mixed.iter().all(|s| s.is_finite()));
            }

            // Exercise capture ring push / acquire / mismatch release / reset state machine.
            let op = rng.next_usize(6);
            unsafe {
                match op {
                    0 | 1 => {
                        let n_frames = rng.next_usize(64) + 1;
                        let mut stereo = Vec::with_capacity(n_frames * 2);
                        for j in 0..(n_frames * 2) {
                            let s = match (case + j) % 7 {
                                0 => f32::NAN,
                                1 => f32::INFINITY,
                                2 => f32::NEG_INFINITY,
                                3 => 1e12,
                                _ => ((rng.next_u32() as i32) as f32) / (i32::MAX as f32),
                            };
                            stereo.push(s);
                        }
                        let silent = (rng.next_u32() & 1) != 0;
                        assert_eq!(push_capture_stereo_48k(client, &stereo, silent), S_OK);
                    }
                    2 => {
                        let mut data: *mut u8 = ptr::null_mut();
                        let mut frames = 0u32;
                        let mut flags = 0u32;
                        let mut dev_pos = 0u64;
                        let hr = cc_get_buffer(
                            cap,
                            &mut data,
                            &mut frames,
                            &mut flags,
                            &mut dev_pos,
                            ptr::null_mut(),
                        );
                        if hr == S_OK {
                            assert!(held_frames.is_none());
                            assert!(!data.is_null());
                            assert!(frames > 0);
                            held_frames = Some(frames);
                        }
                    }
                    3 => {
                        let req = match rng.next_usize(4) {
                            0 => 0,
                            1 => held_frames.unwrap_or(1),
                            2 => held_frames.unwrap_or(1).wrapping_add(1),
                            _ => u32::MAX,
                        };
                        let hr = cc_release_buffer(cap, req);
                        if hr == S_OK {
                            held_frames = None;
                        }
                    }
                    4 => {
                        let mut sz = 0u32;
                        assert_eq!(cc_get_next_packet_size(cap, &mut sz), S_OK);
                    }
                    _ => {
                        let hr = ac_reset(client);
                        if held_frames.is_some() {
                            assert_eq!(hr, AUDCLNT_E_BUFFER_OPERATION_PENDING);
                        } else {
                            assert_eq!(hr, S_OK);
                        }
                    }
                }
            }
        }

        unsafe {
            if let Some(f) = held_frames {
                assert_eq!(cc_release_buffer(cap, f), S_OK);
            }
            com_release(cap);
            com_release(client);
        }
    });
}

#[test]
fn fuzz_xaudio2_resampling_and_voices_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry894-xaudio2-fuzz", || {
        let mut rng = XorShift64(0xE894_1050_5841_3232);
        let rates: &[u32] = &[
            0,
            1,
            999,
            1_000,
            8_000,
            22_050,
            44_100,
            48_000,
            96_000,
            200_000,
            u32::MAX,
        ];
        let channels: &[u32] = &[0, 1, 2, 4, 6, 8, 65, u32::MAX];
        let ratios: &[f32] = &[
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -2.0,
            0.0,
            0.0001,
            0.25,
            0.5,
            1.0,
            1.5,
            2.0,
            4.0,
            2048.0,
        ];

        unsafe {
            let xa2 = create_xaudio2();
            let mut master: *mut c_void = ptr::null_mut();
            assert_eq!(xa2_create_mastering(xa2, 2, 48_000, &mut master), S_OK);

            let mut sub: *mut c_void = ptr::null_mut();
            assert_eq!(
                xa2_create_submix(xa2, 2, 22_050, 0, ptr::null(), &mut sub),
                S_OK
            );

            let send_desc = XAudio2SendDescriptor {
                flags: 0,
                p_output_voice: sub,
            };
            let sends = XAudio2VoiceSends {
                send_count: 1,
                p_sends: &send_desc,
            };
            let mut out = vec![0.0f32; 128];

            for _ in 0..1_000usize {
                let sr = rates[rng.next_usize(rates.len())];
                let ch = channels[rng.next_usize(channels.len())];
                let tag = if (rng.next_u32() & 1) == 0 {
                    WAVE_FORMAT_IEEE_FLOAT
                } else {
                    WAVE_FORMAT_PCM
                };
                let bits: u16 = if tag == WAVE_FORMAT_IEEE_FLOAT {
                    32
                } else {
                    16
                };
                let align = (ch as u16).saturating_mul(bits / 8);
                let fmt = XAudio2WaveFormatEx {
                    w_format_tag: tag,
                    n_channels: ch as u16,
                    n_samples_per_sec: sr,
                    n_avg_bytes_per_sec: sr.saturating_mul(u32::from(align)),
                    n_block_align: if (rng.next_u32() & 7) == 0 { 0 } else { align },
                    w_bits_per_sample: bits,
                    cb_size: 0,
                };
                let max_ratio = ratios[rng.next_usize(ratios.len())];
                let mut src: *mut c_void = ptr::null_mut();
                let use_sends = if (rng.next_u32() & 1) == 0 {
                    &raw const sends
                } else {
                    ptr::null()
                };
                let hr = xa2_create_source(xa2, &fmt, max_ratio, use_sends, &mut src);
                if hr == S_OK && !src.is_null() {
                    let ratio = ratios[rng.next_usize(ratios.len())];
                    let _ = src_set_freq_ratio(src, ratio);

                    let frames = rng.next_usize(32) + 1;
                    let byte_len = frames * usize::from(align.max(1));
                    let mut raw_data = vec![0u8; byte_len];
                    for b in &mut raw_data {
                        *b = rng.next_u32() as u8;
                    }
                    let buf = XAudio2Buffer {
                        flags: 0,
                        audio_bytes: raw_data.len() as u32,
                        p_audio_data: raw_data.as_ptr(),
                        play_begin: 0,
                        play_length: 0,
                        loop_begin: 0,
                        loop_length: 0,
                        loop_count: 0,
                        p_context: ptr::null_mut(),
                    };
                    let _ = src_submit(src, &buf);
                    let _ = src_start(src);
                    let _ = xaudio2_com::render_frames(xa2, &mut out);
                    assert!(out
                        .iter()
                        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
                    voice_destroy(src);
                }
            }

            voice_destroy(sub);
            voice_destroy(master);
            com_release(xa2);
        }
    });
}
