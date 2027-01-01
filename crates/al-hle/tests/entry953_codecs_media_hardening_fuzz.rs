//! Entry #953: M13/M15 deep hardening & 1 MiB stack fuzzing for pure-Rust
//! `al-hle` media/codec parsers & decoders:
//! - H.264 (`mfplat_h264` + H.264 MFT)
//! - HEVC (`mfplat_hevc` via HEVC MFT)
//! - VP9 (`mfplat_vp9` via VP9 MFT)
//! - AV1 (`mfplat_av1` / `mfplat_av1_inter` via AV1 MFT)
//! - Opus (`mfplat_opus` / SILK / CELT via Opus MFT)
//! - MP4 / Y4M demuxer (`mfplat_demux`)
//! - WebM / Matroska EBML demuxer (`mfplat_ebml`)
//! - AAC-LC (`mfplat_aac`), MP3 (`mfplat_mp3`), Vorbis (`mfplat_vorbis`),
//!   Ogg/FLAC (`mfplat_ogg_flac`), AVI (`mfplat_avi`), ADPCM (`mfplat_adpcm`),
//!   and Video Color (`mfplat_com::mfplat_video_color`)
//!
//! Strictly CPU-only, offline, zero external crates, zero panics or stack overflows
//! on 1,200+ deterministic malformed/truncated/boundary inputs executing on explicit
//! 1 MiB worker thread stacks.

use al_hle::d3d12_com::{Guid, S_OK};
use al_hle::mfplat_aac::{
    extract_mp4_aac_configs, is_adts_aac_bytes, parse_aac_user_data, parse_adts_aac, AacDecoder,
    AudioSpecificConfig,
};
use al_hle::mfplat_adpcm::{decode_ima_adpcm_block, decode_ms_adpcm_block, ParsedCompressedWav};
use al_hle::mfplat_avi::{is_avi_bytes, parse_avi};
use al_hle::mfplat_com::mfplat_video_color::{
    convert_video_frame, f32_to_f16_bits, ColorConvertOptions, VideoPixelFormat,
};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_FLOAT, MF_MEDIA_TYPE_AUDIO,
    MF_MEDIA_TYPE_VIDEO, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE,
    MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264,
    MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_VP90,
};
use al_hle::mfplat_demux::{is_mp4_bytes, is_y4m_bytes, parse_mp4, parse_y4m};
use al_hle::mfplat_ebml::{
    is_ebml_bytes, parse_ebml, read_ebml_id, read_ebml_size, MF_AUDIO_FORMAT_OPUS,
};
use al_hle::mfplat_h264::{
    is_annex_b_h264_bytes, parse_annex_b_h264, parse_mp4_clli_box, parse_mp4_colr_box,
    parse_mp4_mdcv_box, split_annex_b_nals, split_length_prefixed_nals, H264Decoder,
};
use al_hle::mfplat_mft::{
    mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
    MFT_CATEGORY_AUDIO_DECODER, MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL,
    MFT_MESSAGE_COMMAND_FLUSH,
};
use al_hle::mfplat_mp3::{is_mp3_bytes, parse_mp3, skip_id3v2_tags, strip_id3v1_end, Mp3Decoder};
use al_hle::mfplat_ogg_flac::{
    is_flac_bytes, is_ogg_bytes, parse_flac, parse_flac_streaminfo, parse_ogg,
};
use al_hle::mfplat_vorbis::{
    parse_vorbis_comment_header, parse_vorbis_id_header, unpack_vorbis_headers_blob,
};
use std::ffi::c_void;
use std::ptr;

const FUZZ_CASES: usize = 1_200;

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "win64" fn($($arg),*) -> $ret
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "system" fn($($arg),*) -> $ret
    };
}

type FnRelease = abi_fn!(fn(*mut MfComObject) -> u32);
type FnActActivate = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32);
type FnMftSetType = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
type FnMftProcMsg = abi_fn!(fn(*mut MfComObject, u32, usize) -> i32);
type FnMftProcIn = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
type FnMftProcOut =
    abi_fn!(fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32);
type FnBufLock = abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32);
type FnBufUnlock = abi_fn!(fn(*mut MfComObject) -> i32);
type FnBufSetLen = abi_fn!(fn(*mut MfComObject, u32) -> i32);
type FnSmpAddBuf = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);

unsafe fn vslot<F: Copy>(obj: *mut MfComObject, index: usize) -> F {
    let vtbl = *(obj as *const *const *const c_void);
    let fptr = *vtbl.add(index);
    std::mem::transmute_copy(&fptr)
}

unsafe fn release_com(obj: *mut MfComObject) {
    if !obj.is_null() {
        let rel: FnRelease = vslot(obj, 2);
        let _ = rel(obj);
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    fn bytes_up_to(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut buf = vec![0u8; len];
        self.fill_bytes(&mut buf);
        buf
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
        .expect("spawn 1 MiB stack worker thread");
    handle.join().expect("1 MiB stack worker thread panicked");
}

struct MftHarness {
    mft: *mut MfComObject,
}

impl MftHarness {
    fn open_video(
        platform: &MfPlatformState,
        input_subtype: Guid,
        user_data: &[u8],
    ) -> Option<Self> {
        let in_info = MftRegisterTypeInfo {
            guid_major_type: MF_MEDIA_TYPE_VIDEO,
            guid_subtype: input_subtype,
        };
        let mut acts: *mut *mut MfComObject = ptr::null_mut();
        let mut count: u32 = 0;
        let hr = unsafe {
            mft_enum_ex_with_platform(
                platform,
                MFT_CATEGORY_VIDEO_DECODER,
                MFT_ENUM_FLAG_ALL,
                &in_info,
                ptr::null(),
                &mut acts,
                &mut count,
            )
        };
        if hr != S_OK || count == 0 || acts.is_null() {
            return None;
        }
        let act = unsafe { *acts };
        let mut mft_raw: *mut c_void = ptr::null_mut();
        let hr_act = unsafe {
            let activate: FnActActivate = vslot(act, 33);
            activate(act, &IID_IMF_TRANSFORM, &mut mft_raw)
        };
        for i in 0..count as usize {
            unsafe { release_com(*acts.add(i)) };
        }
        unsafe { mf_task_mem_free(acts.cast()) };
        if hr_act != S_OK || mft_raw.is_null() {
            return None;
        }
        let mft = mft_raw.cast::<MfComObject>();

        let mut in_mt = ptr::null_mut();
        let mut out_mt = ptr::null_mut();
        unsafe {
            if platform.create_media_type(&mut in_mt) == S_OK && !in_mt.is_null() {
                if let Some(store) = (*in_mt).as_attributes_store() {
                    let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
                    let _ = store.set_guid(MF_MT_SUBTYPE, input_subtype);
                    let _ = store.set_u64(MF_MT_FRAME_SIZE, (64u64 << 32) | 64u64);
                    let _ = store.set_u64(MF_MT_FRAME_RATE, (30u64 << 32) | 1u64);
                    if !user_data.is_empty() {
                        let _ = store.set_blob(MF_MT_USER_DATA, user_data);
                    }
                }
            }
            if platform.create_media_type(&mut out_mt) == S_OK && !out_mt.is_null() {
                if let Some(store) = (*out_mt).as_attributes_store() {
                    let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
                    let _ = store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_NV12);
                    let _ = store.set_u64(MF_MT_FRAME_SIZE, (64u64 << 32) | 64u64);
                }
            }
            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            if !in_mt.is_null() {
                let _ = set_in(mft, 0, in_mt, 0);
                release_com(in_mt);
            }
            if !out_mt.is_null() {
                let _ = set_out(mft, 0, out_mt, 0);
                release_com(out_mt);
            }
        }
        Some(Self { mft })
    }

    fn open_opus(platform: &MfPlatformState, opus_head: &[u8]) -> Option<Self> {
        let in_info = MftRegisterTypeInfo {
            guid_major_type: MF_MEDIA_TYPE_AUDIO,
            guid_subtype: MF_AUDIO_FORMAT_OPUS,
        };
        let mut acts: *mut *mut MfComObject = ptr::null_mut();
        let mut count: u32 = 0;
        let hr = unsafe {
            mft_enum_ex_with_platform(
                platform,
                MFT_CATEGORY_AUDIO_DECODER,
                MFT_ENUM_FLAG_ALL,
                &in_info,
                ptr::null(),
                &mut acts,
                &mut count,
            )
        };
        if hr != S_OK || count == 0 || acts.is_null() {
            return None;
        }
        let act = unsafe { *acts };
        let mut mft_raw: *mut c_void = ptr::null_mut();
        let hr_act = unsafe {
            let activate: FnActActivate = vslot(act, 33);
            activate(act, &IID_IMF_TRANSFORM, &mut mft_raw)
        };
        for i in 0..count as usize {
            unsafe { release_com(*acts.add(i)) };
        }
        unsafe { mf_task_mem_free(acts.cast()) };
        if hr_act != S_OK || mft_raw.is_null() {
            return None;
        }
        let mft = mft_raw.cast::<MfComObject>();

        let mut in_mt = ptr::null_mut();
        let mut out_mt = ptr::null_mut();
        unsafe {
            if platform.create_media_type(&mut in_mt) == S_OK && !in_mt.is_null() {
                if let Some(store) = (*in_mt).as_attributes_store() {
                    let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
                    let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS);
                    let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 2);
                    let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
                    if !opus_head.is_empty() {
                        let _ = store.set_blob(MF_MT_USER_DATA, opus_head);
                    }
                }
            }
            if platform.create_media_type(&mut out_mt) == S_OK && !out_mt.is_null() {
                if let Some(store) = (*out_mt).as_attributes_store() {
                    let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
                    let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_FLOAT);
                    let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 2);
                    let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
                    let _ = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, 32);
                }
            }
            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            if !in_mt.is_null() {
                let _ = set_in(mft, 0, in_mt, 0);
                release_com(in_mt);
            }
            if !out_mt.is_null() {
                let _ = set_out(mft, 0, out_mt, 0);
                release_com(out_mt);
            }
        }
        Some(Self { mft })
    }

    fn feed_and_pull(&self, platform: &MfPlatformState, payload: &[u8]) {
        let mut buf = ptr::null_mut();
        let mut sample = ptr::null_mut();
        unsafe {
            if platform.create_memory_buffer(payload.len().max(1) as u32, &mut buf) != S_OK
                || buf.is_null()
            {
                return;
            }
            if platform.create_sample(&mut sample) != S_OK || sample.is_null() {
                release_com(buf);
                return;
            }
            let lock: FnBufLock = vslot(buf, 3);
            let unlock: FnBufUnlock = vslot(buf, 4);
            let set_len: FnBufSetLen = vslot(buf, 6);
            let mut ptr_out: *mut u8 = ptr::null_mut();
            let mut max_len = 0u32;
            let mut cur_len = 0u32;
            if lock(buf, &mut ptr_out, &mut max_len, &mut cur_len) == S_OK && !ptr_out.is_null() {
                if !payload.is_empty() && (max_len as usize) >= payload.len() {
                    ptr::copy_nonoverlapping(payload.as_ptr(), ptr_out, payload.len());
                    let _ = set_len(buf, payload.len() as u32);
                }
                let _ = unlock(buf);
            }
            let add_buf: FnSmpAddBuf = vslot(sample, 42);
            let _ = add_buf(sample, buf);

            let proc_in: FnMftProcIn = vslot(self.mft, 24);
            let _ = proc_in(self.mft, 0, sample, 0);

            let mut out_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            let proc_out: FnMftProcOut = vslot(self.mft, 25);
            let _ = proc_out(self.mft, 0, 1, &mut out_buf, &mut status);
            if !out_buf.p_sample.is_null() {
                release_com(out_buf.p_sample);
            }
            if !out_buf.p_events.is_null() {
                release_com(out_buf.p_events.cast());
            }

            release_com(sample);
            release_com(buf);
        }
    }

    fn flush(&self) {
        unsafe {
            let proc_msg: FnMftProcMsg = vslot(self.mft, 23);
            let _ = proc_msg(self.mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
        }
    }
}

impl Drop for MftHarness {
    fn drop(&mut self) {
        unsafe { release_com(self.mft) };
    }
}

fn build_seed_ebml(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = vec![
        0x1A, 0x45, 0xDF, 0xA3, 0x84, 0x42, 0x86, 0x81, 0x01, 0x18, 0x53, 0x80, 0x67, 0x01, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x1F, 0x43, 0xB6, 0x75, 0xA0, 0xA3, 0x90, 0x81, 0x00,
        0x00,
    ];
    let flags = (rng.next_u8() & 0x06) | 0x80;
    out.push(flags);
    out.extend_from_slice(&rng.bytes_up_to(96));
    out
}

fn build_seed_mp4(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::with_capacity(160);
    out.extend_from_slice(&20u32.to_be_bytes());
    out.extend_from_slice(b"ftypisom\0\0\x02\0isom");
    let body = rng.bytes_up_to(128);
    let moov_sz = (8 + body.len()) as u32;
    out.extend_from_slice(&moov_sz.to_be_bytes());
    out.extend_from_slice(b"moov");
    out.extend_from_slice(&body);
    out
}

fn build_seed_av1_obu(rng: &mut SplitMix64, payload: &[u8]) -> Vec<u8> {
    // OBU_TEMPORAL_DELIMITER + OBU_SEQUENCE_HEADER + OBU_FRAME with mutated payload
    let mut out = vec![
        0x12, 0x00, // OBU_TEMPORAL_DELIMITER (has_size=1, size=0)
        0x0A, 0x04, 0x00, 0x00, 0x00, 0x00, // OBU_SEQUENCE_HEADER (mutated below)
    ];
    if let Some(b) = payload.first() {
        out[4] = *b & 0x1F;
    }
    if let Some(b) = payload.get(1) {
        out[5] = *b;
    }
    let body_len = payload.len().min(120);
    // OBU_FRAME (type=6 -> (6<<3)|2 = 0x32)
    out.push(0x32);
    out.push(body_len as u8);
    out.extend_from_slice(&payload[..body_len]);
    let _ = rng.next_u8();
    out
}

fn build_seed_vp9_frame(rng: &mut SplitMix64, payload: &[u8]) -> Vec<u8> {
    // Frame marker 0b10, profile 0/2, keyframe bit, sync code 0x49 0x83 0x42
    let mut out = Vec::with_capacity(payload.len() + 8);
    let profile_bits = if (rng.next_u8() & 1) == 0 { 0x80 } else { 0xA0 };
    out.push(profile_bits | (rng.next_u8() & 0x0F));
    out.extend_from_slice(&[0x49, 0x83, 0x42]);
    out.extend_from_slice(payload);
    out
}

fn build_seed_opus_packet(rng: &mut SplitMix64, payload: &[u8]) -> Vec<u8> {
    // Valid Opus TOC byte covering SILK (0..11), Hybrid (12..15), CELT (16..31), stereo & frame codes 0..3
    let cfg = rng.next_u8() & 0x1F;
    let s = (rng.next_u8() & 1) << 2;
    let c = rng.next_u8() & 0x03;
    let toc = (cfg << 3) | s | c;
    let mut out = Vec::with_capacity(payload.len() + 1);
    out.push(toc);
    out.extend_from_slice(payload);
    out
}

fn build_seed_opus_head() -> Vec<u8> {
    let mut h = b"OpusHead".to_vec();
    h.push(1);
    h.push(2);
    h.extend_from_slice(&312u16.to_le_bytes());
    h.extend_from_slice(&48_000u32.to_le_bytes());
    h.extend_from_slice(&0i16.to_le_bytes());
    h.push(0);
    h
}

#[test]
fn entry953_codecs_media_1mib_stack_adversarial_fuzz_1200_cases() {
    run_on_1mib_stack("entry953-codecs-media-fuzz", || {
        let mut rng = SplitMix64::new(0x0953_C0DE_C500_F022);
        let platform = MfPlatformState::new();

        let h264_mft = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_H264, &[]);
        let hevc_mft = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_HEVC, &[]);
        let vp9_mft = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_VP90, &[]);
        let av1_mft = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_AV01, &[]);
        let opus_mft = MftHarness::open_opus(&platform, &build_seed_opus_head());

        let mut h264_dec = H264Decoder::new();
        let aac_cfg = AudioSpecificConfig::parse(&[0x11, 0x90]).expect("valid AAC-LC 48kHz stereo");
        let mut aac_dec = AacDecoder::new(aac_cfg);
        let mut mp3_dec = Mp3Decoder::new();
        let mut adpcm_out = Vec::new();

        for case in 0..FUZZ_CASES {
            let raw = rng.bytes_up_to(256);

            // 1. H.264 direct parser + decoder + MFT
            let _ = is_annex_b_h264_bytes(&raw);
            let _ = split_annex_b_nals(&raw);
            let _ = split_length_prefixed_nals(&raw, 1 + rng.next_usize(4));
            let _ = parse_mp4_colr_box(&raw);
            let _ = parse_mp4_clli_box(&raw);
            let _ = parse_mp4_mdcv_box(&raw);
            if case % 3 == 0 {
                let mut annex_b = vec![0x00, 0x00, 0x00, 0x01];
                annex_b.extend_from_slice(&raw);
                let _ = parse_annex_b_h264(&annex_b);
                let _ = h264_dec.decode_annex_b_au(&annex_b);
                if let Some(mft) = &h264_mft {
                    mft.feed_and_pull(&platform, &annex_b);
                }
            } else {
                let _ = h264_dec.decode_avcc_au(&raw, 4);
            }

            // 2. HEVC / VP9 / AV1 / Opus MFT decoders on 1 MiB stack
            match case % 4 {
                0 => {
                    if let Some(mft) = &hevc_mft {
                        let mut annex_b = vec![0x00, 0x00, 0x00, 0x01];
                        if case % 8 == 0 {
                            // HEVC VPS/SPS/PPS/IDR NAL header prefix
                            let nal_types = [32u8, 33, 34, 19, 1];
                            let nt = nal_types[rng.next_usize(nal_types.len())];
                            annex_b.push(nt << 1);
                            annex_b.push(0x01);
                        }
                        annex_b.extend_from_slice(&raw);
                        mft.feed_and_pull(&platform, &annex_b);
                        if case % 32 == 0 {
                            mft.flush();
                        }
                    }
                }
                1 => {
                    if let Some(mft) = &vp9_mft {
                        let pkt = if case % 8 == 1 {
                            build_seed_vp9_frame(&mut rng, &raw)
                        } else {
                            raw.clone()
                        };
                        mft.feed_and_pull(&platform, &pkt);
                        if case % 32 == 1 {
                            mft.flush();
                        }
                    }
                }
                2 => {
                    if let Some(mft) = &av1_mft {
                        let pkt = if case % 8 == 2 {
                            build_seed_av1_obu(&mut rng, &raw)
                        } else {
                            raw.clone()
                        };
                        mft.feed_and_pull(&platform, &pkt);
                        if case % 32 == 2 {
                            mft.flush();
                        }
                    }
                }
                _ => {
                    if let Some(mft) = &opus_mft {
                        let pkt = build_seed_opus_packet(&mut rng, &raw);
                        mft.feed_and_pull(&platform, &pkt);
                        if case % 32 == 3 {
                            mft.flush();
                        }
                    }
                }
            }

            // 3. Container demuxers: MP4, Y4M, EBML/WebM, AVI, Ogg/FLAC
            if case % 2 == 0 {
                let mp4 = build_seed_mp4(&mut rng);
                let _ = is_mp4_bytes(&mp4);
                let _ = parse_mp4(&mp4);
                let _ = extract_mp4_aac_configs(&mp4);
            } else {
                let _ = parse_mp4(&raw);
            }

            let _ = is_y4m_bytes(&raw);
            let _ = parse_y4m(&raw);

            let _ = read_ebml_id(&raw, rng.next_usize(raw.len().saturating_add(1)));
            let _ = read_ebml_size(&raw, rng.next_usize(raw.len().saturating_add(1)));
            if case % 2 == 0 {
                let ebml = build_seed_ebml(&mut rng);
                let _ = is_ebml_bytes(&ebml);
                let _ = parse_ebml(&ebml);
            } else {
                let _ = parse_ebml(&raw);
            }

            let _ = is_avi_bytes(&raw);
            let _ = parse_avi(&raw);

            let _ = is_flac_bytes(&raw);
            let _ = is_ogg_bytes(&raw);
            let _ = parse_flac_streaminfo(&raw);
            let _ = parse_flac(&raw);
            let _ = parse_ogg(&raw);

            // 4. Audio codecs: AAC-LC, MP3, Vorbis, ADPCM
            let _ = is_adts_aac_bytes(&raw);
            let _ = AudioSpecificConfig::parse(&raw);
            let _ = parse_aac_user_data(&raw);
            let _ = parse_adts_aac(&raw);
            let _ = aac_dec.decode_raw_data_block_f64(&raw);

            let _ = is_mp3_bytes(&raw);
            let _ = skip_id3v2_tags(&raw);
            let _ = strip_id3v1_end(&raw, 0);
            let _ = parse_mp3(&raw);
            let _ = mp3_dec.decode_frame_f64(&raw);

            let _ = parse_vorbis_id_header(&raw);
            let _ = parse_vorbis_comment_header(&raw);
            let _ = unpack_vorbis_headers_blob(&raw);

            let channels = (rng.next_u8() % 3) as u16;
            adpcm_out.clear();
            let _ = decode_ms_adpcm_block(&raw, channels, 256, &[(256, 0)], &mut adpcm_out);
            adpcm_out.clear();
            let _ = decode_ima_adpcm_block(&raw, channels, 256, &mut adpcm_out);
            let fmt_tag = match case % 4 {
                0 => 0x0002u16,
                1 => 0x0011u16,
                2 => 0x0006u16,
                _ => 0x0007u16,
            };
            let _ = ParsedCompressedWav::parse_chunks(fmt_tag, &raw, &raw, Some(64));

            // 5. Video color converter & FP16 conversion
            let f32_val = f32::from_bits(rng.next_u32());
            let _ = f32_to_f16_bits(f32_val);
            if case % 8 == 0 {
                let _ = convert_video_frame(
                    &raw,
                    rng.next_u32() % 16,
                    rng.next_u32() % 16,
                    VideoPixelFormat::Nv12,
                    (rng.next_u32() % 64) as i32,
                    VideoPixelFormat::Argb32,
                    ColorConvertOptions::default(),
                );
            }
        }
    });
}
