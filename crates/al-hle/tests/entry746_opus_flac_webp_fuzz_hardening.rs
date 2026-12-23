//! Entry #746: M13 hardening & 3x 1,000-case deterministic fuzz harnesses for:
//! - Opus/CELT (`mfplat_opus`, `mfplat_opus_celt`): TOC/packet/SILK/CELT range-coder decoder
//!   exercised via the Media Foundation Opus audio decoder MFT (`IMFTransform`)
//! - Ogg/FLAC (`mfplat_ogg_flac`): Ogg page framing + FLAC STREAMINFO/frame/Rice/LPC decoder
//! - WebP/VP8/VP8L (`wic_webp`, `wic_webp_vp8`): RIFF/VP8X/ALPH/ANIM/ANMF + VP8L + VP8 decoders
//!   exercised via WIC (`decode_image_frames_with_dpi`)
//!
//! Strictly CPU-only, offline, zero external crates, zero panics on arbitrary
//! malformed bitstreams, hostile headers, or corrupt container configs.

use al_hle::d3d12_com::{Guid, S_OK};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM,
    MF_MEDIA_TYPE_AUDIO, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
};
use al_hle::mfplat_ebml::MF_AUDIO_FORMAT_OPUS;
use al_hle::mfplat_mft::{
    mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
    MFT_CATEGORY_AUDIO_DECODER, MFT_ENUM_FLAG_ALL, MFT_MESSAGE_COMMAND_FLUSH,
    MF_E_TRANSFORM_NEED_MORE_INPUT,
};
use al_hle::mfplat_ogg_flac::{
    decode_flac_frame, flac_crc16, flac_crc8, is_flac_bytes, is_ogg_bytes, ogg_page_crc32,
    parse_flac, parse_flac_streaminfo, parse_ogg, DecodedFlacFrame, FlacOutputFormat,
    FlacStreamInfo, ParsedFlac,
};
use al_hle::wic_com::decode_image_frames_with_dpi;
use std::ffi::c_void;
use std::ptr;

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
type FnSmpSetTime = abi_fn!(fn(*mut MfComObject, i64) -> i32);
type FnSmpSetDur = abi_fn!(fn(*mut MfComObject, i64) -> i32);
type FnSmpGetBuf = abi_fn!(fn(*mut MfComObject, *mut *mut MfComObject) -> i32);

unsafe fn vslot<F: Copy>(obj: *mut MfComObject, index: usize) -> F {
    let vtbl = *(obj as *const *const *const c_void);
    let fptr = *vtbl.add(index);
    std::mem::transmute_copy(&fptr)
}

unsafe fn release_obj(obj: *mut MfComObject) {
    if !obj.is_null() {
        let rel: FnRelease = vslot(obj, 2);
        rel(obj);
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

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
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

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        out
    }

    fn next_bytes_range(&mut self, min_len: usize, span: usize) -> Vec<u8> {
        let len = min_len + self.next_usize(span);
        self.next_bytes(len)
    }
}

// ============================================================================
// Harness 1: Opus / CELT MFT (1,000 structured + mutated cases + regressions)
// ============================================================================

struct OpusMftHarness {
    plat: MfPlatformState,
    mft: *mut MfComObject,
}

impl OpusMftHarness {
    unsafe fn create(channels: u32, float_out: bool, user_data: Option<&[u8]>) -> Self {
        let plat = MfPlatformState::new();
        let in_info = MftRegisterTypeInfo {
            guid_major_type: MF_MEDIA_TYPE_AUDIO,
            guid_subtype: MF_AUDIO_FORMAT_OPUS,
        };
        let mut acts = ptr::null_mut();
        let mut cnt = 0u32;
        assert_eq!(
            mft_enum_ex_with_platform(
                &plat,
                MFT_CATEGORY_AUDIO_DECODER,
                MFT_ENUM_FLAG_ALL,
                &in_info,
                ptr::null(),
                &mut acts,
                &mut cnt,
            ),
            S_OK
        );
        assert!(cnt >= 1 && !acts.is_null());
        let act = *acts;
        let activate: FnActActivate = vslot(act, 33);
        let mut mft_raw: *mut c_void = ptr::null_mut();
        assert_eq!(activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
        let mft: *mut MfComObject = mft_raw.cast();
        for i in 0..cnt as usize {
            release_obj(*acts.add(i));
        }
        mf_task_mem_free(acts.cast());

        let mut in_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
        if let Some(st) = (*in_mt).as_attributes_store() {
            let _ = st.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
            let _ = st.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS);
            let _ = st.set_u32(MF_MT_AUDIO_NUM_CHANNELS, channels);
            let _ = st.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
            if let Some(ud) = user_data {
                let _ = st.set_blob(MF_MT_USER_DATA, ud);
            }
        }
        let set_in: FnMftSetType = vslot(mft, 15);
        assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
        release_obj(in_mt);

        let mut out_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
        if let Some(st) = (*out_mt).as_attributes_store() {
            let _ = st.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
            let _ = st.set_guid(
                MF_MT_SUBTYPE,
                if float_out {
                    MF_AUDIO_FORMAT_FLOAT
                } else {
                    MF_AUDIO_FORMAT_PCM
                },
            );
            let _ = st.set_u32(MF_MT_AUDIO_NUM_CHANNELS, channels);
            let _ = st.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
            let _ = st.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, if float_out { 32 } else { 16 });
        }
        let set_out: FnMftSetType = vslot(mft, 16);
        assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
        release_obj(out_mt);

        Self { plat, mft }
    }

    unsafe fn feed_and_drain(&self, bytes: &[u8], ts: i64, float_out: bool) {
        let mut buf = ptr::null_mut();
        assert_eq!(
            self.plat
                .create_memory_buffer(bytes.len().max(1) as u32, &mut buf),
            S_OK
        );
        let buf_lock: FnBufLock = vslot(buf, 3);
        let buf_unlock: FnBufUnlock = vslot(buf, 4);
        let buf_set_len: FnBufSetLen = vslot(buf, 6);
        let mut p = ptr::null_mut();
        let mut max_len = 0;
        assert_eq!(buf_lock(buf, &mut p, &mut max_len, ptr::null_mut()), S_OK);
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        }
        assert_eq!(buf_set_len(buf, bytes.len() as u32), S_OK);
        assert_eq!(buf_unlock(buf), S_OK);

        let mut smp = ptr::null_mut();
        assert_eq!(self.plat.create_sample(&mut smp), S_OK);
        let smp_add: FnSmpAddBuf = vslot(smp, 42);
        let smp_time: FnSmpSetTime = vslot(smp, 36);
        let smp_dur: FnSmpSetDur = vslot(smp, 38);
        assert_eq!(smp_add(smp, buf), S_OK);
        smp_time(smp, ts);
        smp_dur(smp, 200_000);
        release_obj(buf);

        let proc_in: FnMftProcIn = vslot(self.mft, 24);
        let _ = proc_in(self.mft, 0, smp, 0);
        release_obj(smp);

        let proc_out: FnMftProcOut = vslot(self.mft, 25);
        for _ in 0..4 {
            let mut ob = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            let hr = proc_out(self.mft, 0, 1, &mut ob, &mut status);
            if hr == S_OK && !ob.p_sample.is_null() {
                if float_out {
                    let get_buf: FnSmpGetBuf = vslot(ob.p_sample, 41);
                    let mut obuf = ptr::null_mut();
                    if get_buf(ob.p_sample, &mut obuf) == S_OK && !obuf.is_null() {
                        let lock: FnBufLock = vslot(obuf, 3);
                        let unlock: FnBufUnlock = vslot(obuf, 4);
                        let (mut op, mut om, mut oc) = (ptr::null_mut(), 0u32, 0u32);
                        if lock(obuf, &mut op, &mut om, &mut oc) == S_OK && !op.is_null() {
                            let raw = std::slice::from_raw_parts(op, oc as usize);
                            for chunk in raw.chunks_exact(4) {
                                let v =
                                    f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                assert!(v.is_finite(), "non-finite Opus PCM float output");
                            }
                            unlock(obuf);
                        }
                        release_obj(obuf);
                    }
                }
                release_obj(ob.p_sample);
            } else if hr == MF_E_TRANSFORM_NEED_MORE_INPUT || hr != S_OK {
                if !ob.p_sample.is_null() {
                    release_obj(ob.p_sample);
                }
                break;
            }
        }
    }

    unsafe fn flush(&self) {
        let proc_msg: FnMftProcMsg = vslot(self.mft, 23);
        let _ = proc_msg(self.mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
    }
}

impl Drop for OpusMftHarness {
    fn drop(&mut self) {
        unsafe {
            release_obj(self.mft);
        }
    }
}

#[test]
fn entry746_opus_celt_1000_case_fuzz_hardening() {
    unsafe {
        let mono_mft = OpusMftHarness::create(1, true, None);
        let stereo_mft = OpusMftHarness::create(2, true, None);
        let pcm16_mft = OpusMftHarness::create(2, false, None);

        // Regression 1: Code 3 VBR + padding where padding shrinks `end` so `parse_frame_len`
        // would previously advance `pos` past `end` and panic on `end - pos`.
        let vbr_pad_underflow = [0x03u8, 0xC2, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00];
        stereo_mft.feed_and_drain(&vbr_pad_underflow, 0, true);

        // Regression 2: Code 3 with long 0xFF padding chain.
        let mut long_pad = vec![0x03u8, 0x41];
        long_pad.resize(512, 0xFF);
        mono_mft.feed_and_drain(&long_pad, 0, true);

        // Regression 3: CELT transient + negative tf_change (deinterleave_hadamard non-pow2 eff_b).
        for seed in 0u64..32 {
            let mut rng = SplitMix64::new(0xCE17_7460 + seed);
            let mut pkt = vec![0xFCu8, (seed & 0x0F) as u8, ((seed >> 4) & 0x0F) as u8];
            pkt.extend_from_slice(&rng.next_bytes(48));
            stereo_mft.feed_and_drain(&pkt, (seed as i64) * 200_000, true);
        }

        // 1,000 deterministic SplitMix64 structured + mutated Opus/CELT cases.
        let mut rng = SplitMix64::new(0x0746_0001_0A55_CE17);
        for case in 0..1000usize {
            if case % 50 == 0 {
                mono_mft.flush();
                stereo_mft.flush();
                pcm16_mft.flush();
            }
            let ts = (case as i64) * 200_000;
            match case % 6 {
                0 => {
                    // Single-frame (code 0) across all 32 configs (SILK/Hybrid/CELT), mono/stereo.
                    let config = (rng.next_u8() & 0x1F) << 3;
                    let stereo = (rng.next_u8() & 1) << 2;
                    let mut pkt = vec![config | stereo];
                    pkt.extend_from_slice(&rng.next_bytes_range(0, 120));
                    if case % 12 == 0 {
                        mono_mft.feed_and_drain(&pkt, ts, true);
                    } else {
                        stereo_mft.feed_and_drain(&pkt, ts, true);
                    }
                }
                1 => {
                    // Code 1 & Code 2 multi-frame packets.
                    let toc = (rng.next_u8() & 0xFC) | (1 + (rng.next_u8() & 1));
                    let mut pkt = vec![toc];
                    pkt.extend_from_slice(&rng.next_bytes_range(0, 160));
                    stereo_mft.feed_and_drain(&pkt, ts, true);
                }
                2 => {
                    // Code 3 (CBR/VBR + optional padding + arbitrary frame count 0..63).
                    let toc = (rng.next_u8() & 0xFC) | 0x03;
                    let count_byte = rng.next_u8();
                    let mut pkt = vec![toc, count_byte];
                    pkt.extend_from_slice(&rng.next_bytes_range(0, 200));
                    mono_mft.feed_and_drain(&pkt, ts, true);
                }
                3 => {
                    // CELT-heavy transient/stereo/split/anti-collapse packets.
                    let cfg = 16 + (rng.next_u8() & 0x0F);
                    let stereo = (rng.next_u8() & 1) << 2;
                    let len = 4 + rng.next_usize(140);
                    let mut pkt = Vec::with_capacity(1 + len);
                    pkt.push((cfg << 3) | stereo);
                    if (case & 1) == 0 {
                        pkt.push(rng.next_u8() & 0x1F);
                        pkt.extend_from_slice(&rng.next_bytes(len - 1));
                    } else {
                        pkt.extend_from_slice(&rng.next_bytes(len));
                    }
                    pcm16_mft.feed_and_drain(&pkt, ts, false);
                }
                4 => {
                    // Mutated OpusHead user_data configuration + packet decode.
                    let mut head = Vec::from(&b"OpusHead"[..]);
                    head.extend_from_slice(&rng.next_bytes_range(0, 40));
                    let tmp = OpusMftHarness::create(2, true, Some(&head));
                    let pkt = rng.next_bytes_range(1, 64);
                    tmp.feed_and_drain(&pkt, ts, true);
                }
                _ => {
                    // Completely arbitrary raw bytes.
                    let pkt = rng.next_bytes_range(0, 96);
                    mono_mft.feed_and_drain(&pkt, ts, true);
                }
            }
        }
    }
}

// ============================================================================
// Harness 2: Ogg / FLAC (1,000 structured + mutated cases + regressions)
// ============================================================================

fn build_flac_streaminfo_block(
    min_blk: u16,
    max_blk: u16,
    sample_rate: u32,
    channels: u16,
    bps: u16,
    total_samples: u64,
) -> [u8; 34] {
    let mut b = [0u8; 34];
    b[0..2].copy_from_slice(&min_blk.to_be_bytes());
    b[2..4].copy_from_slice(&max_blk.to_be_bytes());
    let packed: u64 = ((u64::from(sample_rate) & 0xF_FFFF) << 44)
        | ((u64::from(channels.saturating_sub(1)) & 0x7) << 41)
        | ((u64::from(bps.saturating_sub(1)) & 0x1F) << 36)
        | (total_samples & 0xF_FFFF_FFFF);
    b[10..18].copy_from_slice(&packed.to_be_bytes());
    b
}

fn build_valid_crc_flac_frame(
    b2: u8,
    b3: u8,
    extra_hdr: &[u8],
    subframe_payload: &[u8],
) -> Vec<u8> {
    let mut frame = Vec::with_capacity(8 + extra_hdr.len() + subframe_payload.len());
    frame.push(0xFF);
    frame.push(0xF8);
    frame.push(b2);
    frame.push(b3 & 0xFE);
    frame.push(0x00); // UTF-8 coded frame number 0
    frame.extend_from_slice(extra_hdr);
    let crc8 = flac_crc8(&frame);
    frame.push(crc8);
    frame.extend_from_slice(subframe_payload);
    let crc16 = flac_crc16(&frame);
    frame.extend_from_slice(&crc16.to_be_bytes());
    frame
}

fn build_ogg_page(flags: u8, granule: u64, serial: u32, seq: u32, segments: &[&[u8]]) -> Vec<u8> {
    let mut seg_table = Vec::new();
    let mut body = Vec::new();
    for seg in segments {
        let mut rem = *seg;
        loop {
            let take = rem.len().min(255);
            seg_table.push(take as u8);
            body.extend_from_slice(&rem[..take]);
            rem = &rem[take..];
            if take < 255 {
                break;
            }
        }
    }
    let mut page = Vec::with_capacity(27 + seg_table.len() + body.len());
    page.extend_from_slice(b"OggS");
    page.push(0);
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes());
    page.push(seg_table.len() as u8);
    page.extend_from_slice(&seg_table);
    page.extend_from_slice(&body);
    let crc = ogg_page_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

#[test]
fn entry746_ogg_flac_1000_case_fuzz_hardening() {
    // Regression 1: decode_flac_frame with invalid FlacStreamInfo (sample_rate=0, bps=0, OOB frame_start).
    let bad_info = FlacStreamInfo {
        min_block_size: 16,
        max_block_size: 16,
        min_frame_size: 0,
        max_frame_size: 0,
        sample_rate: 0,
        channels: 0,
        bits_per_sample: 0,
        total_samples: 0,
    };
    assert!(decode_flac_frame(&[0xFF, 0xF8, 0x19, 0x08], 0, &bad_info, 0).is_err());
    assert!(decode_flac_frame(&[0xFF, 0xF8, 0x19, 0x08], usize::MAX, &bad_info, 0).is_err());

    // Regression 2: Mid-Side stereo decorrelation with extreme 32-bit + wasted_bits values
    // (must not panic on i64 overflow).
    {
        let info = FlacStreamInfo {
            min_block_size: 16,
            max_block_size: 16,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate: 44_100,
            channels: 2,
            bits_per_sample: 32,
            total_samples: 16,
        };
        let subframe_bytes = [
            0x00u8, 0x80, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,
        ];
        let frame = build_valid_crc_flac_frame(0x69, 0xAE, &[15], &subframe_bytes);
        let _ = decode_flac_frame(&frame, 0, &info, 0);
    }

    // Regression 3: ParsedFlac::seek_frame(-1) returns 0 (not EOS), and encode_frame_bytes
    // handles OOB frame_idx and invalid bits_per_sample without panicking.
    {
        let flac = ParsedFlac {
            info: FlacStreamInfo {
                min_block_size: 16,
                max_block_size: 16,
                min_frame_size: 0,
                max_frame_size: 0,
                sample_rate: 48_000,
                channels: 1,
                bits_per_sample: 0,
                total_samples: 16,
            },
            frames: vec![DecodedFlacFrame {
                start_sample: 0,
                sample_count: 16,
                timestamp_100ns: 0,
                duration_100ns: 3333,
                interleaved_i32: vec![0; 16],
            }],
            total_decoded_samples: 16,
            duration_100ns: 3333,
        };
        assert_eq!(flac.seek_frame(-1), 0);
        assert_eq!(flac.seek_frame(i64::MIN), 0);
        assert!(flac
            .encode_frame_bytes(99, FlacOutputFormat::Pcm16)
            .is_empty());
        assert!(!flac
            .encode_frame_bytes(0, FlacOutputFormat::Float32)
            .is_empty());
        assert!(!flac
            .encode_frame_bytes(0, FlacOutputFormat::Pcm16)
            .is_empty());
        assert!(!flac
            .encode_frame_bytes(0, FlacOutputFormat::Pcm32)
            .is_empty());
    }

    // Regression 4: Ogg page with 255 zero-length segments must not panic or hang.
    {
        let empty_segs: Vec<&[u8]> = vec![&[]; 255];
        let p0 = build_ogg_page(0x02, 0, 1, 0, &empty_segs);
        assert!(parse_ogg(&p0).is_err());
    }

    // 1,000 deterministic SplitMix64 structured + mutated Ogg/FLAC cases.
    let mut rng = SplitMix64::new(0x0746_0002_066F_1AC0);
    let si_mono = build_flac_streaminfo_block(16, 4096, 44_100, 1, 16, 0);
    let si_stereo = build_flac_streaminfo_block(16, 4096, 48_000, 2, 16, 0);

    for case in 0..1000usize {
        match case % 6 {
            0 => {
                // CRC-repaired native FLAC stream with fuzzed subframe bits (CONSTANT/VERBATIM/FIXED/LPC/Rice).
                let stereo = (case & 1) != 0;
                let si = if stereo { &si_stereo } else { &si_mono };
                let mut stream = Vec::from(&b"fLaC"[..]);
                stream.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
                stream.extend_from_slice(si);
                let blk_code = match rng.next_u8() % 4 {
                    0 => 0x60,
                    1 => 0x10,
                    2 => 0x80,
                    _ => 0x20,
                };
                let b2 = blk_code | (if stereo { 0x0A } else { 0x09 });
                let ch_assign = if stereo {
                    match rng.next_u8() % 4 {
                        0 => 0x10,
                        1 => 0x80,
                        2 => 0x90,
                        _ => 0xA0,
                    }
                } else {
                    0x00
                };
                let b3 = ch_assign | 0x08;
                let extra = if blk_code == 0x60 {
                    vec![15 + (rng.next_u8() & 0x1F)]
                } else {
                    Vec::new()
                };
                let payload = rng.next_bytes_range(1, 128);
                let frame = build_valid_crc_flac_frame(b2, b3, &extra, &payload);
                stream.extend_from_slice(&frame);
                assert!(is_flac_bytes(&stream));
                if let Ok(parsed) = parse_flac(&stream) {
                    let _ = parsed.seek_frame(-5);
                    let _ = parsed.seek_frame(0);
                    let _ = parsed.seek_frame(parsed.duration_100ns as i64);
                    if !parsed.frames.is_empty() {
                        let _ = parsed.encode_frame_bytes(0, FlacOutputFormat::Pcm16);
                    }
                }
            }
            1 => {
                // Fuzzed FLAC STREAMINFO + metadata block chain.
                let mut stream = Vec::from(&b"fLaC"[..]);
                stream.extend_from_slice(&rng.next_bytes_range(0, 120));
                let _ = parse_flac_streaminfo(&stream);
                let _ = parse_flac(&stream);
            }
            2 => {
                // CRC-repaired Ogg-Opus container with fuzzed OpusHead/OpusTags/audio packets.
                let mut head = Vec::from(&b"OpusHead"[..]);
                head.push(1);
                head.push(1 + (rng.next_u8() & 1));
                head.extend_from_slice(&rng.next_u16().to_le_bytes());
                head.extend_from_slice(&48_000u32.to_le_bytes());
                head.extend_from_slice(&0i16.to_le_bytes());
                head.push(0);
                let mut tags = Vec::from(&b"OpusTags"[..]);
                tags.extend_from_slice(&rng.next_bytes_range(0, 24));
                let pkt = rng.next_bytes_range(1, 64);

                let mut ogg = build_ogg_page(0x02, 0, 0x1234, 0, &[&head]);
                ogg.extend_from_slice(&build_ogg_page(0x00, 0, 0x1234, 1, &[&tags]));
                ogg.extend_from_slice(&build_ogg_page(0x04, rng.next_u64(), 0x1234, 2, &[&pkt]));
                assert!(is_ogg_bytes(&ogg));
                if let Ok(parsed) = parse_ogg(&ogg) {
                    for s in &parsed.streams {
                        assert_eq!(s.seek_cursor(-10), 0);
                        let _ = s.seek_cursor(i64::MAX);
                    }
                }
            }
            3 => {
                // CRC-repaired Ogg-FLAC container with fuzzed mapping header + frames.
                let mut id = Vec::from(&b"\x7fFLAC"[..]);
                id.push(1);
                id.push(0);
                id.extend_from_slice(&0u16.to_be_bytes());
                id.extend_from_slice(b"fLaC");
                id.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
                id.extend_from_slice(&si_mono);
                let payload = rng.next_bytes_range(1, 64);
                let frame = build_valid_crc_flac_frame(0x69, 0x08, &[15], &payload);
                let mut ogg = build_ogg_page(0x02, 0, 0x5678, 0, &[&id]);
                ogg.extend_from_slice(&build_ogg_page(0x04, 16, 0x5678, 1, &[&frame]));
                let _ = parse_ogg(&ogg);
            }
            4 => {
                // CRC-repaired Ogg-Theora and Ogg-Vorbis header/packet fuzzing.
                let mut hdr = if (case & 1) == 0 {
                    Vec::from(&b"\x80theora"[..])
                } else {
                    Vec::from(&b"\x01vorbis"[..])
                };
                hdr.extend_from_slice(&rng.next_bytes_range(40, 32));
                let p1 = rng.next_bytes_range(0, 32);
                let p2 = rng.next_bytes_range(0, 32);
                let mut ogg = build_ogg_page(0x02, 0, 0x9ABC, 0, &[&hdr]);
                ogg.extend_from_slice(&build_ogg_page(
                    0x04,
                    rng.next_u64(),
                    0x9ABC,
                    1,
                    &[&p1, &p2],
                ));
                let _ = parse_ogg(&ogg);
            }
            _ => {
                // Arbitrary mutated bytes fed to both FLAC and Ogg parsers.
                let raw = rng.next_bytes_range(0, 128);
                let _ = parse_flac(&raw);
                let _ = parse_ogg(&raw);
            }
        }
    }
}

// ============================================================================
// Harness 3: WebP RIFF / ALPH / VP8L / VP8 (1,000 cases + regressions)
// ============================================================================

fn wrap_webp_riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = Vec::from(&b"WEBP"[..]);
    for (fourcc, payload) in chunks {
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if (payload.len() & 1) != 0 {
            body.push(0);
        }
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn build_vp8l_header(width: u32, height: u32) -> [u8; 5] {
    let w = width.saturating_sub(1) & 0x3FFF;
    let h = height.saturating_sub(1) & 0x3FFF;
    let packed: u32 = w | (h << 14);
    let b = packed.to_le_bytes();
    [0x2F, b[0], b[1], b[2], b[3]]
}

fn build_vp8_keyframe_header(width: u16, height: u16, first_part_size: u32) -> [u8; 10] {
    let tag = (first_part_size & 0x7_FFFF) << 5;
    let tb = tag.to_le_bytes();
    let wb = (width & 0x3FFF).to_le_bytes();
    let hb = (height & 0x3FFF).to_le_bytes();
    [
        tb[0], tb[1], tb[2], 0x9D, 0x01, 0x2A, wb[0], wb[1], hb[0], hb[1],
    ]
}

#[test]
fn entry746_webp_vp8_vp8l_1000_case_fuzz_hardening() {
    // Regression 1: VP8L meta-prefix (entropy image) requesting huge number of Huffman groups
    // from a tiny bitstream must be rejected immediately without allocating hundreds of MiB.
    {
        let mut bits: u128 = 0;
        let mut nbits: u32 = 0;
        let mut push = |val: u32, count: u32| {
            bits |= u128::from(val) << nbits;
            nbits += count;
        };
        push(0, 1); // no transforms
        push(0, 1); // no color cache
        push(1, 1); // use meta-prefix
        push(0, 3); // hbits = 2
        push(0, 1); // entropy img: no color cache
        for sym in [255u32, 255, 0, 0, 0] {
            push(1, 1);
            push(0, 1);
            if sym > 1 {
                push(1, 1);
                push(sym, 8);
            } else {
                push(0, 1);
                push(sym, 1);
            }
        }
        let byte_len = (nbits as usize).div_ceil(8);
        let mut payload = Vec::from(build_vp8l_header(1, 1));
        payload.extend_from_slice(&bits.to_le_bytes()[..byte_len]);
        let webp = wrap_webp_riff(&[(b"VP8L", &payload)]);
        assert!(decode_image_frames_with_dpi(&webp).is_err());
    }

    // Regression 2: Truncated 10-byte VP8 keyframe claiming 4096x4096 with first_part_size=0 or 2
    // must be rejected cleanly before allocating multi-megabyte YUV/BGRA buffers.
    {
        let vp8_zero = build_vp8_keyframe_header(4096, 4096, 0);
        assert!(decode_image_frames_with_dpi(&wrap_webp_riff(&[(b"VP8 ", &vp8_zero)])).is_err());

        let mut vp8_tiny = Vec::from(build_vp8_keyframe_header(4096, 4096, 2));
        vp8_tiny.extend_from_slice(&[0x00, 0x00]);
        assert!(decode_image_frames_with_dpi(&wrap_webp_riff(&[(b"VP8 ", &vp8_tiny)])).is_err());
    }

    // Regression 3: VP8X + ANIM + >64 ANMF frames must be rejected cleanly.
    {
        let mut vp8x = [0u8; 10];
        vp8x[0] = 0x02;
        let anim = [0u8; 6];
        let anmf = [0u8; 16];
        let mut chunks: Vec<(&[u8; 4], &[u8])> = vec![(b"VP8X", &vp8x), (b"ANIM", &anim)];
        for _ in 0..66 {
            chunks.push((b"ANMF", &anmf));
        }
        assert!(decode_image_frames_with_dpi(&wrap_webp_riff(&chunks)).is_err());
    }

    // 1,000 deterministic SplitMix64 structured + mutated WebP cases.
    let mut rng = SplitMix64::new(0x0746_0003_5745_4250);

    for case in 0..1000usize {
        match case % 6 {
            0 => {
                // VP8L lossless with valid 5-byte header (bounded dims) + fuzzed bitstream.
                let w = 1 + (rng.next_u32() % 64);
                let h = 1 + (rng.next_u32() % 64);
                let mut payload = Vec::from(build_vp8l_header(w, h));
                payload.extend_from_slice(&rng.next_bytes_range(0, 128));
                let webp = wrap_webp_riff(&[(b"VP8L", &payload)]);
                if let Ok((_, frames)) = decode_image_frames_with_dpi(&webp) {
                    for (f, _, _) in frames {
                        assert_eq!(f.pixels.len(), (f.width as usize) * (f.height as usize) * 4);
                    }
                }
            }
            1 => {
                // VP8 lossy with valid 10-byte keyframe header + fuzzed partitions.
                let w = 1 + (rng.next_u16() % 64);
                let h = 1 + (rng.next_u16() % 64);
                let body = rng.next_bytes_range(4, 160);
                let first_part = 1 + (rng.next_u32() % (body.len() as u32));
                let mut payload = Vec::from(build_vp8_keyframe_header(w, h, first_part));
                payload.extend_from_slice(&body);
                let webp = wrap_webp_riff(&[(b"VP8 ", &payload)]);
                if let Ok((_, frames)) = decode_image_frames_with_dpi(&webp) {
                    for (f, _, _) in frames {
                        assert_eq!(f.pixels.len(), (f.width as usize) * (f.height as usize) * 4);
                    }
                }
            }
            2 => {
                // VP8X + ALPH (raw or VP8L-compressed, filters 0..3) + VP8.
                let w = 1 + (rng.next_u16() % 32);
                let h = 1 + (rng.next_u16() % 32);
                let mut vp8x = [0u8; 10];
                vp8x[0] = 0x10;
                let cw = u32::from(w - 1);
                let ch = u32::from(h - 1);
                vp8x[4..7].copy_from_slice(&cw.to_le_bytes()[..3]);
                vp8x[7..10].copy_from_slice(&ch.to_le_bytes()[..3]);

                let mut alph = vec![rng.next_u8()];
                alph.extend_from_slice(&rng.next_bytes_range(0, 128));

                let vp8_body = rng.next_bytes_range(8, 96);
                let fp = 1 + (rng.next_u32() % (vp8_body.len() as u32));
                let mut vp8 = Vec::from(build_vp8_keyframe_header(w, h, fp));
                vp8.extend_from_slice(&vp8_body);

                let webp = wrap_webp_riff(&[(b"VP8X", &vp8x), (b"ALPH", &alph), (b"VP8 ", &vp8)]);
                let _ = decode_image_frames_with_dpi(&webp);
            }
            3 => {
                // VP8X + ANIM + ANMF (lossless or lossy subframe with fuzzed rect/flags).
                let cw = 1 + (rng.next_u32() % 32);
                let ch = 1 + (rng.next_u32() % 32);
                let mut vp8x = [0u8; 10];
                vp8x[0] = 0x02 | 0x10;
                vp8x[4..7].copy_from_slice(&(cw - 1).to_le_bytes()[..3]);
                vp8x[7..10].copy_from_slice(&(ch - 1).to_le_bytes()[..3]);
                let anim = rng.next_bytes(6);

                let mut anmf = Vec::with_capacity(64);
                anmf.extend_from_slice(&rng.next_bytes(16));
                let sub_payload = rng.next_bytes_range(0, 64);
                let sub_fourcc = if (case & 1) == 0 { b"VP8L" } else { b"VP8 " };
                anmf.extend_from_slice(sub_fourcc);
                anmf.extend_from_slice(&(sub_payload.len() as u32).to_le_bytes());
                anmf.extend_from_slice(&sub_payload);

                let webp = wrap_webp_riff(&[(b"VP8X", &vp8x), (b"ANIM", &anim), (b"ANMF", &anmf)]);
                let _ = decode_image_frames_with_dpi(&webp);
            }
            4 => {
                // Hostile huge dimensions in VP8L / VP8 headers (OOM guard verification).
                let mut vp8l = Vec::from(build_vp8l_header(16_384, 16_384));
                vp8l.extend_from_slice(&rng.next_bytes(16));
                assert!(
                    decode_image_frames_with_dpi(&wrap_webp_riff(&[(b"VP8L", &vp8l)])).is_err()
                );

                let mut vp8 = Vec::from(build_vp8_keyframe_header(16_383, 16_383, 8));
                vp8.extend_from_slice(&rng.next_bytes(16));
                assert!(decode_image_frames_with_dpi(&wrap_webp_riff(&[(b"VP8 ", &vp8)])).is_err());
            }
            _ => {
                // Arbitrary raw bytes / truncated RIFF containers.
                let raw = rng.next_bytes_range(0, 96);
                let _ = decode_image_frames_with_dpi(&raw);
            }
        }
    }
}
