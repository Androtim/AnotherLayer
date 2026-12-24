//! Entry #807: M13 deep hardening regression tests and 4x 1,000-case
//! deterministic fuzz harnesses for:
//! - `mfplat_mft` (MFT registry, IMFAttributes, IMFMediaBuffer/Sample,
//!   IMFTransform pipelines, and IMFSinkWriter)
//! - `mfplat_av1` & `mfplat_av1_inter` (OBU/av1C parsing, sequence/frame
//!   headers, superres, tile groups, inter prediction, and warped motion)
//! - `mfplat_hevc` (Annex-B/hvcC parsers, VPS/SPS/PPS/Slice headers, RPS,
//!   weighted prediction, DPB, and CABAC/MC/deblock)
//! - `mfplat_vp9` (vpcC, Annex-B superframes, Profile 0/2 headers, tiles,
//!   segmentation, loop filter, and inter prediction)
//!
//! Strictly CPU-only, offline, zero external crates, zero panics on arbitrary
//! malformed inputs or hostile guest pointers.

use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_POINTER, S_OK};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_FLOAT,
    MF_AUDIO_FORMAT_PCM, MF_MEDIA_TYPE_AUDIO, MF_MEDIA_TYPE_VIDEO, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264,
    MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_RGB32,
    MF_VIDEO_FORMAT_VP90,
};
use al_hle::mfplat_ebml::{MF_AUDIO_FORMAT_FLAC, MF_AUDIO_FORMAT_OPUS, MF_AUDIO_FORMAT_VORBIS};
use al_hle::mfplat_mft::{
    create_memory_media_sink, create_sink_writer_from_media_sink_with_platform,
    mft_enum_ex_with_platform, mft_enum_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo,
    IID_IMF_TRANSFORM, MFT_CATEGORY_AUDIO_DECODER, MFT_CATEGORY_AUDIO_EFFECT,
    MFT_CATEGORY_VIDEO_DECODER, MFT_CATEGORY_VIDEO_PROCESSOR, MFT_ENUM_FLAG_ALL,
    MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_COMMAND_FLUSH, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
    MFT_SET_TYPE_TEST_ONLY, MF_VIDEO_FORMAT_HVC1,
};
use al_hle::mfplat_mp3::MF_AUDIO_FORMAT_MP3;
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
type FnSwAddStream = abi_fn!(fn(*mut MfComObject, *mut MfComObject, *mut u32) -> i32);
type FnSwBegin = abi_fn!(fn(*mut MfComObject) -> i32);
type FnSwWrite = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject) -> i32);
type FnSwFinalize = abi_fn!(fn(*mut MfComObject) -> i32);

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

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
        out
    }

    fn next_bytes_up_to(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len);
        self.next_bytes(len)
    }
}

unsafe fn vslot<F: Copy>(obj: *mut MfComObject, index: usize) -> F {
    let vtbl = *(obj as *const *const *const c_void);
    let fptr = *vtbl.add(index);
    std::mem::transmute_copy(&fptr)
}

unsafe fn release_mf(obj: *mut MfComObject) {
    if !obj.is_null() {
        let rel: FnRelease = vslot(obj, 2);
        rel(obj);
    }
}

unsafe fn make_sample(plat: &MfPlatformState, bytes: &[u8], ts: i64) -> *mut MfComObject {
    let mut buf = ptr::null_mut();
    assert_eq!(
        plat.create_memory_buffer(bytes.len().max(1) as u32, &mut buf),
        S_OK
    );
    let lock: FnBufLock = vslot(buf, 3);
    let unlock: FnBufUnlock = vslot(buf, 4);
    let set_len: FnBufSetLen = vslot(buf, 6);
    let mut p = ptr::null_mut();
    let mut max_l = 0u32;
    assert_eq!(lock(buf, &mut p, &mut max_l, ptr::null_mut()), S_OK);
    if !bytes.is_empty() {
        ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
    }
    assert_eq!(set_len(buf, bytes.len() as u32), S_OK);
    assert_eq!(unlock(buf), S_OK);

    let mut smp = ptr::null_mut();
    assert_eq!(plat.create_sample(&mut smp), S_OK);
    let add: FnSmpAddBuf = vslot(smp, 42);
    let set_t: FnSmpSetTime = vslot(smp, 36);
    let set_d: FnSmpSetDur = vslot(smp, 38);
    assert_eq!(add(smp, buf), S_OK);
    set_t(smp, ts);
    set_d(smp, 100_000);
    release_mf(buf);
    smp
}

unsafe fn activate_first_mft(
    plat: &MfPlatformState,
    category: Guid,
    in_filter: Option<MftRegisterTypeInfo>,
) -> Option<*mut MfComObject> {
    let mut acts = ptr::null_mut();
    let mut cnt = 0u32;
    let in_ptr = in_filter
        .as_ref()
        .map_or(ptr::null(), |f| f as *const MftRegisterTypeInfo);
    if mft_enum_ex_with_platform(
        plat,
        category,
        MFT_ENUM_FLAG_ALL,
        in_ptr,
        ptr::null(),
        &mut acts,
        &mut cnt,
    ) != S_OK
        || cnt == 0
        || acts.is_null()
    {
        return None;
    }
    let act = *acts;
    let activate: FnActActivate = vslot(act, 33);
    let mut raw: *mut c_void = ptr::null_mut();
    let hr = activate(act, &IID_IMF_TRANSFORM, &mut raw);
    for i in 0..cnt as usize {
        release_mf(*acts.add(i));
    }
    mf_task_mem_free(acts.cast());
    if hr == S_OK && !raw.is_null() {
        Some(raw.cast())
    } else {
        None
    }
}

struct VideoMftHarness {
    plat: MfPlatformState,
    mft: *mut MfComObject,
}

impl VideoMftHarness {
    unsafe fn new(subtype: Guid, width: u32, height: u32, user_data: Option<&[u8]>) -> Self {
        let plat = MfPlatformState::new();
        let mft = activate_first_mft(
            &plat,
            MFT_CATEGORY_VIDEO_DECODER,
            Some(MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: subtype,
            }),
        )
        .expect("video decoder mft");
        let set_in: FnMftSetType = vslot(mft, 15);
        let set_out: FnMftSetType = vslot(mft, 16);
        let mut in_mt = ptr::null_mut();
        let mut out_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
        assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
        if let Some(s) = (*in_mt).as_attributes_store() {
            let _ = s.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
            let _ = s.set_guid(MF_MT_SUBTYPE, subtype);
            let _ = s.set_u64(
                MF_MT_FRAME_SIZE,
                (u64::from(width) << 32) | u64::from(height),
            );
            if let Some(ud) = user_data {
                let _ = s.set_blob(MF_MT_USER_DATA, ud);
            }
        }
        if let Some(s) = (*out_mt).as_attributes_store() {
            let _ = s.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
            let _ = s.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_I420);
            let _ = s.set_u64(
                MF_MT_FRAME_SIZE,
                (u64::from(width) << 32) | u64::from(height),
            );
        }
        let _ = set_in(mft, 0, in_mt, 0);
        let _ = set_out(mft, 0, out_mt, 0);
        release_mf(in_mt);
        release_mf(out_mt);
        Self { plat, mft }
    }

    unsafe fn feed_and_pull(&self, bytes: &[u8], ts: i64) -> (i32, usize) {
        let proc_in: FnMftProcIn = vslot(self.mft, 24);
        let proc_out: FnMftProcOut = vslot(self.mft, 25);
        let smp = make_sample(&self.plat, bytes, ts);
        let hr_in = proc_in(self.mft, 0, smp, 0);
        release_mf(smp);
        if hr_in != S_OK {
            return (hr_in, 0);
        }
        let mut count = 0usize;
        let mut last_hr = S_OK;
        for _ in 0..24 {
            let mut odb = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            let hr = proc_out(self.mft, 0, 1, &mut odb, &mut status);
            last_hr = hr;
            if hr == S_OK && !odb.p_sample.is_null() {
                count += 1;
                release_mf(odb.p_sample);
            } else {
                release_mf(odb.p_sample);
                break;
            }
        }
        (last_hr, count)
    }

    unsafe fn flush(&self) {
        let proc_msg: FnMftProcMsg = vslot(self.mft, 23);
        let _ = proc_msg(self.mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
    }

    unsafe fn drain(&self) {
        let proc_msg: FnMftProcMsg = vslot(self.mft, 23);
        let proc_out: FnMftProcOut = vslot(self.mft, 25);
        let _ = proc_msg(self.mft, MFT_MESSAGE_COMMAND_DRAIN, 0);
        for _ in 0..24 {
            let mut odb = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            let hr = proc_out(self.mft, 0, 1, &mut odb, &mut status);
            release_mf(odb.p_sample);
            if hr != S_OK {
                break;
            }
        }
    }
}

impl Drop for VideoMftHarness {
    fn drop(&mut self) {
        unsafe { release_mf(self.mft) };
    }
}

fn push_leb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + payload.len());
    let header = ((obu_type & 0x0F) << 3) | 0x02; // has_size = 1
    out.push(header);
    push_leb128(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

/// Bit writer for crafting targeted AV1 / HEVC / VP9 regression bitstreams.
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | ((b & 1) as u8);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_bits(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.write_bit((val >> i) & 1);
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code = u64::from(val) + 1;
        let bits = 64 - code.leading_zeros();
        for _ in 0..(bits - 1) {
            self.write_bit(0);
        }
        for i in (0..bits).rev() {
            self.write_bit(((code >> i) & 1) as u32);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

// =========================================================================
// 1. Targeted regression tests for bugs fixed in Entry #807
// =========================================================================

#[test]
fn entry807_mft_buffer_count_cap_output_bounds_and_sink_writer_guards() {
    let plat = MfPlatformState::new();
    unsafe {
        // NULL / invalid pointers on MFTEnumEx & MFTEnum must return E_POINTER.
        let mut cnt = 0u32;
        assert_eq!(
            mft_enum_ex_with_platform(
                &plat,
                MFT_CATEGORY_VIDEO_DECODER,
                MFT_ENUM_FLAG_ALL,
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                &mut cnt,
            ),
            E_POINTER
        );
        assert_eq!(
            mft_enum_with_platform(
                MFT_CATEGORY_VIDEO_DECODER,
                MFT_ENUM_FLAG_ALL,
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut cnt,
            ),
            E_POINTER
        );

        // Activate PCM MFT and verify c_output_buffer_count bounds (> 64 rejected).
        let mft = activate_first_mft(
            &plat,
            MFT_CATEGORY_AUDIO_EFFECT,
            Some(MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_PCM,
            }),
        )
        .expect("pcm mft");
        let set_in: FnMftSetType = vslot(mft, 15);
        let set_out: FnMftSetType = vslot(mft, 16);
        let proc_in: FnMftProcIn = vslot(mft, 24);
        let proc_out: FnMftProcOut = vslot(mft, 25);

        let mut mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut mt), S_OK);
        if let Some(store) = (*mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
            let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_PCM);
            let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 2);
            let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
            let _ = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
        }
        assert_eq!(set_in(mft, 0, mt, 0), S_OK);
        assert_eq!(set_out(mft, 0, mt, 0), S_OK);

        let mut odb = MftOutputDataBuffer {
            dw_stream_id: 0,
            p_sample: ptr::null_mut(),
            dw_status: 0,
            p_events: ptr::null_mut(),
        };
        let mut status = 0u32;
        assert_eq!(proc_out(mft, 0, 0, &mut odb, &mut status), E_INVALIDARG);
        assert_eq!(proc_out(mft, 0, 65, &mut odb, &mut status), E_INVALIDARG);
        assert_eq!(
            proc_out(mft, 0, u32::MAX, &mut odb, &mut status),
            E_INVALIDARG
        );

        // Adding excessive buffers to a sample must hit the sample buffer cap cleanly.
        let mut huge_smp = ptr::null_mut();
        assert_eq!(plat.create_sample(&mut huge_smp), S_OK);
        let add_buf: FnSmpAddBuf = vslot(huge_smp, 42);
        let mut tiny_buf = ptr::null_mut();
        assert_eq!(plat.create_memory_buffer(4, &mut tiny_buf), S_OK);
        let mut hit_add_cap = false;
        for _ in 0..1_025 {
            if add_buf(huge_smp, tiny_buf) != S_OK {
                hit_add_cap = true;
                break;
            }
        }
        if !hit_add_cap {
            assert_eq!(proc_in(mft, 0, huge_smp, 0), E_INVALIDARG);
        }

        release_mf(tiny_buf);
        release_mf(huge_smp);
        release_mf(mt);
        release_mf(mft);

        // SinkWriter finalize clears internal payload and rejects subsequent writes/finalize.
        let mut ms = ptr::null_mut();
        assert_eq!(create_memory_media_sink(&plat, &mut ms), S_OK);
        let mut sw_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_sink_writer_from_media_sink_with_platform(
                &plat,
                ms.cast(),
                ptr::null_mut(),
                &mut sw_raw
            ),
            S_OK
        );
        let sw: *mut MfComObject = sw_raw.cast();
        let sw_add: FnSwAddStream = vslot(sw, 3);
        let sw_begin: FnSwBegin = vslot(sw, 5);
        let sw_write: FnSwWrite = vslot(sw, 6);
        let sw_fin: FnSwFinalize = vslot(sw, 11);

        let mut audio_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut audio_mt), S_OK);
        if let Some(store) = (*audio_mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
            let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_PCM);
            let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 1);
            let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
            let _ = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
        }
        let mut stream_idx = 0u32;
        assert_eq!(sw_add(sw, audio_mt, &mut stream_idx), S_OK);
        assert_eq!(sw_begin(sw), S_OK);
        let smp = make_sample(&plat, &[0u8; 64], 0);
        assert_eq!(sw_write(sw, stream_idx, smp), S_OK);
        assert_eq!(sw_fin(sw), S_OK);
        // Double finalize and post-finalize write must fail cleanly.
        assert_ne!(sw_fin(sw), S_OK);
        assert_ne!(sw_write(sw, stream_idx, smp), S_OK);

        release_mf(smp);
        release_mf(audio_mt);
        release_mf(sw);
        release_mf(ms);
    }
}

#[test]
fn entry807_av1_superres_oob_and_show_existing_cap_via_mft() {
    // 1. Crafted AV1 sequence header with enable_superres = 1 and reduced_still_picture_header = 1,
    //    plus a keyframe with use_superres = 1 (upscaled_width=32, superres_denom=16 -> frame_width=16).
    //    Before Entry #807 this panicked OOB in slot_to_decoded_frame & apply_loop_restoration.
    let mut seq_w = BitWriter::new();
    seq_w.write_bits(0, 3); // seq_profile = 0
    seq_w.write_bit(1); // still_picture = 1
    seq_w.write_bit(1); // reduced_still_picture_header = 1
    seq_w.write_bits(0, 5); // seq_level_idx_0
    seq_w.write_bits(5, 4); // frame_width_bits_minus_1 = 5 (6 bits)
    seq_w.write_bits(5, 4); // frame_height_bits_minus_1 = 5 (6 bits)
    seq_w.write_bits(31, 6); // max_frame_width = 32
    seq_w.write_bits(15, 6); // max_frame_height = 16
    seq_w.write_bit(0); // use_128x128_superblock = 0
    seq_w.write_bit(0); // enable_filter_intra = 0
    seq_w.write_bit(0); // enable_intra_edge_filter = 0
    seq_w.write_bit(1); // enable_superres = 1
    seq_w.write_bit(1); // enable_cdef = 1
    seq_w.write_bit(1); // enable_restoration = 1
    seq_w.write_bit(0); // high_bitdepth = 0 (8-bit)
    seq_w.write_bit(0); // mono_chrome = 0
    seq_w.write_bit(0); // color_description_present_flag = 0
    seq_w.write_bit(0); // color_range = 0
    seq_w.write_bits(0, 2); // chroma_sample_position = 0
    seq_w.write_bit(0); // separate_uv_delta_q = 0
    seq_w.write_bit(0); // film_grain_params_present = 0
    seq_w.write_bit(1); // trailing bit
    let seq_payload = seq_w.finish();

    let mut frm_w = BitWriter::new();
    frm_w.write_bit(1); // use_superres = 1
    frm_w.write_bits(7, 3); // coded_denom = 7 -> superres_denom = 16 -> frame_width = 16, upscaled_width = 32
    frm_w.write_bit(0); // render_and_frame_size_different = 0
    frm_w.write_bit(1); // uniform_tile_spacing_flag = 1
    frm_w.write_bits(0, 8); // base_q_idx = 0 (lossless)
    frm_w.write_bit(0); // delta_q_y_dc = 0
    frm_w.write_bit(0); // delta_q_u_dc = 0
    frm_w.write_bit(0); // delta_q_u_ac = 0
    frm_w.write_bit(0); // using_qmatrix = 0
    frm_w.write_bit(0); // segmentation_enabled = 0
    frm_w.write_bit(0); // reduced_tx_set = 0
    frm_w.write_bit(1); // byte align
    let mut frm_payload = frm_w.finish();
    frm_payload.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x80]);

    let mut tu = Vec::new();
    tu.extend_from_slice(&wrap_obu(1, &seq_payload));
    tu.extend_from_slice(&wrap_obu(6, &frm_payload));

    unsafe {
        let h = VideoMftHarness::new(MF_VIDEO_FORMAT_AV01, 32, 16, None);
        let _ = h.feed_and_pull(&tu, 0);

        // 2. Temporal unit with 32 repeated show_existing_frame OBUs must be capped cleanly.
        let mut seq_non_still = BitWriter::new();
        seq_non_still.write_bits(0, 3);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bits(0, 5);
        seq_non_still.write_bits(0, 12);
        seq_non_still.write_bits(0, 5);
        seq_non_still.write_bits(3, 4);
        seq_non_still.write_bits(3, 4);
        seq_non_still.write_bits(15, 4);
        seq_non_still.write_bits(15, 4);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(1);
        seq_non_still.write_bit(1);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bits(0, 2);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(0);
        seq_non_still.write_bit(1);
        let seq2 = seq_non_still.finish();

        let mut kf = BitWriter::new();
        kf.write_bit(0);
        kf.write_bits(0, 2);
        kf.write_bit(1);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(1);
        kf.write_bits(0, 8);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(0);
        kf.write_bit(1);
        let mut kf_bytes = kf.finish();
        kf_bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x80]);

        let show_existing_hdr = [0x80u8];
        let mut spam_tu = Vec::new();
        spam_tu.extend_from_slice(&wrap_obu(1, &seq2));
        spam_tu.extend_from_slice(&wrap_obu(6, &kf_bytes));
        for _ in 0..32 {
            spam_tu.extend_from_slice(&wrap_obu(3, &show_existing_hdr));
        }
        h.flush();
        let (_, emitted) = h.feed_and_pull(&spam_tu, 100_000);
        assert!(emitted <= 16);
    }
}

#[test]
fn entry807_hevc_pps_qp_offset_overflow_and_nal_cap_via_mft() {
    // 1. PPS with out-of-range cb_qp_offset (-1000) must be rejected cleanly via HEVC MFT.
    let mut bw = BitWriter::new();
    bw.write_ue(0); // pps_id
    bw.write_ue(0); // sps_id
    bw.write_bit(0); // dependent_slice_segments_enabled
    bw.write_bit(0); // output_flag_present
    bw.write_bits(0, 3); // num_extra_slice_header_bits
    bw.write_bit(0); // sign_data_hiding_enabled
    bw.write_bit(0); // cabac_init_present
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_ue(0); // init_qp_minus26 = 0
    bw.write_bit(0); // constrained_intra_pred
    bw.write_bit(0); // transform_skip_enabled
    bw.write_bit(0); // cu_qp_delta_enabled
    bw.write_ue(2000); // cb_qp_offset = -1000 (out of [-12, 12] range!)
    bw.write_ue(2000); // cr_qp_offset = -1000
    bw.write_bit(0);
    let mut bad_pps_au = vec![0x00, 0x00, 0x00, 0x01, 0x44, 0x01]; // NAL_PPS = 34
    bad_pps_au.extend_from_slice(&bw.finish());

    // 2. Oversized Annex-B AU with > 4,096 NALs must be rejected cleanly.
    let mut many_nals = Vec::with_capacity(4_200 * 6);
    for _ in 0..4_200 {
        many_nals.extend_from_slice(&[0x00, 0x00, 0x01, 0x4E, 0x01, 0x80]);
    }

    unsafe {
        let h = VideoMftHarness::new(MF_VIDEO_FORMAT_HEVC, 16, 16, None);
        let (hr_pps, _) = h.feed_and_pull(&bad_pps_au, 0);
        assert_ne!(hr_pps, S_OK);
        h.flush();
        let (hr_many, _) = h.feed_and_pull(&many_nals, 100_000);
        assert_ne!(hr_many, S_OK);

        // 3. Hostile hvcC user_data claiming 65,535 NALUs in 26 bytes must fail SetInputType cleanly.
        let mut bad_hvcc = vec![0u8; 26];
        bad_hvcc[0] = 1;
        bad_hvcc[22] = 1;
        bad_hvcc[23] = 32;
        bad_hvcc[24] = 0xFF;
        bad_hvcc[25] = 0xFF;
        let _h2 = VideoMftHarness::new(MF_VIDEO_FORMAT_HVC1, 16, 16, Some(&bad_hvcc));
    }
}

#[test]
fn entry807_vp9_truncated_header_state_isolation_and_superframe_via_mft() {
    // 1. Truncated Profile 2 (10-bit) keyframe claiming 4096x4096 must fail cleanly
    //    without corrupting decoder state or allocating large segment buffers.
    let mut trunc_p2 = BitWriter::new();
    trunc_p2.write_bits(2, 2); // frame_marker = 2
    trunc_p2.write_bit(0); // profile_low = 0
    trunc_p2.write_bit(1); // profile_high = 1 -> profile 2 (10-bit)
    trunc_p2.write_bit(0); // show_existing_frame = 0
    trunc_p2.write_bit(0); // keyframe
    trunc_p2.write_bit(1); // show_frame = 1
    trunc_p2.write_bit(0); // error_resilient = 0
    trunc_p2.write_bits(0x49, 8);
    trunc_p2.write_bits(0x83, 8);
    trunc_p2.write_bits(0x42, 8);
    trunc_p2.write_bit(0); // 10-bit
    trunc_p2.write_bits(1, 3); // BT.601
    trunc_p2.write_bit(0); // limited range
    trunc_p2.write_bits(4095, 16); // width = 4096
    trunc_p2.write_bits(4095, 16); // height = 4096
    let trunc_bytes = trunc_p2.finish();

    // 2. Hostile superframe with 8 zero-length frames.
    let mut bad_sf = vec![0xC7u8];
    bad_sf.extend_from_slice(&[0u8; 8]);
    bad_sf.push(0xC7u8);

    // 3. Oversized vpcC init_len in MF_MT_USER_DATA.
    let mut bad_vpcc = [0u8; 12];
    bad_vpcc[0] = 1;
    bad_vpcc[6] = 8 << 4;
    bad_vpcc[10] = 0xFF;
    bad_vpcc[11] = 0xFF;

    unsafe {
        let h = VideoMftHarness::new(MF_VIDEO_FORMAT_VP90, 16, 16, None);
        let (hr1, _) = h.feed_and_pull(&trunc_bytes, 0);
        assert_ne!(hr1, S_OK);
        h.flush();
        let (hr2, _) = h.feed_and_pull(&bad_sf, 100_000);
        assert_ne!(hr2, S_OK);
        let _h2 = VideoMftHarness::new(MF_VIDEO_FORMAT_VP90, 16, 16, Some(&bad_vpcc));
    }
}

// =========================================================================
// 2. 4x 1,000-case deterministic fuzz harnesses
// =========================================================================

#[test]
fn entry807_fuzz_1000_mft_sinkwriter_attributes_ops() {
    let plat = MfPlatformState::new();
    let mut rng = SplitMix64::new(0x0807_0001_4D46_5400);

    let specs: [(Guid, Guid, Guid, bool); 11] = [
        (
            MFT_CATEGORY_AUDIO_EFFECT,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_PCM,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_FLAC,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_MP3,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_VORBIS,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_OPUS,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_AAC,
            false,
        ),
        (
            MFT_CATEGORY_VIDEO_PROCESSOR,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_H264,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_HEVC,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_AV01,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_VP90,
            true,
        ),
    ];

    let mut mfts = Vec::new();
    unsafe {
        for &(cat, major, sub, is_video) in &specs {
            if let Some(mft) = activate_first_mft(
                &plat,
                cat,
                Some(MftRegisterTypeInfo {
                    guid_major_type: major,
                    guid_subtype: sub,
                }),
            ) {
                mfts.push((mft, major, sub, is_video));
            }
        }
    }
    assert!(!mfts.is_empty());

    for case in 0..1_000usize {
        unsafe {
            match case % 5 {
                0 => {
                    let cats = [
                        MFT_CATEGORY_AUDIO_EFFECT,
                        MFT_CATEGORY_AUDIO_DECODER,
                        MFT_CATEGORY_VIDEO_DECODER,
                        MFT_CATEGORY_VIDEO_PROCESSOR,
                        Guid::new(rng.next_u32(), 0, 0, [0; 8]),
                    ];
                    let cat = cats[rng.next_usize(cats.len())];
                    let flags = rng.next_u32();
                    let mut acts = ptr::null_mut();
                    let mut cnt = 0u32;
                    if mft_enum_ex_with_platform(
                        &plat,
                        cat,
                        flags,
                        ptr::null(),
                        ptr::null(),
                        &mut acts,
                        &mut cnt,
                    ) == S_OK
                        && !acts.is_null()
                    {
                        for i in 0..cnt as usize {
                            release_mf(*acts.add(i));
                        }
                        mf_task_mem_free(acts.cast());
                    }
                }
                1..=3 => {
                    let (mft, major, sub, is_video) = mfts[rng.next_usize(mfts.len())];
                    let set_in: FnMftSetType = vslot(mft, 15);
                    let set_out: FnMftSetType = vslot(mft, 16);
                    let proc_msg: FnMftProcMsg = vslot(mft, 23);
                    let proc_in: FnMftProcIn = vslot(mft, 24);
                    let proc_out: FnMftProcOut = vslot(mft, 25);

                    let mut in_mt = ptr::null_mut();
                    let mut out_mt = ptr::null_mut();
                    assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
                    assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
                    let ud = rng.next_bytes_up_to(64);

                    if is_video {
                        let w = [0u32, 2, 16, 32, 65_536][rng.next_usize(5)];
                        let h = [0u32, 2, 16, 32, 65_536][rng.next_usize(5)];
                        if let Some(s) = (*in_mt).as_attributes_store() {
                            let _ = s.set_guid(MF_MT_MAJOR_TYPE, major);
                            let _ = s.set_guid(MF_MT_SUBTYPE, sub);
                            let _ =
                                s.set_u64(MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h));
                            let _ = s.set_u64(MF_MT_FRAME_RATE, (30u64 << 32) | 1u64);
                            if !ud.is_empty() {
                                let _ = s.set_blob(MF_MT_USER_DATA, &ud);
                            }
                        }
                        if let Some(s) = (*out_mt).as_attributes_store() {
                            let _ = s.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
                            let out_sub = if sub == MF_VIDEO_FORMAT_NV12 {
                                MF_VIDEO_FORMAT_RGB32
                            } else {
                                MF_VIDEO_FORMAT_I420
                            };
                            let _ = s.set_guid(MF_MT_SUBTYPE, out_sub);
                            let _ =
                                s.set_u64(MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h));
                        }
                    } else {
                        let ch = [0u32, 1, 2, 6, 9][rng.next_usize(5)];
                        let sr = [0u32, 8_000, 44_100, 48_000, 500_000][rng.next_usize(5)];
                        let bps = [0u32, 8, 16, 24, 32][rng.next_usize(5)];
                        if let Some(s) = (*in_mt).as_attributes_store() {
                            let _ = s.set_guid(MF_MT_MAJOR_TYPE, major);
                            let _ = s.set_guid(MF_MT_SUBTYPE, sub);
                            let _ = s.set_u32(MF_MT_AUDIO_NUM_CHANNELS, ch);
                            let _ = s.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sr);
                            let _ = s.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, bps);
                            if !ud.is_empty() {
                                let _ = s.set_blob(MF_MT_USER_DATA, &ud);
                            }
                        }
                        if let Some(s) = (*out_mt).as_attributes_store() {
                            let _ = s.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
                            let _ = s.set_guid(
                                MF_MT_SUBTYPE,
                                if (case & 1) == 0 {
                                    MF_AUDIO_FORMAT_FLOAT
                                } else {
                                    MF_AUDIO_FORMAT_PCM
                                },
                            );
                            let _ = s.set_u32(MF_MT_AUDIO_NUM_CHANNELS, ch);
                            let _ = s.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sr);
                            let _ = s.set_u32(
                                MF_MT_AUDIO_BITS_PER_SAMPLE,
                                if (case & 1) == 0 { 32 } else { 16 },
                            );
                        }
                    }

                    let flag = if (case & 8) != 0 {
                        MFT_SET_TYPE_TEST_ONLY
                    } else {
                        0
                    };
                    let _ = set_in(mft, rng.next_usize(2) as u32, in_mt, flag);
                    let _ = set_out(mft, rng.next_usize(2) as u32, out_mt, flag);

                    let msg = match rng.next_usize(4) {
                        0 => MFT_MESSAGE_COMMAND_FLUSH,
                        1 => MFT_MESSAGE_COMMAND_DRAIN,
                        2 => MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
                        _ => rng.next_u32(),
                    };
                    let _ = proc_msg(mft, msg, 0);

                    let payload = rng.next_bytes_up_to(256);
                    let smp = make_sample(&plat, &payload, (case as i64) * 100_000);
                    let _ = proc_in(mft, rng.next_usize(2) as u32, smp, 0);
                    let mut odb = MftOutputDataBuffer {
                        dw_stream_id: rng.next_usize(2) as u32,
                        p_sample: ptr::null_mut(),
                        dw_status: 0,
                        p_events: ptr::null_mut(),
                    };
                    let mut st = 0u32;
                    let out_cnt = [0u32, 1, 2, 65][rng.next_usize(4)];
                    let _ = proc_out(mft, 0, out_cnt, &mut odb, &mut st);
                    release_mf(odb.p_sample);
                    release_mf(smp);
                    release_mf(in_mt);
                    release_mf(out_mt);
                    let _ = proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
                }
                _ => {
                    let mut ms = ptr::null_mut();
                    assert_eq!(create_memory_media_sink(&plat, &mut ms), S_OK);
                    let mut sw_raw: *mut c_void = ptr::null_mut();
                    assert_eq!(
                        create_sink_writer_from_media_sink_with_platform(
                            &plat,
                            ms.cast(),
                            ptr::null_mut(),
                            &mut sw_raw
                        ),
                        S_OK
                    );
                    let sw: *mut MfComObject = sw_raw.cast();
                    let sw_add: FnSwAddStream = vslot(sw, 3);
                    let sw_begin: FnSwBegin = vslot(sw, 5);
                    let sw_write: FnSwWrite = vslot(sw, 6);
                    let sw_fin: FnSwFinalize = vslot(sw, 11);

                    let mut mt = ptr::null_mut();
                    assert_eq!(plat.create_media_type(&mut mt), S_OK);
                    if (case & 1) == 0 {
                        if let Some(s) = (*mt).as_attributes_store() {
                            let _ = s.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
                            let _ = s.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_PCM);
                            let _ =
                                s.set_u32(MF_MT_AUDIO_NUM_CHANNELS, [0, 1, 2][rng.next_usize(3)]);
                            let _ = s.set_u32(
                                MF_MT_AUDIO_SAMPLES_PER_SECOND,
                                [0, 44_100, 48_000][rng.next_usize(3)],
                            );
                            let _ = s.set_u32(
                                MF_MT_AUDIO_BITS_PER_SAMPLE,
                                [8, 16, 24][rng.next_usize(3)],
                            );
                        }
                    } else if let Some(s) = (*mt).as_attributes_store() {
                        let _ = s.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
                        let _ = s.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_I420);
                        let w = [0u32, 3, 4, 8][rng.next_usize(4)];
                        let h = [0u32, 3, 4, 8][rng.next_usize(4)];
                        let _ = s.set_u64(MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h));
                    }
                    let mut idx = 0u32;
                    if sw_add(sw, mt, &mut idx) == S_OK && sw_begin(sw) == S_OK {
                        let payload = rng.next_bytes_up_to(128);
                        let smp = make_sample(&plat, &payload, 0);
                        let _ = sw_write(sw, idx, smp);
                        release_mf(smp);
                        let _ = sw_fin(sw);
                    }
                    release_mf(mt);
                    release_mf(sw);
                    release_mf(ms);
                }
            }
        }
    }

    unsafe {
        for (mft, _, _, _) in mfts {
            release_mf(mft);
        }
    }
}

#[test]
fn entry807_fuzz_1000_av1_obu_inter_superres_mft() {
    let mut rng = SplitMix64::new(0x0807_0002_4156_3100);
    unsafe {
        let h = VideoMftHarness::new(MF_VIDEO_FORMAT_AV01, 32, 32, None);

        for case in 0..1_000usize {
            if case % 50 == 0 {
                h.flush();
            }
            match case % 4 {
                0 => {
                    // Structured sequence header (with superres, CDEF, LR, warped motion, 8/10-bit) + OBU_FRAME.
                    let mut seq_w = BitWriter::new();
                    seq_w.write_bits(0, 3);
                    let still = (rng.next_u8() & 1) as u32;
                    let reduced = if still != 0 {
                        (rng.next_u8() & 1) as u32
                    } else {
                        0
                    };
                    seq_w.write_bit(still);
                    seq_w.write_bit(reduced);
                    if reduced != 0 {
                        seq_w.write_bits(0, 5);
                    } else {
                        seq_w.write_bit(0);
                        seq_w.write_bit(0);
                        seq_w.write_bits(0, 5);
                        seq_w.write_bits(0, 12);
                        seq_w.write_bits(0, 5);
                    }
                    seq_w.write_bits(5, 4);
                    seq_w.write_bits(5, 4);
                    seq_w.write_bits((rng.next_u32() % 64).max(7), 6);
                    seq_w.write_bits((rng.next_u32() % 64).max(7), 6);
                    if reduced == 0 {
                        seq_w.write_bit(0);
                    }
                    seq_w.write_bit((rng.next_u8() & 1) as u32);
                    seq_w.write_bit((rng.next_u8() & 1) as u32);
                    seq_w.write_bit((rng.next_u8() & 1) as u32);
                    if reduced == 0 {
                        seq_w.write_bit((rng.next_u8() & 1) as u32);
                        seq_w.write_bit((rng.next_u8() & 1) as u32);
                        seq_w.write_bit((rng.next_u8() & 1) as u32);
                        seq_w.write_bit((rng.next_u8() & 1) as u32);
                        let oh = (rng.next_u8() & 1) as u32;
                        seq_w.write_bit(oh);
                        if oh != 0 {
                            seq_w.write_bit((rng.next_u8() & 1) as u32);
                            seq_w.write_bit((rng.next_u8() & 1) as u32);
                        }
                        seq_w.write_bit(1);
                        seq_w.write_bit(1);
                        if oh != 0 {
                            seq_w.write_bits(rng.next_u32() % 8, 3);
                        }
                    }
                    seq_w.write_bit((rng.next_u8() & 1) as u32); // superres
                    seq_w.write_bit((rng.next_u8() & 1) as u32); // cdef
                    seq_w.write_bit((rng.next_u8() & 1) as u32); // lr
                    seq_w.write_bit((rng.next_u8() & 1) as u32); // 8 or 10-bit
                    seq_w.write_bit(0);
                    seq_w.write_bit(0);
                    seq_w.write_bit((rng.next_u8() & 1) as u32);
                    seq_w.write_bits(0, 2);
                    seq_w.write_bit(0);
                    seq_w.write_bit(0);
                    seq_w.write_bit(1);
                    let seq_bytes = seq_w.finish();

                    let mut tu = wrap_obu(1, &seq_bytes);
                    let flen = rng.next_usize(192) + 4;
                    let frame_body = rng.next_bytes(flen);
                    tu.extend_from_slice(&wrap_obu(6, &frame_body));
                    let _ = h.feed_and_pull(&tu, (case as i64) * 100_000);
                }
                1..=2 => {
                    // Multi-OBU temporal units with frame headers, tile groups, and show_existing.
                    let mut tu = Vec::new();
                    let n_obus = rng.next_usize(6) + 1;
                    for _ in 0..n_obus {
                        let typ = [1u8, 2, 3, 4, 5, 6, 15][rng.next_usize(7)];
                        let pay = rng.next_bytes_up_to(128);
                        tu.extend_from_slice(&wrap_obu(typ, &pay));
                    }
                    let _ = h.feed_and_pull(&tu, (case as i64) * 100_000);
                }
                _ => {
                    let raw = rng.next_bytes_up_to(256);
                    let _ = h.feed_and_pull(&raw, (case as i64) * 100_000);
                }
            }
        }
    }
}

#[test]
fn entry807_fuzz_1000_hevc_annexb_hvcc_slices_mft() {
    let mut rng = SplitMix64::new(0x0807_0003_4845_5643);
    unsafe {
        let h_annexb = VideoMftHarness::new(MF_VIDEO_FORMAT_HEVC, 32, 32, None);

        for case in 0..1_000usize {
            if case % 50 == 0 {
                h_annexb.flush();
            }
            match case % 4 {
                0..=1 => {
                    // Structured Annex-B AU with VPS/SPS/PPS/IDR/TRAIL NALs.
                    let mut au = Vec::new();
                    let nal_types = [32u8, 33, 34, 19, 20, 1, 0, 21, 39];
                    let count = rng.next_usize(6) + 1;
                    for _ in 0..count {
                        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                        let nt = nal_types[rng.next_usize(nal_types.len())];
                        au.push((nt & 0x3F) << 1);
                        au.push(0x01);
                        let body = rng.next_bytes_up_to(96);
                        au.extend_from_slice(&body);
                    }
                    let _ = h_annexb.feed_and_pull(&au, (case as i64) * 100_000);
                    if (case & 15) == 0 {
                        h_annexb.drain();
                    }
                }
                2 => {
                    // Random hvcC configuration passed through MF_MT_USER_DATA.
                    let mut hvcc = rng.next_bytes_up_to(64);
                    if hvcc.len() >= 23 {
                        hvcc[0] = 1;
                    }
                    let h_mp4 = VideoMftHarness::new(MF_VIDEO_FORMAT_HVC1, 16, 16, Some(&hvcc));
                    let sample = rng.next_bytes_up_to(128);
                    let _ = h_mp4.feed_and_pull(&sample, 0);
                }
                _ => {
                    let raw = rng.next_bytes_up_to(256);
                    let _ = h_annexb.feed_and_pull(&raw, (case as i64) * 100_000);
                }
            }
        }
        h_annexb.drain();
    }
}

#[test]
fn entry807_fuzz_1000_vp9_superframe_tiles_inter_mft() {
    let mut rng = SplitMix64::new(0x0807_0004_5650_3900);
    unsafe {
        let h = VideoMftHarness::new(MF_VIDEO_FORMAT_VP90, 32, 32, None);

        for case in 0..1_000usize {
            if case % 50 == 0 {
                h.flush();
            }
            match case % 4 {
                0 => {
                    // Structured Profile 0 / Profile 2 keyframe with valid sync code and random tile/compressed header.
                    let mut bw = BitWriter::new();
                    bw.write_bits(2, 2);
                    let p2 = (rng.next_u8() & 1) as u32;
                    bw.write_bit(0);
                    bw.write_bit(p2);
                    bw.write_bit(0);
                    bw.write_bit(0);
                    bw.write_bit((rng.next_u8() & 1) as u32);
                    bw.write_bit((rng.next_u8() & 1) as u32);
                    bw.write_bits(0x49, 8);
                    bw.write_bits(0x83, 8);
                    bw.write_bits(0x42, 8);
                    if p2 != 0 {
                        bw.write_bit(0);
                    }
                    bw.write_bits(rng.next_u32() % 7, 3);
                    bw.write_bit((rng.next_u8() & 1) as u32);
                    let w = [8u32, 16, 32, 64][rng.next_usize(4)];
                    let h_px = [8u32, 16, 32, 64][rng.next_usize(4)];
                    bw.write_bits(w - 1, 16);
                    bw.write_bits(h_px - 1, 16);
                    bw.write_bit(0);
                    let mut pkt = bw.finish();
                    let extra_len = rng.next_usize(128) + 8;
                    pkt.extend_from_slice(&rng.next_bytes(extra_len));
                    let _ = h.feed_and_pull(&pkt, (case as i64) * 100_000);
                }
                1 => {
                    // Structured Annex-B superframe with 1..=4 frames.
                    let n = rng.next_usize(4) + 1;
                    let mut sf = Vec::new();
                    let mut sizes = Vec::with_capacity(n);
                    for _ in 0..n {
                        let mut f = vec![0x80 | (rng.next_u8() & 0x3F)];
                        let flen = rng.next_usize(64) + 2;
                        f.extend_from_slice(&rng.next_bytes(flen));
                        sizes.push(f.len() as u16);
                        sf.extend_from_slice(&f);
                    }
                    let marker = 0xC0 | (1 << 3) | ((n - 1) as u8);
                    sf.push(marker);
                    for sz in sizes {
                        sf.extend_from_slice(&sz.to_le_bytes());
                    }
                    sf.push(marker);
                    let _ = h.feed_and_pull(&sf, (case as i64) * 100_000);
                }
                2 => {
                    // Random vpcC passed through MF_MT_USER_DATA.
                    let mut vpcc = rng.next_bytes_up_to(32);
                    if vpcc.len() >= 12 {
                        vpcc[0] = 1;
                    }
                    let h2 = VideoMftHarness::new(MF_VIDEO_FORMAT_VP90, 16, 16, Some(&vpcc));
                    let raw = rng.next_bytes_up_to(96);
                    let _ = h2.feed_and_pull(&raw, 0);
                }
                _ => {
                    let raw = rng.next_bytes_up_to(256);
                    let _ = h.feed_and_pull(&raw, (case as i64) * 100_000);
                }
            }
        }
    }
}
