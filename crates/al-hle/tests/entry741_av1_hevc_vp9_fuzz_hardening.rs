//! Entry #741: M13 hardening & 3x 1,000-case deterministic fuzz harnesses for
//! the AV1 (`mfplat_av1`), HEVC/H.265 (`mfplat_hevc`), and VP9 (`mfplat_vp9`)
//! video bitstream decoders exercised via their Media Foundation MFTs.
//!
//! Strictly CPU-only, offline, zero external crates, zero panics on arbitrary
//! malformed bitstreams, hostile headers, or corrupt container configs.

use al_hle::d3d12_com::{Guid, S_OK};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_MEDIA_TYPE_VIDEO, MF_MT_FRAME_SIZE,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_HEVC,
    MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_VP90,
};
use al_hle::mfplat_mft::{
    mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
    MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL, MFT_MESSAGE_COMMAND_DRAIN,
    MFT_MESSAGE_COMMAND_FLUSH, MF_E_TRANSFORM_NEED_MORE_INPUT, MF_VIDEO_FORMAT_HVC1,
};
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

unsafe fn make_sample_with_bytes(
    platform: &MfPlatformState,
    bytes: &[u8],
    ts: i64,
) -> *mut MfComObject {
    let mut buf = ptr::null_mut();
    assert_eq!(
        platform.create_memory_buffer(bytes.len().max(1) as u32, &mut buf),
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
    assert_eq!(platform.create_sample(&mut smp), S_OK);
    let smp_add: FnSmpAddBuf = vslot(smp, 42);
    let smp_time: FnSmpSetTime = vslot(smp, 36);
    let smp_dur: FnSmpSetDur = vslot(smp, 38);
    assert_eq!(smp_add(smp, buf), S_OK);
    smp_time(smp, ts);
    smp_dur(smp, 100_000);
    release_obj(buf);
    smp
}

unsafe fn read_sample_bytes(smp: *mut MfComObject) -> Vec<u8> {
    let get_buf: FnSmpGetBuf = vslot(smp, 41);
    let mut buf = ptr::null_mut();
    if get_buf(smp, &mut buf) != S_OK || buf.is_null() {
        return Vec::new();
    }
    let lock: FnBufLock = vslot(buf, 3);
    let unlock: FnBufUnlock = vslot(buf, 4);
    let (mut p, mut max_l, mut cur_l) = (ptr::null_mut(), 0u32, 0u32);
    let out = if lock(buf, &mut p, &mut max_l, &mut cur_l) == S_OK && !p.is_null() {
        let v = std::slice::from_raw_parts(p, cur_l as usize).to_vec();
        unlock(buf);
        v
    } else {
        Vec::new()
    };
    release_obj(buf);
    out
}

struct MftHarness {
    plat: MfPlatformState,
    mft: *mut MfComObject,
}

impl MftHarness {
    unsafe fn create(subtype: Guid, width: u32, height: u32, user_data: Option<&[u8]>) -> Self {
        let plat = MfPlatformState::new();
        let in_info = MftRegisterTypeInfo {
            guid_major_type: MF_MEDIA_TYPE_VIDEO,
            guid_subtype: subtype,
        };
        let mut acts = ptr::null_mut();
        let mut cnt = 0u32;
        assert_eq!(
            mft_enum_ex_with_platform(
                &plat,
                MFT_CATEGORY_VIDEO_DECODER,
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

        let harness = Self { plat, mft };
        harness.configure(subtype, width, height, user_data);
        harness
    }

    unsafe fn configure(&self, subtype: Guid, width: u32, height: u32, user_data: Option<&[u8]>) {
        let set_in: FnMftSetType = vslot(self.mft, 15);
        let set_out: FnMftSetType = vslot(self.mft, 16);

        let mut in_mt = ptr::null_mut();
        assert_eq!(self.plat.create_media_type(&mut in_mt), S_OK);
        if let Some(store) = (*in_mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
            let _ = store.set_guid(MF_MT_SUBTYPE, subtype);
            let _ = store.set_u64(
                MF_MT_FRAME_SIZE,
                (u64::from(width) << 32) | u64::from(height),
            );
            if let Some(blob) = user_data {
                let _ = store.set_blob(MF_MT_USER_DATA, blob);
            }
        }
        let _ = set_in(self.mft, 0, in_mt, 0);
        release_obj(in_mt);

        let mut out_mt = ptr::null_mut();
        assert_eq!(self.plat.create_media_type(&mut out_mt), S_OK);
        if let Some(store) = (*out_mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
            let _ = store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_I420);
        }
        let _ = set_out(self.mft, 0, out_mt, 0);
        release_obj(out_mt);
    }

    unsafe fn feed_and_drain(&self, payload: &[u8], ts: i64, do_drain: bool) -> Vec<Vec<u8>> {
        let proc_msg: FnMftProcMsg = vslot(self.mft, 23);
        let proc_in: FnMftProcIn = vslot(self.mft, 24);
        let proc_out: FnMftProcOut = vslot(self.mft, 25);

        let smp = make_sample_with_bytes(&self.plat, payload, ts);
        let _ = proc_in(self.mft, 0, smp, 0);
        release_obj(smp);

        let mut out = Vec::new();
        self.drain_loop(proc_out, &mut out);
        if do_drain {
            let _ = proc_msg(self.mft, MFT_MESSAGE_COMMAND_DRAIN, 0);
            self.drain_loop(proc_out, &mut out);
        }
        out
    }

    unsafe fn flush(&self) {
        let proc_msg: FnMftProcMsg = vslot(self.mft, 23);
        let _ = proc_msg(self.mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
    }

    unsafe fn drain_loop(&self, proc_out: FnMftProcOut, out: &mut Vec<Vec<u8>>) {
        for _ in 0..32 {
            let mut obuf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            let hr = proc_out(self.mft, 0, 1, &mut obuf, &mut status);
            if hr == MF_E_TRANSFORM_NEED_MORE_INPUT || hr != S_OK {
                if !obuf.p_sample.is_null() {
                    release_obj(obuf.p_sample);
                }
                break;
            }
            if !obuf.p_sample.is_null() {
                out.push(read_sample_bytes(obuf.p_sample));
                release_obj(obuf.p_sample);
            }
        }
    }
}

impl Drop for MftHarness {
    fn drop(&mut self) {
        unsafe {
            release_obj(self.mft);
        }
    }
}

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn mutate_bytes(&mut self, seed: &[u8]) -> Vec<u8> {
        if seed.is_empty() {
            let len = self.next_usize(64);
            let mut v = vec![0u8; len];
            self.fill_bytes(&mut v);
            return v;
        }
        let mut out = seed.to_vec();
        match self.next_usize(7) {
            0 => {
                // Targeted bit flips
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    let bit = 1u8 << self.next_usize(8);
                    out[idx] ^= bit;
                }
            }
            1 => {
                // Header-focused byte overwrites (first 48 bytes)
                let cap = out.len().min(48);
                let edits = 1 + self.next_usize(6);
                for _ in 0..edits {
                    let idx = self.next_usize(cap);
                    out[idx] = match self.next_usize(5) {
                        0 => 0x00,
                        1 => 0xFF,
                        2 => 0x7F,
                        3 => 0x80,
                        _ => self.next_u8(),
                    };
                }
            }
            2 => {
                // Truncation
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            3 => {
                // Random byte insertion / splice
                let idx = self.next_usize(out.len() + 1);
                let ins_len = 1 + self.next_usize(24);
                let mut ins = vec![0u8; ins_len];
                self.fill_bytes(&mut ins);
                out.splice(idx..idx, ins);
            }
            4 => {
                // Byte deletion
                if out.len() > 2 {
                    let start = self.next_usize(out.len() - 1);
                    let del = 1 + self.next_usize((out.len() - start).min(24));
                    out.drain(start..start + del);
                }
            }
            5 => {
                // Duplicate chunk / repeat header
                let take = out.len().min(1 + self.next_usize(32));
                let prefix = out[..take].to_vec();
                out.extend_from_slice(&prefix);
            }
            _ => {
                // Pure random bytes
                let len = self.next_usize(256);
                out.resize(len, 0);
                self.fill_bytes(&mut out);
            }
        }
        out
    }
}

fn decode_hex(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn extract_ivf_packets(ivf: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 32usize;
    while pos + 12 <= ivf.len() {
        let sz = u32::from_le_bytes([ivf[pos], ivf[pos + 1], ivf[pos + 2], ivf[pos + 3]]) as usize;
        pos += 12;
        if pos.saturating_add(sz) > ivf.len() {
            break;
        }
        out.push(ivf[pos..pos + sz].to_vec());
        pos += sz;
    }
    out
}

fn encode_leb128(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
    out
}

fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(((obu_type & 0x0F) << 3) | 0x02); // obu_has_size_field = 1
    out.extend_from_slice(&encode_leb128(payload.len() as u64));
    out.extend_from_slice(payload);
    out
}

// ---- Embedded valid seed streams (small, self-contained) ----

/// Valid 64x64 VP9 Profile 0 keyframe IVF (85 bytes).
const VP9_FLAT_64X64_IVF_HEX: &str = concat!(
    "444b4946000020005650393040004000190000000100000001000000000000002900000000000000000000008249",
    "83420003f003f60038241c183e0000307000007c8b1fd26037ffffe3f083ffffb231c73cdb2888",
);

/// Valid 16x18 VP9 Profile 0 6-frame I+P IVF stream.
const VP9_STRESS_17X19_IVF_HEX: &str = concat!(
    "444b4946000020005650393010001200190000000100000006000000000000007301000000000000000000008249",
    "83420000f001160038241c181e00002020007d036a7ffffdfeeab46867f977eed6a8444b4e7be3ff419eb91c857f",
    "f0a4335d09a7a9e785e2ffffffcdd7ddd80008b5627221aff977798fffffd8e3cdad27eba1a49ccf6d9d1fab3fef",
    "904a2f7f7e60d769b0056a62fa8333e9cd5bc6583b77c9591bf380e437b6467ceefcd8f3ed44d7d22e77cd3c74a7",
    "98111d92afef2bea166acf7383430fffceb2563637844edc2d1c3772950b39741a9a528477ff5daf6cbcc496beb1",
    "dbb3c4230fca9b8f834a87eb441a2ba3fabd48fbdfffff37d01e22d3e56ac62bb1586cccfff5aecb19cb71293347",
    "bfc04c28a0d8667aa3309b9efe8d56bfd99fffc5d4089f22a33ff2c7feea39e096eb5fdab07d6ab7b87ff9b472aa",
    "b8534584c1adf5203988f1aed6fd1c085dc7cffed20a6e69f3d58ca14f6c08fe09dbe1f0515b91fef3e92eb0b35b",
    "d8ea4a4dbea01d6ae6fffd86e47babdfffd9b0dcd2cbcb37ff5359fa3ec0c9c618effffcf2d4b7403ea7f6ab7f52",
    "000f0000000100000000000000860040929c004a00000320000016e80f0000000200000000000000860040929c00",
    "4860000320000016e80f0000000300000000000000860040929c004a00000320000016e80f000000040000000000",
    "0000860040929c0046c0000320000016e80f0000000500000000000000860040929c004a00000320000016e8",
);

/// Valid 64x64 HEVC Main Profile Annex-B VPS + SPS + PPS + IDR header prefix.
#[rustfmt::skip]
const HEVC_64X64_ANNEXB_SEED: &[u8] = &[
    0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00,
    0x9f, 0xa8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1e, 0xba, 0x02, 0x40,
    0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9f, 0xa8, 0x00,
    0x00, 0x03, 0x00, 0x00, 0x1e, 0xa0, 0x20, 0x81, 0x05, 0x96, 0xea, 0x49, 0x32, 0xbc, 0x05, 0xa0,
    0x20, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x03, 0x03, 0x21,
    0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xc1, 0x72, 0xb0, 0x22, 0x40,
    0x00, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x78, 0xa4, 0x79, 0x4d, 0x7d, 0x86, 0xae, 0x8f, 0xf7,
    0x52, 0x4d, 0xde, 0xf8, 0x85, 0x07, 0x58, 0x86, 0x8d, 0x75, 0xae, 0x3e, 0x10, 0xaa, 0x88, 0xb5,
    0x51, 0xe9, 0x2a, 0xfc, 0xdc, 0xf7, 0x6f, 0xfd, 0xd1, 0xe6, 0xe8, 0x42, 0x32, 0x51, 0x0a, 0x86,
    0x30, 0xc9, 0x1e, 0xe7, 0x82, 0x3a, 0x88, 0x0b, 0x5b, 0x36, 0xa4, 0xa0, 0x2b, 0x73, 0x6e, 0xaf,
];

/// Valid AV1 Sequence Header + Frame OBU prefix from 128x128 10-bit AV1 clip.
const AV1_SEQ_AND_FRAME_SEED_HEX: &str = concat!(
    "12000a0a0000000337ffe6d7ce02329711140020a000002108a00202dd300e01ffe22c3118235c69714c8a659078a",
    "d6d672237df95e74f9a39a4f786616a2beac3b1e4fd28531c2d892161f5f0ab64f154dc2a149a927467e658facd2",
    "57b34098e4336ee83c3b2870591953708c3be171ad2dcb1e7382420b941a261a29e5efc406b37ceb4da527454cc3",
);

/// Minimal valid AV1 Sequence Header OBU payload (64x64 8-bit 4:2:0, reduced still picture).
const AV1_MINI_SEQ_PAYLOAD: &[u8] = &[
    0x18, // seq_profile=0 (000), still_picture=1, reduced_still_picture_header=1, seq_level_idx_0[4:2]=000
    0x00, // seq_level_idx_0[1:0]=00, frame_width_bits_minus_1=5 (0101), frame_height_bits_minus_1[3:2]=01
    0x56, // ...
    0x00, 0x3F, 0x00, 0x3F, 0x00, 0x00,
];

#[test]
fn entry741_av1_1000_case_obu_fuzz_hardening() {
    let mut rng = SplitMix64::new(0x0741_A710_0001_5EED);
    let seed_obu = decode_hex(AV1_SEQ_AND_FRAME_SEED_HEX);
    // Extract the valid sequence header OBU (bytes 2..14: 0a 0a ...) and valid frame payload (bytes 17..).
    let valid_seq_obu = seed_obu[2..14].to_vec();
    let valid_frame_body = seed_obu[17..].to_vec();
    let mut valid_av1c = vec![0x81, 0x00, 0x0C, 0x00];
    valid_av1c.extend_from_slice(&valid_seq_obu);

    let harness = unsafe { MftHarness::create(MF_VIDEO_FORMAT_AV01, 128, 128, Some(&valid_av1c)) };

    // Sanity check: re-wrapped valid sequence header + valid frame header/tile prefix decodes without panic.
    let mut wrapped_seed = valid_seq_obu.clone();
    wrapped_seed.extend_from_slice(&wrap_obu(6, &valid_frame_body));
    let _ = unsafe { harness.feed_and_drain(&wrapped_seed, 0, false) };

    // Targeted adversarial corpus before the 1,000-case fuzz loop.
    let mut adversarial: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x80],                                           // forbidden bit set
        vec![0x0E],                                           // has_ext=1 truncated
        vec![0x0A, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], // overlong LEB128
        vec![0x0A, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01], // >8-byte LEB128
        wrap_obu(1, &[]),                                     // empty sequence header
        wrap_obu(1, &[0xFF; 32]),                             // invalid seq_profile=7
        wrap_obu(3, &[0x80]),                                 // show_existing_frame on empty slot
        wrap_obu(4, &[0xFF; 16]),                             // orphan tile group
        wrap_obu(6, &[]),                                     // empty OBU_FRAME
        wrap_obu(6, &[0x00; 8]),                              // zeroed OBU_FRAME
    ];
    // Mid-frame sequence header swap between OBU_FRAME_HEADER and OBU_TILE_GROUP.
    {
        let mut mid_swap = Vec::new();
        mid_swap.extend_from_slice(&valid_seq_obu);
        mid_swap.extend_from_slice(&wrap_obu(3, &[0x10, 0x00, 0x00, 0x00, 0x00, 0x00]));
        mid_swap.extend_from_slice(&wrap_obu(1, AV1_MINI_SEQ_PAYLOAD));
        mid_swap.extend_from_slice(&wrap_obu(4, &[0x01, 0x02, 0x03, 0x04]));
        adversarial.push(mid_swap);
    }
    // Giant 4096x4096 frame header with 0-byte tile data (zip-bomb / OOM check).
    {
        let mut giant = Vec::new();
        giant.extend_from_slice(&wrap_obu(
            1,
            &[0x18, 0x0B, 0xBF, 0xFF, 0xFF, 0x00, 0x00, 0x00],
        ));
        giant.extend_from_slice(&wrap_obu(6, &[0x00; 12]));
        adversarial.push(giant);
    }

    for (i, case) in adversarial.iter().enumerate() {
        unsafe {
            let _ = harness.feed_and_drain(case, i as i64 * 100_000, false);
        }
    }

    // 1,000 deterministic structured + mutated AV1 OBU fuzz cases.
    let mut completed = 0usize;
    for case_idx in 0..1000usize {
        if case_idx % 50 == 0 {
            // Periodically fuzz av1C config in MF_MT_USER_DATA as well.
            let mut av1c = valid_av1c.clone();
            if case_idx % 100 == 50 {
                av1c = rng.mutate_bytes(&valid_av1c);
            }
            unsafe {
                harness.configure(MF_VIDEO_FORMAT_AV01, 128, 128, Some(&av1c));
            }
        }
        let payload = match case_idx % 10 {
            0..=2 => {
                // Valid seq header + length-valid OBU_FRAME with mutated frame header & tile bytes
                let mut buf = valid_seq_obu.clone();
                let body = rng.mutate_bytes(&valid_frame_body);
                buf.extend_from_slice(&wrap_obu(6, &body));
                buf
            }
            3 => rng.mutate_bytes(&wrapped_seed),
            4..=5 => {
                // Valid seq header + mutated OBU_FRAME / OBU_FRAME_HEADER + OBU_TILE_GROUP
                let mut buf = valid_seq_obu.clone();
                let mut body = rng.mutate_bytes(&valid_frame_body);
                if body.len() < 8 {
                    body.resize(8 + rng.next_usize(64), 0);
                    rng.fill_bytes(&mut body);
                }
                if case_idx % 2 == 0 {
                    buf.extend_from_slice(&wrap_obu(6, &body));
                } else {
                    let split = (body.len() / 2).max(1);
                    buf.extend_from_slice(&wrap_obu(3, &body[..split]));
                    buf.extend_from_slice(&wrap_obu(4, &body[split..]));
                }
                buf
            }
            6 => {
                // Multi-OBU temporal unit with random OBU types & sizes
                let mut buf = Vec::new();
                let n = 1 + rng.next_usize(6);
                for _ in 0..n {
                    let obu_type = rng.next_u8() & 0x0F;
                    let mut p = vec![0u8; rng.next_usize(48)];
                    rng.fill_bytes(&mut p);
                    buf.extend_from_slice(&wrap_obu(obu_type, &p));
                }
                buf
            }
            7 => {
                // Mutated sequence header only
                let mutated_seq = rng.mutate_bytes(&valid_seq_obu);
                let mut buf = mutated_seq;
                buf.extend_from_slice(&wrap_obu(6, &[rng.next_u8(), rng.next_u8(), 0x00, 0xFF]));
                buf
            }
            8 => {
                // Corrupted LEB128 / extension header framing
                let len = 1 + rng.next_usize(32);
                let mut buf = vec![0u8; len];
                rng.fill_bytes(&mut buf);
                buf[0] &= 0x7F;
                buf[0] |= 0x02;
                buf
            }
            _ => {
                // Pure random bytes
                let len = rng.next_usize(192);
                let mut buf = vec![0u8; len];
                rng.fill_bytes(&mut buf);
                buf
            }
        };

        unsafe {
            let _ = harness.feed_and_drain(&payload, case_idx as i64 * 100_000, case_idx % 32 == 0);
            if case_idx % 64 == 63 {
                harness.flush();
            }
        }
        completed += 1;
    }
    assert_eq!(completed, 1000);
}

#[test]
fn entry741_hevc_1000_case_annexb_hvcc_fuzz_hardening() {
    let mut rng = SplitMix64::new(0x0741_4E7C_0002_5EED);

    // Split HEVC_64X64_ANNEXB_SEED into its 4 NAL units (VPS, SPS, PPS, IDR) for hvcC construction.
    let vps_nal = &HEVC_64X64_ANNEXB_SEED[4..27];
    let sps_nal = &HEVC_64X64_ANNEXB_SEED[31..71];
    let pps_nal = &HEVC_64X64_ANNEXB_SEED[75..82];
    let idr_nal = &HEVC_64X64_ANNEXB_SEED[86..];

    let build_hvcc = |vps: &[u8], sps: &[u8], pps: &[u8]| -> Vec<u8> {
        let mut h = vec![0u8; 23];
        h[0] = 1; // configurationVersion
        h[1] = 1; // Main profile
        h[21] = 0xFF; // lengthSizeMinusOne = 3 (4-byte length prefix)
        h[22] = 3; // numOfArrays
        for (nal_type, nal) in [(32u8, vps), (33u8, sps), (34u8, pps)] {
            h.push(0x80 | nal_type);
            h.extend_from_slice(&1u16.to_be_bytes());
            h.extend_from_slice(&(nal.len() as u16).to_be_bytes());
            h.extend_from_slice(nal);
        }
        h
    };
    let valid_hvcc = build_hvcc(vps_nal, sps_nal, pps_nal);

    let mut valid_len_sample = Vec::new();
    valid_len_sample.extend_from_slice(&(idr_nal.len() as u32).to_be_bytes());
    valid_len_sample.extend_from_slice(idr_nal);

    let annexb_harness = unsafe { MftHarness::create(MF_VIDEO_FORMAT_HEVC, 64, 64, None) };
    let hvcc_harness =
        unsafe { MftHarness::create(MF_VIDEO_FORMAT_HVC1, 64, 64, Some(&valid_hvcc)) };

    // Targeted adversarial NALs: forbidden bit, temporal_id=0, truncated VPS/SPS/PPS/Slice,
    // extreme Exp-Golomb zeros (0x00 runs), mismatched SPS across slices.
    let adversarial_nals: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00, 0x00, 0x00, 0x01],
        vec![0x00, 0x00, 0x00, 0x01, 0x80, 0x01, 0xFF], // forbidden_zero_bit = 1
        vec![0x00, 0x00, 0x00, 0x01, 0x42, 0x00, 0xFF], // nuh_temporal_id_plus1 = 0
        vec![0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x00, 0x00, 0x00, 0x00], // hostile VPS
        vec![0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x00, 0x00, 0x00, 0x00], // hostile SPS
        vec![0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0x00, 0x00, 0x00, 0x00], // hostile PPS
        vec![0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0x00, 0x00, 0x00, 0x00], // hostile IDR
        vec![0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0x80, 0x00, 0x00, 0x00], // hostile TRAIL_R
        {
            // All-zero RBSP (tests Exp-Golomb >31 zero termination)
            let mut v = vec![0x00, 0x00, 0x00, 0x01, 0x44, 0x01];
            v.extend_from_slice(&[0x00; 64]);
            v
        },
        {
            // Emulation-prevention heavy payload
            let mut v = vec![0x00, 0x00, 0x00, 0x01, 0x28, 0x01];
            for _ in 0..24 {
                v.extend_from_slice(&[0x00, 0x00, 0x03]);
            }
            v
        },
    ];
    for (i, case) in adversarial_nals.iter().enumerate() {
        unsafe {
            let _ = annexb_harness.feed_and_drain(case, i as i64 * 100_000, false);
        }
    }

    // 1,000 deterministic structured + mutated HEVC Annex-B & hvcC fuzz cases.
    let mut completed = 0usize;
    for case_idx in 0..1000usize {
        let use_hvcc = (case_idx & 1) == 1;
        if use_hvcc {
            if case_idx % 40 == 1 {
                let cfg = if case_idx % 80 == 1 {
                    valid_hvcc.clone()
                } else {
                    rng.mutate_bytes(&valid_hvcc)
                };
                unsafe {
                    hvcc_harness.configure(MF_VIDEO_FORMAT_HVC1, 64, 64, Some(&cfg));
                }
            }
            let sample = match (case_idx / 2) % 5 {
                0 | 1 => rng.mutate_bytes(&valid_len_sample),
                2 => {
                    // Length-prefixed random NAL with valid-looking HEVC NAL type
                    let nal_type = match rng.next_usize(7) {
                        0 => 0,
                        1 => 1,
                        2 => 19,
                        3 => 20,
                        4 => 21,
                        5 => 33,
                        _ => 34,
                    };
                    let body_len = rng.next_usize(128);
                    let mut nal = vec![(nal_type << 1), 0x01];
                    nal.resize(2 + body_len, 0);
                    rng.fill_bytes(&mut nal[2..]);
                    let mut pkt = Vec::with_capacity(4 + nal.len());
                    pkt.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    pkt.extend_from_slice(&nal);
                    pkt
                }
                3 => {
                    // Truncated or oversized length prefix
                    let mut pkt = vec![0xFF, 0xFF, 0xFF, 0xFF];
                    let extra = rng.next_usize(32);
                    pkt.resize(4 + extra, 0);
                    rng.fill_bytes(&mut pkt[4..]);
                    pkt
                }
                _ => {
                    let len = rng.next_usize(160);
                    let mut pkt = vec![0u8; len];
                    rng.fill_bytes(&mut pkt);
                    pkt
                }
            };
            unsafe {
                let _ = hvcc_harness.feed_and_drain(
                    &sample,
                    case_idx as i64 * 100_000,
                    case_idx % 25 == 0,
                );
                if case_idx % 60 == 59 {
                    hvcc_harness.flush();
                }
            }
        } else {
            let annexb = match (case_idx / 2) % 6 {
                0 | 1 => rng.mutate_bytes(HEVC_64X64_ANNEXB_SEED),
                2 => {
                    // Valid VPS+SPS+PPS followed by mutated IDR/P/B slice
                    let mut buf = HEVC_64X64_ANNEXB_SEED[..82].to_vec();
                    let nal_type = match rng.next_usize(5) {
                        0 => 19u8,
                        1 => 20,
                        2 => 1,
                        3 => 0,
                        _ => 21,
                    };
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, nal_type << 1, 0x01]);
                    let mut slice_body = rng.mutate_bytes(&idr_nal[2..]);
                    if slice_body.len() > 160 {
                        slice_body.truncate(160);
                    }
                    buf.extend_from_slice(&slice_body);
                    buf
                }
                3 => {
                    // Mutated SPS + valid PPS + valid IDR (tests SPS validation)
                    let mut buf = Vec::new();
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    buf.extend_from_slice(&rng.mutate_bytes(sps_nal));
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    buf.extend_from_slice(pps_nal);
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    buf.extend_from_slice(idr_nal);
                    buf
                }
                4 => {
                    // Valid SPS + mutated PPS + valid IDR (tests PPS tile/QP/scaling validation)
                    let mut buf = Vec::new();
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    buf.extend_from_slice(sps_nal);
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    buf.extend_from_slice(&rng.mutate_bytes(pps_nal));
                    buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    buf.extend_from_slice(idr_nal);
                    buf
                }
                _ => {
                    let len = rng.next_usize(192);
                    let mut buf = vec![0u8; len];
                    rng.fill_bytes(&mut buf);
                    buf
                }
            };
            unsafe {
                let _ = annexb_harness.feed_and_drain(
                    &annexb,
                    case_idx as i64 * 100_000,
                    case_idx % 24 == 0,
                );
                if case_idx % 60 == 58 {
                    annexb_harness.flush();
                }
            }
        }
        completed += 1;
    }
    assert_eq!(completed, 1000);
}

#[test]
fn entry741_vp9_1000_case_ivf_frame_fuzz_hardening() {
    let mut rng = SplitMix64::new(0x0741_0F09_0003_5EED);
    let flat_ivf = decode_hex(VP9_FLAT_64X64_IVF_HEX);
    let flat_pkts = extract_ivf_packets(&flat_ivf);
    assert_eq!(flat_pkts.len(), 1);
    let flat_frame = &flat_pkts[0];

    let stress_ivf = decode_hex(VP9_STRESS_17X19_IVF_HEX);
    let stress_pkts = extract_ivf_packets(&stress_ivf);
    assert!(stress_pkts.len() >= 2);

    // Valid vpcC version 1, Profile 0, 8-bit 4:2:0.
    let valid_vpcc: [u8; 12] = [1, 0, 0, 0, 0, 10, 0x80, 1, 1, 1, 0, 0];
    let harness = unsafe { MftHarness::create(MF_VIDEO_FORMAT_VP90, 64, 64, Some(&valid_vpcc)) };

    // Sanity check: unmutated 64x64 VP9 keyframe decodes cleanly.
    let decoded = unsafe { harness.feed_and_drain(flat_frame, 0, false) };
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].len(), 64 * 64 * 3 / 2);

    // Regression check: valid 64x64 frame -> failed dimension-change frame -> 64x64 frame
    // (must NOT panic on prev_segment_ids.copy_from_slice length mismatch).
    let mut dim_change_truncated = flat_frame.clone();
    // Change width/height bytes inside uncompressed header and truncate tile data.
    dim_change_truncated[5] ^= 0x04;
    dim_change_truncated.truncate(18);
    unsafe {
        let _ = harness.feed_and_drain(&dim_change_truncated, 100_000, false);
        let recovered = harness.feed_and_drain(flat_frame, 200_000, false);
        assert_eq!(recovered.len(), 1);
    }

    // Targeted adversarial VP9 packets:
    let adversarial: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x82, 0x49, 0x83, 0x42], // truncated keyframe right after sync code
        vec![
            0x82, 0x49, 0x83, 0x42, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00,
        ], // 65536x65536
        vec![
            0x82, 0x49, 0x83, 0x42, 0x00, 0x1F, 0xFF, 0x1F, 0xFF, 0x00, 0x00, 0x00,
        ], // 8192x8192 (>MAX_FRAME_PIXELS)
        vec![0xA2, 0x49, 0x83, 0x42, 0x80], // Profile 2 12-bit (unsupported)
        vec![0x82, 0x49, 0x83, 0x42, 0xE0], // CS_RGB (invalid)
        vec![0x88],                   // show_existing_frame slot 0
        vec![0xC0, 0x00, 0xC0],       // 1-frame empty superframe
        vec![0xFF, 0xFF, 0xFF, 0xFF, 0xDF], // malformed superframe marker
    ];
    for (i, case) in adversarial.iter().enumerate() {
        unsafe {
            let _ = harness.feed_and_drain(case, i as i64 * 100_000, false);
        }
    }

    // 1,000 deterministic structured + mutated VP9 frame & superframe fuzz cases.
    let mut completed = 0usize;
    for case_idx in 0..1000usize {
        if case_idx % 50 == 0 {
            let vpcc = if case_idx % 100 == 0 {
                valid_vpcc.to_vec()
            } else {
                rng.mutate_bytes(&valid_vpcc)
            };
            unsafe {
                harness.configure(MF_VIDEO_FORMAT_VP90, 64, 64, Some(&vpcc));
            }
        }
        let payload = match case_idx % 10 {
            0..=2 => rng.mutate_bytes(flat_frame),
            3..=5 => {
                let idx = case_idx % stress_pkts.len();
                rng.mutate_bytes(&stress_pkts[idx])
            }
            6 => {
                // Feed valid keyframe followed by mutated inter frame via superframe wrapper
                let f1 = flat_frame.as_slice();
                let f2 = rng.mutate_bytes(&stress_pkts[1]);
                let mut sf = Vec::new();
                sf.extend_from_slice(f1);
                sf.extend_from_slice(&f2);
                // Annex-B superframe index: 2 frames, 2 bytes per size -> marker = 0xC0 | (1<<3) | 1 = 0xC9
                let marker = 0xC9u8;
                sf.push(marker);
                sf.extend_from_slice(&(f1.len() as u16).to_le_bytes());
                sf.extend_from_slice(&(f2.len() as u16).to_le_bytes());
                sf.push(marker);
                sf
            }
            7 => {
                // Synthetic VP9 keyframe header with valid frame_marker + sync code + random tail
                let mut f = vec![0x82, 0x49, 0x83, 0x42];
                let tail_len = 2 + rng.next_usize(96);
                f.resize(4 + tail_len, 0);
                rng.fill_bytes(&mut f[4..]);
                f
            }
            8 => {
                // Synthetic VP9 inter frame header (frame_marker=2, frame_type=1) + random tail
                let mut f = vec![0x86];
                let tail_len = 2 + rng.next_usize(96);
                f.resize(1 + tail_len, 0);
                rng.fill_bytes(&mut f[1..]);
                f
            }
            _ => {
                let len = rng.next_usize(192);
                let mut f = vec![0u8; len];
                rng.fill_bytes(&mut f);
                f
            }
        };

        unsafe {
            let _ = harness.feed_and_drain(&payload, case_idx as i64 * 100_000, false);
            if case_idx % 64 == 63 {
                harness.flush();
            }
        }
        completed += 1;
    }
    assert_eq!(completed, 1000);
}
