//! Entry #957: M13/M15 deep hardening & 1 MiB stack fuzzing for `al-hle`
//! Opus, VP9, HEVC, MP4/WebM container demuxers, VFS, and Async I/O.
//!
//! Strictly CPU-only, offline, zero external crates, zero panics or stack overflows
//! on 1,200+ deterministic malformed/adversarial inputs executing on explicit
//! 1 MiB worker thread stacks (`RUST_MIN_STACK` unset).

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::async_io::{AsyncIoManager, IoCompletionPortHandle};
use al_hle::d3d12_com::{Guid, S_OK};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_FLOAT, MF_MEDIA_TYPE_AUDIO,
    MF_MEDIA_TYPE_VIDEO, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE,
    MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_NV12,
    MF_VIDEO_FORMAT_VP90,
};
use al_hle::mfplat_demux::{is_mp4_bytes, is_y4m_bytes, parse_mp4, parse_y4m};
use al_hle::mfplat_ebml::{
    is_ebml_bytes, parse_ebml, read_ebml_id, read_ebml_size, MF_AUDIO_FORMAT_OPUS,
};
use al_hle::mfplat_mft::{
    mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
    MFT_CATEGORY_AUDIO_DECODER, MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL,
    MFT_MESSAGE_COMMAND_FLUSH,
};
use al_hle::threading::ThreadingRuntime;
use al_hle::vfs::{
    is_reserved_win32_device_name, matches_win32_wildcard, normalize_mount_prefix,
    split_guest_dir_and_pattern, SeekOrigin, VfsHandle, VfsRouter,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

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

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_exclusive
        }
    }

    fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push(self.next_u8());
        }
        buf
    }

    fn mutate_bytes(&mut self, src: &[u8]) -> Vec<u8> {
        let mut out = src.to_vec();
        if out.is_empty() {
            return out;
        }
        let flips = 1 + self.next_usize(6);
        for _ in 0..flips {
            let idx = self.next_usize(out.len());
            match self.next_usize(5) {
                0 => out[idx] ^= 1u8 << (self.next_usize(8) as u8),
                1 => out[idx] = self.next_u8(),
                2 => out[idx] = 0xFF,
                3 => out[idx] = 0x00,
                _ => {
                    let trunc = self.next_usize(out.len() + 1);
                    out.truncate(trunc);
                    if out.is_empty() {
                        break;
                    }
                }
            }
        }
        out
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
                }
                let _ = unlock(buf);
            }
            let _ = set_len(buf, payload.len() as u32);
            let add_buf: FnSmpAddBuf = vslot(sample, 42);
            let _ = add_buf(sample, buf);
            release_com(buf);

            let proc_in: FnMftProcIn = vslot(self.mft, 24);
            let _ = proc_in(self.mft, 0, sample, 0);
            release_com(sample);

            let proc_out: FnMftProcOut = vslot(self.mft, 25);
            let mut out_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            let _ = proc_out(self.mft, 0, 1, &mut out_buf, &mut status);
            if !out_buf.p_sample.is_null() {
                release_com(out_buf.p_sample);
            }
            if !out_buf.p_events.is_null() {
                release_com(out_buf.p_events.cast::<MfComObject>());
            }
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

fn synth_vp9_keyframe(rng: &mut SplitMix64, profile2: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    if profile2 {
        // frame_marker=2 (10), profile=2 (01), show_existing=0, frame_type=0 (key),
        // show_frame=1, error_resilient=1 -> 0b10_01_0_0_1_1 = 0x93, plus reserved_zero=0
        out.push(0x93);
        out.push(0x00);
    } else {
        // frame_marker=2 (10), profile=0 (00), show_existing=0, frame_type=0 (key),
        // show_frame=1, error_resilient=0 -> 0b10_00_0_0_1_0 = 0x82
        out.push(0x82);
    }
    // Sync bytes 0x49, 0x83, 0x42
    out.extend_from_slice(&[0x49, 0x83, 0x42]);
    // Color config + small frame size (e.g. 16x16 or 32x32) + random header/tile payload
    let w_m1 = (rng.next_usize(64) as u16).max(7);
    let h_m1 = (rng.next_usize(64) as u16).max(7);
    out.push(rng.next_u8() & 0x7F);
    out.extend_from_slice(&w_m1.to_be_bytes());
    out.extend_from_slice(&h_m1.to_be_bytes());
    let tail_len = 8 + rng.next_usize(96);
    out.extend_from_slice(&rng.fill_bytes(tail_len));
    // Optionally wrap in a VP9 superframe marker
    if (rng.next_u8() & 3) == 0 {
        let sz = out.len() as u16;
        out.push(0xC8); // superframe marker: 0b110_01_000 (2-byte sizes, 1 frame)
        out.extend_from_slice(&sz.to_le_bytes());
        out.push(0xC8);
    }
    out
}

fn synth_hevc_annex_b(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::with_capacity(160);
    // Minimal VPS (NAL type 32), SPS (NAL type 33), PPS (NAL type 34), IDR_W_RADL (19)
    let nal_types: [u8; 4] = [32, 33, 34, 19];
    for &nt in &nal_types {
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        out.push((nt & 0x3F) << 1);
        out.push(0x01);
        let len = 4 + rng.next_usize(48);
        if nt == 19 && (rng.next_u8() & 3) == 0 {
            // Stress CABAC bypass runs (all-1s) for coeff_abs_level_remaining & mvd
            out.resize(out.len() + len, 0xFF);
        } else {
            out.extend_from_slice(&rng.fill_bytes(len));
        }
    }
    out
}

fn synth_opus_packet(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    let config = (rng.next_u8() & 0x1F) << 3; // covers SILK (0..11), Hybrid (12..15), CELT (16..31)
    let stereo = (rng.next_u8() & 1) << 2;
    let code = rng.next_u8() & 3;
    out.push(config | stereo | code);
    if code == 3 {
        // Frame count byte: vbr | padding | count (0..63)
        let fc = rng.next_u8();
        out.push(fc);
    }
    let body_len = rng.next_usize(96);
    out.extend_from_slice(&rng.fill_bytes(body_len));
    out
}

fn synth_mp4_nested(rng: &mut SplitMix64) -> Vec<u8> {
    let depth = 1 + rng.next_usize(24);
    let containers: [[u8; 4]; 6] = [*b"moov", *b"trak", *b"mdia", *b"minf", *b"stbl", *b"edts"];
    let init_len = 8 + rng.next_usize(48);
    let mut inner = rng.fill_bytes(init_len);
    // Prepend a leaf box like stts/ctts/stsc/stsz/stco/co64/mvhd/tkhd/mdhd
    let leaves: [[u8; 4]; 8] = [
        *b"mvhd", *b"tkhd", *b"mdhd", *b"stts", *b"ctts", *b"stsc", *b"stsz", *b"co64",
    ];
    let leaf = leaves[rng.next_usize(leaves.len())];
    let mut leaf_box = Vec::with_capacity(8 + inner.len());
    leaf_box.extend_from_slice(&((8 + inner.len()) as u32).to_be_bytes());
    leaf_box.extend_from_slice(&leaf);
    leaf_box.extend_from_slice(&inner);
    inner = leaf_box;

    for d in 0..depth {
        let tag = containers[(d + rng.next_usize(containers.len())) % containers.len()];
        let mut wrapped = Vec::with_capacity(8 + inner.len());
        let size_mode = rng.next_usize(8);
        if size_mode == 0 {
            // 64-bit largesize box
            wrapped.extend_from_slice(&1u32.to_be_bytes());
            wrapped.extend_from_slice(&tag);
            wrapped.extend_from_slice(&((16 + inner.len()) as u64).to_be_bytes());
        } else if size_mode == 1 {
            // Size 0 (extends to EOF)
            wrapped.extend_from_slice(&0u32.to_be_bytes());
            wrapped.extend_from_slice(&tag);
        } else {
            wrapped.extend_from_slice(&((8 + inner.len()) as u32).to_be_bytes());
            wrapped.extend_from_slice(&tag);
        }
        wrapped.extend_from_slice(&inner);
        inner = wrapped;
    }
    let mut mp4 = Vec::with_capacity(20 + inner.len());
    mp4.extend_from_slice(&20u32.to_be_bytes());
    mp4.extend_from_slice(b"ftyp");
    mp4.extend_from_slice(b"isom");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(b"mp41");
    mp4.extend_from_slice(&inner);
    mp4
}

fn synth_ebml_packet(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    // EBML header ID (0x1A45DFA3)
    out.extend_from_slice(&[0x1A, 0x45, 0xDF, 0xA3]);
    let hdr_body = [0x42, 0x82, 0x84, b'w', b'e', b'b', b'm'];
    out.push(0x80 | (hdr_body.len() as u8));
    out.extend_from_slice(&hdr_body);
    // Segment ID (0x18538067) with unknown size or finite size
    out.extend_from_slice(&[0x18, 0x53, 0x80, 0x67]);
    if (rng.next_u8() & 1) == 0 {
        out.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    } else {
        out.push(0x80 | (rng.next_u8() & 0x7F));
    }
    // Cluster (0x1F43B675) + SimpleBlock (0xA3) with lacing flags
    out.extend_from_slice(&[0x1F, 0x43, 0xB6, 0x75, 0xFF]);
    out.push(0xA3);
    let blk_len = 4 + rng.next_usize(48);
    out.push(0x80 | (blk_len as u8));
    out.extend_from_slice(&rng.fill_bytes(blk_len));
    out
}

fn fuzz_vfs_and_async_io(rng: &mut SplitMix64, case_idx: usize) {
    let adversarial_paths = [
        "",
        "/",
        "\\",
        "..",
        "../..",
        "T:\\..\\..\\Windows\\System32\\cmd.exe",
        "T:\\CON",
        "T:\\COM1.txt",
        "T:\\LPT9 .",
        "T:\\foo:bar:$DATA",
        "\\\\?\\C:\\Windows",
        "\\\\server\\share\\file",
        "/Device/Harddisk0/DR0",
        "/??/C:/Windows",
        "T:\\a\\b\\c\\..\\..\\..\\d",
        "T:\\dir\\*.bin",
        "T:\\dir\\a*a*a*a*a*a*a*a*a*a*b",
        "T:\\\0null",
        "/content/sub/file.dat",
    ];
    let p = adversarial_paths[case_idx % adversarial_paths.len()];
    let _ = is_reserved_win32_device_name(p);
    let _ = normalize_mount_prefix(p);
    let _ = split_guest_dir_and_pattern(p);
    let _ = matches_win32_wildcard(p, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaac");

    // Generate random synthetic path & wildcard strings
    let len = rng.next_usize(64);
    let charset = b"aAbB0123456789/\\.:*?$ \t\0-_~";
    let mut s = String::with_capacity(len);
    for _ in 0..len {
        s.push(charset[rng.next_usize(charset.len())] as char);
    }
    let _ = is_reserved_win32_device_name(&s);
    let _ = normalize_mount_prefix(&s);
    let _ = split_guest_dir_and_pattern(&s);
    let _ = matches_win32_wildcard(&s, &s);
}

#[test]
fn entry957_opus_vp9_hevc_demux_vfs_async_io_1mib_stack_fuzz() {
    run_on_1mib_stack("entry957-al-hle-1mib-fuzz", || {
        let mut rng = SplitMix64::new(0xE957_A11E_C0DE_5EED);
        let platform = MfPlatformState::new();

        // Standard OpusHead (19 bytes, 2ch, 48kHz)
        let mut valid_opus_head = Vec::with_capacity(19);
        valid_opus_head.extend_from_slice(b"OpusHead");
        valid_opus_head.push(1);
        valid_opus_head.push(2);
        valid_opus_head.extend_from_slice(&312u16.to_le_bytes());
        valid_opus_head.extend_from_slice(&48_000u32.to_le_bytes());
        valid_opus_head.extend_from_slice(&0i16.to_le_bytes());
        valid_opus_head.push(0);

        let opus_mft = MftHarness::open_opus(&platform, &valid_opus_head);
        let vp9_mft = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_VP90, &[]);
        let hevc_mft = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_HEVC, &[]);

        // Set up a sandboxed VfsRouter + AsyncIoManager for handle/offset/cancel fuzzing
        let next_handle = Arc::new(AtomicU64::new(0x1000));
        let vfs = VfsRouter::new(Arc::clone(&next_handle));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = AsyncIoManager::with_workers(Arc::clone(&next_handle), threading, 1);
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry957-hle-fuzz",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let port = async_io
            .create_io_completion_port(&vfs, None, None, 0, 1, &recorder)
            .expect("create IOCP");

        for case_idx in 0..FUZZ_CASES {
            let raw_len = rng.next_usize(192);
            let raw = rng.fill_bytes(raw_len);

            // 1. Opus (SILK / Hybrid / CELT) via MFT
            if let Some(ref mft) = opus_mft {
                let pkt = if (case_idx & 1) == 0 {
                    synth_opus_packet(&mut rng)
                } else {
                    raw.clone()
                };
                mft.feed_and_pull(&platform, &pkt);
                if case_idx % 48 == 0 {
                    mft.flush();
                }
            }
            if case_idx % 32 == 0 {
                let bad_head = rng.mutate_bytes(&valid_opus_head);
                let _ = MftHarness::open_opus(&platform, &bad_head);
            }

            // 2. VP9 (Profile 0 & Profile 2, superframes, tiles, compressed header) via MFT
            if let Some(ref mft) = vp9_mft {
                let pkt = if (case_idx & 1) == 0 {
                    synth_vp9_keyframe(&mut rng, (case_idx & 2) != 0)
                } else {
                    raw.clone()
                };
                mft.feed_and_pull(&platform, &pkt);
                if case_idx % 48 == 0 {
                    mft.flush();
                }
            }
            if case_idx % 40 == 0 {
                // Mutated vpcC user_data
                let mut vpcc = vec![0x01, 0x00, 0x00, 0x00, 0x00, 0x0A, 0x80, 0x01, 0x01, 0x01];
                vpcc = rng.mutate_bytes(&vpcc);
                let _ = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_VP90, &vpcc);
            }

            // 3. HEVC (VPS/SPS/PPS/Slice/CABAC/deblock/SAO) via MFT
            if let Some(ref mft) = hevc_mft {
                let pkt = if (case_idx & 1) == 0 {
                    synth_hevc_annex_b(&mut rng)
                } else {
                    raw.clone()
                };
                mft.feed_and_pull(&platform, &pkt);
                if case_idx % 48 == 0 {
                    mft.flush();
                }
            }
            if case_idx % 40 == 0 {
                // Mutated hvcC user_data
                let hvcc_len = 1 + rng.next_usize(64);
                let hvcc = rng.fill_bytes(hvcc_len);
                let _ = MftHarness::open_video(&platform, MF_VIDEO_FORMAT_HEVC, &hvcc);
            }

            // 4. MP4 & Y4M container demuxers
            let mp4_buf = if (case_idx & 1) == 0 {
                synth_mp4_nested(&mut rng)
            } else {
                raw.clone()
            };
            let _ = is_mp4_bytes(&mp4_buf);
            let _ = parse_mp4(&mp4_buf);
            let _ = is_y4m_bytes(&raw);
            let _ = parse_y4m(&raw);

            // 5. WebM / Matroska EBML demuxer
            let ebml_buf = if (case_idx & 1) == 0 {
                synth_ebml_packet(&mut rng)
            } else {
                raw.clone()
            };
            let _ = is_ebml_bytes(&ebml_buf);
            let _ = read_ebml_id(&ebml_buf, 0);
            let _ = read_ebml_size(&ebml_buf, 0);
            let _ = parse_ebml(&ebml_buf);

            // 6. VFS path/wildcard/seek & AsyncIoManager boundary fuzzing
            fuzz_vfs_and_async_io(&mut rng, case_idx);
            let bogus_h = VfsHandle(rng.next_u64());
            let _ = vfs.resolve_guest_path("T:\\nonexistent\\..\\escape");
            let _ = vfs.set_file_pointer_ex(
                bogus_h,
                if (case_idx & 1) == 0 {
                    i64::MIN
                } else {
                    i64::MAX
                },
                match case_idx % 3 {
                    0 => SeekOrigin::Begin,
                    1 => SeekOrigin::Current,
                    _ => SeekOrigin::End,
                },
                &recorder,
            );
            let _ = async_io.read_file_overlapped(
                &vfs,
                bogus_h,
                rng.next_u64(),
                rng.next_usize(1024 * 1024 * 64),
                rng.next_u64(),
                None,
                &recorder,
            );
            let _ = async_io.cancel_io(bogus_h, &recorder);
            if case_idx % 64 == 0 {
                let _ = async_io.post_queued_completion_status(
                    port,
                    rng.next_u32(),
                    rng.next_u64(),
                    rng.next_u64(),
                    &recorder,
                );
                let _ = async_io.get_queued_completion_status(port, 0, &recorder);
            }
            if case_idx % 128 == 0 {
                let _ = async_io.port_concurrency(IoCompletionPortHandle(rng.next_u64()));
            }
        }

        let _ = async_io.close_port(port, &recorder);
        async_io.signal_process_exit();
    });
}
