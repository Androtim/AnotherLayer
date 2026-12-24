//! Entry #788: M13 hardening regression tests + 4x 1,000-case deterministic fuzz harnesses
//! covering `dcomp_com`, `async_io`, `audio_dsound`, `mfplat_demux`, and `veh`.

use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::async_io::{
    AsyncIoManager, IoCompletionPortHandle, OverlappedRequestId, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, INVALID_HANDLE_VALUE, MAX_IOCP_QUEUE_LEN,
    MAX_OVERLAPPED_READ_BYTES,
};
use al_hle::audio_dsound::{
    hle_direct_sound_capture_create, hle_direct_sound_create, live_com_object_count,
    DSERR_BADFORMAT, DSERR_INVALIDCALL, DSERR_INVALIDPARAM, DSERR_OUTOFMEMORY, DS_OK,
    IID_IDIRECTSOUND8, IID_IDIRECTSOUNDBUFFER8, MAX_DSOUND_CAPTURE_BUFFERS_PER_DEVICE,
    MAX_DSOUND_FX_COUNT,
};
use al_hle::audio_wasapi::CaptureAudioSink;
use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK};
use al_hle::dcomp_com::{
    hle_dcomposition_create_device2, IID_IDCOMPOSITION_DESKTOP_DEVICE, IID_IDCOMPOSITION_DEVICE3,
    MAX_DCOMP_SURFACE_DIM, MAX_DCOMP_TARGETS, MAX_DCOMP_TRANSFORM_GROUP_ITEMS,
    MAX_DCOMP_TREE_DEPTH,
};
use al_hle::mfplat_com::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
use al_hle::mfplat_demux::{parse_mp4, parse_y4m};
use al_hle::threading::ThreadingRuntime;
use al_hle::veh::{
    GuestContextRecord, GuestExceptionPointers, GuestExceptionRecord, VehCallback,
    VehDispatchResult, VehHandle, VehManager, EXCEPTION_BREAKPOINT, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_NONCONTINUABLE, MAX_NESTED_EXCEPTION_DEPTH,
    MAX_VCH_HANDLERS, MAX_VEH_HANDLERS,
};
use al_hle::vfs::{VfsHandle, VfsRouter};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static DSOUND_TEST_LOCK: Mutex<()> = Mutex::new(());

// ---- Deterministic SplitMix64 PRNG ----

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
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
}

fn test_recorder(tag: &str) -> al_core::FlightRecorder {
    al_core::FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn make_temp_sandbox(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "al_entry788_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp sandbox");
    dir
}

// ---- Win64 COM VTable Helpers ----

unsafe fn vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = *(obj as *const *const *const c_void);
    *vtbl.add(slot)
}

unsafe fn com_release(obj: *mut c_void) -> u32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(vtbl_slot(obj, 2));
    f(obj)
}

unsafe fn com_qi(obj: *mut c_void, iid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(obj, 0));
    f(obj, iid, ppv)
}

// DirectComposition DesktopDevice vtable helpers (slots per dcomp_com.rs)
unsafe fn dcomp_commit(dev: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> i32 = std::mem::transmute(vtbl_slot(dev, 3));
    f(dev)
}

unsafe fn dcomp_create_visual(dev: *mut c_void, pp_vis: *mut *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 6));
    f(dev, pp_vis)
}

unsafe fn dcomp_create_surface(
    dev: *mut c_void,
    w: u32,
    h: u32,
    fmt: u32,
    alpha: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 8));
    f(dev, w, h, fmt, alpha, pp_out)
}

unsafe fn dcomp_create_virtual_surface(
    dev: *mut c_void,
    w: u32,
    h: u32,
    fmt: u32,
    alpha: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 9));
    f(dev, w, h, fmt, alpha, pp_out)
}

unsafe fn dcomp_create_transform_group(
    dev: *mut c_void,
    items: *const *mut c_void,
    count: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const *mut c_void, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 15));
    f(dev, items, count, pp_out)
}

unsafe fn dcomp_create_target_for_hwnd(
    dev: *mut c_void,
    hwnd: u64,
    topmost: i32,
    pp_tgt: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u64, i32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 24));
    f(dev, hwnd, topmost, pp_tgt)
}

unsafe fn dcomp_create_surface_from_handle(
    dev: *mut c_void,
    handle: u64,
    pp_out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u64, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 25));
    f(dev, handle, pp_out)
}

unsafe fn dcomp_target_set_root(tgt: *mut c_void, vis: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(tgt, 3));
    f(tgt, vis)
}

unsafe fn dcomp_vis_set_offset_x(vis: *mut c_void, x: f32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, f32) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 4));
    f(vis, x)
}

unsafe fn dcomp_vis_set_offset_y(vis: *mut c_void, y: f32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, f32) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 6));
    f(vis, y)
}

unsafe fn dcomp_vis_set_transform(vis: *mut c_void, mat: *const [f32; 6]) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const [f32; 6]) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 8));
    f(vis, mat)
}

unsafe fn dcomp_vis_set_clip(vis: *mut c_void, rect: *const [f32; 4]) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const [f32; 4]) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 14));
    f(vis, rect)
}

unsafe fn dcomp_vis_set_content(vis: *mut c_void, content: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 15));
    f(vis, content)
}

unsafe fn dcomp_vis_add_visual(
    vis: *mut c_void,
    child: *mut c_void,
    above: i32,
    ref_vis: *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void, i32, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 16));
    f(vis, child, above, ref_vis)
}

unsafe fn dcomp_vis_remove_visual(vis: *mut c_void, child: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 17));
    f(vis, child)
}

unsafe fn dcomp_vis_remove_all(vis: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> i32 = std::mem::transmute(vtbl_slot(vis, 18));
    f(vis)
}

unsafe fn dcomp_vis_set_opacity(vis: *mut c_void, op: f32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, f32) -> i32 =
        std::mem::transmute(vtbl_slot(vis, 30));
    f(vis, op)
}

// DirectSound structs & vtable helpers
#[repr(C)]
#[derive(Clone, Copy)]
struct DsBufferDescRaw {
    dw_size: u32,
    dw_flags: u32,
    dw_buffer_bytes: u32,
    dw_reserved: u32,
    lpwfx_format: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WaveFormatExRaw {
    w_format_tag: u16,
    n_channels: u16,
    n_samples_per_sec: u32,
    n_avg_bytes_per_sec: u32,
    n_block_align: u16,
    w_bits_per_sample: u16,
    cb_size: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WaveFormatExtensibleRaw {
    format: WaveFormatExRaw,
    valid_bits_per_sample: u16,
    dw_channel_mask: u32,
    sub_format: [u8; 16],
}

unsafe fn ds_create_sound_buffer(
    ds: *mut c_void,
    desc: *const DsBufferDescRaw,
    pp_buf: *mut *mut c_void,
    unk: *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        *const DsBufferDescRaw,
        *mut *mut c_void,
        *mut c_void,
    ) -> i32 = std::mem::transmute(vtbl_slot(ds, 3));
    f(ds, desc, pp_buf, unk)
}

unsafe fn ds_duplicate_buffer(ds: *mut c_void, src: *mut c_void, pp_dst: *mut *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(ds, 5));
    f(ds, src, pp_dst)
}

unsafe fn dsb_get_current_pos(buf: *mut c_void, p_play: *mut u32, p_write: *mut u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 4));
    f(buf, p_play, p_write)
}

#[allow(clippy::too_many_arguments)]
unsafe fn dsb_lock(
    buf: *mut c_void,
    offset: u32,
    bytes: u32,
    pp1: *mut *mut c_void,
    plen1: *mut u32,
    pp2: *mut *mut c_void,
    plen2: *mut u32,
    flags: u32,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        *mut *mut c_void,
        *mut u32,
        *mut *mut c_void,
        *mut u32,
        u32,
    ) -> i32 = std::mem::transmute(vtbl_slot(buf, 11));
    f(buf, offset, bytes, pp1, plen1, pp2, plen2, flags)
}

unsafe fn dsb_set_current_pos(buf: *mut c_void, new_pos: u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 13));
    f(buf, new_pos)
}

unsafe fn dsb_set_format(buf: *mut c_void, fmt: *const c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 14));
    f(buf, fmt)
}

unsafe fn dsb_set_volume(buf: *mut c_void, vol: i32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, i32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 15));
    f(buf, vol)
}

unsafe fn dsb_set_pan(buf: *mut c_void, pan: i32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, i32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 16));
    f(buf, pan)
}

unsafe fn dsb_set_frequency(buf: *mut c_void, freq: u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 17));
    f(buf, freq)
}

unsafe fn dsb_unlock(buf: *mut c_void, p1: *mut c_void, l1: u32, p2: *mut c_void, l2: u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 19));
    f(buf, p1, l1, p2, l2)
}

unsafe fn dsb_set_fx(buf: *mut c_void, count: u32, desc: *const c_void, res: *mut u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, *const c_void, *mut u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 21));
    f(buf, count, desc, res)
}

unsafe fn dsb_acquire_resources(buf: *mut c_void, flags: u32, count: u32, res: *mut u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, u32, *mut u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 22));
    f(buf, flags, count, res)
}

unsafe fn dsc_create_capture_buffer(
    dsc: *mut c_void,
    desc: *const DsBufferDescRaw,
    pp_buf: *mut *mut c_void,
    unk: *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        *const DsBufferDescRaw,
        *mut *mut c_void,
        *mut c_void,
    ) -> i32 = std::mem::transmute(vtbl_slot(dsc, 3));
    f(dsc, desc, pp_buf, unk)
}

#[allow(clippy::too_many_arguments)]
unsafe fn dscb_lock(
    buf: *mut c_void,
    offset: u32,
    bytes: u32,
    pp1: *mut *mut c_void,
    plen1: *mut u32,
    pp2: *mut *mut c_void,
    plen2: *mut u32,
    flags: u32,
) -> i32 {
    let f: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        *mut *mut c_void,
        *mut u32,
        *mut *mut c_void,
        *mut u32,
        u32,
    ) -> i32 = std::mem::transmute(vtbl_slot(buf, 8));
    f(buf, offset, bytes, pp1, plen1, pp2, plen2, flags)
}

unsafe fn dscb_unlock(buf: *mut c_void, p1: *mut c_void, l1: u32, p2: *mut c_void, l2: u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 11));
    f(buf, p1, l1, p2, l2)
}

unsafe fn dscb_get_fx_status(buf: *mut c_void, count: u32, out: *mut u32) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, *mut u32) -> i32 =
        std::mem::transmute(vtbl_slot(buf, 13));
    f(buf, count, out)
}

// ---- MP4 Box Builders ----

fn mp4_box(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out
}

fn mp4_full_box(tag: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    body.push(version);
    body.extend_from_slice(&flags.to_be_bytes()[1..4]);
    body.extend_from_slice(payload);
    mp4_box(tag, &body)
}

fn build_mp4_with_stsz_and_stsc(
    fixed_size: u32,
    sample_count: u32,
    samples_per_chunk: u32,
    chunk_offset: u32,
) -> Vec<u8> {
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mut mvhd_body = vec![0u8; 16];
    mvhd_body[8..12].copy_from_slice(&1000u32.to_be_bytes());
    mvhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes());
    let mvhd = mp4_full_box(b"mvhd", 0, 0, &mvhd_body);

    let mut mdhd_body = vec![0u8; 16];
    mdhd_body[8..12].copy_from_slice(&1000u32.to_be_bytes());
    mdhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes());
    let mdhd = mp4_full_box(b"mdhd", 0, 0, &mdhd_body);

    let mut hdlr_body = vec![0u8; 16];
    hdlr_body[4..8].copy_from_slice(b"vide");
    let hdlr = mp4_full_box(b"hdlr", 0, 0, &hdlr_body);

    // VisualSampleEntry (avc1): 86 bytes total
    let mut avc1 = vec![0u8; 86];
    avc1[0..4].copy_from_slice(&(86u32).to_be_bytes());
    avc1[4..8].copy_from_slice(b"avc1");
    avc1[32..34].copy_from_slice(&64u16.to_be_bytes());
    avc1[34..36].copy_from_slice(&64u16.to_be_bytes());
    let mut stsd_body = Vec::new();
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&avc1);
    let stsd = mp4_full_box(b"stsd", 0, 0, &stsd_body);

    let mut stts_body = Vec::new();
    stts_body.extend_from_slice(&1u32.to_be_bytes());
    stts_body.extend_from_slice(&sample_count.to_be_bytes());
    stts_body.extend_from_slice(&33u32.to_be_bytes());
    let stts = mp4_full_box(b"stts", 0, 0, &stts_body);

    let mut stsz_body = Vec::new();
    stsz_body.extend_from_slice(&fixed_size.to_be_bytes());
    stsz_body.extend_from_slice(&sample_count.to_be_bytes());
    let stsz = mp4_full_box(b"stsz", 0, 0, &stsz_body);

    let mut stsc_body = Vec::new();
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
    stsc_body.extend_from_slice(&samples_per_chunk.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes()); // sample_desc_idx = 1
    let stsc = mp4_full_box(b"stsc", 0, 0, &stsc_body);

    let mut stco_body = Vec::new();
    stco_body.extend_from_slice(&1u32.to_be_bytes());
    stco_body.extend_from_slice(&chunk_offset.to_be_bytes());
    let stco = mp4_full_box(b"stco", 0, 0, &stco_body);

    let mut stbl_payload = Vec::new();
    stbl_payload.extend_from_slice(&stsd);
    stbl_payload.extend_from_slice(&stts);
    stbl_payload.extend_from_slice(&stsz);
    stbl_payload.extend_from_slice(&stsc);
    stbl_payload.extend_from_slice(&stco);
    let stbl = mp4_box(b"stbl", &stbl_payload);
    let minf = mp4_box(b"minf", &stbl);
    let mut mdia_payload = Vec::new();
    mdia_payload.extend_from_slice(&mdhd);
    mdia_payload.extend_from_slice(&hdlr);
    mdia_payload.extend_from_slice(&minf);
    let mdia = mp4_box(b"mdia", &mdia_payload);
    let trak = mp4_box(b"trak", &mdia);

    let mut moov_payload = Vec::new();
    moov_payload.extend_from_slice(&mvhd);
    moov_payload.extend_from_slice(&trak);
    let moov = mp4_box(b"moov", &moov_payload);

    let mut file = Vec::new();
    file.extend_from_slice(&ftyp);
    file.extend_from_slice(&moov);
    file
}

// ============================================================================
// Targeted Regression Tests (one per module)
// ============================================================================

#[test]
fn regression_dcomp_tree_depth_cap_surface_handle_content_and_target_limits() {
    unsafe {
        let mut dev: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dcomposition_create_device2(
                ptr::null_mut(),
                (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                &mut dev,
            ),
            S_OK
        );
        assert!(!dev.is_null());

        // Surface dimension validation: CreateSurface rejects 0 and > MAX_DCOMP_SURFACE_DIM;
        // CreateVirtualSurface permits 0x0 but rejects > MAX_DCOMP_SURFACE_DIM.
        let mut out: *mut c_void = ptr::null_mut();
        assert_eq!(
            dcomp_create_surface(dev, 0, 64, 0, 0, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_create_surface(dev, MAX_DCOMP_SURFACE_DIM + 1, 64, 0, 0, &mut out),
            E_INVALIDARG
        );
        assert_eq!(dcomp_create_surface(dev, 64, 64, 0, 0, &mut out), S_OK);
        assert_eq!(com_release(out), 0);

        assert_eq!(
            dcomp_create_virtual_surface(dev, 0, 0, 0, 0, &mut out),
            S_OK
        );
        assert_eq!(com_release(out), 0);
        assert_eq!(
            dcomp_create_virtual_surface(dev, MAX_DCOMP_SURFACE_DIM + 1, 0, 0, 0, &mut out),
            E_INVALIDARG
        );

        // SurfaceFromHandle rejects 0 and u64::MAX.
        assert_eq!(
            dcomp_create_surface_from_handle(dev, 0, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_create_surface_from_handle(dev, u64::MAX, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_create_surface_from_handle(dev, 0x1234, &mut out),
            S_OK
        );
        assert_eq!(com_release(out), 0);

        // TransformGroup rejects huge count and non-zero count with null items pointer.
        assert_eq!(
            dcomp_create_transform_group(
                dev,
                ptr::null(),
                MAX_DCOMP_TRANSFORM_GROUP_ITEMS + 1,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_create_transform_group(dev, ptr::null(), 1, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_create_transform_group(dev, ptr::null(), 0, &mut out),
            S_OK
        );
        assert_eq!(com_release(out), 0);

        // Visual tree depth cap (MAX_DCOMP_TREE_DEPTH = 128 edges -> 129 nodes).
        let mut chain: Vec<*mut c_void> = Vec::new();
        for _ in 0..=(MAX_DCOMP_TREE_DEPTH + 1) {
            let mut v: *mut c_void = ptr::null_mut();
            assert_eq!(dcomp_create_visual(dev, &mut v), S_OK);
            chain.push(v);
        }
        // Invalid non-null content pointers rejected on SetContent.
        assert_eq!(
            dcomp_vis_set_content(chain[0], 0x100usize as *mut c_void),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_vis_set_content(chain[0], 0xFFFF_8000_0000_0000usize as *mut c_void),
            E_INVALIDARG
        );

        for idx in 0..MAX_DCOMP_TREE_DEPTH {
            assert_eq!(
                dcomp_vis_add_visual(chain[idx], chain[idx + 1], 1, ptr::null_mut()),
                S_OK
            );
        }
        // Adding one more child pushes depth to MAX_DCOMP_TREE_DEPTH + 1 -> rejected.
        assert_eq!(
            dcomp_vis_add_visual(
                chain[MAX_DCOMP_TREE_DEPTH],
                chain[MAX_DCOMP_TREE_DEPTH + 1],
                1,
                ptr::null_mut(),
            ),
            E_INVALIDARG
        );
        // Removing tail child clears parent link so it can be re-attached under root.
        assert_eq!(
            dcomp_vis_remove_visual(chain[MAX_DCOMP_TREE_DEPTH - 1], chain[MAX_DCOMP_TREE_DEPTH]),
            S_OK
        );
        assert_eq!(
            dcomp_vis_add_visual(chain[0], chain[MAX_DCOMP_TREE_DEPTH], 1, ptr::null_mut()),
            S_OK
        );

        // Target cap (MAX_DCOMP_TARGETS) and invalid hwnd rejection.
        let mut bad_tgt: *mut c_void = ptr::null_mut();
        assert_eq!(
            dcomp_create_target_for_hwnd(dev, 0, 1, &mut bad_tgt),
            E_INVALIDARG
        );
        assert_eq!(
            dcomp_create_target_for_hwnd(dev, u64::MAX, 1, &mut bad_tgt),
            E_INVALIDARG
        );
        let mut targets: Vec<*mut c_void> = Vec::with_capacity(MAX_DCOMP_TARGETS);
        for i in 0..MAX_DCOMP_TARGETS {
            let mut t: *mut c_void = ptr::null_mut();
            assert_eq!(
                dcomp_create_target_for_hwnd(dev, 0x1000 + i as u64, 1, &mut t),
                S_OK
            );
            targets.push(t);
        }
        assert_eq!(
            dcomp_create_target_for_hwnd(dev, 0x9999_9999, 1, &mut bad_tgt),
            E_OUTOFMEMORY
        );

        assert_eq!(dcomp_target_set_root(targets[0], chain[0]), S_OK);
        assert_eq!(dcomp_commit(dev), S_OK);

        for t in targets {
            assert_eq!(com_release(t), 0);
        }
        for v in chain {
            assert_eq!(com_release(v), 0);
        }
        assert_eq!(com_release(dev), 0);
    }
}

#[test]
fn regression_async_io_queue_cap_offset_overflow_max_bytes_and_invalid_handles() {
    let sandbox = make_temp_sandbox("reg_async_io");
    fs::write(sandbox.join("small.bin"), b"0123456789ABCDEF").expect("write test file");

    let next_id = Arc::new(AtomicU64::new(0x1000));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
    vfs.mount_root("T:\\", &sandbox).expect("mount");
    let rec = test_recorder("entry788-async-io-reg");
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));

    // Extreme worker counts clamp safely instead of spawning 100k threads.
    let clamped_mgr = AsyncIoManager::with_workers(Arc::clone(&next_id), Arc::clone(&threading), 0);
    assert_eq!(clamped_mgr.live_worker_count(), 1);
    drop(clamped_mgr);

    let mgr = AsyncIoManager::with_workers(Arc::clone(&next_id), Arc::clone(&threading), 2);
    let fh = vfs
        .create_file("T:\\small.bin", true, &rec)
        .expect("open file");

    // 1. Overlapped read max_bytes cap and offset + max_bytes u64 overflow rejection.
    let err_huge = mgr
        .read_file_overlapped(&vfs, fh, 0, MAX_OVERLAPPED_READ_BYTES + 1, 0x10, None, &rec)
        .unwrap_err();
    assert!(err_huge
        .message()
        .contains(&ERROR_INVALID_PARAMETER.to_string()));

    let err_max = mgr
        .read_file_overlapped(&vfs, fh, 0, usize::MAX, 0x20, None, &rec)
        .unwrap_err();
    assert!(err_max
        .message()
        .contains(&ERROR_INVALID_PARAMETER.to_string()));

    let err_wrap = mgr
        .read_file_overlapped(&vfs, fh, u64::MAX - 8, 16, 0x30, None, &rec)
        .unwrap_err();
    assert!(err_wrap
        .message()
        .contains(&ERROR_INVALID_PARAMETER.to_string()));

    // 2. Invalid handles rejected in CancelIo / CancelIoEx.
    for bad_h in [VfsHandle(0), VfsHandle(INVALID_HANDLE_VALUE)] {
        let e1 = mgr.cancel_io(bad_h, &rec).unwrap_err();
        assert!(e1.message().contains(&ERROR_INVALID_HANDLE.to_string()));
        let e2 = mgr.cancel_io_ex(bad_h, None, &rec).unwrap_err();
        assert!(e2.message().contains(&ERROR_INVALID_HANDLE.to_string()));
    }

    // 3. IOCP completion queue cap (MAX_IOCP_QUEUE_LEN) stops OOM flood.
    let port = mgr
        .create_io_completion_port(&vfs, None, None, 0, 2, &rec)
        .expect("create port");
    for i in 0..MAX_IOCP_QUEUE_LEN {
        mgr.post_queued_completion_status(port, i as u32, 0xAA, i as u64, &rec)
            .expect("within queue cap");
    }
    let full_err = mgr
        .post_queued_completion_status(port, 0, 0xBB, 0, &rec)
        .unwrap_err();
    assert!(full_err
        .message()
        .contains(&ERROR_NOT_ENOUGH_MEMORY.to_string()));

    // Draining with usize::MAX clamps safely and frees the queue.
    let drained = mgr
        .get_queued_completion_status_ex(port, usize::MAX, 0, &rec)
        .expect("drain all");
    assert_eq!(drained.len(), MAX_IOCP_QUEUE_LEN);
    mgr.post_queued_completion_status(port, 42, 0xCC, 1, &rec)
        .expect("post succeeds after drain");

    // 4. GetOverlappedResult with near-overflow timeout_ms must not panic.
    let rid = mgr
        .read_file_overlapped(&vfs, fh, 0, 16, 0x40, None, &rec)
        .expect("valid read");
    let res = mgr
        .get_overlapped_result(rid, true, u32::MAX - 1, &rec)
        .expect("complete read");
    assert!(res.completed);
    assert_eq!(res.data, b"0123456789ABCDEF");
    assert!(mgr.release_request(rid));

    assert!(vfs.close_handle(fh, &rec));
    mgr.on_vfs_handle_closed(fh, &rec);
    assert!(mgr.close_port(port, &rec));
    let _ = fs::remove_dir_all(&sandbox);
}

#[test]
fn regression_dsound_fx_cap_non_canonical_ptrs_lock_bounds_and_capture_unlock() {
    let _guard = DSOUND_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before_live = live_com_object_count();
    unsafe {
        let mut ds: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_direct_sound_create(ptr::null(), &mut ds, ptr::null_mut()),
            DS_OK
        );
        let non_canon = 0xFFFF_8000_0000_0000usize as *mut c_void;

        // Non-canonical pointers rejected without dereference.
        let qi_fn: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            std::mem::transmute(vtbl_slot(ds, 0));
        let mut out_qi: *mut c_void = ptr::null_mut();
        assert_eq!(
            qi_fn(non_canon, &IID_IDIRECTSOUND8, &mut out_qi),
            DSERR_INVALIDPARAM
        );
        assert_eq!(qi_fn(ds, &IID_IDIRECTSOUND8, non_canon.cast()), E_POINTER);

        let wfmt = WaveFormatExRaw {
            w_format_tag: 1,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 0,
        };

        // Primary buffer cannot be duplicated; non-canonical lpwfx_format rejected.
        let bad_primary = DsBufferDescRaw {
            dw_size: std::mem::size_of::<DsBufferDescRaw>() as u32,
            dw_flags: 0x0000_0001, // DSBCAPS_PRIMARYBUFFER
            dw_buffer_bytes: 0,
            dw_reserved: 0,
            lpwfx_format: non_canon,
        };
        let mut prim: *mut c_void = ptr::null_mut();
        assert_eq!(
            ds_create_sound_buffer(ds, &bad_primary, &mut prim, ptr::null_mut()),
            DSERR_INVALIDPARAM
        );

        let ok_primary = DsBufferDescRaw {
            lpwfx_format: ptr::null(),
            ..bad_primary
        };
        assert_eq!(
            ds_create_sound_buffer(ds, &ok_primary, &mut prim, ptr::null_mut()),
            DS_OK
        );
        let mut dup: *mut c_void = ptr::null_mut();
        assert_eq!(ds_duplicate_buffer(ds, prim, &mut dup), DSERR_INVALIDCALL);
        assert_eq!(com_release(prim), 0);

        // Create secondary buffer and test FX caps, Lock bounds, SetCurrentPosition, SetFormat.
        let sec_desc = DsBufferDescRaw {
            dw_size: std::mem::size_of::<DsBufferDescRaw>() as u32,
            dw_flags: 0x0000_8000,
            dw_buffer_bytes: 4096,
            dw_reserved: 0,
            lpwfx_format: (&wfmt as *const WaveFormatExRaw).cast(),
        };
        let mut buf: *mut c_void = ptr::null_mut();
        assert_eq!(
            ds_create_sound_buffer(ds, &sec_desc, &mut buf, ptr::null_mut()),
            DS_OK
        );

        let mut fx_res = [0u32; 4];
        let dummy_fx_desc = 0u64;
        assert_eq!(
            dsb_set_fx(
                buf,
                MAX_DSOUND_FX_COUNT + 1,
                (&dummy_fx_desc as *const u64).cast(),
                fx_res.as_mut_ptr(),
            ),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dsb_set_fx(buf, 1, ptr::null(), fx_res.as_mut_ptr()),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dsb_acquire_resources(buf, 0, u32::MAX, fx_res.as_mut_ptr()),
            DSERR_INVALIDPARAM
        );
        assert_eq!(dsb_set_format(buf, non_canon), DSERR_INVALIDPARAM);
        assert_eq!(dsb_set_current_pos(buf, 4096), DSERR_INVALIDPARAM);
        assert_eq!(dsb_set_current_pos(buf, 1024), DS_OK);

        // Lock rejects offset >= total, bytes > total, bytes == 0, non-null invalid pp2.
        let mut p1: *mut c_void = ptr::null_mut();
        let mut l1 = 0u32;
        let mut p2: *mut c_void = ptr::null_mut();
        let mut l2 = 0u32;
        assert_eq!(
            dsb_lock(buf, 4096, 64, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dsb_lock(buf, 0, 4097, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dsb_lock(buf, 0, 0, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dsb_lock(buf, 0, 64, &mut p1, &mut l1, non_canon.cast(), &mut l2, 0),
            DSERR_INVALIDPARAM
        );
        // Valid wrap-around lock + unlock.
        assert_eq!(
            dsb_lock(buf, 4000, 256, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DS_OK
        );
        assert_eq!(l1, 96);
        assert_eq!(l2, 160);
        assert_eq!(dsb_unlock(buf, p1, l1, p2, l2), DS_OK);

        // Capture buffer lock/unlock/FX/per-device cap regression.
        let mut dsc: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_direct_sound_capture_create(ptr::null(), &mut dsc, ptr::null_mut()),
            DS_OK
        );
        let mut cap_bufs: Vec<*mut c_void> =
            Vec::with_capacity(MAX_DSOUND_CAPTURE_BUFFERS_PER_DEVICE);
        for _ in 0..MAX_DSOUND_CAPTURE_BUFFERS_PER_DEVICE {
            let mut cb: *mut c_void = ptr::null_mut();
            assert_eq!(
                dsc_create_capture_buffer(dsc, &sec_desc, &mut cb, ptr::null_mut()),
                DS_OK
            );
            cap_bufs.push(cb);
        }
        let mut extra_cb: *mut c_void = ptr::null_mut();
        assert_eq!(
            dsc_create_capture_buffer(dsc, &sec_desc, &mut extra_cb, ptr::null_mut()),
            DSERR_OUTOFMEMORY
        );

        // CaptureBuffer Lock rejects bytes == 0, offset >= total; Unlock rejects bogus pointer;
        // GetFXStatus rejects count > MAX_DSOUND_FX_COUNT.
        let cb0 = cap_bufs[0];
        assert_eq!(
            dscb_lock(cb0, 0, 0, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dscb_lock(cb0, 4096, 64, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dscb_unlock(cb0, non_canon, 64, ptr::null_mut(), 0),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dscb_get_fx_status(cb0, MAX_DSOUND_FX_COUNT + 1, fx_res.as_mut_ptr()),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            dscb_lock(cb0, 4000, 128, &mut p1, &mut l1, &mut p2, &mut l2, 0),
            DS_OK
        );
        assert_eq!(l1, 96);
        assert_eq!(l2, 32);
        assert_eq!(dscb_unlock(cb0, p1, l1, p2, l2), DS_OK);

        // Releasing one capture buffer frees a slot.
        assert_eq!(com_release(cap_bufs.pop().unwrap()), 0);
        assert_eq!(
            dsc_create_capture_buffer(dsc, &sec_desc, &mut extra_cb, ptr::null_mut()),
            DS_OK
        );
        assert_eq!(com_release(extra_cb), 0);

        for cb in cap_bufs {
            assert_eq!(com_release(cb), 0);
        }
        assert_eq!(com_release(dsc), 0);
        assert_eq!(com_release(buf), 0);
        assert_eq!(com_release(ds), 0);
    }
    assert_eq!(live_com_object_count(), before_live);
    let _ = CaptureAudioSink::new(128);
}

#[test]
fn regression_mfplat_demux_stsz_bomb_y4m_timestamp_overflow_and_trak_cap() {
    // 1. 12-byte stsz fixed-size bomb with 1M samples in a tiny file (1 sample per chunk).
    let bomb1 = build_mp4_with_stsz_and_stsc(1, 1_000_000, 1, 0);
    assert!(bomb1.len() < 512);
    assert_eq!(
        parse_mp4(&bomb1).unwrap_err(),
        MF_E_UNSUPPORTED_BYTESTREAM_TYPE
    );

    // 2. 12-byte stsz fixed-size bomb with 1M samples all packed into 1 chunk (exceeds file_len).
    let bomb2 = build_mp4_with_stsz_and_stsc(1, 1_000_000, 1_000_000, 0);
    assert!(bomb2.len() < 512);
    assert_eq!(
        parse_mp4(&bomb2).unwrap_err(),
        MF_E_UNSUPPORTED_BYTESTREAM_TYPE
    );

    // 3. Y4M with extreme fps_den = u32::MAX, fps_num = 1 must not overflow or wrap negative.
    let mut y4m = b"YUV4MPEG2 W2 H2 F1:4294967295 C420\nFRAME\n".to_vec();
    y4m.extend_from_slice(&[0x80u8; 6]);
    let parsed = parse_y4m(&y4m).expect("valid extreme-fps y4m");
    assert_eq!(parsed.frame_offsets.len(), 1);
    let dur = parsed.duration_100ns();
    assert!(dur > 0);
    let ts_huge = parsed.frame_timestamp_100ns(usize::MAX);
    assert!(
        ts_huge >= 0,
        "timestamp must saturate non-negative, got {ts_huge}"
    );
    let frame_dur = parsed.frame_duration_100ns();
    assert!(
        frame_dur >= 0,
        "frame duration must saturate non-negative, got {frame_dur}"
    );
}

#[test]
fn regression_veh_handler_caps_and_recursive_continue_dispatch_guard() {
    let veh = Arc::new(VehManager::new(Arc::new(AtomicU64::new(1))));

    // 1. VEH registration cap (MAX_VEH_HANDLERS).
    let mut veh_handles = Vec::with_capacity(MAX_VEH_HANDLERS);
    for _ in 0..MAX_VEH_HANDLERS {
        let h = veh.add_vectored_exception_handler(0, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH));
        assert!(!h.is_null());
        veh_handles.push(h);
    }
    assert!(veh
        .add_vectored_exception_handler(0, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH))
        .is_null());
    assert_eq!(
        veh.remove_vectored_exception_handler(veh_handles.pop().unwrap()),
        1
    );
    let h_readd = veh.add_vectored_exception_handler(1, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH));
    assert!(!h_readd.is_null());
    veh_handles.push(h_readd);

    // 2. VCH registration cap (MAX_VCH_HANDLERS).
    let mut vch_handles = Vec::with_capacity(MAX_VCH_HANDLERS);
    for _ in 0..MAX_VCH_HANDLERS {
        let h = veh.add_vectored_continue_handler(0, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH));
        assert!(!h.is_null());
        vch_handles.push(h);
    }
    assert!(veh
        .add_vectored_continue_handler(0, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH))
        .is_null());
    for h in vch_handles {
        assert_eq!(veh.remove_vectored_continue_handler(h), 1);
    }

    // 3. Direct recursive dispatch_continue_handlers must trip NestedRecursionGuarded instead of stack overflow.
    let veh_c = Arc::clone(&veh);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let h_rec = veh.add_vectored_continue_handler(
        1,
        Arc::new(move |ptrs| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            let inner = veh_c.dispatch_continue_handlers(ptrs.record, ptrs.context);
            if matches!(inner, VehDispatchResult::NestedRecursionGuarded { .. }) {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }),
    );
    let mut rec = GuestExceptionRecord::new(EXCEPTION_BREAKPOINT, 0, 0x1000, &[]);
    let mut ctx = GuestContextRecord::default();
    let res = veh.dispatch_continue_handlers(&mut rec, &mut ctx);
    assert!(!matches!(
        res,
        VehDispatchResult::NoncontinuableViolation { .. }
    ));
    assert_eq!(calls.load(Ordering::Relaxed), MAX_NESTED_EXCEPTION_DEPTH);
    let (_, _, guarded, _) = veh.stats();
    assert_eq!(guarded, 1);

    assert_eq!(veh.remove_vectored_continue_handler(h_rec), 1);
    for h in veh_handles {
        assert_eq!(veh.remove_vectored_exception_handler(h), 1);
    }
    assert_eq!(veh.handler_count(), 0);
    assert_eq!(veh.continue_handler_count(), 0);
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses (4,000 Total Fuzz Cases)
// ============================================================================

#[test]
fn fuzz_1000_dcomp_visual_tree_and_com_ops() {
    let mut rng = SplitMix64::new(0xE788_DC01_0000_1000);
    unsafe {
        let mut dev: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dcomposition_create_device2(
                ptr::null_mut(),
                (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                &mut dev,
            ),
            S_OK
        );
        let mut tgt: *mut c_void = ptr::null_mut();
        assert_eq!(dcomp_create_target_for_hwnd(dev, 0x7880, 1, &mut tgt), S_OK);

        let mut visuals: Vec<*mut c_void> = Vec::new();
        for _ in 0..16 {
            let mut v: *mut c_void = ptr::null_mut();
            assert_eq!(dcomp_create_visual(dev, &mut v), S_OK);
            visuals.push(v);
        }

        let bad_ptrs: [*mut c_void; 4] = [
            ptr::null_mut(),
            0x40usize as *mut c_void,
            0xFFFF_8000_0000_0000usize as *mut c_void,
            usize::MAX as *mut c_void,
        ];

        for _ in 0..1_000 {
            let i = rng.next_usize(visuals.len());
            let j = rng.next_usize(visuals.len());
            let k = rng.next_usize(visuals.len());
            match rng.next_u64() % 13 {
                0 => {
                    let ref_p = match rng.next_u64() % 4 {
                        0 => ptr::null_mut(),
                        1 => visuals[k],
                        2 => bad_ptrs[rng.next_usize(bad_ptrs.len())],
                        _ => visuals[j],
                    };
                    let _ = dcomp_vis_add_visual(
                        visuals[i],
                        visuals[j],
                        (rng.next_u64() & 1) as i32,
                        ref_p,
                    );
                }
                1 => {
                    let child = if (rng.next_u64() % 8) == 0 {
                        bad_ptrs[rng.next_usize(bad_ptrs.len())]
                    } else {
                        visuals[j]
                    };
                    let _ = dcomp_vis_remove_visual(visuals[i], child);
                }
                2 => {
                    let _ = dcomp_vis_remove_all(visuals[i]);
                }
                3 => {
                    let root = if (rng.next_u64() % 5) == 0 {
                        bad_ptrs[rng.next_usize(bad_ptrs.len())]
                    } else {
                        visuals[i]
                    };
                    let _ = dcomp_target_set_root(tgt, root);
                }
                4 => {
                    assert_eq!(dcomp_commit(dev), S_OK);
                }
                5 => {
                    let val = match rng.next_u64() % 6 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        _ => ((rng.next_u64() % 1000) as f32) - 500.0,
                    };
                    let _ = dcomp_vis_set_offset_x(visuals[i], val);
                    let _ = dcomp_vis_set_offset_y(visuals[i], val);
                    let _ = dcomp_vis_set_opacity(visuals[i], val);
                }
                6 => {
                    let mat = [
                        1.0,
                        if (rng.next_u64() % 8) == 0 {
                            f32::NAN
                        } else {
                            0.0
                        },
                        0.0,
                        1.0,
                        i as f32,
                        j as f32,
                    ];
                    let p = if (rng.next_u64() % 8) == 0 {
                        bad_ptrs[rng.next_usize(bad_ptrs.len())].cast()
                    } else {
                        &mat as *const [f32; 6]
                    };
                    let _ = dcomp_vis_set_transform(visuals[i], p);
                }
                7 => {
                    let rect = [
                        0.0,
                        0.0,
                        if (rng.next_u64() % 8) == 0 {
                            f32::INFINITY
                        } else {
                            640.0
                        },
                        480.0,
                    ];
                    let p = if (rng.next_u64() % 8) == 0 {
                        bad_ptrs[rng.next_usize(bad_ptrs.len())].cast()
                    } else {
                        &rect as *const [f32; 4]
                    };
                    let _ = dcomp_vis_set_clip(visuals[i], p);
                }
                8 => {
                    let content = bad_ptrs[rng.next_usize(bad_ptrs.len())];
                    let _ = dcomp_vis_set_content(visuals[i], content);
                }
                9 => {
                    let w = (rng.next_u64() % (u64::from(MAX_DCOMP_SURFACE_DIM) * 2)) as u32;
                    let h = (rng.next_u64() % (u64::from(MAX_DCOMP_SURFACE_DIM) * 2)) as u32;
                    let mut surf: *mut c_void = ptr::null_mut();
                    if dcomp_create_surface(dev, w, h, 0, 0, &mut surf) == S_OK {
                        assert_eq!(com_release(surf), 0);
                    }
                }
                10 => {
                    let hnd = match rng.next_u64() % 4 {
                        0 => 0,
                        1 => u64::MAX,
                        _ => rng.next_u64(),
                    };
                    let mut surf: *mut c_void = ptr::null_mut();
                    if dcomp_create_surface_from_handle(dev, hnd, &mut surf) == S_OK {
                        assert_eq!(com_release(surf), 0);
                    }
                }
                11 => {
                    let count =
                        (rng.next_u64() % (u64::from(MAX_DCOMP_TRANSFORM_GROUP_ITEMS) + 16)) as u32;
                    let mut grp: *mut c_void = ptr::null_mut();
                    let items = if (rng.next_u64() & 1) == 0 {
                        ptr::null()
                    } else {
                        bad_ptrs[rng.next_usize(bad_ptrs.len())].cast()
                    };
                    if dcomp_create_transform_group(dev, items, count, &mut grp) == S_OK {
                        assert_eq!(com_release(grp), 0);
                    }
                }
                _ => {
                    let iid = if (rng.next_u64() & 1) == 0 {
                        &IID_IDCOMPOSITION_DEVICE3
                    } else {
                        &IID_IUNKNOWN
                    };
                    let mut out: *mut c_void = ptr::null_mut();
                    if com_qi(dev, iid, &mut out) == S_OK {
                        let _ = com_release(out);
                    }
                }
            }
        }

        for v in visuals {
            assert_eq!(com_release(v), 0);
        }
        assert_eq!(com_release(tgt), 0);
        assert_eq!(com_release(dev), 0);
    }
}

#[test]
fn fuzz_1000_async_io_iocp_and_veh_sequences() {
    let sandbox = make_temp_sandbox("fuzz_asyncio_veh");
    fs::write(sandbox.join("io.bin"), vec![0x5Au8; 4096]).expect("write io.bin");

    let next_id = Arc::new(AtomicU64::new(0x8000));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
    vfs.mount_root("T:\\", &sandbox).expect("mount");
    let rec = test_recorder("entry788-fuzz-asyncio-veh");
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
    let mgr = AsyncIoManager::with_workers(Arc::clone(&next_id), Arc::clone(&threading), 2);
    let veh = Arc::new(VehManager::new(Arc::clone(&next_id)));

    let fh = vfs.create_file("T:\\io.bin", true, &rec).expect("open");
    let mut ports: Vec<IoCompletionPortHandle> = Vec::new();
    let mut reqs: Vec<OverlappedRequestId> = Vec::new();
    let mut veh_hs: Vec<VehHandle> = Vec::new();
    let mut vch_hs: Vec<VehHandle> = Vec::new();

    let mut rng = SplitMix64::new(0xE788_A100_0000_2000);

    for iter in 0..1_000u32 {
        match rng.next_u64() % 14 {
            0 => {
                if ports.len() < 16 {
                    let conc = (rng.next_u64() % 256) as u32;
                    if let Ok(p) = mgr.create_io_completion_port(&vfs, None, None, 0, conc, &rec) {
                        ports.push(p);
                    }
                }
            }
            1 => {
                let p = if !ports.is_empty() && (rng.next_u64() % 4) != 0 {
                    ports[rng.next_usize(ports.len())]
                } else {
                    IoCompletionPortHandle(rng.next_u64())
                };
                let _ = mgr.post_queued_completion_status(
                    p,
                    rng.next_u64() as u32,
                    rng.next_u64(),
                    rng.next_u64(),
                    &rec,
                );
            }
            2 => {
                let p = if !ports.is_empty() {
                    ports[rng.next_usize(ports.len())]
                } else {
                    IoCompletionPortHandle(0)
                };
                let max_e = match rng.next_u64() % 4 {
                    0 => 0,
                    1 => usize::MAX,
                    _ => 1 + rng.next_usize(16),
                };
                let _ = mgr.get_queued_completion_status_ex(p, max_e, 0, &rec);
            }
            3 => {
                let (off, len) = match rng.next_u64() % 5 {
                    0 => (u64::MAX - 4, 16),
                    1 => (0, MAX_OVERLAPPED_READ_BYTES + 1),
                    2 => (0, usize::MAX),
                    _ => (rng.next_u64() % 8192, rng.next_usize(512)),
                };
                if let Ok(rid) =
                    mgr.read_file_overlapped(&vfs, fh, off, len, rng.next_u64(), None, &rec)
                {
                    reqs.push(rid);
                }
            }
            4 => {
                let h = match rng.next_u64() % 4 {
                    0 => VfsHandle(0),
                    1 => VfsHandle(INVALID_HANDLE_VALUE),
                    _ => fh,
                };
                let _ = mgr.cancel_io(h, &rec);
            }
            5 => {
                let h = match rng.next_u64() % 4 {
                    0 => VfsHandle(0),
                    1 => VfsHandle(INVALID_HANDLE_VALUE),
                    _ => fh,
                };
                let ov_ptr = if (rng.next_u64() & 1) == 0 {
                    Some(rng.next_u64())
                } else {
                    None
                };
                let _ = mgr.cancel_io_ex(h, ov_ptr, &rec);
            }
            6 => {
                if !reqs.is_empty() {
                    let idx = rng.next_usize(reqs.len());
                    let rid = reqs[idx];
                    let _ = mgr.get_overlapped_result(rid, false, 0, &rec);
                    if mgr.release_request(rid) {
                        reqs.swap_remove(idx);
                    }
                } else {
                    let _ = mgr.get_overlapped_result(
                        OverlappedRequestId(rng.next_u64()),
                        false,
                        0,
                        &rec,
                    );
                }
            }
            7 => {
                if !ports.is_empty() && (rng.next_u64() % 3) == 0 {
                    let p = ports.swap_remove(rng.next_usize(ports.len()));
                    let _ = mgr.close_port(p, &rec);
                }
            }
            8 => {
                let first = (rng.next_u64() & 1) as u32;
                let disp = match rng.next_u64() % 3 {
                    0 => EXCEPTION_CONTINUE_EXECUTION,
                    1 => EXCEPTION_CONTINUE_SEARCH,
                    _ => 77,
                };
                let cb: Option<VehCallback> = if (rng.next_u64() % 10) == 0 {
                    None
                } else {
                    Some(Arc::new(move |_: &mut GuestExceptionPointers<'_>| disp))
                };
                let h = veh.add_vectored_exception_handler_checked(first, cb);
                if !h.is_null() {
                    veh_hs.push(h);
                }
            }
            9 => {
                let first = (rng.next_u64() & 1) as u32;
                let h = veh
                    .add_vectored_continue_handler(first, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH));
                if !h.is_null() {
                    vch_hs.push(h);
                }
            }
            10 => {
                if !veh_hs.is_empty() {
                    let h = veh_hs.swap_remove(rng.next_usize(veh_hs.len()));
                    assert_eq!(veh.remove_vectored_exception_handler(h), 1);
                    assert_eq!(veh.remove_vectored_exception_handler(h), 0);
                } else {
                    assert_eq!(
                        veh.remove_vectored_exception_handler(VehHandle(rng.next_u64())),
                        0
                    );
                }
            }
            11 => {
                if !vch_hs.is_empty() {
                    let h = vch_hs.swap_remove(rng.next_usize(vch_hs.len()));
                    assert_eq!(veh.remove_vectored_continue_handler(h), 1);
                    assert_eq!(veh.remove_vectored_continue_handler(h), 0);
                } else {
                    assert_eq!(
                        veh.remove_vectored_continue_handler(VehHandle(rng.next_u64())),
                        0
                    );
                }
            }
            12 => {
                let flags = if (rng.next_u64() % 6) == 0 {
                    EXCEPTION_NONCONTINUABLE
                } else {
                    0
                };
                let mut ctx = GuestContextRecord {
                    rip: 0x0001_4000_0000 + u64::from(iter),
                    ..GuestContextRecord::default()
                };
                let _ = veh.raise_exception(EXCEPTION_BREAKPOINT, flags, &[1, 2], &mut ctx, None);
            }
            _ => {
                let mut rec_ex =
                    GuestExceptionRecord::new(EXCEPTION_BREAKPOINT, 0, 0x2000, &[0; 20]);
                let mut ctx = GuestContextRecord::default();
                let _ = veh.dispatch_continue_handlers(&mut rec_ex, &mut ctx);
            }
        }
    }

    for rid in reqs {
        let _ = mgr.get_overlapped_result(rid, true, 5_000, &rec);
        assert!(mgr.release_request(rid));
    }
    for p in ports {
        assert!(mgr.close_port(p, &rec));
    }
    for h in veh_hs {
        assert_eq!(veh.remove_vectored_exception_handler(h), 1);
    }
    for h in vch_hs {
        assert_eq!(veh.remove_vectored_continue_handler(h), 1);
    }
    assert!(vfs.close_handle(fh, &rec));
    mgr.on_vfs_handle_closed(fh, &rec);
    assert_eq!(mgr.open_port_count(), 0);
    assert_eq!(mgr.active_request_count(), 0);
    assert_eq!(mgr.retained_request_count(), 0);
    assert_eq!(veh.handler_count(), 0);
    assert_eq!(veh.continue_handler_count(), 0);
    let _ = fs::remove_dir_all(&sandbox);
}

#[test]
fn fuzz_1000_dsound_format_lock_unlock_and_capture_ops() {
    let _guard = DSOUND_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before_live = live_com_object_count();
    let mut rng = SplitMix64::new(0xE788_D500_0000_3000);

    const PCM_SUBFORMAT: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];
    const FLOAT_SUBFORMAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];

    unsafe {
        let mut ds: *mut c_void = ptr::null_mut();
        let mut dsc: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_direct_sound_create(ptr::null(), &mut ds, ptr::null_mut()),
            DS_OK
        );
        assert_eq!(
            hle_direct_sound_capture_create(ptr::null(), &mut dsc, ptr::null_mut()),
            DS_OK
        );

        let base_fmt = WaveFormatExRaw {
            w_format_tag: 1,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 0,
        };
        let base_desc = DsBufferDescRaw {
            dw_size: std::mem::size_of::<DsBufferDescRaw>() as u32,
            dw_flags: 0x0000_8000,
            dw_buffer_bytes: 8192,
            dw_reserved: 0,
            lpwfx_format: (&base_fmt as *const WaveFormatExRaw).cast(),
        };
        let mut main_buf: *mut c_void = ptr::null_mut();
        let mut cap_buf: *mut c_void = ptr::null_mut();
        assert_eq!(
            ds_create_sound_buffer(ds, &base_desc, &mut main_buf, ptr::null_mut()),
            DS_OK
        );
        assert_eq!(
            dsc_create_capture_buffer(dsc, &base_desc, &mut cap_buf, ptr::null_mut()),
            DS_OK
        );

        let bad_ptrs: [*mut c_void; 3] = [
            ptr::null_mut(),
            0x80usize as *mut c_void,
            0xFFFF_8000_0000_0000usize as *mut c_void,
        ];

        for _ in 0..1_000 {
            let mut ext = WaveFormatExtensibleRaw {
                format: WaveFormatExRaw {
                    w_format_tag: match rng.next_u64() % 5 {
                        0 => 1,
                        1 => 3,
                        2 => 0xFFFE,
                        3 => 0,
                        _ => rng.next_u64() as u16,
                    },
                    n_channels: (rng.next_u64() % 12) as u16,
                    n_samples_per_sec: match rng.next_u64() % 5 {
                        0 => 0,
                        1 => 44_100,
                        2 => 48_000,
                        3 => 500_000,
                        _ => (rng.next_u64() % 400_000) as u32,
                    },
                    n_avg_bytes_per_sec: rng.next_u64() as u32,
                    n_block_align: (rng.next_u64() % 64) as u16,
                    w_bits_per_sample: match rng.next_u64() % 7 {
                        0 => 0,
                        1 => 8,
                        2 => 16,
                        3 => 24,
                        4 => 32,
                        5 => 64,
                        _ => 12,
                    },
                    cb_size: if (rng.next_u64() & 1) == 0 { 22 } else { 0 },
                },
                valid_bits_per_sample: (rng.next_u64() % 40) as u16,
                dw_channel_mask: 3,
                sub_format: match rng.next_u64() % 3 {
                    0 => PCM_SUBFORMAT,
                    1 => FLOAT_SUBFORMAT,
                    _ => [0xAA; 16],
                },
            };

            match rng.next_u64() % 11 {
                0 => {
                    let bytes = match rng.next_u64() % 5 {
                        0 => 0,
                        1 => 3,
                        2 => 4096,
                        3 => 0x1000_0000,
                        _ => 16 + (rng.next_u64() as u32 % 16_384),
                    };
                    let desc = DsBufferDescRaw {
                        dw_size: if (rng.next_u64() % 8) == 0 {
                            8
                        } else {
                            std::mem::size_of::<DsBufferDescRaw>() as u32
                        },
                        dw_flags: if (rng.next_u64() % 6) == 0 { 1 } else { 0x8000 },
                        dw_buffer_bytes: bytes,
                        dw_reserved: 0,
                        lpwfx_format: if (rng.next_u64() % 8) == 0 {
                            bad_ptrs[rng.next_usize(bad_ptrs.len())]
                        } else {
                            (&ext as *const WaveFormatExtensibleRaw).cast()
                        },
                    };
                    let mut tmp: *mut c_void = ptr::null_mut();
                    let hr = ds_create_sound_buffer(ds, &desc, &mut tmp, ptr::null_mut());
                    if hr == DS_OK {
                        assert!(!tmp.is_null());
                        assert_eq!(com_release(tmp), 0);
                    } else {
                        assert!(
                            hr == DSERR_INVALIDPARAM
                                || hr == DSERR_BADFORMAT
                                || hr == DSERR_OUTOFMEMORY
                        );
                    }
                }
                1 => {
                    let mut p1: *mut c_void = ptr::null_mut();
                    let mut l1 = 0u32;
                    let mut p2: *mut c_void = ptr::null_mut();
                    let mut l2 = 0u32;
                    let off = (rng.next_u64() % 12_000) as u32;
                    let len = (rng.next_u64() % 12_000) as u32;
                    let flags = (rng.next_u64() & 3) as u32;
                    if dsb_lock(
                        main_buf, off, len, &mut p1, &mut l1, &mut p2, &mut l2, flags,
                    ) == DS_OK
                    {
                        assert!(l1 as usize <= 8192 && l2 as usize <= 8192);
                        assert_eq!(dsb_unlock(main_buf, p1, l1, p2, l2), DS_OK);
                    }
                }
                2 => {
                    let _ = dsb_unlock(
                        main_buf,
                        bad_ptrs[rng.next_usize(bad_ptrs.len())],
                        rng.next_u64() as u32,
                        ptr::null_mut(),
                        0,
                    );
                }
                3 => {
                    let mut p1: *mut c_void = ptr::null_mut();
                    let mut l1 = 0u32;
                    let mut p2: *mut c_void = ptr::null_mut();
                    let mut l2 = 0u32;
                    let off = (rng.next_u64() % 12_000) as u32;
                    let len = (rng.next_u64() % 12_000) as u32;
                    let flags = (rng.next_u64() & 2) as u32;
                    if dscb_lock(cap_buf, off, len, &mut p1, &mut l1, &mut p2, &mut l2, flags)
                        == DS_OK
                    {
                        assert_eq!(dscb_unlock(cap_buf, p1, l1, p2, l2), DS_OK);
                    }
                }
                4 => {
                    let _ =
                        dsb_set_format(main_buf, (&mut ext as *mut WaveFormatExtensibleRaw).cast());
                }
                5 => {
                    let _ = dsb_set_current_pos(main_buf, (rng.next_u64() % 16_384) as u32);
                    let mut play = 0u32;
                    let mut write = 0u32;
                    assert_eq!(dsb_get_current_pos(main_buf, &mut play, &mut write), DS_OK);
                    assert!(play < 8192 && write < 8192);
                }
                6 => {
                    let _ = dsb_set_volume(main_buf, (rng.next_u64() as i32) % 20_000);
                    let _ = dsb_set_pan(main_buf, (rng.next_u64() as i32) % 20_000);
                    let _ = dsb_set_frequency(main_buf, (rng.next_u64() % 500_000) as u32);
                }
                7 => {
                    let mut res = [0u32; 4];
                    let cnt = if (rng.next_u64() & 1) == 0 {
                        MAX_DSOUND_FX_COUNT + (rng.next_u64() as u32 % 1000) + 1
                    } else {
                        (rng.next_u64() % 4) as u32
                    };
                    let dummy = 0u64;
                    let _ = dsb_set_fx(
                        main_buf,
                        cnt,
                        (&dummy as *const u64).cast(),
                        res.as_mut_ptr(),
                    );
                    let _ = dsb_acquire_resources(main_buf, 0, cnt, res.as_mut_ptr());
                    let _ = dscb_get_fx_status(cap_buf, cnt, res.as_mut_ptr());
                }
                8 => {
                    let mut dup: *mut c_void = ptr::null_mut();
                    if ds_duplicate_buffer(ds, main_buf, &mut dup) == DS_OK {
                        assert_eq!(com_release(dup), 0);
                    }
                }
                9 => {
                    let mut out: *mut c_void = ptr::null_mut();
                    if com_qi(main_buf, &IID_IDIRECTSOUNDBUFFER8, &mut out) == DS_OK {
                        let _ = com_release(out);
                    }
                }
                _ => {
                    let _ = dscb_unlock(
                        cap_buf,
                        bad_ptrs[rng.next_usize(bad_ptrs.len())],
                        rng.next_u64() as u32,
                        ptr::null_mut(),
                        0,
                    );
                }
            }
        }

        assert_eq!(com_release(cap_buf), 0);
        assert_eq!(com_release(main_buf), 0);
        assert_eq!(com_release(dsc), 0);
        assert_eq!(com_release(ds), 0);
    }
    assert_eq!(live_com_object_count(), before_live);
}

#[test]
fn fuzz_1000_mfplat_demux_mp4_and_y4m_containers() {
    let mut rng = SplitMix64::new(0xE788_DE00_0000_4000);
    let seed_mp4 = build_mp4_with_stsz_and_stsc(4, 2, 2, 0);
    let mut seed_y4m = b"YUV4MPEG2 W4 H4 F30:1 C420\nFRAME\n".to_vec();
    seed_y4m.extend_from_slice(&[0x40u8; 24]);

    for iter in 0..1_000usize {
        let mut buf = match iter % 4 {
            0 => seed_mp4.clone(),
            1 => seed_y4m.clone(),
            2 => {
                // Adversarial MP4 box header + mutated tables
                let fixed_sz = (rng.next_u64() % 8) as u32;
                let smp_cnt = if (rng.next_u64() % 4) == 0 {
                    1_000_000
                } else {
                    (rng.next_u64() % 16) as u32
                };
                let spc = if (rng.next_u64() % 4) == 0 {
                    u32::MAX
                } else {
                    (rng.next_u64() % 16) as u32
                };
                build_mp4_with_stsz_and_stsc(fixed_sz, smp_cnt, spc, rng.next_u64() as u32)
            }
            _ => {
                let len = rng.next_usize(256);
                let mut v = Vec::with_capacity(len + 16);
                if (rng.next_u64() & 1) == 0 {
                    v.extend_from_slice(b"YUV4MPEG2 ");
                } else {
                    v.extend_from_slice(&mp4_box(b"ftyp", b"isom\x00\x00\x00\x00"));
                }
                for _ in 0..len {
                    v.push(rng.next_u8());
                }
                v
            }
        };

        let mutations = 1 + rng.next_usize(8);
        for _ in 0..mutations {
            if buf.is_empty() {
                break;
            }
            let idx = rng.next_usize(buf.len());
            match rng.next_u64() % 5 {
                0 => buf[idx] = rng.next_u8(),
                1 => buf[idx] = 0xFF,
                2 => buf[idx] = 0x00,
                3 => buf[idx] = 0x01,
                _ => buf[idx] ^= 1u8 << (rng.next_u64() % 8),
            }
        }
        if iter % 5 == 0 && buf.len() > 4 {
            let cut = rng.next_usize(buf.len());
            buf.truncate(cut);
        }

        if let Ok(mp4) = parse_mp4(&buf) {
            for s in &mp4.streams {
                let _ = s.sample_pts_100ns(0);
                let _ = s.sample_pts_100ns(usize::MAX);
            }
        }
        if let Ok(y4m) = parse_y4m(&buf) {
            let _ = y4m.duration_100ns();
            assert!(y4m.frame_timestamp_100ns(0) >= 0);
            assert!(y4m.frame_timestamp_100ns(usize::MAX) >= 0);
            assert!(y4m.frame_duration_100ns() >= 0);
        }
    }
}
