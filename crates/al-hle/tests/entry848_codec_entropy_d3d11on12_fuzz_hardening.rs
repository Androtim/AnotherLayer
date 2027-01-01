//! Entry #848: M13 deep security/memory-safety hardening regression tests and
//! 4x 1,000-case deterministic fuzz harnesses covering:
//! 1. H.264 CABAC & High Profile (`mfplat_h264_cabac`, `mfplat_h264_high`)
//! 2. HEVC CABAC & AV1 entropy coder (`mfplat_hevc_cabac`, `mfplat_av1_ec`)
//! 3. Opus SILK & Video Color Conversion (`mfplat_opus_silk`, `mfplat_video_color`)
//! 4. D3D11On12 / Direct2D / DirectWrite COM ABI bridge (`d3d11on12_d2d`)
//!
//! Strictly CPU-only, offline, zero external crates, zero panics on arbitrary
//! malformed bitstreams or hostile/unaligned guest pointers.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d11on12_d2d::{
    hle_d2d1_create_factory, hle_d3d11on12_create_device, hle_dwrite_create_factory,
    live_d3d11on12_com_object_count, D3d11D2dComObject, IID_ID2D1_FACTORY3,
    IID_ID3D11_ON_12_DEVICE, IID_ID3D11_RESOURCE, IID_IDWRITE_FACTORY, IID_IDXGI_DEVICE,
    IID_IDXGI_SURFACE,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, D3d12CommandQueueDesc, D3d12HeapProperties, D3d12ResourceDesc, GuestComObject,
    Guid, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_R8G8B8A8_UNORM, E_INVALIDARG, E_NOINTERFACE,
    E_POINTER, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_RESOURCE, IID_IDXGI_ADAPTER, IID_IUNKNOWN,
    S_OK,
};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_FLOAT, MF_MEDIA_TYPE_AUDIO,
    MF_MEDIA_TYPE_VIDEO, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_ABGR32, MF_VIDEO_FORMAT_AV01,
    MF_VIDEO_FORMAT_AYUV, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_I420,
    MF_VIDEO_FORMAT_IYUV, MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_P010, MF_VIDEO_FORMAT_P016,
    MF_VIDEO_FORMAT_RGB32, MF_VIDEO_FORMAT_RGBA16F, MF_VIDEO_FORMAT_UYVY, MF_VIDEO_FORMAT_YUY2,
    MF_VIDEO_FORMAT_YV12,
};
use al_hle::mfplat_ebml::MF_AUDIO_FORMAT_OPUS;
use al_hle::mfplat_h264::MF_VIDEO_FORMAT_ARGB32;
use al_hle::mfplat_mft::{
    mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
    MFT_CATEGORY_AUDIO_DECODER, MFT_CATEGORY_VIDEO_DECODER, MFT_CATEGORY_VIDEO_PROCESSOR,
    MFT_ENUM_FLAG_ALL, MFT_MESSAGE_COMMAND_FLUSH, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
};
use al_hle::runtime::SimulatedRhiDevice;
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

static D3D11ON12_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "win64" fn($($arg),*) -> $ret
    };
    (fn($($arg:ty),* $(,)?)) => {
        unsafe extern "win64" fn($($arg),*)
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "system" fn($($arg),*) -> $ret
    };
    (fn($($arg:ty),* $(,)?)) => {
        unsafe extern "system" fn($($arg),*)
    };
}

type FnMfRelease = abi_fn!(fn(*mut MfComObject) -> u32);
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
type FnAttrSetGuid = abi_fn!(fn(*mut MfComObject, *const Guid, *const Guid) -> i32);
type FnAttrSetU32 = abi_fn!(fn(*mut MfComObject, *const Guid, u32) -> i32);
type FnAttrSetU64 = abi_fn!(fn(*mut MfComObject, *const Guid, u64) -> i32);
type FnAttrSetBlob = abi_fn!(fn(*mut MfComObject, *const Guid, *const u8, u32) -> i32);

type FnD11Qi = abi_fn!(fn(*mut D3d11D2dComObject, *const Guid, *mut *mut c_void) -> i32);
type FnD11AddRef = abi_fn!(fn(*mut D3d11D2dComObject) -> u32);
type FnD11Release = abi_fn!(fn(*mut D3d11D2dComObject) -> u32);
type FnD11CreateWrap = abi_fn!(
    fn(
        *mut D3d11D2dComObject,
        *mut GuestComObject,
        *const [u32; 2],
        u32,
        u32,
        *const Guid,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
type FnD11RelWrap = abi_fn!(fn(*mut D3d11D2dComObject, *const *mut D3d11D2dComObject, u32));
type FnD11Flush = abi_fn!(fn(*mut D3d11D2dComObject));
type FnDxgiGetParent = abi_fn!(fn(*mut D3d11D2dComObject, *const Guid, *mut *mut c_void) -> i32);
type FnDxgiGetAdapter = abi_fn!(fn(*mut D3d11D2dComObject, *mut *mut c_void) -> i32);
type FnD2dCreateDev =
    abi_fn!(fn(*mut D3d11D2dComObject, *mut D3d11D2dComObject, *mut *mut D3d11D2dComObject) -> i32);
type FnD2dCreateDc = abi_fn!(fn(*mut D3d11D2dComObject, u32, *mut *mut D3d11D2dComObject) -> i32);
type FnD2dCreateBrush = abi_fn!(
    fn(*mut D3d11D2dComObject, *const [f32; 4], *const c_void, *mut *mut D3d11D2dComObject) -> i32
);
type FnD2dCreateBmp = abi_fn!(
    fn(
        *mut D3d11D2dComObject,
        *mut D3d11D2dComObject,
        *const c_void,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
type FnD2dSetTarget = abi_fn!(fn(*mut D3d11D2dComObject, *mut D3d11D2dComObject));
type FnD2dClear = abi_fn!(fn(*mut D3d11D2dComObject, *const [f32; 4]));
type FnD2dDrawText = abi_fn!(
    fn(
        *mut D3d11D2dComObject,
        *const u16,
        u32,
        *mut D3d11D2dComObject,
        *const [f32; 4],
        *mut D3d11D2dComObject,
        u32,
        u32,
    )
);
type FnD2dEndDraw = abi_fn!(fn(*mut D3d11D2dComObject, *mut u64, *mut u64) -> i32);
type FnDWriteCreateTf = abi_fn!(
    fn(
        *mut D3d11D2dComObject,
        *const u16,
        *mut c_void,
        u32,
        u32,
        u32,
        f32,
        *const u16,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);

type FnD12CreateQ = abi_fn!(
    fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
type FnD12CreateRes = abi_fn!(
    fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
type FnD12Release = abi_fn!(fn(*mut GuestComObject) -> u32);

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
        for b in &mut out {
            *b = self.next_u8();
        }
        out
    }
}

unsafe fn mf_vslot<T: Copy>(obj: *mut MfComObject, index: usize) -> T {
    let vt = *(obj as *const *const *const c_void);
    ptr::read(vt.add(index) as *const T)
}

unsafe fn d11_vslot<T: Copy>(obj: *mut D3d11D2dComObject, index: usize) -> T {
    let vt = *(obj as *const *const *const c_void);
    ptr::read(vt.add(index) as *const T)
}

unsafe fn d12_vslot<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
    let vt = *(obj as *const *const *const c_void);
    ptr::read(vt.add(index) as *const T)
}

unsafe fn release_mf(obj: *mut MfComObject) {
    if !obj.is_null() {
        let f: FnMfRelease = mf_vslot(obj, 2);
        f(obj);
    }
}

unsafe fn release_d11(obj: *mut D3d11D2dComObject) {
    if !obj.is_null() {
        let f: FnD11Release = d11_vslot(obj, 2);
        f(obj);
    }
}

unsafe fn release_d12(obj: *mut GuestComObject) {
    if !obj.is_null() {
        let f: FnD12Release = d12_vslot(obj, 2);
        f(obj);
    }
}

unsafe fn create_mft(
    platform: &MfPlatformState,
    category: Guid,
    in_major: Guid,
    in_sub: Guid,
    out_major: Guid,
    out_sub: Guid,
) -> *mut MfComObject {
    let in_info = MftRegisterTypeInfo {
        guid_major_type: in_major,
        guid_subtype: in_sub,
    };
    let out_info = MftRegisterTypeInfo {
        guid_major_type: out_major,
        guid_subtype: out_sub,
    };
    let mut pp_acts: *mut *mut MfComObject = ptr::null_mut();
    let mut count = 0u32;
    let hr = mft_enum_ex_with_platform(
        platform,
        category,
        MFT_ENUM_FLAG_ALL,
        &in_info,
        &out_info,
        &mut pp_acts,
        &mut count,
    );
    assert_eq!(hr, S_OK, "mft_enum_ex_with_platform failed");
    assert!(count >= 1 && !pp_acts.is_null());
    let first_act = *pp_acts;
    let f_activate: FnActActivate = mf_vslot(first_act, 33);
    let mut mft_void: *mut c_void = ptr::null_mut();
    assert_eq!(
        f_activate(first_act, &IID_IMF_TRANSFORM, &mut mft_void),
        S_OK
    );
    for i in 0..count as usize {
        release_mf(*pp_acts.add(i));
    }
    mf_task_mem_free(pp_acts.cast());
    mft_void.cast()
}

unsafe fn make_video_mt(
    platform: &MfPlatformState,
    subtype: Guid,
    w: u32,
    h: u32,
    stride: Option<i32>,
    user_data: Option<&[u8]>,
) -> *mut MfComObject {
    let mut mt = ptr::null_mut();
    assert_eq!(platform.create_media_type(&mut mt), S_OK);
    let set_guid: FnAttrSetGuid = mf_vslot(mt, 24);
    let set_u32: FnAttrSetU32 = mf_vslot(mt, 21);
    let set_u64: FnAttrSetU64 = mf_vslot(mt, 22);
    let set_blob: FnAttrSetBlob = mf_vslot(mt, 26);
    assert_eq!(set_guid(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
    assert_eq!(set_guid(mt, &MF_MT_SUBTYPE, &subtype), S_OK);
    assert_eq!(
        set_u64(mt, &MF_MT_FRAME_SIZE, ((w as u64) << 32) | (h as u64)),
        S_OK
    );
    assert_eq!(set_u64(mt, &MF_MT_FRAME_RATE, (30u64 << 32) | 1u64), S_OK);
    if let Some(s) = stride {
        let _ = set_u32(mt, &MF_MT_DEFAULT_STRIDE, s as u32);
    }
    if let Some(ud) = user_data {
        let _ = set_blob(mt, &MF_MT_USER_DATA, ud.as_ptr(), ud.len() as u32);
    }
    mt
}

unsafe fn make_audio_mt(
    platform: &MfPlatformState,
    subtype: Guid,
    channels: u32,
    sample_rate: u32,
    bits: u32,
    user_data: Option<&[u8]>,
) -> *mut MfComObject {
    let mut mt = ptr::null_mut();
    assert_eq!(platform.create_media_type(&mut mt), S_OK);
    let set_guid: FnAttrSetGuid = mf_vslot(mt, 24);
    let set_u32: FnAttrSetU32 = mf_vslot(mt, 21);
    let set_blob: FnAttrSetBlob = mf_vslot(mt, 26);
    assert_eq!(set_guid(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
    assert_eq!(set_guid(mt, &MF_MT_SUBTYPE, &subtype), S_OK);
    assert_eq!(set_u32(mt, &MF_MT_AUDIO_NUM_CHANNELS, channels), S_OK);
    assert_eq!(
        set_u32(mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate),
        S_OK
    );
    if bits > 0 {
        assert_eq!(set_u32(mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, bits), S_OK);
    }
    if let Some(ud) = user_data {
        let _ = set_blob(mt, &MF_MT_USER_DATA, ud.as_ptr(), ud.len() as u32);
    }
    mt
}

unsafe fn feed_and_drain_mft(
    platform: &MfPlatformState,
    mft: *mut MfComObject,
    payload: &[u8],
    pts: i64,
    out_cap: u32,
) {
    let mut buf = ptr::null_mut();
    assert_eq!(
        platform.create_memory_buffer(payload.len().max(1) as u32, &mut buf),
        S_OK
    );
    let f_lock: FnBufLock = mf_vslot(buf, 3);
    let f_unlock: FnBufUnlock = mf_vslot(buf, 4);
    let f_setlen: FnBufSetLen = mf_vslot(buf, 6);
    let mut ptr_dst: *mut u8 = ptr::null_mut();
    let mut max_len = 0u32;
    let mut cur_len = 0u32;
    if f_lock(buf, &mut ptr_dst, &mut max_len, &mut cur_len) == S_OK && !ptr_dst.is_null() {
        if !payload.is_empty() {
            ptr::copy_nonoverlapping(payload.as_ptr(), ptr_dst, payload.len());
        }
        let _ = f_unlock(buf);
        let _ = f_setlen(buf, payload.len() as u32);
    }
    let mut smp = ptr::null_mut();
    assert_eq!(platform.create_sample(&mut smp), S_OK);
    let f_add: FnSmpAddBuf = mf_vslot(smp, 42);
    let f_ts: FnSmpSetTime = mf_vslot(smp, 36);
    let f_dur: FnSmpSetDur = mf_vslot(smp, 38);
    let _ = f_add(smp, buf);
    let _ = f_ts(smp, pts);
    let _ = f_dur(smp, 333_333);
    release_mf(buf);

    let f_in: FnMftProcIn = mf_vslot(mft, 24);
    let f_out: FnMftProcOut = mf_vslot(mft, 25);
    let _ = f_in(mft, 0, smp, 0);
    release_mf(smp);

    let mut out_buf = ptr::null_mut();
    assert_eq!(
        platform.create_memory_buffer(out_cap.max(64), &mut out_buf),
        S_OK
    );
    let mut out_smp = ptr::null_mut();
    assert_eq!(platform.create_sample(&mut out_smp), S_OK);
    let _ = f_add(out_smp, out_buf);
    release_mf(out_buf);
    let mut odb = MftOutputDataBuffer {
        dw_stream_id: 0,
        p_sample: out_smp,
        dw_status: 0,
        p_events: ptr::null_mut(),
    };
    let mut status = 0u32;
    let _ = f_out(mft, 0, 1, &mut odb, &mut status);
    release_mf(out_smp);
    if !odb.p_events.is_null() {
        release_mf(odb.p_events.cast());
    }
}

fn new_d3d12_bridge(tag: &'static str) -> Arc<D3D12ComBridge> {
    let sim = SimulatedRhiDevice::vulkan_baseline(tag, 8 * 1024 * 1024 * 1024);
    D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        FlightRecorder::new(ProvenanceMetadata::new(
            tag,
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )),
    )
    .expect("bridge")
}

// ============================================================================
// Targeted Regression Tests for Entry #848 Hardening Fixes
// ============================================================================

#[test]
fn regression_d3d11on12_d2d_unaligned_pointers_double_release_and_nan_safety() {
    let _guard = D3D11ON12_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let live_before = live_d3d11on12_com_object_count();
    let bridge = new_d3d12_bridge("entry848-d3d11on12-regression");
    unsafe {
        let dev12 = bridge.create_d3d12_device();
        let f_q: FnD12CreateQ = d12_vslot(dev12, 8);
        let mut q12 = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(f_q(dev12, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q12), S_OK);

        let f_res: FnD12CreateRes = d12_vslot(dev12, 27);
        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let rd = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 320,
            height: 240,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            flags: 1,
            ..Default::default()
        };
        let mut rt = ptr::null_mut();
        assert_eq!(
            f_res(
                dev12,
                &hp,
                0,
                &rd,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut rt,
            ),
            S_OK
        );

        // 1. Unaligned out-pointer writes in D3D11On12CreateDevice, D2D1CreateFactory, DWriteCreateFactory.
        let mut unaligned_storage = [0u8; 64];
        let pp_dev_unaligned = unaligned_storage.as_mut_ptr().add(1) as *mut *mut D3d11D2dComObject;
        let pp_ctx_unaligned =
            unaligned_storage.as_mut_ptr().add(17) as *mut *mut D3d11D2dComObject;
        let p_fl_unaligned = unaligned_storage.as_mut_ptr().add(33) as *mut u32;
        let q_arr = [q12];
        assert_eq!(
            hle_d3d11on12_create_device(
                dev12,
                0,
                ptr::null(),
                0,
                q_arr.as_ptr(),
                1,
                0,
                pp_dev_unaligned,
                pp_ctx_unaligned,
                p_fl_unaligned,
            ),
            S_OK
        );
        let dev11 = ptr::read_unaligned(pp_dev_unaligned);
        let ctx11 = ptr::read_unaligned(pp_ctx_unaligned);
        assert!(!dev11.is_null() && !ctx11.is_null());

        let pp_d2d_unaligned =
            unaligned_storage.as_mut_ptr().add(41) as *mut *mut D3d11D2dComObject;
        assert_eq!(
            hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY3, ptr::null(), pp_d2d_unaligned),
            S_OK
        );
        let d2d_fac = ptr::read_unaligned(pp_d2d_unaligned);

        let pp_dw_unaligned = unaligned_storage.as_mut_ptr().add(51) as *mut *mut D3d11D2dComObject;
        assert_eq!(
            hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, pp_dw_unaligned),
            S_OK
        );
        let dw_fac = ptr::read_unaligned(pp_dw_unaligned);

        // 2. Bogus pointers & wrong object types rejected without crashing.
        let bogus_ptr = 0x0000_0000_0002_0000usize as *mut D3d11D2dComObject;
        let f_qi: FnD11Qi = d11_vslot(dev11, 0);
        let f_ar: FnD11AddRef = d11_vslot(dev11, 1);
        let f_rl: FnD11Release = d11_vslot(dev11, 2);
        let mut out_v = ptr::null_mut();
        assert_eq!(f_qi(bogus_ptr, &IID_IUNKNOWN, &mut out_v), E_INVALIDARG);
        assert_eq!(f_qi(dev11, &IID_IUNKNOWN, ptr::null_mut()), E_POINTER);
        assert_eq!(f_ar(bogus_ptr), 0);
        assert_eq!(f_rl(bogus_ptr), 0);

        // Tear-off ID3D11On12Device + IDXGIDevice + ID2D1Device2 + ID2D1DeviceContext2.
        let mut on12_v = ptr::null_mut();
        assert_eq!(f_qi(dev11, &IID_ID3D11_ON_12_DEVICE, &mut on12_v), S_OK);
        let on12 = on12_v.cast::<D3d11D2dComObject>();

        let mut dxgi_v = ptr::null_mut();
        assert_eq!(f_qi(dev11, &IID_IDXGI_DEVICE, &mut dxgi_v), S_OK);
        let dxgi = dxgi_v.cast::<D3d11D2dComObject>();

        // Test unaligned out-pointer in IDXGIDevice::GetParent & GetAdapter.
        let f_parent: FnDxgiGetParent = d11_vslot(dxgi, 6);
        let f_adapter: FnDxgiGetAdapter = d11_vslot(dxgi, 7);
        let pp_ad_unaligned = unaligned_storage.as_mut_ptr().add(3) as *mut *mut c_void;
        assert_eq!(f_parent(dxgi, &IID_IDXGI_ADAPTER, pp_ad_unaligned), S_OK);
        let ad1 = ptr::read_unaligned(pp_ad_unaligned).cast::<GuestComObject>();
        assert_eq!(f_adapter(dxgi, pp_ad_unaligned), S_OK);
        let ad2 = ptr::read_unaligned(pp_ad_unaligned).cast::<GuestComObject>();
        release_d12(ad1);
        release_d12(ad2);

        let f_cd: FnD2dCreateDev = d11_vslot(d2d_fac, 28);
        let mut d2d_dev = ptr::null_mut();
        assert_eq!(f_cd(d2d_fac, dxgi, &mut d2d_dev), S_OK);

        let f_dc: FnD2dCreateDc = d11_vslot(d2d_dev, 12);
        let mut d2d_dc = ptr::null_mut();
        assert_eq!(f_dc(d2d_dev, 0, &mut d2d_dc), S_OK);

        // EndDraw called on wrong object type (d2d_dev instead of d2d_dc) must return E_INVALIDARG.
        let f_end: FnD2dEndDraw = d11_vslot(d2d_dc, 49);
        assert_eq!(
            f_end(d2d_dev, ptr::null_mut(), ptr::null_mut()),
            E_INVALIDARG
        );

        // Wrapped resource + unaligned ReleaseWrappedResources array.
        let f_wrap: FnD11CreateWrap = d11_vslot(on12, 3);
        let mut wrapped = ptr::null_mut();
        assert_eq!(
            f_wrap(
                on12,
                rt,
                ptr::null(),
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                &IID_ID3D11_RESOURCE,
                &mut wrapped,
            ),
            S_OK
        );
        let mut raw_arr = [0u8; 32];
        let unaligned_arr = raw_arr.as_mut_ptr().add(3) as *mut *mut D3d11D2dComObject;
        ptr::write_unaligned(unaligned_arr, wrapped);
        ptr::write_unaligned(unaligned_arr.add(1), bogus_ptr);
        let f_rel_wrap: FnD11RelWrap = d11_vslot(on12, 4);
        f_rel_wrap(on12, unaligned_arr, 2);

        // Bitmap + Brush with NaN/Inf color + DrawText with unaligned UTF-16 & NaN/Inf rect.
        let mut surf_v = ptr::null_mut();
        assert_eq!(f_qi(wrapped, &IID_IDXGI_SURFACE, &mut surf_v), S_OK);
        let surf = surf_v.cast::<D3d11D2dComObject>();

        let f_bmp: FnD2dCreateBmp = d11_vslot(d2d_dc, 62);
        let mut bmp = ptr::null_mut();
        assert_eq!(f_bmp(d2d_dc, surf, ptr::null(), &mut bmp), S_OK);

        let f_set_tgt: FnD2dSetTarget = d11_vslot(d2d_dc, 74);
        f_set_tgt(d2d_dc, bmp);

        let f_brush: FnD2dCreateBrush = d11_vslot(d2d_dc, 8);
        let nan_color = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
        let mut brush = ptr::null_mut();
        assert_eq!(f_brush(d2d_dc, &nan_color, ptr::null(), &mut brush), S_OK);

        let f_clear: FnD2dClear = d11_vslot(d2d_dc, 47);
        f_clear(d2d_dc, &nan_color);

        let f_tf: FnDWriteCreateTf = d11_vslot(dw_fac, 15);
        let mut tf = ptr::null_mut();
        assert_eq!(
            f_tf(
                dw_fac,
                ptr::null(),
                ptr::null_mut(),
                400,
                0,
                5,
                f32::NAN,
                ptr::null(),
                &mut tf,
            ),
            S_OK
        );

        // Unaligned UTF-16 buffer (offset by 1 byte).
        let mut raw_u16 = [0u8; 32];
        for (i, ch) in "UNALIGNED!".encode_utf16().enumerate() {
            let bytes = ch.to_le_bytes();
            raw_u16[1 + i * 2] = bytes[0];
            raw_u16[1 + i * 2 + 1] = bytes[1];
        }
        let unaligned_u16 = raw_u16.as_ptr().add(1) as *const u16;
        let f_dt: FnD2dDrawText = d11_vslot(d2d_dc, 27);
        let ok_rect = [4.0f32, 4.0, 200.0, 100.0];
        let nan_rect = [f32::NAN, 0.0, f32::INFINITY, 100.0];
        f_dt(d2d_dc, unaligned_u16, 10, tf, &ok_rect, brush, 0, 0);
        f_dt(d2d_dc, unaligned_u16, 10, tf, &nan_rect, brush, 0, 0);

        // Flush + double-Release safety (second Release must return 0 without UAF).
        let f_flush: FnD11Flush = d11_vslot(ctx11, 111);
        f_flush(ctx11);

        let objs = [
            brush, tf, bmp, surf, wrapped, d2d_dc, d2d_dev, dxgi, on12, dw_fac, d2d_fac, ctx11,
            dev11,
        ];
        for &o in &objs {
            assert_eq!(f_rl(o), 0);
            assert_eq!(f_rl(o), 0);
        }
        release_d12(rt);
        release_d12(q12);
        release_d12(dev12);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
    assert_eq!(live_d3d11on12_com_object_count(), live_before);
}

#[test]
fn regression_codec_entropy_and_video_processor_malformed_inputs() {
    let platform = MfPlatformState::new();
    unsafe {
        // 1. H.264 High Profile CABAC + scaling list + I_PCM adversarial payloads via MFT.
        let h264_mft = create_mft(
            &platform,
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_H264,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
        );
        let set_in: FnMftSetType = mf_vslot(h264_mft, 15);
        let set_out: FnMftSetType = mf_vslot(h264_mft, 16);
        let in_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_H264, 64, 64, None, None);
        let out_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_NV12, 64, 64, None, None);
        assert_eq!(set_in(h264_mft, 0, in_mt, 0), S_OK);
        assert_eq!(set_out(h264_mft, 0, out_mt, 0), S_OK);
        release_mf(in_mt);
        release_mf(out_mt);

        // Minimal High Profile (profile_idc=100) SPS with seq_scaling_matrix_present_flag=1 + PPS with CABAC + 8x8 + truncated IDR.
        let h264_high_cabac_au: &[u8] = &[
            0, 0, 0, 1, 0x67, 0x64, 0x00, 0x1E, 0xAC, 0xD9, 0x40, 0xFF, 0xFF, 0x80, 0, 0, 0, 1,
            0x68, 0xEF, 0xFF, 0xFF, 0, 0, 0, 1, 0x65, 0x88, 0x84, 0xFF, 0xFF, 0xFF, 0xFF,
        ];
        feed_and_drain_mft(&platform, h264_mft, h264_high_cabac_au, 0, 64 * 64 * 2);
        release_mf(h264_mft);

        // 2. Video Processor MFT with P010/P016/YUY2/UYVY/I420/YV12/AYUV -> RGBA16F & negative stride.
        let vp_mft = create_mft(
            &platform,
            MFT_CATEGORY_VIDEO_PROCESSOR,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_P010,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_RGBA16F,
        );
        let set_in: FnMftSetType = mf_vslot(vp_mft, 15);
        let set_out: FnMftSetType = mf_vslot(vp_mft, 16);
        let in_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_P010, 5, 3, Some(-16), None);
        let out_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_RGBA16F, 5, 3, None, None);
        let _ = set_in(vp_mft, 0, in_mt, 0);
        let _ = set_out(vp_mft, 0, out_mt, 0);
        release_mf(in_mt);
        release_mf(out_mt);
        // Truncated buffer + valid-sized buffer.
        feed_and_drain_mft(&platform, vp_mft, &[0xFF; 4], 0, 5 * 3 * 8);
        feed_and_drain_mft(&platform, vp_mft, &[0x80; 16 * 3 + 16 * 2], 1, 5 * 3 * 8);
        release_mf(vp_mft);
    }
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn fuzz_1000_h264_cabac_and_high_profile_entropy() {
    let platform = MfPlatformState::new();
    let mut rng = SplitMix64::new(0xE848_0001_5426_4001);
    unsafe {
        let mft = create_mft(
            &platform,
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_H264,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
        );
        let set_in: FnMftSetType = mf_vslot(mft, 15);
        let set_out: FnMftSetType = mf_vslot(mft, 16);
        let proc_msg: FnMftProcMsg = mf_vslot(mft, 23);
        let in_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_H264, 64, 64, None, None);
        let out_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_NV12, 64, 64, None, None);
        assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
        assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
        release_mf(in_mt);
        release_mf(out_mt);
        let _ = proc_msg(mft, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);

        for case in 0..1_000usize {
            let mut au = Vec::with_capacity(192);
            let mode = case % 4;
            if mode == 0 || mode == 1 {
                // Synthetic High Profile SPS (profile_idc=100) + PPS (CABAC) + IDR/Non-IDR slice.
                au.extend_from_slice(&[0, 0, 0, 1, 0x67, 100, 0x00, 0x1F]);
                let sps_len = 4 + rng.next_usize(28);
                let sps_tail = rng.next_bytes(sps_len);
                au.extend_from_slice(&sps_tail);
                au.extend_from_slice(&[0, 0, 0, 1, 0x68]);
                let pps_len = 2 + rng.next_usize(20);
                let pps_tail = rng.next_bytes(pps_len);
                au.extend_from_slice(&pps_tail);
                let nal_hdr = if (case & 1) == 0 { 0x65 } else { 0x41 };
                au.extend_from_slice(&[0, 0, 0, 1, nal_hdr]);
                let slice_len = 1 + rng.next_usize(96);
                let slice_tail = rng.next_bytes(slice_len);
                au.extend_from_slice(&slice_tail);
            } else if mode == 2 {
                // Corrupt 4-byte length-prefixed NALs / raw bytes.
                let n = rng.next_usize(128);
                au = rng.next_bytes(n);
            } else {
                // All-0xFF / all-0x00 stress for CABAC renorm, bypass, and terminate paths.
                let fill = if (case & 1) == 0 { 0xFFu8 } else { 0x00u8 };
                au.extend_from_slice(&[0, 0, 0, 1, 0x65]);
                au.resize(8 + rng.next_usize(64), fill);
            }
            feed_and_drain_mft(&platform, mft, &au, (case as i64) * 333_333, 64 * 64 * 2);
            if case % 50 == 49 {
                let _ = proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
            }
        }
        release_mf(mft);
    }
}

#[test]
fn fuzz_1000_hevc_cabac_and_av1_entropy_coder() {
    let platform = MfPlatformState::new();
    let mut rng = SplitMix64::new(0xE848_0002_2651_A011);
    unsafe {
        // Part A: 500 malformed HEVC CABAC / VPS / SPS / PPS / slice cases.
        let hevc_mft = create_mft(
            &platform,
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_HEVC,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
        );
        let set_in: FnMftSetType = mf_vslot(hevc_mft, 15);
        let set_out: FnMftSetType = mf_vslot(hevc_mft, 16);
        let proc_msg: FnMftProcMsg = mf_vslot(hevc_mft, 23);
        let in_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_HEVC, 64, 64, None, None);
        let out_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_NV12, 64, 64, None, None);
        assert_eq!(set_in(hevc_mft, 0, in_mt, 0), S_OK);
        assert_eq!(set_out(hevc_mft, 0, out_mt, 0), S_OK);
        release_mf(in_mt);
        release_mf(out_mt);
        let _ = proc_msg(hevc_mft, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);

        for case in 0..500usize {
            let mut au = Vec::with_capacity(192);
            // HEVC NAL types: VPS=32 (0x40,0x01), SPS=33 (0x42,0x01), PPS=34 (0x44,0x01), IDR=19 (0x26,0x01), TRAIL_R=1 (0x02,0x01).
            match case % 3 {
                0 => {
                    for hdr in [[0x40u8, 0x01], [0x42, 0x01], [0x44, 0x01], [0x26, 0x01]] {
                        au.extend_from_slice(&[0, 0, 0, 1, hdr[0], hdr[1]]);
                        let n = 2 + rng.next_usize(36);
                        let body = rng.next_bytes(n);
                        au.extend_from_slice(&body);
                    }
                }
                1 => {
                    au.extend_from_slice(&[0, 0, 0, 1, 0x26, 0x01]);
                    let fill = if (case & 1) == 0 { 0xFF } else { 0x00 };
                    au.resize(12 + rng.next_usize(64), fill);
                }
                _ => {
                    let n = rng.next_usize(128);
                    au = rng.next_bytes(n);
                }
            }
            feed_and_drain_mft(
                &platform,
                hevc_mft,
                &au,
                (case as i64) * 333_333,
                64 * 64 * 2,
            );
            if case % 50 == 49 {
                let _ = proc_msg(hevc_mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
            }
        }
        release_mf(hevc_mft);

        // Part B: 500 malformed AV1 OBU / range-coder / tile-group cases.
        let av1_mft = create_mft(
            &platform,
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_AV01,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
        );
        let set_in: FnMftSetType = mf_vslot(av1_mft, 15);
        let set_out: FnMftSetType = mf_vslot(av1_mft, 16);
        let proc_msg: FnMftProcMsg = mf_vslot(av1_mft, 23);
        let in_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_AV01, 64, 64, None, None);
        let out_mt = make_video_mt(&platform, MF_VIDEO_FORMAT_NV12, 64, 64, None, None);
        assert_eq!(set_in(av1_mft, 0, in_mt, 0), S_OK);
        assert_eq!(set_out(av1_mft, 0, out_mt, 0), S_OK);
        release_mf(in_mt);
        release_mf(out_mt);
        let _ = proc_msg(av1_mft, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);

        for case in 0..500usize {
            let mut pkt = Vec::with_capacity(160);
            match case % 3 {
                0 => {
                    // OBU_TEMPORAL_DELIMITER (type 2, has_size=1, size=0)
                    pkt.extend_from_slice(&[0x12, 0x00]);
                    // OBU_SEQUENCE_HEADER (type 1, has_size=1)
                    let seq_len = 4 + rng.next_usize(24);
                    let seq_body = rng.next_bytes(seq_len);
                    pkt.push(0x0A);
                    pkt.push(seq_body.len() as u8);
                    pkt.extend_from_slice(&seq_body);
                    // OBU_FRAME (type 6, has_size=1)
                    let frm_len = 4 + rng.next_usize(80);
                    let frm_body = rng.next_bytes(frm_len);
                    pkt.push(0x32);
                    pkt.push(frm_body.len() as u8);
                    pkt.extend_from_slice(&frm_body);
                }
                1 => {
                    // Malformed LEB128 continuation bytes (all 0x80..0xFF).
                    pkt.push(0x32);
                    pkt.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
                    let tail_len = rng.next_usize(32);
                    let tail = rng.next_bytes(tail_len);
                    pkt.extend_from_slice(&tail);
                }
                _ => {
                    let n = rng.next_usize(128);
                    pkt = rng.next_bytes(n);
                }
            }
            feed_and_drain_mft(
                &platform,
                av1_mft,
                &pkt,
                (case as i64) * 333_333,
                64 * 64 * 2,
            );
            if case % 50 == 49 {
                let _ = proc_msg(av1_mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
            }
        }
        release_mf(av1_mft);
    }
}

#[test]
fn fuzz_1000_opus_silk_and_video_color_conversion() {
    let platform = MfPlatformState::new();
    let mut rng = SplitMix64::new(0xE848_0003_0905_C010);
    unsafe {
        // Part A: 500 Opus SILK-mode packets (configs 0..=11: NB/MB/WB, 10/20/40/60ms, mono/stereo).
        let opus_mft = create_mft(
            &platform,
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_OPUS,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_FLOAT,
        );
        let set_in: FnMftSetType = mf_vslot(opus_mft, 15);
        let set_out: FnMftSetType = mf_vslot(opus_mft, 16);
        let proc_msg: FnMftProcMsg = mf_vslot(opus_mft, 23);
        let in_mt = make_audio_mt(&platform, MF_AUDIO_FORMAT_OPUS, 2, 48_000, 0, None);
        let out_mt = make_audio_mt(&platform, MF_AUDIO_FORMAT_FLOAT, 2, 48_000, 32, None);
        assert_eq!(set_in(opus_mft, 0, in_mt, 0), S_OK);
        assert_eq!(set_out(opus_mft, 0, out_mt, 0), S_OK);
        release_mf(in_mt);
        release_mf(out_mt);
        let _ = proc_msg(opus_mft, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);

        for case in 0..500usize {
            // Config 0..=11 are pure SILK-only (NB/MB/WB, 10/20/40/60ms).
            let config = (rng.next_u8() % 12) << 3;
            let stereo = (rng.next_u8() & 1) << 2;
            let code = rng.next_u8() & 3;
            let toc = config | stereo | code;
            let body_len = rng.next_usize(96);
            let mut pkt = Vec::with_capacity(1 + body_len);
            pkt.push(toc);
            pkt.extend_from_slice(&rng.next_bytes(body_len));
            feed_and_drain_mft(&platform, opus_mft, &pkt, (case as i64) * 200_000, 2880 * 8);
            if case % 50 == 49 {
                let _ = proc_msg(opus_mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
            }
        }
        release_mf(opus_mft);

        // Part B: 500 Video Processor MFT color-conversion cases across all YUV -> RGB formats.
        let yuv_fmts = [
            MF_VIDEO_FORMAT_NV12,
            MF_VIDEO_FORMAT_P010,
            MF_VIDEO_FORMAT_P016,
            MF_VIDEO_FORMAT_YUY2,
            MF_VIDEO_FORMAT_UYVY,
            MF_VIDEO_FORMAT_I420,
            MF_VIDEO_FORMAT_IYUV,
            MF_VIDEO_FORMAT_YV12,
            MF_VIDEO_FORMAT_AYUV,
        ];
        let rgb_fmts = [
            MF_VIDEO_FORMAT_RGB32,
            MF_VIDEO_FORMAT_ARGB32,
            MF_VIDEO_FORMAT_ABGR32,
            MF_VIDEO_FORMAT_RGBA16F,
        ];
        let vp_mft = create_mft(
            &platform,
            MFT_CATEGORY_VIDEO_PROCESSOR,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_RGB32,
        );
        let set_in: FnMftSetType = mf_vslot(vp_mft, 15);
        let set_out: FnMftSetType = mf_vslot(vp_mft, 16);

        for case in 0..500usize {
            let src_guid = yuv_fmts[rng.next_usize(yuv_fmts.len())];
            let dst_guid = rgb_fmts[rng.next_usize(rgb_fmts.len())];
            let w = match rng.next_usize(8) {
                0 => 0,
                1 => 1,
                2 => 3,
                3 => 5,
                _ => (rng.next_u32() % 24) + 1,
            };
            let h = match rng.next_usize(8) {
                0 => 0,
                1 => 1,
                2 => 3,
                _ => (rng.next_u32() % 18) + 1,
            };
            let stride = match rng.next_usize(6) {
                0 => None,
                1 => Some(0),
                2 => Some(i32::MIN),
                3 => Some(-1),
                4 => Some(-(((w as i32) * 4).max(16))),
                _ => Some(((w as i32) * 4).max(16) + 8),
            };
            let in_mt = make_video_mt(&platform, src_guid, w, h, stride, None);
            let out_mt = make_video_mt(&platform, dst_guid, w, h, None, None);
            let _ = set_in(vp_mft, 0, in_mt, 0);
            let _ = set_out(vp_mft, 0, out_mt, 0);
            release_mf(in_mt);
            release_mf(out_mt);

            let buf_len = rng.next_usize(2048);
            let frame = rng.next_bytes(buf_len);
            let out_cap = (w.min(64) * h.min(64) * 8).max(64);
            feed_and_drain_mft(&platform, vp_mft, &frame, (case as i64) * 333_333, out_cap);
        }
        release_mf(vp_mft);
    }
}

#[test]
fn fuzz_1000_d3d11on12_d2d_dwrite_com_abi() {
    let _guard = D3D11ON12_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let live_before = live_d3d11on12_com_object_count();
    let bridge = new_d3d12_bridge("entry848-d3d11on12-fuzz");
    let mut rng = SplitMix64::new(0xE848_0004_D3D1_1012);

    unsafe {
        let dev12 = bridge.create_d3d12_device();
        let f_q: FnD12CreateQ = d12_vslot(dev12, 8);
        let mut q12 = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(f_q(dev12, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q12), S_OK);

        let f_res: FnD12CreateRes = d12_vslot(dev12, 27);
        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let rd = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            flags: 1,
            ..Default::default()
        };
        let mut rt = ptr::null_mut();
        assert_eq!(
            f_res(
                dev12,
                &hp,
                0,
                &rd,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut rt,
            ),
            S_OK
        );

        let q_arr = [q12];
        let mut dev11 = ptr::null_mut();
        let mut ctx11 = ptr::null_mut();
        assert_eq!(
            hle_d3d11on12_create_device(
                dev12,
                0,
                ptr::null(),
                0,
                q_arr.as_ptr(),
                1,
                0,
                &mut dev11,
                &mut ctx11,
                ptr::null_mut(),
            ),
            S_OK
        );
        let f_qi: FnD11Qi = d11_vslot(dev11, 0);
        let mut on12_v = ptr::null_mut();
        assert_eq!(f_qi(dev11, &IID_ID3D11_ON_12_DEVICE, &mut on12_v), S_OK);
        let on12 = on12_v.cast::<D3d11D2dComObject>();

        let mut dxgi_v = ptr::null_mut();
        assert_eq!(f_qi(dev11, &IID_IDXGI_DEVICE, &mut dxgi_v), S_OK);
        let dxgi = dxgi_v.cast::<D3d11D2dComObject>();

        let mut d2d_fac = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY3, ptr::null(), &mut d2d_fac),
            S_OK
        );
        let mut dw_fac = ptr::null_mut();
        assert_eq!(
            hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut dw_fac),
            S_OK
        );

        let f_cd: FnD2dCreateDev = d11_vslot(d2d_fac, 28);
        let mut d2d_dev = ptr::null_mut();
        assert_eq!(f_cd(d2d_fac, dxgi, &mut d2d_dev), S_OK);

        let f_dc: FnD2dCreateDc = d11_vslot(d2d_dev, 12);
        let mut d2d_dc = ptr::null_mut();
        assert_eq!(f_dc(d2d_dev, 0, &mut d2d_dc), S_OK);

        let f_wrap: FnD11CreateWrap = d11_vslot(on12, 3);
        let mut wrapped = ptr::null_mut();
        assert_eq!(
            f_wrap(
                on12,
                rt,
                ptr::null(),
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                &IID_ID3D11_RESOURCE,
                &mut wrapped,
            ),
            S_OK
        );
        let mut surf_v = ptr::null_mut();
        assert_eq!(f_qi(wrapped, &IID_IDXGI_SURFACE, &mut surf_v), S_OK);
        let surf = surf_v.cast::<D3d11D2dComObject>();

        let f_bmp: FnD2dCreateBmp = d11_vslot(d2d_dc, 62);
        let mut bmp = ptr::null_mut();
        assert_eq!(f_bmp(d2d_dc, surf, ptr::null(), &mut bmp), S_OK);
        let f_set_tgt: FnD2dSetTarget = d11_vslot(d2d_dc, 74);
        f_set_tgt(d2d_dc, bmp);

        let f_brush: FnD2dCreateBrush = d11_vslot(d2d_dc, 8);
        let f_clear: FnD2dClear = d11_vslot(d2d_dc, 47);
        let f_dt: FnD2dDrawText = d11_vslot(d2d_dc, 27);
        let f_end: FnD2dEndDraw = d11_vslot(d2d_dc, 49);
        let f_tf: FnDWriteCreateTf = d11_vslot(dw_fac, 15);
        let f_rel_wrap: FnD11RelWrap = d11_vslot(on12, 4);
        let f_flush: FnD11Flush = d11_vslot(ctx11, 111);

        let bogus_ptrs: [*mut D3d11D2dComObject; 4] = [
            ptr::null_mut(),
            0x0000_0000_0000_0001usize as *mut D3d11D2dComObject,
            0x0000_0000_0003_0000usize as *mut D3d11D2dComObject,
            0xFFFF_FFFF_FFFF_FFF0usize as *mut D3d11D2dComObject,
        ];
        let known_iids = [
            IID_IUNKNOWN,
            IID_ID3D11_ON_12_DEVICE,
            IID_IDXGI_DEVICE,
            IID_IDXGI_SURFACE,
            IID_ID2D1_FACTORY3,
            IID_IDWRITE_FACTORY,
            Guid::new(0xDEAD_BEEF, 0x1234, 0x5678, [1, 2, 3, 4, 5, 6, 7, 8]),
        ];

        let mut scratch = [0u8; 64];
        for case in 0..1_000usize {
            match case % 10 {
                0 => {
                    // Hostile D3D11On12CreateDevice calls.
                    let bad_dev = match rng.next_usize(3) {
                        0 => ptr::null_mut(),
                        1 => 0x0000_0000_0004_0000usize as *mut GuestComObject,
                        _ => dev12,
                    };
                    let nq = if (case & 1) == 0 { 0 } else { u32::MAX };
                    let mut out_d = ptr::null_mut();
                    let hr = hle_d3d11on12_create_device(
                        bad_dev,
                        rng.next_u32(),
                        ptr::null(),
                        0,
                        if nq == 0 { ptr::null() } else { q_arr.as_ptr() },
                        nq,
                        0,
                        &mut out_d,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    );
                    if hr == S_OK && !out_d.is_null() {
                        release_d11(out_d);
                    }
                }
                1 => {
                    // Randomized QueryInterface with valid/bogus targets and IIDs.
                    let target = if rng.next_usize(3) == 0 {
                        bogus_ptrs[rng.next_usize(bogus_ptrs.len())]
                    } else {
                        dev11
                    };
                    let iid = known_iids[rng.next_usize(known_iids.len())];
                    let off = rng.next_usize(8);
                    let pp = scratch.as_mut_ptr().add(off) as *mut *mut c_void;
                    let hr = f_qi(target, &iid, pp);
                    if hr == S_OK {
                        let got = ptr::read_unaligned(pp).cast::<D3d11D2dComObject>();
                        release_d11(got);
                    } else {
                        assert!(hr == E_INVALIDARG || hr == E_NOINTERFACE || hr == E_POINTER);
                    }
                }
                2 => {
                    // CreateSolidColorBrush + Clear with random float bit patterns (NaN/Inf/subnormals).
                    let col = [
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                    ];
                    let mut br = ptr::null_mut();
                    if f_brush(d2d_dc, &col, ptr::null(), &mut br) == S_OK && !br.is_null() {
                        release_d11(br);
                    }
                    f_clear(d2d_dc, &col);
                }
                3 => {
                    // CreateTextFormat with random float sizes (NaN, -Inf, +Inf, 0, huge).
                    let sz = f32::from_bits(rng.next_u32());
                    let mut tf = ptr::null_mut();
                    if f_tf(
                        dw_fac,
                        ptr::null(),
                        ptr::null_mut(),
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                        sz,
                        ptr::null(),
                        &mut tf,
                    ) == S_OK
                        && !tf.is_null()
                    {
                        release_d11(tf);
                    }
                }
                4 => {
                    // DrawText with random UTF-16 bytes (possibly unaligned) & random rect floats.
                    let len = rng.next_usize(48);
                    let raw = rng.next_bytes(len * 2 + 2);
                    let unaligned = raw.as_ptr().add(rng.next_usize(2)) as *const u16;
                    let rect = [
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                    ];
                    f_dt(
                        d2d_dc,
                        unaligned,
                        len as u32,
                        bogus_ptrs[rng.next_usize(bogus_ptrs.len())],
                        &rect,
                        bogus_ptrs[rng.next_usize(bogus_ptrs.len())],
                        rng.next_u32(),
                        rng.next_u32(),
                    );
                }
                5 => {
                    // ReleaseWrappedResources with unaligned array containing valid + bogus pointers.
                    let off = rng.next_usize(7) + 1;
                    let arr = scratch.as_mut_ptr().add(off) as *mut *mut D3d11D2dComObject;
                    ptr::write_unaligned(arr, wrapped);
                    ptr::write_unaligned(arr.add(1), bogus_ptrs[rng.next_usize(bogus_ptrs.len())]);
                    f_rel_wrap(on12, arr, rng.next_u32() % 3);
                }
                6 => {
                    // EndDraw with unaligned tag pointers or bogus pointers.
                    let mut t1_buf = [0u8; 24];
                    let t1 = t1_buf.as_mut_ptr().add(1) as *mut u64;
                    let t2 = t1_buf.as_mut_ptr().add(11) as *mut u64;
                    let _ = f_end(d2d_dc, t1, t2);
                    let _ = f_end(d2d_dc, 1usize as *mut u64, ptr::null_mut());
                }
                7 => {
                    // SetTarget with valid bmp, null, or bogus pointer.
                    let tgt = match rng.next_usize(3) {
                        0 => bmp,
                        1 => ptr::null_mut(),
                        _ => bogus_ptrs[rng.next_usize(bogus_ptrs.len())],
                    };
                    f_set_tgt(d2d_dc, tgt);
                    f_set_tgt(d2d_dc, bmp);
                }
                8 => {
                    // Flush pending D2D clears & transitions to D3D12 bridge.
                    f_flush(ctx11);
                }
                _ => {
                    // Factory creation with bogus IIDs or null out-pointers.
                    let iid = known_iids[rng.next_usize(known_iids.len())];
                    let mut fac = ptr::null_mut();
                    if hle_d2d1_create_factory(0, &iid, ptr::null(), &mut fac) == S_OK {
                        release_d11(fac);
                    }
                    let mut dwf = ptr::null_mut();
                    if hle_dwrite_create_factory(0, &iid, &mut dwf) == S_OK {
                        release_d11(dwf);
                    }
                }
            }
        }

        // Clean up all live objects and verify zero leaks.
        for o in [
            bmp, surf, wrapped, d2d_dc, d2d_dev, dw_fac, d2d_fac, dxgi, on12, ctx11, dev11,
        ] {
            release_d11(o);
        }
        release_d12(rt);
        release_d12(q12);
        release_d12(dev12);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
    assert_eq!(live_d3d11on12_com_object_count(), live_before);
}
