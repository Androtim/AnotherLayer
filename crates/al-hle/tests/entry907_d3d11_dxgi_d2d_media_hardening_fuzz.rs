//! Entry #907: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-hle` D3D11 / D3D11On12 / DXGI / Direct2D COM bridges and Media/Codec
//! sample, format, stride, and demux parsers.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d2d1_com::{hle_d2d1_create_factory, live_d2d1_com_object_count, IID_ID2D1_FACTORY};
use al_hle::d3d11_com::{
    create_d3d11_device_with_bridge, live_d3d11_com_object_count, D3d11Box, D3d11BufferDesc,
    D3d11ComObject, D3d11SubresourceData, D3d11Texture2dDesc,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, Guid, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use al_hle::mfplat_com::mfplat_video_color::{
    convert_video_frame, ChromaUpsample, ColorConvertOptions, NominalRange, VideoColorError,
    VideoPixelFormat, YuvMatrix, MAX_VIDEO_COLOR_DIM,
};
use al_hle::mfplat_com::{MfComObject, MfPlatformState, MF_VERSION};
use al_hle::mfplat_demux::{parse_mp4, parse_y4m};
use al_hle::pso_library::{
    decode_pipeline_blob, decode_pipeline_library, encode_pipeline_blob, encode_pipeline_library,
    CachedPsoPayload, PipelineCacheIdentity, HRESULT_INVALIDARG,
};
use al_hle::video_bridge::{
    decode_nv12_bt709_to_rgba8, decode_yuv420p_bt709_to_rgba8, encode_rgba8_to_nv12_bt709,
    BinkOpenOptions, Nv12Frame, VideoBridgeRuntime, Yuv420pFrame, MAX_VIDEO_DIM,
};
use al_hle::SimulatedRhiDevice;
use al_rhi::GraphicsDevice;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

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

fn make_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry907-hle",
        "AnotherLayer",
        "entry907",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn make_bridge() -> Arc<D3D12ComBridge> {
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry907 Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    D3D12ComBridge::new(caps, budget, None, None, make_recorder()).expect("bridge")
}

#[cfg(target_arch = "x86_64")]
type FnIUnknownQi = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownQi = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type FnIUnknownAddRef = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownAddRef = unsafe extern "system" fn(*mut c_void) -> u32;

#[cfg(target_arch = "x86_64")]
type FnIUnknownRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownRelease = unsafe extern "system" fn(*mut c_void) -> u32;

#[cfg(target_arch = "x86_64")]
type FnD3d11CreateBuffer = unsafe extern "win64" fn(
    *mut D3d11ComObject,
    *const D3d11BufferDesc,
    *const D3d11SubresourceData,
    *mut *mut c_void,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnD3d11CreateBuffer = unsafe extern "system" fn(
    *mut D3d11ComObject,
    *const D3d11BufferDesc,
    *const D3d11SubresourceData,
    *mut *mut c_void,
) -> i32;

#[cfg(target_arch = "x86_64")]
type FnD3d11CreateTex2d = unsafe extern "win64" fn(
    *mut D3d11ComObject,
    *const D3d11Texture2dDesc,
    *const D3d11SubresourceData,
    *mut *mut c_void,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnD3d11CreateTex2d = unsafe extern "system" fn(
    *mut D3d11ComObject,
    *const D3d11Texture2dDesc,
    *const D3d11SubresourceData,
    *mut *mut c_void,
) -> i32;

#[cfg(target_arch = "x86_64")]
type FnD3d11CreateDeferredCtx =
    unsafe extern "win64" fn(*mut D3d11ComObject, u32, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnD3d11CreateDeferredCtx =
    unsafe extern "system" fn(*mut D3d11ComObject, u32, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type FnD3d11UpdateSubresource = unsafe extern "win64" fn(
    *mut D3d11ComObject,
    *mut D3d11ComObject,
    u32,
    *const D3d11Box,
    *const c_void,
    u32,
    u32,
);
#[cfg(not(target_arch = "x86_64"))]
type FnD3d11UpdateSubresource = unsafe extern "system" fn(
    *mut D3d11ComObject,
    *mut D3d11ComObject,
    u32,
    *const D3d11Box,
    *const c_void,
    u32,
    u32,
);

unsafe fn com_vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = *(obj as *const *const *const c_void);
    *vtbl.add(slot)
}

#[test]
fn d2d1_com_double_release_and_noncanonical_pointers_safe() {
    run_on_1mib_stack("entry907-d2d1-com-hardening", || unsafe {
        let bogus_ptrs: &[usize] = &[
            0,
            0x10,
            0xFFFF,
            0x0000_8000_0000_0000,
            0xDEAD_BEEF_DEAD_BEEF,
            usize::MAX,
        ];
        for &raw in bogus_ptrs {
            let hr = hle_d2d1_create_factory(
                0,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                raw as *mut *mut c_void,
            );
            assert!(hr == E_POINTER || hr == E_INVALIDARG);
            let mut out: *mut c_void = ptr::null_mut();
            let hr2 = hle_d2d1_create_factory(0, raw as *const Guid, ptr::null(), &mut out);
            assert!(hr2 == E_POINTER || hr2 == E_INVALIDARG);
            assert!(out.is_null());
        }

        let before = live_d2d1_com_object_count();
        let mut factory: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY, ptr::null(), &mut factory),
            S_OK
        );
        assert!(!factory.is_null());
        assert_eq!(live_d2d1_com_object_count(), before + 1);

        let qi: FnIUnknownQi = std::mem::transmute(com_vtbl_slot(factory, 0));
        let add_ref: FnIUnknownAddRef = std::mem::transmute(com_vtbl_slot(factory, 1));
        let release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(factory, 2));

        // First Release frees the factory and removes it from the live registry.
        assert_eq!(release(factory), 0);
        assert_eq!(live_d2d1_com_object_count(), before);

        // Double-Release and use-after-close must NOT UAF or crash; must return 0 / E_INVALIDARG.
        assert_eq!(release(factory), 0);
        assert_eq!(add_ref(factory), 0);
        let mut unk: *mut c_void = ptr::null_mut();
        assert_eq!(qi(factory, &IID_IUNKNOWN, &mut unk), E_INVALIDARG);
        assert!(unk.is_null());
    });
}

#[test]
fn d3d11_com_oom_bombs_subresource_bounds_and_double_release() {
    run_on_1mib_stack("entry907-d3d11-com-hardening", || unsafe {
        let bridge = make_bridge();
        let before = live_d3d11_com_object_count();
        let (dev, ctx) = create_d3d11_device_with_bridge(&bridge, 1, 0xb000, 0, 1);
        assert!(!dev.is_null() && !ctx.is_null());
        assert!(live_d3d11_com_object_count() >= before + 2);

        let create_buf: FnD3d11CreateBuffer = std::mem::transmute(com_vtbl_slot(dev.cast(), 3));
        let create_tex2d: FnD3d11CreateTex2d = std::mem::transmute(com_vtbl_slot(dev.cast(), 5));
        let create_deferred: FnD3d11CreateDeferredCtx =
            std::mem::transmute(com_vtbl_slot(dev.cast(), 27));
        let dev_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(dev.cast(), 2));
        let ctx_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(ctx.cast(), 2));

        // 1. Buffer OOM bomb & zero-byte rejection + non-canonical pointers.
        let mut buf_out: *mut c_void = ptr::null_mut();
        let zero_buf = D3d11BufferDesc {
            byte_width: 0,
            usage: 0,
            bind_flags: 1,
            cpu_access_flags: 0,
            misc_flags: 0,
            structure_byte_stride: 0,
        };
        assert_eq!(
            create_buf(dev, &zero_buf, ptr::null(), &mut buf_out),
            E_INVALIDARG
        );
        let huge_buf = D3d11BufferDesc {
            byte_width: u32::MAX,
            ..zero_buf
        };
        assert_eq!(
            create_buf(dev, &huge_buf, ptr::null(), &mut buf_out),
            E_OUTOFMEMORY
        );
        assert_eq!(
            create_buf(
                dev,
                0xDEAD_BEEF_DEAD_BEEFu64 as usize as *const D3d11BufferDesc,
                ptr::null(),
                &mut buf_out
            ),
            E_INVALIDARG
        );

        // 2. Texture2D huge mip/array/dimension OOM bombs rejected cleanly.
        let mut tex_out: *mut c_void = ptr::null_mut();
        let bad_tex_descs = [
            D3d11Texture2dDesc {
                width: 0,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: 28,
                sample_desc: al_hle::d3d12_com::DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: 8,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            D3d11Texture2dDesc {
                width: u32::MAX,
                height: u32::MAX,
                mip_levels: 1,
                array_size: 1,
                format: 28,
                sample_desc: al_hle::d3d12_com::DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: 8,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            D3d11Texture2dDesc {
                width: 16384,
                height: 16384,
                mip_levels: 1,
                array_size: 64,
                format: 2, // R32G32B32A32_FLOAT (16 B/px)
                sample_desc: al_hle::d3d12_com::DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: 8,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 99,
                array_size: 1,
                format: 28,
                sample_desc: al_hle::d3d12_com::DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: 8,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
        ];
        for desc in &bad_tex_descs {
            let hr = create_tex2d(dev, desc, ptr::null(), &mut tex_out);
            assert!(
                hr == E_INVALIDARG || hr == E_OUTOFMEMORY,
                "expected rejection for bad tex2d desc, got 0x{hr:08x}"
            );
            assert!(tex_out.is_null());
        }

        // 3. Valid small Texture2D + DeferredContext UpdateSubresource out-of-bounds subresource
        //    and inverted D3D11_BOX must be safely ignored without panic.
        let valid_tex_desc = D3d11Texture2dDesc {
            width: 8,
            height: 8,
            mip_levels: 2,
            array_size: 1,
            format: 28,
            sample_desc: al_hle::d3d12_com::DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: 0,
            bind_flags: 8,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        assert_eq!(
            create_tex2d(dev, &valid_tex_desc, ptr::null(), &mut tex_out),
            S_OK
        );
        assert!(!tex_out.is_null());

        let mut def_ctx_raw: *mut c_void = ptr::null_mut();
        assert_eq!(create_deferred(dev, 0, &mut def_ctx_raw), S_OK);
        assert!(!def_ctx_raw.is_null());

        let update_sub: FnD3d11UpdateSubresource =
            std::mem::transmute(com_vtbl_slot(def_ctx_raw, 48));
        let pixels = [0xABu8; 8 * 8 * 4];
        // Out-of-bounds subresource (999 >= 2) must be rejected cleanly.
        update_sub(
            def_ctx_raw.cast(),
            tex_out.cast(),
            999,
            ptr::null(),
            pixels.as_ptr().cast(),
            32,
            256,
        );
        // Inverted D3D11_BOX must be rejected cleanly.
        let inverted_box = D3d11Box {
            left: 4,
            top: 4,
            front: 0,
            right: 2,
            bottom: 2,
            back: 1,
        };
        update_sub(
            def_ctx_raw.cast(),
            tex_out.cast(),
            0,
            &inverted_box,
            pixels.as_ptr().cast(),
            32,
            256,
        );

        let tex_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(tex_out, 2));
        let def_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(def_ctx_raw, 2));
        assert_eq!(tex_release(tex_out), 0);
        // Double-Release on freed Texture2D must safely return 0.
        assert_eq!(tex_release(tex_out), 0);
        assert_eq!(def_release(def_ctx_raw), 0);
        assert_eq!(def_release(def_ctx_raw), 0);
        assert_eq!(ctx_release(ctx.cast()), 0);
        assert_eq!(dev_release(dev.cast()), 0);
        assert_eq!(dev_release(dev.cast()), 0);
    });
}

#[test]
fn mfplat_com_video_color_and_bridge_bounds_and_double_release() {
    run_on_1mib_stack("entry907-media-hardening", || unsafe {
        let mf = MfPlatformState::default();
        assert_eq!(mf.startup(MF_VERSION, 0), S_OK);

        // 1. MFCreateMemoryBuffer OOM bomb rejected; valid buffer double-Release safe.
        let mut buf_ptr: *mut MfComObject = ptr::null_mut();
        assert_eq!(
            mf.create_memory_buffer(u32::MAX, &mut buf_ptr),
            E_OUTOFMEMORY
        );
        assert!(buf_ptr.is_null());

        assert_eq!(mf.create_memory_buffer(256, &mut buf_ptr), S_OK);
        assert!(!buf_ptr.is_null());
        let mf_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(buf_ptr.cast(), 2));
        assert_eq!(mf_release(buf_ptr.cast()), 0);
        assert_eq!(mf_release(buf_ptr.cast()), 0);

        // 2. mfplat_video_color dimension/stride/OOM caps.
        let opts = ColorConvertOptions::default();
        assert_eq!(
            convert_video_frame(
                &[0u8; 64],
                0,
                16,
                VideoPixelFormat::Nv12,
                0,
                VideoPixelFormat::Abgr32,
                opts
            ),
            Err(VideoColorError::InvalidDimensions)
        );
        assert_eq!(
            convert_video_frame(
                &[0u8; 64],
                MAX_VIDEO_COLOR_DIM + 2,
                16,
                VideoPixelFormat::Nv12,
                0,
                VideoPixelFormat::Abgr32,
                opts
            ),
            Err(VideoColorError::InvalidDimensions)
        );
        // 16384 x 16384 RGBA16F = 2 GiB > MAX_VIDEO_COLOR_OUT_BYTES (512 MiB).
        assert_eq!(
            convert_video_frame(
                &[0u8; 64],
                16_384,
                16_384,
                VideoPixelFormat::Nv12,
                0,
                VideoPixelFormat::Rgba16F,
                opts
            ),
            Err(VideoColorError::InvalidDimensions)
        );
        // i32::MIN stride must not panic (returns BufferTooSmall cleanly).
        assert_eq!(
            convert_video_frame(
                &[0u8; 64],
                4,
                4,
                VideoPixelFormat::Nv12,
                i32::MIN,
                VideoPixelFormat::Abgr32,
                opts
            ),
            Err(VideoColorError::BufferTooSmall)
        );

        // 3. VideoBridgeRuntime zero denominator & oversized dimension rejection.
        let rec = make_recorder();
        let mut vb = VideoBridgeRuntime::new();
        assert!(vb
            .open_with_options(
                BinkOpenOptions {
                    fps_den: 0,
                    ..BinkOpenOptions::default()
                },
                &rec
            )
            .is_err());
        assert!(vb
            .open_with_options(
                BinkOpenOptions {
                    width: MAX_VIDEO_DIM + 1,
                    ..BinkOpenOptions::default()
                },
                &rec
            )
            .is_err());
        assert!(decode_nv12_bt709_to_rgba8(&Nv12Frame {
            width: 4,
            height: 4,
            y_stride: usize::MAX,
            uv_stride: 4,
            pts_us: 0,
            y_plane: vec![0; 16],
            uv_plane: vec![0; 8],
        })
        .is_err());
        assert!(decode_yuv420p_bt709_to_rgba8(&Yuv420pFrame {
            width: 4,
            height: 4,
            y_stride: 4,
            u_stride: usize::MAX,
            v_stride: 2,
            pts_us: 0,
            y_plane: vec![0; 16],
            u_plane: vec![0; 4],
            v_plane: vec![0; 4],
        })
        .is_err());

        // 4. Demuxer zero-fps-den and truncated containers rejected cleanly.
        assert!(
            parse_y4m(b"YUV4MPEG2 W4 H4 F30:0 C420jpeg\nFRAME\n012345678901234567890123").is_err()
        );
        assert!(parse_mp4(b"\x00\x00\x00\x08ftyp").is_err());

        assert_eq!(mf.shutdown(), S_OK);
    });
}

#[test]
fn fuzz_d3d11_d2d_pso_library_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry907-hle-com-pso-fuzz", || unsafe {
        let mut rng = XorShift64(0xE907_D3D1_1D2D_0001);
        let bridge = make_bridge();
        let (dev, ctx) = create_d3d11_device_with_bridge(&bridge, 1, 0xb000, 0, 1);
        let create_buf: FnD3d11CreateBuffer = std::mem::transmute(com_vtbl_slot(dev.cast(), 3));
        let create_tex2d: FnD3d11CreateTex2d = std::mem::transmute(com_vtbl_slot(dev.cast(), 5));
        let dev_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(dev.cast(), 2));
        let ctx_release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(ctx.cast(), 2));

        let id = PipelineCacheIdentity {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 560,
            compiler_tag: "entry907-fuzz".to_owned(),
        };
        let seed_payload = CachedPsoPayload {
            is_compute: true,
            desc_hash: 0x907,
            vs_spirv: None,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: None,
            cs_spirv: Some(vec![0x0723_0203, 0x0001_0500, 0, 1, 0]),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 2,
            depth_bounds_test_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 0,
            rtv_formats: [0; 8],
            dsv_format: 0,
        };
        let mut lib_map = BTreeMap::new();
        lib_map.insert("Entry907".to_owned(), seed_payload.clone());
        let seed_blob = encode_pipeline_blob(&id, &seed_payload);
        let seed_lib = encode_pipeline_library(&id, &lib_map);

        for case in 0..1_000usize {
            match case % 4 {
                0 => {
                    let bw = match rng.next_usize(5) {
                        0 => 0,
                        1 => u32::MAX,
                        2 => 1024 * 1024 * 512,
                        _ => (rng.next_u32() % 4096).max(1),
                    };
                    let desc = D3d11BufferDesc {
                        byte_width: bw,
                        usage: rng.next_u32() % 4,
                        bind_flags: rng.next_u32() & 0x3F,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                        structure_byte_stride: 0,
                    };
                    let mut out: *mut c_void = ptr::null_mut();
                    if create_buf(dev, &desc, ptr::null(), &mut out) == S_OK && !out.is_null() {
                        let rel: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(out, 2));
                        assert_eq!(rel(out), 0);
                        assert_eq!(rel(out), 0);
                    }
                }
                1 => {
                    let w = match rng.next_usize(4) {
                        0 => 0,
                        1 => u32::MAX,
                        _ => (rng.next_u32() % 32).max(1),
                    };
                    let h = match rng.next_usize(4) {
                        0 => 0,
                        1 => 32768,
                        _ => (rng.next_u32() % 32).max(1),
                    };
                    let desc = D3d11Texture2dDesc {
                        width: w,
                        height: h,
                        mip_levels: rng.next_u32() % 20,
                        array_size: rng.next_u32() % 8,
                        format: if (case & 1) == 0 {
                            28
                        } else {
                            rng.next_u32() % 300
                        },
                        sample_desc: al_hle::d3d12_com::DxgiSampleDesc {
                            count: [0, 1, 2, 4, 3, 99][rng.next_usize(6)],
                            quality: 0,
                        },
                        usage: 0,
                        bind_flags: 8,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    };
                    let mut out: *mut c_void = ptr::null_mut();
                    if create_tex2d(dev, &desc, ptr::null(), &mut out) == S_OK && !out.is_null() {
                        let rel: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(out, 2));
                        assert_eq!(rel(out), 0);
                        assert_eq!(rel(out), 0);
                    }
                }
                2 => {
                    let mut f: *mut c_void = ptr::null_mut();
                    let hr = hle_d2d1_create_factory(
                        rng.next_u32() % 3,
                        &IID_ID2D1_FACTORY,
                        ptr::null(),
                        &mut f,
                    );
                    if hr == S_OK && !f.is_null() {
                        let rel: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(f, 2));
                        assert_eq!(rel(f), 0);
                        assert_eq!(rel(f), 0);
                    }
                }
                _ => {
                    let mut mutated = if (case & 1) == 0 {
                        seed_blob.clone()
                    } else {
                        seed_lib.clone()
                    };
                    if !mutated.is_empty() {
                        let pos = rng.next_usize(mutated.len());
                        mutated[pos] ^= (rng.next_u32() | 1) as u8;
                    }
                    let cut = rng.next_usize(mutated.len() + 1);
                    let slice = &mutated[..cut];
                    let _ = decode_pipeline_blob(slice, &id);
                    let res = decode_pipeline_library(slice, &id);
                    if slice.is_empty() {
                        assert!(res.is_ok());
                    } else {
                        let _ = res.map_err(|e| assert_eq!(e, HRESULT_INVALIDARG));
                    }
                }
            }
        }

        assert_eq!(ctx_release(ctx.cast()), 0);
        assert_eq!(dev_release(dev.cast()), 0);
    });
}

#[test]
fn fuzz_media_demux_video_color_and_bridge_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry907-hle-media-fuzz", || {
        let mut rng = XorShift64(0xE907_4D45_4449_0002);
        let src_fmts = [
            VideoPixelFormat::Nv12,
            VideoPixelFormat::P010,
            VideoPixelFormat::P016,
            VideoPixelFormat::Yuy2,
            VideoPixelFormat::Uyvy,
            VideoPixelFormat::I420,
            VideoPixelFormat::Iyuv,
            VideoPixelFormat::Yv12,
            VideoPixelFormat::Ayuv,
            VideoPixelFormat::Rgb32,
        ];
        let dst_fmts = [
            VideoPixelFormat::Rgb32,
            VideoPixelFormat::Argb32,
            VideoPixelFormat::Abgr32,
            VideoPixelFormat::Rgba16F,
            VideoPixelFormat::Nv12,
        ];
        let matrices = [YuvMatrix::Bt601, YuvMatrix::Bt709, YuvMatrix::Bt2020];

        for case in 0..1_000usize {
            // 1. Fuzz video color converter with edge dimensions, strides, and formats.
            let w = match rng.next_usize(6) {
                0 => 0,
                1 => 1,
                2 => MAX_VIDEO_COLOR_DIM + 4,
                3 => u32::MAX,
                _ => (rng.next_u32() % 16) + 1,
            };
            let h = match rng.next_usize(6) {
                0 => 0,
                1 => 1,
                2 => MAX_VIDEO_COLOR_DIM + 4,
                3 => u32::MAX,
                _ => (rng.next_u32() % 16) + 1,
            };
            let stride = match rng.next_usize(5) {
                0 => 0,
                1 => i32::MIN,
                2 => -((rng.next_u32() % 128) as i32),
                3 => i32::MAX,
                _ => (rng.next_u32() % 128) as i32,
            };
            let src_len = rng.next_usize(1024);
            let mut src = vec![0u8; src_len];
            for b in &mut src {
                *b = rng.next_u32() as u8;
            }
            let opts = ColorConvertOptions {
                matrix: matrices[rng.next_usize(matrices.len())],
                range: if (case & 1) == 0 {
                    NominalRange::Limited
                } else {
                    NominalRange::Full
                },
                upsample: if (case & 2) == 0 {
                    ChromaUpsample::Bilinear
                } else {
                    ChromaUpsample::Nearest
                },
                output_linear: (case & 4) != 0,
            };
            let _ = convert_video_frame(
                &src,
                w,
                h,
                src_fmts[rng.next_usize(src_fmts.len())],
                stride,
                dst_fmts[rng.next_usize(dst_fmts.len())],
                opts,
            );

            // 2. Fuzz NV12 encode/decode round-trip and malformed buffers.
            if case % 5 == 0 {
                let ew = ((rng.next_u32() % 8) + 1) * 2;
                let eh = ((rng.next_u32() % 8) + 1) * 2;
                let rgba = vec![(case & 0xFF) as u8; (ew * eh * 4) as usize];
                let nv12 = encode_rgba8_to_nv12_bt709(&rgba, ew, eh, case as u64)
                    .expect("valid even dimensions encode");
                let dec = decode_nv12_bt709_to_rgba8(&nv12).expect("valid NV12 decode");
                assert_eq!(dec.rgba8.len(), rgba.len());
            }

            // 3. Fuzz MP4 and Y4M demuxers with mutated/truncated byte streams.
            if case % 2 == 0 {
                let mut mp4_blob = Vec::with_capacity(64);
                mp4_blob.extend_from_slice(&(rng.next_u32() % 64).to_be_bytes());
                mp4_blob.extend_from_slice(if (case % 4) == 0 { b"ftyp" } else { b"moov" });
                for _ in 0..rng.next_usize(56) {
                    mp4_blob.push(rng.next_u32() as u8);
                }
                let _ = parse_mp4(&mp4_blob);
            } else {
                let y4m = format!(
                    "YUV4MPEG2 W{} H{} F{}:{} C420jpeg\nFRAME\n",
                    rng.next_u32() % 32,
                    rng.next_u32() % 32,
                    rng.next_u32() % 60,
                    rng.next_u32() % 4
                );
                let mut blob = y4m.into_bytes();
                for _ in 0..rng.next_usize(64) {
                    blob.push(rng.next_u32() as u8);
                }
                let _ = parse_y4m(&blob);
            }
        }
    });
}
