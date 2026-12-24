//! Entry #798: M13 hardening regression tests + 4x 1,000-case deterministic fuzz harnesses
//! for `d2d1_com`, `wic_com`, `threading`, and `runtime`.

use al_core::{ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d2d1_com::{
    hle_d2d1_create_factory, hle_d2d1_invert_matrix, hle_d2d1_is_matrix_invertible,
    hle_d2d1_make_rotate_matrix, hle_d2d1_make_skew_matrix, read_render_target_pixels,
    D2d1ArcSegment, D2d1BezierSegment, D2d1BitmapBrushProperties, D2d1BitmapProperties,
    D2d1BrushProperties, D2d1ColorF, D2d1Ellipse, D2d1HwndRenderTargetProperties, D2d1Matrix3x2F,
    D2d1PixelFormat, D2d1Point2F, D2d1QuadraticBezierSegment, D2d1RectF,
    D2d1RenderTargetProperties, D2d1RoundedRect, D2d1SizeU, D2d1StrokeStyleProperties,
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
    D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR, D2D1_EXTEND_MODE_CLAMP,
    D2D1_EXTEND_MODE_MIRROR, D2D1_EXTEND_MODE_WRAP, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_FIGURE_BEGIN_FILLED, D2D1_FIGURE_END_CLOSED, D2D1_FILL_MODE_ALTERNATE,
    D2D1_FILL_MODE_WINDING, DXGI_FORMAT_B8G8R8A8_UNORM, IID_ID2D1_FACTORY,
};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, S_OK};
use al_hle::runtime::{
    validate_sandbox_guest_path, HleCallArgs, HleDispatchTable, HleRuntimeConfig,
    HleRuntimeContext, XAsyncStatus, MAX_ASYNC_BLOCKS, MAX_XASYNC_PAYLOAD_BYTES,
    MAX_XMEM_ALIGNMENT,
};
use al_hle::threading::{
    ThreadingRuntime, CREATE_WAITABLE_TIMER_MANUAL_RESET, INIT_ONCE_ASYNC, INIT_ONCE_CHECK_ONLY,
    INIT_ONCE_INIT_FAILED, TLS_OUT_OF_INDEXES, WAIT_ABANDONED, WAIT_FAILED, WAIT_OBJECT_0,
    WAIT_TIMEOUT,
};
use al_hle::wic_com::{
    decode_image_bytes, decode_image_frames, DecodedImage, WicPixelFormat, WicRect, WicState,
    GUID_CONTAINER_FORMAT_BMP, GUID_CONTAINER_FORMAT_PNG, GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
    WIC_BITMAP_INTERPOLATION_MODE_FANT, WIC_BITMAP_LOCK_READ, WIC_BITMAP_LOCK_WRITE,
    WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL, WIC_BITMAP_TRANSFORM_ROTATE_0,
    WIC_BITMAP_TRANSFORM_ROTATE_90, WINCODEC_ERR_ALREADYLOCKED, WINCODEC_ERR_BADIMAGE,
    WINCODEC_ERR_WRONGSTATE,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Instant;

fn test_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry798-hardening",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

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

    fn next_f32_weird(&mut self) -> f32 {
        match self.next_usize(10) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 1e20,
            4 => -1e20,
            5 => 0.0,
            _ => ((self.next_u32() as i32 % 512) as f32) * 0.25,
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

unsafe fn vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
    let vtbl = unsafe { *obj.cast::<*const *const c_void>() };
    unsafe { std::mem::transmute_copy(&*vtbl.add(idx)) }
}

unsafe fn com_release(obj: *mut c_void) -> u32 {
    if obj.is_null() {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
    let f: FnRel = unsafe { vslot(obj, 2) };
    unsafe { f(obj) }
}

unsafe fn wic_com_release(obj: *mut c_void) -> u32 {
    if obj.is_null() {
        return 0;
    }
    type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
    let f: FnRel = unsafe { vslot(obj, 2) };
    unsafe { f(obj) }
}

// ============================================================================
// Targeted Regression Tests for Every Concrete Bug Fixed
// ============================================================================

#[test]
fn entry798_d2d1_linear_axis_extreme_coord_and_matrix_invert_nan() {
    // 1. D2d1Matrix3x2F::invert must reject NaN/Inf translation components.
    let nan_tx = D2d1Matrix3x2F {
        m11: 1.0,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        dx: f32::NAN,
        dy: 0.0,
    };
    assert!(nan_tx.invert().is_none());
    let inf_tx = D2d1Matrix3x2F {
        m11: 1.0,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        dx: f32::INFINITY,
        dy: 0.0,
    };
    assert!(inf_tx.invert().is_none());

    // 2. BitmapBrush WRAP/MIRROR with linear interpolation at extreme finite coord (1e20)
    //    previously panicked with `i64::MAX + 1` overflow in PixelSurface::linear_axis.
    #[cfg(target_arch = "x86_64")]
    type FnCreateHwndRt = unsafe extern "win64" fn(
        *mut c_void,
        *const D2d1RenderTargetProperties,
        *const D2d1HwndRenderTargetProperties,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnCreateBitmap = unsafe extern "win64" fn(
        *mut c_void,
        D2d1SizeU,
        *const c_void,
        u32,
        *const D2d1BitmapProperties,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnCreateBitmapBrush = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const D2d1BitmapBrushProperties,
        *const D2d1BrushProperties,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnCreateStrokeStyle = unsafe extern "win64" fn(
        *mut c_void,
        *const D2d1StrokeStyleProperties,
        *const f32,
        u32,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnCreateSolidBrush = unsafe extern "win64" fn(
        *mut c_void,
        *const D2d1ColorF,
        *const D2d1BrushProperties,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnBeginDraw = unsafe extern "win64" fn(*mut c_void);
    #[cfg(target_arch = "x86_64")]
    type FnEndDraw = unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnFillRect = unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, *mut c_void);
    #[cfg(target_arch = "x86_64")]
    type FnDrawRect =
        unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, *mut c_void, f32, *mut c_void);

    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                &mut fac,
            ),
            S_OK
        );
        let create_hwnd: FnCreateHwndRt = vslot(fac, 14);
        let rt_props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 8,
                height: 8,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(create_hwnd(fac, &rt_props, &hwnd_props, &mut rt), S_OK);

        let create_bmp: FnCreateBitmap = vslot(rt, 4);
        let pixels = [255u8; 2 * 2 * 4];
        let bmp_props = D2d1BitmapProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
        };
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_bmp(
                rt,
                D2d1SizeU {
                    width: 2,
                    height: 2,
                },
                pixels.as_ptr().cast(),
                8,
                &bmp_props,
                &mut bmp,
            ),
            S_OK
        );

        let create_bb: FnCreateBitmapBrush = vslot(rt, 7);
        for extend in [D2D1_EXTEND_MODE_WRAP, D2D1_EXTEND_MODE_MIRROR] {
            let bb_props = D2d1BitmapBrushProperties {
                extend_mode_x: extend,
                extend_mode_y: extend,
                interpolation_mode: D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
            };
            let brush_props = D2d1BrushProperties {
                opacity: 1.0,
                transform: D2d1Matrix3x2F {
                    m11: 1.0,
                    m12: 0.0,
                    m21: 0.0,
                    m22: 1.0,
                    dx: -1e20,
                    dy: -1e20,
                },
            };
            let mut bb: *mut c_void = ptr::null_mut();
            assert_eq!(create_bb(rt, bmp, &bb_props, &brush_props, &mut bb), S_OK);
            let begin_draw: FnBeginDraw = vslot(rt, 48);
            let fill_rect: FnFillRect = vslot(rt, 17);
            let end_draw: FnEndDraw = vslot(rt, 49);
            begin_draw(rt);
            let r = D2d1RectF {
                left: 0.0,
                top: 0.0,
                right: 8.0,
                bottom: 8.0,
            };
            fill_rect(rt, &r, bb);
            assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
            com_release(bb);
        }

        // 3. NaN miter_limit in stroke style must not drop the stroke.
        let create_ss: FnCreateStrokeStyle = vslot(fac, 11);
        let ss_props = D2d1StrokeStyleProperties {
            miter_limit: f32::NAN,
            ..D2d1StrokeStyleProperties::default()
        };
        let mut ss: *mut c_void = ptr::null_mut();
        assert_eq!(create_ss(fac, &ss_props, ptr::null(), 0, &mut ss), S_OK);

        let create_sb: FnCreateSolidBrush = vslot(rt, 8);
        let red = D2d1ColorF {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let mut sb: *mut c_void = ptr::null_mut();
        assert_eq!(create_sb(rt, &red, ptr::null(), &mut sb), S_OK);
        let begin_draw: FnBeginDraw = vslot(rt, 48);
        let draw_rect: FnDrawRect = vslot(rt, 16);
        let end_draw: FnEndDraw = vslot(rt, 49);
        begin_draw(rt);
        let rect = D2d1RectF {
            left: 1.0,
            top: 1.0,
            right: 7.0,
            bottom: 7.0,
        };
        draw_rect(rt, &rect, sb, 2.0, ss);
        assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        let out_px = read_render_target_pixels(rt).expect("read pixels");
        assert!(
            out_px.3.iter().any(|&b| b != 0),
            "stroke with NaN miter_limit should still render"
        );

        // 4. Misaligned guest pointer passed to Release must return 0 safely (no UB/panic).
        let unaligned_buf = [0u8; 64];
        let odd_ptr = unaligned_buf.as_ptr().add(1) as *mut c_void;
        let rel_fn: unsafe extern "win64" fn(*mut c_void) -> u32 = vslot(fac, 2);
        assert_eq!(rel_fn(odd_ptr), 0);

        com_release(sb);
        com_release(ss);
        com_release(bmp);
        com_release(rt);
        com_release(fac);
    }
}

#[test]
fn entry798_d2d1_geometry_dag_budget_depth_cap_clip_cap_and_unaligned_text() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        type FnCreatePathGeo = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
        type FnCreateGeoGroup = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const *mut c_void,
            u32,
            *mut *mut c_void,
        ) -> i32;
        type FnCreateXformGeo = unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D2d1Matrix3x2F,
            *mut *mut c_void,
        ) -> i32;
        type FnGetBounds =
            unsafe extern "win64" fn(*mut c_void, *const D2d1Matrix3x2F, *mut D2d1RectF) -> i32;
        type FnCreateHwndRt = unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1RenderTargetProperties,
            *const D2d1HwndRenderTargetProperties,
            *mut *mut c_void,
        ) -> i32;
        type FnPushClip = unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, u32);
        type FnPopClip = unsafe extern "win64" fn(*mut c_void);
        type FnDrawText = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            *const D2d1RectF,
            *mut c_void,
            u32,
            u32,
        );
        type FnCreateSolidBrush = unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1ColorF,
            *const D2d1BrushProperties,
            *mut *mut c_void,
        ) -> i32;

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                &mut fac,
            ),
            S_OK
        );
        let create_path: FnCreatePathGeo = vslot(fac, 10);
        let create_group: FnCreateGeoGroup = vslot(fac, 8);
        let create_xform: FnCreateXformGeo = vslot(fac, 9);

        // 1. Exponential GeometryGroup DAG with 28 levels (2^28 = 268M paths without budget)
        //    must finish in milliseconds thanks to D2D1_MAX_GEOMETRY_NODES.
        let mut leaf: *mut c_void = ptr::null_mut();
        assert_eq!(create_path(fac, &mut leaf), S_OK);
        let mut cur = leaf;
        for _ in 0..28 {
            let pair = [cur, cur];
            let mut next: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_group(fac, D2D1_FILL_MODE_ALTERNATE, pair.as_ptr(), 2, &mut next),
                S_OK
            );
            com_release(cur);
            cur = next;
        }
        let get_bounds: FnGetBounds = vslot(cur, 4);
        let t0 = Instant::now();
        let mut bounds = D2d1RectF::default();
        assert_eq!(get_bounds(cur, ptr::null(), &mut bounds), S_OK);
        assert!(
            t0.elapsed().as_secs() < 2,
            "DAG traversal must be bounded by node budget"
        );
        com_release(cur);

        // 2. Deep TransformedGeometry chain > D2D1_MAX_GEOMETRY_DEPTH (32) must be rejected
        //    at creation time, preventing recursive Drop stack overflow.
        let mut base: *mut c_void = ptr::null_mut();
        assert_eq!(create_path(fac, &mut base), S_OK);
        let id = D2d1Matrix3x2F::identity();
        let mut chain = base;
        let mut rejected_at = None;
        for i in 1..=40 {
            let mut next: *mut c_void = ptr::null_mut();
            let hr = create_xform(fac, chain, &id, &mut next);
            if hr != S_OK {
                rejected_at = Some((i, hr));
                break;
            }
            com_release(chain);
            chain = next;
        }
        assert_eq!(rejected_at, Some((33, E_INVALIDARG)));
        com_release(chain);

        // 3. PushAxisAlignedClip > 64 times stays bounded and balanced on Pop.
        let create_hwnd: FnCreateHwndRt = vslot(fac, 14);
        let rt_props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 16,
                height: 16,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(create_hwnd(fac, &rt_props, &hwnd_props, &mut rt), S_OK);
        let push_clip: FnPushClip = vslot(rt, 45);
        let pop_clip: FnPopClip = vslot(rt, 46);
        let clip_rc = D2d1RectF {
            left: 0.0,
            top: 0.0,
            right: 8.0,
            bottom: 8.0,
        };
        for _ in 0..200 {
            push_clip(rt, &clip_rc, 0);
        }
        for _ in 0..200 {
            pop_clip(rt);
        }

        // 4. Unaligned UTF-16 string pointer in DrawText must not panic.
        let create_sb: FnCreateSolidBrush = vslot(rt, 8);
        let white = D2d1ColorF {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        };
        let mut sb: *mut c_void = ptr::null_mut();
        assert_eq!(create_sb(rt, &white, ptr::null(), &mut sb), S_OK);
        let draw_text: FnDrawText = vslot(rt, 27);
        let raw_bytes = [0u8, b'A', 0u8, b'B', 0u8, 0u8];
        let odd_u16 = raw_bytes.as_ptr().add(1).cast::<u16>();
        let fake_tf = raw_bytes.as_ptr() as *mut c_void;
        draw_text(rt, odd_u16, 2, fake_tf, &clip_rc, sb, 0, 0);

        com_release(sb);
        com_release(rt);
        com_release(fac);
    }
}

#[test]
fn entry798_wic_fant_anisotropic_scale_and_flip_rotate_validation() {
    // 1. Anisotropic Fant scaling: 1 x 16384 -> 16384 x 1 previously executed 268M iterations.
    let src = DecodedImage {
        width: 1,
        height: 16_384,
        format: WicPixelFormat::Gray8,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels: vec![128u8; 16_384],
    };
    let t0 = Instant::now();
    let scaled = src
        .scale(16_384, 1, WIC_BITMAP_INTERPOLATION_MODE_FANT)
        .expect("anisotropic Fant scale");
    assert_eq!(scaled.width, 16_384);
    assert_eq!(scaled.height, 1);
    assert!(
        t0.elapsed().as_secs() < 2,
        "separable Fant scale must avoid 2D quadratic blowup"
    );
    assert_eq!(scaled.pixels[0], 128);
    assert_eq!(scaled.pixels[16_383], 128);

    // 2. flip_rotate(ROTATE_0) must reject truncated pixel buffers instead of returning Ok.
    let truncated = DecodedImage {
        width: 16,
        height: 16,
        format: WicPixelFormat::Rgba32,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels: vec![0u8; 4],
    };
    assert_eq!(
        truncated.flip_rotate(WIC_BITMAP_TRANSFORM_ROTATE_0),
        Err(WINCODEC_ERR_BADIMAGE)
    );
}

#[test]
fn entry798_wic_com_null_vtable_slot_frame_encode_set_resolution_stream_reinit_and_lock() {
    let state = WicState::new();
    let mut fac: *mut c_void = ptr::null_mut();
    assert_eq!(unsafe { state.create_factory(&mut fac) }, S_OK);

    type FnCreateDecoderFromStream = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const Guid,
        u32,
        *mut *mut c_void,
    ) -> i32;
    type FnCreateEncoder =
        unsafe extern "win64" fn(*mut c_void, *const Guid, *const Guid, *mut *mut c_void) -> i32;
    type FnCreateStream = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
    type FnCreateBitmap =
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const Guid, u32, *mut *mut c_void) -> i32;
    type FnStreamInitMem = unsafe extern "win64" fn(*mut c_void, *const u8, u32) -> i32;
    type FnStreamSeek = unsafe extern "win64" fn(*mut c_void, i64, u32, *mut u64) -> i32;
    type FnStreamWrite = unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;
    type FnStreamStat = unsafe extern "win64" fn(*mut c_void, *mut u8, u32) -> i32;
    type FnEncInit = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> i32;
    type FnEncCreateFrame =
        unsafe extern "win64" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void) -> i32;
    type FnFrameInit = unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32;
    type FnFrameSetRes = unsafe extern "win64" fn(*mut c_void, f64, f64) -> i32;
    type FnBmpLock =
        unsafe extern "win64" fn(*mut c_void, *const WicRect, u32, *mut *mut c_void) -> i32;

    unsafe {
        // 1. Mock guest IStream with NULL Read/Write/Seek vtable slots must fail cleanly.
        let null_vtbl: [*const c_void; 8] = [ptr::null(); 8];
        #[repr(C)]
        struct BadStream {
            lp_vtbl: *const *const c_void,
        }
        let mut bad_stream = BadStream {
            lp_vtbl: null_vtbl.as_ptr(),
        };
        let create_dec: FnCreateDecoderFromStream = vslot(fac, 4);
        let mut dec: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_dec(
                fac,
                (&mut bad_stream as *mut BadStream).cast(),
                ptr::null(),
                0,
                &mut dec
            ),
            E_INVALIDARG
        );

        // 2. IWICStream rejects re-initialization and cb==0 Write after seek past EOF.
        let create_stm: FnCreateStream = vslot(fac, 14);
        let mut stm: *mut c_void = ptr::null_mut();
        assert_eq!(create_stm(fac, &mut stm), S_OK);
        let init_mem: FnStreamInitMem = vslot(stm, 16);
        let payload = [1u8, 2, 3, 4];
        assert_eq!(init_mem(stm, payload.as_ptr(), payload.len() as u32), S_OK);
        assert_eq!(
            init_mem(stm, payload.as_ptr(), payload.len() as u32),
            WINCODEC_ERR_WRONGSTATE
        );
        let seek_fn: FnStreamSeek = vslot(stm, 5);
        let write_fn: FnStreamWrite = vslot(stm, 4);
        let stat_fn: FnStreamStat = vslot(stm, 12);
        let mut new_pos = 0u64;
        assert_eq!(seek_fn(stm, 1024 * 1024, 0, &mut new_pos), S_OK);
        let mut written = 99u32;
        assert_eq!(write_fn(stm, ptr::null(), 0, &mut written), S_OK);
        assert_eq!(written, 0);
        let mut stat_buf = [0u8; 80];
        assert_eq!(stat_fn(stm, stat_buf.as_mut_ptr(), 0), S_OK);
        let cb_size = u64::from_le_bytes(stat_buf[16..24].try_into().expect("u64"));
        assert_eq!(cb_size, 4, "zero-byte Write must not resize stream to pos");

        // 3. IWICBitmapFrameEncode::SetResolution must return S_OK (not E_NOINTERFACE).
        let create_enc: FnCreateEncoder = vslot(fac, 8);
        let mut enc: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_enc(fac, &GUID_CONTAINER_FORMAT_BMP, ptr::null(), &mut enc),
            S_OK
        );
        let enc_init: FnEncInit = vslot(enc, 3);
        let mut out_stm: *mut c_void = ptr::null_mut();
        assert_eq!(create_stm(fac, &mut out_stm), S_OK);
        assert_eq!(init_mem(out_stm, ptr::null(), 0), S_OK);
        assert_eq!(enc_init(enc, out_stm, 2), S_OK);
        let enc_new_frame: FnEncCreateFrame = vslot(enc, 10);
        let mut frame: *mut c_void = ptr::null_mut();
        assert_eq!(enc_new_frame(enc, &mut frame, ptr::null_mut()), S_OK);
        let frame_init: FnFrameInit = vslot(frame, 3);
        let frame_set_res: FnFrameSetRes = vslot(frame, 5);
        assert_eq!(frame_init(frame, ptr::null_mut()), S_OK);
        assert_eq!(frame_set_res(frame, 96.0, 96.0), S_OK);
        assert_eq!(frame_set_res(frame, -1.0, 96.0), E_INVALIDARG);

        // 4. IWICBitmap::Lock write exclusivity rejects concurrent overlapping write locks.
        let create_bmp: FnCreateBitmap = vslot(fac, 17);
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_bmp(fac, 4, 4, &GUID_WIC_PIXEL_FORMAT_32BPP_BGRA, 2, &mut bmp),
            S_OK
        );
        let bmp_lock: FnBmpLock = vslot(bmp, 8);
        let mut lock1: *mut c_void = ptr::null_mut();
        let mut lock2: *mut c_void = ptr::null_mut();
        assert_eq!(
            bmp_lock(bmp, ptr::null(), WIC_BITMAP_LOCK_WRITE, &mut lock1),
            S_OK
        );
        assert_eq!(
            bmp_lock(bmp, ptr::null(), WIC_BITMAP_LOCK_WRITE, &mut lock2),
            WINCODEC_ERR_ALREADYLOCKED
        );
        assert_eq!(
            bmp_lock(bmp, ptr::null(), WIC_BITMAP_LOCK_READ, &mut lock2),
            WINCODEC_ERR_ALREADYLOCKED
        );
        wic_com_release(lock1);
        // After releasing write lock, locking succeeds again.
        assert_eq!(
            bmp_lock(bmp, ptr::null(), WIC_BITMAP_LOCK_READ, &mut lock2),
            S_OK
        );
        wic_com_release(lock2);

        wic_com_release(bmp);
        wic_com_release(frame);
        wic_com_release(enc);
        wic_com_release(out_stm);
        wic_com_release(stm);
        wic_com_release(fac);
    }
    assert_eq!(state.active_object_count(), 0);
}

#[test]
fn entry798_threading_wait_all_duplicates_open_mutex_init_once_and_fiber_delete() {
    let rec = test_recorder();

    // 1. Handle allocator skips 0 and pseudo-handles u64::MAX - 1 / u64::MAX.
    let rt_zero = ThreadingRuntime::new(Arc::new(AtomicU64::new(0)));
    let h0 = rt_zero.create_event(false, false, &rec);
    assert_ne!(h0, 0);
    let rt_pseudo = ThreadingRuntime::new(Arc::new(AtomicU64::new(u64::MAX - 1)));
    let hp = rt_pseudo.create_event(false, false, &rec);
    assert_ne!(hp, 0);
    assert_ne!(hp, u64::MAX - 1);
    assert_ne!(hp, u64::MAX);

    let rt = ThreadingRuntime::default();

    // 2. wait_for_multiple_objects(..., wait_all = true) rejects duplicate handles & aliases.
    let sem = rt.create_semaphore(2, 2, &rec).expect("semaphore");
    let sem_dup = rt.duplicate_handle(sem, &rec).expect("dup");
    assert_eq!(
        rt.wait_for_multiple_objects(&[sem, sem], true, 0, &rec),
        WAIT_FAILED
    );
    assert_eq!(
        rt.wait_for_multiple_objects(&[sem, sem_dup], true, 0, &rec),
        WAIT_FAILED
    );
    assert!(rt.close_handle(sem_dup, &rec));
    assert!(rt.close_handle(sem, &rec));

    // 3. open_mutex finds named mutexes longer than 1024 bytes.
    let long_name = "m".repeat(1200);
    let (hm, exists) = rt.create_mutex(false, Some(&long_name), &rec);
    assert_ne!(hm, 0);
    assert!(!exists);
    let opened = rt.open_mutex(&long_name, &rec);
    assert!(opened.is_some());
    assert!(rt.close_handle(opened.expect("opened"), &rec));
    assert!(rt.close_handle(hm, &rec));

    // 4. InitOnce rejects sync/async mixing cleanly instead of hanging.
    let begin_sync = rt
        .init_once_begin_initialize(0x1000, 0, &rec)
        .expect("sync begin");
    assert!(begin_sync.succeeded && begin_sync.pending);
    assert!(rt
        .init_once_begin_initialize(0x1000, INIT_ONCE_ASYNC, &rec)
        .is_err());
    assert!(rt.init_once_complete(0x1000, 0, 0x100, &rec));

    let begin_async = rt
        .init_once_begin_initialize(0x2000, INIT_ONCE_ASYNC, &rec)
        .expect("async begin");
    assert!(begin_async.succeeded && begin_async.pending);
    assert!(rt.init_once_begin_initialize(0x2000, 0, &rec).is_err());
    assert!(rt.init_once_complete(0x2000, 0, 0x200, &rec));

    // 5. Cross-thread delete_fiber clears the owning thread's active fiber state.
    let rt_arc = Arc::new(ThreadingRuntime::default());
    let fiber = rt_arc
        .convert_thread_to_fiber_ex(0xBEEF, 0, &rec)
        .expect("convert fiber");
    let rt_bg = Arc::clone(&rt_arc);
    let rec_bg = rec.clone();
    std::thread::spawn(move || {
        assert!(rt_bg.delete_fiber(fiber, &rec_bg));
    })
    .join()
    .expect("join");
    assert_eq!(rt_arc.get_current_fiber(&rec), 0);
}

#[test]
fn entry798_threading_spawn_panic_abandons_closed_handle_mutex_and_completes_thread() {
    let rec = test_recorder();
    let rt = Arc::new(ThreadingRuntime::default());
    let (mtx, _) = rt.create_mutex(false, None, &rec);
    assert_ne!(mtx, 0);

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel();
    let rt_t = Arc::clone(&rt);
    let rec_t = rec.clone();
    let (th, tid) = rt
        .spawn_thread(
            "panic-worker",
            Box::new(move || {
                assert_eq!(
                    rt_t.wait_for_single_object(mtx, 1000, &rec_t),
                    WAIT_OBJECT_0
                );
                let _ = ready_tx.send(());
                let _ = go_rx.recv();
                panic!("intentional test panic inside guest thread");
            }),
            &rec,
        )
        .expect("spawn");
    ready_rx.recv().expect("acquired");

    // Start a waiter thread on `mtx`, then close `mtx`'s handle before the owner panics.
    let rt_w = Arc::clone(&rt);
    let rec_w = rec.clone();
    let waiter = std::thread::spawn(move || rt_w.wait_for_single_object(mtx, 2000, &rec_w));
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(rt.close_handle(mtx, &rec));
    let _ = go_tx.send(());

    assert_eq!(rt.wait_for_single_object(th, 2000, &rec), WAIT_OBJECT_0);
    assert!(rt.thread_exit_code(th).is_some());
    assert_eq!(waiter.join().expect("waiter join"), WAIT_ABANDONED);

    // After closing the exited thread's handle, open_thread(tid) must return None.
    assert!(rt.close_handle(th, &rec));
    assert!(rt.open_thread(tid, &rec).is_none());
}

#[test]
fn entry798_runtime_path_bypass_xmem_accounting_va_reclaim_and_async_reclamation() {
    // 1. Mixed-slash NT device paths, bare drive-relative "C:", and DEL (0x7F) rejected.
    for bad in [
        "\\??/GLOBALROOT/Device/HarddiskVolume1/secret",
        "/??\\PhysicalDrive0",
        "C:",
        "c:",
        "folder\\file\x7fname.bin",
    ] {
        let err = validate_sandbox_guest_path(bad).expect_err(bad);
        assert_eq!(err.kind(), ErrorKind::PolicyViolation, "path: {bad}");
    }
    assert!(validate_sandbox_guest_path("C:/valid/file.bin").is_ok());

    let rec = test_recorder();
    let cfg = HleRuntimeConfig {
        fallback_host_budget_bytes: 8 * 1024 * 1024 * 1024,
        ..HleRuntimeConfig::default()
    };
    let mut ctx = HleRuntimeContext::new(cfg).expect("ctx");

    // 2. xmem_query_title_memory(None) must not double-count allocated_bytes.
    let alloc_4g = 4 * 1024 * 1024 * 1024u64;
    let addr = ctx.xmem_alloc(alloc_4g, 4096, 0, &rec).expect("alloc 4G");
    let status = ctx.xmem_query_title_memory(None, &rec).expect("query");
    assert_eq!(status.allocated_title_bytes, alloc_4g);
    assert!(status.available_bytes > 0);
    ctx.xmem_free(addr, &rec).expect("free 4G");

    // 3. Repeated 1 GiB aligned alloc+free reclaims VA space instead of exhausting MAX_XMEM_VA.
    let mut first_va = None;
    for _ in 0..32 {
        let a = ctx
            .xmem_alloc(4096, MAX_XMEM_ALIGNMENT, 0, &rec)
            .expect("aligned alloc");
        if let Some(base) = first_va {
            assert_eq!(a, base, "freed empty VA space should reset cleanly");
        } else {
            first_va = Some(a);
        }
        ctx.xmem_free(a, &rec).expect("aligned free");
    }

    // 4. Consumed XAsync blocks are reclaimed once table reaches MAX_ASYNC_BLOCKS.
    let q = ctx.xtask_queue_create(&rec);
    for i in 0..=(MAX_ASYNC_BLOCKS + 8) {
        let id = ctx
            .xasync_begin(q, "reclaim", vec![(i & 0xFF) as u8], &rec)
            .expect("xasync_begin should reclaim consumed blocks");
        assert_eq!(ctx.xtask_queue_dispatch(q, 1, &rec).expect("dispatch"), 1);
        let out = ctx.xasync_get_result(id, &rec).expect("result");
        assert_eq!(out, vec![(i & 0xFF) as u8]);
    }

    // 5. XTaskQueueSubmitCallback enforces MAX_XASYNC_PAYLOAD_BYTES and handles panics.
    let oversized_err = HleDispatchTable::dispatch(
        &mut ctx,
        None,
        "xgameruntime.dll",
        "XTaskQueueSubmitCallback",
        HleCallArgs::TaskQueueSubmitCallback {
            queue: q,
            label: "oversized".to_owned(),
            payload: vec![0u8; MAX_XASYNC_PAYLOAD_BYTES + 1],
        },
        &rec,
    )
    .expect_err("oversized callback payload must fail");
    assert_eq!(oversized_err.kind(), ErrorKind::BudgetExhausted);

    let panic_id = ctx
        .xtask_queue_submit_callback(
            q,
            "panic-cb",
            Box::new(|| panic!("intentional callback panic")),
            &rec,
        )
        .expect("submit panic cb");
    let st = ctx
        .xasync_wait(panic_id, 2000, &rec)
        .expect("wait panic cb");
    assert_eq!(st, XAsyncStatus::Completed(0x8000_4005u32 as i32));

    // 6. dstorage_get_factory returns a singleton handle without unbounded table growth.
    let f1 = ctx.dstorage_get_factory(&rec);
    let f2 = ctx.dstorage_get_factory(&rec);
    assert_eq!(f1, f2);
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn entry798_fuzz_1000_d2d1_geometry_bitmap_brush_draw_ops() {
    let mut rng = XorShift64::new(0xD2D1_0798_CAFE_BABEu64);
    let mut ops_ok = 0usize;

    #[cfg(target_arch = "x86_64")]
    unsafe {
        type FnCreateHwndRt = unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1RenderTargetProperties,
            *const D2d1HwndRenderTargetProperties,
            *mut *mut c_void,
        ) -> i32;
        type FnCreateRectGeo =
            unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, *mut *mut c_void) -> i32;
        type FnCreateRRectGeo =
            unsafe extern "win64" fn(*mut c_void, *const D2d1RoundedRect, *mut *mut c_void) -> i32;
        type FnCreateEllipseGeo =
            unsafe extern "win64" fn(*mut c_void, *const D2d1Ellipse, *mut *mut c_void) -> i32;
        type FnCreatePathGeo = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
        type FnPathOpen = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
        type FnSinkBegin = unsafe extern "win64" fn(*mut c_void, D2d1Point2F, u32);
        type FnSinkAddLine = unsafe extern "win64" fn(*mut c_void, D2d1Point2F);
        type FnSinkAddBeziers =
            unsafe extern "win64" fn(*mut c_void, *const D2d1BezierSegment, u32);
        type FnSinkAddQBeziers =
            unsafe extern "win64" fn(*mut c_void, *const D2d1QuadraticBezierSegment, u32);
        type FnSinkAddArc = unsafe extern "win64" fn(*mut c_void, *const D2d1ArcSegment);
        type FnSinkEnd = unsafe extern "win64" fn(*mut c_void, u32);
        type FnSinkClose = unsafe extern "win64" fn(*mut c_void) -> i32;
        type FnCreateSolidBrush = unsafe extern "win64" fn(
            *mut c_void,
            *const D2d1ColorF,
            *const D2d1BrushProperties,
            *mut *mut c_void,
        ) -> i32;
        type FnCreateBitmap = unsafe extern "win64" fn(
            *mut c_void,
            D2d1SizeU,
            *const c_void,
            u32,
            *const D2d1BitmapProperties,
            *mut *mut c_void,
        ) -> i32;
        type FnCreateBitmapBrush = unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D2d1BitmapBrushProperties,
            *const D2d1BrushProperties,
            *mut *mut c_void,
        ) -> i32;
        type FnBeginDraw = unsafe extern "win64" fn(*mut c_void);
        type FnEndDraw = unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32;
        type FnSetTransform = unsafe extern "win64" fn(*mut c_void, *const D2d1Matrix3x2F);
        type FnFillRect = unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, *mut c_void);
        type FnFillGeo =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void);
        type FnDrawGeo =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, f32, *mut c_void);
        type FnPushClip = unsafe extern "win64" fn(*mut c_void, *const D2d1RectF, u32);
        type FnPopClip = unsafe extern "win64" fn(*mut c_void);

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &IID_ID2D1_FACTORY,
                ptr::null(),
                &mut fac,
            ),
            S_OK
        );
        let create_hwnd: FnCreateHwndRt = vslot(fac, 14);
        let rt_props = D2d1RenderTargetProperties::default();
        let hwnd_props = D2d1HwndRenderTargetProperties {
            hwnd: ptr::null_mut(),
            pixel_size: D2d1SizeU {
                width: 16,
                height: 16,
            },
            present_options: 0,
        };
        let mut rt: *mut c_void = ptr::null_mut();
        assert_eq!(create_hwnd(fac, &rt_props, &hwnd_props, &mut rt), S_OK);

        let create_sb: FnCreateSolidBrush = vslot(rt, 8);
        let color = D2d1ColorF {
            r: 0.25,
            g: 0.75,
            b: 0.5,
            a: 1.0,
        };
        let mut sb: *mut c_void = ptr::null_mut();
        assert_eq!(create_sb(rt, &color, ptr::null(), &mut sb), S_OK);

        let create_bmp: FnCreateBitmap = vslot(rt, 4);
        let bmp_px = [180u8; 4 * 4 * 4];
        let bmp_props = D2d1BitmapProperties {
            pixel_format: D2d1PixelFormat {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpi_x: 96.0,
            dpi_y: 96.0,
        };
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_bmp(
                rt,
                D2d1SizeU {
                    width: 4,
                    height: 4,
                },
                bmp_px.as_ptr().cast(),
                16,
                &bmp_props,
                &mut bmp,
            ),
            S_OK
        );

        let begin_draw: FnBeginDraw = vslot(rt, 48);
        let end_draw: FnEndDraw = vslot(rt, 49);
        let set_xform: FnSetTransform = vslot(rt, 30);
        let fill_rect: FnFillRect = vslot(rt, 17);
        let fill_geo: FnFillGeo = vslot(rt, 23);
        let draw_geo: FnDrawGeo = vslot(rt, 22);
        let push_clip: FnPushClip = vslot(rt, 45);
        let pop_clip: FnPopClip = vslot(rt, 46);
        let create_rect: FnCreateRectGeo = vslot(fac, 5);
        let create_rrect: FnCreateRRectGeo = vslot(fac, 6);
        let create_ellipse: FnCreateEllipseGeo = vslot(fac, 7);
        let create_path: FnCreatePathGeo = vslot(fac, 10);
        let create_bb: FnCreateBitmapBrush = vslot(rt, 7);

        begin_draw(rt);
        for _ in 0..1_000 {
            match rng.next_usize(7) {
                0 => {
                    let mut m = D2d1Matrix3x2F {
                        m11: rng.next_f32_weird(),
                        m12: rng.next_f32_weird(),
                        m21: rng.next_f32_weird(),
                        m22: rng.next_f32_weird(),
                        dx: rng.next_f32_weird(),
                        dy: rng.next_f32_weird(),
                    };
                    let _ = hle_d2d1_is_matrix_invertible(&m);
                    let _ = hle_d2d1_invert_matrix(&mut m);
                    let mut rot = D2d1Matrix3x2F::identity();
                    hle_d2d1_make_rotate_matrix(
                        rng.next_f32_weird(),
                        D2d1Point2F {
                            x: rng.next_f32_weird(),
                            y: rng.next_f32_weird(),
                        },
                        &mut rot,
                    );
                    hle_d2d1_make_skew_matrix(
                        rng.next_f32_weird(),
                        rng.next_f32_weird(),
                        D2d1Point2F { x: 0.0, y: 0.0 },
                        &mut rot,
                    );
                    set_xform(rt, &rot);
                    ops_ok += 1;
                }
                1 => {
                    let mut path: *mut c_void = ptr::null_mut();
                    if create_path(fac, &mut path) == S_OK {
                        let open: FnPathOpen = vslot(path, 17);
                        let mut sink: *mut c_void = ptr::null_mut();
                        if open(path, &mut sink) == S_OK {
                            let bfig: FnSinkBegin = vslot(sink, 5);
                            let add_l: FnSinkAddLine = vslot(sink, 10);
                            let add_b: FnSinkAddBeziers = vslot(sink, 7);
                            let add_qb: FnSinkAddQBeziers = vslot(sink, 13);
                            let add_arc: FnSinkAddArc = vslot(sink, 14);
                            let efig: FnSinkEnd = vslot(sink, 8);
                            let close: FnSinkClose = vslot(sink, 9);
                            bfig(
                                sink,
                                D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                                D2D1_FIGURE_BEGIN_FILLED,
                            );
                            add_l(
                                sink,
                                D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                            );
                            let bez = D2d1BezierSegment {
                                point1: D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                                point2: D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                                point3: D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                            };
                            add_b(sink, &bez, 1);
                            let qbez = D2d1QuadraticBezierSegment {
                                point1: D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                                point2: D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                            };
                            add_qb(sink, &qbez, 1);
                            let arc = D2d1ArcSegment {
                                point: D2d1Point2F {
                                    x: rng.next_f32_weird(),
                                    y: rng.next_f32_weird(),
                                },
                                size: al_hle::d2d1_com::D2d1SizeF {
                                    width: rng.next_f32_weird(),
                                    height: rng.next_f32_weird(),
                                },
                                rotation_angle: rng.next_f32_weird(),
                                sweep_direction: rng.next_u32() % 2,
                                arc_size: rng.next_u32() % 2,
                            };
                            add_arc(sink, &arc);
                            efig(sink, D2D1_FIGURE_END_CLOSED);
                            let _ = close(sink);
                            com_release(sink);
                        }
                        fill_geo(rt, path, sb, ptr::null_mut());
                        draw_geo(rt, path, sb, rng.next_f32_weird(), ptr::null_mut());
                        com_release(path);
                        ops_ok += 1;
                    }
                }
                2 => {
                    let rc = D2d1RectF {
                        left: rng.next_f32_weird(),
                        top: rng.next_f32_weird(),
                        right: rng.next_f32_weird(),
                        bottom: rng.next_f32_weird(),
                    };
                    let mut geo: *mut c_void = ptr::null_mut();
                    if create_rect(fac, &rc, &mut geo) == S_OK {
                        fill_geo(rt, geo, sb, ptr::null_mut());
                        com_release(geo);
                        ops_ok += 1;
                    }
                }
                3 => {
                    let rr = D2d1RoundedRect {
                        rect: D2d1RectF {
                            left: rng.next_f32_weird(),
                            top: rng.next_f32_weird(),
                            right: rng.next_f32_weird(),
                            bottom: rng.next_f32_weird(),
                        },
                        radius_x: rng.next_f32_weird(),
                        radius_y: rng.next_f32_weird(),
                    };
                    let mut geo: *mut c_void = ptr::null_mut();
                    if create_rrect(fac, &rr, &mut geo) == S_OK {
                        draw_geo(rt, geo, sb, 1.5, ptr::null_mut());
                        com_release(geo);
                        ops_ok += 1;
                    }
                }
                4 => {
                    let el = D2d1Ellipse {
                        point: D2d1Point2F {
                            x: rng.next_f32_weird(),
                            y: rng.next_f32_weird(),
                        },
                        radius_x: rng.next_f32_weird(),
                        radius_y: rng.next_f32_weird(),
                    };
                    let mut geo: *mut c_void = ptr::null_mut();
                    if create_ellipse(fac, &el, &mut geo) == S_OK {
                        fill_geo(rt, geo, sb, ptr::null_mut());
                        com_release(geo);
                        ops_ok += 1;
                    }
                }
                5 => {
                    let extend = match rng.next_usize(3) {
                        0 => D2D1_EXTEND_MODE_CLAMP,
                        1 => D2D1_EXTEND_MODE_WRAP,
                        _ => D2D1_EXTEND_MODE_MIRROR,
                    };
                    let interp = if rng.next_usize(2) == 0 {
                        D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR
                    } else {
                        D2D1_BITMAP_INTERPOLATION_MODE_LINEAR
                    };
                    let bb_props = D2d1BitmapBrushProperties {
                        extend_mode_x: extend,
                        extend_mode_y: extend,
                        interpolation_mode: interp,
                    };
                    let brush_props = D2d1BrushProperties {
                        opacity: rng.next_f32_weird(),
                        transform: D2d1Matrix3x2F {
                            m11: 1.0,
                            m12: 0.0,
                            m21: 0.0,
                            m22: 1.0,
                            dx: rng.next_f32_weird(),
                            dy: rng.next_f32_weird(),
                        },
                    };
                    let mut bb: *mut c_void = ptr::null_mut();
                    if create_bb(rt, bmp, &bb_props, &brush_props, &mut bb) == S_OK {
                        let r = D2d1RectF {
                            left: 0.0,
                            top: 0.0,
                            right: 16.0,
                            bottom: 16.0,
                        };
                        fill_rect(rt, &r, bb);
                        com_release(bb);
                        ops_ok += 1;
                    }
                }
                _ => {
                    let rc = D2d1RectF {
                        left: rng.next_f32_weird(),
                        top: rng.next_f32_weird(),
                        right: rng.next_f32_weird(),
                        bottom: rng.next_f32_weird(),
                    };
                    push_clip(rt, &rc, D2D1_FILL_MODE_WINDING);
                    fill_rect(rt, &rc, sb);
                    if rng.next_usize(2) == 0 {
                        pop_clip(rt);
                    }
                    ops_ok += 1;
                }
            }
        }
        assert_eq!(end_draw(rt, ptr::null_mut(), ptr::null_mut()), S_OK);
        com_release(bmp);
        com_release(sb);
        com_release(rt);
        com_release(fac);
    }
    assert_eq!(ops_ok, 1_000);
}

#[test]
fn entry798_fuzz_1000_wic_decoders_transforms_streams() {
    let mut rng = XorShift64::new(0x5749_4300_0798_BEEFu64);
    let state = WicState::new();
    let mut fac: *mut c_void = ptr::null_mut();
    assert_eq!(unsafe { state.create_factory(&mut fac) }, S_OK);

    type FnCreateStream = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
    type FnStreamInitMem = unsafe extern "win64" fn(*mut c_void, *const u8, u32) -> i32;
    type FnStreamRead = unsafe extern "win64" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32;
    type FnStreamWrite = unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;
    type FnStreamSeek = unsafe extern "win64" fn(*mut c_void, i64, u32, *mut u64) -> i32;

    let mut decode_ok = 0usize;
    let mut transform_ok = 0usize;
    let mut stream_ok = 0usize;

    for i in 0..1_000 {
        match i % 3 {
            0 => {
                // Mutated image headers (PNG, BMP, GIF, TIFF, WebP, ICO, TGA, random).
                let len = 4 + rng.next_usize(256);
                let mut buf = vec![0u8; len];
                rng.fill_bytes(&mut buf);
                let magic: &[u8] = match rng.next_usize(7) {
                    0 => b"\x89PNG\r\n\x1a\n",
                    1 => b"BM",
                    2 => b"GIF89a",
                    3 => b"II\x2a\x00",
                    4 => b"RIFF\x20\x00\x00\x00WEBP",
                    5 => b"\x00\x00\x01\x00",
                    _ => b"",
                };
                let n = magic.len().min(buf.len());
                buf[..n].copy_from_slice(&magic[..n]);
                if decode_image_bytes(&buf).is_ok() {
                    decode_ok += 1;
                }
                let _ = decode_image_frames(&buf);
            }
            1 => {
                // Fuzz DecodedImage transforms (scale, clip, convert, flip_rotate, copy_pixels).
                let w = 1 + (rng.next_u32() % 16);
                let h = 1 + (rng.next_u32() % 16);
                let fmt = match rng.next_usize(4) {
                    0 => WicPixelFormat::Gray8,
                    1 => WicPixelFormat::Rgb24,
                    2 => WicPixelFormat::Rgba32,
                    _ => WicPixelFormat::Bgra32,
                };
                let bpp = fmt.bytes_per_pixel();
                let mut pixels = vec![0u8; (w as usize) * (h as usize) * bpp];
                rng.fill_bytes(&mut pixels);
                let img = DecodedImage {
                    width: w,
                    height: h,
                    format: fmt,
                    container: GUID_CONTAINER_FORMAT_PNG,
                    pixels,
                };
                let dw = 1 + (rng.next_u32() % 16);
                let dh = 1 + (rng.next_u32() % 16);
                let mode = rng.next_u32() % 5;
                if img.scale(dw, dh, mode).is_ok() {
                    transform_ok += 1;
                }
                let _ = img.flip_rotate(rng.next_u32() & 0x3F);
                let rect = WicRect {
                    x: (rng.next_u32() as i32) % 24 - 4,
                    y: (rng.next_u32() as i32) % 24 - 4,
                    width: (rng.next_u32() as i32) % 20 - 2,
                    height: (rng.next_u32() as i32) % 20 - 2,
                };
                let _ = img.clip(rect);
                let _ = img.convert(WicPixelFormat::Rgba32);
                let _ = img.flip_rotate(
                    WIC_BITMAP_TRANSFORM_ROTATE_90 | WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL,
                );
            }
            _ => unsafe {
                let create_stm: FnCreateStream = vslot(fac, 14);
                let mut stm: *mut c_void = ptr::null_mut();
                if create_stm(fac, &mut stm) == S_OK {
                    let init_mem: FnStreamInitMem = vslot(stm, 16);
                    let read_fn: FnStreamRead = vslot(stm, 3);
                    let write_fn: FnStreamWrite = vslot(stm, 4);
                    let seek_fn: FnStreamSeek = vslot(stm, 5);
                    let mut init_buf = [0u8; 32];
                    rng.fill_bytes(&mut init_buf);
                    let _ = init_mem(stm, init_buf.as_ptr(), rng.next_u32() % 33);
                    let mut pos = 0u64;
                    let _ = seek_fn(
                        stm,
                        (rng.next_u64() as i64) % 1024 - 256,
                        rng.next_u32() % 4,
                        &mut pos,
                    );
                    let mut out = [0u8; 16];
                    let mut got = 0u32;
                    let _ = read_fn(stm, out.as_mut_ptr(), 16, &mut got);
                    let mut wr = 0u32;
                    let _ = write_fn(stm, init_buf.as_ptr(), rng.next_u32() % 16, &mut wr);
                    // Re-init must fail cleanly.
                    assert_eq!(init_mem(stm, init_buf.as_ptr(), 4), WINCODEC_ERR_WRONGSTATE);
                    wic_com_release(stm);
                    stream_ok += 1;
                }
            },
        }
    }
    unsafe { wic_com_release(fac) };
    assert_eq!(state.active_object_count(), 0);
    assert!(transform_ok > 0 && stream_ok > 0);
    let _ = decode_ok;
}

#[test]
fn entry798_fuzz_1000_threading_sync_wait_tls_fls_init_once_fibers() {
    let mut rng = XorShift64::new(0x7468_7265_6164_0798u64);
    let rec = test_recorder();
    let rt = ThreadingRuntime::default();
    let mut handles: Vec<u64> = Vec::new();
    let mut tls_slots: Vec<u32> = Vec::new();
    let mut fls_slots: Vec<u32> = Vec::new();
    let mut wait_ops = 0usize;

    for i in 0..1_000 {
        match rng.next_usize(10) {
            0 => {
                let h = rt.create_event(rng.next_usize(2) == 0, rng.next_usize(2) == 0, &rec);
                if h != 0 {
                    handles.push(h);
                }
            }
            1 => {
                let init = (rng.next_u32() as i32) % 8 - 2;
                let max_c = (rng.next_u32() as i32) % 8 - 1;
                if let Ok(h) = rt.create_semaphore(init, max_c, &rec) {
                    handles.push(h);
                }
            }
            2 => {
                let name = if rng.next_usize(3) == 0 {
                    Some("m".repeat(1 + rng.next_usize(1200)))
                } else {
                    None
                };
                let (h, _) = rt.create_mutex(rng.next_usize(2) == 0, name.as_deref(), &rec);
                if h != 0 {
                    handles.push(h);
                }
                if let Some(ref n) = name {
                    if let Some(h2) = rt.open_mutex(n, &rec) {
                        handles.push(h2);
                    }
                }
            }
            3 => {
                let flags = if rng.next_usize(2) == 0 {
                    CREATE_WAITABLE_TIMER_MANUAL_RESET
                } else {
                    0
                };
                let h = rt.create_waitable_timer_ex(flags, &rec);
                if h != 0 {
                    let _ = rt.set_waitable_timer(h, -10_000, 0, &rec);
                    let _ = rt.cancel_waitable_timer(h, &rec);
                    handles.push(h);
                }
            }
            4 => {
                if !handles.is_empty() {
                    let h = handles[rng.next_usize(handles.len())];
                    let _ = rt.set_event(h, &rec);
                    let _ = rt.reset_event(h, &rec);
                    let _ = rt.release_semaphore(h, (rng.next_u32() as i32) % 4 - 1, &rec);
                    let _ = rt.release_mutex(h, &rec);
                    let st = rt.wait_for_single_object(h, 0, &rec);
                    assert!(matches!(
                        st,
                        WAIT_OBJECT_0 | WAIT_TIMEOUT | WAIT_ABANDONED | WAIT_FAILED
                    ));
                    wait_ops += 1;
                }
            }
            5 => {
                // WaitForMultipleObjects with edge lengths (0, duplicates, >64).
                let count = match rng.next_usize(4) {
                    0 => 0,
                    1 => 65,
                    _ => 1 + rng.next_usize(4),
                };
                let mut batch = Vec::with_capacity(count);
                for _ in 0..count {
                    if !handles.is_empty() && rng.next_usize(4) != 0 {
                        batch.push(handles[rng.next_usize(handles.len())]);
                    } else {
                        batch.push(rng.next_u64());
                    }
                }
                let _ = rt.wait_for_multiple_objects(&batch, rng.next_usize(2) == 0, 0, &rec);
                wait_ops += 1;
            }
            6 => {
                let slot = rt.tls_alloc(&rec);
                if slot != TLS_OUT_OF_INDEXES {
                    assert!(rt.tls_set_value(slot, rng.next_u64(), &rec));
                    let _ = rt.tls_get_value(slot, &rec);
                    tls_slots.push(slot);
                }
                if tls_slots.len() > 16 {
                    let s = tls_slots.remove(0);
                    let _ = rt.tls_free(s, &rec);
                }
            }
            7 => {
                let slot = rt.fls_alloc(None, &rec);
                if slot != TLS_OUT_OF_INDEXES {
                    assert!(rt.fls_set_value(slot, rng.next_u64(), &rec));
                    let _ = rt.fls_get_value(slot, &rec);
                    fls_slots.push(slot);
                }
                if fls_slots.len() > 16 {
                    let s = fls_slots.remove(0);
                    let _ = rt.fls_free(s, &rec);
                }
            }
            8 => {
                let addr = 0x10_0000 + ((i as u64) % 32) * 8;
                let flags = match rng.next_usize(4) {
                    0 => INIT_ONCE_CHECK_ONLY,
                    1 => INIT_ONCE_ASYNC,
                    2 => INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC,
                    _ => 0,
                };
                if let Ok(res) = rt.init_once_begin_initialize(addr, flags, &rec) {
                    if res.pending {
                        let cflags = if rng.next_usize(3) == 0 {
                            INIT_ONCE_INIT_FAILED
                        } else {
                            0
                        };
                        let ctx = (rng.next_u64() & !3) | (rng.next_u64() & 3);
                        let _ = rt.init_once_complete(addr, cflags, ctx, &rec);
                        let _ = rt.init_once_complete(addr, 0, 0x400, &rec);
                    }
                }
            }
            _ => {
                if handles.len() > 32 {
                    let h = handles.remove(rng.next_usize(handles.len()));
                    let _ = rt.close_handle(h, &rec);
                } else {
                    let srw = 0x20_0000 + ((i as u64) % 16) * 8;
                    rt.initialize_srw_lock(srw, &rec);
                    if rt.try_acquire_srw_lock_exclusive(srw, &rec) {
                        rt.release_srw_lock_exclusive(srw, &rec);
                    }
                }
            }
        }
    }
    for h in handles {
        let _ = rt.close_handle(h, &rec);
    }
    for s in tls_slots {
        let _ = rt.tls_free(s, &rec);
    }
    for s in fls_slots {
        let _ = rt.fls_free(s, &rec);
    }
    assert!(wait_ops > 0);
}

#[test]
fn entry798_fuzz_1000_runtime_paths_xmem_xasync_dispatch_tables() {
    let mut rng = XorShift64::new(0x7275_6E74_696D_0798u64);
    let rec = test_recorder();
    let mut ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).expect("ctx");
    let q = ctx.xtask_queue_create(&rec);

    let mut allocs: Vec<u64> = Vec::new();
    let mut ok_ops = 0usize;

    for i in 0..1_000 {
        match rng.next_usize(6) {
            0 => {
                // Fuzz validate_sandbox_guest_path with adversarial prefixes, slashes, control bytes.
                let prefix = match rng.next_usize(8) {
                    0 => "\\??/",
                    1 => "/??\\",
                    2 => "C:",
                    3 => "C:/",
                    4 => "\\\\server\\share\\",
                    5 => "../",
                    6 => "dir/",
                    _ => "",
                };
                let mut s = String::from(prefix);
                let extra_len = rng.next_usize(24);
                for _ in 0..extra_len {
                    let b = match rng.next_usize(10) {
                        0 => b'/',
                        1 => b'\\',
                        2 => b'.',
                        3 => b':',
                        4 => 0x7F,
                        5 => 0x00,
                        _ => b'a' + (rng.next_u32() % 26) as u8,
                    };
                    s.push(b as char);
                }
                let _ = validate_sandbox_guest_path(&s);
                ok_ops += 1;
            }
            1 => {
                let sz = 1 + (rng.next_u64() % (64 * 1024));
                let align = 1u64 << (rng.next_usize(16));
                if let Ok(addr) = ctx.xmem_alloc(sz, align, i as u64, &rec) {
                    allocs.push(addr);
                    ok_ops += 1;
                }
                if allocs.len() > 24 {
                    let a = allocs.remove(rng.next_usize(allocs.len()));
                    let _ = ctx.xmem_free(a, &rec);
                }
            }
            2 => {
                let status = ctx.xmem_query_title_memory(None, &rec).expect("query");
                assert_eq!(status.allocated_title_bytes, ctx.allocated_title_bytes());
                ok_ops += 1;
            }
            3 => {
                let payload = vec![(i & 0xFF) as u8; rng.next_usize(64)];
                if let Ok(id) = ctx.xasync_begin(q, "fuzz", payload, &rec) {
                    let _ = ctx.xtask_queue_dispatch(q, 1, &rec);
                    let _ = ctx.xasync_get_result(id, &rec);
                    ok_ops += 1;
                }
            }
            4 => {
                let f = ctx.dstorage_get_factory(&rec);
                assert_ne!(f.0, 0);
                let _ = ctx.xtask_queue_create(&rec);
                ok_ops += 1;
            }
            _ => {
                let (dll, sym, args) = match rng.next_usize(4) {
                    0 => ("kernel32.dll", "GetTickCount64", HleCallArgs::None),
                    1 => ("kernel32.dll", "QueryPerformanceCounter", HleCallArgs::None),
                    2 => (
                        "kernel32.dll",
                        "CloseHandle",
                        HleCallArgs::Handle(rng.next_u64()),
                    ),
                    _ => ("unknown.dll", "MissingExport", HleCallArgs::None),
                };
                let _ = HleDispatchTable::dispatch(&mut ctx, None, dll, sym, args, &rec);
                ok_ops += 1;
            }
        }
    }
    for a in allocs {
        let _ = ctx.xmem_free(a, &rec);
    }
    assert_eq!(ctx.allocated_title_bytes(), 0);
    assert!(ok_ops >= 900);
}
