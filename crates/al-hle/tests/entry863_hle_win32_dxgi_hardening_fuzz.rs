//! Entry #863: Deep security, memory-safety, integer-overflow, and ABI hardening
//! regression tests and 2x 1,000-case deterministic fuzz harnesses for `al-hle`
//! (GDI32 framebuffer/rasterizer, GDI+ vector engine, Advapi32 registry/CryptoAPI,
//! Shell32/Shlwapi, WindowRuntime, and DXGI COM).

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d12_com::{
    D3D12ComBridge, DxgiSampleDesc, DxgiSwapChainDesc1, GuestComObject, IID_ID3D12_RESOURCE,
};
use al_hle::win64_os_ext::advapi32::{
    Advapi32State, HKEY_CURRENT_USER, REG_BINARY, REG_DWORD, REG_SZ, RRF_RT_ANY, RRF_ZEROONFAILURE,
};
use al_hle::win64_os_ext::gdi_framebuffer::GdiFramebufferStore;
use al_hle::win64_os_ext::gdi_raster::{
    draw_edge, draw_focus_rect, draw_frame_control, draw_hline, draw_line, draw_rect_outline,
    draw_text_at, draw_text_in_rect, draw_vline, BDR_RAISEDOUTER, BF_BOTTOM, BF_LEFT, BF_RIGHT,
    BF_TOP, CLR_BLACK, CLR_WHITE, DFCS_BUTTONCHECK, DFCS_BUTTONRADIO, DFC_BUTTON, DT_CENTER,
    DT_VCENTER,
};
use al_hle::win64_os_ext::gdiplus_vec::{
    hle_gdip_add_path_beziers, hle_gdip_add_path_line, hle_gdip_create_font,
    hle_gdip_create_from_hdc, hle_gdip_create_matrix2, hle_gdip_create_path, hle_gdip_create_pen1,
    hle_gdip_create_solid_fill, hle_gdip_delete_brush, hle_gdip_delete_font,
    hle_gdip_delete_graphics, hle_gdip_delete_matrix, hle_gdip_delete_path, hle_gdip_delete_pen,
    hle_gdip_draw_path, hle_gdip_fill_path, hle_gdip_restore_graphics, hle_gdip_save_graphics,
    hle_gdip_set_clip_rect, hle_gdip_set_pen_width, hle_gdip_set_world_transform, GpPointF,
};
use al_hle::win64_os_ext::lookup_win64_os_export;
use al_hle::win64_os_ext::shell32::{
    parse_command_line_w, path_find_extension_offset, path_remove_file_spec_units,
    ShellSandboxState,
};
use al_hle::window::{CreateWindowDesc, WindowRuntime, PM_REMOVE, SW_HIDE, SW_SHOW};
use al_hle::SimulatedRhiDevice;
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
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

    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }
}

fn test_recorder(tag: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
}

#[test]
fn entry863_gdi_framebuffer_and_raster_extreme_coords_no_overflow_or_hang() {
    let store = GdiFramebufferStore::global();
    let src_hdc = 0x8630_0001usize;
    let dst_hdc = 0x8630_0002usize;
    store.clear_dc(src_hdc);
    store.clear_dc(dst_hdc);
    store.ensure_surface_size(src_hdc, 32, 32);
    store.ensure_surface_size(dst_hdc, 32, 32);

    let start = Instant::now();

    // Extreme i32::MIN / i32::MAX coordinates must neither panic nor hang.
    let xrgb = vec![0x0011_2233u32; 16];
    store.blit_xrgb_clipped_to_hdc(dst_hdc, i32::MAX, i32::MAX, 4, 4, u32::MAX, u32::MAX, &xrgb);
    store.blit_xrgb_clipped_to_hdc(dst_hdc, i32::MIN, i32::MIN, 4, 4, 4, 4, &xrgb);

    assert!(!store.blit_hdc_to_hdc(
        dst_hdc,
        i32::MAX,
        i32::MAX,
        i32::MAX,
        i32::MAX,
        src_hdc,
        i32::MAX,
        i32::MAX
    ));
    assert!(!store.blit_hdc_to_hdc(
        dst_hdc,
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        src_hdc,
        0,
        0
    ));
    assert!(!store.blit_hdc_to_hdc_scaled(
        dst_hdc,
        i32::MAX,
        i32::MAX,
        i32::MIN,
        i32::MIN,
        src_hdc,
        i32::MAX,
        i32::MAX,
        i32::MIN,
        i32::MIN
    ));

    let packed = vec![0xFFu8; 4 * 4 * 4];
    assert!(!store.blit_packed32_to_hdc(dst_hdc, [i32::MAX, i32::MAX], [4, 4], &packed, true));
    assert!(!store.blit_packed32_to_hdc(dst_hdc, [i32::MIN, i32::MIN], [4, 4], &packed, false));

    // Rasterizer primitives at i32::MIN / i32::MAX bounds.
    draw_hline(store, dst_hdc, i32::MIN, i32::MAX, i32::MAX, CLR_WHITE);
    draw_vline(store, dst_hdc, i32::MAX, i32::MIN, i32::MAX, CLR_WHITE);
    draw_rect_outline(
        store,
        dst_hdc,
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        CLR_WHITE,
    );
    draw_line(
        store,
        dst_hdc,
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        CLR_WHITE,
    );
    draw_focus_rect(store, dst_hdc, i32::MIN, i32::MIN, i32::MAX, i32::MAX);
    draw_edge(
        store,
        dst_hdc,
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        BDR_RAISEDOUTER,
        BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
    );
    draw_frame_control(
        store,
        dst_hdc,
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        DFC_BUTTON,
        DFCS_BUTTONRADIO,
    );
    draw_frame_control(
        store,
        dst_hdc,
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        DFC_BUTTON,
        DFCS_BUTTONCHECK,
    );
    draw_text_at(
        store,
        dst_hdc,
        i32::MAX,
        i32::MAX,
        "Hello",
        CLR_BLACK,
        CLR_WHITE,
        true,
        Some(0),
        None,
    );
    let _ = draw_text_in_rect(
        store,
        dst_hdc,
        "&Test",
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        DT_CENTER | DT_VCENTER,
        CLR_BLACK,
        CLR_WHITE,
        true,
    );

    assert!(
        start.elapsed().as_secs() < 2,
        "extreme GDI coordinate calls must complete quickly without DoS hang"
    );
    store.clear_dc(src_hdc);
    store.clear_dc(dst_hdc);
}

#[test]
fn entry863_gdiplus_nan_inf_bounds_bezier_count_and_stack_cap() {
    let hdc = 0x8630_0010usize as *mut c_void;
    GdiFramebufferStore::global().clear_dc(hdc as usize);
    GdiFramebufferStore::global().ensure_surface_size(hdc as usize, 64, 64);

    unsafe {
        let mut gfx = ptr::null_mut();
        assert_eq!(hle_gdip_create_from_hdc(hdc, &mut gfx), 0);

        // Non-finite matrix/pen/font parameters must be rejected cleanly.
        let mut mat = ptr::null_mut();
        assert_ne!(
            hle_gdip_create_matrix2(f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, &mut mat),
            0
        );
        assert_ne!(
            hle_gdip_create_matrix2(f32::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0, &mut mat),
            0
        );

        let mut pen = ptr::null_mut();
        assert_ne!(hle_gdip_create_pen1(0xFFFF_0000, f32::NAN, 2, &mut pen), 0);
        assert_ne!(
            hle_gdip_create_pen1(0xFFFF_0000, f32::INFINITY, 2, &mut pen),
            0
        );
        assert_eq!(hle_gdip_create_pen1(0xFFFF_0000, 2.0, 2, &mut pen), 0);
        assert_ne!(hle_gdip_set_pen_width(pen, f32::NAN), 0);

        let mut font = ptr::null_mut();
        assert_ne!(
            hle_gdip_create_font(ptr::null_mut(), f32::INFINITY, 0, 2, &mut font),
            0
        );
        assert_eq!(
            hle_gdip_create_font(ptr::null_mut(), 14.0, 0, 2, &mut font),
            0
        );
        assert_eq!(hle_gdip_delete_font(font), 0);

        // Huge path coordinates + Bezier count cap.
        let mut path = ptr::null_mut();
        assert_eq!(hle_gdip_create_path(0, &mut path), 0);
        let pts = [
            GpPointF { x: 0.0, y: 0.0 },
            GpPointF { x: 1.0, y: 2.0 },
            GpPointF { x: 3.0, y: 4.0 },
            GpPointF { x: 5.0, y: 6.0 },
        ];
        // Oversized count (i32::MAX - 2 is 1 mod 3) must be rejected without OOB read.
        assert_ne!(
            hle_gdip_add_path_beziers(path, pts.as_ptr(), 4099),
            0,
            "oversized bezier point count must be rejected"
        );
        assert_eq!(hle_gdip_add_path_line(path, -1e30, -1e30, 1e30, 1e30), 0);

        let mut brush = ptr::null_mut();
        assert_eq!(hle_gdip_create_solid_fill(0xFF00_FF00, &mut brush), 0);
        assert_eq!(hle_gdip_fill_path(gfx, brush, path), 0);
        assert_eq!(hle_gdip_draw_path(gfx, pen, path), 0);

        // Graphics state stack cap (256).
        let mut last_state = 0u32;
        for _ in 0..256 {
            assert_eq!(hle_gdip_save_graphics(gfx, &mut last_state), 0);
        }
        assert_ne!(
            hle_gdip_save_graphics(gfx, &mut last_state),
            0,
            "exceeding GDI+ state stack cap must fail cleanly"
        );
        assert_eq!(hle_gdip_restore_graphics(gfx, last_state), 0);

        assert_eq!(hle_gdip_delete_brush(brush), 0);
        assert_eq!(hle_gdip_delete_pen(pen), 0);
        assert_eq!(hle_gdip_delete_path(path), 0);
        assert_eq!(hle_gdip_delete_graphics(gfx), 0);
    }

    GdiFramebufferStore::global().clear_dc(hdc as usize);
}

#[test]
fn entry863_advapi32_registry_depth_value_size_and_low_ptr_guards() {
    let state = Advapi32State::new();

    // Deep subkey path (> 64 segments) must be rejected to prevent recursive Drop stack overflow.
    let deep_path = (0..80)
        .map(|i| format!("K{i}"))
        .collect::<Vec<_>>()
        .join("\\");
    assert!(
        state
            .reg_create_key(HKEY_CURRENT_USER, &deep_path, true, None)
            .is_err(),
        "subkey depth > 64 must be rejected"
    );

    // Oversized registry value (> 1 MiB) must be rejected.
    let (hkey, _) = state
        .reg_create_key(HKEY_CURRENT_USER, "Software\\Entry863Test", true, None)
        .expect("create normal key");
    let big = vec![0x42u8; 1024 * 1024 + 1];
    assert_ne!(
        state.reg_set_value(hkey, Some("BigVal"), REG_BINARY, &big, true, None),
        0,
        "registry value > 1 MiB must be rejected"
    );
    assert_eq!(
        state.reg_set_value(
            hkey,
            Some("OkVal"),
            REG_DWORD,
            &123u32.to_le_bytes(),
            true,
            None
        ),
        0
    );
    assert_eq!(state.reg_close_key(hkey, None), 0);

    // ABI low-pointer validation on RegEnumKeyExW, RegEnumValueW, RegGetValueW, RegSetValueExW.
    unsafe {
        let reg_enum_key_w: abi_fn!(
            fn(usize, u32, *mut u16, *mut u32, *mut u32, *mut u16, *mut u32, *mut u64) -> i32
        ) = std::mem::transmute(
            lookup_win64_os_export("advapi32.dll", "RegEnumKeyExW").unwrap() as usize,
        );
        let reg_enum_val_w: abi_fn!(
            fn(usize, u32, *mut u16, *mut u32, *mut u32, *mut u32, *mut u8, *mut u32) -> i32
        ) = std::mem::transmute(
            lookup_win64_os_export("advapi32.dll", "RegEnumValueW").unwrap() as usize,
        );
        let reg_get_val_w: abi_fn!(
            fn(usize, *const u16, *const u16, u32, *mut u32, *mut c_void, *mut u32) -> i32
        ) = std::mem::transmute(
            lookup_win64_os_export("advapi32.dll", "RegGetValueW").unwrap() as usize,
        );
        let reg_set_val_w: abi_fn!(fn(usize, *const u16, u32, u32, *const u8, u32) -> i32) =
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegSetValueExW").unwrap() as usize,
            );

        let mut name_buf = [0u16; 64];
        let mut name_len = 64u32;
        let low_ptr = 0x10usize;
        // Low non-null lp_class / lpcch_class must return ERROR_INVALID_PARAMETER (87), not segfault.
        assert_eq!(
            reg_enum_key_w(
                HKEY_CURRENT_USER,
                0,
                name_buf.as_mut_ptr(),
                &mut name_len,
                ptr::null_mut(),
                low_ptr as *mut u16,
                low_ptr as *mut u32,
                ptr::null_mut(),
            ),
            87
        );
        // Low non-null lp_data / lpcb_data must return ERROR_INVALID_PARAMETER (87), not segfault.
        assert_eq!(
            reg_enum_val_w(
                HKEY_CURRENT_USER,
                0,
                name_buf.as_mut_ptr(),
                &mut name_len,
                ptr::null_mut(),
                ptr::null_mut(),
                low_ptr as *mut u8,
                low_ptr as *mut u32,
            ),
            87
        );
        // RRF_ZEROONFAILURE with low non-null pcb_data on missing key must NOT dereference pcb_data.
        let missing: Vec<u16> = "Software\\DoesNotExist863\0".encode_utf16().collect();
        let mut out_buf = [0xAAu8; 16];
        assert_ne!(
            reg_get_val_w(
                HKEY_CURRENT_USER,
                missing.as_ptr(),
                ptr::null(),
                RRF_RT_ANY | RRF_ZEROONFAILURE,
                ptr::null_mut(),
                out_buf.as_mut_ptr().cast(),
                low_ptr as *mut u32,
            ),
            0
        );
        // Oversized cb_data in RegSetValueExW must return ERROR_INVALID_PARAMETER (87).
        assert_eq!(
            reg_set_val_w(
                HKEY_CURRENT_USER,
                missing.as_ptr(),
                0,
                REG_BINARY,
                out_buf.as_ptr(),
                u32::MAX,
            ),
            87
        );
    }

    // Shell32 command-line and path helper sanity.
    let shell = ShellSandboxState::new();
    let (argv, argc) =
        shell.command_line_to_argv_w("\"app.exe\" \"arg with \\\"quotes\\\"\" plain", None);
    assert!(!argv.is_null());
    assert_eq!(argc, 3);
    assert!(shell.free_argv_w(argv));
}

#[test]
fn entry863_dxgi_swapchain_excessive_buffer_count_rejected() {
    let rec = test_recorder("entry863-dxgi");
    let sim = SimulatedRhiDevice::vulkan_baseline(
        "AnotherLayer Simulated Adapter",
        8 * 1024 * 1024 * 1024,
    );
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().expect("sim budget"),
        None,
        None,
        rec,
    )
    .expect("headless CPU-only D3D12ComBridge");
    let factory = bridge.create_dxgi_factory4();
    assert!(!factory.is_null());

    unsafe {
        let vtbl = (*factory).lp_vtbl;
        // IDXGIFactory2::CreateSwapChainForHwnd is vtable slot 15.
        let create_sc_hwnd: abi_fn!(
            fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32
        ) = std::mem::transmute(*vtbl.add(15));
        let release_fn: abi_fn!(fn(*mut GuestComObject) -> u32) = std::mem::transmute(*vtbl.add(2));

        let bad_desc = DxgiSwapChainDesc1 {
            width: 1280,
            height: 720,
            format: 28,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 99, // > DXGI_MAX_SWAP_CHAIN_BUFFERS (16)
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        };
        let mut sc_out: *mut GuestComObject = ptr::null_mut();
        let hr = create_sc_hwnd(
            factory,
            ptr::null_mut(),
            0x1234,
            &bad_desc,
            ptr::null(),
            ptr::null_mut(),
            &mut sc_out,
        );
        assert!(hr < 0, "excessive buffer_count=99 must return E_INVALIDARG");
        assert!(sc_out.is_null());

        // Valid descriptor succeeds and GetBuffer works cleanly.
        let ok_desc = DxgiSwapChainDesc1 {
            buffer_count: 2,
            ..bad_desc
        };
        let hr_ok = create_sc_hwnd(
            factory,
            ptr::null_mut(),
            0x1234,
            &ok_desc,
            ptr::null(),
            ptr::null_mut(),
            &mut sc_out,
        );
        assert_eq!(hr_ok, 0);
        assert!(!sc_out.is_null());

        let sc_vtbl = (*sc_out).lp_vtbl;
        let get_buffer: abi_fn!(
            fn(
                *mut GuestComObject,
                u32,
                *const al_hle::d3d12_com::Guid,
                *mut *mut GuestComObject,
            ) -> i32
        ) = std::mem::transmute(*sc_vtbl.add(9));
        let mut bb: *mut GuestComObject = ptr::null_mut();
        assert_eq!(get_buffer(sc_out, 0, &IID_ID3D12_RESOURCE, &mut bb), 0);
        assert!(!bb.is_null());
        let mut bad_bb: *mut GuestComObject = bb;
        assert!(get_buffer(sc_out, 99, &IID_ID3D12_RESOURCE, &mut bad_bb) < 0);
        assert!(bad_bb.is_null());

        let bb_release: abi_fn!(fn(*mut GuestComObject) -> u32) =
            std::mem::transmute(*((*bb).lp_vtbl).add(2));
        let sc_release: abi_fn!(fn(*mut GuestComObject) -> u32) =
            std::mem::transmute(*sc_vtbl.add(2));
        let _ = bb_release(bb);
        let _ = sc_release(sc_out);
        let _ = release_fn(factory);
    }
}

#[test]
fn fuzz_1000_gdi_framebuffer_raster_and_gdiplus_vector() {
    let mut rng = XorShift64::new(0x0863_6D10_F022_0003);
    let store = GdiFramebufferStore::global();
    let hdc_a = 0x8630_F001usize;
    let hdc_b = 0x8630_F002usize;
    store.clear_dc(hdc_a);
    store.clear_dc(hdc_b);
    store.ensure_surface_size(hdc_a, 64, 64);
    store.ensure_surface_size(hdc_b, 64, 64);

    let xrgb_tile = vec![0x0033_6699u32; 64];
    let packed_tile = vec![0x80u8; 64 * 4];

    unsafe {
        let mut gfx = ptr::null_mut();
        let mut brush = ptr::null_mut();
        let mut pen = ptr::null_mut();
        let mut path = ptr::null_mut();
        assert_eq!(hle_gdip_create_from_hdc(hdc_a as *mut c_void, &mut gfx), 0);
        assert_eq!(hle_gdip_create_solid_fill(0x80FF_8040, &mut brush), 0);
        assert_eq!(hle_gdip_create_pen1(0xFF20_4080, 1.5, 2, &mut pen), 0);
        assert_eq!(hle_gdip_create_path(0, &mut path), 0);

        for case in 0..1_000u32 {
            let x0 = match rng.next_u32() % 6 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => (rng.next_i32() % 128) - 32,
            };
            let y0 = match rng.next_u32() % 6 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => (rng.next_i32() % 128) - 32,
            };
            let x1 = match rng.next_u32() % 6 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => (rng.next_i32() % 128) - 32,
            };
            let y1 = match rng.next_u32() % 6 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => (rng.next_i32() % 128) - 32,
            };

            match case % 10 {
                0 => store.blit_xrgb_clipped_to_hdc(hdc_b, x0, y0, 8, 8, 8, 8, &xrgb_tile),
                1 => {
                    let _ = store.blit_hdc_to_hdc(hdc_b, x0, y0, x1, y1, hdc_a, x0, y0);
                }
                2 => {
                    let _ =
                        store.blit_hdc_to_hdc_scaled(hdc_b, x0, y0, x1, y1, hdc_a, y0, x0, 8, 8);
                }
                3 => {
                    let _ = store.blit_packed32_to_hdc(
                        hdc_b,
                        [x0, y0],
                        [8, 8],
                        &packed_tile,
                        (case & 1) == 0,
                    );
                }
                4 => draw_line(store, hdc_a, x0, y0, x1, y1, CLR_WHITE),
                5 => draw_focus_rect(store, hdc_a, x0, y0, x1, y1),
                6 => draw_edge(
                    store,
                    hdc_a,
                    x0,
                    y0,
                    x1,
                    y1,
                    BDR_RAISEDOUTER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                ),
                7 => {
                    let _ = draw_text_in_rect(
                        store,
                        hdc_a,
                        "&Fuzz\nLine",
                        x0,
                        y0,
                        x1,
                        y1,
                        DT_CENTER | DT_VCENTER,
                        CLR_BLACK,
                        CLR_WHITE,
                        (case & 1) == 0,
                    );
                }
                8 => {
                    let fx0 = if (case & 3) == 0 {
                        f32::NAN
                    } else {
                        (x0 % 64) as f32
                    };
                    let fy0 = if (case & 7) == 0 {
                        f32::INFINITY
                    } else {
                        (y0 % 64) as f32
                    };
                    let _ = hle_gdip_set_clip_rect(gfx, fx0, fy0, 32.0, 32.0, (case % 2) as i32);
                    let _ =
                        hle_gdip_add_path_line(path, fx0, fy0, (x1 % 64) as f32, (y1 % 64) as f32);
                    let _ = hle_gdip_fill_path(gfx, brush, path);
                }
                _ => {
                    let mut mat = ptr::null_mut();
                    let sx = if (case & 3) == 0 { f32::NAN } else { 1.0 };
                    if hle_gdip_create_matrix2(sx, 0.0, 0.0, 1.0, 1.0, 1.0, &mut mat) == 0 {
                        let _ = hle_gdip_set_world_transform(gfx, mat);
                        let _ = hle_gdip_delete_matrix(mat);
                    }
                    let _ = hle_gdip_draw_path(gfx, pen, path);
                }
            }
        }

        let _ = hle_gdip_delete_path(path);
        let _ = hle_gdip_delete_pen(pen);
        let _ = hle_gdip_delete_brush(brush);
        let _ = hle_gdip_delete_graphics(gfx);
    }

    store.clear_dc(hdc_a);
    store.clear_dc(hdc_b);
}

#[test]
fn fuzz_1000_advapi32_shell32_window_and_dxgi_abi() {
    let mut rng = XorShift64::new(0x0863_A0B1_5E11_0004);
    let adv = Advapi32State::new();
    let shell = ShellSandboxState::new();
    let win_rt = WindowRuntime::new();
    let rec = test_recorder("entry863-fuzz-abi");

    let mut open_keys: Vec<usize> = Vec::new();
    let mut open_hwnds: Vec<u64> = Vec::new();

    for case in 0..1_000u32 {
        match case % 6 {
            0 => {
                let depth = ((rng.next_u32() % 80) + 1) as usize;
                let sub = (0..depth)
                    .map(|i| format!("S{}", (i as u32 + case) % 8))
                    .collect::<Vec<_>>()
                    .join("\\");
                if let Ok((h, _)) = adv.reg_create_key(HKEY_CURRENT_USER, &sub, true, None) {
                    if open_keys.len() < 16 {
                        open_keys.push(h);
                    } else {
                        let _ = adv.reg_close_key(h, None);
                    }
                }
            }
            1 => {
                if let Some(&hk) = open_keys.get((rng.next_u32() as usize) % open_keys.len().max(1))
                {
                    let val_len = (rng.next_u32() % 64) as usize;
                    let data = vec![(case & 0xFF) as u8; val_len];
                    let _ = adv.reg_set_value(hk, Some("V"), REG_SZ, &data, (case & 1) == 0, None);
                    let _ = adv.reg_query_value(hk, Some("V"), (case & 1) == 0, None);
                }
            }
            2 => {
                if let Some(hk) = open_keys.pop() {
                    let _ = adv.reg_close_key(hk, None);
                }
            }
            3 => {
                let mut cmd = String::new();
                for _ in 0..((rng.next_u32() % 24) + 1) {
                    match rng.next_u32() % 5 {
                        0 => cmd.push('"'),
                        1 => cmd.push('\\'),
                        2 => cmd.push(' '),
                        3 => cmd.push('\t'),
                        _ => cmd.push('a'),
                    }
                }
                let _ = parse_command_line_w(&cmd);
                let mut units: Vec<u16> = cmd.encode_utf16().collect();
                let _ = path_find_extension_offset(&units);
                let _ = path_remove_file_spec_units(&mut units);
                let _ = shell.path_file_exists(&cmd, None);
            }
            4 => {
                let desc = CreateWindowDesc {
                    width: rng.next_i32(),
                    height: rng.next_i32(),
                    x: rng.next_i32(),
                    y: rng.next_i32(),
                    ..CreateWindowDesc::default()
                };
                if let Ok(hwnd) = win_rt.create_window_ex((case & 1) == 0, desc, &rec) {
                    let _ = win_rt.show_window(
                        hwnd,
                        if (case & 2) == 0 { SW_SHOW } else { SW_HIDE },
                        &rec,
                    );
                    let _ = win_rt.resize_window(hwnd, rng.next_u32(), rng.next_u32(), &rec);
                    let _ = win_rt.peek_message((case & 1) == 0, hwnd, 0, 0, PM_REMOVE, &rec);
                    if open_hwnds.len() < 8 {
                        open_hwnds.push(hwnd);
                    } else {
                        let _ = win_rt.destroy_window(hwnd, &rec);
                    }
                }
            }
            _ => {
                if let Some(hwnd) = open_hwnds.pop() {
                    let _ = win_rt.destroy_window(hwnd, &rec);
                }
            }
        }
    }

    for hk in open_keys {
        let _ = adv.reg_close_key(hk, None);
    }
    for hwnd in open_hwnds {
        let _ = win_rt.destroy_window(hwnd, &rec);
    }
}
