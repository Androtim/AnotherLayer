//! Focused tests for Linux Win64 `HWND` -> WSI swapchain & `WM_SIZE`/`WM_CLOSE`/`WM_QUIT` propagation.
use super::*;
use al_hle::{
    DxgiSwapChainDesc1, GuestComObject, IID_ID3D12_RESOURCE, IID_IDXGI_FACTORY4,
    IID_IDXGI_SWAP_CHAIN3,
};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering as AtomicOrdering};

static TEST_WM_DESTROY_SEEN: AtomicBool = AtomicBool::new(false);
static TEST_WM_SIZE_COUNT: AtomicU32 = AtomicU32::new(0);
static TEST_LAST_WM_SIZE_WPARAM: AtomicU64 = AtomicU64::new(0);
static TEST_LAST_WM_SIZE_LPARAM: AtomicU64 = AtomicU64::new(0);

unsafe extern "win64" fn test_gui_wndproc(hwnd: u64, msg: u32, wparam: u64, lparam: i64) -> isize {
    const WM_SIZE_MSG: u32 = 0x0005;
    match msg {
        WM_SIZE_MSG => {
            TEST_WM_SIZE_COUNT.fetch_add(1, AtomicOrdering::Relaxed);
            TEST_LAST_WM_SIZE_WPARAM.store(wparam, AtomicOrdering::Relaxed);
            TEST_LAST_WM_SIZE_LPARAM.store(lparam as u64, AtomicOrdering::Relaxed);
            0
        }
        WM_DESTROY => {
            TEST_WM_DESTROY_SEEN.store(true, AtomicOrdering::Relaxed);
            hle_post_quit_message(42);
            0
        }
        _ => hle_def_window_proc_w(hwnd as usize as *mut c_void, msg, wparam, lparam),
    }
}

fn make_live_wsi_env() -> (Arc<LinuxExecEnv>, ExecutableThunkArena) {
    let (mut env, arena) = tests::xinput_catalog_fixture(AudioInputComBridge::new);
    if let Ok(vk_dev) = al_rhi::VulkanDevice::new_best_hardware_wsi(Some(&env.recorder)) {
        let caps = vk_dev.capabilities().clone();
        if let Ok(budget) = vk_dev.query_memory_budget() {
            if let Ok(d3d12_com) = D3D12ComBridge::new(
                caps,
                budget,
                Some(vk_dev),
                Some(Arc::clone(&env.threading)),
                env.recorder.clone(),
            ) {
                if let Some(env_mut) = Arc::get_mut(&mut env) {
                    env_mut.d3d12_com = d3d12_com;
                    env_mut.live_gpu = true;
                }
            }
        }
    }
    (env, arena)
}

unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, idx: usize) -> T {
    let vtbl = (*obj).lp_vtbl;
    let slot_ptr = vtbl.add(idx);
    std::mem::transmute_copy(&*slot_ptr)
}

#[test]
fn linux_create_window_dxgi_swapchain_resize_minimize_and_wm_quit_lifecycle() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    TEST_WM_DESTROY_SEEN.store(false, AtomicOrdering::Relaxed);
    TEST_WM_SIZE_COUNT.store(0, AtomicOrdering::Relaxed);
    TEST_LAST_WM_SIZE_WPARAM.store(0, AtomicOrdering::Relaxed);
    TEST_LAST_WM_SIZE_LPARAM.store(0, AtomicOrdering::Relaxed);

    let (env, _arena) = make_live_wsi_env();
    *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
    let _active = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    let _thread = GuestThreadGuard::enter(&env.input_runtime, true);
    POSTED_QUIT.with(|c| c.set(None));

    let class_w = to_wide_z("Entry174WsiTestClass");
    let title_w = to_wide_z("Entry174WsiWindow");
    let atom = unsafe {
        register_class_common(
            &env,
            "Entry174WsiTestClass".to_owned(),
            test_gui_wndproc as *const () as usize,
        )
    };
    assert_ne!(atom, 0);

    let hwnd_ptr = unsafe {
        hle_create_window_ex_w(
            0,
            class_w.as_ptr(),
            title_w.as_ptr(),
            0x10CF_0000,
            0,
            0,
            320,
            180,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert!(!hwnd_ptr.is_null());
    let hwnd = hwnd_ptr as usize as u64;
    // Keep the Vulkan swapchain on the deterministic headless virtual-HWND bridge so
    // live desktop compositors (Wayland tiling WMs or async X11 ConfigureNotify) cannot
    // interfere during `cargo test --workspace`.
    al_rhi::register_linux_virtual_hwnd(hwnd, "Entry174WsiWindow", 320, 180, false);
    assert_eq!(
        al_rhi::query_external_hwnd_client_extent(hwnd),
        Some((320, 180))
    );

    // Attach DXGI swapchain to the Linux virtual HWND.
    let factory = env.d3d12_com.create_dxgi_factory4();
    let dev = env.d3d12_com.create_d3d12_device();
    let mut sc_ptr: *mut GuestComObject = ptr::null_mut();
    let sc_desc = DxgiSwapChainDesc1 {
        width: 0,
        height: 0,
        format: 28,
        stereo: 0,
        sample_desc: al_hle::DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: 2,
        scaling: 0,
        swap_effect: 4,
        alpha_mode: 0,
        flags: 0,
    };

    unsafe {
        type FnCreateScForHwnd = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnGetBuf = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const al_hle::Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnPresent = unsafe extern "win64" fn(*mut GuestComObject, u32, u32) -> i32;
        type FnResize =
            unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        type FnQueryInterface = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const al_hle::Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        let mut factory4: *mut GuestComObject = ptr::null_mut();
        let f_qi: FnQueryInterface = vslot(factory, 0);
        assert_eq!(f_qi(factory, &IID_IDXGI_FACTORY4, &mut factory4), 0);
        let f_create_sc: FnCreateScForHwnd = vslot(factory4, 15);
        assert_eq!(
            f_create_sc(
                factory4,
                dev,
                hwnd,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc_ptr,
            ),
            0
        );
        assert!(!sc_ptr.is_null());

        let mut sc3: *mut GuestComObject = ptr::null_mut();
        let sc_qi: FnQueryInterface = vslot(sc_ptr, 0);
        assert_eq!(sc_qi(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3), 0);

        let f_get_buf: FnGetBuf = vslot(sc3, 9);
        let mut bb0: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_get_buf(sc3, 0, &IID_ID3D12_RESOURCE, &mut bb0), 0);
        assert!(!bb0.is_null());
        let f_rel_bb: FnRelease = vslot(bb0, 2);
        let _ = f_rel_bb(bb0);

        let f_present: FnPresent = vslot(sc3, 8);
        assert_eq!(f_present(sc3, 0, 0), 0);

        // Minimize (0x0) via ShowWindow + ResizeBuffers(0, 0, 0) -> survives cleanly and presents.
        let _ = hle_show_window(hwnd_ptr, 6); // SW_MINIMIZE
        let f_resize: FnResize = vslot(sc3, 13);
        assert_eq!(f_resize(sc3, 0, 0, 0, 0, 0), 0);
        assert_eq!(f_present(sc3, 0, 0), 0);

        // Restore + explicit resize to 400x225.
        let _ = hle_show_window(hwnd_ptr, 9); // SW_RESTORE
        assert_eq!(f_resize(sc3, 2, 400, 225, 0, 0), 0);
        assert_eq!(f_present(sc3, 0, 0), 0);

        // Simulate host WSI resize -> PeekMessageW -> DispatchMessageW -> WM_SIZE.
        env.windows
            .resize_window(hwnd, 512, 288, &env.recorder)
            .expect("resize_window");
        let mut msg = Win64Msg {
            hwnd: 0,
            message: 0,
            _pad0: 0,
            w_param: 0,
            l_param: 0,
            time: 0,
            pt_x: 0,
            pt_y: 0,
            _pad1: 0,
        };
        let mut saw_size_512 = false;
        while hle_peek_message_w(&raw mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            let _ = hle_dispatch_message_w(&raw const msg);
            if msg.message == 0x0005 && msg.l_param == ((288i64 << 16) | 512) {
                saw_size_512 = true;
            }
        }
        assert!(
            saw_size_512,
            "WM_SIZE 512x288 must reach guest message queue"
        );
        assert!(TEST_WM_SIZE_COUNT.load(AtomicOrdering::Relaxed) >= 1);
        assert_eq!(
            TEST_LAST_WM_SIZE_LPARAM.load(AtomicOrdering::Relaxed),
            ((288u64 << 16) | 512)
        );

        // Simulate host window close -> WM_CLOSE -> DefWindowProcW -> WM_DESTROY -> PostQuitMessage(42) -> WM_QUIT.
        al_rhi::post_close_to_linux_virtual_hwnd(hwnd);
        let mut saw_quit = false;
        for _ in 0..16 {
            if hle_peek_message_w(&raw mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) == 0 {
                break;
            }
            if msg.message == WM_QUIT {
                assert_eq!(msg.w_param, 42);
                saw_quit = true;
                break;
            }
            let _ = hle_dispatch_message_w(&raw const msg);
        }
        assert!(TEST_WM_DESTROY_SEEN.load(AtomicOrdering::Relaxed));
        assert!(
            saw_quit,
            "WM_CLOSE -> DefWindowProcW -> PostQuitMessage must yield WM_QUIT"
        );

        let f_rel: FnRelease = vslot(sc3, 2);
        let _ = f_rel(sc3);
        let _ = f_rel(sc_ptr);
        let _ = f_rel(factory4);
        let _ = f_rel(factory);
        let _ = f_rel(dev);
    }

    assert_eq!(env.d3d12_com.leaked_com_object_count(), 0);
    assert_eq!(al_rhi::query_external_hwnd_client_extent(hwnd), None);
}

#[test]
fn linux_set_window_pos_and_move_window_propagate_to_swapchain() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (env, _arena) = make_live_wsi_env();
    *ACTIVE_ENV.lock().unwrap() = Some(Arc::clone(&env));
    let _active = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    let _thread = GuestThreadGuard::enter(&env.input_runtime, true);

    let class_w = to_wide_z("Entry181SetWindowPosClass");
    let title_w = to_wide_z("Entry181SetWindowPosWindow");
    let atom = unsafe {
        register_class_common(
            &env,
            "Entry181SetWindowPosClass".to_owned(),
            test_gui_wndproc as *const () as usize,
        )
    };
    assert_ne!(atom, 0);

    let hwnd_ptr = unsafe {
        hle_create_window_ex_w(
            0,
            class_w.as_ptr(),
            title_w.as_ptr(),
            0x10CF_0000,
            0,
            0,
            320,
            180,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert!(!hwnd_ptr.is_null());
    let hwnd = hwnd_ptr as usize as u64;
    // Keep the Vulkan swapchain on the deterministic headless virtual-HWND bridge so
    // live desktop compositors (Wayland tiling WMs or async X11 ConfigureNotify) cannot
    // override exact extent assertions during `cargo test --workspace`.
    al_rhi::register_linux_virtual_hwnd(hwnd, "Entry181SetWindowPosWindow", 320, 180, false);

    let factory = env.d3d12_com.create_dxgi_factory4();
    let dev = env.d3d12_com.create_d3d12_device();
    let sc_desc = DxgiSwapChainDesc1 {
        width: 0,
        height: 0,
        format: 28,
        stereo: 0,
        sample_desc: al_hle::DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: 2,
        scaling: 0,
        swap_effect: 4,
        alpha_mode: 0,
        flags: 0,
    };

    unsafe {
        type FnCreateScForHwnd = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnPresent = unsafe extern "win64" fn(*mut GuestComObject, u32, u32) -> i32;
        type FnRelease = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        type FnQueryInterface = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const al_hle::Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        let mut factory4: *mut GuestComObject = ptr::null_mut();
        let f_qi: FnQueryInterface = vslot(factory, 0);
        assert_eq!(f_qi(factory, &IID_IDXGI_FACTORY4, &mut factory4), 0);
        let f_create_sc: FnCreateScForHwnd = vslot(factory4, 15);

        let mut sc_ptr1: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_sc(
                factory4,
                dev,
                hwnd,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc_ptr1,
            ),
            0
        );
        let mut sc1: *mut GuestComObject = ptr::null_mut();
        let sc1_qi: FnQueryInterface = vslot(sc_ptr1, 0);
        assert_eq!(sc1_qi(sc_ptr1, &IID_IDXGI_SWAP_CHAIN3, &mut sc1), 0);
        let f_present1: FnPresent = vslot(sc1, 8);
        assert_eq!(f_present1(sc1, 0, 0), 0);
        if env.live_gpu {
            let m = env.d3d12_com.last_swapchain_metrics().expect("sc1 metrics");
            assert_eq!((m.width, m.height), (320, 180));
        }

        // SWP_NOSIZE (0x0001) must leave both the virtual HWND extent and swapchain unchanged.
        assert_eq!(
            hle_set_window_pos(hwnd_ptr, ptr::null_mut(), 12, 24, 480, 270, 0x0001),
            1
        );
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(hwnd),
            Some((320, 180))
        );
        assert_eq!(f_present1(sc1, 0, 0), 0);
        if env.live_gpu {
            let m = env
                .d3d12_com
                .last_swapchain_metrics()
                .expect("nosize metrics");
            assert_eq!((m.width, m.height), (320, 180));
        }

        // SetWindowPos without SWP_NOSIZE propagates to the live swapchain on next present.
        assert_eq!(
            hle_set_window_pos(hwnd_ptr, ptr::null_mut(), 12, 24, 480, 270, 0),
            1
        );
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(hwnd),
            Some((480, 270))
        );
        assert_eq!(f_present1(sc1, 0, 0), 0);
        if env.live_gpu {
            let m = env
                .d3d12_com
                .last_swapchain_metrics()
                .expect("resize metrics");
            assert_eq!((m.width, m.height), (480, 270));
        }

        // MoveWindow with valid non-zero dimensions propagates too; 0x0 is ignored.
        assert_eq!(hle_move_window(hwnd_ptr, 0, 0, 512, 288, 1), 1);
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(hwnd),
            Some((512, 288))
        );
        assert_eq!(f_present1(sc1, 0, 0), 0);
        if env.live_gpu {
            let m = env
                .d3d12_com
                .last_swapchain_metrics()
                .expect("move metrics");
            assert_eq!((m.width, m.height), (512, 288));
        }
        assert_eq!(hle_move_window(hwnd_ptr, 0, 0, 0, 0, 1), 1);
        assert_eq!(
            al_rhi::query_external_hwnd_client_extent(hwnd),
            Some((512, 288))
        );

        // Replacing the swapchain transfers bridge ownership: old sc1 cannot consume a new resize.
        let mut sc_ptr2: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_sc(
                factory4,
                dev,
                hwnd,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc_ptr2,
            ),
            0
        );
        let mut sc2: *mut GuestComObject = ptr::null_mut();
        let sc2_qi: FnQueryInterface = vslot(sc_ptr2, 0);
        assert_eq!(sc2_qi(sc_ptr2, &IID_IDXGI_SWAP_CHAIN3, &mut sc2), 0);
        let f_present2: FnPresent = vslot(sc2, 8);
        assert_eq!(f_present2(sc2, 0, 0), 0);

        assert_eq!(
            hle_set_window_pos(hwnd_ptr, ptr::null_mut(), 0, 0, 640, 360, 0),
            1
        );
        assert_eq!(f_present1(sc1, 0, 0), 0);
        if env.live_gpu {
            let m_old = env
                .d3d12_com
                .last_swapchain_metrics()
                .expect("old sc1 metrics");
            assert_eq!((m_old.width, m_old.height), (512, 288));
        }
        assert_eq!(f_present2(sc2, 0, 0), 0);
        if env.live_gpu {
            let m_cur = env
                .d3d12_com
                .last_swapchain_metrics()
                .expect("cur sc2 metrics");
            assert_eq!((m_cur.width, m_cur.height), (640, 360));
        }

        let f_rel: FnRelease = vslot(sc2, 2);
        let _ = f_rel(sc2);
        let _ = f_rel(sc_ptr2);
        let _ = f_rel(sc1);
        let _ = f_rel(sc_ptr1);
        let _ = f_rel(factory4);
        let _ = f_rel(factory);
        let _ = f_rel(dev);
        assert_ne!(hle_destroy_window(hwnd_ptr), 0);
    }

    assert_eq!(env.d3d12_com.leaked_com_object_count(), 0);
    assert_eq!(al_rhi::query_external_hwnd_client_extent(hwnd), None);
}
