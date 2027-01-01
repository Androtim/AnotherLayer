//! Entry #920: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-rhi` allocator/DMA guards, DXR SBT & RT shader-group bounds, WSI resize &
//! X11/XCB pointer translation bounds, and Vulkan streaming config/budget guards.

use al_core::{ErrorKind, TelemetryMemoryClass};
use al_rhi::allocator::{
    AllocatorConfig, DmaBufferHandle, GpuResourceAllocator, PlacedResourceHandle, SmallTexSlabSize,
    SmallTexturePool, SMALL_TEX_BLOCK_BYTES, SMALL_TEX_MAX_BYTES,
};
use al_rhi::d3d12_vk_exec::{
    align_up_u64, build_rt_shader_group_descs, d3d12_rt_as_build_flags_to_vk, map_sbt_region_to_vk,
    map_sbt_region_to_vk_aligned, pack_sbt_buffer, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, SbtAlignment, SbtRecord, SbtRegionLayout,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION, D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE, D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_BUILD,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
};
use al_rhi::swapchain::{SwapchainBridge, SwapchainCapabilities, SwapchainConfig, SwapchainState};
use al_rhi::vulkan_streaming::{
    compute_adaptive_reuse_cap_bytes, VulkanStreamingConfig, MAX_READBACK_CAP_BYTES,
    MAX_SMALL_TEX_SLAB_BYTES, MAX_STREAMING_RING_BYTES,
};
use al_rhi::wsi::{
    run_resize_smoke, SurfacePresentStatus, VendorDriverProfile, WsiPlatform, WsiResizeAction,
    WsiSurfaceController,
};
use al_rhi::wsi_presenter::{MouseState, MAX_PENDING_MOUSE_EVENTS};
use al_rhi::x11_pointer::{
    decode_xcb_pointer_event, translate_xcb_button_event, translate_xcb_crossing_event,
    translate_xcb_motion_event, translate_xcb_pointer_event, translate_xcb_typed_pointer_event,
    xcb_button_press_event_t, xcb_enter_notify_event_t, xcb_motion_notify_event_t,
    XCB_BUTTON_INDEX_1, XCB_BUTTON_INDEX_4, XCB_BUTTON_INDEX_5, XCB_BUTTON_INDEX_6,
    XCB_BUTTON_INDEX_7, XCB_BUTTON_PRESS, XCB_BUTTON_RELEASE, XCB_ENTER_NOTIFY, XCB_LEAVE_NOTIFY,
    XCB_MOTION_NOTIFY, XCB_SEND_EVENT_BIT,
};
use al_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, BudgetActuators, MemoryBudgetSnapshot,
    PressureLevel,
};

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

#[test]
fn allocator_bounds_double_free_stale_dma_and_ceiling_clamp() {
    run_on_1mib_stack("entry920-rhi-alloc", || {
        // 1. SmallTexturePool rejects zero, > 64 KiB, unknown id, and double-free.
        let mut pool = SmallTexturePool::new(SmallTexSlabSize::Slab64KiB, true);
        assert!(pool.alloc(0, None).is_err());
        assert!(pool.alloc(SMALL_TEX_MAX_BYTES + 1, None).is_err());
        assert!(pool.alloc(u64::MAX, None).is_err());
        assert!(pool.free(0, None).is_err());
        assert!(pool.free(999, None).is_err());
        let h = pool.alloc(4096, None).expect("4 KiB alloc");
        pool.free(h.id, None).expect("first free");
        assert!(pool.free(h.id, None).is_err(), "double-free must fail");
        assert_eq!(pool.active_slab_count(), 0);
        assert_eq!(pool.committed_slab_bytes(), 0);

        // 2. GpuResourceAllocator rejects invalid alignment, size overflow, and stale/forged handles.
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            reuse_cache_ceiling_bytes: u64::MAX - 1,
            per_frame_readback_cap_bytes: 256 * 1024,
            ..AllocatorConfig::default()
        });
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, 0, 64 * 1024, None)
            .is_err());
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, 4096, 0, None)
            .is_err());
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, 4096, 48 * 1024, None)
            .is_err());
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, u64::MAX, 64 * 1024, None)
            .is_err());
        assert!(alloc
            .alloc_placed(
                TelemetryMemoryClass::DeviceLocal,
                (1u64 << 63) + 1,
                64 * 1024,
                None
            )
            .is_err());
        assert!(alloc
            .alloc_placed(TelemetryMemoryClass::Upload, 4096, 64 * 1024, None)
            .is_err());
        assert!(alloc.alloc_upload_buffer(0, None).is_err());
        assert!(alloc.alloc_readback_buffer(0, None).is_err());

        // Adaptive update must never exceed reuse_cache_ceiling_bytes even near u64::MAX.
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let healthy = MemoryBudgetSnapshot {
            used_bytes: 1024 * 1024 * 1024,
            budget_bytes: 8 * 1024 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 1,
        };
        alloc
            .update_adaptive_budget(&mut ctrl, &healthy, None)
            .expect("healthy budget");
        assert!(alloc.effective_reuse_cap_bytes() < u64::MAX);

        // Stale/freed/forged handles must be rejected by submit_dma_upload & submit_readback.
        let gpu = alloc
            .alloc_placed(TelemetryMemoryClass::DeviceLocal, 65_536, 65_536, None)
            .unwrap();
        let up = alloc.alloc_upload_buffer(65_536, None).unwrap();
        let rb = alloc.alloc_readback_buffer(65_536, None).unwrap();

        let forged_dma = DmaBufferHandle {
            id: 99_999,
            memory_class: TelemetryMemoryClass::Upload,
            size_bytes: 65_536,
        };
        let forged_placed = PlacedResourceHandle {
            id: 99_998,
            memory_class: TelemetryMemoryClass::DeviceLocal,
            requested_bytes: 65_536,
            size_bucket: 65_536,
            alignment: 65_536,
            reused: false,
        };
        assert!(alloc
            .submit_dma_upload(&forged_dma, &gpu, 4096, None)
            .is_err());
        assert!(alloc
            .submit_dma_upload(&up, &forged_placed, 4096, None)
            .is_err());
        assert!(alloc
            .submit_readback(&forged_placed, &rb, 4096, None)
            .is_err());

        // Free upload and release placed resource; subsequent DMA must be rejected.
        alloc.free_dma_buffer(up.id, None).unwrap();
        assert!(alloc.free_dma_buffer(up.id, None).is_err());
        assert!(alloc.submit_dma_upload(&up, &gpu, 4096, None).is_err());

        alloc.release_placed(gpu.id, 1, None).unwrap();
        assert!(alloc.release_placed(gpu.id, 1, None).is_err());
        assert!(alloc.submit_readback(&gpu, &rb, 4096, None).is_err());
    });
}

#[test]
fn dxr_sbt_overflow_alignment_and_shader_group_bounds() {
    run_on_1mib_stack("entry920-rhi-dxr-sbt", || {
        // 1. align_up_u64 saturates cleanly near u64::MAX without panicking.
        assert_eq!(align_up_u64(u64::MAX - 3, 256), u64::MAX);
        assert_eq!(align_up_u64(123, 0), 123);

        // 2. SbtRegionLayout::to_vk_region and map_sbt_region_to_vk return zeroed region on u64 overflow.
        let layout = SbtRegionLayout {
            offset: 0x40,
            stride: 64,
            size: 64,
            count: 1,
        };
        assert_eq!(layout.to_vk_region(u64::MAX - 0x20).device_address, 0);
        assert_eq!(layout.to_vk_region(u64::MAX - 0x50).device_address, 0);

        let ov_rg = map_sbt_region_to_vk(u64::MAX - 15, 0, 64, 64, 32, true);
        assert_eq!(ov_rg.device_address, 0);
        let ov_ms = map_sbt_region_to_vk(u64::MAX - 31, 64, 64, 64, 32, false);
        assert_eq!(ov_ms.device_address, 0);

        // 3. map_sbt_region_to_vk_aligned rejects address+size overflow, misalignment, and small stride.
        let align = SbtAlignment::from_adapter_props(32, 32, 64);
        assert_eq!(
            map_sbt_region_to_vk_aligned(!63u64, 0, 128, 64, align, true)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            map_sbt_region_to_vk_aligned(!63u64, 0, 128, 64, align, false)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            map_sbt_region_to_vk_aligned(0x1000_0020, 0, 64, 64, align, false)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );

        // 4. pack_sbt_buffer rejects extreme alignments that would exceed MAX_SBT_BUFFER_BYTES.
        let h = [0xAAu8; 32];
        let huge_align = SbtAlignment::from_adapter_props(32, 32, u32::MAX);
        assert!(pack_sbt_buffer(
            huge_align,
            SbtRecord::handle_only(&h),
            &[SbtRecord::handle_only(&h)],
            &[],
            &[]
        )
        .is_err());

        // 5. build_rt_shader_group_descs rejects empty export names and duplicate exports.
        let mk_shader = |name: &str, stage: D3d12ExecRtShaderStage| D3d12ExecRtShaderSpec {
            export_name: name.to_owned(),
            stage,
            spirv: Vec::new(),
            bindings: Vec::new(),
        };
        let empty_name = D3d12ExecRtPsoSpec {
            id: 1,
            shaders: vec![mk_shader("   ", D3d12ExecRtShaderStage::RayGeneration)],
            hit_groups: vec![],
            max_recursion_depth: 1,
        };
        assert!(build_rt_shader_group_descs(&empty_name).is_err());

        let dup_name = D3d12ExecRtPsoSpec {
            id: 2,
            shaders: vec![
                mk_shader("rg", D3d12ExecRtShaderStage::RayGeneration),
                mk_shader("rg", D3d12ExecRtShaderStage::Miss),
            ],
            hit_groups: vec![],
            max_recursion_depth: 1,
        };
        assert!(build_rt_shader_group_descs(&dup_name).is_err());

        let bad_hg_type = D3d12ExecRtPsoSpec {
            id: 3,
            shaders: vec![mk_shader("rg", D3d12ExecRtShaderStage::RayGeneration)],
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "bad".to_owned(),
                group_type: 99,
                closest_hit_export: None,
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        assert!(build_rt_shader_group_descs(&bad_hg_type).is_err());

        // Build flag translation handles every combination without panicking.
        let all_flags = D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE
            | D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION
            | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE
            | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_BUILD
            | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE;
        let (vk_flags, vk_mode) = d3d12_rt_as_build_flags_to_vk(all_flags);
        assert_ne!(vk_flags, 0);
        assert_eq!(vk_mode, 1);
    });
}

#[test]
fn wsi_pointer_and_streaming_config_bounds() {
    run_on_1mib_stack("entry920-rhi-wsi-stream", || {
        // 1. WsiSurfaceController rejects scale_milli == 0 and clamps extreme Wayland scale.
        let profile = VendorDriverProfile::from_adapter(0x10DE, "NVIDIA Test");
        assert!(
            WsiSurfaceController::new(WsiPlatform::LinuxWayland, profile, 1920, 1080, 0).is_err()
        );
        let extreme = WsiSurfaceController::new(
            WsiPlatform::LinuxWayland,
            profile,
            u32::MAX,
            u32::MAX,
            u32::MAX,
        )
        .unwrap();
        assert_eq!(extreme.physical_pixel_extent(), (u32::MAX, u32::MAX));

        // run_resize_smoke works with normal and high fractional scales.
        let smoke = run_resize_smoke(WsiPlatform::LinuxWayland, profile, 2000, None).unwrap();
        assert!(smoke.passed());

        // 2. MouseState caps pending queue at MAX_PENDING_MOUSE_EVENTS and clamps coords/scroll.
        let mut mouse = MouseState::default();
        for i in 0..(MAX_PENDING_MOUSE_EVENTS + 512) {
            mouse.motion_px(i32::MAX, i32::MIN);
            if i % 3 == 0 {
                mouse.wheel(i32::MAX);
                mouse.hwheel_with_wparam_flags(i32::MIN, u32::MAX);
            }
        }
        assert!(mouse.pending().len() <= MAX_PENDING_MOUSE_EVENTS);
        assert_eq!(mouse.position(), (i32::from(i16::MAX), i32::from(i16::MIN)));

        // 3. X11 pointer rejects non-pointer opcodes and handles SendEvent bit safely.
        let non_ptr = [0x22u8; 32];
        assert!(decode_xcb_pointer_event(&non_ptr).is_none());
        assert!(!translate_xcb_pointer_event(&non_ptr, &mut mouse));

        let send_ev = xcb_button_press_event_t {
            response_type: XCB_BUTTON_PRESS | XCB_SEND_EVENT_BIT,
            detail: XCB_BUTTON_INDEX_4,
            event_x: i16::MIN,
            event_y: i16::MAX,
            ..Default::default()
        };
        assert!(translate_xcb_button_event(&send_ev, &mut mouse));

        // 4. VulkanStreamingConfig::validate rejects zero and oversized bounds.
        assert!(VulkanStreamingConfig::default().validate().is_ok());
        assert!(VulkanStreamingConfig {
            staging_ring_bytes: 0,
            ..VulkanStreamingConfig::default()
        }
        .validate()
        .is_err());
        assert!(VulkanStreamingConfig {
            staging_ring_bytes: MAX_STREAMING_RING_BYTES + 1,
            ..VulkanStreamingConfig::default()
        }
        .validate()
        .is_err());
        assert!(VulkanStreamingConfig {
            small_tex_slab_bytes: SMALL_TEX_BLOCK_BYTES - 1,
            ..VulkanStreamingConfig::default()
        }
        .validate()
        .is_err());
        assert!(VulkanStreamingConfig {
            small_tex_slab_bytes: MAX_SMALL_TEX_SLAB_BYTES + 1,
            ..VulkanStreamingConfig::default()
        }
        .validate()
        .is_err());
        assert!(VulkanStreamingConfig {
            per_frame_readback_cap_bytes: 0,
            ..VulkanStreamingConfig::default()
        }
        .validate()
        .is_err());
        assert!(VulkanStreamingConfig {
            per_frame_readback_cap_bytes: MAX_READBACK_CAP_BYTES + 1,
            ..VulkanStreamingConfig::default()
        }
        .validate()
        .is_err());

        // 5. compute_adaptive_reuse_cap_bytes handles NaN/Inf/zero-budget/oversubscribed safely.
        let nan_act = BudgetActuators {
            pressure_level: PressureLevel::Nominal,
            smoothed_utilization: f32::NAN,
            throttle_factor: f32::NAN,
            transient_aliasing_bias: 0.0,
            idle_pool_retire_aggressiveness: f32::NEG_INFINITY,
            reported_budget_clamp_ratio: f32::INFINITY,
        };
        let zero_snap = MemoryBudgetSnapshot {
            used_bytes: 100,
            budget_bytes: 0,
            external_process_bytes: 0,
            timestamp_ns: 1,
        };
        assert_eq!(
            compute_adaptive_reuse_cap_bytes(32 * 1024 * 1024, &nan_act, &zero_snap),
            None
        );
        let ok_snap = MemoryBudgetSnapshot {
            used_bytes: 2 * 1024 * 1024 * 1024,
            budget_bytes: 8 * 1024 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 2,
        };
        let cap = compute_adaptive_reuse_cap_bytes(u64::MAX - 1, &nan_act, &ok_snap).unwrap();
        assert!(cap < u64::MAX);
    });
}

#[test]
fn fuzz_1000_cases_rhi_alloc_dxr_wsi_streaming_on_1mib_stack() {
    run_on_1mib_stack("entry920-rhi-fuzz-1000", || {
        let mut rng = XorShift64(0xE920_0920_A110_C001);
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            reuse_cache_ceiling_bytes: 8 * 1024 * 1024,
            per_frame_readback_cap_bytes: 2 * 1024 * 1024,
            ..AllocatorConfig::default()
        });
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let mut live_small = Vec::new();
        let mut live_placed = Vec::new();
        let mut live_upload = Vec::new();
        let mut live_rb = Vec::new();
        let mut fence = 1u64;

        let profile = VendorDriverProfile::from_adapter(0x1002, "AMD RADV Fuzz");
        let mut wsi =
            WsiSurfaceController::new(WsiPlatform::LinuxWayland, profile, 1280, 720, 1000).unwrap();
        let mut bridge = SwapchainBridge::new(
            SwapchainConfig::default(),
            SwapchainCapabilities::default(),
            None,
        )
        .unwrap();
        let mut mouse = MouseState::default();

        for case in 0..1_000u64 {
            // 1. Allocator & DMA fuzz
            match rng.next_usize(6) {
                0 => {
                    let req = if rng.next_usize(5) == 0 {
                        0
                    } else {
                        (rng.next_u64() % (SMALL_TEX_MAX_BYTES + 8192)).max(1)
                    };
                    if let Ok(h) = alloc.alloc_small_texture(req, None) {
                        live_small.push(h.id);
                    }
                    if live_small.len() > 24 {
                        let id = live_small.remove(0);
                        alloc.free_small_texture(id, None).unwrap();
                    }
                }
                1 => {
                    let req = match rng.next_usize(5) {
                        0 => 0,
                        1 => u64::MAX,
                        _ => (rng.next_u64() % (4 * 1024 * 1024)).max(1),
                    };
                    let align = match rng.next_usize(4) {
                        0 => 0,
                        1 => 12_345,
                        _ => 1u64 << (rng.next_usize(6) + 12),
                    };
                    let cls = if rng.next_usize(2) == 0 {
                        TelemetryMemoryClass::DeviceLocal
                    } else {
                        TelemetryMemoryClass::TransientAliased
                    };
                    if let Ok(h) = alloc.alloc_placed(cls, req, align, None) {
                        live_placed.push(h);
                    }
                    if live_placed.len() > 12 {
                        let h = live_placed.remove(0);
                        fence = fence.saturating_add(1);
                        alloc.release_placed(h.id, fence, None).unwrap();
                        if rng.next_usize(2) == 0 {
                            alloc.advance_fence_epoch(fence, None);
                        }
                    }
                }
                2 => {
                    let sz = rng.next_u64() % (512 * 1024);
                    if let Ok(u) = alloc.alloc_upload_buffer(sz, None) {
                        live_upload.push(u);
                    }
                    if let (Some(u), Some(p)) = (live_upload.last(), live_placed.last()) {
                        let len = rng.next_u64() % (512 * 1024);
                        let _ = alloc.submit_dma_upload(u, p, len, None);
                    }
                    if live_upload.len() > 8 {
                        let u = live_upload.remove(0);
                        alloc.free_dma_buffer(u.id, None).unwrap();
                    }
                }
                3 => {
                    let sz = rng.next_u64() % (512 * 1024);
                    if let Ok(r) = alloc.alloc_readback_buffer(sz, None) {
                        live_rb.push(r);
                    }
                    if let (Some(p), Some(r)) = (live_placed.last(), live_rb.last()) {
                        let len = rng.next_u64() % (512 * 1024);
                        let _ = alloc.submit_readback(p, r, len, None);
                    }
                    if case % 17 == 0 {
                        alloc.begin_frame();
                    }
                    if live_rb.len() > 8 {
                        let r = live_rb.remove(0);
                        alloc.free_dma_buffer(r.id, None).unwrap();
                    }
                }
                4 => {
                    let budget = if rng.next_usize(8) == 0 {
                        0
                    } else {
                        8 * 1024 * 1024 * 1024u64
                    };
                    let used = rng.next_u64() % (budget.saturating_add(1024 * 1024 * 1024).max(1));
                    let snap = MemoryBudgetSnapshot {
                        used_bytes: used,
                        budget_bytes: budget,
                        external_process_bytes: 0,
                        timestamp_ns: case + 1,
                    };
                    let _ = alloc.update_adaptive_budget(&mut ctrl, &snap, None);
                    assert!(alloc.effective_reuse_cap_bytes() <= 8 * 1024 * 1024);
                }
                _ => {
                    let _ = alloc.free_small_texture(rng.next_u64(), None);
                    let _ = alloc.release_placed(rng.next_u64(), fence, None);
                    let _ = alloc.free_dma_buffer(rng.next_u64(), None);
                }
            }

            // 2. DXR SBT & RT shader-group fuzz
            {
                let hs = match rng.next_usize(4) {
                    0 => 0,
                    1 => 16,
                    2 => 32,
                    _ => 64,
                };
                let ha = match rng.next_usize(4) {
                    0 => 0,
                    1 => 16,
                    2 => 32,
                    _ => 64,
                };
                let ba = match rng.next_usize(5) {
                    0 => 0,
                    1 => 32,
                    2 => 64,
                    3 => 128,
                    _ => u32::MAX,
                };
                let align = SbtAlignment::from_adapter_props(hs, ha, ba);
                let bda = rng.next_u64();
                let off = rng.next_u64();
                let sz = rng.next_u64() % 4096;
                let stride = rng.next_u64() % 256;
                let is_rg = (rng.next_u32() & 1) != 0;
                let _ = map_sbt_region_to_vk(bda, off, sz, stride, hs, is_rg);
                let _ = map_sbt_region_to_vk_aligned(bda, off, sz, stride, align, is_rg);

                let h_len = align.effective_handle_size() as usize;
                let h_buf = vec![0x5Au8; h_len];
                let payload = vec![0xCCu8; rng.next_usize(32)];
                let _ = pack_sbt_buffer(
                    align,
                    SbtRecord {
                        handle: &h_buf,
                        data: &payload,
                    },
                    &[SbtRecord::handle_only(&h_buf)],
                    &[SbtRecord {
                        handle: &h_buf,
                        data: &payload,
                    }],
                    &[],
                );
                let _ = d3d12_rt_as_build_flags_to_vk(rng.next_u32());
            }

            // 3. WSI resize & X11 pointer fuzz
            {
                let w = match rng.next_usize(6) {
                    0 => 0,
                    1 => 3840,
                    2 => 1920,
                    _ => (rng.next_u32() % 4096).max(1),
                };
                let h = match rng.next_usize(6) {
                    0 => 0,
                    1 => 2160,
                    2 => 1080,
                    _ => (rng.next_u32() % 2160).max(1),
                };
                let scale = match rng.next_usize(4) {
                    0 => 0,
                    1 => 1000,
                    2 => 1500,
                    _ => 2000,
                };
                let _ = wsi.queue_resize(w, h, scale);
                let status = match rng.next_usize(4) {
                    0 => SurfacePresentStatus::Ok,
                    1 => SurfacePresentStatus::Suboptimal,
                    2 => SurfacePresentStatus::OutOfDate,
                    _ => SurfacePresentStatus::SurfaceLost,
                };
                let action = wsi
                    .flush_resize_and_present_status(status, &mut bridge, Ok, None)
                    .expect("wsi flush");
                if action == WsiResizeAction::MinimizedZeroExtent {
                    assert_eq!(bridge.state(), SwapchainState::Minimized);
                }

                let mut raw = [0u8; 32];
                for chunk in raw.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&rng.next_u64().to_ne_bytes());
                }
                if rng.next_usize(2) == 0 {
                    let opcodes = [
                        XCB_BUTTON_PRESS,
                        XCB_BUTTON_RELEASE,
                        XCB_MOTION_NOTIFY,
                        XCB_ENTER_NOTIFY,
                        XCB_LEAVE_NOTIFY,
                    ];
                    raw[0] = opcodes[rng.next_usize(opcodes.len())]
                        | if rng.next_usize(2) == 0 {
                            XCB_SEND_EVENT_BIT
                        } else {
                            0
                        };
                    let details = [
                        XCB_BUTTON_INDEX_1,
                        XCB_BUTTON_INDEX_4,
                        XCB_BUTTON_INDEX_5,
                        XCB_BUTTON_INDEX_6,
                        XCB_BUTTON_INDEX_7,
                        99,
                    ];
                    raw[1] = details[rng.next_usize(details.len())];
                }
                if let Some(ev) = decode_xcb_pointer_event(&raw) {
                    assert!(translate_xcb_typed_pointer_event(ev, &mut mouse));
                } else {
                    let _ = translate_xcb_pointer_event(&raw, &mut mouse);
                }
                let m = xcb_motion_notify_event_t::from_bytes(&raw);
                let _ = translate_xcb_motion_event(&m, &mut mouse);
                let c = xcb_enter_notify_event_t::from_bytes(&raw);
                let _ = translate_xcb_crossing_event(&c, &mut mouse);
                assert!(mouse.pending().len() <= MAX_PENDING_MOUSE_EVENTS);
                if case % 64 == 0 {
                    let _ = mouse.take_pending();
                }
            }

            // 4. VulkanStreamingConfig & adaptive cap fuzz
            {
                let cfg = VulkanStreamingConfig {
                    staging_ring_bytes: rng.next_u64(),
                    reuse_pool_base_cap_bytes: rng.next_u64(),
                    small_tex_slab_bytes: rng.next_u64(),
                    per_frame_readback_cap_bytes: rng.next_u64(),
                };
                let _ = cfg.validate();

                let act = BudgetActuators {
                    pressure_level: PressureLevel::Nominal,
                    smoothed_utilization: f32::from_bits(rng.next_u32()),
                    throttle_factor: f32::from_bits(rng.next_u32()),
                    transient_aliasing_bias: f32::from_bits(rng.next_u32()),
                    idle_pool_retire_aggressiveness: f32::from_bits(rng.next_u32()),
                    reported_budget_clamp_ratio: f32::from_bits(rng.next_u32()),
                };
                let base_cap = rng.next_u64();
                let snap = MemoryBudgetSnapshot {
                    used_bytes: rng.next_u64(),
                    budget_bytes: rng.next_u64(),
                    external_process_bytes: rng.next_u64(),
                    timestamp_ns: case,
                };
                if let Some(cap) = compute_adaptive_reuse_cap_bytes(base_cap, &act, &snap) {
                    assert!(cap <= base_cap);
                }
            }
        }
    });
}
