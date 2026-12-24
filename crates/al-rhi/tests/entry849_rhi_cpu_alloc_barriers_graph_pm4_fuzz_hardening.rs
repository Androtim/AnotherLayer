//! Entry #849 (M13 Hardening Batch D): Strictly CPU-only regression tests and
//! 4x 1,000-case deterministic fuzz harnesses for `al-rhi` core subsystems:
//! - `gpu_va`, `allocator`, `frame_arena`, `root_spill`
//! - `render_graph`, `enhanced_barriers`, `cmd_translate`
//! - `pm4`, `pso_cache`
//! - `mip_streamer`, `drs`, `watchdog`
//!
//! Zero Vulkan or GPU devices are created in this test binary.

use al_core::{AlError, ErrorKind, TelemetryMemoryClass};
use al_rhi::allocator::{AllocatorConfig, GpuResourceAllocator, SmallTexSlabSize};
use al_rhi::cmd_translate::{
    preclamp_indirect_compute_args_cpu, preclamp_indirect_draw_args_cpu,
    validate_and_lower_command_list, DispatchIndirectArgs, GuestBarrier, GuestBufferDesc,
    GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList, GuestImageDesc, GuestImageId,
    GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState,
    GuestResourceTarget, IndirectComputeBounds, IndirectDrawBounds,
};
use al_rhi::drs::{DrsConfig, DrsViewport, DynamicResolutionController};
use al_rhi::enhanced_barriers::{
    coalesce_barriers_with_stats, translate_buffer_barrier, translate_global_barrier,
    translate_subresource_range, translate_texture_barrier, BarrierQueueKind,
    BufferBarrierResourceInfo, D3d12BarrierAccess, D3d12BarrierLayout,
    D3d12BarrierSubresourceRange, D3d12BarrierSync, D3d12GlobalBarrier, D3d12TextureBarrierFlags,
    EnhancedBarrierDesc, EnhancedBarrierTranslator, Sync2DeviceCaps, TextureBarrierResourceInfo,
    TranslatedBarrier, VkAccessFlags2, VkImageLayout,
};
use al_rhi::frame_arena::{translate_guest_commands_into_slot, FrameArena, MAX_ARENA_RESOURCE_ID};
use al_rhi::gpu_va::{GpuVaPageTable, PageFlags, GPU_PAGE_SIZE, GPU_VA_LIMIT};
use al_rhi::mip_streamer::{
    mip_chain_resident_bytes, mip_level_bytes, MipStreamConfig, MipStreamManager,
};
use al_rhi::oracle::CullMode;
use al_rhi::pm4::{
    decode_pm4_stream, decode_type3_header, encode_type3_header, Pm4Opcode, Pm4ResourceTable,
    Pm4StreamEncoder, CTX_REG_COLOR_TARGET_ID, CTX_REG_PASS_CONTROL, CTX_REG_TARGET_HEIGHT,
    CTX_REG_TARGET_WIDTH, PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID,
};
use al_rhi::pso_cache::{
    AdaptiveDescriptorPoolManager, BlendMode, DescriptorPoolError, DescriptorPoolManagerConfig,
    DescriptorPoolRing, PsoCache, PsoCacheStats, PsoKey,
};
use al_rhi::render_graph::{
    build_m6_animated_scene_mesh, reference_m5_render_graph_scene_rgba8, DrawIndexedIndirectArgs,
    GraphAccessState, GraphPassId, GraphResourceId, PassKind, PassResourceAccess, RenderGraph,
};
use al_rhi::root_spill::{RootSpillRing, MAX_ROOT_SPILL_RING_BYTES};
use al_rhi::watchdog::{MemoryGrowthWatchdog, MemorySample, WatchdogConfig};
use al_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, BudgetActuators, MemoryBudgetSnapshot,
    PressureLevel,
};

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
        (self.next_u64() >> 32) as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_f32(&mut self) -> f32 {
        match self.next_u32() % 16 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => -1.5,
            _ => ((self.next_u32() % 10_000) as f32) / 100.0,
        }
    }
}

fn guest_state_from_u32(v: u32) -> GuestResourceState {
    match v % 11 {
        0 => GuestResourceState::Undefined,
        1 => GuestResourceState::CopySrc,
        2 => GuestResourceState::CopyDst,
        3 => GuestResourceState::VertexBuffer,
        4 => GuestResourceState::IndexBuffer,
        5 => GuestResourceState::IndirectBuffer,
        6 => GuestResourceState::UniformBuffer,
        7 => GuestResourceState::ShaderRead,
        8 => GuestResourceState::StorageReadWrite,
        9 => GuestResourceState::ColorAttachment,
        _ => GuestResourceState::DepthAttachment,
    }
}

fn graph_access_from_u32(v: u32) -> GraphAccessState {
    match v % 7 {
        0 => GraphAccessState::Undefined,
        1 => GraphAccessState::ComputeWrite,
        2 => GraphAccessState::IndirectRead,
        3 => GraphAccessState::DepthAttachmentWrite,
        4 => GraphAccessState::FragmentShaderRead,
        5 => GraphAccessState::ColorAttachmentWrite,
        _ => GraphAccessState::TransferSrc,
    }
}

fn mem_class_from_u32(v: u32) -> TelemetryMemoryClass {
    match v % 5 {
        0 => TelemetryMemoryClass::DeviceLocal,
        1 => TelemetryMemoryClass::HostMappedDynamic,
        2 => TelemetryMemoryClass::Upload,
        3 => TelemetryMemoryClass::Readback,
        _ => TelemetryMemoryClass::TransientAliased,
    }
}

// ============================================================================
// 1. Targeted Regression Tests for Every Bug Fixed in Entry #849
// ============================================================================

#[test]
fn regression_gpu_va_allocator_frame_arena_root_spill() {
    // 1a. gpu_va: atomic rejection on offset_in_resource overflow (multi-page & single-page).
    let mut pt = GpuVaPageTable::new();
    let va_base = 0x0000_1000_0000_0000u64;
    assert!(pt
        .map_range(
            va_base,
            2 * GPU_PAGE_SIZE,
            1,
            TelemetryMemoryClass::DeviceLocal,
            u64::MAX - GPU_PAGE_SIZE + 1,
            PageFlags::DEVICE_LOCAL,
            None,
        )
        .is_err());
    assert_eq!(pt.mapped_page_count(), 0);
    assert_eq!(pt.allocated_l2_tables(), 0);
    assert!(pt.translate(va_base).is_none());

    // Single-page mapping whose offset_in_resource + page_offset would overflow u64 in translate.
    assert!(pt
        .map_range(
            va_base,
            GPU_PAGE_SIZE,
            2,
            TelemetryMemoryClass::DeviceLocal,
            u64::MAX - 10,
            PageFlags::DEVICE_LOCAL,
            None,
        )
        .is_err());
    assert_eq!(pt.mapped_page_count(), 0);

    // Non-host-shared Upload class cannot be mapped with DIRTY flag.
    assert!(pt
        .map_range(
            va_base,
            GPU_PAGE_SIZE,
            3,
            TelemetryMemoryClass::Upload,
            0,
            PageFlags::DIRTY,
            None,
        )
        .is_err());
    assert_eq!(pt.pending_dirty_page_count(), 0);

    // 1b. allocator: zero cached_reuse_bytes drift with 1 << 63 buckets and readback u64::MAX overflow.
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
        per_frame_readback_cap_bytes: u64::MAX,
        ..AllocatorConfig::default()
    });
    let big_a = alloc
        .alloc_placed(
            TelemetryMemoryClass::DeviceLocal,
            (1u64 << 63) - 1,
            64 * 1024,
            None,
        )
        .unwrap();
    let big_b = alloc
        .alloc_placed(
            TelemetryMemoryClass::DeviceLocal,
            (1u64 << 63) - 1,
            64 * 1024,
            None,
        )
        .unwrap();
    assert_eq!(big_a.size_bucket, 1u64 << 63);
    // Retire at future fence so neither is evicted yet (true cached sum = 2^64).
    alloc.release_placed(big_a.id, 10, None).unwrap();
    alloc.release_placed(big_b.id, 10, None).unwrap();
    alloc.advance_fence_epoch(10, None);
    // Both exceed default 32 MiB reuse cap, so both are evicted cleanly to 0 (zero drift!).
    assert_eq!(alloc.cached_reuse_bytes(), 0);
    assert_eq!(alloc.cached_reuse_count(), 0);

    // Readback overflow with cap == u64::MAX must be rejected rather than saturating.
    let dev_big = alloc
        .alloc_placed(
            TelemetryMemoryClass::DeviceLocal,
            1u64 << 62,
            64 * 1024,
            None,
        )
        .unwrap();
    let rb_big = alloc.alloc_readback_buffer(1u64 << 62, None).unwrap();
    for _ in 0..3 {
        alloc
            .submit_readback(&dev_big, &rb_big, 1u64 << 62, None)
            .unwrap();
    }
    // 4th transfer of 1<<62 overflows u64 (4 * 2^62 = 2^64 > u64::MAX).
    let err = alloc
        .submit_readback(&dev_big, &rb_big, 1u64 << 62, None)
        .expect_err("u64 overflow readback must be rejected");
    assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
    assert_eq!(alloc.readback_cap_hits(), 1);

    // 1c. root_spill: base_bda + capacity overflow rejected; failed spill does not drift counters.
    assert!(RootSpillRing::new(0xFFFF_FFFF_FFFF_FFF0, 256).is_err());
    let mut ring = RootSpillRing::new(0x1000_0000, 256).unwrap();
    let oversized = vec![0xAABB_CCDDu32; 200];
    assert!(ring.allocate_and_stage(&oversized).is_err());
    assert_eq!(ring.total_allocations(), 0);
    assert_eq!(
        ring.total_allocations(),
        ring.inline_fast_path_count() + ring.spill_count()
    );

    // 1d. frame_arena: rejects huge resource IDs without OOM and drops A -> B -> A no-op barriers.
    let arena = FrameArena::new();
    let mut slot = arena.acquire_next_slot().unwrap();
    let mut huge_list = GuestCommandList::new();
    huge_list.register_buffer(
        GuestBufferId(MAX_ARENA_RESOURCE_ID as u32),
        GuestBufferDesc {
            size_bytes: 64,
            element_count: 1,
            stride_bytes: 64,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    assert!(translate_guest_commands_into_slot(&huge_list, &mut slot).is_err());

    let mut aba_list = GuestCommandList::new();
    let buf0 = GuestBufferId(0);
    aba_list.register_buffer(
        buf0,
        GuestBufferDesc {
            size_bytes: 256,
            element_count: 4,
            stride_bytes: 64,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    aba_list.push(GuestCommand::ResourceBarrier(vec![
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: buf0,
                offset: 0,
                size: 256,
            },
            before: GuestResourceState::VertexBuffer,
            after: GuestResourceState::CopySrc,
        },
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: buf0,
                offset: 0,
                size: 256,
            },
            before: GuestResourceState::CopySrc,
            after: GuestResourceState::VertexBuffer,
        },
    ]));
    let rep = translate_guest_commands_into_slot(&aba_list, &mut slot).unwrap();
    assert_eq!(rep.coalesced_barriers, 0);
}

#[test]
fn regression_render_graph_enhanced_barriers_cmd_translate() {
    // 2a. render_graph: zero dimensions do not produce NaN; OOB indices do not panic.
    let (sv, si, mv, mi, g_cnt, _) = build_m6_animated_scene_mesh(0, 0, 0.25, 0.0, 0.0);
    assert!(mv.iter().all(|v| v.clip_pos.iter().all(|c| c.is_finite())));
    let bad_indices = [0u16, 1, 65000];
    let (fb, _, _, _, _) =
        reference_m5_render_graph_scene_rgba8(4, 4, 4, &sv, &bad_indices, &mv, &bad_indices, g_cnt);
    assert_eq!(fb.len(), 4 * 4 * 4);
    let _ = (si, mi);

    // Cycle & self-dependency rejection.
    let mut g = RenderGraph::new();
    let p0 = g.add_pass(
        "p0",
        PassKind::Compute,
        vec![],
        vec![],
        vec![GraphPassId(0)],
    );
    assert_eq!(p0, GraphPassId(0));
    assert!(g.compile().is_err());

    // 2b. cmd_translate: u64::MAX overflow bypasses & NaN viewport rejection.
    let mut cl = GuestCommandList::new();
    let b0 = GuestBufferId(0);
    cl.register_buffer(
        b0,
        GuestBufferDesc {
            size_bytes: u64::MAX,
            element_count: 1,
            stride_bytes: 16,
            role: GuestBufferRole::Uniform,
            initial_state: GuestResourceState::UniformBuffer,
        },
    );
    cl.push(GuestCommand::BindUniformBuffer {
        binding: 0,
        buffer: b0,
        offset: u64::MAX - 8,
        size_bytes: 64,
    });
    assert!(validate_and_lower_command_list(&cl).is_err());

    // ResourceBarrier with size == u64::MAX (VK_WHOLE_SIZE) but offset > size_bytes.
    let mut cl2 = GuestCommandList::new();
    cl2.register_buffer(
        b0,
        GuestBufferDesc {
            size_bytes: 128,
            element_count: 4,
            stride_bytes: 32,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    cl2.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
        target: GuestResourceTarget::Buffer {
            id: b0,
            offset: 256,
            size: u64::MAX,
        },
        before: GuestResourceState::VertexBuffer,
        after: GuestResourceState::CopySrc,
    }]));
    assert!(validate_and_lower_command_list(&cl2).is_err());

    // NaN viewport width must be rejected.
    let mut cl3 = GuestCommandList::new();
    cl3.push(GuestCommand::SetViewportScissor {
        x: 0.0,
        y: 0.0,
        width: f32::NAN,
        height: 720.0,
        min_depth: 0.0,
        max_depth: 1.0,
        scissor_x: 0,
        scissor_y: 0,
        scissor_w: 1280,
        scissor_h: 720,
    });
    assert!(validate_and_lower_command_list(&cl3).is_err());

    // 2c. enhanced_barriers: DISCARD + UNDEFINED + split barrier pairing.
    let mut tr = EnhancedBarrierTranslator::default();
    let batch = tr.translate_descs(&[EnhancedBarrierDesc::Texture {
        sync_before: D3d12BarrierSync::RENDER_TARGET,
        sync_after: D3d12BarrierSync::PIXEL_SHADING,
        access_before: D3d12BarrierAccess::RENDER_TARGET,
        access_after: D3d12BarrierAccess::SHADER_RESOURCE,
        layout_before: D3d12BarrierLayout::RENDER_TARGET,
        layout_after: D3d12BarrierLayout::SHADER_RESOURCE,
        resource: TextureBarrierResourceInfo {
            vk_image: 0x100,
            ..Default::default()
        },
        subresources: D3d12BarrierSubresourceRange::all(),
        flags: D3d12TextureBarrierFlags::DISCARD,
    }]);
    assert_eq!(batch.image_barriers.len(), 1);
    assert_eq!(batch.image_barriers[0].old_layout, VkImageLayout::UNDEFINED);
    assert_eq!(
        batch.image_barriers[0].src_access_mask,
        VkAccessFlags2::NONE
    );
}

#[test]
fn regression_pm4_and_pso_cache_hardening() {
    // 3a. pm4: SetContextReg offset wrapping around u16::MAX must fail instead of hitting 0x0200.
    let mut enc = Pm4StreamEncoder::new();
    let payload = vec![0u32; 0x0205];
    enc.set_context_reg(0xFFFF, &payload).unwrap();
    let mut res = Pm4ResourceTable::new();
    res.register_image(
        GuestImageId(0),
        GuestImageDesc {
            width: 64,
            height: 64,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::ColorAttachment,
        },
    );
    assert!(decode_pm4_stream(enc.words(), &res).is_err());

    // 3b. pso_cache: hit_ratio with u64::MAX hits + misses must not overflow.
    let stats = PsoCacheStats {
        hits: u64::MAX,
        misses: u64::MAX,
        evictions: 0,
        live_entries: 1,
        max_entries: 4,
    };
    let ratio = stats.hit_ratio();
    assert!(ratio.is_finite() && (ratio - 0.5).abs() < 1e-6);

    // DescriptorPoolRing overflow with max_sets == u32::MAX must return BudgetExhausted.
    let mut ring = DescriptorPoolRing::new(vec![10, 20], u32::MAX).unwrap();
    ring.begin_frame(0);
    ring.allocate_from_active(u32::MAX - 5).unwrap();
    let err = ring
        .allocate_from_active(10)
        .expect_err("u32 overflow must be rejected");
    assert_eq!(err.kind(), ErrorKind::BudgetExhausted);

    // AdaptiveDescriptorPoolManager overflow with max_total_sets_per_frame == u32::MAX must not panic.
    let cfg = DescriptorPoolManagerConfig {
        frames_in_flight: 2,
        initial_sets_per_chunk: u32::MAX,
        growth_factor: 2,
        max_total_sets_per_frame: u32::MAX,
        max_chunks_per_frame: 2,
    };
    let mut next_h = 100u64;
    let mut mgr = AdaptiveDescriptorPoolManager::new(cfg, |_| {
        next_h += 1;
        Ok(next_h)
    })
    .unwrap();
    mgr.begin_frame(0, 0);
    mgr.allocate_sets(u32::MAX - 5, |_| {
        next_h += 1;
        Ok(next_h)
    })
    .unwrap();
    let err = mgr
        .allocate_sets(10, |_| {
            next_h += 1;
            Ok(next_h)
        })
        .expect_err("u32 overflow must be rejected without panic");
    assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
}

#[test]
fn regression_mip_streamer_drs_watchdog_hardening() {
    // 4a. mip_streamer: mip_levels >= 33 must return Err instead of panicking or wrapping shift.
    for bad_mips in [0u8, 1, 33, 64, 255] {
        let cfg = MipStreamConfig {
            mip_levels: bad_mips,
            ..MipStreamConfig::default()
        };
        assert!(cfg.validate().is_err(), "mip_levels={bad_mips} must fail");
    }
    for shift in [32u8, 33, 64, 255] {
        assert_eq!(mip_level_bytes(1024, 1024, shift), 4);
    }

    // 4b. drs: tiny max_step_down / max_step_up (< 0.01) must not panic in clamp; zero/NaN viewport safe.
    let tiny_cfg = DrsConfig {
        max_step_down: 0.002,
        max_step_up: 0.002,
        upscale_dwell_frames: 1,
        ..DrsConfig::default()
    };
    let mut ctrl = DynamicResolutionController::new(tiny_cfg).unwrap();
    let r_down = ctrl.update(30.0).unwrap();
    assert!(r_down.viewport.scale.is_finite());
    let r_up = ctrl.update(2.0).unwrap();
    assert!(r_up.viewport.scale.is_finite());

    let bad_nan_cfg = DrsConfig {
        max_step_down: f32::NAN,
        ..DrsConfig::default()
    };
    assert!(DynamicResolutionController::new(bad_nan_cfg).is_err());

    let vp_zero = DrsViewport::from_scale(0, 0, f32::NAN);
    assert!(vp_zero.scale.is_finite());
    assert!(vp_zero.uv_scale[0].is_finite() && vp_zero.uv_scale[1].is_finite());
    let vp_one = DrsViewport::from_scale(1, 1, f32::INFINITY);
    assert_eq!(vp_one.active_width, 1);
    assert_eq!(vp_one.active_height, 1);

    // 4c. watchdog: invalid jump/drop configs rejected; out-of-order sample does not drift total_samples.
    let bad_wd = WatchdogConfig {
        max_steady_step_jump_mib: -5.0,
        ..WatchdogConfig::default()
    };
    assert!(MemoryGrowthWatchdog::new(bad_wd).is_err());
    let huge_wd = WatchdogConfig {
        window_capacity: usize::MAX,
        ..WatchdogConfig::default()
    };
    assert!(MemoryGrowthWatchdog::new(huge_wd).is_err());

    let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig::default()).unwrap();
    let s1 = MemorySample {
        timestamp_ms: 1000.0,
        vram_used_bytes: 1024 * 1024 * 512,
        vram_budget_bytes: 1024 * 1024 * 4096,
        ram_working_set_bytes: 1024 * 1024 * 256,
        active_allocations: 10,
        reuse_cache_bytes: 0,
    };
    wd.record_sample(s1, None).unwrap();
    assert_eq!(wd.status().total_samples, 1);
    let mut s_back = s1;
    s_back.timestamp_ms = 500.0;
    assert!(wd.record_sample(s_back, None).is_err());
    assert_eq!(wd.status().total_samples, 1);

    // Huge timestamps must still yield finite OLS slope.
    let mut s_huge = s1;
    s_huge.timestamp_ms = 1e200;
    let st_huge = wd.record_sample(s_huge, None).unwrap();
    assert!(st_huge.slope_mib_per_min.is_finite());
}

// ============================================================================
// 2. 4x 1,000-Case Deterministic CPU-Only Fuzz Harnesses (4,000+ Cases)
// ============================================================================

#[test]
fn fuzz_1000_va_allocator_frame_arena_root_spill() {
    let mut rng = SplitMix64::new(0x0849_0001_CAFE_BABEu64);
    let mut pt = GpuVaPageTable::new();
    let mut mapped_ranges: Vec<(u64, u64)> = Vec::new();
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
        small_tex_slab_size: SmallTexSlabSize::Slab64KiB,
        supports_4kib_small_texture_alignment: true,
        reuse_cache_ceiling_bytes: 4 * 1024 * 1024,
        per_frame_readback_cap_bytes: 1024 * 1024,
    });
    let mut vram_ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
    let mut live_small: Vec<u64> = Vec::new();
    let mut live_placed: Vec<al_rhi::allocator::PlacedResourceHandle> = Vec::new();
    let mut live_dma: Vec<al_rhi::allocator::DmaBufferHandle> = Vec::new();
    let arena = FrameArena::new();
    let mut ring = RootSpillRing::new(0x0000_0010_0000_0000, 4096).unwrap();

    for case in 0..1_000u64 {
        // --- GpuVaPageTable fuzz ---
        let op = rng.next_u32() % 5;
        match op {
            0 | 1 => {
                let page_idx = rng.next_u64() % 256;
                let base_va = match rng.next_u32() % 6 {
                    0 => page_idx * GPU_PAGE_SIZE,
                    1 => 0x0000_7FF0_0000_0000 + page_idx * GPU_PAGE_SIZE,
                    2 => GPU_VA_LIMIT.saturating_sub(GPU_PAGE_SIZE),
                    3 => GPU_VA_LIMIT + 0x1000,
                    4 => (page_idx * GPU_PAGE_SIZE) | 0x123, // unaligned
                    _ => u64::MAX,
                };
                let pages = (rng.next_u64() % 4) + 1;
                let size_bytes = if rng.next_u32() % 10 == 0 {
                    rng.next_u64() % 1024 // unaligned or zero
                } else {
                    pages * GPU_PAGE_SIZE
                };
                let res_off = match rng.next_u32() % 5 {
                    0 => u64::MAX - 16,
                    1 => u64::MAX - GPU_PAGE_SIZE + 1,
                    _ => (rng.next_u64() % 16) * GPU_PAGE_SIZE,
                };
                let cls = mem_class_from_u32(rng.next_u32());
                let flags = PageFlags::from_bits_truncate((rng.next_u32() & 0xFF) as u8);
                if pt
                    .map_range(base_va, size_bytes, case, cls, res_off, flags, None)
                    .is_ok()
                {
                    mapped_ranges.push((base_va, size_bytes));
                    let probe = base_va + (rng.next_u64() % size_bytes);
                    let tr = pt.translate(probe).expect("mapped range must translate");
                    assert_eq!(tr.mapping.resource_id, case);
                }
            }
            2 => {
                if !mapped_ranges.is_empty() {
                    let idx = rng.next_usize(mapped_ranges.len());
                    let (va, sz) = mapped_ranges.swap_remove(idx);
                    pt.unmap_range(va, sz, None)
                        .expect("tracked range must unmap cleanly");
                }
            }
            3 => {
                let probe = rng.next_u64() % (GPU_VA_LIMIT + 0x10000);
                let _ = pt.mark_dirty(probe);
                let _ = pt.translate_or_fault(probe, None);
            }
            _ => {
                let _ = pt.flush_dirty_pages(None);
            }
        }

        // --- GpuResourceAllocator fuzz ---
        match rng.next_u32() % 7 {
            0 => {
                let sz = match rng.next_u32() % 5 {
                    0 => 0,
                    1 => 128 * 1024,
                    _ => ((rng.next_u64() % 16) + 1) * 4096,
                };
                if let Ok(h) = alloc.alloc_small_texture(sz, None) {
                    live_small.push(h.id);
                }
            }
            1 => {
                if !live_small.is_empty() {
                    let id = live_small.swap_remove(rng.next_usize(live_small.len()));
                    alloc.free_small_texture(id, None).unwrap();
                }
            }
            2 => {
                let cls = mem_class_from_u32(rng.next_u32());
                let sz = match rng.next_u32() % 6 {
                    0 => 0,
                    1 => u64::MAX,
                    2 => (1u64 << 63) - 1,
                    _ => ((rng.next_u64() % 8) + 1) * 64 * 1024,
                };
                let align = match rng.next_u32() % 5 {
                    0 => 0,
                    1 => 3,
                    2 => 1u64 << 63,
                    _ => 64 * 1024,
                };
                if let Ok(h) = alloc.alloc_placed(cls, sz, align, None) {
                    live_placed.push(h);
                }
            }
            3 => {
                if !live_placed.is_empty() {
                    let h = live_placed.swap_remove(rng.next_usize(live_placed.len()));
                    let fence = case + (rng.next_u64() % 4);
                    alloc.release_placed(h.id, fence, None).unwrap();
                }
            }
            4 => {
                alloc.advance_fence_epoch(case, None);
                alloc.begin_frame();
            }
            5 => {
                let budget = if rng.next_u32() % 8 == 0 {
                    0
                } else {
                    8 * 1024 * 1024 * 1024u64
                };
                let used = rng.next_u64() % (budget.saturating_add(2 * 1024 * 1024 * 1024).max(1));
                let snap = MemoryBudgetSnapshot {
                    used_bytes: used,
                    budget_bytes: budget,
                    external_process_bytes: 0,
                    timestamp_ns: case + 1,
                };
                let _ = alloc.update_adaptive_budget(&mut vram_ctrl, &snap, None);
            }
            _ => {
                if let Ok(d) = alloc.alloc_readback_buffer(256 * 1024, None) {
                    live_dma.push(d);
                }
                if let (Some(p), Some(d)) = (live_placed.last(), live_dma.last()) {
                    let len = rng.next_u64() % (512 * 1024);
                    let _ = alloc.submit_readback(p, d, len, None);
                }
                if live_dma.len() > 8 {
                    let d = live_dma.remove(0);
                    alloc.free_dma_buffer(d.id, None).unwrap();
                }
            }
        }

        // --- FrameArena fuzz ---
        {
            let mut slot = arena.acquire_next_slot().unwrap();
            let mut cl = GuestCommandList::new();
            let bid = if rng.next_u32() % 10 == 0 {
                GuestBufferId(rng.next_u32())
            } else {
                GuestBufferId(rng.next_u32() % 16)
            };
            cl.register_buffer(
                bid,
                GuestBufferDesc {
                    size_bytes: 1024,
                    element_count: 16,
                    stride_bytes: 64,
                    role: GuestBufferRole::Vertex,
                    initial_state: guest_state_from_u32(rng.next_u32()),
                },
            );
            cl.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: bid,
                    offset: 0,
                    size: 1024,
                },
                before: guest_state_from_u32(rng.next_u32()),
                after: guest_state_from_u32(rng.next_u32()),
            }]));
            let _ = translate_guest_commands_into_slot(&cl, &mut slot);
        }

        // --- RootSpillRing fuzz ---
        if rng.next_u32() % 8 == 0 {
            let bda = match rng.next_u32() % 4 {
                0 => 0,
                1 => 0xFFFF_FFFF_FFFF_FFF0,
                2 => 0x1005,
                _ => (rng.next_u64() & 0x0000_FFFF_FFFF_FFF0) | 0x1000,
            };
            let cap = match rng.next_u32() % 4 {
                0 => 0,
                1 => MAX_ROOT_SPILL_RING_BYTES + 16,
                2 => 300,
                _ => 512,
            };
            let _ = RootSpillRing::new(bda, cap);
        } else {
            let dword_len = match rng.next_u32() % 5 {
                0 => 0,
                1 => 32,
                2 => 64,
                3 => 2000, // exceeds 4096B capacity
                _ => (rng.next_usize(120)) + 1,
            };
            let payload = vec![case as u32; dword_len];
            let _ = ring.allocate_and_stage(&payload);
            assert_eq!(
                ring.total_allocations(),
                ring.inline_fast_path_count() + ring.spill_count()
            );
        }
    }

    // Drain remaining tracked VA ranges and verify zero L2 table leaks.
    for (va, sz) in mapped_ranges {
        pt.unmap_range(va, sz, None).unwrap();
    }
    assert_eq!(pt.mapped_page_count(), 0);
    assert_eq!(pt.allocated_l2_tables(), 0);
}

#[test]
fn fuzz_1000_render_graph_barriers_cmd_translate() {
    let mut rng = SplitMix64::new(0x0849_0002_DEAD_BEEFu64);
    let mut translator = EnhancedBarrierTranslator::default();

    for case in 0..1_000u64 {
        // --- RenderGraph fuzz ---
        let mut g = RenderGraph::new();
        let num_res = (rng.next_usize(5)) + 1;
        for r in 0..num_res {
            match rng.next_u32() % 3 {
                0 => {
                    g.add_buffer(format!("b{r}"), rng.next_u64() % 4096);
                }
                1 => {
                    g.add_depth_image(format!("d{r}"), rng.next_u32() % 128, rng.next_u32() % 128);
                }
                _ => {
                    g.add_color_image(format!("c{r}"), rng.next_u32() % 128, rng.next_u32() % 128);
                }
            }
        }
        let num_passes = (rng.next_usize(5)) + 1;
        for p in 0..num_passes {
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            let mut deps = Vec::new();
            for _ in 0..(rng.next_usize(3)) {
                reads.push(PassResourceAccess {
                    resource: GraphResourceId((rng.next_u32()) % ((num_res as u32) + 2)),
                    access: graph_access_from_u32(rng.next_u32()),
                });
            }
            for _ in 0..(rng.next_usize(3)) {
                writes.push(PassResourceAccess {
                    resource: GraphResourceId((rng.next_u32()) % ((num_res as u32) + 2)),
                    access: graph_access_from_u32(rng.next_u32()),
                });
            }
            if rng.next_u32() % 3 == 0 {
                deps.push(GraphPassId(rng.next_u32() % ((num_passes as u32) + 2)));
            }
            let kind = match rng.next_u32() % 3 {
                0 => PassKind::Compute,
                1 => PassKind::Graphics,
                _ => PassKind::Transfer,
            };
            g.add_pass(format!("pass_{p}"), kind, reads, writes, deps);
        }
        if rng.next_u32() % 2 == 0 {
            g.mark_export(
                GraphResourceId(rng.next_u32() % ((num_res as u32) + 2)),
                graph_access_from_u32(rng.next_u32()),
            );
        }
        if let Ok(compiled) = g.compile() {
            assert_eq!(compiled.execution_order.len(), num_passes);
            assert_eq!(
                compiled.emitted_barrier_count + compiled.coalesced_barrier_count,
                compiled.raw_barrier_count
            );
        }

        // --- EnhancedBarriers fuzz ---
        let queue = match rng.next_u32() % 3 {
            0 => BarrierQueueKind::Direct,
            1 => BarrierQueueKind::Compute,
            _ => BarrierQueueKind::Copy,
        };
        let caps = if rng.next_u32() % 2 == 0 {
            Sync2DeviceCaps::default()
        } else {
            Sync2DeviceCaps::core_1_3()
        };
        translator.queue_kind = queue;
        translator.caps = caps;

        let sb = D3d12BarrierSync::from_bits_retain(rng.next_u32());
        let sa = D3d12BarrierSync::from_bits_retain(rng.next_u32());
        let ab = D3d12BarrierAccess::from_bits_retain(rng.next_u32());
        let aa = D3d12BarrierAccess::from_bits_retain(rng.next_u32());
        let lb = D3d12BarrierLayout(if rng.next_u32() % 5 == 0 {
            u32::MAX
        } else {
            rng.next_u32() % 40
        });
        let la = D3d12BarrierLayout(if rng.next_u32() % 5 == 0 {
            u32::MAX
        } else {
            rng.next_u32() % 40
        });
        let subres = D3d12BarrierSubresourceRange {
            index_or_first_mip_level: if rng.next_u32() % 3 == 0 {
                u32::MAX
            } else {
                rng.next_u32() % 64
            },
            num_mip_levels: rng.next_u32() % 8,
            first_array_slice: rng.next_u32() % 8,
            num_array_slices: rng.next_u32() % 8,
            first_plane: rng.next_u32() % 4,
            num_planes: rng.next_u32() % 4,
        };
        let _ = translate_subresource_range(
            subres,
            rng.next_u32() % 8,
            rng.next_u32() % 8,
            rng.next_u32() & 0x7F,
        );
        let desc = match rng.next_u32() % 3 {
            0 => EnhancedBarrierDesc::Global(D3d12GlobalBarrier {
                sync_before: sb,
                sync_after: sa,
                access_before: ab,
                access_after: aa,
            }),
            1 => EnhancedBarrierDesc::Buffer {
                sync_before: sb,
                sync_after: sa,
                access_before: ab,
                access_after: aa,
                resource: BufferBarrierResourceInfo {
                    vk_buffer: (rng.next_u64() % 4) + 1,
                },
                offset: rng.next_u64(),
                size: rng.next_u64(),
            },
            _ => EnhancedBarrierDesc::Texture {
                sync_before: sb,
                sync_after: sa,
                access_before: ab,
                access_after: aa,
                layout_before: lb,
                layout_after: la,
                resource: TextureBarrierResourceInfo {
                    vk_image: (rng.next_u64() % 4) + 1,
                    mip_levels: rng.next_u32() % 8,
                    array_layers: rng.next_u32() % 8,
                    aspect_mask: rng.next_u32() & 0x7F,
                    is_swapchain: rng.next_u32() % 2 == 0,
                    tracked_layout: if rng.next_u32() % 2 == 0 {
                        Some(VkImageLayout(rng.next_u32() % 10))
                    } else {
                        None
                    },
                },
                subresources: subres,
                flags: D3d12TextureBarrierFlags::from_bits_retain(rng.next_u32() & 3),
            },
        };
        let mut batch = translator.translate_descs(&[desc]);
        let _ = batch.coalesce();
        let _ = batch.as_vk_dependency_info();

        let direct_list = [
            TranslatedBarrier::Memory(translate_global_barrier(
                &D3d12GlobalBarrier {
                    sync_before: sb,
                    sync_after: sa,
                    access_before: ab,
                    access_after: aa,
                },
                queue,
                &caps,
                None,
            )),
            TranslatedBarrier::Buffer(translate_buffer_barrier(
                sb,
                sa,
                ab,
                aa,
                1,
                rng.next_u64(),
                rng.next_u64(),
                queue,
                &caps,
                None,
            )),
            translate_texture_barrier(
                sb,
                sa,
                ab,
                aa,
                lb,
                la,
                TextureBarrierResourceInfo::default(),
                subres,
                D3d12TextureBarrierFlags::NONE,
                queue,
                &caps,
                None,
            ),
        ];
        let (coalesced, cstats) = coalesce_barriers_with_stats(&direct_list);
        assert_eq!(coalesced.len(), cstats.output_count);
        if case % 16 == 0 {
            let _ = translator.flush_pending_splits();
        }

        // --- cmd_translate & indirect preclamp fuzz ---
        let mut cl = GuestCommandList::new();
        let b0 = GuestBufferId(0);
        let i0 = GuestImageId(0);
        let p0 = GuestPipelineId(0);
        cl.register_buffer(
            b0,
            GuestBufferDesc {
                size_bytes: if rng.next_u32() % 4 == 0 {
                    u64::MAX
                } else {
                    rng.next_u64() % 4096
                },
                element_count: rng.next_u32() % 256,
                stride_bytes: rng.next_u32() % 64,
                role: GuestBufferRole::IndirectArgs,
                initial_state: guest_state_from_u32(rng.next_u32()),
            },
        );
        cl.register_image(
            i0,
            GuestImageDesc {
                width: rng.next_u32() % 256,
                height: rng.next_u32() % 256,
                role: GuestImageRole::ColorTarget,
                initial_state: guest_state_from_u32(rng.next_u32()),
            },
        );
        cl.register_pipeline(
            p0,
            GuestPipelineDesc {
                kind: if rng.next_u32() % 2 == 0 {
                    GuestPipelineKind::Graphics
                } else {
                    GuestPipelineKind::Compute
                },
            },
        );
        for _ in 0..4 {
            match rng.next_u32() % 8 {
                0 => cl.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
                    target: GuestResourceTarget::Buffer {
                        id: GuestBufferId(rng.next_u32() % 2),
                        offset: rng.next_u64(),
                        size: rng.next_u64(),
                    },
                    before: guest_state_from_u32(rng.next_u32()),
                    after: guest_state_from_u32(rng.next_u32()),
                }])),
                1 => cl.push(GuestCommand::BindVertexBuffer {
                    slot: 0,
                    buffer: b0,
                    offset: rng.next_u64(),
                    vertex_count: rng.next_u32(),
                    stride_bytes: rng.next_u32(),
                }),
                2 => cl.push(GuestCommand::BindIndexBuffer {
                    buffer: b0,
                    offset: rng.next_u64(),
                    index_count: rng.next_u32(),
                }),
                3 => cl.push(GuestCommand::BindUniformBuffer {
                    binding: 0,
                    buffer: b0,
                    offset: rng.next_u64(),
                    size_bytes: rng.next_u64(),
                }),
                4 => cl.push(GuestCommand::SetViewportScissor {
                    x: rng.next_f32(),
                    y: rng.next_f32(),
                    width: rng.next_f32(),
                    height: rng.next_f32(),
                    min_depth: rng.next_f32(),
                    max_depth: rng.next_f32(),
                    scissor_x: rng.next_u32() as i32,
                    scissor_y: rng.next_u32() as i32,
                    scissor_w: rng.next_u32() % 2048,
                    scissor_h: rng.next_u32() % 2048,
                }),
                5 => cl.push(GuestCommand::DrawIndexedIndirect {
                    indirect_buffer: b0,
                    offset: rng.next_u64(),
                    draw_count: rng.next_u32(),
                    stride: rng.next_u32(),
                }),
                6 => cl.push(GuestCommand::DispatchIndirect {
                    indirect_buffer: b0,
                    offset: rng.next_u64(),
                }),
                _ => cl.push(GuestCommand::BeginRenderPass {
                    color_target: i0,
                    depth_target: None,
                    clear_color: [0.0; 4],
                    clear_depth: 1.0,
                    width: rng.next_u32() % 128,
                    height: rng.next_u32() % 128,
                }),
            }
        }
        let _ = validate_and_lower_command_list(&cl);

        let draw_args = [DrawIndexedIndirectArgs {
            index_count: rng.next_u32(),
            instance_count: rng.next_u32(),
            first_index: rng.next_u32(),
            vertex_offset: rng.next_u32() as i32,
            first_instance: rng.next_u32(),
        }];
        let bounds = IndirectDrawBounds {
            max_index_count: rng.next_u32() % 1024,
            max_instance_count: rng.next_u32() % 64,
            max_vertex_count: rng.next_u32() % 512,
            max_draw_count: rng.next_u32() % 16,
        };
        let (clamped_draws, drep) =
            preclamp_indirect_draw_args_cpu(&draw_args, rng.next_u32(), bounds);
        assert_eq!(clamped_draws.len(), drep.total_entries as usize);

        let cmp_args = [DispatchIndirectArgs {
            x: rng.next_u32(),
            y: rng.next_u32(),
            z: rng.next_u32(),
        }];
        let cbounds = IndirectComputeBounds::from_device_and_cap(
            [rng.next_u32(), rng.next_u32(), rng.next_u32()],
            [65535, 65535, 65535],
        );
        let (clamped_cmp, crep) = preclamp_indirect_compute_args_cpu(&cmp_args, cbounds);
        assert_eq!(clamped_cmp.len(), crep.total_dispatches as usize);
    }
}

#[test]
fn fuzz_1000_pm4_and_pso_cache_deserialization() {
    let mut rng = SplitMix64::new(0x0849_0003_1234_5678u64);
    let mut resources = Pm4ResourceTable::new();
    resources.register_buffer(
        GuestBufferId(1),
        GuestBufferDesc {
            size_bytes: 4096,
            element_count: 64,
            stride_bytes: 32,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    resources.register_image(
        GuestImageId(1),
        GuestImageDesc {
            width: 128,
            height: 128,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::ColorAttachment,
        },
    );
    resources.register_pipeline(
        GuestPipelineId(1),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Graphics,
        },
    );

    let mut cache: PsoCache<u64> = PsoCache::new(8).unwrap();
    let mut ring = DescriptorPoolRing::new(vec![1, 2, 3], 64).unwrap();
    let mut next_pool_id = 10u64;
    let mut pool_mgr = AdaptiveDescriptorPoolManager::new(
        DescriptorPoolManagerConfig {
            frames_in_flight: 3,
            initial_sets_per_chunk: 8,
            growth_factor: 2,
            max_total_sets_per_frame: 64,
            max_chunks_per_frame: 4,
        },
        |_| {
            next_pool_id += 1;
            Ok(next_pool_id)
        },
    )
    .unwrap();

    for case in 0..1_000u64 {
        // --- PM4 header & binary stream fuzz ---
        let raw_hdr = rng.next_u32();
        let _ = decode_type3_header(raw_hdr);
        let _ = encode_type3_header(
            rng.next_usize(20_000),
            Pm4Opcode::Nop,
            (rng.next_u32() % 4) as u8,
        );

        let stream: Vec<u32> = if case % 3 == 0 {
            // Completely arbitrary binary word stream.
            let len = rng.next_usize(32);
            (0..len).map(|_| rng.next_u32()).collect()
        } else {
            // Valid PM4 packets with random corruption/mutation/truncation.
            let mut enc = Pm4StreamEncoder::new();
            let _ = enc.nop(&[case as u32]);
            let _ = enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, &[1]);
            let _ = enc.set_context_reg(CTX_REG_COLOR_TARGET_ID, &[1]);
            let _ = enc.set_context_reg(CTX_REG_TARGET_WIDTH, &[128]);
            let _ = enc.set_context_reg(CTX_REG_TARGET_HEIGHT, &[128]);
            let _ = enc.set_context_reg(CTX_REG_PASS_CONTROL, &[1]);
            let _ = enc.set_context_reg(CTX_REG_PASS_CONTROL, &[0]);
            let mut words = enc.into_words();
            if !words.is_empty() && rng.next_u32() % 2 == 0 {
                let idx = rng.next_usize(words.len());
                words[idx] ^= 1u32 << (rng.next_u32() % 32);
            }
            if words.len() > 2 && rng.next_u32() % 3 == 0 {
                let new_len = rng.next_usize(words.len());
                words.truncate(new_len);
            }
            words
        };
        let _ = decode_pm4_stream(&stream, &resources);

        // --- PsoCache fuzz ---
        let key = PsoKey {
            vs_hash: rng.next_u64() % 16,
            fs_hash: rng.next_u64() % 16,
            cull_mode: match rng.next_u32() % 3 {
                0 => CullMode::None,
                1 => CullMode::Back,
                _ => CullMode::Front,
            },
            depth_test: rng.next_u32() % 2 == 0,
            depth_write: rng.next_u32() % 2 == 0,
            blend_mode: match rng.next_u32() % 3 {
                0 => BlendMode::Opaque,
                1 => BlendMode::AlphaBlend,
                _ => BlendMode::Additive,
            },
            color_format: rng.next_u32() % 4,
            depth_format: rng.next_u32() % 2,
        };
        let _ = key.digest_fnv1a();
        match rng.next_u32() % 4 {
            0 | 1 => {
                let fail = rng.next_u32() % 7 == 0;
                let _ = cache.get_or_compile_with(
                    key,
                    |_| {
                        if fail {
                            Err(AlError::invalid_input("fuzz", "synthetic compile fail"))
                        } else {
                            Ok(case)
                        }
                    },
                    |_, _| {},
                );
            }
            2 => {
                let _ = cache.insert_prewarmed(key, case, |_, _| {});
            }
            _ => {
                let _ = cache.get_cloned(&key);
            }
        }
        let st = cache.stats();
        assert!(st.live_entries <= st.max_entries);
        assert!(st.hit_ratio().is_finite());

        // --- DescriptorPoolRing & AdaptiveDescriptorPoolManager fuzz ---
        if case % 5 == 0 {
            ring.begin_frame(case);
            pool_mgr.begin_frame(case, case.saturating_sub(2));
            pool_mgr.mark_frame_submitted(case, case);
        }
        let req = rng.next_u32() % 32;
        let _ = ring.allocate_from_active(req);
        let err_mode = rng.next_u32() % 5;
        let _ = pool_mgr.allocate_with_recovery(
            req,
            |_, _| match err_mode {
                0 => Err(DescriptorPoolError::OutOfPoolMemory),
                1 => Err(DescriptorPoolError::FragmentedPool),
                _ => Ok(()),
            },
            |_| {
                next_pool_id += 1;
                Ok(next_pool_id)
            },
        );
    }

    cache.clear_with(|_, _| {});
    assert_eq!(cache.stats().live_entries, 0);
    pool_mgr.drain_and_destroy_with(|_| {});
}

#[test]
fn fuzz_1000_mip_streamer_drs_watchdog() {
    let mut rng = SplitMix64::new(0x0849_0004_FEED_FACEu64);
    let mut mip_mgr = MipStreamManager::new(MipStreamConfig::default()).unwrap();
    let mut drs = DynamicResolutionController::new(DrsConfig::default()).unwrap();
    let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig::default()).unwrap();
    let mut last_ts = 0.0f64;

    for case in 0..1_000u64 {
        // --- MipStreamer fuzz ---
        let w = rng.next_u32() % 4096;
        let h = rng.next_u32() % 4096;
        let mip = (rng.next_u32() & 0xFF) as u8;
        let total_mips = (rng.next_u32() & 0xFF) as u8;
        let _ = mip_level_bytes(w, h, mip);
        let _ = mip_chain_resident_bytes(w, h, total_mips, mip);
        if case % 10 == 0 {
            let cfg = MipStreamConfig {
                texture_count: rng.next_usize(16),
                mip_levels: total_mips,
                base_width: w,
                base_height: h,
                promotion_dwell_frames: rng.next_u64() % 16,
                max_demotions_per_step: rng.next_usize(8),
                max_promotions_per_step: rng.next_usize(8),
            };
            let _ = MipStreamManager::new(cfg);
        }
        let level = match rng.next_u32() % 3 {
            0 => PressureLevel::Nominal,
            1 => PressureLevel::Elevated,
            _ => PressureLevel::Critical,
        };
        let act = BudgetActuators {
            pressure_level: level,
            smoothed_utilization: 0.75,
            throttle_factor: rng.next_f32(),
            transient_aliasing_bias: 0.0,
            idle_pool_retire_aggressiveness: 0.0,
            reported_budget_clamp_ratio: 1.0,
        };
        let step = mip_mgr.step(&act, case);
        assert!(step.stats.resident_bytes <= step.stats.full_res_bytes);

        // --- DRS fuzz ---
        let bw = match rng.next_u32() % 5 {
            0 => 0,
            1 => 1,
            2 => 15,
            _ => (rng.next_u32() % 3840) + 2,
        };
        let bh = match rng.next_u32() % 5 {
            0 => 0,
            1 => 1,
            2 => 15,
            _ => (rng.next_u32() % 2160) + 2,
        };
        let vp = DrsViewport::from_scale(bw, bh, rng.next_f32());
        assert!(vp.scale.is_finite());
        assert!(vp.uv_scale[0].is_finite() && vp.uv_scale[1].is_finite());
        assert!(vp.texel_size[0].is_finite() && vp.texel_size[1].is_finite());

        if case % 15 == 0 {
            let cfg = DrsConfig {
                backing_width: bw,
                backing_height: bh,
                min_scale: rng.next_f32(),
                max_scale: rng.next_f32(),
                target_frame_time_ms: rng.next_f32(),
                ema_alpha: rng.next_f32(),
                downscale_utilization_threshold: rng.next_f32(),
                upscale_utilization_threshold: rng.next_f32(),
                upscale_dwell_frames: rng.next_u32() % 8,
                cooldown_frames: rng.next_u32() % 4,
                max_step_down: rng.next_f32(),
                max_step_up: rng.next_f32(),
            };
            if let Ok(mut c) = DynamicResolutionController::new(cfg) {
                let _ = c.update(rng.next_f32());
            }
        }
        if let Ok(rep) = drs.update(rng.next_f32()) {
            assert!(rep.viewport.scale.is_finite());
            assert_eq!(rep.image_reallocations, 0);
        }

        // --- Watchdog fuzz ---
        let ts = match rng.next_u32() % 10 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => -10.0,
            3 => last_ts - 1.0, // non-monotonic
            _ => {
                last_ts += ((rng.next_u32() % 10_000) + 1) as f64;
                last_ts
            }
        };
        let sample = MemorySample {
            timestamp_ms: ts,
            vram_used_bytes: rng.next_u64() % (16 * 1024 * 1024 * 1024),
            vram_budget_bytes: 8 * 1024 * 1024 * 1024,
            ram_working_set_bytes: rng.next_u64() % (16 * 1024 * 1024 * 1024),
            active_allocations: rng.next_u64() % 100_000,
            reuse_cache_bytes: rng.next_u64() % (512 * 1024 * 1024),
        };
        if let Ok(st) = wd.record_sample(sample, None) {
            assert!(st.slope_mib_per_min.is_finite());
            assert!(st.ram_slope_mib_per_min.is_finite());
            assert!(st.net_growth_mib.is_finite());
        }
    }
}
