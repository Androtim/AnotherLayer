//! Live Mesa Lavapipe E2E verification for closed-loop bidirectional VRAM budget
//! adaptation, oversubscription emergency trimming, hysteresis stability, and
//! non-stalling deferred destruction / pool trimming.
//!
//! Skips gracefully on headless CI runners without a Vulkan ICD or `VK_EXT_memory_budget`.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, TelemetryMemoryClass};
use al_rhi::d3d12_vk_exec::D3d12VkExecutor;
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, GpuResourceAllocator,
    GraphicsDevice, MemoryBudgetSnapshot, MipStreamConfig, MipStreamManager, PressureLevel,
    VulkanStreamingConfig, VulkanStreamingEngine, DEFAULT_INLINE_UBO_FREE_CHUNK_CAP,
};

fn test_recorder(label: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        label,
        "AnotherLayer",
        "local",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn lavapipe_adaptive_vram_budget_streaming_pool_trim_and_recovery() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_adaptive_vram] SKIP: no Vulkan ICD available");
        return;
    };
    if !dev.adapter_info().capabilities.memory_budget {
        eprintln!(
            "[e2e_adaptive_vram] SKIP: {} does not expose VK_EXT_memory_budget",
            dev.adapter_info().device_name
        );
        return;
    }

    // 1. Live VK_EXT_memory_budget probe must be non-zero and monotonically timestamped.
    let live_s0 = dev
        .query_memory_budget()
        .expect("live VK_EXT_memory_budget query 0");
    let live_s1 = dev
        .query_memory_budget()
        .expect("live VK_EXT_memory_budget query 1");
    assert!(
        live_s0.is_valid() && live_s1.is_valid(),
        "live Vulkan heap budget must be non-zero"
    );
    assert!(
        live_s0.timestamp_ns >= 1 && live_s1.timestamp_ns >= live_s0.timestamp_ns,
        "memory-budget timestamps must be strictly non-decreasing ({} -> {})",
        live_s0.timestamp_ns,
        live_s1.timestamp_ns
    );

    let budget_bytes = live_s1.budget_bytes;
    let nominal_used = (budget_bytes / 2).max(1);
    let mut ts = live_s1.timestamp_ns;

    let mut ctrl =
        AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("adaptive controller");
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
        reuse_cache_ceiling_bytes: 8 * 1024 * 1024,
        ..AllocatorConfig::default()
    });
    let mut mips = MipStreamManager::new(MipStreamConfig::default()).expect("mip stream manager");
    let rec = test_recorder("adaptive-vram-streaming-e2e");

    let mut streaming = VulkanStreamingEngine::new(
        &dev,
        VulkanStreamingConfig {
            reuse_pool_base_cap_bytes: 8 * 1024 * 1024,
            ..VulkanStreamingConfig::default()
        },
        Some(&rec),
    )
    .expect("vulkan streaming engine");

    // 2. Establish nominal baseline and populate fence-completed reuse pools on CPU + live Vulkan.
    ts = ts.saturating_add(16_000_000);
    let nominal_snap = MemoryBudgetSnapshot {
        used_bytes: nominal_used,
        budget_bytes,
        external_process_bytes: 0,
        timestamp_ns: ts,
    };
    let a_nom = alloc
        .update_adaptive_budget(&mut ctrl, &nominal_snap, Some(&rec))
        .expect("nominal budget update");
    assert_eq!(a_nom.pressure_level, PressureLevel::Nominal);
    assert_eq!(alloc.effective_reuse_cap_bytes(), 8 * 1024 * 1024);

    let mut ids = Vec::new();
    for _ in 0..4 {
        let h = alloc
            .alloc_placed(
                TelemetryMemoryClass::TransientAliased,
                2 * 1024 * 1024,
                64 * 1024,
                Some(&rec),
            )
            .expect("alloc placed");
        ids.push(h.id);
    }
    for id in ids {
        alloc
            .release_placed(id, 1, Some(&rec))
            .expect("release placed");
    }
    alloc.advance_fence_epoch(1, Some(&rec));
    assert_eq!(alloc.cached_reuse_bytes(), 8 * 1024 * 1024);

    let completed = streaming.completed_fence().expect("completed fence");
    let b1 = streaming
        .acquire_placed_buffer(1024 * 1024, Some(&rec))
        .expect("acquire vk block 1");
    let b2 = streaming
        .acquire_placed_buffer(1024 * 1024, Some(&rec))
        .expect("acquire vk block 2");
    streaming
        .retire_placed_buffer(b1, completed, Some(&rec))
        .expect("retire vk block 1");
    streaming
        .retire_placed_buffer(b2, completed, Some(&rec))
        .expect("retire vk block 2");
    assert!(streaming.stats().reuse_pool_cached_bytes >= 2 * 1024 * 1024);

    let _ = mips.step(&a_nom, 0);
    assert_eq!(mips.stats().mip0_resident_count, 16);

    // 3. Sudden external VRAM spike (heapUsage > heapBudget oversubscription) on top of live budget.
    ts = ts.saturating_add(16_000_000);
    let oversub_used = budget_bytes.saturating_add((budget_bytes / 5).max(1));
    let oversub_snap = MemoryBudgetSnapshot {
        used_bytes: oversub_used,
        budget_bytes,
        external_process_bytes: budget_bytes / 2,
        timestamp_ns: ts,
    };
    assert!(oversub_snap.is_oversubscribed());

    let a_crit = alloc
        .update_adaptive_budget(&mut ctrl, &oversub_snap, Some(&rec))
        .expect("oversubscription update");
    assert_eq!(a_crit.pressure_level, PressureLevel::Critical);
    assert_eq!(a_crit.throttle_factor, 1.0);
    assert_eq!(ctrl.emergency_trims(), 1);
    assert_eq!(alloc.effective_reuse_cap_bytes(), 0);
    assert_eq!(alloc.cached_reuse_bytes(), 0);

    let freed_vk_bytes = streaming
        .apply_adaptive_actuators(&a_crit, &oversub_snap, Some(&rec))
        .expect("apply critical actuators to live Vulkan streaming pool");
    assert!(
        freed_vk_bytes >= 2 * 1024 * 1024,
        "oversubscription must free live idle VkDeviceMemory slabs (freed {freed_vk_bytes})"
    );
    assert_eq!(streaming.stats().reuse_pool_cached_bytes, 0);

    let mut frame = 1u64;
    for _ in 0..4 {
        let _ = mips.step(&a_crit, frame);
        frame += 1;
    }
    assert_eq!(mips.stats().mip0_resident_count, 0);
    assert!(mips.stats().evicted_bytes > 0);

    // 4. Zero-budget and u64::MAX edge cases never panic or wipe state.
    let zero_snap = MemoryBudgetSnapshot {
        used_bytes: u64::MAX,
        budget_bytes: 0,
        external_process_bytes: 0,
        timestamp_ns: ts,
    };
    assert!(alloc
        .update_adaptive_budget(&mut ctrl, &zero_snap, Some(&rec))
        .is_err());
    let zero_freed = streaming
        .apply_adaptive_actuators(&a_crit, &zero_snap, Some(&rec))
        .expect("zero budget ignored safely");
    assert_eq!(zero_freed, 0);

    // 5. External app exits -> full smooth bidirectional recovery back to nominal capacity.
    let mut final_act = a_crit;
    for _ in 0..64 {
        ts = ts.saturating_add(16_000_000);
        let rec_snap = MemoryBudgetSnapshot {
            used_bytes: nominal_used,
            budget_bytes,
            external_process_bytes: 0,
            timestamp_ns: ts,
        };
        final_act = alloc
            .update_adaptive_budget(&mut ctrl, &rec_snap, Some(&rec))
            .expect("recovery update");
        let _ = streaming
            .apply_adaptive_actuators(&final_act, &rec_snap, Some(&rec))
            .expect("recovery streaming update");
        let _ = mips.step(&final_act, frame);
        frame += 1;
    }
    assert_eq!(final_act.pressure_level, PressureLevel::Nominal);
    assert_eq!(final_act.throttle_factor, 0.0);
    assert_eq!(alloc.effective_reuse_cap_bytes(), 8 * 1024 * 1024);
    assert_eq!(streaming.stats().reuse_pool_cap_bytes, 8 * 1024 * 1024);
    assert_eq!(mips.stats().mip0_resident_count, 16);
    assert_eq!(mips.stats().evicted_bytes, 0);
}

#[test]
fn lavapipe_adaptive_vram_budget_executor_non_stalling_trim_and_recovery() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_adaptive_vram] SKIP: no Vulkan ICD available");
        return;
    };
    if !dev.adapter_info().capabilities.memory_budget {
        eprintln!(
            "[e2e_adaptive_vram] SKIP: {} does not expose VK_EXT_memory_budget",
            dev.adapter_info().device_name
        );
        return;
    }

    let live_s0 = dev
        .query_memory_budget()
        .expect("live VK_EXT_memory_budget query");
    assert!(live_s0.is_valid());
    let budget_bytes = live_s0.budget_bytes;
    let nominal_used = (budget_bytes / 2).max(1);
    let mut ts = live_s0.timestamp_ns;

    let mut ctrl =
        AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("adaptive controller");
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    // Nominal baseline: full idle inline-UBO / staging chunk cap retained.
    ts = ts.saturating_add(16_000_000);
    let nominal_snap = MemoryBudgetSnapshot {
        used_bytes: nominal_used,
        budget_bytes,
        external_process_bytes: 0,
        timestamp_ns: ts,
    };
    let a_nom = ctrl.update(&nominal_snap).expect("nominal update");
    let trim_nom = exec.trim_pools_under_pressure(&a_nom, &nominal_snap);
    assert_eq!(
        trim_nom.new_inline_ubo_free_chunk_cap,
        DEFAULT_INLINE_UBO_FREE_CHUNK_CAP
    );

    // Oversubscription spike: non-stalling trim drops idle chunk cap immediately to 0.
    ts = ts.saturating_add(16_000_000);
    let oversub_snap = MemoryBudgetSnapshot {
        used_bytes: budget_bytes.saturating_add((budget_bytes / 4).max(1)),
        budget_bytes,
        external_process_bytes: budget_bytes / 2,
        timestamp_ns: ts,
    };
    let a_crit = ctrl.update(&oversub_snap).expect("oversub update");
    assert_eq!(a_crit.pressure_level, PressureLevel::Critical);
    let trim_crit = exec.trim_pools_under_pressure(&a_crit, &oversub_snap);
    assert_eq!(trim_crit.new_inline_ubo_free_chunk_cap, 0);
    assert_eq!(exec.inline_ubo_free_chunk_cap(), 0);

    // Zero-budget snapshot preserves current cap safely without panicking.
    let zero_snap = MemoryBudgetSnapshot {
        used_bytes: u64::MAX,
        budget_bytes: 0,
        external_process_bytes: 0,
        timestamp_ns: ts,
    };
    let trim_zero = exec.trim_pools_under_pressure(&a_crit, &zero_snap);
    assert_eq!(trim_zero.new_inline_ubo_free_chunk_cap, 0);

    // Full bidirectional recovery returns cap smoothly to default ceiling.
    for _ in 0..48 {
        ts = ts.saturating_add(16_000_000);
        let rec_snap = MemoryBudgetSnapshot {
            used_bytes: nominal_used,
            budget_bytes,
            external_process_bytes: 0,
            timestamp_ns: ts,
        };
        let act = ctrl.update(&rec_snap).expect("recovery update");
        let _ = exec.trim_pools_under_pressure(&act, &rec_snap);
    }
    assert_eq!(
        exec.inline_ubo_free_chunk_cap(),
        DEFAULT_INLINE_UBO_FREE_CHUNK_CAP
    );

    // Live budget query continues reporting monotonic valid snapshots after trimming cycles.
    let live_after = exec
        .vk_device()
        .query_memory_budget()
        .expect("live query after recovery");
    assert!(live_after.is_valid());
    assert!(live_after.timestamp_ns >= live_s0.timestamp_ns);
}
