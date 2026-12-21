//! Entry #516: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for
//! standby slab recycling, deferred retirement during multi-zone streaming,
//! budget-driven slab trimming, and stack-inline + >8 fallback timeline submits.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecQueueKind, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecUploadSlice, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "al_rhi_entry516_{tag}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn entry516_multi_zone_streaming_slab_recycling_and_zero_leak_gpu_e2e() {
    let _guard = gpu_test_lock();
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping live GPU test (no Vulkan device): {e}");
            return;
        }
    };
    let cache_dir = temp_cache_dir("slab_recycle");
    let mut exec =
        D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("create D3d12VkExecutor");

    // Persistent readback buffer for validating real GPU copies across recycled zones.
    const READBACK_ID: u64 = 90_001;
    let readback_spec = D3d12ExecResourceSpec {
        id: READBACK_ID,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 4096,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    };

    let mut observed_recycled_standby = false;
    let mut observed_recycled_reuse = false;

    // Stream 12 zones sequentially, keeping at most 1 active zone at a time so
    // each destroyed zone drains its 4 MiB device-local/host-visible slabs into
    // standby and the next zone reuses them without vkAllocateMemory churn.
    let mut live_zone_ids: Vec<u64> = Vec::new();
    for zone in 0u64..12 {
        let base_id = 1000 + zone * 10;
        let buf_id = base_id;
        let upl_id = base_id + 1;
        let tex_id = base_id + 2;

        let resources = vec![
            readback_spec.clone(),
            D3d12ExecResourceSpec {
                id: buf_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 1024 * 1024, // 1 MiB device-local (slab-backed)
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: upl_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 512 * 1024, // 512 KiB upload (host-visible slab-backed)
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: tex_id,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 256,
                    height: 256,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
        ];

        let marker = (0x5160_0000u32 + zone as u32).to_le_bytes();
        let mut payload = [0u8; 256];
        for chunk in payload.chunks_exact_mut(4) {
            chunk.copy_from_slice(&marker);
        }

        let cmds = vec![
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: buf_id,
                dst_offset: 0,
                src_id: upl_id,
                src_offset: 0,
                num_bytes: 256,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: READBACK_ID,
                dst_offset: 0,
                src_id: buf_id,
                src_offset: 0,
                num_bytes: 256,
            },
        ];

        // Destroy previous zone's resources before streaming the next zone so
        // emptied slabs park in standby and are reused by the incoming zone.
        for old_id in live_zone_ids.drain(..) {
            exec.destroy_resource(old_id);
        }
        exec.retire_completed();
        let (rec_before_alloc, rec_bytes) = exec.recycled_slab_stats();
        if rec_before_alloc > 0 {
            assert!(rec_bytes > 0);
            observed_recycled_standby = true;
        }

        let res = exec
            .execute_batch_on_queue_slices(
                D3d12ExecQueueKind::Direct,
                &resources,
                &[D3d12ExecUploadSlice {
                    res_id: upl_id,
                    offset: 0,
                    bytes: &payload,
                }],
                &[],
                &[],
                &[],
                &cmds,
                &[],
                &[],
                false,
                None,
            )
            .expect("zone streaming async batch");

        let (rec_after_alloc, _) = exec.recycled_slab_stats();
        if rec_before_alloc > 0 && rec_after_alloc < rec_before_alloc {
            observed_recycled_reuse = true;
        }

        // Wait for this zone's copy to complete and verify GPU-copied bytes.
        if let Some(tv) = res.submitted_timeline_val {
            exec.wait_queue_timeline(res.submitted_queue_slot, tv)
                .expect("wait zone timeline");
        }
        let rb = exec
            .readback_buffer_slice_nowait(READBACK_ID, 0, 16)
            .expect("readback zone marker");
        assert_eq!(&rb[0..4], &marker, "zone {zone} GPU copy marker mismatch");

        live_zone_ids.extend_from_slice(&[buf_id, upl_id, tex_id]);
    }

    assert!(
        observed_recycled_standby,
        "expected emptied slabs to enter standby recycle pool during zone streaming"
    );
    assert!(
        observed_recycled_reuse,
        "expected subsequent zones to reuse standby recycled slabs"
    );

    // Destroy all remaining live resources and retire.
    for id in live_zone_ids.drain(..) {
        exec.destroy_resource(id);
    }
    exec.destroy_resource(READBACK_ID);
    exec.retire_completed();

    // Standby slabs should exist until trimmed under pressure or executor Drop.
    let (standby_before_trim, _) = exec.recycled_slab_stats();
    assert!(
        standby_before_trim > 0,
        "expected standby recycled slabs after full zone drain"
    );

    // Closed-loop trim under oversubscribed VRAM budget must drain standby slabs to 0.
    let tight_snap = MemoryBudgetSnapshot {
        used_bytes: 600 * 1024 * 1024,
        budget_bytes: 512 * 1024 * 1024,
        external_process_bytes: 0,
        timestamp_ns: 0,
    };
    let tight_act = BudgetActuators {
        pressure_level: PressureLevel::Critical,
        smoothed_utilization: 1.17,
        throttle_factor: 1.0,
        transient_aliasing_bias: 1.0,
        idle_pool_retire_aggressiveness: 1.0,
        reported_budget_clamp_ratio: 0.75,
    };
    let trim_stats = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    assert!(trim_stats.reclaimed_slab_count >= standby_before_trim);
    assert_eq!(exec.recycled_slab_stats(), (0, 0));

    let ring = exec.ring_retirement_stats();
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry516_timeline_submit_inline_and_large_fence_batch_gpu_e2e() {
    let _guard = gpu_test_lock();
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping live GPU test (no Vulkan device): {e}");
            return;
        }
    };
    let cache_dir = temp_cache_dir("timeline_submit");
    let mut exec =
        D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("create D3d12VkExecutor");

    // Create 10 timeline fences to exercise BOTH the <=8 stack-inline path and the >8 fallback.
    for fid in 1u64..=10 {
        exec.create_fence(fid, 0).expect("create fence");
    }

    // 1) Inline fast path (<=8): signal fences 1..=3 with duplicate fence 1 (max value 5).
    exec.execute_batch_on_queue_slices(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[(1, 2), (2, 3), (1, 5), (3, 4)],
        false,
        None,
    )
    .expect("inline signal batch");

    // Wait on deduplicated fences 1..=3 on the inline path and signal fence 4 = 7.
    exec.execute_batch_on_queue_slices(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[(1, 3), (1, 5), (2, 3), (3, 4)],
        &[(4, 7)],
        false,
        None,
    )
    .expect("inline wait+signal batch");
    exec.fence_wait_cpu(4, 7).expect("wait fence 4");
    assert_eq!(exec.fence_completed_value(1).unwrap(), 5);
    assert_eq!(exec.fence_completed_value(2).unwrap(), 3);
    assert_eq!(exec.fence_completed_value(3).unwrap(), 4);
    assert_eq!(exec.fence_completed_value(4).unwrap(), 7);

    // 2) >8 fallback path: signal all 10 fences in one batch, then wait on all 10 in the next.
    let sig_10: Vec<(u64, u64)> = (1u64..=10).map(|fid| (fid, 100 + fid)).collect();
    exec.execute_batch_on_queue_slices(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &sig_10,
        false,
        None,
    )
    .expect("large >8 signal batch");

    exec.execute_batch_on_queue_slices(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &sig_10,
        &[(10, 200)],
        false,
        None,
    )
    .expect("large >8 wait batch");
    exec.fence_wait_cpu(10, 200).expect("wait fence 10");
    for fid in 1u64..=9 {
        assert_eq!(exec.fence_completed_value(fid).unwrap(), 100 + fid);
    }
    assert_eq!(exec.fence_completed_value(10).unwrap(), 200);
    assert_eq!(exec.tracked_allocated_bytes(), 0);

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
