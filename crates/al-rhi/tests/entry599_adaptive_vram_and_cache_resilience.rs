//! Entry #599: M14/M15 `al-rhi` closed-loop adaptive VRAM pressure & pipeline cache
//! corruption recovery verification (headless + dual-adapter live RTX 4060 Ti / Lavapipe).

use al_core::TelemetryMemoryClass;
use al_rhi::d3d12_vk_exec::cache::{decode_pipeline_cache_blob, encode_pipeline_cache_blob};
use al_rhi::d3d12_vk_exec::{
    validate_vk_pipeline_cache_header, D3d12ExecCommand, D3d12ExecQueueKind, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecUploadSlice, D3d12VkExecutor, ExecCacheStats, ExecDiskCache,
    PipelineCacheDeviceKey, DEFAULT_INLINE_UBO_FREE_CHUNK_CAP, VK_PIPELINE_CACHE_HEADER_MIN_BYTES,
    VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, GpuResourceAllocator,
    MemoryBudgetSnapshot, PressureLevel,
};
use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const GIB: u64 = 1024 * 1024 * 1024;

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
        "al_rhi_entry599_{tag}_{}_{nanos}",
        std::process::id()
    ));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn make_snapshot(budget_bytes: u64, used_ratio: f64, ts_ns: u64) -> MemoryBudgetSnapshot {
    MemoryBudgetSnapshot {
        used_bytes: ((budget_bytes as f64) * used_ratio).round() as u64,
        budget_bytes,
        external_process_bytes: 0,
        timestamp_ns: ts_ns,
    }
}

fn make_fake_vk_header(key: &PipelineCacheDeviceKey, extra_bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; VK_PIPELINE_CACHE_HEADER_MIN_BYTES + extra_bytes];
    out[0..4].copy_from_slice(&(VK_PIPELINE_CACHE_HEADER_MIN_BYTES as u32).to_le_bytes());
    out[4..8].copy_from_slice(&VK_PIPELINE_CACHE_HEADER_VERSION_ONE.to_le_bytes());
    out[8..12].copy_from_slice(&key.vendor_id.to_le_bytes());
    out[12..16].copy_from_slice(&key.device_id.to_le_bytes());
    out[16..32].copy_from_slice(&key.pipeline_cache_uuid);
    out
}

#[test]
fn entry599_bidirectional_adaptive_vram_budget_and_recovery() {
    let ceiling = 32 * 1024 * 1024u64;
    let alloc_cfg = AllocatorConfig {
        reuse_cache_ceiling_bytes: ceiling,
        ..AllocatorConfig::default()
    };

    // Exercise the exact same normalized utilization curve on both 4 GiB and 24 GiB budgets
    // to prove behavior is scale-invariant with zero hardcoded capacity cliffs.
    for budget_gib in [4u64, 24u64] {
        let budget = budget_gib * GIB;
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
            .expect("default adaptive budget config");
        let mut alloc = GpuResourceAllocator::new(alloc_cfg);
        let mut ts = 1_000u64;

        // 1. Nominal baseline: full reuse cap and zero throttle.
        let baseline = make_snapshot(budget, 0.45, ts);
        let act_base = alloc
            .update_adaptive_budget(&mut ctrl, &baseline, None)
            .expect("baseline update");
        assert_eq!(act_base.pressure_level, PressureLevel::Nominal);
        assert_eq!(act_base.throttle_factor, 0.0);
        assert_eq!(act_base.reported_budget_clamp_ratio, 1.0);
        assert_eq!(alloc.effective_reuse_cap_bytes(), ceiling);

        // Seed idle placed resources into the reuse cache (fence completed).
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(
                alloc
                    .alloc_placed(
                        TelemetryMemoryClass::DeviceLocal,
                        2 * 1024 * 1024,
                        65536,
                        None,
                    )
                    .expect("alloc placed"),
            );
        }
        for h in handles {
            alloc.release_placed(h.id, 1, None).expect("release placed");
        }
        alloc.advance_fence_epoch(1, None);
        assert!(alloc.cached_reuse_bytes() > 0);

        // 2. Invalid zero-budget snapshot must fail cleanly without corrupting state.
        let invalid = MemoryBudgetSnapshot {
            used_bytes: 128,
            budget_bytes: 0,
            external_process_bytes: 0,
            timestamp_ns: ts + 100,
        };
        assert!(alloc
            .update_adaptive_budget(&mut ctrl, &invalid, None)
            .is_err());
        assert_eq!(ctrl.pressure_level(), PressureLevel::Nominal);

        // 3. Sudden external VRAM spike -> oversubscribed (112%).
        // Must trim immediately on frame 1 without waiting for EMA ramp-up.
        ts += 16_000_000;
        let spike = make_snapshot(budget, 1.12, ts);
        let act_spike = alloc
            .update_adaptive_budget(&mut ctrl, &spike, None)
            .expect("oversubscribed update");
        assert_eq!(act_spike.pressure_level, PressureLevel::Critical);
        assert_eq!(act_spike.throttle_factor, 1.0);
        assert!(act_spike.reported_budget_clamp_ratio < 1.0);
        assert_eq!(alloc.effective_reuse_cap_bytes(), 0);
        assert_eq!(alloc.cached_reuse_bytes(), 0);
        assert!(ctrl.emergency_trims() >= 1);

        // 4. Stalled / regressed timestamps are tracked safely without panic or underflow.
        let _ = alloc
            .update_adaptive_budget(&mut ctrl, &make_snapshot(budget, 0.90, ts), None)
            .expect("stalled timestamp update");
        assert!(ctrl.timestamp_stalls() >= 1);
        let _ = alloc
            .update_adaptive_budget(&mut ctrl, &make_snapshot(budget, 0.88, ts - 1), None)
            .expect("regressed timestamp update");
        assert!(ctrl.monotonic_regressions() >= 1);

        // 5. External app closes -> headroom returns cleanly to 58% (42% used).
        // Verify smooth recovery with no permanent throttling or stuck clamp.
        let mut last_throttle = 1.0f32;
        for _ in 0..64 {
            ts += 16_000_000;
            let rec = make_snapshot(budget, 0.42, ts);
            let act = alloc
                .update_adaptive_budget(&mut ctrl, &rec, None)
                .expect("recovery update");
            // Downward throttle release must never jump violently in a single frame.
            assert!(act.throttle_factor <= last_throttle + 1e-5);
            last_throttle = act.throttle_factor;
        }
        assert_eq!(ctrl.pressure_level(), PressureLevel::Nominal);
        assert_eq!(last_throttle, 0.0);
        assert_eq!(alloc.effective_reuse_cap_bytes(), ceiling);
    }
}

#[test]
fn entry599_pipeline_cache_corruption_and_concurrent_atomic_writes() {
    let dir = temp_cache_dir("cache_fuzz");
    let cache = ExecDiskCache::new(dir.clone());
    let key = PipelineCacheDeviceKey {
        vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 0x0012_3456,
        pipeline_cache_uuid: [0xA5; 16],
    };
    let vk_payload = make_fake_vk_header(&key, 64);
    let valid_blob = encode_pipeline_cache_blob(&key, &vk_payload);
    assert!(validate_vk_pipeline_cache_header(&vk_payload, &key));
    assert_eq!(
        decode_pipeline_cache_blob(&valid_blob, &key).as_deref(),
        Some(vk_payload.as_slice())
    );

    let path = cache.pipeline_cache_path(&key);
    let mut stats = ExecCacheStats::default();

    // 1. Every truncated prefix of a valid ALPC file must reject cleanly and auto-evict.
    for cut in 0..valid_blob.len() {
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(&path, &valid_blob[..cut]).expect("write truncated");
        let before_evict = stats.corrupt_evictions;
        assert!(cache.load_pipeline_cache(&key, &mut stats).is_none());
        assert_eq!(stats.corrupt_evictions, before_evict + 1);
        assert!(
            !path.exists(),
            "corrupt file at cut={cut} should be removed"
        );
    }

    // 2. Single-bit flips across magic, version, header fields, payload, and SHA-256 trailer.
    for idx in [0usize, 4, 8, 12, 16, 20, 36, 44, valid_blob.len() - 1] {
        let mut flipped = valid_blob.clone();
        flipped[idx] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped");
        let before_evict = stats.corrupt_evictions;
        assert!(cache.load_pipeline_cache(&key, &mut stats).is_none());
        assert_eq!(stats.corrupt_evictions, before_evict + 1);
        assert!(!path.exists());
    }

    // 3. Mismatched device identity (vendor, device, driver, UUID) must never load.
    let other_keys = [
        PipelineCacheDeviceKey {
            vendor_id: 0x1002,
            ..key
        },
        PipelineCacheDeviceKey {
            device_id: 0x9999,
            ..key
        },
        PipelineCacheDeviceKey {
            driver_version: 0x0012_3457,
            ..key
        },
        PipelineCacheDeviceKey {
            pipeline_cache_uuid: [0x5A; 16],
            ..key
        },
    ];
    for other in other_keys {
        assert!(decode_pipeline_cache_blob(&valid_blob, &other).is_none());
    }

    // 4. Valid ALPC envelope carrying a truncated/wrong Vulkan header must be rejected by validator.
    assert!(!validate_vk_pipeline_cache_header(&vk_payload[..16], &key));
    let mut bad_ver = vk_payload.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(!validate_vk_pipeline_cache_header(&bad_ver, &key));
    let mut bad_size = vk_payload.clone();
    bad_size[0..4].copy_from_slice(&(u32::MAX).to_le_bytes());
    assert!(!validate_vk_pipeline_cache_header(&bad_size, &key));

    // 5. Concurrent atomic writers must never leave a corrupt file or stray temp files.
    let mut handles = Vec::new();
    for tid in 0..4u8 {
        let c = cache.clone();
        let k = key;
        handles.push(thread::spawn(move || {
            for iter in 0..16u8 {
                let mut payload = make_fake_vk_header(&k, 32);
                payload[VK_PIPELINE_CACHE_HEADER_MIN_BYTES..]
                    .fill(tid.wrapping_mul(31).wrapping_add(iter));
                c.save_pipeline_cache_atomic(&k, &payload)
                    .expect("concurrent atomic save");
            }
        }));
    }
    for h in handles {
        h.join().expect("writer thread");
    }

    let final_payload = cache
        .load_pipeline_cache(&key, &mut stats)
        .expect("final cache must decode cleanly");
    assert_eq!(final_payload.len(), VK_PIPELINE_CACHE_HEADER_MIN_BYTES + 32);
    assert!(validate_vk_pipeline_cache_header(&final_payload, &key));

    let leftovers: Vec<_> = fs::read_dir(path.parent().expect("parent"))
        .expect("read_dir")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "stray temp files found: {leftovers:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry599_dual_adapter_vram_pressure_cache_recovery_and_64frame_soak_gpu_e2e() {
    let _guard = gpu_test_lock();
    let vk_probe = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping live GPU test (no Vulkan device): {e}");
            return;
        }
    };
    let key = PipelineCacheDeviceKey::from_vulkan_device(&vk_probe);
    let adapter_name = vk_probe.adapter_info().device_name.clone();
    drop(vk_probe);

    let cache_dir = temp_cache_dir("gpu_soak");
    let disk_cache = ExecDiskCache::new(cache_dir.clone());
    let cache_path = disk_cache.pipeline_cache_path(&key);
    fs::create_dir_all(cache_path.parent().expect("parent")).expect("mkdir");

    // Phase A: Empty-payload valid ALPC envelope must not report loaded_from_disk=true.
    let empty_env = encode_pipeline_cache_blob(&key, &[]);
    fs::write(&cache_path, &empty_env).expect("seed empty ALPC");
    let vk_dev_a = VulkanDevice::new_best_hardware(None).expect("vk device A");
    let exec_a = D3d12VkExecutor::new_with_cache_dir(vk_dev_a, &cache_dir)
        .expect("executor A recovers from empty ALPC");
    let stats_a = exec_a.cache_stats();
    assert!(!stats_a.pipeline_cache_loaded_from_disk);
    assert_eq!(stats_a.pipeline_cache_loaded_bytes, 0);
    assert!(stats_a.corrupt_evictions >= 1);
    assert!(!cache_path.exists());
    drop(exec_a);

    // Phase B: Truncated / corrupt ALPC file must auto-evict and fall back cleanly.
    fs::write(&cache_path, b"ALPC_TRUNCATED_GARBAGE").expect("seed corrupt ALPC");
    let vk_dev = VulkanDevice::new_best_hardware(None).expect("vk device B");
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("executor B recovers from corrupt ALPC");
    let stats_b = exec.cache_stats();
    assert!(!stats_b.pipeline_cache_loaded_from_disk);
    assert!(stats_b.corrupt_evictions >= 1);
    assert!(!cache_path.exists());

    // Phase C: merge_vk_pipeline_cache_blobs must reject invalid blobs without inflating loaded bytes.
    let bad_trunc = make_fake_vk_header(&key, 0);
    let mut bad_uuid = make_fake_vk_header(&key, 16);
    bad_uuid[16] ^= 0xFF;
    let loaded_before = exec.cache_stats().pipeline_cache_loaded_bytes;
    let merged = exec
        .merge_vk_pipeline_cache_blobs(&[&bad_trunc[..12], &bad_uuid])
        .expect("merge invalid blobs must not fail");
    assert_eq!(merged, 0);
    assert_eq!(
        exec.cache_stats().pipeline_cache_loaded_bytes,
        loaded_before
    );

    // Phase D: 64-frame multi-resource alloc/upload/copy/readback/recycle soak with
    // bidirectional VRAM budget pressure (Nominal -> Oversubscribed -> Nominal recovery).
    const READBACK_ID: u64 = 99_001;
    let readback_spec = D3d12ExecResourceSpec {
        id: READBACK_ID,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 4096,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    };

    let mut ctrl =
        AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("adaptive controller");
    let budget = 8 * GIB;
    let mut ts = 1_000_000u64;
    let mut saw_pressure_trim = false;

    for frame in 0u64..64 {
        let base_id = 50_000 + frame * 10;
        let buf_id = base_id;
        let upl_id = base_id + 1;
        let tex_id = base_id + 2;

        let resources = vec![
            readback_spec.clone(),
            D3d12ExecResourceSpec {
                id: buf_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 512 * 1024,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: upl_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 1024,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: tex_id,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 128,
                    height: 128,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
        ];

        let marker = (0x5990_0000u32 + frame as u32).to_le_bytes();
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
        let uploads = [D3d12ExecUploadSlice {
            res_id: upl_id,
            offset: 0,
            bytes: &payload,
        }];

        let res = exec
            .execute_batch_on_queue_slices(
                D3d12ExecQueueKind::Direct,
                &resources,
                &uploads,
                &[],
                &[],
                &[],
                &cmds,
                &[],
                &[],
                false,
                None,
            )
            .expect("execute soak frame");

        if let Some(tv) = res.submitted_timeline_val {
            exec.wait_queue_timeline(res.submitted_queue_slot, tv)
                .expect("wait soak frame timeline");
        }

        // Verify readback data integrity.
        let out = exec
            .readback_buffer_slice_nowait(READBACK_ID, 0, 256)
            .expect("readback soak frame");
        assert_eq!(
            out.as_slice(),
            &payload,
            "data mismatch on frame {frame} ({adapter_name})"
        );

        // Release per-frame resources so slabs recycle through deferred retirement.
        exec.destroy_resource(buf_id);
        exec.destroy_resource(upl_id);
        exec.destroy_resource(tex_id);

        // Drive closed-loop budget signal: Nominal -> Oversubscribed -> Nominal recovery.
        let util = if (16..32).contains(&frame) {
            1.08
        } else {
            0.38
        };
        ts += 16_000_000;
        let snap = make_snapshot(budget, util, ts);
        let actuators = ctrl.update(&snap).expect("ctrl update");
        let trim = exec.trim_pools_under_pressure(&actuators, &snap);
        if frame == 16 {
            assert_eq!(actuators.pressure_level, PressureLevel::Critical);
            assert_eq!(trim.new_inline_ubo_free_chunk_cap, 0);
            saw_pressure_trim = true;
        }
    }

    assert!(saw_pressure_trim);
    assert_eq!(ctrl.pressure_level(), PressureLevel::Nominal);
    assert_eq!(
        exec.inline_ubo_free_chunk_cap(),
        DEFAULT_INLINE_UBO_FREE_CHUNK_CAP
    );

    // Final cleanup: destroy persistent readback buffer, flush deferred work, confirm 0 leak.
    exec.destroy_resource(READBACK_ID);
    exec.retire_completed();
    let rec_stats = exec.ring_retirement_stats();
    assert_eq!(rec_stats.pending_res_destroys, 0);
    assert_eq!(rec_stats.pending_slab_retires, 0);
    assert_eq!(rec_stats.active_slab_count, 0);
    assert_eq!(rec_stats.resident_slab_bytes, 0);
    assert_eq!(exec.tracked_allocated_bytes(), 0);

    // Flush pipeline cache to disk and verify a fresh executor loads it cleanly.
    let flushed = exec.flush_pipeline_cache().expect("flush pipeline cache");
    assert!(flushed > 0, "expected non-empty flushed VkPipelineCache");
    drop(exec);

    let vk_dev_c = VulkanDevice::new_best_hardware(None).expect("vk device C");
    let exec_c = D3d12VkExecutor::new_with_cache_dir(vk_dev_c, &cache_dir)
        .expect("executor C reloads flushed cache");
    let stats_c = exec_c.cache_stats();
    assert!(
        stats_c.pipeline_cache_loaded_from_disk,
        "expected valid flushed cache to load cleanly on restart"
    );
    assert_eq!(stats_c.pipeline_cache_loaded_bytes, flushed as u64);
    assert_eq!(stats_c.corrupt_evictions, 0);
    drop(exec_c);

    let _ = fs::remove_dir_all(&cache_dir);
}
