//! Entry #506: Live GPU E2E verification for partial byte-range upload slicing in
//! `D3d12VkExecutor::execute_batch_on_queue_slices`.
//!
//! Verifies that writing disjoint byte ranges into a persistent host-visible `UPLOAD` ring
//! buffer across multiple batches without re-uploading untouched regions preserves both newly
//! written slices and untouched bytes intact on both hardware Vulkan (RTX 4060 Ti) and WSL
//! Mesa Lavapipe, with zero leaked resources.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecQueueKind, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecUploadSlice, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry506")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry506_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry506 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry506] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

#[test]
fn entry506_upload_range_slicing_preserves_disjoint_ring_regions_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("disjoint_ring") else {
        return;
    };

    const RING_ID: u64 = 1001;
    const DST_A_ID: u64 = 1002;
    const DST_B_ID: u64 = 1003;
    const DST_GAP_ID: u64 = 1004;
    const RING_SIZE: u64 = 4 * 1024 * 1024; // 4 MiB ring buffer
    const SLICE_LEN: usize = 256;
    const OFF_A: u64 = 0x1000;
    const OFF_GAP: u64 = 0x8_0000;
    const OFF_B: u64 = 0x20_0000;

    let resources = [
        D3d12ExecResourceSpec {
            id: RING_ID,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: RING_SIZE,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: DST_A_ID,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: SLICE_LEN as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: DST_B_ID,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: SLICE_LEN as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: DST_GAP_ID,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: SLICE_LEN as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pattern_a: Vec<u8> = (0..SLICE_LEN)
        .map(|i| (i.wrapping_mul(3) ^ 0xA5) as u8)
        .collect();
    let pattern_b: Vec<u8> = (0..SLICE_LEN)
        .map(|i| (i.wrapping_mul(7) ^ 0x5A) as u8)
        .collect();
    let pattern_gap: Vec<u8> = vec![0xCC; SLICE_LEN];

    // Seed sentinel bytes in gap region first so later partial uploads must leave it intact.
    exec.execute_batch_on_queue_slices(
        D3d12ExecQueueKind::Direct,
        &resources,
        &[D3d12ExecUploadSlice::new(RING_ID, OFF_GAP, &pattern_gap)],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        true,
        None,
    )
    .expect("seed gap slice");

    // Batch 1: upload only OFF_A and copy to DST_A.
    let res1 = exec
        .execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[D3d12ExecUploadSlice::new(RING_ID, OFF_A, &pattern_a)],
            &[(DST_A_ID, SLICE_LEN)],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: DST_A_ID,
                dst_offset: 0,
                src_id: RING_ID,
                src_offset: OFF_A,
                num_bytes: SLICE_LEN as u64,
            }],
            &[],
            &[],
            true,
            None,
        )
        .expect("batch 1 slice A");
    assert_eq!(res1.readback_buffers[0].1, pattern_a);

    // Batch 2: upload only OFF_B (must NOT disturb OFF_A or OFF_GAP).
    let res2 = exec
        .execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[D3d12ExecUploadSlice::new(RING_ID, OFF_B, &pattern_b)],
            &[(DST_B_ID, SLICE_LEN)],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: DST_B_ID,
                dst_offset: 0,
                src_id: RING_ID,
                src_offset: OFF_B,
                num_bytes: SLICE_LEN as u64,
            }],
            &[],
            &[],
            true,
            None,
        )
        .expect("batch 2 slice B");
    assert_eq!(res2.readback_buffers[0].1, pattern_b);

    // Batch 3: zero uploads, read back all three disjoint regions from the ring buffer.
    let res3 = exec
        .execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[
                (DST_A_ID, SLICE_LEN),
                (DST_B_ID, SLICE_LEN),
                (DST_GAP_ID, SLICE_LEN),
            ],
            &[],
            &[],
            &[
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: DST_A_ID,
                    dst_offset: 0,
                    src_id: RING_ID,
                    src_offset: OFF_A,
                    num_bytes: SLICE_LEN as u64,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: DST_B_ID,
                    dst_offset: 0,
                    src_id: RING_ID,
                    src_offset: OFF_B,
                    num_bytes: SLICE_LEN as u64,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: DST_GAP_ID,
                    dst_offset: 0,
                    src_id: RING_ID,
                    src_offset: OFF_GAP,
                    num_bytes: SLICE_LEN as u64,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("batch 3 verify all disjoint slices");

    let by_id = |id: u64| {
        res3.readback_buffers
            .iter()
            .find(|(rid, _)| *rid == id)
            .expect("readback present")
            .1
            .as_slice()
    };
    assert_eq!(by_id(DST_A_ID), pattern_a.as_slice());
    assert_eq!(by_id(DST_B_ID), pattern_b.as_slice());
    assert_eq!(by_id(DST_GAP_ID), pattern_gap.as_slice());

    // Batch 4: partial sub-range overwrite inside OFF_A leaves surrounding bytes untouched.
    let patch: Vec<u8> = vec![0x77; 32];
    let mut expected_a = pattern_a.clone();
    expected_a[64..96].copy_from_slice(&patch);
    let res4 = exec
        .execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[D3d12ExecUploadSlice::new(RING_ID, OFF_A + 64, &patch)],
            &[(DST_A_ID, SLICE_LEN)],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: DST_A_ID,
                dst_offset: 0,
                src_id: RING_ID,
                src_offset: OFF_A,
                num_bytes: SLICE_LEN as u64,
            }],
            &[],
            &[],
            true,
            None,
        )
        .expect("batch 4 partial overwrite");
    assert_eq!(res4.readback_buffers[0].1, expected_a);

    for id in [RING_ID, DST_A_ID, DST_B_ID, DST_GAP_ID] {
        exec.destroy_resource(id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    assert!(exec.materialized_ids().0.is_empty());
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
