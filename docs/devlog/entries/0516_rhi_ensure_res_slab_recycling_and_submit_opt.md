# Entry 0516: Standby Slab Recycling, Fast-Path `ensure_resource`, and Zero-Allocation Timeline Submits

Date: 2026-12-21
Branch: `entry516-rhi-ensure-res-slab-recycling-and-submit-alloc-opt` (base `1ce0c24`)

## Summary

Entry #511 eliminated `sync_wait` (`70.58-74.53 ms -> 0.00 ms`) in `LayerBench v0.4.1 --traversal`, exposing the remaining dominant CPU and hitch costs inside `al-rhi`:
1. **`ensure_res` (`23.09-23.38 ms` in Entry #511; `6.81-22.05 ms` on base `1ce0c24`)**: Fine-grained `AL_RHI_PROFILE` resource counters pinpointed **`vkAllocateMemory` / `vkFreeMemory` WDDM slab churn** (`vk_alloc_ms = 17.63 ms`, `slab_new = 6`, `slab_free = 6`) as 80% of `ensure_res`. Whenever a streaming zone evicted and a 4 MiB `SlabPool` block drained to zero live allocations, `SlabPool::reclaim_completed()` immediately called `vkFreeMemory`, forcing the next zone stream to incur a fresh kernel-mode WDDM `vkAllocateMemory` (+ `vkMapMemory`) spike.
2. **`sub` (`9.81-17.66 ms` across 608 submits) and `retire` (`3.56-5.35 ms`)**: `VulkanDevice::submit_queue_timeline` allocated 5 `Vec`s per submit, `D3d12VkExecutor::submit_ready_op` allocated 2 `BTreeMap`s + 3 `Vec`s per submit, and `retire_completed_submissions` polled `vkGetSemaphoreCounterValue` on all 3 queues (including idle Compute and Copy queues) while allocating new `Vec`s on every call.

Entry #516 introduces bounded, budget-aware standby slab recycling in `SlabPool`, fast-path `ensure_resource` lookups, zero-allocation stack arrays (`<= 8` semaphores/fences with `Vec`/`BTreeMap` fallback) across timeline submission, and cached queue-tracker polling with in-place compaction in `retire_completed_submissions`.

On **NVIDIA GeForce RTX 4060 Ti** (`LayerBench v0.4.1 --traversal --headless --width 2560 --height 1440 --frames 300`):
- **`ensure_res` dropped from `23.09-23.38 ms` (Entry #511) / `6.81-22.05 ms` (base) to `1.50-2.16 ms`** (**-90.8% to -93.5% vs Entry #511**), with `slab_free = 0`, `slab_recyc = 2`, `slab_new = 4`, and `vk_alloc_ms = 0.94-1.54 ms`.
- **Total RHI CPU time (`AL_RHI_PROFILE=1`) fell from `88.80 / 60.23 ms` (Entry #511 cold/warm) to `40.61 / 38.02 ms`** (and down to `30.13-30.71 ms` in steady-state warm runs).
- **Cold-pass spikes dropped sharply**: cold-cache cold-pass `max_frame_ms` fell from `58.46 ms` (Entry #511) / `16.17 ms` (base) to **`7.93 ms`** (`0.00% > 16.7 ms`, `H33 = 0`), and cold-pass Avg FPS rose from `2456.4` (Entry #511) to **`4832.0 FPS`** (`AL_RHI_PROFILE=1`) and **`5300.5 FPS`** (warm cache, no profiler, `max_frame_ms = 3.28 ms`).
- **Both 4K conformance presets (`standard` and `heavy`) passed 102/102 checks (9/9 suites)** with exact SSIM match (`1280x720 SSIM = 0.9996`, `4K SSIM = 0.9819`), zero D3D12 errors, zero resource leaks, and `tracked_allocated_bytes() == 0` on teardown.

## 1. Architecture Changes

### `crates/al-rhi/src/d3d12_vk_exec/memory.rs` and `mod.rs`
- **Bounded, closed-loop standby slab recycling (`SlabPool::with_recycle_cap`)**:
  - Added `recycled_slabs: Vec<RecycledSlab<K, B>>` with `DEFAULT_SLAB_RECYCLE_CAP = 6` (up to 24 MiB standby) to `D3d12VkExecutor`'s `SlabPool`, while keeping `SlabPool::new()` at cap `0` for deterministic unit tests.
  - When an active slab drains to `alloc_count == 0 && pending_retire_count == 0` during `reclaim_completed()` or `destroy_resource()`, its `VkDeviceMemory` (and persistent `vkMapMemory` pointer if host-visible) is parked in `recycled_slabs` instead of immediately calling `vkFreeMemory`.
  - In `alloc_committed_memory_or_slab()`, allocation now follows a strict low-overhead order: (1) existing active slab `find_best_placement`, (2) hot standby `take_recycled_slab`, (3) `retire_completed_submissions()` + re-check only on miss (avoiding driver counter queries on slab hits), and (4) `vkAllocateMemory` with automatic standby drain and retry on `VK_ERROR_OUT_OF_DEVICE_MEMORY` / `VK_ERROR_OUT_OF_HOST_MEMORY`.
  - Explicit `evict_resources()` bypasses recycling and drains standby slabs; `trim_pools_under_pressure()` computes `adaptive_slab_recycle_cap(actuators, snapshot)` smoothly from live `VK_EXT_memory_budget` headroom (`0` when oversubscribed) and frees excess standby slabs; `Drop` calls `drain_all_backings()` which frees both active and recycled slabs with zero leaks.
- **Fast-path `ensure_resource` checks**:
  - Short-circuited `evicted_resources.contains()` and `uav_image_ids.contains()` when those sets are empty, avoiding unnecessary `BTreeSet` traversals across 12,686+ resource ensure hits.
- **Fine-grained `AL_RHI_PROFILE` resource diagnostics (`profile.rs`)**:
  - Added zero-overhead (profiler-gated) counters for `ensure_res` hits, new buffers/images, slab hits, slab recycles, new slabs, dedicated allocations, slab frees, proactive drain waits, and `vk_alloc_ms` / `vk_obj_ms` / `drain_ms`.

### `crates/al-rhi/src/vulkan.rs` and `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- **Zero-allocation stack fast path in `VulkanDevice::submit_queue_timeline`**:
  - Replaced unconditional 5-`Vec` heap allocations per `vkQueueSubmit` with stack-allocated `[VkSemaphore; 8]`, `[u64; 8]`, and `[VkFlags; 8]` arrays for the common `<= 8` wait/signal semaphore case, retaining the exact `Vec` fallback for larger batches.
- **Zero-allocation stack fast path in `D3d12VkExecutor::submit_ready_op`**:
  - Replaced per-submit `BTreeMap` fence deduplication and `Vec` semaphore assembly with stack arrays (`INLINE_FENCES = 8`) for `wait_fences.len() + extra_wait_sems.len() <= 8 && signal_fences.len() < 8`, keeping the `BTreeMap`/`Vec` fallback for `> 8` fences.
- **Cached queue-tracker polling and in-place compaction in `retire_completed_submissions`**:
  - Added `last_completed_tracker_seqs: [u64; 3]` to `D3d12VkExecutor` so `retire_completed_submissions()` skips `vkGetSemaphoreCounterValue` for any queue slot where `exec_tracker_seqs[slot] <= last_completed_tracker_seqs[slot]` (eliminating 1,216 redundant driver calls on idle Compute/Copy queues in traversal).
  - Replaced per-call `Vec::with_capacity` rebuilds of `pending_submits`, `pending_res_destroys`, and `SlabPool::pending_retires` with in-place compaction.

## 2. Live RTX 4060 Ti Benchmarks (`LayerBench v0.4.1`)

All benchmark logs and caches were stored under `D:\AnotherLayer-cache\tmp\entry516\` using release `D:\AnotherLayer-cache\target-rhi\release\al-run.exe`.

### Traversal Benchmark (`--traversal --headless --width 2560 --height 1440 --frames 300`)

#### With `AL_RHI_PROFILE=1`

| Cache | Pass | Avg FPS (Entry #511 -> Base -> Entry #516) | 1% Low | 0.1% Low | Max ms (Entry #511 -> Entry #516) | `ensure_res` ms | `sub` ms | `retire` ms | `total` CPU ms |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| cold | cold | 2456.4 -> 3481.4 -> **4832.0** | **282.0** | **126.2** | 58.46 -> **7.93** | 23.09 -> **1.50** | 16.11 -> **10.34** | 4.08 -> **3.43** | 88.80 -> **40.61** |
| cold | warm | 5211.0 -> 4496.0 -> **5929.6** | **1437.4** | **663.9** | 5.14 -> **1.51** | (combined) | (combined) | (combined) | (combined) |
| warm | cold | 3448.8 -> 3930.8 -> **4419.9** | **219.0** | **110.4** | 29.46 -> **9.06** | 23.38 -> **2.16** | 10.26 -> 11.40 (8.28-9.12 steady) | 3.56 -> 3.71 (2.59-2.86 steady) | 60.23 -> **38.02** (30.13-30.71 steady) |
| warm | warm | 6032.0 -> 4673.7 -> 5753.2 (**6445.0** steady) | 1257.4 (**1509.3**) | 564.3 (**729.4**) | 1.30 -> 1.77 (**1.37**) | (combined) | (combined) | (combined) | (combined) |

`AL_RHI_PROFILE` resource breakdown (`batches=[608, 0, 0]`, `draws=600`, `rp=600`, `barriers=793`):
- **Before (base `1ce0c24`)**: `RES: hits=12686 buf_new=35 img_new=18 slab_hit=44 slab_recyc=0 slab_new=6 ded_new=3 slab_free=6 drain_wait=0 | vk_alloc_ms=17.63 vk_obj_ms=1.32 drain_ms=0.00`
- **After (Entry #516 cold / warm)**: `RES: hits=12686 buf_new=35 img_new=18 slab_hit=44 slab_recyc=2 slab_new=4 ded_new=3 slab_free=0 drain_wait=0 | vk_alloc_ms=0.94 / 1.54 vk_obj_ms=0.14 / 0.19 drain_ms=0.00`

#### Without `AL_RHI_PROFILE` (Production Path)

| Cache | Pass | Avg FPS (Base -> Entry #516) | 1% Low (Base -> Entry #516) | 0.1% Low (Base -> Entry #516) | Max ms (Base -> Entry #516) |
| --- | --- | --- | --- | --- | --- |
| cold | cold | 4896.6 -> **4903.9** | 208.5 -> **261.8** | 86.9 -> **118.5** | 11.50 -> **8.44** |
| cold | warm | 5995.6 -> **6394.0** (+6.6%) | 1459.9 -> **1632.4** | 739.0 -> 717.6 | 1.35 -> 1.39 |
| warm | cold | 5349.4 -> 5300.5 | 460.1 -> **590.9** (+28.4%) | 191.4 -> **305.3** (+59.5%) | 5.22 -> **3.28** (-37.2%) |
| warm | warm | 5942.3 -> **6224.7** (+4.8%) | 1258.5 -> **1451.9** (+15.4%) | 624.1 -> **665.6** | 1.60 -> **1.50** |

All traversal runs passed with `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, and `rows_lost=0`.

### 4K Conformance Matrix (`--auto --res 4k --headless`)
- **`--preset standard --res 4k`**: **9/9 Suites PASS | 102/102 Checks PASS** (`14.77s`, 1280x720 `SSIM=0.9996`, 4K `SSIM=0.9819`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`).
- **`--preset heavy --res 4k`**: **9/9 Suites PASS | 102/102 Checks PASS** (`20.56s`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`).

## 3. Tests and Verification

- **New live GPU E2E tests (`crates/al-rhi/tests/entry516_streaming_alloc_recycling_gpu_e2e.rs`)**:
  - `entry516_multi_zone_streaming_slab_recycling_and_zero_leak_gpu_e2e`: Streams 12 sequential zones (1 MiB device-local buffer + 256x256 RGBA8 texture + 512 KiB upload buffer) with async GPU copy verification, rolling destruction, and retirement; verifies standby slab parking (`recycled_slab_stats().0 > 0`), standby slab reuse across incoming zones, closed-loop `trim_pools_under_pressure()` drainage under oversubscribed VRAM budget, and clean zero-leak teardown (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).
  - `entry516_timeline_submit_inline_and_large_fence_batch_gpu_e2e`: Exercises both the `<= 8` stack-inline timeline submission path (with duplicate wait/signal fence deduplication) and the `> 8` fallback path (10 distinct timeline fences waited and signaled in a single batch), verifying exact completed values and `tracked_allocated_bytes() == 0`.
- **Windows GNU (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)**:
  - `cargo fmt --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo test -p al-rhi --test entry516_streaming_alloc_recycling_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.41s`, RTX 4060 Ti).
  - `cargo test -p al-rhi --test entry511_async_query_resolve_pipelining_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.48s`, RTX 4060 Ti).
  - `cargo test -p al-rhi --lib slab -j 2 -- --nocapture --test-threads=1`: PASS (`5 passed; 0 failed`, `0.16s`).
- **WSL (`rustc 1.100.1`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-shader-wsl`, CPU-only Mesa Lavapipe)**:
  - `cargo fmt --check`: PASS.
  - `cargo check -p al-hle -j 2`: PASS (100% public API compatibility verified).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo test -p al-rhi --test entry516_streaming_alloc_recycling_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.09s`, Mesa Lavapipe).
  - `cargo test -p al-rhi --lib slab -j 2 -- --nocapture --test-threads=1`: PASS (`5 passed; 0 failed`, `0.18s`).

## Scope and Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/memory.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/profile.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs` (modified)
- `crates/al-rhi/src/vulkan.rs` (modified)
- `crates/al-rhi/tests/entry516_streaming_alloc_recycling_gpu_e2e.rs` (added)
- `docs/devlog/entries/0516_rhi_ensure_res_slab_recycling_and_submit_opt.md` (added)
