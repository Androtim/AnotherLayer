# Entry 0511: Deferred Async `ResolveQueryData` Pipelining and Per-Interval Upload Ring Hazard Tracking

Date: 2026-12-21
Branch: `entry511-d3d12-async-query-resolve-pipelining` (base `0b3f09e`)

## Summary

Entry #511 resolves the primary CPU/GPU serialization bottleneck identified in Entry #509: `LayerBench v0.4.1 --traversal` (`2560x1440`, `300` frames/pass) was already properly triple-buffered (`FRAME_SLOTS = 3`), yet `al-hle` forced `sync_wait = true` and queued synchronous whole-buffer readbacks on every `ResolveQueryData` frame, blocking in `vkWaitSemaphores` for `70.58-74.53 ms` (58-68% of total CPU time).

By enabling direct GPU-side `vkCmdCopyQueryPoolResults` into host-visible Vulkan `READBACK` buffers for 64-bit timestamps, deferring `ResolveQueryData` CPU mirroring in `al-hle` until `ID3D12Resource::Map` (or fence completion for persistently mapped readback buffers), and replacing whole-queue upload waits with per-interval byte-range hazard tracking in `al-rhi`, `sync_wait` dropped from `70.58-74.53 ms` to **`0.00 ms`** while keeping `upl_wait` at **`0.03 ms`** (zero false stalls on disjoint upload ring slices).

On **NVIDIA GeForce RTX 4060 Ti**, warm-cache `LayerBench --traversal` (`2560x1440`) warm-pass throughput rose from **`4574.0 FPS`** to **`6032.0 FPS`** (**+31.9%**), `1% low` improved from `1403.2` to `1534.1 FPS`, `0.1% low` improved from `684.1` to `766.3 FPS`, `max ms` dropped from `1.46 ms` to `1.30 ms`, and total RHI CPU time fell by **41.7%** (`103.29 ms` to `60.23 ms`) with identical real GPU timestamp readbacks (`0.0716 ms` vs `0.0720 ms`) and zero errors or leaks. Both 4K conformance presets (`standard` and `heavy`) passed **102/102 checks (9/9 suites)** cleanly.

## 1. Architecture Changes

### `crates/al-rhi/src/d3d12_vk_exec/`
- **Direct GPU timestamp resolve to host-visible `READBACK` buffers (`submit.rs`)**: For `D3D12_QUERY_TYPE_TIMESTAMP`, when `timestampValidBits >= 64`, `can_resolve_queries_on_gpu` now allows host-visible `READBACK` destinations (`device_local_only = ts_valid_bits < 64`). `vkCmdCopyQueryPoolResults(..., VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)` writes exact 64-bit timestamps directly into the host-visible Vulkan readback buffer on the GPU with the existing `TRANSFER_WRITE -> HOST_READ` barrier, leaving `pending_queries` empty so async batches return immediately. Devices with `< 64` valid timestamp bits automatically keep the masked CPU fallback path.
- **Submission timeline metadata and targeted waits (`types.rs`, `submit.rs`, `memory.rs`)**:
  - Extended `D3d12ExecBatchResult` with `submitted_queue_slot: usize` and `submitted_timeline_val: Option<u64>` (`None` when deferred on a shared `VkQueue`).
  - Added `queue_timeline_waiter(queue_slot, target_value)`, `queue_completed_timeline(queue_slot)`, `wait_queue_timeline(queue_slot, target_value)`, and `readback_buffer_slice_nowait(res_id, offset, len)` so callers wait only on the exact `(queue_slot, timeline_val)` needed (returning immediately with zero `vkWaitSemaphores` when already completed) and copy only the target byte slice from the persistently mapped Vulkan readback buffer.
- **Per-interval in-flight `UPLOAD` ring hazard tracking (`mod.rs`, `submit.rs`, `memory.rs`)**:
  - Replaced whole-queue `wait_queue_submissions` before `upload_slices` copies with `in_flight_upload_ranges: HashMap<u64, Vec<InFlightUploadRange>>` tracking `(start, end, queue_slot, timeline_val)` per buffer.
  - Added `upload_hazard_waiters(&mut self, upload_slices)` so `al-hle` can wait lock-free outside `vk_exec.lock()` only when an incoming upload slice overlaps an in-flight range. Disjoint ring-buffer slices return an empty waiter list immediately with zero GPU waits, while overlapping writes synchronize against the prior submission's exact timeline value.
  - Completed ranges are pruned automatically during `retire_completed_submissions()` and cleared in `destroy_resource()`.

### `crates/al-hle/src/d3d12_com.rs`
- **Deferred async `ResolveQueryData` readback tracking**:
  - Removed the unconditional `has_query_resolves` `sync_wait = true` trigger and whole-buffer `maybe_queue_readback` on `ResolveQueryData`.
  - Recorded per-resource `PendingAsyncReadback { queue_slot, timeline_val, offset, len }` entries in `BridgeState::pending_async_readbacks` (updating identical `(offset, len)` ring slots in place so entries stay bounded to the frame ring depth).
  - Kept `CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`, and `FillBuffer` into `READBACK` buffers synchronous and cleared any superseded async entries for that resource.
- **Range-targeted `ID3D12Resource::Map` and persistent-map fence flush**:
  - Replaced the unconditional 3-queue wait in `d3d12_res_map_impl` with `sync_pending_async_readbacks_for_map`: honors D3D12 `pReadRange` (`NULL` = full range, `End <= Begin` = no CPU read, `End > Begin` = only overlapping pending slices), waits lock-free only for matching `(queue_slot, timeline_val)` entries, and copies only the synced slices into `cpu_backing` (or placed heap).
  - Tracked active readback map refcounts (`mapped_readback_counts`) across `Map`/`Unmap` and opportunistically flushed already-completed entries without blocking in `ID3D12Fence::GetCompletedValue` and `ID3D12Fence::SetEventOnCompletion` so persistently mapped readback buffers also observe completed GPU results cleanly.
  - Cleaned up `pending_async_readbacks` and `mapped_readback_counts` on `ID3D12Resource::Release`.
- **Lock-free per-range upload hazard wait**: Replaced `wait_exec_queue_lockfree` before `execute_batch_on_queue_slices` with `wait_upload_hazards_lockfree`, eliminating per-frame queue drains when triple-buffered CBV/staging rings write disjoint slices.

## 2. Live RTX 4060 Ti Benchmarks (`LayerBench v0.4.1`)

All benchmark logs, caches, and JSON reports were stored under `D:\AnotherLayer-cache\tmp\entry511\` using release `D:\AnotherLayer-cache\target-rhi\release\al-run.exe`.

### Traversal Benchmark (`--traversal --headless --width 2560 --height 1440 --frames 300`, `AL_RHI_PROFILE=1`)

| Cache | Pass | Avg FPS (Before -> After) | 1% Low | 0.1% Low | Max ms | `avg_gpu_ms` | `sync_wait` ms | `upl_wait` ms | `total` CPU ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | cold | 3053.7 -> 2456.4 | 44.0 | 17.1 | 58.46 | 0.0738 | 74.53 -> **0.00** | 0.02 -> **0.03** | 129.27 -> **88.80** |
| cold | warm | 3845.3 -> **5211.0** (+35.5%) | 400.7 | 194.5 | 5.14 | 0.0716 | (combined) | (combined) | (combined) |
| warm | cold | 3898.5 -> 3448.8 | 96.6 | 33.9 | 29.46 | 0.0740 | 70.58 -> **0.00** | 0.02 -> **0.03** | 103.29 -> **60.23** |
| warm | warm | 4574.0 -> **6032.0** (+31.9%) | **1534.1** | **766.3** | **1.30** | 0.0716 | (combined) | (combined) | (combined) |

Full `AL_RHI_PROFILE` breakdown (`batches=[608, 0, 0]`, `draws=600`, `rp=600`, `brk_qry=600`, `barriers=793`, `cmds=753`, `writes=2400`, `push=600`):
- **Cold cache**: `CPU_ms: total=88.80 ensure_res=23.09 uav_prom=0.03 upl_wait=0.03 upl_copy=0.86 pso_ens=7.87 dpool=0.01 rec=31.91 [bar=1.67 desc=1.66 iubo=0.00 pso=9.33 rp=3.77 draw=0.00] qfot=0.03 sub=16.11 sync_wait=0.00 rb=0.02 retire=4.08`; `GPU_ms: batch_total=48.95 (n=608) rp=42.87 copy=1.28 barrier=0.04`.
- **Warm cache**: `CPU_ms: total=60.23 ensure_res=23.38 uav_prom=0.03 upl_wait=0.03 upl_copy=0.92 pso_ens=6.00 dpool=0.02 rec=12.52 [bar=1.54 desc=0.89 iubo=0.00 pso=0.80 rp=2.18 draw=0.00] qfot=0.03 sub=10.26 sync_wait=0.00 rb=0.02 retire=3.56`; `GPU_ms: batch_total=50.34 (n=608) rp=42.91 copy=1.30 barrier=0.04`.
- Both runs passed with `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `VRAM: 16->56->18/7181 MiB`.

### 4K Conformance Matrix (`--auto --res 4k --headless`)
- **`--preset standard --res 4k`**: **9/9 Suites PASS | 102/102 Checks PASS** (`43.15s`, 1280x720 `SSIM=0.9996`, 4K `SSIM=0.9819`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`).
- **`--preset heavy --res 4k`**: **9/9 Suites PASS | 102/102 Checks PASS** (`26.13s`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`).

## 3. Tests and Verification

- **New synthetic headless unit tests (`crates/al-hle/src/d3d12_com.rs`)**:
  - `entry511_async_query_readback_tests::pending_async_readback_dedup_and_range_overlap`
  - `entry511_async_query_readback_tests::map_unmap_readback_refcount_and_release_cleanup`
- **New live GPU E2E tests (`crates/al-rhi/tests/entry511_async_query_resolve_pipelining_gpu_e2e.rs`)**:
  - `entry511_triple_buffered_async_query_resolve_and_disjoint_upload_ring_gpu_e2e`: 18 pipelined triple-buffered frames (`sync_wait = false`) resolving GPU timestamps and occlusion queries directly into a `READBACK` buffer alongside disjoint `UPLOAD` CBV ring slices; verifies `upload_hazard_waiters().is_empty()`, `res.resolved_queries.is_empty()`, monotonic non-zero timestamps, exact `16` occlusion samples, zero leaks, and `tracked_allocated_bytes() == 0`.
  - `entry511_overlapping_upload_slice_hazard_waits_safely_gpu_e2e`: 16 back-to-back async (`sync_wait = false`) compute dispatches overwriting the same `[0..256)` `UPLOAD` CBV slice without manual waits; verifies exact `16/16` UAV outputs, zero corruption, zero leaks, and `tracked_allocated_bytes() == 0`.
- **Windows GNU (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)**:
  - `cargo fmt --check`: PASS.
  - `cargo clippy -p al-hle -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo test -p al-hle --lib -j 2`: PASS (`974 passed; 0 failed; 1 ignored`, `9.13s`).
  - `cargo test -p al-rhi --test entry511_async_query_resolve_pipelining_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.91s`, RTX 4060 Ti).
- **WSL (`rustc 1.100.1`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-shader-wsl`, CPU-only Mesa Lavapipe)**:
  - `cargo fmt --check`: PASS.
  - `cargo clippy -p al-hle -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo test -p al-hle --lib entry511 -j 2 -- --nocapture`: PASS (`2 passed; 0 failed`, `0.04s`).
  - `cargo test -p al-rhi --test entry511_async_query_resolve_pipelining_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.19s`, `llvmpipe (LLVM 21.1.8, 256 bits)`).

## Scope and Files Changed

- `crates/al-hle/src/d3d12_com.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/types.rs` (modified)
- `crates/al-rhi/tests/entry511_async_query_resolve_pipelining_gpu_e2e.rs` (added)
- `docs/devlog/entries/0511_d3d12_async_query_resolve_pipelining.md` (added)
