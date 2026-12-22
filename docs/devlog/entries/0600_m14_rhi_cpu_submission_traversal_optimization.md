# Entry 0600: M14 `al-rhi` CPU Command-Recording & Submission Optimization on 1440p Traversal

Date: 2026-12-22
Branch: `entry600-m14-rhi-cpu-submission-traversal-optimization` (base `26f9552`)

## Summary

Profiled `D3d12VkExecutor` on the frozen `LayerBench v0.4.1` 1440p traversal streaming workload (`--traversal --headless --width 2560 --height 1440 --frames 300`, RTX 4060 Ti) using `AL_RHI_PROFILE`, then eliminated the top CPU overhead sources inside `crates/al-rhi/src/d3d12_vk_exec/` without skipping any barriers, validation checks, draws, or descriptor updates.

Key results (3 warm runs each, RTX 4060 Ti, same session):
- **Warm Avg FPS (unprofiled):** `5,775.6` -> **`6,782.6` (+17.4%)** (peak `6,986.4`)
- **Warm 1% Low FPS (unprofiled):** `1,277.4` -> **`1,553.3` (+21.6%)** (peak `1,697.2`)
- **Warm 0.1% Low FPS (unprofiled):** `587.7` -> **`697.5` (+18.7%)** (peak `801.0`)
- **Cold Avg FPS (unprofiled):** `4,774.9` -> **`5,878.4` (+23.1%)**
- **Total wall time:** `721.85 ms` -> **`611.91 ms` (-109.94 ms, -15.2%)**
- **4K `Heavy RT Full` integrity:** **9/9 Suites PASS | 102/102 Checks PASS**, `0` leaks, `0` errors, exact frame SHA-256 parity (`c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94`)

## What Changed

All changes stay strictly inside `crates/al-rhi/src/d3d12_vk_exec/` (0 external crates, 0 shortcuts):

1. **Zero-allocation submission and FIFO retirement (`mod.rs`, `submit.rs`):**
   - Added a borrowed `submit_or_defer_parts` / `submit_ready_op_parts` fast path so direct submissions no longer call `wait_fences.to_vec()` and `signal_fences.to_vec()` on every batch (only allocates when a submission must actually wait behind another queued op on a shared `VkQueue`).
   - Removed redundant `vkGetSemaphoreCounterValue` driver calls inside `submit_ready_op_parts` when signaling timeline fences: `self.fences` is strictly private and already maintains the monotonic high-water mark (`last_submitted`) across both CPU and GPU signals.
   - Switched `pending_submits` from `Vec` to `VecDeque` so completed FIFO submissions pop from the front in `O(1)` instead of shifting the vector (`Vec::remove(0)`), while still scanning tail entries when cross-queue completions finish out of order.
   - Precomputed `queue_is_shared: [bool; 3]` once at executor creation via `resolve_queue` instead of resolving queues four times per submit, and guarded the deferred resource-destroy unblocking scan with `pending_res_destroys_blocked`.
2. **Zero-allocation barrier, query-reset, and clear bookkeeping (`memory.rs`, `barriers.rs`, `timestamps.rs`, `submit.rs`):**
   - Added `GpuImageRes::for_each_layout_run` with a zero-allocation fast path when an image shares a uniform layout across all subresources, and switched all four hot barrier callers in `barriers.rs` to use it (`collect_layout_runs` is now `#[cfg(test)]`).
   - Added reusable `ResetQueryScratch` inside `RecordCmdScratch` so `reset_batch_queries_before_pass` reuses heap storage across batches instead of allocating fresh `BTreeMap`, `Vec`, and `BTreeSet` containers on every batch with queries.
   - Removed the redundant entry `RecordCmdScratch::clear()` call (scratch state is always cleared on exit and starts empty).
   - Guarded `queue_pending_rtv_clear` and `queue_pending_dsv_clear` with an allocation-free overlap check so non-overlapping clears do not collect a temporary `Vec<ClearSubresourceKey>`.
   - Moved `self.start_instant.elapsed()` in `record_end_query` strictly into the software timestamp fallback branch so hardware timestamp paths never query the host clock.
3. **Faster internal lookup tables and 1-slot PSO cache (`mod.rs`, `pipelines.rs`, `memory.rs`, `descriptors.rs`, `submit.rs`):**
   - Added a compact internal `FxHasher` / `FxHashMap` / `FxHashSet` (Fibonacci hash, zero external crates) for hot `u64`-keyed and `ImageViewKey`-keyed tables: `buffers`, `images`, `fences`, `query_heaps`, `gfx_pso_data`, `cmp_pipelines`, `gfx_pipelines`, `uav_image_ids`, `GpuImageRes::views`, `last_bound_vbs`, and `RecordCmdScratch` barrier-hoist scratch sets.
   - Added a 1-slot `LastGfxPipeHit` cache on `D3d12VkExecutor` for `get_or_create_graphics_pipeline_sorted` to skip `InlineKeyList` construction and map probing on repeated consecutive draw configurations, cleanly invalidated inside `invalidate_graphics_pso`.
4. **Unit test coverage (`mod.rs`):**
   - Added `entry600_fast_path_edge_cases` testing `FxHasher`/`FxHashMap` boundary keys and byte tails (`0..=17`), `for_each_layout_run` exact parity with `collect_layout_runs` (uniform, split-mip, merged-layer, empty ranges), `ResetQueryScratch::clear()` reuse without stale entries, and `LastGfxPipeHit` key matching.

## Before vs After (1440p Traversal, 3-Run Means)

Hardware: NVIDIA GeForce RTX 4060 Ti (`1.4.357`), idle at `0 %` before each run. All logs, JSON reports, captures, and caches live under `D:\AnotherLayer-cache\bench-600\`.

| Metric | Baseline (3-run avg) | Round 1 (3-run avg) | Round 2 Final (3-run avg) | Delta (Final vs Baseline) |
| --- | ---: | ---: | ---: | ---: |
| Cold Avg FPS (unprofiled) | 4,774.9 | 5,065.0 | **5,878.4** | **+23.1%** |
| Warm Avg FPS (unprofiled) | 5,775.6 | 6,276.1 | **6,782.6** | **+17.4%** |
| Warm 1% Low FPS (unprofiled) | 1,277.4 | 1,431.1 | **1,553.3** | **+21.6%** |
| Warm 0.1% Low FPS (unprofiled) | 587.7 | 650.6 | **697.5** | **+18.7%** |
| Total wall ms (unprofiled) | 721.85 | 631.43 | **611.91** | **-15.2%** |
| `record_commands` CPU ms | 14.09 | 13.14 | **11.62** | **-17.5%** |
| `rec_barrier` CPU ms | 1.88 | 1.63 | **1.50** | **-20.3%** |
| `rec_descriptor` CPU ms | 0.88 | 0.83 | **0.74** | **-16.0%** |
| `rec_pso_lookup` CPU ms | 1.05 | 0.88 | **0.75** | **-28.2%** |
| `rec_render_pass` CPU ms | 2.46 | 2.44 | **2.20** | **-10.7%** |
| `queue_submit` CPU ms | 11.60 | 11.20 | **10.20** | **-12.0%** |
| `retire` CPU ms | 2.60 | 2.54 | **2.34** | **-10.0%** |
| `execute_batch_total` CPU ms* | 45.55 | 35.46 | **33.88** | **-25.6%** (-11.1% vs clean 38.11 ms) |
| `gpu_ms.batch_total` (608 batches) | 49.11 | 48.99 | **48.89** | ~0% (identical work) |

*Note: Baseline profiled Run 2 included a single `27.59 ms` OS/driver spike in `ensure_resources`; excluding that outlier, clean baseline Runs 1 and 3 averaged `38.11 ms` total (`ensure_resources` = `1.92 ms`). GPU work stayed unchanged (`49.11` vs `48.89 ms`, `600` draws, `600` render passes, `793` barriers emitted, `600` push descriptor sets, `2400` descriptor writes).

## 4K `Heavy RT Full` Fidelity Check

- Command: `LayerBench.exe --auto --preset heavy --vram-target 80% --res 4k --rt full`
- Result: **9/9 Suites PASS | 102/102 Checks PASS**, `75.9 FPS`, `1% Low 74.2`, `gpu=12.22 ms`, `SSIM=0.2051`
- Telemetry: `hle_errors=0`, `live_com_leaked=0`, `rows_lost=0`, `corrupt_evictions=0`, `vk_pipe_cache_flushed=301119 B`
- Frame SHA-256: `c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94` (exact match)

## Strict File Disjointness

Only touched:
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/src/d3d12_vk_exec/barriers.rs`
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`
- `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`
- `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs`
- `docs/devlog/entries/0600_m14_rhi_cpu_submission_traversal_optimization.md`

Did not touch `wsi_presenter.rs`, `window*`, `keyboard*`, `crates/al-hle/`, `crates/al-runtime/`, `crates/al-shader/`, `crates/al-loader/`, `Cargo.toml`, or `Cargo.lock`.

## Verification Summary

- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --lib -q`: **303 passed; 0 failed** (58.70s).
- **WSL Mesa Lavapipe** (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --lib -q`: **357 passed; 0 failed; 1 ignored** (5.66s).
- **Policy & Devlog** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):
  - `cargo run -p xtask -- policy`: **PASS** (1,177 files scanned).
  - `cargo run -p xtask -- devlog-check`: **PASS** (48 progress/trace files validated).
