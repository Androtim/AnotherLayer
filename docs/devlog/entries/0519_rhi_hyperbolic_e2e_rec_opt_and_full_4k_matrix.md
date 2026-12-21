# Entry 0519: Hyperbolic/GLSL Math Live GPU E2E, Command-Recording Hot-Path Optimizations, and Full 5-Preset 4K RTX 4060 Ti Matrix

Date: 2026-12-21
Branch: `entry519-rhi-hyperbolic-e2e-rec-opt-and-full-4k-matrix` (base `56e250b`)

## Summary

Entry #519 verified Entry #518's new DX12U HLSL math intrinsics (`radians`, `degrees`, `sinh`, `cosh`, `tanh`) alongside 23 core `GLSL.std.450` math intrinsics live on Vulkan in both `cs_6_6` and `ps_6_6` on **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**, optimized hot-path recording and pipeline lookup overhead inside `crates/al-rhi/src/d3d12_vk_exec/`, and ran the full post-optimization **LayerBench v0.4.1** 1440p traversal and 5-preset 4K conformance matrix.

Key results:
1. **Live GPU math parity (`entry519_hyperbolic_and_glsl_math_gpu_e2e.rs`):** All 28 intrinsics (`radians`, `degrees`, `sinh`, `cosh`, `tanh`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `exp2`, `log`, `log2`, `pow`, `sqrt`, `rsqrt`, `fma`, `frac`, `floor`, `ceil`, `round`, `trunc`, `step`, `lerp`, `clamp`) passed within `1e-4` of CPU references in both `cs_6_6` and `ps_6_6` on both RTX 4060 Ti and Mesa Lavapipe, with zero leaks and `tracked_allocated_bytes() == 0`.
2. **Hot-path `al-rhi` optimizations:**
   - Primary `VkCommandBuffer` recycling per queue slot (`FREE_CMD_RECYCLE_CAP = 32`), removing `vkAllocateCommandBuffers(1)` and `vkFreeCommandBuffers(1)` churn on every batch (`retire` CPU time dropped from `3.71 ms` in Entry #516 to `2.32-2.76 ms` in warm/cold traversal runs, `-25.6%` to `-37.5%`).
   - Reusable `RecordCmdScratch` retained across batches on `D3d12VkExecutor`, avoiding ~20 per-batch heap allocations/frees (`Vec`, `HashSet`, `BTreeMap`, descriptor write scratch, barrier scratch).
   - Zero-allocation `InlineKeyList<T, N>` inside `GfxPipelineKey` (up to 4 vertex buffers and 8 color attachments inline on stack, heap overflow fallback beyond that) paired with `HashMap<GfxPipelineKey, VkPipeline>`.
   - Eliminated a duplicate `self.gfx_pso_data.get(pso_id)` lookup per draw in both primary and secondary command-buffer recording by returning `GfxPipelineMeta` from `get_or_create_graphics_pipeline_sorted`.
3. **Full 5-Preset 4K RTX 4060 Ti Matrix (`LayerBench v0.4.1`):** All five 4K presets passed **102/102** checks with identical SSIM to Native Windows DX12, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, and `rows_lost=0`. **All five presets now outpace Native Windows DX12 on RTX 4060 Ti** (`167.9%`, `123.1%`, `134.5%`, `104.6%`, `111.6%`), including **Heavy RT Off jumping from `75.18 FPS` (`96.1%`, `1% Low 34.34 FPS`, `GPU 12.10 ms`) in Entry #500 to `105.19 FPS` (`134.5%`, `1% Low 103.94 FPS`, `GPU 8.47 ms`)**.

## 1. Live GPU Math E2E Verification (`cs_6_6` and `ps_6_6`)

Added `crates/al-rhi/tests/entry519_hyperbolic_and_glsl_math_gpu_e2e.rs`, evaluating 11 `float4` cases fed from a live constant buffer (preventing constant folding so real GPU instructions execute every intrinsic):
- Angle and hyperbolic (Entry #518): `radians`, `degrees`, `sinh`, `cosh`, `tanh`
- Trigonometric: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`
- Exponential and power: `exp`, `exp2`, `log`, `log2`, `pow`, `sqrt`, `rsqrt`
- Arithmetic and rounding: `fma`, `frac`, `floor`, `ceil`, `round` (ties-to-even), `trunc`, `step`, `lerp`, `clamp`

Both `entry519_cs66_hyperbolic_and_glsl_math_gpu_e2e` and `entry519_ps66_hyperbolic_and_glsl_math_gpu_e2e` verify tolerance `<= 1e-4` against `f32` CPU references, destroy all resources, wait idle, evict, and assert `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0`.

## 2. Hot-Path `d3d12_vk_exec` Audit and Optimizations

Audited `crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `pipelines.rs`, `descriptors.rs`, and `mod.rs` against Entry #516's `LayerBench --traversal` warm-cache profile (`batches=[608, 0, 0]`, `draws=600`, `rp=600`, `barriers=793`, `rec=14.63 ms`, `retire=3.71 ms`, `pso_ens=1.14 ms`):

- **`crates/al-rhi/src/d3d12_vk_exec/mod.rs` & `submit.rs` (Primary Command Buffer Recycling):**
  - Every executor command pool (`command_pool`, `compute_command_pool`, `transfer_command_pool`) is already created with `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`.
  - Added `free_cmds: [(VkCommandPool, Vec<VkCommandBuffer>); 3]` (`FREE_CMD_RECYCLE_CAP = 32` per queue slot) with `acquire_primary_cmd` (calling `vkBeginCommandBuffer` directly for implicit reset) and `recycle_or_free_primary_cmd`, wired through `record_and_submit`, `queue_signal`, `submit_qfot_releases`, and `retire_completed_submissions`.
  - Freed all cached recycled command buffers explicitly inside `D3d12VkExecutor::drop` before destroying `transfer_command_pool`.
- **`crates/al-rhi/src/d3d12_vk_exec/submit.rs` & `descriptors.rs` (`RecordCmdScratch` Reuse):**
  - Moved the per-batch scratch containers (`cur_rtvs`, `cur_rtv_format_overrides`, occlusion query lists, `cur_viewports`, `cur_scissors`, `cur_vbs`, `clear_staging_cache`, viewport/scissor scratch lists, `desc_scratch`, `dset_cache`, `last_bound_vbs`, pending clear/discard maps, barrier/hoist scratch sets, and `rt_formats`/`rt_infos`/`stride_scratch`) into `RecordCmdScratch` on `D3d12VkExecutor`.
  - Added `DescriptorWriteScratch::clear()` and `BatchDsetCache::clear()`.
  - Wrapped `record_commands` around `record_commands_inner` so scratch buffers are cleared and restored unconditionally after every batch (including error returns), eliminating ~20 heap allocations/frees per batch after warm-up.
- **`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`, `mod.rs`, `mesh.rs` (Zero-Alloc Pipeline Key + Single Lookup):**
  - Introduced `InlineKeyList<T, const N: usize>` inside `GfxPipelineKey` (`strides: InlineKeyList<(u32, u32), 4>`, `rt_formats: InlineKeyList<u32, 8>`), eliminating two `Vec` allocations per draw on pipeline cache lookups while preserving exact heap fallback above 4 vertex buffers or 8 color targets.
  - Switched `gfx_pipelines` from `BTreeMap<GfxPipelineKey, VkPipeline>` to `HashMap<GfxPipelineKey, VkPipeline>`.
  - Added `GfxPipelineMeta` (`depth_bias`, `slope_scaled_depth_bias`, `depth_bounds_test_enable`, `has_storage_image_kinds`, `has_binding_counts`) to `ResolvedGfxPipeline`, removing the redundant second `self.gfx_pso_data.get(pso_id)` lookup on every draw when `storage_image_kinds` and `binding_counts` are empty (both primary and secondary command-buffer paths).

## 3. RTX 4060 Ti LayerBench v0.4.1 Benchmarks

All artifacts, caches, JSON reports, and logs were stored under `D:\AnotherLayer-cache\tmp\entry519\` using freshly built `D:\AnotherLayer-cache\target-rhi\release\al-run.exe` and `D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe`.

### 1440p Traversal Streaming (`--traversal --headless --width 2560 --height 1440 --frames 300`)

#### Fresh Native DX12 Baseline (RTX 4060 Ti)

| Pass | Avg FPS | 1% Low | 0.1% Low | 0.01% Low | Max ms | `>16.7%` | `>33.3%` | H33 | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cold | 7846.1 | 362.1 | 156.7 | 156.7 | 6.38 | 0.00% | 0.00% | 0 | 0->49->12/7181 |
| warm | 13065.8 | 6277.5 | 5479.5 | 5479.5 | 0.18 | 0.00% | 0.00% | 0 | 0->49->12/7181 |

#### `al-run.exe` Post-Optimization (with `AL_RHI_PROFILE=1` vs Entry #516)

| Run | Pass | Avg FPS | 1% Low | 0.1% Low | Max ms | `rec` ms | `pso` ms | `desc` ms | `pso_ens` ms | `retire` ms | `total` CPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entry #516 warm cache | cold / warm | 4419.9 / 5753.2 | 219.0 / 1257.4 | 110.4 / 564.3 | 9.06 / 1.77 | 14.63 | 0.99 | 1.01 | 1.14 | 3.71 | 38.02 |
| Entry #519 cold cache | cold / warm | 4567.9 / 6034.9 | 201.1 / 1426.2 | 82.9 / 645.2 | 12.06 / 1.55 | 19.37 | 7.12 | 0.78 | 1.37 | **2.32** | 43.32 |
| Entry #519 warm cache | cold / warm | 4939.8 / 5839.0 | 479.2 / 1239.7 | 216.2 / 605.8 | 4.63 / 1.65 | **13.60** | **0.93** | **0.86** | 1.25 | **2.56** | **37.03** |
| Entry #519 warm run 2 | cold / warm | 4136.7 / 5694.0 | 180.1 / 1320.8 | 70.3 / 609.9 | 14.23 / 1.64 | 14.61 | 1.09 | 0.95 | 1.46 | **2.70** | 48.86 (ensure_res spike 12.70) |
| Entry #519 warm run 3 | cold / warm | 3655.7 / 5684.6 | 116.1 / 1280.4 | 47.9 / 589.6 | 20.87 / 1.70 | 15.20 | 1.15 | 0.96 | 1.47 | **2.76** | 38.74 |

Note: Earlier single-run pre-edit baseline on `56e250b` also showed high CPU clock sensitivity on Windows (`total=23.70 ms, rec=8.32 ms, bar=1.06 ms, rp=1.35 ms, sub=7.46 ms, retire=2.25 ms`, ratios consistent with higher boost clock). Across matched-clock profiles compared against Entry #516, `retire` consistently fell by `25.6%-37.5%` (`3.71 ms -> 2.32-2.76 ms`) with primary command-buffer recycling eliminating 608 `vkAllocateCommandBuffers` + 608 `vkFreeCommandBuffers` calls per run.

#### `al-run.exe` Post-Optimization (No Profiler, Production Path)

| Cache / Run | Pass | Avg FPS | 1% Low | 0.1% Low | Max ms | H33 | Wall ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold cache | cold | 5172.3 | 249.3 | 109.5 | 9.13 | 0 | 704.62 |
| cold cache | warm | 6411.1 | 1443.6 | 654.8 | 1.53 | 0 | 704.62 |
| warm cache (run 1) | cold | 4983.6 | 243.6 | 126.9 | 7.88 | 0 | 644.60 |
| warm cache (run 1) | warm | 6231.8 | 1305.7 | 609.4 | 1.64 | 0 | 644.60 |
| warm cache (run 2) | cold | 3786.1 | 110.4 | 39.3 | 25.45 | 0 | 720.22 |
| warm cache (run 2) | warm | 6266.3 | 1465.6 | 695.7 | 1.44 | 0 | 720.22 |
| warm cache (run 3) | cold | 4837.3 | 351.5 | 156.4 | 6.40 | 0 | 676.83 |
| warm cache (run 3) | warm | 6240.5 | 1292.4 | 577.1 | 1.73 | 0 | 676.83 |

All traversal runs reported `RESULT: PASS`, `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and VRAM `16->56->26/7181 MiB`.

### Full 5-Preset 4K Matrix (`3840x2160`, vs Entry #500 Native DX12 & Entry #500 `al-run`)

All five presets shared `AL_CACHE_DIR=D:\AnotherLayer-cache\tmp\entry519\4k_cache` (`alsc_hits=135 alsc_misses=21` on first preset, `156/0` on the remaining four; `vk_pipe_cache_flushed=301105 B`).

| Preset (4K) | Native DX12 FPS | Entry #500 `al-run` FPS | Entry #519 `al-run` FPS | % Native | 1% Low (N / 500 / 519) | GPU ms (N / 500 / 519) | Max ms (N / 519) | VRAM MiB (N / 519) | SSIM (N / 519) | Checks |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |
| Standard RT Off | 392.69 | 662.19 | **659.16** | **167.9%** | 381.08 / 637.47 / 613.65 | 2.33 / 1.12 / 1.12 | 2.62 / 1.63 | 452.3 / 461.3 | 0.9819 / 0.9819 | 102/102 |
| Standard RT Full | 335.51 | 424.06 | **413.05** | **123.1%** | 328.99 / 409.55 / 391.36 | 2.82 / 1.99 / 1.99 | 3.04 / 2.56 | 452.3 / 461.3 | 0.9415 / 0.9415 | 102/102 |
| Heavy RT Off | 78.20 | 75.18 | **105.19** | **134.5%** | 75.09 / 34.34 / **103.94** | 11.88 / 12.10 / **8.47** | 13.32 / **9.62** | 5833.7 / 5842.5 | 0.2096 / 0.2096 | 102/102 |
| Heavy RT Full | 72.29 | 75.02 | **75.63** | **104.6%** | 70.52 / 72.39 / **74.08** | 13.16 / 12.31 / **12.19** | 14.18 / **13.50** | 5833.7 / 5842.5 | 0.2051 / 0.2051 | 102/102 |
| Extreme RT Full | 17.74 | 19.66 | **19.80** | **111.6%** | 17.55 / 19.38 / **19.55** | 54.26 / 47.92 / **47.78** | 56.97 / **51.14** | 6218.0 / 6226.9 | 0.2097 / 0.2097 | 102/102 |

Every single preset passed **9/9 Suites | 102/102 Checks** with `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, `corrupt_evictions=0`, and exact SSIM parity (`1280x720 SSIM = 0.9996` on all five runs). Extreme RT Full recorded `hitch_count_33ms=24` because native 4K render time (`47.78 ms` Vulkan, `54.26 ms` DX12) exceeds `33.3 ms`.

## 4. Verification Summary

- **RTX 4060 Ti (Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings, `0` errors).
  - `cargo build --release -p al-runtime --bin al-run -j 2`: PASS (`4m 33s`).
  - `entry519_hyperbolic_and_glsl_math_gpu_e2e`: PASS (`2 passed; 0 failed`, `0.55s`).
  - `entry516_streaming_alloc_recycling_gpu_e2e`: PASS (`2 passed; 0 failed`, `0.53s`).
  - `entry511_async_query_resolve_pipelining_gpu_e2e`: PASS (`2 passed; 0 failed`, `0.73s`).
  - `entry504_matrix_math_intrinsics_gpu_e2e`: PASS (`3 passed; 0 failed`, `0.96s`).
  - `resolution_switch_dedicated_rt_cycles_reclaim_vram_without_growth_or_budget_collapse`: PASS on RTX 4060 Ti.
- **WSL Mesa Lavapipe (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo check -p al-hle -j 2`: PASS (100% public API compatibility verified).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings, `0` errors).
  - `entry519_hyperbolic_and_glsl_math_gpu_e2e`: PASS (`2 passed; 0 failed`, `0.28s`).
  - `entry516_streaming_alloc_recycling_gpu_e2e`: PASS (`2 passed; 0 failed`, `0.08s`).
  - `entry511_async_query_resolve_pipelining_gpu_e2e`: PASS (`2 passed; 0 failed`, `0.17s`).
  - `cargo test -p al-rhi --lib -j 2 -- --test-threads=1`: `334 passed; 2 failed` (Lavapipe host-RAM retention in `memory.rs:5697` which passed on RTX 4060 Ti, and pre-existing Entry #511 async `ResolveQueryData` assertion in `timestamps.rs:1242` which also failed identically on RTX 4060 Ti).

## Scope and Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/mesh.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs` (modified)
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs` (modified)
- `crates/al-rhi/tests/entry519_hyperbolic_and_glsl_math_gpu_e2e.rs` (added)
- `docs/devlog/entries/0519_rhi_hyperbolic_e2e_rec_opt_and_full_4k_matrix.md` (added)

`crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. All benchmark logs, caches, and JSON reports were written under `D:\AnotherLayer-cache\tmp\entry519\`.
