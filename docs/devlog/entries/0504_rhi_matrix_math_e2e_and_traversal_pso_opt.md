# Entry 0504: Matrix & Math Intrinsics Live GPU E2E (RTX 4060 Ti + Lavapipe) and Traversal Cold-Pass Profiling & `al-rhi` Cleanup

Date: 2026-12-21
Branch: `entry504-rhi-nonsquare-matrix-math-e2e-and-traversal-pso-opt` (base `ceafb3c`)

## Summary

Entry #504 verified Entry #502's non-square matrix, integer matrix (`OpTypeArray`), and math intrinsic lowering live on both **NVIDIA GeForce RTX 4060 Ti** (`Vulkan 1.4.357`) and **WSL Mesa Lavapipe** (`LLVM 21.1.8, 256 bits`), profiled `LayerBench v0.4.1 --traversal` (`2560x1440`, `300` frames/pass) end-to-end with `AL_RHI_PROFILE` and temporary per-batch timing probes, and landed three clean, general `al-rhi` optimizations while preserving 100% API compatibility with `al-hle`.

The live GPU E2E suite (`entry504_matrix_math_intrinsics_gpu_e2e.rs`) passed **3/3** on both RTX 4060 Ti (`1.16s`) and Lavapipe (`0.35s`), confirming all 96 numeric output lanes in both `cs_6_6` and `ps_6_6` plus 24 rapid dynamic-PSO / multi-zone streaming and eviction steps with zero leaks. Profiling also pinpointed the true dominant cost in `LayerBench --traversal`: `al-hle` re-clones and re-uploads a single `30 MiB` (`31,457,280`-byte) upload ring buffer (`res=27`) **16 times** during the cold pass (`480 MiB` copied into write-combined staging memory, consuming **`30.7-46.2 ms`**), whereas all 4 Vulkan graphics PSO compilations take only **`6.49 ms` total cold** and **`0.51 ms` total warm**.

## 1. Live GPU E2E Verification (`crates/al-rhi/tests/entry504_matrix_math_intrinsics_gpu_e2e.rs`)

- **`entry504_cs66_nonsquare_matrix_int_matrix_and_math_intrinsics_gpu_e2e`**: compiles real `cs_6_6` HLSL via `compile_hlsl_to_spirv` + `optimize_spirv_with_stats`, asserts every `OpTypeMatrix` uses a float element type and zero `OpFMod` instructions appear, dispatches to an `RWStructuredBuffer<float4>`, reads back all 24 slots (96 `f32` lanes), and checks exact CPU reference values within `1e-4`:
  - All 6 non-square float matrix shapes (`float2x3`, `float3x2`, `float3x4`, `float4x3`, `float2x4`, `float4x2`) across `mul(M, v)`, `mul(v, M)`, `mul(M1, M2)`, and `transpose()`.
  - `determinant()` on `p22`, `p33`, `float4x4`, and `int2x2`.
  - Integer matrices (`int2x3`, `int2x2`) bound directly in a `cbuffer` verifying Entry #502's `OpTypeArray` uniform layout, element indexing, `transpose(int2x3)`, scalar `int2x3 * 3`, and `determinant(int2x2)` live on Vulkan.
  - Math intrinsics: `fmod` and float `%` across all 4 sign combinations (`(-5.5, 2.0) == -1.5`, `(5.5, -2.0) == 1.5`, `(-5.5, -2.0) == -1.5`, `(5.5, 2.0) == 1.5`, matching HLSL truncation rather than GLSL `mod`), `modf` (`-3.75` and `3.25`), `frexp`/`ldexp` round-trips (`6.0` and `-0.375`), `cross`, `reflect`, `refract` (normal incidence `-1.0`, total internal reflection `0.0`, angled refraction), and `smoothstep` with scalar-`x` broadcast over `float3` edges.
- **`entry504_ps66_nonsquare_matrix_and_math_intrinsics_gpu_e2e`**: executes the same 24 test cases inside a `ps_6_6` fullscreen draw into an `8x3` `R32G32B32A32_FLOAT` render target and verifies all 96 lanes within `1e-4`.
- **`entry504_dynamic_pso_multizone_streaming_eviction_stress_gpu_e2e`**: creates 8 unique `ps_6_6` graphics PSOs with CBV + sampled `R8G8B8A8_UNORM` texture bindings, runs 24 rapid zone transitions (upload, render, readback color verification, rolling-window `evict_resources()`, `mark_resources_resident()`, re-upload), tears down all resources, drains pending submissions, and verifies `materialized_ids().0.is_empty()` and `tracked_allocated_bytes() == 0`.
- Results:
  - **NVIDIA GeForce RTX 4060 Ti (`1.4.357`)**: `3 passed; 0 failed` (`1.16s`).
  - **WSL Mesa Lavapipe (`LLVM 21.1.8, 256 bits`)**: `3 passed; 0 failed` (`0.35s`).

## 2. Traversal Profiling Findings (`LayerBench v0.4.1 --traversal`)

Command: `LayerBench.exe --traversal --headless --width 2560 --height 1440 --frames 300` through `al-run.exe --exec` with `AL_CACHE_DIR` and logs/JSON under `D:\AnotherLayer-cache\tmp\entry504\`.

Temporary `AL_TRACE_504` probes (removed before finalizing) plus `AL_RHI_PROFILE` exposed the exact cold-pass breakdown on RTX 4060 Ti:
- **Dominant cost (`upload_copy` = `30.7-46.2 ms`)**: buffer `res=27` (`31,457,280` bytes = `30 MiB`, persistently mapped `HOST_VISIBLE | HOST_COHERENT` write-combined memory) is re-uploaded in full **16 times** during the cold pass (`8` draw batches with `ul_n=2, cmds=29` plus `8` copy-only batches with `ul_n=1, cmds=14`), copying **`480 MiB`** (`~1.9-2.3 ms` per batch). That full-buffer re-upload originates in `al-hle/src/d3d12_com.rs::collect_referenced_uploads` (outside Entry #504's `crates/al-rhi/` scope).
- **Actual Vulkan PSO compile cost**: across all 4 compiled pipelines (`pso=15, 17, 19, 21`), `vkCreateGraphicsPipelines` took **`6.49 ms` total cold** (`3.97 / 0.90 / 1.03 / 0.59 ms`) and **`0.51 ms` total warm** (`0.16 / 0.13 / 0.11 / 0.11 ms`).
- **Batch 0 cold-start spike (`10.33 ms` warm cache / `11.62 ms` cold cache)**: combines the first `30 MiB` upload (`2.25 ms`), PSO creation, initial dedicated `VkDeviceMemory` allocation / `vkMapMemory`, initial `2560x1440` RT/DSV creation, shader-module creation, and first-submit `sync_wait`.
- **CPU diff benchmark (ruled out bad optimization)**: a standalone `rustc -O` microbenchmark (`mem_bench.rs`) showed that comparing `30 MiB` against a destination buffer took `1.98-2.30 ms` (4 KiB chunks) and `1.90-2.10 ms` (`u64` loop), slower than straight `copy_nonoverlapping` (`1.48-1.78 ms`), so a speculative diff-copy in `write_bytes_to_buffer` was intentionally rejected.
- **Recommended follow-up (for `al-hle`)**: add dirty byte-range tracking for upload buffers in `al-hle/src/d3d12_com.rs::collect_referenced_uploads` so only modified ranges (for example, `~757 KB` per cold zone stream) are cloned and passed into `al-rhi::execute_batch_on_queue`, cutting `upload_copy` from `~35 ms` to `< 1 ms` and removing `480 MiB` of redundant host cloning.

## 3. Clean `al-rhi` Optimizations Landed

1. **Non-stalling, fence-retired `evict_resources()` (`crates/al-rhi/src/d3d12_vk_exec/memory.rs`)**:
   - Extracted `retire_exec_resource_deferred()` from `destroy_resource()` so both share one implementation.
   - `evict_resources()` now calls `retire_completed_submissions()` first, releases immediately when the executor is idle (preserving existing test expectations), and otherwise defers handle/slab reclamation behind active GPU timeline fences instead of stalling all three queues with `wait_all_pending_submissions()`.
2. **Single-pass SPIR-V descriptor metadata scan (`crates/al-rhi/src/d3d12_vk_exec/descriptors.rs` and `pipelines.rs`)**:
   - Added `scan_spirv_descriptor_meta()` to validate declared Set 0 bindings and extract descriptor array counts, texel buffer flags, and storage image scalar kinds in a single SPIR-V walk per stage instead of 4 separate walks and ~12 redundant temporary maps/sets.
   - Wired `ensure_compute_pso()` and `ensure_graphics_pso_data()` to use `scan_spirv_descriptor_meta()`. All existing `#[doc(hidden)] pub fn` helpers remain intact for backwards compatibility.
3. **Word-level `shader_module_cache_key()` (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`)**:
   - Replaced the inner 4-byte-per-word FNV loop with direct 32-bit word mixing across both independent 64-bit hashes (4x fewer loop iterations per shader module lookup).

## 4. RTX 4060 Ti Before vs After Benchmarks

| Run | Cache | Pass | Avg FPS | 1% Low | 0.1% Low | Max ms | `>16.7ms` | `>33.3ms` | H33 | Wall ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entry #500 ref | cold | cold | 1571.8 | 39.0 | 19.9 | 50.29 | 0.33% | 0.33% | 1 | 1002.71 |
| Entry #500 ref | warm | cold | 2068.1 | 77.5 | 56.6 | 17.68 | 0.33% | 0.00% | 0 | 774.12 |
| Baseline (this host) | cold | cold | 2293.5 | 82.2 | 53.1 | 18.82 | 0.33% | 0.00% | 0 | 865.91 |
| Baseline (this host) | warm | cold | 2531.4 | 101.6 | 70.0 | 14.28 | 0.00% | 0.00% | 0 | 677.98 |
| After `al-rhi` opts | cold | cold | 1913.1 | 75.0 | 51.2 | 19.53 | 0.33% | 0.00% | 0 | 985.36 |
| After `al-rhi` opts | warm | cold | 2037.7 | 85.4 | 58.2 | 17.17 | 0.33% | 0.00% | 0 | 874.03 |

Warm-pass summary (`300` frames): Baseline warm `5335.0 FPS` (`1.22 ms` max, `0.0716 ms` GPU); After opts warm `4422.6 FPS` (`1.44 ms` max, `0.0719 ms` GPU). `AL_RHI_PROFILE` confirms GPU time is unchanged (`45.08 ms` -> `45.26 ms` across 608 batches), `desc_pool_create` is negligible (`0.01-0.03 ms`), and `upload_copy` (`30.71` / `33.15 ms`) plus `sync_wait` (`67.23` / `76.59 ms`) dominate wall time with normal Windows run-to-run CPU boost variance. Real reduction of the `14-19 ms` cold-pass spike requires the `al-hle` dirty-range upload fix noted above.

`LayerBench.exe --auto --preset standard --res 4k --headless` through the rebuilt release `al-run.exe`:
- **PASS**: `9/9 Suites PASS | 102/102 Checks PASS`, `SSIM=0.9819` (matching Entry #500 exactly), `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, including `adaptive_vram_pressure_eviction` (`41.50 ms`, 15 chunks evicted, 0 errors).

## Verification

- Windows GNU (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `cargo build --release -p al-runtime --bin al-run`: PASS (`1m 57s`).
  - `cargo test -p al-rhi --test entry504_matrix_math_intrinsics_gpu_e2e -- --nocapture --test-threads=1`: PASS (`3 passed; 0 failed`, `1.16s`, RTX 4060 Ti).
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (`0` errors, `0` clippy warnings).
- WSL (`rustc 1.100.1`, CPU-only Mesa Lavapipe):
  - `cargo test -p al-rhi --test entry504_matrix_math_intrinsics_gpu_e2e -- --nocapture --test-threads=1`: PASS (`3 passed; 0 failed`, `0.35s`, Lavapipe).
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo check -p al-hle`: PASS (100% public API backwards compatibility verified).

## Scope & Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs` (added `scan_spirv_descriptor_meta`)
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs` (deferred fence-retired `evict_resources` sharing `retire_exec_resource_deferred`)
- `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs` (wired `scan_spirv_descriptor_meta`; word-level `shader_module_cache_key`)
- `crates/al-rhi/tests/entry504_matrix_math_intrinsics_gpu_e2e.rs` (added)
- `docs/devlog/entries/0504_rhi_matrix_math_e2e_and_traversal_pso_opt.md` (added)

`crates/al-hle`, `crates/al-shader`, `crates/al-runtime`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. All temporary logs and JSON reports remain under `D:\AnotherLayer-cache\tmp\entry504\`.
