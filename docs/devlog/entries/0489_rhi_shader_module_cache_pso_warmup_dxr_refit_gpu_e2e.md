# Entry #489: RHI `VkShaderModule` Content-Hash Cache, Persisted `VkPipelineCache` Reuse, and Live DXR/Mesh/MSAA E2E Verification

**Date:** 2026-12-21
**Branch:** `entry489-rhi-shader-module-cache-pso-warmup-dxr-refit-gpu-e2e` (base `3f5e901`)
**Scope:** `crates/al-rhi/**`, `docs/devlog/entries/0489_rhi_shader_module_cache_pso_warmup_dxr_refit_gpu_e2e.md`

## Summary

To cut cold and warm PSO creation spikes observed during traversal benchmarks, this entry adds a content-hash `VkShaderModule` cache owned by `D3d12VkExecutor` and routes every shader module creation site across graphics, compute, mesh/amplification, indirect helper, and ray tracing pipelines through it. It also confirms that every `vkCreate*Pipelines` site consistently receives `self.pipeline_cache`, and adds a 4-test live GPU E2E suite verified on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe (`LLVM 21.1.8`)** alongside the Entry #487 regression suite.

## What Changed

### 1. Content-Hash `VkShaderModule` Cache (`crates/al-rhi/src/d3d12_vk_exec/`)
- Added `ShaderModuleCacheKey` and `shader_module_cache_key(words: &[u32])` in `pipelines.rs` using a 64-bit FNV-1a hash, a secondary 64-bit mixing hash, and exact byte length (`words.len() * 4`) so identical SPIR-V modules share a single `VkShaderModule` handle across PSOs without collision risk or extra heap storage.
- Added `shader_module_cache: HashMap<ShaderModuleCacheKey, VkShaderModule>`, `shader_module_cache_hits: u64`, and `shader_module_cache_misses: u64` on `D3d12VkExecutor` (`mod.rs`), initialized empty in `new_with_cache_dir`.
- Exposed read-only public getters on `D3d12VkExecutor`:
  - `pub const fn shader_module_cache_hits(&self) -> u64`
  - `pub const fn shader_module_cache_misses(&self) -> u64`
- Updated `D3d12VkExecutor::create_shader_module(&mut self, words: &[u32])` to return cached handles on hit (skipping both SPIR-V legalization scanning and `vkCreateShaderModule`) and insert newly created handles on miss.
- Unified ownership and teardown: removed per-PSO and error-path `vkDestroyShaderModule` calls across `mod.rs` (`invalidate_graphics_pso` and `Drop`), `pipelines.rs`, `mesh.rs`, `indirect.rs`, and `rt.rs`. Every cached `VkShaderModule` is now destroyed exactly once in `D3d12VkExecutor::drop` after background prewarm threads join and all pipelines are destroyed.
- Routed `rt.rs` (`ensure_rt_pso`) through `self.create_shader_module(&remapped)` instead of calling `vkCreateShaderModule` inline, and updated `mesh::create_mesh_modules` to take `&mut D3d12VkExecutor`.
- Removed now-dead non-owning `shader` / `shader_modules` fields from `CachedComputePipe`, `DispatchCountPreclampPipe`, `PredicatedCopyBufferPipe`, and `CachedRtPipe`.
- Audited all pipeline creation sites and confirmed `self.pipeline_cache` is passed consistently to:
  - Graphics & mesh/task (`pipelines.rs` -> `compile_graphics_pipeline_raw` and `ExecGfxPsoCompiler`)
  - Compute (`pipelines.rs` -> `ensure_compute_pso`)
  - Indirect helper compute pipelines (`indirect.rs` -> `ensure_dispatch_count_preclamp_pipe`, `ensure_predicated_copy_buffer_pipe`)
  - Ray tracing (`rt.rs` -> `ensure_rt_pso`)
- Preserved `ExecCacheStats` layout and all existing public `al-rhi` types unchanged for 100% `al-hle` backwards compatibility.

### 2. Live 4-Test GPU E2E Suite (`crates/al-rhi/tests/entry489_shader_module_cache_pso_warmup_dxr_refit_gpu_e2e.rs`)
1. `entry489_shader_module_and_pipeline_cache_speedup_gpu_e2e`: Creates 24 distinct graphics PSOs sharing 3 vertex and 2 pixel SPIR-V modules (48 total stage lookups) across two executor lifetimes sharing a persisted `VkPipelineCache`. Asserts `shader_module_cache_misses() == 5`, `shader_module_cache_hits() == 43`, exact byte-for-byte rendered pixel identity across PSOs and executor lifetimes, and clean shutdown with zero leaks.
2. `entry489_mesh_amp_indirect_and_predicated_gpu_e2e`: Runs `as_6_5 -> ms_6_5 -> ps_6_6` with direct `DispatchMesh`, `SetPredication` (`EQUAL_ZERO` and `NOT_EQUAL_ZERO` following D3D12 skip semantics), and GPU-driven `DispatchMeshIndirect` (with count=1 executed vs count=0 skipped), asserting exact pixel coverage for every executed and skipped batch.
3. `entry489_dxr_tlas_dynamic_update_transform_and_mask_gpu_e2e`: Builds a live DXR TLAS with 4 triangle instances (`ALLOW_UPDATE`) and runs 3 consecutive in-place `PERFORM_UPDATE` frames (4 frames total), verifying instance transform swaps, Z offsets, `mask = 0x00` culling on instance 3, bitwise mask culling (`0x02` vs `TraceRay` `0x01`) on instance 0, and exact hit/miss readback across all 4 frames.
4. `entry489_msaa_depth_resolve_modes_and_partial_clear_rect_gpu_e2e`: Verifies 4x MSAA per-sample `D32_FLOAT` depth resolve (`MIN`, `MAX`, `SAMPLE_ZERO` as advertised by `supported_depth_resolve_modes()`) plus partial-rect `ClearRtv` and `ClearDsv` (`[4, 4, 12, 12]`) isolation across all 256 pixels of a 16x16 target.

## Key Finding During Testing
- On **Mesa llvmpipe (`LLVM 21.1.8`)**, setting `mask = 0x00` specifically on TLAS **instance 0** triggered a SIGSEGV inside llvmpipe's LLVM-compiled BVH traversal even on a fresh `BUILD_KHR` (not only `PERFORM_UPDATE`), whereas `mask = 0x00` on instance 3 worked cleanly and `mask = 0x02` (bitwise mismatch against `TraceRay`'s `0x01`) on instance 0 passed cleanly with in-place `PERFORM_UPDATE`. On **RTX 4060 Ti**, both `mask = 0x00` and `mask = 0x02` on instance 0 passed cleanly. Test 3 now covers both `mask = 0x00` (instance 3, Frame 1) and `mask = 0x02` (instance 0, Frame 2) so all 4 frames run true in-place `PERFORM_UPDATE` on both hardware and software adapters.

## Verification Results

### Static Checks & API Compatibility
- `cargo fmt -p al-rhi -- --check`: PASS
- Windows (`rustc 1.98.1-x86_64-pc-windows-gnu`) `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings)
- WSL (`rustc 1.100.1`) `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0.69s)
- WSL `cargo check -p al-hle`: PASS (0.42s)

### Live NVIDIA GeForce RTX 4060 Ti
- `entry489_`: **4/4 PASS** (0.72s final run)
  - Test 1 initial cold/warm run: 24 PSOs in `17.40 ms` cold vs `3.23 ms` warm (`loaded_bytes=60870`, `shader_hits=43`, `misses=5`, 5.4x faster)
  - Test 1 final repeat run: 24 PSOs in `3.59 ms` cold vs `2.46 ms` warm (`loaded_bytes=60870`, `shader_hits=43`, `misses=5`)
  - Test 2: PASS (`mesh=true task=true cond=true`)
  - Test 3: PASS (4 instances, 4 frames, `rt=true`)
  - Test 4: PASS (`min=true, max=true, s0=true`, partial `ClearRtv`/`ClearDsv` rects)
- `entry487_` regression: **4/4 PASS** (0.60s)

### Live WSL Mesa Lavapipe (`llvmpipe`, LLVM 21.1.8)
- `entry489_`: **4/4 PASS** (0.38s final run)
  - Test 1 initial cold/warm run: 24 PSOs in `91.22 ms` cold vs `14.07 ms` warm (`loaded_bytes=32`, `shader_hits=43`, `misses=5`, 6.5x faster)
  - Test 1 final repeat run: 24 PSOs in `15.39 ms` cold vs `11.46 ms` warm (`loaded_bytes=32`, `shader_hits=43`, `misses=5`)
  - Test 2: PASS (`mesh=true task=true cond=true`)
  - Test 3: PASS (4 instances, 4 frames, `rt=true`)
  - Test 4: PASS (`min=false, max=false, s0=true`, partial `ClearRtv`/`ClearDsv` rects)
- `entry487_` regression: **4/4 PASS** (0.23s)
