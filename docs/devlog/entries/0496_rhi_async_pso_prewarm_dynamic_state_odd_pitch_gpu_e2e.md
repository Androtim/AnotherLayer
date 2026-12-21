# Entry #496: Async PSO Prewarm Safety Audit and RTX 4060 Ti + Lavapipe GPU E2E Suite

- **Branch:** `entry496-rhi-async-pso-prewarm-dynamic-state-odd-pitch-gpu-e2e`
- **Base commit:** `8eeb7da`
- **Scope:** `crates/al-rhi/**` and this devlog entry (`al-hle`, `al-shader`, `Cargo.toml`, `Cargo.lock` untouched)

## Summary

Audited the background PSO prewarming, `VkPipelineCache` reuse, handoff, and `Drop` teardown paths in `crates/al-rhi/src/d3d12_vk_exec/`, fixed three real reliability issues without changing any public `al-rhi` API, and added a 4-test live GPU end-to-end suite verified on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe (`llvmpipe`)** alongside `entry494_` regression coverage.

## Prewarm & Cache Handoff Fixes

1. **Invalidation lifetime safety (`mod.rs`, `pipelines.rs`):**
   - Added `prewarm_pso_keys: BTreeMap<u64, Vec<PipelineKey>>` to `D3d12VkExecutor`.
   - Previously, `invalidate_graphics_pso` (invoked by `set_graphics_pso_ext` and related setters) destroyed `VkPipelineLayout` / `VkDescriptorSetLayout` and removed `gfx_pipelines` entries without waiting for in-flight background `PsoPrewarmer` jobs or clearing `prewarm_submitted` / `prewarm_consumed` / completed prewarm entries. That allowed a background compile to touch a destroyed layout handle, or a subsequent draw for the same `pso_id` to retrieve an already-destroyed `VkPipeline` handle from `prewarmer`.
   - Now `invalidate_graphics_pso` waits for background workers via `self.prewarmer.wait_idle()` whenever `pso_id` owns prewarm keys, destroys any unconsumed completed `VkPipeline`, clears `prewarm_submitted` / `prewarm_consumed`, and calls `self.prewarmer.invalidate(pkey)` before tearing down layouts.

2. **Full SPIR-V hashing in `gfx_pipeline_prewarm_key` (`pipelines.rs`):**
   - Bumped the prewarm key domain tag from `AL-GFX-PSO-PREWARM-V2` to `AL-GFX-PSO-PREWARM-V3` and hashed all SPIR-V words for VS, HS, DS, GS, AS, MS, and PS rather than only the first 16 preamble words. This eliminates false key collisions between distinct shaders sharing the same length and header prefix.

3. **Submission accounting, manifest priority, and single-lock handoff (`pipelines.rs`):**
   - Recorded `prewarm_submitted` and `pso_prewarm_submitted` based on `PrewarmSubmitStatus` (`!= RejectedShutdown` for ownership tracking, `== Enqueued` for submission counts).
   - Prioritized `ALPW` manifest-hot entries at `PrewarmPriority::Normal` inside `prewarm_graphics_pipeline` to match `ensure_graphics_pso_data`.
   - Avoided redundant `try_get` + `wait_urgent` double locking and duplicate `usage.hit_count` increments when a prewarmed pipeline is already ready at draw time.
   - Passed `eff_topo` consistently (matching `GfxPipelineKey.topology`) in synchronous fallback `compile_graphics_pipeline_raw` calls.

Note on scope: D3D12 bakes cull mode, front-face winding, depth test/write/compare-op, and stencil test/op/write-mask into the PSO while `SetStencilRef`, viewport, scissor, depth bias, depth bounds, and blend constants remain dynamic commands. Test 2 exercises the full matrix together inside a single render pass using dynamic `SetStencilRef`.

## New Live GPU E2E Suite

File: `crates/al-rhi/tests/entry496_async_pso_prewarm_dynamic_state_odd_pitch_gpu_e2e.rs`

1. `entry496_async_prewarm_handoff_and_clean_drop_gpu_e2e`:
   - Compiles and runs 12 graphics PSOs + 4 compute PSOs across two executor lifetimes sharing a temp cache directory.
   - Verifies exact pixel/UAV outputs, invalidates PSO 0 via `set_graphics_pso_ext` and re-draws with it cleanly, confirms `VkPipelineCache` and `ALPW` manifest load in session 2, and leaves 6 prewarmed PSOs unconsumed on `Drop` to verify clean cancellation, worker join, and handle destruction.
2. `entry496_dynamic_cull_frontface_depth_stencil_state_gpu_e2e`:
   - Executes all 4 quadrants inside one render pass over a `64x64` `R8G8B8A8_UNORM` RTV + `D24_UNORM_S8_UINT` DSV: cull mode (`NONE` / `FRONT` / `BACK`) with winding flips, depth compare (`ALWAYS` / `LESS` / `GREATER`) with `depth_write = false` preservation, stencil `write_mask = 0x0F` with dynamic `SetStencilRef`, and front+back `INCR_SAT` stencil accumulation.
   - Note: Q2 initially used `0.5` which rounded to `127` on RTX 4060 Ti vs `128` on Lavapipe UNORM conversion; updated to `128.0 / 255.0` for exact bit-level agreement on both adapters.
3. `entry496_odd_width_row_pitch_subrect_tex_copy_gpu_e2e`:
   - Tests 3 odd dimensions (`13x9`, `37x19`, `127x63`) x 4 formats (`R8_UNORM`, `R16G16_FLOAT`, `R8G8B8A8_UNORM`, `R32G32B32A32_FLOAT`) with 256-byte-aligned row pitches, non-zero buffer offsets (`256`, `512`), non-zero sub-rect destination offsets `(3, 2)`, and GPU-seeded `0xA5` leading/row-padding canary verification on every row.
4. `entry496_gpu_driven_indirect_dispatch_uav_to_draw_chain_gpu_e2e`:
   - Runs a 3-stage GPU-driven chain inside one `execute_batch` call with zero CPU waits: Stage 0 compute writes `[4, 1, 1]` indirect dispatch args -> Stage 1 `DispatchIndirect` atomically accumulates `[8, 16, 24, 32]` into a UAV histogram -> Stage 2 `DrawInstanced(6, 4)` reads the histogram SRV and renders exact color-coded bars (16/32/48/64 px tall) to a `64x64` RTV.

## Verification Results

- `cargo fmt -p al-rhi -- --check`: PASS
- Windows `rustc 1.98.1-x86_64-pc-windows-gnu` `cargo clippy -p al-rhi --tests -- -D warnings`: PASS
- WSL `rustc 1.100.1` `cargo clippy -p al-rhi --tests -- -D warnings`: PASS
- WSL `cargo check -p al-hle`: PASS (public `al-rhi` API 100% compatible)
- **Live NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de device=0x2803`):
  - `entry496_`: **4/4 PASS** (0.94s)
    - `session1 stats: compiled=17 prewarm_submitted=13 prewarm_hits=13 flushed_bytes=0`
    - `session2 init: cache_loaded=true cache_bytes=112879 manifest_loaded=true manifest_entries=12`
    - Q0 `a=[10, 20, 30, 255] b=[255, 0, 0, 255] c=[10, 20, 30, 255] d=[255, 0, 255, 255]`, Q1 `left=[0, 0, 255, 255] right=[255, 255, 0, 255]`, Q2 `[255, 128, 0, 255]`, Q3 `[255, 255, 255, 255]`
    - 12/12 odd-dimension x format sub-rect + canary checks PASS
    - GPU-driven `args=[4, 1, 1] hist=[8, 16, 24, 32]` and all 4 bar columns exact
  - `entry494_` regression: **4/4 PASS** (8.35s)
- **Live WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)**:
  - `entry496_`: **4/4 PASS** (0.19s)
    - `session1 stats: compiled=17 prewarm_submitted=13 prewarm_hits=12 flushed_bytes=0`
    - `session2 init: cache_loaded=true cache_bytes=32 manifest_loaded=true manifest_entries=12`
    - Q0/Q1/Q2/Q3 exact match with RTX 4060 Ti
    - 12/12 odd-dimension x format sub-rect + canary checks PASS
    - GPU-driven `args=[4, 1, 1] hist=[8, 16, 24, 32]` and all 4 bar columns exact
  - `entry494_` regression: **4/4 PASS** (0.19s)
