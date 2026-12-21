# Entry #546: Indirect Draw Count, Dual-Source Blending, 4x MSAA Alpha-to-Coverage, Dynamic Blend Factor, and Depth Bounds GPU E2E

Date: 2026-12-21
Branch: `entry546-rhi-indirect-count-dualsrc-a2c-and-4k-sanity-e2e` (base `b7d67db`)

## Summary

Added a new live dual-adapter GPU E2E test suite (`crates/al-rhi/tests/entry546_indirect_count_dualsrc_a2c_gpu_e2e.rs`) covering compute-written device-local indirect draw count buffers (`DrawIndirect` and `DrawIndexedIndirect` with `count = 3` out of `max_count = 6` and a reused `count = 0` pass), dual-source color blending (`ONE` / `INV_SRC1_COLOR` and `ONE` / `INV_SRC1_ALPHA`), 4x MSAA `alpha_to_coverage_enable` resolved via `ResolveSubresource` across 5 alpha bands, dynamic `SetBlendFactor` updates without recreating the PSO, and dynamic `SetDepthBounds` (`OMSetDepthBounds`) window filtering with zero resource or slab leaks on teardown.

All 3 live GPU E2E tests passed on both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`) with zero production defects exposed in `crates/al-rhi/`.

## What Was Verified

### Existing `crates/al-rhi/` Paths Audited
- **`record_draw_indirect` & `record_draw_indexed_indirect`** (`crates/al-rhi/src/d3d12_vk_exec/indirect.rs`, `submit.rs`, `ffi.rs`): loads Vulkan 1.2 core `vkCmdDrawIndirectCount` and `vkCmdDrawIndexedIndirectCount` gated by `supports_draw_indirect_count()`, tracks both `arg_buf_id` and `count_buf_id` in render-pass break detection and barrier batching (`DRAW_INDIRECT_BIT` / `INDIRECT_COMMAND_READ_BIT`), and allocates buffers with `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`.
- **`patch_spirv_dual_source_outputs` & `d3d12_blend_to_vk_checked`** (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`, `ffi.rs`): enables `dualSrcBlend`, maps `SRC1_*` / `INV_SRC1_*` blend factors when supported, and rewrites single-RT fragment outputs from `Location 0` / `Location 1` to `Location 0, Index 0` / `Location 0, Index 1`.
- **`alpha_to_coverage_enable` & `ResolveSubresource`** (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`, `submit.rs`): forwards `spec.alpha_to_coverage_enable` to `VkPipelineMultisampleStateCreateInfo` and resolves 4x MSAA color targets cleanly via `vkCmdResolveImage`.
- **`SetBlendFactor` & `SetDepthBounds`** (`crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `pipelines.rs`): emits `VK_DYNAMIC_STATE_BLEND_CONSTANTS` unconditionally and `VK_DYNAMIC_STATE_DEPTH_BOUNDS` when `depthBounds` and `spec.depth_bounds_test_enable` are enabled, invalidating cached dynamic depth bounds state when binding a non-depth-bounds PSO.

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry546_indirect_count_dualsrc_a2c_gpu_e2e.rs`)
- **`entry546_draw_indirect_count_and_zero_count_gpu_e2e`**:
  - A `cs_6_6` compute shader writes 6 valid indirect draw records for both `DrawIndirect` (stride 16) and `DrawIndexedIndirect` (stride 20) plus the active draw count into a device-local count buffer (`is_upload = false`, `is_readback = false`).
  - Pass 1 writes `count = 3` (`max_count = 6`) over a cleared sentinel `[13, 27, 41, 255]` `96x32` `RGBA8_UNORM` target and verifies bands `0, 1, 2` match exact RGB primary colors while bands `3, 4, 5` remain untouched.
  - Pass 2 overwrites the same device-local count buffer with `count = 0` (keeping all 6 indirect draw records valid) and verifies every pixel across the entire `96x32` target stays at the sentinel color for both `DrawIndirect` and `DrawIndexedIndirect`.
- **`entry546_dual_source_blend_and_msaa4x_alpha_to_coverage_gpu_e2e`**:
  - Dual-source blend subtest binds a `32x32` `RGBA8_UNORM` RT cleared to `[100, 160, 220, 255]` with `ONE` / `INV_SRC1_COLOR` (color) and `ONE` / `INV_SRC1_ALPHA` (alpha), outputting `SV_Target0 = [0.20, 0.40, 0.15, 0.50]` and `SV_Target1 = [0.25, 0.50, 0.75, 1.0]`, verifying expected `[126, 182, 93, 128]` within `+-2` UNORM.
  - 4x MSAA alpha-to-coverage subtest renders 5 vertical bands with alpha `[0.0, 0.25, 0.50, 0.75, 1.0]` and foreground `[220, 200, 40]` over background `[20, 40, 200, 255]`, runs `ResolveSubresource`, and verifies monotonic coverage `[0.0, 0.25, 0.5, 0.75, 1.0]`.
- **`entry546_depth_bounds_test_and_blend_factor_gpu_e2e`**:
  - Dynamic `SetBlendFactor` updates `BLEND_FACTOR` / `INV_BLEND_FACTOR` twice within a single command buffer and render pass using one PSO (`f1 = [0.25, 0.50, 0.75, 1.0]` -> `[170, 150, 160, 255]`, `f2 = [0.80, 0.20, 0.10, 1.0]` -> `[60, 96, 56, 255]`).
  - Dynamic `SetDepthBounds` seeds `D32_FLOAT` bands at `z = 0.20`, `0.50`, and `0.80`, then updates the active depth window across `[0.40, 0.60]` (green), `[0.70, 0.90]` (blue), and `[0.10, 0.30]` on the top half (red), asserting exact output in all 6 regions.
- All 3 tests assert zero leaks on teardown (`recycled_slab_stats() == (0, 0)`, `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- Adapter caps: `discrete=true indirect_count=true dual_src=true depth_bounds=true`.
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-rhi -- --check`: passed (`WIN_FMT=0`).
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`WIN_CLIPPY=0`, zero warnings).
- `entry546_indirect_count_dualsrc_a2c_gpu_e2e`: **3 passed, 0 failed** (`0.71s`, `WIN_TEST=0`).
  - `indirect_count`: `draw3=3/6 idx3=3/6 draw0=0/6 idx0=0/6`.
  - `dual_src`: `expected=[126, 182, 93, 128] sample=[126, 182, 93, 127]`.
  - `msaa4x_a2c`: `cov=[0.0, 0.25, 0.5, 0.75, 1.0]`.
  - `blend_factor`: `f1=[170, 150, 160, 255] f2=[60, 96, 56, 255]`.
  - `depth_bounds`: all 6 regions exact.

### WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- Adapter caps: `discrete=false indirect_count=true dual_src=true depth_bounds=true`.
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`30.59s`, `HLE_OK`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`44.04s`, `CLIPPY_OK`, zero warnings).
- `entry546_indirect_count_dualsrc_a2c_gpu_e2e`: **3 passed, 0 failed** (`0.30s`, `E2E_OK`).
  - `indirect_count`: `draw3=3/6 idx3=3/6 draw0=0/6 idx0=0/6`.
  - `dual_src`: `expected=[126, 182, 93, 128] sample=[126, 182, 93, 128]`.
  - `msaa4x_a2c`: `cov=[0.0, 0.25, 0.5, 0.75, 1.0]`.
  - `blend_factor`: `f1=[170, 150, 160, 255] f2=[60, 96, 56, 255]`.
  - `depth_bounds`: all 6 regions exact.

## Scope

Only `crates/al-rhi/tests/entry546_indirect_count_dualsrc_a2c_gpu_e2e.rs` and `docs/devlog/entries/0546_rhi_indirect_count_dualsrc_a2c_and_depth_bounds_gpu_e2e.md` were added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
