# Entry #411: Live RTX 4060 Ti + WSL Lavapipe GPU E2E for Entry-Point Out/Inout Params, Non-Square Matrices, Projective Sampling, and Vulkan 1.1 Multiview

- Date: 2026-12-20
- Branch: `entry411-rhi-entry-out-nonsquare-proj-multiview-gpu-e2e` (base `8d2056c`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0411_rhi_entry_out_nonsquare_proj_multiview_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Audited `crates/al-rhi/src/vulkan.rs` and `crates/al-rhi/src/d3d12_vk_exec/` for Vulkan 1.1 multiview support, wired backward-compatible `view_mask: u32` support (default `0`) across logical device feature enablement, graphics pipeline creation, dynamic rendering, and secondary command buffer inheritance, and added a 4-test live GPU E2E suite verified on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`).

## Multiview Audit and Wiring (`crates/al-rhi`)

1. **Feature enablement (`crates/al-rhi/src/vulkan.rs`)**:
   - Audit showed `VkPhysicalDeviceVulkan11Features::multiview`, `multiview_geometry_shader`, and `multiview_tessellation_shader` were defined and layout-tested but never enabled during logical device creation.
   - Enabled `vk11_enable.multiview` from `vk11_avail.multiview`, conditionally enabled `multiview_geometry_shader` and `multiview_tessellation_shader` when `multiview != 0`, and queried/enabled `VkPhysicalDeviceMeshShaderFeaturesEXT::multiview_mesh_shader` when `EXT_mesh_shader` is active.
   - Exposed `supports_multiview()`, `supports_multiview_geometry_shader()`, `supports_multiview_tessellation_shader()`, and `supports_multiview_mesh_shader()` on `VulkanDevice`.
2. **PSO extension and pipeline creation (`types.rs`, `mod.rs`, `pipelines.rs`)**:
   - Added `pub view_mask: u32` (default `0`) and `with_view_mask` on `D3d12ExecGraphicsPsoExt` plus `D3d12VkExecutor::set_graphics_pso_view_mask`, keeping `D3d12ExecGraphicsPsoSpec` ABI unchanged and 100% backward-compatible for all callers.
   - Passed `ext.view_mask` into `VkPipelineRenderingCreateInfo::view_mask` and hashed `ext.view_mask` into `gfx_pipeline_prewarm_key`.
   - Added `ErrorKind::Unsupported` validation in `ensure_graphics_pso_data` when `ext.view_mask != 0` is used without the required multiview stage capability (for example, `mv_mesh=false` on Lavapipe).
3. **Dynamic rendering and secondary bundles (`submit.rs`)**:
   - Tracked `cur_pass_view_mask` alongside `in_render_pass` and broke/restarted the dynamic rendering pass whenever a draw switches between different `view_mask` values (such as multiview to single-view).
   - Passed `view_mask` and `layer_count: if view_mask != 0 { 1 } else { pass_layers }` to `VkRenderingInfo`, validated that bound array attachments provide at least `32 - view_mask.leading_zeros()` layers (returning `ErrorKind::InvalidInput` otherwise), and flushed pending clears outside the pass for sparse masks (such as `0b0101`) so untouched slices retain their cleared contents.
   - Propagated `bundle_view_mask` into both `VkCommandBufferInheritanceRenderingInfo::view_mask` and the primary `VkRenderingInfo::view_mask` in `execute_bundle_secondary`, rejecting bundles that mix incompatible masks.

## New Live GPU E2E Suite

Added [entry411_entry_out_nonsquare_proj_multiview_gpu_e2e.rs](../../../crates/al-rhi/tests/entry411_entry_out_nonsquare_proj_multiview_gpu_e2e.rs) (4 tests):

1. `entry411_msaa4x_entry_out_params_reversed_mrt_early_return_gpu_e2e`: Exercises MSAA 4x `void PSMain(float4 pos : SV_Position, uint covIn : SV_Coverage, out float4 rt1 : SV_Target1, out float4 rt0 : SV_Target0, out uint covOut : SV_Coverage, out float depth : SV_Depth)` with reversed MRT order and early `return;` branches, plus `PSInout` with `inout uint cov : SV_Coverage`. Dumps all 4 samples per pixel for `rt0`, `rt1`, `dsv` (`D32_FLOAT`), and `rt2` via `Texture2DMS` compute readback and verifies exact per-sample color, coverage masking, and depth values. (On `llvmpipe` diagonal pixels where fragment invocations split `covIn` into subsets summing to `0xF`, verifies each active sample bit is set; on hardware strictly asserts `covIn == 0xF`.)
2. `entry411_nonsquare_matrices_layout_transpose_half_compute_gpu_e2e`: Compute shader covering all six non-square matrix shapes (`float2x3`, `float3x2`, `float2x4`, `float4x2`, `float3x4`, `float4x3`), `mul` (matrix-vector, vector-matrix, matrix-matrix), `transpose`, mixed `row_major`/`column_major` cbuffer packing (compiled both default and with `D3DCOMPILE_PACK_MATRIX_ROW_MAJOR`), and `min16float`/`half` vector arithmetic and `f32tof16`/`f16tof32` round-trips, verified against CPU references.
3. `entry411_projective_tex_sample_gpu_e2e`: Exercises legacy `tex2Dproj`, `tex3Dproj`, and `texCUBEproj` with non-unit `.w` (`w = 2.0`, `w = 4.0`) across a 2D texture, 3D volume texture, and 6-face cubemap, verifying exact pixel readbacks.
4. `entry411_multiview_2layer_4layer_sparse_and_bundle_gpu_e2e`: Uses validated SPIR-V 1.5 VS/PS with `OpCapability MultiView` and `BuiltIn ViewIndex` to render distinct per-view colors and shifted quadrant quads in a single draw call across:
   - 4-layer 2D array (`view_mask = 0b1111`)
   - 2-layer 2D array (`view_mask = 0b0011`)
   - Sparse 4-layer 2D array (`view_mask = 0b0101`), proving slices 1 and 3 keep their cleared sentinel `[42, 42, 42, 255]`
   - Single-batch transition from multiview (`0b0011`) to single-view (`0`)
   - Secondary bundle (`ExecuteBundle`) with `view_mask = 0b1111`
   - Negative check confirming `view_mask = 0b1111` against a 2-layer attachment returns `ErrorKind::InvalidInput`.

Note: `al-shader` does not yet emit `BuiltIn ViewIndex` for `SV_ViewID` (left untouched per task scope), so the multiview test constructs minimal validated SPIR-V 1.5 shaders directly.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `multiview=true`, `mv_gs=true`, `mv_tess=true`, `mv_mesh=true`, Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `entry411_`: **4 passed, 0 failed, 0 skipped** (0.72s)
  - `entry408_` regression: **4 passed, 0 failed, 0 skipped** (0.67s)
  - `entry405_` regression: **4 passed, 0 failed, 0 skipped** (0.66s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `multiview=true`, `mv_gs=true`, `mv_tess=true`, `mv_mesh=false`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry411_`: **4 passed, 0 failed, 0 skipped** (0.19s)
  - `entry408_` regression: **4 passed, 0 failed, 0 skipped** (0.33s)
  - `entry405_` regression: **4 passed, 0 failed, 0 skipped** (0.33s)
- Formatting, lint, and policy checks:
  - `cargo fmt -p al-rhi -- --check`: PASS
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
  - Policy check: zero em dashes and zero banned words in modified/added files.
