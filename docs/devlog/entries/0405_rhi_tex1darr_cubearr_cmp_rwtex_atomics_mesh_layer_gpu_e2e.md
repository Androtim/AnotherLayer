# Entry #405: Live RTX 4060 Ti + WSL Lavapipe GPU E2E for Texture1DArray, TextureCubeArray SampleCmpLevelZero, RWTexture Atomics, Mesh Per-Primitive Layer/Viewport, and MSAA4x SV_Coverage In/Out

- Date: 2026-12-20
- Branch: `entry405-rhi-tex1darr-cubearr-cmp-rwtex-atomics-mesh-layer-gpu-e2e` (base `f8a7baf`)
- Scope: `crates/al-rhi/tests/entry405_tex1darr_cubearr_cmp_rwtex_atomics_mesh_layer_gpu_e2e.rs` and `docs/devlog/entries/0405_rhi_tex1darr_cubearr_cmp_rwtex_atomics_mesh_layer_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Audited `crates/al-rhi/src/d3d12_vk_exec/` (`memory.rs`, `descriptors.rs`, `submit.rs`, `mesh.rs`, `ffi.rs`) for all Entry #402 pure-Rust `al-shader` features and added a 4-test live GPU E2E suite verified on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`). No `al-rhi` runtime bugs were found; every path executed cleanly on both adapters.

## Audit Findings

1. **`Texture1DArray` and `TextureCubeArray` (`memory.rs`, `ffi.rs`, `submit.rs`)**:
   - Confirmed `compute_image_create_spec` maps D3D12 dimension `2` to `VK_IMAGE_TYPE_1D` with `eff_h = 1` and `eff_layers = depth_or_array_size.max(1)`.
   - Confirmed `d3d12_srv_view_type` maps `D3D12_SRV_DIMENSION_TEXTURE1DARRAY` (`3`) to `VK_IMAGE_VIEW_TYPE_1D_ARRAY` and `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY` (`10`) to `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY` (clamped to multiples of 6 in `get_or_create_srv_view_for_id`).
   - Confirmed `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` is set for square 2D textures with `array_layers >= 6` and `sample_count == 1`, including `D32_FLOAT` depth cube arrays used with `SamplerComparisonState`.
   - Confirmed `CopyBufferToTexture` and `CopyTextureToBuffer` use `base_array_layer = slice`, `layer_count = 1`, and `aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT` for depth textures.
2. **Typed storage images (`memory.rs`, `descriptors.rs`, `mod.rs`)**:
   - Confirmed `scan_uav_ids` and `promote_image_to_storage_usage` automatically promote textures bound as `StorageImage` to `VK_IMAGE_USAGE_STORAGE_BIT` when the format supports `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`.
   - Confirmed `resolve_storage_image_view` sets `is_array_view = matches!(view_dimension, 3 | 5)` and `is_3d_view = view_dimension == 8`, and `create_cached_storage_image_view_with_dev` picks `VK_IMAGE_VIEW_TYPE_1D`, `VK_IMAGE_VIEW_TYPE_1D_ARRAY`, `VK_IMAGE_VIEW_TYPE_2D_ARRAY`, or `VK_IMAGE_VIEW_TYPE_3D` properly for both `DXGI_FORMAT_R32_UINT` (`42`) and `DXGI_FORMAT_R32_SINT` (`43`).
3. **Mesh shader per-primitive layer/viewport (`submit.rs`, `mesh.rs`, `vulkan.rs`)**:
   - Confirmed dynamic rendering sets `layer_count = min_att_layers.max(1)` across bound RTV/DSV slices, and `vulkan.rs` enables `shaderOutputLayer`, `shaderOutputViewportIndex`, and `VK_EXT_mesh_shader`.
   - Confirmed `submit.rs` includes `MESH_SHADER_BIT_EXT` (and `TASK_SHADER_BIT_EXT` when supported) in buffer and UAV barrier destination/source masks for `DispatchMesh` commands.
4. **Follow-up note for `al-shader` (untouched in this entry)**:
   - Read-only check after the first test run showed `crates/al-shader/src/hlsl/lower.rs` (`param_sigs`, lines 10981-11009) treats an entry-point `out uint covOut : SV_Coverage` parameter as an input `vCoverage` rather than routing writes to `oMask`. Returning `struct PsOut { float4 col : SV_Target0; uint cov : SV_Coverage; };` alongside input `uint covIn : SV_Coverage` lowers both input and output coverage accurately and passes on both RTX 4060 Ti and Lavapipe.

## New Live GPU E2E Suite

Added [entry405_tex1darr_cubearr_cmp_rwtex_atomics_mesh_layer_gpu_e2e.rs](../../../crates/al-rhi/tests/entry405_tex1darr_cubearr_cmp_rwtex_atomics_mesh_layer_gpu_e2e.rs) (4 tests, HLSL compiled at runtime via `al-shader` + `spv_opt` and validated pre-opt and post-opt):

1. `entry405_tex1darr_and_cubearr_sample_cmp_gpu_e2e`: Samples a 16x4 `Texture1DArray<float4>` across all 4 slices and 16 columns using `SampleLevel`, `Sample`, `Load(int3(col, slice, 0))`, and both `GetDimensions` overloads, and runs `TextureCubeArray<float>.SampleCmpLevelZero` on a `D32_FLOAT` 8x8x12 (2 cubes x 6 faces) depth cube array with both `LESS_EQUAL` and `GREATER` comparison samplers below and above every face depth (48 exact checks).
2. `entry405_rwtex_1d_1darr_2darr_3d_int_atomics_gpu_e2e`: Runs 32-thread compute `InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, and `InterlockedCompareExchange` across `RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D` for both `R32_UINT` and `R32_SINT` (8 combinations), verifying exact accumulation, signed negative min/max/add results, and strictly 1 `CompareExchange` winner per slice via `CopyTextureToBuffer` and structured-buffer readback.
3. `entry405_mesh_per_primitive_layer_and_viewport_single_dispatch_gpu_e2e`: Executes a single `DispatchMesh(1, 1, 1)` emitting 4 oversized triangles with `PerPrimitiveEXT` `SV_RenderTargetArrayIndex` into a 4-slice 8x8 2D array target, then repeats with both `SV_RenderTargetArrayIndex` and `SV_ViewportArrayIndex` across 4 quadrant viewports, asserting exact per-slice colors and untouched clear background outside each slice's quadrant.
4. `entry405_msaa4x_sv_coverage_inout_and_nested_clip_gpu_e2e`: Renders into an 8x8 MSAA 4x target using a pixel shader that reads `uint covIn : SV_Coverage`, outputs `o.cov = covIn & mask` via `PsOut`, and executes `clip()` inside nested `if`/`for` loops. Verifies all 256 samples via compute `Texture2DMS<float4, 4>.Load(xy, s)`, confirming exact masked/clipped samples and valid live `covIn` bits (handling Vulkan-legal per-invocation subset splits seen on `llvmpipe` along `x == y` where samples split `0x3` / `0xC` while keeping strict `0xF` checks on hardware).

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `mv=true`, `out_layer=true`, `out_vp=true`, Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `entry405_`: **4 passed, 0 failed, 0 skipped** (0.71s; `full_cov=100, split_cov=0`)
  - `entry403_` regression: **5 passed, 0 failed, 0 skipped** (1.08s)
  - `entry381_` regression: **5 passed, 0 failed, 0 skipped** (0.63s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `mv=true`, `out_layer=true`, `out_vp=true`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry405_`: **4 passed, 0 failed, 0 skipped** (0.24s; `full_cov=87, split_cov=13`)
  - `entry403_` regression: **5 passed, 0 failed, 0 skipped** (0.22s)
  - `entry381_` regression: **5 passed, 0 failed, 0 skipped** (0.58s)
- Formatting and lint checks:
  - `cargo fmt -p al-rhi -- --check`: PASS
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
  - Policy check: zero em dashes and zero banned words in added files.
