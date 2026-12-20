# Entry #403: Live RTX 4060 Ti + WSL Lavapipe GPU E2E for Legacy Samplers, Unmodified Dear ImGui DX11 Shaders, Layered Rendering, Front-Face/Coverage, and Typed UAVs

- Date: 2026-12-20
- Branch: `entry403-rhi-legacy-tex-imgui-layered-rt-frontface-uav-gpu-e2e` (base `46efc1b`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0403_rhi_legacy_tex_imgui_layered_rt_frontface_uav_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Enabled Vulkan 1.2 `shaderOutputLayer` and `shaderOutputViewportIndex` device features in `al-rhi`, audited dynamic rendering `layer_count`, `Texture1D` image/view creation, and `RWTexture2DArray` / `RWTexture3D` storage image views, and added a 5-test live GPU E2E suite verified on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`).

## Fixes & Changes Made

1. **Enabled Vulkan 1.2 `shaderOutputLayer` and `shaderOutputViewportIndex` in [vulkan.rs](../../../crates/al-rhi/src/vulkan.rs)**:
   - Propagated `vk12_avail.shader_output_viewport_index` and `vk12_avail.shader_output_layer` into `vk12_enable` during `vkCreateDevice`. Previously these fields existed in `VkPhysicalDeviceVulkan12Features` but were left zeroed, disabling direct vertex/tessellation `BuiltIn Layer` and `BuiltIn ViewportIndex` outputs.
   - Tracked both flags on `InitializedDevice` and `VulkanDevice` and added `supports_shader_output_viewport_index(&self) -> bool` and `supports_shader_output_layer(&self) -> bool`.
2. **Audited `d3d12_vk_exec` layered RT, `Texture1D`, and storage image view paths (`submit.rs`, `memory.rs`, `descriptors.rs`, `ffi.rs`)**:
   - Confirmed `pass_layers` in dynamic rendering computes `min_att_layers.max(1)` across bound RTV/DSV array slices, and `compute_image_create_spec` adds `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` for square 2D textures with `>= 6` layers and `sample_count == 1`.
   - Confirmed `VK_IMAGE_TYPE_1D` / `VK_IMAGE_VIEW_TYPE_1D` creation and `D3D12_SRV_DIMENSION_TEXTURE1D` mapping (`view_dimension = 2`) handle 1D textures cleanly.
   - Confirmed `resolve_storage_image_view` sets `is_array_view = matches!(view_dimension, 3 | 5)` and `is_3d_view = view_dimension == 8` for `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D` storage views.
3. **Added live GPU E2E suite [entry403_legacy_tex_imgui_layered_rt_frontface_uav_gpu_e2e.rs](../../../crates/al-rhi/tests/entry403_legacy_tex_imgui_layered_rt_frontface_uav_gpu_e2e.rs)** (5 tests):
   - `entry403_unmodified_dear_imgui_v1919_dx11_textured_quad_gpu_e2e`: Compiles the exact unmodified official Dear ImGui v1.91.9 `imgui_impl_dx11.cpp` vertex (`vs_4_0`) and pixel (`ps_4_0`) shaders (`sampler sampler0; Texture2D texture0;`) via `al-shader`, renders an indexed, ortho-projected, vertex-tinted quad over a 4-quadrant 4x4 texture, and asserts exact pixel readback for all 4 quadrants.
   - `entry403_legacy_sampler_2d_cube_3d_tex_intrinsics_gpu_e2e`: Compiles legacy `sampler2D` (`tex2D` and `tex2Dlod` mip 1), `samplerCUBE` (`texCUBE` +X/-X/+Y faces), and `sampler3D` (`tex3D` slices z=0/1/2) natively via `al-shader` (`ps_5_0`) and verifies exact readback across all bands.
   - `entry403_layered_rt_array4_and_cubemap6_single_draw_gpu_e2e`: Single-draw Geometry Shader layered rendering via `SV_RenderTargetArrayIndex` into a 4-slice 2D array (all 8x8 pixels verified per slice) and a 6-face cubemap, single-draw `SV_ViewportArrayIndex` across 4 sub-viewports (`multiViewport`), and direct vertex-stage `OpCapability ShaderLayer` (`BuiltIn Layer`) across 4 instanced slices gated on `supports_shader_output_layer()`.
   - `entry403_sv_isfrontface_and_sv_coverage_msaa4x_gpu_e2e`: Two-sided `SV_IsFrontFace` shading of CW vs CCW triangles under both `front_ccw = false` (D3D12 default) and `front_ccw = true`, plus MSAA 4x `SV_Coverage` sample masks (`0x1`, `0x3`, `0x6`, `0xF`) verified per-sample via compute `Texture2DMS<float4, 4>.Load(xy, s)`.
   - `entry403_rwtex2darray_rwtex3d_uav_and_texture1d_srv_gpu_e2e`: Typed UAV compute write + `OpImageRead` compute readback + `CopyTextureToBuffer` verification across all slices/voxels of an 8x8x4 `RWTexture2DArray` and a 4x4x4 `RWTexture3D` (validated SPIR-V 1.5), plus `Texture1D` (`SampleLevel` and legacy `tex1D`) sampling across all 16 columns.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `gs=true`, `mv=true`, `out_layer=true`, `out_vp=true`, `srs=true`):
  - `entry403_`: **5 passed, 0 failed, 0 skipped** (0.77s)
  - `entry400_` regression: **5 passed, 0 failed, 0 skipped** (0.73s)
  - `entry397_` regression: **3 passed, 0 failed, 0 skipped** (0.46s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `gs=true`, `mv=true`, `out_layer=true`, `out_vp=true`, `srs=true`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry403_`: **5 passed, 0 failed, 0 skipped** (0.53s)
  - `entry400_` regression: **5 passed, 0 failed, 0 skipped** (0.20s)
  - `entry397_` regression: **3 passed, 0 failed, 0 skipped** (0.11s; skips only `VK_EXT_conservative_rasterization`)
- Formatting and lint checks:
  - `cargo fmt -p al-rhi -- --check`: passed
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed (0 errors, 0 clippy warnings)
  - Policy check: zero em dashes and zero banned words in changed/added files.
