# Entry #397: Mixed-Format 4-MRT, Conservative Rasterization, Depth-Bounds, and Secondary Bundle GPU E2E

Date: 2026-12-20
Branch: `entry397-rhi-mrt-mixed-formats-conserv-rast-bundles-gpu-e2e`

## Summary

Audited `crates/al-rhi/src/d3d12_vk_exec/` (`ffi.rs`, `pipelines.rs`, `submit.rs`) and `crates/al-rhi/src/vulkan.rs` for real-world DirectX 12 deferred rendering features: mixed-format 4-MRT passes with `IndependentBlendEnable` and `ColorWriteMask`, `VK_EXT_conservative_rasterization` overestimate mode, dynamic `OMSetDepthBounds`, and secondary command bundle replay with dynamic viewport, scissor, stencil reference, and blend factor state.

## Fix Landed

- Added `vk_format_is_integer` in `crates/al-rhi/src/d3d12_vk_exec/ffi.rs` covering signed and unsigned integer color formats (`UINT` and `SINT`).
- Updated `compile_graphics_pipeline_raw` in `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs` to force `blend_enable = 0` on integer render target attachments. This prevents Vulkan from enabling blending on formats without `VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT`, both when `independentBlend` is unavailable (RT0 blend spilling onto RT2 `R32_UINT`) and when callers leave `blend_enable` set on an integer slot.
- Added unit assertions for `vk_format_is_integer` in `dxgi_byte_size_and_vk_texel_bytes_cover_typeless_and_packed_formats`.

## New Live GPU E2E Suite

Added `crates/al-rhi/tests/entry397_mrt_mixed_formats_conserv_rast_bundles_gpu_e2e.rs` compiling real HLSL (`vs_5_0` / `ps_5_0`) at runtime through `al-shader` (`compile_hlsl_to_dxbc` -> `compile_dxbc_to_spirv` -> `validate_spirv` -> `optimize_spirv_with_stats` -> `validate_spirv`):

1. `entry397_mixed_format_4mrt_independent_blend_and_write_mask_gpu_e2e`:
   - 16x16 4-MRT pass combining `R8G8B8A8_UNORM` (alpha blend), `R16G16B16A16_FLOAT` (additive HDR float blend), `R32_UINT` (integer no-blend with pass 2 intentionally setting `blend_enable[2] = true` to verify sanitization), and `R10G10B10A2_UNORM` (selective `ColorWriteMask = R | B`, preserving cleared G and A).
   - Verifies exact readback on all 256 pixels across all 4 render targets.
2. `entry397_conservative_raster_overestimate_and_depth_bounds_gpu_e2e`:
   - Sub-pixel micro-triangle strictly inside pixel `(8, 8)` missing the pixel center: confirms conservative raster `Off` leaves 0 lit pixels, `On` lights pixel `(8, 8)` green, and a subsequent `Off` draw does not leak overestimate state.
   - Dynamic depth-bounds test over pre-seeded `D32_FLOAT` depth (`0.5` left half, `0.8` right half): `[0.4, 0.6]` passes left half (green) and rejects right half, `[0.7, 0.9]` rejects left half and passes right half (red).
3. `entry397_secondary_bundle_replay_dynamic_state_quadrants_gpu_e2e`:
   - Records a single secondary bundle once and replays it 6 times across dynamic `RSSetViewports`, `RSSetScissorRects`, `OMSetStencilRef` (including a negative stencil reject in Q0), and `OMSetBlendFactor` (including a Q3 sub-scissor `[16..24, 16..24]`), verifying all 1,024 pixels.

## Verification

- RTX 4060 Ti (Windows GNU `1.98.1-x86_64-pc-windows-gnu`):
  - `entry397_mrt_mixed_formats_conserv_rast_bundles_gpu_e2e`: 3 passed, 0 failed (`0.50s`).
    - 4-MRT: all 256 pixels exact across RT0/RT1/RT2/RT3.
    - Conservative raster: `OFF=0`, `ON=1` (pixel `8,8` green), `OFF_after=0`.
    - Depth bounds: left half `[0.4,0.6]` green, right half `[0.7,0.9]` red.
    - Secondary bundle: 6x replay exact on all 1,024 pixels.
  - `multi_viewport_mrt_minlod_lavapipe_e2e`: 3 passed, 0 failed (`2.70s`).
  - `dualsrc_queries_depth_bounds_lavapipe_e2e`: 3 passed, 0 failed (`2.98s`).
- WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`):
  - `entry397_mrt_mixed_formats_conserv_rast_bundles_gpu_e2e`: 3 passed, 0 failed (`0.30s`; gracefully skipped only `VK_EXT_conservative_rasterization`, which llvmpipe does not advertise).
  - `multi_viewport_mrt_minlod_lavapipe_e2e`: 3 passed, 0 failed (`0.10s`).
  - `dualsrc_queries_depth_bounds_lavapipe_e2e`: 3 passed, 0 failed (`0.08s`).
