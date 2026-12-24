# Entry #790: M14 `al-rhi` Dual-Adapter Tiled Light Culling, Reversed-Z Hi-Z Occlusion Pyramid, and 3D Froxel Volumetric Fog

**Date:** 2026-12-24
**Branch:** `entry790-m14-rhi-tiled-cull-hiz-pyramid-froxel-fog`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry790_tiled_cull_hiz_and_froxel_fog.rs` to verify three core modern 3D rendering GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Tiled Light Culling + Forward+ Multi-Light Shading:**
   - Splits a `64x64` screen into `8x8` tiles (`64` tiles) with `32` structured point lights spanning tight local accents, medium clusters, and wide quadrant lights.
   - Runs a compute culling pass (`cs_5_0`) using `groupshared` tile counters, `GroupMemoryBarrierWithGroupSync`, and `InterlockedAdd` (both workgroup-local and global atomic offset allocation) to write compacted per-tile light indices and `(offset, count)` headers into `RWStructuredBuffer`s.
   - Transitions the compacted light buffers from `UNORDERED_ACCESS` to `PIXEL_SHADER_RESOURCE` and executes a Forward+ graphics shading pass (`vs_5_0` + `ps_5_0`) where each pixel reads its tile header and loops strictly over its culled light list to accumulate attenuated multi-light diffuse lighting into `RGBA8_UNORM`.
   - Verifies exact per-tile counts and sorted light index sets (`64/64` tiles, `390/2048` compacted light-tile indices, `2..9` active lights per tile), zero overlap or gaps across compacted ranges, and all `4096/4096` lit pixels against the CPU reference on both adapters.
2. **Reversed-Z Hi-Z Occlusion Pyramid + AABB Occlusion Culling:**
   - Renders occluder geometry (left wall at `z = 0.80`, mip-4-aligned closer pillar at `z = 0.90`, bottom-right block at `z = 0.50`, plus a farther `z = 0.30` quad rejected by `GREATER_EQUAL`) into a `64x64` reversed-Z `D32_FLOAT` (`R32_TYPELESS`) depth buffer cleared to `0.0`.
   - Builds a 7-mip (`64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1`) conservative Hi-Z min-depth pyramid in `R32_FLOAT` using per-mip `TextureSrv` and `StorageImage` UAV views with explicit UAV barriers between mip dispatches.
   - Dispatches an occlusion-test compute shader testing `32` candidate AABBs (visible in front, partially visible straddling occluder edges, fully occluded behind walls/blocks/pillar, and explicit mip `0..6` coverage) by sampling the selected Hi-Z mip via point-clamp `SampleLevel`.
   - Verifies bit-exact readback across all `7` mip levels (`5461/5461` texels, `max_err = 0.0e0`) and `32/32` exact visibility decisions (`17` visible, `15` occluded) identically on both adapters.
3. **3D Volumetric Froxel Fog Injection, Beer-Lambert Integration, and Aerial Perspective Composite:**
   - Injects spatially varying atmospheric extinction density and two localized colored scattering plumes (warm amber and cool cyan) into a `32x32x16` `R16G16B16A16_FLOAT` `Texture3D` via compute `RWTexture3D` UAV.
   - Integrates front-to-back Beer-Lambert transmittance (`exp(-sigma * dz)`) and energy-conserving slice in-scattering across all `16` depth slices into a second `32x32x16` `Texture3D` UAV while recording two full 16-slice probe columns.
   - Composites aerial perspective fog onto a `64x64` multi-depth scene (`R16G16B16A16_FLOAT`) via trilinear `SampleLevel` across near, mid-near, mid-far, and far depth bands.
   - Verifies strict monotonic Beer-Lambert transmittance decay across all `16` depth slices (`32/32` probe voxels, `max_err = 0.00016`) and all `4096/4096` trilinear-composited pixels (`max_err <= 0.00094`) on both adapters.

No extra `al-rhi` source changes were required: `groupshared` + `InterlockedAdd` tiled compaction into Forward+ pixel shader `StructuredBuffer` SRVs, reversed-Z `GREATER_EQUAL` depth rendering into a 7-mip `R32_FLOAT` per-mip SRV/UAV Hi-Z pyramid with UAV barriers and `SampleLevel` occlusion queries, and two-stage `32x32x16` `RGBA16_FLOAT` `Texture3D` froxel injection/integration with trilinear aerial-perspective compositing all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry790_tiled_cull_hiz_and_froxel_fog.rs`
- `docs/devlog/entries/0790_m14_rhi_tiled_cull_hiz_pyramid_froxel_fog.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry790_tiled_light_culling_and_forward_plus_dual_adapter` | PASS (`tiles=64/64 exact, compacted=390/2048, per_tile_range=[2..9], pixels=4096/4096, exact=3708, max_lsb_err=1`) | PASS (`tiles=64/64 exact, compacted=390/2048, per_tile_range=[2..9], pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry790_reversed_z_hiz_pyramid_and_occlusion_cull_dual_adapter` | PASS (`mips=7/7, 5461/5461 texels, max_err=0.0e0, visibility=32/32 exact, visible=17, occluded=15`) | PASS (`mips=7/7, 5461/5461 texels, max_err=0.0e0, visibility=32/32 exact, visible=17, occluded=15`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry790_volumetric_froxel_3d_injection_integration_composite_dual_adapter` | PASS (`probes=32/32, max_err=0.00016, composite=4096/4096, max_err=0.00094, avg_band_T=[0.8092, 0.4757, 0.3234, 0.2538]`) | PASS (`probes=32/32, max_err=0.00016, composite=4096/4096, max_err=0.00084, avg_band_T=[0.8090, 0.4756, 0.3233, 0.2537]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry790_tiled_cull_hiz_and_froxel_fog -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry790_tiled_cull_hiz_and_froxel_fog -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.93s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-790`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-790`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry790_tiled_cull_hiz_and_froxel_fog -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry790_tiled_cull_hiz_and_froxel_fog -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.67s`).
