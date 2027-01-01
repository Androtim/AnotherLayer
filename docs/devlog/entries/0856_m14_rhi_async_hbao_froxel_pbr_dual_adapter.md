# Entry #856: M14 `al-rhi` Dual-Adapter Async Compute HBAO + Cross-Bilateral Blur + Timeline Composite, 3D Froxel Volumetric Fog, and Prefiltered Cubemap IBL PBR Reflections

**Date:** 2027-01-01
**Branch:** `entry856-m14-rhi-async-hbao-froxel-pbr-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry856_async_ssao_froxel_fog_rt_reflections_dual_adapter.rs` to verify three multi-pass D3D12-on-Vulkan graphics and async-compute rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Async Compute HBAO + 5x5 Depth/Normal-Aware Cross-Bilateral Blur + Timeline Semaphore Graphics Composite (`entry856_async_compute_hbao_cross_bilateral_blur_timeline_composite_dual_adapter`):**
   - Direct queue renders a 3D crevice scene (open backdrop wall at `z = 0.80` flanked by two foreground walls at `z = 0.40` with distinct normals forming a 6-pixel canyon) into `R32_TYPELESS` depth (`D32_FLOAT` DSV / `R32_FLOAT` SRV), `R16G16B16A16_FLOAT` view-space normal, and `R16G16B16A16_FLOAT` lit color, then signals timeline fence `F = 1`.
   - Async Compute queue waits for `F = 1`, runs an 8-direction x 4-step Horizon-Based Ambient Occlusion (HBAO) pass into an `R32_FLOAT` UAV, issues an explicit UAV barrier, runs a 5x5 depth-aware and normal-aware cross-bilateral blur into a second `R32_FLOAT` UAV, and signals timeline fence `F = 2`.
   - Direct queue waits for `F = 2`, composites blurred AO onto `64x64` `R8G8B8A8_UNORM`, reads back final color and blurred AO, and signals timeline fence `F = 3`.
   - Verifies monotonic timeline fence progression (`fence = 3`), strong crevice darkening (`0.6857`) vs unoccluded open wall (`1.0000`), edge preservation across the foreground depth jump (`fg_edge_ao = 1.0000`, zero dark bleed), AO accuracy (`max_ao_err = 0.000073`), all `4096/4096` pixels against the CPU reference (`max_lsb = 1`), and strict zero-leak teardown on both adapters.

2. **3D Froxel Volumetric Fog Injection + Ray-March Prefix Accumulation + Scene Lookup Composite (`entry856_froxel_volumetric_fog_injection_prefix_raymarch_composite_dual_adapter`):**
   - Compute Pass A (`cs_5_0`) injects analytic height-dependent ground mist plus a localized warm volumetric spotlight cloud (scattering RGB + extinction A) into a `32x32x16` `Texture3D` (`R16G16B16A16_FLOAT`) UAV (`RWTexture3D<float4>`).
   - Compute Pass B (`cs_5_0`) integrates Beer-Lambert transmittance and in-scattering front-to-back across all 16 depth slices into a second `32x32x16` `Texture3D` (`R16G16B16A16_FLOAT`) UAV and records a 16-slice transmittance trace buffer.
   - Graphics Pass C (`vs_5_0` + `ps_5_0`) renders near, mid, and far geometry with `D32_FLOAT` depth testing, samples the integrated 3D froxel volume via `SampleLevel` using `(screen_uv.x, screen_uv.y, linear_depth)`, and composites aerial perspective onto `64x64` `R8G8B8A8_UNORM`.
   - Verifies strict monotonic Beer-Lambert transmittance decay (`0.9225` at slice 0 down to `0.1561` at slice 15, `max_trans_err = 0.000193`), all `4096/4096` pixels against the CPU reference (`max_lsb = 1`), and strict zero-leak teardown on both adapters.

3. **Prefiltered Cubemap IBL PBR Specular Reflections (`entry856_prefiltered_cubemap_ibl_pbr_specular_reflections_dual_adapter`):**
   - Uploads a 4-mip `TextureCube` (`16x16`, `8x8`, `4x4`, `2x2` x 6 faces = 24 subresources) with distinct per-face colors at mip 0 and progressively roughness-prefiltered mips 1..3.
   - Graphics pass (`vs_5_0` + `ps_5_0`) renders a 2x2 grid of PBR spheres spanning smooth dielectric (`roughness = 0.0`, `F0 = 0.04`), mirror gold (`roughness = 0.0`), brushed chrome (`roughness = 0.5`, midpoint `lod = 1.5`), and rough aluminum (`roughness = 1.0`, `lod = 3.0`), sampling `TextureCube` via `SampleLevel(samp, R, roughness * 3.0)` with Schlick Fresnel reflectance.
   - Verifies all 6 cubemap faces are sampled (`[376, 376, 388, 372, 384, 384]`), dielectric Fresnel rim brightening (`[46, 52, 68, 255]` center vs `[123, 35, 118, 255]` rim), smooth-to-rough mip selection and midpoint mip interpolation, all `4096/4096` pixels against the CPU reference (`max_lsb = 1`), and strict zero-leak teardown on both adapters.

No `al-rhi` runtime source changes were required: cross-queue Direct -> Async Compute -> Direct timeline fence synchronization, `RWTexture3D<float4>` / `Texture3D<float4>` trilinear `SampleLevel` froxel raymarching, and 24-subresource 4-mip `TextureCube` IBL `SampleLevel` mip interpolation all passed cleanly with zero leaks on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry856_async_ssao_froxel_fog_rt_reflections_dual_adapter.rs`
- `docs/devlog/entries/0856_m14_rhi_async_hbao_froxel_pbr_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry856_async_compute_hbao_cross_bilateral_blur_timeline_composite_dual_adapter` | PASS (`fence=3, open_wall_ao=1.0000, crevice_ao=0.6857, fg_edge_ao=1.0000, max_ao_err=0.000073, pixels=4096/4096, max_lsb=1`) | PASS (`fence=3, open_wall_ao=1.0000, crevice_ao=0.6857, fg_edge_ao=1.0000, max_ao_err=0.000073, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry856_froxel_volumetric_fog_injection_prefix_raymarch_composite_dual_adapter` | PASS (`trans[0]=0.9225, trans[15]=0.1561, max_trans_err=0.000193, pixels=4096/4096, max_lsb=1`) | PASS (`trans[0]=0.9225, trans[15]=0.1561, max_trans_err=0.000193, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry856_prefiltered_cubemap_ibl_pbr_specular_reflections_dual_adapter` | PASS (`faces_hit=[376, 376, 388, 372, 384, 384], diel_center=[46, 52, 68, 255], diel_rim=[123, 35, 118, 255], brushed=[89, 101, 178, 255], rough=[128, 122, 133, 255], pixels=4096/4096, max_lsb=1`) | PASS (`faces_hit=[376, 376, 388, 372, 384, 384], diel_center=[46, 52, 68, 255], diel_rim=[123, 35, 118, 255], brushed=[89, 102, 178, 255], rough=[128, 122, 133, 255], pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --lib --tests -j 3 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry856_async_ssao_froxel_fog_rt_reflections_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`0.63s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry856_async_ssao_froxel_fog_rt_reflections_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`4.63s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-856`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-856`: passed.
