# Entry #851: M14 `al-rhi` Dual-Adapter 4-MRT Deferred G-Buffer + Tiled 16-Point-Light Shading, 4-Level Hi-Z SSR + Bilateral Blur, and Compute Terrain Heightmap + Frustum-Culled Instanced Patches + Height Fog

**Date:** 2026-12-24
**Branch:** `entry851-m14-rhi-deferred-gbuffer-tiled-lights-ssr-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry851_deferred_gbuffer_tiled_lights_ssr_dual_adapter.rs` to verify three AAA multi-pass D3D12-on-Vulkan rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **4-MRT Deferred G-Buffer + Compute Tiled 16-Point-Light Deferred Shading (`entry851_deferred_4mrt_gbuffer_tiled_16_point_lights_dual_adapter`):**
   - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) renders a multi-object 3D scene (backdrop plane plus 4 overlapping 3D objects at distinct depths with `LESS` depth testing and depth write enabled) into 4 simultaneous color render targets (`RT0` `R8G8B8A8_UNORM` albedo + metallic, `RT1` `R16G16B16A16_FLOAT` world normal + roughness, `RT2` `R11G11B10_FLOAT` emissive, `RT3` `R16G16B16A16_FLOAT` world position + AO) and `R32_TYPELESS` (`D32_FLOAT` DSV / `R32_FLOAT` SRV).
   - Compute Pass 2 (`cs_5_0`, `8x8` threadgroups = 64 tiles) reduces per-tile depth min/max in `groupshared` memory, culls 16 point lights against each tile's world AABB and depth range into a `groupshared` light list via `InterlockedAdd`, writes per-tile light counts for verification, and shades every pixel with diffuse + specular PBR lighting, AO, and `R11G11B10_FLOAT` emissive radiance.
   - Verifies exact culled light counts across all 64 tiles (`1..9` lights/tile, average `4.30`), depth occlusion where the closer emissive core overwrites the metallic pillar at `(24, 24)`, all `4096/4096` pixels against the CPU reference (`max_lsb = 1`), and strict zero-leak teardown on both adapters.

2. **Screen-Space Reflections (SSR) 4-Level Hi-Z Min-Z Depth Pyramid Raymarch + Bilateral Depth-Aware Blur (`entry851_ssr_hiz_4level_raymarch_bilateral_blur_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) synthesizes a `64x64` scene with a 4-band emissive wall (`z = 0.80`), a foreground pillar occluder (`z = 0.48`), and a sloping reflective floor (`z = 0.50..0.24`) with alternating mirror (`roughness = 0.08`) and semi-rough (`roughness = 0.42`) strips into `RGBA16F` color, `RGBA16F` normal+roughness, and mip 0 of a 4-mip `R32_FLOAT` Hi-Z texture.
   - Compute Pass 2 (`cs_5_0`, 3 dispatches with explicit UAV barriers) downsamples the 4-level min-Z depth pyramid (`64x64 -> 32x32 -> 16x16 -> 8x8`).
   - Compute Pass 3 (`cs_5_0`) marches screen-space reflection rays hierarchically against the 4-level Hi-Z pyramid (skipping coarse cells up to mip 3, refining down to mip 0, and testing thickness), recording exact wall hits (`1396`), pillar hits (`532`), and Hi-Z coarse skips (`256`).
   - Compute Pass 4 (`cs_5_0`) applies a 5x5 depth-aware and normal-aware bilateral blur (sharp on mirror strips, wider on rough strips, edge-stopped across the pillar depth discontinuity) and composites into `64x64` `R8G8B8A8_UNORM`, verifying all `4096/4096` pixels (`max_lsb = 1`) and strict zero-leak teardown on both adapters.

3. **Compute Procedural Terrain Heightmap (`R32F`) + Normal Map (`RGBA16F`) -> Frustum-Culled Instanced Patch Mesh Rendering + Exponential Height Fog (`entry851_compute_terrain_heightmap_instanced_patches_frustum_cull_fog_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) generates a `64x64` analytic multi-octave `R32_FLOAT` terrain heightmap (`[0.020..0.836]`).
   - Compute Pass 2 (`cs_5_0`) computes finite-difference terrain surface normals into a `64x64` `R16G16B16A16_FLOAT` normal map.
   - Compute Pass 3 (`cs_5_0`) frustum-culls 20 candidate terrain patches (16 visible in a 4x4 grid, 4 out-of-frustum), compacts surviving `PatchInstance` descriptors, and writes `DrawInstanced` indirect arguments (`[96, 16, 0, 0]`) plus the GPU indirect draw count (`1`).
   - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) runs `DrawIndirect` with `count_buf_id`: the vertex shader fetches `gHeightmap` (`SampleLevel`) per vertex to displace elevation and `D32_FLOAT` depth, and the pixel shader lights each pixel with `gNormalMap`, elevation biome blending, and exponential height fog into `64x64` `R8G8B8A8_UNORM`.
   - Verifies exact heightmap readback (`max_hm_err <= 0.000001`), indirect draw arguments and count, all `4096/4096` pixels (`max_lsb = 1`), and strict zero-leak teardown on both adapters.

No `al-rhi` runtime source changes were required: 4-MRT mixed-format rendering including `R11G11B10_FLOAT`, `groupshared` tiled light binning, 4-mip `R32_FLOAT` Hi-Z UAV downsampling + multi-mip SRV raymarching, bilateral filtering, and vertex-shader texture fetch under `DrawIndirect` with a GPU count buffer all passed cleanly with zero leaks on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry851_deferred_gbuffer_tiled_lights_ssr_dual_adapter.rs`
- `docs/devlog/entries/0851_m14_rhi_deferred_gbuffer_tiled_lights_ssr_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry851_deferred_4mrt_gbuffer_tiled_16_point_lights_dual_adapter` | PASS (`tiles=64, lights_per_tile=[1..9], avg=4.30, overlap_px=[45, 106, 90, 255], pixels=4096/4096, max_lsb=1`) | PASS (`tiles=64, lights_per_tile=[1..9], avg=4.30, overlap_px=[45, 106, 90, 255], pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry851_ssr_hiz_4level_raymarch_bilateral_blur_dual_adapter` | PASS (`floor_hits=1928, wall_hits=1396, pillar_hits=532, hiz_coarse_skips=256, pixels=4096/4096, max_lsb=1`) | PASS (`floor_hits=1928, wall_hits=1396, pillar_hits=532, hiz_coarse_skips=256, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry851_compute_terrain_heightmap_instanced_patches_frustum_cull_fog_dual_adapter` | PASS (`draw_args=[96, 16, 0, 0], draw_count=1, hm=[0.020..0.836], max_hm_err=0.000001, pixels=4096/4096, max_lsb=1`) | PASS (`draw_args=[96, 16, 0, 0], draw_count=1, hm=[0.020..0.836], max_hm_err=0.000000, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --lib --test entry851_deferred_gbuffer_tiled_lights_ssr_dual_adapter -j 6 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry851_deferred_gbuffer_tiled_lights_ssr_dual_adapter -j 6 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`1.41s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --lib --test entry851_deferred_gbuffer_tiled_lights_ssr_dual_adapter -j 6 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry851_deferred_gbuffer_tiled_lights_ssr_dual_adapter -j 6 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`2.07s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-851`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-851`: passed.
