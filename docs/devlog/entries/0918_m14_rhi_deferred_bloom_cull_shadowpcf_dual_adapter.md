# Entry #918: M14 `al-rhi` Dual-Adapter 3-MRT Deferred PBR Shading, HDR Separable Compute Bloom + Tone-Map, GPU Frustum-Cull -> `ExecuteIndirect` Multi-Object Draw, and Depth-Biased Shadow Map -> `SampleCmpLevelZero` PCF E2E

**Date:** 2027-01-01
**Branch:** `feat/entry918-m14-gpu-deferred-bloom-cull-shadowpcf`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry918_deferred_bloom_cull_shadowpcf_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU rendering pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **3-MRT Deferred PBR G-Buffer -> Lighting (`entry918_deferred_pbr_gbuffer_lighting_dual_adapter`):**
   - Pass 1 writes `R8G8B8A8_UNORM` albedo, `R16G16B16A16_SNORM` signed world-space normals, and `D32_FLOAT` depth for three distinct faces (specular-peak face aligned with the Blinn-Phong half-vector, diffuse lit face, and back-facing ambient-only face with negative signed normal components).
   - Pass 2 transitions all three targets to `PIXEL_SHADER_RESOURCE` (`D32_FLOAT` bound as an `R32_FLOAT` SRV) and computes directional diffuse + specular + depth-attenuated shading alongside depth-classified sky background.
   - Readback verifies all `4096/4096` pixels (`max_diff=1` on both adapters) cleanly separate specular (`[255, 196, 175, 255]`), diffuse (`[37, 138, 65, 255]`), ambient (`[10, 18, 33, 255]`), and sky background (`[20, 31, 51, 255]`) regions, plus strict zero-leak teardown.

2. **HDR Emissive Separable Compute Bloom + Tone-Map (`entry918_hdr_separable_compute_bloom_tonemap_dual_adapter`):**
   - Graphics Pass 0 renders a bright HDR emissive core (`[6.0, 3.0, 0.8]`) and a sub-threshold control patch (`[0.6, 0.6, 0.6]`) into a `64x64` `R16G16B16A16_FLOAT` render target.
   - Compute Pass 1 extracts above-threshold energy (`threshold = 1.0`) into a `RWTexture2D<float4>` storage image, Compute Pass 2 runs a 9-tap horizontal Gaussian blur, and Compute Pass 3 runs a 9-tap vertical Gaussian blur.
   - Graphics Pass 4 composites HDR + bloom with Reinhard tone-mapping into `R8G8B8A8_UNORM`.
   - Readback verifies every float16 bloom texel is finite (`max_bloom_err=0.0031`, zero NaN/Inf), confirms monotonic bloom halo decay in horizontal (`[150, 124, 91, 53]`), vertical (`[150, 124, 91, 53]`), and diagonal (`100` vs bg `23`) directions, verifies zero bloom bleed around the sub-threshold patch, confirms smooth HDR core rolloff (`[230, 207, 113, 255]`), and matches all `4096/4096` pixels (`max_diff=1` on both adapters), plus strict zero-leak teardown.

3. **GPU Frustum Culling -> `ExecuteIndirect` Multi-Object Draw (`entry918_gpu_frustum_cull_execute_indirect_dual_adapter`):**
   - Uploads 16 world objects (8 inside the `[-1, 1]^2` frustum at non-contiguous indices `{0, 2, 3, 5, 8, 10, 13, 15}` and 8 outside).
   - Compute Pass 1 tests all 16 objects in parallel, compacts the 8 visible transforms via `InterlockedAdd`, and populates `D3D12_DRAW_ARGUMENTS` (`[6, 8, 0, 0]`).
   - Graphics Pass 2 draws only the 8 visible tiles in a single `DrawIndirect` call.
   - Readback verifies indirect args `[6, 8, 0, 0]`, exact compacted ID set `{0, 2, 3, 5, 8, 10, 13, 15}`, and all `4096/4096` rendered pixels (`visible_px=800`, `max_diff=1` on both adapters) with zero culled tiles drawn, plus strict zero-leak teardown.

4. **Depth-Biased Shadow Map -> `SampleCmpLevelZero` PCF Pass (`entry918_shadow_map_depth_bias_pcf_dual_adapter`):**
   - Pass 1 renders a sloped receiver plane (`z = 0.65 + 0.10 * u`) and a closer center occluder quad (`z = 0.30`) into a `64x64` `D32_FLOAT` shadow map with `depth_bias = 2` and `slope_scaled_depth_bias = 1.5`.
   - Pass 2 transitions the shadow map to an `R32_FLOAT` SRV and shades a `128x128` receiver plane using `SamplerComparisonState` (`COMPARISON_MIN_MAG_MIP_LINEAR`, `COMPARISON_FUNC_LESS_EQUAL`) via `SampleCmpLevelZero`.
   - Readback verifies crisp umbra interior (`3136` pixels, `diff=0`), acne-free lit exterior (`11200` pixels, `diff=0`), and smooth 2x2 bilinear PCF penumbra transitions (`512` penumbra pixels, `left_pcf=(173,87)`, `right_pcf=(87,173)` on both adapters), plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry918_deferred_bloom_cull_shadowpcf_dual_adapter.rs`
- `docs/devlog/entries/0918_m14_rhi_deferred_bloom_cull_shadowpcf_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry918_deferred_pbr_gbuffer_lighting_dual_adapter` | PASS (`pixels=4096/4096, max_diff=1, spec=[255,196,175,255], diff=[37,138,65,255], amb=[10,18,33,255], bg=[20,31,51,255]`) | PASS (`pixels=4096/4096, max_diff=1, spec=[255,196,175,255], diff=[37,138,65,255], amb=[10,18,33,255], bg=[20,31,51,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry918_hdr_separable_compute_bloom_tonemap_dual_adapter` | PASS (`pixels=4096/4096, max_diff=1, max_bloom_err=0.0031, core=[230,207,113,255], halo_h=[150,124,91,53], halo_v=[150,124,91,53], diag=100, bg=[23,23,23,255]`) | PASS (`pixels=4096/4096, max_diff=1, max_bloom_err=0.0031, core=[230,207,113,255], halo_h=[150,124,91,53], halo_v=[150,124,91,53], diag=100, bg=[23,23,23,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry918_gpu_frustum_cull_execute_indirect_dual_adapter` | PASS (`args=[6,8,0,0], compacted_ids={0,2,3,5,8,10,13,15}, pixels=4096/4096, visible_px=800, max_diff=1`) | PASS (`args=[6,8,0,0], compacted_ids={0,2,3,5,8,10,13,15}, pixels=4096/4096, visible_px=800, max_diff=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry918_shadow_map_depth_bias_pcf_dual_adapter` | PASS (`umbra=3136 (diff=0), lit=11200 (diff=0), penumbra=512, left_pcf=(173,87), right_pcf=(87,173)`) | PASS (`umbra=3136 (diff=0), lit=11200 (diff=0), penumbra=512, left_pcf=(173,87), right_pcf=(87,173)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry918_deferred_bloom_cull_shadowpcf_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.77s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry918_deferred_bloom_cull_shadowpcf_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.39s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
