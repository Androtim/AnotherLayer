# Entry #815: M14 `al-rhi` Dual-Adapter Volumetric Cloud Raymarch (3D LUT + Temporal Reprojection + ACES), Clustered Forward+ (Count-Buffered Indirect + 4-Tap PCF Shadow), and 2D Jump Flood SDF + Soft Shadows

**Date:** 2026-12-24
**Branch:** `entry815-m14-rhi-volumetric-clouds-clustered-fwd-jfa-sdf`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry815_volumetric_clouds_clustered_fwd_jfa.rs` to verify three real-time AAA rendering and GPU-driven compute-to-graphics pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Volumetric Cloud Raymarch (3D LUT/Noise Texture) + Temporal Reprojection + ACES Tonemap (`entry815_volumetric_cloud_raymarch_3d_lut_and_temporal_reproj_dual_adapter`):**
   - Uploads a `16x16x16` procedural 3D density/detail noise volume (`Texture3D<float4>`, `R8G8B8A8_UNORM`) via `CopyBufferToTexture`.
   - Compute Pass 1 (`cs_5_0`) raymarches shadowed volumetric clouds across a horizontal slab using trilinear wrap sampling, Beer-Lambert sun transmittance, Beer-Powder silver lining, and dual-lobe Henyey-Greenstein phase scattering into an offscreen `64x64` `RGBA16F` HDR buffer.
   - Compute Pass 2 (`cs_5_0`) applies temporal reprojection against a history buffer containing an intentional stale magenta ghosting spike with 3x3 neighborhood variance clamping (`m1 +/- 1.25 * sigma`), followed by ACES filmic tonemapping and sRGB gamma into `64x64` `R8G8B8A8_UNORM`.
   - Verifies strong forward-scattering HG peak near the sun (`2.006` vs `1.353`), cloud transmittance attenuation (`min_trans=0.0024`), strict clamping of the stale history ghosting outlier (`[193, 198, 210, 255]` matching CPU oracle), and `4096/4096` pixels against the CPU reference (`max_lsb_err=1` on both adapters).

2. **Clustered Forward+ Light Assignment + GPU-Driven Count-Buffered `DrawIndexedIndirect` + 4-Tap PCF Shadow Map (`entry815_clustered_forward_plus_indirect_count_and_pcf_shadow_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) assigns 64 point lights into a `4x4x4` 3D frustum cluster grid (`RWStructuredBuffer<uint>` light index list + per-cluster `(offset, count)` grid using `InterlockedAdd`), producing `856` cluster-light references matching the CPU oracle 100%.
   - Compute Pass 2 (`cs_5_0`) runs frustum, backface, and distance culling on 12 instanced geometry candidates (6 valid, 6 culled) and appends surviving `DrawIndexedArguments` into an indirect argument buffer plus an atomic draw-count buffer (`culled_draws=6/12`).
   - Graphics Pass 3 (`vs_5_0` depth-only) renders the shadow-casting occluder into a `64x64` `D32_FLOAT` shadow map.
   - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) executes count-buffered `DrawIndexedIndirect` (`count_buf_id`), shading from per-cluster point light lists and 4-tap PCF shadow filtering into `64x64` `R8G8B8A8_UNORM`.
   - Verifies exact culled draw count (`6/12`), exact cluster light counts, shadowed vs sunlit floor contrast (`[22, 24, 30, 255]` vs `[117, 114, 109, 255]`), distinct quadrant point-light color dominance, and `4096/4096` pixels against the CPU reference (`exact=3868, max_lsb_err=1` on RTX 4060 Ti; `exact=4096, max_lsb_err=0` on Lavapipe).

3. **Jump Flood Algorithm (JFA) 2D Signed Distance Field + Soft Contact Shadows + Anti-Aliased Isoline Contours (`entry815_jump_flood_2d_sdf_soft_shadows_and_contour_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) seeds two 2D occluder shapes (circle + box) into a `64x64` `RGBA32F` dual-coordinate buffer (nearest inside and outside seeds).
   - Compute Passes 2..7 (`cs_5_0`) execute `log2(64) = 6` ping-pong JFA passes (`step=32, 16, 8, 4, 2, 1`) with explicit UAV and resource barriers between every step.
   - Compute Pass 8 (`cs_5_0`) resolves the signed distance field into `64x64` `R32_FLOAT`, and Compute Pass 9 (`cs_5_0`) marches SDF soft contact shadows toward a 2D light source and overlays anti-aliased distance isoline contours into `64x64` `R8G8B8A8_UNORM`.
   - Verifies GPU JFA SDF against the CPU JFA oracle (`max_jfa_err=0.000004` on RTX 4060 Ti, `0.000000` on Lavapipe) and exact brute-force Euclidean SDF (`mean_euclid_err=0.00010`), soft shadow umbra darkening, and `4096/4096` pixels against the CPU reference (`exact=3906, max_lsb_err=1` on RTX 4060 Ti; `exact=4096, max_lsb_err=0` on Lavapipe).

No `al-rhi` runtime source changes were needed: 3D texture upload (`CopyBufferToTexture` with `depth=16`) and trilinear wrap sampling, GPU-driven `InterlockedAdd` cluster assignment + count-buffered `DrawIndexedIndirect` + `D32_FLOAT` PCF shadow sampling, and 6-pass ping-pong `RGBA32F` JFA compute chains all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry815_volumetric_clouds_clustered_fwd_jfa.rs`
- `docs/devlog/entries/0815_m14_rhi_volumetric_clouds_clustered_fwd_jfa_sdf.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry815_volumetric_cloud_raymarch_3d_lut_and_temporal_reproj_dual_adapter` | PASS (`cloud_px=2553, clear_px=1496, min_trans=0.0024, max_hdr_err=0.00098, pixels=4096/4096, exact=2609, max_lsb_err=1`) | PASS (`cloud_px=2553, clear_px=1496, min_trans=0.0024, max_hdr_err=0.00513, pixels=4096/4096, exact=4003, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry815_clustered_forward_plus_indirect_count_and_pcf_shadow_dual_adapter` | PASS (`culled_draws=6/12, cluster_refs=856, shadow=[22,24,30] vs sunlit=[117,114,109], pixels=4096/4096, exact=3868, max_lsb_err=1`) | PASS (`culled_draws=6/12, cluster_refs=856, shadow=[22,24,30] vs sunlit=[117,114,109], pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry815_jump_flood_2d_sdf_soft_shadows_and_contour_dual_adapter` | PASS (`inside=500, outside=3596, max_jfa_err=0.000004, mean_euclid_err=0.00010, pixels=4096/4096, exact=3906, max_lsb_err=1`) | PASS (`inside=500, outside=3596, max_jfa_err=0.000000, mean_euclid_err=0.00010, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --test entry815_volumetric_clouds_clustered_fwd_jfa --lib -j 4 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry815_volumetric_clouds_clustered_fwd_jfa -j 4 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`4.88s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry815_volumetric_clouds_clustered_fwd_jfa --lib -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry815_volumetric_clouds_clustered_fwd_jfa -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.83s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check`: passed.
