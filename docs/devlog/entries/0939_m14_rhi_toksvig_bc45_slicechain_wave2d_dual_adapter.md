# Entry #939: M14 `al-rhi` Dual-Adapter Compute Normal-Map Mip Re-Normalization + Toksvig Roughness AA, `BC4_UNORM` + `BC5_UNORM` Tangent Normal Shading, 4-Slice `Texture2DArray` Chained `CopyTextureRegion` Blits, and 3-Buffer `R32_FLOAT` 2D Wave Equation Ripple Simulation E2E

**Date:** 2027-01-01
**Branch:** `feat/entry939-m14-gpu-toksvig-bc45-slicechain-wave2d`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry939_toksvig_bc45_slicechain_wave2d_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Normal-Map Mip Re-Normalization + Toksvig Roughness AA (`entry939_compute_normal_mip_renorm_toksvig_aa_dual_adapter`):**
   - Uploads a high-frequency `64x64` normal + roughness texture (`R32G32B32A32_FLOAT`, 4 mips) with alternating steep microfacet tilts and sharp base roughness (`0.08`) at mip 0.
   - Executes 3 compute mip-downsample dispatches (`mip 0 -> 1 -> 2 -> 3`) averaging 2x2 normal blocks, re-normalizing the averaged normal to unit length, and computing Toksvig roughness variance `(1 - |n_avg|) / max(|n_avg|, 0.05)` with explicit UAV barriers between hops.
   - Graphics pass renders GGX specular shading sampling mip 0 on the left half and mip 2 on the right half via `SampleLevel`.
   - Readback verifies mip 2 (`16x16`) and mip 3 (`8x8`) normals have unit length (`max_len_err=0.000000`), Toksvig roughness rises from `0.08` to `0.5542` (`max_mip2_err=0.000000`, `max_mip3_err=0.000000`), mip 2 softens the specular peak from `peak_mip0_r=254` down to `peak_mip2_r=44`, all `4096/4096` shaded pixels match CPU reference (`max_shade_diff=1` RTX 4060 Ti / `0` Lavapipe), and strict zero-leak teardown.

2. **`BC4_UNORM` + `BC5_UNORM` Tangent Normal Shading (`entry939_bc4_bc5_unorm_tangent_normal_shading_dual_adapter`):**
   - Uploads valid pre-encoded `64x64` `BC4_UNORM` AO/height (including an 8-level interpolated 4x4 block ramp in the bottom-right quadrant) and `BC5_UNORM` tangent-normal XY textures across 4 quadrants.
   - Pixel shader reconstructs `Z = sqrt(saturate(1 - x^2 - y^2))` and shades with a directional light attenuated by BC4 occlusion into `R8G8B8A8_UNORM`.
   - Readback verifies lit vs away-tilted normal separation (`tl_r=255`, `tr_r=49`), exact BC4 occlusion attenuation (`bl_r=90`, `ao_ratio=0.353` vs `90/255 = 0.353`), strictly decreasing 4x4 BC4 sub-block ramp (`br_ramp=[186, 163, 114, 46]` RTX 4060 Ti / `[186, 163, 116, 47]` Lavapipe), all `4096/4096` pixels within tolerance (`max_diff=2` RTX 4060 Ti / `1` Lavapipe), and strict zero-leak teardown.

3. **4-Slice `Texture2DArray` Chained `CopyTextureRegion` Blits (`entry939_tex2d_array_4slice_chained_copy_region_dual_adapter`):**
   - Uploads ONLY Slice 0 of a `32x32` 4-slice `R8G8B8A8_UNORM` `Texture2DArray` containing a base gradient and a Red top-left corner stamp `[2..10, 2..10]`.
   - Chains GPU-to-GPU `CopyTextureToTextureRegion` copies (`Slice 0 -> 1 -> 2 -> 3`) with per-subresource `EnhancedBarriers` and draws a distinct colored corner stamp onto each destination slice (Green top-right on Slice 1, Blue bottom-left on Slice 2, Yellow bottom-right on Slice 3).
   - Composites all 4 slices via `Texture2DArray<float4>.Load()` into a `64x64` 2x2 grid render target.
   - Readback verifies all `4096/4096` pixels bit-exact (`max_diff=0` on both adapters), confirming Slice 3 carries the inherited base plus all 4 corner stamps (`TL:[240, 30, 30, 255]`, `TR:[30, 235, 45, 255]`, `BL:[40, 100, 245, 255]`, `BR:[245, 220, 35, 255]`), and strict zero-leak teardown.

4. **3-Buffer `R32_FLOAT` 2D Wave Equation Ripple Simulation (`entry939_r32f_3buf_wave2d_ripple_sim_dual_adapter`):**
   - Uploads a radially symmetric Gaussian impulse centered at `(32, 32)` into two `64x64` `R32_FLOAT` heightfields (`A`, `B`) and executes 3 rotating compute wave-equation steps (`u_next = 2*u_curr - u_prev + 0.22 * laplacian(u_curr)`) across `(A, B -> C)`, `(B, C -> A)`, and `(C, A -> B)` with explicit UAV barriers.
   - Graphics pass renders finite-difference normal shading of the final `R32_FLOAT` heightfield into `R8G8B8A8_UNORM`.
   - Readback verifies all `4096/4096` `R32_FLOAT` heights match CPU reference (`max_h_err=0.000000`), exact 4-way radial symmetry (`max_sym_err=0.000000`), expanding wavefront crest (`h_center=-0.1183`, `ring_peak=0.2600` at `r=2`, `far_corner=0.0000`), all `4096/4096` shaded pixels (`max_shade_diff=1` RTX 4060 Ti / `0` Lavapipe), and strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry939_toksvig_bc45_slicechain_wave2d_dual_adapter.rs`
- `docs/devlog/entries/0939_m14_rhi_toksvig_bc45_slicechain_wave2d_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry939_compute_normal_mip_renorm_toksvig_aa_dual_adapter` | PASS (`mip2_rough=0.5542`, `max_mip_err=0.000000`, `max_len_err=0.000000`, `peak_mip0_r=254`, `peak_mip2_r=44`, `max_shade_diff=1`) | PASS (`mip2_rough=0.5542`, `max_mip_err=0.000000`, `max_len_err=0.000000`, `peak_mip0_r=254`, `peak_mip2_r=44`, `max_shade_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry939_bc4_bc5_unorm_tangent_normal_shading_dual_adapter` | PASS (`tl_r=255`, `tr_r=49`, `bl_r=90`, `ao_ratio=0.353`, `br_ramp=[186, 163, 114, 46]`, `max_diff=2`) | PASS (`tl_r=255`, `tr_r=49`, `bl_r=90`, `ao_ratio=0.353`, `br_ramp=[186, 163, 116, 47]`, `max_diff=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry939_tex2d_array_4slice_chained_copy_region_dual_adapter` | PASS (`4096/4096` exact, `max_diff=0`, Slice 3 carries base + all 4 corner stamps) | PASS (`4096/4096` exact, `max_diff=0`, Slice 3 carries base + all 4 corner stamps) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry939_r32f_3buf_wave2d_ripple_sim_dual_adapter` | PASS (`h_center=-0.1183`, `ring_peak=0.2600 (r=2)`, `max_sym_err=0.000000`, `max_h_err=0.000000`, `max_shade_diff=1`) | PASS (`h_center=-0.1183`, `ring_peak=0.2600 (r=2)`, `max_sym_err=0.000000`, `max_h_err=0.000000`, `max_shade_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry939_toksvig_bc45_slicechain_wave2d_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.74s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry939_toksvig_bc45_slicechain_wave2d_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.29s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
