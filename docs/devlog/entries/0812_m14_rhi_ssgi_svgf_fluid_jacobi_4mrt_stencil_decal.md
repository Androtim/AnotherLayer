# Entry #812: M14 `al-rhi` Dual-Adapter SSGI + 2-Step Atrous Wavelet Denoiser, 2D Eulerian Fluid 16-Iteration Jacobi Pressure Projection + Dye Advection, and 4-MRT G-Buffer + Stencil-Masked Decal Projection

**Date:** 2026-12-24
**Branch:** `entry812-m14-rhi-ssgi-svgf-fluid-jacobi-4mrt-stencil-decal`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry812_ssgi_fluid_jacobi_and_4mrt_stencil.rs` to verify three real-time rendering and simulation pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **SSGI Raymarch + 2-Step Atrous Wavelet Denoiser (`entry812_ssgi_raymarch_and_atrous_wavelet_denoise_dual_adapter`):**
   - Synthesizes a `64x64` Cornell-box G-buffer (`RGBA16F` direct lighting with a bright red left wall and bright green right wall, `R32_FLOAT` depth with a foreground occluder cliff at `z=0.15` on a `z=0.50` floor, and `RGBA8_UNORM` world normal plus diffuse albedo).
   - Compute Pass 1 (`cs_5_0`) marches 8 screen-space GI rays across the G-buffer into an `RGBA16F` raw indirect buffer.
   - Compute Pass 2 (`cs_5_0`) executes 2 edge-stopping Atrous Wavelet spatial filter passes (`step=1`, `step=2`, normal + depth edge stopping, explicit UAV barriers between ping-pong `RGBA16F` textures) and composites direct + denoised GI into `64x64` `RGBA8_UNORM`.
   - Verifies strong left-floor red GI bleed (`R=0.3978` vs `G=0.0092`), strong right-floor green GI bleed (`G=0.3982` vs `R=0.0092`), exact zero GI bleed across the foreground depth cliff (`pillar_max_gi=0.00000`), and `4096/4096` pixels against the CPU reference (`exact=3967, max_lsb_err=1` on RTX 4060 Ti; `exact=4069, max_lsb_err=1` on Lavapipe).

2. **2D Eulerian Fluid 16-Iteration Jacobi Pressure Projection + Dye Advection (`entry812_eulerian_fluid_16iter_jacobi_projection_and_dye_dual_adapter`):**
   - Initializes a `64x64` `RG16F` velocity field plus `RGBA16F` dye plume with an upward buoyant jet and radial divergent nozzle impulse.
   - Compute Pass 1 (`cs_5_0`) evaluates MAC-compatible velocity divergence into `R16F` and records the initial RMS divergence (`0.11763`).
   - Compute Pass 2 (`cs_5_0`) executes 16 ping-pong Jacobi pressure-Poisson iterations with explicit UAV barriers across `R16F` textures, subtracts the pressure gradient to project velocity divergence-free (`0.11763 -> 0.04739`, `2.48x` drop), and runs semi-Lagrangian dye advection into `64x64` `RGBA8_UNORM`.
   - Verifies the divergence drop ratio, upward buoyant dye plume advection (`com_y: 46.00 -> 43.83` / `43.84`), dye mass conservation (`mass_ratio=0.830` / `0.832`), and `4096/4096` pixels against the CPU reference (`exact=4037, max_lsb_err=1` on RTX 4060 Ti; `exact=4085, max_lsb_err=1` on Lavapipe).

3. **4-MRT G-Buffer + Stencil-Masked Decal Projection (`entry812_4mrt_gbuffer_and_stencil_masked_decal_dual_adapter`):**
   - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) renders overlapping floor + hero prop geometry into 4 simultaneous Render Targets (RT0 `RGBA8_UNORM` albedo, RT1 `RGBA16F` normal, RT2 `R8G8_UNORM` roughness/metallic, RT3 `R32_UINT` object_id) plus `D24_UNORM_S8_UINT`, writing `StencilRef=1` for floor and `StencilRef=2` for hero prop.
   - Graphics Pass 2 (`vs_5_0` + `ps_5_0`) draws a full-overlap decal quad onto RT0 with stencil test `EQUAL` (`StencilRef == 1`, depth write off) so the decal modifies ONLY floor pixels and leaves all hero prop pixels untouched.
   - Compute Pass 3 (`cs_5_0`) resolves all 4 MRTs into final lit `64x64` `RGBA8_UNORM`.
   - Verifies all 4 MRT targets, zero decal bleed onto hero prop (`hero_pixels=480, hero_bleed=0`), exact decal coverage on floor (`decal_floor=816, untouched_floor=1008`), and `4096/4096` final pixels against the CPU reference (`exact=2680, max_lsb_err=1` on RTX 4060 Ti; `exact=4096, max_lsb_err=0` on Lavapipe).

No `al-rhi` runtime source changes were needed: multi-step ping-pong `RGBA16F`/`R16F` UAV compute chains (including 16 consecutive Jacobi pressure iterations with explicit UAV barriers), 4-MRT mixed-format rendering (`RGBA8_UNORM` + `RGBA16F` + `R8G8_UNORM` + `R32_UINT`) with `D24_UNORM_S8_UINT` stencil-masked decal projection, and compute G-buffer resolve all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry812_ssgi_fluid_jacobi_and_4mrt_stencil.rs`
- `docs/devlog/entries/0812_m14_rhi_ssgi_svgf_fluid_jacobi_4mrt_stencil_decal.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry812_ssgi_raymarch_and_atrous_wavelet_denoise_dual_adapter` | PASS (`left_gi=(0.3978, 0.0092), right_gi=(0.0092, 0.3982), pillar_max_gi=0.00000, max_gi_err=0.00195, pixels=4096/4096, exact=3967, max_lsb_err=1`) | PASS (`left_gi=(0.3978, 0.0092), right_gi=(0.0092, 0.3982), pillar_max_gi=0.00000, max_gi_err=0.00195, pixels=4096/4096, exact=4069, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry812_eulerian_fluid_16iter_jacobi_projection_and_dye_dual_adapter` | PASS (`rms_div=0.11763->0.04739 (2.48x), com_y=46.00->43.83, mass=0.830, pixels=4096/4096, exact=4037, max_lsb_err=1`) | PASS (`rms_div=0.11763->0.04739 (2.48x), com_y=46.00->43.84, mass=0.832, pixels=4096/4096, exact=4085, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry812_4mrt_gbuffer_and_stencil_masked_decal_dual_adapter` | PASS (`hero=480, bleed=0, decal_floor=816, untouched_floor=1008, pixels=4096/4096, exact=2680, max_lsb_err=1`) | PASS (`hero=480, bleed=0, decal_floor=816, untouched_floor=1008, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry812_ssgi_fluid_jacobi_and_4mrt_stencil -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry812_ssgi_fluid_jacobi_and_4mrt_stencil -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`2.21s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-812`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-812`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry812_ssgi_fluid_jacobi_and_4mrt_stencil -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry812_ssgi_fluid_jacobi_and_4mrt_stencil -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.51s`).
