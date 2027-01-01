# Entry #910: M14 `al-rhi` Dual-Adapter Hardware sRGB Roundtrip, Placed-Heap Multi-Format Aliasing Reuse, Heterogeneous 3-MRT Masked/Float/SNORM, and GS `SV_ViewportArrayIndex` 4-Viewport / 4-Scissor Routing E2E

**Date:** 2027-01-01
**Branch:** `feat/entry910-m14-gpu-srgb-aliasing-mrt-gs-vp`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry910_srgb_aliasing_mrt_gsvp_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Hardware sRGB Linear/Gamma Roundtrip Pipeline (`entry910_srgb_hw_linear_gamma_roundtrip_dual_adapter`):**
   - Uploads a `64x64` alternating black/white (`0`/`255`) 1x1 checkerboard into an `R8G8B8A8_UNORM_SRGB` texture.
   - Samples it with a hardware linear sampler (`D3D12_FILTER_MIN_MAG_MIP_LINEAR`, `WRAP`) into an `R8G8B8A8_UNORM_SRGB` RTV:
     - Top half (`y < 32`) samples exact 2x2 texel midpoints (linear average = `0.5`), proving true Vulkan sRGB-to-linear decode, linear filtering, and linear-to-sRGB encoding land at `188` on RTX 4060 Ti and `187` on Lavapipe (`0.735`), far from naive non-sRGB `128` (`0.5`).
     - Bottom half (`y >= 32`) samples exact texel centers, confirming lossless `0`/`255` checkerboard endpoint roundtrip.
   - Verifies all `4096/4096` pixels and strict zero-leak teardown.

2. **Placed-Heap Multi-Format `AliasingBarrier` Reuse (`entry910_placed_heap_multi_format_aliasing_reuse_dual_adapter`):**
   - Allocates a single 2 MiB device-local `ID3D12Heap` (`D3d12ExecHeapSpec`).
   - Places Resource A (`64x64` `R8G8B8A8_UNORM` RTV) at heap offset `0`, renders procedural pattern A, and reads it back (`4096/4096` pixels) to prove pattern A populated the shared memory.
   - Issues an explicit `D3d12ExecCommand::AliasingBarrier` (`RES_A -> RES_B`).
   - Places Resource B (`96x48` `R16G16B16A16_FLOAT` RTV, different dimensions and format) at heap offset `0`, clears it to an HDR border color `[0.25, 0.5, 1.5, 1.0]`, and renders an interior HDR pattern (`[8..88) x [6..42)`) spanning negative and `> 1.0` floating-point values.
   - Readback verifies all `4608/4608` FP16 pixels (`2880` interior + `1728` cleared border) are 100% clean with zero corruption from Resource A, plus strict zero-leak teardown.

3. **Heterogeneous 3-MRT Single-Draw Pass (`R8G8B8A8_UNORM` Masked + `R32_FLOAT` + `R16G16_SNORM`) (`entry910_heterogeneous_3mrt_masked_f32_snorm_dual_adapter`):**
   - Binds three `64x64` heterogeneous render targets in one graphics pass:
     - `RT0` (`R8G8B8A8_UNORM`): pre-cleared to `G=200, A=240` with PSO `write_mask = RED | BLUE` (`0x5`) while the pixel shader writes updated `R`/`B` and poison `G=10, A=0`.
     - `RT1` (`R32_FLOAT`): receives exact per-pixel signed float scalars outside `[0, 1]`.
     - `RT2` (`R16G16_SNORM`): receives signed negative and positive XY normal components spanning `[-1.0, +1.0]`.
   - Readback verifies all `4096/4096` pixels across all three targets: `RT0` preserves exact `G=200` and `A=240` while updating `R` and `B`, `RT1` matches exact float (`max_err=0.00e0`, well within `1e-4`), and `RT2` spans full signed `[-32767..32767]` (`max_err=1.36e-5`), plus zero-leak teardown.

4. **Geometry Shader `SV_ViewportArrayIndex` 4-Viewport + 4-Scissor Routing (`entry910_gs_viewport_array_4vp_4scissor_routing_dual_adapter`):**
   - Configures 4 quadrant viewports (`32x32` each) and 4 inset scissor rectangles (`24x24` each, 4px clipped border on all 4 sides of each quadrant).
   - Executes a single draw call with a `gs_5_0` geometry shader emitting 4 distinct colored triangles routed via `SV_ViewportArrayIndex` (`0..3`).
   - Readback verifies all `4096/4096` pixels: `576` exact interior pixels per quadrant (`2304` total) and `1792` scissor-clipped background border pixels, plus zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry910_srgb_aliasing_mrt_gsvp_dual_adapter.rs`
- `docs/devlog/entries/0910_m14_rhi_srgb_aliasing_mrt_gsvp_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry910_srgb_hw_linear_gamma_roundtrip_dual_adapter` | PASS (`pixels=4096/4096, midpoint_srgb=[188..=188], naive=128`) | PASS (`pixels=4096/4096, midpoint_srgb=[187..=187], naive=128`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry910_placed_heap_multi_format_aliasing_reuse_dual_adapter` | PASS (`RES_A=4096/4096, RES_B=4608/4608, interior=2880, border=1728`) | PASS (`RES_A=4096/4096, RES_B=4608/4608, interior=2880, border=1728`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry910_heterogeneous_3mrt_masked_f32_snorm_dual_adapter` | PASS (`3-MRT 4096/4096, RT0 G=200 A=240 preserved, RT1 max_err=0.00e0, RT2 [-32767..32767] max_err=1.36e-5`) | PASS (`3-MRT 4096/4096, RT0 G=200 A=240 preserved, RT1 max_err=0.00e0, RT2 [-32767..32767] max_err=1.36e-5`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry910_gs_viewport_array_4vp_4scissor_routing_dual_adapter` | PASS (`pixels=4096/4096, vp0..3=576 each, border_bg=1792`) | PASS (`pixels=4096/4096, vp0..3=576 each, border_bg=1792`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry910_srgb_aliasing_mrt_gsvp_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.05s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry910_srgb_aliasing_mrt_gsvp_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.16s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
