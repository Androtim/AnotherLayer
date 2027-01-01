# Entry #928: M14 `al-rhi` Dual-Adapter Compute SSAO + Bilateral Blur Composite, HDR `R32G32B32A32_FLOAT` Parallel Luminance Reduction + Auto-Exposure, `ClearUnorderedAccessViewFloat`/`ClearUnorderedAccessViewUint` + Compute RMW, and 16-Draw Dynamic Root Constants + 4x4 Viewports E2E

**Date:** 2027-01-01
**Branch:** `feat/entry928-m14-gpu-ssao-exposure-clearuav-16vp`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry928_ssao_exposure_clearuav_16vp_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute SSAO + Bilateral Blur Composite (`entry928_compute_ssao_bilateral_blur_composite_dual_adapter`):**
   - Renders a recessed 3D depth corner/step (raised L-shaped occluder walls at `z = 0.25` bordering a recessed floor at `z = 0.75`) into `D32_FLOAT` depth and `R16G16B16A16_SNORM` normal G-buffer targets.
   - Compute Pass 1 evaluates a 16-tap hemisphere SSAO occlusion kernel into an `R8_UNORM` storage image.
   - Compute Pass 2 runs a 5x5 depth-aware bilateral blur into `R8_UNORM`, smoothing AO on the recessed floor without bleeding dark occlusion across the depth edge onto the raised wall.
   - Graphics Pass 3 composites the blurred AO onto a warm stone albedo (`0.85, 0.80, 0.72`) into `R8G8B8A8_UNORM`.
   - Readback confirms exact AO progression on both adapters (`open=255`, `raised_top=255`, `raised_edge=255`, `edge_crevice=168`, `inner_corner=100`) and matching composite RGB values (`open=[217, 204, 184, 255]`, `edge=[143, 134, 121, 255]`, `corner=[85, 80, 72, 255]`), plus strict zero-leak teardown.

2. **HDR `R32G32B32A32_FLOAT` Parallel Min/Max/Avg Luminance Reduction + Auto-Exposure (`entry928_hdr_luminance_reduction_auto_exposure_dual_adapter`):**
   - Populates a `64x64` `R32G32B32A32_FLOAT` HDR texture with four 32x32 quadrants covering bright highlights (`16.0`), warm/cool midtones, and dark shadows (`0.05`).
   - Compute Pass 1 reduces per-group min, max, and sum luminance across `8x8` threadgroups using a `groupshared` parallel reduction tree with `GroupMemoryBarrierWithGroupSync`.
   - Compute Pass 2 reduces the 64 partial group stats into global `min=0.0500`, `max=16.00`, `avg=4.6375`, and auto-exposure scale `1.0 / avg_lum = 0.21563`.
   - Graphics Pass 3 applies the computed exposure scale and Reinhard tone mapping into `R8G8B8A8_UNORM`.
   - Readback verifies exact reduced stats and all `4096/4096` exposed output pixels (`max_diff=0`) against analytical CPU references on both adapters, plus strict zero-leak teardown.

3. **`ClearUnorderedAccessViewFloat` + `ClearUnorderedAccessViewUint` + Compute RMW (`entry928_clearuav_float_uint_compute_rmw_dual_adapter`):**
   - Pre-poisons a `32x32` `R32G32B32A32_FLOAT` UAV texture (`-999, 777, -555, 333`) and a 256-element `uint` UAV buffer (`0xDEADBEEF`) to prove clears overwrite live data.
   - Explicitly clears the texture via `ClearUnorderedAccessViewFloat` (`ClearTextureRegion`, full clear to `(0.25, 0.50, 0.75, 1.00)` plus `[8..24, 8..24]` sub-rect clear to `(2.0, 4.0, 6.0, 8.0)`) and clears the buffer via `ClearUnorderedAccessViewUint` (`FillBuffer`, lower half `0x00010000` and upper half `0x00020000`).
   - Issues explicit UAV barriers and runs a compute Read-Modify-Write pass adding known per-texel and per-element deltas.
   - Readback verifies all `1024/1024` float4 texels (`max_err=0.0e0`) and all `256/256` uint elements match exact `clear_value + delta` on both adapters, plus strict zero-leak teardown.

4. **16-Draw Dynamic `SetGraphicsRoot32BitConstants` + 4x4 `RSSetViewports` Grid (`entry928_16draw_root_constants_4x4_viewports_dual_adapter`):**
   - Executes a single render pass reusing ONE PSO and ONE fullscreen-quad VB across 16 draws (`draw_calls=16`).
   - Updates `RSSetViewports` to each of the 16 `16x16` cells in a `64x64` `R8G8B8A8_UNORM` RTV while updating 4x 32-bit inline root constants (`RGBA` color) per draw.
   - Readback verifies all 16 tiles (`4096/4096` pixels, `max_diff=0`) match their exact unique root-constant colors on both adapters, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry928_ssao_exposure_clearuav_16vp_dual_adapter.rs`
- `docs/devlog/entries/0928_m14_rhi_ssao_exposure_clearuav_16vp_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry928_compute_ssao_bilateral_blur_composite_dual_adapter` | PASS (`ao(open=255, raised_edge=255, edge=168, corner=100)`, `px(open=[217,204,184,255], corner=[85,80,72,255])`) | PASS (`ao(open=255, raised_edge=255, edge=168, corner=100)`, `px(open=[217,204,184,255], corner=[85,80,72,255])`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry928_hdr_luminance_reduction_auto_exposure_dual_adapter` | PASS (`min=0.0500 max=16.00 avg=4.6375 exp=0.21563`, `4096/4096` px, `max_diff=0`) | PASS (`min=0.0500 max=16.00 avg=4.6375 exp=0.21563`, `4096/4096` px, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry928_clearuav_float_uint_compute_rmw_dual_adapter` | PASS (`1024/1024` float4 texels `max_err=0.0e0`, `256/256` uints exact) | PASS (`1024/1024` float4 texels `max_err=0.0e0`, `256/256` uints exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry928_16draw_root_constants_4x4_viewports_dual_adapter` | PASS (`16/16` tiles, `4096/4096` px, `max_diff=0`, `draw_calls=16`) | PASS (`16/16` tiles, `4096/4096` px, `max_diff=0`, `draw_calls=16`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry928_ssao_exposure_clearuav_16vp_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.85s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry928_ssao_exposure_clearuav_16vp_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.09s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
