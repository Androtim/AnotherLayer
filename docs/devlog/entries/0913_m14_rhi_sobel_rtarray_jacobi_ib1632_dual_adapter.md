# Entry #913: M14 `al-rhi` Dual-Adapter Compute Sobel Edge Detector + `R8_UNORM`/`R16_FLOAT` Overlay, GS `SV_RenderTargetArrayIndex` 6-Slice Layered `Texture2DArray` RTV, 8-Iteration Ping-Pong 2D Jacobi Heat Diffusion with UAV Barriers, and Mid-Pass `R16_UINT` / `R32_UINT` Index Buffer Switch E2E

**Date:** 2027-01-01
**Branch:** `feat/entry913-m14-gpu-sobel-rtarray-jacobi-ib1632`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry913_sobel_rtarray_jacobi_ib1632_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Multi-Pass Compute Sobel Edge Detector + `R8_UNORM` / `R16_FLOAT` Overlay (`entry913_sobel_edge_detector_r8_r16f_overlay_dual_adapter`):**
   - Uploads a `64x64` high-contrast pattern (bright white square `[16..48) x [16..48)` on a dark navy background) into an `R8G8B8A8_UNORM` source texture.
   - Compute Pass 1 (`cs_6_0`) computes Rec.709 luminance into an `R8_UNORM` storage image UAV.
   - Compute Pass 2 (`cs_6_0`) evaluates a 3x3 Sobel edge magnitude filter into an `R16_FLOAT` storage image UAV (preserving HDR magnitudes above `1.0` on sharp boundaries).
   - Graphics Pass 3 (`vs_6_0` + `ps_6_0`) composites bright cyan edge glow over the source RGB into an `R8G8B8A8_UNORM` RTV.
   - Readback verifies all `4096/4096` pixels across both the `R16_FLOAT` Sobel buffer and the composited overlay: `252` strong straight boundary pixels (`min_mag=2.615`), `4` outer corner pixels (`mag > 1.0`), and exact zero false edges (`max_flat_mag=0.00e0`) across all `900` flat interior and `2940` flat exterior pixels, plus strict zero-leak teardown.

2. **Geometry Shader `SV_RenderTargetArrayIndex` 6-Slice Layered `Texture2DArray` RTV (`entry913_gs_rt_array_index_6slice_layered_rtv_dual_adapter`):**
   - Creates a `32x32x6` `R8G8B8A8_UNORM` `Texture2DArray` RTV and binds a single layered RTV spanning slices `0..6`.
   - Executes a single draw call with a `gs_5_0` geometry shader emitting 6 distinct colored fullscreen triangles routed via `SV_RenderTargetArrayIndex = 0..5`.
   - Composites all 6 slices through a `Texture2DArray<float4>` SRV into a 6-tile `96x64` atlas RTV.
   - Readback verifies all `6144/6144` atlas pixels (`1024` pixels per slice) match their exact unique slice color with zero slice bleed, plus strict zero-leak teardown.

3. **8-Iteration Ping-Pong Compute 2D Jacobi Heat Diffusion with Explicit UAV Barriers (`entry913_jacobi_2d_heat_diffusion_8iter_pingpong_dual_adapter`):**
   - Uploads a `32x32` float temperature field into `BUF_A` with a fixed hot left boundary (`x == 0 -> 1.0`), fixed cold right boundary (`x == 31 -> 0.0`), and a non-uniform 2D initial interior block.
   - Runs 8 compute iterations ping-ponging `BUF_A <-> BUF_B` (`RWStructuredBuffer<float>`) with explicit UAV-to-UAV barriers (`UNORDERED_ACCESS -> UNORDERED_ACCESS`) between every iteration.
   - Readback verifies all `1024/1024` floats match the CPU reference (`max_err=0.00e0`, well within `1e-4`), strict boundary preservation, and monotonic left-to-right diffusion with zero UAV race, plus strict zero-leak teardown.

4. **Single Render Pass Mid-Pass `IASetIndexBuffer` Switch (`R16_UINT` <-> `R32_UINT`) (`entry913_mid_pass_ib_switch_r16_r32_dual_adapter`):**
   - Uploads a shared 8-vertex persistent upload buffer (left orange-red quad on vertices `0..4`, right sky-cyan quad on vertices `4..8`), a 16-bit index buffer (`DXGI_FORMAT_R16_UINT`) for the left mesh, and a 32-bit index buffer (`DXGI_FORMAT_R32_UINT`) for the right mesh.
   - Inside a single render pass, binds `R16_UINT` and draws the left mesh, then switches `SetIndexBuffer` mid-pass to `R32_UINT` and draws the right mesh.
   - Readback verifies all `4096/4096` pixels (`1152` left `R16_UINT` pixels, `768` right `R32_UINT` pixels, and `2176` background pixels) match exact expected geometry and colors, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry913_sobel_rtarray_jacobi_ib1632_dual_adapter.rs`
- `docs/devlog/entries/0913_m14_rhi_sobel_rtarray_jacobi_ib1632_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry913_sobel_edge_detector_r8_r16f_overlay_dual_adapter` | PASS (`pixels=4096/4096, straight_edges=252 min_mag=2.615, corners=4, flat_in=900, flat_out=2940, max_flat_mag=0.00e0`) | PASS (`pixels=4096/4096, straight_edges=252 min_mag=2.615, corners=4, flat_in=900, flat_out=2940, max_flat_mag=0.00e0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry913_gs_rt_array_index_6slice_layered_rtv_dual_adapter` | PASS (`atlas=6144/6144, slices=[1024, 1024, 1024, 1024, 1024, 1024], zero slice bleed`) | PASS (`atlas=6144/6144, slices=[1024, 1024, 1024, 1024, 1024, 1024], zero slice bleed`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry913_jacobi_2d_heat_diffusion_8iter_pingpong_dual_adapter` | PASS (`cells=1024/1024, iters=8, max_err=0.00e0, row28_x1=0.6291, row28_x8=0.000015`) | PASS (`cells=1024/1024, iters=8, max_err=0.00e0, row28_x1=0.6291, row28_x8=0.000015`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry913_mid_pass_ib_switch_r16_r32_dual_adapter` | PASS (`pixels=4096/4096, left_r16=1152, right_r32=768, bg=2176`) | PASS (`pixels=4096/4096, left_r16=1152, right_r32=768, bg=2176`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry913_sobel_rtarray_jacobi_ib1632_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry913_sobel_rtarray_jacobi_ib1632_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.44s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
