# Entry #941: M14 `al-rhi` Dual-Adapter 8-Pass Gray-Scott `R16G16_FLOAT` Ping-Pong, `R10G10B10A2_UNORM` 10-Bit HDR Gradient Precision, `DepthClipEnable = FALSE` + `FrontCounterClockwise` Winding Matrix, and Async `DIRECT` Skybox + `COMPUTE` Skinning Timeline Overlap E2E

**Date:** 2027-01-01
**Branch:** `feat/entry941-m14-gpu-grayscott-rgb10a2-depthclamp-asyncsky`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry941_grayscott_rgb10a2_depthclamp_asyncsky_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **8-Pass Gray-Scott Reaction-Diffusion `R16G16_FLOAT` Ping-Pong (`entry941_grayscott_r16g16f_8pass_pingpong_dual_adapter`):**
   - Uploads a `64x64` `R16G16_FLOAT` `(U, V)` initial concentration field (`U=1.0, V=0.0` background with a central `8x8` seed square at `U=0.5, V=0.25`).
   - Executes 8 compute diffusion steps alternating across two `R16G16_FLOAT` UAV textures (`Ping -> Pong -> Ping ...`) with explicit UAV barriers between every pass (`Du=0.16, Dv=0.08, F=0.035, k=0.065`).
   - Graphics pass renders the final `(U, V)` field through a false-color ramp into `R8G8B8A8_UNORM`.
   - Readback verifies all `4096/4096` `R16G16_FLOAT` texels match the CPU binary16-quantized Gray-Scott reference (`center=(0.4004, 0.2974)`, `halo(26,32)=(0.9160, 0.0163)`, `far(2,2)=(1.0000, 0.0000)`, `max_u_err=0.001953`, `max_v_err=0.002197`), exact 4-way radial symmetry (`max_sym_err=0.000000`), all `4096/4096` false-color pixels (`max_px_err=2`), and strict zero-leak teardown.

2. **`R10G10B10A2_UNORM` 10-Bit HDR Gradient Precision vs `R8G8B8A8_UNORM` (`entry941_r10g10b10a2_10bit_gradient_vs_rgba8_dual_adapter`):**
   - Renders the exact same smooth low-intensity gradient (`0.0..0.1` across 128 pixels in R, `0.1..0.0` in G, `0.02..0.10` in B, and 4 horizontal 2-bit alpha bands `0/3, 1/3, 2/3, 3/3` in A) into both `R10G10B10A2_UNORM` (DXGI 24) and `R8G8B8A8_UNORM` (DXGI 28).
   - Readback unpacks the `10/10/10/2` bitfields and verifies every pixel against CPU quantization (`max_rgb10_err=1`, `max_r8_err=1` RTX 4060 Ti / `0` Lavapipe), confirms `R10G10B10A2_UNORM` preserves 103 distinct R steps vs 26 in `R8G8B8A8_UNORM` (3.96x finer), verifies monotonic R/G ramps with zero cross-channel bitfield bleed across all 4 alpha levels, and strict zero-leak teardown.

3. **`DepthClipEnable = FALSE` Depth Clamping + `FrontCounterClockwise` Winding Flip Matrix (`entry941_depthclamp_frontccw_cull_matrix_dual_adapter`):**
   - Renders 6 non-overlapping regions into a `64x64` `R8G8B8A8_UNORM` RTV with a `D32_FLOAT` DSV cleared to `1.0`:
     - Region A1: Triangle A at `z = 1.5` with `DepthClipEnable = FALSE` (`depth_clamp_enable = true`, `LESS_EQUAL`) clamps to `1.0` and renders Green (`392px`).
     - Region A0: Control triangle at `z = 1.5` with `DepthClipEnable = TRUE` (`depth_clamp_enable = false`) is clipped to background (`0px`).
     - Region B (`FrontCounterClockwise = TRUE` + `CULL_MODE_BACK`): CCW triangle renders Cyan (`182px`) while CW triangle is culled (`0px`).
     - Region C (`FrontCounterClockwise = FALSE` + `CULL_MODE_FRONT`): CW triangle is culled (`0px`) while CCW triangle renders Yellow (`182px`).
   - Readback confirms exact drawn vs clipped/culled regions on both adapters and strict zero-leak teardown.

4. **Async `DIRECT` Skybox + `COMPUTE` Skinning Timeline Overlap (`entry941_async_direct_skybox_compute_skinning_timeline_dual_adapter`):**
   - Runs 4 consecutive multi-queue iterations sharing a single `ID3D12Fence` timeline: `DIRECT` uploads rest-pose vertices (signal `base + 1`) -> concurrently `DIRECT` renders a zenith-to-horizon skybox gradient into the RTV while `COMPUTE` deforms the mesh vertices with a per-frame rotation + scale + translation transform (wait `base + 1`, signal `base + 2`) -> `DIRECT` waits on `COMPUTE` (`base + 2`) and renders the deformed mesh over the preserved skybox (signal `base + 3`).
   - Readback verifies every deformed vertex position against CPU reference (`max_v_err=0.000000` across all 4 frames), verifies every pixel of the `64x64` frame matches either the preserved skybox gradient (`3608..3764px`) or the overlaid deformed mesh (`332..488px`) with zero race or deadlock, and strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry941_grayscott_rgb10a2_depthclamp_asyncsky_dual_adapter.rs`
- `docs/devlog/entries/0941_m14_rhi_grayscott_rgb10a2_depthclamp_asyncsky_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry941_grayscott_r16g16f_8pass_pingpong_dual_adapter` | PASS (`center=(0.4004,0.2974)`, `halo=(0.9160,0.0163)`, `max_u_err=0.001953`, `max_v_err=0.002197`, `max_sym_err=0.000000`, `max_px_err=2`) | PASS (`center=(0.4004,0.2974)`, `halo=(0.9160,0.0163)`, `max_u_err=0.001953`, `max_v_err=0.002197`, `max_sym_err=0.000000`, `max_px_err=2`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry941_r10g10b10a2_10bit_gradient_vs_rgba8_dual_adapter` | PASS (`distinct_r10=103`, `distinct_g10=103`, `distinct_b10=82`, `distinct_a10=4`, `distinct_r8=26`, `max_rgb10_err=1`, `max_r8_err=1`) | PASS (`distinct_r10=103`, `distinct_g10=103`, `distinct_b10=83`, `distinct_a10=4`, `distinct_r8=26`, `max_rgb10_err=1`, `max_r8_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry941_depthclamp_frontccw_cull_matrix_dual_adapter` | PASS (`A1=392px`, `A0=0px`, `B_ccw=182px`, `B_cw=0px`, `C_cw=0px`, `C_ccw=182px`) | PASS (`A1=392px`, `A0=0px`, `B_ccw=182px`, `B_cw=0px`, `C_cw=0px`, `C_ccw=182px`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry941_async_direct_skybox_compute_skinning_timeline_dual_adapter` | PASS (4 iters, `max_v_err=0.000000`, `mesh_px=450/332/405/488`, `sky_px=3646/3764/3691/3608`) | PASS (4 iters, `max_v_err=0.000000`, `mesh_px=450/332/405/488`, `sky_px=3646/3764/3691/3608`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry941_grayscott_rgb10a2_depthclamp_asyncsky_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.58s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry941_grayscott_rgb10a2_depthclamp_asyncsky_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.67s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
