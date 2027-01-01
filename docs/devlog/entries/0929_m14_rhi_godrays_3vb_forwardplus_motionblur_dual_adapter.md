# Entry #929: M14 `al-rhi` Dual-Adapter Screen-Space Volumetric God-Rays Radial Blur, 3-Slot Multi-Stream VB + `InstanceDataStepRate` 1 & 2, Forward+ Tiled Bitmask Light Culling (`InterlockedOr`), and `Texture3D` Sub-Box Copy + `R16G16_FLOAT` Velocity Motion Blur E2E

**Date:** 2027-01-01
**Branch:** `feat/entry929-m14-gpu-godrays-3vb-forwardplus-motionblur`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry929_godrays_3vb_forwardplus_motionblur_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Screen-Space Volumetric God-Rays Radial Blur (`entry929_screen_space_volumetric_godrays_radial_blur_dual_adapter`):**
   - Pass 1 renders a bright warm sun core (`[20..44, 20..44]`) plus an opaque black occluder silhouette (`[31..56, 29..35]`) into a `64x64` `R8G8B8A8_UNORM` occlusion target.
   - Pass 2 compute shader marches 16 radial taps from each pixel toward the sun center (`32.0, 32.0`) with exponential decay (`0.92`) into an `R8G8B8A8_UNORM` storage image.
   - Pass 3 graphics pass additive-blends (`ONE + ONE`) the radial shafts onto a twilight sky background (`0.06, 0.09, 0.16`) into `R8G8B8A8_UNORM`.
   - Readback confirms completely blocked shadow core (`[0, 0, 0, 255]`), bright golden shafts emerging around both occluder edges (`upper_edge=[130, 117, 78, 255]`, `lower_edge=[130, 117, 78, 255]`), bright unoccluded left shafts (`[131, 118..119, 79, 255]`), bright sun core (`[255, 255, 184, 255]`), and all `4096/4096` pixels matching exact analytical CPU references on both adapters, plus strict zero-leak teardown.

2. **3-Slot Multi-Stream VB + `InstanceDataStepRate` 1 & 2 (`entry929_3slot_multistream_vb_instance_step_rate_dual_adapter`):**
   - Binds 3 simultaneous vertex buffer slots (`Slot 0` per-vertex position, `Slot 1` per-vertex shading factor `1.0x` upper-left vs `0.5x` lower-right triangle, `Slot 2` per-instance offset + tint).
   - Draw 1 uses `InstanceDataStepRate = 1` across 4 instances in the upper half (advancing through red, green, blue, yellow).
   - Draw 2 uses `InstanceDataStepRate = 2` across 4 instances in the lower half (instance pairs `(0, 1)` share cyan and `(2, 3)` share magenta).
   - Readback verifies every instance and both per-vertex triangles on both adapters (`max_diff=1` RTX 4060 Ti, `max_diff=0` Lavapipe), plus strict zero-leak teardown.

3. **Forward+ Tiled Bitmask Light Culling (`InterlockedOr`) (`entry929_forwardplus_tiled_bitmask_light_culling_dual_adapter`):**
   - Compute Pass 1 dispatches `8x8` tile groups (`[numthreads(8, 1, 1)]`) testing 8 colored point lights against each `8x8` pixel tile AABB and atomically setting active light bits via `InterlockedOr` into `RWStructuredBuffer<uint>`.
   - Graphics Pass 2 pixel shader reads its tile bitmask and accumulates active lights with smooth quadratic attenuation into `R8G8B8A8_UNORM`.
   - Readback verifies all `64/64` tile bitmasks exact (`multi=38`, `empty=8`, `tile(2,2)=0x27`) and all `4096/4096` lit pixels (`max_diff=1` RTX 4060 Ti, `max_diff=0` Lavapipe) against exact CPU references on both adapters, plus strict zero-leak teardown.

4. **`Texture3D` Sub-Box Copy + `R16G16_FLOAT` Velocity Motion Blur (`entry929_texture3d_subbox_copy_r16g16f_motion_blur_dual_adapter`):**
   - Populates a `16x16x4` `Texture3D` via `CopyBufferToTexture` (base fill + `8x8x2` sub-box on slices `z = 1..2`) and `CopyTextureToTextureRegion` (`4x4x2` sub-box patch on slices `z = 2..3`).
   - Graphics Pass 1 (MRT) renders the `Texture3D`-backed static background (`vel = (0.0, 0.0)`) and a moving coral-red object (`[24..40, 24..40]`, `vel = (+8.0, 0.0)` px) into `R8G8B8A8_UNORM` scene color and `R16G16_FLOAT` velocity targets.
   - Graphics Pass 2 executes an 8-tap directional motion-blur gather along `-vel`.
   - Readback verifies all 3 `Texture3D` sub-box regions (`base=[24, 48, 96, 255]`, `mid=[220, 170, 40, 255]`, `src=[30, 210, 210, 255]`), exact `R16G16_FLOAT` velocity values, directional blurred trailing edge (`[134, 102, 78, 255]`), solid leading edge (`[255, 64, 38, 255]`), crisp static background, and all `4096/4096` pixels (`max_blur_diff=1`) on both adapters, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry929_godrays_3vb_forwardplus_motionblur_dual_adapter.rs`
- `docs/devlog/entries/0929_m14_rhi_godrays_3vb_forwardplus_motionblur_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry929_screen_space_volumetric_godrays_radial_blur_dual_adapter` | PASS (`shadow_core=[0,0,0,255]`, `edges=[130,117,78,255]`, `sun_core=[255,255,184,255]`, `max_shaft_diff=2`, `max_final_diff=1`) | PASS (`shadow_core=[0,0,0,255]`, `edges=[130,117,78,255]`, `sun_core=[255,255,184,255]`, `max_shaft_diff=0`, `max_final_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry929_3slot_multistream_vb_instance_step_rate_dual_adapter` | PASS (`4x step_rate=1 + 4x step_rate=2`, pairs share cyan/magenta, Slot 1 `1.0x/0.5x`, `max_diff=1`) | PASS (`4x step_rate=1 + 4x step_rate=2`, pairs share cyan/magenta, Slot 1 `1.0x/0.5x`, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry929_forwardplus_tiled_bitmask_light_culling_dual_adapter` | PASS (`64/64` masks exact, `multi=38`, `empty=8`, `tile(2,2)=0x27`, `4096/4096` px, `max_diff=1`) | PASS (`64/64` masks exact, `multi=38`, `empty=8`, `tile(2,2)=0x27`, `4096/4096` px, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry929_texture3d_subbox_copy_r16g16f_motion_blur_dual_adapter` | PASS (`3D` sub-box regions exact, `trailing=[134,102,78,255]`, `leading=[255,64,38,255]`, `4096/4096` px, `max_blur_diff=1`) | PASS (`3D` sub-box regions exact, `trailing=[134,102,78,255]`, `leading=[255,64,38,255]`, `4096/4096` px, `max_blur_diff=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry929_godrays_3vb_forwardplus_motionblur_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.81s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry929_godrays_3vb_forwardplus_motionblur_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.47s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
