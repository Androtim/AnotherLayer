# Entry #933: M14 `al-rhi` Dual-Adapter 6-Pass Compute Jump-Flooding SDF Ping-Pong, `D32_FLOAT_S8X24_UINT` Two-Sided Stencil Shadow-Volume, Odd-Dimension (`19x23`/`45x31`) `R16G16B16A16_UNORM` 256B-Pitch Roundtrip, and 3-Queue (`COPY` -> `COMPUTE` -> `DIRECT`) Streaming Sprite Atlas Indirect Draw E2E

**Date:** 2027-01-01
**Branch:** `feat/entry933-m14-gpu-jfa-d32s8-odd16unorm-3qatlas`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry933_jfa_d32s8_odd16unorm_3qatlas_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **6-Pass Compute Jump-Flooding SDF Ping-Pong (`entry933_jfa_6pass_sdf_pingpong_dual_adapter`):**
   - Compute seed pass populates 3 shapes (circle at `(18, 20)` radius 6, axis-aligned box `[38..50, 12..24]`, diamond at `(32, 46)` Manhattan radius 7) into a `64x64` `R16G16_UINT` ping-pong UAV texture (`0xFFFF` sentinel for unseeded pixels).
   - Executes 6 JFA compute passes with step sizes `32, 16, 8, 4, 2, 1` alternating `A -> B -> A -> B -> A -> B -> A` with explicit UAV barriers between passes.
   - Graphics visualization pass samples the converged `R16G16_UINT` nearest-seed field to render bright seed interiors (`dist < 0.5`), crisp golden outline bands (`0.5 <= dist <= 2.5`), and exponential outward glow (`dist > 2.5`).
   - Readback verifies exact zero distance inside all 3 shapes (`seeds=395`), all `4096/4096` nearest-seed coordinates exact against CPU JFA reference, crisp outline band (`outline=320`), strictly monotonic outward glow falloff (`glow=3381`, `tail_r=38` RTX 4060 Ti / `39` Lavapipe, `max_vis_diff=1` RTX 4060 Ti / `0` Lavapipe), and strict zero-leak teardown.

2. **`D32_FLOAT_S8X24_UINT` Two-Sided Stencil Shadow-Volume (`entry933_d32s8_two_sided_stencil_shadow_volume_dual_adapter`):**
   - Renders a fullscreen receiver plane at `z = 0.5` into 64-bit `D32_FLOAT_S8X24_UINT` depth-stencil and `R8G8B8A8_UNORM` color target.
   - Shadow-volume pass uses `CULL_MODE_NONE` with independent `FrontFace` (`INCR_SAT`) and `BackFace` (`DECR_SAT`) stencil ops against the receiver depth buffer (`depth_write = false`), exercising single-shadow interior (`stencil = 1`), double-shadow umbra (`stencil = 2`), front-of-receiver cancelled volume (`1 -> 0`), and exterior saturated decrement (`0 -> 0`).
   - Final passes shade `stencil != 0` (shadow) and `stencil == 2` (deep umbra); readback verifies all `4096/4096` pixels exact (`shadow=688`, `umbra=192`, `lit=3216`) on both adapters, plus strict zero-leak teardown.

3. **Odd-Dimension (`19x23` & `45x31`) `R16G16B16A16_UNORM` 256B-Pitch Roundtrip (`entry933_odd_dim_r16g16b16a16_unorm_256b_pitch_dual_adapter`):**
   - Uploads non-power-of-two `19x23` (152 B/row -> 256 B pitch) and `45x31` (360 B/row -> 512 B pitch) `R16G16B16A16_UNORM` textures with unique per-texel 16-bit RGBA patterns and `0xA5` poison bytes in the row-pitch padding.
   - Renders each texture through a graphics pass into a matching odd-dimension `R16G16B16A16_UNORM` render target and reads back via 256-byte-aligned `CopyTextureToBuffer`.
   - Readback verifies every single `(x, y)` pixel (`437/437` and `1395/1395`) matches exact 16-bit expected RGBA (`max_lsb_diff=0`, zero row skew) on both adapters, plus strict zero-leak teardown.

4. **3-Queue (`COPY` -> `COMPUTE` -> `DIRECT`) Streaming Sprite Atlas Indirect Draw (`entry933_3queue_streaming_sprite_atlas_indirect_dual_adapter`):**
   - `COPY` queue populates 4 distinct colored `32x32` tiles (crimson, emerald, cobalt, amber) into a `64x64` `R8G8B8A8_UNORM` atlas via `CopyBufferToTexture` sub-rects (D3D12 `CopyTextureRegion`) and uploads the unit quad VB/IB, signaling timeline fence value `1`.
   - `COMPUTE` queue waits on fence `1`, builds 16 sprite instances in a `4x4` grid plus the 20-byte `DrawIndexedInstanced` indirect arguments buffer, and signals fence value `2`.
   - `DIRECT` queue waits on fence `2`, renders all 16 sprites via `ExecuteIndirect` sampling the streamed atlas, and signals fence value `3`.
   - Readback verifies all 16 sprites sample their exact atlas tile cleanly (`sprite_px=2304`, `bg_px=1792`, `4096/4096` px exact) on both adapters, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry933_jfa_d32s8_odd16unorm_3qatlas_dual_adapter.rs`
- `docs/devlog/entries/0933_m14_rhi_jfa_d32s8_odd16unorm_3qatlas_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry933_jfa_6pass_sdf_pingpong_dual_adapter` | PASS (`4096/4096` JFA seeds exact, `seeds=395`, `outline=320`, `glow=3381`, `max_vis_diff=1`, `tail_r=38`) | PASS (`4096/4096` JFA seeds exact, `seeds=395`, `outline=320`, `glow=3381`, `max_vis_diff=0`, `tail_r=39`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry933_d32s8_two_sided_stencil_shadow_volume_dual_adapter` | PASS (`4096/4096` px exact, `shadow=688`, `umbra=192`, `lit=3216`) | PASS (`4096/4096` px exact, `shadow=688`, `umbra=192`, `lit=3216`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry933_odd_dim_r16g16b16a16_unorm_256b_pitch_dual_adapter` | PASS (`19x23` 437/437 px pitch=256 + `45x31` 1395/1395 px pitch=512 exact, `max_lsb_diff=0`) | PASS (`19x23` 437/437 px pitch=256 + `45x31` 1395/1395 px pitch=512 exact, `max_lsb_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry933_3queue_streaming_sprite_atlas_indirect_dual_adapter` | PASS (`COPY->COMPUTE->DIRECT` 16/16 sprites exact, `sprite_px=2304`, `bg_px=1792`) | PASS (`COPY->COMPUTE->DIRECT` 16/16 sprites exact, `sprite_px=2304`, `bg_px=1792`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry933_jfa_d32s8_odd16unorm_3qatlas_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.67s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry933_jfa_d32s8_odd16unorm_3qatlas_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`2.99s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
