# Entry #936: M14 `al-rhi` Dual-Adapter Variance Shadow Maps (`R32G32_FLOAT` Moments + Gaussian Blur + Chebyshev Soft Shadow), `R32_UINT` Integer Object-ID Picking + Compute Readback, 2-Pass Stencil Selection Outline, and GPU-Counted `ExecuteIndirect` (`pCountBuffer`) E2E

**Date:** 2027-01-01
**Branch:** `feat/entry936-m14-gpu-vsm-intpick-outline-countbuf`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry936_vsm_intpick_outline_countbuf_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Variance Shadow Maps (`R32G32_FLOAT` Moments + Separable 5x5 Gaussian Blur + Chebyshev Soft Shadow) (`entry936_vsm_r32g32_float_moments_blur_chebyshev_dual_adapter`):**
   - Pass 1 renders an occluder quad `[20..44, 20..44]` at depth `z = 0.25` into a `64x64` `R32G32_FLOAT` moments target (`depth`, `depth^2`) with `D32_FLOAT` depth testing (far background cleared to `(1.0, 1.0)`).
   - Pass 2 executes a separable 5x5 compute Gaussian blur (`[1, 4, 6, 4, 1] / 16`) on the `R32G32_FLOAT` moments texture (`raw -> tmp -> blur`) with explicit UAV barriers between passes.
   - Pass 3 shades a fullscreen receiver plane at `z = 0.85` using Chebyshev's upper-bound soft-shadow inequality into `R8G8B8A8_UNORM`.
   - Readback verifies all `4096/4096` blurred `R32G32_FLOAT` moments (`max_moment_err=0.000000` on both adapters), bright lit exterior (`lit_r=255`), dark umbra center (`umbra_r=31`), strictly monotonic 5-step penumbra transition across the occluder boundary (`[255, 242, 137, 52, 31]` RTX 4060 Ti / `[255, 243, 137, 52, 31]` Lavapipe, `max_shade_diff=1` RTX 4060 Ti / `0` Lavapipe), and strict zero-leak teardown.

2. **`R32_UINT` Integer Object-ID Picking + Compute Click Readback (`entry936_r32_uint_object_id_picking_compute_readback_dual_adapter`):**
   - Clears a `64x64` `R32_UINT` render target to `0` and renders 4 distinct quadrant objects writing exact 32-bit unsigned integer IDs (`0x0001000A`, `0x0002000B`, `0x0003000C`, `0x0004000D`).
   - Compute picking shader samples 5 click coordinates (the 4 object centers plus background `(32, 32)`) via `Texture2D<uint>.Load()` into a structured UAV buffer copied to readback memory.
   - Readback verifies bit-exact integer IDs for all 4 objects and `0` for background (`5/5` compute picks exact), plus all `4096/4096` pixels of the `R32_UINT` render target exact on both adapters, and strict zero-leak teardown.

3. **2-Pass Stencil Selection Outline (`REPLACE(1)` -> `NOT_EQUAL(1)`) (`entry936_2pass_stencil_selection_outline_dual_adapter`):**
   - Pass 1 draws an inner green square `[20..44, 20..44]` writing stencil value `1` (`STENCIL_OP_REPLACE`, `COMPARISON_FUNC_ALWAYS`) into `D32_FLOAT_S8X24_UINT`.
   - Pass 2 draws a slightly larger bright yellow shell `[16..48, 16..48]` with `STENCIL_FUNC_NOT_EQUAL` against ref `1` and depth testing disabled (`depth_enable = false`).
   - Readback verifies all `4096/4096` pixels exact on both adapters: solid green center (`green=576` px), crisp yellow exterior border ring (`yellow_ring=448` px), and clean dark background (`bg=3072` px), plus strict zero-leak teardown.

4. **GPU-Counted `ExecuteIndirect` with `pCountBuffer` (`count = 3` out of `MaxCommandCount = 4`) (`entry936_gpu_counted_execute_indirect_countbuf_dual_adapter`):**
   - Compute pass writes 4 valid 20-byte `DrawIndexedInstanced` indirect draw commands (tiles 0..3) into the indirect arguments buffer AND writes `3` into a separate GPU count buffer.
   - Explicit `UAV -> INDIRECT_ARGUMENT` barriers transition both buffers before `ExecuteIndirect(..., max_count = 4, count_buf_id = Some(BUF_COUNT))`.
   - Readback verifies tiles 0, 1, and 2 rendered their exact colors (`[576, 576, 576]` px), tile 3 remained untouched dark background (`2368` total background px, `0` magenta pixels), count buffer readback equals `3`, and strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry936_vsm_intpick_outline_countbuf_dual_adapter.rs`
- `docs/devlog/entries/0936_m14_rhi_vsm_intpick_outline_countbuf_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry936_vsm_r32g32_float_moments_blur_chebyshev_dual_adapter` | PASS (`4096/4096` exact, `lit_r=255`, `penumbra=[255, 242, 137, 52, 31]`, `umbra_r=31`, `max_moment_err=0.000000`, `max_shade_diff=1`) | PASS (`4096/4096` exact, `lit_r=255`, `penumbra=[255, 243, 137, 52, 31]`, `umbra_r=31`, `max_moment_err=0.000000`, `max_shade_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry936_r32_uint_object_id_picking_compute_readback_dual_adapter` | PASS (`5/5` compute picks bit-exact `0x0001000A..0x0004000D` & `0`, `4096/4096` `R32_UINT` px exact) | PASS (`5/5` compute picks bit-exact `0x0001000A..0x0004000D` & `0`, `4096/4096` `R32_UINT` px exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry936_2pass_stencil_selection_outline_dual_adapter` | PASS (`4096/4096` px exact, `green=576`, `yellow_ring=448`, `bg=3072`) | PASS (`4096/4096` px exact, `green=576`, `yellow_ring=448`, `bg=3072`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry936_gpu_counted_execute_indirect_countbuf_dual_adapter` | PASS (`pCountBuffer=3/4`, tiles 0..2 `[576, 576, 576]` px, tile 3 untouched bg, `2368` bg px) | PASS (`pCountBuffer=3/4`, tiles 0..2 `[576, 576, 576]` px, tile 3 untouched bg, `2368` bg px) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry936_vsm_intpick_outline_countbuf_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.90s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry936_vsm_intpick_outline_countbuf_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.26s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
