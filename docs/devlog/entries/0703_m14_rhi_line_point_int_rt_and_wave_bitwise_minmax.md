# Entry #703: M14 `al-rhi` Dual-Adapter Verification for Non-Triangle Topologies, Integer Texture Load to Integer Render Target, and SM6.0 Compute Wave Intrinsics

**Date:** 2026-12-23
**Branch:** `entry703-m14-rhi-line-point-int-rt-and-wave-bitwise-minmax`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry703_line_point_int_rt_and_wave_bitwise_minmax.rs` and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI runtime bugs were uncovered in `crates/al-rhi/src/`, so no library source files were modified.

All three integration tests passed on both adapters with zero error and zero leaks on teardown:

1. **Non-Triangle Topologies (`test_entry703_non_triangle_topologies_linestrip_linelist_pointlist`):** Cleared a `64x64` `R8G8B8A8_UNORM` render target to `[10, 20, 30, 255]`. Drew an axis-aligned rectangle outline spanning pixel centers `x in [8.5, 55.5]`, `y in [8.5, 55.5]` using `LINESTRIP` (5 vertices closing the loop, green `[0, 255, 0, 255]`), an interior horizontal and vertical crosshair (`y=32.5` and `x=32.5` from `16.5..47.5`) using `LINELIST` (4 vertices, red `[255, 0, 0, 255]`), and 4 corner points `(4.5, 4.5)`, `(59.5, 4.5)`, `(4.5, 59.5)`, `(59.5, 59.5)` using `POINTLIST` (yellow `[255, 255, 0, 255]`). Both RTX 4060 Ti and Lavapipe matched identically under half-open diamond-exit rasterization: `green=187` (`[8..=54]` on each edge, leaving `(55, 55)` untouched), `red=61` (`[16..=46]` on both arms), `yellow=4` (all four corner points), and `bg=3844` (interior and exterior background untouched) with `max_diff=0`.
2. **Integer Texture `Load()` to Integer Render Target (`test_entry703_integer_tex_load_to_sint_render_target`):** Uploaded a `16x16` `R32G32B32A32_UINT` texture and a `16x16` `R16G16_SINT` texture containing deterministic positive and negative signed 16-bit values (including `-12345`, `-32768`, and `32767`). Drew a centered `16x16` quad onto a `32x32` `R32G32B32A32_SINT` render target cleared to `[-999, 777, -555, 333]`, loaded texels via `.Load()` in the pixel shader, and wrote exact signed and unsigned integer arithmetic with no float round-trip. Read back the full `32x32` render target and verified 100% bit-exact `[i32; 4]` equality across all `256/256` interior pixels and all `768/768` untouched cleared border pixels on both adapters.
3. **SM6.0 Compute Wave Intrinsics (`test_entry703_sm60_compute_wave_bitwise_minmax_and_lane_reads`):** Dispatched a 64-thread `cs_6_0` compute shader (`[numthreads(64, 1, 1)]`) adapting dynamically to `WaveGetLaneCount()` (`wave_size=32`, 2 waves on RTX 4060 Ti; `wave_size=8`, 8 waves on Lavapipe). Each invocation computed and wrote `(wave_size, lane_idx, read_first, read_at_last, bit_and, bit_or, bit_xor, min_val, max_val)` via `WaveReadLaneFirst`, `WaveReadLaneAt`, `WaveActiveBitAnd`, `WaveActiveBitOr`, `WaveActiveBitXor`, `WaveActiveMin`, and `WaveActiveMax` into an `RWStructuredBuffer`, and readback verified 100% bit-exact equality across all `64/64` records against the CPU per-wave reference on both adapters.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry703_line_point_int_rt_and_wave_bitwise_minmax.rs`
- `docs/devlog/entries/0703_m14_rhi_line_point_int_rt_and_wave_bitwise_minmax.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `test_entry703_non_triangle_topologies_linestrip_linelist_pointlist` | PASS (`green=187`, `red=61`, `yellow=4`, `bg=3844`, `max_diff=0`) | PASS (`green=187`, `red=61`, `yellow=4`, `bg=3844`, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `test_entry703_integer_tex_load_to_sint_render_target` | PASS (`interior=256/256`, `border=768/768` bit-exact) | PASS (`interior=256/256`, `border=768/768` bit-exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `test_entry703_sm60_compute_wave_bitwise_minmax_and_lane_reads` | PASS (`wave_size=32`, `waves=2`, `verified=64/64` bit-exact) | PASS (`wave_size=8`, `waves=8`, `verified=64/64` bit-exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (2.06s; exFAT hard-link fallback notices only).
  - `cargo test -p al-rhi --test entry703_line_point_int_rt_and_wave_bitwise_minmax -- --nocapture`: 3 passed, 0 failed (0.75s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (56.85s).
  - `cargo test -p al-rhi --test entry703_line_point_int_rt_and_wave_bitwise_minmax -- --nocapture`: 3 passed, 0 failed (0.16s).
  - `cargo run -p xtask -- policy`: `PASS (1327 files scanned under /mnt/d/AnotherLayer-wt-703)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-703)`.
