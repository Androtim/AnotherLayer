# Entry #659: M15 `al-rhi` Dual-Adapter Verification for Placed Heap Aliasing, 64-Iteration Slab-Pool Soak, and Multi-Scissor + Depth-Bias Z-Resolution

## Summary

Added `crates/al-rhi/tests/entry659_aliasing_pool_soak_and_scissor_depthbias.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI `crates/al-rhi/src/` bugs were uncovered; all three tests passed on first execution on both adapters with strict pixel-exact checks and zero leaks:

1. **Placed-Resource Heap Aliasing (`A -> B -> C`) with Explicit `AliasingBarrier`s:** Creates one `65536`-byte device-local GPU heap (`CreateHeap`) and places three overlapping `Texture2D` targets at offset `0`: A (`128x128 RGBA8_UNORM`), B (`256x64 RGBA8_UNORM`), and C (`64x64 RGBA16_FLOAT`). Across 4 cycles, renders and reads back every pixel of A, emits an explicit aliasing barrier to B, clears + renders a centered quad in B + reads back every pixel, emits an explicit aliasing barrier to C, clears + renders a centered quad in C + reads back every exact FP16 pixel, verifies `placed_stats() == (3, 0)`, confirms `0` bytes VRAM growth on the RTX 4060 Ti (`cycle1=16408576`, `cycle3=16408576`, `growth=0`), and verifies zero leaks after ordered teardown.
2. **64-Iteration Mixed-Size Slab-Pool Recycle and Eviction Soak:** Runs 16 waves x 4 iterations (64 total) allocating, uploading, copying, sampling into a `64x64` checkpoint RT, verifying all 4 quadrant samples per iteration, and destroying mixed-size textures (`64x64`, `256x256`, `512x512` `RGBA8_UNORM`) and aligned upload buffers. Confirms standby pool population and reuse across waves, tests mid-soak pressure eviction via `trim_pools_under_pressure()` after iteration 32 (`reclaimed_slabs=2` / `8388608` bytes on RTX 4060 Ti, `reclaimed_slabs=1` / `4194304` bytes on Lavapipe), verifies bounded slab counts (`peak_active_slabs=3` on RTX 4060 Ti, `2` on Lavapipe), and checks `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on teardown.
3. **4-Quadrant Multi-Scissor Clipping and Hardware Depth-Bias Coplanar Z-Resolution:** Renders a `64x64` target cleared to `[20, 30, 40, 255]` with 4 inset quadrant scissor rects (`[4,4,28,28]`, `[36,4,60,28]`, `[4,36,28,60]`, `[36,36,60,60]`), verifying exact clipped vs background borders across all `4096` pixels for both sequential `SetScissors` fullscreen quads and single-draw 4-viewport / 4-scissor GS `SV_ViewportArrayIndex` routing (`mv_gs=true` on both adapters). Also renders two coplanar `z = 0.5` quads on a `32x32` `RGBA8_UNORM` + `D32_FLOAT` target under `LESS` depth testing, verifying deterministic Z-resolution across all `1024` pixels for both dynamic `SetDepthBias` (`0 vs 0`, `0 vs -32`, `0 vs +32`, `+32 vs 0`) and static PSO `depth_bias` (`0 vs -32`, `0 vs +32`, `+32 vs 0`), with zero leaks on teardown.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry659_aliasing_pool_soak_and_scissor_depthbias -- --nocapture`: 3 passed, 0 failed (1.71s); `growth=0` VRAM bytes, `peak_active_slabs=3`, `mid_reclaimed=2`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all tests.
  - `cargo test -p al-rhi --lib -q`: 304 passed, 0 failed (56.86s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed (after formatting `entry659_aliasing_pool_soak_and_scissor_depthbias.rs` with `rustfmt --edition 2021`).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry659_aliasing_pool_soak_and_scissor_depthbias -- --nocapture`: 3 passed, 0 failed (1.73s); `peak_active_slabs=2`, `mid_reclaimed=1`, and zero leaks on all tests.
  - `xtask policy`: PASS (1264 files scanned).
  - `xtask devlog-check`: PASS (verified after adding this entry).

Note: `llvmpipe` reports host-level memory usage through `query_memory_budget()` (`growth=2699264` observed during software runs), so the strict `growth == 0` VRAM assertion is applied only to discrete hardware GPUs (`!is_software`), matching Entry #529.
