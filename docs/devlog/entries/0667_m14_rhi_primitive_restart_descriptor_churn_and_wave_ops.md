# Entry #667: M14 `al-rhi` Dual-Adapter Verification for `TRIANGLE_STRIP` Primitive Restart, 16-Draw Descriptor/Root-Constant Interleaving, and Compute Wave/Subgroup Operations

## Summary

Added `crates/al-rhi/tests/entry667_prim_restart_desc_churn_and_wave_ops.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI `crates/al-rhi/src/` bugs were uncovered; all three tests passed on both adapters with exact pixel and numeric checks and zero memory leaks on teardown:

1. **`TRIANGLE_STRIP` + `IBStripCutValue` (`0xFFFF` / `0xFFFF_FFFF`) Primitive Restart:** Draws two disconnected strip quads (`20x16` pixels each, separated by a `16x32` background gap) in a single `DrawIndexedInstanced` call using both `R16_UINT` (`Cut0xFFFF`) and `R32_UINT` (`Cut0xFFFFFFFF`) index buffers. Verifies every single pixel in both quads, both margins, and the entire gap (`4096/4096` pixels exact across both targets, zero degenerate bridge triangle), plus a control draw without the restart sentinel that confirms the gap is genuinely bridged (`256/256` gap pixels filled) when no cut occurs.
2. **16-Draw Rapid Descriptor-Table + Inline Root-Constant Interleaving (4x4 Mosaic):** Creates 16 distinct RGBA8 SRV textures grouped into 4 descriptor tables of 4 textures each (`DescriptorArray` path), then emits all 16 draws in one command list with every consecutive draw switching BOTH the active descriptor table (`table = (row + col) % 4`) AND two inline root-constant blocks (VS tile placement + PS tint multiplier and slot index). Uses exact quarter-step multipliers on multiples of 4 so expected RGBA8 values have zero rounding ambiguity, and verifies all `4096/4096` pixels in the `64x64` mosaic match exactly (`max_diff=0`).
3. **Compute Shader Wave/Subgroup Operations (256 Threads):** Dispatches 256 compute threads (`[numthreads(64, 1, 1)]`, `Dispatch(4, 1, 1)`) using `WaveGetLaneCount`, `WaveGetLaneIndex`, `WaveActiveSum` (`uint` and `float`), `WavePrefixSum` (exclusive and derived inclusive), `WaveActiveBallot` (even-lane 128-bit mask), and `WaveActiveBitOr` (even-lane and all-lane masks). Verifies mathematically exact results for every thread on both NVIDIA Wave32 (`wave_size=32, waves=8`) and Lavapipe subgroup size 8 (`wave_size=8, waves=32`), matching each adapter's reported `subgroup_size`.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry667_prim_restart_desc_churn_and_wave_ops -- --nocapture`: 3 passed, 0 failed (1.20s); `subgroup_size=32 (min=32..max=32)`, `waves=8`, `DescriptorArray` 4096/4096 px exact (`max_diff=0`), `R16 0xFFFF & R32 0xFFFF_FFFF` 4096/4096 px exact (`ctrl_gap_bridged=256/256`), and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo test -p al-rhi --lib -q`: 304 passed, 0 failed (53.97s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed (after running `rustfmt --edition 2021` on the new test file).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry667_prim_restart_desc_churn_and_wave_ops -- --nocapture`: 3 passed, 0 failed (0.21s); `subgroup_size=8 (min=8..max=8)`, `waves=32`, `DescriptorArray` 4096/4096 px exact (`max_diff=0`), `R16 0xFFFF & R32 0xFFFF_FFFF` 4096/4096 px exact (`ctrl_gap_bridged=256/256`), and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `xtask policy`: PASS (1274 files scanned).
  - `xtask devlog-check`: PASS (verified after adding this entry).
