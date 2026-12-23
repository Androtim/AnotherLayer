# Entry #715: M14 `al-rhi` Dual-Adapter Verification for Packed HDR/10-Bit Render Targets, Indexed Draws with Negative Base Vertex and Primitive Restart, and Dynamic Viewport/Scissor/VB Switching

**Date:** 2026-12-23
**Branch:** `entry715-m14-rhi-hdr-packed-rts-indexed-basevertex-and-dyn-vp-vb`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry715_hdr_packed_rts_indexed_basevertex_and_dyn_vp_vb.rs` verifying three D3D12-to-Vulkan graphics paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed on both adapters with zero teardown leaks and zero production bugs surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry715_packed_hdr_rts_and_srv_sample_roundtrip_gpu_e2e`:** Rendered four quadrants into `16x16` `R10G10B10A2_UNORM` (covering all 4 alpha steps `0/3, 1/3, 2/3, 3/3` and distinct 10-bit RGB codes) and `16x16` `R11G11B10_FLOAT` (unclamped HDR triples above `1.0`, including `(2.5, 4.0, 8.0)`, `(12.0, 0.5, 3.25)`, `(0.0, 16.5, 1.5)`, and `(32.0, 6.0, 0.25)`). Read back the raw packed 32-bit words via `CopyTextureToBuffer`, then transitioned both render targets to `PIXEL_SHADER_RESOURCE`, sampled both with `SampleLevel` (point sampler) into `RGBA32F` targets, and confirmed all `256/256` texels matched expected channel precision (and `alpha == 1.0` for `R11G11B10_FLOAT`) with zero swizzle or bit-pack bugs.
2. **`entry715_indexed_basevertex_startindex_and_prim_restart_gpu_e2e`:** Rendered three bands into a `128x96` `R8G8B8A8_UNORM` target exercising `DrawIndexedInstanced` edge cases across one command list:
   - 16-bit `R16_UINT` `TRIANGLESTRIP` with `0xFFFF` strip-cut primitive restart and `StartIndexLocation = 2`.
   - 32-bit `R32_UINT` `TRIANGLESTRIP` with `0xFFFFFFFF` strip-cut primitive restart, `StartIndexLocation = 3`, and `BaseVertexLocation = -4`.
   - 16-bit `R16_UINT` `TRIANGLELIST` (`StartIndexLocation = 3`, `BaseVertexLocation = -5`) and 32-bit `R32_UINT` `TRIANGLELIST` (`StartIndexLocation = 4`, `BaseVertexLocation = -7`).
   Confirmed all `6/6` quad interiors matched their expected colors and all `3456/3456` gap pixels (`x in 46..82`, `y in 0..96`) stayed exact background with no stray connecting triangles.
3. **`entry715_dynamic_vp_scissor_and_vb_switching_gpu_e2e`:** Recorded 4 back-to-back full-quad draws inside a single graphics command list and render target while dynamically switching viewport quadrant, inset scissor rectangle, vertex buffer binding, byte offset (`0` vs `168` on `VB_A`, `64` vs `328` on `VB_B`), and stride (`28` vs `44` bytes). Verified all `16384/16384` pixels across the `128x128` target matched the exact scissor bounds and distinct vertex color with zero stale state leakage.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry715_hdr_packed_rts_indexed_basevertex_and_dyn_vp_vb.rs`
- `docs/devlog/entries/0715_m14_rhi_hdr_packed_rts_indexed_basevertex_and_dyn_vp_vb.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry715_packed_hdr_rts_and_srv_sample_roundtrip_gpu_e2e` | PASS (`256/256` texels exact on both formats) | PASS (`256/256` texels exact on both formats) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry715_indexed_basevertex_startindex_and_prim_restart_gpu_e2e` | PASS (`6/6` quads exact, `3456/3456` gap pixels clean) | PASS (`6/6` quads exact, `3456/3456` gap pixels clean) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry715_dynamic_vp_scissor_and_vb_switching_gpu_e2e` | PASS (`16384/16384` pixels exact) | PASS (`16384/16384` pixels exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 07s).
  - `cargo test -p al-rhi --test entry715_hdr_packed_rts_indexed_basevertex_and_dyn_vp_vb -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.90s post-`rustfmt` run; 0.83s initial run).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (2m 21s).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry715_hdr_packed_rts_indexed_basevertex_and_dyn_vp_vb -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.59s).
  - `cargo run -p xtask -- policy`: `PASS (1347 files scanned under /mnt/d/AnotherLayer-wt-715)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-715)`.
