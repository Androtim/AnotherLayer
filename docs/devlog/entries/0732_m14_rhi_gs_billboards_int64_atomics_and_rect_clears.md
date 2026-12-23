# Entry #732: M14 `al-rhi` Dual-Adapter GS Point-to-Quad Expansion, 64-Bit Compute Atomics, and Multi-Rect `ClearRenderTargetView` + 24-Subresource `Texture2DArray` Round-Trip

**Date:** 2026-12-23
**Branch:** `entry732-m14-rhi-gs-billboards-int64-atomics-and-rect-clears`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry732_gs_billboards_int64_atomics_and_rect_clears.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed with exact readbacks, zero teardown leaks, and zero defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry732_gs_billboard_point_to_quad_expansion`:** Submitted 4 point vertices (`POINTLIST`) through a `vs_5_0` -> `gs_5_0` (`[maxvertexcount(4)]`, `point` -> `TriangleStream`) -> `ps_5_0` graphics pipeline. The geometry shader expanded each point into a `16x16` quadrant billboard quad in a `64x64` `R8G8B8A8_UNORM` render target while modulating the blue channel from `SV_PrimitiveID` and preserving per-point color. Verified all `4096/4096` pixels exact (`4 x 256 = 1024` quad pixels and `3072` untouched background gap pixels) on both adapters.
2. **`entry732_compute_int64_buffer_atomics`:** Capability-gated on `shader_buffer_int64_atomics`; dispatched 64 `cs_6_6` compute threads across unsigned (`uint64_t`) and signed (`int64_t`) structured UAV buffers exercising `InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`, and `InterlockedCompareExchange64`. Verified exact 64-bit unsigned sums crossing `u32::MAX` (`0x0000004200000800`), unsigned and signed 64-bit min/max (including values below `i32::MIN` and above `i32::MAX`), signed 64-bit sum, single-winner 64-bit CAS election (`1` winner, `63` losers), and mismatch slot preservation on both adapters.
3. **`entry732_multi_rect_clear_rtv_and_tex2darray_24_subresources`:** Cleared a `64x64` `R8G8B8A8_UNORM` render target to a sentinel color, then issued a single `ClearRenderTargetView` with 4 distinct sub-rects verifying all `4096/4096` pixels (`1072` cleared pixels inside the 4 rects, `3024` exact sentinel pixels outside). Also uploaded all `24` subresources (`8` array slices x `3` mips: `8x8`, `4x4`, `2x2`) of a `Texture2DArray` with unique per-(slice, mip) colors and sampled all 24 via `SampleLevel`, verifying `1536/1536` pixels exact on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry732_gs_billboards_int64_atomics_and_rect_clears.rs`
- `docs/devlog/entries/0732_m14_rhi_gs_billboards_int64_atomics_and_rect_clears.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry732_gs_billboard_point_to_quad_expansion` | PASS (`4096/4096` exact pixels, `4` quads + `3072` bg) | PASS (`4096/4096` exact pixels, `4` quads + `3072` bg) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry732_compute_int64_buffer_atomics` | PASS (`64` threads, exact `u64`/`i64` add/min/max/CAS) | PASS (`64` threads, exact `u64`/`i64` add/min/max/CAS) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry732_multi_rect_clear_rtv_and_tex2darray_24_subresources` | PASS (`4` rects `4096/4096`, `24/24` subresources `1536/1536`) | PASS (`4` rects `4096/4096`, `24/24` subresources `1536/1536`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry732_gs_billboards_int64_atomics_and_rect_clears -- --nocapture --test-threads=1`: 3 passed, 0 failed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry732_gs_billboards_int64_atomics_and_rect_clears -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root /mnt/d/AnotherLayer-wt-732`: passed.
  - `cargo run -p xtask -- devlog-check --root /mnt/d/AnotherLayer-wt-732`: passed.
