# Entry #711: M14 `al-rhi` Dual-Adapter Verification for Binary-Occlusion Predication, Signed `SNORM`/`SINT` Render Targets and UAVs, and Multi-Draw Dynamic Root Constants

**Date:** 2026-12-23
**Branch:** `entry711-m14-rhi-predication-snorm-sint-and-root-constants`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry711_predication_snorm_sint_and_root_constants.rs` verifying three D3D12-to-Vulkan graphics and compute paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed on both adapters with zero teardown leaks and zero production bugs surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry711_binary_occlusion_predication_gpu_e2e`:** Rendered an opaque depth blocker at `z = 0.2` into a `64x64` `D32_FLOAT` depth target, executed two `D3D12_QUERY_TYPE_BINARY_OCCLUSION` queries (slot 0 behind the blocker at `z = 0.8`, slot 1 in front at `z = 0.1`), resolved both results on the GPU into a predicate buffer via `ResolveQueryData`, and issued 4 predicated tile draws covering both `EQUAL_ZERO` and `NOT_EQUAL_ZERO` on both slots plus an unpredicated center draw after `SetPredication(None)`. Verified predicate buffer readback (`[0, 1]`) and exact rendered versus skipped pixels for all 5 tiles on both adapters.
2. **`entry711_snorm_rt_and_sint_uav_gpu_e2e`:** Cleared `32x32` `R16G16B16A16_SNORM` and `R8G8B8A8_SNORM` render targets to `[0.5, -0.5, -1.0, 1.0]` and drew a centered `16x16` quad outputting `(-1.0, -0.5, 0.5, 1.0)`, confirming negative and positive values survive both clear and draw paths without clamping to zero. Then ran a compute pass writing signed 16-bit integers (including `(-32768, -12345, 0, 32767)` at `(0, 0)`) to a `16x16` `RWTexture2D<int4>` (`R16G16B16A16_SINT`), read them back through both a second compute pass into an `RWStructuredBuffer<int4>` and direct `CopyTextureToBuffer`, and verified all `256/256` texels were bit-exact on both paths and both adapters.
3. **`entry711_dynamic_root_constants_8draws_8dispatches_gpu_e2e`:** Recorded 8 back-to-back graphics draws in one command list using a single PSO and static unit-quad vertex buffer while updating `InlineConstants` (`SetGraphicsRoot32BitConstants`) with distinct NDC tile rects, XOR-encoded RGBA colors, and XOR tags, followed by 8 back-to-back compute dispatches on a single PSO and `RWStructuredBuffer` updating `InlineConstants` (`SetComputeRoot32BitConstants`) to target distinct 16-word slices. Verified all `8/8` graphics tiles (5 sample points per tile) and all `128/128` compute output words matched the CPU reference with zero leakage or aliasing.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry711_predication_snorm_sint_and_root_constants.rs`
- `docs/devlog/entries/0711_m14_rhi_predication_snorm_sint_and_root_constants.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry711_binary_occlusion_predication_gpu_e2e` | PASS (`pred=[0, 1]`, 5/5 tiles exact) | PASS (`pred=[0, 1]`, 5/5 tiles exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry711_snorm_rt_and_sint_uav_gpu_e2e` | PASS (`SNORM16 clr=[16383, -16383, -32767, 32767] drw=[-32767, -16383, 16383, 32767]`, `SNORM8 clr=[63, -63, -127, 127] drw=[-127, -63, 63, 127]`, `SINT16 256/256` bit-exact) | PASS (`SNORM16 clr=[16384, -16384, -32767, 32767] drw=[-32767, -16384, 16384, 32767]`, `SNORM8 clr=[64, -64, -127, 127] drw=[-127, -64, 64, 127]`, `SINT16 256/256` bit-exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry711_dynamic_root_constants_8draws_8dispatches_gpu_e2e` | PASS (`8/8` tiles, `128/128` words exact) | PASS (`8/8` tiles, `128/128` words exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

Note: RTX 4060 Ti rounds `+-0.5` toward zero in SNORM8/SNORM16 (`+-63` / `+-16383`), while Lavapipe rounds away from zero (`+-64` / `+-16384`); both are within 1 ULP of exact `+-0.5`.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (23.26s).
  - `cargo test -p al-rhi --test entry711_predication_snorm_sint_and_root_constants -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.87s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (2m 06s).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry711_predication_snorm_sint_and_root_constants -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.62s).
  - `cargo run -p xtask -- policy`: `PASS (1338 files scanned under /mnt/d/AnotherLayer-wt-711)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-711)`.
