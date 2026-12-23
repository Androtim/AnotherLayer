# Entry #706: M14 `al-rhi` Dual-Adapter Verification for `TextureCube`/`TextureCubeArray` Sampling, Float MSAA Resolve + Sub-Box Copy, and GPU-Driven `ExecuteIndirect` Dispatch

**Date:** 2026-12-23
**Branch:** `entry706-m14-rhi-cubemap-float-resolve-and-dispatch-indirect`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry706_cubemap_float_resolve_and_dispatch_indirect.rs` and fixed a real GPU-driven dispatch gap in `crates/al-rhi/src/d3d12_vk_exec/submit.rs`. Verified all three tests on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`).

### Fix in `crates/al-rhi/src/d3d12_vk_exec/submit.rs`

Previously, `D3d12ExecCommand::ExecuteIndirect` with a compute `D3d12ExecIndirectArg::Dispatch` signature always went through `record_execute_indirect_compute`, which calls `read_host_visible_buffer_bytes` on the CPU and returned `Unsupported: ExecuteIndirect multi-arg requires host-visible buffer` when given a GPU-written device-local argument buffer. Updated the `ExecuteIndirect` dispatch path so pure single-argument `[D3d12ExecIndirectArg::Dispatch]` signatures (matching `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH`) route directly through `prepare_dispatch_indirect_counted`, `bind_compute_pso_and_descriptors`, and `vkCmdDispatchIndirect` on the GPU, avoiding CPU mapping and supporting both device-local and host-visible buffers (including optional count-buffer clamping).

### Tests Passed on Both Adapters

1. **`entry706_cubemap_and_cubearray_sample_level_dual_adapter`:** Uploaded 6 distinct solid colors to a 6-layer cube texture (`+X/-X/+Y/-Y/+Z/-Z`) and 12 distinct solid colors to a 12-layer cube array texture (2 cubes). Sampled all 6 directions across 4 rows in a `48x32` `R8G8B8A8_UNORM` target: `TextureCube` (`t0`), `TextureCubeArray` cube 0 (`t1`), `TextureCubeArray` cube 1 (`t1`), and an offset `TextureCube` view starting at `first_array_slice = 6` (`t2`). Top half of each `8x8` tile sampled exact axis vectors and bottom half sampled tilted off-axis vectors via `SampleLevel`. Verified all `1536/1536` pixels matched exact expected colors on both adapters.
2. **`entry706_fp16_msaa4x_resolve_and_subbox_copy_dual_adapter`:** Cleared a `32x32` 4x MSAA `R16G16B16A16_FLOAT` render target to HDR `(0.5, 1.5, 0.0, 1.0)` and drew a half-covered quad with a slanted right edge using HDR color `(2.5, 0.5, 4.0, 1.0)` so every `k/4` blend (`k in 0..=4`) is exact in IEEE-754 half-float. Resolved into a single-sample `R16G16B16A16_FLOAT` target via `ResolveSubresource`, copied interior sub-box `[8..24, 6..26)` to `[5..21, 3..23)` of a third texture pre-cleared to HDR sentinel `(3.0, 7.0, 5.0, 0.5)` via `CopyTextureToTextureRegion`, and read back both targets. Both adapters matched identically: `coverage=[501, 3, 16, 3, 501]` (unclamped HDR values `> 1.0` preserved), `partial_in_subbox=14` edge-blended pixels inside the copied region, `320/320` interior copied pixels bit-exact, and `704/704` exterior sentinel pixels untouched.
3. **`entry706_dispatch_indirect_and_uav_atomics_dual_adapter`:** Dispatched a setup compute pass (`[numthreads(1, 1, 1)]`) that wrote sentinel padding plus `D3D12_DISPATCH_ARGUMENTS (4, 2, 1)` at non-zero byte offset `16` into a device-local GPU argument buffer and initialized counter and signature buffers. Transitioned the argument buffer from `UNORDERED_ACCESS` to `INDIRECT_ARGUMENT`, invoked `ExecuteIndirect` with `[D3d12ExecIndirectArg::Dispatch]` to run a `[numthreads(8, 4, 1)]` worker compute pass (8 workgroups, 256 threads), accumulated counts and `dtid.x + dtid.y * 100 + 1` sum (`93824`) via `InterlockedAdd`, and performed race winner selection plus per-lane unique signature writes via `InterlockedCompareExchange`. Verified exact readback for all arguments, counters, 256 live thread signatures, and untouched sentinel words on both adapters.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry706_cubemap_float_resolve_and_dispatch_indirect.rs`
- `docs/devlog/entries/0706_m14_rhi_cubemap_float_resolve_and_dispatch_indirect.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry706_cubemap_and_cubearray_sample_level_dual_adapter` | PASS (`1536 px exact`) | PASS (`1536 px exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry706_fp16_msaa4x_resolve_and_subbox_copy_dual_adapter` | PASS (`coverage=[501, 3, 16, 3, 501]`, `partial_in_subbox=14`, `inside=320`, `outside=704`) | PASS (`coverage=[501, 3, 16, 3, 501]`, `partial_in_subbox=14`, `inside=320`, `outside=704`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry706_dispatch_indirect_and_uav_atomics_dual_adapter` | PASS (`groups=8`, `threads=256`, `sum=93824`, `winner=0x80020100`) | PASS (`groups=8`, `threads=256`, `sum=93824`, `winner=0x80000000`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo test -p al-rhi --test entry706_cubemap_float_resolve_and_dispatch_indirect -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (1.41s).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 31s; exFAT hard-link fallback notices only).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (2m 30s).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry706_cubemap_float_resolve_and_dispatch_indirect -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.23s).
  - `cargo run -p xtask -- policy`: `PASS (1331 files scanned under /mnt/d/AnotherLayer-wt-706)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-706)`.
