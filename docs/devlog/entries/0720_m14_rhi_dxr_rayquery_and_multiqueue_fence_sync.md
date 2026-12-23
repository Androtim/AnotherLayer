# Entry #720: M14 `al-rhi` Dual-Adapter Verification for Hardware DXR RayQuery + TLAS Refit, 3-Queue Fence Sync, and 32-Batch Descriptor Churn

**Date:** 2026-12-23
**Branch:** `entry720-m14-rhi-dxr-rayquery-and-multiqueue-fence-sync`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry720_dxr_rayquery_and_multiqueue_fence_sync.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). Both adapters report `ray_tracing_supported=true`, so all three tests ran full GPU ray tracing, cross-queue synchronization, and descriptor recycling paths end-to-end with zero teardown leaks and zero production defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry720_dxr_blas_tlas_refit_and_inline_rayquery_gpu_e2e`:** Built a 2-triangle BLAS (`ALLOW_UPDATE | PREFER_FAST_TRACE`) and a 2-instance TLAS with Instance 0 (`InstanceID = 10`) in the left half (`x in [2..14), y in [4..28)`) and Instance 1 (`InstanceID = 20`) in the top-right quadrant (`x in [18..30), y in [2..14)`). Dispatched an HLSL SM 6.5 (`cs_6_5`) inline `RayQuery<RAY_FLAG_NONE>` compute shader across a `32x32` ray grid writing `(hit, InstanceID, bary.u, bary.v)` into an `RWTexture2D<float4>` (`RGBA32F`), confirming exact hit/miss counts (`id10=288`, `id20=144`, `miss=592`) and valid barycentrics on all `1024/1024` pixels. Then performed an in-place TLAS refit (`PERFORM_UPDATE`) moving Instance 1 into the bottom-right quadrant (`x in [18..30), y in [18..30)`), re-traced, and verified the old top-right region cleared to miss while the moved bottom-right quadrant hit with `InstanceID = 20`. Includes a fallback branch verifying clean `ErrorKind::Unsupported` reporting without leaks on adapters lacking hardware ray query support.
2. **`entry720_three_queue_fence_chain_8wave_stress_gpu_e2e`:** Submitted an 8-wave asynchronous pipeline (24 total non-blocking queue submissions) chaining `Copy` queue upload (`Signal(FENCE_COPY_TO_CMP, step)`) -> `Async Compute` queue integer transform (`Wait` -> `Dispatch` -> `Signal(FENCE_CMP_TO_GFX, step)`) -> `Direct` graphics queue tiled render (`Wait` -> `DrawInstanced` into 8 distinct `16x16` tiles of a `64x32` `R32G32B32A32_UINT` render target -> `Signal(FENCE_GFX_DONE, step)`), followed by a fenced readback batch waiting on `(FENCE_GFX_DONE, 8)`. Verified all 3 timeline fences reached `8` and all `2048/2048` pixels across all 8 tiles matched the CPU reference bit-for-bit with zero race conditions.
3. **`entry720_dynamic_descriptor_table_rotation_32batch_churn_gpu_e2e`:** Executed 32 consecutive graphics+compute batches rotating across 4 CBVs, 4 `StructuredBuffer` SRVs, 4 `RGBA8_UNORM` `Texture2D` SRVs with point sampler, 4 `RWStructuredBuffer` UAVs, and 2 `RGBA32F` render targets, with each graphics pass reading the compute UAV output from the same batch. Confirmed zero descriptor-pool exhaustion, zero stale binding bleed, and exact compute + graphics readback on batches `1`, `16`, and `32`.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry720_dxr_rayquery_and_multiqueue_fence_sync.rs`
- `docs/devlog/entries/0720_m14_rhi_dxr_rayquery_and_multiqueue_fence_sync.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry720_dxr_blas_tlas_refit_and_inline_rayquery_gpu_e2e` | PASS (`pass1` & `pass2_refit`: `id10=288, id20=144, miss=592`) | PASS (`pass1` & `pass2_refit`: `id10=288, id20=144, miss=592`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry720_three_queue_fence_chain_8wave_stress_gpu_e2e` | PASS (8 waves / 24 async submits bit-exact across `64x32` RT) | PASS (8 waves / 24 async submits bit-exact across `64x32` RT) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry720_dynamic_descriptor_table_rotation_32batch_churn_gpu_e2e` | PASS (32 rotating batches exact on batches `1, 16, 32`) | PASS (32 rotating batches exact on batches `1, 16, 32`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (52.26s).
  - `cargo test -p al-rhi --test entry720_dxr_rayquery_and_multiqueue_fence_sync -- --nocapture --test-threads=1`: 3 passed, 0 failed (1.11s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 30s).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry720_dxr_rayquery_and_multiqueue_fence_sync -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.41s).
  - `cargo run -p xtask -- policy`: `PASS (1354 files scanned under /mnt/d/AnotherLayer-wt-720)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-720)`.
