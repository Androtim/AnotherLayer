# Entry #759: M14 `al-rhi` Dual-Adapter DXR 2-Bounce Recursive `TraceRay` + Procedural AABB + Callable SBT, Hardware sRGB & Extended BC Formats, and 3-Frames-In-Flight Multi-Queue Async Pipelining

**Date:** 2026-12-23
**Branch:** `entry759-m14-rhi-dxr-recursive-srgb-bc-async-3frame`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry759_dxr_recursive_srgb_bc_and_async_3frame.rs` verifying three hardware graphics and multi-queue paths end-to-end across both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):
1. Advanced DXR raytracing pipeline (`VK_KHR_ray_tracing_pipeline`) combining 2-bounce recursive `TraceRay` (`max_recursion_depth = 2`), a procedural AABB geometry (`IntersectionKHR` calling `OpReportIntersectionKHR` with custom `HitAttributeKHR`), and two `CallableKHR` shaders (`OpExecuteCallableKHR`) in the SBT.
2. Hardware sRGB gamma pipeline (`R8G8B8A8_UNORM_SRGB`, `BC1_UNORM_SRGB`, `BC3_UNORM_SRGB`, `BC7_UNORM_SRGB` hardware sRGB-to-linear decode, linear math in PS, and hardware linear-to-sRGB encode into an `R8G8B8A8_UNORM_SRGB` RTV with linear alpha passthrough) plus `BC2_UNORM` explicit 4-bit alpha and signed HDR `BC6H_SF16` (negative and positive HDR floats).
3. 3-frames-in-flight multi-queue async pipelining over 12 consecutive frames using a 3-slot ring buffer with disjoint per-slot staging, CB, GPU input, UAV, RT, and readback resources synchronized via monotonic cross-queue timeline fences (`Copy` -> `Compute` -> `Direct`).

All three tests executed with zero skips on both adapters, passed every assertion, and tore down with zero leaked slabs or tracked bytes.

### Tests Passed on Both Adapters

1. **`entry759_dxr_recursive_2bounce_procedural_aabb_and_callable_sbt_gpu_e2e`:**
   - Built a 9-shader DXR pipeline (`RayGen`, `MissSky`, `MissReflect`, `ClosestHitMirror`, `ClosestHitReflectTarget`, `IntersectSphere`, `ClosestHitProcedural`, `CallableReflect`, `CallableProcedural`) with 2 triangle hit groups and 1 procedural AABB hit group (`group_type = 1`), packed into an aligned SBT with raygen, 2 miss, 3 hit-group, and 2 callable records (`max_recursion_depth = 2`).
   - Dispatched a `12x12` grid where primary rays on `x < 6` hit the mirror quad and trace a secondary reflection ray along `+X` (`36` hitting the vertical reflection target and invoking `CallableReflect`, `36` missing to `MissReflect`, both XOR-tagged by `ClosestHitMirror`), while primary rays into the procedural AABB `[7..11, 2..6, 4..8]` run `IntersectSphere` and report custom core/ring hit attributes shaded by `CallableProcedural` (`4` core, `8` ring, `4` AABB corner misses to `MissSky`, plus `56` outer sky misses). Verified `144/144` pixels exact on both adapters.
2. **`entry759_hardware_srgb_pipeline_and_bc2_bc6h_sf16_gpu_e2e`:**
   - Uploaded and sampled `R8G8B8A8_UNORM_SRGB`, `BC1_UNORM_SRGB`, `BC3_UNORM_SRGB`, and `BC7_UNORM_SRGB` into an `R32G32B32A32_FLOAT` RTV to verify hardware sRGB-to-linear RGB decode and linear alpha preservation, then ran linear math (`rgb * 0.5 + 0.05`) into an `R8G8B8A8_UNORM_SRGB` RTV to verify hardware linear-to-sRGB encode.
   - Uploaded and sampled `BC2_UNORM` (explicit 4-bit row alphas `15/15`, `10/15`, `5/15`, `0/15` + RGB565 color) and `BC6H_SF16` (signed Mode 11 HDR blocks decoding to `(-22.48, 1.53, -0.40)` and `(327.75, -1.53, 0.00)`), verified across all `48` output pixels on both adapters.
3. **`entry759_3frames_in_flight_multi_queue_async_pipelining_gpu_e2e`:**
   - Ran 12 consecutive frames across a 3-slot ring buffer where each frame runs asynchronously (`sync_wait = false`) across `Copy` (staging + CB upload and buffer copy, signaling `3*f + 1`), `Compute` (waiting `3*f + 1`, transforming input + CB to UAV, signaling `3*f + 2`), and `Direct` (waiting `3*f + 2`, rendering `8x8` RGBA8 RT and copying to readback, signaling `3*f + 3`).
   - Retired each slot via `fence_wait_cpu` + `readback_buffer_slice_nowait` before reuse while the other 2 slots remained in flight. Verified all `12/12` frames produced unique, bit-exact `8x8` outputs with final timeline value `36` and zero data races.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry759_dxr_recursive_srgb_bc_and_async_3frame.rs`
- `docs/devlog/entries/0759_m14_rhi_dxr_recursive_srgb_bc_async_3frame.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry759_dxr_recursive_2bounce_procedural_aabb_and_callable_sbt_gpu_e2e` | PASS (`144/144` exact: `36` refl hit, `36` refl miss, `4` proc core, `8` proc ring, `4` AABB corner miss, `56` sky) | PASS (`144/144` exact: `36` refl hit, `36` refl miss, `4` proc core, `8` proc ring, `4` AABB corner miss, `56` sky) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry759_hardware_srgb_pipeline_and_bc2_bc6h_sf16_gpu_e2e` | PASS (`4` sRGB formats decode + linear math + sRGB RTV, `BC2_UNORM` 4-bit alpha, `BC6H_SF16` signed HDR) | PASS (`4` sRGB formats decode + linear math + sRGB RTV, `BC2_UNORM` 4-bit alpha, `BC6H_SF16` signed HDR) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry759_3frames_in_flight_multi_queue_async_pipelining_gpu_e2e` | PASS (`12/12` unique bit-exact frames, 3-slot ring, `Copy->Compute->Direct`, timeline `36`) | PASS (`12/12` unique bit-exact frames, 3-slot ring, `Copy->Compute->Direct`, timeline `36`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry759_dxr_recursive_srgb_bc_and_async_3frame -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry759_dxr_recursive_srgb_bc_and_async_3frame -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-759`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-759`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry759_dxr_recursive_srgb_bc_and_async_3frame -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry759_dxr_recursive_srgb_bc_and_async_3frame -- --nocapture --test-threads=1`: 3 passed, 0 failed.
