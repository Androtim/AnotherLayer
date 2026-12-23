# Entry #755: M14 `al-rhi` Dual-Adapter Hardware DXR `DispatchRays` + `AnyHit` Cutout, Volumetric `RWTexture3D` Sub-Box Copy & Ray-Marching, and Transient Slab Sub-Allocator Churn Stress

**Date:** 2026-12-23
**Branch:** `entry755-m14-rhi-dxr-dispatchrays-rwtex3d-slab-churn`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry755_dxr_rwtex3d_and_slab_churn.rs` verifying three hardware graphics and memory paths end-to-end across both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):
1. Full DXR raytracing pipeline (`VK_KHR_ray_tracing_pipeline` / `TraceRays`) with a multi-hit-group Shader Binding Table (SBT), non-opaque `AnyHit` cutout (`OpIgnoreIntersectionKHR`), two distinct `ClosestHit` shaders, and a `Miss` sky shader.
2. Volumetric `RWTexture3D<float4>` compute injection, 3D sub-box `CopyTextureToTextureRegion` across Z-slices, and trilinear `Texture3D` ray-marching plus Z-seam inspection in a pixel shader.
3. Dynamic 8-frame transient resource and slab sub-allocator churn stress (176 transient buffers and textures of varied sizes plus `PlacedResource` heap reuse every frame) with bit-exact per-frame verification, active slab recycling checks, and zero-leak teardown.

All three tests executed with zero skips on both adapters, passed every assertion, and tore down cleanly with zero leaked slabs or tracked bytes.

### Tests Passed on Both Adapters

1. **`entry755_dxr_dispatch_rays_anyhit_cutout_sbt_gpu_e2e`:**
   - Built a 5-shader DXR pipeline (`RayGen`, `AnyHitCutout`, `ClosestHitFront`, `ClosestHitBack`, `MissSky`) with 2 hit groups (`CutoutHitGroup` and `BackHitGroup`), packed the SBT using each adapter's live `shaderGroupHandleSize`, `shaderGroupHandleAlignment`, and `shaderGroupBaseAlignment`, and built two BLASes (non-opaque front quad at `z = 1.0`, opaque back quad at `z = 2.0`) referenced by a 2-instance TLAS selecting hit group 0 vs hit group 1 via `InstanceShaderBindingTableRecordOffset`.
   - Dispatched a `10x10` `TraceRays` grid (plus a `0x0x0` safe no-op guard) where `AnyHitCutout` punches a checkerboard cutout inside `[2..6, 2..6]` via `OpIgnoreIntersectionKHR`, routing rays cleanly to `ClosestHitFront` (`56` pixels), `ClosestHitBack` (`4` pixels), cutout `MissSky` (`4` pixels), and outer `MissSky` (`36` pixels), verified `100/100` exact on both adapters.
2. **`entry755_rwtex3d_volumetric_subbox_copy_raymarch_gpu_e2e`:**
   - Populated two `16x16x16` `R16G16B16A16_FLOAT` 3D textures (`VOL_MAIN` and `VOL_PATCH`) via `RWTexture3D<float4>` compute shaders (`Dispatch(4, 4, 4)`).
   - Patched an interior `8x8x8` box across Z-slices (`src_offset = [2, 2, 2]` -> `dst_offset = [4, 4, 4]`, `extent = [8, 8, 8]`) via `CopyTextureToTextureRegion`, transitioned `VOL_MAIN` to `PIXEL_SHADER_RESOURCE`, and sampled 4 Z-slices (`z = 2, 6, 10, 14`), a 16-step front-to-back trilinear volumetric ray-march, and Z-boundary midpoints (`z = 3.5` and `z = 11.5`) in PS.
   - Verified all `1,024` Z-slice pixels, `256` ray-marched pixels, and `768` Z-seam trilinear midpoint pixels within FP16 tolerance on both adapters.
3. **`entry755_transient_slab_allocator_churn_stress_gpu_e2e`:**
   - Across 8 frames, created, uploaded, ran compute + graphics draws on, read back, and destroyed 22 transient resources per frame (`176` total: buffers from `256 B` to `512 KiB`, textures from `16x16` to `128x64` across `R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, and `R32G32B32A32_FLOAT`, plus a `PlacedResource` render target reusing a persistent device-local heap every frame).
   - Verified every pixel of all 8 frames (`8/8`) bit-exact, verified slab recycling occurred with bounded peak active slabs (RTX 4060 Ti: `peak_active_slabs=4`, `peak_recycled=(4, 16777216 B)`; Lavapipe: `peak_active_slabs=3`, `peak_recycled=(3, 12582912 B)`), and verified zero leaks after destroying the placed heap and retiring all pools.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry755_dxr_rwtex3d_and_slab_churn.rs`
- `docs/devlog/entries/0755_m14_rhi_dxr_rwtex3d_and_slab_churn.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry755_dxr_dispatch_rays_anyhit_cutout_sbt_gpu_e2e` | PASS (`100/100` exact: `56` front, `4` back, `4` cutout miss, `36` outer miss) | PASS (`100/100` exact: `56` front, `4` back, `4` cutout miss, `36` outer miss) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry755_rwtex3d_volumetric_subbox_copy_raymarch_gpu_e2e` | PASS (`1,024` Z-slices, `256` raymarch, `768` Z-seams) | PASS (`1,024` Z-slices, `256` raymarch, `768` Z-seams) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry755_transient_slab_allocator_churn_stress_gpu_e2e` | PASS (`8/8` frames, `176` transients, `peak_active_slabs=4`, `peak_recycled=(4, 16 MiB)`) | PASS (`8/8` frames, `176` transients, `peak_active_slabs=3`, `peak_recycled=(3, 12 MiB)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry755_dxr_rwtex3d_and_slab_churn -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry755_dxr_rwtex3d_and_slab_churn -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-755`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-755`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry755_dxr_rwtex3d_and_slab_churn -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry755_dxr_rwtex3d_and_slab_churn -- --nocapture --test-threads=1`: 3 passed, 0 failed.
