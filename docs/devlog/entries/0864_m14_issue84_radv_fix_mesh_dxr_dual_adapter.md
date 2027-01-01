# Entry #864: Issue #84 AMD RADV Root-Cause Fixes + M14 Dual-Adapter Live Mesh Shader & Inline RayQuery E2E

**Date:** 2027-01-01
**Branch:** `entry864-m14-issue84-radv-fix-mesh-dxr-dual-adapter`
**Milestone:** M14 (Graphics / RHI, fixes GitHub issue #84 hardware regressions)

## Summary

### Part A: Root-Cause Fixes for AMD RADV (`RX 6600 NAVI23`, Mesa 26.3.2) Failures on Issue #84

1. **SIGSEGV in `D3d12VkExecutor::readback_buffer_slice_nowait` across `rt_pipeline_lavapipe_e2e` (`crates/al-rhi/src/d3d12_vk_exec/rt.rs`):**
   - **Root Cause:** In `record_build_raytracing_as_ex` (`D3d12ExecRtAsInputs::TopLevelInstances`), the TLAS instance buffer (`instance_buf_id`) is a small host-visible buffer suballocated from the same persistently mapped host-visible slab (`VkDeviceMemory`) as sibling upload/readback buffers (such as the RT output buffer `res_id=7`). The old code ignored `b.mapped_addr` and called raw `vkMapMemory` + `vkUnmapMemory` directly on the shared slab's `VkDeviceMemory`, violating `VUID-vkMapMemory-memory-00678`. On Linux AMD RADV (`amdgpu` GEM), `vkUnmapMemory` unmapped the entire shared slab's virtual pages from the process address space, so the subsequent `ptr::copy_nonoverlapping` through `res_id=7`'s stale `buf.mapped_addr` immediately raised SIGSEGV. In addition, `record_trace_rays_inner`'s post-dispatch memory barrier omitted `VK_PIPELINE_STAGE_HOST_BIT` and `VK_ACCESS_HOST_READ_BIT`, leaving direct CPU host readbacks of RT output storage buffers without an explicit GPU-to-host visibility barrier on discrete GPUs.
   - **Fix:** Replaced raw `vkMapMemory`/`vkUnmapMemory` in `TopLevelInstances` with `self.readback_buffer_slice_nowait(...)`, which reads directly from `mapped_addr` for persistently mapped slab/heap/committed buffers and never unmaps shared slab memory. Added `VK_PIPELINE_STAGE_HOST_BIT` and `VK_ACCESS_HOST_READ_BIT` to the post-`TraceRays` memory barrier in `record_trace_rays_inner`.

2. **`sm5_dxbc_tessellation_end_to_end_on_lavapipe` Returning `[0, 0, 0, 255]` (`sum=0`) on Discrete Hardware (`crates/al-shader/src/sm5_spirv.rs` & `crates/al-rhi/tests/tessellation_vrs_lavapipe_e2e.rs`):**
   - **Root Cause (reproduced on both RTX 4060 Ti and RADV):**
     1. In `build_sm5_hs_tri_level2()` (`tessellation_vrs_lavapipe_e2e.rs`), the hand-encoded `hs_fork_phase` `dcl_output_siv` instructions used `D3D_NAME` (`d3dcommon.h`) tokens `13, 13, 13, 14` instead of `D3D10_SB_NAME` (`d3d11tokenizedprogramformat.hpp`) triangle tessellation factor tokens `17, 18, 19, 20` (`finalTriUeq0EdgeTessFactor`, `finalTriVeq0EdgeTessFactor`, `finalTriWeq0EdgeTessFactor`, `finalTriInsideTessFactor`). Because `13` and `14` map to quad outer edges `[2]` and `[3]` in `D3D10_SB_NAME`, `TessLevelOuter[0]`, `TessLevelOuter[1]`, and `TessLevelInner[0]` were never written (`0.0`), causing strict hardware tessellators (both NVIDIA RTX 4060 Ti and AMD RADV) to discard the entire patch.
     2. In `crates/al-shader/src/sm5_spirv.rs` (`lower_hs_phases`), the Hull Shader `OpControlBarrier` before fork/join phases emitted `SEMANTICS_ACQUIRE_RELEASE_WORKGROUP` (`0x0108`), which violates `VUID-StandaloneSpirv-OpControlBarrier-04650` (`WorkgroupMemory` is invalid in `TessellationControl`).
   - **Fix:** Updated `lower_hs_phases` in `sm5_spirv.rs` to emit GLSL450-valid `OpControlBarrier(Workgroup, Invocation, 0)` (matching `dxil.rs` and passing Khronos `spirv-val --target-env vulkan1.2`), and updated `build_sm5_hs_tri_level2()` to emit spec-accurate `D3D10_SB_NAME` triangle tessellation factor tokens `17..=20`.

### Part B: M14 Dual-Adapter Live GPU E2E (`crates/al-rhi/tests/entry864_mesh_dxr_radv_hardening_dual_adapter.rs`)

Added four live dual-adapter GPU E2E tests (gracefully skipping on headless CI runners without a Vulkan ICD or required feature):

1. `entry864_radv_readback_buffer_slice_nowait_slab_placed_device_local_regression`: verifies `readback_buffer_slice_nowait` and `readback_buffer_slice_wait` across sibling slab-allocated host-visible buffers (before and after `BuildRaytracingAs(TopLevelInstances)`), placed-heap host-visible buffers, dedicated large (`5 MiB`) host-visible buffers, and device-local buffers (staging copy readback) with zero-leak teardown.
2. `entry864_sm5_tessellation_spirv_validation_and_live_parity`: compiles SM5 VS + HS + DS + PS, validates all four SPIR-V modules with both internal `validate_spirv` and Khronos `spirv-val.exe`, verifies the HS `OpControlBarrier` semantics (`0`), and validates live GPU barycentric centroid/corner parity (`[82, 87, 85, 255]`) with zero-leak teardown.
3. `entry864_mesh_shader_task_amplification_dual_adapter`: compiles pure-Rust HLSL Amplification (`as_6_5` -> `TaskEXT`) + Mesh (`ms_6_5` -> `MeshEXT`) + Pixel (`ps_5_0`) shaders through `compile_hlsl_to_spirv` + `spv_opt`, executes `DispatchMesh` into a `64x64` `R8G8B8A8_UNORM` target, and verifies exact `4096/4096` pixel parity vs CPU reference plus zero-leak teardown.
4. `entry864_rayquery_inline_blas_tlas_barycentric_dual_adapter`: compiles pure-Rust HLSL `cs_5_1` `RayQuery<RAY_FLAG_FORCE_OPAQUE>` tracing an `8x8` grid (64 rays) against a live 2-triangle BLAS + 2-instance TLAS (`custom_id=11` at `z=1.5`, `custom_id=22` at `z=3.0`), verifying exact hit/miss (`20` hits, `44` misses), `t`, barycentrics, instance ID, and primitive index across all `64/64` rays plus zero-leak teardown.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/rt.rs`
- `crates/al-shader/src/sm5_spirv.rs`
- `crates/al-rhi/tests/tessellation_vrs_lavapipe_e2e.rs`
- `crates/al-rhi/tests/entry864_mesh_dxr_radv_hardening_dual_adapter.rs`
- `docs/devlog/entries/0864_m14_issue84_radv_fix_mesh_dxr_dual_adapter.md`

## Dual-Adapter Results

| Test Suite | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) |
| :--- | :--- | :--- |
| `entry864_mesh_dxr_radv_hardening_dual_adapter` | 4/4 PASS (`0.80s`, `spirv-val` clean, `4096/4096` mesh px, `64/64` RayQuery, centroid `[82, 87, 85, 255]`, zero-leak) | 4/4 PASS (`1.88s`, `4096/4096` mesh px, `64/64` RayQuery, centroid `[82, 87, 85, 255]`, zero-leak) |
| `rt_pipeline_lavapipe_e2e` | 3/3 PASS (`2.02s`) | 3/3 PASS (`3.42s`) |
| `tessellation_vrs_lavapipe_e2e` | 4/4 PASS (`2.12s`, including `sm5_dxbc_tessellation_end_to_end_on_lavapipe`) | 4/4 PASS (`1.54s`) |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi -p al-shader --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry864_mesh_dxr_radv_hardening_dual_adapter --test rt_pipeline_lavapipe_e2e --test tessellation_vrs_lavapipe_e2e -j 3 -- --nocapture`: 11 passed, 0 failed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi -p al-shader --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry864_mesh_dxr_radv_hardening_dual_adapter --test rt_pipeline_lavapipe_e2e --test tessellation_vrs_lavapipe_e2e -j 3 -- --nocapture`: 11 passed, 0 failed.
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check`: passed.
