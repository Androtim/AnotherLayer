# Entry 0384: Live RTX 4060 Ti and WSL Lavapipe GPU E2E for Indirect Mesh, Predication, Queries, and Cross-Queue Sync

Date: 2026-12-20
Branch: `entry384-rhi-indirect-mesh-async-queues-queries-lavapipe` (base `cc5decd`)
Scope: `crates/al-rhi/**`, `docs/devlog/entries/0384_rhi_indirect_mesh_predication_queries_multiqueue_e2e.md` (zero edits to `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, or `Cargo.lock`)

## Summary

Diagnosed and fixed Entry #381's WSL Lavapipe `MeshEXT` `COLOR0` readback divergence, tightened indirect mesh stride validation, and added live GPU end-to-end tests covering GPU-driven indirect `DispatchMesh` (with and without `CountBuffer`), `SetPredication` (both `OP_EQUAL_ZERO` and `OP_NOT_EQUAL_ZERO`, driven directly from resolved occlusion queries and applied to `DispatchMesh`), query heaps (`OCCLUSION`, `BINARY_OCCLUSION`, `PIPELINE_STATISTICS`, and monotonic `TIMESTAMP`), and 8-iteration cross-queue `Compute -> Direct -> Copy` timeline semaphore handoff.

All 29 tests passed on both the NVIDIA GeForce RTX 4060 Ti (with distinct queue families `gfx_qf=0`, `cmp_qf=2`) and WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8`, `mesa-vulkan-drivers 26.0.8-1ubuntu0.3`), including `entry381_hlsl_mesh_task_dxr_lib_gpu_e2e` moving from 3/5 to 5/5 on Lavapipe.

## Root Cause of Entry #381's WSL Lavapipe Mesh `COLOR0` Divergence

The divergence was a Mesa `llvmpipe` (`LLVM 21.1.8`, `mesa-vulkan-drivers 26.0.8-1ubuntu0.3`) `VK_EXT_mesh_shader` compiler bug triggered by the `Invariant` SPIR-V decoration (decoration `15`) on a `MeshEXT` shader's `BuiltIn Position` output.

Diagnostic matrix on WSL Lavapipe (all identical except for the single change listed):

- Original `ms_orig_opt` (with `OpDecorate %14 Invariant`, emitted by `crates/al-shader/src/hlsl/dx12u_spirv.rs:1880`): `left_px=[0, 0, 0, 0]` (expected `[255, 64, 0, 255]`).
- Without `spv_opt` (`ms_orig_unopt`): `left_px=[255, 0, 0, 0]` (still corrupted, non-deterministic across runs).
- Replacing `ps_5_0` with a minimal hand-built fragment shader reading `Location 0`: `left_px=[255, 0, 255, 0]` (still corrupted).
- Direct field writes (`verts[i].pos = ...`), no cbuffer, `numthreads(1, 1, 1)`, no `SV_CullPrimitive`: `left_px=[247, 0, 255, 0]` (still corrupted).
- Moving `Invariant` from `OpDecorate %pos_arr Invariant` to `OpMemberDecorate %per_vtx 0 Invariant`: `left_px=[0, 0, 255, 0]` (standalone), `[247, 0, 0, 0]` (no cbuffer), `[245, 0, 2, 0]` (`AS+MS`) (still corrupted).
- Stripping only `Invariant` (keeping `al-shader`'s SPIR-V and `ps_5_0` unchanged):
  - `3_orig_no_invariant`: `left_px=[255, 64, 0, 255]` (exact match with RTX 4060 Ti).
  - `10_direct_field_no_inv_hand_fs`: `left_px=[0, 255, 128, 255]` (exact match).
  - `11_color_first_no_inv_hand_fs`: `left_px=[0, 255, 128, 255]` (exact match).
  - `15_as_ms_no_inv`: `left_px=[0, 255, 0, 255]` (exact match with RTX 4060 Ti).

Because `crates/al-rhi` must not edit `crates/al-shader`, and real hardware drivers handle `Invariant` properly, `al-rhi` strips `OpDecorate`/`OpMemberDecorate` `Invariant` decorations from `MeshEXT` modules only on Mesa `llvmpipe` adapters (`vendor_id == 0x10005` or device name containing `"llvmpipe"`/`"lavapipe"`), using a zero-allocation fast path when no `Invariant` decoration is present.

## What Changed in `crates/al-rhi`

- [mesh.rs](../../../crates/al-rhi/src/d3d12_vk_exec/mesh.rs):
  - Added `is_llvmpipe_mesh_adapter` and zero-alloc-fast-path `strip_invariant_decorations`, applied in `create_mesh_modules` only for Mesa `llvmpipe`.
  - Fixed `record_draw_mesh_tasks_indirect` stride validation so non-zero strides smaller than 12 bytes return `ErrorKind::InvalidInput` instead of silently clamping to 12, matching `record_draw_mesh_tasks_indirect_count` and `indirect.rs::resolve_indirect_stride`.
  - Added unit test `strip_invariant_decorations_removes_only_invariant_for_llvmpipe` and an assertion for stride `8` in `record_draw_mesh_tasks_indirect`.
- [entry384_indirect_mesh_predication_queries_multiqueue_e2e.rs](../../../crates/al-rhi/tests/entry384_indirect_mesh_predication_queries_multiqueue_e2e.rs):
  - `entry384_indirect_dispatch_mesh_and_count_buffer_gpu_driven`: compute shader writes two `VkDrawMeshTasksIndirectCommandEXT` slots (offset 16, stride 16) and a count buffer entry (offset 8); verifies indirect `(2, 1, 1)` without count buffer, `count=0` skip, and `count=1` executing only slot 0 (`(1, 1, 1)`) while skipping slot 1 (`(3, 1, 1)`).
  - `entry384_queries_and_occlusion_driven_predication`: verifies exact `OCCLUSION` counts (`128` visible, `0` depth-rejected), `BINARY_OCCLUSION` (`128`, `0`), `PIPELINE_STATISTICS` (`IAVertices=6`, `IAPrimitives=2`, `VSInvocations=6`, `PSInvocations=128`), monotonic `TIMESTAMP` readback matching `resolved_queries`, and in-batch `SetPredication` (`OP_EQUAL_ZERO` and `OP_NOT_EQUAL_ZERO`) driven directly from the resolved occlusion buffer.
  - `entry384_cross_queue_compute_to_graphics_to_copy_sync`: 8 back-to-back iterations with changing seeds submitting `Compute` -> `Direct` -> `Copy` strictly via timeline semaphores (`sync_wait = false` until final `Copy`), verifying exact 4-band RGBA8 pixel readback with zero race and final fence value `24`.
  - `entry384_predicated_dispatch_mesh_gpu_driven`: verifies `OP_EQUAL_ZERO` and `OP_NOT_EQUAL_ZERO` predication directly wrapping `DispatchMesh` draws (with 1-LSB UNORM tolerance for `0.5 * 255`: `127` on RTX 4060 Ti, `128` on Lavapipe).

## Audit Notes (`d3d12_vk_exec`)

- `ExecuteIndirect` `DispatchMesh` (`indirect.rs`, `mesh.rs`, `submit.rs`): both `arg_buf_id` and `count_buf_id` are tracked in `need_buf_bar`, `queue_buffer_hazard_into_batch` (`DRAW_INDIRECT_BIT` / `INDIRECT_COMMAND_READ_BIT`), and secondary bundle hoisting. Both primary and secondary command buffer paths call `vkCmdDrawMeshTasksIndirectEXT` and `vkCmdDrawMeshTasksIndirectCountEXT`.
- `SetPredication` (`ffi.rs`, `memory.rs`, `submit.rs`, `vulkan.rs`): `VK_EXT_conditional_rendering` is enabled when exposed, all buffers receive `VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT`, hazard barriers include `CONDITIONAL_RENDERING_BIT_EXT` / `CONDITIONAL_RENDERING_READ_BIT_EXT`, and both primary and bundle draw paths wrap draws (including `DispatchMesh` and `DispatchMeshIndirect`) cleanly.
- Queries (`timestamps.rs`, `submit.rs`): `OCCLUSION`, `BINARY_OCCLUSION`, `PIPELINE_STATISTICS`, and `TIMESTAMP` pools reset cleanly outside render passes, defer begin/end across dynamic rendering boundaries, and emit inline `CONDITIONAL_RENDERING_READ_BIT_EXT` + `HOST_READ_BIT` barriers after `vkCmdCopyQueryPoolResults`.
- Multi-queue timeline sync (`submit.rs`): distinct queue families on RTX 4060 Ti (`gfx_qf=0`, `cmp_qf=2`) and shared-queue deferral on Lavapipe (`gfx_qf=0`, `cmp_qf=0`) both completed 8/8 iterations without races or deadlocks.

## Verification Results

### Static checks (Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-rhi`)
- `cargo fmt --check`: pass
- `cargo clippy -p al-rhi --tests -- -D warnings`: pass (0 errors, 0 warnings)

### NVIDIA GeForce RTX 4060 Ti (`vendor=0x10de`, `gfx_qf=0`, `cmp_qf=2`)
- `entry384_indirect_mesh_predication_queries_multiqueue_e2e`: **4 passed, 0 failed** (0.54s)
  - `pipeline_stats=[6, 2, 6, 0, 0, 2, 2, 128, 0, 0, 0]`
  - `timestamps: bits=64 freq=1000000000 elapsed=0.033056ms`
  - `occ=(128,0) bin=(128,0)`
  - `cross_queue Compute->Direct->Copy`: 8/8 exact, final fence `24`
- `entry381_hlsl_mesh_task_dxr_lib_gpu_e2e`: **5 passed, 0 failed** (0.71s)
- `entry379_hlsl_rayquery_clipdist_earlyz_lod_gpu_e2e`: **6 passed, 0 failed** (0.91s)
- `dualsrc_queries_depth_bounds_lavapipe_e2e`: **3 passed, 0 failed** (2.93s)
- `msaa_resolve_clear_uav_predication_lavapipe_e2e`: **3 passed, 0 failed** (2.72s)
- `multi_queue_timeline_lavapipe_e2e`: **1 passed, 0 failed** (2.21s)
- `al-rhi --lib mesh::tests`: **7 passed, 0 failed** (2.57s)

### WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `gfx_qf=0`, `cmp_qf=0`)
- `entry384_indirect_mesh_predication_queries_multiqueue_e2e`: **4 passed, 0 failed** (0.28s)
  - `pipeline_stats=[6, 2, 6, 0, 0, 2, 2, 128, 0, 0, 0]`
  - `timestamps: bits=64 freq=1000000000 elapsed=10.182681ms`
  - `occ=(128,0) bin=(128,0)`
  - `cross_queue Compute->Direct->Copy`: 8/8 exact, final fence `24`
- `entry381_hlsl_mesh_task_dxr_lib_gpu_e2e`: **5 passed, 0 failed** (0.54s, fixed from 3/5)
  - `mesh_standalone`: `left=[255, 64, 0, 255]`, `right=[0, 0, 255, 255]`
  - `as_ms_payload`: `left=[0, 255, 0, 255]`, `mid=[0, 0, 0, 255]`, `right=[255, 0, 255, 255]`
- `entry379_hlsl_rayquery_clipdist_earlyz_lod_gpu_e2e`: **6 passed, 0 failed** (0.27s)
- `dualsrc_queries_depth_bounds_lavapipe_e2e`: **3 passed, 0 failed** (0.07s)
- `msaa_resolve_clear_uav_predication_lavapipe_e2e`: **3 passed, 0 failed** (0.08s)
- `multi_queue_timeline_lavapipe_e2e`: **1 passed, 0 failed** (0.04s)
- `al-rhi --lib mesh::tests`: **7 passed, 0 failed** (0.07s)
