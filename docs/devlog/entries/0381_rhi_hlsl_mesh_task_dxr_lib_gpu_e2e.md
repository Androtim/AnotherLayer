# Entry 0381: Live RTX 4060 Ti and WSL Lavapipe GPU E2E Verification for HLSL Mesh, Amplification, and DXR Libraries

Date: 2026-12-20
Branch: `entry381-rhi-hlsl-mesh-task-dxr-lib-gpu-e2e` (base `325d924`)
Scope: `crates/al-rhi/**`, `docs/devlog/entries/0381_rhi_hlsl_mesh_task_dxr_lib_gpu_e2e.md` (zero edits to `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, or `Cargo.lock`)

## Summary

Verified Entry #380's pure-Rust DX12 Ultimate HLSL -> SPIR-V 1.5 compiler (`ms_6_5`, `as_6_5`, `lib_6_5`) live on an NVIDIA GeForce RTX 4060 Ti and on WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`).

Fixed one real `al-rhi` blocker uncovered immediately on hardware: graphics/mesh/task and ray-tracing pipeline creation previously hardcoded `p_name = "main"`, which failed on direct HLSL -> SPIR-V 1.5 shaders that keep their original HLSL entrypoint names (`MS_Main`, `AS_Main`, `RayGenMain`, `ClosestHitMain`, `MissMain`, `AnyHitMain`). Added `extract_spirv_entry_point_name` in `al-rhi` so every stage binds the exact `OpEntryPoint` string emitted in its SPIR-V module.

With that fix in place, all 5 new `entry381_` tests and all 27 existing mesh/RT/Entry #379 regression tests passed on the RTX 4060 Ti (32/32 passed).

## What Changed in `al-rhi`

- [descriptors.rs](../../../crates/al-rhi/src/d3d12_vk_exec/descriptors.rs): added `extract_spirv_entry_point_name(spirv, expected_exec_model)` to read the null-terminated `OpEntryPoint` (opcode 15) name matching a stage execution model, falling back to the first `OpEntryPoint` and finally `"main"`.
- [pipelines.rs](../../../crates/al-rhi/src/d3d12_vk_exec/pipelines.rs): resolved per-stage `CString` entrypoint names for VS, HS, DS, GS, PS, Task (`5364`), and Mesh (`5365`) stages and kept them alive across `vkCreateGraphicsPipelines`.
- [rt.rs](../../../crates/al-rhi/src/d3d12_vk_exec/rt.rs): added `rt_stage_to_spv_exec_model` and resolved per-stage `CString` entrypoint names for every `VK_KHR_ray_tracing_pipeline` shader stage, keeping them alive across `vkCreateRayTracingPipelinesKHR`.
- [entry381_hlsl_mesh_task_dxr_lib_gpu_e2e.rs](../../../crates/al-rhi/tests/entry381_hlsl_mesh_task_dxr_lib_gpu_e2e.rs): added 5 live GPU E2E tests covering:
  1. `entry381_hlsl_mesh_shader_standalone_rgba8`: `ms_6_5` (`MS_Main`) + `ps_5_0` (`PS_Main`) with `cbuffer b0` tint, vertex `COLOR0`, and per-primitive `SV_CullPrimitive`.
  2. `entry381_hlsl_amplification_to_mesh_payload_rgba8`: `as_6_5` (`AS_Main`) with `cbuffer b0` (shifted by `AS_SPIRV_BINDING_OFFSET`) dispatching `TaskPayload` to `ms_6_5` (`MS_FromTask`) -> `ps_5_0` (`PS_Pass`) with payload-driven quad bounds and colors.
  3. `entry381_hlsl_dxr_lib_trace_ray_storage_image`: `lib_6_5` (`RayGenMain`, `ClosestHitMain`, `MissMain`) tracing rays against a live 1-triangle BLAS + TLAS into `RWTexture2D<float4>` (`DXGI_FORMAT_R32G32B32A32_FLOAT`) and checking exact barycentrics, hit distance `t`, and miss color.
  4. `entry381_hlsl_dxr_lib_anyhit_ignore_and_accept`: `lib_6_5` (`RayGenAnyHit`, `AnyHitMain`, `ClosestHitAnyHit`, `MissAnyHit`) over two overlapping non-opaque triangles, exercising `IgnoreHit()` fall-through to primitive 1, `AcceptHitAndEndSearch()` on primitive 0, and miss rays.
  5. `entry381_hlsl_dxr_intersection_stage_reports_unsupported_cleanly`: verifies Entry #380 cleanly rejects `[shader("intersection")]` with an explicit diagnostic instead of panicking or emitting invalid SPIR-V.

## Live Bugs and Findings

### 1. Fixed in `al-rhi`: hardcoded `"main"` entrypoint name
Before fixing `descriptors.rs`, `pipelines.rs`, and `rt.rs`, RTX 4060 Ti returned:
- Mesh standalone (`pso=38104`): `vkCreateGraphicsPipelines failed (res=-13, pso=38104, rts=[37], ds=0, cull=1, inputs=[], attrs=0, binds=0)`
- Amplification + Mesh (`pso=38114`): `vkCreateGraphicsPipelines failed (res=-13, pso=38114, rts=[37], ds=0, cull=1, inputs=[], attrs=0, binds=0)`
- DXR `lib_6_5` basic and AnyHit: `vkCreateRayTracingPipelinesKHR failed: -3`

Reading `OpEntryPoint` directly in `al-rhi` resolved all four pipeline creations immediately.

### 2. Documented in `al-shader` (not edited here): Mesh -> SM5 PS `Location` mismatch when `SV_Position` precedes `COLOR0`
Reproducer:
```hlsl
// ms_6_5
struct VertOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
// ps_5_0
struct PSIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
float4 PS_Main(PSIn i) : SV_Target0 { return i.color; }
```
- `crates/al-shader/src/hlsl/dx12u_spirv.rs` (around line 1893) emits `SV_Position` as a `BuiltIn Position` block without advancing `next_vert_loc`, so `COLOR0` receives `OpDecorate %var Location 0`.
- `crates/al-shader/src/sm5_spirv.rs` (around line 4140) maps `ps_5_0` inputs by SM5 `ISGN` register index, so `SV_Position` occupies `v0` and `COLOR0` occupies `v1` (`OpDecorate %var Location 1`).
- Observed on RTX 4060 Ti: rasterized pixels read `[0, 0, 0, 255]` instead of `[255, 64, 0, 255]` (standalone) or `[0, 255, 0, 255]` / `[255, 0, 255, 255]` (AS+MS), while culled pixels stayed clear blue `[0, 0, 255, 255]`.
- Test workaround: declare `COLOR0` before `SV_Position` in `PSIn` so both stages agree on `Location 0`. Proper fix belongs in `al-shader` (align mesh output locations with semantic/register conventions used by SM5/DXIL pixel shaders).

### 3. Documented follow-up on WSL Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`)
- Both DXR `lib_6_5` tests (`dxr_lib_basic`, `dxr_lib_anyhit`) and the `intersection` diagnostic passed identically on Lavapipe with exact readbacks.
- On Lavapipe, `mesh_standalone` rasterized the left quad (leaving `right=[0, 0, 255, 255]` culled) but read `left=[0, 0, 0, 0]` instead of `[255, 64, 0, 255]`.
- On Lavapipe, `as_ms_payload` rasterized both left and right quads at the expected bounds (leaving `mid=[0, 0, 0, 255]`) but read `left=[255, 0, 0, 0]` and `right=[255, 0, 0, 0]` instead of green/magenta.
- A follow-up Lavapipe SPIR-V inspection could not run in this session because WSL `/` (`/dev/sdd`) remounted read-only immediately after the test run (`Read-only file system (os error 30)` on `$HOME/.cache/al-wsl-rhi/debug/.cargo-build-lock`). Re-run once WSL is writable to isolate whether the `COLOR0` divergence is an `al-shader` `MeshEXT` output/layout detail or a Mesa `llvmpipe` LLVM 21.1.8 `VK_EXT_mesh_shader` lowering issue.

## Verification Results

### Static checks (Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-rhi`)
- `cargo fmt --check`: pass
- `cargo clippy -p al-rhi --tests -- -D warnings`: pass (0 errors, 0 clippy warnings)

### NVIDIA GeForce RTX 4060 Ti (`vendor=0x10de`, `mesh=true`, `task=true`, `rt_pipe=true`, handle `32`, align `32`, base `64`)
- `entry381_hlsl_mesh_task_dxr_lib_gpu_e2e`: **5 passed, 0 failed** (0.61s)
  - `mesh_standalone`: `left=[255, 64, 0, 255]`, `right=[0, 0, 255, 255]`
  - `as_ms_payload`: `left=[0, 255, 0, 255]`, `mid=[0, 0, 0, 255]`, `right=[255, 0, 255, 255]`
  - `dxr_lib_basic`: `hit(0,0)=[0.104166664, 0.104166664, 1.5, 1.0]`, `miss(7,7)=[0.1, 0.3, 0.9, 1.0]`
  - `dxr_lib_anyhit`: `accept(0)=[0.0, 1.0, 1.0, 1.0]`, `ignore(3)=[1.0, 0.5, 0.0, 1.0]`, `miss(7)=[0.2, 0.2, 0.8, 1.0]`
- `al-rhi --lib mesh::tests`: **6 passed, 0 failed** (4.37s)
- `al-rhi --lib rt::tests`: **9 passed, 0 failed** (4.61s)
- `entry337_sm66_mesh_rayquery_gpu_e2e`: **3 passed, 0 failed** (6.51s)
- `rt_pipeline_lavapipe_e2e`: **3 passed, 0 failed** (6.63s)
- `entry379_hlsl_rayquery_clipdist_earlyz_lod_gpu_e2e`: **6 passed, 0 failed** (0.77s)

### WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `task=true`, `rt_pipe=true`, handle `32`, align `16`, base `32`)
- `entry381_hlsl_mesh_task_dxr_lib_gpu_e2e`: **3 passed, 2 failed** (0.56s)
  - Passed: `dxr_lib_basic`, `dxr_lib_anyhit`, `dxr_intersection_stage_reports_unsupported_cleanly`
  - Failed (color readback divergence documented above): `mesh_standalone`, `as_ms_payload`
