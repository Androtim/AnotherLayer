# Entry #492: SPIR-V Capability Hygiene, System-Value BuiltIns (`ViewportArrayIndex`, `RenderTargetArrayIndex`, `SampleIndex`, `IsFrontFace`, `Barycentrics`), and 2,640-Case Fuzz Verification

## Summary

Hardened `validate_spirv` capability checks, closed system-value BuiltIn lowering gaps across SM5 and binary DXIL (while confirming DX12U `ms_6_5` per-primitive lowering), and added integration parity tests plus 2,640 deterministic multi-stage fuzz cases.

## What Changed

### 1. SPIR-V Validator Capability Hygiene (`crates/al-shader/src/spirv.rs`)
- Added missing `GroupNonUniform` opcode constants and tracking:
  - Ballot capability (`GroupNonUniformBallot`, 64): `OpGroupNonUniformBroadcast` (337), `OpGroupNonUniformInverseBallot` (340), `OpGroupNonUniformBallotBitExtract` (341), `OpGroupNonUniformBallotFindLSB` (343), and `OpGroupNonUniformBallotFindMSB` (344), along with operand-count, result-ID, and defined-operand checks.
  - Shuffle capability (`GroupNonUniformShuffle`, 65): `OpGroupNonUniformShuffleXor` (346), `OpGroupNonUniformShuffleUp` (347), and `OpGroupNonUniformShuffleDown` (348), along with operand-count (`>= 5`), result-ID, and defined-operand checks.
  - Existing checks for `Int64` (11), `Float64` (10), `RayTracingKHR` (4479) on `OpTraceRayKHR`, `MeshShadingEXT` (5283) on `OpEmitMeshTasksEXT`/`OpSetMeshOutputsEXT`, and `GroupNonUniformQuad` (68) remain enforced.
- Updated `OpTypeFloat 16` capability validation to accept `Float16` (9), `StorageBuffer16BitAccess` (4433), or `UniformAndStorageBuffer16BitAccess` (4434), while still rejecting 16-bit float constants (`OpConstant` / `OpSpecConstant`) when `Float16` (9) is missing.
- Named `CAP_MULTI_VIEWPORT` (57), `CAP_SHADER_LAYER` (69), `CAP_SHADER_VIEWPORT_INDEX` (70), `CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT` (5254), `BUILTIN_LAYER` (9), and `BUILTIN_VIEWPORT_INDEX` (10).
- Extended `BuiltIn Layer` and `BuiltIn ViewportIndex` validation to:
  - Inspect `OpMemberDecorate` in addition to `OpDecorate`.
  - Verify `Input` or `Output` storage class.
  - Verify 32-bit integer type (or array of 32-bit integers in `MeshEXT`).

### 2. SM5 System-Value Hardening (`crates/al-shader/src/sm5_spirv.rs`)
- Input signature scan now also classifies `SV_RenderTargetArrayIndex` (`system_value_type == 4`) and `SV_ViewportArrayIndex` (`system_value_type == 5`) for Fragment shaders even if only marked in the signature chunk.
- Output signature scan now also classifies `SV_RenderTargetArrayIndex` and `SV_ViewportArrayIndex` for Vertex, Geometry, and Domain shaders.
- Guarded Fragment `SV_Barycentrics` input classification to Fragment stage and also handled `sv == 23` in `DclInputPs`.
- Confirmed `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, `SV_SampleIndex` (`SampleRateShading`), `SV_IsFrontFace`, and `SV_Barycentrics` (`FragmentBarycentricKHR` + `SPV_KHR_fragment_shader_barycentric`) emit required capabilities and are added to `OpEntryPoint` interface lists.

### 3. Binary DXIL System-Value Parity (`crates/al-shader/src/dxil.rs`)
- Added full `SV_RenderTargetArrayIndex` (`BuiltIn Layer`) and `SV_ViewportArrayIndex` (`BuiltIn ViewportIndex`) lowering across:
  - Pixel shader inputs (`Input i32`, `Flat`, `Geometry` / `MultiViewport`).
  - Vertex and Domain shader outputs (`Output i32`, `ShaderLayer` / `ShaderViewportIndex`, `ShaderViewportIndexLayerEXT`, `SPV_EXT_shader_viewport_index_layer`).
  - Geometry shader outputs (`Output i32`, `Geometry` / `MultiViewport`), routed through shadow keys `u32::MAX - 1` and `u32::MAX - 2` so `EmitVertex` flushes them identically to `SV_Position` and generic outputs.
  - Mesh shader per-primitive outputs (`Output i32[max_prims]`, `PerPrimitiveEXT`, `ShaderLayer` / `ShaderViewportIndex`).
  - Excluded per-primitive `Layer` and `ViewportIndex` from `prim_collides` location collision checks.
- Confirmed `SV_SampleIndex`, `SV_IsFrontFace`, and `SV_Barycentrics` emit required capabilities/extensions and `OpEntryPoint` interfaces.

### 4. Tests & Fuzzing (`crates/al-shader/tests/entry492_validator_caps_viewport_rtarray_bary_fuzz.rs`)
- `entry492_validate_spirv_capability_hygiene_pos_and_neg`: positive and negative checks for `Int64`, `Float64`, `Float16` (including storage-only `StorageBuffer16BitAccess` and `UniformAndStorageBuffer16BitAccess` plus missing `Float16` for f16 constants), `RayTracingKHR`, `MeshShadingEXT`, `GroupNonUniformBallot` (including Broadcast/InverseBallot/BitExtract/FindLSB/FindMSB), `GroupNonUniformShuffle` (including Xor/Up/Down), and `GroupNonUniformQuad`.
- `entry492_validate_spirv_layer_viewport_index_hygiene`: positive and negative checks for `BuiltIn Layer` and `BuiltIn ViewportIndex` (direct and `OpMemberDecorate`, type, and storage class).
- `entry492_sm5_sysvals_viewport_rtarray_sample_front_bary`: SM5 `vs_5_0`, `gs_5_0`, and `ps_5_0` parity checks.
- `entry492_dx12u_mesh_perprim_viewport_rtarray_parity`: DX12U `ms_6_5` per-primitive `Layer` + `ViewportIndex` checks.
- `entry492_binary_dxil_vs_gs_ms_ps_sysvals_parity`: synthetic binary DXIL containers for `vs_6_0`, `gs_6_0`, `ms_6_5`, and `ps_6_0`.
- `entry492_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification
- Full `al-shader` suite (`cargo test -p al-shader --quiet`): 565 passed, 0 failed (before final test-only lint cleanup; `entry492_validator_caps_viewport_rtarray_bary_fuzz` re-run after cleanup).
- `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed.
- `cargo fmt -p al-shader -- --check`: passed.
- `cargo clippy -p al-shader --tests -- -D warnings` on Windows `rustc 1.98.1-x86_64-pc-windows-gnu`: passed.
- `cargo clippy -p al-shader --tests -- -D warnings` on WSL `rustc 1.100.1`: passed.
- `entry492_validator_caps_viewport_rtarray_bary_fuzz`: 6 passed, 0 failed (including all 2,640 deterministic fuzz cases).
