# Entry #518: SPIR-V Ray-Tracing, RayQuery, Mesh/Task, Geometry, and `GLSL.std.450` Validation, plus 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` rule groups:
- **Rule A (Ray-Tracing, RayQuery, Mesh/Task, and Geometry Instruction/Capability Hygiene):** validates operand counts, `OpTypePointer` / storage class constraints, `OpTypeAccelerationStructureKHR` / `OpTypeRayQueryKHR` pointee checks, scalar/vector argument and result types, and capability hygiene across `OpTraceRayKHR` (4445), `OpRayQueryInitializeKHR` (4473), `OpRayQueryTerminateKHR` (4474), `OpRayQueryConfirmIntersectionKHR` (4476), `OpRayQueryProceedKHR` (4477), `OpRayQueryGetIntersectionTypeKHR` (4479), `OpRayQueryGetIntersectionTKHR` (6018), `OpRayQueryGetIntersectionBarycentricsKHR` (6024), `OpEmitMeshTasksEXT` (5294), `OpSetMeshOutputsEXT` (5295), `OpEmitVertex` (218), and `OpEndPrimitive` (219).
- **Rule B (`OpExtInstImport` and `GLSL.std.450` `OpExtInst` Hygiene):** tracks all `OpExtInstImport` (11) IDs, verifies every `OpExtInst` (12) references a declared import set, and enforces exact arity and scalar/vector/matrix/struct type rules across all 57 requested `GLSL.std.450` core math intrinsics.

Also fixed a real DX12U HLSL lowering gap exposed by the new fuzz suite in `crates/al-shader/src/hlsl/dx12u_spirv.rs` by adding `radians`, `degrees`, `sinh`, `cosh`, and `tanh` to the unary `GLSL.std.450` math arm, giving `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` full parity with SM5.

Note on Khronos SPIR-V specification numbering:
- `OpRayQueryGetIntersectionTKHR` is opcode **6018** (4480 is `OpConvertUToAccelerationStructureKHR`).
- `OpRayQueryGetIntersectionBarycentricsKHR` is opcode **6024** (4485 is unrelated in `SPV_KHR_ray_query`).
- `StorageClass::TaskPayloadWorkgroupEXT` is **5402** (matching `dxil.rs` and `SPV_EXT_mesh_shader`).

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Added constants:** `SC_RAY_PAYLOAD_KHR` (5338), `SC_INCOMING_RAY_PAYLOAD_KHR` (5342), `SC_TASK_PAYLOAD_WORKGROUP_EXT` (5402), and the full set of `GLSL_STD_450_*` opcodes used by Rule B.
- **Rule A:**
  - `OpTraceRayKHR` (4445): enforces 11 operands, `OpTypeAccelerationStructureKHR` for `Accel`, scalar 32-bit int for `RayFlags`/`CullMask`/`SBTOffset`/`SBTStride`/`MissIndex`, `vec3<f32>` for `RayOrigin`/`RayDirection`, scalar `f32` for `Tmin`/`Tmax`, and `OpTypePointer` in `RayPayloadKHR` (5338) or `IncomingRayPayloadKHR` (5342) for `Payload`.
  - `OpRayQuery*KHR` (4473, 4474, 4476, 4477, 4479, 6018, 6024): enforces exact operand counts (8, 1, 1, 3, 4, 4, 4), `OpTypePointer` to `OpTypeRayQueryKHR` as the ray-query operand, `OpTypeAccelerationStructureKHR` and scalar/vector args on `InitializeKHR`, scalar `bool` result on `ProceedKHR`, and exact `Intersection` (scalar 32-bit int) plus result types (`i32`/`u32`, `f32`, `vec2<f32>`) on the three intersection query ops.
  - `OpEmitMeshTasksEXT` (5294) and `OpSetMeshOutputsEXT` (5295): enforces `MeshShadingEXT` capability (via existing post-loop check), 3 or 4 operands for `EmitMeshTasksEXT` and 2 for `SetMeshOutputsEXT`, scalar 32-bit integer counts, and `TaskPayloadWorkgroupEXT` (5402) pointer storage class on optional `EmitMeshTasksEXT` payload.
  - `OpEmitVertex` (218) and `OpEndPrimitive` (219): enforces 0 operands alongside the `Geometry` capability check.
  - Tracks operands for all Rule A ops in `in_function` SSA use tracking.
- **Rule B:**
  - Validates `OpExtInstImport` (11) has at least 2 operands and records every imported set ID.
  - Validates `OpExtInst` (12) has at least 4 operands and its `Set` operand refers to a declared `OpExtInstImport`.
  - When `Set` is `"GLSL.std.450"`, validates exact arity and type rules for: `Round`, `RoundEven`, `Trunc`, `FAbs`, `SAbs`, `FSign`, `SSign`, `Floor`, `Ceil`, `Fract`, `Radians`, `Degrees`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Tanh`, `Pow`, `Exp`, `Log`, `Exp2`, `Log2`, `Sqrt`, `InverseSqrt`, `Determinant`, `MatrixInverse`, `FMin`, `UMin`, `SMin`, `FMax`, `UMax`, `SMax`, `FClamp`, `UClamp`, `SClamp`, `FMix`, `Step`, `SmoothStep`, `Fma`, `Length`, `Distance`, `Cross`, `Normalize`, `Reflect`, `Refract`, `FindILsb`, `FindSMsb`, `FindUMsb`, `Ldexp`, `PackHalf2x16`, `UnpackHalf2x16`, `ModfStruct`, and `FrexpStruct`.
- Updated the existing `validate_spirv_enforces_ray_query_capability_extension_and_structure` unit test to emit properly typed `OpRayQuery*KHR` operands and variables.

### 2. DX12U HLSL Lowering Fix (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)
- Added `GLSL_RADIANS` (11), `GLSL_DEGREES` (12), `GLSL_SINH` (19), `GLSL_COSH` (20), and `GLSL_TANH` (21) to the unary `GLSL.std.450` math arm so modern HLSL stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`) support these intrinsics directly instead of failing with `error X3004`.

### 3. Existing Test Spec Alignment (`crates/al-shader/tests/entry492_validator_caps_viewport_rtarray_bary_fuzz.rs`)
- Updated `build_rt` in `entry492_validate_spirv_capability_hygiene_pos_and_neg` to load the acceleration structure, pass `vec3<f32>` ray origin/direction constants, and declare a `RayPayloadKHR` variable pointer for `OpTraceRayKHR`.

### 4. Tests and Fuzzing (`crates/al-shader/tests/entry518_validator_rt_mesh_glsl_extinst_fuzz.rs`)
- `entry518_validator_trace_ray_and_ray_query_pos_and_neg`: positive checks for `OpTraceRayKHR` (`RayPayloadKHR` and `IncomingRayPayloadKHR`) and all 7 Rule A `OpRayQuery*KHR` opcodes, plus 28 negative checks covering missing capabilities, wrong arities, bad acceleration structure/ray-query pointers, wrong storage classes, and bad scalar/vector arg/result types.
- `entry518_validator_mesh_task_and_geometry_pos_and_neg`: positive checks for 3-arg and 4-arg `OpEmitMeshTasksEXT`, `OpSetMeshOutputsEXT`, `OpEmitVertex`, and `OpEndPrimitive`, plus 7 negative checks covering missing capabilities, non-integer counts, bad task payload storage class, and non-zero geometry op arity.
- `entry518_validator_glsl_extinst_pos_and_neg`: positive coverage for all 57 Rule B `GLSL.std.450` opcodes plus non-GLSL `OpExtInstImport` pass-through, and 28 negative checks covering undeclared/missing `OpExtInstImport`, short `OpExtInst`, wrong arities, int/float domain mismatches, wrong `Cross` width, wrong `PackHalf2x16`/`UnpackHalf2x16` types, non-square/non-matrix `Determinant`/`MatrixInverse`, wrong `Length`/`Distance`/`Refract`/`Ldexp` types, and malformed `ModfStruct`/`FrexpStruct` result structs.
- `entry518_sm5_dx12u_rt_mesh_geo_glsl_parity`: compiles HLSL across `cs_5_0`, `cs_6_6`, `gs_5_0`, `cs_6_5` (`RayQuery`), `lib_6_5` (`TraceRay`), `ms_6_5`, and `as_6_5` verifying pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotency.
- `entry518_binary_dxil_glsl_math_parity`: synthetic LLVM 3.7 binary DXIL `cs_6_0` exercising `fAbs`, `cos`, `sin`, `sqrt`, `fma`, and `firstbitLo` with pre-opt/post-opt validation and double-opt idempotency.
- `entry518_deterministic_fuzz_2640_cases`: 2,640 deterministic multi-stage cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) combining core `GLSL.std.450` math intrinsics, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Findings
- Found and fixed a DX12U HLSL frontend gap in `dx12u_spirv.rs` where `radians`, `degrees`, `sinh`, `cosh`, and `tanh` were missing from the unary `GLSL.std.450` math match arm.
- All other SM5, DX12U, binary DXIL, and `spv_opt` lowering paths passed Rules A and B cleanly with zero lowering or optimizer bugs.
- Updated `validate_spirv_enforces_ray_query_capability_extension_and_structure` (`spirv.rs`) and `build_rt` (`entry492`) to pass spec-valid typed operands instead of dummy placeholders.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings, 30.10s).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet`: 565 passed across 50 targets through `entry488`, 43 passed across 8 targets for `entry492`..`entry515`, and 6 passed across `entry518_validator_rt_mesh_glsl_extinst_fuzz` (11.85s, including all 2,640 fuzz cases) = 614 passed, 0 failed across 59 `al-shader` targets.
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed (0.00s).
- Combined total: 615 passed, 0 failed across 60 targets.
