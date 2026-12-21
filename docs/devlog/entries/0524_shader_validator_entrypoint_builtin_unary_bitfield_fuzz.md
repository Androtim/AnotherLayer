# Entry #524: SPIR-V EntryPoint/BuiltIn, Unary, Logical, Bitfield, and Derivative Validation, plus DX12U `isnan`/`isinf`/`isfinite` and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` rule groups:
- **Rule A (`OpEntryPoint` Interface and `BuiltIn` Type/Storage-Class Hygiene):** ensures every `OpEntryPoint` (15) interface ID is a declared module-scope `OpVariable` (never `StorageClass::Function` and never a non-variable ID) with no duplicate interface IDs in one `OpEntryPoint`, and validates pointee types and storage classes for `OpDecorate <id> BuiltIn <bi>` on `OpVariable` across core built-ins (`Position`, `FragCoord`, `FrontFacing`, `SampleId`, `FragDepth`, `NumWorkgroups`, `WorkgroupId`, `LocalInvocationId`, `GlobalInvocationId`, `LocalInvocationIndex`, `SubgroupSize`, `SubgroupLocalInvocationId`, `VertexIndex`, `InstanceIndex`, and `BaryCoordKHR`).
- **Rule B (Unary, Logical, Bitfield, and Derivative Opcode Type Hygiene):** validates operand counts, scalar/vector shapes, bit widths, and exact type matches for `OpSNegate` (126), `OpFNegate` (127), `OpAny` (154), `OpAll` (155), `OpIsNan` (156), `OpIsInf` (157), `OpLogicalEqual` (164), `OpLogicalNotEqual` (165), `OpLogicalOr` (166), `OpLogicalAnd` (167), `OpLogicalNot` (168), `OpNot` (200), `OpBitFieldInsert` (201), `OpBitFieldSExtract` (202), `OpBitFieldUExtract` (203), `OpBitReverse` (204), `OpBitCount` (205), `OpDPdx` (207), `OpDPdy` (208), `OpFwidth` (209), `OpDPdxFine` (210), `OpDPdyFine` (211), `OpFwidthFine` (212), `OpDPdxCoarse` (213), `OpDPdyCoarse` (214), and `OpFwidthCoarse` (215).

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Added constants:** `OP_S_NEGATE` (126), `OP_F_NEGATE` (127), `OP_ANY` (154), `OP_ALL` (155), `OP_IS_NAN` (156), `OP_IS_INF` (157), `OP_LOGICAL_EQUAL` (164), `OP_LOGICAL_NOT_EQUAL` (165), `OP_LOGICAL_OR` (166), `OP_LOGICAL_AND` (167), `OP_LOGICAL_NOT` (168), `OP_BIT_REVERSE` (204), `OP_BIT_COUNT` (205), `BUILTIN_FRAG_COORD` (15), `BUILTIN_NUM_WORKGROUPS` (24), `BUILTIN_WORKGROUP_ID` (26), `BUILTIN_LOCAL_INVOCATION_ID` (27), `BUILTIN_LOCAL_INVOCATION_INDEX` (29), `BUILTIN_VERTEX_INDEX` (42), and `BUILTIN_INSTANCE_INDEX` (43).
- **Rule A:**
  - Extended `pending_entry_point_checks` to reject duplicate interface IDs within a single `OpEntryPoint` and reject `StorageClass::Function` variables in addition to non-variable IDs.
  - Recorded all `OpDecorate <id> BuiltIn <bi>` pairs into `builtin_var_decos` and checked pointee types and storage classes for `Position` (`vec4<f32>`), `FragCoord` (`vec4<f32>`, `Input`), `FrontFacing` (scalar `bool`, `Input`), `SampleId` (scalar 32-bit int, `Input`), `FragDepth` (scalar `f32`, `Output`), `NumWorkgroups`/`WorkgroupId`/`LocalInvocationId`/`GlobalInvocationId` (3-component 32-bit int vector, `Input`), `LocalInvocationIndex`/`SubgroupSize`/`SubgroupLocalInvocationId`/`VertexIndex`/`InstanceIndex` (scalar 32-bit int, `Input`), and `BaryCoordKHR` (`vec3<f32>`, `Input`), while preserving existing capability/extension/execution-mode checks.
- **Rule B:**
  - Added `pending_unary_type_checks`, `pending_logical_binop_checks`, and local `struct BitfieldCheck` (replacing the tuple form of `pending_bitfield_checks` to satisfy `clippy::type_complexity`).
  - `OpSNegate`, `OpNot`, `OpBitReverse`, `OpBitCount`: exact arity 3; scalar/vector integer operand and result with matching bit width and component count.
  - `OpFNegate`: exact arity 3; exact matching scalar/vector float type.
  - `OpLogicalNot`: exact arity 3; exact matching scalar/vector bool type.
  - `OpLogicalEqual`, `OpLogicalNotEqual`, `OpLogicalOr`, `OpLogicalAnd`: exact arity 4; exact matching scalar/vector bool types.
  - `OpAny`, `OpAll`: exact arity 3; bool vector operand and scalar bool result.
  - `OpIsNan`, `OpIsInf`: exact arity 3; scalar/vector float operand and matching-width scalar/vector bool result.
  - `OpBitFieldInsert`, `OpBitFieldSExtract`, `OpBitFieldUExtract`: scalar/vector integer `Base` (and `Insert` for `OpBitFieldInsert`) matching result width and component count, plus scalar integer `Offset` and `Count`.
  - `OpDPdx`, `OpDPdy`, `OpFwidth`, `OpDPdxFine`, `OpDPdyFine`, `OpFwidthFine`, `OpDPdxCoarse`, `OpDPdyCoarse`, `OpFwidthCoarse`: exact arity 3; exact matching scalar/vector 32-bit float type.

### 2. DX12U Intrinsic Lowering Fix (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)
- Added `OP_IS_NAN` (156) and `OP_IS_INF` (157) constants and implemented `isnan`, `isinf`, and `isfinite` lowering for scalar/vector `float` and `double` inputs (returning matching-width `bool` / `boolN`), closing a gap exposed when compiling `ms_6_5`, `as_6_5`, and `lib_6_5` shaders.

### 3. Tests and Fuzzing (`crates/al-shader/tests/entry524_validator_entrypoint_builtin_unary_bitfield_fuzz.rs`)
- `entry524_validator_entrypoint_interface_pos_and_neg`: positive module-scope interface list plus negative checks for duplicate interface ID, `Function`-storage-class variable, and non-variable ID.
- `entry524_validator_builtin_types_and_storage_classes_pos_and_neg`: 17 positive and 21 negative checks spanning all 15 required core `BuiltIn` decorations.
- `entry524_validator_unary_int_float_logical_pos_and_neg`: positive and negative checks for `OpSNegate`, `OpNot`, `OpBitReverse`, `OpBitCount`, `OpFNegate`, `OpLogicalNot`, `OpLogicalEqual`, `OpLogicalNotEqual`, `OpLogicalOr`, and `OpLogicalAnd`.
- `entry524_validator_any_all_isnan_isinf_bitfield_deriv_pos_and_neg`: positive and negative checks for `OpAny`, `OpAll`, `OpIsNan`, `OpIsInf`, `OpBitFieldInsert`, `OpBitFieldSExtract`, `OpBitFieldUExtract`, and all 9 derivative opcodes (`OpDPdx*`/`OpDPdy*`/`OpFwidth*`).
- `entry524_sm5_and_dx12u_cross_stage_parity`: compiles HLSL across `cs_5_0`, `cs_6_6`, `ps_5_0`, `ps_6_6`, `vs_5_0`, `ms_6_5`, `as_6_5`, and `lib_6_5` exercising `countbits`, `reversebits`, `firstbithigh`, `ddx`, `ddy`, `fwidth`, `isnan`, `isinf`, `any`, `all`, and built-in inputs; verifies pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotency.
- `entry524_binary_dxil_bit_and_special_float_parity`: synthetic LLVM 3.7 binary DXIL `cs_6_0` exercising `dx.op.unaryBits.i32` (`bfrev`, `countbits`) and `dx.op.isSpecialFloat.f32` (`isnan`, `isinf`) with pre-opt/post-opt validation and double-opt idempotency.
- `entry524_deterministic_fuzz_2640_cases`: 2,640 deterministic multi-stage cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Findings
- All existing SM5, DX12U, binary DXIL, and `spv_opt` lowering paths passed Rules A and B with zero regressions (622/622 existing tests passed across 61 targets).
- `dx12u_spirv.rs` lacked `isnan`, `isinf`, and `isfinite` intrinsic lowering for `ms_6_5`/`as_6_5`/`lib_6_5`; adding those three intrinsics fixed compilation and validated cleanly under Rule B.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet`: 622 passed, 0 failed across 61 targets (before adding the new Entry #524 target).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry524_validator_entrypoint_builtin_unary_bitfield_fuzz --quiet`: 7 passed, 0 failed (11.35s, including all 2,640 fuzz cases).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed (0.00s).
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 code warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings, 8.98s).
- Combined total: 630 passed, 0 failed across 63 targets.
