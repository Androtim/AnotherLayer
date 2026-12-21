# Entry #502: SPIR-V Vector/Matrix/ConstantComposite Validation, Non-Square Matrix and Math Intrinsic Hardening, and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` to enforce type and dimension rules for `OpTypeVector`, `OpTypeMatrix`, `OpConstantComposite`, and `OpMatrixTimesVector` / `OpVectorTimesMatrix` / `OpMatrixTimesMatrix`. The new `OpTypeMatrix` check exposed a real lowering bug in `crates/al-shader/src/hlsl/dx12u_spirv.rs` where integer/bool matrices (`int2x2`, `int2x3`, `int3x2`) emitted illegal non-float `OpTypeMatrix` instructions. Fixed that bug along with DX12U `fmod` / floating-point `%` (`OpFRem` instead of `OpFMod`), matrix-vector dimension checking and float promotion, and operand width promotion in `smoothstep`, `reflect`, and `refract`. Added positive/negative validator tests, SM5/DX12U/binary-DXIL parity tests, and 2,640 deterministic multi-stage fuzz cases.

## What Changed

### 1. SPIR-V Validator Vector, Matrix, ConstantComposite, and Matrix-Multiply Hygiene (`crates/al-shader/src/spirv.rs`)
- Added opcode and capability constants: `OP_VECTOR_TIMES_MATRIX` (144), `OP_MATRIX_TIMES_VECTOR` (145), `OP_MATRIX_TIMES_MATRIX` (146), and `CAP_VECTOR16` (7), with spec-audit assertions.
- Added result ID tracking for `OpSpecConstantTrue` (48), `OpSpecConstantFalse` (49), `OpSpecConstantComposite` (51), and `OpSpecConstantOp` (52).
- `OpTypeVector`: requires exactly 3 operands, a scalar component type (`OpTypeBool`, `OpTypeInt`, or `OpTypeFloat`), and width `2..=4` (or `8` / `16` when `OpCapability Vector16` is declared).
- `OpTypeMatrix`: requires exactly 3 operands, an `OpTypeVector` column type whose element type is `OpTypeFloat`, and column count `2..=4`.
- `OpConstantComposite`: requires at least 2 operands, a composite result type (vector, matrix, struct, or array), exact constituent count (for vectors, matrices, structs, and arrays with known constant lengths), and exact element/member type matches (rejecting sub-vectors inside vector `OpConstantComposite`).
- `OpMatrixTimesVector`, `OpVectorTimesMatrix`, `OpMatrixTimesMatrix`: require exactly 4 operands, compatible floating-point matrix/vector operand types, matching scalar float precision, matching inner dimensions, and matching result dimensions.

### 2. DX12U Lowering Fixes (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)
- **Non-float matrix representation**: `spv_type_layout` now lowers non-float matrices (integer and bool matrices such as `int2x2`, `int2x3`, `int3x2`) to `OpTypeArray` of column vectors (stride 16 in `Uniform` and `Storage` layouts) instead of illegal `OpTypeMatrix`. Guarded `MatrixStride`, `RowMajor`, and `ColMajor` member decorations so they apply only to floating-point matrix members.
- **Matrix multiply hardening**: `emit_binary` for `BinaryOp::Mul` now validates `vn == cols` for `Mat * Vec` and `vn == rows` for `Vec * Mat` (returning `X3017` on mismatch), promotes operand scalar types with `common_scalar` (and to `float` when non-float) before emitting `OpMatrixTimesVector` / `OpVectorTimesMatrix` / `OpMatrixTimesMatrix`, and lowers integer/bool `Mat * Scalar` and `Scalar * Mat` componentwise via `OpIMul` / `OpLogicalAnd`.
- **`fmod` and floating-point `%` (`OpFRem`)**: added `OP_F_REM` (140), switched floating-point `BinaryOp::Rem` from `OP_F_MOD` (141, GLSL `mod`) to `OP_F_REM` (140, matching HLSL `%` / `fmod`, SM5 `intrinsics.rs`, and binary DXIL `dxil.rs`), and implemented the missing `"fmod"` intrinsic for scalars, vectors, and matrices (preserving `double` when either operand is `double`).
- **Math intrinsic vector width promotion**: `smoothstep` now widens across all three operands (`a`, `b`, `x`), and `reflect` / `refract` widen across both `i` and `nrm`, matching SM5 `intrinsics.rs`.

### 3. Tests and Fuzzing (`crates/al-shader/tests/entry502_validator_matrix_const_math_intrinsics_fuzz.rs`)
- `entry502_validator_op_type_vector_pos_and_neg`: positive checks for `bool`/`int`/`float` `vec2..=vec4` and width `8`/`16` with `Vector16`, plus negative checks for non-scalar components, invalid widths, missing `Vector16`, and bad operand counts.
- `entry502_validator_op_type_matrix_pos_and_neg`: positive checks for all 6 non-square float matrices (`2x3`, `3x2`, `3x4`, `4x3`, `2x4`, `4x2`) plus `f16` `2x3`, plus negative checks for non-vector/int/bool columns, column counts `1`/`5`, and bad operand counts.
- `entry502_validator_op_constant_composite_pos_and_neg`: positive checks for vector, matrix, struct, and array `OpConstantComposite`, plus 10 negative checks covering non-composite result types, count mismatches, sub-vectors inside vector constants, and element/member type mismatches.
- `entry502_validator_matrix_times_ops_pos_and_neg`: positive non-square `M*v`, `v*M`, and `M*M` checks plus 10 negative checks covering inner dimension, result dimension, scalar precision, operand kind, and operand count mismatches.
- `entry502_sm5_and_dx12u_nonsquare_mul_and_math_intrinsics_parity`: tests all 6 non-square matrix dimensions plus `int2x3`/`int2x2`, `mul()`, `transpose()`, `determinant()`, `cross()`, `reflect()`, `refract()`, `smoothstep()`, `fmod()`, `modf()`, `frexp()`, and `ldexp()` across `cs_5_0`, `ps_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`, verifying `OpMatrixTimes*`, `OpTranspose`, `OpFRem` (and zero `OpFMod`), and GLSL.std.450 ops on direct DX12U targets plus `X3017` rejection of mismatched `mul(gM23, gV2)`.
- `entry502_binary_dxil_frem_dot3_round_z_and_store`: synthetic LLVM 3.7 binary DXIL `cs_6_0` test verifying `frem` (`OpFRem`), `dx.op.dot3.f32`, `dx.op.unary.f32` (`Round_z` -> `Trunc`), and `dx.op.rawBufferStore.f32`.
- `entry502_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

### 4. Exposed Bug Verified Fixed
- `entry471_nonsquare_matrix_and_nested_struct_ctor_parity_all_5_stages` and `entry471_deterministic_fuzz_2640_cases` initially failed under the new `OpTypeMatrix` rule with `OpTypeMatrix %17 column vector %16 component type %4 must be OpTypeFloat`. After lowering non-float matrices to `OpTypeArray` of column vectors in `dx12u_spirv.rs`, all 6 `entry471` tests (including its 2,640 fuzz cases) passed.

## Verification
- `cargo fmt -p al-shader -- --check`: passed.
- `cargo clippy -p al-shader --tests -- -D warnings` on Windows `rustc 1.98.1-x86_64-pc-windows-gnu`: passed (0 warnings).
- `cargo clippy -p al-shader --tests -- -D warnings` on WSL `rustc 1.100.1 (20ddd0171 2026-11-25)`: passed (0 warnings).
- Full `al-shader` suite (`cargo test -p al-shader --quiet`): 588 passed, 0 failed across 55 test targets (54 unit/integration targets plus doc-tests, after final edits).
- `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed.
- `entry471_validator_composite_bitfield_dxil_f16_mat_fuzz`: 6 passed, 0 failed (including all 2,640 fuzz cases).
- `entry502_validator_matrix_const_math_intrinsics_fuzz`: 7 passed, 0 failed (including all 2,640 fuzz cases).
