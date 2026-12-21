# Entry #521: SPIR-V Memory, Vector, Linear-Algebra, and Structured-Merge Validation, plus 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` rule groups:
- **Rule A (Memory, Vector, and Linear-Algebra Opcode Type Hygiene):** validates operand counts, pointer pointee equality, runtime-array struct-tail rules, vector/index/component matching, and float precision/dimension matching across `OpCopyMemory` (63), `OpArrayLength` (68), `OpVectorExtractDynamic` (77), `OpVectorInsertDynamic` (78), `OpTranspose` (84), `OpVectorTimesScalar` (142), `OpMatrixTimesScalar` (143), `OpOuterProduct` (147), and `OpDot` (148).
- **Rule B (Structured Control-Flow Merge Placement and Target Hygiene):** enforces exact `OpSelectionMerge` (247) operand count (2), ensures `OpSelectionMerge` and `OpLoopMerge` (246) merge targets are distinct from the header block and from `ContinueTarget`, enforces immediate branch placement (already rejecting any intervening opcode including `OpNop`), verifies all merge/continue targets are valid `OpLabel`s in the same function, and rejects duplicate `MergeBlock` targets across multiple merge headers in the same function.

Note on Khronos SPIR-V specification numbering:
- `OpCopyMemory` is opcode **63** (opcode 61 is `OpLoad` and 62 is `OpStore`).

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Added constants:** `OP_COPY_MEMORY` (63), `OP_ARRAY_LENGTH` (68), `OP_TRANSPOSE` (84), `OP_VECTOR_TIMES_SCALAR` (142), `OP_MATRIX_TIMES_SCALAR` (143), `OP_OUTER_PRODUCT` (147), and `OP_DOT` (148), replacing raw numeric literals in existing match arms.
- **Rule A:**
  - `OpCopyMemory` (63): requires at least 2 operands; tracks `Target` and `Source` in SSA use-def validation (ignoring trailing memory-access literal masks/alignments); verifies both are `OpTypePointer` pointing to the exact same pointee type.
  - `OpArrayLength` (68): requires 4 operands; verifies `ResultType` is scalar 32-bit unsigned `OpTypeInt`, `Structure` is `OpTypePointer` to `OpTypeStruct`, literal `ArrayMember` is the last member of that struct, and that member has type `OpTypeRuntimeArray` (tracked via `runtime_array_types`).
  - `OpVectorExtractDynamic` (77): requires 4 operands; verifies `Vector` is `OpTypeVector`, `Index` is scalar `OpTypeInt`, and `ResultType` equals `Vector`'s component type.
  - `OpVectorInsertDynamic` (78): requires 5 operands; verifies `Vector` is `OpTypeVector`, `Component` equals `Vector`'s component type, `Index` is scalar `OpTypeInt`, and `ResultType` equals `Vector`'s type.
  - `OpTranspose` (84): requires 3 operands; verifies `Matrix` is float `OpTypeMatrix` (`rows x cols`) and `ResultType` is float `OpTypeMatrix` (`cols x rows`) with matching float component type.
  - `OpVectorTimesScalar` (142), `OpMatrixTimesScalar` (143), `OpOuterProduct` (147), and `OpDot` (148): added into `pending_matrix_mul_checks`, enforcing exact arity (4 operands) and matching float scalar/vector/matrix dimensions and component precision.
- **Rule B:**
  - Added `cur_block_label` (tracked on `OpLabel`, cleared on terminators/`OpFunction`/`OpFunctionEnd`) and `fn_merge_targets` (cleared per function).
  - `OpSelectionMerge` (247): tightened operand count check to `ops.len() == 2`, rejected `MergeBlock == header`, rejected duplicate `MergeBlock` within the same function, and retained immediate `OpBranchConditional`/`OpSwitch` placement and in-function `OpLabel` checks.
  - `OpLoopMerge` (246): kept `ops.len() >= 3` (for optional loop-control literal operands), rejected `MergeBlock == header` and `MergeBlock == ContinueTarget`, rejected duplicate `MergeBlock` within the same function, and retained immediate `OpBranch`/`OpBranchConditional` placement and in-function `OpLabel` checks.

### 2. Tests and Fuzzing (`crates/al-shader/tests/entry521_validator_copymem_arraylen_vec_mat_merge_fuzz.rs`)
- `entry521_validator_copy_memory_pos_and_neg`: positive checks for `Function`->`Function`, cross-storage `Workgroup`->`Function`, and `Aligned` memory-access masks, plus 4 negative checks (short arity, non-pointer target, non-pointer source, mismatched pointee types).
- `entry521_validator_array_length_pos_and_neg`: positive checks for single runtime-array member and header + trailing runtime-array member, plus 10 negative checks (wrong arities 3/5, `i32`/`f32`/`u16` result types, non-pointer, pointer to non-struct, non-last member, out-of-bounds member, fixed-size `OpTypeArray` last member).
- `entry521_validator_vector_extract_insert_dynamic_pos_and_neg`: positive checks with `u32` and `i32` indices, plus 12 negative checks covering wrong arities, non-vector operands, mismatched component type, float/vector indices, and mismatched result types.
- `entry521_validator_transpose_and_linalg_pos_and_neg`: positive coverage for `f32` and `f16` `OpTranspose`, `OpVectorTimesScalar`, `OpMatrixTimesScalar`, `OpOuterProduct`, and `OpDot`, plus 23 negative checks covering arities, non-matrix/non-vector operands, integer/vector scalars, swapped/wrong dimensions, and precision mismatches.
- `entry521_validator_structured_merge_placement_and_targets_pos_and_neg`: positive checks for `OpSelectionMerge` (`OpBranchConditional`, `OpSwitch`), `OpLoopMerge` (`OpBranch`, `OpBranchConditional`), and single-block self-loops (`ContinueTarget == header`), plus 16 negative checks covering `OpNop` in between, wrong following branch, wrong arities, `MergeBlock == header`, `MergeBlock == ContinueTarget`, undefined labels, cross-function labels, and duplicate `MergeBlock` across `sel/sel`, `sel/loop`, and `loop/loop`.
- `entry521_sm5_and_dx12u_cross_stage_parity`: compiles HLSL across `cs_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` exercising dynamic vector indexing, `RWStructuredBuffer::GetDimensions` (`OpArrayLength`), `transpose`, `dot`, outer-product terms, and nested `switch`/`if`/`for`/`while` structured merges; verifies pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotency.
- `entry521_binary_dxil_dot_and_merge_parity`: synthetic LLVM 3.7 binary DXIL `cs_6_0` exercising `dx.op.dot3.f32` across a conditional branch merge with pre-opt/post-opt validation and double-opt idempotency.
- `entry521_deterministic_fuzz_2640_cases`: 2,640 deterministic multi-stage cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) combining dynamic vector indexing, `transpose` across `2x3`/`3x2`/`4x4`/`2x2`, `dot`, `RWStructuredBuffer::GetDimensions` (on `cs_6_6`), and nested `if`/`switch`/`for`/`while` control flow, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Findings
- All existing SM5, DX12U, binary DXIL, and `spv_opt` lowering paths passed Rules A and B cleanly with zero regressions and zero lowering or optimizer bugs.
- One test-local fix during authoring: renamed the fuzz template vector `v` to `fv` so it does not shadow the mesh entry point parameter `out vertices MV v[3]`, and replaced sequential `Vec::push` calls in `SpvBuilder::finish` with `vec![...]` for clippy compliance.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet`: 614 passed, 0 failed across 59 targets (before adding the new Entry #521 target).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed (0.00s).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry521_validator_copymem_arraylen_vec_mat_merge_fuzz`: 8 passed, 0 failed (including all 2,640 fuzz cases).
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings, 1.77s).
- Combined total: 623 passed, 0 failed across 61 targets.
