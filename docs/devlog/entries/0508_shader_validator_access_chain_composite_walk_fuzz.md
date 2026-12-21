# Entry #508: SPIR-V `OpAccessChain` Storage-Class/Type Walk, `OpCompositeExtract`/`OpCompositeInsert` Strict Validation, and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` composite and pointer-chain rules: (A) full `OpAccessChain` (65) and `OpInBoundsAccessChain` (66) pointer/storage-class checking, sequential index-chain validation across `OpTypeStruct`, `OpTypeArray`, `OpTypeRuntimeArray`, `OpTypeMatrix`, and `OpTypeVector`, and walked pointee type matching against `ResultType`; and (B) strict `OpCompositeExtract` (81) and `OpCompositeInsert` (82) literal-index walking across nested `OpTypeStruct`, `OpTypeArray`, `OpTypeMatrix`, and `OpTypeVector` (rejecting non-composites, `OpTypeRuntimeArray`, and out-of-bounds indices), plus exact `ResultType` and `Object` type verification with zero silent skips.

All existing SM5, DX12U, binary DXIL, and `spv_opt` lowering paths passed the stricter rules cleanly with zero lowering or optimizer defects exposed. Two existing validator tests (`entry485` and `entry478`) caught an error-precedence interaction when an operand ID is completely undefined; resolved by keeping `pending_defined_id_refs` in its original position and checking `defined_ids` directly inside the `OpAccessChain` and `OpComposite*` lookup guards so undefined IDs still report `undefined operand ID` while defined-but-untyped IDs report `has unknown type`.

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Rule A (`OpAccessChain` (65) and `OpInBoundsAccessChain` (66)):**
  - Extended `pending_access_chain_checks` to capture `ResultType` (`ops[0]`) alongside `(op, res_id, base_id, indices)`.
  - Requires `Base` to have a known `OpTypePointer` type (reporting `undefined operand ID` if `Base` is undeclared/out-of-bound) and `ResultType` to be an `OpTypePointer` with the **exact same storage class** as `Base`.
  - Walks each index operand sequentially through the pointed-to composite type:
    - `OpTypeStruct`: requires scalar integer `OpConstant` or `OpConstantNull` (rejecting runtime values and `OpSpecConstant`), non-negative and strictly `< member_count`.
    - `OpTypeArray`: requires scalar `OpTypeInt` type; when the index and array length are known integer constants, rejects negative or `>= array_len` indices.
    - `OpTypeRuntimeArray`: requires scalar `OpTypeInt` type.
    - `OpTypeMatrix`: requires scalar `OpTypeInt` type; when constant, rejects negative or `>= col_count`.
    - `OpTypeVector`: requires scalar `OpTypeInt` type; when constant, rejects negative or `>= comp_count`.
    - Any other non-composite type is rejected.
  - Verifies the final walked type equals `ResultType`'s pointee type (including 0-index chains).
- **Rule B (`OpCompositeExtract` (81) and `OpCompositeInsert` (82)):**
  - Rejects unknown or undefined `Composite` operand types (reporting `undefined operand ID` when undeclared/out-of-bound).
  - Walks literal indices strictly across `OpTypeStruct`, `OpTypeArray`, `OpTypeMatrix`, and `OpTypeVector`; removes the `array_elem_types` fallback so `OpTypeRuntimeArray` is rejected alongside scalars and other non-composites.
  - Rejects missing `OpTypeArray` element types instead of breaking out of the walk.
  - For `OpCompositeExtract`: verifies the final walked type equals `ResultType`.
  - For `OpCompositeInsert`: verifies `ResultType` equals `Composite`'s type and requires `Object` to have a known (and defined) type matching the final walked element/member type.

### 2. Tests and Fuzzing (`crates/al-shader/tests/entry508_validator_access_chain_composite_walk_fuzz.rs`)
- `entry508_validator_access_chain_pos_and_neg`: positive checks covering nested struct -> struct -> array -> matrix -> vector walks, `OpInBoundsAccessChain` with `i16` indices, `OpConstantNull` struct index 0, 0-index chains, and runtime-indexed `OpTypeRuntimeArray` SSBOs; plus 20 negative checks covering storage class mismatches (`Function` vs `Private`, `Uniform` vs `StorageBuffer`), non-pointer `ResultType`, non-pointer `Base`, runtime and `OpSpecConstant` struct indices, out-of-bounds/negative struct/array/matrix/vector indices, float/bool/vector indices into array/runtime-array/matrix/vector, scalar indexing, wrong result pointee types (chained and 0-index), and truncated operand counts.
- `entry508_validator_composite_extract_insert_pos_and_neg`: positive checks covering deeply nested extract/insert and 0-index identity forms; plus 17 negative checks covering out-of-bounds struct/array/matrix/vector indices, scalar indexing, `OpTypeRuntimeArray` rejection, wrong result type, wrong object type, and truncated operands.
- `entry508_sm5_and_dx12u_nested_composite_parity`: compiles HLSL compute (`cs_5_0`, `cs_6_6`) and fragment (`ps_5_0`, `ps_6_6`) shaders with deeply nested structs, fixed arrays, matrices, vectors, and runtime-indexed structured/constant buffers, checking `validate_spirv` pre-opt, post-opt, and double-opt byte-for-byte idempotency.
- `entry508_binary_dxil_extractval_insertval_raw_buffer`: synthetic LLVM 3.7 binary DXIL `cs_6_0` shader exercising `dx.op.rawBufferLoad`, `insertvalue`, `extractvalue`, and `dx.op.rawBufferStore` with pre-opt/post-opt validation and double-opt idempotency.
- `entry508_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Findings
- No SM5, DX12U, binary DXIL, or `spv_opt` lowering bugs were triggered by the tightened Rule A and Rule B checks across the entire `al-shader` suite or the 2,640 new fuzz cases.
- Moving `pending_defined_id_refs` ahead of `pending_access_chain_checks` initially changed `entry478`'s `OpStore` unknown-pointer error message from `unknown type` to `undefined operand ID`. Keeping `pending_defined_id_refs` in place and checking `defined_ids` inside the `OpAccessChain` and `OpComposite*` lookup guards satisfied both `entry478` and `entry485`.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet`: 598 passed, 0 failed across 57 targets (56 unit/integration targets plus doc-tests), including all 5 `entry508` tests (18.24s) and all 2,640 fuzz cases.
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed.
- Combined total: 599 passed, 0 failed across 58 targets.
