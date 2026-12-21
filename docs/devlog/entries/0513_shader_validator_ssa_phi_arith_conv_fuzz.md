# Entry #513: SPIR-V `OpPhi` Placement and SSA Def-Before-Use, Arithmetic/Comparison/`OpSelect`/`OpBitcast`/Conversion Hygiene, and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` rules: (A) `OpPhi` (245) block-entry placement, same-function and duplicate-parent-label checks, incoming value type matching, and intra-block SSA def-before-use checking (skipping `OpPhi` incoming values for loop back-edges); and (B) full type hygiene across integer binary ops, shift ops, float binary ops, integer and float comparisons, `OpSelect` (169), `OpBitcast` (124), and all seven numeric conversion opcodes (`OpConvertFToU`, `OpConvertFToS`, `OpConvertSToF`, `OpConvertUToF`, `OpUConvert`, `OpSConvert`, `OpFConvert`).

All existing SM5, DX12U, binary DXIL, and `spv_opt` lowering paths passed the stricter rules cleanly with zero lowering or optimizer bugs exposed. One existing test (`entry485_validate_spirv_merge_and_defined_id_hygiene`) caught an error-precedence interaction when an `OpIAdd` result type or operand ID is completely undeclared; resolved by introducing shared `require_defined_id` and `require_id_type` helpers inside `validate_spirv` so undefined IDs still report `function body references undefined ... ID` while defined-but-untyped IDs report `has unknown type`.

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Rule A (`OpPhi` placement, parent labels, and intra-block SSA def-before-use):**
  - Added per-block `block_saw_non_phi` tracking so `OpPhi` must appear inside a function block immediately after `OpLabel` (and after entry-block `OpVariable` instructions if in block 1), ignoring `OpLine`/`OpNoLine`, before any other instruction. Entry-block `OpVariable` after `OpPhi` remains rejected by `fn_entry_saw_non_var`.
  - Rejects duplicate incoming parent labels within a single `OpPhi` via a per-instruction `seen_parents` set, while existing `fn_label_refs` and `pending_phi_checks` enforce same-function defined `OpLabel` parents and exact incoming value type equality with `ResultType`.
  - Tracks `cur_block_defs` (`result_id -> instruction_count`) and `cur_block_uses` (`(opcode, instruction_count, operand_id)`) within each basic block, checking at block termination that every operand defined in the same block is defined strictly before its use (`def_idx < use_idx`), while ignoring `OpPhi` incoming values so single-block loop back-edges remain valid.
  - Also records same-block value operand uses for `OpSampledImage`, `OpImage`, `OpImageSample*`, `OpImageFetch`, `OpImageRead`, and `OpImageWrite` (with collapsed `in_block` match guards).
- **Rule B (Arithmetic, comparison, `OpSelect`, `OpBitcast`, and conversions):**
  - Added missing opcode constants for `OpConvertFToS` (110), `OpConvertSToF` (111), `OpUDiv` (134), `OpSDiv` (135), `OpUMod` (137), `OpSRem` (138), `OpSMod` (139), `OpFRem` (140), `OpFMod` (141), `OpFUnord*`/`OpFOrdNotEqual` (181-183, 185, 187, 189, 191), and `OpShiftRightArithmetic` (195).
  - Integer binary ops (`OpIAdd`, `OpISub`, `OpIMul`, `OpUDiv`, `OpSDiv`, `OpUMod`, `OpSRem`, `OpSMod`, `OpBitwiseOr`, `OpBitwiseXor`, `OpBitwiseAnd`): require 4 operands and scalar/vector `OpTypeInt` operands and result with matching component counts and bit widths.
  - Shift ops (`OpShiftRightLogical`, `OpShiftRightArithmetic`, `OpShiftLeftLogical`): require scalar/vector `OpTypeInt` base/result with matching component count and bit width, and integer shift count matching component count (allowing any signedness and bit width).
  - Float binary ops (`OpFAdd`, `OpFSub`, `OpFMul`, `OpFDiv`, `OpFRem`, `OpFMod`): require 4 operands and exact matching scalar/vector `OpTypeFloat` types across operands and result.
  - Comparisons (`OpIEqual`, `OpINotEqual`, `OpUGreaterThan*`, `OpSGreaterThan*`, `OpULessThan*`, `OpSLessThan*`, `OpFOrd*`, `OpFUnord*`): require matching operand types (width and component count for integers, exact type for floats) and scalar/vector bool result with matching component count.
  - `OpSelect` (169): requires 5 operands, `Object1` and `Object2` matching `ResultType`, and condition either scalar `bool` or vector `bool` matching the vector result width.
  - `OpBitcast` (124): rejects unknown/non-numeric operands unless both source and destination are `OpTypePointer`, and requires matching total bit width (`scalar_bits * comps`) for numeric casts.
  - Conversions (`OpConvertFToU`, `OpConvertFToS`, `OpConvertSToF`, `OpConvertUToF`, `OpUConvert`, `OpSConvert`, `OpFConvert`): rejects unknown/non-numeric types, enforces matching component count, enforces float/int domain and codomain for all 7 opcodes, and preserves distinct bit-width requirements for `OpFConvert`, `OpSConvert`, and `OpUConvert`.
  - Shared `require_defined_id` and `require_id_type` helpers keep error precedence consistent for undefined result types and operands.

### 2. Tests and Fuzzing (`crates/al-shader/tests/entry513_validator_ssa_phi_arith_conv_fuzz.rs`)
- `entry513_validator_phi_and_ssa_pos_and_neg`: positive checks for standard `OpPhi` with `OpLine`/`OpNoLine`, entry-block `OpPhi` after `OpVariable`, and single-block self-loop `OpPhi`; plus 17 negative checks covering `OpPhi` outside block, `OpPhi` after `OpIAdd` (block 1 and 2), `OpVariable` after `OpPhi`, duplicate/foreign/undefined parent labels, incoming type mismatch, odd operand count, and same-block use-before-def across `OpIAdd`, self-use, `OpSelect`, `OpBitcast`, `OpConvertSToF`, `OpStore`, `OpFAdd`, and `OpShiftLeftLogical`.
- `entry513_validator_arith_cmp_select_bitcast_conv_pos_and_neg`: positive checks across all Rule B opcodes (including mixed signedness int ops, mixed-width shift counts, pointer-to-pointer and vector/scalar `OpBitcast`, and all 7 conversions); plus 32 negative checks covering type, width, component-count, signed/float domain, and non-numeric mismatches.
- `entry513_sm5_dx12u_loops_bitcasts_conversions_select_parity`: compiles HLSL compute (`cs_5_0`, `cs_6_6`) and pixel (`ps_5_0`, `ps_6_6`) shaders with `for`/`while` loops, `asfloat`/`asuint`/`asint` bitcasts, mixed `int`/`uint`/`float`/`half`/`double` conversions, shifts, and vector ternary select operations, asserting pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotency.
- `entry513_binary_dxil_phi_bitcast_conv_select`: synthetic LLVM 3.7 binary DXIL `cs_6_0` shader exercising `rawBufferLoad`, `extractvalue`, `bitcast`, `fptoui`, `sitofp`, `icmp`, `select`, `phi`, and `rawBufferStore` with pre-opt/post-opt validation and double-opt idempotency.
- `entry513_deterministic_fuzz_2640_cases`: 2,640 deterministic multi-stage cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Findings
- Zero SM5, DX12U, binary DXIL, or `spv_opt` lowering bugs were triggered by Rules A and B across the full `al-shader` suite or the 2,640 new fuzz cases.
- One existing validator test (`entry485_validate_spirv_merge_and_defined_id_hygiene`) expected undefined-ID errors for undeclared `OpIAdd` operand/result-type IDs instead of unknown-type or shape-mismatch errors; fixed via `require_defined_id` and `require_id_type`.
- One `clippy::collapsible_match` lint on the new `in_block` guards in `spirv.rs` was resolved by collapsing the conditions into match guards.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings, 12.37s).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet`: 603 passed, 0 failed across 58 targets (57 unit/integration targets plus doc-tests), including all 5 `entry513` tests (9.10s) and all 2,640 fuzz cases.
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed.
- Combined total: 604 passed, 0 failed across 59 targets.
