# Entry #515: SPIR-V `OpAtomic*`, Barrier Scope/Semantics, and `OpGroupNonUniform*` Validation, plus 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` concurrency and wave rules: (A) full pointer, scalar pointee, scope, semantics, value, comparator, arity, and 64-bit capability hygiene across `OpAtomicLoad` (227), `OpAtomicStore` (228), `OpAtomicExchange` (229), `OpAtomicCompareExchange` (230), `OpAtomicIIncrement` (232), `OpAtomicIDecrement` (233), `OpAtomicIAdd` (234) through `OpAtomicXor` (242), and `OpAtomicFAddEXT` (6035); and (B) constant scope/semantics checks on `OpControlBarrier` (224) and `OpMemoryBarrier` (225), plus `Subgroup` (3) execution scope, `GroupNonUniformShuffleRelative` (66), and result/operand type validation across all `OpGroupNonUniform*` opcodes (333..=361, 365, 366).

All existing SM5, DX12U, binary DXIL, and `spv_opt` lowering paths passed the stricter rules cleanly with zero lowering or optimizer bugs exposed. Two existing validator tests were updated to match exact Khronos SPIR-V rules (`entry300_validate_spirv_checks_const_offset_and_subgroup_arity` error wording for exact 5-operand quad swap arity, and `entry492_validator_caps_viewport_rtarray_bary_fuzz` using `GroupNonUniformShuffleRelative` (66) instead of `GroupNonUniformShuffle` (65) for `ShuffleUp`/`ShuffleDown`).

Note on Khronos SPIR-V opcode numbering: `OpGroupNonUniformQuadBroadcast` is opcode 365 and `OpGroupNonUniformQuadSwap` is a single opcode (366) covering Horizontal (0), Vertical (1), and Diagonal (2) via its `Direction` operand. Opcodes 367 (`OpCopyLogical`) and 368 (`OpPtrEqual`) are unrelated SPIR-V 1.4+ instructions and are intentionally not validated as quad subgroup operations.

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Added missing constants:** `OP_ATOMIC_LOAD` (227), `OP_ATOMIC_STORE` (228), `OP_ATOMIC_EXCHANGE` (229), `OP_ATOMIC_COMPARE_EXCHANGE` (230), `OP_ATOMIC_I_INCREMENT` (232), `OP_ATOMIC_I_DECREMENT` (233), `OP_ATOMIC_I_SUB` (235), `OP_ATOMIC_S_MIN` (236), `OP_ATOMIC_U_MIN` (237), `OP_ATOMIC_S_MAX` (238), `OP_ATOMIC_U_MAX` (239), `OP_ATOMIC_AND` (240), `OP_ATOMIC_OR` (241), `OP_ATOMIC_XOR` (242), `OP_ATOMIC_F_ADD_EXT` (6035), `CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE` (66), `CAP_INT64_IMAGE_EXT` (5016), and `SC_IMAGE` (11).
- **Rule A (`OpAtomic*`):**
  - Enforces exact operand counts (5 for `Load`/`IIncrement`/`IDecrement`, 4 for `Store`, 8 for `CompareExchange`, 6 for `Exchange`/`IAdd`..`Xor`/`FAddEXT`).
  - Tracks `OpAtomicLoad`, `OpAtomicIIncrement`, `OpAtomicIDecrement`, and `OpAtomicFAddEXT` in `result_id` uniqueness and `in_function` SSA use tracking, and tracks `OpAtomicStore` operands in `in_function` SSA use tracking.
  - Validates `Pointer` is `OpTypePointer` to scalar `OpTypeInt` (or scalar `OpTypeFloat` for `Load`/`Store`/`Exchange`, and strictly scalar `OpTypeFloat` for `FAddEXT`).
  - Validates `ResultType` (all non-store atomics), `Value`, and `Comparator` (`CompareExchange`) equal the pointee type.
  - Validates `Scope`, `Semantics`, and `Unequal` semantics (`CompareExchange`) are defined scalar integer `OpConstant` values (reusing `int_const_vals` after `require_defined_id`).
  - Enforces `OpCapability Int64` + `OpCapability Int64Atomics` for 64-bit integer atomics (including `OpAtomicLoad` and `OpAtomicStore`), plus `OpCapability Int64ImageEXT` (5016) when `StorageClass::Image` (11) is used with a 64-bit integer pointee.
- **Rule B (`OpControlBarrier`, `OpMemoryBarrier`, and `OpGroupNonUniform*`):**
  - Tracks barrier operands in `in_function` SSA use tracking.
  - Requires `OpControlBarrier` (224) to have 3 operands (`Execution`, `Memory`, `Semantics`) and `OpMemoryBarrier` (225) to have 2 operands (`Memory`, `Semantics`), with scope operands as scalar integer `OpConstant` values in `1..=4` and `Semantics` as a scalar integer `OpConstant`.
  - Requires all `OpGroupNonUniform*` ops (333..=361, 365, 366) to have exact operand counts (5 or 6 for arithmetic/bitwise reductions, exact counts for all others), `Execution` scope as a scalar integer `OpConstant` equal to `Subgroup` (3), and matching capability declarations including `GroupNonUniformShuffleRelative` (66) for `ShuffleUp` (347) and `ShuffleDown` (348).
  - Enforces result and operand type hygiene across all subgroup ops: scalar `bool` for `Elect`/`All`/`Any`/`AllEqual`/`InverseBallot`/`BallotBitExtract`; `uvec4` (unsigned 32-bit x4) for `Ballot` result and ballot operands; scalar unsigned 32-bit int for `BallotBitCount`/`FindLSB`/`FindMSB` results and `GroupOperation` `0..=2` on `BallotBitCount`; matching value/result types and scalar int lane/index/direction args on `Broadcast`/`BroadcastFirst`/`Shuffle*`/`Quad*`; and scalar/vector int vs float domain matching on arithmetic and bitwise reductions/scans.

### 2. Existing Test Spec Alignment
- `crates/al-shader/src/spirv.rs` (`entry300_validate_spirv_checks_const_offset_and_subgroup_arity`): updated expected error substring from `"requires at least 5 operands"` to `"requires 5 operands"`.
- `crates/al-shader/tests/entry492_validator_caps_viewport_rtarray_bary_fuzz.rs`: updated `OP_GROUP_NON_UNIFORM_SHUFFLE_UP` (347) and `OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN` (348) to require `CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE` (66) per the Khronos SPIR-V specification.

### 3. Tests and Fuzzing (`crates/al-shader/tests/entry515_validator_atomics_barriers_subgroups_fuzz.rs`)
- `entry515_validator_atomics_pos_and_neg`: positive checks covering every Rule A atomic opcode (including float `Load`/`Store`/`Exchange`/`FAddEXT` and 64-bit `Workgroup`/`Image` atomics), plus 18 negative checks covering non-pointer, struct/bool pointees, float-on-`IAdd`, int-on-`FAddEXT`, result/value/comparator mismatches, non-constant scope/semantics/unequal semantics, missing `Int64Atomics`/`Int64ImageEXT`, and wrong arities.
- `entry515_validator_barriers_and_subgroups_pos_and_neg`: positive checks covering `OpControlBarrier`/`OpMemoryBarrier` across scopes `1..=4` and every Rule B `OpGroupNonUniform*` opcode (including `QuadSwap` directions 0, 1, and 2), plus 22 negative checks covering out-of-range/non-constant barrier scopes and semantics, wrong/non-constant subgroup scope, missing `GroupNonUniformShuffleRelative`, wrong `Elect`/`All`/`Ballot`/`InverseBallot`/`BallotBitCount` types, invalid `GroupOperation`, int/float arithmetic domain mismatches, and value/direction type mismatches.
- `entry515_sm5_dx12u_atomics_barriers_and_subgroups_parity`: compiles HLSL compute shaders (`cs_5_0`, `cs_6_6`) with `InterlockedAdd`, `InterlockedCompareExchange`, `groupshared` barriers, and SM 6.0+ `WaveActive*`/`QuadRead*` subgroup intrinsics, verifying pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotency.
- `entry515_binary_dxil_atomic_barrier_and_wave`: synthetic LLVM 3.7 binary DXIL `cs_6_0` shader exercising `atomicBinOp`, `atomicCompareExchange`, `barrier`, `waveIsFirstLane`, and `waveActiveBallot` with pre-opt/post-opt validation and double-opt idempotency.
- `entry515_deterministic_fuzz_2640_cases`: 2,640 deterministic multi-stage cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) combining `WaveActive*`/`QuadRead*` subgroup ops, `Interlocked*` atomics, and barriers, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Findings
- Zero SM5, DX12U, binary DXIL, or `spv_opt` lowering bugs were triggered by Rules A and B across the full `al-shader` suite or the 2,640 new fuzz cases.
- Found and corrected a Khronos spec gap in `validate_spirv` and `entry492` where `OpGroupNonUniformShuffleUp` (347) and `OpGroupNonUniformShuffleDown` (348) checked `GroupNonUniformShuffle` (65) instead of `GroupNonUniformShuffleRelative` (66).
- Fixed two `clippy::type_complexity` lints in the new test file via a local `NegCase` type alias.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings, 0.38s).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet` (combined with targeted re-runs after updating `entry492` and `entry515` + `--doc`): 608 passed, 0 failed across 58 unit/integration targets (plus 0 doc-tests), including all 5 `entry515` tests (7.08s) and all 2,640 fuzz cases.
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed.
- Combined total: 609 passed, 0 failed across 59 targets.
