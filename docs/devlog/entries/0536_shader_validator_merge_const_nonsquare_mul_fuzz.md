# Entry 0536: `al-shader` SPIR-V Validator Merge Integrity, Constant Hygiene, and Non-Square Matrix Audit

Date: 2026-12-21
Branch: `entry536-shader-validator-merge-const-nonsquare-mul-fuzz` (base `c953863`)

## Summary

Entry #536 audits structured control-flow merge integrity (Rule A) and strengthens constant, specialization constant, null, and array-length validation (Rule B) in `crates/al-shader/src/spirv.rs`, audits non-square matrix `mul(...)` and `determinant(...)` across SM5/SM6 and DX12U backends, and adds a dedicated test and 2,640-case deterministic multi-stage fuzz suite.

## 1. Validator Rule A: Structured Control-Flow Merge Integrity

Audited `validate_spirv` in `crates/al-shader/src/spirv.rs` for structured merge rules:

- `OpSelectionMerge` (247): must be immediately followed by `OpBranchConditional` (250) or `OpSwitch` (251) (never `OpBranch`, `OpReturn`, `OpKill`, or non-branch instructions), and its merge target must be a declared `OpLabel` in the same function distinct from the header block and unique among merge headers in that function.
- `OpLoopMerge` (246): must be immediately followed by `OpBranch` (249) or `OpBranchConditional` (250), its merge and continue targets must be declared `OpLabel`s in the same function, `merge_target != continue_target`, and its merge target must be distinct from the header block and unique among merge headers in that function.

All Rule A checks were already enforced cleanly in `spirv.rs` (lines 3655-3678, 5770-5837, and per-function label resolution at 6741-6750), and are now backed by explicit positive and negative tests in Entry #536.

## 2. Validator Rule B: Constant, SpecConstant, Null, and Array-Length Hygiene

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with deferred validation passes covering:

- `OpConstant` (43) and `OpSpecConstant` (50): require at least 3 operands, scalar `OpTypeInt` or `OpTypeFloat` result type, and literal word count matching bit width (`1` word for `<=32`-bit, `width.div_ceil(32)` words for wider types such as `2` words for 64-bit).
- `OpConstantTrue` (41), `OpConstantFalse` (42), `OpSpecConstantTrue` (48), and `OpSpecConstantFalse` (49): require exact operand count `2` and `OpTypeBool` result type. All four are now recorded in `const_ids`, and spec bool constants in `spec_const_ids`.
- `OpConstantNull` (46): requires exact operand count `2` and a nullable result type (`OpTypeBool`, `OpTypeInt`, `OpTypeFloat`, `OpTypeVector`, `OpTypeMatrix`, fixed `OpTypeArray`, `OpTypeStruct`, or `OpTypePointer`), explicitly rejecting `OpTypeVoid`, `OpTypeFunction`, `OpTypeImage`, `OpTypeSampler`, `OpTypeSampledImage`, `OpTypeRuntimeArray`, `OpTypeRayQueryKHR`, and `OpTypeAccelerationStructureKHR`.
- `OpSpecConstantComposite` (51): shares the composite check pass with `OpConstantComposite` (44), verifying constituent count and exact constituent types against `OpTypeVector`, `OpTypeMatrix`, `OpTypeStruct`, and `OpTypeArray` result types.
- `OpTypeArray` (28): requires exact operand count `3`; its length ID must reference a declared integer constant or integer spec constant (`const_ids` + `OpTypeInt`), and when it is a non-spec constant it must be strictly `> 0` (rejecting `0` and negative signed integers, while allowing `OpSpecConstant` with default `0`).
- `OpSpecConstantOp` (52): recorded in `const_ids` and `spec_const_ids` when well-formed (`ops.len() >= 3`).

Zero emitter, optimizer, or existing test fixture issues were triggered across the entire `al-shader` suite or `al-rhi::cmd_translate::tests::pm4_bda_and_preclamp_spirv_modules_validate_cleanly`.

## 3. Non-Square Matrix `mul(...)` and `determinant(...)` Audit

Audited `hlsl/lower.rs`, `hlsl/intrinsics.rs`, and `hlsl/dx12u_spirv.rs` for:

- `mul(float2x3, float3)` -> `float2` (`OpMatrixTimesVector`)
- `mul(float2, float2x3)` -> `float3` (`OpVectorTimesMatrix`)
- `mul(float2x3, float3x4)` -> `float2x4` (`OpMatrixTimesMatrix`)
- `mul(float3x4, float4)` -> `float3` (`OpMatrixTimesVector`)
- `mul(float4x3, float3x2)` -> `float4x2` (`OpMatrixTimesMatrix`)
- `determinant(float2x2 / float3x3 / float4x4)` (SM5 Laplace expansion and DX12U `GLSL.std.450 Determinant`)

All three code paths use consistent row/column dimensions and column-major SPIR-V construction (`sids[r * cols + c]` packed into `cols` column vectors of length `rows`). No missing or mis-transposed cases were found. On direct DX12U stages (`ms_6_5`, `as_6_5`, `lib_6_5`), tests explicitly assert `OpMatrixTimesVector`, `OpVectorTimesMatrix`, `OpMatrixTimesMatrix`, and all 3 `GLSL.std.450 Determinant` calls are emitted; `cs_5_0`, `cs_6_6`, and `ps_6_6` lower through DXBC/SM5 and are verified pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotent.

## 4. Tests and Fuzz Suite (`crates/al-shader/tests/entry536_validator_merge_const_nonsquare_mul_fuzz.rs`)

- **Rule A positive and negative tests:** valid `OpSelectionMerge` with `OpBranchConditional` and `OpSwitch`, valid `OpLoopMerge` with `OpBranchConditional`; rejects `OpSelectionMerge` followed by `OpBranch`/`OpReturn`/`OpKill`/`OpNop`, header-self merge target, cross-function merge target, `OpLoopMerge` with `merge == continue`, `OpLoopMerge` followed by `OpSwitch`/`OpReturn`, and cross-function continue target.
- **Rule B positive and negative tests:** valid 32-bit/64-bit `OpConstant` and `OpSpecConstant`, bool constants/spec constants, `OpConstantNull` across all 8 nullable type kinds, `OpSpecConstantComposite` across vector/matrix/array/struct, and `OpTypeArray` with fixed `> 0` and spec-constant length `0`; rejects wrong literal word counts (32-bit with 2 words, 64-bit with 1 word), non-scalar `OpConstant`/`OpSpecConstant`, non-bool and wrong-arity `OpConstantTrue`, `OpConstantNull` on `OpTypeVoid`/`OpTypeFunction`/`OpTypeImage`/`OpTypeSampler`/`OpTypeSampledImage`/`OpTypeRuntimeArray`, `OpSpecConstantComposite` count/type mismatches, and `OpTypeArray` with length `0`, negative signed length, float length, or non-constant length.
- **Cross-stage non-square matrix and determinant test:** covers `cs_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`.
- **2,640-case deterministic fuzz suite:** 528 cases each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` exercising nested loops and switches, non-square matrix multiplies, `determinant`, and constant arrays, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`):**
  - `cargo test -p al-shader` + `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 66 test binaries (including doc-tests), 648 passed, 0 failed (`pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed).
  - `cargo test -p al-shader --test entry536_validator_merge_const_nonsquare_mul_fuzz`: 4 passed, 0 failed (`24.71s`, including all 2,640 fuzz cases).
  - `cargo fmt -p al-shader -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 code warnings, `20.69s`).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-shader`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 warnings, `13.19s`).

## Scope and Files Changed

- `crates/al-shader/src/spirv.rs` (modified)
- `crates/al-shader/tests/entry536_validator_merge_const_nonsquare_mul_fuzz.rs` (added)
- `docs/devlog/entries/0536_shader_validator_merge_const_nonsquare_mul_fuzz.md` (added)

`crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.
