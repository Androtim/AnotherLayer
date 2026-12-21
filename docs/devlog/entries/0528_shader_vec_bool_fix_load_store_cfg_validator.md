# Entry 0528: `al-shader` Vector Logical-Operator Fix and `OpLoad`/`OpStore`/CFG Validator Rules

Date: 2026-12-21
Branch: `entry528-shader-vec-bool-fix-load-store-cfg-validator-fuzz` (base `c0fdca9`)

## Summary

Entry #528 fixes the real HLSL vector logical-operator miscompile uncovered live on NVIDIA GeForce RTX 4060 Ti by Entry #526, tightens `validate_spirv` with additional `OpLoad`/`OpStore` storage-class and basic-block CFG hygiene rules, and adds a dedicated test and 2,640-case deterministic multi-stage fuzz suite.

## 1. Vector Boolean Logical Operators (`crates/al-shader/src/hlsl/lower.rs`)

- **Root cause:** In `eval_binary` (`lower.rs:10242-10279` after Entry #525 shifted line numbers from `9785-9822`), `BinaryOp::LogAnd` (`&&`) and `BinaryOp::LogOr` (`||`) matched `infer_expr_ty` typing vector operands as `Ty::Vec(ScalarTy::Bool, n)` (`lower.rs:9285-9291`), yet lowering unconditionally cast both operands to scalar `Ty::Scalar(ScalarTy::Bool)` (lane `.x` only) and emitted a scalar `OP_IF` short-circuit. On Entry #526's `bool log_eq = (all_fin == !any(b_nan || b_inf));`, lanes `.y/.z/.w` were dropped silently.
- **Fix:** When either operand is a vector (`Ty::Vec(_, n)` with `n >= 2`, checking both the lowered `lhs` type and `infer_expr_ty(rhs)`), lowering now:
  - Evaluates both operands without emitting a scalar `OP_IF`.
  - Rejects mismatched vector widths cleanly with `X3017`.
  - Casts/broadcasts both operands to `Ty::Vec(ScalarTy::Bool, out_n)` across all `out_n` lanes.
  - Emits component-wise `OP_AND` (`&&`) or `OP_OR` (`||`) with `ty_mask(&b_ty)` and returns `Val { ty: b_ty, regs: vec![res] }`.
  - Preserves existing short-circuit `OP_IF` / `OP_ENDIF` lowering for scalar `bool` operands.
- **Audit of vector `!` and ternary `boolN ? vecN : vecN`:**
  - `lower.rs` `UnaryOp::LogNot` casts to `Ty::Vec(ScalarTy::Bool, n)` and emits `OP_IEQ(..., 0)` across all `n` lanes (`ty_mask(&bty)`).
  - `lower.rs` `eval_ternary` and `eval_ternary_typed` disable branching when `vec_cond_lanes.is_some()` and emit per-lane `OP_MOVC` with `[0, 1, 2, 3]` swizzle (or `[0, 0, 1, 1]` / `[2, 2, 3, 3]` for 64-bit types).
  - `dx12u_spirv.rs` emits `OP_LOGICAL_NOT` (168), `OP_LOGICAL_AND` (167), `OP_LOGICAL_OR` (166), and `OP_SELECT` (169) on matching `boolN` / `vecN` types.

## 2. Validator Tightening (`crates/al-shader/src/spirv.rs`)

- **Rule A (`OpLoad` (61) and `OpStore` (62) type, placement, and storage-class hygiene):**
  - Added `SC_PUSH_CONSTANT = 9` alongside `SC_UNIFORM_CONSTANT` (0) and `SC_INPUT` (1).
  - Rejected `OpLoad` and `OpStore` outside an active basic block (`!in_block`).
  - Retained exact `OpTypePointer` and pointee type equality checks for both `OpLoad` and `OpStore`.
  - Rejected `OpStore` into read-only storage classes (`Input`, `UniformConstant`, and `PushConstant`).
- **Rule B (Basic-block CFG, terminator, and branch hygiene):**
  - Inside `OpFunction` before the first `OpLabel` (`in_function && !saw_block_in_fn`), rejected any instruction other than `OpFunctionParameter`, `OpLabel`, `OpFunctionEnd`, `OpLine`, or `OpNoLine`. (Previously only instructions after a terminated block were rejected.)
  - Enforced `OpLabel` operand count (`ops.len() == 1`) and result ID bounds (`1..bound`).
  - Verified existing checks remain active for unterminated blocks before `OpLabel` or `OpFunctionEnd`, non-label instructions after terminators, scalar `OpTypeBool` on `OpBranchConditional`, and same-function `OpLabel` branch targets on `OpBranch` and `OpBranchConditional`.

No emitter or optimizer bugs were exposed by the tightened validator rules across the full `al-shader` suite or `al-rhi::cmd_translate::tests::pm4_bda_and_preclamp_spirv_modules_validate_cleanly`.

## 3. Tests and Fuzz Suite (`crates/al-shader/tests/entry528_vec_bool_load_store_cfg_fuzz.rs`)

- **SM5 (`cs_5_0`/`ps_5_0`):** Verifies Entry #526's exact `any(b_nan || b_inf)` reproducer emits 4-lane `Or` (`0xF`) with zero scalar `If`; tests `bool2`/`bool3`/`bool4` `&&`, `||`, `!`, `float4 && float4`, mixed scalar/vector logical ops, and vector ternaries (`0xF`/`0x7`/`0x3` `Movc`); confirms scalar `&&`/`||` retains short-circuit `If`; confirms `bool2 && bool4` fails with `X3017`.
- **SM6 (`cs_6_6`/`ps_6_6`):** Verifies all 4 lanes remain live in emitted SPIR-V (no lane-0 collapse; also updated `ps_6_6` `res.w = ...` to `res.w += ...` so DCE preserves lane `.w`), pre-opt and post-opt validation, and double-opt byte-for-byte idempotency.
- **DX12U (`ms_6_5`/`as_6_5`/`lib_6_5`):** Verifies native vector `OpLogicalOr`, `OpLogicalAnd`, `OpLogicalNot`, `OpSelect`, and `OpAny`, pre-opt/post-opt validity, and double-opt idempotency.
- **Validator Rule A & B tests:** Positive and negative cases covering `OpLoad`/`OpStore` non-pointer operands, pointee type mismatches, `OpStore` into `Input`/`UniformConstant`/`PushConstant`, instructions before first `OpLabel`, instructions after terminators, unterminated blocks before `OpLabel` and `OpFunctionEnd`, scalar non-bool and vector `bool2` `OpBranchConditional` conditions, undeclared `OpBranch` targets, and cross-function branch targets.
- **2,640-case deterministic fuzz suite:** 528 cases each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, exercising vector `&&`/`||`/`!`, mixed scalar/vector ops, `isnan`/`isinf`/`isfinite`, `any`/`all`, vector ternaries, `if`/`else if`/`else`, loops with `continue`/`break`, and `switch` blocks.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`):**
  - `cargo fmt -p al-shader -- --check`: PASS.
  - Full `cargo test -p al-shader -j 4`: all 62 prior targets passed (`636 passed, 0 failed`, including `293 passed` in `--lib` and prior fuzz suites through Entry #525). On `entry528_vec_bool_load_store_cfg_fuzz`, 5/6 passed on the first full run (including `entry528_fuzz_2640_multistage_vec_bool_and_cfg`), and the updated `entry528_sm6_vector_bool_spirv_pre_post_opt_and_idempotent` passed after switching `res.w =` to `res.w +=` so lane `.w` is not dead-code eliminated.
  - `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly -j 4`: **1 passed, 0 failed** (`0.00s`).
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (`0` code warnings).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-shader`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (`0` warnings, `8.65s`).

## Scope and Files Changed

- `crates/al-shader/src/hlsl/lower.rs` (modified)
- `crates/al-shader/src/spirv.rs` (modified)
- `crates/al-shader/tests/entry528_vec_bool_load_store_cfg_fuzz.rs` (added)
- `docs/devlog/entries/0528_shader_vec_bool_fix_load_store_cfg_validator.md` (added)

`crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.
