# Entry #525: Dynamic Vector/Matrix Write Fix, Duplicate Switch Case Rejection, and `OpSwitch`/`OpFunction` Validator Rules

## Summary

Fixed the real HLSL lowering bug uncovered live on RTX 4060 Ti by Entry #522 in `crates/al-shader/src/hlsl/lower.rs` (non-constant vector element and matrix row/element writes silently falling back to `.unwrap_or(0)` and overwriting lane/row `0`), audited `crates/al-shader/src/hlsl/dx12u_spirv.rs` dynamic vector/matrix lvalue paths, strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with Khronos `spirv-val` Rule A (`OpSwitch` duplicate case literal and width/label checks) and Rule B (`OpFunction`, `OpFunctionParameter`, `OpFunctionCall`, `OpReturn`, `OpReturnValue` signature checks), and added explicit `X3532` duplicate `case` rejection in both HLSL backends after the new validator caught a duplicate `case -1:` bug in `entry430_samplegrad_lod_static_const_spvopt_fuzz.rs`.

## What Changed

### 1. Dynamic Vector and Matrix Write Fix (`crates/al-shader/src/hlsl/lower.rs`, `crates/al-shader/src/hlsl/intrinsics.rs`)
- Added three explicit `LValue` variants in `hlsl/lower.rs`:
  - `DynVecElem { elem, len, vec_reg, idx_reg }` for non-constant `v[idx]` writes (including simple assignments, compound assignments `+=`/`-=`/`*=`/`/=`, `++`/`--`, and `out`/`inout` calls).
  - `DynMatRow { elem, rows, cols, row_regs, row_idx_reg, mask }` for non-constant `m[r]` row writes, constant-column `m[r][const_c]` writes, and dynamic-row swizzles (`m[r].yz += ...`).
  - `DynMatElem { elem, rows, cols, row_regs, row_idx_reg, col_idx_reg }` for doubly dynamic `m[r][c]` element writes.
- Replaced the silent `.unwrap_or(0)` fallbacks in `resolve_lvalue` (previously lines 8089-8119) with runtime `uint` index evaluation, dynamic `OP_IEQ` + masked `OP_MOVC` reads/writes across every valid lane/row/column (using `OP_AND` of row and column match masks for `DynMatElem`), and proper temp register cleanup on `write_lvalue`.
- Constant indices still take the fast `eval_const_i64` path.
- Updated `lvalue_target_ty` in `hlsl/lower.rs` and the exhaustive `LValue` matches in `frexp` and `modf` in `hlsl/intrinsics.rs` to handle all three dynamic variants via `l.lvalue_target_ty(&lv)`.
- Audited `crates/al-shader/src/hlsl/dx12u_spirv.rs` dynamic indexing paths (`LValue::Ptr` for `Ty::Vec`, `LValue::MatRow` for `Ty::Mat`, compound assignment in `ExprKind::Assign`): confirmed `dx12u_spirv.rs` already emits dynamic `OpAccessChain` into function-scope `OpVariable` pointers for vector elements, matrix rows, matrix elements, and row swizzles with no lane-0 fallback.

### 2. Strengthened `validate_spirv` Rules A and B (`crates/al-shader/src/spirv.rs`)
- **Rule A (`OpSwitch`, opcode 251):**
  - Verifies the `Selector` operand is a scalar `OpTypeInt` (vectors and floats are rejected), `Default` and every case target label are declared `OpLabel` IDs in the same function (rejecting undeclared and cross-function labels), and the literal/label tail aligns to exact selector bit width (1 word literal + 1 label word for <=32-bit; 2 word literal + 1 label word for 64-bit).
  - Skips the old `.unwrap_or(32)` fallback when the selector is not an `OpTypeInt` so `pending_switch_checks` reports the exact selector-type error.
  - Added duplicate case literal detection inside each `OpSwitch`, masking literals to the selector integer width so narrow-width aliases (such as 16-bit `0x0001` vs `0x0001_0001`) and 64-bit `(lo, hi)` duplicates are rejected while distinct 64-bit literals sharing a low word pass.
- **Rule B (`OpFunction` 54, `OpFunctionParameter` 55, `OpFunctionCall` 57, `OpReturn` 253, `OpReturnValue` 254):**
  - Enforces `OpFunction` has exactly 4 operands, references a declared `OpTypeFunction` (not unknown or another type kind), and matches `OpTypeFunction`'s return type even for uncalled functions and entry points.
  - Enforces `OpFunctionParameter` appears only inside `OpFunction` before the first `OpLabel`, has exactly 2 operands, and matches `OpTypeFunction`'s parameter count and types in exact order (using a local `FnParamCheck` struct to satisfy `clippy::type_complexity`).
  - Enforces `OpFunctionCall` appears inside an active block (`in_function && in_block`), alongside existing callee/return/arg count/arg type checks.
  - Preserves `OpReturn` (void only) and `OpReturnValue` (non-void exact return type match) validation.

### 3. Exposed Duplicate Switch Case Bug (`dx12u_spirv.rs`, `lower.rs`, `entry430`)
- Running the strengthened validator across the full `al-shader` suite caught a real issue in `crates/al-shader/tests/entry430_samplegrad_lod_static_const_spvopt_fuzz.rs:993`: `let neg_case = -1 - (rng.range(3) as i32);` emitted `case -1: case -1:` when `rng.range(3) == 0`, which previously passed validation and emitted invalid SPIR-V containing duplicate `OpSwitch` case literal `4294967295`.
- Fixed `entry430` line 993 to `-2 - (rng.range(3) as i32)` so both negative cases are strictly distinct (`-2`/`-3`/`-4` vs `-1`).
- Added explicit `X3532` duplicate `case` value checks in `hlsl/lower.rs` (before emitting `OP_SWITCH`) and `hlsl/dx12u_spirv.rs` (while building `OP_SWITCH` operands) so duplicate HLSL `case` labels fail cleanly with a clear compile diagnostic instead of hitting `X3500` internal SPIR-V validation.

### 4. Tests and Fuzzing (`crates/al-shader/tests/entry525_dynvec_mat_write_switch_func_fuzz.rs`)
- `entry525_sm5_sm6_dynamic_vec_write_uses_all_lanes`: tests `v[idx] = ...`, `+=`, `-=`, `*=`, `/=` across `cs_5_0`, `cs_6_6`, `ps_5_0`, `ps_6_6`, and `vs_5_0`; asserts decoded SM5 `Movc` write masks cover all 4 lanes (`0x1`, `0x2`, `0x4`, `0x8`), lowered SPIR-V contains `OpIEqual` checks for lanes `0..4`, optimized SPIR-V keeps `OpSelect`, and modules are pre-opt/post-opt valid and double-opt byte-for-byte idempotent.
- `entry525_sm5_sm6_dynamic_matrix_row_elem_and_swizzle_writes`: tests `m[r] = row`, `m[r][c] = val`, `m[r][c] += ...`, `m[r][0] += ...`, `m[0][c] -= ...`, and `m[r].yz += ...` across `cs_5_0` and `cs_6_6`, checking `Movc` masks `0x1`, `0x2`, `0x4`, `0x8`, `0xF`, `OpIEqual` indices `0..4`, surviving `OpSelect`, and double-opt idempotency.
- `entry525_dx12u_dynamic_vec_and_mat_writes_emit_dynamic_access_chain`: tests dynamic vector/matrix/swizzle writes across `ms_6_5`, `as_6_5`, and `lib_6_5`, asserting non-constant `OpAccessChain` indexing, pre-opt/post-opt validation, and double-opt idempotency.
- `entry525_validator_op_switch_positive_and_negative`: positive 16-bit, 32-bit, and 64-bit (distinct high words sharing low word) tests plus 10 negative tests (float selector, int-vector selector, duplicate 32-bit/64-bit/masked-16-bit literals, undeclared default/case labels, cross-function label target, truncated 32-bit and 64-bit tails).
- `entry525_validator_fn_signature_positive_and_negative`: positive helper function call test plus 16 negative tests covering unknown/non-`OpTypeFunction` type, uncalled return mismatch, wrong `OpFunction` operand count, `OpFunctionParameter` after `OpLabel`, too few/many/mismatched parameters, `OpFunctionCall` outside block/bad target/return mismatch/arg count/arg type mismatch, `OpReturnValue` in void, `OpReturnValue` type mismatch, and `OpReturn` in non-void.
- `entry525_hlsl_duplicate_switch_case_rejected_cleanly`: asserts duplicate HLSL `case -1:` fails with `X3532` in both `cs_6_6` and `ms_6_5`.
- `entry525_deterministic_fuzz_2640_cases`: 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) combining dynamic vector/matrix writes, `switch` statements, and helper function calls; asserts pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification
- Full `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --tests --no-fail-fast -j 2`: all existing suites passed except `entry430` (duplicate `case -1:` caught by Rule A and fixed), plus `entry525` local variable shadow fixed (`v` renamed to `lv`).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 2`: **293 passed, 0 failed** (0.20s).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry430_samplegrad_lod_static_const_spvopt_fuzz -j 2`: **8 passed, 0 failed** (15.46s).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry525_dynvec_mat_write_switch_func_fuzz -j 2`: **7 passed, 0 failed** (21.48s, including all 2,640 fuzz cases).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly -j 2`: **1 passed, 0 failed** (0.00s).
- `cargo fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 code warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings, 9.08s).

## Scope
Only files under `crates/al-shader/` and `docs/devlog/entries/0525_shader_dynvec_mat_write_fix_and_switch_func_validator.md` were modified or added. `crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were untouched, with zero external crates added.
