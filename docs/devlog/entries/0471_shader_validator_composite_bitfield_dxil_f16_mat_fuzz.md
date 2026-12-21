# Entry #471: Composite/Bitfield Validator Hardening, DXIL SM 6.6 `f16`/`Tex1D`/`3D` Fixes, Non-Square Matrix & Nested Struct Constructor Parity, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry471-shader-dxil-sm66-tex1d-3d-f16-cbuf-spvopt-validator-fuzz` (base `c56ff25`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0471_shader_validator_composite_bitfield_dxil_f16_mat_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Hardened `validate_spirv` in `crates/al-shader/src/spirv.rs` with static literal-index bounds and type checks for `OpCompositeExtract` and `OpCompositeInsert`, and tightened `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract` to require known scalar integer `Offset` and `Count` operands. Fixed binary DXIL SM 6.6 `f16` math return-type conversion bugs and non-fragment `Sample`/`SampleBias` `MinLod` clamping in `crates/al-shader/src/dxil.rs`. Fixed non-square matrix casts, arithmetic, `mul`, `transpose`, `determinant`, and nested struct / array-of-struct constructor parity bugs across `crates/al-shader/src/hlsl/lower.rs` and `crates/al-shader/src/hlsl/dx12u_spirv.rs`. Added [entry471_validator_composite_bitfield_dxil_f16_mat_fuzz.rs](../../../crates/al-shader/tests/entry471_validator_composite_bitfield_dxil_f16_mat_fuzz.rs) covering validator negative/positive cases, binary DXIL `f16`/`i16`/`Texture1D`/`1DArray`/`3D`, 5-stage non-square matrix and nested struct parity, and 2,640 deterministic fuzz cases.

## Changes

1. **Hardened `validate_spirv` (`crates/al-shader/src/spirv.rs`)**:
   - Added `CompositeCheck` and `pending_composite_checks` for `OpCompositeExtract` and `OpCompositeInsert`, validating operand counts, bounds-checking literal indices against `OpTypeStruct`, `OpTypeVector`, `OpTypeMatrix`, and `OpTypeArray`, rejecting indexing into non-composite types, and checking result type and inserted-object type equality.
   - Tightened `pending_bitfield_checks` on `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract` to reject both non-scalar-integer types and unknown-type operand IDs for `Offset` and `Count`, with explicit opcode names in error messages.
   - All 539 existing `al-shader` tests passed cleanly under the strengthened validator checks.

2. **Binary DXIL SM 6.6 Hardening (`crates/al-shader/src/dxil.rs`)**:
   - Converted `f32` intermediate results back to `spv_ty` via `bitcast_to` (emitting `OpFConvert` when `ret_ty` is `half`) in `DXOP_DOT2`/`DXOP_DOT3`/`DXOP_DOT4`, `DXOP_SATURATE`, `DXOP_DERIV_COARSE_X`/`DXOP_DERIV_FINE_X`/`DXOP_DERIV_COARSE_Y`/`DXOP_DERIV_FINE_Y`, `DXOP_LOG`, unary `GLSL.std.450` math ops (`DXOP_COS` through `DXOP_FABS`), and `DXOP_FMAX`/`DXOP_FMIN`. Previously these inserted `t_f32` SPIR-V IDs labeled as `t_f16` in `val_map`.
   - Matched HLSL source lowering (`dx12u_spirv.rs`) on non-fragment `DXOP_SAMPLE` and `DXOP_SAMPLE_BIAS`: when a non-undef `MinLod` clamp operand is present, clamp explicit `Lod` with `GLSL_N_MAX` instead of dropping the clamp or combining `MinLod` with `Lod`.

3. **Non-Square Matrix & Nested Struct / Array-of-Struct Constructor Parity (`crates/al-shader/src/hlsl/lower.rs`, `crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - **`lower.rs`**: Added `"determinant"` to `infer_expr_ty` (`Some(Ty::Scalar(ScalarTy::Float))`). Added `ty_init_scalar_count` and fixed `eval_init_from_cursor` brace-elision unwrapping so `struct Outer { Inner arr[2]; }; Outer o = { { 1.0, 2.0 }, { 3.0, 4.0 } };` no longer swallows `{ 1.0, 2.0 }` as the entire array and drops `{ 3.0, 4.0 }`.
   - **`dx12u_spirv.rs`**:
     - Added `OP_TRANSPOSE` (84) and `GLSL_DETERMINANT` (33).
     - Added `Ty::Mat -> Ty::Mat` (truncation, element cast, layout flag change) and `Ty::Scalar -> Ty::Mat` broadcast to `coerce_val`.
     - Added `ExprKind::Cast(ty, InitList)` handling to match `lower.rs`.
     - Added fallback flattening in `construct_from_list` for `Ty::Struct` and `Ty::Array` when `elems.len()` matches field/array count but contains bare scalar/vector expressions instead of matching composite values.
     - Fixed `OpMatrixTimesMatrix` output dimensions (`r1 x c2`, not `l.ty`), added operand coercion, and added `Scalar * Mat`.
     - Added component-wise `Mat` `Add`, `Sub`, `Div`, and `Rem` preserving `Ty::Mat` (caught by `mul(gM23 + bcast + zmat, gM34)` during parity testing).
     - Implemented `"transpose"` (via `OpTranspose` for float/half/double matrices and extract/construct for integer/bool matrices) and `"determinant"` (via `GLSL.std.450 Determinant` for square matrices, rejecting non-square matrices with `X3017`).

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- New tests in `crates/al-shader/tests/entry471_validator_composite_bitfield_dxil_f16_mat_fuzz.rs`:
  - `entry471_validate_spirv_composite_bounds_negative_and_positive`: PASS (11 negative bounds/type-mismatch cases + 6 positive valid cases).
  - `entry471_validate_spirv_bitfield_scalar_int_offset_count`: PASS (7 negative vector/float/bool/unknown-ID cases + 4 positive scalar/vector-base cases).
  - `entry471_dxil_sm66_f16_i16_math_and_buffer_loads`: PASS (compute + pixel SM 6.6 binary DXIL `f16`/`i16` unary/binary/tertiary/dot2/deriv math and 16-bit `rawBufferLoad`/`rawBufferStore`, pre-opt/post-opt/double-opt).
  - `entry471_dxil_sm66_tex1d_1darray_3d_sample_variants_and_calclod`: PASS (pixel + compute SM 6.6 binary DXIL `Texture1D`/`Texture1DArray`/`Texture3D` `Sample`/`SampleBias`/`SampleLevel`/`SampleGrad`/`CalculateLevelOfDetail`, folded `MinLod` clamp without forbidden `0x80` bit on compute, plus HLSL `ps_6_6` cross-check).
  - `entry471_nonsquare_matrix_and_nested_struct_ctor_parity_all_5_stages`: PASS (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`, plus negative non-square `determinant` rejection).
  - `entry471_deterministic_fuzz_2640_cases`: PASS (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: 539 existing passed, 0 failed in full run (`544 passed, 1 failed` before updating the post-`spv_opt` folded `MinLod` assertion in `entry471_dxil_sm66_tex1d_1darray_3d_sample_variants_and_calclod`), followed by `cargo test -p al-shader --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --quiet`: **6 passed, 0 failed** (545/545 total, zero library changes between runs).
- Policy token and em dash scan across diff, new test, and devlog: 0 hits.
