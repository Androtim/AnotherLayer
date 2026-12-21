# Entry #468: Hardened `OpAccessChain` Bounds Validation, 16-Bit Math/Storage Parity, `Texture1D`/`1DArray`/`3D` Parity, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry468-shader-validate-accesschain-bounds-dxil-sm66-cbuf-ms-fuzz` (base `09c351a`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0468_shader_accesschain_bounds_f16_tex1d_3d_parity_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Closed Entry #462's finding by hardening `validate_spirv` in `crates/al-shader/src/spirv.rs` to bounds-check constant `OpAccessChain` and `OpInBoundsAccessChain` indices across `OpTypeStruct` member counts, `OpTypeVector` components, `OpTypeMatrix` columns, `OpTypeArray` static lengths, and excess indices into non-composite types, and fixed Entry #461's `as_6_5` bitcode test builder GEP encoding. Fixed 16-bit float/integer arithmetic, negation, and math intrinsic lowering bugs uncovered across `lower.rs`, `intrinsics.rs`, and `dx12u_spirv.rs`, added `StorageBuffer16BitAccess` capability emission in `dx12u_spirv.rs` for 16-bit `StructuredBuffer`/`RWStructuredBuffer` elements, verified full `Texture1D`/`Texture1DArray`/`Texture3D` parity across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`), and added [entry468_accesschain_bounds_f16_tex1d_3d_parity_fuzz.rs](../../../crates/al-shader/tests/entry468_accesschain_bounds_f16_tex1d_3d_parity_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **`validate_spirv` `OpAccessChain` / `OpInBoundsAccessChain` Bounds Checking (`crates/al-shader/src/spirv.rs`, `crates/al-shader/tests/entry461_dx12u_nonuniform_getdims_dxil_mesh_opt_fuzz.rs`)**:
   - Tracked `int_signedness`, `matrix_types`, `array_length_ids`, `raw_int_consts` (`OpConstant` 16/32/64-bit and `OpConstantNull`), and `pending_access_chain_checks`.
   - Walks each `OpAccessChain` / `OpInBoundsAccessChain` chain from the base pointer's pointee type and rejects negative or out-of-bounds constant indices into `OpTypeStruct` (against member count), `OpTypeVector` (component count), `OpTypeMatrix` (column count), and `OpTypeArray` (known non-negative static length).
   - Rejects excess indices that attempt to index through non-composite types (catching Entry #461/#462's buggy `[0, 32, 0]` chain into `struct.Payload { i32, f32 }`).
   - Fixed Entry #461's `as_6_5` bitcode test `FUNC_CODE_INST_GEP` encoding to use `elem_ty = 3` (`struct.Payload`) and remove the extra `2` type words before backward-referenced index operands.

2. **HLSL 16-Bit Float/Integer Parity and Strict Capability Gating (`crates/al-shader/src/hlsl/lower.rs`, `crates/al-shader/src/hlsl/intrinsics.rs`, `crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - **`lower.rs`**: Added `ScalarTy::Float16` to the floating-point arms of `UnaryOp::Neg`, `emit_binary` (`Add`, `Sub`, `Mul`, `Div`, `Rem`, `Lt`, `Gt`, `Ge`, `Le`, `Eq`, `Ne`), and compound assignment (`Add`, `Sub`, `Mul`, `Div`, `Rem`) so `float16_t` operations no longer fall through into integer opcodes.
   - **`intrinsics.rs`**: Added `ScalarTy::Float16` to `emit_dot`, `ScalarTy::Float16`/`ScalarTy::Int16` to `min`/`max`, `clamp`, and `mad`/`fma` so they emit float/signed ops instead of unsigned integer ops.
   - **`dx12u_spirv.rs`**: Added `CAP_STORAGE_BUFFER_16BIT_ACCESS` (`4433`) and `ty_contains_16bit`, emitting `OpCapability StorageBuffer16BitAccess` strictly when a regular or bindless `StructuredBuffer`/`RWStructuredBuffer` contains 16-bit elements. Added `ScalarTy::Float16` to `UnaryOp::Neg` (`OP_F_NEGATE`), `abs` (`GLSL_F_ABS`), `min` (`GLSL_F_MIN`), `max` (`GLSL_F_MAX`), and `clamp` (`GLSL_F_CLAMP`), added `ScalarTy::Int16` to `min`/`max`/`clamp` (`GLSL_S_*`), and added `ScalarTy::Int16`/`ScalarTy::Uint16` to integer `mad`.
   - Verified `min16float`/`min16int`/`min16uint`-only shaders emit zero `Float16`/`Int16`/`StorageBuffer16BitAccess` capabilities across all 5 stages, explicit `float16_t` emits `Float16` (+ `StorageBuffer16BitAccess` for buffers) without `Int16` on `ms_6_5`/`as_6_5`/`lib_6_5`, and explicit `int16_t`/`uint16_t` emits `Int16` (+ `StorageBuffer16BitAccess` for buffers) without `Float16`.

3. **`Texture1D` / `Texture1DArray` / `Texture3D` Full Parity (`sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Verified full `Sample`, `SampleLevel`, `SampleGrad`, `SampleBias`, `Load`, and `GetDimensions` (base and `(mip, ..., levels)` overloads) parity across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` with `OpCapability Sampled1D`, `OpCapability ImageQuery`, `OpImageFetch`, `OpImageQuerySizeLod`, `OpImageQueryLevels`, and explicit/implicit sample opcodes.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- New tests in `crates/al-shader/tests/entry468_accesschain_bounds_f16_tex1d_3d_parity_fuzz.rs`:
  - `entry468_validate_spirv_accesschain_bounds_negative_and_positive`: PASS (11 negative bounds/excess-index cases + 6 positive valid cases + Entry #461/#462 buggy `as_6_5` GEP regression rejected).
  - `entry468_float16_min16_parity_and_strict_cap_gating_all_5_stages`: PASS (`min16*`, `float16_t`, and `int16_t`/`uint16_t` across all 5 stages).
  - `entry468_tex1d_1darray_3d_full_sample_load_getdims_parity_all_5_stages`: PASS (all 6 methods across 3 texture dimensions and all 5 stages).
  - `entry468_deterministic_fuzz_2640_cases`: PASS (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **539 passed, 0 failed, 0 ignored** (535 existing + 4 new Entry #468 tests including 2,640 fuzz cases).
- Policy token and em dash scan across diff, new test, and devlog: 0 hits.
