# Entry 0543: `al-shader` Cross-Function SSA Scope, Image Query / `NonUniform` Validator Hygiene, `GetDimensions` Audit, and Fuzz Suite

Date: 2026-12-21
Branch: `entry543-shader-validator-ssa-scope-imgquery-getdims-fuzz` (base `e0579f1`)

## Summary

Entry #543 strengthens `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` hygiene rule groups (Rule A for cross-function SSA scope and entry-block `OpVariable` placement; Rule B for `OpSampledImage`, `OpImage`, image query opcodes, and `NonUniform` capability hygiene), audits `GetDimensions(...)` across all texture and buffer resource types in SM5/SM6 (`crates/al-shader/src/hlsl/intrinsics.rs`) and DX12U (`crates/al-shader/src/hlsl/dx12u_spirv.rs`), fixes five real DX12U `GetDimensions` arity bugs, and adds a dedicated test and 2,640-case deterministic multi-stage fuzz suite.

## 1. Validator Rule A: Cross-Function SSA Scope and Entry-Block `OpVariable` Hygiene

- **Cross-function SSA scope (new):** Added `id_owner_fn` (mapping every function-local result ID, including `OpFunctionParameter`, `OpLabel`, `OpVariable`, and in-function instructions, excluding `OpFunction` itself, to its enclosing function ID) and `pending_fn_operand_uses`. A deferred pass rejects any instruction inside function `F` that references a function-local SSA ID owned by a different function `G != F`, catching both backward and forward cross-function references across arithmetic, loads/stores, `OpPhi`, `OpFunctionCall` arguments, `OpVariable` initializers, `OpSampledImage`, `OpImage`, image sample/fetch/gather/read/write ops, image query ops, atomics, barriers, subgroup ops, ray query ops, mesh ops, and GLSL ext insts.
- **Entry-block `OpVariable` hygiene (verified):** Confirmed existing enforcement rejects `OpVariable` with `StorageClass::Function` outside an `OpFunction`, outside an `OpLabel` block, in any non-entry block (`fn_block_index != 1`), or after any non-`OpVariable` instruction in block 0 (allowing interleaved `OpLine` and `OpNoLine`).

Zero emitter, optimizer, or existing test fixture issues were triggered across the entire `al-shader` suite or `al-rhi::cmd_translate::tests::pm4_bda_and_preclamp_spirv_modules_validate_cleanly`.

## 2. Validator Rule B: `OpSampledImage`, `OpImage`, Image Query, and `NonUniform` Hygiene

- Added `OP_IMAGE_QUERY_SIZE_LOD` (103), `OP_IMAGE_QUERY_SIZE` (104), `OP_IMAGE_QUERY_LOD` (105), `OP_IMAGE_QUERY_LEVELS` (106), and `OP_IMAGE_QUERY_SAMPLES` (107) constants, `sampler_types` tracking (`OpTypeSampler`), and extended `image_types` to store `(dim, arrayed, ms, sampled, sampled_ty)`.
- **`OpSampledImage` (86):** requires exact 4 operands; `Image` operand must resolve to `OpTypeImage`, `Sampler` operand must resolve to `OpTypeSampler`, and result type must be `OpTypeSampledImage` wrapping that exact `OpTypeImage`.
- **`OpImage` (100):** requires exact 3 operands; operand must resolve to `OpTypeSampledImage`, and result type must be its exact underlying `OpTypeImage`.
- **`OpImageQuerySizeLod` (103):** requires exact 4 operands, `OpTypeImage` operand, `MS == 0`, `Dim` in `{1D, 2D, 3D, Cube}` (rejecting `Rect`, `Buffer`, and `SubpassData`), scalar `OpTypeInt` `Lod`, and scalar/vector `OpTypeInt` result with exact dimensionality (`base_dim + arrayed`).
- **`OpImageQuerySize` (104):** requires exact 3 operands, `OpTypeImage` operand, `Dim != SubpassData`, and scalar/vector `OpTypeInt` result with exact dimensionality (`base_dim + arrayed`).
- **`OpImageQueryLevels` (106):** requires exact 3 operands, `OpTypeImage` operand, rejects `Dim::Buffer` and `Dim::SubpassData`, and requires scalar `OpTypeInt` result.
- **`OpImageQuerySamples` (107):** requires exact 3 operands, `OpTypeImage` operand with `MS == 1`, and scalar `OpTypeInt` result.
- **`OpDecorate <id> NonUniform` (5300):** rejects extra operands (`ops.len() != 2`) and enforces `OpCapability ShaderNonUniform` (5301) and `SPV_EXT_descriptor_indexing` via the existing `uses_non_uniform_descriptors` check.

## 3. `GetDimensions` Audit (`hlsl/intrinsics.rs`, `hlsl/dx12u_spirv.rs`)

Audited `GetDimensions(...)` across `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture2DMS`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `RWTexture2D`, `RWTexture3D`, `Buffer`, and `RWBuffer` (plus `ByteAddressBuffer` and `StructuredBuffer`) in SM5/SM6 and DX12U backends.

- SM5/SM6 (`intrinsics.rs` -> `sm5_spirv.rs`): `emit_resinfo_get_dimensions` and `emit_bufinfo_get_dimensions` already enforce exact arities and emit valid `OpImageQuerySizeLod`, `OpImageQuerySize`, `OpImageQueryLevels`, and `OpImageQuerySamples` instructions.
- DX12U (`dx12u_spirv.rs`): fixed five real missing/loose arity checks that could either panic on missing arguments or silently drop extra arguments:
  1. Non-MS `Texture*.GetDimensions`: now requires `args.len() == sc || args.len() == sc + 2`, returning `X3013` instead of panicking on `&args[base_idx + ci]` when too few arguments are passed or ignoring extra arguments.
  2. `RWTexture*.GetDimensions`: now matches `method == "GetDimensions"` directly and enforces `args.len() == cc` (`X3013`) instead of `args.len() >= cc`.
  3. `Buffer.GetDimensions` / `RWBuffer.GetDimensions`: now enforces `args.len() == 1` (`X3013`) instead of `!args.is_empty()`.
  4. `ByteAddressBuffer.GetDimensions` / `RWByteAddressBuffer.GetDimensions`: now enforces `args.len() == 1` (`X3013`) instead of `!args.is_empty()`.
  5. `StructuredBuffer.GetDimensions` / `RWStructuredBuffer.GetDimensions`: now enforces `args.len() == 2` (`X3014`) instead of `args.len() >= 2`.

## 4. Tests and Fuzz Suite (`crates/al-shader/tests/entry543_validator_ssa_imgquery_getdims_fuzz.rs`)

- **Rule A positive and negative tests:** valid multi-function module with parameter, entry-block `OpVariable` interleaved with `OpLine`/`OpNoLine`, and `OpFunctionCall`; rejects backward cross-function value ref, forward cross-function value ref, cross-function parameter ref, cross-function `OpVariable` ref, `Function` `OpVariable` after non-`OpVariable` in entry block, and `Function` `OpVariable` in block #2.
- **Rule B positive and negative tests:** valid `OpSampledImage`, `OpImage`, `OpImageQuerySizeLod` (`1D`, `2D`, `2DArray`, `3D`, `Cube`), `OpImageQuerySize` (`Buffer`, `Rect`), `OpImageQueryLevels`, `OpImageQuerySamples`, and `NonUniform` with `ShaderNonUniform`; rejects wrong arities, wrong operand/result types, mismatched `OpTypeSampledImage` wrapping, `MS == 1` / `Buffer` / `SubpassData` / float `Lod` / wrong vector width on `OpImageQuerySizeLod`, float result on `OpImageQuerySize`, `Buffer` / `SubpassData` / vector result on `OpImageQueryLevels`, `MS == 0` on `OpImageQuerySamples`, and `NonUniform` without `ShaderNonUniform`.
- **Cross-stage `GetDimensions` test:** exercises all 12 resource types (`Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture2DMS`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `RWTexture2D`, `RWTexture3D`, `Buffer`, `RWBuffer`) across `cs_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, asserting pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotent, plus negative arity error checks on both SM6 (`cs_6_6`) and DX12U (`ms_6_5`).
- **2,640-case deterministic fuzz suite:** 528 cases each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` exercising `GetDimensions` across texture and buffer types with optional mip overloads and branches, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`):**
  - `cargo test -p al-shader` + `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 68 test binaries (including doc-tests), 656 passed, 0 failed (`pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed).
  - `cargo test -p al-shader --test entry543_validator_ssa_imgquery_getdims_fuzz`: 4 passed, 0 failed (`5.48s`, including all 2,640 fuzz cases).
  - `cargo fmt -p al-shader -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 code warnings).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-shader`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 warnings, `0.50s`).

## Scope and Files Changed

- `crates/al-shader/src/spirv.rs` (modified)
- `crates/al-shader/src/hlsl/dx12u_spirv.rs` (modified)
- `crates/al-shader/tests/entry543_validator_ssa_imgquery_getdims_fuzz.rs` (added)
- `docs/devlog/entries/0543_shader_validator_ssa_imgquery_getdims_fuzz.md` (added)

`crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.
