# Entry 0540: `al-shader` SPIR-V Type, `OpCopyObject`/`OpVectorShuffle` Validator Hygiene, Bitcast/Raw-Buffer Audit, and Fuzz Suite

Date: 2026-12-21
Branch: `entry540-shader-validator-types-shuffle-bab-and-fuzz` (base `2ed9873`)

## Summary

Entry #540 strengthens `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` hygiene rule groups (Rule A for pointer, function, struct, image, and sampled-image types; Rule B for `OpCopyObject` and `OpVectorShuffle`), audits `asfloat`/`asint`/`asuint`/`f16tof32`/`f32tof16`/`mad`/`rcp`/`rsqrt` and `ByteAddressBuffer` (`Load`/`Load2`/`Load3`/`Load4`/`Load<T>` and `Store`/`Store2`/`Store3`/`Store4`/`Store<T>`) across SM5/SM6 and DX12U backends, fixes two real DX12U backend bugs in `crates/al-shader/src/hlsl/dx12u_spirv.rs`, and adds a dedicated test and 2,640-case deterministic multi-stage fuzz suite.

## 1. Validator Rule A: Pointer, Function, Struct, Image, and SampledImage Type Hygiene

Added `declared_type_ids` tracking across all type-declaring opcodes (excluding `OpTypeForwardPointer`, which only forward-declares a pointer ID defined later by `OpTypePointer`) and deferred validation passes in `crates/al-shader/src/spirv.rs`:

- `OpTypePointer` (32): pointee type must be a declared type and never `OpTypeFunction`.
- `OpTypeFunction` (33): return type and every parameter type must be declared types and never `OpTypeFunction`.
- `OpTypeStruct` (30): every member type must be a declared type (never `OpTypeVoid` or `OpTypeFunction`), and `OpTypeRuntimeArray` is only permitted as the last member of a struct.
- `OpTypeImage` (25): requires at least 8 operands; `SampledType` must be `OpTypeFloat`, `OpTypeInt`, or `OpTypeVoid`; `Dim` must be in `0..=6`; and `Sampled` must be `0`, `1`, or `2`.
- `OpTypeSampledImage` (27): requires exactly 2 operands, and the wrapped type must be `OpTypeImage`.

Zero emitter, optimizer, or existing test fixture issues were triggered across the entire `al-shader` suite or `al-rhi::cmd_translate::tests::pm4_bda_and_preclamp_spirv_modules_validate_cleanly`.

## 2. Validator Rule B: `OpCopyObject` and `OpVectorShuffle` Hygiene

- `OpCopyObject` (83): added exact operand count validation (`3` operands) and a deferred check verifying that the operand has a known type and that the result type exactly equals the operand type.
- `OpVectorShuffle` (79): audited the existing deferred check pass in `crates/al-shader/src/spirv.rs`, which verifies that `Vector 1`, `Vector 2`, and the result type are `OpTypeVector` with matching scalar component types (whose scalar kind and width are enforced by `pending_vec_type_checks`), that the literal selector count matches the result vector width, and that every selector not equal to `0xFFFF_FFFF` (undef) is strictly less than `vec1_len + vec2_len`. Added explicit positive and negative tests for all failure modes and valid `0xFFFF_FFFF` undef selectors.

## 3. Intrinsic and `ByteAddressBuffer` Audit (`lower.rs`, `intrinsics.rs`, `dx12u_spirv.rs`)

Audited `asfloat`, `asint`, `asuint`, `f16tof32`, `f32tof16`, `mad`, `rcp`, `rsqrt`, and `ByteAddressBuffer` / `RWByteAddressBuffer` (`Load`/`Load2`/`Load3`/`Load4`/`Load<T>` and `Store`/`Store2`/`Store3`/`Store4`/`Store<T>`) across SM5/SM6 and DX12U backends.

Two real bugs were found and fixed in `crates/al-shader/src/hlsl/dx12u_spirv.rs`:

1. **`asfloat`/`asint`/`asuint` emitting invalid `OpBitcast`:** The 1-argument bitcast path only rejected `double`, allowing `bool`, 16-bit scalars/vectors (`half`/`float16_t`/`int16_t`/`uint16_t`), 64-bit integers (`int64_t`/`uint64_t`), matrices (where `vec_elem_ty` returned `None`, collapsing to scalar width `1`), and wrong argument counts to emit invalid `OpBitcast` instructions (or panic on missing arguments). It now requires exactly 1 argument and rejects non-scalar/non-vector types, matrices, and non-32-bit scalar kinds with clean `X3013` compile errors.
2. **`ByteAddressBuffer.Load*` and `RWByteAddressBuffer.Store*` missing arity checks:** `Load`/`Load2`/`Load3`/`Load4` and `Store`/`Store2`/`Store3`/`Store4` indexed directly into `args[0]`/`args[1]`, risking panics on malformed calls. They now return clean `X3013` compile errors when argument counts are not `1` (for `Load*`) or `2` (for `Store*`).

## 4. Tests and Fuzz Suite (`crates/al-shader/tests/entry540_validator_types_shuffle_bab_and_fuzz.rs`)

- **Rule A positive and negative tests:** valid pointer, function signature, struct with trailing runtime array, images across `SampledType` (float/int/void), `Dim` (`0..=6`), and `Sampled` (`0..=2`), and `OpTypeSampledImage`; rejects `OpTypePointer` to undeclared ID or `OpTypeFunction`, `OpTypeFunction` returning or taking undeclared ID or `OpTypeFunction`, `OpTypeStruct` containing undeclared member, `OpTypeVoid`, `OpTypeFunction`, or non-final `OpTypeRuntimeArray`, `OpTypeImage` with fewer than 8 operands, invalid `SampledType` (`OpTypeBool`), invalid `Dim` (`7`), or invalid `Sampled` (`3`), and `OpTypeSampledImage` with wrong arity (`1`/`3`) or wrapping `OpTypeFloat`/`OpTypeSampler`.
- **Rule B positive and negative tests:** valid `OpCopyObject` and `OpVectorShuffle` (including `vec2 + vec3 -> vec4` and `0xFFFF_FFFF` undef selector); rejects `OpCopyObject` wrong arity (`2`/`4`) and type mismatch, and `OpVectorShuffle` non-vector result, non-vector `Vector1`/`Vector2`, component type mismatch, selector count mismatch, and out-of-bounds selectors (`4` and `0xFFFF_FFFE`).
- **Cross-stage bitcast, half-pack, math, and `ByteAddressBuffer` test:** exercises `asfloat`/`asint`/`asuint`/`f16tof32`/`f32tof16`/`mad`/`rcp`/`rsqrt` plus `Load`/`Load2`/`Load3`/`Load4`/`Load<T>` and `Store`/`Store2`/`Store3`/`Store4`/`Store<T>` across `cs_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, asserting pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotent. Also verifies clean compile-error rejection on `ms_6_5` for `asfloat(true)`, `asuint(float2x2)`, `asint(uint64_t)`, `asfloat(float16_t)`, `g_src.Load()`, and `g_dst.Store2(0u)`.
- **2,640-case deterministic fuzz suite:** 528 cases each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` combining swizzles, bitcasts, half conversions, `mad`, `rcp`, `rsqrt`, branches, and raw buffer loads/stores, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`):**
  - `cargo test -p al-shader` + `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 67 test binaries (including doc-tests), 652 passed, 0 failed (`pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed).
  - `cargo test -p al-shader --test entry540_validator_types_shuffle_bab_and_fuzz`: 4 passed, 0 failed (`20.41s`, including all 2,640 fuzz cases).
  - `cargo fmt -p al-shader -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 code warnings, `18.84s`).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-shader`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 warnings, `9.60s`).

## Scope and Files Changed

- `crates/al-shader/src/spirv.rs` (modified)
- `crates/al-shader/src/hlsl/dx12u_spirv.rs` (modified)
- `crates/al-shader/tests/entry540_validator_types_shuffle_bab_and_fuzz.rs` (added)
- `docs/devlog/entries/0540_shader_validator_types_shuffle_bab_and_fuzz.md` (added)

`crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.
