# Entry 0532: `al-shader` SPIR-V Validator Section Ordering and Decoration Hygiene

Date: 2026-12-21
Branch: `entry532-shader-validator-section-order-decorations-and-fuzz` (base `3822184`)

## Summary

Entry #532 strengthens `validate_spirv` in `crates/al-shader/src/spirv.rs` with two core Khronos `spirv-val` module-structure and decoration hygiene rules, updates four older hand-built test fixtures that violated the stricter layout rules, and adds a dedicated test and 2,640-case deterministic multi-stage fuzz suite.

## 1. Validator Rule A: Logical Module Section Ordering and Single `OpMemoryModel`

In `crates/al-shader/src/spirv.rs`, `validate_spirv` now tracks `max_section` and `memory_model_count` across the module instruction stream and enforces the Khronos SPIR-V logical section layout order:

1. `OpCapability` (17)
2. `OpExtension` (10)
3. `OpExtInstImport` (11)
4. `OpMemoryModel` (14), required to appear exactly once with 2 operands
5. `OpEntryPoint` (15), required to appear at least once
6. `OpExecutionMode` (16) / `OpExecutionModeId` (331)
7. Debug (`OpString` 7, `OpSourceExtension` 4, `OpSource` 3, `OpSourceContinued` 2, `OpName` 5, `OpMemberName` 6, `OpModuleProcessed` 330)
8. Annotations (`OpDecorate` 71, `OpMemberDecorate` 72, `OpDecorationGroup` 73, `OpGroupDecorate` 74, `OpGroupMemberDecorate` 75, `OpDecorateId` 332, `OpDecorateString` 5632, `OpMemberDecorateString` 5633)
9. Types, Constants, Global `OpVariable`s (`OpType*`, `OpConstant*`, `OpSpecConstant*`, module-scope `OpUndef`, module-scope `OpVariable`)
10. Functions (`OpFunction` .. `OpFunctionEnd`)

Highlights:
- Out-of-order global sections (such as `OpCapability` after `OpMemoryModel`, `OpEntryPoint` after `OpType*`, `OpDecorate` after `OpType*`, or any section 1-9 opcode after `OpFunctionEnd`) are rejected with explicit section diagnostics.
- Section 1-9 opcodes inside `OpFunction` (such as `OpTypeInt` or `OpDecorate`) are rejected, while `OpUndef` and `OpVariable` remain valid inside functions (and continue to obey existing entry-block and storage-class rules).
- Missing `OpMemoryModel`, duplicate `OpMemoryModel`, and missing `OpEntryPoint` are all rejected cleanly.
- `OpDecorationGroup` (73) is now tracked and bounds-checked as a result-ID instruction.

## 2. Validator Rule B: Decoration Target and Member-Index Hygiene

Also in `crates/al-shader/src/spirv.rs`, `validate_spirv` now expands `OpGroupDecorate` targets and checks:

- `OpMemberDecorate` (72): target ID must be a declared `OpTypeStruct`, with `member_index < struct_field_count` and at least 3 operands.
- `OpDecorate <id> ArrayStride <stride>` (6): requires 3 operands, `stride > 0`, and target must be `OpTypeArray`, `OpTypeRuntimeArray`, or `OpTypePointer`.
- `OpDecorate <id> Block` (2) / `BufferBlock` (3): target must be a declared `OpTypeStruct` (previously non-struct targets were skipped silently).
- `OpDecorate <id> Binding` (33) / `DescriptorSet` (34): target must be a module-scope `OpVariable` (never `StorageClass::Function` and never a non-variable ID).
- `OpDecorate <id> Location` (30): requires 3 operands and target must be a module-scope `OpVariable` in `Input`, `Output`, `RayPayloadKHR`, `IncomingRayPayloadKHR`, `CallableDataKHR`, `IncomingCallableDataKHR`, or `HitAttributeKHR` (never `Function`, `Uniform`, `StorageBuffer`, or non-variable IDs).

No emitter or optimizer bugs were exposed by either rule across the full `al-shader` suite or `al-rhi::cmd_translate::tests::pm4_bda_and_preclamp_spirv_modules_validate_cleanly`. Four older hand-built test fixtures that emitted non-compliant layouts were corrected:

- `crates/al-shader/src/dxil_sm66_dxr_tests.rs`: added missing `OpMemoryModel` in `entry333_ray_query_all_17_getters_survive_spv_opt_and_trace_ray_validation`.
- `crates/al-shader/src/spirv.rs`: moved `OpConstant` / `OpConstantTrue` out of `OpFunction` into the constants section in `validate_spirv_enforces_subgroup_capability_consistency` and `entry271_validate_spirv_all_equal_and_ray_query_extended_ops`.
- `crates/al-shader/src/spv_opt.rs`: moved `OpDecorate` / `OpMemberDecorate` before `OpType*` in `wave_subgroup_and_atomic_barrier_ops_are_never_csed_reordered_or_dced`.
- `crates/al-shader/tests/entry499_validator_block_term_localsize_cubearray_lod_fuzz.rs`: replaced `OpConstant` after `OpReturn` with `OpCopyObject` so the test continues exercising the post-terminator check rather than tripping the new section-order check.

## 3. Tests and Fuzz Suite (`crates/al-shader/tests/entry532_validator_section_order_decos_and_fuzz.rs`)

- **Rule A positive and negative tests:** verifies a valid module containing all 10 sections (including `OpExtInstImport`, `OpString`, `OpName`, `OpMemberName`, `OpModuleProcessed`, `OpDecorationGroup`, `OpGroupDecorate`, module-scope `OpUndef`, and function-scope `OpUndef`); rejects missing/duplicate `OpMemoryModel`, missing `OpEntryPoint`, `OpCapability` after `OpMemoryModel`, `OpExtension` after `OpExtInstImport`, `OpExtInstImport` after `OpMemoryModel`, `OpEntryPoint` after `OpType*`, `OpExecutionMode` after Debug, Debug after Annotations, `OpDecorate` after `OpType*`, `OpTypeInt` and `OpDecorate` inside `OpFunction`, and `OpTypeInt`/`OpDecorate`/global `OpVariable`/`OpUndef` after `OpFunctionEnd`.
- **Rule B positive and negative tests:** verifies valid `OpMemberDecorate`, `ArrayStride` (on `OpTypeArray`, `OpTypeRuntimeArray`, `OpTypePointer`), `Block`/`BufferBlock`, `Binding`/`DescriptorSet`, and `Location` (`Input`, `Output`, `RayPayloadKHR`); rejects non-struct and out-of-bounds `OpMemberDecorate`, zero and non-array/pointer `ArrayStride`, non-struct `Block`/`BufferBlock`, `Function` or non-variable `Binding`/`DescriptorSet` (including via `OpGroupDecorate`), and `Uniform`/`Function`/non-variable `Location`.
- **2,640-case deterministic fuzz suite:** 528 cases each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, exercising nested structs, arrays, cbuffers, wave ops, and atomics (on compute/mesh/amplification/raygen stages), asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`):**
  - Full `cargo test -p al-shader -j 4 --no-fail-fast`: 61 of 63 prior targets passed on the first run (including fuzz suites through Entry #528); the 5 failures were exclusively the 4 hand-built test fixtures listed above.
  - After updating those fixtures: `al-shader --lib` (293 passed, 0 failed), `entry499_validator_block_term_localsize_cubearray_lod_fuzz` (5 passed, 0 failed), and `entry532_validator_section_order_decos_and_fuzz` (5 passed, 0 failed, including all 2,640 fuzz cases).
  - `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly -j 4`: 1 passed, 0 failed (`0.00s`).
  - `cargo fmt -p al-shader -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 code warnings, `28.81s`).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-shader`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 warnings, `11.52s`).

## Scope and Files Changed

- `crates/al-shader/src/spirv.rs` (modified)
- `crates/al-shader/src/dxil_sm66_dxr_tests.rs` (modified)
- `crates/al-shader/src/spv_opt.rs` (modified)
- `crates/al-shader/tests/entry499_validator_block_term_localsize_cubearray_lod_fuzz.rs` (modified)
- `crates/al-shader/tests/entry532_validator_section_order_decos_and_fuzz.rs` (added)
- `docs/devlog/entries/0532_shader_validator_section_order_decos_and_fuzz.md` (added)

`crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.
