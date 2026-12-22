# Entry 0563: Shader Validator Checks for Atomics, Subgroup Ops, and Image Operands

- **Date:** 2026-12-22
- **Phase / Milestone:** Phase 2 / Shader Translator (`al-shader`)
- **Branch:** `entry563-shader-validator-atomics-group-image-operands-fuzz`
- **External crates added:** 0

## What Changed

We tightened `validate_spirv` in `crates/al-shader/src/spirv.rs` to match Khronos `spirv-val` across three instruction families, audited HLSL emission against the stricter rules, and added unit tests plus a 2,640-case multi-stage fuzz suite.

1. **Rule A (`OpAtomic*` storage class, scope, and memory semantics):**
   - Pointer operands must use an atomic-eligible storage class (`Workgroup`, `CrossWorkgroup`, `Generic`, `Uniform`, `Image`, `StorageBuffer`, or `PhysicalStorageBuffer`).
   - Scope operands must be 32-bit scalar integer constants with values in `0..=6`.
   - Memory semantics operands (and the `Unequal` semantics operand on `OpAtomicCompareExchange`) must be 32-bit scalar integer constants with valid bits only, at most one ordering bit among `Acquire`, `Release`, `AcquireRelease`, and `SequentiallyConsistent`, and no forbidden bits (`OpAtomicLoad` and `Unequal` reject `Release` and `AcquireRelease`; `OpAtomicStore` rejects `Acquire` and `AcquireRelease`).
2. **Rule B (`OpGroupNonUniform*` scope and capability checks):**
   - Added `OpGroupNonUniformLogicalAnd` (362), `OpGroupNonUniformLogicalOr` (363), and `OpGroupNonUniformLogicalXor` (364), enforcing scalar/vector bool result and value matching plus `GroupNonUniformArithmetic` (63).
   - Added `GroupNonUniformClustered` (67) tracking and enforcement whenever a subgroup arithmetic or logical instruction supplies a `ClusterSize` operand or uses `ClusteredReduce` (3).
   - Kept existing `Scope::Subgroup` (3) and capability checks across `61..=68`.
3. **Rule C (`OpImage*` image-operand mask hygiene):**
   - Extended image-operand mask parsing and checks to `OpImageFetch` (95), `OpImageRead` (98), and `OpImageWrite` (99) alongside `OpImageSample*`, `OpImageGather`, and `OpImageDrefGather`.
   - Rejected mutually exclusive mask combinations (`Bias` + `Lod`, `Bias` + `Grad`, `Grad` + `Lod`, `ConstOffset` + `Offset`, and `MinLod` + `Lod`).
   - Rejected truncated trailing operands for `Bias`, `Lod`, `Grad` (2 IDs), `ConstOffset`, `Offset`, `ConstOffsets`, `Sample`, and `MinLod`, and verified operand types (`Bias` scalar float, `Lod` scalar float or scalar int for `OpImageFetch`, `Grad` matching float scalars/vectors, `Offset` int scalar or `ivec2`/`ivec3`, `ConstOffsets` constant, `Sample` scalar int).

## Tests Updated & Added

- Updated two existing synthetic tests that deliberately used invalid SPIR-V:
  - `spirv::tests::entry304_validate_spirv_checks_min_lod_and_int64_atomics`: split valid `Offset + MinLod` (`0x10 | 0x80`) from the rejected `ConstOffset + Offset + MinLod` (`0x08 | 0x10 | 0x80`) case.
  - `crates/al-shader/tests/entry430_samplegrad_lod_static_const_spvopt_fuzz.rs`: moved the synthetic `OpAtomicFAddEXT` variable from `StorageClass::Function` (7) to `StorageClass::Workgroup` (4).
- Added `crates/al-shader/tests/entry563_validator_atomics_group_image_operands_fuzz.rs`:
  - Positive and negative unit tests for Rules A, B, and C.
  - 2,640 deterministic multi-stage fuzz shaders (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` raygeneration) exercising `Interlocked*`, `Wave*`, and textured `SampleLevel` / `SampleGrad` / `SampleBias` / `Load` paths through compile, pre-opt `validate_spirv`, `optimize_spirv_with_stats`, post-opt `validate_spirv`, and double-opt byte-for-byte idempotence.

## Verification

- `spirv-val` is not installed on Windows or WSL in this environment, so verification ran against `validate_spirv` and the optimizer.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):**
  - `cargo fmt --all -- --check`: pass.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-shader`: 293/293 lib tests pass and all integration test suites pass (including `entry430` 8/8 and `entry563` 4/4 with all 2,640 fuzz cases).
  - `cargo run -p xtask -- policy`: pass.
  - `cargo run -p xtask -- devlog-check`: pass.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-shader --test entry563_validator_atomics_group_image_operands_fuzz`: 4 passed, 0 failed in 5.87s.
