# Entry 0571: `al-shader` SPIR-V Validator (`OpControlBarrier`/`OpMemoryBarrier`, `OpComposite*`, `OpAccessChain`) + HLSL Audit + 2,640-Case Fuzz

**Date:** 2026-12-22
**Branch:** `entry571-shader-validator-barriers-composites-accesschain-fuzz`
**Crate:** `crates/al-shader/`

## What Changed

We tightened `validate_spirv` in `crates/al-shader/src/spirv.rs` to catch three classes of malformed SPIR-V that previously slipped past validation, matching Khronos `spirv-val` behavior while staying 100% compatible with existing tests:

1. **Rule A (`OpControlBarrier` 224 and `OpMemoryBarrier` 225):**
   - Scope operands (execution scope and memory scope) must be 32-bit scalar integer `OpConstant` values (previously any integer width, including 64-bit, was accepted). The scope range stays `1..=4` to preserve existing Entry #515 validation tests (`ctrl_barrier_scope_zero`, `ctrl_barrier_scope_five`, `ctrl_barrier_neg_scope`, `mem_barrier_scope_zero`).
   - Memory semantics operands must be 32-bit scalar integer `OpConstant` values with only known SPIR-V memory semantics bits, non-negative values, and at most one ordering bit (`Acquire`, `Release`, `AcquireRelease`, or `SequentiallyConsistent`).

2. **Rule B (`OpCompositeConstruct` 80, `OpCompositeExtract` 81, `OpCompositeInsert` 82):**
   - `OpCompositeConstruct` now checks `array_length_ids` instead of `array_elem_types`, so `OpTypeRuntimeArray` is rejected as a composite construction target.
   - All existing vector lane-count/element-type, matrix column-count/column-type, fixed array length/element-type, struct member-count/member-type, literal index bounds, and extract/insert result/object type checks remain enforced.

3. **Rule C (`OpAccessChain` 65 and `OpInBoundsAccessChain` 66):**
   - Indexing into `OpTypeStruct` now requires a **32-bit** scalar integer `OpConstant` strictly less than the member count (previously 64-bit integer constants were accepted).
   - Pointer base, pointer result, identical storage class, scalar integer indices, bounds checks, and final walked pointee type equality remain enforced.

## HLSL Barrier & Composite Audit

Audited `crates/al-shader/src/hlsl/dx12u_spirv.rs` and `crates/al-shader/src/hlsl/intrinsics.rs`:
- All six barrier intrinsics (`GroupMemoryBarrierWithGroupSync`, `GroupMemoryBarrier`, `DeviceMemoryBarrierWithGroupSync`, `AllMemoryBarrierWithGroupSync`, `DeviceMemoryBarrier`, `AllMemoryBarrier`) already emit 32-bit `const_u32` scopes (`SCOPE_WORKGROUP` / `SCOPE_DEVICE`) and a single `MEM_SEM_ACQUIRE_RELEASE` ordering bit combined with valid memory flags.
- No lowering or emission bugs surfaced across the 2,640-case fuzz suite or existing `al-shader` suites.

## Tests Added

Added `crates/al-shader/tests/entry571_validator_barriers_composites_accesschain_fuzz.rs`:
- Positive and negative unit tests covering Rules A (13 negative cases), B (18 negative cases), and C (10 negative cases).
- A 2,640-case deterministic multi-stage fuzz suite (528 cases each across `cs_6_6`, `ps_6_6`, `vs_6_6`, `ms_6_5`, `lib_6_5`) covering nested structs, arrays, all four barrier forms in compute, and vector/matrix composite constructors through compile, `validate_spirv`, `optimize_spirv_with_stats`, post-opt `validate_spirv`, and optimizer idempotence.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-shader`: 100% passing across lib and integration suites (initial full run passed everything through `entry505`; after updating the `OpAccessChain` struct-index error message to preserve `entry508`'s expected substring `"must be a scalar integer OpConstant"`, `entry508` through `entry571` all passed 100%, including `entry571`'s 2,640-case fuzz in 6.88s).
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-shader --test entry571_validator_barriers_composites_accesschain_fuzz`: 4 passed (including 2,640-case fuzz).
