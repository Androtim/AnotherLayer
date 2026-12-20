# Entry #446: Binary DXIL Inline RayQuery Hardening, MSAA/Coverage/Depth Parity, `spv_opt` Soundness Audit, and 2,640 Fuzz Cases

- Date: 2026-12-20
- Branch: `entry446-shader-dxil-sm66-rayquery-inline-mesh-cbuf-struct-opt-fuzz` (base `df55563`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0446_shader_dxil_rayquery_msaa_coverage_depth_opt_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Audited and validated binary DXIL SM 6.5 inline `RayQuery` lowering across `cs_6_5`, `ps_6_5`, and `ms_6_5` against HLSL source lowering, closed the `Texture2DMS` / `Texture2DMSArray` `Load` offset and argument-validation gaps in `dx12u_spirv.rs` for full parity with `intrinsics.rs` / `sm5_spirv.rs`, confirmed `spv_opt.rs` soundness across RayQuery, sparse gather, 64-bit atomics, `SampleMask`, conservative depth execution modes, and `WaveMultiPrefix*` loops (adding mutating `OpRayQuery*KHR` opcodes to the local memory barrier list), and added [entry446_dxil_rayquery_msaa_coverage_depth_opt_fuzz.rs](../../../crates/al-shader/tests/entry446_dxil_rayquery_msaa_coverage_depth_opt_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **Binary DXIL SM 6.5 inline `RayQuery` audit and validation (`dxil.rs`)**:
   - Verified all 14 target intrinsics (`dx.op.allocateRayQuery`, `rayQuery_TraceRayInline`, `rayQuery_Proceed`, `rayQuery_CommittedStatus`, `rayQuery_CandidateType`, `rayQuery_CommittedRayT`, `rayQuery_CommittedTriangleBarycentrics`, `rayQuery_CommitNonOpaqueTriangleHit`, `rayQuery_Abort`, `rayQuery_WorldRayOrigin`, `rayQuery_WorldRayDirection`, `rayQuery_CommittedInstanceID`, `rayQuery_CommittedPrimitiveIndex`, `rayQuery_CommittedGeometryIndex`) in `dxil.rs`, including cross-block spill exclusion for `allocateRayQuery`, `OpCapability RayQueryKHR` + `SPV_KHR_ray_query` emission, and exact `InstanceID` -> `InstanceCustomIndexKHR` / `InstanceIndex` -> `InstanceIdKHR` mapping matching `sm5_spirv.rs`.
   - Verified multi-block `while (q.Proceed())` containers with `CandidateType` branching, `CommitNonOpaqueTriangleHit`, and `Abort` across `cs_6_5`, `ps_6_5`, and `ms_6_5`, plus HLSL source lowering parity on `cs_6_5`.

2. **HLSL MSAA, `SV_Coverage`, and conservative depth parity (`dx12u_spirv.rs`, verified against `sm5_spirv.rs` and `lower.rs`)**:
   - Updated `dx12u_spirv.rs` `Texture2DMS` / `Texture2DMSArray` `Load` (`ms == 1`) to validate 2 or 3 arguments (`X3013`) and emit optional constant `int2` offsets via `IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_SAMPLE` (matching `intrinsics.rs` and `sm5_spirv.rs`, rejecting non-constant offsets with `X3017`).
   - Updated `dx12u_spirv.rs` `Texture2DMS` / `Texture2DMSArray` `GetDimensions` (`ms == 1`) to validate exact argument count (`3` for `Texture2DMS`, `4` for `Texture2DMSArray`, returning `X3013` otherwise).
   - Verified `ps_5_0`, `ps_6_5`, and `ps_6_6` emit input and output `BuiltIn SampleMask` for `SV_Coverage`, `DepthReplacing` + `DepthGreater` for `SV_DepthGreaterEqual`, `DepthReplacing` + `DepthLess` for `SV_DepthLessEqual`, and reject `[earlydepthstencil]` combined with conservative depth output with `X3692`.

3. **`spv_opt` soundness audit and hardening (`spv_opt.rs`)**:
   - Verified DCE, copy propagation, constant folding, GVN, and `compact_module` preserve `OpRayQuery*KHR`, `OpImageSparseGather`, `OpImageSparseDrefGather`, 64-bit `OpAtomic*`, `SampleMask` interface variables, `DepthGreater` / `DepthLess` execution modes, and `WaveMultiPrefix*` loops (`OpLoopMerge` + `OpGroupNonUniform*`).
   - Confirmed 64-bit `OpConstant` values are excluded from 32-bit `ConstVal::Scalar32` folding and `SpvModule::parse` safely rejects any instruction whose operand layout is unrecognized.
   - Added `OP_RAY_QUERY_INITIALIZE_KHR`, `OP_RAY_QUERY_TERMINATE_KHR`, `OP_RAY_QUERY_GENERATE_INTERSECTION_KHR`, `OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR`, and `OP_RAY_QUERY_PROCEED_KHR` to `is_local_memory_barrier_or_call` so intra-block local store-to-load forwarding is conservatively invalidated across RayQuery state transitions.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry446_dxil_rayquery_msaa_coverage_depth_opt_fuzz.rs`:
  - `entry446_binary_dxil_rayquery_cs65_ps65_ms65_and_hlsl_parity` (multi-block binary DXIL SM 6.5 `cs_6_5`, `ps_6_5`, and `ms_6_5` containers with all 14 RayQuery ops + HLSL `cs_6_5` parity)
  - `entry446_msaa_load_getdims_coverage_and_conservative_depth_parity` (`Texture2DMS` / `Texture2DMSArray` `Load` plain and const-offset + `GetDimensions` across `cs_5_0`, `cs_6_6`, and `ms_6_5`; `X3013`/`X3017`/`X3692` diagnostics; `SV_Coverage` input/output `SampleMask` and `SV_DepthGreaterEqual`/`SV_DepthLessEqual` across `ps_5_0`, `ps_6_5`, and `ps_6_6`)
  - `entry446_spv_opt_soundness_sparse_atomic64_samplemask_depth_wmp` (unused `OpImageSparseGather`/`OpImageSparseDrefGather`, 64-bit `OpAtomic*`, `SampleMask` + `DepthGreater`/`DepthLess` execution modes, and `WaveMultiPrefix*` loops across opt and double-opt)
  - `entry446_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`; validated pre-opt, post-opt, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **514 passed, 0 failed, 0 ignored** (38 test binaries + 0 doctests)
