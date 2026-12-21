# Entry #499: SPIR-V Block Termination and LocalSize Hygiene, CubeArray/LOD/Typed Buffer Parity, and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` to enforce strict basic block termination, reject non-label instructions after block terminators, and require `LocalSize`, `LocalSizeId`, or `WorkgroupSize` for `GLCompute`, `MeshEXT`, and `TaskEXT` entry points. Added `CAP_IMAGE_CUBE_ARRAY` (34) UAV handling in `dxil.rs` and `sm5_spirv.rs`, audited `TextureCubeArray`, `SampleGrad`, `SampleCmpLevelZero`, `CalculateLevelOfDetail` / `CalculateLevelOfDetailUnclamped`, and typed `Buffer<float4/uint4/int4>` lowering across SM5, DX12U, and binary DXIL, and added parity tests plus 2,640 deterministic multi-stage fuzz cases.

## What Changed

### 1. SPIR-V Validator Block Termination and LocalSize Hygiene (`crates/al-shader/src/spirv.rs`)
- Added opcode and enum constants: `OP_UNREACHABLE` (255), `OP_EXECUTION_MODE_ID` (331), `OP_TERMINATE_INVOCATION` (4416), `EXEC_MODE_LOCAL_SIZE_ID` (38), and `BUILTIN_WORKGROUP_SIZE` (25), along with spec-audit assertions for each constant.
- Enforced strict basic block termination: every `OpLabel` block inside `OpFunction..OpFunctionEnd` must end with a valid terminator (`OpBranch`, `OpBranchConditional`, `OpSwitch`, `OpReturn`, `OpReturnValue`, `OpKill`, `OpTerminateInvocation`, `OpUnreachable`, `OpIgnoreIntersectionKHR`, `OpTerminateRayKHR`, or `OpEmitMeshTasksEXT`).
- Added `saw_block_in_fn` tracking so any non-label instruction appearing after a block terminator before the next `OpLabel` or `OpFunctionEnd` is rejected, while keeping `OpFunctionParameter` allowed before the first `OpLabel`.
- Enforced zero operands on `OpTerminateInvocation` and `OpUnreachable`, and clarified error messages for `OpLabel` outside `OpFunction` and unterminated blocks before `OpLabel`.
- Replaced the mesh-only `LocalSize` flag with per-entry-point tracking across `entry_points`, `local_size_fns`, and `has_workgroup_size_builtin`, requiring every `GLCompute`, `MeshEXT`, or `TaskEXT` entry point to declare `OpExecutionMode LocalSize` (5 operands, all non-zero), `OpExecutionModeId LocalSizeId` (5 operands, defined dimension IDs), or `BuiltIn WorkgroupSize`.

### 2. Synthetic Compute Fixtures Fixed (`crates/al-shader/src/spv_opt.rs`)
- The new `GLCompute` `LocalSize` check exposed 4 synthetic unit-test fixtures that omitted `OpExecutionMode %main LocalSize 1 1 1`:
  - `spv_opt::tests::fadd_fsub_fnegate_and_pow2_fdiv_fold_cleanly`
  - `spv_opt::tests::shared_block_fdiv_reciprocals_reuses_single_rcp`
  - `spv_opt::tests::hoist_invariant_ops_to_lcd_deduplicates_sibling_loads_and_constructs`
  - `spv_opt::tests::mark_and_sweep_dce_eliminates_dead_phi_cycle`
- Updated all 4 fixtures to emit `OpExecutionMode %f_main LocalSize 1 1 1`. Zero compiler codegen emitters had missing `LocalSize` modes, unterminated blocks, or trailing post-terminator instructions.

### 3. CubeArray, SampleGrad, SampleCmpLevelZero, CalculateLevelOfDetail*, and Typed Buffer Audit (`dxil.rs`, `sm5_spirv.rs`, `hlsl/dx12u_spirv.rs`)
- Added `CAP_IMAGE_CUBE_ARRAY` (34) and spec-audit assertions in `crates/al-shader/src/dxil.rs` and `crates/al-shader/src/sm5_spirv.rs`, emitting `ImageCubeArray` when `is_uav` is true and `SampledCubeArray` (45) for sampled `Dim=Cube, Arrayed=1` images, matching `hlsl/dx12u_spirv.rs`.
- Audited `SampleGrad` (`OpImageSampleExplicitLod` with `Grad` operand `0x04`), `SampleCmpLevelZero` (`OpImageSampleDrefExplicitLod` with `Lod` operand `0x02`), `CalculateLevelOfDetail` / `CalculateLevelOfDetailUnclamped` (`OpImageQueryLod` with `ImageQuery` capability and lane 0/1 extracts), and typed `Buffer<float4/uint4/int4>` loads across `ps_5_0`, `cs_5_0`, `ps_6_6`, `cs_6_6`, `ms_6_5`, `lib_6_5`, and binary DXIL `ps_6_0`.

### 4. Tests and Fuzzing (`crates/al-shader/tests/entry499_validator_block_term_localsize_cubearray_lod_fuzz.rs`)
- `entry499_validator_block_termination_pos_and_neg`: positive checks for all 11 terminators plus negative checks for unterminated blocks at `OpFunctionEnd` and before `OpLabel`, trailing instructions after terminators, and stray operands on `OpTerminateInvocation`/`OpUnreachable`.
- `entry499_validator_localsize_hygiene_pos_and_neg`: positive checks for `LocalSize`, `LocalSizeId`, and `WorkgroupSize` built-in plus negative checks for missing/zero/malformed/undefined `LocalSize` and `LocalSizeId` across `GLCompute`, `MeshEXT`, and `TaskEXT`.
- `entry499_sm5_and_dx12u_cubearray_samplegrad_cmp_lod_and_typed_buf_parity`: parity tests across `ps_5_0`, `cs_5_0`, `ps_6_6`, `cs_6_6`, `ms_6_5`, and `lib_6_5`, plus rejection of fragment-only `CalculateLevelOfDetail` in `cs_6_6`.
- `entry499_binary_dxil_cubearray_samplegrad_cmp_lod_and_typed_buf`: synthetic LLVM 3.7 binary DXIL `ps_6_0` test verifying `SampledCubeArray`, `ImageQuery`, `OpImageSampleExplicitLod` (`Grad`), `OpImageSampleDrefExplicitLod` (`Lod`), `OpImageQueryLod`, and lane 0/1 extracts.
- `entry499_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification
- `cargo fmt -p al-shader -- --check`: passed.
- `cargo clippy -p al-shader --tests -- -D warnings` on Windows `rustc 1.98.1-x86_64-pc-windows-gnu`: passed (0 warnings).
- `cargo clippy -p al-shader --tests -- -D warnings` on WSL `rustc 1.100.1`: passed (0 warnings).
- Full `al-shader` suite (`cargo test -p al-shader --quiet`): 581 passed, 0 failed across 54 test targets (53 unit/integration targets plus doc-tests, after final edits).
- `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed.
- `entry499_validator_block_term_localsize_cubearray_lod_fuzz`: 5 passed, 0 failed (including all 2,640 deterministic fuzz cases).
