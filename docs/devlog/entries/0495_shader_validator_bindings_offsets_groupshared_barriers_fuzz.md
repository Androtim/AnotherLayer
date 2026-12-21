# Entry #495: SPIR-V Binding and Block-Offset Hygiene, Groupshared 2D/Struct and Barrier Parity, and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` to enforce descriptor `DescriptorSet`/`Binding` decorations and `Block`/`BufferBlock` struct member `Offset` decorations (with `OpGroupDecorate` support), fixed a live `OpDecorationGroup` pruning bug in `spv_opt`, aligned all 6 memory/group barrier intrinsics across SM5, DX12U, and binary DXIL, and added parity tests plus 2,640 deterministic multi-stage fuzz cases.

## What Changed

### 1. SPIR-V Validator Binding and Block-Offset Hygiene (`crates/al-shader/src/spirv.rs`)
- Added `DEC_BUFFER_BLOCK` (3) and `OP_GROUP_DECORATE` (74).
- Enforced strict operand-count checks on `OpDecorate DescriptorSet` (3 operands), `OpDecorate Binding` (3 operands), and `OpMemberDecorate Offset` (4 operands).
- Added validation requiring every module-scope `OpVariable` with storage class `Uniform` (2), `StorageBuffer` (12), or `UniformConstant` (0) to declare both `DescriptorSet` (34) and `Binding` (33), leaving `PushConstant` (9) unrestricted.
- Added validation requiring every `OpTypeStruct` decorated with `Block` (2) or `BufferBlock` (3) to declare `OpMemberDecorate ... Offset` (35) on every non-`BuiltIn` member `0..member_count`, while skipping `BuiltIn`-decorated interface blocks such as `gl_PerVertex`.
- Resolved `OpGroupDecorate` targets before applying descriptor and block checks so valid modules using `OpDecorationGroup` pass cleanly.
- Updated 3 synthetic unit-test fixtures that omitted descriptor decorations (`entry304_validate_spirv_checks_min_lod_and_int64_atomics`, `spv_opt::tests::hoist_invariant_ops_to_lcd_deduplicates_sibling_loads_and_constructs`, and `entry492_validate_spirv_capability_hygiene_pos_and_neg`). Zero compiler codegen emitters had missing descriptor or block-offset decorations.

### 2. Optimizer Decoration-Group Fix (`crates/al-shader/src/spv_opt.rs`)
- Fixed a real bug exposed by the new validator check in `entry340`'s `spv_opt_copy_prop_dce_side_effects_and_metadata_safety`: decoration garbage collection previously dropped `OpDecorate` instructions attached to a live `OpDecorationGroup` because the group ID itself was not recorded in `used_ids`.
- Tracked `live_dec_groups` from live `OpGroupDecorate`/`OpGroupMemberDecorate` targets and retained their decorations during compaction.

### 3. Memory Barrier Parity and Groupshared Hardening (`sm5_spirv.rs`, `dxil.rs`, `hlsl/dx12u_spirv.rs`)
- **SM5 (`crates/al-shader/src/sm5_spirv.rs`):** Added `SEMANTICS_IMAGE_MEMORY` (`0x0800`) and emitted `AcquireRelease | UniformMemory | ImageMemory` for UAV group/global `sync` barriers (with `WorkgroupMemory` included when `sync_tgsm` is set), keeping `SCOPE_WORKGROUP` (2) vs `SCOPE_DEVICE` (1) exact. Updated the unit test assertion for `sync_uglobal_t` and added `SEMANTICS_IMAGE_MEMORY` to the spec-audit check.
- **Binary DXIL (`crates/al-shader/src/dxil.rs`):** Added `SEMANTICS_IMAGE_MEMORY` (`0x0800`) and emitted `AcquireRelease | UniformMemory | ImageMemory` for `UAVFenceGroup`/`UAVFenceGlobal` in `DXOP_BARRIER` (with `WorkgroupMemory` when `TGSMFence` is set). Updated `entry293_dxil_compute_groupshared_atomic_rmw_cmpxchg_and_barriers_validate` in `crates/al-shader/src/dxil_tests.rs` and added `SEMANTICS_IMAGE_MEMORY` to the spec-audit check.
- **DX12U HLSL (`crates/al-shader/src/hlsl/dx12u_spirv.rs`):** Added missing `DeviceMemoryBarrierWithGroupSync` (`OpControlBarrier(Workgroup, Device, AcqRel | UniformMemory | ImageMemory)`), fixed `AllMemoryBarrierWithGroupSync` memory scope from `Workgroup` to `Device`, and split `DeviceMemoryBarrier` (`AcqRel | UniformMemory | ImageMemory`) from `AllMemoryBarrier` (`AcqRel | WorkgroupMemory | UniformMemory | ImageMemory`).
- Audited `groupshared` 2D arrays (`tile[8][8]`) and struct arrays (`sharedBuf[16]`) across SM5 (`hlsl/lower.rs`), DX12U (`hlsl/dx12u_spirv.rs`), and binary DXIL (`dxil.rs`). All three backends declare and index them cleanly in `Workgroup` storage class without colliding with `TaskPayloadWorkgroupEXT` in `as_6_5`.

### 4. Tests & Fuzzing (`crates/al-shader/tests/entry495_validator_bindings_offsets_groupshared_barriers_fuzz.rs`)
- `entry495_validator_binding_decorations_pos_and_neg`: positive and negative checks for `Uniform`, `StorageBuffer`, and `UniformConstant` missing `DescriptorSet`/`Binding`, `PushConstant` exemption, and malformed operand counts.
- `entry495_validator_block_member_offsets_pos_and_neg`: positive and negative checks for `Block` and `BufferBlock` member offsets, `PushConstant` missing offset, `BuiltIn` `gl_PerVertex` exemption, and mixed `BuiltIn` plus non-`BuiltIn` structs.
- `entry495_sm5_and_dx12u_groupshared_2d_struct_and_six_barriers`: verifies `tile[8][8]`, `sharedBuf[16]`, and exact SPIR-V scopes/semantics for all 6 barrier intrinsics across SM5 (`cs_5_0`) and DX12U (`cs_6_6`, `ms_6_5`, `as_6_5`).
- `entry495_binary_dxil_groupshared_2d_struct_and_six_barriers`: synthetic LLVM 3.7 binary DXIL `cs_6_0` container verifying `[8 x [8 x f32]]`, `[16 x %struct.MyStruct]`, `atomicrmw`, and exact SPIR-V scopes/semantics for all 6 `dx.op.barrier` modes.
- `entry495_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification
- `cargo fmt -p al-shader -- --check`: passed.
- `cargo clippy -p al-shader --tests -- -D warnings` on Windows `rustc 1.98.1-x86_64-pc-windows-gnu`: passed (0 warnings).
- `cargo clippy -p al-shader --tests -- -D warnings` on WSL `rustc 1.100.1`: passed (0 warnings).
- Full `al-shader` suite (`cargo test -p al-shader --quiet`): 576 passed, 0 failed across 53 test targets (after final edits).
- `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed.
- `entry495_validator_bindings_offsets_groupshared_barriers_fuzz`: 5 passed, 0 failed (including all 2,640 deterministic fuzz cases).
