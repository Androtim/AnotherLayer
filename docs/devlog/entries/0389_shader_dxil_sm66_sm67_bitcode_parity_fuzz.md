# Entry 0389: DXIL SM 6.6 / SM 6.7 / DX12 Ultimate Bitcode Parity and Fuzz Hardening

Date: 2026-12-20
Branch: `entry389-shader-dxil-sm66-sm67-bitcode-parity-fuzz` (base `ad80a85`)
Scope: `crates/al-shader/**`, `docs/devlog/entries/0389_shader_dxil_sm66_sm67_bitcode_parity_fuzz.md` (0 external crates; no edits to `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, or `Cargo.lock`)

## Summary

Audited the pure-Rust DXIL bitcode decoder and DXIL-to-SPIR-V lowerer (`crates/al-shader/src/dxil.rs`) across SM 6.5/6.6/6.7 and DX12 Ultimate intrinsics, fixed real lowering and validation bugs exposed by the audit, and added targeted parity tests plus 2,640 deterministic adversarial DXIL bitcode fuzz cases.

## Bugs Found and Fixed in `crates/al-shader/src/dxil.rs`

1. **`dx.op.callShader` (`OpExecuteCallableKHR`) storage class overwrite**:
   - The second-pass `IrInstruction::Alloca` loop excluded `payload_alloca_ids` and `promoted_task_allocas` but forgot `callable_data_alloca_ids`.
   - As a result, `self.val_map` for callable data allocas was overwritten with a second `Function`-storage-class variable instead of preserving the `CallableDataKHR` interface variable.
   - Excluded `callable_data_alloca_ids` from the `Function` alloca pass and added storage-class guards in both `DXOP_CALL_SHADER` (`CallableDataKHR` / `IncomingCallableDataKHR`) and `DXOP_TRACE_RAY` (`RayPayloadKHR` / `IncomingRayPayloadKHR`).
2. **`dx.op.waveMultiPrefixOp` (opcode 166) 64-bit integer truncation and validation**:
   - Previously called `llvm_ty_to_spv` (which fell back to `i32` when `t_i64` was not yet declared) and forced `op_ty` to `u32` for all non-float types.
   - Switched to `ensure_llvm_ty_to_spv(ret_ty)`, preserved 64-bit integer `op_ty` with 64-bit identity constants (`0`, `1`, `u64::MAX`), and rejected invalid `op_kind > 4`.
3. **Out-of-order / chained `dx.op.annotateHandle` (opcode 216) in handle pre-scan**:
   - Replaced the single-pass `scan_handles` scan with a bounded fixed-point loop tracking `load`, `createHandle`, `createHandleFromBinding`, `annotateHandle`, `select`, and `phi` so `atomic_uav_imgs` resolution is independent of block order.
   - Extended payload/task/callable root tracing (`gep_roots`) to also follow LLVM `BitCast` (`11`) and `AddrSpaceCast` (`12`) instructions.
4. **SM 6.6 `atomicBinOp` / `atomicCompareExchange` hardening and capability gating**:
   - Rejected atomics on bindless `StorageImage` handles with a clean error instead of falling through to the buffer heap path (the bindless storage image heap uses a float image type).
   - Moved `OpCapability Int64Atomics` and `ensure_u64_type()` (`OpCapability Int64`) inside the branches that actually emit a 64-bit atomic instruction so those capabilities are emitted strictly only when used.
5. **Mesh/Amplification and DXR stage guards**:
   - Rejected `dx.op.setMeshOutputCounts` outside `Mesh`, `dx.op.dispatchMesh` outside `Amplification`, `dx.op.reportHit` outside `Intersection`, and `dx.op.callShader` outside `{RayGeneration, ClosestHit, Miss, Callable}`.
   - Guarded `dx.op.reportHit` hit-attribute store so mismatched struct/element types never emit invalid `OpBitcast`.

## Tests Added

- [entry389_dxil_sm66_sm67_parity_fuzz.rs](../../../crates/al-shader/tests/entry389_dxil_sm66_sm67_parity_fuzz.rs) (7 tests):
  1. `entry389_sm66_bindless_heap_all_classes_and_nonuniform_caps`: `createHandleFromHeap` (218) + chained `annotateHandle` (216) across texture, sampler, CBV, and UAV buffer with uniform vs non-uniform capability checks, plus clean error on bindless float `StorageImage` atomic.
  2. `entry389_sm66_atomic64_caps_gated_strictly_on_usage`: confirms `Int64` and `Int64Atomics` are absent for 32-bit-only atomics and present for 64-bit `atomicBinOp` + `atomicCompareExchange`.
  3. `entry389_sm66_dot4add_i8_u8_packed_parity`: runtime `dx.op.dot4AddI8Packed` (163) and `dx.op.dot4AddU8Packed` (164) emitting `OpBitFieldSExtract` / `OpBitFieldUExtract` and surviving `spv_opt`.
  4. `entry389_sm66_sparse_residency_all_image_ops_and_check_access`: all 10 sparse `ResRet` paths (`sample`, `sampleBias`, `sampleLevel`, `sampleGrad`, `sampleCmp`, `sampleCmpLevelZero`, `textureLoad` SRV and UAV, `textureGather`, `textureGatherCmp`) + `extractvalue ..., 4` + `dx.op.checkAccessFullyMapped` (71) emitting `OpImageSparse*` + `OpImageSparseTexelsResident`.
  5. `entry389_sm67_quad_and_wave_multi_prefix_i64_parity`: `quadReadLaneAt` (122), `quadOp` (123), `quadVote` (222), `waveMultiPrefixBitCount` (167), and `waveMultiPrefixOp` (166) ops `0..=4` across both 32-bit and 64-bit integers, plus invalid `op_kind` rejection.
  6. `entry389_mesh_amp_dxr_stage_misuse_rejected_cleanly`: verifies cross-stage misuse errors cleanly and validates every entry point of the M10 DXR library pre-opt, post-opt, and double-opt.
  7. `entry389_adversarial_dxil_sm66_sm67_fuzz_2640`: 660 valid randomized SM 6.6/6.7 DXIL containers (pre-opt, post-opt, double-opt idempotence across Wave32/Wave64) + 1,980 mutated/truncated/corrupt/random bitcode streams (0 panics; any accepted output passes `validate_spirv`).

## Verification

Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`.

- `cargo fmt --check`: pass
- `cargo clippy -p al-shader --tests -- -D warnings`: pass (0 errors, 0 clippy warnings)
- `cargo test -p al-shader`: **409 passed, 0 failed, 0 ignored** (287 lib unit tests + 122 integration tests across 19 test binaries, including all 7 `entry389_` tests and 2,640 deterministic adversarial fuzz cases in 1.30s)
