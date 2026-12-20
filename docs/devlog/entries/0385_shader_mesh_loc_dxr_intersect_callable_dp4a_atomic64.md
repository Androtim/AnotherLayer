# Entry 0385: Mesh-to-PS Location Alignment, DXR Intersection/Callable Stages, 64-bit Atomics, DP4a, and Quad Parity

Date: 2026-12-20
Branch: `entry385-shader-mesh-loc-dxr-intersect-callable-dp4a-atomic64` (base `42d8431`)
Scope: `crates/al-shader/**`, `docs/devlog/entries/0385_shader_mesh_loc_dxr_intersect_callable_dp4a_atomic64.md` (0 external crates; no edits to `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, or `Cargo.lock`)

## Summary

Completed three pure-Rust HLSL shader compiler upgrades with zero new external dependencies and 2,640 deterministic fuzz cases:

1. **Mesh Shader (`ms_6_x`) to SM5 Pixel Shader (`ps_5_0`) `Location` alignment** (Entry #381 live RTX 4060 Ti finding #2).
2. **DXR 1.0/1.1 Shader Library stages** `[shader("intersection")]` (`IntersectionKHR` + `ReportHit`) and `[shader("callable")]` (`CallableKHR` + `CallShader`) in `dx12u_spirv.rs`.
3. **HLSL SM 6.6/6.7 parity**: 64-bit integer atomics (`Interlocked*64`), portable DP4a packed integer dot products (`dot4add_u8packed` / `dot4add_i8packed`), and `QuadReadLaneAt` / `QuadReadAcrossX` / `QuadReadAcrossY` / `QuadReadAcrossDiagonal` across both the SM5->SPIR-V and direct DX12U->SPIR-V paths.

## What Changed

- [dx12u_spirv.rs](../../../crates/al-shader/src/hlsl/dx12u_spirv.rs):
  - **Mesh vertex `Location` numbering**: when emitting `SV_Position` as a `BuiltIn Position` block in `MeshEXT`, advance `next_vert_loc` by `ty_loc_slots(&f.ty, &self.structs)` to match the exact field-order ISGN register slot numbering emitted by `lower.rs::flatten_sig_type` and `sm5_spirv.rs`.
  - **DXR `IntersectionKHR` and `CallableKHR`**: routed `"intersection"` and `"callable"` in `lib_6_x` with `CAP_RAY_TRACING_KHR` and `SPV_KHR_ray_tracing`; wired `setup_rt_entry` for `Callable` (`IncomingCallableDataKHR`); added `ensure_hit_attr_global` (enforcing at most one `HitAttributeKHR` variable per entry point) and `ensure_callable_data_global`; implemented `ReportHit` -> `OpReportIntersectionKHR`, `CallShader` -> `OpExecuteCallableKHR` (copying through `CallableDataKHR` when forwarding incoming data), and `ObjectToWorld3x4` / `WorldToObject3x4` (`BuiltIn ObjectToWorldKHR` / `WorldToObjectKHR`).
  - **SM 6.6/6.7 parity**: added lazy `Int64`/`Uint64` types and constants (`OpCapability Int64` emitted only when used), `Interlocked*64` (including `CompareStore64`/`CompareExchange64`) on `RWByteAddressBuffer`, `RWStructuredBuffer`, and `groupshared` with `OpCapability Int64Atomics` emitted only when used, portable `dot4add_u8packed`/`dot4add_i8packed` lowering using shifts/masks/mul/add (no optional dot-product extensions), and `QuadReadLaneAt` / `QuadReadAcrossX` / `QuadReadAcrossY` / `QuadReadAcrossDiagonal` with `OpCapability GroupNonUniform` + `GroupNonUniformQuad`.
- [ast.rs](../../../crates/al-shader/src/hlsl/ast.rs), [parser.rs](../../../crates/al-shader/src/hlsl/parser.rs): added `ScalarTy::Int64` and `ScalarTy::Uint64` and parsed `int64_t` / `uint64_t` scalar and vector types.
- [dxbc.rs](../../../crates/al-shader/src/dxbc.rs), [sm5_emit.rs](../../../crates/al-shader/src/hlsl/sm5_emit.rs): added internal extension opcodes `SM5_OP_QUAD_READ_LANE_AT` (`0x31B`) and `SM5_OP_ATOMIC64_*` / `SM5_OP_IMM_ATOMIC64_*` (`0x340..=0x352`).
- [lower.rs](../../../crates/al-shader/src/hlsl/lower.rs), [intrinsics.rs](../../../crates/al-shader/src/hlsl/intrinsics.rs): lowered 64-bit integer scalars as 2-component (`.xy`) register pairs with full literal/cast/layout handling; added `dot4add_u8packed` and `dot4add_i8packed` via pure SM5 `ushr`/`and`/`umad` and `ishl`/`ishr`/`imad`; added `QuadReadLaneAt`; added free-function and `RWByteAddressBuffer` method forms of all 9 `Interlocked*64` ops.
- [sm5_spirv.rs](../../../crates/al-shader/src/sm5_spirv.rs): lowered `QuadReadLaneAt` to `OpGroupNonUniformQuadBroadcast`; lowered `Atomic64*` / `ImmAtomic64*` using aliased `u64` `StorageBuffer` views (`ArrayStride 8`) and `u64` `Workgroup` arrays (with 32-bit word load/store helpers for mixed accesses), gating `OpCapability Int64` + `OpCapability Int64Atomics` strictly on 64-bit atomic usage.
- [entry385_mesh_loc_dxr_intersect_callable_dp4a_atomic64.rs](../../../crates/al-shader/tests/entry385_mesh_loc_dxr_intersect_callable_dp4a_atomic64.rs): added 6 targeted unit tests + 1 deterministic fuzz test covering 2,640 cases (440 each across mesh-to-PS location permutations, intersection, callable, 64-bit atomics, DP4a, and quad intrinsics), all validated pre-opt and post-opt with `validate_spirv` and checked for double-opt idempotence.

## Integration Note for Orchestrator

`crates/al-rhi/tests/entry381_hlsl_mesh_task_dxr_lib_gpu_e2e.rs` was intentionally left untouched to avoid conflicts with parallel `al-rhi` work:
- Remove the `PSIn` field-reorder workaround (`COLOR0` before `SV_Position`) so `PSIn` matches `VertOut` (`SV_Position` before `COLOR0`).
- Update `entry381_hlsl_dxr_intersection_stage_reports_unsupported_cleanly` now that `[shader("intersection")]` compiles to valid SPIR-V 1.5.

## Verification

Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`.

- `cargo fmt --check`: pass
- `cargo clippy -p al-shader --tests -- -D warnings`: pass (0 errors, 0 clippy warnings)
- `cargo test -p al-shader`: **402 passed, 0 failed, 0 ignored** (287 lib unit tests + 115 integration tests across 18 test binaries, including all 7 `entry385_` tests and 2,640 deterministic fuzz cases in 3.62s)
