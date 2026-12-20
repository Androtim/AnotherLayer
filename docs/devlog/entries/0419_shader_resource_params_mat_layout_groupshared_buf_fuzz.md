# Entry #419: DX12U Resource Helper Parameters, Cross-Backend Matrix Layout Parity, Groupshared Struct/Atomic Support, and Buffer<T>/RWBuffer<T>

- Date: 2026-12-20
- Branch: `entry419-shader-resource-params-mat-layout-groupshared-buf-fuzz` (base `8b11c9d`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0419_shader_resource_params_mat_layout_groupshared_buf_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Resolved both cross-backend `al-shader` findings uncovered during live hardware testing in Entry #415, completed `groupshared` struct/array and `Interlocked*` atomic parity in `ms_6_5` and `as_6_5`, added `Buffer<T>` and `RWBuffer<T>` support with strict `SampledBuffer` / `ImageBuffer` capability gating across `ms_6_5`, `as_6_5`, and `lib_6_5`, and verified everything with targeted tests (including a CPU SPIR-V evaluator checking exact matrix element byte offsets across `cs_6_5`, `vs_6_5`, `ms_6_5`, and `lib_6_5`) plus 2,640 deterministic HLSL fuzz cases.

## Changes

1. **Resource-typed helper function parameters (`hlsl/dx12u_spirv.rs`)**:
   - Added scoped `res_alias_scopes` on `Compiler` with `lookup_resource` / `has_resource` helpers and routed all resource lookups (`emit_lvalue`, `emit_expr`, `TraceRay`, `emit_templated_method_call`, `emit_method_call`, and `SamplerState` resolution) through them.
   - Updated `inline_call` to resolve `p.ty.is_handle_resource()` parameters (`ByteAddressBuffer`, `RWByteAddressBuffer`, `StructuredBuffer<T>`, `RWStructuredBuffer<T>`, `AppendStructuredBuffer<T>`, `ConsumeStructuredBuffer<T>`, `Texture2D`, `RWTexture2D`, `Buffer<T>`, `RWBuffer<T>`, `SamplerState`, `RaytracingAccelerationStructure`) against the caller's scope before pushing the callee scope, so nested helper calls, parameter shadowing, and parameter swapping all work cleanly.
   - Added `propagate_counter_used_buffers` so `RWStructuredBuffer<T>` variables passed into helper functions that call `.IncrementCounter()` / `.DecrementCounter()` / `.Append()` / `.Consume()` still allocate their hidden `UavCounter` SSBO binding.

2. **Cross-backend `float4x4` and `NxM` matrix layout and row indexing (`hlsl/dx12u_spirv.rs`, `hlsl/lower.rs`)**:
   - Root cause of Entry #415's discrepancy: both `lower.rs` and `dx12u_spirv.rs` already packed `ByteAddressBuffer.Load<T>` / `RWByteAddressBuffer.Store<T>` matrices identically per HLSL spec (column-major by default: `byte_off + (c * rows + r) * elem_sz`; `row_major` when qualified: `byte_off + (r * cols + c) * elem_sz`). However, `dx12u_spirv.rs` treated `m[row]` as SPIR-V column `row` (`OpAccessChain ptr, row`) instead of HLSL row `row`.
   - Added `LValue::MatRow` (supporting reads, writes, compound updates, row swizzle writes `m[r].xy = ...`, and `m[r][c]` element access via SPIR-V `[col][row]`), updated rvalue `ExprKind::Index` on `Ty::Mat`, and added `Ty::Mat` row-major construction in `construct_from_list`.
   - Added the missing `Ty::Vec` element indexing arm in `lower.rs` `resolve_lvalue` (discovered by the Entry #419 fuzz suite on `mp.m[r][c] = mv;`).

3. **`groupshared` structs/arrays, barriers, and `Interlocked*` atomics (`hlsl/dx12u_spirv.rs`)**:
   - Verified `groupshared` user structs (including nested structs and arrays) and arrays of structs work across `ms_6_5` and `as_6_5` alongside separate `DispatchMesh` task payloads, `GroupMemoryBarrierWithGroupSync()`, and all `Interlocked*` operations (`Add`, `Min`, `Max`, `And`, `Or`, `Xor`, `Exchange`, `CompareExchange`, `CompareStore`) with `Workgroup` atomic scope.

4. **`Buffer<T>` and `RWBuffer<T>` parity (`hlsl/dx12u_spirv.rs`)**:
   - Added `ResourceBindingInfo::TypedBuf`, `DIM_BUFFER`, `CAP_SAMPLED_BUFFER`, and `CAP_IMAGE_BUFFER` with strict capability gating (`Buffer<T>` emits only `SampledBuffer`, `RWBuffer<T>` emits only `ImageBuffer`, neither emits neither).
   - Supported `.Load(i)`, indexing `[]`, `.GetDimensions(n)`, and `RWBuffer<T>` element/swizzled writes across `ms_6_5`, `as_6_5`, and `lib_6_5`, emitting `OpImageFetch` without a `Lod` operand for `DIM_BUFFER`.

5. **Integration tests and 2,640-case fuzz suite (`crates/al-shader/tests/entry419_resource_params_mat_layout_groupshared_buf_fuzz.rs`)**:
   - Added 4 targeted integration tests (including exact CPU SPIR-V evaluation verifying identical matrix byte offsets for default and `row_major` `float4x4`, non-square `float3x4`, and `float4x4(...)` construction across `cs_6_5`, `vs_6_5`, `ms_6_5`, and `lib_6_5`) plus `entry419_fuzz_2640_resource_params_mat_layout_groupshared_buf` (528 cases each for `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, validated pre-opt, post-opt, and double-opt with idempotence checks and 0 panics).

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (475 passed, 0 failed, 0 ignored; 292 unit tests + 183 integration tests across 29 integration test binaries including 2,640 deterministic fuzz cases)
- Policy check: zero em dashes, zero banned identifiers, and only `crates/al-shader/**` and `docs/devlog/entries/0419_*.md` modified.
