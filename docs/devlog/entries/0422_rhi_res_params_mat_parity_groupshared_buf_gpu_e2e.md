# Entry #422: Live GPU E2E for DX12U Resource Helper Parameters, Matrix Row-Indexing Parity, Groupshared Struct Atomics, and Formatted Texel Buffers

- Date: 2026-12-20
- Branch: `entry422-rhi-res-params-mat-parity-groupshared-buf-gpu-e2e` (base `cd8dd7c`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0422_rhi_res_params_mat_parity_groupshared_buf_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry422_res_params_mat_parity_groupshared_buf_gpu_e2e.rs](../../../crates/al-rhi/tests/entry422_res_params_mat_parity_groupshared_buf_gpu_e2e.rs) verifying all four Entry #419 features end-to-end on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. No `crates/al-rhi` execution bugs were uncovered.

## Test Coverage

1. `entry422_dx12u_resource_params_nested_helpers_live_gpu_e2e`:
   - Compiles pure unmodified HLSL `ms_6_5 -> ps_6_5`, `as_6_5 -> ms_6_5 -> ps_6_5`, and `lib_6_5` DXR shaders passing `RWByteAddressBuffer`, `ByteAddressBuffer`, `StructuredBuffer<Item>`, `RWStructuredBuffer<Item>` (calling `.IncrementCounter()` inside nested helpers), `AppendStructuredBuffer<Item>` (calling `.Append()` inside nested helpers), `Texture2D<float4>`, `SamplerState`, and `RaytracingAccelerationStructure` (`TraceRay` inside a nested helper) with swapped arguments and shadowed parameter names.
   - Verifies transitive `UavCounter` binding allocation, exact raw and structured readbacks, exact counter values, amplification-to-mesh payload handoff, and sampled `Texture2D` pixel output on both adapters.
   - Note: for non-dyadic `R8G8B8A8_UNORM` channel `192/255` read back via `SampleLevel` into an `R32G32B32A32_FLOAT` RT, Lavapipe produced `0x3f40c0c2` (reciprocal multiply) while RTX 4060 Ti produced `0x3f40c0c1` (division), a 1-ULP difference within spec; the assertion checks `<= 1` ULP plus exact rounded byte equality (and exact `1.0f32` bits for alpha `255/255`).
2. `entry422_matrix_row_indexing_packing_parity_live_gpu_e2e`:
   - Compiles pure unmodified HLSL `cs_6_5`, `vs_6_5 -> ps_6_5`, `ms_6_5 -> ps_6_5`, and `lib_6_5` DXR shaders loading default (column-major) and `row_major` `float4x4` and `float3x4` structs via `ByteAddressBuffer.Load<T>`, indexing/updating rows via `m[row]` and `m[1].z`, multiplying (`mul(m44, v)`, `mul(v, m44)`, `mul(m34, v)`), and storing via `RWByteAddressBuffer.Store<T>`.
   - Confirms every stage matches CPU ground truth and all 4 stages produce 100% identical bit-exact output (56/56 `u32` words) on both adapters.
3. `entry422_groupshared_structs_arrays_atomics_as_ms_live_gpu_e2e`:
   - Compiles pure unmodified HLSL `as_6_5 -> ms_6_5 -> ps_6_5` meshlet-culling and compaction shaders using nested `groupshared` structs, struct arrays, scalar/index arrays, separate `TaskPayload`, `GroupMemoryBarrierWithGroupSync()`, and all 8 `Interlocked*` atomics (`Add`, `Min`, `Max`, `And`, `Or`, `Xor`, `Exchange`, `CompareExchange`).
   - Verifies exact deterministic reductions, valid CAS winner invariants (`count(prev == 0) == 1`), exact compacted meshlet ID permutation, and every pixel of the `8x4` `R32G32B32A32_UINT` render target on both adapters.
4. `entry422_dx12u_typed_buffer_rwbuffer_live_gpu_e2e`:
   - Compiles pure unmodified HLSL `ms_6_5`, `as_6_5 -> ms_6_5`, and `lib_6_5` DXR shaders using `Buffer<uint>`, `Buffer<float4>`, `RWBuffer<uint>`, and `RWBuffer<float4>` with `.Load()`, `[]`, `.GetDimensions()`, and writes across `R32_UINT`, `R32G32B32A32_FLOAT`, and `R8G8B8A8_UNORM`.
   - Confirms `SampledBuffer` (46) and `ImageBuffer` (47) SPIR-V capabilities and bit-exact readback across all three formats and all three pipeline types on both adapters.

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Lavapipe (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `task=true`, `rt_pipe=true`):
  - `entry422_`: **4 passed, 0 failed, 0 ignored** (0.75s)
  - `entry421_`: **4 passed, 0 failed, 0 ignored** (0.81s)
  - `entry418_`: **4 passed, 0 failed, 0 ignored** (10.42s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `task=true`, `rt_pipe=true`):
  - `entry422_`: **4 passed, 0 failed, 0 ignored** (0.68s)
  - `entry421_`: **4 passed, 0 failed, 0 ignored** (0.33s)
  - `entry418_`: **4 passed, 0 failed, 0 ignored** (0.14s; VRS Tier 1/2 skipped cleanly without `VK_KHR_fragment_shading_rate`)
