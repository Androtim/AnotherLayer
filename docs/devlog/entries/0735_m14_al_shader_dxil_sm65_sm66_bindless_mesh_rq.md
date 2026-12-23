# Entry 0735: M14 `al-shader` Real DXC SM6.5/SM6.6 DXIL Coverage (Bindless Heaps, Mesh/Amplification Shaders, Inline RayQuery)

**Date:** 2026-12-23
**Branch:** `entry735-m14-al-shader-dxil-sm65-sm66-bindless-mesh-rq`
**Milestone:** M14 (real Microsoft DXC Shader Model 6.5/6.6 binary DXIL lowering and Khronos `spirv-val` verification)

## Summary

Compiled 12 real HLSL shaders with official Microsoft `dxc.exe` (Shader Models `cs_6_5`, `ps_6_5`, `as_6_5`, `ms_6_5`, and `cs_6_6`) covering SM6.6 dynamic bindless heaps (`ResourceDescriptorHeap` / `SamplerDescriptorHeap`), SM6.5 Mesh and Amplification Shaders (`ms_6_5` / `as_6_5`), and SM6.5 inline `RayQuery`. Audited every lowered SPIR-V 1.5 module with both internal `validate_spirv` and Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`) plus `spirv-dis.exe`.

The real DXC binary audit uncovered and fixed three production shader-lowering bugs, and cleanly split `dxil.rs` into submodules so every source file stays well below the 950 KiB limit.

## What Was Fixed & Added

### `crates/al-shader/src/dxil.rs`
- **RayQuery `constRayFlags` propagation (`DXOP_ALLOCATE_RAY_QUERY` + `DXOP_RAY_QUERY_TRACE_RAY_INLINE`):** `dx.op.allocateRayQuery` passes template ray flags (such as `RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`) separately from `dx.op.rayQuery_TraceRayInline`'s dynamic `rayFlags`. Previously `constRayFlags` was ignored, dropping compile-time ray flags in `OpRayQueryInitializeKHR`. `DxilSpirvCtx` now tracks `constRayFlags` per allocated RayQuery handle and bitwise-ORs it with dynamic `rayFlags` (folding constants when both are constant or emitting `OpBitwiseOr` when dynamic).
- **SM6.6 Bindless `RaytracingAccelerationStructure` (`ResourceDescriptorHeap[tlasIdx]`):** Added `SPIRV_BINDING_BINDLESS_ACCEL_ARRAY` (binding `100`), tracked `BindlessHeapResKind::AccelerationStructure` usage and non-uniformity in `detect_bindless_usage_in_func`, emitted `OpTypeRuntimeArray(OpTypeAccelerationStructureKHR)` with `RuntimeDescriptorArray` / `SPV_EXT_descriptor_indexing`, and unified `load_accel_handle` so both `DXOP_RAY_QUERY_TRACE_RAY_INLINE` and `DXOP_TRACE_RAY` support static and bindless acceleration structure handles (with `NonUniform` decorations when indexed non-uniformly).
- **Multi-shape SM6.6 Bindless Texture & StorageImage Heaps:** Previously bindless `ResourceDescriptorHeap[]` textures always lowered to a single 2D `OpTypeImage`, truncating 3D/Cube/2DArray coordinates. `detect_bindless_usage_in_func` now tracks the exact DXIL resource shape bitmask (`1..=9`) from `dx.op.annotateHandle` (`ResourceProperties` word0) and declares per-shape `OpTypeRuntimeArray(OpTypeImage ...)` variables aliased onto `SPIRV_BINDING_BINDLESS_TEX_ARRAY` (`80`) and `SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY` (`83`), preserving native `Cube`, `2DArray`, `3D`, and `1D` image types and full coordinates.
- **Submodule split for file-size hygiene:** Extracted `dxil_bitstream.rs` (LLVM bitstream reader), `dxil_bitcode_builder.rs` (`BitcodeWriter` and M8/M10 test container builders, re-exported via `pub use`), and `dxil_spv16_audit_tests.rs` from `dxil.rs`, bringing `dxil.rs` from 1,041,859 bytes down to ~919 KiB.

## New Real DXC Fixtures & Integration Tests

Added 12 compact real Microsoft `dxc.exe` binary `.dxil` fixtures (1.9 to 2.9 KiB each) under `crates/al-shader/tests/fixtures/entry735/` and integration tests in `crates/al-shader/tests/entry735_dxil_sm65_sm66_bindless_mesh_rq.rs`:
- **SM6.6 Bindless Dynamic Resources (`cs_6_6`):**
  - `sm66_bindless_heap.dxil`: `ResourceDescriptorHeap` (`Texture2D`, `StructuredBuffer`, `RWStructuredBuffer`) + `SamplerDescriptorHeap` with `NonUniformResourceIndex`.
  - `sm66_bindless_advanced.dxil`: bindless `ConstantBuffer`, `RWTexture2D` (`GetDimensions`, load, store), `RWByteAddressBuffer`, `Texture2D<uint4>`, and `SamplerComparisonState` (`SampleCmpLevelZero`).
  - `sm66_bindless_shapes_phi.dxil`: conditional `select` across non-uniform `Texture2D` handles plus bindless `TextureCube` and `Texture2DArray` verifying multi-shape `OpTypeImage` emission.
  - `sm66_bindless_rayquery.dxil`: bindless `RaytracingAccelerationStructure` loaded from `ResourceDescriptorHeap` combined with inline `RayQuery<RAY_FLAG_FORCE_OPAQUE>`.
- **SM6.5 Mesh & Amplification Shaders (`as_6_5` / `ms_6_5`):**
  - `sm65_amplification.dxil`: `groupshared Payload` population, `GroupMemoryBarrierWithGroupSync`, and `DispatchMesh` (`OpEmitMeshTasksEXT`).
  - `sm65_as_mixed_groupshared.dxil`: mixed `Workgroup` scratch memory plus `TaskPayloadWorkgroupEXT` payload and dynamic `DispatchMesh` count.
  - `sm65_mesh.dxil`: triangle mesh shader reading `in payload`, `SetMeshOutputCounts` (`OpSetMeshOutputsEXT`), `StoreVertexOutput`, `StorePrimitiveOutput` (`SV_CullPrimitive` + per-primitive attributes), and `EmitIndices`.
  - `sm65_mesh_lines.dxil`: line-topology mesh shader (`OutputLinesEXT`) with dynamic `SetMeshOutputCounts`, local `groupshared` scratch, multi-row vertex attributes, and `SV_RenderTargetArrayIndex` / `SV_ViewportArrayIndex` / `SV_PrimitiveID`.
- **SM6.5 Inline RayQuery (`cs_6_5` / `ps_6_5`):**
  - `sm65_rayquery_cs.dxil`: full traversal loop with `AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CandidateType`, `CandidateTriangleRayT`, `CandidateTriangleBarycentrics`, `CommitNonOpaqueTriangleHit`, `Abort`, `CommittedStatus`, `CommittedRayT`, `CommittedTriangleBarycentrics`, and committed instance/geometry/primitive/front-face queries.
  - `sm65_rayquery_ps.dxil`: pixel-shader inline RayQuery shadow test verifying `constRayFlags = 5` (`RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`) reaches `OpRayQueryInitializeKHR`.
  - `sm65_rayquery_procedural.dxil`: procedural AABB hit (`CommitProceduralPrimitiveHit` -> `OpRayQueryGenerateIntersectionKHR`), 3x4 object/world transform queries, ray origin/direction/tMin/flags queries, and combined `constRayFlags | dynamicRayFlags = 20`.
  - `sm65_rayquery_dual_and_cand.dxil`: two independent `RayQuery` handles in one compute shader with distinct flag combinations (`0` and `37`) plus candidate transform and instance/geometry/primitive queries.

## Verification

- **Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`):** PASS (exit 0 on all 12 emitted `.spv` modules, 0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-735`: PASS.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-735`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
