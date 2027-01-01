# Entry #949: M14 `al-shader` Real DXC SM6.6 Conformance & 1 MiB Stack Fuzzer (Part 8: Native FP16/INT16 Neural Post-FX, 64-bit Atomic Visibility Buffer, Sparse Virtual Texturing, `SV_Barycentrics`/`GetAttributeAtVertex` Edge AA, `SV_InnerCoverage` Voxelization, Compute+Pixel Wave Quad-Ops, Bindless Descriptor Heaps, Meshlet Frustum/Cone AS+MS, Ocean Displacement HS+DS, 4-Layer Instanced CSM GS, DXR 1.1 Procedural+Callable Library, Compute `RayQuery` Volumetric Fog, Dual-Source Blending + `SV_DepthGreaterEqual`)

**Date:** 2027-01-01
**Branch:** `feat/entry949-m14-al-shader-sm66-fp16-i64-sparse-bary-dxr`
**Milestone:** M14 (16 new real Microsoft DXC SM6.6 shader fixtures covering native 16-bit FP16/INT16 neural post-FX, 64-bit integer atomic visibility buffer rasterization, sparse virtual texturing with `CheckAccessFullyMapped`, `SV_Barycentrics` + `GetAttributeAtVertex` analytical edge AA, `SV_InnerCoverage` conservative voxelization, Wave64/Wave32 compute + pixel quad-ops/prefix/ballot, bindless `ResourceDescriptorHeap` + `SamplerDescriptorHeap` with `NonUniformResourceIndex`, meshlet frustum + cone-culling AS/MS, adaptive ocean displacement quad HS/DS, 4-layer instanced CSM geometry shader, 5-export DXR 1.1 procedural AABB + `CallShader` library, compute `RayQuery` volumetric fog, and dual-source blending + `SV_DepthGreaterEqual`, all validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, RDNA2/RDNA4 cache and subgroup audit, and a 1,050-case deterministic fuzzer on a 1 MiB thread stack)

## Summary

1. **16 New Real Microsoft DXC SM6.6 Shader Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry949/*.dxil`):**
   - Compiled 16 advanced HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`):
     - `cs_6_6_fp16_neural_postfx.dxil`: Native 16-bit FP16/INT16 (`-enable-16bit-types`, `float16_t4`, `uint16_t`) neural tonemapping and sharpening compute kernel emitting `Capability::Float16`, `OpTypeFloat 16`, `Capability::Int16`, `OpTypeInt 16`, `OpImageFetch`, and `OpImageWrite`.
     - `cs_6_6_i64_visbuf_raster.dxil`: 64-bit integer atomic visibility buffer software rasterizer operating on `RWStructuredBuffer<uint64_t>` (`StorageClass::StorageBuffer`) with `Capability::Int64`, `Capability::Int64Atomics`, `OpTypeInt 64`, `OpAtomicUMax`, `OpAtomicUMin`, and `OpAtomicIAdd`.
     - `ps_6_6_sparse_virtual_tex.dxil`: Sparse/tiled virtual texturing pixel shader using `Sample(s, uv, offset, clamp, status)` and `CheckAccessFullyMapped(status)` emitting `Capability::SparseResidency`, `OpImageSparseSampleImplicitLod`, `OpImageSparseTexelsResident`, and fallback `OpImageSampleExplicitLod`.
     - `ps_6_6_barycentrics_edge_aa.dxil`: Analytical edge anti-aliasing pixel shader using `SV_Barycentrics` and `GetAttributeAtVertex` emitting `Capability::FragmentBarycentricKHR`, `BuiltIn::BaryCoordKHR`, and `Decoration::PerVertexKHR`.
     - `ps_6_6_inner_coverage_voxel.dxil`: Conservative rasterization voxelization pixel shader using `SV_InnerCoverage` emitting `Capability::FragmentFullyCoveredEXT`, `BuiltIn::FullyCoveredEXT`, and `OpAtomicUMax` into a voxel grid buffer.
     - `cs_6_6_wave_quad_prefix_ballot.dxil` + `ps_6_6_quad_ops_shading.dxil`: Compute and pixel shaders exercising `QuadReadAcrossX`/`Y`/`Diagonal`, `WavePrefixSum`, `WaveActiveBallot`, and `WaveReadLaneFirst` (`Capability::GroupNonUniformQuad`, `GroupNonUniformBallot`, `GroupNonUniformArithmetic`, `OpGroupNonUniformQuadSwap`, `OpGroupNonUniformBallot`, `OpGroupNonUniformIAdd`, `OpGroupNonUniformBroadcastFirst`).
     - `ps_6_6_bindless_material_heap.dxil`: SM6.6 bindless material pixel shader indexing `ResourceDescriptorHeap` and `SamplerDescriptorHeap` with `NonUniformResourceIndex` (`Capability::RuntimeDescriptorArray`, `Decoration::NonUniform`, `OpImageSampleImplicitLod`).
     - `as_6_6_meshlet_frustum_cone_cull.dxil` + `ms_6_6_meshlet_frustum_cone_gen.dxil`: Frustum and backface cone-culling Amplification + Mesh Shader pair (`ExecutionModel::TaskEXT` / `MeshEXT`, `Capability::MeshShadingEXT`, `TaskPayloadWorkgroupEXT`, `WavePrefixCountBits`/`WaveActiveCountBits`, `OpEmitMeshTasksEXT`, `OpSetMeshOutputsEXT`, `OutputTrianglesEXT`).
     - `hs_6_6_ocean_displacement.dxil` + `ds_6_6_ocean_displacement.dxil`: Adaptive displacement-mapped ocean/water quad tessellation Hull + Domain Shader pair (`Capability::Tessellation`, `OutputVertices(4)`, `Quads`, `TessLevelOuter`/`TessLevelInner`/`TessCoord`, `OpImageSampleExplicitLod`).
     - `gs_6_6_csm_4layer_instanced.dxil`: Cascaded shadow-map 4-layer instanced Geometry Shader (`[instance(4)]`, `Capability::Geometry`, `ExecutionMode::Invocations(4)`, `Triangles`, `OutputTriangleStrip`, `OutputVertices(3)`, `BuiltIn::InvocationId`, `BuiltIn::Layer`, `OpEmitVertex`, `OpEndPrimitive`).
     - `lib_6_6_dxr11_procedural_callable.dxil`: DXR 1.1 library exporting 5 shaders (`ProceduralRayGen`, `SphereAabbIntersection`, `ProceduralClosestHit`, `BrdfMaterialCallable`, `SkyMiss`) exercising procedural AABB `OpReportIntersectionKHR`, `OpExecuteCallableKHR` (`CallableDataKHR` / `IncomingCallableDataKHR`), and primary + shadow `OpTraceRayKHR`, all validated across Wave64 and Wave32.
     - `cs_6_6_rayquery_volumetric_fog.dxil`: Compute `RayQuery` volumetric fog transmittance marcher (`Capability::RayQueryKHR`, `OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, 3D fog volume `OpImageWrite`).
     - `ps_6_6_dual_src_blend_depth_ge.dxil`: Dual-source blending (`SV_Target0` + `SV_Target1`, `Location 0` and `Location 1`) pixel shader with conservative `SV_DepthGreaterEqual` output (`DepthReplacing`, `DepthGreater`, `BuiltIn::FragDepth`).

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,050-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry949_dxc_sm66_fp16_i64_sparse_bary_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 15 single-entry fixtures plus all 5 DXR 1.1 library exports (80 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules = 82 total external validations).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry949_fuzz_1050_fp16_i64_sparse_bary_dxr_1mib_stack` executing 800 deterministic DXIL mutations across all 16 fixtures (including DXR library export compilation) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=565, lower_ok=407, opt_ok=407, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 15 single-entry SM6.6 fixtures and all 5 DXR 1.1 library exports across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules (82 total external validations).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry949_dxc_sm66_fp16_i64_sparse_bary_dxr_fuzz -j 3`: PASS (6 Entry #949 tests, including all 82 external `spirv-val.exe` validations).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test entry949_dxc_sm66_fp16_i64_sparse_bary_dxr_fuzz -j 3`: PASS (6 Entry #949 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
