# Entry #917: M14 `al-shader` Real DXC SM6.6 AAA Rendering Pipeline Conformance (PBR G-Buffer VS/PS, Deferred GGX/IBL/CSM, Hi-Z SSR, Clustered Light Culling, TAA YCoCg + Bicubic, GPU Skinning + Morphs, Volumetric Fog 3D Froxels, Atmospheric Sky LUT, Hi-Z Occlusion Indirect Culling, Meshlet AS/MS, Inline RayQuery RTAO + Khronos `spirv-val`, RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry917-m14-al-shader-aaa-pbr-ssr-taa-volfog-meshlet`
**Milestone:** M14 (13 new real Microsoft DXC SM6.6 AAA rendering pipeline fixtures validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, VS->PS and AS->MS stage linkage audits, `LocalShaderCache` RDNA2/RDNA4 Wave32/Wave64 key separation, RDNA2/RDNA4 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **13 New Real Microsoft DXC SM6.6 AAA Pipeline Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry917/*.dxil`):**
   - Compiled 13 realistic AAA rendering pipeline HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`):
     - `vs_6_6_pbr_gbuffer.dxil`: PBR G-Buffer Vertex Shader with 4-bone skinning (`StructuredBuffer<float4x4>`), TBN transform, current/previous clip-space velocity outputs, `SV_Position` (`BuiltIn::Position`), and 6 interpolated output locations.
     - `ps_6_6_pbr_gbuffer_4mrt.dxil`: 4-MRT PBR G-Buffer Pixel Shader (`SV_Target0..3`) with alpha-test `clip` (`OpDemoteToHelperInvocation`/`OpKill`), TBN tangent-space normal unpacking, ORM material sampling (`OpImageSampleImplicitLod`), and screen-space motion vectors.
     - `ps_6_6_deferred_ggx_ibl_csm.dxil`: Deferred Cook-Torrance GGX PBR lighting Pixel Shader with `TextureCube` irradiance/prefiltered radiance IBL (`Dim::Cube`), BRDF LUT (`OpImageSampleExplicitLod`), and 4-cascade CSM 3x3 PCF shadow sampling via `Texture2DArray<float>` `SampleCmpLevelZero` (`OpImageSampleDrefExplicitLod`).
     - `cs_6_6_hiz_ssr.dxil`: Hi-Z Screen-Space Reflections compute shader using hierarchical depth pyramid stepping (`OpImageFetch`), `WaveActiveMin`/`WaveActiveMax` (`OpGroupNonUniformFMin`/`OpGroupNonUniformFMax`, `Capability::GroupNonUniformArithmetic`) for wave-level coherence early-out, and `RWTexture2D<float4>` output (`OpImageWrite`).
     - `cs_6_6_clustered_light_culling.dxil`: Clustered Light Culling compute shader performing sphere-vs-AABB cluster intersection tests, `groupshared` (`StorageClass::Workgroup`) `InterlockedAdd` (`OpAtomicIAdd`) + `GroupMemoryBarrierWithGroupSync` (`OpControlBarrier`) compaction, and global light-list allocation.
     - `cs_6_6_taa_resolve_ycocg_bicubic.dxil`: TAA Resolve compute shader with 3x3 YCoCg neighborhood variance clamping (`OpImageFetch`), 5-tap Catmull-Rom bicubic history sampling (`OpImageSampleExplicitLod`), and `RWTexture2D<float4>` output (`OpImageWrite`).
     - `cs_6_6_gpu_skinning_morph.dxil`: GPU Skinning + Morph-Target compute shader reading base vertices, morph deltas, and 3x4 bone matrix palettes from `ByteAddressBuffer` (`StorageClass::StorageBuffer`, `OpBitcast`) and writing skinned vertices to `RWByteAddressBuffer`.
     - `cs_6_6_volfog_froxel_scatter_integrate.dxil`: Volumetric Fog 3D Froxel Scattering + Integration compute shader marching Z slices with `Texture3D<float4>` trilinear `SampleLevel` (`Dim::Dim3D`, `OpImageSampleExplicitLod`), Henyey-Greenstein phase function, Beer-Lambert transmittance integration, and `RWTexture3D<float4>` output (`OpImageWrite`).
     - `ps_6_6_atmospheric_sky_lut.dxil`: Atmospheric Sky Rayleigh/Mie Scattering LUT Pixel Shader performing 16-step exponential Rayleigh/Mie/ozone transmittance raymarching with ray-sphere intersection (`GLSL.std.450` `Exp2`, `Log2`, `Sqrt`).
     - `cs_6_6_hiz_occlusion_indirect_cull.dxil`: GPU Frustum (6-plane) + Hi-Z Occlusion Culling compute shader (`OpImageSampleExplicitLod`) writing surviving `DrawIndexedInstancedIndirect` arguments into `RWByteAddressBuffer` with atomic draw count compaction (`OpAtomicIAdd`).
     - `as_6_6_meshlet_cull.dxil`: Meshlet Culling Amplification Shader (`ExecutionModel::TaskEXT`, `Capability::MeshShadingEXT`) with frustum + normal-cone culling, `WavePrefixCountBits`/`WaveActiveCountBits` (`Capability::GroupNonUniformBallot`) compaction into `TaskPayloadWorkgroupEXT`, and `DispatchMesh` (`OpEmitMeshTasksEXT`).
     - `ms_6_6_meshlet_packed_indices.dxil`: Packed-Index Mesh Shader (`ExecutionModel::MeshEXT`, `Capability::MeshShadingEXT`, `OutputTrianglesEXT`) consuming `in payload` (`TaskPayloadWorkgroupEXT`), calling `SetMeshOutputCounts` (`OpSetMeshOutputsEXT`), unpacking 8-bit triangle indices from `ByteAddressBuffer`, and emitting per-primitive `SV_PrimitiveID` (`BuiltIn::PrimitiveId`) and `SV_CullPrimitive` (`BuiltIn::CullPrimitiveEXT`, `Decoration::PerPrimitiveEXT`).
     - `cs_6_6_rayquery_rtao_reflections.dxil`: Inline `RayQuery` compute shader (`Capability::RayQueryKHR`) tracing 4 Halton-sequence cosine-hemisphere ambient occlusion rays plus a glossy reflection ray using `OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, `OpRayQueryGetIntersectionTKHR`, and `OpRayQueryGetIntersectionBarycentricsKHR`.

2. **Conformance, Stage Linkage, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry917_dxc_sm66_aaa_pbr_ssr_taa_volfog_meshlet_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 13 AAA fixtures (52 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules).
   - Verified VS->PS stage linkage (`vs_6_6_pbr_gbuffer.dxil` -> `ps_6_6_pbr_gbuffer_4mrt.dxil`: every PS input location is emitted by VS) and AS->MS stage linkage (`as_6_6_meshlet_cull.dxil` -> `ms_6_6_meshlet_packed_indices.dxil`: matching `TaskPayloadWorkgroupEXT` handoff into `OpEmitMeshTasksEXT` / `OpSetMeshOutputsEXT`).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry917_fuzz_1000_aaa_dxil_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL mutations across all 13 AAA fixtures plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=516, lower_ok=357, opt_ok=357, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 13 real DXC SM6.6 AAA fixtures across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry917*" -j 3`: PASS (5 Entry #917 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry917*" -j 3`: PASS (5 Entry #917 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
