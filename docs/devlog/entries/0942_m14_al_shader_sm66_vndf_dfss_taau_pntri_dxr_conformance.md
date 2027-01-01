# Entry #942: M14 `al-shader` Real DXC SM6.6 Engine Workloads Conformance (GGX VNDF Stochastic SSR, 8-Layer Terrain Splatting, 3D Multigrid Fluid, VTF Crowd Skinning, 3D SDF Soft Shadows, Temporal Upscaling TAAU, Quadtree Terrain Meshlet AS/MS, Spatial Hash Grid Compute, Eye/Skin SSS PBR, Polyline Miter GS, PN-Triangles Curved Tessellation HS/DS, and Multi-Bounce GI DXR 1.1 Library + Khronos `spirv-val`, RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry942-m14-al-shader-sm66-vndf-dfss-taau-pntri-dxr`
**Milestone:** M14 (14 new real Microsoft DXC SM6.6 engine workload shader fixtures covering GGX VNDF stochastic SSR, 8-layer height-blended terrain splatting, 3D multigrid fluid pressure relaxation, VTF instanced crowd skinning, 3D SDF soft shadows, temporal upscaling TAAU, quadtree terrain meshlet AS/MS, 3D spatial hash grid compute, eye/skin pre-integrated SSS PBR, polyline miter geometry shader, PN-Triangles curved tessellation HS/DS, and a 5-export multi-bounce GI DXR 1.1 library, all validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` RDNA2/RDNA4 Wave32/Wave64 key separation, RDNA2/RDNA4 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **14 New Real Microsoft DXC SM6.6 Engine Workload Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry942/*.dxil`):**
   - Compiled 14 complex HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`):
     - `cs_6_6_ggx_vndf_ssr.dxil`: GGX VNDF Stochastic Screen-Space Reflections compute shader using Eric Heitz visible-normal distribution sampling (`GLSL.std.450` `Sin`/`Cos`/`Sqrt`/`InverseSqrt`), G-buffer `OpImageFetch`, screen-space ray marching (`OpLoopMerge`, `OpImageSampleExplicitLod`), and reflection output writes (`OpImageWrite`).
     - `ps_6_6_terrain_8layer_splat.dxil`: 8-Layer height-blended terrain splatting pixel shader reading dual RGBA splat weight maps (`OpImageSampleImplicitLod`) and `Texture2DArray` albedo/height plus normal/roughness arrays (`Dim::2D` with `Arrayed=1`) using explicit `ddx`/`ddy` footprint derivatives and `SampleGrad` (`OpImageSampleExplicitLod`).
     - `cs_6_6_multigrid_fluid_3d.dxil`: 3D Multigrid Red-Black Gauss-Seidel pressure Poisson relaxation compute kernel (`Dim::3D`) with a `6x6x6` `groupshared` halo tile (`StorageClass::Workgroup`, `OpControlBarrier`), `RWTexture3D` writes (`OpImageWrite`), `WaveActiveSum` residual reduction (`Capability::GroupNonUniformArithmetic`, `OpGroupNonUniformFAdd`), and `InterlockedAdd` (`OpAtomicIAdd`).
     - `vs_6_6_vtf_crowd_skinning.dxil`: Vertex Texture Fetch (VTF) instanced crowd skinning vertex shader (`ExecutionModel::Vertex`, `BuiltIn::InstanceIndex`, `BuiltIn::Position`) reading per-agent `StructuredBuffer` transforms (`StorageClass::StorageBuffer`) and 3x4 baked animation bone rows via `Texture2D::Load` (`OpImageFetch`).
     - `cs_6_6_sdf_soft_shadows_3d.dxil`: 3D Signed Distance Field (SDF) sphere-traced soft shadows compute shader sampling a `Texture3D` global SDF volume (`Dim::3D`, `OpImageSampleExplicitLod`) in a sphere-trace loop (`OpLoopMerge`) with improved penumbra estimation (`GLSL.std.450` `Sqrt`) and `RWTexture2D` output writes.
     - `cs_6_6_taau_temporal_upscale.dxil`: Temporal Anti-Aliasing Upscaling (TAAU) compute shader performing 3x3 YCoCg variance clipping (`GLSL.std.450` `Sqrt`), motion-vector reprojection, 5-tap Catmull-Rom bicubic history resampling (`OpImageSampleExplicitLod`), and resolved output writes (`OpImageWrite`).
     - `as_6_6_quadtree_terrain_cull.dxil` + `ms_6_6_quadtree_terrain_gen.dxil`: Quadtree Terrain Meshlet Amplification + Mesh Shader pair (`ExecutionModel::TaskEXT` / `MeshEXT`, `Capability::MeshShadingEXT`, `TaskPayloadWorkgroupEXT`): frustum and distance LOD culling with `WavePrefixCountBits`/`WaveActiveCountBits` (`Capability::GroupNonUniformBallot`) + `OpEmitMeshTasksEXT`, paired with `OpSetMeshOutputsEXT`, `OutputTrianglesEXT`, heightmap displacement (`OpImageSampleExplicitLod`), and 5x5 terrain meshlet generation (`BuiltIn::Position`).
     - `cs_6_6_spatial_hash_grid.dxil`: 3D spatial hash grid compute shader hashing particle coordinates into prime XOR buckets in `RWStructuredBuffer` (`StorageClass::StorageBuffer`) using `InterlockedExchange` (`OpAtomicExchange`) linked-list head insertion and `InterlockedAdd` (`OpAtomicIAdd`) cell counts.
     - `ps_6_6_eye_skin_sss_pbr.dxil`: Eye/Skin pre-integrated Subsurface Scattering (SSS) PBR pixel shader combining cornea parallax refraction, refracted albedo/normal sampling (`OpImageSampleImplicitLod`), curvature derivatives (`OpFwidth`/`OpDPdx`), pre-integrated SSS LUT sampling (`OpImageSampleExplicitLod`), transmission attenuation (`GLSL.std.450` `Exp`/`Exp2`), and dual-lobe GGX specular.
     - `gs_6_6_polyline_miter.dxil`: Polyline miter Geometry Shader (`ExecutionModel::Geometry`, `Capability::Geometry`, `ExecutionMode::InputLinesAdjacency`, `ExecutionMode::OutputTriangleStrip`, `ExecutionMode::OutputVertices(6)`) emitting mitered quad strips with bevel clamping (`OpEmitVertex`, `OpEndPrimitive`, `BuiltIn::Position`).
     - `hs_6_6_pn_triangles.dxil` + `ds_6_6_pn_triangles.dxil`: PN-Triangles curved tessellation Hull + Domain Shader pair (`ExecutionModel::TessellationControl` / `TessellationEvaluation`, `Capability::Tessellation`, `OutputVertices(3)`, `Triangles`, `VertexOrderCw`, `BuiltIn::TessLevelOuter`/`TessLevelInner`/`TessCoord`) computing Vlachos cubic Bezier surface and quadratic normal control points with displacement mapping (`OpImageSampleExplicitLod`).
     - `lib_6_6_dxr11_multibounce_gi.dxil`: Multi-Bounce GI DXR 1.1 library exporting 5 shaders (`MultiBounceGIRayGen`, `DiffuseBounceClosestHit`, `AlphaCutoutAnyHit`, `SkyDomeMiss`, `ShadowRayMiss`) covering multi-bounce `OpTraceRayKHR` loops (`OpLoopMerge`), secondary shadow ray tracing in ClosestHit, alpha-cutout `OpIgnoreIntersectionKHR`, and sky/shadow miss shaders, all validated across Wave64 and Wave32.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry942_dxc_sm66_vndf_dfss_taau_pntri_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 13 single-entry fixtures plus all 5 DXR 1.1 library exports (72 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules = 74 total external validations).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry942_fuzz_1000_vndf_dfss_taau_pntri_dxr_1mib_stack` executing 750 deterministic DXIL mutations across all 14 fixtures (including DXR library export compilation) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=517, lower_ok=369, opt_ok=369, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 13 single-entry SM6.6 fixtures and all 5 DXR 1.1 library exports across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules (74 total external validations).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry942*" -j 3`: PASS (5 Entry #942 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry942*" -j 3`: PASS (5 Entry #942 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
