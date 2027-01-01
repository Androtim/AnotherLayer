# Entry #930: M14 `al-shader` Real DXC SM6.6 Advanced Rendering Conformance (ReSTIR RTGI Reservoir RayQuery, Clearcoat/Anisotropic/SSS PBR, Hair Strand Constraint Solver, Deferred Decal Projection, ACES+LUT3D Post-FX, SVT Page Feedback, Quantized Meshlet AS/MS, Particle Sort, Volumetric Cloud Raymarch, PCSS Soft Shadows, `lineadj` Ribbon GS, and Multi-HitGroup DXR 1.1 Library + Khronos `spirv-val`, RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry930-m14-al-shader-sm66-restir-svt-clouds-pcss-dxr`
**Milestone:** M14 (13 new real Microsoft DXC SM6.6 advanced rendering shader fixtures covering inline RayQuery ReSTIR RTGI, multi-lobe PBR, XPBD hair simulation, deferred OBB decals, ACES+LUT3D post-processing, SVT page feedback, quantized meshlet AS/MS, bitonic particle sort, volumetric clouds, PCSS soft shadows, `lineadj` ribbon geometry, and a 6-export multi-hitgroup DXR 1.1 library, all validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` RDNA2/RDNA4 Wave32/Wave64 key separation, RDNA2/RDNA4 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **13 New Real Microsoft DXC SM6.6 Advanced Rendering Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry930/*.dxil`):**
   - Compiled 13 complex HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`):
     - `cs_6_6_restir_rtgi_rayquery.dxil`: ReSTIR RTGI temporal/spatial reservoir resampling compute shader with inline `RayQuery` visibility verification (`Capability::RayQueryKHR`, `OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, `StructuredBuffer`/`RWStructuredBuffer` reservoirs, and `RWTexture2D` GI output).
     - `ps_6_6_pbr_clearcoat_aniso_sss.dxil`: Multi-lobe PBR Pixel Shader combining GGX anisotropic specular (`ax`/`ay` tangent-frame NDF and Smith visibility), dual-lobe clearcoat BRDF, and pre-integrated LUT + thickness subsurface scattering (`OpImageSampleImplicitLod`, `GLSL.std.450` `Sqrt`).
     - `cs_6_6_hair_strand_solver.dxil`: XPBD hair strand physics compute solver in `groupshared` memory (`StorageClass::Workgroup`, `OpControlBarrier`, `OpLoopMerge`) performing 4 constraint sub-iterations (even/odd distance + skip-2 bending constraints) and capsule collision projection into `RWStructuredBuffer`.
     - `ps_6_6_deferred_decal_project.dxil`: Deferred OBB decal projection Pixel Shader reconstructing world space from depth, clipping outside the unit decal box (`OpDemoteToHelperInvocationEXT`), computing analytical `ddx`/`ddy` gradients for mip-mapped `SampleGrad` (`OpImageSampleExplicitLod` with `ImageOperands::Grad`), and writing 3 MRT outputs (`SV_Target0..2`).
     - `cs_6_6_aces_lut3d_postfx.dxil`: Post-processing compute shader combining HDR bloom, radial vignette, ACES Filmic RRT+ODT tone mapping, `Texture3D` LUT3D color grading (`Dim::3D`, `OpImageSampleExplicitLod`), film grain, and sRGB OETF encoding (`OpImageFetch`, `OpImageWrite`).
     - `ps_6_6_svt_page_feedback.dxil`: Streaming Virtual Texturing (SVT) Pixel Shader computing analytical mip levels (`ddx`/`ddy`/`log2`/`exp2`), querying the page-table texture (`OpImageFetch`), sampling the physical cache atlas with `SampleGrad`, and recording residency feedback via `InterlockedMin` (`OpAtomicUMin`).
     - `as_6_6_quantized_meshlet_cull.dxil` + `ms_6_6_quantized_meshlet_decode.dxil`: Quantized Meshlet Amplification + Mesh Shader pair (`ExecutionModel::TaskEXT` / `MeshEXT`, `Capability::MeshShadingEXT`, `TaskPayloadWorkgroupEXT`): frustum and normal-cone culling with `WavePrefixCountBits`/`WaveActiveCountBits` + `OpEmitMeshTasksEXT`, paired with `OpSetMeshOutputsEXT`, `OutputTrianglesEXT`, and 10-10-10 position + octahedral normal decoding from `ByteAddressBuffer`.
     - `cs_6_6_particle_bitonic_sort.dxil`: Local 128-element bitonic merge sort compute shader in `groupshared` memory (`StorageClass::Workgroup`, `OpControlBarrier`, `OpLoopMerge`) sorting depth-keyed particle indices in `RWStructuredBuffer`.
     - `cs_6_6_volumetric_cloud_raymarch.dxil`: Volumetric cloud raymarcher sampling dual `Texture3D` shape and detail noise textures (`Dim::3D`, `OpImageSampleExplicitLod`) plus weather coverage and blue-noise jitter, evaluating dual-lobe Henyey-Greenstein phase and secondary sun-march Beer-Powder transmittance (`GLSL.std.450` `Exp2`).
     - `ps_6_6_pcss_soft_shadows.dxil`: Percentage-Closer Soft Shadows (PCSS) Pixel Shader running rotated Poisson-disk blocker search (`GLSL.std.450` `Sin`/`Cos`, `OpImageSampleExplicitLod`), penumbra width estimation, and 12-tap variable-radius PCF using `SampleCmpLevelZero` (`OpImageSampleDrefExplicitLod`).
     - `gs_6_6_ribbon_lineadj.dxil`: `lineadj` Ribbon Geometry Shader (`ExecutionModel::Geometry`, `Capability::Geometry`, `ExecutionMode::InputLinesAdjacency`, `ExecutionMode::OutputTriangleStrip`) computing smooth mitered camera-facing ribbon strips from 4 adjacent control points (`OpEmitVertex`, `OpEndPrimitive`, `BuiltIn::Position`).
     - `lib_6_6_dxr11_multi_hitgroup.dxil`: Multi-HitGroup DXR 1.1 library exporting 6 shaders (`MultiHgRayGen`, `OpaqueClosestHit`, `AlphaTestAnyHit`, `GlassClosestHit`, `PrimaryMiss`, `ShadowMiss`) covering primary + shadow `OpTraceRayKHR`, dual closest-hit material groups, alpha-cutout `OpIgnoreIntersectionKHR`, and dual miss shaders, all validated across Wave64 and Wave32.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry930_dxc_sm66_restir_svt_clouds_pcss_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 12 single-entry fixtures plus all 6 DXR 1.1 library exports (72 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules = 74 total external validations).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry930_fuzz_1000_restir_svt_clouds_pcss_dxr_1mib_stack` executing 750 deterministic DXIL mutations across all 13 fixtures (including DXR library export compilation) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=538, lower_ok=388, opt_ok=388, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 single-entry SM6.6 fixtures and all 6 DXR 1.1 library exports across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules (74 total external validations).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry930*" -j 3`: PASS (5 Entry #930 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry930*" -j 3`: PASS (5 Entry #930 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
