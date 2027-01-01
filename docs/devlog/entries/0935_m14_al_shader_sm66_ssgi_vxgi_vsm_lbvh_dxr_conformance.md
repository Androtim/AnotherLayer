# Entry #935: M14 `al-shader` Real DXC SM6.6 Advanced Graphics/Compute Conformance (Dual-Quaternion Skinning, Horizon SSGI, VXGI 3D Cone-Tracing Mips, Virtual Shadow Map Page Lookup, Tearable Cloth Solver, Box-Projected CubeArray IBL, Bokeh DoF Tile Kernel, Procedural Grass Meshlet AS/MS, LBVH Morton Radix-Tree Builder, Thin-Film Iridescent BRDF, 6-Face Instanced Cubemap GS, and DXR 1.1 Hybrid Reflection+Callable Library + Khronos `spirv-val`, RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry935-m14-al-shader-sm66-ssgi-vxgi-vsm-lbvh-dxr`
**Milestone:** M14 (13 new real Microsoft DXC SM6.6 advanced graphics/compute shader fixtures covering dual-quaternion skeletal skinning, horizon-based SSGI, VXGI 3D cone tracing, virtual shadow map page lookup with atomic feedback, tearable XPBD cloth simulation, box-projected CubeArray IBL, bokeh depth-of-field tile reduction, procedural grass meshlet AS/MS, Karras LBVH Morton radix-tree construction, Belcour & Barla thin-film iridescent BRDF, 6-face instanced cubemap geometry shader, and a 6-export DXR 1.1 hybrid reflection + callable material library, all validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` RDNA2/RDNA4 Wave32/Wave64 key separation, RDNA2/RDNA4 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **13 New Real Microsoft DXC SM6.6 Advanced Graphics/Compute Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry935/*.dxil`):**
   - Compiled 13 complex HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`):
     - `cs_6_6_dual_quat_skinning.dxil`: Dual-Quaternion skeletal skinning compute shader with antipodality hemisphere sign correction, dual-part orthogonalization (`GLSL.std.450` `InverseSqrt`/`Sqrt`), and quaternion rotation of vertex positions, normals, and tangents into `RWStructuredBuffer`.
     - `cs_6_6_horizon_ssgi.dxil`: Horizon-Based Screen-Space Global Illumination (SSGI) compute shader reconstructing view space from depth (`OpImageFetch`), marching azimuthal screen-space slices (`OpLoopMerge`, `GLSL.std.450` `Sin`/`Cos`), sampling lit scene radiance (`OpImageSampleExplicitLod`), and writing indirect radiance + visibility to `RWTexture2D` (`OpImageWrite`).
     - `cs_6_6_vxgi_cone_trace.dxil`: Voxel Global Illumination (VXGI) 3D cone-tracing compute shader sampling a mipmapped `Texture3D` voxel radiance volume (`Dim::3D`, `OpImageSampleExplicitLod`, `GLSL.std.450` `Log2`) across 5 diffuse cones and 1 specular reflection cone with front-to-back opacity accumulation.
     - `ps_6_6_vsm_page_lookup.dxil`: Virtual Shadow Map (VSM) pixel shader computing clipmap level via `ddx`/`ddy` footprint derivatives, reading a `Texture2DArray<uint>` page table (`OpImageFetch`), setting residency request bits via `InterlockedOr` (`OpAtomicOr`), and running 4-tap `SampleCmpLevelZero` PCF (`OpImageSampleDrefExplicitLod`) on the physical shadow atlas.
     - `cs_6_6_tearable_cloth_solver.dxil`: Tearable XPBD cloth physics compute solver in `groupshared` memory (`StorageClass::Workgroup`, `OpControlBarrier`, `OpLoopMerge`) performing substep constraint relaxation, strain-threshold link tearing, atomic tear counting (`InterlockedAdd` -> `OpAtomicIAdd`), and sphere collision projection.
     - `ps_6_6_box_proj_cubearray_ibl.dxil`: Parallax-corrected (box-projected) local reflection probe IBL pixel shader sampling `TextureCubeArray` specular and irradiance maps (`Capability::SampledCubeArray`, `Dim::Cube` with `Arrayed=1`, `OpImageSampleExplicitLod`) plus a split-sum BRDF LUT and blending overlapping probes by box falloff weights.
     - `cs_6_6_bokeh_dof_tile.dxil`: Bokeh Depth-of-Field tile compute kernel computing per-tile max Circle of Confusion via `WaveActiveMax` (`Capability::GroupNonUniformArithmetic`, `OpGroupNonUniformFMax`) plus `groupshared` reduction (`StorageClass::Workgroup`, `OpControlBarrier`) and gathering near/far golden-angle spiral bokeh taps into `RWTexture2D`.
     - `as_6_6_grass_meshlet_cull.dxil` + `ms_6_6_grass_meshlet_gen.dxil`: Procedural Grass Meshlet Amplification + Mesh Shader pair (`ExecutionModel::TaskEXT` / `MeshEXT`, `Capability::MeshShadingEXT`, `TaskPayloadWorkgroupEXT`): frustum and distance LOD culling with `WavePrefixCountBits`/`WaveActiveCountBits` + `OpEmitMeshTasksEXT`, paired with `OpSetMeshOutputsEXT`, `OutputTrianglesEXT`, and procedural wind-animated grass blades (`BuiltIn::Position`).
     - `cs_6_6_lbvh_morton_tree.dxil`: Karras (2012) LBVH Morton radix-tree builder compute shader using `firstbithigh` (`GLSL.std.450` `FindUMsb`) longest-common-prefix binary searches (`OpLoopMerge`) to construct internal BVH nodes and parent links in `RWStructuredBuffer`.
     - `ps_6_6_thin_film_iridescence.dxil`: Belcour & Barla thin-film iridescent BRDF pixel shader combining spectral Airy interference (`GLSL.std.450` `Cos`/`Exp2` optical path difference and XYZ-to-RGB integration) with GGX microfacet specular and albedo/thickness texture sampling (`OpImageSampleImplicitLod`).
     - `gs_6_6_cubemap_6face_instanced.dxil`: 6-face instanced cubemap Geometry Shader (`ExecutionModel::Geometry`, `Capability::Geometry`, `ExecutionMode::Triangles`, `ExecutionMode::Invocations(6)`, `ExecutionMode::OutputTriangleStrip`) projecting each triangle into all 6 cubemap faces using `SV_GSInstanceID` (`BuiltIn::InvocationId`) and `SV_RenderTargetArrayIndex` (`BuiltIn::Layer`).
     - `lib_6_6_dxr11_hybrid_refl_callable.dxil`: DXR 1.1 Hybrid Reflection + Callable Material library exporting 6 shaders (`HybridReflRayGen`, `SurfaceClosestHit`, `FoliageAnyHit`, `EnvMiss`, `MetalCallable`, `DielectricCallable`) covering primary `OpTraceRayKHR`, `OpExecuteCallableKHR` (`CallableDataKHR` / `IncomingCallableDataKHR`, `ExecutionModel::CallableKHR`), alpha-cutout `OpIgnoreIntersectionKHR`, and environment miss shading, all validated across Wave64 and Wave32.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry935_dxc_sm66_ssgi_vxgi_vsm_lbvh_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 12 single-entry fixtures plus all 6 DXR 1.1 library exports (72 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules = 74 total external validations).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry935_fuzz_1000_ssgi_vxgi_vsm_lbvh_dxr_1mib_stack` executing 750 deterministic DXIL mutations across all 13 fixtures (including DXR library export compilation) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=532, lower_ok=369, opt_ok=369, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 single-entry SM6.6 fixtures and all 6 DXR 1.1 library exports across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules (74 total external validations).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry935*" -j 3`: PASS (5 Entry #935 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry935*" -j 3`: PASS (5 Entry #935 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
