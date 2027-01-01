# Entry #925: M14 `al-shader` Real DXC SM6.6 Complex Simulation and Shader Conformance (Nested Switch/Loop CFG, Triplanar POM `SampleGrad`, WavePrefix Radix/Histogram, Instanced Foliage + `SV_Coverage`, Atrous Wavelet Denoiser, Gerstner Water Refraction, 2D Fluid Advection/Vorticity, Adjacency GS Silhouette (`triangleadj`), Terrain Displacement Quad Tessellation HS/DS, 2D FFT Butterfly, DXR 1.1 Path-Tracer Library, and FP16/DP4a ML Super-Resolution Tile Kernel + Khronos `spirv-val`, RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry925-m14-al-shader-sm66-sim-pom-fft-pathtrace-ml`
**Milestone:** M14 (13 new real Microsoft DXC SM6.6 complex simulation, shading, geometry, tessellation, FFT, DXR 1.1 path-tracing, and FP16/DP4a ML super-resolution fixtures validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, HS->DS tessellation linkage audit, `LocalShaderCache` RDNA2/RDNA4 Wave32/Wave64 key separation, RDNA2/RDNA4 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **13 New Real Microsoft DXC SM6.6 Simulation and Shader Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry925/*.dxil`):**
   - Compiled 13 complex HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`, plus `-enable-16bit-types` for the FP16/DP4a ML kernel):
     - `cs_6_6_nested_switch_loop_cfg.dxil`: Compute shader with nested `switch` inside loops, inner `for`/`while` loops inside `switch` cases, `break`/`continue`, and cross-case phi merges (`OpLoopMerge`, `OpSwitch`, `StorageClass::StorageBuffer`).
     - `ps_6_6_triplanar_pom_samplegrad.dxil`: Triplanar blending + Parallax Occlusion Mapping Pixel Shader using explicit `ddx`/`ddy` screen-space derivatives (`OpDPdxCoarse`/`OpDPdyCoarse`) and `SampleGrad` (`OpImageSampleExplicitLod` with `ImageOperands::Grad`).
     - `cs_6_6_waveprefix_radix_histogram.dxil`: 4-bit radix sort histogram and prefix-scan scatter compute shader using `WavePrefixCountBits`, `WaveActiveCountBits`, `WavePrefixSum` (`Capability::GroupNonUniformBallot`, `Capability::GroupNonUniformArithmetic`, `OpGroupNonUniformIAdd`), `groupshared` histograms (`StorageClass::Workgroup`), `GroupMemoryBarrierWithGroupSync` (`OpControlBarrier`), and `InterlockedAdd` (`OpAtomicIAdd`).
     - `ps_6_6_instanced_foliage_coverage.dxil`: Instanced foliage Pixel Shader using `SV_IsFrontFace` (`BuiltIn::FrontFacing`), `SV_Coverage` input and rotated alpha-to-coverage output (`BuiltIn::SampleMask`), and `OpImageSampleImplicitLod`.
     - `cs_6_6_atrous_wavelet_denoiser.dxil`: Edge-stopping 5x5 A-Trous wavelet spatial denoiser compute shader combining B3-spline tap weights with normal, depth, and luminance edge-stopping terms (`OpImageFetch`, `OpImageWrite`, `GLSL.std.450` `Exp2`/`Sqrt`).
     - `ps_6_6_gerstner_water_refraction.dxil`: 4-wave Gerstner water surface Pixel Shader computing trigonometric normal perturbations (`GLSL.std.450` `Sin`/`Cos`), Schlick Fresnel, Snell chromatic-aberration refraction (`OpImageSampleImplicitLod`), and Beer-Lambert depth absorption (`Exp2`/`Log2`).
     - `cs_6_6_fluid_advection_vorticity.dxil`: 2D Eulerian fluid simulation compute shader performing semi-Lagrangian backtraced velocity/dye advection (`OpImageSampleExplicitLod`), central-difference curl sampling (`OpImageFetch`), vorticity confinement force, and dual `RWTexture2D` outputs (`OpImageWrite`).
     - `gs_6_6_silhouette_triangleadj.dxil`: Adjacency Geometry Shader (`ExecutionModel::Geometry`, `Capability::Geometry`, `ExecutionMode::InputTrianglesAdjacency`, `ExecutionMode::OutputTriangleStrip`) detecting silhouette edges against neighbor faces and emitting extruded fin strips (`OpEmitVertex`, `OpEndPrimitive`, `BuiltIn::Position`).
     - `hs_6_6_terrain_quad_tess.dxil` + `ds_6_6_terrain_quad_displace.dxil`: Terrain displacement quad tessellation Hull and Domain Shaders (`ExecutionModel::TessellationControl` / `TessellationEvaluation`, `Capability::Tessellation`, `ExecutionMode::OutputVertices`, `ExecutionMode::Quads`, `BuiltIn::TessLevelOuter`, `BuiltIn::TessLevelInner`, `BuiltIn::TessCoord`, heightmap `SampleLevel` displacement, finite-difference normals), validated with `validate_tessellation_spirv` and HS->DS output/input location linkage checks.
     - `cs_6_6_fft_2d_butterfly.dxil`: 64-point radix-2 Cooley-Tukey 2D FFT butterfly compute shader in `groupshared` ping-pong complex buffers (`StorageClass::Workgroup`, `OpControlBarrier`, `OpBitReverse` for `reversebits`, `GLSL.std.450` `Sin`/`Cos` twiddle factors, `OpImageFetch`, `OpImageWrite`).
     - `lib_6_6_dxr11_pathtracer.dxil`: Multi-export DXR 1.1 path-tracer library exporting `PathTraceRayGen` (`ExecutionModel::RayGenerationKHR`, `OpTraceRayKHR`, `RayPayloadKHR`), `PathTraceClosestHit` (`ExecutionModel::ClosestHitKHR`, `IncomingRayPayloadKHR`, `HitAttributeKHR`), `PathTraceAnyHit` (`ExecutionModel::AnyHitKHR`, `OpIgnoreIntersectionKHR`, `HitAttributeKHR`), and `PathTraceMiss` (`ExecutionModel::MissKHR`, `IncomingRayPayloadKHR`), all validated across Wave64 and Wave32.
     - `cs_6_6_fp16_dp4a_ml_superres.dxil`: FP16 (`float16_t` / `Capability::Float16`) + DP4a (`dot4add_i8packed`, `dot4add_u8packed`, `pack_s8`, `pack_u8`) ML super-resolution tile kernel with `groupshared float16_t4` tile memory, LeakyReLU, residual skip connection, and `RWTexture2D<float4>` output.

2. **Conformance, Stage Linkage, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry925_dxc_sm66_sim_pom_fft_pathtrace_ml_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 12 single-entry fixtures plus all 4 DXR 1.1 library exports (64 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules).
   - Verified HS->DS tessellation stage linkage (`hs_6_6_terrain_quad_tess.dxil` -> `ds_6_6_terrain_quad_displace.dxil`: every DS input location is emitted by HS).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry925_fuzz_1000_sim_pom_fft_dxr_ml_1mib_stack` executing 750 deterministic DXIL mutations across all 13 fixtures (including DXR library export compilation) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=528, lower_ok=387, opt_ok=387, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 single-entry SM6.6 fixtures and all 4 DXR 1.1 library exports across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules (66 total external validations).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry925*" -j 3`: PASS (5 Entry #925 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry925*" -j 3`: PASS (5 Entry #925 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
