# Entry #846: M14 `al-shader` DXC SM6.6/SM6.7 Audit (Sparse Residency on 2DArray/CubeArray/3D, Conservative Raster + VRS + Sample Eval + Coverage, WaveMultiPrefix + QuadReadAcross Vectors, DXR 1.1 AnyHit/Intersection/ClosestHit/Miss, Bindless Aliased Heaps + 64-bit Indexing, Dynamic AS/MS/PS 16-bit/32-bit Pipeline, RDNA2 Wave Audit & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry846-m14-al-shader-dxc-sm66-sm67-sparse-vrs-dxr-anyhit-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 AAA fixtures covering 16 SPIR-V modules validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.3` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer)

## Summary

1. **12 New Real Microsoft DXC SM6.6 AAA Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry846/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (2.8 KB to 7.5 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`, plus `-enable-16bit-types` for 16-bit vector/mesh fixtures and `-enable-payload-qualifiers` for the DXR 1.1 library):
     - `ps_6_6_sparse_residency_2darray_cubearray.dxil`: Sparse residency (`CheckAccessFullyMapped`) with `SampleBias`, `SampleGrad`, `Load`, and `GatherRed` status out-parameters on `Texture2DArray<float4>` and `TextureCubeArray<float4>` (verifying `SparseResidency`, `SampledCubeArray`, `OpImageSparseSampleImplicitLod`, `OpImageSparseSampleExplicitLod`, `OpImageSparseFetch`, and `OpImageSparseTexelsResident`).
     - `ps_6_6_sparse_residency_tex3d_load.dxil`: Sparse residency (`CheckAccessFullyMapped`) with `SampleBias`, `SampleGrad`, `SampleLevel`, and `Load` status out-parameters on `Texture3D<float4>` plus `RWTexture3D<float4>` output.
     - `ps_6_6_conservative_vrs_sample_eval_cov.dxil`: Conservative rasterization (`SV_InnerCoverage` / `FullyCoveredEXT`), `SV_SampleIndex`, `SV_ShadingRate` (`ShadingRateKHR`), `EvaluateAttributeAtSample`, `EvaluateAttributeSnapped`, `EvaluateAttributeCentroid`, and `SV_Coverage` (`SampleMask`) output.
     - `cs_6_6_wave_multiprefix_vectors.dxil`: `[WaveSize(32)]` compute shader combining `WaveMatch`, `WaveMultiPrefixSum`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixProduct`, and `WaveMultiPrefixCountBits` on `float4`, `uint4`, `float16_t4` (`half4`), and `uint16_t4`.
     - `ps_6_6_quad_read_across_vectors.dxil`: Fragment shader combining `QuadReadAcrossX`, `QuadReadAcrossY`, and `QuadReadAcrossDiagonal` (`OpGroupNonUniformQuadSwap`) with `WaveMultiPrefixSum`, `WaveMultiPrefixBitAnd`, and `WaveMultiPrefixProduct` on `float4`, `uint4`, and `float16_t4`.
     - `cs_6_6_wave64_multiprefix_quad_half4.dxil`: `[WaveSize(64)]` compute shader combining `QuadReadAcrossX`/`Y`/`Diagonal` and `WaveMultiPrefix*` on `float4`, `uint4`, and `float16_t4`, audited on both `WaveTarget::Wave64` and `WaveTarget::Wave32`.
     - `lib_6_6_dxr_anyhit_proc_intersect_chit_miss.dxil`: DXR 1.1 library exporting 5 entry points (`RayGenMain` with `TraceRay`, `IntersectCapsule` with procedural `ReportHit` and a custom multi-field attribute struct, `AnyHitCutout` with both `IgnoreHit` and `AcceptHitAndEndSearch`, `ClosestHitShade`, and `MissEnv`).
     - `cs_6_6_bindless_aliased_heaps_64bit_idx.dxil`: Dynamic descriptor heap (`ResourceDescriptorHeap` + `SamplerDescriptorHeap`) with `NonUniformResourceIndex` aliasing `StructuredBuffer`, `Texture2D<float4>`, `Texture2D<uint4>`, `Texture2DArray<float4>`, `Texture3D<float4>`, `Buffer<float4>`, `RWBuffer<uint4>`, `ConstantBuffer<ExtraCb>`, `ByteAddressBuffer`, `RWByteAddressBuffer`, `RWTexture2D<float4>`, `SamplerState`, and `SamplerComparisonState` alongside 64-bit (`uint64_t`) heap and byte-offset index arithmetic.
     - `ps_6_6_bindless_nonuniform_sparse_sample.dxil`: Fragment bindless `ResourceDescriptorHeap` + `SamplerDescriptorHeap` with `NonUniformResourceIndex` combined with sparse `SampleBias`/`SampleGrad` residency status and `CheckAccessFullyMapped`.
     - `as_6_6_dynamic_meshlet_cull.dxil`, `ms_6_6_dynamic_counts_packed_16_32.dxil`, and `ps_6_6_packed_mesh_vrs_shading_rate.dxil`: Amplification -> Mesh -> Pixel pipeline with wave-compacted meshlet culling, packed 16-bit/32-bit payload, runtime-variable `SetMeshOutputCounts`, 32-bit and 16-bit packed vertex/primitive attributes (`PerPrimitiveEXT`), `SV_CullPrimitive`, `SV_ShadingRate` (`PrimitiveShadingRateKHR` / `ShadingRateKHR`), `SV_InnerCoverage`, `SV_SampleIndex`, `EvaluateAttributeAtSample`, and `SV_Coverage` output.

2. **Conformance, Optimizer Fixed-Point, RDNA2 Wave Audit & 1,000-Case Fuzzer (`crates/al-shader/tests/entry846_dxc_sm66_sm67_sparse_vrs_dxr_anyhit_fuzz.rs`):**
   - Verified deterministic PSV0/reflection metadata, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip determinism, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` on all 16 SPIR-V modules (11 standalone + 5 DXR library exports), both pre-opt and post-opt, plus both `WaveTarget::Wave64` and `WaveTarget::Wave32` on the wave compute fixtures and RDNA2 IR `lower_wave64_to_wave32` + `structurize_cfg` + `emit_spirv`.
   - Added `entry846_fuzz_1000_dxil_spv_opt_validator` executing 750 deterministic DXIL mutations across all 12 fixtures and 250 direct SPIR-V mutations across all 16 lowered modules through `parse_dxbc_container`, PSV0, reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics (`dxbc_ok=495, lower_ok=282, opt_ok=282, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 16 DXIL-lowered SPIR-V modules (11 standalone + 5 DXR exports, pre-opt and post-opt), Wave64 and Wave32 targets on both wave compute fixtures, and RDNA2 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`, `-j 6`):**
  - `cargo test -p al-shader --test entry846_dxc_sm66_sm67_sparse_vrs_dxr_anyhit_fuzz --test entry841_dxc_sm66_sm67_wave_dxr_mesh_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 6`: PASS (7/7 + 6/6 + 6/6).
  - `cargo clippy -p al-shader --all-targets -j 6 -- -D warnings`: PASS.
- **WSL Linux (`/home/androtim/al-cache/target-wsl-slot1`, `-j 6`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 6 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry846_dxc_sm66_sm67_sparse_vrs_dxr_anyhit_fuzz --test entry841_dxc_sm66_sm67_wave_dxr_mesh_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 6`: PASS (7/7 + 6/6 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-846`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-846`: PASS.
