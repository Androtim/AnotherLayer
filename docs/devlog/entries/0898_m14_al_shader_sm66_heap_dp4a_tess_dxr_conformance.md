# Entry #898: M14 `al-shader` Real DXC SM6.6 Conformance (Dynamic Resource/Sampler Heaps, DP4a Packed Ops, Explicit WaveSize, Barycentrics/VRS/InnerCoverage, Sparse 3D/CubeArray + CalcLOD, Templated ByteAddressBuffer + Float Atomic, Append/Consume + Coherent UAVs, Groupshared Nested NonUniform, DXR 1.1 Callable/Intersection/Miss, Quad/Isoline Tessellation, Embedded RootSignature + Khronos `spirv-val` + RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry898-sm66-heap-dp4a-tess-dxr`
**Milestone:** M14 (15 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **15 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry898/*.dxil`):**
   - Compiled 15 compact HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `dxcompiler.dll 1.6`):
     - `ps_6_6_dynamic_resource_sampler_heap.dxil`: direct dynamic indexing into `ResourceDescriptorHeap[]` (`Texture2D<float4>` and `ByteAddressBuffer`) and `SamplerDescriptorHeap[]` (`SamplerState`) with `NonUniformResourceIndex` (`Capability::ShaderNonUniform`, `Capability::RuntimeDescriptorArray`, `Decoration::NonUniform`).
     - `cs_6_6_dp4a_pack_unpack_dot2add.dxil`: `-enable-16bit-types` DP4a packed integer and fp16 ops (`pack_s8`, `pack_u8`, `unpack_s8s32`, `unpack_u8u32`, `dot4add_i8packed`, `dot4add_u8packed`, `dot2add`), emitting `Capability::Float16`, `OpBitFieldSExtract`, `OpBitFieldUExtract`, and `OpFConvert`.
     - `cs_6_6_wavesize32_multiprefix_product.dxil`: explicit `[WaveSize(32)]` (verified via `extract_dxil_wave_size == Some(32)`) combined with `WaveMatch`, `WaveMultiPrefixSum`, and `WaveActiveProduct` (`Capability::GroupNonUniformArithmetic`, `OpGroupNonUniformFMul`, plus portable Vulkan 1.2 ballot/broadcast-first/shuffle loop lowering).
     - `ps_6_6_barycentrics_interp_modifiers.dxil`: `SV_Barycentrics` (`Capability::FragmentBarycentricKHR`, `BuiltIn::BaryCoordKHR`) paired with `nointerpolation` (`Decoration::Flat`), `noperspective` (`Decoration::NoPerspective`), `centroid` (`Decoration::Centroid`), and `sample` (`Capability::SampleRateShading`, `Decoration::Sample`).
     - `ps_6_6_vrs_shadingrate_innercoverage.dxil`: Variable Rate Shading Tier 2 `SV_ShadingRate` (`Capability::FragmentShadingRateKHR`, `BuiltIn::ShadingRateKHR`) and conservative rasterization `SV_InnerCoverage` (`Capability::FragmentFullyCoveredEXT`, `BuiltIn::FullyCoveredEXT`).
     - `ps_6_6_sparse_tex3d_cubearray_calc_lod.dxil`: sparse residency `CheckAccessFullyMapped` on `Texture3D<float4>` and `TextureCubeArray<float4>` plus `CalculateLevelOfDetail` and `CalculateLevelOfDetailUnclamped` (`Capability::SparseResidency`, `Capability::SampledCubeArray`, `OpImageSparseSampleImplicitLod`, `OpImageSparseTexelsResident`, `OpImageQueryLod`).
     - `cs_6_6_bab_templated_load_store_fatomic.dxil`: explicit `[WaveSize(64)]` (verified via `extract_dxil_wave_size == Some(64)`), templated `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Store<T>` across 16-bit (`uint16_t`, `float16_t2`), 64-bit (`uint64_t`, `double`), and packed struct payloads, plus `InterlockedCompareExchangeFloatBitwise` (`OpAtomicCompareExchange`, `Float16`, `Int16`, `Int64`, `Float64`).
     - `cs_6_6_append_consume_counters_coherent.dxil`: `AppendStructuredBuffer` and `ConsumeStructuredBuffer` atomic counters paired with `globallycoherent` `RWByteAddressBuffer` and `RWTexture2D<float4>` (`Decoration::Coherent`, atomic counter operations).
     - `cs_6_6_groupshared_nested_nonuniform.dxil`: `groupshared` nested struct arrays (`StorageClass::Workgroup`), `AllMemoryBarrierWithGroupSync` (`OpControlBarrier`), and divergent `NonUniformResourceIndex` sampling (`Capability::ShaderNonUniform`, `Decoration::NonUniform`).
     - `lib_6_6_dxr_callable_intersection_miss.dxil`: DXR 1.1 library with `[shader("callable")]` (`CallableEval`), `[shader("intersection")]` (`ProceduralIntersect` calling `ReportHit`), and `[shader("miss")]` (`SkyMiss` calling `CallShader`), verified via `inspect_dxil_library_entries` and `compile_dxil_library_entry_to_spirv` across all 3 exports (`Capability::RayTracingKHR`, `CallableKHR` + `IncomingCallableDataKHR`, `IntersectionKHR` + `OpReportIntersectionKHR` + `HitAttributeKHR`, `MissKHR` + `OpExecuteCallableKHR` + `IncomingRayPayloadKHR` + `CallableDataKHR`).
     - `hs_6_6_quad_fractional_even.dxil`, `ds_6_6_quad_tess_eval.dxil`, `hs_6_6_isoline_fractional_odd.dxil`, and `ds_6_6_isoline_tess_eval.dxil`: quad (`fractional_even`) and isoline (`fractional_odd`) tessellation HS/DS pairs validated with both `spirv-val` and `validate_tessellation_spirv` (`Capability::Tessellation`, `ExecutionMode::OutputVertices`, `Quads`, `Isolines`, `BuiltIn::TessLevelOuter`, `BuiltIn::TessLevelInner`, `BuiltIn::TessCoord`).
     - `ps_6_6_embedded_rootsig_samplers.dxil`: embedded `[RootSignature("...")]` (`RTS0` chunk) with root constants, SRV descriptor table, anisotropic static sampler (`maxAnisotropy=8`), and comparison static sampler (`COMPARISON_LESS_EQUAL`), verified through both SPIR-V lowering and `parse_dxbc_root_signature`.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry898_dxc_sm66_heap_dp4a_tess_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across all 15 fixtures (including Wave32 variants and all 3 DXR library exports) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
   - Added `entry898_fuzz_1000_dxil_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL mutations across all 15 fixtures (covering `parse_dxbc_container`, `parse_psv0_payload`, `parse_dxbc_root_signature`, `inspect_dxil_library_entries`, `extract_dxil_spirv_bindings_and_wg`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv`) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing in ~2.3s with zero panics (`dxbc_ok=532, lower_ok=421, opt_ok=421, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 15 real DXC SM6.6 fixtures (all single-entry shaders, Wave32 variants, and all 3 DXR 1.1 library exports, pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry898_dxc_sm66_heap_dp4a_tess_dxr_fuzz -j 3`: PASS (295 unit + 5 Entry #898 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry898_dxc_sm66_heap_dp4a_tess_dxr_fuzz -j 3`: PASS (295 unit + 5 Entry #898 tests).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-898`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-898`: PASS.
