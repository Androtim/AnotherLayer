# Entry #911: M14 `al-shader` Real DXC SM6.6 Conformance (Wave Bitwise/Prefix, `EvaluateAttribute*` + `SV_SampleIndex`/`SV_Coverage`, Typed Texture/BAB Atomics, `SV_ClipDistance`/`SV_CullDistance`, `Texture2DArray` `SampleCmpLevelZero`/`GatherCmp`, FP16/Int16 + `f16tof32`/`f32tof16`, Mesh/Amplification `SV_CullPrimitive`, 64-bit Int Arithmetic/Atomics, `SampleBias`/`GetDimensions`, Tiled Groupshared Transpose + Nested CFG, Full DXR 1.1 Intrinsics, Quad Lane Ops + Khronos `spirv-val` + RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry911-m14-al-shader-sm66-wave-eval-clip-mesh-dxr`
**Milestone:** M14 (13 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **13 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry911/*.dxil`):**
   - Compiled 13 compact HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `dxcompiler.dll 1.6`):
     - `cs_6_6_wave_bitwise_prefix.dxil`: `WaveActiveBitAnd`/`Or`/`Xor` (`OpGroupNonUniformBitwiseAnd`/`Or`/`Xor`), `WavePrefixSum`/`WaveActiveSum` (`OpGroupNonUniformIAdd`/`FAdd`), and `WavePrefixProduct`/`WaveActiveProduct` (`OpGroupNonUniformFMul`, `Capability::GroupNonUniformArithmetic`) across both Wave64 and Wave32 targets.
     - `ps_6_6_eval_attr_sample_coverage.dxil`: `EvaluateAttributeCentroid` (`InterpolateAtCentroid`), `EvaluateAttributeAtSample` (`InterpolateAtSample`), `EvaluateAttributeSnapped` (`InterpolateAtOffset`, `Capability::InterpolationFunction`), `SV_SampleIndex` (`BuiltIn::SampleId`, `Capability::SampleRateShading`), and input/output `SV_Coverage` (`BuiltIn::SampleMask`).
     - `cs_6_6_typed_tex_bab_atomics.dxil`: typed `RWTexture2D<uint>` and `RWTexture2D<int>` atomics (`OpImageTexelPointer`) paired with `RWByteAddressBuffer` atomics (`OpAtomicIAdd`, `OpAtomicSMin`, `OpAtomicUMin`, `OpAtomicSMax`, `OpAtomicUMax`, `OpAtomicAnd`, `OpAtomicOr`, `OpAtomicXor`, `OpAtomicExchange`, `OpAtomicCompareExchange`) across both Wave64 and Wave32 targets.
     - `vs_6_6_clip_cull_distance.dxil`: Vertex Shader emitting `SV_Position` (`BuiltIn::Position`), `SV_ClipDistance0` (`float4`, `BuiltIn::ClipDistance`, `Capability::ClipDistance`), and `SV_CullDistance0` (`float2`, `BuiltIn::CullDistance`, `Capability::CullDistance`).
     - `ps_6_6_tex2darray_samplecmp_gathercmp.dxil`: `Texture2DArray<float>` with `SamplerComparisonState` using `SampleCmpLevelZero` (`OpImageSampleDrefExplicitLod`) and `GatherCmp`/`GatherCmpRed` (`OpImageDrefGather`).
     - `cs_6_6_fp16_int16_f16tof32.dxil`: `-enable-16bit-types` compute shader exercising `float16_t`/`float16_t4`, `int16_t`/`uint16_t`, and `f16tof32`/`f32tof16` (`Capability::Float16`, `Capability::Int16`, `OpFConvert`) across both Wave64 and Wave32 targets.
     - `as_6_6_dispatch_mesh_payload.dxil`: Amplification Shader (`ExecutionModel::TaskEXT`, `Capability::MeshShadingEXT`) with `groupshared` payload, wave compaction (`WavePrefixCountBits`/`WaveActiveCountBits`), and `DispatchMesh` (`OpEmitMeshTasksEXT`) across both Wave64 and Wave32 targets.
     - `ms_6_6_cull_primitive_triangles.dxil`: Mesh Shader (`ExecutionModel::MeshEXT`, `Capability::MeshShadingEXT`, `OutputTrianglesEXT`) consuming `in payload`, calling `SetMeshOutputCounts` (`OpSetMeshOutputsEXT`), and emitting per-primitive `SV_CullPrimitive` (`BuiltIn::CullPrimitiveEXT`, `Decoration::PerPrimitiveEXT`) and `SV_PrimitiveID` (`BuiltIn::PrimitiveId`) across both Wave64 and Wave32 targets.
     - `cs_6_6_int64_arith_atomics.dxil`: 64-bit `int64_t`/`uint64_t` arithmetic paired with `RWByteAddressBuffer` 64-bit atomics (`InterlockedAdd64`/`Min64`/`Max64`/`And64`/`Or64`/`Xor64`/`Exchange64`/`CompareExchange64`/`CompareStore64`, `Capability::Int64`, `Capability::Int64Atomics`) across both Wave64 and Wave32 targets.
     - `ps_6_6_samplebias_getdimensions.dxil`: `Texture2D`, `Texture3D`, and `Texture2DArray` `SampleBias` (`OpImageSampleImplicitLod`) and mip-level `GetDimensions` (`OpImageQuerySizeLod`, `OpImageQueryLevels`, `Capability::ImageQuery`).
     - `cs_6_6_tiled_transpose_nested_cfg.dxil`: `[numthreads(8,8,1)]` tiled `groupshared float s_tile[8][9]` matrix transpose (`StorageClass::Workgroup`, `OpControlBarrier`) with nested `for`, `switch`, and `if`/`else` control flow.
     - `lib_6_6_dxr11_full_intrinsics.dxil`: full DXR 1.1 library with 5 exports (`RayGenMain`, `ClosestHitMain`, `AnyHitMain`, `MissMain`, `IntersectMain`) exercising `TraceRay` (`OpTraceRayKHR`), `IgnoreHit` (`OpIgnoreIntersectionKHR`), `AcceptHitAndEndSearch` (`OpTerminateRayKHR`), `ReportHit` (`OpReportIntersectionKHR`), `WorldRayOrigin`/`Direction`, `ObjectRayOrigin`/`Direction`, `RayTMin`/`TCurrent`, `RayFlags`, `InstanceID`/`Index`, `PrimitiveIndex`, `HitKind`, `DispatchRaysIndex`/`Dimensions`, and `ObjectToWorld3x4`/`WorldToObject3x4` (`Capability::RayTracingKHR`) across both Wave64 and Wave32 targets.
     - `ps_6_6_quad_lane_ops.dxil`: Fragment Shader exercising `QuadReadAcrossX`/`Y`/`Diagonal` (`OpGroupNonUniformQuadSwap`) and `QuadReadLaneAt` (`OpGroupNonUniformQuadBroadcast`, `Capability::GroupNonUniformQuad`) across both Wave64 and Wave32 targets.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry911_dxc_sm66_wave_eval_clip_mesh_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across all 13 fixtures (including all 5 DXR 1.1 exports and Wave32 variants) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
   - Added `entry911_fuzz_1000_dxil_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL mutations across all 13 fixtures (covering `parse_dxbc_container`, `parse_psv0_payload`, `parse_dxbc_root_signature`, `inspect_dxil_library_entries`, `extract_dxil_spirv_bindings_and_wg`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv`) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=507, lower_ok=372, opt_ok=372, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 13 real DXC SM6.6 fixtures (including all 5 DXR 1.1 exports and Wave32 variants, pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry911*" -j 3`: PASS (5 Entry #911 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry911*" -j 3`: PASS (5 Entry #911 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
