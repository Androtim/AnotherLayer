# Entry #904: M14 `al-shader` Real DXC SM6.6 Conformance (Texture2DMS Sample Loads, RWTexture3D/2DArray/1D UAVs, Typed Buffer/RWBuffer, Bit/FP64/FP16 Intrinsics, Instanced GS with RT/VP Array Index, 3D Groupshared Atomics, Conservative Depth + FrontFace + PrimitiveID, CubeArray SampleGrad/Gather, Templated CBV + Row/Col Matrices, WaveReadLane/Ballot/Quad, PS Inline RayQuery + Khronos `spirv-val` + RDNA2/RDNA4 Audit & 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `feat/entry904-m14-al-shader-sm66-ms-vol-fp64-gs-rq`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **12 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry904/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `dxcompiler.dll 1.6`):
     - `ps_6_6_tex2dms_sample_pos_count.dxil`: `Texture2DMS<float4>` and `Texture2DMS<uint4>` per-sample loads (`OpImageFetch`) paired with `GetDimensions` (`OpImageQuerySamples`, `Capability::ImageQuery`), `GetSamplePosition`, and `GetRenderTargetSampleCount` across both Wave64 and Wave32 targets.
     - `cs_6_6_rwtex3d_2darray_1d_rmw_dims.dxil`: `RWTexture3D<float4>`, `RWTexture2DArray<uint>`, and `RWTexture1D<float>` read-modify-write (`OpImageRead`, `OpImageWrite`) plus `GetDimensions` (`OpImageQuerySize`, `Capability::ImageQuery`, `Capability::Image1D`/`Sampled1D`) across both Wave64 and Wave32 targets.
     - `cs_6_6_typed_buffer_rwbuffer_load_store.dxil`: typed `Buffer<float4>`, `RWBuffer<float4>`, and `RWBuffer<uint4>` with `GetDimensions` (`OpArrayLength`), `Load` (`OpLoad`), and `Store` (`OpStore`) over `StorageClass::StorageBuffer` across both Wave64 and Wave32 targets.
     - `cs_6_6_bitops_mad_fma_ldexp_frexp_sincos.dxil`: bit-manipulation intrinsics (`firstbithigh` -> `FindUMsb`, `firstbitlow` -> `FindILsb`, `countbits` -> `OpBitCount`, `reversebits` -> `OpBitReverse`) paired with `mad`/`fma` (`Fma`), `ldexp` (`Exp2`), `frexp` (`OpBitcast`), and `sincos` (`Sin`, `Cos`).
     - `cs_6_6_fp64_double_fp16_mixed.dxil`: `-enable-16bit-types` FP64 `double` (`asdouble`, `asuint(double, lo, hi)`, `fma`) combined with `float16_t`/`float16_t2` mixed-precision math (`Capability::Float64`, `Capability::Float16`, `OpFConvert`, `GLSL.std.450 Fma`).
     - `gs_6_6_instanced_rt_vp_array_restart.dxil`: `[instance(4)]` Geometry Shader (`ExecutionModel::Geometry`, `Capability::Geometry`, `Invocations=4`, `Triangles`, `OutputTriangleStrip`, `OutputVertices=6`) emitting `SV_GSInstanceID` (`BuiltIn::InvocationId`), `SV_RenderTargetArrayIndex` (`BuiltIn::Layer`), `SV_ViewportArrayIndex` (`BuiltIn::ViewportIndex`), `OpEmitVertex`, and `RestartStrip()` (`OpEndPrimitive`).
     - `cs_6_6_3d_groupshared_atomics.dxil`: `[numthreads(4,4,4)]` 3D compute shader with `groupshared` 3D array and scalar accumulators (`StorageClass::Workgroup`), `GroupMemoryBarrierWithGroupSync` (`OpControlBarrier`), and `InterlockedMin`/`Max`/`And`/`Or`/`Xor` (`OpAtomicUMin`, `OpAtomicUMax`, `OpAtomicAnd`, `OpAtomicOr`, `OpAtomicXor`).
     - `ps_6_6_conservative_depth_clip_frontface_primid.dxil`: conservative depth output `SV_DepthGreaterEqual` (`DepthReplacing`, `DepthGreater`, `BuiltIn::FragDepth`), `clip()` and `discard` (`OpKill`/`OpDemoteToHelperInvocation`), `SV_IsFrontFace` (`BuiltIn::FrontFacing`), and `SV_PrimitiveID` (`BuiltIn::PrimitiveId`).
     - `ps_6_6_cube_cubearray_samplegrad_gather.dxil`: `TextureCube<float4>` and `TextureCubeArray<float4>` (`Capability::SampledCubeArray`) with `SampleGrad` (`OpImageSampleExplicitLod`) and `GatherRed`/`GatherGreen`/`GatherBlue`/`GatherAlpha` (`OpImageGather`).
     - `vs_6_6_templated_cbv_row_col_matrices.dxil`: `ConstantBuffer<MyTransform>` templated CBV with `row_major float3x4` and `column_major float4x4` matrix `mul` (`ExecutionModel::Vertex`, `BuiltIn::Position`).
     - `cs_6_6_wave_readlane_ballot_allequal_quaddiag.dxil`: `WaveReadLaneAt` (`OpGroupNonUniformShuffle`), `WaveReadLaneFirst` (`OpGroupNonUniformBroadcastFirst`), `WavePrefixCountBits` (`OpGroupNonUniformBallotBitCount`), `WaveActiveBallot` (`OpGroupNonUniformBallot`), `WaveActiveAllEqual` (`OpGroupNonUniformAllEqual`), and `QuadReadAcrossDiagonal` (`OpGroupNonUniformQuadSwap`) across both Wave64 and Wave32 targets.
     - `ps_6_6_inline_rayquery_committed.dxil`: inline `RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES>` in a Pixel Shader (`Capability::RayQueryKHR`, `OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, `OpRayQueryGetIntersectionTKHR`, `OpRayQueryGetIntersectionBarycentricsKHR`, `OpRayQueryGetIntersectionObjectToWorldKHR`) across both Wave64 and Wave32 targets.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry904_dxc_sm66_ms_vol_fp64_gs_rq_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across all 12 fixtures (including Wave32 variants) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
   - Added `entry904_fuzz_1000_dxil_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL mutations across all 12 fixtures (covering `parse_dxbc_container`, `parse_psv0_payload`, `parse_dxbc_root_signature`, `inspect_dxil_library_entries`, `extract_dxil_spirv_bindings_and_wg`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv`) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=480, lower_ok=354, opt_ok=354, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 real DXC SM6.6 fixtures (including Wave32 variants, pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry904*" -j 3`: PASS (5 Entry #904 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test "entry904*" -j 3`: PASS (5 Entry #904 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
