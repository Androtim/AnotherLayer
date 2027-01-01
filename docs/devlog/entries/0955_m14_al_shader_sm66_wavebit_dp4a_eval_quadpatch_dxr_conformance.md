# Entry #955: M14 `al-shader` Real DXC SM6.6 Conformance & 1 MiB Stack Fuzzer (Part 9: Wave Bitwise/Product Reductions, DP4a Int8 Quantizer, Templated ByteAddressBuffer Struct I/O, Typed SNorm Buffer & 2DArray/3D Atomics, Snapped/Centroid Attribute Eval + Fine Derivatives, EarlyDepthStencil + `SV_StencilRef` + `SampleBias`/`GatherAlpha`, 16-bit Packed Vertex Decode, Foliage Cluster AS+MS, Quad Bicubic Bezier HS+DS, Point Billboard GS, DXR 1.1 AnyHit Alpha Cutout + Skybox Library, and Compute `RayQuery` Ambient Occlusion)

**Date:** 2027-01-01
**Branch:** `feat/entry955-m14-al-shader-sm66-wavebit-dp4a-eval-quadpatch-dxr`
**Milestone:** M14 (14 new real Microsoft DXC SM6.6 shader fixtures covering wave bitwise/product/sum reductions, SM6.6 DP4a `dot4add_i8packed`/`dot4add_u8packed`/`pack_s8`/`unpack_s8s32` neural inference tile, templated `ByteAddressBuffer`/`RWByteAddressBuffer` `Load<T>`/`Store<T>` with mixed 16-bit structs, `RWTexture2DArray<uint>` + `RWTexture3D<uint>` atomics with `Buffer<snorm float4>`/`RWBuffer<snorm float4>` typed I/O, `EvaluateAttributeSnapped`/`EvaluateAttributeCentroid` + `ddx_fine`/`ddy_fine`, `[earlydepthstencil]` + `SV_StencilRef` + `SampleBias`/`GatherAlpha`, `-enable-16bit-types` `int16_t4`/`uint16_t2` vertex decompression with `SV_VertexID`/`SV_InstanceID`, foliage cluster culling/generation AS+MS, 16-control-point `[domain("quad")]` bicubic Bezier `fractional_odd` HS+DS, `point` -> `TriangleStream` billboard GS with `SV_PrimitiveID`, 4-export DXR 1.1 `AnyHit`/`ClosestHit`/`Miss`/`RayGen` library, and compute `RayQuery` multi-ray hemisphere ambient occlusion, all validated pre-opt and post-opt across Wave64 and Wave32 with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, RDNA2/RDNA4 cache and subgroup audit, and a 1,050-case deterministic fuzzer on a 1 MiB thread stack)

## Summary

1. **14 New Real Microsoft DXC SM6.6 Shader Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry955/*.dxil`):**
   - Compiled 14 distinct HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3`, plus `-enable-16bit-types` for 16-bit integer/struct shaders):
     - `cs_6_6_wave_bit_reductions.dxil`: Wave bitwise and arithmetic reductions (`WaveActiveBitAnd`, `WaveActiveBitOr`, `WaveActiveBitXor`, `WaveActiveProduct`, `WaveActiveSum`, `WavePrefixCountBits`) emitting `GroupNonUniformArithmetic`, `GroupNonUniformBallot`, `OpGroupNonUniformBitwiseAnd`/`Or`/`Xor`, `OpGroupNonUniformFMul`, and `OpGroupNonUniformFAdd`.
     - `cs_6_6_dp4a_int8_quantizer.dxil`: SM6.6 DP4a neural inference tile exercising `dot4add_i8packed`, `dot4add_u8packed`, `pack_s8`, and `unpack_s8s32` over structured buffers.
     - `cs_6_6_templated_bab_struct_io.dxil`: `ByteAddressBuffer` and `RWByteAddressBuffer` templated `Load<T>`/`Store<T>` over a mixed `float3` / `uint16_t2` / `int` struct (`Capability::Int16`, `OpTypeInt 16`, `StorageBuffer`).
     - `cs_6_6_typed_snorm_uav_array_3d.dxil`: `RWTexture2DArray<uint>` `InterlockedAdd`, `RWTexture3D<uint>` `InterlockedMax`, and `Buffer<snorm float4>` / `RWBuffer<snorm float4>` typed read/write (`Dim::2D`, `Dim::3D`, `OpAtomicIAdd`, `OpAtomicUMax`, `StorageBuffer`).
     - `ps_6_6_eval_attr_snapped_centroid.dxil`: `EvaluateAttributeSnapped`, `EvaluateAttributeCentroid`, `ddx_fine`/`ddy_fine` anisotropic mip gradient (`Capability::InterpolationFunction`, `Capability::DerivativeControl`, `OpDPdxFine`, `OpDPdyFine`, `OpImageSampleExplicitLod`).
     - `ps_6_6_earlydepth_stencilref.dxil`: `[earlydepthstencil]` + `SV_StencilRef` + `SampleBias` + `GatherAlpha` (`Capability::StencilExportEXT`, `ExecutionMode::StencilRefReplacingEXT`, `BuiltIn::FragStencilRefEXT`, `OpImageSampleImplicitLod`, `OpImageGather`), verifying that `EarlyFragmentTests` is properly suppressed alongside `StencilRefReplacingEXT` for Vulkan SPIR-V compliance.
     - `vs_6_6_i16_packed_vertex_decode.dxil`: `-enable-16bit-types` `int16_t4`/`uint16_t2` quantized mesh vertex decompression with `SV_VertexID` (`BuiltIn::VertexIndex`) and `SV_InstanceID` (`BuiltIn::InstanceIndex`).
     - `as_6_6_foliage_cluster_cull.dxil` + `ms_6_6_foliage_cluster_gen.dxil`: Amplification + Mesh shader LOD foliage cluster generator with `groupshared` payload (`TaskPayloadWorkgroupEXT`), `WavePrefixCountBits`/`WaveActiveCountBits`, `DispatchMesh` (`OpEmitMeshTasksEXT`), and `SetMeshOutputCounts` (`OpSetMeshOutputsEXT`).
     - `hs_6_6_quad_bezier_patch.dxil` + `ds_6_6_quad_bezier_patch.dxil`: `[domain("quad")]` 16-control-point bicubic Bezier patch tessellation with `fractional_odd` partitioning (`Capability::Tessellation`, `OutputVertices(16)`, `Quads`, `TessLevelOuter`/`TessLevelInner`/`TessCoord`).
     - `gs_6_6_point_billboard_expand.dxil`: `point` -> `TriangleStream` camera-facing oriented billboard quad expansion with `SV_PrimitiveID` (`Capability::Geometry`, `InputPoints`, `OutputTriangleStrip`, `OutputVertices(4)`, `BuiltIn::PrimitiveId`, `OpEmitVertex`, `OpEndPrimitive`).
     - `lib_6_6_dxr11_anyhit_alpha_skybox.dxil`: DXR 1.1 library exporting 4 shaders (`FoliageRayGen`, `FoliageAnyHit` with `IgnoreHit`/`AcceptHitAndEndSearch` -> `OpIgnoreIntersectionKHR`/`OpTerminateRayKHR`, `FoliageClosestHit` with secondary reflection `TraceRay`, and `ProceduralSkyboxMiss`), all validated across Wave64 and Wave32.
     - `cs_6_6_rayquery_ambient_occlusion.dxil`: Compute `RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH>` multi-ray hemisphere ambient occlusion (`Capability::RayQueryKHR`, `OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, `OpImageWrite`).

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,050-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry955_dxc_sm66_wavebit_dp4a_eval_quadpatch_dxr_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, unique SPIR-V bindings, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` pre-opt and post-opt across both Wave64 and Wave32 for all 13 single-entry fixtures plus all 4 DXR 1.1 library exports (68 shader validations plus 2 RDNA2/RDNA4 IR wave-lowered modules = 70 unique external validations; zero `al-shader/src/` bugs triggered).
   - Verified `LocalShaderCache` key separation across RDNA2 (`0x73BF`), RDNA4 (`0x7550`), Wave32, and Wave64, plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` subgroup lowering.
   - Added `entry955_fuzz_1050_wavebit_dp4a_eval_quadpatch_dxr_1mib_stack` executing 800 deterministic DXIL mutations across all 14 fixtures (including DXR library export compilation) plus 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=565, lower_ok=432, opt_ok=432, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 13 single-entry SM6.6 fixtures and all 4 DXR 1.1 library exports across both Wave64 and Wave32 (pre-opt and post-opt) plus 2 RDNA2/RDNA4 IR wave-lowered modules (70 unique external validations).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry955_dxc_sm66_wavebit_dp4a_eval_quadpatch_dxr_fuzz -j 3`: PASS (6 Entry #955 tests, including all external `spirv-val.exe` validations).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-shader --test entry955_dxc_sm66_wavebit_dp4a_eval_quadpatch_dxr_fuzz -j 3`: PASS (6 Entry #955 tests).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
