# Entry #860: M14 `al-shader` DXC SM6.6 Conformance Audit (Full AS/MS/PS Mesh Pipeline with Per-Primitive Cull/VRS/Layer/Viewport, `Texture2DMSArray` Load + `CalculateLevelOfDetail`, DXR 1.1 `lib_6_6` Callable/HitGroup/Geometry/Primitive Library, Typed `globallycoherent` Buffers & Barriers, Dual-Source Blending with `SV_DepthLessEqual`/`SV_DepthGreaterEqual`/`[earlydepthstencil]`, Vertex Pulling + Interpolation Qualifiers & 1,000-Case Fuzzer)

**Date:** 2027-01-01
**Branch:** `entry860-m14-al-shader-dxc-sm66-mesh-dxr-bindless-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 AAA fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.3` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer)

## Summary

1. **12 New Real Microsoft DXC SM6.6 AAA Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry860/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (2.3 KB to 5.6 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`):
     - `as_6_6_mesh_cull_vrs_layered.dxil`, `ms_6_6_mesh_cull_vrs_layered.dxil`, and `ps_6_6_mesh_cull_vrs_layered.dxil`: Full Amplification -> Mesh -> Pixel shader pipeline with wave-compacted meshlet payload (`OpEmitMeshTasksEXT`), `SetMeshOutputCounts` (`OpSetMeshOutputsEXT`, `OutputTrianglesEXT`), and per-primitive outputs carrying `SV_CullPrimitive` (`CullPrimitiveEXT` + `PerPrimitiveEXT`), `SV_ShadingRate` (`PrimitiveShadingRateKHR` / `ShadingRateKHR`), `SV_RenderTargetArrayIndex` (`ShaderLayer`, `Layer`), and `SV_ViewportArrayIndex` (`ShaderViewportIndex`, `ViewportIndex`).
     - `ps_6_6_tex2dmsarray_load_calc_lod.dxil`: `Texture2DMSArray<float4>` multi-sample `GetDimensions` (`OpImageQuerySamples`) and per-sample `Load` across 4 samples alongside `Texture2D<float4>` `CalculateLevelOfDetail` and `CalculateLevelOfDetailUnclamped` (`ImageQuery`, `OpImageQueryLod`).
     - `lib_6_6_dxr11_callable_hitgroup_geom_prim.dxil`: DXR 1.1 library exporting `RayGenMain`, `ClosestHitMain`, `MissMain`, and `CallableEval`, exercising `TraceRay` (`OpTraceRayKHR`), `CallShader` (`OpExecuteCallableKHR`), `GeometryIndex` (`RayGeometryIndexKHR`), `PrimitiveIndex` (`PrimitiveId`), `InstanceIndex`, `InstanceID`, and inline `RayQuery` `CandidateInstanceContributionToHitGroupIndex` / `CommittedInstanceContributionToHitGroupIndex` (`OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR`).
     - `cs_6_6_typed_buf_globallycoherent_barriers.dxil` and `cs_6_6_typed_buf_wave32_coherent.dxil`: Typed `Buffer<uint4>` and `globallycoherent RWBuffer<float4>` (`Coherent` decoration) with `AllMemoryBarrierWithGroupSync` (`OpControlBarrier`), `DeviceMemoryBarrier` (`OpMemoryBarrier`), and `[WaveSize(32)]` subgroup operations audited on both `WaveTarget::Wave32` and `WaveTarget::Wave64`.
     - `ps_6_6_dualsrc_depth_le.dxil`, `ps_6_6_dualsrc_depth_ge.dxil`, and `ps_6_6_earlydepthstencil_dualsrc.dxil`: Dual-source blending (`SV_Target0` + `SV_Target1`) audited in both standard MRT mode and explicit `DxilLowerOptions { dual_source_blending: true }` mode (`Location 0, Index 0` and `Location 0, Index 1`) combined with `SV_DepthLessEqual` (`DepthLess`, `FragDepth`), `SV_DepthGreaterEqual` (`DepthGreater`, `FragDepth`), and `[earlydepthstencil]` (`EarlyFragmentTests`) with UAV atomic side effects.
     - `vs_6_6_vertex_pull_bab_interp.dxil` and `ps_6_6_vertex_pull_interp_qualifiers.dxil`: Bufferless vertex pulling via `ByteAddressBuffer` using `SV_VertexID` (`VertexIndex`) and `SV_InstanceID` (`InstanceIndex`), paired with `nointerpolation` (`Flat`), `linear centroid` (`Centroid`), `noperspective sample` (`NoPerspective`, `Sample`), and `linear sample` (`SampleRateShading`, `Sample`) interpolation qualifiers.

2. **Conformance, Optimizer Fixed-Point, RDNA2 Wave Audit & 1,000-Case Fuzzer (`crates/al-shader/tests/entry860_dxc_sm66_mesh_dxr_lod_dualsrc_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip determinism, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` on all 12 fixtures (including all 4 DXR 1.1 library exports and both MRT and explicit dual-source blending modes) pre-opt and post-opt, plus RDNA2 IR `lower_wave64_to_wave32` + `structurize_cfg` + `emit_spirv`.
   - Added `entry860_fuzz_1000_dxil_spv_opt_validator` executing 750 deterministic DXIL mutations across all 12 fixtures (standalone shaders + DXR library export compilation) and 250 direct SPIR-V mutations across all 15 lowered modules through `parse_dxbc_container`, PSV0, reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics (`dxbc_ok=503, lower_ok=313, opt_ok=313, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 12 DXIL-lowered SPIR-V modules (including all 4 DXR 1.1 library exports, both MRT and `dual_source_blending: true` modes, Wave32 and Wave64 targets, pre-opt and post-opt) and RDNA2 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry860_dxc_sm66_mesh_dxr_lod_dualsrc_fuzz --test entry852_dxc_sm66_wave_mat_deriv_dxr_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 3`: PASS (7/7 + 7/7 + 6/6).
- **WSL Linux (`/home/androtim/al-cache/target-wsl-slot1`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry860_dxc_sm66_mesh_dxr_lod_dualsrc_fuzz --test entry852_dxc_sm66_wave_mat_deriv_dxr_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 3`: PASS (7/7 + 7/7 + 6/6).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-860`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-860`: PASS.
