# Entry #821: M14 `al-shader` Real Microsoft DXC SM6.6 Bindless Heaps, MSAA/Sparse Residency, f64/i64/f16 Wave Ops, VRS/Clip/Cull/Barycentrics, Quad Tess, DXR 1.1 & 1,000-Case Fuzzer

**Date:** 2026-12-24
**Branch:** `entry821-m14-al-shader-dxc-bindless-heaps-sparse-vrs-f64-wave-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 fixtures covering SM6.6 `ResourceDescriptorHeap`/`SamplerDescriptorHeap` dynamic bindless, `Texture2DMS`/`Texture2DMSArray` `GetSamplePosition`/`Load` + sparse residency `CheckAccessFullyMapped`, `f64`/`i64`/`u64` math + `float16_t` non-square matrix multiply, `float16_t` and `uint64_t` wave reductions/prefixes + quad ops, `vs_6_6` + `ps_6_6` `SV_ClipDistance[4]`/`SV_CullDistance[4]`/`SV_PrimitiveID`/`SV_Barycentrics`/`SV_ShadingRate`, `globallycoherent RWStructuredBuffer` field atomics + barriers, `hs_6_6` + `ds_6_6` `quad` `fractional_even` tessellation with dynamic control-point indexing, and `lib_6_6` DXR 1.1 intrinsics, plus Vertex/Geometry/Domain `SV_ShadingRate` (`PrimitiveShadingRateKHR`) output lowering fix and a 1,000-case deterministic DXIL/SPIR-V/`spv_opt`/validator fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry821/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.4 KB to 5.6 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`):
     - `ps_6_6_bindless_descriptor_heaps.dxil`: `ResourceDescriptorHeap[NonUniformResourceIndex(i)]` and `SamplerDescriptorHeap[NonUniformResourceIndex(s)]` across `Texture2D`, `Texture3D`, `StructuredBuffer<float4>`, and `RWByteAddressBuffer`.
     - `ps_6_6_msaa_sparse_residency.dxil`: `Texture2DMS` and `Texture2DMSArray` `GetSamplePosition` / `Load(coord, sample, offset)` plus sparse residency `CheckAccessFullyMapped` on `Sample`, `SampleLevel`, `SampleGrad`, and `Gather`.
     - `cs_6_6_f64_i64_f16_mat.dxil` (`-enable-16bit-types`): `double` (`fma`, `asdouble`, `asuint(double, lo, hi)`), `int64_t`/`uint64_t` math and shifts, and `float16_t` non-square matrix multiply (`float16_t3x4` * `float16_t4x2` and `float16_t3x4` * `float16_t4`).
     - `cs_6_6_wave_f16_u64_quad.dxil` (`-enable-16bit-types`): `WaveActiveSum`, `WaveActiveProduct`, `WaveActiveMin`, `WaveActiveMax`, `WavePrefixSum`, and `WavePrefixProduct` on both `float16_t` and `uint64_t`, plus `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`, and `QuadReadLaneAt`.
     - `vs_6_6_clip_cull_vrs.dxil` and `ps_6_6_clip_cull_bary_vrs.dxil`: `SV_ClipDistance0` (`float4`), `SV_CullDistance0` (`float4`), `SV_PrimitiveID`, `SV_Barycentrics`, and `SV_ShadingRate` (VRS Tier 2).
     - `cs_6_6_coherent_struct_atomics_barriers.dxil`: `globallycoherent RWStructuredBuffer` field atomics (`InterlockedAdd`, `InterlockedExchange`, `InterlockedCompareExchange`, `InterlockedMin`, `InterlockedMax`) plus `DeviceMemoryBarrier` and `AllMemoryBarrierWithGroupSync`.
     - `hs_6_6_quad_frac_even_dyn_cp.dxil` and `ds_6_6_quad_dyn_cp.dxil`: `quad` domain (`fractional_even`, `triangle_cw`) tessellation with dynamic control-point indexing in both patch constant / hull and domain stages.
     - `lib_6_6_dxr11_intrinsics.dxil`: 5-stage DXR 1.1 library (`RayGenMain`, `IntersectProc`, `AnyHitFilter`, `ClosestHitShade`, `MissShade`) exercising `TraceRay`, `ReportHit`, `IgnoreHit`, `AcceptHitAndEndSearch`, `InstanceID()`, `GeometryIndex()`, `PrimitiveIndex()`, `ObjectToWorld3x4()`, and `WorldToObject3x4()`.

2. **Real Lowering Fix Found During Audit (`crates/al-shader/src/dxil_interface.rs`, `crates/al-shader/src/dxil.rs`):**
   - **Vertex/Geometry/Domain `SV_ShadingRate` (`PrimitiveShadingRateKHR`) output lowering:** Previously, `out_prim_shading_rate_var` (`BuiltIn PrimitiveShadingRateKHR` with `OpCapability FragmentShadingRateKHR` and `OpExtension "SPV_KHR_fragment_shading_rate"`) was only declared and written for Mesh Shader primitive outputs, so `SV_ShadingRate` outputs in Vertex, Geometry, and Domain shaders fell through as ordinary `Location` outputs. Added scalar `BuiltIn PrimitiveShadingRateKHR` output declaration in `dxil_interface.rs` and shadow-variable / `DXOP_STORE_OUTPUT` wiring in `dxil.rs` for Vertex, Geometry, and Domain stages.

3. **End-to-End SPIR-V, `spv_opt`, Khronos `spirv-val`, and 1,000-Case Fuzzer (`crates/al-shader/tests/entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz.rs`):**
   - All 9 stage fixtures and all 5 DXR 1.1 library entries (14 shaders, 28 SPIR-V modules pre-opt and post-opt) lower cleanly and pass both internal `validate_spirv` and external Khronos `spirv-val --target-env vulkan1.3`.
   - Added `entry821_fuzz_1000_dxil_spirv_opt_validator` running 800 deterministic DXIL mutations across all 10 SM6.6 fixtures (including library entry inspection and lowering) plus 200 direct mutations on real lowered SPIR-V modules through `spv_opt` and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`, `--target-env vulkan1.3`):** PASS on all 28 generated SPIR-V modules (9 stage fixtures + 5 DXR library entries, pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz -j 4 -- --nocapture`: PASS (9/9 + 6/6 + 10/10 + 9/9).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (9/9 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-821`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-821`: PASS.
