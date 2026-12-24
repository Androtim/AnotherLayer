# Entry #839: M14 `al-shader` Real Microsoft DXC SM6.6 Audit (`WaveSize(64)` + `WaveMatch`/`WaveMultiPrefixBitXor`, `IsHelperLane` + `EvaluateAttribute*` + `SV_DepthGreaterEqual`, 4-Stage VS+HS+DS+GS `triangleadj` Pipeline, Mixed f16/f64/i64/DP4a Neural GEMM, ROV + UAV Atomics + `SV_StencilRef`, Meshlet Instancing, Multi-HitGroup DXR 1.1 Library, PSV0/Reflection Determinism & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry839-m14-al-shader-dxc-adj-gs-helperlane-neural-dxr-multihit-fuzz`
**Milestone:** M14 (11 real Microsoft DXC SM6.6 AAA fixtures, 18 SPIR-V modules validated pre-opt and post-opt with Khronos `spirv-val` + internal validator, PSV0/reflection and `LocalShaderCache` determinism, and a 1,000-case deterministic fuzzer)

## Summary

1. **11 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry839/*.dxil`):**
   - Compiled 11 compact HLSL SM6.6 shaders (2.4 KB to 7.9 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`, plus `-enable-16bit-types` for the neural GEMM shader and `-enable-payload-qualifiers` for the DXR 1.1 library):
     - `cs_6_6_wave64_quad_match.dxil`: `[WaveSize(64)]` compute shader exercising `WaveReadLaneFirst`, `WaveActiveAllEqual`, `WavePrefixProduct`, `QuadReadAcrossX`/`Y`/`Diagonal`, `QuadReadLaneAt`, `WaveMatch`, and `WaveMultiPrefixBitXor`. Verified `extract_dxil_wave_size` returns `Some(64)` and PSV0 reports `num_threads == [8, 8, 1]` and 2 bound resources.
     - `ps_6_6_helperlane_eval_bary_depthge.dxil`: Fragment shader using `IsHelperLane()` (`OpIsHelperInvocationEXT`), `ddx_fine`/`ddy_fine`/`ddx_coarse`/`ddy_coarse` (`DerivativeControl`), `EvaluateAttributeAtSample`/`Centroid`/`Snapped` (`InterpolationFunction`), `SV_Barycentrics` (`BaryCoordKHR`), and `SV_DepthGreaterEqual` (`DepthGreater`).
     - `vs_6_6_adj_tess_gs.dxil`, `hs_6_6_tri_frac_even.dxil`, `ds_6_6_tri_frac_even.dxil`, and `gs_6_6_triadj_viewport.dxil`: Complete 4-stage VS + HS (`tri` / `fractional_even` / `triangle_cw` / 3 control points) + DS + GS (`triangleadj` 6-vertex adjacency input, `InputTrianglesAdjacency`, `TriangleStream` output with `SV_ViewportArrayIndex` and `MultiViewport`).
     - `cs_6_6_neural_gemm_f16_f64_i64_dp4a.dxil`: Mixed-precision neural GEMM compute tile with `groupshared float16_t`, `dot2add`, `dot4add_u8packed`, `dot4add_i8packed`, `double` `fma`/`asdouble`/`asuint`, and `int64_t` accumulation (`Float16`, `Float64`, `Int64`, workgroup barrier, and portable `OpBitFieldSExtract`/`OpBitFieldUExtract` DP4a lowering).
     - `ps_6_6_rov_uav_atomics_stencil.dxil`: Typed `RWTexture2D<uint>` atomics (`InterlockedMax`, `InterlockedMin`, `InterlockedCompareExchange`) paired with `RasterizerOrderedTexture2D<float4>` (`FragmentShaderPixelInterlockEXT`, `PixelInterlockOrderedEXT`, `OpBeginInvocationInterlockEXT`/`OpEndInvocationInterlockEXT`) and `SV_StencilRef` (`StencilExportEXT`, `StencilRefReplacingEXT`).
     - `as_6_6_meshlet_instancing.dxil` and `ms_6_6_meshlet_instancing_rtai_vp.dxil`: Amplification -> Mesh instancing pair using `WavePrefixCountBits`, `WaveActiveCountBits`, `DispatchMesh`, `SetMeshOutputCounts`, `uint3` triangle indices, and per-primitive `SV_RenderTargetArrayIndex` + `SV_ViewportArrayIndex`.
     - `lib_6_6_dxr_multihit_callable.dxil`: Multi-HitGroup DXR 1.1 library with SM6.6 payload access qualifiers exporting 8 entry points (`RayGen`, `ClosestHitPrimary`, `ClosestHitSecondary`, `AnyHitAlpha` with `IgnoreHit`, `AnyHitShadow` with `AcceptHitAndEndSearch`, `MissMain`, `IntersectBox` with `ReportHit`, and `ShadeMaterial` callable) exercising `ObjectRayOrigin`, `ObjectRayDirection`, `InstanceIndex`, and `GeometryIndex`.

2. **PSV0/Reflection Determinism, Cache Round-Trip & 1,000-Case Fuzzer (`crates/al-shader/tests/entry839_dxc_adj_gs_helperlane_neural_dxr_multihit_fuzz.rs`):**
   - Verified deterministic `parse_psv0_payload` and `extract_dxil_spirv_bindings_and_wg` reflection, bit-identical SPIR-V emission across repeated runs (including both `Wave64` and `Wave32` on `cs_6_6_wave64_quad_match`), `spv_opt` fixed-point idempotence, `LocalShaderCache` miss-to-hit determinism with Wave32/Wave64 key separation, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` on all 18 SPIR-V modules (10 standalone + 8 DXR exports), both pre-opt and post-opt.
   - Added `entry839_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 11 fixtures and 250 direct SPIR-V mutations across all 18 lowered modules through `parse_psv0_payload`, reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 18 DXIL-lowered SPIR-V modules (10 standalone fixtures + 8 `lib_6_6` DXR exports, pre-opt and post-opt) plus both Wave64 and Wave32 on `cs_6_6_wave64_quad_match`.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry839_dxc_adj_gs_helperlane_neural_dxr_multihit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry839_dxc_adj_gs_helperlane_neural_dxr_multihit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz -j 4 -- --nocapture`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry839_dxc_adj_gs_helperlane_neural_dxr_multihit_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry839_dxc_adj_gs_helperlane_neural_dxr_multihit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-839`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-839`: PASS.
