# Entry #852: M14 `al-shader` DXC SM6.6 Conformance Audit (Compute Quad Derivatives, Pixel Eval Snapped + RT Sample Pos, 16-bit/64-bit BAB Struct Load/Store + Float Bitwise Atomics, WaveReadLane/BitOps on `uint64_t` & `half4` + RDNA2 Audit, Non-Square Matrices + Static Samplers, DXR 1.1 Procedural RayQuery, Instanced HS/DS/GS Clip/Cull Pipeline & 1,000-Case Fuzzer)

**Date:** 2027-01-01
**Branch:** `entry852-m14-al-shader-dxc-sm66-wave-mat-deriv-dxr-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 AAA fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.3` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer)

## Summary

1. **12 New Real Microsoft DXC SM6.6 AAA Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry852/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (2.3 KB to 4.6 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`, plus `-enable-16bit-types` for 16-bit buffer, wave, and matrix fixtures):
     - `cs_6_6_quad_derivs_fine_coarse.dxil`: Compute-stage (`[numthreads(8,8,1)]`) quad derivatives exercising `ddx_fine`, `ddy_fine`, `ddx_coarse`, and `ddy_coarse` on `float` and `float4` values (verifying `DerivativeControl`, `ComputeDerivativeGroupQuadsKHR`, `DerivativeGroupQuadsKHR`, `OpDPdxFine`, `OpDPdyFine`, `OpDPdxCoarse`, and `OpDPdyCoarse`).
     - `ps_6_6_eval_snapped_rt_sample_pos.dxil`: Pixel-stage `EvaluateAttributeSnapped` with multiple constant `int2` offsets, `EvaluateAttributeAtSample`, `GetRenderTargetSamplePosition`, and `GetRenderTargetSampleCount` alongside `SV_SampleIndex` (`SampleRateShading`, `SampleId`).
     - `cs_6_6_bab_load_store_16_64_struct.dxil`: `ByteAddressBuffer` and `RWByteAddressBuffer` templated `Load<T>` and `Store<T>` on `uint16_t4`, `float16_t4`, `uint64_t2`, and a mixed 16-bit/64-bit/32-bit packed struct (`Float16`, `Int16`, `Int64`).
     - `cs_6_6_atomics_uav_gshared_float_bitops.dxil`: `InterlockedMin`, `InterlockedMax`, `InterlockedAnd`, `InterlockedOr`, `InterlockedXor`, `InterlockedAdd`, `InterlockedExchange`, and `InterlockedCompareExchange` across `groupshared`, `RWByteAddressBuffer`, and `RWStructuredBuffer`, including a CAS loop implementing bitwise float atomic addition (`OpAtomicUMin`, `OpAtomicUMax`, `OpAtomicAnd`, `OpAtomicOr`, `OpAtomicXor`, `OpAtomicCompareExchange`, `OpAtomicExchange`, `OpAtomicIAdd`).
     - `cs_6_6_wave32_readlane_bitops_u64_half4.dxil` and `cs_6_6_wave64_readlane_bitops_u64_half4.dxil`: `[WaveSize(32)]` and `[WaveSize(64)]` compute shaders exercising `WaveReadLaneAt`, `WaveReadLaneFirst`, `WaveActiveBitAnd`, `WaveActiveBitOr`, `WaveActiveBitXor`, and `WavePrefixCountBits` on `uint64_t` and `float16_t4` (`half4`), audited on both `WaveTarget::Wave32` and `WaveTarget::Wave64`.
     - `ps_6_6_nonsquare_mat_cbuf_static_samplers.dxil`: Non-square `row_major float3x4`, `column_major float4x3`, `row_major float16_t2x3`, and `column_major float16_t3x2` cbuffer layouts with matrix-vector and matrix-matrix `mul`, plus an embedded Root Signature v1.1 (`RTS0`) defining three `TEXTURE_ADDRESS_BORDER` static samplers covering `STATIC_BORDER_COLOR_OPAQUE_BLACK`, `STATIC_BORDER_COLOR_OPAQUE_WHITE`, and `STATIC_BORDER_COLOR_TRANSPARENT_BLACK`.
     - `cs_6_6_rayquery_proc_xform_tcurrent.dxil` and `ps_6_6_rayquery_proc_xform_tcurrent.dxil`: DXR 1.1 `RayQuery<RAY_FLAG_NONE>` in both Compute and Pixel stages with procedural primitives (`CommitProceduralPrimitiveHit`), `CandidateObjectToWorld3x4`, `CandidateWorldToObject3x4`, `CommittedObjectToWorld3x4`, `CommittedWorldToObject3x4`, `CommittedRayT`, and `RayTMin`.
     - `hs_6_6_quad_clip_cull.dxil`, `ds_6_6_quad_clip_cull.dxil`, and `gs_6_6_instanced_vp_clip_cull.dxil`: Quad Hull -> Domain -> Geometry shader pipeline with `[instance(4)]`, `SV_GSInstanceID` (`InvocationId`), `SV_ViewportArrayIndex` (`ViewportIndex`, `MultiViewport`), `SV_RenderTargetArrayIndex` (`Layer`), and `SV_ClipDistance` / `SV_CullDistance` arrays.

2. **Conformance, Optimizer Fixed-Point, Root Signature, RDNA2 Wave Audit & 1,000-Case Fuzzer (`crates/al-shader/tests/entry852_dxc_sm66_wave_mat_deriv_dxr_fuzz.rs`):**
   - Verified deterministic PSV0, reflection, and root signature v1.1 static sampler parsing, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip determinism, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` on all 12 fixtures pre-opt and post-opt, plus both `WaveTarget::Wave64` and `WaveTarget::Wave32` on the wave compute fixtures and RDNA2 IR `lower_wave64_to_wave32` + `structurize_cfg` + `emit_spirv`.
   - Added `entry852_fuzz_1000_dxil_spv_opt_validator` executing 750 deterministic DXIL mutations across all 12 fixtures and 250 direct SPIR-V mutations across all 12 lowered modules through `parse_dxbc_container`, PSV0, reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics (`dxbc_ok=519, lower_ok=311, opt_ok=311, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 12 DXIL-lowered SPIR-V modules (pre-opt and post-opt), Wave64 and Wave32 targets on both wave compute fixtures, and RDNA2 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry852_dxc_sm66_wave_mat_deriv_dxr_fuzz --test entry846_dxc_sm66_sm67_sparse_vrs_dxr_anyhit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 3`: PASS (7/7 + 7/7 + 6/6).
- **WSL Linux (`/home/androtim/al-cache/target-wsl-slot1`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry852_dxc_sm66_wave_mat_deriv_dxr_fuzz --test entry846_dxc_sm66_sm67_sparse_vrs_dxr_anyhit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 3`: PASS (7/7 + 7/7 + 6/6).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-852`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-852`: PASS.
