# Entry #813: M14 `al-shader` Real Microsoft DXC SM6.6 MSAA/Sample-Eval, Packed Intrinsics, Instanced Layered VS/GS/PS, Wave Bitwise/Product, Full DXR 1.1 Library & 1,000-Case Fuzzer

**Date:** 2026-12-24
**Branch:** `entry813-m14-al-shader-dxc-msaa-eval-packed-dxr-layered-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 fixtures spanning MSAA sample-frequency shading, packed integer/half intrinsics, wave bitwise/product reductions, instanced layered VS/GS/PS pipelines, and two full 6-stage DXR 1.1 `lib_6_6` libraries, all validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.3`, plus a 1,000-case deterministic DXIL/SPIR-V/`spv_opt`/reflection fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry813/*.dxil`):**
   - Compiled 10 AAA-style HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`) and verified every requested `dx.op.*` call was emitted in the DXIL bitcode:
     - **MSAA & sample-frequency pixel shaders (`ps_6_6`):**
       - `ps_6_6_msaa_sample_eval.dxil`: `SV_SampleIndex`, `EvaluateAttributeAtSample`, `EvaluateAttributeCentroid`, `EvaluateAttributeSnapped`, `GetRenderTargetSampleCount`, `GetRenderTargetSamplePosition`, `Texture2DMS<float4, 4>::Load` (with texel offset), `Texture2DMSArray<float4, 4>::Load`, `Texture2DMS::GetSamplePosition`, and `Texture2DMSArray::GetSamplePosition`.
       - `ps_6_6_msaa_depth_resolve.dxil`: multi-sample color + depth + array resolve loop with `GetDimensions`, `GetSamplePosition`, `GetRenderTargetSamplePosition`, `GetRenderTargetSampleCount`, `EvaluateAttributeAtSample`, `EvaluateAttributeCentroid`, `SV_SampleIndex`, and `SV_Coverage`.
     - **Packed integer & half intrinsics (`cs_6_6` & `ps_6_6`, `-enable-16bit-types`):**
       - `cs_6_6_packed_dot4_msad4.dxil`: `min16float`/`min16int`/`min16uint`, `f32tof16`/`f16tof32`, `msad4`, `dot4add_u8packed`, `dot4add_i8packed`, `dot2add`, `unpack_s8s32`, `unpack_u8u32`, `unpack_s8s16`, `unpack_u8u16`, `pack_clamp_s8`, and `pack_clamp_u8`.
       - `ps_6_6_packed_half_msad4.dxil`: fragment-stage `min16float`/`min16int`/`min16uint`, `f32tof16`/`f16tof32`, `msad4`, `dot4add_u8packed`, `dot4add_i8packed`, `dot2add`, `unpack_s8s32`, `unpack_u8u32`, `unpack_s8s16`, and `unpack_u8u16`.
     - **Wave bitwise & product reductions (`cs_6_6`, `-enable-16bit-types`):**
       - `cs_6_6_wave_bit_product_ballot.dxil`: `WaveActiveBitAnd`/`Or`/`Xor` (32-bit and 64-bit), `WavePrefixProduct` (`uint`, `float`, `float16_t`), `WaveReadLaneFirst` (32-bit and 64-bit), `WaveActiveBallot`, `WaveActiveCountBits`, and `WavePrefixCountBits`.
     - **Instanced layered rendering pipeline (`vs_6_6`, `gs_6_6`, `ps_6_6`):**
       - `vs_6_6_instanced_layered.dxil`: `SV_InstanceID`, `SV_VertexID`, `float2` `SV_ClipDistance0` and `SV_CullDistance0`, `SV_ViewportArrayIndex`, and `SV_RenderTargetArrayIndex`.
       - `gs_6_6_instanced_layered.dxil`: `[instance(2)]` geometry shader with `SV_GSInstanceID`, `float2` `SV_ClipDistance0`/`SV_CullDistance0`, `SV_ViewportArrayIndex`, and `SV_RenderTargetArrayIndex`.
       - `ps_6_6_instanced_layered.dxil`: fragment shader reading `SV_IsFrontFace`, `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, and `SV_ClipDistance0`.
     - **Full DXR 1.1 `lib_6_6` libraries (all 6 stages per library = 12 ray tracing entry points):**
       - `lib_6_6_dxr11_full_pipeline.dxil`: `RayGenMain` (`TraceRay` + `CallShader`), `MissMain` (`CallShader`), `ClosestHitMain` (custom attribute struct + `CallShader` + `HitKind` + `GeometryIndex`), `AnyHitMain` (conditional `IgnoreHit` + `AcceptHitAndEndSearch`), `IntersectionMain` (`ReportHit` with custom attribute struct), and `CallableMain`.
       - `lib_6_6_dxr11_procedural_callable.dxil`: `RayGenShadow`, `MissShadow`, `ClosestHitShadow` (`CallShader` + `InstanceID`), `AnyHitShadow` (`IgnoreHit` + `AcceptHitAndEndSearch`), `IntersectAABB` (`ReportHit` with multi-field custom attribute struct), and `EvalMaterial`.

2. **End-to-End SPIR-V & `spv_opt` Audit:**
   - Translated all 8 graphics/compute fixtures through `parse_dxbc_container` -> `extract_dxil_spirv_bindings_and_wg` -> `lower_dxbc_to_spirv` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3` -> `optimize_spirv_with_stats` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3` -> second-pass `optimize_spirv_with_stats` -> `validate_spirv`.
   - Inspected and compiled all 12 DXR 1.1 library exports across both `lib_6_6` fixtures through `inspect_dxil_library_entries` -> `compile_dxil_library_entry_to_spirv` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3` -> `optimize_spirv_with_stats` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3`.
   - All 40 SPIR-V modules (20 pre-opt + 20 post-opt across 20 shader entry points) passed both internal `validate_spirv` and external Khronos `spirv-val.exe --target-env vulkan1.3` with zero defects found in `crates/al-shader/src/`.

3. **1,000-Case Deterministic SM6.6 Fuzzer (`crates/al-shader/tests/entry813_dxc_msaa_packed_dxr_layered_fuzz.rs`):**
   - Added `entry813_fuzz_1000_sm66_dxil_spv_opt_validator_reflection` seeding 1,000 deterministic mutations (bit/byte flips, truncations, 32-bit word corruptions, bounded trailing bytes, zeroed bitcode slices, and cross-seed splices) from all 10 real DXC SM6.6 binaries and exercising library inspection, container parsing, reflection, DXIL lowering, `spv_opt`, and `validate_spirv` with zero panics and bounded memory.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`, `--target-env vulkan1.3`):** PASS on all 40 generated SPIR-V modules (16 graphics/compute + 24 DXR 1.1 library modules, both pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry813_dxc_msaa_packed_dxr_layered_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry813_dxc_msaa_packed_dxr_layered_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz -j 2 -- --nocapture`: PASS (6/6 + 6/6 + 10/10 + 5/5).
  - `cargo test -p al-shader --lib -j 2`: PASS (294/294).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry813_dxc_msaa_packed_dxr_layered_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry813_dxc_msaa_packed_dxr_layered_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (6/6 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-813`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-813`: PASS.
