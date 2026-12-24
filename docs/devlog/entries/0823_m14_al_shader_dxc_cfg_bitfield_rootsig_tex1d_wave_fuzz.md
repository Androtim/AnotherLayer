# Entry #823: M14 `al-shader` Real Microsoft DXC SM6.6/SM6.7 Audit (Complex CFG/Switch/Early-Return, Bitfield/Math, Embedded RootSignature v1.1 `RTS0`, Texture1D/Derivs/CalcLOD, Multi-Space Typed Buffers, Wave/Quad Vote & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry823-m14-al-shader-dxc-cfg-bitfield-rootsig-tex1d-wave-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 fixtures plus an SM6.7 `dx.op.quadVote` `QuadAny`/`QuadAll` test covering nested `switch` fallthrough + dynamic `[loop]` `break`/`continue`/early `return`/`discard`, bitfield and transcendental math intrinsics, manual vertex pulling + mixed interpolator qualifiers and `EvaluateAttribute*`, multi-space typed `Buffer`/`RWBuffer` + `GetDimensions`, `Texture1D`/`Texture1DArray`/`RWTexture1D` + fine/coarse derivatives + `CalculateLevelOfDetail`, Wave/Quad vote ops, embedded `[RootSignature(...)]` v1.1 `RTS0` reflection and lowering, and `SampleCmpLevelZero`/`Sample` with explicit `minLOD` clamp across 2D/2DArray/Cube/3D, plus a 1,000-case deterministic DXIL/`RTS0`/SPIR-V/`spv_opt`/validator fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry823/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.5 KB to 4.3 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`):
     - `cs_6_6_cfg_switch_loop_return.dxil`: nested `switch` with fallthrough, dynamic `[loop]` with nested `break`/`continue`, early `return` both before and inside the loop, and multi-way phi merges.
     - `ps_6_6_cfg_switch_discard_return.dxil`: pixel shader `switch` fallthrough, dynamic `[loop]` with `continue`/`break`, `discard`, and early `return`.
     - `cs_6_6_bitfield_transcendental.dxil`: `firstbithigh` (unsigned and signed), `firstbitlow`, `countbits`, `reversebits`, `mad`, `fma`, `rcp`, `rsqrt`, `sincos`, `frexp`, `ldexp`, `modf`, `f16tof32`/`f32tof16`, and `isnan`/`isinf`/`isfinite`.
     - `vs_6_6_vertex_pull_interp.dxil` and `ps_6_6_vertex_pull_interp.dxil`: manual vertex pulling (`SV_VertexID`, `SV_InstanceID`, `ByteAddressBuffer` packed vertex loads) paired with mixed `nointerpolation`, `noperspective`, `centroid`, `sample`, and `linear` interpolators plus `EvaluateAttributeCentroid`, `EvaluateAttributeAtSample`, and `EvaluateAttributeSnapped`.
     - `cs_6_6_typed_rwbuffer_spaces.dxil`: `Buffer<float4>`, `Buffer<int4>`, `RWBuffer<float4>`, and `RWBuffer<uint>` all bound at register `0` across `space0`..`space3` with `GetDimensions`, verifying non-colliding SPIR-V bindings and `OpArrayLength` lowering.
     - `ps_6_6_tex1d_derivs_calclod.dxil`: `Texture1D`, `Texture1DArray`, and `RWTexture1D` with `CalculateLevelOfDetail`, `CalculateLevelOfDetailUnclamped`, `SampleBias`, `SampleGrad`, and `ddx_fine`/`ddy_fine`/`ddx_coarse`/`ddy_coarse`.
     - `ps_6_6_wave_quad_vote.dxil`: `WaveActiveAllEqual`, `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveBallot`, `WaveActiveCountBits`, `WaveIsFirstLane`, `WaveGetLaneCount`, `WaveGetLaneIndex`, plus quad reduction via `QuadReadAcrossX`/`Y`/`Diagonal` and `QuadReadLaneAt`.
     - `ps_6_6_rootsig_v1_1.dxil`: embedded `[RootSignature(...)]` v1.1 (`RTS0` container chunk) with 8x32-bit root constants, root CBV/SRV/UAV with v1.1 descriptor flags, multi-space descriptor tables, and static anisotropic (`maxAnisotropy=8`) and comparison (`COMPARISON_LESS_EQUAL`) samplers, verifying both `parse_rts0_payload` / `parse_dxbc_root_signature` reflection and full SPIR-V lowering across all 9 multi-space bindings.
     - `ps_6_6_sample_cmp_minlod.dxil`: `SampleCmpLevelZero` and `Sample` with explicit `minLOD` clamp across `Texture2D`, `Texture2DArray`, `TextureCube`, and `Texture3D`.

2. **SM6.7 `QuadAny` / `QuadAll` (`dx.op.quadVote`) and End-to-End Validation (`crates/al-shader/tests/entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz.rs`):**
   - Added `entry823_sm67_quad_vote_any_all_spirv_val` exercising SM6.7 `dx.op.quadVote` (op 222) for both `QuadAny` (kind 0) and `QuadAll` (kind 1) through lowering, `spv_opt`, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3`.
   - All 10 real DXC SM6.6 fixtures and the SM6.7 `quadVote` test (22 SPIR-V modules pre-opt and post-opt) pass both internal `validate_spirv` and external Khronos `spirv-val --target-env vulkan1.3` with zero lowering, reflection, or optimizer failures.
   - Added `entry823_fuzz_1000_dxil_rootsig_spv_opt_validator` running 600 deterministic DXIL mutations across all 10 fixtures, 200 direct mutations on the embedded `RTS0` v1.1 root signature payload, and 200 direct mutations on lowered SPIR-V modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`, `--target-env vulkan1.3`):** PASS on all 22 generated SPIR-V modules (10 DXC SM6.6 fixtures + SM6.7 `quadVote`, pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry821_dxc_bindless_heaps_sparse_vrs_f64_wave_fuzz -j 4 -- --nocapture`: PASS (10/10 + 6/6 + 10/10 + 9/9).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (10/10 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-823`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-823`: PASS.
