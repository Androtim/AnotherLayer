# Entry #787: M14 `al-shader` Real DXC Shadow Comparison, Barycentrics, Groupshared Atomics, DXR 1.1 & 1,000-Case `spv_opt`/Validator Fuzz

**Date:** 2026-12-24
**Branch:** `entry787-m14-al-shader-dxc-cmp-bary-gshared-spvopt-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shaders covering `SamplerComparisonState` shadow sampling across `Texture2D`/`Texture2DArray`/`TextureCube`/`TextureCubeArray` in PS and CS, `groupshared` struct arrays and 1D/2D `uint`/`int` shared atomics + group/device/all barriers, conservative rasterization `SV_InnerCoverage` + `SV_Coverage` in/out + `SV_StencilRef` + `SV_DepthGreaterEqual`/`SV_DepthLessEqual` + `[earlydepthstencil]`, visibility-buffer `SV_Barycentrics` + `GetAttributeAtVertex` + `EvaluateAttributeCentroid`/`EvaluateAttributeAtSample`/`EvaluateAttributeSnapped`, packed 8-bit/16-bit dot-product and bitfield ops, multi-entry DXR 1.1 `lib_6_6` with all 6 raytracing stages, real DXIL translator bug fixes, and 1,000-case deterministic `spv_opt` + SPIR-V validator fuzzing)

## Summary

1. **Real Microsoft DXC SM6.6 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (`dxcompiler.dll 1.6.2104.52`, Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (4.3 to 10.2 KiB each) under `crates/al-shader/tests/fixtures/entry787/`. Lowered all 15 shader entry points (9 standalone PS/CS modules plus all 6 DXR 1.1 stages from `lib_6_6_dxr11_multi_entry.dxil`) through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 30 SPIR-V binaries (15 raw + 15 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Real DXIL Parser & Translator Bug Fixes (`crates/al-shader/src/dxil_consts.rs`, `crates/al-shader/src/dxil_parse.rs`, `crates/al-shader/src/dxil.rs`):**
   - **Fragment `[earlydepthstencil]` (`EarlyFragmentTests`) Execution Mode Missing:** Real DXC `ps_6_6_earlydepth_bary_pull.dxil` encodes `[earlydepthstencil]` in `dx.entryPoints` property tag `0` (`kDxilShaderFlagsTag`, bit 3 = `0x8`). `dxil_parse.rs` ignored tag `0`, so `dxil.rs` never emitted `OpExecutionMode %main EarlyFragmentTests`. Wired `shader_flags: u64` through `ExtractedDxilMeta` and `ParsedDxilModule`, added `EXEC_MODE_EARLY_FRAGMENT_TESTS`, and emitted `OpExecutionMode %main EarlyFragmentTests` for Fragment shaders with bit `0x8` set (guarded against depth/stencil replacement).
   - **LLVM `shufflevector` (`FUNC_CODE_INST_SHUFFLEVEC`) Unimplemented (`ClosestHitMain` Failure):** Real DXC `lib_6_6_dxr11_multi_entry.dxil` emitted `shufflevector <4 x float> %33, <4 x float> %18, <4 x i32> <i32 0, i32 1, i32 2, i32 7>` inside `ClosestHitMain` when combining `float4(attrib.bary, roughness, 1.0)` with `CallableData`. Because `dxil_parse.rs` dropped `FUNC_CODE_INST_SHUFFLEVEC` without reading the mask operand or emitting an IR instruction, `store <4 x float>` fell back to a scalar `u32` zero and failed SPIR-V validation with `OpBitcast bit-width mismatch (1x32 -> 4x32 bits)`. Added `IrInstruction::ShuffleVec`, full mask/result-type parsing in `dxil_parse.rs`, and `OpVectorShuffle` lowering in `dxil.rs` (handling `Data`, `Aggregate`, `Null`, and `Undef` constant masks with clamped lane indices).
   - **Vector-Safe Fallback in `resolve_val_scalar` (`dxil.rs`):** Replaced the scalar `const_u32(0)` + `OpBitcast` fallback in `resolve_val_scalar` with `OpConstantNull` whenever `want_ty` is a SPIR-V vector type (`v2f32`, `v3f32`, `v4f32`, `v3u32`, `v4u32`), preventing invalid `1x32 -> Nx32` bitcasts on unmapped or undef vector values.

3. **Deterministic 1,000-Case `spv_opt` + SPIR-V Validator Fuzz Harness:** Added `entry787_fuzz_1000_spv_opt_and_validator` in `crates/al-shader/tests/entry787_dxc_cmp_bary_gshared_spvopt_fuzz.rs`, combining structured-framing function-body mutations (injecting cyclic self-loop blocks, self-referential and odd-operand `OpPhi` instructions, unreachable cyclic dead blocks, out-of-bounds/zero IDs, and swapped instructions so mutated modules penetrate `SpvModule::parse` into `spv_opt`'s CFG/dominator/mem2reg/GVN/DCE passes) with raw word/header/word-count/truncation corruption and synthetic/random streams across 1,000 deterministic cases with zero panics and bounded allocations (`val ok=15 err=985`, `opt parsed=148 fallback=852 err=0`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry787/` and 7 integration + fuzz tests in `crates/al-shader/tests/entry787_dxc_cmp_bary_gshared_spvopt_fuzz.rs`:

- `ps_6_6_shadow_cmp_2d_array.dxil` (`ps_6_6`): `Texture2D<float>` and `Texture2DArray<float>` with `SamplerComparisonState` (`SampleCmp`, `SampleCmpLevelZero` with `int2` offsets, `GatherCmp`).
- `ps_6_6_shadow_cmp_cube_array.dxil` (`ps_6_6`): `TextureCube<float>` and `TextureCubeArray<float>` with `SamplerComparisonState` (`SampleCmp`, `SampleCmpLevelZero`, `GatherCmp`).
- `cs_6_6_shadow_cmp_compute.dxil` (`cs_6_6`): Compute shader `SampleCmpLevelZero` and `GatherCmp` across `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray`.
- `cs_6_6_gshared_struct_atomics_uint.dxil` (`cs_6_6`): `groupshared` array of structs with all 8 unsigned atomics (`InterlockedAdd`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exchange`/`CompareExchange`) plus `GroupMemoryBarrierWithGroupSync`, `DeviceMemoryBarrierWithGroupSync`, and `AllMemoryBarrierWithGroupSync`.
- `cs_6_6_gshared_atomics_int.dxil` (`cs_6_6`): 1D and 2D `groupshared int` arrays with all 8 signed atomics plus `GroupMemoryBarrier`, `DeviceMemoryBarrier`, `AllMemoryBarrier`, and `AllMemoryBarrierWithGroupSync`.
- `ps_6_6_conserv_cov_stencil_depth_ge.dxil` (`ps_6_6`): Conservative rasterization `SV_InnerCoverage` input with `SV_Coverage`, `SV_StencilRef`, and `SV_DepthGreaterEqual` outputs.
- `ps_6_6_depth_le_cov.dxil` (`ps_6_6`): `SV_Coverage` input + output with `SV_DepthLessEqual` output.
- `ps_6_6_earlydepth_bary_pull.dxil` (`ps_6_6`): `[earlydepthstencil]` with `SV_Barycentrics`, `GetAttributeAtVertex`, `EvaluateAttributeCentroid`, `EvaluateAttributeAtSample`, and `EvaluateAttributeSnapped`.
- `cs_6_6_packed_dot_bitops.dxil` (`cs_6_6 -enable-16bit-types`): `dot4add_u8packed`, `dot4add_i8packed`, `dot2add`, `f32tof16`, `f16tof32`, `firstbithigh`, `firstbitlow`, `reversebits`, and `countbits`.
- `lib_6_6_dxr11_multi_entry.dxil` (`lib_6_6 -enable-payload-qualifiers`): Multi-entry DXR 1.1 library containing `RayGenMain`, `MissMain`, `ClosestHitMain`, `AnyHitMain`, `IntersectionMain`, and `CallableMain` (`TraceRay`, `ReportHit`, `CallShader`, `IgnoreHit`, `AcceptHitAndEndSearch`, global/local cbuffer params).

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 30 SPIR-V modules (15 raw + 15 post-opt across 10 fixtures / 15 entry points) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry787_dxc_cmp_bary_gshared_spvopt_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry784_dxc_matrix_cube_dualsrc_cache_fuzz -j 2 -- --nocapture`: PASS (7/7 + 10/10 + 8/8, including 1,000/1,000 `spv_opt` + validator fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry787_dxc_cmp_bary_gshared_spvopt_fuzz -j 2 -- --nocapture`: PASS (7/7).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-787`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-787`: PASS.
