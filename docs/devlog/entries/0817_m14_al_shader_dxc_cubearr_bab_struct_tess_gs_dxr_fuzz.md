# Entry #817: M14 `al-shader` Real Microsoft DXC SM6.6 CubeArray/2DArray SampleCmp, Packed BAB Structs, Groupshared 2D Atomics, Conservative Depth, Wave32, Tessellation, Instanced GS, DXR 1.1 & 1,000-Case Fuzzer

**Date:** 2026-12-24
**Branch:** `entry817-m14-al-shader-dxc-cubearr-bab-struct-tess-gs-dxr-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 fixtures covering `TextureCubeArray`/`Texture2DArray` `SampleCmpLevelZero` with `NonUniformResourceIndex`, `ByteAddressBuffer`/`RWByteAddressBuffer` packed nested struct `Load<T>`/`Store<T>`, `groupshared` 2D struct arrays with interlocked atomics, conservative depth + `SV_Coverage` + `[earlydepthstencil]` + `discard`, `[WaveSize(32)]` wave intrinsics, `hs_6_6`/`ds_6_6` triangle tessellation, `gs_6_6` `[instance(4)]` layered geometry shader with `RestartStrip()`, and a full 6-stage DXR 1.1 `lib_6_6` library, plus RDNA2 disassembly/SPIR-V audit and a 1,000-case deterministic DXIL/SPIR-V/`spv_opt`/validator fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry817/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.7 KB to 6.8 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`):
     - `ps_6_6_samplecmp_cubearr_nonuniform.dxil`: `SampleCmpLevelZero` on `TextureCubeArray<float>` and `Texture2DArray<float>` with dynamic array indices + `NonUniformResourceIndex`, `[earlydepthstencil]`, `SV_Coverage` input, and `RWStructuredBuffer` UAV store.
     - `cs_6_6_bab_nested_struct_load_store.dxil` (`-enable-16bit-types`): `ByteAddressBuffer::Load<OuterPacket>` and `RWByteAddressBuffer::Store<OuterPacket>` of packed nested structs (`float16_t2`, `uint16_t2`, `uint64_t`, `row_major float2x3`) at dynamic byte offsets.
     - `cs_6_6_groupshared_2d_struct_atomics.dxil`: `groupshared TileBin g_bins[4][8]` 2D struct array with `InterlockedCompareExchange`, `InterlockedCompareStore`, `InterlockedMin`, `InterlockedMax`, and `GroupMemoryBarrierWithGroupSync`.
     - `ps_6_6_cons_depth_ge_cov_discard.dxil`: conservative depth `SV_DepthGreaterEqual` (with `noperspective centroid` `SV_Position`), `SV_Coverage` in/out, and conditional `discard`.
     - `ps_6_6_cons_depth_le_cov_discard.dxil`: conservative depth `SV_DepthLessEqual` (with `noperspective centroid` `SV_Position`), `SV_Coverage` in/out, and conditional `discard`.
     - `cs_6_6_wave32_readlane_bitops_samplecmp.dxil`: `[WaveSize(32)]` compute shader with `WaveReadLaneAt`, `WaveReadLaneFirst`, `WaveActiveBitAnd`/`Or`/`Xor`, `WavePrefixCountBits`, plus `SampleCmpLevelZero` on `TextureCubeArray`/`Texture2DArray` with `NonUniformResourceIndex`.
     - `hs_6_6_tri_frac_odd.dxil` and `ds_6_6_tri_frac_odd.dxil`: triangle tessellation pair (`fractional_odd`, `triangle_cw`, `SV_TessFactor` / `SV_InsideTessFactor`, `InputPatch`/`OutputPatch` control-point arrays).
     - `gs_6_6_instanced4_layered_restart.dxil`: `[instance(4)]` geometry shader with `SV_GSInstanceID`, `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, and multiple `RestartStrip()` calls.
     - `lib_6_6_dxr11_full_callable.dxil`: full 6-stage DXR 1.1 library (`RayGenMain`, `IntersectSphere`, `AnyHitAlpha`, `ClosestHitShade`, `MissSky`, `CallableEvalBrdf`) exercising `TraceRay`, `ReportHit`, `IgnoreHit`, `AcceptHitAndEndSearch`, and `CallShader`.

2. **End-to-End SPIR-V, `spv_opt`, Khronos `spirv-val`, and RDNA2 Audit:**
   - Lowered all 9 graphics/compute fixtures through `parse_dxbc_container` -> `extract_dxil_spirv_bindings_and_wg` -> `lower_dxbc_to_spirv` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3` -> `optimize_spirv_with_stats` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3` -> second-pass `optimize_spirv_with_stats` -> `validate_spirv`.
   - Inspected and compiled all 6 DXR 1.1 library exports from `lib_6_6_dxr11_full_callable.dxil` through `inspect_dxil_library_entries` -> `compile_dxil_library_entry_to_spirv` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3` -> `optimize_spirv_with_stats` -> `validate_spirv` -> `spirv-val --target-env vulkan1.3`.
   - Audited RDNA2 ISA decoding (`Rdna2Decoder::decode`), `compile_rdna2_to_spirv`, `spv_opt`, internal `validate_spirv`, and external `spirv-val --target-env vulkan1.3` across 5 representative RDNA2 programs (`compute_alu`, `wave_ballot`, `3d_vertex`, `3d_fragment`, `rayquery`).
   - All 40 generated SPIR-V modules (30 DXIL pre/post-opt + 10 RDNA2 pre/post-opt) passed both internal `validate_spirv` and external Khronos `spirv-val.exe --target-env vulkan1.3` with zero defects in `crates/al-shader/src/`.

3. **1,000-Case Deterministic DXIL & SPIR-V Fuzzer (`crates/al-shader/tests/entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz.rs`):**
   - Added `entry817_fuzz_1000_dxil_spirv_opt_validator` running 800 deterministic DXIL container/bitcode mutations across all 10 SM6.6 fixtures (exercising library inspection, container parsing, reflection, lowering, `spv_opt`, and `validate_spirv`) plus 200 direct mutations on real lowered SPIR-V modules through `spv_opt` and `validate_spirv`, completing with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`, `--target-env vulkan1.3`):** PASS on all 40 generated SPIR-V modules (pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --test entry813_dxc_msaa_packed_dxr_layered_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --test entry813_dxc_msaa_packed_dxr_layered_fuzz -j 4 -- --nocapture`: PASS (10/10 + 6/6 + 10/10 + 5/5 + 6/6).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (10/10 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check`: PASS.
