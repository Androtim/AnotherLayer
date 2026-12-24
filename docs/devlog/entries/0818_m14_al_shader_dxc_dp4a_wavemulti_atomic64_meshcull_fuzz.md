# Entry #818: M14 `al-shader` Real Microsoft DXC SM6.6 DP4a/Packed Dot, WaveMatch/WaveMultiPrefix, 64-Bit Atomics, GatherCmp/Typed 3D UAV, Mesh Per-Primitive Cull & 1,000-Case Fuzzer

**Date:** 2026-12-24
**Branch:** `entry818-m14-al-shader-dxc-dp4a-wavemulti-atomic64-meshcull-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 fixtures covering `GatherCmp`/`GatherCmpRed`/`SampleCmp` with integer offsets and `NonUniformResourceIndex`, `RWTexture2DArray`/`RWTexture3D` typed UAV load/store + `GetDimensions`, `AppendStructuredBuffer`/`ConsumeStructuredBuffer` + `RWStructuredBuffer` counters across multiple register spaces, dual-source blending + `EvaluateAttribute*` + `SV_IsFrontFace`, SM6.6 DP4a `dot4add_u8packed`/`dot4add_i8packed`/`dot2add` + 32-bit/16-bit pack/unpack, `WaveMatch` (32-bit and 64-bit) + `WaveMultiPrefix*`, `as_6_6`/`ms_6_6`/`ps_6_6` Amplification/Mesh/Pixel pipeline with `SV_CullPrimitive` + `SV_ViewportArrayIndex` + per-primitive `nointerpolation` attributes, and 64-bit integer atomics on `RWByteAddressBuffer` and `RWTexture2D<uint64_t>`, plus 64-bit `WaveMatch` and `SV_CullPrimitive` `SemanticKind` fixes and a 1,000-case deterministic DXIL/SPIR-V/`spv_opt`/validator fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry818/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.2 KB to 3.5 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`):
     - `ps_6_6_gathercmp_samplecmp_offset_nonuniform.dxil`: `GatherCmp`, `GatherCmpRed`, and `SampleCmp` on `Texture2D` and `Texture2DArray` with integer offsets and `NonUniformResourceIndex`.
     - `cs_6_6_rwtex2darr_rwtex3d_typed_getdims.dxil`: `RWTexture2DArray` (`float4`, `uint`) and `RWTexture3D` (`unorm float4`, `uint`) typed UAV load/store plus `GetDimensions`.
     - `cs_6_6_append_consume_counters_multispaces.dxil`: `ConsumeStructuredBuffer`, `AppendStructuredBuffer`, and `RWStructuredBuffer` `IncrementCounter`/`DecrementCounter` across register spaces `space0` through `space3`.
     - `ps_6_6_dual_source_eval_attr_frontface.dxil`: Dual-source outputs (`SV_Target0`/`SV_Target1`), `EvaluateAttributeCentroid`, `EvaluateAttributeAtSample`, `EvaluateAttributeSnapped`, `SV_SampleIndex`, and `SV_IsFrontFace`.
     - `cs_6_6_dp4a_dot2add_pack_unpack.dxil` (`-enable-16bit-types`): SM6.6 `dot4add_u8packed`, `dot4add_i8packed`, `dot2add`, `pack_u8`, `pack_s8`, `pack_clamp_u8`, `pack_clamp_s8`, `unpack_u8u32`, `unpack_s8s32`, `unpack_u8u16`, and `unpack_s8s16`.
     - `cs_6_6_wavematch_multiprefix.dxil`: SM6.5+ `WaveMatch` on both `uint` and `uint64_t` plus `WaveMultiPrefixSum`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixProduct`, and `WaveMultiPrefixCountBits`.
     - `as_6_6_meshlet_cull_dispatch.dxil`, `ms_6_6_cullprim_viewport_perprim.dxil`, and `ps_6_6_mesh_perprim_viewport.dxil`: Amplification -> Mesh -> Pixel pipeline with `DispatchMesh` payload, `SV_CullPrimitive`, `SV_ViewportArrayIndex`, and per-primitive `nointerpolation` attributes.
     - `cs_6_6_atomic64_bab_rwtex2d.dxil`: All 7 64-bit integer atomics (`InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`, `InterlockedAnd64`, `InterlockedOr64`, `InterlockedXor64`, `InterlockedCompareExchange64`) on `RWByteAddressBuffer` and `RWTexture2D<uint64_t>`.

2. **Real Lowering Fixes Found During Audit (`crates/al-shader/src/dxil.rs`, `crates/al-shader/src/dxil_interface.rs`):**
   - **64-bit `WaveMatch` truncation fix (`DXOP_WAVE_MATCH`):** Previously, `DXOP_WAVE_MATCH` forced its operand to `t_u32`, silently truncating the upper 32 bits of 64-bit `WaveMatch(uint64_t)` / `WaveMatch(double)` operands. Updated `DXOP_WAVE_MATCH` to preserve full 64-bit comparison via `u64` (`OpGroupNonUniformBroadcastFirst` + `OpIEqual` on `u64`) for 64-bit operands and safe 16-bit bitwise zero-extension to `u32` for 16-bit operands.
   - **DXIL `SV_CullPrimitive` `SemanticKind` fix:** Real DXC SM6.6 emits `sys_val_kind == 30` (`DXIL::SemanticKind::CullPrimitive`) for `SV_CullPrimitive` primitive outputs. Updated both `dxil_interface.rs` and `dxil.rs` to recognize `sys_val_kind` `30` alongside `25` and the `SV_CULLPRIMITIVE` semantic name.

3. **End-to-End SPIR-V, `spv_opt`, Khronos `spirv-val`, and 1,000-Case Fuzzer (`crates/al-shader/tests/entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz.rs`):**
   - All 10 fixtures lower cleanly through `parse_dxbc_container` -> `extract_dxil_spirv_bindings_and_wg` -> `lower_dxbc_to_spirv` -> `validate_spirv` -> Khronos `spirv-val --target-env vulkan1.3` -> `optimize_spirv_with_stats` -> `validate_spirv` -> Khronos `spirv-val --target-env vulkan1.3` -> second-pass `optimize_spirv_with_stats` -> `validate_spirv`.
   - Added `entry818_fuzz_1000_dxil_spirv_opt_validator` running 800 deterministic DXIL mutations across all 10 SM6.6 fixtures plus 200 direct mutations on real lowered SPIR-V modules through `spv_opt` and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`, `--target-env vulkan1.3`):** PASS on all 20 generated SPIR-V modules (10 fixtures, pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --test entry817_dxc_cubearr_bab_struct_tess_gs_dxr_fuzz -j 4 -- --nocapture`: PASS (9/9 + 6/6 + 10/10 + 5/5 + 10/10).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry818_dxc_dp4a_wavemulti_atomic64_meshcull_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (9/9 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-818`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-818`: PASS.
