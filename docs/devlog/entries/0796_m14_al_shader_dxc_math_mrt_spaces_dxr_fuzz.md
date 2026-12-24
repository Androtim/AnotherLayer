# Entry #796: M14 `al-shader` Real DXC SM6.6 Math, 8-MRT, Multi-Space RootSig, DXR SysVals, WaveSize Audit & 1,000-Case Interface/Reflection Fuzzer

**Date:** 2026-12-24
**Branch:** `entry796-m14-al-shader-dxc-math-mrt-spaces-dxr-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shaders covering templated `ByteAddressBuffer::Load<Struct>` / `RWByteAddressBuffer::Store<Struct>` with nested struct+matrix arrays and `InterlockedCompareStore*`/`InterlockedCompareExchangeFloatBitwise`; `[WaveSize(32)]` plus `WaveActiveProduct`/`WavePrefixProduct`/`WaveActiveAllEqual`/`WaveGetLaneCount`/`WaveGetLaneIndex`/`WaveIsFirstLane` in `cs_6_6` and `ms_6_6`; full transcendental and numeric intrinsics matrix in `cs_6_6` and `ps_6_6`; 8-MRT mixed-type pixel shader + clip/cull vertex shader pair; multi-space Root Signature v1.1 across `space0..space3` in `vs_6_6`, `ps_6_6`, and `cs_6_6`; full DXR 1.1 `lib_6_6` system-value matrix; and a 1,000-case deterministic shader-interface, reflection, signature, and lowering fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (4.8 to 11.0 KiB each) under `crates/al-shader/tests/fixtures/entry796/`. Lowered all 10 modules (9 single-stage shaders plus 5 DXR 1.1 library entry points = 14 entry modules) through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 28 SPIR-V binaries (14 raw + 14 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Fixed Same-Block SSA Use-Before-Def Bug in `spv_opt::share_block_fdiv_reciprocals`:** Auditing `cs_6_6_math_transcendental_numeric.dxil` uncovered a real SSA dominance defect in `crates/al-shader/src/spv_opt.rs`: when `num / denom` (from `fmod`) appeared earlier in the same basic block than `1.0 / denom` (from `rcp`), `share_block_fdiv_reciprocals` pre-populated `rcp_ids` with the later `1.0 / denom` result ID and rewrote the earlier `OpFDiv` into an `OpFMul` referencing an SSA ID defined later in the same block. Fixed the pass to track reciprocals strictly in program order, materializing `1.0 / denom` at the first `OpFDiv` site and converting any later redundant `1.0 / denom` in the same block to `OpCopyObject` (eliminated by subsequent copy-propagation and DCE).

3. **Fixed GEP Integer-Vector Component Type Mismatch in `dxil.rs`:** Auditing `lib_6_6_dxr_sysvals_matrix.dxil` (`MissMain`) uncovered a real SPIR-V `OpAccessChain` type mismatch when indexing into a `uint4` (`<4 x i32>`) field inside a ray payload struct (`payload.meta.w = RayFlags()`). `llvm_ty_to_spv` mapped `<4 x i32>` to `t_v4u32` (whose component type is `t_u32`) while `lower_gep_chain` walked `LlvmType::Integer(32)` to `t_i32`, emitting an invalid `OpAccessChain` pointer result type. Added `walk_gep_pointee_spv_ty` to return the exact SPIR-V component type of any traversed vector, updated `llvm_ty_to_spv` so 2- and 3-lane integer vectors also map to `t_v2u32`/`t_v3u32`, and extended `ExtractElt`/`InsertElt` to handle `t_v2u32`.

4. **Added SM6.6 `[WaveSize(N)]` Metadata Extraction (`dxil_parse.rs` + `dxil_bindings.rs`):** Added `ParsedDxilModule::declared_wave_size` reading DXIL `!dx.entryPoints` extended property tag `11` (`kDxilWaveSizeTag`) and exposed `al_shader::dxil::extract_dxil_wave_size`, verified against `cs_6_6_wavesize32_product_allequal.dxil` (`Some(32)`) and `ms_6_6_wave_product_allequal.dxil` (`None`).

5. **Deterministic 1,000-Case Shader-Interface, Reflection & Lowering Fuzzer:** Added `entry796_fuzz_1000_shader_interface_reflection_and_lowering` in `crates/al-shader/tests/entry796_dxc_math_mrt_spaces_dxr_fuzz.rs`, mutating all 10 real SM6.6 binaries across signature chunks (`ISG1`/`OSG1`/`ISGN`/`OSGN`/`PSG1`/`PCSG`), root signatures (`RTS0`), `RDAT`/`PSV0`/`RDEF`/`SFI0` reflection chunks, container headers, and DXIL bitcode payloads. Exercised `parse_dxbc_container`, `parse_rdef_payload`, `parse_dxil_rdat_subobjects`, `extract_dxbc_spirv_bindings`, `extract_dxbc_workgroup_size`, `detect_dxbc_dual_source_outputs`, `extract_dxil_spirv_bindings_and_wg`, `extract_dxil_wave_size`, `inspect_dxil_library_entries`, `lower_dxbc_to_spirv`, `lower_dxil_container_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv` across 1,000 cases with zero panics and bounded memory (`dxbc_ok=711`, `lower_ok=431`, `lower_err=280`, `opt_ok=431`, `bindings_ok=499`, `rdat_ok=704`, `lib_ok=494`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry796/` and 7 integration + fuzz tests in `crates/al-shader/tests/entry796_dxc_math_mrt_spaces_dxr_fuzz.rs`:

- `cs_6_6_raw_struct_atomics.dxil` (`cs_6_6`): Templated `ByteAddressBuffer::Load<OuterRecord>` and `RWByteAddressBuffer::Store<OuterRecord>` with nested struct + `float4x4` matrix arrays plus `InterlockedCompareStore`, `InterlockedCompareStoreFloatBitwise`, `InterlockedCompareExchangeFloatBitwise`, and `InterlockedCompareExchange`.
- `cs_6_6_wavesize32_product_allequal.dxil` (`cs_6_6`): `[WaveSize(32)]` compute shader exercising `WaveActiveProduct` (float/uint), `WavePrefixProduct` (float/uint), `WaveActiveAllEqual` (float/uint), `WaveGetLaneCount`, `WaveGetLaneIndex`, and `WaveIsFirstLane`.
- `ms_6_6_wave_product_allequal.dxil` (`ms_6_6`): Mesh shader exercising `SetMeshOutputCounts` together with `WaveActiveProduct`, `WavePrefixProduct`, `WaveActiveAllEqual`, `WaveGetLaneCount`, `WaveGetLaneIndex`, and `WaveIsFirstLane`.
- `cs_6_6_math_transcendental_numeric.dxil` (`cs_6_6`): Full transcendental and numeric intrinsics matrix (`atan2`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `ldexp`, `frexp`, `modf`, `fmod`, `msad4`, `rcp`, `rsqrt`, `isnan`, `isinf`, `isfinite`, `asfloat`/`asuint`/`asint`/`asdouble`, `mad`, `fma`).
- `ps_6_6_math_transcendental_numeric.dxil` (`ps_6_6`): Pixel shader coverage for the same transcendental, special-float, double-precision `fma`, and `msad4` intrinsics matrix.
- `vs_6_6_clip_cull_multispace_rs.dxil` (`vs_6_6`): Vertex shader pair for 8-MRT (`SV_VertexID`, `SV_InstanceID`, `SV_Position`, `SV_ClipDistance0`/`1`, `SV_CullDistance0`/`1`) with embedded Root Signature v1.1 across `space0..space3`, root constants, static sampler, and unbounded `Texture2D[]`.
- `ps_6_6_mrt8_mixed_sysvals.dxil` (`ps_6_6`): 8-MRT mixed-type pixel shader (`SV_Target0..SV_Target7` mixing `float4`/`uint4`/`int4`/`float2`/`float`/`uint2`/`int2`) consuming `SV_IsFrontFace`, `SV_SampleIndex`, `SV_PrimitiveID`, `SV_ClipDistance0`/`1`, and `SV_CullDistance0`/`1`.
- `ps_6_6_multispace_rootsig_v1_1.dxil` (`ps_6_6`): Multi-space Root Signature v1.1 across `space0..space3` with root constants, CBV/UAV/unbounded SRV `Texture2D[]` descriptor table, dynamic sampler table, and static sampler.
- `cs_6_6_multispace_rootsig_v1_1.dxil` (`cs_6_6`): Compute multi-space Root Signature v1.1 across `space0..space3` with root constants, CBV, `RWTexture2D` + `RWStructuredBuffer` UAVs, unbounded `Texture2D[]` SRV table, dynamic sampler, and static sampler.
- `lib_6_6_dxr_sysvals_matrix.dxil` (`lib_6_6`): 5-entry DXR 1.1 library (`RayGenMain`, `ClosestHitMain`, `AnyHitMain`, `MissMain`, `IntersectionMain`) exercising `DispatchRaysIndex`/`Dimensions`, `WorldRayOrigin`/`Direction`, `ObjectRayOrigin`/`Direction`, `RayTMin`/`RayTCurrent`, `PrimitiveIndex`, `InstanceIndex`, `InstanceID`, `GeometryIndex`, `HitKind`, `RayFlags`, `ObjectToWorld3x4`, and `WorldToObject3x4`.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 28 SPIR-V modules (14 raw + 14 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry796_dxc_math_mrt_spaces_dxr_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry796_dxc_math_mrt_spaces_dxr_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry792_dxc_rov_sparse_counter_rq_fuzz -j 2 -- --nocapture`: PASS (7/7 + 10/10 + 6/6, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry796_dxc_math_mrt_spaces_dxr_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry796_dxc_math_mrt_spaces_dxr_fuzz -j 2 -- --nocapture`: PASS (7/7).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-796`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-796`: PASS.
