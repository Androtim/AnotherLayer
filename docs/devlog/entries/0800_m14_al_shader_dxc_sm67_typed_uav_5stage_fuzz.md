# Entry #800: M14 `al-shader` Real DXC SM6.6/SM6.7 Audit (SampleCmpLevel/RawGather, Compute Derivatives, Typed UAVs, 5-Stage Pipeline, `dxil_interface.rs` Split & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry800-m14-al-shader-dxc-sm67-typed-uav-5stage-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6/SM6.7 shader audit covering `SampleCmp` / `SampleCmpLevelZero` / SM6.7 `SampleCmpLevel` & `TextureGatherRaw`, `Texture2DMS::Load` with sample offset and `CalculateLevelOfDetail` on `TextureCube` & `Texture3D`, SM6.6 compute-shader derivatives with implicit-LOD `Sample`/`SampleBias`, typed UAV loads & stores across `unorm float4`/`snorm float4`/`uint`/`int`/`float` on `RWTexture2D` & `RWTexture3D` in `cs_6_6` & `ps_6_6`, groupshared 2D arrays + struct-of-arrays + `WaveActiveBit*`/`WaveActiveMin`/`WaveActiveMax`/`WavePrefixSum`, full 5-stage `VS->HS->DS->GS->PS` pipeline with cross-stage interface and `SV_ClipDistance` matching, `dxil.rs` modular split into `dxil_interface.rs`, and a 1,000-case deterministic full-pipeline fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `dxcompiler.dll 1.6.2104.52`, which caps at SM6.6) into binary `.dxil` fixtures (5.5 to 8.0 KiB each) under `crates/al-shader/tests/fixtures/entry800/`. Lowered all 10 modules through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 20 SPIR-V binaries (10 raw + 10 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Fixed Arrayed `BuiltIn ClipDistance` / `BuiltIn CullDistance` Across `HS`, `DS`, and `GS` (`dxil.rs` + `dxil_interface.rs`):** Auditing the full 5-stage graphics pipeline (`vs_6_6` -> `hs_6_6` -> `ds_6_6` -> `gs_6_6` -> `ps_6_6`) with `SV_ClipDistance0` uncovered a real cross-stage interface defect: `setup_interface_and_resources`, `DXOP_LOAD_INPUT`, `DXOP_STORE_OUTPUT`, and `DXOP_LOAD_OUTPUT_CONTROL_POINT` only mapped `SV_ClipDistance`/`SV_CullDistance` to `BuiltIn ClipDistance`/`CullDistance` on `VS`/`PS` (and non-arrayed `DS`/`GS` outputs), causing `HS`/`DS`/`GS` inputs and `HS` outputs to fall through to generic `Location` variables and break cross-stage linking with `VS` and `PS`. Fixed all three arrayed stages to declare `Block`-decorated per-vertex structs with `MemberDecorate BuiltIn ClipDistance`/`CullDistance` wrapped in stage-sized input/output arrays, and updated `DXOP_LOAD_INPUT`, `DXOP_STORE_OUTPUT`, and `DXOP_LOAD_OUTPUT_CONTROL_POINT` to index `[vtx_or_cp, 0, elem_idx]` cleanly. Verified all 5 stages emit `Capability ClipDistance` and `BuiltIn ClipDistance`, pass cross-stage location subset checks, and validate cleanly under `spirv-val.exe`.

3. **Added SM6.7 `DXOP_TEXTURE_GATHER_RAW` (Opcode 223) + Verified SM6.7 `DXOP_SAMPLE_CMP_LEVEL` (Opcode 224):** Added `DXOP_TEXTURE_GATHER_RAW = 223` (`dx.op.textureGatherRaw`) to `dxil_consts.rs`, `dxil.rs` (`emit_dxil_call`, `infer_dxop_from_name`, `spec_audit_dxop_table`), and `dxbc_dxil_spec_audit_tests.rs`, lowering to `OpImageGather` (and `OpImageSparseGather` for residency-checked calls) with component `0` and full `ConstOffset` / dynamic `Offset` (`ImageGatherExtended`) support. Added unit test `entry800_sm67_sample_cmp_level_and_texture_gather_raw` in `crates/al-shader/src/dxil_wave_rawbuf_tests.rs` verifying both SM6.7 `SampleCmpLevel` (non-zero explicit LOD `2.5` + signed `ConstOffset`) and `TextureGatherRaw` (both `ConstOffset` and dynamic `Offset`) through `validate_spirv` and `optimize_spirv_with_stats`.

4. **Extracted `dxil_interface.rs` for Modular Headroom:** Extracted `DxilSpirvCtx::setup_interface_and_resources` (~2,716 lines) from `crates/al-shader/src/dxil.rs` into a cohesive submodule `crates/al-shader/src/dxil_interface.rs` (129,123 bytes), reducing `crates/al-shader/src/dxil.rs` from 827,611 bytes down to 698,634 bytes (well under 750 KB and well below the 1 MiB source-file cap).

5. **Deterministic 1,000-Case Full-Pipeline Fuzzer:** Added `entry800_fuzz_1000_full_pipeline_sm66_sm67` in `crates/al-shader/tests/entry800_dxc_sm67_typed_uav_5stage_fuzz.rs`, mutating all 10 real DXC binaries across headers, chunk tables, signature/reflection regions, and DXIL bitcode payloads. Exercised `parse_dxbc_container`, `extract_dxil_spirv_bindings_and_wg`, `extract_dxil_wave_size`, `lower_dxil_container_to_spirv`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv` across 1,000 cases with zero panics and bounded memory (`dxbc_ok=760`, `lower_ok=622`, `lower_err=138`, `opt_ok=622`, `bindings_ok=632`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry800/` and 6 integration + fuzz tests in `crates/al-shader/tests/entry800_dxc_sm67_typed_uav_5stage_fuzz.rs`:

- `ps_6_6_sample_cmp_ms_lod.dxil` (`ps_6_6`): `Texture2D::SampleCmp` with offset, `SampleCmpLevelZero`, `GatherCmpRed` with offset, `Texture2DMS::Load` with sample offset + `GetSamplePosition` + `GetDimensions`, and `CalculateLevelOfDetail`/`CalculateLevelOfDetailUnclamped` + `SampleLevel` on `TextureCube` & `Texture3D`.
- `cs_6_6_compute_derivatives_sample.dxil` (`cs_6_6`): `[numthreads(8,8,1)]` compute shader exercising `ddx`, `ddy`, `ddx_fine`, `ddy_fine`, `ddx_coarse`, `ddy_coarse`, implicit-LOD `Sample`/`SampleBias` on `Texture2D`/`TextureCube`/`Texture3D`, `SampleCmpLevelZero`, `Texture2DMS::Load` with offset, and `CalculateLevelOfDetail` (`ComputeDerivativeGroupQuadsKHR` + `DerivativeGroupQuadsKHR`).
- `cs_6_6_typed_uav_load_store.dxil` (`cs_6_6`): `[numthreads(4,4,4)]` read-modify-write across all 10 typed UAVs (`unorm float4`, `snorm float4`, `uint`, `int`, `float` on both `RWTexture2D` & `RWTexture3D`).
- `ps_6_6_typed_uav_load_store.dxil` (`ps_6_6`): Pixel-shader read-modify-write across all 10 typed UAVs (`RWTexture2D` & `RWTexture3D`) plus `SV_Target0` output.
- `cs_6_6_groupshared_2d_wave_bit_minmax_prefix.dxil` (`cs_6_6`): Groupshared 2D arrays (`float[8][8]`, `uint[8][8]`) + struct-of-arrays (`TileSoA`) + `GroupMemoryBarrierWithGroupSync` + `WaveActiveBitAnd`/`Or`/`Xor` + `WaveActiveMin`/`Max` (`int`/`uint`/`float`) + `WavePrefixSum` (`int`/`uint`/`float`).
- `vs_6_6_pipeline5.dxil` (`vs_6_6`), `hs_6_6_pipeline5.dxil` (`hs_6_6`, `tri` + `fractional_even` + `triangle_cw` + 3 control points), `ds_6_6_pipeline5.dxil` (`ds_6_6`), `gs_6_6_pipeline5.dxil` (`gs_6_6`, `triangle` -> `TriangleStream`), `ps_6_6_pipeline5.dxil` (`ps_6_6`): Full 5-stage graphics pipeline with matching inter-stage semantics (`POSITION`/`SV_Position`, `NORMAL`, `TEXCOORD0`, `COLOR0`, `PATCH_TINT0`, `SV_ClipDistance0`).

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 20 SPIR-V modules (10 raw + 10 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry800_dxc_sm67_typed_uav_5stage_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry800_dxc_sm67_typed_uav_5stage_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry796_dxc_math_mrt_spaces_dxr_fuzz -j 2 -- --nocapture`: PASS (6/6 + 10/10 + 7/7, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (294/294).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry800_dxc_sm67_typed_uav_5stage_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry800_dxc_sm67_typed_uav_5stage_fuzz -j 2 -- --nocapture`: PASS (6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-800`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-800`: PASS.
