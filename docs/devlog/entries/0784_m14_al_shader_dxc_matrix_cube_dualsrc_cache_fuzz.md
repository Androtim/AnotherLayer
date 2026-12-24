# Entry #784: M14 `al-shader` Real DXC Matrix-Layout, TextureCube Gather, Dual-Src Interp & 1,000-Case Cache Fuzz

**Date:** 2026-12-24
**Branch:** `entry784-m14-al-shader-dxc-matrix-cube-dualsrc-cache-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shaders covering `-Zpr`/`-Zpc` row-major vs column-major `float4x4`/`float3x4` in `ConstantBuffer` and `StructuredBuffer`, dynamic `WaveReadLaneAt` + `QuadReadLaneAt` + `WaveGetLaneCount`/`WaveGetLaneIndex` across CS and PS, `RWTexture3D<uint>` + `RWTexture2DArray<uint>` `InterlockedAdd`/`InterlockedMax`/`InterlockedCompareExchange`, `TextureCube` `GatherRed`/`GatherGreen`/`GatherBlue`/`GatherAlpha` + `SampleBias` + `CalculateLevelOfDetailUnclamped`, dual-source blending `SV_Target0`/`SV_Target1` with `SV_IsFrontFace`/`SV_PrimitiveID` and `nointerpolation`/`noperspective`/`centroid`/`sample` interpolation modifiers, nested array-of-structs dynamic `ConstantBuffer` indexing + `StructuredBuffer::GetDimensions`, real DXIL translator bug fixes, `ALSC` v2 cache + `RDEF` reflection hardening, and 1,000-case deterministic binary fuzzing)

## Summary

1. **Real Microsoft DXC SM6.6 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (`v1.10.2611.19`) into binary `.dxil` fixtures (4.2 to 6.7 KiB each) under `crates/al-shader/tests/fixtures/entry784/`. Translated every fixture (11 SPIR-V modules total, testing `ps_6_6_dualsrc_interp_sysvals.dxil` in both standard MRT and `dual_source_blending: true` modes) through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 22 SPIR-V outputs (11 raw + 11 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Real DXIL Translator Bug Fixes (`crates/al-shader/src/dxil.rs`):**
   - **Fragment Subgroup BuiltIn `Flat` Decoration (`VUID-StandaloneSpirv-Flat-04744`):** Real DXC `ps_6_6_wave_quad_dynamic.dxil` failed Khronos `spirv-val --target-env vulkan1.3` because `SubgroupLocalInvocationId` and `SubgroupSize` input variables in Fragment shaders were missing `OpDecorate %var Flat`. Added `DEC_FLAT` decoration to both `BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID` and `BUILTIN_SUBGROUP_SIZE` whenever `stage == ShaderStage::Fragment`.
   - **Fragment `SV_PrimitiveID` vs `SV_SampleIndex` DXIL SemanticKind Collision:** Real DXC `ps_6_6_dualsrc_interp_sysvals.dxil` revealed that DXIL encodes `DXIL::SemanticKind::PrimitiveID` as `10` (whereas legacy DXBC `ISGN` uses `10` for `D3D_NAME_SAMPLE_INDEX` and `7` for `D3D_NAME_PRIMITIVE_ID`). In Fragment shaders, `al-shader` was matching `sys_val_kind == 10` as `SV_SampleIndex`, falsely activating `SampleRateShading` + `SampleId` while failing to declare `BuiltIn PrimitiveId` (leaving `dx.op.loadInput` for `SV_PrimitiveID` reading zero). Fixed Fragment input pre-scan, builtin declaration, and `loadInput` dispatch to declare `BuiltIn PrimitiveId` with `Cap::Geometry` + `Flat` for `SV_PrimitiveID` inputs and exclude `SV_PrimitiveID` from `SV_SampleIndex` classification (while also accepting DXIL `SemanticKind::SampleIndex == 12`).

3. **`ALSC` v2 Shader Cache & `RDEF` Reflection Hardening (`crates/al-shader/src/cache.rs`, `crates/al-shader/src/dxbc.rs`, `crates/al-shader/src/lib.rs`):**
   - **Bounded TOCTOU-Safe Cache Reads & Direct In-Memory Decoder (`cache.rs`):** Replaced unbounded `fs::read` in `LocalShaderCache::read_verified_entry` with `meta.is_file()` verification plus `File::open` + `Read::take(MAX_ALSC_FILE_BYTES + 1)` so a file growing between `metadata` and `read` cannot exceed the 64 MiB safety cap. Factored out `LocalShaderCache::encode_alsc_entry_bytes` and `LocalShaderCache::decode_verified_alsc_bytes` (returning `DecodedAlscEntry`) with explicit `MAX_ALSC_FILE_BYTES` enforcement on direct byte slices, and made `stats` mutex locks poison-resilient.
   - **Direct `RDEF` Reflection Payload Cap (`dxbc.rs`):** Exposed `parse_rdef_payload` (returning `ParsedRdefData`), added a `MAX_CONTAINER_BYTES` (16 MiB) payload size check, and included the `creator` string length in `total_name_bytes` against `MAX_RDEF_STRING_BYTES`.

4. **Deterministic 1,000-Case Cache & Reflection Binary Fuzz Harness:** Added `entry784_fuzz_1000_alsc_cache_lz_and_reflection` in `crates/al-shader/tests/entry784_dxc_matrix_cube_dualsrc_cache_fuzz.rs`, mutating real `ALSC` v2 entries (including re-signed SHA-256 trailers and forged payload CRC32 headers to penetrate into LZ77 decompression, codec checks, and SPIR-V validation), raw `ALZ1` LZ77 streams with adversarial `expected_len` values up to `usize::MAX`, `RDEF` / `RD11` reflection chunks, real `PSV0` and `ISG1`/`OSG1` chunks, and full DXBC/DXIL containers + `extract_dxil_spirv_bindings_and_wg` across 1,000 deterministic cases with zero panics and bounded allocations (`ok_alsc=29`, `ok_lz=32`, `ok_rdef=66`, `ok_psv0=88`, `ok_sig=77`, `ok_container=64`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry784/` and integration + fuzz tests in `crates/al-shader/tests/entry784_dxc_matrix_cube_dualsrc_cache_fuzz.rs`:

- `vs_6_6_mat_rowmajor.dxil` (`vs_6_6 -Zpr`): Row-major `float4x4` and `float3x4` in `ConstantBuffer` and `StructuredBuffer`, plus explicit `column_major` overrides.
- `vs_6_6_mat_colmajor.dxil` (`vs_6_6 -Zpc`): Column-major `float4x4` and `float3x4` in `ConstantBuffer` and `StructuredBuffer`, plus explicit `row_major` overrides.
- `cs_6_6_mat_rowmajor.dxil` (`cs_6_6 -Zpr`): Compute shader multiplying row-major `float4x4` and `float3x4` from `ConstantBuffer` and `StructuredBuffer`.
- `cs_6_6_mat_colmajor.dxil` (`cs_6_6 -Zpc`): Compute shader multiplying column-major `float4x4` and `float3x4` from `ConstantBuffer` and `StructuredBuffer`.
- `cs_6_6_wave_quad_dynamic.dxil` (`cs_6_6`): Dynamic non-uniform `WaveReadLaneAt`, `QuadReadLaneAt`, `WaveGetLaneCount`, and `WaveGetLaneIndex`.
- `ps_6_6_wave_quad_dynamic.dxil` (`ps_6_6`): Fragment shader dynamic `WaveReadLaneAt`, `QuadReadLaneAt`, `WaveGetLaneCount`, and `WaveGetLaneIndex` (regression guard for `Flat` on Fragment subgroup builtins).
- `cs_6_6_rwtex3d_2darr_atomics.dxil` (`cs_6_6`): `RWTexture3D<uint>` and `RWTexture2DArray<uint>` with `GetDimensions`, `InterlockedAdd`, `InterlockedMax`, and `InterlockedCompareExchange`.
- `ps_6_6_texcube_gather_bias_lod.dxil` (`ps_6_6`): `TextureCube` with `GatherRed`, `GatherGreen`, `GatherBlue`, `GatherAlpha`, `SampleBias`, and `CalculateLevelOfDetailUnclamped`.
- `ps_6_6_dualsrc_interp_sysvals.dxil` (`ps_6_6`): Dual-source blending (`SV_Target0` + `SV_Target1`, tested in both standard MRT and `dual_source_blending: true` `Index 0`/`Index 1` modes) with `SV_IsFrontFace`, `SV_PrimitiveID`, and `nointerpolation`/`noperspective`/`centroid`/`sample` interpolation modifiers.
- `cs_6_6_nested_cbuf_dyn_structbuf.dxil` (`cs_6_6`): Nested array-of-structs in `ConstantBuffer` with dynamic 2D indexing plus `StructuredBuffer<T>` stride and `GetDimensions`.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 22 SPIR-V modules (11 raw + 11 post-opt across 10 fixtures) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry784_dxc_matrix_cube_dualsrc_cache_fuzz -j 2 -- --nocapture`: PASS (8/8, including 1,000/1,000 cache + reflection fuzz cases with 0 panics).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry782_dxc_rootsig_psv0_templated_bab_fuzz -j 2`: PASS (10/10 + 7/7).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-784`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-784`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry784_dxc_matrix_cube_dualsrc_cache_fuzz -j 2 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry782_dxc_rootsig_psv0_templated_bab_fuzz -j 2`: PASS (10/10 + 7/7).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
