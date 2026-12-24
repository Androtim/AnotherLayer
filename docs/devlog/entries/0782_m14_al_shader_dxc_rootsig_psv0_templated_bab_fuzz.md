# Entry #782: M14 `al-shader` Real DXC RootSig v1.1, Templated BAB, WaveMatch/MSArray & 1,000-Case PSV0/RTS0 Fuzz

**Date:** 2026-12-24
**Branch:** `entry782-m14-al-shader-dxc-rootsig-psv0-templated-bab-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6/SM6.7 shaders covering embedded Root Signature v1.1 across VS/PS/CS, templated 16-bit/64-bit `ByteAddressBuffer`, `Texture2DMSArray` + `TextureCubeArray` + `SampleGrad` minLOD, SM6.7 `QuadAny`/`QuadAll` + `SampleCmpLevel`, SM6.5/SM6.6 `WaveMatch`/`WaveMultiPrefix*`, tessellation `hs_6_6`/`ds_6_6` with fractional_odd/even partitioning, DXR `lib_6_6` with `CallableShader`/`IntersectionShader`/`MissShader` + `RDAT` embedded root signatures, hardened `RTS0`/`PSV0`/`RDAT`/`PCSG` binary parsers, and 1,000-case deterministic mutation fuzzing)

## Summary

1. **Real Microsoft DXC SM6.6/SM6.7 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 11 real HLSL SM6.6 and SM6.7 shaders using official Microsoft `dxc.exe` (`v1.10.2611.19`) into binary `.dxil` fixtures (4.3 to 7.0 KiB each) under `crates/al-shader/tests/fixtures/entry782/`. Translated every fixture (including all 4 exported DXR `lib_6_6` shaders = 14 SPIR-V modules total) through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 28 SPIR-V outputs (14 raw + 14 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Hardened DXBC/DXIL Container Parsers (`crates/al-shader/src/dxbc.rs`):**
   - **Serialized Root Signature (`RTS0`) Parser (`parse_rts0_payload`, `parse_dxbc_root_signature`):** Added full D3D12 Root Signature v1.0 and v1.1 decoding for root constants, root CBV/SRV/UAV descriptors with v1.1 data flags (`DATA_STATIC`, `DATA_VOLATILE`, `DATA_STATIC_WHILE_SET_AT_EXECUTE`), descriptor tables with `DESCRIPTORS_VOLATILE` and range flags, and static samplers. Works on both standalone `RTS0` DXBC chunks and DXR `RDAT` embedded `GlobalRootSignature`/`LocalRootSignature` payloads, with strict parameter/range/sampler caps, checked offset arithmetic, and duplicate-chunk rejection.
   - **Pipeline State Validation (`PSV0`) Parser (`parse_psv0_payload`, `parse_dxil_psv0`):** Added bounded `PSV0` v0/v1/v2/v3 decoding covering stage info words, wave lane counts, shader stage, ViewID usage, threadgroup dimensions (`num_threads`), entry point name, `PSVResourceBindInfo0`/`1` resource tables, string and semantic index tables, and input/output/patch-constant signature elements, with strict table caps and duplicate-chunk rejection.
   - **Patch Constant Signature (`PCSG`/`PSG1`) & Signature String Budget (`parse_dxbc_signature_payload`, `DxbcContainer::patch_constant_signature`):** Wired `PCSG` (24-byte stride) and `PSG1` (32-byte stride) decoding directly into `parse_dxbc_container` with duplicate-chunk rejection, exposed `parse_dxbc_signature_payload` for direct payload fuzzing, and added a 256 KiB total semantic string budget (`MAX_SIG_STRING_BYTES`) across `ISGN`/`OSGN`/`PCSG` variants.
   - **`RDAT` Subobject Parser Hardening (`parse_rdat_subobjects_payload`):** Accounted for `SubobjectToExportsAssociation::subobject_to_associate` and `HitGroup` export string lengths in `MAX_RDAT_DECODED_BYTES`, switched `idx_pos + 1` to checked arithmetic, and rejected out-of-bounds nonzero `IndexArrays` offsets.

3. **Deterministic 1,000-Case `RTS0`/`PSV0`/`RDAT`/Signature Mutation Fuzzer:** Added `entry782_fuzz_1000_rootsig_psv0_rdat_signatures` in `crates/al-shader/tests/entry782_dxc_rootsig_psv0_templated_bab_fuzz.rs`, mutating real DXC-emitted `RTS0`, `PSV0`, `RDAT`, `ISG1`/`OSG1`/`PSG1` payloads and full DXBC containers (byte flips, truncations, adversarial boundary `u32` injections, trailing bytes, zero/`0xFF` bursts, random garbage, plus duplicate-chunk containers) across 1,000 deterministic cases with zero panics and strictly bounded allocations (`ok_rts0=99`, `ok_psv0=110`, `ok_rdat=119`, `ok_sig=82`, `ok_container=122`).

## New Real DXC Fixtures & Integration Tests

Added 11 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry782/` and integration + fuzz tests in `crates/al-shader/tests/entry782_dxc_rootsig_psv0_templated_bab_fuzz.rs`:

- `vs_6_6_rootsig_v11.dxil`: Vertex shader (`vs_6_6`) with embedded v1.1 `[RootSignature(...)]` (root constants, `DATA_STATIC` root CBV, `DATA_STATIC_WHILE_SET_AT_EXECUTE` root SRV, `DESCRIPTORS_VOLATILE` SRV table, and linear wrap static sampler).
- `ps_6_6_rootsig_v11.dxil`: Pixel shader (`ps_6_6`) with embedded v1.1 `[RootSignature(...)]` (`DENY_VERTEX_SHADER_ROOT_ACCESS`, root constants, root CBV, `DATA_VOLATILE` root UAV, multi-range SRV+UAV descriptor table, anisotropic static sampler, and comparison static sampler).
- `cs_6_6_rootsig_v11.dxil`: Compute shader (`cs_6_6`, `[numthreads(8, 8, 1)]`) with embedded v1.1 `[RootSignature(...)]` combining root constants, root CBV/SRV/UAV, SRV+UAV descriptor table, and point clamp static sampler.
- `cs_6_6_templated_bab_16bit.dxil`: Compute shader (`cs_6_6`, `-enable-16bit-types`) exercising templated `ByteAddressBuffer::Load<T>` and `RWByteAddressBuffer::Store<T>` with mixed `float16_t`, `uint16_t`, `uint64_t`, `float3`, and nested structs.
- `ps_6_6_msarray_cubearray_samplegrad.dxil`: Pixel shader (`ps_6_6`) combining `Texture2DMSArray::Load` + `GetDimensions`, `Texture2D::SampleGrad` with minLOD clamp, and `TextureCubeArray::SampleLevel`.
- `ps_6_7_quadvote_samplecmplevel.dxil`: SM6.7 pixel shader (`ps_6_7`) exercising `SampleCmpLevel`, `QuadAny`, and `QuadAll`.
- `cs_6_6_wavematch_multiprefix.dxil`: Compute shader (`cs_6_6`) exercising `WaveMatch`, `WaveMultiPrefixSum`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixCountBits`, `WaveActiveAllTrue`, and `WaveActiveAnyTrue`.
- `hs_6_6_tess_frac_odd.dxil`: Triangle Hull Shader (`hs_6_6`) with `fractional_odd` partitioning, `triangle_cw` topology, 3 control points, and `PSG1` patch constant outputs.
- `hs_6_6_tess_frac_even.dxil`: Quad Hull Shader (`hs_6_6`) with `fractional_even` partitioning, `triangle_ccw` topology, 4 control points, and `PSG1` patch constant outputs.
- `ds_6_6_tess_disp.dxil`: Triangle Domain Shader (`ds_6_6`) with `SV_DomainLocation`, `PSG1` patch constant inputs, and displacement `Texture2D::SampleLevel`.
- `lib_6_6_dxr_callable_isect_miss.dxil`: DXR library (`lib_6_6`) with embedded `GlobalRootSignature`, `LocalRootSignature`, `SubobjectToExportsAssociation`, `RaytracingShaderConfig`, `RaytracingPipelineConfig`, `ProceduralPrimitiveHitGroup`, two `CallableShader` exports (`CallableShadeA`, `CallableShadeB`), `IntersectionShader` (`IsectSphere` with `ReportHit`), and `MissShader` (`MissSky`).

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 28 SPIR-V modules (14 raw + 14 post-opt across 11 fixtures) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry782_dxc_rootsig_psv0_templated_bab_fuzz -j 2 -- --nocapture`: PASS (7/7, including 1,000/1,000 mutation fuzz cases with 0 panics).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry778_aaa_dxc_and_dxbc_fuzz -j 2`: PASS (10/10 + 9/9).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-782`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-782`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry782_dxc_rootsig_psv0_templated_bab_fuzz -j 2 -- --nocapture`: PASS (7/7).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry778_aaa_dxc_and_dxbc_fuzz -j 2`: PASS (10/10 + 9/9).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
