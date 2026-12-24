# Entry #792: M14 `al-shader` Real DXC SM6.6 ROV, Sparse Residency, Append/Consume Counters, MultiPrefix/Quad, Procedural RayQuery & 1,000-Case Pipeline Fuzzer

**Date:** 2026-12-24
**Branch:** `entry792-m14-al-shader-dxc-rov-sparse-counter-rq-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shaders covering `AppendStructuredBuffer`/`ConsumeStructuredBuffer` and explicit UAV counters; `RasterizerOrderedTexture2D`/`RasterizerOrderedByteAddressBuffer`/`RasterizerOrderedStructuredBuffer` (ROV) with full `SPV_EXT_fragment_shader_interlock` emission and validation; tiled/sparse texture residency with `CheckAccessFullyMapped` in pixel and compute shaders; full texture query and exotic sampling matrix across `Texture1D`/`Texture1DArray`/`Texture2DMS`/`Texture2DMSArray`/`Texture3D`/`TextureCubeArray`/`Buffer<float4>`/`RWBuffer<uint>` plus `CalculateLevelOfDetail`/`CalculateLevelOfDetailUnclamped`; SM6.5/6.6 `WaveMultiPrefix*` and `QuadRead*` ops in compute and pixel shaders; RayQuery 1.1 procedural AABB and non-opaque triangle traversal in compute and pixel shaders; and a 1,000-case deterministic container/SFI0/RDEF/DXIL/spv_opt pipeline fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (`dxcompiler.dll 1.6.2104.52`, Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (4.5 to 9.7 KiB each) under `crates/al-shader/tests/fixtures/entry792/`. Lowered all 10 modules through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 20 SPIR-V binaries (10 raw + 10 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Fixed Missing Rasterizer Ordered View (`SPV_EXT_fragment_shader_interlock`) & `Coherent` UAV Support:** Auditing `ps_6_6_rov_textures_buffers.dxil` revealed that `al-shader` was not yet reading UAV `GloballyCoherent` (field 7) or `IsROV` (field 9) flags from DXIL `!dx.resources` metadata and was omitting fragment interlock synchronization on ROV pixel shaders. Implemented full ROV and `globallycoherent` UAV lowering across `crates/al-shader/src/dxil_parse.rs`, `dxil_consts.rs`, `dxil.rs`, `spirv.rs`, and `spv_opt.rs`:
   - Added `ParsedDxilModule::uav_rov_and_coherent_slots` in `dxil_parse.rs` to extract `(space, reg)` ROV and `globallycoherent` UAV sets from `!dx.resources` and `!dx.entryPoints` metadata.
   - Emitted `OpExtension "SPV_EXT_fragment_shader_interlock"`, `OpCapability FragmentShaderPixelInterlockEXT`, `OpExecutionMode PixelInterlockOrderedEXT`, `OpBeginInvocationInterlockEXT` (in the fragment entry block after function variables), `OpEndInvocationInterlockEXT` (immediately before every `OpReturn`), and `OpDecorate ... Coherent` (`23`) on ROV and `globallycoherent` UAV image/buffer variables in `dxil.rs`.
   - Added `SPV_EXT_fragment_shader_interlock` capability, extension, execution mode, and instruction checks to `validate_spirv` in `spirv.rs`, and registered `OpBeginInvocationInterlockEXT` / `OpEndInvocationInterlockEXT` as zero-operand memory-barrier instructions in `spv_opt.rs` so DCE/CSE/LICM never remove or reorder them.

3. **Deterministic 1,000-Case Container/SFI0/RDEF/DXIL/spv_opt Pipeline Fuzzer:** Added `entry792_fuzz_1000_container_sfi0_rdef_dxil_spvopt_pipeline` in `crates/al-shader/tests/entry792_dxc_rov_sparse_counter_rq_fuzz.rs`, mutating all 10 real SM6.6 binaries across DXBC headers/chunk tables, `SFI0` feature flags (both in-place mutations and synthetic hostile chunk injections), `RDEF`/`PSV0`/`ISG1`/`OSG1`/`STAT` chunks, and DXIL bitcode payloads. Exercised `parse_dxbc_container`, `lower_dxbc_to_spirv`, `lower_dxil_container_to_spirv`, `optimize_spirv_with_stats`, `extract_dxil_spirv_bindings_and_wg`, `inspect_dxil_library_entries`, and `validate_spirv` across 1,000 cases with zero panics and bounded memory (`dxbc_ok=715`, `lower_ok=407`, `lower_err=308`, `opt_ok=407`, `bindings_ok=424`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry792/` and 6 integration + fuzz tests in `crates/al-shader/tests/entry792_dxc_rov_sparse_counter_rq_fuzz.rs`:

- `cs_6_6_append_consume_counters.dxil` (`cs_6_6`): `ConsumeStructuredBuffer`, `AppendStructuredBuffer`, and `RWStructuredBuffer` with explicit `IncrementCounter`/`DecrementCounter` plus `RWByteAddressBuffer::InterlockedAdd`.
- `ps_6_6_rov_textures_buffers.dxil` (`ps_6_6`): Order-independent blending using `RasterizerOrderedTexture2D<float4>`, `RasterizerOrderedByteAddressBuffer`, and `RasterizerOrderedStructuredBuffer<RovNode>`.
- `ps_6_6_sparse_residency.dxil` (`ps_6_6`): Sparse `Sample`, `SampleLevel`, `SampleGrad`, and `Load` with `uint` residency status and `CheckAccessFullyMapped` across `Texture2D` and `Texture3D`.
- `cs_6_6_sparse_residency.dxil` (`cs_6_6`): Compute sparse `SampleLevel` and `Load` with `CheckAccessFullyMapped` across `Texture2D` and `Texture3D`.
- `ps_6_6_tex_query_lod_exotic.dxil` (`ps_6_6`): `CalculateLevelOfDetail`, `CalculateLevelOfDetailUnclamped`, and `GetDimensions` (levels & samples) plus sampling/loads across `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DMS`, `Texture2DMSArray`, `Texture3D`, `TextureCubeArray`, `Buffer<float4>`, and `RWBuffer<uint>`.
- `cs_6_6_tex_query_exotic_rwbuf.dxil` (`cs_6_6`): Compute `GetDimensions`, `SampleLevel`, `Load`, and `RWBuffer<uint>` `InterlockedAdd` across the same exotic texture and buffer matrix.
- `cs_6_6_wave_multiprefix_quad.dxil` (`cs_6_6`): `WaveActiveBallot`, `WaveActiveCountBits`, `WavePrefixCountBits`, `WaveReadLaneFirst`, `WaveReadLaneAt`, `WaveMultiPrefixSum` (uint + float), `WaveMultiPrefixBitAnd`/`BitOr`/`BitXor`, `QuadReadAcrossX`/`Y`/`Diagonal`, and `QuadReadLaneAt`.
- `ps_6_6_wave_multiprefix_quad.dxil` (`ps_6_6`): Pixel shader coverage for the same SM6.5/6.6 wave multi-prefix and quad operations.
- `cs_6_6_rayquery_procedural_tri.dxil` (`cs_6_6`): Inline `RayQuery` procedural AABB intersection (`CandidateObjectRayOrigin`/`Direction`, `CommitProceduralPrimitiveHit`) and non-opaque triangle hit confirmation (`CommitNonOpaqueTriangleHit`, `CommittedTriangleBarycentrics`, `CommittedObjectToWorld3x4`, `CommittedWorldToObject3x4`).
- `ps_6_6_rayquery_procedural_tri.dxil` (`ps_6_6`): Pixel shader inline `RayQuery` procedural AABB and triangle traversal.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 20 SPIR-V modules (10 raw + 10 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry792_dxc_rov_sparse_counter_rq_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry792_dxc_rov_sparse_counter_rq_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry791_dxc_mesh_bindless_fp16_cfg_fuzz -j 2 -- --nocapture`: PASS (6/6 + 10/10 + 5/5, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry792_dxc_rov_sparse_counter_rq_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry792_dxc_rov_sparse_counter_rq_fuzz -j 2 -- --nocapture`: PASS (6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-792`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-792`: PASS.
