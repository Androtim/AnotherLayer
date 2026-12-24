# Entry #832: M14 `al-shader` Real Microsoft DXC SM6.6 Audit (`[noinline]` Helper Call Graphs, Unbounded Descriptor Arrays + `NonUniformResourceIndex`, `groupshared` 16-Bit Wave Compaction, Quad Displacement Tessellation, 4-MRT Mixed Int/Float Discard+Derivs, `Texture3D`/`RWTexture3D` Mipgen, AS+MS Clip/Cull Meshlets & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry832-m14-al-shader-dxc-noinline-unbounded-4mrt-vol3d-tess-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 fixtures, multi-stage DXIL library entry-point metadata isolation fix, modular IR-level `[noinline]` helper function inliner, Mesh Shader per-vertex `SV_ClipDistance`/`SV_CullDistance` lowering fix, cache and emission determinism checks, and a 1,000-case deterministic fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry832/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.6 KB to 8.5 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`):
     - `lib_6_6_noinline_cs_ps_helpers.dxil`: DXIL library exporting `[shader("compute")] CSMain` and `[shader("pixel")] PSMain`, each invoking multi-level `[noinline]` helper call graphs (`RefineWeight`, `TransformItem`, `FinalizeItem`, `EvalSurface`, `ShadeLayer`, `ComposeFinal`) passing structs and `out`/`inout` parameters.
     - `ps_6_6_unbounded_nonuniform.dxil`: Unbounded descriptor arrays (`Texture2D<float4> g_tex[] : register(t0, space1)`, `StructuredBuffer<Node> g_buf[] : register(t0, space2)`, `SamplerState g_samp[] : register(s0, space3)`) indexed with `NonUniformResourceIndex`.
     - `cs_6_6_groupshared_f16_wave_compact.dxil` (`-enable-16bit-types`): `groupshared` 16-bit (`float16_t2`/`uint16_t`) struct array compaction with `WaveActiveBallot`, `WavePrefixCountBits`, `InterlockedAdd`, and `AllMemoryBarrierWithGroupSync`.
     - `vs_6_6_quad_disp_tess.dxil`, `hs_6_6_quad_disp_tess.dxil`, `ds_6_6_quad_disp_tess.dxil`: 3-stage quad displacement tessellation (`quad`, `fractional_odd`, `triangle_ccw`) with `Texture2D.SampleLevel` heightmap displacement inside the Domain Shader.
     - `ps_6_6_4mrt_mixed_discard_derivs.dxil`: 4-MRT mixed integer/float pixel outputs (`float4`, `uint4`, `int4`, `unorm float4`) with nested `for`/`switch` `discard`, `ddx`/`ddy`/`fwidth`, and `SV_IsFrontFace`.
     - `cs_6_6_vol3d_mipgen.dxil`: `Texture3D` + `RWTexture3D` volumetric 3D mipmap generator (`GetDimensions`, `SampleLevel`, `Load`, `Store`).
     - `as_6_6_meshlet_payload.dxil` and `ms_6_6_meshlet_clip_cull.dxil`: Amplification -> Triangle Mesh Shader with `groupshared` payload broadcast, `SetMeshOutputCounts`, `SV_CullPrimitive`, `SV_PrimitiveID`, and per-vertex `SV_ClipDistance0`/`SV_ClipDistance1`.

2. **Three Real DXIL Lowering & Validation Bugs Fixed:**
   - **Multi-stage DXIL library entry-point metadata isolation (`crates/al-shader/src/dxil_parse.rs`):** `extract_dxil_metadata` previously merged signatures and stage properties across every entry in `!dx.entryPoints`, causing `CSMain` in a mixed `lib_6_6` library to inherit `PSMain`'s `Input`/`Output` interface variables and fail `spirv-val` (`VUID-StandaloneSpirv-None-04644`). Updated `extract_dxil_metadata` to filter entry-specific signatures and stage properties to the requested `target_export` while preserving global library resources and full `lib_entries` discovery.
   - **Modular IR-level `[noinline]` helper function inliner (`crates/al-shader/src/dxil_inline.rs`, `crates/al-shader/src/dxil_parse.rs`):** `parse_dxil_module_for_entry` previously skipped all non-entry function bodies when compiling a library export, silently dropping `[noinline]` helper calls. Updated the parser to retain internal helper functions (skipping only other exported entry points) and added a bounded IR-level inliner (`dxil_inline::inline_helper_calls`) that maps `FuncArg` pointer/value parameters directly to caller arguments, handles multi-level call graphs and multi-return `Phi` merges, and enforces strict block/value/step caps for fuzz safety.
   - **Mesh Shader per-vertex `SV_ClipDistance` and `SV_CullDistance` (`crates/al-shader/src/dxil_interface.rs`, `crates/al-shader/src/dxil.rs`):** Mesh shaders previously lowered per-vertex `SV_ClipDistance`/`SV_CullDistance` outputs as generic `Location` variables instead of `BuiltIn ClipDistance`/`BuiltIn CullDistance` arrayed `Block` struct members with `OpCapability ClipDistance`/`CullDistance`. Added proper `Block` struct array declarations in `dxil_interface.rs` and indexed stores in `store_mesh_output_elem`.

3. **Determinism, Cache Round-Trip, External `spirv-val`, and 1,000-Case Fuzzer (`crates/al-shader/tests/entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz.rs`):**
   - Verified bit-identical deterministic SPIR-V emission across repeated lowering and `spv_opt` runs for all 10 fixtures (22 generated SPIR-V modules across 9 standalone shaders and 2 library entries, pre-opt and post-opt).
   - Verified `LocalShaderCache::load_or_compile_bytes` miss-to-hit round-trip determinism and Wave32 vs Wave64 key separation.
   - Added `entry832_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 10 fixtures and 250 direct SPIR-V mutations through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 22 generated SPIR-V modules (9 standalone fixtures + 2 `lib_6_6` entries, pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz -j 4 -- --nocapture`: PASS (9/9 + 6/6 + 10/10 + 10/10).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-832`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-832`: PASS.
