# Entry #769: M14 `al-shader` Real DXC VRS-Mesh, RayQuery-AABB, Unbounded Arrays, Double & 1,000-Case DXIL Fuzz

**Date:** 2026-12-23
**Branch:** `entry769-m14-al-shader-dxc-vrs-mesh-rayquery-double-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6/SM6.7 AAA shader coverage for multi-viewport clip/cull, MSAA coverage/depth/stencil, unbounded descriptor arrays with sparse residency, per-primitive VRS + cull mesh/amplification pipelines, procedural AABB inline RayQuery, FP64 + wave product/all-equal, Khronos `spirv-val` audit, and 1,000-case real-DXIL mutation fuzzing)

## Summary

1. **Real Microsoft DXC SM6.6/SM6.7 AAA Coverage + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 9 real HLSL SM6.6 and SM6.7 shaders (`vs_6_6`, `ps_6_6`, `as_6_6`, `ms_6_6`, `cs_6_6`, `ps_6_7`) using official Microsoft `dxc.exe` (`v1.10.2611.19`) into compact binary `.dxil` fixtures (2.8 to 4.2 KiB each) under `crates/al-shader/tests/fixtures/entry769/`. Translated every fixture through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted SPIR-V module, and validated all 18 SPIR-V modules (9 raw + 9 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Two Real DXIL Translator Gaps Fixed (`crates/al-shader/src/dxil.rs`, `crates/al-shader/src/dxil_consts.rs`):**
   - **Per-primitive and fragment `SV_ShadingRate` (Variable Rate Shading / `SPV_KHR_fragment_shading_rate`):** Previously, `SV_ShadingRate` (`sys_val_kind == 24`) was not recognized in mesh primitive outputs (`prim_outputs`) or fragment inputs (`inputs`), causing it to fall through to generic user `Location` variables instead of Vulkan VRS built-ins. Added `CAP_FRAGMENT_SHADING_RATE_KHR` (`4422`), `BUILTIN_PRIMITIVE_SHADING_RATE_KHR` (`4432`), and `BUILTIN_SHADING_RATE_KHR` (`4444`), declared `SPV_KHR_fragment_shading_rate`, lowered mesh per-primitive `SV_ShadingRate` to an arrayed `PerPrimitiveEXT` + `BuiltIn PrimitiveShadingRateKHR` output variable in `emit_mesh_store_output`, and lowered fragment `SV_ShadingRate` input to a `Flat` + `BuiltIn ShadingRateKHR` input variable in `DXOP_LOAD_INPUT`.
   - **`SV_ClipDistance` and `SV_CullDistance` (`ClipDistance` / `CullDistance` built-in arrays):** Previously, `SV_ClipDistance` (`sys_val_kind == 2`) and `SV_CullDistance` (`sys_val_kind == 3`) were not lowered to Vulkan `BuiltIn ClipDistance` / `BuiltIn CullDistance` float arrays in `dxil.rs` and instead fell back to generic user `Location` variables. Added `CAP_CLIP_DISTANCE` (`32`), `CAP_CULL_DISTANCE` (`33`), `BUILTIN_CLIP_DISTANCE` (`3`), and `BUILTIN_CULL_DISTANCE` (`4`), aggregated packed clip/cull signature elements into `OpTypeArray %f32 N` built-in variables (capped at 8 elements), and wired `DXOP_STORE_OUTPUT` (Vertex/Geometry/Domain) and `DXOP_LOAD_INPUT` (Fragment) to access the exact flat array element via `OpAccessChain`.

3. **Deterministic 1,000-Case Real-DXIL Mutation Fuzzer:** Added `real_dxil_1000_case_mutation_fuzz_no_panics` in `crates/al-shader/tests/entry769_dxc_vrs_mesh_rayquery_double_fuzz.rs` mutating all 9 real DXC `.dxil` binaries across 10 mutation strategies (single-bit flips, multi-bit bitcode corruption, arbitrary stream truncation, DXIL program header corruption, DXBC container/chunk table corruption, zero-filled and `0xFF`-filled bitcode slices for VBR/ID stress, spliced bitcode blocks, signature/PSV0 chunk corruption, and trailing garbage). All 1,000 cases ran through `parse_dxbc_container`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv` with zero panics (`parsed_ok=738`, `lowered_ok=293`, `opt_ok=293`).

## New Real DXC Fixtures & Integration Tests

Added 9 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry769/` and deterministic structural + Khronos `spirv-val` + 1,000-case fuzz tests in `crates/al-shader/tests/entry769_dxc_vrs_mesh_rayquery_double_fuzz.rs`:

- `vs_6_6_multiview_clip_cull.dxil`: Vertex shader (`vs_6_6`) emitting `SV_Position`, `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, `SV_ClipDistance0`, `SV_ClipDistance1`, and `SV_CullDistance0`.
- `ps_6_6_msaa_cov_depth_stencil.dxil`: Pixel shader (`ps_6_6`) reading `SV_SampleIndex`, `SV_Coverage` (in), `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, and `SV_ClipDistance0`, and writing `SV_Target0`, `SV_Coverage` (out), `SV_DepthLessEqual`, and `SV_StencilRef`.
- `ps_6_6_unbounded_checkaccess.dxil`: Pixel shader (`ps_6_6`) using unbounded descriptor-table arrays (`Texture2D<float4> gTextures[] : register(t0, space1)` and `SamplerState gSamplers[] : register(s0, space2)`) with `NonUniformResourceIndex` and `CheckAccessFullyMapped` across `Sample`, `SampleLevel`, `Load`, and `GatherRed`.
- `as_6_6_payload_array.dxil`: Amplification shader (`as_6_6`) building a structured `groupshared` payload with arrays (`meshletIndices[32]`, `shadingRates[32]`) using `WavePrefixCountBits` / `WaveActiveCountBits` and launching `DispatchMesh`.
- `ms_6_6_vrs_cull_prim.dxil`: Mesh shader (`ms_6_6`) consuming the amplification payload, calling `SetMeshOutputCounts`, and emitting per-primitive `SV_CullPrimitive`, `SV_ShadingRate`, `SV_PrimitiveID`, `SV_ViewportArrayIndex`, and `SV_RenderTargetArrayIndex`.
- `cs_6_6_rayquery_aabb.dxil`: Compute shader (`cs_6_6`) inline `RayQuery` handling both procedural AABB candidates (`CommitProceduralPrimitiveHit`) and non-opaque triangles (`CommitNonOpaqueTriangleHit`) with `CandidateObjectToWorld3x4`, `CommittedWorldToObject3x4`, and ray flags.
- `ps_6_6_rayquery_aabb.dxil`: Pixel shader (`ps_6_6`) inline `RayQuery` with `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`, procedural AABB `CommitProceduralPrimitiveHit`, `CandidateObjectToWorld3x4`, and `CommittedWorldToObject3x4`.
- `cs_6_6_double_wave_product.dxil`: Compute shader (`cs_6_6`) exercising FP64 (`double`, `double2`, `fma`, `asuint`, `asdouble`) alongside `WaveActiveProduct`, `WavePrefixProduct`, and `WaveActiveAllEqual` across float and uint values.
- `ps_6_7_vrs_checkaccess.dxil`: SM6.7 pixel shader (`ps_6_7`) combining fragment `SV_ShadingRate` input, unbounded `Texture2D<float>[]` array with `NonUniformResourceIndex`, and `CheckAccessFullyMapped` on `SampleCmpLevel` and `GatherCmp`.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 18 SPIR-V modules (9 raw + 9 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry769_dxc_vrs_mesh_rayquery_double_fuzz -j 2 -- --nocapture`: PASS (10/10, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib dxil -j 2`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-769`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-769`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry769_dxc_vrs_mesh_rayquery_double_fuzz -j 2 -- --nocapture`: PASS (10/10).
  - `cargo test -p al-shader --lib dxil -j 2`: PASS.
