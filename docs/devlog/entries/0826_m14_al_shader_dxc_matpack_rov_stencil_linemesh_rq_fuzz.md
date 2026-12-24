# Entry #826: M14 `al-shader` Real Microsoft DXC SM6.6/SM6.7 Audit (Non-Square Matrix Packing, ROV OIT Linked-List, `SV_StencilRef` + `SV_ViewID`, `TextureCubeArray` Gather/SampleCmpLevel, Line-Topology Mesh + Amplification, Procedural + Non-Opaque `RayQuery`, Cache Determinism & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry826-m14-al-shader-dxc-matpack-rov-stencil-linemesh-rq-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6/SM6.7 fixtures covering `row_major` vs `column_major` non-square matrices in `cbuffer` with `packoffset` and `ConstantBuffer<T>` dynamic struct-array indexing, `RasterizerOrderedTexture2D`/`RasterizerOrderedStructuredBuffer`/`RasterizerOrderedByteAddressBuffer` OIT linked-list append with atomics and `SPV_EXT_fragment_shader_interlock`, 32-bit and 16-bit integer wave reductions and dynamic `WaveReadLaneAt`, `SV_ViewID` + `SV_RenderTargetArrayIndex` + `SV_ViewportArrayIndex` + `SV_Depth` + `SV_StencilRef`, SM6.7 `TextureCube`/`TextureCubeArray` `GatherRed`/`Green`/`Blue`/`Alpha` + `SampleLevel` + `SampleCmpLevel` + `SampleGrad` + `GetDimensions`, `as_6_6` + `ms_6_6` line-topology mesh shader, compute and pixel `RayQuery` with procedural AABB and non-opaque triangle hits, `LocalShaderCache` and repeated-emission bit-identical determinism, plus a 1,000-case deterministic DXIL/SPIR-V/`spv_opt`/validator fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6/SM6.7 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry826/*.dxil`):**
   - Compiled 10 compact HLSL shaders (2.3 KB to 3.9 KB each) with official Microsoft `dxc.exe` (`-O3 -Qstrip_debug -Qstrip_reflect`):
     - `cs_6_6_matpack_cbuffer.dxil`: `row_major float3x4`, `column_major float4x3`, `row_major float2x3`, and `column_major float3x2` inside a `cbuffer` with `packoffset` paired with `ConstantBuffer<FrameData>` dynamic struct-array indexing.
     - `vs_6_6_viewid_multiview.dxil`: vertex shader using `SV_ViewID`, `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, and `ConstantBuffer<ViewMats>` non-square matrix arrays indexed by view ID.
     - `ps_6_6_stencil_depth_viewid.dxil`: pixel shader reading `SV_ViewID`, `SV_RenderTargetArrayIndex`, and `SV_ViewportArrayIndex` while exporting `SV_Target0`, `SV_Depth` (`DepthReplacing`), and `SV_StencilRef` (`SPV_EXT_shader_stencil_export`, `StencilExportEXT`, `StencilRefReplacingEXT`, `BuiltIn FragStencilRefEXT`).
     - `ps_6_6_rov_oit_linked_list.dxil`: OIT linked-list node append across `RasterizerOrderedTexture2D<uint>`, `RasterizerOrderedStructuredBuffer<OitNode>`, and `RasterizerOrderedByteAddressBuffer` using `InterlockedAdd` and `InterlockedExchange`, verified to emit `SPV_EXT_fragment_shader_interlock`, `FragmentShaderPixelInterlockEXT`, `PixelInterlockOrderedEXT`, and `OpBeginInvocationInterlockEXT`/`OpEndInvocationInterlockEXT`.
     - `cs_6_6_wave_int_reduce.dxil` (`-enable-16bit-types`): `WaveActiveBitAnd`/`Or`/`Xor`, `WaveActiveMin`/`Max` across `int32`, `uint32`, `int16_t`, and `uint16_t`, `WavePrefixSum`, and `WaveReadLaneAt` with a dynamic lane index.
     - `ps_6_7_cubearray_gather.dxil` (SM6.7): `TextureCube` and `TextureCubeArray` `GatherRed`/`Green`/`Blue`/`Alpha`, `SampleLevel`, SM6.7 `SampleCmpLevel`, `SampleGrad`, and `GetDimensions`.
     - `as_6_6_line_dispatch.dxil` and `ms_6_6_line_topology.dxil`: Amplification shader with dynamic `DispatchMesh` group counts feeding a `[outputtopology("line")]` Mesh shader emitting `OutputLinesEXT`, `OpSetMeshOutputsEXT`, and `BuiltIn PrimitiveLineIndicesEXT` (`uint2` primitive indices).
     - `cs_6_6_rayquery_proc_nonopaque.dxil` and `ps_6_6_rayquery_proc_nonopaque.dxil`: compute and pixel `RayQuery` shaders exercising `CommitProceduralPrimitiveHit` (`OpRayQueryGenerateIntersectionKHR`), `CommitNonOpaqueTriangleHit` (`OpRayQueryConfirmIntersectionKHR`), `CandidateTriangleBarycentrics` (`OpRayQueryGetIntersectionBarycentricsKHR`), and `CommittedObjectToWorld3x4` (`OpRayQueryGetIntersectionObjectToWorldKHR`).

2. **Determinism, Cache Round-Trip, External `spirv-val`, and 1,000-Case Fuzzer (`crates/al-shader/tests/entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz.rs`):**
   - Verified bit-identical deterministic SPIR-V emission across repeated `lower_dxbc_to_spirv` and `optimize_spirv_with_stats` runs for all 10 fixtures.
   - Added `entry826_shader_cache_determinism_all_fixtures` verifying `LocalShaderCache::load_or_compile_bytes` miss-to-hit round-trip determinism (`spirv_words`, `spirv_sha256_hex`, `key_hex`, and Wave32 vs Wave64 key separation) across all 10 fixtures.
   - All 20 generated SPIR-V modules (10 fixtures, pre-opt and post-opt) pass both internal `validate_spirv` and external Khronos `spirv-val --target-env vulkan1.3` with zero lowering, reflection, or optimizer failures.
   - Added `entry826_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 10 fixtures and 250 direct SPIR-V mutations through `parse_dxbc_container`, `extract_dxil_spirv_bindings_and_wg`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 20 generated SPIR-V modules (10 DXC SM6.6/SM6.7 fixtures, pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry823_dxc_cfg_bitfield_rootsig_tex1d_wave_fuzz -j 4 -- --nocapture`: PASS (10/10 + 6/6 + 10/10 + 10/10).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (10/10 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-826`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-826`: PASS.
