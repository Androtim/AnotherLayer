# Entry #838: M14 `al-shader` Real Microsoft DXC SM6.6 Audit (4-Cascade Instanced GS CSM, Bindless G-Buffer + Conservative Depth/Coverage, Wave Radix Histogram, 64-Bit/16-Bit Atomics, 3D Sparse Clipmap, AS+MS VRS/CullPrimitive/RTArrayIndex, DXR 1.1 Callable + Inline RayQuery in ClosestHit, `spv_opt` Determinism Fix & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry838-m14-al-shader-dxc-csm4-vrs-mesh-rq-in-chit-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 AAA fixtures, deterministic LCD hoisting fix in `spv_opt`, Khronos `spirv-val` + internal validation pre-opt and post-opt, `LocalShaderCache` determinism, and a 1,000-case deterministic fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry838/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.5 KB to 7.2 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`, plus `-enable-16bit-types` for the packed 16-bit shader):
     - `cs_6_6_wave_radix_histogram.dxil`: Wave-cooperative radix histogram and prefix-sum using `WavePrefixSum`, `WaveActiveBallot`, `WaveActiveBitOr`, `WaveActiveCountBits`, `WaveIsFirstLane`, `groupshared` bucket reduction, `InterlockedAdd`, and `GroupMemoryBarrierWithGroupSync`.
     - `ps_6_6_bindless_gbuffer_depth_cov.dxil`: Bindless multi-material G-buffer using `ResourceDescriptorHeap`, `SamplerDescriptorHeap`, `NonUniformResourceIndex`, `SampleGrad`, `SampleBias`, `SV_Coverage` (in/out), `SV_DepthLessEqual`, and 2 MRT outputs.
     - `vs_6_6_csm4_instanced.dxil`, `gs_6_6_csm4_instanced.dxil`, and `ps_6_6_csm4_alpha_cutout.dxil`: Full 4-cascade CSM pipeline with `[instance(4)]`, `SV_GSInstanceID`, `SV_RenderTargetArrayIndex`, `SV_ClipDistance0` (4 clip planes), two-strip `RestartStrip()` emission, and an alpha-cutout `discard` pixel shader.
     - `cs_6_6_atomics64_packed16.dxil`: `RWByteAddressBuffer` and `RWStructuredBuffer` 64-bit integer atomics (`InterlockedAdd64`, signed and unsigned `InterlockedMin64`/`InterlockedMax64`, `InterlockedCompareExchange64`, `InterlockedExchange64`, `InterlockedOr64`) paired with packed `float16_t`/`uint16_t` struct `Load<T>`/`Store<T>`.
     - `cs_6_6_sparse_vol3d_clipmap.dxil`: 3D sparse volumetric clipmap using `Texture3D.SampleLevel` with `CheckAccessFullyMapped` residency status (`OpImageSparseSampleExplicitLod` + `OpImageSparseTexelsResident`), `GetDimensions`, and `RWTexture3D` slice writes.
     - `as_6_6_lod_meshlet_cull.dxil` and `ms_6_6_lod_vrs_cull_rtai.dxil`: Dynamic LOD meshlet culling Amplification -> Mesh shader pair with `WavePrefixCountBits`, `WaveActiveCountBits`, `DispatchMesh`, `SetMeshOutputCounts`, per-primitive `SV_ShadingRate` (`PrimitiveShadingRateKHR`), `SV_CullPrimitive`, and `SV_RenderTargetArrayIndex`.
     - `lib_6_6_dxr_callable_rq_in_chit.dxil`: DXR 1.1 library exporting `RayGen` (`TraceRay`), `ProceduralSphereIS` (procedural AABB `Intersection` + `ReportHit`), `MaterialCallable` (`Callable` shader), `ClosestHit` (`CallShader` + inline `RayQuery` shadow ray with `CommitNonOpaqueTriangleHit`, `CommitProceduralPrimitiveHit`, `Abort`, `CommittedRayT`, and `CommittedInstanceID`), and `Miss`.

2. **Real `spv_opt` Determinism Bug Fixed (`crates/al-shader/src/spv_opt.rs`):**
   - `cs_6_6_wave_radix_histogram.dxil` exposed nondeterministic SPIR-V emission in `hoist_invariant_ops_to_lcd`.
   - Root cause: hoisted candidate groups were collected in a `HashMap<HoistKey, Vec<(usize, usize, u32)>>` and sorted only by opcode rank (`0..=3`), leaving ties within the same opcode category (such as two hoisted `groupshared` `OpAccessChain` instructions) in randomized `HashMap` iteration order across runs.
   - Fix: switched `groups` to a `BTreeMap` and added full deterministic tie-breaking by `(op_rank, first_occ_block, first_occ_inst, op, ty, args)` so hoisted instructions always emit in identical program order.

3. **Determinism, Cache Round-Trip & 1,000-Case Fuzzer (`crates/al-shader/tests/entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz.rs`):**
   - Verified bit-identical deterministic SPIR-V emission (including 4x repeat lowering and Wave64 validation on `cs_6_6_wave_radix_histogram`), `spv_opt` fixed-point idempotence, `LocalShaderCache` miss-to-hit determinism with Wave32/Wave64 key separation, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` on all 14 SPIR-V modules (9 standalone + 5 DXR library exports), pre-opt and post-opt.
   - Added `entry838_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 10 fixtures and 250 direct SPIR-V mutations across all 14 lowered modules through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 14 DXIL-lowered SPIR-V modules (9 standalone fixtures + 5 `lib_6_6` DXR exports, pre-opt and post-opt) plus Wave64 `cs_6_6_wave_radix_histogram`.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz -j 4 -- --nocapture`: PASS (9/9 + 6/6 + 10/10 + 12/12).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry838_dxc_csm4_vrs_mesh_rq_in_chit_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-838`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-838`: PASS.
