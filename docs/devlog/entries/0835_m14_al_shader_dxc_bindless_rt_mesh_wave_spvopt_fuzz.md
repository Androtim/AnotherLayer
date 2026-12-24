# Entry #835: M14 `al-shader` Real Microsoft DXC SM6.6 Audit (Dual-Quat Skinning, Deferred PBR 4-MRT, Tiled Light/Decal Cull, Froxel Fog, Hi-Z SSR Structured Loop Fix, AS+MS Meshlet Cull, DXR 1.1 Bindless Path-Tracer, 64-Bit Bitonic Sort, `spv_opt` Stress, RDNA2 ISA Audit & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry835-m14-al-shader-dxc-bindless-rt-mesh-wave-spvopt-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6 AAA fixtures, structured SPIR-V loop header CFG fix for exit-wrapped loops, direct `spv_opt` algebraic/DCE/CSE/mem2reg/CFG stress audit, RDNA2 ISA round-trip and malformed-word audit, cache/emission determinism checks, and a 1,000-case deterministic fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry835/*.dxil`):**
   - Compiled 10 compact HLSL SM6.6 shaders (2.8 KB to 6.1 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-Qstrip_debug -Qstrip_reflect`):
     - `cs_6_6_dual_quat_skinning.dxil` (`-O3`): Dual-quaternion 4-bone GPU skinning with antipodality sign handling and Gram-Schmidt tangent-frame orthonormalization reading `StructuredBuffer` bones and `ByteAddressBuffer` vertices, writing `RWByteAddressBuffer`.
     - `ps_6_6_deferred_pbr_gbuffer.dxil` (`-O3`): Full Deferred PBR G-Buffer with clearcoat, anisotropic GGX, triplanar normal mapping via `SampleGrad` + `ddx_fine`/`ddy_fine`, octahedral normal encoding, and 4-MRT packed outputs (`SV_Target0`..`SV_Target3`).
     - `cs_6_6_tiled_light_decal_cull.dxil` (`-O3`): Tiled light and decal culling compute shader using `WaveActiveMin`/`WaveActiveMax`, `groupshared` frustum AABB atomic min/max reduction (`InterlockedMin`/`InterlockedMax`), `InterlockedAdd` list compaction, and `GroupMemoryBarrierWithGroupSync`.
     - `cs_6_6_volumetric_froxel_fog.dxil` (`-O3`): Volumetric froxel fog raymarch and temporal reprojection using `Texture3D`, unbounded `Texture3D[]` indexed with `NonUniformResourceIndex`, `RWTexture3D`, `SampleLevel`, and Henyey-Greenstein phase scattering.
     - `ps_6_6_ssr_hiz_raymarch.dxil` (`-O3`): Screen-space reflections with hierarchical Hi-Z mip raymarching (`Texture2D.Load` across dynamic mip levels, `GetDimensions` per mip, nested early-exit loop, and `discard`).
     - `as_6_6_meshlet_cull.dxil` and `ms_6_6_meshlet_cull.dxil` (`-O3`): Frustum + normal-cone + Hi-Z meshlet culling Amplification -> Triangle Mesh shader pair using `WavePrefixCountBits`, `WaveActiveCountBits`, `groupshared` compacted payload, `DispatchMesh`, `SetMeshOutputCounts`, `SV_PrimitiveID`, and `SV_CullPrimitive`.
     - `lib_6_6_dxr_pathtracer.dxil` (`-O3`): DXR 1.1 path-tracer library exporting `RayGen`, `AnyHit` (alpha-cutout with `IgnoreHit`), `ClosestHit` (recursive shadow `TraceRay` plus `ResourceDescriptorHeap`/`SamplerDescriptorHeap` bindless texture lookup), `Miss` (procedural sky), and `ShadowMiss`.
     - `cs_6_6_bitonic_sort_u64.dxil` (`-O3`): GPU bitonic sort with `groupshared uint64_t` ping-pong arrays, 64-bit key/payload packing, and `GroupMemoryBarrierWithGroupSync`.
     - `cs_6_6_spvopt_algebra_dce_cse_cfg.dxil` (`-Od`): Unoptimized compute shader with matrix/quaternion math, algebraic identities, duplicate CSE expressions, dead branches, and loop invariants to exercise DXIL lowering and `spv_opt`.

2. **Real Structured SPIR-V Loop Header CFG Bug Fixed (`crates/al-shader/src/dxil_cfg.rs`):**
   - `ps_6_6_ssr_hiz_raymarch.dxil` exposed a real structured control-flow validation failure in `emit_loop_construct` (`spirv-val`: `Selection must be structured` on `OpBranchConditional` directly after `OpLoopMerge`).
   - Root cause: when a loop header had a conditional exit whose exit edge required a wrapper block (`exit_needs_wrap`, for exit phi stores or multi-exit dispatch), `emit_loop_construct` emitted `OpLoopMerge %merge %cont` followed directly by `OpBranchConditional %cond %exit_wrap %body`, where neither branch target was `%merge` or `%cont`. SPIR-V structured CFG requires a loop header ending in `OpBranchConditional` to branch directly to the loop merge or continue block.
   - Fix: when `exit_needs_wrap` is true, the loop header now branches unconditionally after `OpLoopMerge` into an inner dispatch block that emits `OpSelectionMerge %sel_merge None` and `OpBranchConditional`, with the exit arm storing exit phis / exit index and breaking cleanly to `%loop_merge_lbl`, and the body arm merging at `%sel_merge_lbl` before entering the loop body.

3. **Deep `spv_opt` Stress, RDNA2 ISA Audit, Determinism & 1,000-Case Fuzzer (`crates/al-shader/tests/entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz.rs`):**
   - Verified bit-identical deterministic SPIR-V emission (pre-opt and post-opt fixed-point idempotence), `LocalShaderCache` miss-to-hit round-trip determinism, Wave32 vs Wave64 key separation, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` across all 14 DXIL-lowered SPIR-V modules (9 standalone + 5 DXR library exports).
   - Added a direct raw unoptimized SPIR-V 1.5 compute shader stress test for `optimize_spirv_with_stats` verifying peephole folding, GVN/CSE, mem2reg, DCE, and constant-branch CFG simplification shrink the module (188 words -> 117 words, 15 -> 5 instructions) while passing `spirv-val` before and after optimization.
   - Added an RDNA2 ISA (`Rdna2Encoder`/`Rdna2Decoder`) deterministic round-trip and 256-case malformed word stream audit.
   - Added `entry835_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 10 fixtures and 250 direct SPIR-V mutations through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 14 DXIL-lowered SPIR-V modules (9 standalone fixtures + 5 `lib_6_6` DXR exports, pre-opt and post-opt) plus the direct raw `spv_opt` stress module (pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry832_dxc_noinline_unbounded_4mrt_vol3d_tess_fuzz -j 4 -- --nocapture`: PASS (12/12 + 6/6 + 10/10 + 9/9).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry835_dxc_bindless_rt_mesh_wave_spvopt_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-835`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-835`: PASS.
