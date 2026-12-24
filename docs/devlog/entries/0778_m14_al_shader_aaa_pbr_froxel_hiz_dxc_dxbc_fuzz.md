# Entry #778: M14 `al-shader` Real AAA DXC SM6.6 PBR/Froxel/Hi-Z/Skinning Audit & 1,000-Case DXBC Fuzz

**Date:** 2026-12-24
**Branch:** `entry778-m14-al-shader-aaa-pbr-froxel-hiz-dxc-dxbc-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 AAA workload matrix covering deferred PBR GGX, dual-quaternion skeletal skinning, 4-cascade CSM PCF shadows, volumetric froxel fog, GPU particle simulation, Hi-Z depth pyramid downsampling, hybrid DXR inline RayQuery + bindless FP16 reflections, ACES tone-mapping + TAA neighborhood clamping, Khronos `spirv-val` audit, and 1,000-case DXBC SM5.1 binary container/chunk/bytecode mutation fuzzing)

## Summary

1. **Real Microsoft DXC SM6.6 AAA Workload Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 8 realistic AAA engine HLSL SM6.6 shaders (`cs_6_6` and `ps_6_6`) using official Microsoft `dxc.exe` (`v1.10.2611.19`) into compact binary `.dxil` fixtures (2.9 to 5.7 KiB each) under `crates/al-shader/tests/fixtures/entry778/`. Translated every fixture through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted SPIR-V module, and validated all 16 SPIR-V modules (8 raw + 8 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Real SPIR-V Optimizer Bug Fixed (`crates/al-shader/src/spv_opt.rs`):**
   - **Cross-block GVN/CSE of `OpSampledImage` (VUID-StandaloneSpirv-OpSampledImage-06671):** Running the 4-cascade CSM PCF shadow pixel shader (`ps_6_6_csm_pcf_shadow.dxil`) through Khronos `spirv-val` caught a real optimizer bug: `spv_opt`'s dominator-tree GVN/CSE pass (`is_pure_for_gvn` and `canonicalize_gvn_key`) treated `OP_SAMPLED_IMAGE` as globally deduplicable across basic blocks. When the shader sampled the same shadow map in two separate cascade branches, `spv_opt` reused the `OpSampledImage` result from the dominating block inside a child block, violating SPIR-V's rule that every `OpSampledImage` instruction must reside in the same basic block as all of its consumers. Excluded `OP_SAMPLED_IMAGE` from `is_pure_for_gvn` and `canonicalize_gvn_key` while keeping it side-effect-free for DCE, restoring full Khronos `spirv-val` compliance under both `vulkan1.3` and `spv1.6`.

3. **Deterministic 1,000-Case DXBC SM5.1 Binary Container & Bytecode Mutation Fuzzer:** Added `dxbc_sm51_1000_case_container_and_bytecode_fuzz_no_panics` in `crates/al-shader/tests/entry778_aaa_dxc_and_dxbc_fuzz.rs`, mutating 5 valid DXBC SM5.0/SM5.1 container seeds (vertex, pixel, compute, and synthetic SM5.1 resource-range/customdata containers) across 12 targeted strategies (DXBC header corruption, chunk offset table poisoning, FourCC/size mutation across `ISG1`/`OSG1`/`PCSG`/`RD11`/`RDAT`/`SHEX`/`SHDR`/`DXIL`, signature and `RDEF` table corruption, `SHEX` version/dword-count poisoning, SM5.1 instruction length/extended-opcode/customdata corruption, operand bit flips, arbitrary truncation, zero/`0xFF` bursts, chunk splicing, and random byte flips + trailing garbage). All 1,000 cases ran through `parse_dxbc_container`, `extract_dxbc_spirv_bindings`, `extract_dxbc_workgroup_size`, `parse_sm5_program`, `lower_dxbc_to_spirv`, `optimize_spirv_with_stats`, and `validate_spirv` with zero panics (`parsed_ok=413`, `sm5_ok=377`, `lowered_ok=322`, `opt_ok=322`).

## New Real DXC Fixtures & Integration Tests

Added 8 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry778/` and deterministic structural + Khronos `spirv-val` + 1,000-case DXBC fuzz tests in `crates/al-shader/tests/entry778_aaa_dxc_and_dxbc_fuzz.rs`:

- `cs_6_6_deferred_pbr_ggx.dxil`: Deferred PBR GGX metallic-roughness lighting compute shader (`cs_6_6`) with G-buffer `Texture2D` loads, inverse view-projection world-position reconstruction, Fresnel-Schlick, GGX NDF/Smith geometry, tile light loop over `StructuredBuffer<PointLight>`, and `RWTexture2D<float4>` HDR output.
- `cs_6_6_dual_quat_skinning.dxil`: GPU dual-quaternion skeletal skinning compute shader (`cs_6_6`) unpacking packed vertex/bone attributes from `ByteAddressBuffer`, hemisphere-aligning and blending `StructuredBuffer<DualQuat>` bone transforms, rotating position/normal/tangent, and writing raw `RWByteAddressBuffer` output via `Store3`/`Store4`.
- `ps_6_6_csm_pcf_shadow.dxil`: 4-cascade CSM PCF shadow pixel shader (`ps_6_6`) with `Texture2DArray<float>`, `SamplerComparisonState`, `ddx`/`ddy` receiver plane depth bias, unrolled 3x3 `SampleCmpLevelZero` PCF filtering, and smooth cascade blending.
- `cs_6_6_volumetric_froxel_fog.dxil`: Volumetric froxel fog accumulation compute shader (`cs_6_6`) raymarching `Texture3D<float4>` into `RWTexture3D<float4>` with Henyey-Greenstein phase evaluation and energy-conserving exponential transmittance integration.
- `cs_6_6_gpu_particle_sim.dxil`: GPU particle simulation compute shader (`cs_6_6`) consuming from `ConsumeStructuredBuffer<Particle>`, integrating gravity/drag/floor bounce, appending surviving particles to `AppendStructuredBuffer<Particle>`, and atomically incrementing indirect draw arguments via `RWByteAddressBuffer::InterlockedAdd`.
- `cs_6_6_hiz_pyramid_downsample.dxil`: Hi-Z depth pyramid downsample compute shader (`cs_6_6`) combining `groupshared` reductions, `GroupMemoryBarrierWithGroupSync`, `WaveActiveMin`/`WaveActiveMax`, and multi-mip `RWTexture2D<float2>` writes (mips 0 through 3).
- `cs_6_6_rayquery_bindless_refl.dxil`: Hybrid DXR inline `RayQuery` reflection compute shader (`cs_6_6`, compiled with `-enable-16bit-types`) combining `float16_t` math, inline `TraceRayInline`/`Proceed`/`CommittedRayT`/`CommittedTriangleBarycentrics`, and bindless `ResourceDescriptorHeap[NonUniformResourceIndex(...)]` + `SamplerDescriptorHeap` material fetches.
- `ps_6_6_aces_taa_clamp.dxil`: Post-process ACES filmic tone-mapping + TAA neighborhood clamping pixel shader (`ps_6_6`) combining `GatherRed`/`GatherGreen`/`GatherBlue` taps, 3x3 integer-offset `SampleLevel` neighborhood variance clamping in YCoCg space, motion-vector history reprojection, and ACES + gamma output.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 16 SPIR-V modules (8 raw + 8 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry778_aaa_dxc_and_dxbc_fuzz -j 2 -- --nocapture`: PASS (9/9, including 1,000/1,000 DXBC SM5.1 fuzz cases with 0 panics).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry761_dxc_wave_fp16_atomics_audit --test entry765_dxc_sm66_sm67_cfg_bindless_audit --test entry769_dxc_vrs_mesh_rayquery_double_fuzz -j 2`: PASS.
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-778`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-778`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry778_aaa_dxc_and_dxbc_fuzz -j 2 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry761_dxc_wave_fp16_atomics_audit --test entry765_dxc_sm66_sm67_cfg_bindless_audit --test entry769_dxc_vrs_mesh_rayquery_double_fuzz -j 2`: PASS.
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
