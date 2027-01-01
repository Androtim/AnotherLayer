# Entry #881: M14 `al-shader` DXC SM6.6 Conformance Audit (Inline `RayQuery` Candidate+Committed Triangle/Procedural, Wave32 vs Wave64 Subgroup Portability, Typed UAV RMW + Format Packing, Root Signature 1.1 Static Samplers + Descriptor Ranges, 5-Stage Classic Pipeline & 1,000-Case 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `entry881-m14-al-shader-dxc-sm66-rayquery-typed-wave-portability-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, Root Signature 1.1 `RTS0` reflection, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **12 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry881/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (3.9 KB to 8.9 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`), distinct from Entries #846, #852, #860, #866, and #874:
     - `cs_6_6_rayquery_cand_commit_tri_proc.dxil` and `ps_6_6_rayquery_cand_commit_tri_proc.dxil`: Inline `RayQuery<RAY_FLAG_NONE>` in both `cs_6_6` and `ps_6_6` exercising `Proceed()` (`OpRayQueryProceedKHR`), `CandidateType()` and `CommittedStatus()` (`OpRayQueryGetIntersectionTypeKHR`), `CandidateTriangleBarycentrics()` (`OpRayQueryGetIntersectionBarycentricsKHR`), `CommitNonOpaqueTriangleHit()` (`OpRayQueryConfirmIntersectionKHR`), `CommitProceduralPrimitiveHit(t)` (`OpRayQueryGenerateIntersectionKHR`), `Abort()` (`OpRayQueryTerminateKHR`), `CommittedRayT()` (`OpRayQueryGetIntersectionTKHR`), `CommittedObjectToWorld3x4()` (`OpRayQueryGetIntersectionObjectToWorldKHR`), and `CommittedInstanceContributionToHitGroupIndex()` (`OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR`).
     - `cs_6_6_wave_portability_w32.dxil`, `cs_6_6_wave_portability_w64.dxil`, and `ps_6_6_wave_portability_subgroup.dxil`: Wave32 (`[WaveSize(32)]`) vs Wave64 (`[WaveSize(64)]`) subgroup portability across compute and pixel stages exercising `WaveGetLaneCount` (`SubgroupSize`), `WaveGetLaneIndex` (`SubgroupLocalInvocationId`), `WaveReadLaneFirst` (`OpGroupNonUniformBroadcastFirst`), `WaveReadLaneAt` (`OpGroupNonUniformShuffle`), `WaveActiveBallot` (`OpGroupNonUniformBallot`), `WaveActiveSum`/`Min`/`Max` (`OpGroupNonUniformFAdd`/`FMin`/`FMax`), and `WavePrefixSum` (`OpGroupNonUniformFAdd`/`IAdd`), including Wave64-on-Wave32 lowering, `LocalShaderCache` Wave32/Wave64 key separation, and RDNA2/RDNA4 IR `lower_wave64_to_wave32` audit.
     - `cs_6_6_typed_uav_rmw_f16_pack.dxil` and `ps_6_6_typed_uav_rmw_dp4a_pack.dxil`: Typed UAV read-modify-write across `RWBuffer<unorm float4>`, `RWTexture2D<snorm float4>`, and `RWTexture3D<uint4>` (`OpImageRead`/`OpImageWrite`) combined with `f32tof16`/`f16tof32` (`PackHalf2x16`/`UnpackHalf2x16`), SM6.6 `pack_s8`/`unpack_s8s32`, and DP4A `dot4add_i8packed`/`dot4add_u8packed` lowered portably for Vulkan 1.2 (`OpBitFieldSExtract`/`OpBitFieldUExtract`), plus embedded Root Signature 1.1 (`RTS0`) static samplers and multi-space descriptor ranges.
     - `vs_6_6_5stage_clip_cull.dxil`, `hs_6_6_5stage_tri_patch.dxil`, `ds_6_6_5stage_clip_cull.dxil`, `gs_6_6_5stage_primid_clip_cull.dxil`, and `ps_6_6_5stage_primid_rootsig11.dxil`: Complete 5-stage classic graphics pipeline (`vs_6_6`, `hs_6_6`, `ds_6_6`, `gs_6_6`, `ps_6_6`) exercising `SV_PrimitiveID` (`PrimitiveId`), `SV_ClipDistance` (`ClipDistance`), `SV_CullDistance` (`CullDistance`), triangle tessellation (`Tessellation`), geometry emission (`Geometry`, `OpEmitVertex`, `OpEndPrimitive`), and Root Signature 1.1 (`RTS0`) static anisotropic + comparison samplers with descriptor tables.

2. **Conformance, Optimizer Fixed-Point, Root Signature 1.1, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry881_dxc_sm66_rayquery_typed_wave_portability_fuzz.rs`):**
   - Verified deterministic PSV0, RTS0, and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` across all 12 fixtures (14 DXIL lowerings including Wave64-on-Wave32 and pixel Wave32/Wave64, pre-opt and post-opt, 28 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
   - Added `entry881_fuzz_1000_dxil_rts0_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL + RTS0 mutations across all 12 fixtures and 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics in ~3.0s (`dxbc_ok=493, rts0_ok=83, lower_ok=372, opt_ok=372, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 DXIL fixtures (including Wave64-on-Wave32 and pixel Wave32/Wave64 variants, pre-opt and post-opt, 28 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `rustfmt --edition 2021 --check crates\al-shader\tests\entry881_dxc_sm66_rayquery_typed_wave_portability_fuzz.rs`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry881_dxc_sm66_rayquery_typed_wave_portability_fuzz -j 3`: PASS (295 unit + 5 Entry #881 tests in 3.24s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry881_dxc_sm66_rayquery_typed_wave_portability_fuzz -j 3`: PASS (295 unit + 5 Entry #881 tests in 3.27s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-881`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-881`: PASS.
