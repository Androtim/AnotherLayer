# Entry #808: M14 `al-shader` Real DXC SM6.6 NonUniformResourceIndex Arrays, Image Atomics, IsHelperLane/Quad/Discard, SV_ViewID Multiview + Interpolation Modifiers, 3D Groupshared Stencil, Multi-TLAS RayQuery & 1,000-Case SPIR-V/`spv_opt` Fuzzer

**Date:** 2026-12-24
**Branch:** `entry808-m14-al-shader-dxc-nonuniform-img-atomics-multiview-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shader audit covering dynamic `NonUniformResourceIndex` arrays across `ConstantBuffer[]`, `StructuredBuffer[]`, `RWStructuredBuffer[]`, `ByteAddressBuffer[]`, `RWByteAddressBuffer[]`, `Texture2D[]`, `RWTexture2D[]`, and `SamplerState[]` in `cs_6_6` & `ps_6_6`; all 8 image atomic ops across `RWTexture2D<uint>`, `RWTexture2D<int>`, `RWTexture3D<uint>`, and `RWTexture2DArray<uint>` in `cs_6_6` & `ps_6_6`; `IsHelperLane()`, `ddx`/`ddy`/`fwidth`, `QuadReadAcrossX`/`Y`/`Diagonal`, and conditional `discard` with live quad values in `ps_6_6`; multiview VR/stereo `vs_6_6` + `ps_6_6` pair with `SV_VertexID`, `SV_InstanceID`, `SV_ViewID`, and full interpolation modifiers; 3D `[numthreads(4,4,4)]` compute threadgroup stencil & tiled transpose with 3D `groupshared` arrays; multi-TLAS RayQuery 1.1 with ray masks, `CommittedStatus`, `CandidateType`, and `Abort` inside nested control flow in `cs_6_6` & `ps_6_6`; and a 1,000-case deterministic SPIR-V/`spv_opt`/DXIL fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 10-Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (4.7 to 7.6 KiB each) under `crates/al-shader/tests/fixtures/entry808/`. Lowered all 10 modules through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 20 SPIR-V binaries (10 unoptimized + 10 optimized) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Fixed Spurious `FragmentShaderPixelInterlockEXT` Emission on Non-ROV Pixel Shaders (`crates/al-shader/src/dxil_interface.rs`):** Auditing `ps_6_6_helper_quad_discard.dxil` and `ps_6_6_nonuniform_arrays.dxil` caught a wrong bitmask check in `uses_rov_interlock`:
   - `dxil_interface.rs` checked `(self.module.shader_flags & 0x10) != 0` to detect Raster Ordered Views (ROVs).
   - In DXIL `kDxilShaderFlagsTag`, bit 4 (`0x10`) is `EnableRawAndStructuredBuffers`, whereas Raster Ordered UAVs (ROVs) is bit 18 (`0x4_0000`).
   - As a result, every pixel shader using any `StructuredBuffer`, `RWStructuredBuffer`, `ByteAddressBuffer`, or `RWByteAddressBuffer` was emitting `OpCapability FragmentShaderPixelInterlockEXT`, `OpExtension "SPV_EXT_fragment_shader_interlock"`, `OpExecutionMode PixelInterlockOrderedEXT`, and `OpBeginInvocationInterlockEXT` / `OpEndInvocationInterlockEXT`, which serialized overlapping fragments and required the interlock extension even on ordinary pixel shaders.
   - Updated the bitmask check to `0x4_0000` (verified directly against DXC output for `RasterizerOrderedTexture2D` and existing `entry792` ROV tests).

3. **Fixed Dynamic `SamplerState[]` Descriptor Array Lowering (`crates/al-shader/src/dxil.rs`, `dxil_bindings.rs`, `dxil_interface.rs`):** Auditing `cs_6_6_nonuniform_arrays.dxil` and `ps_6_6_nonuniform_arrays.dxil` revealed that `SamplerState g_samp[4]` indexed with `NonUniformResourceIndex(i)` was missing from descriptor-array lowering and silently collapsed to a single scalar `OpVariable` of `OpTypeSampler` (ignoring the dynamic index):
   - Added `DxilLoweredVal::SamplerArrayHandle` in `dxil.rs`, classified dynamic/non-uniform `DxilResClass::Sampler` ranges in `decode_register_handle_and_resource` (`dxil_bindings.rs`), and tracked `samp_array_slots` / `samp_array_non_uniform` / `plan.samp_array`.
   - Emitted `OpTypeRuntimeArray` of `OpTypeSampler` descriptor array variables in `dxil_interface.rs` with `SPV_EXT_descriptor_indexing`, `RuntimeDescriptorArray`, `SampledImageArrayDynamicIndexing`, and `SampledImageArrayNonUniformIndexing` capabilities.
   - Lowered `SamplerArrayHandle` in `load_sampler_handle` (`dxil.rs`) using `resolve_array_rel_idx`, `OpAccessChain`, `OpLoad`, and `OpDecorate ... NonUniform` on both the pointer and loaded sampler.

4. **Verified Image Atomics, HelperLane/Quad/Discard, Multiview + Interpolation Modifiers, 3D Groupshared Stencil, and Multi-TLAS RayQuery:**
   - Confirmed `cs_6_6_image_atomics.dxil` and `ps_6_6_image_atomics.dxil` lower all 8 atomic operations (`OpAtomicIAdd`, `OpAtomicUMin`, `OpAtomicUMax`, `OpAtomicSMin`, `OpAtomicSMax`, `OpAtomicAnd`, `OpAtomicOr`, `OpAtomicXor`, `OpAtomicExchange`, `OpAtomicCompareExchange`) via `OpImageTexelPointer` across `RWTexture2D<uint>`, `RWTexture2D<int>`, `RWTexture3D<uint>`, and `RWTexture2DArray<uint>`.
   - Confirmed `ps_6_6_helper_quad_discard.dxil` lowers `IsHelperLane()` (`OpIsHelperInvocationEXT`), coarse derivatives (`OpDPdxCoarse`/`OpDPdyCoarse`), `QuadReadAcrossX`/`Y`/`Diagonal` (`OpGroupNonUniformQuadSwap`), and conditional `discard` (`OpDemoteToHelperInvocation`) with live quad values preserved after demote and without spurious pixel interlock.
   - Confirmed `vs_6_6_multiview_interp.dxil` and `ps_6_6_multiview_interp.dxil` lower `MultiView`, `ViewIndex`, `VertexIndex`, `InstanceIndex`, `SampleRateShading`, and all interpolation decorations (`Flat`, `NoPerspective`, `Centroid`, `Sample`).
   - Confirmed `cs_6_6_3d_stencil_transpose.dxil` lowers `LocalSize 4 4 4`, `WorkgroupId`, `LocalInvocationId`, `GlobalInvocationId`, `LocalInvocationIndex`, 3D `groupshared` float/uint arrays, and `OpControlBarrier`.
   - Confirmed `cs_6_6_multi_tlas_rayquery.dxil` and `ps_6_6_multi_tlas_rayquery.dxil` lower dual `OpTypeAccelerationStructureKHR` variables, `RayQueryKHR`, multiple `OpRayQueryInitializeKHR` / `OpRayQueryProceedKHR` loops with distinct ray masks, `OpRayQueryGetIntersectionTypeKHR`, `OpRayQueryConfirmIntersectionKHR`, `OpRayQueryGenerateIntersectionKHR`, and nested `OpRayQueryTerminateKHR` (`Abort`).

5. **Deterministic 1,000-Case SPIR-V / `spv_opt` / DXIL Fuzzer:** Added `entry808_fuzz_1000_spirv_spvopt_and_dxil_pipeline` in `crates/al-shader/tests/entry808_dxc_nonuniform_img_atomics_multiview_fuzz.rs`, running 500 cases mutating valid real DXC SPIR-V binaries through `validate_spirv` and `optimize_spirv_with_stats` plus 500 cases mutating real DXC SM6.6 `.dxil` binaries through `parse_dxbc_container` -> `extract_dxil_spirv_bindings_and_wg` -> `lower_dxbc_to_spirv` -> `optimize_spirv_with_stats` -> `validate_spirv` with zero panics and bounded memory (`ok_spv_val=115`, `ok_spv_opt=500`, `ok_dxil_lower=199`, `ok_dxil_opt=199`, stages `Compute`, `Fragment`, `Vertex`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry808/` and 7 integration + fuzz tests in `crates/al-shader/tests/entry808_dxc_nonuniform_img_atomics_multiview_fuzz.rs`:

- `cs_6_6_nonuniform_arrays.dxil` (`cs_6_6`), `ps_6_6_nonuniform_arrays.dxil` (`ps_6_6`): dynamic `NonUniformResourceIndex` arrays across `ConstantBuffer[]`, `StructuredBuffer[]`, `RWStructuredBuffer[]`, `ByteAddressBuffer[]`, `RWByteAddressBuffer[]`, `Texture2D[]`, `RWTexture2D[]`, and `SamplerState[]`.
- `cs_6_6_image_atomics.dxil` (`cs_6_6`), `ps_6_6_image_atomics.dxil` (`ps_6_6`): `InterlockedAdd`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exchange`/`CompareExchange` on `RWTexture2D<uint>`, `RWTexture2D<int>`, `RWTexture3D<uint>`, and `RWTexture2DArray<uint>`.
- `ps_6_6_helper_quad_discard.dxil` (`ps_6_6`): `IsHelperLane()`, `ddx`/`ddy`/`fwidth`, `QuadReadAcrossX`/`Y`/`Diagonal`, and conditional `discard` with live quad values.
- `vs_6_6_multiview_interp.dxil` (`vs_6_6`), `ps_6_6_multiview_interp.dxil` (`ps_6_6`): multiview VR/stereo pair with `SV_VertexID`, `SV_InstanceID`, `SV_ViewID`, `nointerpolation`, `noperspective`, `centroid`, `sample`, and `linear centroid`.
- `cs_6_6_3d_stencil_transpose.dxil` (`cs_6_6`): `[numthreads(4,4,4)]` 3D compute threadgroup stencil & tiled transpose with `SV_GroupID`, `SV_GroupThreadID`, `SV_DispatchThreadID`, `SV_GroupIndex`, 3D `groupshared` float/uint arrays, and `GroupMemoryBarrierWithGroupSync`.
- `cs_6_6_multi_tlas_rayquery.dxil` (`cs_6_6`), `ps_6_6_multi_tlas_rayquery.dxil` (`ps_6_6`): dual-TLAS RayQuery 1.1 with distinct ray masks, `CommittedStatus`, `CandidateType`, and `Abort` inside nested control flow.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 20 SPIR-V modules (10 raw + 10 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry808_dxc_nonuniform_img_atomics_multiview_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry808_dxc_nonuniform_img_atomics_multiview_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry804_dxc_texelbuf_gather_math_tess_fuzz -j 2 -- --nocapture`: PASS (7/7 + 10/10 + 7/7, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --test entry792_dxc_rov_sparse_counter_rq_fuzz -j 2 -- --nocapture`: PASS (6/6, confirming real ROV pixel interlock remains intact).
  - `cargo test -p al-shader --lib -j 2`: PASS (294/294).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry808_dxc_nonuniform_img_atomics_multiview_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry808_dxc_nonuniform_img_atomics_multiview_fuzz -j 2 -- --nocapture`: PASS (7/7).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-808`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-808`: PASS.
