# Entry #866: M14 `al-shader` DXC SM6.6 Conformance Audit (Bindless `ResourceDescriptorHeap`/`SamplerDescriptorHeap` with `NonUniformResourceIndex`, 16-bit FP16/Int16 Math & Structured Buffers, Quad Intrinsics & Wave Bitops, `SampleCmpLevelZero`/`GatherCmp`/`TextureCubeArray`, 64-bit Atomics & Unaligned `RWByteAddressBuffer`, 4-MRT `SV_Coverage` In/Out + `discard` + `SV_IsFrontFace` & 1,000-Case Fuzzer)

**Date:** 2027-01-01
**Branch:** `entry866-m14-al-shader-dxc-sm66-bindless-fp16-quad-atomics-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer)

## Summary

1. **12 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry866/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (4.3 KB to 6.5 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`):
     - `cs_6_6_bindless_nonuniform_rwtex_sampler.dxil` and `ps_6_6_bindless_nonuniform_cubemap_mrt.dxil`: SM6.6 dynamic resources (`ResourceDescriptorHeap[NonUniformResourceIndex(i)]` and `SamplerDescriptorHeap[NonUniformResourceIndex(j)]`) across compute and pixel shaders covering `Texture2D`, `TextureCube`, `StructuredBuffer`, `ByteAddressBuffer`, `ConstantBuffer<MatData>`, `RWTexture2D`, `SamplerState`, and `SamplerComparisonState` (`RuntimeDescriptorArray`, `ShaderNonUniform`, `NonUniform`, `OpImageSampleExplicitLod`, `OpImageSampleImplicitLod`, `OpImageSampleDrefExplicitLod`, `OpGroupNonUniformFAdd`).
     - `cs_6_6_fp16_int16_structbuf_arith_casts.dxil` and `ps_6_6_fp16_int16_shading_casts.dxil`: Native 16-bit types compiled with `-enable-16bit-types` (`float16_t4`, `uint16_t2`, `int16_t2`) covering `StructuredBuffer` / `RWStructuredBuffer` / `RWByteAddressBuffer` loads and stores, `groupshared float16_t4` / `uint16_t`, FP16 `QuadReadAcrossX` and `WaveActiveSum`, `f32tof16`/`f16tof32`, and explicit 16-bit to 32-bit casts (`Float16`, `Int16`, `OpTypeFloat 16`, `OpTypeInt 16`, `OpGroupNonUniformQuadSwap`, `OpGroupNonUniformFAdd`).
     - `ps_6_6_quad_read_lane_across_wave_bits.dxil`, `cs_6_6_quad_wave32_prefix_bitops.dxil`, and `cs_6_6_quad_wave64_prefix_bitops.dxil`: Quad wave intrinsics (`QuadReadLaneAt`, `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal` across `float4`, `uint`, and `uint64_t`) combined with `WaveActiveBitAnd`, `WaveActiveBitOr`, `WaveActiveBitXor`, and `WavePrefixCountBits` (`GroupNonUniformQuad`, `OpGroupNonUniformQuadBroadcast`, `OpGroupNonUniformQuadSwap`, `OpGroupNonUniformBitwiseAnd`/`Or`/`Xor`, `OpGroupNonUniformBallotBitCount`), plus `[WaveSize(32)]` vs `[WaveSize(64)]` reflection, `LocalShaderCache` key separation, and RDNA2/RDNA4 IR `lower_wave64_to_wave32` audit.
     - `ps_6_6_shadow_samplecmp_gathercmp_2darray.dxil` and `ps_6_6_shadow_cubearray_samplecmp_gather.dxil`: Shadow-map and depth comparisons exercising `SampleCmpLevelZero` (with integer offsets), `SampleCmp`, `GatherCmpRed` (single-offset and 4-offset), `GatherCmp` on `Texture2D`, `Texture2DArray`, and `TextureCubeArray`, plus `TextureCubeArray` `Sample` / `SampleLevel` (`SampledCubeArray`, `OpImageSampleDrefExplicitLod`, `OpImageSampleDrefImplicitLod`, `OpImageDrefGather`).
     - `cs_6_6_atomic64_cas_rw_bab_unaligned.dxil` and `cs_6_6_atomic32_64_compare_exchange_store.dxil`: 64-bit integer atomics (`InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, `InterlockedAnd`, `InterlockedOr`, `InterlockedXor`, `InterlockedExchange`, `InterlockedCompareExchange`, `InterlockedCompareStore`) across `RWStructuredBuffer<uint64_t>`, `RWStructuredBuffer<int64_t>`, `RWTexture2D<uint64_t>` (`Int64ImageEXT`, `OpImageTexelPointer`), `RWByteAddressBuffer` (`InterlockedCompareExchange64`/`InterlockedCompareStore64`), and `groupshared uint64_t`, alongside 32-bit CAS/CS and `RWByteAddressBuffer` unaligned byte-offset `Load<uint16_t>` / `Load<uint64_t>` / `Load2` / `Load3` / `Store<uint16_t>` / `Store<uint64_t>` / `Store3`.
     - `ps_6_6_mrt4_coverage_inout_discard_frontface.dxil`: 4-MRT pixel shader with mixed output types (`float4`, `uint4`, `int4`, `float4`), `SV_Coverage` input and output (`SampleMask` in both `Input` and `Output` storage classes), `SV_IsFrontFace` (`FrontFacing`), and conditional `clip` / `discard` (`OpKill` / `OpDemoteToHelperInvocation`).

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Wave Audit & 1,000-Case Fuzzer (`crates/al-shader/tests/entry866_dxc_sm66_bindless_fp16_quad_atomics_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip determinism, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` on all 12 fixtures (pre-opt and post-opt) plus RDNA2/RDNA4 IR `lower_wave64_to_wave32` + `structurize_cfg` + `emit_spirv`.
   - Added `entry866_fuzz_1000_dxil_spv_opt_validator` executing 750 deterministic DXIL mutations across all 12 fixtures and 250 direct SPIR-V mutations across all 12 lowered modules through `parse_dxbc_container`, PSV0, reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics in ~3.1s (`dxbc_ok=549, lower_ok=428, opt_ok=428, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 DXIL-lowered SPIR-V modules (pre-opt and post-opt, 24 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `rustfmt --edition 2021 --check crates\al-shader\tests\entry866_dxc_sm66_bindless_fp16_quad_atomics_fuzz.rs`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry866_dxc_sm66_bindless_fp16_quad_atomics_fuzz -j 3`: PASS (7/7 in 3.11s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry866_dxc_sm66_bindless_fp16_quad_atomics_fuzz -j 3`: PASS (7/7 in 3.08s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-866`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-866`: PASS.
