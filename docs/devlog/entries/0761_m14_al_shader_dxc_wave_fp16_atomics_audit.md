# Entry #761: M14 `al-shader` Real DXC SM6.5/SM6.6 Wave, Quad, FP16, 64-Bit Atomics & Packed-Dot Audit

**Date:** 2026-12-23
**Branch:** `entry761-m14-al-shader-dxc-wave-fp16-atomics-audit`
**Milestone:** M14 (real Microsoft DXC SM6.5/SM6.6 wave, quad, native 16-bit, 64-bit atomics, packed 8-bit dot products, barriers, derivatives, pull-model interpolation, and bit/math intrinsics audit verified against Khronos `spirv-val`)

## Summary

Authored and compiled 9 real HLSL SM6.5 and SM6.6 shaders (`cs_6_5`, `ps_6_5`, `cs_6_6`, and `ps_6_6`, including `-enable-16bit-types`) with official Microsoft `dxc.exe` (`1.10.2611.19`) covering high-impact modern DX12 shader features. Translated every real `.dxil` fixture through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted SPIR-V module, and validated all 18 SPIR-V modules (9 raw and 9 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

The audit exposed and fixed two real production bugs in the DXIL-to-SPIR-V translator:
1. **LLVM GEP type-ID `0` sentinel bug (`crates/al-shader/src/dxil.rs`):** In `FUNC_CODE_INST_GEP`, `walked_elem_ty` previously used `0` as a "missing type" sentinel (`if walked_elem_ty != 0`). Because LLVM bitcode type tables are 0-indexed, type ID `0` is a valid type (for example `i64` in `cs_6_6_atomics_64bit.dxil`). Whenever a GEP into a `groupshared` array resolved to type index `0`, the parser kept the outer array pointer type (`[4 x i64]*`) instead of `i64*`, causing `atomicrmw` and subsequent `i64` ops to emit invalid `OpUConvert %_arr_long_uint_4` and fail both `validate_spirv` and `spirv-val`. Switched `walked_elem_ty` to `Option<usize>` so type index `0` is handled accurately.
2. **Explicit fine and coarse screen-space derivatives (`crates/al-shader/src/dxil.rs`, `crates/al-shader/src/dxil_consts.rs`):** `DXOP_DERIV_FINE_X`, `DXOP_DERIV_FINE_Y`, `DXOP_DERIV_COARSE_X`, and `DXOP_DERIV_COARSE_Y` previously collapsed onto generic `OpDPdx` and `OpDPdy`, losing the HLSL `ddx_fine`/`ddy_fine`/`ddx_coarse`/`ddy_coarse` precision guarantees. Updated lowering to emit explicit `OpDPdxFine` (210), `OpDPdyFine` (211), `OpDPdxCoarse` (213), and `OpDPdyCoarse` (214) with `OpCapability DerivativeControl` (51), and updated the unit assertions in `crates/al-shader/src/dxil_tests.rs`.

## New Real DXC Fixtures & Integration Tests

Added 9 compact real Microsoft `dxc.exe` binary `.dxil` fixtures (4.3 to 6.9 KiB each) under `crates/al-shader/tests/fixtures/entry761/` and deterministic structural plus `spirv-val` integration tests in `crates/al-shader/tests/entry761_dxc_wave_fp16_atomics_audit.rs`:

- `cs_6_5_wave_ops.dxil`: `WaveGetLaneCount`, `WaveGetLaneIndex`, `WaveIsFirstLane`, `WaveActiveAnyTrue`, `WaveActiveAllTrue`, `WaveActiveAllEqual`, `WaveActiveBallot`, `WaveActiveCountBits`, `WavePrefixCountBits`, `WaveActiveSum`/`Product`/`Min`/`Max` (float/int/uint), `WaveActiveBitAnd`/`Or`/`Xor`, `WavePrefixSum`/`Product`, `WaveReadLaneAt`, `WaveReadLaneFirst`, `WaveMatch`, and `WaveMultiPrefix*` (`Sum`, `Product`, `BitAnd`, `BitOr`, `BitXor`, `CountBits`).
- `ps_6_5_quad_ops.dxil`: `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`, and `QuadReadLaneAt` (constant lanes 0..3 and dynamic lane index) across `float4` and `uint`.
- `cs_6_6_fp16_native16.dxil`: compiled with `-enable-16bit-types` covering `float16_t`, `int16_t`, `uint16_t`, and `min16float` arithmetic, `cbuffer` 16-bit loads, `StructuredBuffer`/`RWStructuredBuffer` 16-bit structs, `ByteAddressBuffer`/`RWByteAddressBuffer` templated 16-bit loads and stores, and 16-bit/32-bit conversions.
- `cs_6_6_atomics_64bit.dxil`: 64-bit `InterlockedAdd`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exchange`/`CompareExchange`/`CompareStore` across `RWByteAddressBuffer` (`*64` intrinsics), `RWStructuredBuffer<uint64_t>`, `RWStructuredBuffer<int64_t>`, and `groupshared uint64_t`/`int64_t` arrays.
- `cs_6_6_packed_dot8.dxil`: SM6.6 `dot4add_u8packed`, `dot4add_i8packed`, `unpack_u8u32`, `unpack_s8s32`, `pack_u8`, `pack_s8`, `pack_clamp_u8`, and `pack_clamp_s8`.
- `cs_6_6_barriers_groupshared_atomics.dxil`: `GroupMemoryBarrier`, `GroupMemoryBarrierWithGroupSync`, `DeviceMemoryBarrier`, `DeviceMemoryBarrierWithGroupSync`, `AllMemoryBarrier`, `AllMemoryBarrierWithGroupSync`, plus 32-bit signed/unsigned `groupshared` and `RWByteAddressBuffer` atomics.
- `ps_6_6_derivs_pull_interp.dxil`: `ddx_fine`, `ddy_fine`, `ddx_coarse`, `ddy_coarse`, `fwidth`, `EvaluateAttributeCentroid`, `EvaluateAttributeAtSample` (constant and `SV_SampleIndex`), `EvaluateAttributeSnapped`, and `IsHelperLane`.
- `cs_6_6_bitops_math_intrinsics.dxil`: `firstbithigh` (unsigned and signed), `firstbitlow`, `countbits`, `reversebits`, `mad` (float/uint/int), `fma` (double), `isinf`, `isnan`, `isfinite`, `frexp`, `ldexp`, `f32tof16`, `f16tof32`, `sincos`, `rcp`, and `rsqrt`.
- `cs_6_6_fp16_i64_wave_and_tex64_atomics.dxil`: compiled with `-enable-16bit-types` covering native `float16_t` and `uint64_t` wave reductions/scans, SM6.6 `unpack_s8s16`/`unpack_u8u16`, and Nanite-style 64-bit `RWTexture2D<uint64_t>` image atomics (`SPV_EXT_shader_image_int64` + `OpImageTexelPointer`).

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 18 SPIR-V modules (9 raw + 9 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry761_dxc_wave_fp16_atomics_audit -j 2 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-shader --lib dxil -j 2`: PASS.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-761`: PASS.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-761`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry761_dxc_wave_fp16_atomics_audit -j 2 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-shader --lib dxil -j 2`: PASS.
