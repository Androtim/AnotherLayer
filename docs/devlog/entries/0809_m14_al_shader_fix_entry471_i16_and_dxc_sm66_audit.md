# Entry #809: M14 `al-shader` Fix `entry471` Native 16-Bit Math CI Regression, Full Integration Sweep, 8 Real DXC SM6.6 Fixtures & 1,000-Case Width-Conversion Fuzzer

**Date:** 2026-12-24
**Branch:** `entry809-m14-al-shader-fix-entry471-i16-and-dxc-sm66-audit`
**Milestone:** M14 (CI fix for `entry471_dxil_sm66_f16_i16_math_and_buffer_loads` after Entry #801 native 16-bit integer lowering, full 97-suite / 871-test `al-shader` integration regression sweep, 8 new real Microsoft DXC SM6.6 fixtures covering 16-bit/64-bit casts, `min16*`, 16-bit & 64-bit wave ops, `globallycoherent` spinlock/ring-buffer barriers, and PBR IBL + shadow sampling, plus a 1,000-case width-conversion + `spv_opt` + validator fuzzer)

## Summary

1. **Root Cause & Resolution of `entry471` CI Failure (`entry471_dxil_sm66_f16_i16_math_and_buffer_loads`):**
   - **Root Cause:** In Entry #801 (`65a9847`), `crates/al-shader/src/dxil.rs` upgraded `DXOP_IMIN`, `DXOP_IMAX`, `DXOP_UMIN`, `DXOP_UMAX`, `DXOP_UDIV`, `DXOP_IMAD`, and `DXOP_UMAD` to emit native bit-width SPIR-V instructions (`i64`/`u64` for 64-bit, `i16`/`u16` for 16-bit, `i32`/`u32` for 32-bit) instead of unconditionally widening operands to 32-bit `i32`/`u32` and narrowing back.
   - Because `entry471_dxil_sm66_f16_i16_math_and_buffer_loads` was written when `dxil.rs` widened `i16` to `i32` for `DXOP_IMAX` via `OpSConvert`, it asserted `count_op(words, OP_S_CONVERT) >= 1`. With native 16-bit `GLSL.std.450` `SMax`/`UMax` and `OpIMul`/`OpIAdd` operating directly on `i16`/`u16`, no widen/narrow `OpSConvert` roundtrip is emitted.
   - **Verification & Fix:** Validated both unoptimized and `spv_opt`-optimized SPIR-V from `entry471_dxil_sm66_f16_i16_math_and_buffer_loads` (compute and pixel stages) against real Khronos `spirv-val.exe --target-env vulkan1.3` (`SPIRV-Tools v2026.2-dev`), confirming 100% SPIR-V spec compliance. Updated `crates/al-shader/tests/entry471_validator_composite_bitfield_dxil_f16_mat_fuzz.rs` to assert native 16-bit `SMax`, `UMax`, `OpIMul`, and `OpIAdd` on `OpTypeInt 16` types and added external `spirv-val --target-env vulkan1.3` validation directly into the test.

2. **Full `al-shader` Regression Sweep:**
   - Ran the entire `cargo test -p al-shader --tests` suite on Windows: **97 test binaries, 871/871 tests passed, 0 failed, 0 ignored**, confirming zero regressions across all `al-shader` integration tests.

3. **8 New Real Microsoft DXC SM6.6 Fixtures + `spirv-val` + `spv_opt` Audit:**
   - Compiled 8 new HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`) into `crates/al-shader/tests/fixtures/entry809/*.dxil`:
     - `cs_6_6_i16_f16_casts.dxil` (`-enable-16bit-types`): native `int16_t`/`uint16_t`/`float16_t` arithmetic and full width/kind conversion matrix (`SExt`, `ZExt`, `Trunc`, `SIToFP`, `UIToFP`, `FPToSI`, `FPToUI`, `FPExt`, `FPTrunc`) across 16/32/64-bit types.
     - `ps_6_6_i16_f16_casts.dxil` (`-enable-16bit-types`): pixel shader with `float16_t` `ddx_fine`/`ddy_fine`, 16-bit raw buffer loads, and 16/32-bit integer/float casts.
     - `cs_6_6_min16_legacy_types.dxil`: `min16int`, `min16uint`, and `min16float` compute arithmetic and buffer I/O.
     - `cs_6_6_wave_16bit.dxil` (`-enable-16bit-types`): `WaveActiveMin`, `WaveActiveMax`, `WaveActiveSum`, and `WavePrefixSum` on `int16_t`, `uint16_t`, and `float16_t`.
     - `cs_6_6_wave_64bit.dxil`: `WaveActiveMin`, `WaveActiveMax`, `WaveActiveSum`, and `WavePrefixSum` on `int64_t`, `uint64_t`, and `float`.
     - `cs_6_6_coherent_ring_spinlock.dxil`: `globallycoherent RWStructuredBuffer<Struct>` (`OpDecorate Coherent`), `DeviceMemoryBarrier`, `AllMemoryBarrier`, `AllMemoryBarrierWithGroupSync`, and `InterlockedCompareExchange` spinlock + ring-buffer append.
     - `ps_6_6_pbr_ibl_shadow.dxil` and `cs_6_6_pbr_ibl_shadow.dxil`: combined PBR IBL + cascaded shadow evaluation using `Texture2DArray` (`SampleCmpLevelZero` + `Gather` + `GetDimensions`), `TextureCube` (`SampleLevel` + `GetDimensions`), and `Texture3D` (`SampleLevel` + `GetDimensions`).
   - All 16 SPIR-V modules (8 unoptimized + 8 `spv_opt`-optimized) passed both internal `validate_spirv` and external Khronos `spirv-val.exe --target-env vulkan1.3` with zero errors, plus second-pass `spv_opt` validation.

4. **1,000-Case Deterministic Width-Conversion + `spv_opt` + Validator Fuzzer:**
   - Added `entry809_fuzz_1000_width_conversions_spv_opt_and_validator` in `crates/al-shader/tests/entry809_dxc_i16_f16_casts_coherent_ibl_fuzz.rs`:
     - 500 valid synthetic SPIR-V 1.5 compute modules exercising randomized chains of `i16`/`u16`/`f16`/`i32`/`u32`/`f32`/`i64`/`u64` conversions (`OpSConvert`, `OpUConvert`, `OpFConvert`, `OpConvertSToF`, `OpConvertUToF`, `OpConvertFToS`, `OpConvertFToU`, `OpBitcast`) and native-width ALU ops (`OpIAdd`, `OpIMul`, `OpFAdd`, `GLSL SMax`/`UMax`), verified pre-opt, post-opt, double-opt, plus external `spirv-val` checks on 10 sampled cases (20 SPIR-V modules).
     - 500 mutated SPIR-V word streams seeded from the 8 real DXC SM6.6 modules (bit flips, truncations, header corruptions, conversion opcode swaps, trailing words) tested through `validate_spirv` and `optimize_spirv_with_stats` with 0 panics.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`, `--target-env vulkan1.3`):** PASS on all 4 `entry471` modules (`cs_pre`, `cs_opt`, `ps_pre`, `ps_opt`), all 16 `entry809` DXC fixture modules (8 raw + 8 post-opt), and 20 sampled synthetic fuzz modules (0 failures).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc -j 2 -- --nocapture`: PASS (5/5 + 6/6 + 6/6 + 10/10).
  - `cargo test -p al-shader --lib -j 2`: PASS (294/294).
  - `cargo test -p al-shader --tests -j 2`: PASS (97 suites, 871/871 passed, 0 failed, 0 ignored).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry809_dxc_i16_f16_casts_coherent_ibl_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS (5/5 + 6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-809`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-809`: PASS.
