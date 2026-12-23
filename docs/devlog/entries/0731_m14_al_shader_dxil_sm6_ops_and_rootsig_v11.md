# Entry 0731: M14 `al-shader` DXIL SM6.x Intrinsic & SPIR-V Lowering Completeness

**Date:** 2026-12-23
**Branch:** `entry731-m14-al-shader-dxil-sm6-ops-and-rootsig-v11`
**Milestone:** M14 (real-world DXC Shader Model 6.0-6.6 intrinsic and SPIR-V 1.5 lowering coverage)

## Summary

Audited `crates/al-shader/src/dxil.rs` against real Microsoft `dxc.exe` Shader Model 6.0-6.6 compute outputs and Khronos `spirv-val.exe --target-env vulkan1.3`. Implemented full SPIR-V 1.5 lowering for 19 missing DXIL SM6.x intrinsics across hyperbolic trigonometry, double-precision pack/unpack, explicit typed bitcasts, legacy double conversions, extended integer arithmetic with carry/borrow, and masked sum of absolute differences (`msad4`). Fixed three real-world DXC lowering bugs along the way: preserving native `f16`/`f64` precision on float math and `fma`, enforcing unsigned/signed result types on SPIR-V `OpUConvert`/`OpSConvert` during LLVM `trunc`/`zext`/`sext` casts (caught by `spirv-val.exe` on real `dxc.exe -enable-16bit-types` SM6.6 output), and fixing `infer_dxop_from_name` prefix ordering for `dx.op.dot2AddHalf` and `dx.op.dot4Add*`.

## What Was Added & Fixed

### `crates/al-shader/src/dxil.rs`
- **Hyperbolic trigonometry (`DXOP_HCOS = 18`, `DXOP_HSIN = 19`, `DXOP_HTAN = 20`):** Lowered directly to `GLSL.std.450` `Cosh` (20), `Sinh` (19), and `Tanh` (21) with native `f16` and `f32` precision.
- **Native `f16`/`f64` float math precision:** Updated unary/binary/ternary float lowering (`Saturate`, `Log`, `FMin`, `FMax`, `FMad`, `Fma`, `FAbs`, `Frc`, `Sqrt`, `Rsqrt`, `Round_*`, trig, and hyperbolic ops) to keep native `f16`/`f64` SPIR-V types instead of silently downcasting `double` to `f32` or round-tripping `half` through `f32`.
- **Double-precision pack/unpack (`DXOP_MAKE_DOUBLE = 101`, `DXOP_SPLIT_DOUBLE = 102`):** Lowered via `GLSL.std.450` `PackDouble2x32` (59) and `UnpackDouble2x32` (65), returning `DxilLoweredVal::Struct` `{ i32 lo, i32 hi }` for `SplitDouble`.
- **Explicit typed bitcasts (`DXOP_BITCAST_I16_TO_F16 = 124`, `F16_TO_I16 = 125`, `I32_TO_F32 = 126`, `F32_TO_I32 = 127`, `I64_TO_F64 = 128`, `F64_TO_I64 = 129`):** Lowered to exact-width `OpBitcast` with automatic `Float16`/`Int16`/`Float64`/`Int64` capability declarations.
- **Legacy double conversions (`DXOP_LEGACY_DOUBLE_TO_FLOAT = 132`, `SINT32 = 133`, `UINT32 = 134`):** Lowered to `OpFConvert`, `OpConvertFToS`, and `OpConvertFToU`.
- **Extended integer math & carry/borrow (`DXOP_IMUL = 41`, `DXOP_UMUL = 42`, `DXOP_UDIV = 43` struct return, `DXOP_UADDC = 44`, `DXOP_USUBB = 45`):** Lowered to `OpSMulExtended`, `OpUMulExtended`, paired `OpUDiv` + `OpUMod`, `OpIAddCarry`, and `OpISubBorrow` returning `DxilLoweredVal::Struct` (preserving legacy scalar `DXOP_UDIV` fallback).
- **Masked sum of absolute differences (`DXOP_MSAD = 50`):** Lowered to a 4-byte `OpBitFieldUExtract` + `UMax`/`UMin`/`OpISub` + zero-mask `OpSelect` accumulation sequence matching HLSL `msad4`.
- **LLVM cast signedness fix (`Trunc` / `ZExt` / `SExt`):** Ensured `OpUConvert` always emits an unsigned SPIR-V Result Type (`u16`/`u32`/`u64`) and `OpSConvert` always emits a signed SPIR-V Result Type (`i16`/`i32`/`i64`) before bitcasting to the target LLVM type, fixing a `spirv-val` rejection on real SM6.6 16-bit DXC shaders.
- **`infer_dxop_from_name` ordering fix:** Matched `dx.op.dot2AddHalf`, `dx.op.dot4AddI8Packed`, and `dx.op.dot4AddU8Packed` before shorter `dx.op.dot2` / `dx.op.dot4` prefixes, and registered the new double/bitcast names.

### `crates/al-shader/src/spirv.rs`
- Added strict operand/result type validation in `validate_spirv` for `GLSL.std.450` `PackDouble2x32` (59) and `UnpackDouble2x32` (65).

## New Tests & Real DXC Fixtures
- `crates/al-shader/tests/entry731_dxil_sm6_intrinsics_spirv.rs`:
  - `real_dxc_sm64_hyperbolic_double_msad_dot4_lowers_and_validates`: lowers real Microsoft `dxc.exe` SM6.4 output (`fixtures/entry731/sm64_hyperbolic_double_msad_dot4.dxil`) covering `sinh`/`cosh`/`tanh`, `asdouble`/`asuint`, `msad4`, and `dot4add_i8packed`/`dot4add_u8packed`.
  - `real_dxc_sm66_fp16_double_fma_pack4x8_lowers_and_validates`: lowers real Microsoft `dxc.exe -enable-16bit-types` SM6.6 output (`fixtures/entry731/sm66_fp16_double_fma_pack4x8.dxil`) verifying native `f16` hyperbolic trig, native `f64` `fma`, `dot2add`, and `pack_s8`/`pack_u8`/`unpack_s8s32`/`unpack_u8u32`.
  - `synthetic_dxil_typed_bitcasts_and_legacy_double_convs_lower_and_validate`: verifies all 6 typed bitcast opcodes and all 3 legacy double conversions.
  - `synthetic_dxil_extended_int_mul_div_carry_borrow_lower_and_validate`: verifies `IMul`, `UMul`, struct-returning `UDiv`, `UAddc`, and `USubb`.
- All 4 emitted SPIR-V 1.5 modules were verified with both built-in `validate_spirv` and Khronos `spirv-val.exe --target-env vulkan1.3` (exit code 0 on all 4).

## Files Changed
- `crates/al-shader/src/dxbc_dxil_spec_audit_tests.rs`
- `crates/al-shader/src/dxil.rs`
- `crates/al-shader/src/spirv.rs`
- `crates/al-shader/tests/entry731_dxil_sm6_intrinsics_spirv.rs`
- `crates/al-shader/tests/fixtures/entry731/sm64_hyperbolic_double_msad_dot4.dxil`
- `crates/al-shader/tests/fixtures/entry731/sm66_fp16_double_fma_pack4x8.dxil`
- `docs/devlog/entries/0731_m14_al_shader_dxil_sm6_ops_and_rootsig_v11.md`

## Verification
- **Khronos `spirv-val.exe --target-env vulkan1.3`:** PASS (exit 0) on all 4 emitted SPIR-V modules (`sm64_hyperbolic_double_msad_dot4.spv`, `sm66_fp16_double_fma_pack4x8.spv`, `synthetic_bitcasts_legacy_double.spv`, `synthetic_extended_int_ops.spv`).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS (all 293 unit tests + all integration and fuzz test suites passed, 0 failed).
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-731`: PASS (1375 files scanned).
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-731`: PASS (48 progress/trace files validated).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS (all 293 unit tests + all integration and fuzz test suites passed, 0 failed).
  - `cargo run -p xtask -- policy --root /mnt/d/AnotherLayer-wt-731`: PASS (1375 files scanned).
  - `cargo run -p xtask -- devlog-check --root /mnt/d/AnotherLayer-wt-731`: PASS (48 progress/trace files validated).
