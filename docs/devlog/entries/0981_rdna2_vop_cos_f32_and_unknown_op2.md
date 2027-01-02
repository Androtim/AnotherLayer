# Entry #981: RDNA2 V_COS_F32, V_SIN_F32, V_DOT2C_F32_F16, V_READFIRSTLANE_B32 & V_AND_OR_B32 Lifter Support

**Date:** 2027-01-02
**Branch:** `fix/entry981-rdna2-vop1-vop3-cos-and-op2`
**Milestone:** RDNA2 Vector ALU Transcendental, Packed Dot-Product & Subgroup Broadcast Coverage

## Root Cause

1. **Missing `V_COS_F32` / `V_SIN_F32` in RDNA2 VOP1 and VOP3 decoders and lifter (`crates/al-shader/src/rdna2.rs`, `crates/al-shader/src/ir.rs`, `crates/al-shader/src/spirv.rs`):**
   Compute shaders using RDNA2 trigonometric vector ALU ops emitted `VectorAluOp::Unknown(438)` (`0x1B6 = 0x180 + 0x36`, `V_COS_F32` in VOP1 `0x36` or VOP3 `0x1B6`) and lacked the sibling `V_SIN_F32` (`VOP1 0x35` / `VOP3 0x1B5`). In GFX10.3, both instructions take inputs in turns (`sin(src0 * 2*pi)` / `cos(src0 * 2*pi)`), whereas SPIR-V `GLSL.std.450` `Sin` and `Cos` take radians.

2. **Missing `V_DOT2C_F32_F16` (`VOP2 0x02`), `V_READFIRSTLANE_B32` (`VOP1 0x02`), and `V_AND_OR_B32` (`VOP3 0x371`) (`crates/al-shader/src/rdna2.rs`, `crates/al-shader/src/ir.rs`):**
   Pixel shaders hitting `VOP2` opcode `0x02` (`V_DOT2C_F32_F16`) fell through `decode_vop2` as `VectorAluOp::Unknown(2)`. Companion opcodes in the same pixel shader family, `V_READFIRSTLANE_B32` (`VOP1 0x02` / `VOP3 0x182`, writing the first active lane of `src0` to scalar `sdst`) and `V_AND_OR_B32` (`VOP3 0x371`, `(src0 & src1) | src2`), were also unmapped.

## Fix

1. **RDNA2 decoder & test encoder (`crates/al-shader/src/rdna2.rs`):**
   - Added `VectorAluOp` variants `VSinF32`, `VCosF32`, `VDot2cF32F16`, `VReadfirstlaneB32`, and `VAndOrB32`.
   - Mapped `VOP2 0x02` / `VOP3 0x102` -> `VDot2cF32F16`, `VOP1 0x02` / `VOP3 0x182` -> `VReadfirstlaneB32`, `VOP1 0x35` / `VOP3 0x1B5` -> `VSinF32`, `VOP1 0x36` / `VOP3 0x1B6` -> `VCosF32`, and `VOP3 0x371` -> `VAndOrB32` (with `has_src2` enabled for `VAndOrB32`).
   - Added matching `Rdna2Encoder` helpers (`v_sin_f32`, `v_sin_f32_e64`, `v_cos_f32`, `v_cos_f32_e64`, `v_dot2c_f32_f16`, `v_readfirstlane_b32`, `v_and_or_b32`).

2. **IR lifting & SPIR-V emission (`crates/al-shader/src/ir.rs`, `crates/al-shader/src/spirv.rs`):**
   - Added `IrOp::SinF32` and `IrOp::CosF32` and lowered them to `GLSL.std.450` `Sin` and `Cos` in `emit_spirv`.
   - Lifted `VSinF32` and `VCosF32` by multiplying the turns operand by `std::f32::consts::TAU` (`2*pi`) before emitting `IrOp::SinF32` / `IrOp::CosF32`.
   - Lifted `VDot2cF32F16` via `UnpackHalf2x16` + two `FmaF32` steps accumulating into `vdst`, matching `VOP3P` `V_DOT2_F32_F16`.
   - Passed `&mut state.sgpr_val` into `lift_vector_alu` and lifted `VReadfirstlaneB32` via `IrOp::SubgroupBroadcastFirst` into scalar register `vdst & 0x7F`.
   - Lifted `VAndOrB32` as `OrU32(AndU32(src0, src1), src2)`.

3. **Shader cache version bump & unit tests (`crates/al-shader/src/cache.rs`, `crates/al-shader/src/ir.rs`):**
   - Bumped `DEFAULT_COMPILER_VERSION` to `-m14.244-rdna2-vop-cos-dot2c` so cached `.alsc` artifacts recompile cleanly.
   - Added `rdna2_v_cos_and_v_sin_vop1_and_vop3_lift_with_tau_scale_and_validate` and `rdna2_v_dot2c_readfirstlane_and_and_or_lift_and_validate` verifying decoding, IR ops, and SPIR-V validation.

## Verification

- **Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo test -p al-shader --lib -j 3`: PASS (321 passed, 0 failed).
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS (17 passed, 0 failed).
- **WSL Linux (`-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS (321 passed, 0 failed).
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS (17 passed, 0 failed).
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
