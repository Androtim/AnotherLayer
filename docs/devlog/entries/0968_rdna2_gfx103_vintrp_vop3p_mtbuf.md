# Entry #968: Generic AMD RDNA2 (GFX10.3) ISA Decoder and Lowering Expansion (`VINTRP`, `VOP3P`, `MTBUF`, `VOP3 V_NOP`, and Extended ALU/Memory Opcodes)

**Date:** 2027-01-01
**Branch:** `feat/entry968-rdna2-gfx103-vintrp-mtbuf-vop3p`
**Milestone:** Generic AMD RDNA2 (GFX10.3) Graphics and Compute Shader ISA Lowering to Validated SPIR-V 1.5

## Summary

1. **`VOP3 V_NOP` (`0x180`) Safe 2-DWORD Decoding (`crates/al-shader/src/rdna2.rs`, `ir.rs`):**
   - Handled `VOP3 0x180` (`V_NOP`) prior to literal-word checks so compiler-inserted marker bits in word 0 or word 1 (including `src2 == 255`) decode cleanly as a 2-DWORD no-op without reading a spurious 3rd literal DWORD, and lower as a no-op in `ir.rs`.

2. **`VINTRP` Pixel-Shader Parameter Interpolation (`top6 = 0b110010`, 32-bit):**
   - Added `Rdna2Format::Vintrp`, `VintrpOp` (`VInterpP1F32`, `VInterpP2F32`, `VInterpMovF32`), and `Rdna2InsnKind::Vintrp` decoding `vdst`, `vsrc`, `attr`, and `attrchan` per the AMD RDNA2 ISA specification.
   - Lowered `VINTRP` instructions in `ir.rs` to fragment-stage `IrOp::LoadInput { location: attr }` + `IrOp::ExtractVecF32 { index: attrchan }` so interpolated pixel shader attributes resolve to valid SPIR-V 1.5 `Input` variables decorated with `Location`.

3. **`VOP3P` Packed 16-Bit, Mixed-Precision FMA, and Dot-Product Decoding and Lowering (`top6 = 0b110011`, 64-bit + optional literal):**
   - Added `Rdna2Format::Vop3p`, `Vop3pOp`, and `Vop3pDesc` extracting GFX10.3 `op`, `vdst`, `src0..2`, `op_sel`, `op_sel_hi`, `neg`, `neg_hi`, and `clamp` bitfields for packed f16 (`v_pk_fma_f16`, `v_pk_add_f16`, `v_pk_mul_f16`, `v_pk_min_f16`, `v_pk_max_f16`), mixed-precision FMA (`v_fma_mix_f32`, `v_fma_mixlo_f16`, `v_fma_mixhi_f16`), packed i16/u16, and dot-product (`v_dot2_f32_f16`, `v_dot2/4/8_*`) instructions.
   - Added portable SPIR-V 1.5 emission via `GLSL.std.450` `PackHalf2x16` / `UnpackHalf2x16`, `FNegate`, `FAbs`, and 32-bit integer bitfield arithmetic (zero `Float16` or `Int16` device capability required).

4. **`MTBUF` Typed Format Buffer Loads and Stores (`top6 = 0b111010`, 64-bit):**
   - Added `Rdna2Format::Mtbuf`, `MtbufOp` (all 16 GFX10.3 `tbuffer_load_format_*` / `tbuffer_store_format_*` and `d16_*` opcodes across word 0 `[18:16]` and word 1 `[21]`), and `MtbufDesc` extracting the unified 7-bit GFX10.3 `format` field (`[25:19]`), `offset`, `offen`, `idxen`, `glc`, `dlc`, `slc`, `tfe`, `vaddr`, `vdata`, `srsrc`, and `soffset`.
   - Lowered `MTBUF` loads/stores cleanly to storage buffer accesses when bound, or typed vertex `LoadInput` attributes in vertex shaders.

5. **Extended GFX10.3 `VOP2`, `VOP1`, `VOP3`/`VOPC`, `SMEM`, and `MIMG` Coverage:**
   - Added `VOP2` mandatory-literal `MADK`/`FMAK` decoding (`v_madmk_f32` `0x20`, `v_madak_f32` `0x21`, `v_fmamk_f32` `0x2C`, `v_fmaak_f32` `0x2D`, `v_fmamk_f16` `0x37`, `v_fmaak_f16` `0x38`), `v_subrev_f32` (`0x05`), `v_mul_legacy_f32` (`0x07`), `v_ashrrev_i32` (`0x18`), `v_xnor_b32` (`0x1E`), `v_sub_nc_u32` / `v_subrev_nc_u32` (`0x26`/`0x27`), `v_add_co_ci_u32` / `v_sub_co_ci_u32` / `v_subrev_co_ci_u32` (`0x28..0x2A`), f16 `VOP2` ops (`0x32..0x3A`, `0x3C`), and zero-word padding handling.
   - Added `VOP1` / `VOP3` `v_exp_f32` (`0x25`/`0x1A5`), `v_log_f32` (`0x27`/`0x1A7`), `v_cvt_f16_f32` (`0x0A`), `v_cvt_f32_f16` (`0x0B`), `v_fract_f32`/`v_trunc_f32`/`v_ceil_f32`/`v_rndne_f32`/`v_floor_f32` (`0x20..0x24`), `v_cvt_f32_i32`/`v_cvt_i32_f32` lowering, `VOP3 0x346` (`v_lshl_add_u32`), and complete `V_CMP_*_F32` / `V_CMPX_*_F32` (`0x000..0x01F`, including `0x00D` `v_cmp_neq_f32`).
   - Added `SMEM` `s_load_dwordx16` (`0x04`), `s_buffer_load_dwordx2/x8/x16` (`0x09`/`0x0B`/`0x0C`), and `MIMG` `image_load` (`0x00`) -> `OpImageFetch` + `image_store` (`0x08`).

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS.
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
