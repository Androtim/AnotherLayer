# Entry #433: HLSL Constant Buffer Packing Parity, Multi-Return Helper Structured CFG, Float/Struct-Field Atomics, and 16-bit Integer Capability Gating

- Date: 2026-12-20
- Branch: `entry433-shader-cbuf-hlsl-packing-multireturn-cfg-atomics-fuzz` (base `655e52d`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0433_shader_cbuf_hlsl_packing_multireturn_cfg_atomics_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Resolved both Entry #428 follow-up findings in `crates/al-shader/src/hlsl/dx12u_spirv.rs`, completed HLSL atomic and 16-bit integer parity across `ast.rs`, `parser.rs`, `lower.rs`, `intrinsics.rs`, and `dx12u_spirv.rs`, and added [entry433_cbuf_hlsl_packing_multireturn_cfg_atomics_fuzz.rs](../../../crates/al-shader/tests/entry433_cbuf_hlsl_packing_multireturn_cfg_atomics_fuzz.rs) including 2,640 deterministic fuzz cases.

## Changes

1. **HLSL constant buffer packing parity (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - Replaced `std140_size_align` layout calculation for `cbuffer`, `ConstantBuffer<T>`, and `Uniform` structs with `hlsl_cbuffer_pack_ty` / `hlsl_cbuffer_size_align` matching `lower.rs::pack_cbuffer_ty` across all stages (`cs`, `vs`, `ps`, `ms`, `as`, `lib_6_5`).
   - Preserved `packoffset` on both `cbuffer` and nested struct fields (`StructFieldInfo::packoffset`).
   - For fields whose HLSL offset is not std140-aligned (for example `float3 b` at `+4` inside `struct Inner { float a; float3 b; }`, or `float2` at `+4`, or `bool`/`int16_t`/`uint16_t` and 64-bit scalars/vectors), `emit_uniform_struct_field` emits consecutive 4-byte-aligned scalar members with exact HLSL `Offset` decorations and records `UniformMemberLayout::UnpackedScalars`. `load_uniform_unpacked` and `copy_layout_to_plain` reconstruct the typed value cleanly with zero `VK_EXT_scalar_block_layout` requirement.
   - `struct Inner { float a; float3 b; }` now packs `a` at `+0`, `b` at `+4, +8, +12`, stride 16 bytes (matching `lower.rs` and `sm5_spirv.rs` identically across all stages).

2. **Structured SPIR-V CFG for multi-return helpers inside loops (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - Replaced direct `OpBranch inline_merge_lbl` jumps inside nested `if`/`for`/`while`/`do-while`/`switch` constructs with structured unwinding using a `bool` return flag (`ret_flag`), `emit_stmt_list` continuation guards, and an `inline_unwind_stack` so every branch strictly targets its immediate enclosing merge block (or enclosing loop/switch merge on loop/switch exit).
   - Unified `loop_stack` and `switch_break_stack` into `cf_stack: Vec<CfCtx>` so `break` inside a loop nested inside a `switch` targets the loop merge rather than the switch merge.
   - Updated `Stmt::If` merge handling to track `sel_merge_reached` and emit structured exits (`OpBranch` to enclosing `cf_stack` break label or `inline_unwind_target`, falling back to `OpReturn` only at top-level void entry points).
   - Added end-of-loop-body and non-last-switch-case `ret_flag` checks (`OpBranchConditional ret_flag, merge_lbl, cont_lbl / next_lbl`) so early returns exit loops and prevent unintended switch fallthrough cleanly.

3. **HLSL float/struct-field atomics and 16-bit integer parity (`ast.rs`, `parser.rs`, `lower.rs`, `intrinsics.rs`, `dx12u_spirv.rs`)**:
   - Fixed `intrinsics.rs::emit_interlocked_op` so `InterlockedCompareStore`, `InterlockedCompareExchange`, and `InterlockedExchange` on `float` targets preserve IEEE-754 bits (`asuint`/`asfloat`) instead of running numeric `ftou`/`utof` conversions.
   - Added `ensure_uav_buf_u32_var` and `emit_struct_buf_word_ptr` in `dx12u_spirv.rs` so float atomics on `RWStructuredBuffer<T>` elements and nested struct/vector/array fields lower to `OpAtomicCompareExchange` / `OpAtomicExchange` on an aliased `u32` storage buffer pointer with `OpBitcast` around operands and results (valid in Logical SPIR-V).
   - Added `ScalarTy::Int16` and `ScalarTy::Uint16` in `ast.rs` and wired `int16_t` / `uint16_t` (scalar, vector, and matrix forms) in `parser.rs`, keeping `min16int` / `min16uint` on 32-bit `Int` / `Uint` so they never force `OpCapability Int16`.
   - In `dx12u_spirv.rs`, added strict `OpCapability Int16` (`CAP_INT16 = 22`) gating via `ensure_i16()` / `ensure_u16()` plus full casts (`OpSConvert`, `OpUConvert`, `OpBitcast`, `OpConvertFTo*`, `OpConvert*ToF`, `Bool` selects/comparisons) and arithmetic signedness.
   - In `lower.rs`, lowered `int16_t` / `uint16_t` casts and arithmetic through 32-bit SM5 registers with exact 16-bit zero-extension (`& 0xFFFF`) and sign-extension (`<< 16 >> 16`) and zero `OpTypeInt 16` emission.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry433_cbuf_hlsl_packing_multireturn_cfg_atomics_fuzz.rs`:
  - `entry433_cbuf_hlsl_packing_inner_float_float3_parity_all_stages` (exact byte offsets `0, 4, 8, 12, 16, 32, 48, 160`, `ArrayStride == 16`, std140 compliance verifier across `cs_6_5`, `vs_6_5`, `ps_6_5`, `ms_6_5`, `as_6_5`, `lib_6_5`)
  - `entry433_multireturn_helpers_inside_nested_loops_structured_cfg` (explicit SPIR-V structured CFG verifier pre-opt and post-opt across `cs_6_5`, `ps_6_5`, `ms_6_5`, `as_6_5`, `lib_6_5`)
  - `entry433_atomics_struct_fields_uint_int_float_bitcast` (checks `OpAtomicCompareExchange`, `OpAtomicExchange`, integer result types, and `OpBitcast` on float targets across `cs_6_5`, `ps_6_5`, `ms_6_5`, `lib_6_5`)
  - `entry433_int16_types_casts_arithmetic_and_strict_cap_gating` (checks `OpCapability Int16` is emitted only for explicit `int16_t`/`uint16_t` on DX12U targets and never for `min16int`/`min16uint` or SM5-lowered paths)
  - `entry433_fuzz_2640_deterministic` (660 cbuffer packing + 660 multi-return CFG + 660 atomics + 660 16-bit integer cases, all validated pre-opt, post-opt, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **498 passed, 0 failed, 0 ignored** (34 test binaries + 0 doctests, including `entry433_` 5/5 with 2,640 deterministic fuzz cases, `entry426_` 5/5, and `entry366_` 6/6)
