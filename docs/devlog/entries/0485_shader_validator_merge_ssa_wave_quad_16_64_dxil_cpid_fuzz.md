# Entry 0485: Strict Merge/Defined-ID Validator, `OpIAddCarry`/`OpISubBorrow` Hygiene, 16/64-Bit Wave/Quad Shuffle Parity, `DXOP_OUTPUT_CONTROL_POINT_ID = 107`, and 2,640 Fuzz Cases

Date: 2026-12-21
Branch: `entry485-shader-validator-merge-ssa-wave-quad-16-64-dxil-cpid-fuzz` (base `4faa592`)
Scope: `crates/al-shader/**` and `docs/devlog/entries/0485_shader_validator_merge_ssa_wave_quad_16_64_dxil_cpid_fuzz.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` untouched).

## Summary

1. **Fixed Entry #478's `DXOP_OUTPUT_CONTROL_POINT_ID` Constant (`crates/al-shader/tests/entry478_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.rs`):**
   - Updated `DXOP_OUTPUT_CONTROL_POINT_ID` from `102` to the real DXIL opcode `107`, matching Entry #482's note and `crates/al-shader/src/dxil.rs`.
   - Added explicit assertions in `entry478_binary_dxil_gs65_hs65_ds65_hardening` confirming the lowered HS 6.5 SPIR-V declares an `OpDecorate %var BuiltIn 8` (`InvocationId`) variable and executes `OpLoad` against it. Note: the SPIR-V enum value for `BuiltIn InvocationId` is `8` (matching `dxil.rs::BUILTIN_INVOCATION_ID = 8`), not `24`.

2. **Strengthened `validate_spirv` for Structured Merge Rules & Defined-ID Hygiene (`crates/al-shader/src/spirv.rs`):**
   - Replaced the single `expect_merge_terminator` flag with `PendingMerge::{Selection, Loop}` so:
     - `OpSelectionMerge` must be immediately followed by `OpBranchConditional` or `OpSwitch`, with its merge target validated as a label in the same function.
     - `OpLoopMerge` must have distinct merge and continue label targets within the same function (`merge == continue` rejected) and must be immediately followed by `OpBranch` or `OpBranchConditional`.
   - Added `pending_defined_id_refs` checking for common value-producing and value-consuming instructions inside function bodies (result types and operand IDs, rejecting undeclared or zero IDs while preserving valid forward references such as loop-header `OpPhi` values and label targets). Ordered the check after `OpLoad`/`OpStore`/`OpPhi`/`OpFunctionCall`/`OpReturnValue` type checks so those keep their more specific error messages.
   - **Real validator finding caught immediately:** running the suite revealed that `149` (`OpIAddCarry`) and `150` (`OpISubBorrow`) were missing from `validate_spirv`'s `result_id` tracking arm. A completeness audit across `spirv.rs`, `sm5_spirv.rs`, `dxil.rs`, and `dx12u_spirv.rs` confirmed they were the only two result-producing opcodes missing. Added both to `result_id` and `pending_defined_id_refs`, unblocking `sm5_extended_opcodes`, `entry385`, and all 5 `entry392` int64 carry/borrow tests.

3. **SM 6.6 16-Bit & 64-Bit Wave/Quad Shuffle Parity (`dxbc.rs`, `sm5_emit.rs`, `intrinsics.rs`, `sm5_spirv.rs`):**
   - Audited both direct DX12U lowering (`dx12u_spirv.rs`, used by `ms_6_5`, `as_6_5`, `lib_6_5`) and SM5-routed lowering (`lower.rs`/`intrinsics.rs`/`sm5_spirv.rs`, used by `cs_6_6` and `ps_6_6`).
   - `dx12u_spirv.rs` already lowered `float16_t`, `int16_t`, `uint16_t`, `int64_t`, `uint64_t`, `double`, and their 2/3/4-component vectors cleanly with matching result types and capabilities (`GroupNonUniform`, `GroupNonUniformBallot`, `GroupNonUniformShuffle`, `GroupNonUniformQuad`, `Float16`/`Int16`/`Float64`/`Int64`).
   - The new `entry485` tests exposed two real gaps on the `cs_6_6`/`ps_6_6` path:
     1. `WaveReadLaneAt` and `WaveReadLaneFirst` in `intrinsics.rs` rejected 3- and 4-component 64-bit vectors (`X3017: supports up to 2-component 64-bit vectors in SM5 lowering`). Removed that cap by iterating over `val.regs` with `f64_reg_mask(&val.ty, i)`.
     2. `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`, and `QuadReadLaneAt` only had 32-bit `u32` SM5 opcodes, dropping 16-bit and 64-bit element types (for example, `float16_t` emitted `u32` `OpGroupNonUniformQuadSwap`). Added 20 internal opcodes (`SM5_OP_QUAD_READ_*`, `0x3CD..=0x3E0`) in `dxbc.rs`, re-exported them in `sm5_emit.rs`, wired them in `intrinsics.rs`, and lowered them in `sm5_spirv.rs` with `GroupNonUniformQuad` and exact `f16`/`i16`/`u16`/`u64`/`f64` narrow/shuffle/widen and pack/bitcast/unpack sequences.

4. **New Entry #485 Test Suite (`crates/al-shader/tests/entry485_validator_merge_ssa_wave_quad_16_64_dxil_cpid_fuzz.rs`):**
   - `entry485_validate_spirv_merge_and_defined_id_hygiene`: negative tests for `OpSelectionMerge` (followed by `OpBranch`, followed by `OpStore`, cross-function merge label), `OpLoopMerge` (`merge == continue`, followed by `OpSwitch`, cross-function continue label), and undeclared/zero IDs (`OpIAdd`, `OpCompositeExtract`, `OpSelect`, `OpGroupNonUniformShuffle`), plus a positive combined module covering `OpSelectionMerge` (cond + switch), `OpLoopMerge` (branch + cond), forward-ref `OpPhi`, `OpIAddCarry`, `OpISubBorrow`, and `OpCompositeExtract`.
   - `entry485_wave_quad_shuffle_16_and_64_bit_scalar_and_vectors_across_stages`: tests all 24 types (`float16_t{,2,3,4}`, `int16_t{,2,3,4}`, `uint16_t{,2,3,4}`, `int64_t{,2,3,4}`, `uint64_t{,2,3,4}`, `double{,2,3,4}`) across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` for all 6 intrinsics, asserting exact capabilities, opcodes, result shapes (vector on direct DX12U, scalarized per-component on SM5-routed `cs_6_6`/`ps_6_6`), matching operand/result types, and double-opt idempotence.
   - `entry485_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`) combining 16-bit and 64-bit scalar/vector wave/quad shuffles with `if/else`, `switch`, and `[loop] for` control flow (pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

## Verification Matrix

| Check | Target / Toolchain | Result |
| --- | --- | --- |
| `cargo fmt -p al-shader -- --check` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (`FMT_OK`) |
| `cargo clippy -p al-shader --tests -- -D warnings` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (`WIN_CLIPPY_OK`) |
| `cargo clippy -p al-shader --tests -- -D warnings` | WSL (`rustc 1.100.1`) | PASS (`WSL_CLIPPY_OK`, 8.25s) |
| `cargo test -p al-shader --quiet` | Windows (`1.98.1-x86_64-pc-windows-gnu`, CPU-only) | PASS (50 targets, 561 passed, 0 failed, 0 ignored) |
| Policy check (forbidden tokens, em dashes, spaced en dashes) | Changed `.rs` lines + new test + devlog | PASS (0 hits) |

## Files Changed

- `crates/al-shader/src/spirv.rs`
- `crates/al-shader/src/dxbc.rs`
- `crates/al-shader/src/hlsl/sm5_emit.rs`
- `crates/al-shader/src/hlsl/intrinsics.rs`
- `crates/al-shader/src/sm5_spirv.rs`
- `crates/al-shader/tests/entry478_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.rs`
- `crates/al-shader/tests/entry485_validator_merge_ssa_wave_quad_16_64_dxil_cpid_fuzz.rs` (new)
- `docs/devlog/entries/0485_shader_validator_merge_ssa_wave_quad_16_64_dxil_cpid_fuzz.md` (new)
