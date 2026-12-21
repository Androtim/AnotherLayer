# Entry #464: DX12U Scalarized Bitfield Ops, Wave Vote/Ballot/Match/Shuffle Parity, RWTexture Atomics, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry464-shader-dx12u-scalarize-bitfield-wave-ballot-dxil-sm67-fuzz` (base `97637f6`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0464_shader_scalarize_bitfield_wave_vote_rwtex_atomics_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Closed Entry #459's root-cause shader finding by updating `crates/al-shader/src/hlsl/dx12u_spirv.rs` to emit scalarized per-lane `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract` instructions with scalar integer `Offset` and `Count` operands instead of vector operands. Added matching operand validation to `validate_spirv` in `crates/al-shader/src/spirv.rs`. Implemented `WaveMatch` parity across `dxbc.rs`, `hlsl/sm5_emit.rs`, `hlsl/intrinsics.rs`, `sm5_spirv.rs`, and `hlsl/dx12u_spirv.rs`, verified strict `GroupNonUniformVote` / `GroupNonUniformBallot` / `GroupNonUniformShuffle` capability gating for all 7 wave intrinsics across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`), hardened `Interlocked*` typed UAV element checks across both backends, and added [entry464_scalarize_bitfield_wave_vote_rwtex_atomics_fuzz.rs](../../../crates/al-shader/tests/entry464_scalarize_bitfield_wave_vote_rwtex_atomics_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **DX12U Scalarized Bitfield Ops and Validator Check (`crates/al-shader/src/hlsl/dx12u_spirv.rs`, `crates/al-shader/src/spirv.rs`)**:
   - Updated `bfi`, `ibfe`, and `ubfe` in `dx12u_spirv.rs` to extract each lane with `OpCompositeExtract`, execute scalar `OpBitFieldInsert` / `OpBitFieldSExtract` / `OpBitFieldUExtract` with scalar `u32` `Offset` and `Count` operands, and reconstruct vectors with `OpCompositeConstruct` (matching `sm5_spirv.rs` and eliminating the driver crash before Entry #459's RHI legalizer).
   - Added `pending_bitfield_checks` to `validate_spirv` in `crates/al-shader/src/spirv.rs` verifying that `Offset` and `Count` on `OpBitFieldInsert` (201), `OpBitFieldSExtract` (202), and `OpBitFieldUExtract` (203) always have scalar integer types.

2. **SM 6.6 Wave Vote, Ballot, Match, and Shuffle Parity (`crates/al-shader/src/dxbc.rs`, `crates/al-shader/src/hlsl/sm5_emit.rs`, `crates/al-shader/src/hlsl/intrinsics.rs`, `crates/al-shader/src/sm5_spirv.rs`, `crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - Added internal SM5 extension opcode `SM5_OP_WAVE_MATCH` (`0x3CC`) / `Sm5Opcode::WaveMatch` / `OP_WAVE_MATCH` and implemented `WaveMatch` lowering in `intrinsics.rs`, `sm5_spirv.rs`, and `dx12u_spirv.rs` for scalar and vector2/3/4 values (bitwise comparison inside a structured `OpLoopMerge` loop using `OpGroupNonUniformBroadcastFirst` + `OpGroupNonUniformBallot`, guaranteeing termination even on NaN floats).
   - Added `uses_wave_match` / `wave_match_res_var` in `sm5_spirv.rs` so `OpVariable` (`Function`) lives cleanly in the entry block.
   - Verified strict capability gating across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`:
     - `WaveIsFirstLane`: `GroupNonUniform` only.
     - `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveAllEqual`: `GroupNonUniform` + `GroupNonUniformVote` only.
     - `WaveActiveBallot`, `WaveMatch`: `GroupNonUniform` + `GroupNonUniformBallot` only.
     - `WaveReadLaneAt` (scalar + vector2/3/4): `GroupNonUniform` + `GroupNonUniformShuffle` only.

3. **`Interlocked*` Atomics on `RWTexture1D` / `RWTexture2D` / `RWTexture3D` / `RWTexture2DArray` (`crates/al-shader/src/hlsl/intrinsics.rs`, `crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - Tightened `intrinsics.rs` typed UAV validation from `elem_ty.scalar_kind()` to `Ty::Scalar(ScalarTy::Int | ScalarTy::Uint)` so vector targets such as `RWTexture2D<uint4>` are cleanly rejected instead of silently passing.
   - Added matching scalar `int`/`uint` element and `.x`-only swizzle checks in `dx12u_spirv.rs` for `LValue::ImageElem` inside `Interlocked*`.
   - Verified `OpImageTexelPointer` + `OpAtomicIAdd`/`And`/`Or`/`Xor`/`SMin`/`UMin`/`SMax`/`UMax`/`Exchange`/`CompareExchange` with `R32i`/`R32ui` image formats and `Image1D` capability across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- New tests in `crates/al-shader/tests/entry464_scalarize_bitfield_wave_vote_rwtex_atomics_fuzz.rs`:
  - `entry464_scalarized_bitfield_ops_all_5_stages`: PASS (10/10 scalar `OpBitFieldInsert`, `OpBitFieldUExtract`, `OpBitFieldSExtract` across all 5 stages + negative validator checks rejecting vector `Offset`/`Count`).
  - `entry464_wave_vote_ballot_match_shuffle_parity_and_caps`: PASS (all 7 intrinsics across all 5 stages with strict capability checks).
  - `entry464_rwtexture_interlocked_atomics_all_dims_and_stages`: PASS (`RWTexture1D`/`2D`/`3D`/`2DArray` x `int`/`uint` across `cs_6_6`, `ps_6_6`, `ms_6_5`, `lib_6_5` + negative guards for `uint4` and `.y`).
  - `entry464_deterministic_fuzz_2640_cases`: PASS (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, scalar bitfield operand checks, 0 panics).
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet` (existing 531 tests in full run + 4/4 new Entry #464 tests after test-only `baseI4` update): **535 passed, 0 failed, 0 ignored**.
- Policy and em dash scan across diff, new test, and devlog: 0 hits.
