# Entry #439: SM5 Switch-in-Loop Return Fix, 16-bit Integer Wrapping, ByteAddressBuffer and 64-bit Struct Atomics, and 2,640 Fuzz Cases

- Date: 2026-12-20
- Branch: `entry439-shader-sm5-switch-return-int16-wrap-bab-atomics-fuzz` (base `79670e8`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0439_shader_sm5_switch_return_int16_wrap_bab_atomics_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Resolved both Entry #434 follow-up findings inside `crates/al-shader`, completed `RWByteAddressBuffer` 32-bit/64-bit atomics and `RWStructuredBuffer<T>` 64-bit struct-field atomics across both `lower.rs`/`intrinsics.rs`/`sm5_spirv.rs` and `dx12u_spirv.rs`, and added [entry439_sm5_switch_return_int16_wrap_bab_atomics_fuzz.rs](../../../crates/al-shader/tests/entry439_sm5_switch_return_int16_wrap_bab_atomics_fuzz.rs) with CPU SPIR-V evaluation parity and 2,640 deterministic fuzz cases.

## Changes

1. **Entry #434 Finding 1: `return` inside `switch` nested in loops (`lower.rs`)**:
   - Tracked `in_switch_depth` alongside `in_loop_depth` on `InlineFnCtx`, and added `emit_inline_exit_break_if_returned` to emit `if_nz did_ret { break; }` immediately after `OP_ENDSWITCH` and `OP_ENDLOOP` inside `Stmt::For`, `Stmt::While`, `Stmt::DoWhile`, and `Stmt::Switch` whenever an outer loop or switch remains active.
   - Updated `Stmt::Return` inside inlined helpers to emit `OP_BREAK` when `in_loop_depth > 0 || in_switch_depth > 0`, preventing fallthrough from a loop-free `switch` case as well as escaping nested `switch`/`loop` combinations cleanly.
   - Added the missing exit-break check after `OP_ENDLOOP` in `Stmt::While`, and switched unrolled `#[unroll]` `for` bodies in `Stmt::For` to `lower_stmt_list` so early returns guard subsequent unrolled iterations.
   - **Follow-up note for `crates/al-rhi`**: Entry #434 Test 2's pinned `cs_6_5`/`ps_6_5` mismatch assertions (previously 12/32 rows) can now be tightened to exact CPU reference in the next `al-rhi` pass.

2. **Entry #434 Finding 2: SM5 binary `int16_t` / `uint16_t` wrapping (`lower.rs`)**:
   - Added `narrow_int16_reg` (`& 0xFFFF` for `ScalarTy::Uint16`, `<< 16 >> 16` for `ScalarTy::Int16`) and applied it after binary `+`, `-`, `*`, `/`, `%`, `<<`, `>>` (`eval_expr` binary path), compound assignments (`+=`, `-=`, `*=`, `/=`, `%=`, `<<=`, `>>=`), unary `-`, `~`, and `++`/`--`.
   - SM5-lowered `cs_6_6`/`ps_6_6` now match native `OpTypeInt 16` wrapping in `dx12u_spirv.rs` bit-exact (e.g. `300 * 300`, `65530 + 21`, `-32768 - 1`, `-(-32768)`, `~uint16_t(0)`).
   - **Follow-up note for `crates/al-rhi`**: Entry #434 Test 3's `cs_6_6` `ref_int16_unmasked_32bit` pin can now be tightened to exact 16-bit wrapping in the next `al-rhi` pass.

3. **`RWByteAddressBuffer` atomics and 64-bit `RWStructuredBuffer<T>` struct-field atomics (`lower.rs`, `intrinsics.rs`, `dx12u_spirv.rs`)**:
   - Enabled unsuffixed SM 6.6 `Interlocked*` overloads on `uint64_t`/`int64_t` targets (in addition to explicit `*64` names) across both `intrinsics.rs` (`emit_interlocked_op` and `RWByteAddressBuffer` method dispatch) and `dx12u_spirv.rs` (`Interlocked*` free function and `RWByteAddressBuffer` method dispatch).
   - Fixed `intrinsics.rs::emit_interlocked` single-component vector swizzle byte offsets for 64-bit vector fields (`8` bytes per lane instead of `4`).
   - Added `compute_scalar_align` in `lower.rs` so structs containing `double`/`int64_t`/`uint64_t` align those fields and struct stride to 8 bytes, matching `std430_size_align` in `dx12u_spirv.rs` and preventing `sm5_spirv.rs` 64-bit atomic word-index misalignment on mixed 32/64-bit structs.
   - Added minimum argument-count error checks in `dx12u_spirv.rs` for `RWByteAddressBuffer.Interlocked*` methods to avoid out-of-bounds panics on malformed calls.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry439_sm5_switch_return_int16_wrap_bab_atomics_fuzz.rs`:
  - `entry439_finding1_sm5_switch_return_in_loop_cpu_eval_parity` (exact Entry #434 Test 2 32/32 CPU SPIR-V eval parity pre-opt and post-opt, `ps_6_5`/`ms_6_5`/`lib_6_5` validation, plus `while`, `do-while`, switch-in-switch-in-for, and loop-free switch stress cases)
  - `entry439_finding2_sm5_int16_uint16_wrap_cpu_eval_parity` (exact Entry #434 Test 3 CPU SPIR-V eval parity pre-opt and post-opt, plus compound assignments, shifts, unary `-`/`~`, and `++` wrapping checks across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`)
  - `entry439_bab_and_int64_struct_atomics_all_backends` (all 9 32-bit `RWByteAddressBuffer` atomics, 64-bit `RWByteAddressBuffer` atomics, and `RWStructuredBuffer<Node64>` mixed-struct 64-bit atomics across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`, checking `Int64`/`Int64Atomics` caps, atomic opcodes, and std430 offsets)
  - `entry439_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`; validated pre-opt, post-opt, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **506 passed, 0 failed, 0 ignored** (36 test binaries + 0 doctests)
