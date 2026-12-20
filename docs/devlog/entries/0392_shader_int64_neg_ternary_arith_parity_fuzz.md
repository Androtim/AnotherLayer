# Entry #392: Fix HLSL int64_t / uint64_t Negation Borrow, Ternary Select, Arithmetic Parity, and 2,640-Case Fuzz Suite

- Date: 2026-12-20
- Branch: `entry392-shader-int64-neg-ternary-arith-parity-fuzz` (base `6d1bdce`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0392_shader_int64_neg_ternary_arith_parity_fuzz.md` only (0 external crates, strictly CPU-only)

## Summary

Fixed the two live RTX 4060 Ti `cs_6_6` 64-bit integer lowering bugs discovered during Entry #388 and hardened full HLSL `int64_t` / `uint64_t` expression lowering across `crates/al-shader/src/hlsl/` (`sm5_emit.rs`, `ast.rs`, `parser.rs`, `intrinsics.rs`, `dx12u_spirv.rs`, and `lower.rs`).

## Root Causes & Fixes

1. **Bug 1: 64-bit unary negation missing borrow (`lower.rs`)**
   - `UnaryOp::Neg` previously emitted per-lane 32-bit `OP_INEG` on `(lo, hi)` without borrowing when `lo != 0`, turning `-0x0000000200000020LL` into `0xFFFFFFFEFFFFFFE0` instead of `0xFFFFFFFDFFFFFFE0`.
   - Added `emit_neg_i64` using SM5 `usubb` (`OP_USUBB = 0x85`, already decoded in `dxbc.rs` and lowered to `OpISubBorrow` in `sm5_spirv.rs`) to compute `0 - (lo, hi)` with exact borrow propagation.

2. **Bug 2: 64-bit type promotion, literal inference, and ternary select truncating high word (`lower.rs`, `parser.rs`, `ast.rs`)**
   - `unify_binary_types` and `infer_expr_ty` omitted `Double`, `Uint64`, and `Int64`, causing `(Uint64, Uint64)` and `(Uint64, Uint)` expressions (including ternary `(tid == 0u) ? 0x2FFFFFFFFULL : (0x300000001ULL + (uint64_t)(tid & 3u))`) to fall back to `Float` or 32-bit `Uint` and drop the upper 32-bit word.
   - `infer_expr_ty` returned 32-bit `Int`/`Uint` for all `IntLit`/`UintLit` and used `.or_else()` on ternary branches instead of unifying branch types.
   - Added `Int64Lit(i64)` / `Uint64Lit(u64)` AST/token variants for explicit `LL`/`ULL` suffixes (preserving 64-bit width even on small values like `1ULL << 32`, `1LL << 40`, and `0ULL`), updated `infer_expr_ty` for literals/binary/ternary, and updated the branching `eval_ternary` path to unify both branch types before allocating output temps.

3. **Full 64-bit integer expression parity (`lower.rs`, `sm5_emit.rs`)**
   - Added `OP_UADDC` (`0x84`) and `OP_USUBB` (`0x85`) constants to `sm5_emit.rs` (already mapped to `OpIAddCarry`/`OpISubBorrow` in `sm5_spirv.rs`).
   - Added reusable SM5 helpers in `lower.rs`: `emit_neg_i64`, `emit_add_i64` (carry propagation via `uaddc`), `emit_sub_i64` (borrow propagation via `usubb`), `emit_mul_i64` (low 64-bit product via `umul`), `emit_shl_i64`, `emit_shr_i64` (logical and arithmetic shifts across 0..63 with shift masking), `emit_cmp_i64` (high word signed/unsigned, low word always unsigned), and `emit_binary_i64`.
   - Wired both `eval_binary` and `eval_compound_assign` through `emit_binary_i64`, fixed `PreInc`/`PreDec`/`PostInc`/`PostDec` on 64-bit integers to carry/borrow by 1, fixed single-scalar constructor calls (`uint64_t(x)`, `int64_t(x)`, `uint(x64)`, `int(x64)`, `bool(x64)`), fixed `ty_mask`/`ty_lanes` for 64-bit vectors, and returned an explicit `X3000` error for unsupported 64-bit `/` and `%` instead of silently emitting 32-bit `OP_UDIV`.
   - Pure 32-bit shaders and 64-bit arithmetic shaders emit zero `OpCapability Int64` / `Int64Atomics` (only `Interlocked*64` emits them), because all arithmetic lowers to standard 32-bit SM5/SPIR-V instructions.

## Verification

- New test suite: `crates/al-shader/tests/entry392_int64_arith_neg_ternary_parity_fuzz.rs`
  - `entry392_repro1_int64_negation_with_borrow` (exact `-0x0000000200000020LL` -> `0xFFFFFFFDFFFFFFE0` plus edge cases)
  - `entry392_repro2_uint64_ternary_and_carry_add` (exact Entry #388 ternary + carry add reproducer)
  - `entry392_int64_literals_shifts_mul_cmp_casts_and_buffers` (small `LL`/`ULL` shifts, negative arithmetic shifts, multiply, hi-tie/lo-unsigned comparisons, constructors/casts, `++`/`--`, `StructuredBuffer<uint64_t>`, branching ternary, `groupshared uint64_t`)
  - `entry392_int64_buffers_cbuffer_and_capability_gating` (`cbuffer`, `StructuredBuffer<uint64_t>`, `RWStructuredBuffer<int64_t>`, `ByteAddressBuffer.Load<uint64_t>`, `RWByteAddressBuffer.Store<int64_t>`, `Int64`/`Int64Atomics` capability gating)
  - `entry392_int64_div_rem_rejected_cleanly`
  - `entry392_int64_parity_fuzz_2640` (2,640 deterministic cases across 11 operator families, pre-opt + post-opt + double-opt `validate_spirv`, idempotence check, and bit-exact CPU SPIR-V interpreter comparison against Rust `u64`/`i64`)
- `cargo fmt --check`: passed
- `cargo clippy -p al-shader --tests -- -D warnings`: passed (0 warnings)
- `cargo test -p al-shader`: 415 passed, 0 failed, 0 ignored across 21 test binaries (including 6/6 in `entry392_int64_arith_neg_ternary_parity_fuzz` with all 2,640 fuzz cases bit-exact in 2.84s)
