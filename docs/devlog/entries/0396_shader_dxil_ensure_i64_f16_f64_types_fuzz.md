# Entry #396: DXIL Un-Primed i64/f16/f64 Type Declaration Audit, Strict Capability Gating, and 2,640 Fuzz Cases

- Date: 2026-12-20
- Branch: `entry396-shader-dxil-ensure-i64-f16-f64-types-fuzz` (base `6c04e2f`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0396_shader_dxil_ensure_i64_f16_f64_types_fuzz.md` only (0 external crates)

## Summary

Fixed Entry #393's real RTX 4060 Ti finding in `crates/al-shader/src/dxil.rs` where `IrInstruction::BinOp` and `IrInstruction::Cast` called `llvm_ty_to_spv` instead of `ensure_llvm_ty_to_spv`, silently truncating un-primed `i64`/`f16`/`f64` values to 32-bit `i32`/`f32` when those types were not yet declared. Audited all `llvm_ty_to_spv` call sites across `dxil.rs`, added full lazy `f64` (`double`) lowering alongside `i64` and `f16` (`half`), preserved strict capability gating for pure 32-bit shaders, tightened `validate_spirv` to enforce `OpCapability Float64` and `OpCapability Int64`, fixed a pre-existing un-gated `OpTypeFloat 64` emission in `dx12u_spirv.rs` caught by that validator check, and added 8 targeted tests including 2,640 deterministic adversarial fuzz cases.

## Changes Made

1. **`crates/al-shader/src/dxil.rs`**:
   - Added `CAP_FLOAT64` (10), `t_f64: Option<u32>`, `f64_consts: BTreeMap<u64, u32>`, `ensure_f64_type()`, `const_f64_global()`, and `ensure_i16_type()`.
   - Updated `type_bit_width`, `is_float_scalar_ty`, `llvm_ty_to_spv`, `ensure_llvm_ty_to_spv`, `materialize_spv_type`, `materialize_spv_const` (`DoubleBits`, `Data`, `Int`), and `resolve_val_scalar` (`Null`/`Undef`, `Int`, `DoubleBits`) to support `f64` alongside `f16` and `i64`.
   - Made `t_f16` strictly lazy (initialized to `None` instead of eagerly emitting `CAP_FLOAT16` when `LlvmType::Half` appears unused in the module type table).
   - Switched every call site of `llvm_ty_to_spv` outside `ensure_llvm_ty_to_spv` itself to `ensure_llvm_ty_to_spv` (`BinOp`, `Cast`, `Select`, `Phi`, `ExtractVal`, `ExtractElt`, `InsertElt`, `resret_elem_spv_ty`, `resolve_val_scalar`, `materialize_spv_type`, and all `dx.op.*` intrinsics including `loadInput`, `cbufferLoad`, `waveActiveAllEqual`, `waveActiveOp`, `wavePrefixOp`, `waveMultiPrefixOp`, `quadOp`, ray tracing, and ray query ops).
   - Hardened `BinOp` `OP_U_DIV`/`OP_U_MOD` to keep 64-bit `u64` width instead of truncating to `t_u32`.
   - Hardened `Cast` conversion arms 3..=6 (`FPToUI`, `FPToSI`, `UIToFP`, `SIToFP`) to dispatch cleanly across 16-bit, 32-bit, and 64-bit float/int types using `ensure_*`.
   - Hardened `Cmp` (`ICmp`/`FCmp`) to detect 16-bit and 64-bit operand widths from both lowered values and LLVM types on either LHS or RHS and emit the exact width via `ensure_*`.
   - Added native `f64`/`f16` zero fallbacks in `Load`, `AtomicCmpXchg`, and `AtomicRmw`.
   - Updated `DXOP_WAVE_ACTIVE_OP`, `DXOP_WAVE_PREFIX_OP`, and `DXOP_WAVE_MULTI_PREFIX_OP` to recognize `f64` via `is_float_scalar_ty` and support unsigned 64-bit/16-bit wave min/max targets.
2. **`crates/al-shader/src/spirv.rs`**:
   - Added `CAP_FLOAT64` (10) validation enforcing `OpTypeFloat 64 requires OpCapability Float64` and `OpTypeInt 64 requires OpCapability Int64` in `validate_spirv`.
3. **`crates/al-shader/src/hlsl/dx12u_spirv.rs`**:
   - Made `t_f64` lazy via `ensure_f64()` emitting `CAP_FLOAT64` (10) only when `ScalarTy::Double` is used, fixing a pre-existing bug where mesh, amplification, and ray tracing library shaders emitted `OpTypeFloat 64` without `OpCapability Float64` (caught by the new `validate_spirv` check on `entry380`).
4. **`crates/al-shader/tests/entry396_dxil_ensure_i64_f16_f64_types_fuzz.rs`** (8 tests):
   - `entry396_unprimed_i64_zext_add_minimal_no_extra_ops`: Exact Entry #393 reproducer (un-primed `zext i32 -> i64` + `add i64 0x1_0000_0000` with live UAV store), verifying `OpCapability Int64`, `OpTypeInt 64`, `OpUConvert`, 64-bit `OpIAdd`, and exact 64-bit `OpConstant`.
   - `entry396_unprimed_i64_full_alu_cmp_select_phi`: Full `i64` ALU, `icmp`, `select`, `phi`, and `trunc`.
   - `entry396_unprimed_i64_udiv_urem_stay_64bit`: Verifies `OpUDiv` and `OpUMod` stay 64-bit.
   - `entry396_unprimed_f16_arith_cast_cmp_select_phi`: Un-primed `half` casts, arithmetic, `fcmp`, `select`, `phi`, and strict capability gating.
   - `entry396_unprimed_f64_arith_cast_cmp_select_phi`: Un-primed `double` casts, arithmetic with exact 64-bit `OpConstant`, `fcmp`, `select`, `phi`, `fptosi`/`fptoui`/`fptrunc`, and strict capability gating.
   - `entry396_cross_width_f64_i64_f16_casts`: Cross-width `i64 <-> f64`, non-trivial `f64 <-> i64` bitcast round-trip, and `f64 <-> f16` conversions.
   - `entry396_pure_32bit_emits_zero_i64_f16_f64_caps`: Pure 32-bit shader with unused `i64`/`half`/`double` declarations and constants emits zero `Int64`/`Float16`/`Float64` capabilities and zero 16/64-bit types.
   - `entry396_fuzz_2640_dxil_i64_f16_f64_and_mutations`: 880 randomized valid un-primed `i64`/`f16`/`f64`/mixed shaders (verified pre-opt, post-opt, double-opt idempotent via `validate_spirv` + `optimize_spirv_with_stats`, with exact capability assertions) + 1,760 mutated/truncated/bit-flipped/spliced DXIL containers (zero panics; any `Ok` output passes `validate_spirv`).

## Verification

- `cargo fmt --check`: passed
- `cargo clippy -p al-shader --tests -- -D warnings`: passed (0 errors, 0 clippy warnings)
- `cargo test -p al-shader`: **423 passed, 0 failed, 0 ignored** across all 22 test targets (287 unit tests + 136 integration tests across 21 test binaries, including all 8 Entry #396 tests and 2,640 fuzz cases).
  - Earlier suites (lib + 15 integration binaries): 383 passed, 0 failed.
  - Remaining suites (`entry380`, `entry383`, `entry385`, `entry389`, `entry392`, `entry396`): 40 passed, 0 failed.
- Policy check: 0 em dashes, 0 banned words in changed/added files; scope strictly limited to `crates/al-shader/**` and `docs/devlog/entries/0396_shader_dxil_ensure_i64_f16_f64_types_fuzz.md`.
