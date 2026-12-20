# Entry #443: groupshared 64-bit Atomics, Gather/GatherCmp Parity, DXIL Bindless/WMP Hardening, and 2,640 Fuzz Cases

- Date: 2026-12-20
- Branch: `entry443-shader-groupshared-atomic64-gather-parity-dxil-bindless-fuzz` (base `14860e8`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0443_shader_groupshared_atomic64_gather_dxil_bindless_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Completed strict 64-bit `groupshared` atomic support and capability gating across `cs_6_6`, `ms_6_5`, and `as_6_5`, brought `dx12u_spirv.rs` and `sm5_spirv.rs` to full `Gather*` / `GatherCmp*` parity (including dynamic offsets, 4-offset `ConstOffsets`, and sparse residency status), hardened binary DXIL `cs_6_6` / `ps_6_6` lowering for bindless handle selection and `f64` `WaveMultiPrefix*`, and added [entry443_groupshared_atomic64_gather_dxil_bindless_fuzz.rs](../../../crates/al-shader/tests/entry443_groupshared_atomic64_gather_dxil_bindless_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **`groupshared` 64-bit atomics and strict capability gating (`intrinsics.rs`, `dx12u_spirv.rs`)**:
   - Verified all 9 operations (`InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`, `InterlockedAnd64`, `InterlockedOr64`, `InterlockedXor64`, `InterlockedExchange64`, `InterlockedCompareExchange64`, `InterlockedCompareStore64`) on `groupshared` `uint64_t` and `int64_t` scalars, arrays, and mixed 32/64-bit struct fields across `cs_6_6`, `ms_6_5`, and `as_6_5`.
   - Added minimum argument checks before indexing `args` in `dx12u_spirv.rs` for `Interlocked*` / `Interlocked*64`.
   - Rejected `*64` atomic calls targeting non-64-bit variables with `X3025` in both `intrinsics.rs` and `dx12u_spirv.rs`, and gated `OpCapability Int64` and `OpCapability Int64Atomics` strictly on actual 64-bit integer atomic usage.

2. **Full `Gather*` and `GatherCmp*` parity (`dxbc.rs`, `sm5_emit.rs`, `intrinsics.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Added internal SM5 extension opcodes (`SM5_OP_SPARSE_GATHER4_PO`, `SM5_OP_SPARSE_GATHER4_PO_C`, `SM5_OP_GATHER4_CONST_OFFSETS`, `SM5_OP_GATHER4_CONST_OFFSETS_C`, `SM5_OP_SPARSE_GATHER4_CONST_OFFSETS`, `SM5_OP_SPARSE_GATHER4_CONST_OFFSETS_C`) so `intrinsics.rs` and `sm5_spirv.rs` preserve dynamic offsets combined with sparse residency status as well as 4-offset constant overloads (`IMAGE_OPERAND_CONST_OFFSETS`).
   - Added `Gather4*` / `SparseGather4*` variants to `sm5_spirv.rs` sampler-array scanning, and emitted `OpCapability ImageGatherExtended` and `OpCapability SparseResidency` only when used.
   - Upgraded `dx12u_spirv.rs` `Gather*` / `GatherCmp*` (all 10 methods) across `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray` to match `sm5_spirv.rs`: optional `const int2` offset (`ConstOffset`), dynamic `int2` offset (`Offset` + `ImageGatherExtended`), 4-offset constant overload (`ConstOffsets` + `ImageGatherExtended`), and optional residency `out uint status` (`OpImageSparseGather` / `OpImageSparseDrefGather` + `SparseResidency`).

3. **Binary DXIL `cs_6_6` and `ps_6_6` hardening (`dxil.rs`)**:
   - Fixed `IrInstruction::Select` for `BindlessHandle` pairs (`ResourceDescriptorHeap` / `SamplerDescriptorHeap`) by emitting `OpSelect` on heap indices, propagating `non_uniform = nu_t || nu_f`, and routing index lookups through `bindless_idx_overrides` in `resolve_val_scalar`.
   - Fixed `DXOP_WAVE_MULTI_PREFIX_OP` and `emit_wave_multi_prefix_word_loop` to preserve `f64` (`double`) precision (identity constants and `OpFAdd`/`OpFMul`) instead of truncating `double` values to `f32`.
   - Audited and verified binary DXIL `cs_6_6` and `ps_6_6` lowering for `Texture2D.Gather*` / `GatherCmp*` with constant/dynamic offsets and sparse residency (`checkAccessFullyMapped`) over bindless handles.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry443_groupshared_atomic64_gather_dxil_bindless_fuzz.rs`:
  - `entry443_groupshared_atomic64_all_9_ops_and_cap_gating` (all 9 ops on scalars, arrays, and mixed structs across `cs_6_6`, `ms_6_5`, and `as_6_5`; strict `Int64`/`Int64Atomics` gating; `X3025` rejection on 32-bit targets)
  - `entry443_gather_and_gathercmp_full_parity_all_backends` (all 10 methods across `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray` in `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5` with plain, const, dynamic, 4-offset, and sparse residency forms; cap gating on plain gathers)
  - `entry443_binary_dxil_cs66_ps66_bindless_wmp_gather` (binary DXIL `cs_6_6` and `ps_6_6` containers with bindless heap `select`, `NonUniform` propagation, sparse `Gather*`/`GatherCmp*` with dynamic and const offsets, and `WaveMultiPrefix*` across `f32`, `f64`, `f16`, `i64`, and bit count, asserting true 64-bit `OpFAdd`/`OpFMul`)
  - `entry443_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`; validated pre-opt, post-opt, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **510 passed, 0 failed, 0 ignored** (37 test binaries + 0 doctests)
