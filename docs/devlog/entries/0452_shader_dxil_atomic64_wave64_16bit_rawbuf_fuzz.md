# Entry #452: Binary DXIL 64-bit Atomics, SM 6.6 16/64-bit Wave Parity, Raw Buffer Audit, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry452-shader-dxil-sm66-atomics64-mesh-msaa-wave-spvopt-fuzz` (base `70c574d`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0452_shader_dxil_atomic64_wave64_16bit_rawbuf_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Hardened binary DXIL SM 6.6 64-bit atomic lowering (`dx.op.atomicBinOp`, `dx.op.atomicCompareExchange`, and groupshared TGSM `atomicrmw`/`cmpxchg`) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5` with strict validation and `OpCapability Int64` / `Int64Atomics` gating. Added full SM 6.6 64-bit (`int64_t`, `uint64_t`, `double`) and 16-bit (`int16_t`, `uint16_t`, `float16_t`) Wave intrinsic parity across `intrinsics.rs`, `sm5_spirv.rs`, and `dx12u_spirv.rs` (including introducing `ScalarTy::Float16` in the HLSL frontend so `float16_t` emits native `OpCapability Float16` strictly only when used). Audited binary DXIL 16-bit and 64-bit `rawBufferLoad`, `rawBufferStore`, `bufferLoad`, and `bufferStore`, fixing a real `double` truncation bug on stores, typed 64-bit element stride, zero-mask capability gating, and odd byte-offset validation. Added [entry452_dxil_atomic64_wave64_16bit_rawbuf_fuzz.rs](../../../crates/al-shader/tests/entry452_dxil_atomic64_wave64_16bit_rawbuf_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **Binary DXIL SM 6.6 64-bit atomics hardening (`dxil.rs`)**:
   - Hardened `DXOP_ATOMIC_BINOP` to require at least 7 arguments, require a constant opcode in `0..=8` (instead of silently defaulting to `IAdd` or `Exchange`), and return explicit errors for missing bindless heaps, missing UAV bindings, or unresolved UAV handles.
   - Aligned bindless `is_raw` detection in both `DXOP_ATOMIC_BINOP` and `DXOP_ATOMIC_CMP_XCHG` to honor `raw_kind == 11` (raw) and `raw_kind == 12` (structured).
   - Rejected unsupported LLVM `atomicrmw` opcodes (such as `nand` = 4) in `IrInstruction::AtomicRmw` instead of silently lowering to `OpAtomicExchange`.
   - Verified `OpCapability Int64` (11) and `OpCapability Int64Atomics` (12) gating across `RWByteAddressBuffer`, `RWStructuredBuffer`, and groupshared TGSM (`SC_WORKGROUP` with `SCOPE_WORKGROUP`, storage buffers with `SCOPE_DEVICE`) in `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`, plus explicit `CAP_INT64` on 64-bit image atomic paths. Note: core SPIR-V uses `Capability::Int64Atomics` (12) for both buffer and shared/workgroup 64-bit integer atomics; there is no separate `Int64AtomicsShared` capability in the SPIR-V specification.

2. **HLSL SM 6.6 64-bit and 16-bit Wave intrinsic parity (`ast.rs`, `parser.rs`, `dxbc.rs`, `sm5_emit.rs`, `lower.rs`, `intrinsics.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Added `ScalarTy::Float16` for `float16_t` (keeping `half` and `min16float` mapped to `ScalarTy::Float` for SM5 compatibility), with conversions (including `(ScalarTy::Float, ScalarTy::Float)` moves in `lower.rs` when widening/narrowing `float16_t`), binary ops, `abs`/`sign`, and `OP_F32TOF16` + `OP_F16TOF32` narrowing in SM5 lowering.
   - Added dedicated SM6.6 wave opcodes (`0x3A0..=0x3CB`) in `dxbc.rs`, `sm5_emit.rs`, `intrinsics.rs`, and `sm5_spirv.rs` for 64-bit (`int64_t`, `uint64_t`, `double`) and 16-bit (`int16_t`, `uint16_t`, `float16_t`) `WaveActiveBitAnd/Or/Xor`, `WavePrefixSum/Product`, `WaveActiveMin/Max/Sum/Product`, and `WaveReadLaneFirst/At`.
   - Added strict lazy capability helpers (`ensure_f16_type`, `ensure_i16_type`, `ensure_u16_type` in `sm5_spirv.rs` and `ensure_f16` in `dx12u_spirv.rs`) so `Int64`, `Float64`, `Int16`, and `Float16` are emitted strictly only when used.
   - Fixed `dx12u_spirv.rs` wave arithmetic classification to recognize `ScalarTy::Float16` and `ScalarTy::Int16`, reject `Bool`/`Void` in arithmetic wave ops, and reject non-integer types in `WaveActiveBitAnd/Or/Xor` with `X3017`.

3. **Binary DXIL 16-bit and 64-bit buffer load/store audit (`dxil.rs`)**:
   - Fixed `DXOP_BUFFER_STORE` / `DXOP_RAW_BUFFER_STORE` element-width detection to include `LlvmType::Double` (previously `double` stores were silently treated as 32-bit at stride 4 instead of 64-bit at stride 8).
   - Fixed typed buffer (`shape == Some(10)`) 64-bit load/store stride to use `stride_words.max(2)`.
   - Handled `load_mask == 0` early in `DXOP_BUFFER_LOAD` / `DXOP_RAW_BUFFER_LOAD` so zero-masked `half` loads do not emit unused `CAP_INT16` or any `OpLoad`.
   - Rejected odd constant sub-dword byte offsets on 16-bit `rawBufferLoad` / `rawBufferStore` instead of silently masking off bit 0.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry452_dxil_atomic64_wave64_16bit_rawbuf_fuzz.rs`:
  - `entry452_dxil_atomic64_all_targets_and_stages` (`cs_6_6`, `ps_6_6`, `ms_6_5`, `lib_6_5`; all 9 `atomicBinOp` opcodes + `atomicCompareExchange` + TGSM `atomicrmw`/`cmpxchg`; strict gating + 5 negative validation cases)
  - `entry452_dxil_rawbuf_and_buffer_load_16bit_64bit_audit` (`double` 2-word store fix, `i64` buffer load/store stride, zero-mask `half` gating, odd byte-offset rejection, aligned `half4` packing)
  - `entry452_hlsl_wave_64bit_and_16bit_parity_all_stages` (all 5 stages `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; `int64_t`/`uint64_t`, `double`, `int16_t`/`uint16_t`, `float16_t`, `WavePrefixCountBits`, baseline gating, and `X3017` negative checks)
  - `entry452_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: 519 existing tests PASS + 4 new Entry #452 tests (including 2,640 fuzz cases) PASS (**523 passed, 0 failed, 0 ignored**)
