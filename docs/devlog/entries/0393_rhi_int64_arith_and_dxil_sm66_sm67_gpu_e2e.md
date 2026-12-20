# Entry #393: Live RTX 4060 Ti + WSL Lavapipe Verification for HLSL int64/uint64 Arithmetic and DXIL SM 6.6/6.7 Bitcode

- Date: 2026-12-20
- Branch: `entry393-rhi-int64-arith-and-dxil-sm66-sm67-gpu-e2e` (base `b7cb892`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0393_rhi_int64_arith_and_dxil_sm66_sm67_gpu_e2e.md` only (0 external crates; `crates/al-shader` untouched)

## Summary

Verified Entry #392 natural HLSL 64-bit integer arithmetic and Entry #389 precompiled DXIL SM 6.6 / SM 6.7 bitcode execution live on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `sg_size=32`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `sg_size=8`). Also removed the two temporary Entry #388 HLSL workarounds in `entry388_dxr_intersect_callable_atomic64_dp4a_gpu_e2e.rs` and confirmed all 6 tests pass live on both adapters.

## Changes Made

1. **Removed Entry #388 HLSL workarounds** in [entry388_dxr_intersect_callable_atomic64_dp4a_gpu_e2e.rs](../../../crates/al-rhi/tests/entry388_dxr_intersect_callable_atomic64_dp4a_gpu_e2e.rs):
   - Replaced `(int64_t)0xFFFFFFFDFFFFFFE0ULL` and `(int64_t)0xFFFFFFFEFFFFFFB0ULL` with natural unary negation `-0x0000000200000020LL` and `-0x0000000100000050LL`.
   - Replaced `if/else` literal branches in both `atomic64_buf` and `atomic64_shared` with natural 64-bit ternary `(tid == 0u) ? 0x2FFFFFFFFULL : (0x300000001ULL + (uint64_t)(tid & 3u))`.
2. **Added live GPU E2E suite** [entry393_int64_arith_and_dxil_sm66_sm67_gpu_e2e.rs](../../../crates/al-rhi/tests/entry393_int64_arith_and_dxil_sm66_sm67_gpu_e2e.rs) (5 tests):
   - `entry393_hlsl_int64_uint64_full_arith_gpu_e2e`: Natural HLSL `cs_6_6` compute shader verified bit-exact across 8 lanes x 16 operations against Rust `u64`/`i64` reference: negation with borrow (including `-0x0000000200000020LL`, `lo == 0`, and `i64::MIN`), carry add, borrow sub, 64-bit mul, logical/arithmetic shifts across `[0, 1, 7, 31, 32, 33, 40, 63]`, signed/unsigned comparisons including high-word ties and sign-bit flips, inline and branching ternary, casts (`uint`, `int`, `uint64_t`, `int64_t`, `bool`), small `LL`/`ULL` literal shifts, and `RWStructuredBuffer<uint64_t>` / `RWStructuredBuffer<int64_t>`. Confirms zero `Int64`/`Int64Atomics` capabilities emitted for arithmetic-only shaders.
   - `entry393_dxil_sm66_sm67_dp4a_quad_wave_multiprefix_gpu_e2e`: Precompiled DXIL SM 6.7 compute container executing `dot4AddU8Packed` (164), `dot4AddI8Packed` (163), `quadReadLaneAt` (122), `quadOp` (123: AcrossX/AcrossY/AcrossDiagonal), `quadVote` (222: Any/All), `waveMultiPrefixOp` (166: 32-bit Sum/Xor and 64-bit Sum/Or across even/odd partitions), and `waveMultiPrefixBitCount` (167), all exact on 8 threads across both `sg_size=32` (RTX 4060 Ti) and `sg_size=8` (Lavapipe).
   - `entry393_dxil_sm66_atomic64_binop_and_cas_gpu_e2e`: Precompiled DXIL SM 6.6 compute container running 64-bit `atomicBinOp` (78: Add, UMin, UMax) and `atomicCompareExchange` (79) across 64 threads overflowing past `u32::MAX` (`0x4100000070`, `0x2fffffff0`, `0x300000040`, `0x900000042`, high-word mismatch guard `0x1aaaabbbb`, single winner `wins=1`).
   - `entry393_dxil_sm66_bindless_heap_annotate_and_residency_gpu_e2e`: Precompiled DXIL SM 6.6 compute container using non-uniform `createHandleFromHeap` (218) + chained `annotateHandle` (216) for bindless `rawBufferLoad` / `rawBufferStore`, plus `textureLoad` (66) + `extractvalue ..., 4` + `checkAccessFullyMapped` (71) confirming exact texel values and `resident == 1`. Uses a standard resident RGBA32F texture on RTX 4060 Ti and a real 1-tile reserved sparse 2D image (`create_reserved_resource` + `update_tile_mappings`) on Mesa Lavapipe (vendor `0x10005`), avoiding Lavapipe's known SIGSEGV on `OpImageSparseFetch` against non-sparse images.
   - `entry393_dxil_sm66_call_shader_rt_gpu_e2e`: Precompiled DXIL SM 6.6 ray tracing library (`lib_6_6`) with `RayGenCall` invoking two `Callable` exports (`CallableMulAdd`, `CallableXor`) via `dx.op.callShader` (159), proving Entry #389's `CallableDataKHR` interface preservation live on GPU across all 4 pixels.

No bugs were found in `crates/al-rhi`.

## Follow-Up Finding in `crates/al-shader` (Not Edited Here)

Live RTX 4060 Ti execution caught a real `i64` type-declaration ordering bug in `crates/al-shader/src/dxil.rs`:
- `IrInstruction::BinOp` (line 9929) and `IrInstruction::Cast` (line 10025) call `self.llvm_ty_to_spv(...)` instead of `self.ensure_llvm_ty_to_spv(...)`.
- Because `llvm_ty_to_spv` (line 6445) silently falls back to `self.t_i32` when `self.t_i64` is `None`, any DXIL `i64` `zext` or `add` executed before another instruction declares `t_i64` (such as `atomic64` or `waveMultiPrefixOp.i64`) silently truncates the upper 32 bits (`0x1_0000_0001` becomes `0x0000_0001`).
- In `entry393_dxil_sm66_sm67_dp4a_quad_wave_multiprefix_gpu_e2e`, a single leading `waveMultiPrefixOp.i64` call on a direct `i64` constant primes `t_i64`/`t_u64` until `al-shader` switches lines 9929 and 10025 to `ensure_llvm_ty_to_spv`.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `sg_size=32`):
  - `entry388_` (workarounds removed): **6 passed, 0 failed, 0 skipped** (0.89s)
  - `entry393_`: **5 passed, 0 failed, 0 skipped** (0.67s)
  - `entry386_` regression: **4 passed, 0 failed, 0 skipped** (0.58s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `sg_size=8`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry388_` (workarounds removed): **6 passed, 0 failed, 0 skipped** (0.42s)
  - `entry393_`: **5 passed, 0 failed, 0 skipped** (0.14s) (0.14s)
  - `entry386_` regression: **4 passed, 0 failed, 0 skipped** (0.15s)
- Formatting & lint:
  - `cargo fmt --check`: passed
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed (0 errors, 0 clippy warnings)
