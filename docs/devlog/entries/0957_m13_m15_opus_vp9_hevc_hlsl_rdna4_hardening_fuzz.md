# Entry #957: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for Opus/VP9/HEVC/Container/VFS + HLSL/DXBC/RDNA Compiler

**Date:** 2027-01-01
**Branch:** `feat/entry957-m13-m15-opus-vp9-hevc-hlsl-rdna4-fuzz`
**Milestone:** M13/M15 (Deep hardening of real 1 MiB stack-overflow, unbounded recursion, and integer-overflow/shift bugs across `al-hle` media/container/VFS/Async I/O modules and the `al-shader` HLSL/DXBC/RDNA compiler, paired with 2,400 deterministic adversarial fuzz cases executing on explicit 1 MiB worker thread stacks with `RUST_MIN_STACK` unset)

## Summary

1. **Real Bugs Fixed in `crates/al-shader/src/hlsl/` (HLSL Compiler & Lowering):**
   - **Unbounded user-function inline recursion 1 MiB stack overflow (`crates/al-shader/src/hlsl/lower.rs`):** `Lowerer::eval_user_call` had no inline call depth guard (unlike `eval_struct_method_impl`), so direct or mutually recursive HLSL functions overflowed the stack with `SIGABRT` on a 1 MiB worker thread. Added an explicit inline call depth guard (`>= 8`) to `eval_user_call` and tightened `eval_struct_method_impl` (from `32` to `8`) and `Dx12uSpirvCompiler` (`crates/al-shader/src/hlsl/dx12u_spirv.rs`, from `16` to `8`), since gdb backtraces confirmed ~80 KiB per recursive inline level in debug builds (~13 levels overflowed 1 MiB).
   - **Unbounded expression/statement lowering recursion 1 MiB stack overflow (`crates/al-shader/src/hlsl/lower.rs`, `crates/al-shader/src/hlsl/dx12u_spirv.rs`):** `parser.rs` permits binary expression chains up to `MAX_CHAIN_DEPTH = 256`, which build left-skewed AST trees, while `Lowerer::eval_expr`/`lower_stmt` and `Dx12uSpirvCompiler::emit_expr`/`emit_stmt` had no lowering recursion depth limit. On a 1 MiB debug stack, a chain of ~38 binary operations overflowed the stack inside `eval_expr -> eval_binary` (confirmed via `gdb`). Added leak-proof `eval_depth` guards (`MAX_LOWER_DEPTH = 24`) to both `Lowerer` (`eval_expr`, `lower_stmt`) and `Dx12uSpirvCompiler` (`emit_expr`, `emit_stmt`).

2. **Real Bugs Fixed in `crates/al-hle/src/` (HEVC & VP9 Codecs):**
   - **HEVC CABAC residual `sum_abs` & `base_level + rem` `i32` overflow (`crates/al-hle/src/mfplat_hevc.rs`):** `decode_coeff_abs_level_remaining` can return values up to `0x4200_001F` (~1.1B), allowing `base_level + rem` and `sum_abs += abs_level` across a 4x4 sub-block to overflow `i32` in debug builds. Replaced with `saturating_add` and hardened `tq_bypass` residual addition (`p.saturating_add(coeffs[...])`).
   - **HEVC dequantization QP shift guard & MV delta overflow hardening (`crates/al-hle/src/mfplat_hevc.rs`):** Clamped `qp` to `-12..=87` inside `dequant_itransform_add` so `<< q_div` / `>> neg_sh` cannot shift-overflow on corrupted QP deltas; switched MV predictor additions (`mvp.x + mvd_x`) to `wrapping_add` before `i16` truncation; and switched deblocking boundary-strength MV difference checks `(mv_p - mv_q).abs()` to `saturating_sub(...).unsigned_abs()`.
   - **VP9 MV `i32::MIN` `.abs()` panic, tile-log2 shift guard, and rounding overflow hardening (`crates/al-hle/src/mfplat_vp9.rs`):** Replaced `delta[i].abs()` in `use_mv_hp` with `delta[i].unsigned_abs()`, added `< 16` loop bounds to `min_log2`/`max_log2` shifts in `read_tile_info`, and guarded `round2`/`round2_i32` against shift and addition overflow.

3. **Audited Modules (Zero Panics Found Under Adversarial Stress):**
   - Audited `mfplat_opus.rs`, `mfplat_opus_celt.rs`, `mfplat_opus_silk.rs`, `mfplat_demux.rs`, `mfplat_ebml.rs`, `async_io.rs`, `vfs.rs`, `hlsl/preproc.rs`, `hlsl/parser.rs`, `hlsl/sm5_emit.rs`, `dxbc.rs`, `sm5_spirv.rs`, and `rdna2.rs`.

4. **Deterministic 1 MiB Stack Fuzzing Suites:**
   - `crates/al-hle/tests/entry957_opus_vp9_hevc_vfs_fuzz.rs`: 1,200 deterministic malformed/adversarial inputs on an explicit 1 MiB worker thread stack covering Opus (SILK/Hybrid/CELT + mutated OpusHead), VP9 (Profile 0/2 keyframes, superframes, mutated vpcC), HEVC (VPS/SPS/PPS/IDR CABAC bypass runs, mutated hvcC), MP4/Y4M nested-box demuxing, WebM/Matroska EBML lacing/VINT demuxing, VFS path/wildcard/seek boundaries, and Async I/O IOCP/overlapped/cancel boundaries.
   - `crates/al-shader/tests/entry957_hlsl_dxbc_rdna4_fuzz.rs`: 1,200 deterministic malformed/adversarial inputs on an explicit 1 MiB worker thread stack covering HLSL preprocessor/parser/lowerer/SM5/DX12U-SPIRV codegen (direct/mutual recursion, recursive struct methods, `#if` arithmetic edges, deep nesting/chains, cyclic structs, random token soup), DXBC/SM5/RDEF/RDAT/RTS0/PSV0 container parsing & lowering, and RDNA machine-word decoding + IR lifting + SPIR-V compilation.

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry957_opus_vp9_hevc_vfs_fuzz -j 3`: PASS (1 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo test -p al-shader --lib -j 3`: PASS (295 passed, 0 failed, 0 ignored).
  - `cargo test -p al-shader --test entry957_hlsl_dxbc_rdna4_fuzz -j 3`: PASS (1 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo run -p xtask -j 3 -- policy`: PASS (2,387 files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS (48 progress/trace files validated).
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
