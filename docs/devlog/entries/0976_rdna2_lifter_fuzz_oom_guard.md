# Entry #976: Fix RDNA2 Lifter Infinite-Loop OOM in `entry773_rdna2_spv_opt_spirv_val_fuzz_hardening`

**Date:** 2027-01-02
**Branch:** `fix/entry976-entry773-rdna2-oom-fuzz`
**Milestone:** Shader Compiler Hardening & CI Reliability

## Root Cause

CI run `53233969031` aborted in `fuzz_rdna2_decode_and_lift_1000_cases` with a multi-gigabyte OOM (`memory allocation of 25769803776 bytes failed` / `STATUS_STACK_BUFFER_OVERRUN`). Reproducing with `RUST_BACKTRACE=1` pinpointed `ShaderModule::push_op` inside `emit_load_unaligned_u32_at_byte_addr`, called from `lift_rdna2_to_ir_with_inputs_and_vs_stride` in `crates/al-shader/src/ir.rs`.

Inside the basic-block instruction loop (`while insn_idx < end`), `insn_idx += 1` was performed at the bottom of the loop. Both unaligned buffer-load fast paths (`is_unaligned_vs_fetch` and `is_unaligned_offen_load`) ended with a bare `continue;` without incrementing `insn_idx`, trapping the lifter in an infinite loop that appended IR instructions until memory exhaustion whenever a shader hit an unaligned vertex fetch or unaligned `MUBUF` `offen` load.

## Fix

1. **Advance instruction cursor at loop entry (`crates/al-shader/src/ir.rs`):**
   - Refactored `while insn_idx < end` in `lift_rdna2_to_ir_with_inputs_and_vs_stride` to capture `let cur_insn_idx = insn_idx; insn_idx += 1;` immediately at the top of the loop, pass `cur_insn_idx` to lookahead helpers (`match_wave64_fadd_dpp_reduction`, `is_sgpr_used_as_descriptor_after`), and remove manual pre-`continue` / bottom-of-loop `insn_idx += 1` increments.
   - Any `continue;` inside the instruction-lifting loop now advances to the next instruction structurally and cannot re-execute the current instruction.

2. **Regression coverage (`crates/al-shader/tests/entry773_rdna2_spv_opt_spirv_val_fuzz_hardening.rs`):**
   - Added `regression_rdna2_lifter_unaligned_vs_fetch_and_offen_load_advance_cursor` to directly test both an unaligned Vertex-stage `buffer_load_dword` (`is_unaligned_vs_fetch`) and an unaligned `MUBUF` `offen=true, idxen=false` load (`is_unaligned_offen_load`) end-to-end through lifting, CFG structurization, SPIR-V emission, and `validate_spirv`.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry773_rdna2_spv_opt_spirv_val_fuzz_hardening -j 3`: PASS (10 passed, 0 failed).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS (316 passed, 0 failed).
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry773_rdna2_spv_opt_spirv_val_fuzz_hardening -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
