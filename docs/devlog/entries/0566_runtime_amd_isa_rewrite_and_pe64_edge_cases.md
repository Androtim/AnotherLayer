# Entry 0566: AMD-Only ISA Rewrite Audit and PE64 Loader Edge-Case Hardening

- **Date:** 2026-12-22
- **Phase / Milestone:** Phase 2 / Runtime (`al-runtime`) and Loader (`al-loader`)
- **Branch:** `entry566-runtime-amd-isa-rewrite-and-pe64-loader-edge-cases`
- **External crates added:** 0

## What Changed

We audited the eager `.pdata` AMD-only x86-64 instruction scanner/rewriter (`crates/al-loader/src/pdata_isa.rs`, invoked by `crates/al-runtime/src/binder.rs` before W^X page locking) and the PE64 parser (`crates/al-loader/src/lib.rs`, `reloc.rs`, `tls.rs`, `apiset.rs`, `delay_import.rs`, `delay_imports.rs`).

1. **VEX 0-operand instruction length fix (`pdata_isa.rs`):**
   - `decode_vex_or_evex` previously called `finish_modrm` unconditionally after reading the VEX opcode byte. For `VZEROUPPER` (`C5 F8 77`) and `VZEROALL` (`C5 FC 77`), which have no ModR/M byte, the decoder consumed bytes from the next instruction and could jump mid-instruction right past a following `CLZERO` or `EXTRQ`.
   - Fixed `decode_vex_or_evex` to return `simple_len(bytes, op_pos + 1)` when `map == 1 && op == 0x77`.
2. **`CLZERO` lowering stub flag and direction-flag safety (`pdata_isa.rs`):**
   - On Intel CPUs, `CLZERO` is rewritten to a trampoline stub that zeroes 64 aligned bytes using `rep stosq`. Previously the stub omitted `pushfq`/`popfq` and `cld`, so it clobbered `RFLAGS` and would walk backwards out of the cache line if `DF=1`.
   - Updated `build_lowering_stub` for `AmdIsaDetail::Clzero` to emit `pushfq; push rax; push rcx; push rdi; cld; ...; pop rdi; pop rcx; pop rax; popfq; ret` for both normal and `addr32_override` forms.
3. **Legacy prefix and 1-byte opcode decoding (`pdata_isa.rs`):**
   - Tracked `0xF3` (`has_f3`) explicitly so `F3 0F 78`/`F3 0F 79` cannot be misclassified as `EXTRQ`/`INSERTQ`.
   - Added `0x6C..=0x6F` (`INS*`/`OUTS*`), `0xEC..=0xEF` (`IN`/`OUT`), and `0x8C` (`MOV r/m16, Sreg`) to `decode_one_byte_opcode` to avoid unnecessary 1-byte fallback steps.
4. **PE64 import string section-bounds clamping (`lib.rs`):**
   - `parse_imports` and `parse_thunk_table64` previously translated `name_rva` / `hint_name_rva` with `rva_to_offset` and read across the full file slice, allowing an unterminated string at the end of a section to bleed into the next section.
   - Clamped both reads to `rva_raw_remaining` bounds (matching `delay_import.rs` and `delay_imports.rs`).
5. **W^X and repeated-trap audit (`binder.rs` + `pdata_isa.rs`):**
   - Confirmed `binder.rs` runs `rewrite_amd_isa_in_mapped_image` before `mapped.finalize_wx_protections`, preserving strict W^X (`wx_violations=0`).
   - Confirmed every applied rewrite strategy (`InlineNop`, `InlinePauseNop`, `DirectCallTrampoline`, `ShortJumpRelayTrampoline`) replaces the AMD-only opcode cleanly so a second scan finds 0 remaining AMD-ISA sites (no repeated `#UD`/`SIGILL` traps on Intel CPUs).

## Tests Added

- `crates/al-loader/src/pdata_isa.rs`:
  - `vzeroupper_and_vzeroall_do_not_desync_following_amd_isa`
  - `clzero_lowering_stub_preserves_flags_and_clears_df`
  - `mixed_prefixes_rex_sib_disp_and_rip_rel_boundary_safety`
  - `rewrite_amd_isa_is_idempotent_zero_repeated_sites`
- `crates/al-loader/src/lib.rs`:
  - `import_strings_cannot_bleed_past_section_raw_bounds`
  - `malformed_pe64_deterministic_fuzz_no_panics` (1,000 mutated, truncated, and adversarial PE64 buffers across `Pe64Image::parse`, `map_image_buffer`, `parse_base_relocations`, `parse_runtime_functions`, `parse_tls_directory`, `parse_delay_imports_table`, `parse_exports`, and `scan_pdata_amd_isa`, zero panics)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):**
  - `cargo fmt --all -- --check`: pass.
  - `cargo clippy -p al-loader -p al-runtime --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-loader -j 2`: 68/68 lib tests pass, all 7 integration suites pass.
  - `cargo test -p al-runtime --lib -j 2`: 68 passed, 0 failed, 1 ignored.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run after writing this entry.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):**
  - `cargo clippy -p al-loader -p al-runtime --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-loader -j 2`: 68/68 lib tests pass (including all 4 new AMD-ISA tests and both new PE64 tests), all 7 integration suites pass.
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 2`: 1/1 pass.
