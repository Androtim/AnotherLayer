# Entry #713: M14/M15 `al-shader` DXBC/DXIL Bitcode & SM5 Lowering Hardening + Deterministic 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry713-m14-al-shader-dxil-sm5-hardening-and-fuzz`
**Milestone:** M14/M15 (Shader compiler hardening and fuzz verification)

## Summary

Audited `crates/al-shader/src/` (`dxbc.rs`, `dxil.rs`, `dxil_cfg.rs`, and `sm5_spirv.rs`) for memory amplification, unbounded table growth, zero-bit bitstream expansion, and unbalanced control-flow edge cases on untrusted shader inputs. Fixed the real gaps found in DXBC/RDEF/RDAT/SM5 parsing, LLVM 3.7 DXIL bitcode decoding, and SM5 control-flow lowering, then added a deterministic edge-case and 1,000-case fuzz suite in `crates/al-shader/tests/entry713_dxbc_dxil_hardening_fuzz.rs`.

### Hardening Fixes

1. **`crates/al-shader/src/dxbc.rs`:**
   - Added 16 MiB input caps directly on public entrypoints `parse_rdat_subobjects_payload` and `parse_sm5_program`.
   - Capped cumulative chunk payload bytes copied in `parse_dxbc_container` (`MAX_TOTAL_CHUNK_PAYLOAD_BYTES = 32 MiB`) to prevent 64x aliasing amplification when multiple chunk table entries point to the same payload slice.
   - Capped signature table counts (`MAX_SIG_ELEMENTS = 1024`) and RDEF entry/string expansion (`MAX_RDEF_ENTRIES = 8192`, `MAX_RDEF_STRING_BYTES = 4 MiB`) to stop repeated C-string offset amplification.
   - Rejected duplicate RDAT `IndexArrays` parts and capped RDAT record count (`MAX_RDAT_RECORDS = 4096`), export count (`MAX_RDAT_EXPORTS = 65_536`), and cumulative decoded bytes (`MAX_RDAT_DECODED_BYTES = 16 MiB`) to block repeated `GlobalRootSignature` / `LocalRootSignature` and export-list amplification.
2. **`crates/al-shader/src/dxil.rs`:**
   - Added global bitcode stream budgets across `parse_bitcode_stream`, `parse_subblock`, `read_abbreviated_record`, and `UNABBREV_RECORD` (`MAX_TOTAL_BITCODE_OPS = 4_194_304`, `MAX_TOTAL_BLOB_BYTES = 16 MiB`) to close zero-bit amplification via `DEFINE_ABBREV` literals or repeated `Array(Literal(_))` records.
   - Treated `AbbrevOp::Fixed(0)` inside `AbbrevOp::Array` as a zero-bit element (capped at 1,024 entries instead of 262,144), and switched the blob bounds check to `byte_end > end_bits / 8` to avoid multiplication overflow.
   - Enforced `MAX_TYPES` in `MODULE_CODE_GLOBALVAR` (explicit type flag) and `find_or_insert_ptr_type`, `MAX_VALUES` in `MODULE_CODE_ALIAS`/`MODULE_CODE_ALIAS_NEW` and `push_inst_value`, `MAX_BASIC_BLOCKS = 16_384` in `parse_function_block`, `MAX_FUNCTIONS = 1024`, and `MAX_TOTAL_FN_VALUES = 524_288` across module function blocks.
3. **`crates/al-shader/src/sm5_spirv.rs`:**
   - Added `MAX_SM5_CF_DEPTH = 128` for both live and dead control-flow nesting (`if`/`loop`/`switch`) to prevent deep nesting and quadratic `lower_switch` scans.
   - Rejected unterminated `if`/`loop`/`switch` scopes (non-empty `cf_stack` or non-zero `dead_cf_depth`) at the end of `lower_instructions`.

### New Tests (`crates/al-shader/tests/entry713_dxbc_dxil_hardening_fuzz.rs`)

- **12 targeted edge-case tests** covering aliased DXBC chunks, oversized signature tables, RDEF entry and string amplification, duplicate RDAT `IndexArrays` and root-signature amplification, direct >16 MiB SM5/RDAT inputs, unbalanced SM5 control flow and >128-deep nesting, oversized `CUSTOMDATA`, truncated extended opcodes, nested relative operand limits, out-of-range temp registers, >16-deep DXIL subblock nesting, zero-bit `Array(Fixed(0))` and `Array(Literal(_))` amplification, malformed VBR6/blob/abbrev definitions, cyclic metadata and invalid forward references, and >16,384 basic blocks / >1,024 function blocks / >16,384 globalvar types.
- **`fuzz_1000_dxbc_sm5_parse_and_lower`:** Deterministic 1,000-case `splitmix64` mutation and malformed-header harness exercising `parse_sm5_program`, `parse_rdat_subobjects_payload`, `parse_dxbc_container`, `lower_dxbc_to_spirv`, `compile_dxbc_to_spirv`, and `validate_spirv`.
- **`fuzz_1000_dxil_bitcode_and_spirv_lower`:** Deterministic 1,000-case `splitmix64` mutation and crafted bitcode harness exercising `inspect_dxil_library_entries`, `parse_dxbc_container`, `extract_dxil_spirv_bindings_and_wg`, `lower_dxil_container_to_spirv`, and `validate_spirv`.

## Files Changed

- `crates/al-shader/src/dxbc.rs`
- `crates/al-shader/src/dxil.rs`
- `crates/al-shader/src/sm5_spirv.rs`
- `crates/al-shader/tests/entry713_dxbc_dxil_hardening_fuzz.rs`
- `docs/devlog/entries/0713_m14_al_shader_dxil_sm5_hardening_and_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (3.48s).
  - `cargo test -p al-shader -j 2 --test entry713_dxbc_dxil_hardening_fuzz -- --nocapture`: 14 passed, 0 failed (0.41s).
  - `cargo test -p al-shader -j 2 --lib -q`: 293 passed, 0 failed (0.30s).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (46.85s).
  - `cargo test -p al-shader -j 2 --lib -q`: 293 passed, 0 failed (0.09s).
  - `cargo test -p al-shader -j 2 --test entry713_dxbc_dxil_hardening_fuzz -- --nocapture`: 14 passed, 0 failed (0.48s).
  - `cargo run -p xtask -- policy`: `PASS (1347 files scanned under /mnt/d/AnotherLayer-wt-713)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-713)`.
