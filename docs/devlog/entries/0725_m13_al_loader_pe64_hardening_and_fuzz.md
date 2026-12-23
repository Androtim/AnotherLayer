# Entry 0725: M13 Harden `crates/al-loader/` PE64 Loader and x86-64 Decoder + 2x 1,000-Case Fuzz Suites

**Date:** 2026-12-23
**Branch:** `entry725-m13-al-loader-pe64-hardening-and-fuzz`
**Milestone:** M13 (PE64 loader hardening and fuzz verification)

## Summary

Audited all modules under `crates/al-loader/src/` (PE64 headers, section mapping, eager imports, delay-load imports, exports and forwarders, relocations, static TLS, load config, attribute certificates, `.rsrc` directories and payload decoders, `.pdata`/unwind tables, API-Set resolution, and the x86-64 instruction decoder and AMD-ISA rewriter). Fixed pointer-aliasing amplification bombs across imports, delay-load imports, exports, and `.rsrc` directory strings, switched large buffer allocations to fallible `try_reserve_exact` calls, replaced remaining header `saturating_add` checks with `checked_add`, rejected unmatched depth-0 manifest closing tags, guarded the AMD-ISA rewriter against overlapping trampoline ranges, and rejected illegal legacy prefixes before VEX/EVEX. Added targeted edge-case tests and two deterministic 1,000-case fuzz suites in `crates/al-loader/tests/entry725_pe64_hardening_and_fuzz.rs` with zero external crates.

## Key Hardening Fixes

### Import, Delay-Load, Export, and Resource Amplification Guards
- `crates/al-loader/src/lib.rs`: added `MAX_TOTAL_IMPORT_SYMBOLS` (`262_144`) and `MAX_TOTAL_IMPORT_NAME_BYTES` (`16 MiB`) with `charge_import_symbol_budget` and `charge_import_name_bytes` so aliased import descriptors sharing a single thunk table or Hint/Name string cannot amplify a small PE64 file into gigabytes of RAM.
- `crates/al-loader/src/delay_import.rs`: enforced the shared `MAX_TOTAL_IMPORT_SYMBOLS` and `MAX_TOTAL_IMPORT_NAME_BYTES` budgets across both RVA-based and legacy VA-based delay-load descriptors and thunks.
- `crates/al-loader/src/delay_imports.rs`: added `MAX_TOTAL_DELAY_IMPORT_ENTRIES` (`262_144`) and `MAX_TOTAL_DELAY_NAME_BYTES` (`16 MiB`) across `parse_delay_imports_with_backing` and `parse_delay_int_entries64`.
- `crates/al-loader/src/debug_exports.rs`: added `MAX_TOTAL_EXPORT_NAME_BYTES` (`16 MiB`) covering the export DLL name, all `AddressOfNames` symbol strings, and all forwarder strings so aliased string RVAs cannot amplify into hundreds of megabytes.
- `crates/al-loader/src/resources.rs`: added `MAX_RESOURCE_TOTAL_STRING_UNITS` (`262_144`) tracked in `ResourceTraversalBudget` across directory traversals to block cross-directory UTF-16 string aliasing amplification, and rejected unmatched closing XML tags at depth `0` in `parse_manifest_info`.

### Fallible Allocations, Checked Arithmetic, and x86-64 Decoder/Rewriter Safety
- `crates/al-loader/src/lib.rs`: replaced `saturating_add` with explicit `checked_add` for NT header, optional header, and section table bounds in `Pe64Image::parse`, and added `try_alloc_zeroed` (backed by `Vec::try_reserve_exact`) for `map_image_buffer`.
- `crates/al-loader/src/resource_decoders.rs` and `crates/al-loader/src/tls.rs`: switched `decode_bitmap` RGBA8 output allocation and `parse_static_tls` template allocation to `try_alloc_zeroed` so host allocation failure returns a clean `AlError` instead of aborting. Preserved existing `parse_icon_image_info` `i32::MIN` height contract tested by `entry377_pe64_resources_fuzz`.
- `crates/al-loader/src/pdata_isa.rs`: used `try_reserve_exact` for `parse_runtime_functions`, added `ranges_overlap` checks in `rewrite_amd_isa_in_mapped_image` so overlapping trampoline or relay cursors fall back safely to `TrampolineDescriptorOnly`, and tracked `LOCK` (`0xF0`) plus mandatory legacy prefixes (`0x66`, `0xF2`, `0xF3`) so invalid combinations preceding `0xC5`/`0xC4`/`0x62` (VEX/EVEX) return `fallback_1` instead of swallowing bytes after an illegal prefix.

## New Tests (`crates/al-loader/tests/entry725_pe64_hardening_and_fuzz.rs`)
- `hardening_import_symbol_and_name_aliasing_bombs_rejected`: verifies aliased eager imports, aliased delay imports (both parsers), and aliased Hint/Name strings are rejected cleanly.
- `hardening_export_name_and_forwarder_aliasing_bombs_rejected`: verifies aliased export symbol names exceeding `16 MiB` are rejected cleanly.
- `hardening_resource_string_aliasing_and_unmatched_manifest_close_rejected`: verifies unmatched depth-0 closing XML tags and cross-directory UTF-16 `.rsrc` string aliasing exceeding `262_144` units are rejected cleanly.
- `hardening_icon_i32_min_height_and_trampoline_overlap_and_illegal_vex_prefix`: verifies safe `i32::MIN` height handling in `parse_icon_image_info`, overlapping trampoline fallback in `rewrite_amd_isa_in_mapped_image`, and `fallback_1` handling on illegal legacy prefixes before VEX/EVEX.
- `fuzz_1000_pe64_loader_and_tables`: deterministic 1,000-case `SplitMix64` harness mutating a rich synthetic PE64 image plus extreme header boundaries and random byte slices across headers, mapping, relocations, TLS, `.pdata`/unwind, exports, delay imports, load config, security certs, resources, and standalone resource payload decoders with zero panics and bounded mapped memory.
- `fuzz_1000_x64_decoder_and_amd_isa_rewriter`: deterministic 1,000-case `SplitMix64` harness sweeping legacy prefix floods, REX, truncated VEX/EVEX tails, ModR/M/SIB/RIP-relative patterns, AMD-ISA encodings, overlapping/OOB trampoline cursors, and pure-Rust software reference emulators with zero panics.

## Files Changed
- `crates/al-loader/src/lib.rs`
- `crates/al-loader/src/delay_import.rs`
- `crates/al-loader/src/delay_imports.rs`
- `crates/al-loader/src/debug_exports.rs`
- `crates/al-loader/src/resources.rs`
- `crates/al-loader/src/resource_decoders.rs`
- `crates/al-loader/src/tls.rs`
- `crates/al-loader/src/pdata_isa.rs`
- `crates/al-loader/tests/entry725_pe64_hardening_and_fuzz.rs`
- `docs/devlog/entries/0725_m13_al_loader_pe64_hardening_and_fuzz.md`

## Verification
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: PASS (5.19s).
  - `cargo test -p al-loader -j 2`: 126 passed, 0 failed (72 unit tests + 54 integration tests across 11 suites, including 6/6 in `entry725_pe64_hardening_and_fuzz`).
  - `cargo run -p xtask -- policy --root /mnt/d/AnotherLayer-wt-725`: PASS (1360 files scanned).
  - `cargo run -p xtask -- devlog-check --root /mnt/d/AnotherLayer-wt-725`: PASS (48 progress/trace files validated).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-loader -j 2`: 126 passed, 0 failed (72 unit tests + 54 integration tests across 11 suites, including 6/6 in `entry725_pe64_hardening_and_fuzz` in 0.23s).
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-725`: PASS (1361 files scanned).
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-725`: PASS (48 progress/trace files validated).
