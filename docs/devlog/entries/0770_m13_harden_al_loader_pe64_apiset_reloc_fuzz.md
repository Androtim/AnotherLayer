# Entry 0770: M13 Harden al-loader PE64, Imports/Relocs/TLS, and API-Set v6 + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry770-m13-harden-al-loader-pe64-apiset-reloc-fuzz`
**Milestone:** M13 (Complete hardening of `crates/al-loader`, the primary PE64/COFF/API-Set entrypoint)

## Summary

Audited all 12 source files in `crates/al-loader/src/` covering DOS/COFF/PE32+ header parsing, section mapping, imports, exports and forwarders, delay-load imports, base relocations, static TLS, `.pdata` exception unwinding and AMD-ISA rewriting, load config, security certificates, resources and resource decoders, and API-Set v6 resolution. Fixed real edge-case bugs across section virtual-span overlap validation, ASLR base selection near `u64::MAX`, resource RVA-to-section matching, wrapping `u32` section spans in TLS and `.pdata`, fallible allocations on large tables, and chained/cyclic API-Set overrides. Added a hardened, zero-dependency binary Windows API-Set v6 schema parser (`parse_apiset_v6_schema`) and a new test suite with 6 targeted regression tests plus three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total cases).

## Key Hardening Fixes

### PE64 Mapping & Header Allocation (`crates/al-loader/src/lib.rs`)
- Fixed `Pe64Image::map_image_buffer` so overlapping virtual section checks cover every section's full virtual span, including zero-initialized BSS tails (`virtual_size > size_of_raw_data`) and pure BSS sections (`size_of_raw_data == 0`). Previously, overlap detection only checked file-backed copy ranges (`copy_plans`), allowing BSS tails or pure BSS sections to overlap neighboring sections.
- Replaced infallible `Vec::with_capacity(sec_count)` with fallible `try_reserve_exact(sec_count)` when allocating parsed section headers.

### API-Set v6 Resolver & Binary Schema Parser (`crates/al-loader/src/apiset.rs`)
- Hardened `ApiSetResolver::resolve` with bounded multi-hop override chaining (`MAX_APISET_OVERRIDE_HOPS = 8`) and a visited-key cycle guard so chained overrides (`A -> B -> kernelbase.dll`) resolve cleanly while self-loops and cyclic override graphs (`A -> B -> A`) break immediately and fall back to the built-in schema table.
- Fixed `extract_version_tag` to require a non-empty contract prefix before `-l<major>-<minor>-<patch>` so malformed strings like `"-l1-1-0.dll"` return `None`.
- Added a pure-Rust, bounds-checked binary API-Set v6 `.apiset` schema parser (`parse_apiset_v6_schema`, `ApiSetV6Schema`, `ApiSetV6Entry`, `ApiSetV6Value`) with strict caps on entries (`8,192`), values per entry (`64`), total values (`16,384`), and UTF-16LE name lengths (`512` bytes), plus host-aware `.resolve()` and `.into_resolver()` helpers.

### Base Relocations & ASLR (`crates/al-loader/src/reloc.rs`)
- Fixed `choose_aslr_base` when `preferred_base` is near `u64::MAX`: switched upward sliding to `checked_add(slots)` with a downward fallback instead of `saturating_add(slots)`, preserving 64 KiB alignment and guaranteeing a non-zero ASLR slide even at `preferred_base == u64::MAX`.
- Replaced `Vec::with_capacity(entry_count)` with `try_reserve_exact(entry_count)` inside `parse_base_relocations`.

### Resources, Static TLS, `.pdata`, and Exports (`resources.rs`, `tls.rs`, `pdata_isa.rs`, `debug_exports.rs`)
- Fixed a section-mismatch bug in `resources::rva_span_in_pe` by switching directly to `rva_raw_remaining`, ensuring file offset and section remaining length always come from the same matched section even when an earlier section's `pointer_to_raw_data + delta` overflows `u32`.
- Replaced `virtual_address.saturating_add(span)` comparisons in `tls::parse_tls_directory`, `tls::parse_static_tls`, and `pdata_isa::scan_pdata_amd_isa` with exact subtraction checks (`(rva - virtual_address) < span`) so wrapping `u32` section spans cannot falsely match unrelated RVAs.
- Switched TLS mapped template copying (`parse_static_tls_from_mapped`) and export table allocations (`parse_export_directory_with_backing`) to fallible `try_alloc_zeroed` / `try_reserve_exact` paths.

## New Tests

- `crates/al-loader/tests/entry770_al_loader_pe64_apiset_reloc_fuzz_hardening.rs`:
  - `regression_map_image_buffer_rejects_overlapping_bss_tails_and_pure_bss`
  - `regression_choose_aslr_base_near_u64_max_preserves_alignment_and_nonzero_delta`
  - `regression_resources_rva_span_in_pe_ignores_overflowing_earlier_section`
  - `regression_tls_and_pdata_ignore_u32_wrapping_section_spans`
  - `regression_apiset_chained_and_cyclic_overrides_and_empty_version_prefix`
  - `regression_apiset_v6_binary_schema_valid_and_adversarial_rejection`
  - `fuzz_1000_pe64_headers_sections_imports_exports_debug_resources` (1,000 deterministic cases)
  - `fuzz_1000_reloc_tls_delay_load_and_pdata_unwind` (1,000 deterministic cases)
  - `fuzz_1000_apiset_v6_resolver_and_binary_schema` (1,000 deterministic cases)

## Files Changed

- `crates/al-loader/src/apiset.rs`
- `crates/al-loader/src/debug_exports.rs`
- `crates/al-loader/src/lib.rs`
- `crates/al-loader/src/pdata_isa.rs`
- `crates/al-loader/src/reloc.rs`
- `crates/al-loader/src/resources.rs`
- `crates/al-loader/src/tls.rs`
- `crates/al-loader/tests/entry770_al_loader_pe64_apiset_reloc_fuzz_hardening.rs`
- `docs/devlog/entries/0770_m13_harden_al_loader_pe64_apiset_reloc_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-loader --test entry770_al_loader_pe64_apiset_reloc_fuzz_hardening -j 2 -- --nocapture`: PASS (9 passed, 0 failed in 0.12s).
  - `cargo test -p al-loader -j 2`: PASS (135 passed, 0 failed: 72 unit tests + 63 integration tests across 12 test binaries).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-770`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-770`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-loader --test entry770_al_loader_pe64_apiset_reloc_fuzz_hardening -j 2 -- --nocapture`: PASS (9 passed, 0 failed in 0.21s).
  - `cargo test -p al-loader -j 2`: PASS (135 passed, 0 failed: 72 unit tests + 63 integration tests across 12 test binaries).
