# Entry #828: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses Completing 100% of `al-loader` (`reloc.rs`, `tls.rs`, `load_config.rs`, `delay_imports.rs`, `delay_import.rs`, `apiset.rs`, and `security.rs`)

**Date:** 2026-12-24
**Branch:** `entry828-m13-harden-al-loader-reloc-tls-cfg-delay-apiset-sec-fuzz`
**Milestone:** M13 (completing 100% deep security and stability hardening coverage across the remaining 7 `al-loader` PE64 parsing modules, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

15 hardening fixes landed across 7 `al-loader` modules:

1. **`crates/al-loader/src/reloc.rs` (1 fix):**
   - Made `apply_base_relocations` atomic on error by pre-validating every relocation entry (unsupported relocation types, signed 32-bit delta bounds for `High`/`HighAdj`/`HighLow`, and `rva + width <= mapped_image.len()`) before mutating `mapped_image`, preventing half-patched image buffers on malformed relocation tables.

2. **`crates/al-loader/src/tls.rs` (3 fixes):**
   - Rejected malformed null-start TLS templates (`start_address_of_raw_data == 0 && end_address_of_raw_data != 0`) in `parse_tls_directory`, `parse_static_tls`, and `parse_static_tls_from_mapped` (blocking RVA 0 / DOS header reads when `image_base == 0`).
   - Enforced that the full TLS raw template span stays within its containing section's virtual `mapped_span()` in `parse_tls_directory` and `parse_static_tls`.
   - Replaced `actual_base.wrapping_add(u64::from(cb_rva))` with `checked_add` in `parse_static_tls_from_mapped` to prevent callback VA wraparound near `u64::MAX`.

3. **`crates/al-loader/src/load_config.rs` (2 fixes):**
   - Added `MAX_LOAD_CONFIG_TABLE_ENTRIES` (1,048,576) and validated all five LoadConfig handler/GuardCF tables (`SEHandlerTable`, `GuardCFFunctionTable`, `GuardAddressTakenIatEntryTable`, `GuardLongJumpTargetTable`, `GuardEHContinuationTable`) in `parse_load_config_slice`, rejecting non-zero counts paired with null table VAs, oversized counts, and `count * stride` `u64` overflow.
   - Added checked RVA conversion helpers `LoadConfig64::va_to_rva` and `LoadConfig64::dynamic_value_reloc_table_rva`.

4. **`crates/al-loader/src/delay_imports.rs` (2 fixes):**
   - Rejected empty delay-import DLL names in `parse_delay_imports_with_backing` and empty Hint/Name symbol names in `parse_delay_int_entries64`.
   - Checked `slot_rva.checked_add(8)` in `parse_delay_int_entries64` so 8-byte Delay IAT slots cannot wrap past `u32::MAX`.

5. **`crates/al-loader/src/delay_import.rs` (3 fixes):**
   - Rejected empty delay-import DLL names in `parse_delay_imports` and empty legacy-VA Hint/Name symbol names in `parse_delay_int_table64`.
   - Rejected `descriptor.iat_rva == 0` in `patch_delay_slot_in_image` so patching slot 0 cannot overwrite offset 0 (`MZ` header) of `mapped_image`.

6. **`crates/al-loader/src/apiset.rs` (2 fixes):**
   - Rejected interior NUL UTF-16LE code units (`0x0000`) in `read_apiset_utf16le` to prevent NUL-smuggled contract, alias, or host DLL names.
   - Rejected API-Set v6 entry, hash, and value tables whose offsets overlap the 28-byte `API_SET_NAMESPACE` header (`< API_SET_V6_HEADER_SIZE`) when their counts are non-zero.

7. **`crates/al-loader/src/security.rs` (2 fixes):**
   - Rejected Security Directory spans in `validate_security_directory_bounds` that overlap any file-backed PE section's raw data on disk.
   - Added canonical, bounds-checked ASN.1/PKCS#7 DER `SEQUENCE` envelope validation (`validate_pkcs7_der_envelope` and `WinCertificate::validate_pkcs7_der_bounds`) rejecting non-SEQUENCE tags, indefinite lengths, >4-octet lengths, non-canonical long-form lengths, and declared lengths exceeding payload bounds.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 11 integration tests (7 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics) in `crates/al-loader/tests/entry828_loader_reloc_tls_cfg_delay_apiset_sec_fuzz_hardening.rs`:

- `entry828_reloc_atomic_apply_oob_invalid_block_size_highadj_and_aslr`
- `entry828_tls_null_start_section_span_overflow_va_underflow_and_callback_wrap`
- `entry828_load_config_size_truncation_table_counts_null_va_and_rva_helpers`
- `entry828_delay_imports_empty_names_iat_wrap_va_underflow_and_caps`
- `entry828_delay_import_empty_names_null_iat_patch_and_legacy_va`
- `entry828_apiset_v6_header_overlap_interior_nul_odd_utf16_and_cycles`
- `entry828_security_section_overlap_dwlength_loop_and_pkcs7_der_bounds`
- `entry828_fuzz_1000_base_relocations` (1,000/1,000 ok)
- `entry828_fuzz_1000_tls_and_load_config` (1,000/1,000 ok)
- `entry828_fuzz_1000_delay_imports_both_parsers` (1,000/1,000 ok)
- `entry828_fuzz_1000_apiset_schema_and_security_directory` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-loader --test entry828_loader_reloc_tls_cfg_delay_apiset_sec_fuzz_hardening --test entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-loader --test entry828_loader_reloc_tls_cfg_delay_apiset_sec_fuzz_hardening --test entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening -j 4 -- --nocapture`: PASS (11/11 + 9/9).
  - `cargo test -p al-loader --lib -j 4`: PASS (72/72).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-loader --test entry828_loader_reloc_tls_cfg_delay_apiset_sec_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-loader --test entry828_loader_reloc_tls_cfg_delay_apiset_sec_fuzz_hardening -j 2 -- --nocapture`: PASS (11/11).
  - `cargo test -p al-loader --lib -j 2`: PASS (72/72).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-828`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-828`: PASS.
