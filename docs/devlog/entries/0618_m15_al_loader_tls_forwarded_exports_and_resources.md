# Entry 0618: M15 `al-loader` Hardening for TLS Callbacks, Forwarded Exports, High-VA `DIR64` Relocations, and PE Resources

## Summary
Audited `crates/al-loader/` across four real-world Win64 PE32+ loader areas (`tls.rs`, `debug_exports.rs`, `reloc.rs`, and `resources.rs`), tightened forwarder string validation, and added a dedicated verification suite in `crates/al-loader/tests/entry618_tls_forwarders_reloc_resources.rs`.

## Findings & Fix
- **Forwarded export validation (`crates/al-loader/src/debug_exports.rs`):** `parse_forwarder_string` previously checked for empty fields, missing dots, whitespace, and control characters, but accepted non-ASCII UTF-8 characters. Updated it to reject any non-ASCII forwarder string cleanly with `ErrorKind::ParseError`.
- **Other audited paths:**
  - `tls.rs`: Zero-terminated callback list scanning (capped at `MAX_TLS_CALLBACKS = 1024`), `AddressOfIndex` bounds checks, template sizing and zero-fill, and post-relocation `parse_static_tls_from_mapped` all handled edge cases without panicking.
  - `reloc.rs`: 64-bit `DIR64` delta math handles both high-VA (`> 4 GiB`) positive rebases and negative deltas below `ImageBase`, rejects `HIGHLOW` overflows with `ErrorKind::InvalidInput`, rejects unknown relocation types with `ErrorKind::Unsupported`, and safely allows unaligned `DIR64` fixups (such as `movabs` immediates).
  - `resources.rs`: 3-level `.rsrc` traversal rejects cycles at every directory level via ancestor tracking, enforces depth (`MAX_RESOURCE_TREE_DEPTH = 4`) and entry caps, validates `IMAGE_RESOURCE_DATA_ENTRY` bounds with checked arithmetic, and rejects malformed UTF-16LE names.

## New Tests
Added `crates/al-loader/tests/entry618_tls_forwarders_reloc_resources.rs` (5 tests) covering:
1. Multiple TLS callbacks, zero-terminated list, template sizing, `AddressOfIndex` installation, per-thread slot materialization, and post-relocation high-VA parsing.
2. Unterminated TLS callback tables (section-end truncation and exceeding 1024 entries), out-of-bounds callback VAs, inverted template ranges, and out-of-bounds `AddressOfIndex`.
3. Export forwarders (`DLLName.FuncName`, dotted DLL names, `DLLName.#Ordinal`), rejection of malformed/non-ASCII/unterminated forwarders and header-interior RVAs, ordinal base bias and overflow, and case-insensitive cyclic forwarder chains.
4. High-VA (`0x0000_7FF6_8000_0000`) and negative-delta (`0x0000_0000_8000_0000`) `DIR64` relocations, unaligned `DIR64` fixups, `ABSOLUTE` padding, `HIGHLOW` overflow, unknown relocation codes, out-of-bounds/wrapping RVAs, and truncated `HIGHADJ`.
5. Nested 3-level `.rsrc` trees with string-named types/entries, case-insensitive lookup with `LANG_NEUTRAL` fallback, cyclic subdirectory rejection, `u32` wrap/out-of-bounds payload rejection, truncated data entries, and unpaired UTF-16LE surrogates.

## Verification
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-loader -q`: 111 passed, 0 failed (68 unit tests, 5 new `entry618` tests, 38 existing integration/fuzz tests).
  - `cargo run -p xtask -- policy`: PASS (1205 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
