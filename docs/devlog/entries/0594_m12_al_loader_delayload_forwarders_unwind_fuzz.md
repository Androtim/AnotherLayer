# Entry 594: M12/M15 `al-loader` PE64 Depth: Delay-Load Atomicity, Forwarder/Unwind Edge Cases, and 2,000-Case Adversarial Fuzzing

**Date:** 2026-12-22
**Branch:** `entry594-m12-al-loader-delayload-forwarders-unwind-fuzz` (from `0d73133`)
**Scope:** `crates/al-loader/src/delay_import.rs`, `crates/al-loader/src/pdata_isa.rs`, `crates/al-loader/tests/entry594_pe64_delayload_forwarders_unwind_fuzz.rs`, `docs/devlog/entries/0594_m12_al_loader_delayload_forwarders_unwind_fuzz.md`

## Summary

Audited `crates/al-loader/src/` for PE32+ (PE64) parsing, relocation, TLS, export forwarder, delay-load import, and `.pdata` / `UNWIND_INFO` / x86-64 decoder edge cases with zero external crates added. Most paths already enforce checked arithmetic, section raw bounds, cycle detection, and depth caps; two real hardening gaps were found and fixed:

1. **Non-atomic delay-load IAT patching (`crates/al-loader/src/delay_import.rs`):**
   - `patch_delay_slot_in_image` wrote `resolved_address` to `slot_offset` before validating that `descriptor.module_handle_rva` (`phmod`) was in bounds inside `mapped_image`.
   - If a malformed or truncated image had an out-of-bounds `phmod` slot, the call returned an error after already leaving the delay-IAT slot half-mutated.
   - Fix: read and bounds-check `module_handle_rva` before mutating the delay-IAT slot so failed patches leave `mapped_image` untouched.

2. **Missing inverted-range check on indirect `.pdata` entries (`crates/al-loader/src/pdata_isa.rs`):**
   - `resolve_unwind_info_with_offset` follows bit-0 indirect `RUNTIME_FUNCTION` pointers (`unwind_info_rva & 1 != 0`), but did not reject targets where `end_rva < begin_rva` (unlike `parse_runtime_functions` and `parse_unwind_info` `CHAININFO` parsing).
   - Fix: reject indirect `RUNTIME_FUNCTION` records with `end_rva < begin_rva` before continuing indirection resolution.

## Tests Added

Added `crates/al-loader/tests/entry594_pe64_delayload_forwarders_unwind_fuzz.rs` (`#![forbid(unsafe_code)]`) containing:
- Atomic `patch_delay_slot_in_image` regression verifying an out-of-bounds `phmod` leaves the IAT slot unchanged.
- `find_delay_import_slot` checks for `iat_rva == 0`, unaligned offsets, and out-of-range slot indices.
- Export forwarder checks covering `u32::MAX` overflow safety in `is_forwarded_export_rva`, dotted DLL names (`my.mod.v2.dll.TargetSym`), ordinal forwarders (`KERNEL32.#42`), malformed forwarder rejection, and 2-hop cycle rejection (`A -> B -> A`).
- Indirect `RUNTIME_FUNCTION` inverted-range regression, 2-hop `UNW_FLAG_CHAININFO` cycle rejection, multi-slot `UWOP_ALLOC_LARGE` + `UWOP_SAVE_XMM128` + `UWOP_PUSH_NONVOL` decoding, and `UWOP_SET_FPREG` with `frame_register == 0` rejection.
- Baseline parse covering all six audited directories together (Export with forwarder, Import, Delay-Import, Exception `.pdata`/`.xdata`, BaseReloc `.reloc`, TLS callbacks).
- Deterministic 2,000-case adversarial PE64 fuzz suite mutating headers, directory RVAs/sizes, truncations, export/import/delay/TLS/`.pdata`/`.reloc` payloads, x86-64 code bytes, and `UNWIND_INFO` opcodes confirming zero panics.

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-594`):
  - `cargo fmt --all -- --check`
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`
  - `cargo test -p al-loader`
- Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-loader`
  - `cargo run -p xtask -- policy`
  - `cargo run -p xtask -- devlog-check`
