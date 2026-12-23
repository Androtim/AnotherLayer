# Entry #641: M12 Fix Unmodified `node.exe v22` Default V8 JIT Hang and `7z.exe` In-Place Archive Update Rename

**Date:** 2026-12-23
**Branch:** `entry641-m12-fix-node-v8-jit-code-range-and-7z-inplace-rename`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed two standalone M12 app compatibility bugs inside `crates/al-runtime/src/linux64_exec.rs` (with unit tests in `crates/al-runtime/src/linux64_exec/tests.rs` and zero external crates added):

1. **Unmodified `node.exe v22.24.0` default V8 JIT mode hang (Entry #636 follow-up):**
   - Running `node.exe` without `--jitless` previously timed out because `hle_virtual_query` reported `region_size: PAGE_SIZE` (`4 KiB`) for every `MEM_FREE` gap. When V8 scanned the virtual address space for a large aligned code-range reservation, it stepped forward 4 KiB at a time and re-read `/proc/self/maps` on every call.
   - Extracting `parse_proc_maps_mbi` and reporting the full contiguous free span up to the next mapped region (capped at `GUEST_MAX_USER_ADDR = 0x0000_7FFF_FFFF_0000`) lets V8 find its code range immediately.
   - Unmodified `node.exe v22.24.0` now runs in default JIT mode (no `--jitless`) cleanly with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`, completing `test_node.js` in `1100.68ms` (down from timeout; faster than `--jitless` at `2620.16ms` in Entry #636).
2. **`7z.exe 26.06` in-place archive update rename failure (Entry #631 follow-up):**
   - Bounded runtime tracing showed `7z.exe` removes the existing archive with `DeleteFileW` and then calls `kernel32.dll!MoveFileWithProgressW` to move `out/a.7z.tmp` onto `out/a.7z` (it did not hit `NtSetInformationFile` directly in this repro).
   - `resolve_linux_hle_target` did not intercept `MoveFileWithProgressW`, so calls fell through to the `al-hle` stub returning `0`.
   - Added `hle_move_file_with_progress_w` delegating to `move_file_impl` and routed both `kernel32.dll` and `kernelbase.dll` `MoveFileWithProgressW` to it in `resolve_linux_hle_target`.
   - Standalone `7z.exe` create (`a`), in-place add (`a`), update (`u`), and integrity test (`t`) all exit `0` with `Everything is Ok` and zero leftover `.tmp` files.

## Changes

- `crates/al-runtime/src/linux64_exec.rs`:
  - Added `GUEST_MAX_USER_ADDR` (`0x0000_7FFF_FFFF_0000`) and `parse_proc_maps_mbi` returning accurate contiguous `MEM_FREE`, `MEM_RESERVE`, and `MEM_COMMIT` spans (skipping malformed lines and capping free spans below `[vsyscall]`).
  - Updated `query_proc_self_maps_mbi` to call `parse_proc_maps_mbi`.
  - Added `hle_move_file_with_progress_w` delegating to `move_file_impl` and wired `MoveFileWithProgressW` in `resolve_linux_hle_target` for `kernel32.dll` and `kernelbase.dll`.
- `crates/al-runtime/src/linux64_exec/tests.rs`:
  - Added `entry641_parse_proc_maps_mbi_reports_contiguous_free_regions` covering free gaps before, between, and after mappings (including capping above the last user mapping), `MEM_RESERVE`, `MEM_COMMIT`, and out-of-range addresses.
  - Added `entry641_move_file_with_progress_w_routed_and_replaces_in_place` covering `kernel32.dll` and `kernelbase.dll` routing, collision error without `MOVEFILE_REPLACE_EXISTING`, in-place replacement with `MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED`, and move onto a deleted target with `flags=0`.

## Live Verification (`w94_641`)

All temporary scripts, logs, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w94_641/`.

| Workload | Result | Details |
| :--- | :--- | :--- |
| `node.exe -e console.log(6*7)` (default JIT, no `--jitless`) | PASS (`exit_code=0`) | Printed `42`; `hle_calls=42826`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, `wall=1040.79ms` |
| `node.exe test_node.js` (default JIT, no `--jitless`) | PASS (`exit_code=0`) | Printed `NODE_VERSION=v22.24.0`, `JSON_OK`, `SHA256=017cbb8c98d87bf4e55f46a5b0dc7ab5ad5a3face40e9e2f6718ad96e58bcb8d`, `ZLIB_OK=76->69`, `FS_OK=102`, `ALL_NODE_CHECKS_PASSED`; `hle_calls=51451`, `hle_errors=0`, `wx_violations=0`, `wall=1100.68ms` |
| `node.exe jit_hot.js` (5M-iteration hot loop, default JIT) | PASS (`exit_code=0`) | Printed `JIT_HOT_TOTAL=155108076000` (exact match with Python host calculation); `hle_calls=45074`, `hle_errors=0`, `wx_violations=0`, `wall=1860.50ms` |
| `7z.exe a out/a.7z out/f1.txt` (initial create) | PASS (`exit_code=0`) | Created `out/a.7z` (`147` bytes) |
| `7z.exe a out/a.7z out/f2.txt` (in-place add) | PASS (`exit_code=0`) | `Everything is Ok`; `hle_calls=9155`, `hle_errors=0`, `wx_violations=0`, `wall=487.33ms` |
| `7z.exe u out/a.7z out/f1.txt` (in-place update) | PASS (`exit_code=0`) | Replaced updated `f1.txt` in place (`202` bytes) |
| `7z.exe t out/a.7z` (integrity check) | PASS (`exit_code=0`) | `Everything is Ok`, `Files: 2`, `Size: 34`, `Compressed: 202`; `hle_calls=8591`, `hle_errors=0`, `wx_violations=0`, `wall=469.40ms` |

## Verification

- Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (`15.65s`; 0 code warnings, only exFAT hard-link cache notice)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (`5.94s`)
  - `cargo test -p al-runtime --lib -q`: PASS (`244 passed; 0 failed; 2 ignored`, `12.74s`)
  - `cargo run -p xtask -- policy`: PASS (`1236` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
