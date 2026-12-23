# Entry #668: M12 Sync `is_known_crt_data_export` (`__winitenv`) for MinGW64

**Date:** 2026-12-23
**Branch:** `entry668-m12-sync-crt-data-exports-winitenv-for-mingw64`
**Milestone:** M12 (App Compatibility)

## Summary

Synced `is_known_crt_data_export` in `crates/al-runtime/src/external_exec.rs` with `hle_crt_data_addr_for` in `crates/al-runtime/src/linux64_exec/symbol_table.rs` by adding the missing `"__winitenv"` entry discovered while probing `qpdf-12.4.4-mingw64.zip` in Entry #665.

- Audited all 19 CRT data exports mapped in `hle_crt_data_addr_for` (`_commode`, `_fmode`, `_acmdln`, `_wcmdln`, `__argc`, `__argv`, `__wargv`, `_pgmptr`, `_wpgmptr`, `_environ`, `__initenv`, `_wenviron`, `__winitenv`, `_iob`, `_daylight`, `_dstbias`, `_timezone`, `_tzname`, `__mb_cur_max`).
- `"__winitenv"` was the only export missing from `is_known_crt_data_export`. Added `"__winitenv"` plus a sync comment referencing `linux64_exec::symbol_table::hle_crt_data_addr_for`.
- Added unit test `known_crt_data_exports_match_linux_symbol_table` in `crates/al-runtime/src/external_exec.rs` verifying all 19 mapped CRT data symbols are accepted on `msvcrt.dll`, `ucrtbase.dll`, and `vcruntime140.dll`, while non-data CRT symbols and non-CRT DLLs are rejected.

Zero external crates were added. Only `crates/al-runtime/src/external_exec.rs` and this devlog entry were modified/added.

## Verification

- **MinGW64 `qpdf.exe` inspect (`timeout 15s al-run --exec .../qpdf-12.4.4-mingw64/bin/qpdf.exe --inspect-only --no-gpu`):**
  - `msvcrt.dll`: `total=23`, `hle=6`, `host=17`, `stub=0`, `unresolved=0` (`__winitenv` is no longer reported unresolved).
  - `KERNEL32.dll`: `total=4`, `hle=1`, `host=3`, `stub=0`, `unresolved=0`.
  - Overall Linux HLE import coverage: `handled=27/49`, `unresolved=22` (all 22 remaining are sidecar DLL imports from `libstdc++-6.dll`, `qpdf30.dll`, and `libgcc_s_seh-1.dll`).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-runtime --lib external_exec -q`: `18 passed; 0 failed; 1 ignored`.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-runtime --lib -q`: `254 passed; 0 failed; 2 ignored`.
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
