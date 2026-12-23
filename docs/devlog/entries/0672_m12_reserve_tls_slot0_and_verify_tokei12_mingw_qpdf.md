# Entry #672: M12 Reserve TLS/FLS Slot 0 and Verify `tokei v12.1.2` + `qpdf-12.4.4-mingw64`

**Date:** 2026-12-23
**Branch:** `entry672-m12-reserve-tls-slot0-and-verify-tokei12-mingw-qpdf`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed the TLS/FLS slot allocation bug uncovered in Entry #669 by reserving slot `0` in `crates/al-hle/src/threading.rs` so `TlsAlloc()` and `FlsAlloc()` start returning user indices at `1`, matching real Windows (`ntdll`/`kernel32`). Also live-verified both unmodified prebuilt Windows x64 binaries under `al-run --exec <exe> --no-gpu` on Linux WSL (with `timeout 15s` and zero recompilation):

- **`tokei.exe v12.1.2` (MIT/Apache-2.0, Rust, MSVC):** The `fatal runtime error: assertion failed: key != 0` panic from Entry #669 is gone. Both `--version` and `-o json code_fixture` passed (`exit_code=0`, `hle_errors=0`, `wx_violations=0`).
- **`qpdf-12.4.4-mingw64` (`qpdf.exe` + `qpdf30.dll` + `libstdc++-6.dll` + companion MinGW DLLs):** With Entries #668 (`__winitenv`) and #669 (`_stat`, `_wfindfirst`, `_wfindnext`) now on `main`, `--version`, `--show-npages`, `--check`, `--linearize`, and `--check` on the linearized output all passed (`exit_code=0`, `hle_errors=0`, `wx_violations=0`).

No external crates were added, and changes are strictly limited to `crates/al-hle/src/threading.rs` and this devlog entry.

## Changes (`crates/al-hle/src/threading.rs`)

- Added `FIRST_USER_TLS_SLOT: u32 = 1` and `FIRST_USER_FLS_SLOT: u32 = 1`.
- Replaced `#[derive(Default)]` on `TlsTable` and `FlsTable` with explicit `Default` implementations initializing `next_slot` to `1`.
- Updated `ThreadingRuntime::default()` to call `TlsTable::default()` and `FlsTable::default()` instead of overriding `next_slot: 0`.
- Added explicit `slot == 0` rejection returning `false` in `tls_free` and `fls_free` while keeping `tls_set_value`/`tls_get_value` and `fls_set_value`/`fls_get_value` safely gated by `active_slots`/`callbacks` membership (indices always strictly in `1..MAX_TLS_SLOTS` / `1..MAX_FLS_SLOTS`).
- Updated `tls_1088_slot_limit_and_reuse_semantics` to cover the `1,087` user-allocatable slots (`1..=1087`) and verify slot `0` cannot be used or freed.
- Added `tls_and_fls_reserve_slot_zero_across_realloc_cycles` verifying that repeated alloc/free/realloc cycles never return slot `0` and that slot `0` and out-of-bounds indices fail safely.

## Binaries Under Test

All test runs and outputs were placed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w102_672/` (copied from `w101_669/` and `w100_665/`).

| Binary | SHA-256 | Notes |
| :--- | :--- | :--- |
| `tokei.exe` (`v12.1.2`) | `b1d6c4b18f5fa238bd2c6e47caa65a7a3e4a1bd0de6df0b7c19c8083c941f57b` | 5 sections, 10,692 relocs, 1 TLS callback, 2,425 SEH, 102 imports (`hle=16 host=85 unresolved=0`) |
| `qpdf.exe` (`12.4.4-mingw64`) | `6f266d526e8dd855edce06ee92575e0ac6dcb0ea7e9551996a440004c7d711e6` | 9 sections, 46 relocs, 0 TLS callbacks, 38 SEH, 49 imports (`hle=7 host=20 unresolved=22`, resolved side-by-side) |
| `qpdf30.dll` (`12.4.4-mingw64`) | `769601d4c617db6f7dba3f5368accf9cb63fe1d9e88e65765b2d7849f63814b2` | Loaded dynamically alongside `qpdf.exe` |
| `libstdc++-6.dll` (`12.4.4-mingw64`) | `d5f362b6956185e24af7c710ae9ed794af92ffa325e50a165c26a1a31f35d694` | Loaded dynamically alongside `qpdf.exe` |

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`).

### `tokei.exe v12.1.2` (Rust, MSVC)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `209` / `0` | `0` | `198.18 ms` | `tokei 12.1.2 compiled with serialization support: json, cbor, yaml` |
| `-o json code_fixture` | `0` (`ExitProcess`) | `13,911` / `0` | `0` | `5,821.78 ms` | `C` (`8/1/2`), `JSON` (`5/0/0`), `Markdown` (`0/3/1`), `Rust` (`11/3/2`, 2 files), `Total` (`24` code / `7` comments / `5` blanks, `36` lines) |

### `qpdf-12.4.4-mingw64` (`qpdf.exe` + `qpdf30.dll` + `libstdc++-6.dll`)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `2,736` / `0` | `0` | `785.11 ms` | `qpdf version 12.4.4` |
| `--show-npages sample.pdf` | `0` (`crt_exit`) | `5,206` / `0` | `0` | `477.57 ms` | `3` |
| `--check sample.pdf` | `0` (`crt_exit`) | `166,427` / `0` | `0` | `916.79 ms` | `PDF Version: 1.4`, not encrypted, not linearized, no errors found |
| `--linearize sample.pdf sample_lin.pdf` | `0` (`crt_exit`) | `38,905` / `0` | `0` | `4,437.01 ms` | Wrote `sample_lin.pdf` (`193,429` B -> `195,913` B, matching MSVC64 `qpdf_msvc_lin.pdf` size) |
| `--check sample_lin.pdf` | `0` (`crt_exit`) | `168,804` / `0` | `0` | `1,134.38 ms` | `PDF Version: 1.4`, not encrypted, `File is linearized`, no errors found |

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices).
  - `cargo test -p al-hle --lib threading -q`: passed (`17 passed; 0 failed; 0 ignored; 0.12s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib -q`: passed (`1105 passed; 0 failed; 1 ignored; 11.71s`).
  - `cargo run -p xtask -- policy`: passed (`1284` files scanned).
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated).
