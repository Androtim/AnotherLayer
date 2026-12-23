# Entry #648: M12 `msvcrt.dll!_snprintf` and Unmodified TinyCC 0.9.27 Compile + Run

**Date:** 2026-12-23
**Branch:** `entry648-m12-msvcrt-snprintf-and-tcc-compile-run`
**Milestone:** M12 (App Compatibility)

## Summary

This entry finishes unlocking Fabrice Bellard's unmodified Tiny C Compiler (`tcc.exe` and `libtcc.dll` 0.9.27) under AnotherLayer on Linux by adding `msvcrt.dll` / `ucrtbase.dll` `_snprintf` and `_vsnprintf` in `crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs`, plus forwarding `msvcrt.dll!_controlfp` to the existing `gui_apps_batch7` `ucrtbase.dll!_controlfp` implementation.

With these changes:
- Unmodified `tcc.exe -v` runs and prints `tcc version 0.9.27 (x86_64 Windows)` with `exit_code=0`.
- Unmodified `tcc.exe fib.c -o fib.exe` compiles a multi-function C program (using `snprintf`, `fopen`, `fwrite`, `fclose`, and `printf`) into a standalone 3,584-byte Win64 executable `fib.exe` with `exit_code=0`.
- The freshly compiled `fib.exe` executes under `al-run --exec --no-gpu` with `unresolved=0`, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, exact stdout output, and matching `fib_out.txt` file output.
- In-memory execution (`tcc.exe -run fib.c`) compiles cleanly with `wx_violations=0` and clears `_controlfp`; it stops only on 3 `msvcrt.dll` data symbol lookups (`__argc`, `__argv`, `_environ`).

Zero external crates were added. Only `crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs` and this devlog entry were touched.

## HLE Changes (`crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs`)

- Added `msvcrt.dll` and `ucrtbase.dll` exports `_snprintf` and `_vsnprintf` backed by a shared `legacy_vsnprintf_impl` helper reusing `super::ucrt_cli_ext::format_ucrt_printf`.
- Preserved legacy MSVCRT semantics:
  - When `count > 0` and `len < count`, writes `len` bytes plus a NUL terminator and returns `len`.
  - When `count > 0` and `len == count`, writes `count` bytes (without overwriting past `count`) and returns `count`.
  - When `count > 0` and `len > count`, writes `count` bytes and returns `-1`.
  - When `count == 0`, does not dereference `buffer`; returns `0` for empty output and `-1` otherwise.
  - On invalid buffer (`count > 0`) or invalid format pointer, sets `errno = EINVAL` and returns `-1`.
- Forwarded `msvcrt.dll!_controlfp` (needed by TinyCC's own `crt1.o` startup code inside `fib.exe`) to `super::gui_apps_batch7::lookup_export("ucrtbase.dll", "_controlfp")` with zero duplicate implementations.
- Added unit tests `msvcrt_snprintf_and_vsnprintf_legacy_semantics` and extended `all_18_exports_resolve_via_win64_os_ext` to verify classification, lookup, forwarding equality, normal fit, exact fit, truncation, `count == 0`, invalid pointers, and `_vsnprintf` `va_list` formatting.

## Live TinyCC 0.9.27 Verification (WSL)

Working directory: `/mnt/d/AnotherLayer-cache/wsl-test-apps/w96_648/` (copied from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w94_642/prebuilt/tcc-0.9.27-win64-bin/tcc/`). All guest runs used `timeout 15s`.

| Command | Exit | Result |
| :--- | ---: | :--- |
| `al-run --exec ./tcc.exe --no-gpu --guest-args -v` | `0` | Printed `tcc version 0.9.27 (x86_64 Windows)`, `hle_calls=90`, `hle_errors=0`, `wx_violations=0`, `wall=192.98ms` |
| `al-run --exec ./tcc.exe --no-gpu --guest-args 'fib.c -o fib.exe'` | `0` | Produced 3,584-byte Win64 `fib.exe`, `hle_calls=508`, `msvcrt.dll=22914`, `hle_errors=0`, `wx_violations=0`, `wall=5011.95ms` |
| `al-run --exec ./fib.exe --no-gpu` | `0` | Printed `WROTE 115 bytes` and `fib(0)=0` through `fib(11)=89`; wrote identical `fib_out.txt`; `imports=14 (hle=3 host=11 unresolved=0)`, `hle_calls=5`, `hle_errors=0`, `wx_violations=0`, `wall=214.58ms` |
| `al-run --exec ./tcc.exe --no-gpu --guest-args '-run fib.c'` | `4294967295` | Compiled in memory with `wx_violations=0` and `hle_errors=0`; failed only on 3 `msvcrt.dll` data symbols (`__argc`, `__argv`, `_environ`) |

Note on `-run`: no W^X fault occurred (`wx_violations=0`). Before adding `msvcrt.dll!_controlfp`, `-run` reported 4 missing symbols (`_controlfp`, `__argc`, `__argv`, `_environ`); after forwarding `_controlfp`, only the 3 data exports (`__argc`, `__argv`, `_environ`) remain.

## Verification

- Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-hle --lib -q`: `1076 passed; 0 failed; 1 ignored`
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed`
  - `cargo run -p xtask -- policy`: `PASS (1253 files scanned)`
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated)`
