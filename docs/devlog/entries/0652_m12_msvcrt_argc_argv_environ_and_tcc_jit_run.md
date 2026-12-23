# Entry #652: M12 Legacy `msvcrt.dll` Data Symbols and TinyCC 0.9.27 `-run` Progress

**Date:** 2026-12-23
**Branch:** `entry652-m12-msvcrt-argc-argv-environ-and-tcc-jit-run`
**Milestone:** M12 (App Compatibility)

## Summary

This entry wires the 7 legacy `msvcrt.dll` data symbol exports (`__argc`, `__argv`, `__wargv`, `_environ`, `_wenviron`, `_pgmptr`, `_wpgmptr`) in `crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs` so dynamic `GetProcAddress(msvcrt, ...)` lookups return valid writable data pointers instead of `NULL`.

With these exports in place:
- Unmodified TinyCC 0.9.27 (`tcc.exe -run fib.c` and `tcc.exe -run args_env.c hello world 42`) clears all 3 previously missing symbol errors (`__argc`, `__argv`, `_environ`), finishes in-memory compilation and relocation with `hle_errors=0` and `wx_violations=0`, and jumps directly into the JIT-compiled `main()`.
- The next (and outside-scope) blocker is an `execute/DEP` `SIGSEGV` at the entry of the JIT buffer (`RIP=0x000076ef7c01e618` for `fib.c`, `RIP=0x0000728cac050a00` for `args_env.c`). Inspection shows `libtcc.dll` imports `malloc`, `VirtualProtect`, and `GetProcAddress` (no `VirtualAlloc`), while `al-runtime`'s `hle_virtual_protect` (`crates/al-runtime/src/linux64_exec.rs:4165-4263`) currently rejects `VirtualProtect` on `malloc()` heap pages with `ERROR_INVALID_PARAMETER`. Because `al-runtime/` is outside this entry's file scope, that fix is left for a dedicated follow-up entry.

Zero external crates were added. Only `crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs` and this devlog entry were touched.

## HLE Changes (`crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs`)

- Added `classify_export` and `lookup_export` entries under `msvcrt.dll` for `__argc`, `__argv`, `__wargv`, `_environ`, `_wenviron`, `_pgmptr`, and `_wpgmptr`:
  - `_environ` and `_wenviron` delegate directly to `super::ucrt_cli_ext::hle_crt_p_environ()` and `super::ucrt_cli_ext::hle_crt_p_wenviron()`, so `GetProcAddress(msvcrt, "_environ")` points at the exact live `env.crt_data.environ` slot installed by `al-runtime` (and falls back to `ucrt_cli_ext`'s standalone environment table in unit tests).
  - `_pgmptr` reuses `super::gui_apps_batch8::hle_p_pgmptr()`.
  - `__argc`, `__argv`, `__wargv`, and `_wpgmptr` expose stable, initialized, writable pointer slots backed by `AtomicI32` / `AtomicPtr` with NUL-terminated defaults (`argc=1`, `argv=["app.exe", NULL]`, `wargv=[L"app.exe", NULL]`, `_wpgmptr=L"app.exe"`).
- Note on why this was needed: static IAT imports already resolved CRT data symbols via `hle_crt_data_addr_for` in `crates/al-runtime/src/linux64_exec/symbol_table.rs:464-486`, whereas dynamic `GetProcAddress` calls go through `resolve_linux_hle_target` -> `lookup_win64_os_export` -> `cli_batch25_ext::lookup_export`.
- Extended `all_18_exports_resolve_via_win64_os_ext` and added `msvcrt_legacy_data_symbols_resolve_to_valid_pointers` to verify classification, lookup, non-null valid defaults, and pointer identity with `ucrt_cli_ext::hle_crt_p_environ`, `hle_crt_p_wenviron`, and `gui_apps_batch8::hle_p_pgmptr`.

## Live TinyCC 0.9.27 Verification (WSL)

Working directory: `/mnt/d/AnotherLayer-cache/wsl-test-apps/w97_652/` (copied from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w96_648/` with `fib.exe` and `fib_out.txt` removed). All guest runs used `timeout 15s`.

| Run | Command | Result |
| :--- | :--- | :--- |
| Before | `al-run --exec ./tcc.exe --no-gpu --guest-args '-run /mnt/d/AnotherLayer-cache/wsl-test-apps/w96_648/fib.c'` | `tcc: error: can't build symbol '__argc'`, `'__argv'`, `'_environ'`; `exit_code=4294967295` |
| After | `al-run --exec ./tcc.exe --no-gpu --guest-args '-run fib.c'` | All 3 symbol errors gone; `hle_calls=428`, `hle_errors=0`, `wx_violations=0`, `dyn_proc=17`; faults `execute/DEP` at `RIP=0x000076ef7c01e618` (JIT buffer) |
| After | `AL_TCC_TEST=jit_ok_652 al-run --exec ./tcc.exe --no-gpu --guest-args '-run args_env.c hello world 42'` | All symbols resolved; `hle_calls=448`, `hle_errors=0`, `wx_violations=0`, `dyn_proc=12`; faults `execute/DEP` at `RIP=0x0000728cac050a00` (JIT buffer) |

### Next Follow-Up (Outside Scope)

In `libtcc.dll`, `objdump -p` confirms imports of `GetProcAddress`, `VirtualProtect`, and `malloc` with no `VirtualAlloc`. In `crates/al-runtime/src/linux64_exec.rs:4165-4263`, `hle_virtual_protect` checks only `vmem_regions`, `mapped_views`, the primary guest image, and `loaded_guest_modules`, returning `ERROR_INVALID_PARAMETER` for CRT `malloc()` heap buffers. Allowing `VirtualProtect` on guest heap allocations (while preserving W^X tracking) in a dedicated `al-runtime` entry should finish unlocking `tcc.exe -run`.

## Verification

- Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-hle --lib -q`: `1086 passed; 0 failed; 1 ignored`
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed`
  - `cargo run -p xtask -- policy`: `PASS (1259 files scanned)`
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated)`
