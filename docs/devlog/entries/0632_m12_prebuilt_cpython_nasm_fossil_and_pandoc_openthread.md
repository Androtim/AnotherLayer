# Entry #632: M12 Official Prebuilt CPython 3.13, NASM 3.02, Fossil 2.29, and `pandoc.exe` `OpenThread` Shutdown Fix

**Date:** 2026-12-22
**Branch:** `entry632-m12-prebuilt-cpython-nasm-fossil-and-pandoc-openthread`
**Milestone:** M12 (App Compatibility)

## Summary

This entry runs three unmodified official prebuilt Windows x86_64 C releases directly under `al-run --exec` on Linux WSL with zero recompilation: CPython 3.13.17 embeddable (`python.exe` + `python313.dll`), Netwide Assembler `nasm.exe 3.02`, and the SQLite team's `fossil.exe 2.29`. It also fixes the `OpenThread` shutdown error documented in Entry #629 so unmodified 250 MiB Haskell `pandoc.exe 3.15` now exits with code `0` cleanly and passes `--inspect-only` with `516/516` imports handled.

Zero external crates were added. Only three files inside `crates/al-hle/src/win64_os_ext/` and this devlog entry were modified.

## HLE Fixes (`crates/al-hle/src/win64_os_ext/`)

1. **`cli_batch6_ext.rs` (`KERNEL32.dll!OpenThread`):**
   - Root cause of the Entry #629 `pandoc.exe` shutdown error (`osThreadIsAlive: OpenThread: The parameter is incorrect.`): `al-runtime`'s Linux `GetCurrentThreadId` and `CreateThread` hand guests the Linux kernel thread ID (`SYS_GETTID`), whereas `ThreadingRuntime` indexes its handle table by sequential `win_tid` values (`1, 2, ...`). During GHC RTS shutdown, `OpenThread` looked up the Linux thread ID, missed `tid_map`, and returned `NULL` with `ERROR_INVALID_PARAMETER`.
   - Fix: When `threading.open_thread(dw_thread_id, &rec)` returns `None`, Linux builds check whether `/proc/self/task/<dw_thread_id>` exists (confirming it is a live thread in this process) and return a valid, closeable thread handle via `threading.open_thread(cur_tid, &rec)`. `dw_thread_id == 0` and nonexistent IDs such as `0xDEAD_BEEF` still fail with `ERROR_INVALID_PARAMETER`.
   - Added unit test assertions in `cli_batch6_ext::tests` covering `0`, `0xDEAD_BEEF`, and a live Linux thread ID.
2. **`gui_apps_batch12.rs` (`WS2_32.dll!WSAAddressToStringA`):**
   - Official `fossil.exe 2.29` passed `249/250` imports on first inspection, missing only `WS2_32.dll!WSAAddressToStringA`.
   - Shared a small `format_wsa_address` helper between `WSAAddressToStringA` and the existing `WSAAddressToStringW` implementation (IPv4 and IPv6 formatting, `WSAEFAULT` plus required byte count including NUL on short buffers), wired it into `lookup_export` (and `classify_export`), and added IPv4 roundtrip and short-buffer assertions in `gui_apps_batch12::tests`.
3. **`human_cpp_batch7.rs` (`KERNEL32.dll!GetSystemTimeAdjustment` and `KERNEL32.dll!SetSystemTime`):**
   - These two symbols were already handled at runtime in `al-runtime/src/linux64_exec.rs` but appeared as unresolved in `pandoc.exe --inspect-only` because `win64_os_ext` did not declare them.
   - Added matching implementations (`GetSystemTimeAdjustment` returning the nominal 15.625 ms tick `156_250` with adjustment disabled, `SetSystemTime` returning `0` with `ERROR_PRIVILEGE_NOT_HELD`), wired them under `KERNEL32_DLL | KERNELBASE_DLL`, and added unit test assertions.

## Official Prebuilt Binaries Tested

All downloads, logs, and outputs were stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w92_632/`.

| Binary | License | Source Archive | Size (bytes) | Binary SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `python.exe` + `python313.dll` (CPython 3.13.17 embeddable) | PSF-2.0 | `python-3.13.17-embed-amd64.zip` (`sha256: 9e35319bffed...`) | `105,696` / `6,142,688` | `7c2fc2b303a4ee3cc14cc17b47bc6e8bca98c78792edd123b846a560da44b203` / `26026530507a7389e7892ce130e7c1753b32a2df03ec3721d45ad8c1705d40eb` |
| `nasm.exe` 3.02 | BSD-2-Clause | `nasm-3.02-win64.zip` (`sha256: 161d0bfaff53...`) | `1,969,664` | `04ec2385879f7e1c45dbe76c4020970555de48eeb97c23f59620ede061328f51` |
| `fossil.exe` 2.29 (`[f3c2b9a29e]`) | BSD-2-Clause | `fossil-w64-20260801193352.zip` (`sha256: 9a763171881b...`) | `11,380,736` | `34a2b06c6c4c2f6e5b05fa53367103835b7b23a8bc03faf62568faca09f67acf` |
| `pandoc.exe` 3.15 (reused from `w90_622`) | GPL-2.0 | Entry #629 cache | `250,831,624` | `9cc4872a05c76f20584b8cf57ddda21e4b4ee472e7a03c6bcfa314ad0f4f8025` |

## Live Run Results (`al-run --exec --no-gpu`)

### 1. `pandoc.exe 3.15` (Shutdown Fix Re-Verification)

- `--inspect-only`: `handled=516/516 unresolved=0` (down from `2` unresolved in Entry #629).
- `--version`: printed `pandoc 3.15`, `+server +lua`, `Lua 5.4`, zero `OpenThread` errors, **`exit_code=0`** (`hle_calls=1084`, `hle_errors=0`, `wx_violations=0`, `wall=1312.47ms`).
- `-s -t html5 -o out.html sample.md`: produced valid `out.html` (`10,079` bytes with `<!DOCTYPE html>`, `<table>`, and `<math>`), zero `OpenThread` errors, **`exit_code=0`** (`hle_calls=1467`, `hle_errors=0`, `wx_violations=0`, `wall=2328.28ms`).

### 2. CPython 3.13.17 Embeddable (`python.exe` + `python313.dll`)

- `--inspect-only`: `python313.dll` `handled=388/388 unresolved=0` (`python.exe` imports `python313.dll!Py_Main`, loaded dynamically/by loader at runtime).
- `--version`: printed `Python 3.13.17`, **`exit_code=0`** (`hle_calls=102`, `hle_errors=0`, `dyn_load=4`, `dyn_proc=7`, `wall=455.56ms`).
- Multi-module `unittest` suite (`test_cpython.py`: `json`, `pathlib`, `tempfile`, `hashlib`, `zlib`, `re`, on-disk `sqlite3` write/reopen/sum, and 4-thread `threading.Thread` + `threading.Lock`): **5/5 tests `OK` in `0.036s`**, **`exit_code=0`** (`hle_calls=65144`, `hle_errors=0`, `dyn_load=12`, `dyn_proc=12`, `wx_violations=0`, `wall=9103.16ms`).

### 3. Netwide Assembler `nasm.exe 3.02`

- `--inspect-only`: `handled=111/111 unresolved=0`.
- `-v`: printed `NASM version 3.02 compiled on Jun 28 2026`, **`exit_code=0`** (`hle_calls=21`, `hle_errors=0`, `wall=161.91ms`).
- `-f win64 -o sample_win64.obj sample.asm`: **`exit_code=0`**, valid COFF x86_64 object (`361` bytes, machine `0x8664`, `2` sections, `10` symbols, contains `al_add_mul` and `al_magic`), `hle_calls=21847`, `hle_errors=0`, `wx_violations=0`, `wall=1035.58ms`.
- `-f elf64 -o sample_elf64.o sample.asm`: **`exit_code=0`**, valid ELF64 x86_64 relocatable object (`912` bytes, `\x7fELF`, class `2`, LE, type `1`, `e_machine=62`, contains `al_add_mul` and `al_magic`), `hle_calls=21771`, `hle_errors=0`, `wx_violations=0`, `wall=360.45ms`.

### 4. Fossil `2.29` (`fossil.exe`)

- `--inspect-only`: `handled=250/250 unresolved=0` (closed `WS2_32.dll!WSAAddressToStringA`).
- Full local SQLite-backed repository workflow in `w92_632/work/fossil_ws/`:

| Subcommand | Output Summary | Telemetry | Exit Code |
| :--- | :--- | :--- | ---: |
| `version` | `This is fossil version 2.29 [f3c2b9a29e] 2026-08-01 19:33:52 UTC` | `hle_calls=88`, `hle_errors=0`, `wall=1481.56ms` | `0` |
| `init --admin-user tester repo.fossil` | Created `repo.fossil` (`project-id: 4977d6dc...`) | `hle_calls=13329`, `hle_errors=0`, `wall=4164.73ms` | `0` |
| `open --force repo.fossil` | Opened initial empty check-in `17e6c0d7ed` | `hle_calls=8657`, `hle_errors=0`, `wall=12059.09ms` | `0` |
| `add hello.txt` | `ADDED hello.txt` | `hle_calls=5714`, `hle_errors=0`, `wall=2020.28ms` | `0` |
| `commit --user tester --no-warnings -m initial-commit` | `New_Version: 6f617d23ea...` | `hle_calls=10478`, `hle_errors=0`, `wall=1767.71ms` | `0` |
| `status` | Checkout `6f617d23ea`, parent `17e6c0d7ed`, tag `trunk` | `hle_calls=5857`, `hle_errors=0`, `wall=906.60ms` | `0` |
| `timeline` | Listed both check-ins (`initial-commit` and `initial empty check-in`) | `hle_calls=5848`, `hle_errors=0`, `wall=719.74ms` | `0` |
| `info` | Reported `check-ins: 2` and `repo.fossil` (`212` KiB on disk) | `hle_calls=5314`, `hle_errors=0`, `wall=818.96ms` | `0` |

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notice)
- WSL `1.100.1` (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed (after wrapping two lines in `cli_batch6_ext.rs` and `gui_apps_batch12.rs`)
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1069 passed; 0 failed; 1 ignored`)
  - `cargo run -p xtask -- policy`: passed
  - `cargo run -p xtask -- devlog-check`: passed
