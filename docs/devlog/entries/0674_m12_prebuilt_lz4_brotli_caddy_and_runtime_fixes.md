# Entry #674: M12 Prebuilt `lz4.exe`, `brotli.exe`, and `caddy.exe` on Linux and Win64 Variadic `fprintf`/`printf` Fix

**Date:** 2026-12-23
**Branch:** `entry674-m12-prebuilt-lz4-brotli-caddy-and-runtime-fixes`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and ran three unmodified official prebuilt Windows x64 binaries (zero recompilation) end-to-end under `al-run --exec <exe> --no-gpu` on Linux WSL:

- **`lz4.exe v1.11.1` (BSD-2, C, `lz4/lz4`):** Multi-threaded `-9` compression (using 20 threads), `-t` frame checksum verification, and `-d` decompression of a 4 MiB deterministic binary+text file all exited `0` with byte-exact SHA-256 round-trip. Caught and fixed a real Win64 variadic argument bug in `crates/al-runtime/src/linux64_exec.rs` where `lz4.exe --version` originally printed `*** lz4 v1.11.1 0-bit (null), by (null) ***` and now prints `*** lz4 v1.11.1 64-bit multithread, by Yann Collet ***`.
- **`brotli.exe v1.2.1` (MIT, C, `google/brotli`):** `--version`, `-q 9` compression (`-v`), and `-d` decompression of the same 4 MiB deterministic file all exited `0` with byte-exact SHA-256 round-trip (`4,194,304 B -> 1,088,513 B`, `25.95%`).
- **`caddy.exe v2.11.9` (Apache-2.0, Go 1.27.3, `caddyserver/caddy`, 52.0 MB):** `version`, `adapt --config Caddyfile --pretty`, `validate --config Caddyfile` (`Valid configuration`), and `hash-password --plaintext testpass` all exited `0` with `hle_errors=0` and `wx_violations=0`. The adapted JSON passed schema and directive checks, and Python `bcrypt.checkpw` confirmed the generated `$2a$14$` hash matches `testpass`.

## Official Binaries

All downloads, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w102_674/`.

- `lz4_win64_v1_11_1.zip` (`336,455` B, `https://github.com/lz4/lz4/releases/download/v1.11.1/lz4_win64_v1_11_1.zip`): `60eb63e00f83fc9613f16cc05cb198f91b41acf903e9092e98b4a7de9ac9783b`
- `brotli-x64-windows-static.zip` (`370,564` B, `https://github.com/google/brotli/releases/download/v1.2.1/brotli-x64-windows-static.zip`): `9556acc3223662402cbc5b1a3fa3c4328badf231a7ed1be7128fc6750207188e`
- `caddy_2.11.9_windows_amd64.zip` (`18,384,117` B, `https://github.com/caddyserver/caddy/releases/download/v2.11.9/caddy_2.11.9_windows_amd64.zip`): `ad93112d335ee687100c4c9f11bced16ca590377976b7fe7883882b9e797e472`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `lz4.exe` | `1.11.1` | BSD-2 | `899,292` B | `70dbd4182085e48f7139fe94faf1ad90afcf636077a5156bb856f7b9d60db423` | 18 sections, 0 relocs, 2 TLS callbacks, 397 SEH, 122 imports (`hle=13 host=109 unresolved=0`) |
| `brotli.exe` | `1.2.1` | MIT | `881,152` B | `3a4dc67822e9bd5182b31180f762f014540408adeb8a149939649b5af1c0408c` | 6 sections, 24 relocs, 0 TLS callbacks, 634 SEH, 67 imports (`hle=7 host=60 unresolved=0`) |
| `caddy.exe` | `2.11.9` | Apache-2.0 | `52,010,496` B | `2622e239c79df700b0eb92cbd950d1edee365e155a7859f358f0e55f002df591` | 9 sections, 242,952 relocs, 0 TLS callbacks, 47,036 SEH, 50 imports (`hle=10 host=40 unresolved=0`) |

Deterministic test input `sample.bin`: `4,194,304` bytes (2 MiB structured ASCII text + 2 MiB deterministic binary), SHA-256 `0fefdf1c8e75d68b6bda65f623c04e86e57447009e8cfa31e2e49286e2ae3b19`.

## Runtime Fix (`crates/al-runtime/src/linux64_exec*`)

- **Root cause:** `hle_crt_fprintf` only accepted 2 variadic arguments (`r8`, `r9`) and `hle_crt_printf` only accepted 3 (`rdx`, `r8`, `r9`), dropping all additional Win64 stack arguments (`[rsp+0x28]`, `[rsp+0x30]`, ...). When `lz4.exe` printed its version banner through `msvcrt.dll!fprintf`, every argument after the second became `0` or `(null)`.
- **Fix:**
  - `crates/al-runtime/src/linux64_exec.rs`: Replaced the fixed-arity `hle_crt_fprintf` and `hle_crt_printf` functions with `hle_crt_vprintf` plus two small x86-64 Win64 assembly thunks (`al_win64_fprintf_thunk` and `al_win64_printf_thunk`). Each thunk spills the incoming register varargs into the caller-reserved 32-byte Win64 shadow space (`[rsp+0x18]`/`[rsp+0x20]` for `fprintf`, `[rsp+0x10..0x28]` for `printf`) so they sit directly before stack varargs (`[rsp+0x28..]`) as a contiguous, arbitrary-length `va_list`. Each thunk reserves a fresh 40-byte call frame (32-byte shadow space + 8-byte alignment) before calling `hle_crt_vfprintf` or `hle_crt_vprintf` so callee home-space spills cannot overwrite the `va_list`.
  - `crates/al-runtime/src/linux64_exec/symbol_table.rs`: Routed `("msvcrt.dll" | "ucrtbase.dll", "fprintf")` to `al_win64_fprintf_thunk` and `("msvcrt.dll" | "ucrtbase.dll", "printf")` to `al_win64_printf_thunk`.
  - `crates/al-runtime/src/linux64_exec/tests.rs`: Added unit test `win64_fprintf_and_printf_thunks_preserve_stack_varargs` verifying symbol table dispatch for both `msvcrt.dll` and `ucrtbase.dll`, 0-arg and 6-vararg `fprintf` calls (including `%s`, `%d`, `%llu` past `r9`) written to a CRT file stream, and a 5-vararg `printf` call.

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`) on branch `entry674-m12-prebuilt-lz4-brotli-caddy-and-runtime-fixes` (based on `35625a0`).

### `lz4.exe v1.11.1` (C, BSD-2)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` (before fix) | `0` (`crt_exit`) | `21` / `0` | `0` | `445.32 ms` | `*** lz4 v1.11.1 0-bit (null), by (null) ***` |
| `--version` (after fix) | `0` (`crt_exit`) | `21` / `0` | `0` | `144.40 ms` | `*** lz4 v1.11.1 64-bit multithread, by Yann Collet ***` |
| `-9 -f -vv sample.bin sample.lz4` | `0` (`crt_exit`) | `58` / `0` | `0` | `257.28 ms` | `4,194,304 B -> 1,184,082 B` (`28.23%`), 20 threads |
| `-t sample.lz4` | `0` (`crt_exit`) | `111` / `0` | `0` | `152.78 ms` | Checksum verified (`decoded 4194304 bytes`) |
| `-d -f sample.lz4 sample.lz4.out` | `0` (`crt_exit`) | `117` / `0` | `0` | `238.40 ms` | SHA-256 `0fefdf1c...2ae3b19` (exact match) |

### `brotli.exe v1.2.1` (C, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `8` / `0` | `0` | `140.57 ms` | `brotli 1.2.1` |
| `-v -q 9 -f -o sample.br sample.bin` | `0` (`crt_exit`) | `873` / `0` | `0` | `369.38 ms` | `4,194,304 B -> 1,088,513 B` (`25.95%`) |
| `-d -f -o sample.br.out sample.br` | `0` (`crt_exit`) | `36` / `0` | `0` | `192.28 ms` | SHA-256 `0fefdf1c...2ae3b19` (exact match) |

### `caddy.exe v2.11.9` (Go 1.27.3, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `version` | `0` (`ExitProcess`) | `1695` / `0` | `0` | `655.34 ms` | `v2.11.9 h1:bhZtcRKQOq0fuLvEgCdPYvUxXyGn9kzjG4lh2332DTE=` |
| `adapt --config Caddyfile --pretty` | `0` (`ExitProcess`) | `1548` / `0` | `0` | `684.79 ms` | Valid JSON (`srv0` `:8080` 4 routes, `srv1` `:8081` 1 route; headers, encode, `/health`, `/api/*` reverse proxy, `file_server`, redirect all present) |
| `validate --config Caddyfile` | `0` (`ExitProcess`) | `1839` / `0` | `0` | `686.57 ms` | `Valid configuration` |
| `hash-password --plaintext testpass` | `0` (`ExitProcess`) | `2326` / `0` | `0` | `2073.72 ms` | `$2a$14$t.uxLVyOA5wsDxnxlgJQZufJodWIJ2P5r5LhuO3VThLfSkfDwdARq` (`bcrypt.checkpw` = `True`) |

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`255 passed; 0 failed; 2 ignored; 14.33s`)
  - `cargo run -p xtask -- policy`: passed (`1284` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
