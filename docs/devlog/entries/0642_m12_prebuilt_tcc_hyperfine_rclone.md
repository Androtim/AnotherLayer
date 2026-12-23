# Entry #642: M12 Official Prebuilt `tcc.exe`, `hyperfine.exe`, and `rclone.exe`

**Date:** 2026-12-23
**Branch:** `entry642-m12-prebuilt-tcc-hyperfine-rclone`
**Milestone:** M12 (App Compatibility)

## Summary

This entry tests three unmodified official prebuilt Windows x86_64 releases across C, Rust, and Go directly under `al-run --exec --no-gpu` on Linux WSL with zero recompilation:
- **`rclone.exe` v1.76.1 (Go 1.27.5, `84.4 MiB`):** `50/50` static imports handled. `version`, `tree`, `sha1sum`, `copy`, `sync` (removing an orphan file), and `check` all exited `0` with `0` HLE errors, `0` W^X violations, and exact SHA-1 matches against host Python `hashlib.sha1`.
- **`hyperfine.exe` v2.0.0 (Rust MSVC):** `137/137` static imports handled. `--version` exited `0`, and a multi-process benchmark (`--shell=none --runs 3 --input empty.in --show-output --export-json bench_clean.json "D:/curl.exe --version"`) spawned `curl.exe --version` three times via `CreateProcessW`, exited `0` (`crt_exit`), and produced valid schema-v2 JSON timing stats. Default mode without `--input` / `--show-output` exposed a narrow `\\.\NUL` prefix bug in `crates/al-runtime/src/linux64_exec.rs` (outside this branch's file scope, documented below).
- **`tcc.exe` & `libtcc.dll` 0.9.27 (Fabrice Bellard's Tiny C Compiler):** Both unmodified binaries failed PE64 inspection because `al-loader` rejects `DataDirectory[9].Size = 24` even though a valid 40-byte `IMAGE_TLS_DIRECTORY64` sits on disk in `.tls` (in `crates/al-loader/src/tls.rs`, outside this branch's file scope, documented below). Auditing all `93` `tcc.exe` and `98` `libtcc.dll` imports also surfaced one missing CRT symbol (`msvcrt.dll!_spawnvp`), which was added to `crates/al-hle/src/win64_os_ext/cli_batch8_ext.rs`.

Zero external crates were added, and only `crates/al-hle/src/win64_os_ext/cli_batch8_ext.rs` and this devlog entry were touched.

## HLE Fix (`crates/al-hle/src/win64_os_ext/`)

1. **`cli_batch8_ext.rs` (`msvcrt.dll!_spawnvp` / `ucrtbase.dll!_spawnvp`):**
   - Auditing `tcc.exe`'s import table showed `msvcrt.dll!_spawnvp` was absent across both `al-hle` and `al-runtime`.
   - Added `hle_crt_spawnvp` delegating to the existing `deny_sandbox_spawn` helper (recording the stubbed call, setting `errno = EACCES`, and returning `-1`), matching the sibling `_wspawnv`, `_wspawnve`, `_wexecv`, `_wexecve`, and `_cwait` exports.
   - Added `"_spawnvp"` to `classify_export` (`ImportResolution::HleStubbed`), `lookup_export` (`UCRTBASE_DLL | "msvcrt.dll"`), the `pairs` test table (`82` entries), and a functional assertion inside `cli_batch8_functional_path_ole_crt_and_registry_contracts` (holding `lock_global_os_ext_for_test()`).

## Official Prebuilt Binaries Tested

All downloads, logs, and outputs were stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w94_642/`.

| Binary | License | Source Archive (SHA-256) | Size (bytes) | Binary SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `tcc.exe` (TinyCC 0.9.27) | LGPL-2.1 | `tcc-0.9.27-win64-bin.zip` (`34a721949a25...`) | `23,552` | `e9cb3e89e20a9efead83cc9e6b100314275634c2f705056da71f424ea9b0cdf0` |
| `libtcc.dll` (TinyCC 0.9.27) | LGPL-2.1 | `tcc-0.9.27-win64-bin.zip` (`34a721949a25...`) | `156,160` | `e08569d34baf5c546c9a19c5e6d0b5993f196f41e5eaebb10e54c71b591092bc` |
| `hyperfine.exe` v2.0.0 | MIT/Apache-2.0 | `hyperfine-v2.0.0-x86_64-pc-windows-msvc.zip` (`3dec51acee10...`) | `1,441,792` | `e42ed192500a7191296b95d7b60d3a3466423535c7ba2b7d0e97ab389cfec5ca` |
| `rclone.exe` v1.76.1 | MIT | `rclone-v1.76.1-windows-amd64.zip` (`dd427474e0cd...`, matches official `SHA256SUMS`) | `84,426,752` | `a85e45ea173c71fba29698c784a2af6173a3baafc522e67b409c3de6c4ad80c7` |

## Live Run Results (`al-run --exec --no-gpu`)

### 1. Tiny C Compiler 0.9.27 (`tcc.exe` and `libtcc.dll`)

- Unmodified `al-run --exec <path> --inspect-only` failed for both files:
  - `[parse error: pe64::tls] TLS directory size 24 smaller than 40-byte IMAGE_TLS_DIRECTORY64`
- Root cause (outside allowed file scope, `crates/al-loader/src/tls.rs:166`, `390`, `624`):
  - Both PE32+ headers (`opt_magic=0x20b`, `machine=0x8664`) record `DataDirectory[9].Size = 24` (`sizeof(IMAGE_TLS_DIRECTORY32)`), even though the full 40-byte `IMAGE_TLS_DIRECTORY64` is intact inside `.tls`:
    - `tcc.exe`: `DataDir[9]` RVA `0xa000` (file offset `0x5a00`), `Start=0x40a031`, `End=0x40a034`, `Idx=0x407050`, `Callbacks=0x409040`, `ZeroFill=0`, `Chars=0x0`.
    - `libtcc.dll`: `DataDir[9]` RVA `0x50000` (file offset `0x25e00`), `Start=0x621d0031`, `End=0x621d0034`, `Idx=0x621cb860`, `Callbacks=0x621cf030`, `ZeroFill=0`, `Chars=0x0`.
  - The Windows PE loader reads 40 bytes whenever `VirtualAddress != 0`, ignoring `DataDirectory[9].Size`. Because `crates/al-loader/` is out of scope for this branch, `tcc.exe` execution, `fib.c` compilation, and `tcc.exe -run fib.c` are blocked until that check in `crates/al-loader/src/tls.rs` relaxes the `Size < 40` gate (while still enforcing section and buffer bounds for the full 40 bytes).
- Import audit (`tcc.exe`: `93` symbols across `KERNEL32.dll`, `msvcrt.dll`, `libtcc.dll`; `libtcc.dll`: `98` symbols across `KERNEL32.dll`, two separate `msvcrt.dll` descriptors, and `USER32.dll`):
  - Surfaced one missing CRT export (`msvcrt.dll!_spawnvp`), fixed in `cli_batch8_ext.rs` above.

### 2. `hyperfine.exe` v2.0.0 (Rust MSVC)

- `--inspect-only`: `handled=137/137 unresolved=0` (`hle_intercepted=20`, `host_forwarded=116`, `hle_stubbed=1`, `1,432` relocs, `129` B static TLS, `3,052` `.pdata` functions, `265,334` decoded instructions, `0` AMD-only rewrites).
- `--version`: printed `hyperfine 2.0.0`, **`exit_code=0`** (`ExitProcess`, `hle_calls=592`, `hle_errors=0`, `wx_violations=0`).
- Multi-process benchmark (`--shell=none --runs 3 --input empty.in --show-output --export-json bench_clean.json "D:/curl.exe --version"`, using cached official `curl.exe` 8.24.0 from `w93_636`):
  - Spawned `curl.exe --version` three times via `CreateProcessW`; all three child runs exited `0` (`crt_exit`, `hle_errors=0`, `wx_violations=0`).
  - Parent exited **`exit_code=0`** (`crt_exit`, `hle_calls=4855`, `hle_errors=0`, `dyn_load=1`, `dyn_proc=3`, `wx_violations=0`, `wall=979.99ms`).
  - Generated valid schema-v2 JSON (`bench_clean.json`): `count=3`, `exit_codes=[0, 0, 0]`, `mean=204.19 ms`, `min=154.19 ms`, `max=233.58 ms`.
- Root cause for default mode without `--input` / `--show-output` (outside allowed file scope, `crates/al-runtime/src/linux64_exec.rs:1535-1549`):
  - Default `hyperfine` fails with `failed to open NUL device for child stdin/stdout/stderr: The system cannot find the file specified. (os error 2)`.
  - `normalize_guest_path` checks `trimmed.eq_ignore_ascii_case("NUL")` before stripping NT/device prefixes and does not recognize `\\.\`, so line `1547` (`after_prefix.starts_with(r"\\")`) rejects `\\.\NUL` with `Err(())`.

### 3. `rclone.exe` v1.76.1 (Go 1.27.5)

- `--inspect-only`: `handled=50/50 unresolved=0` (`hle_intercepted=10`, `host_forwarded=40`, `hle_stubbed=0`, `0` relocs, `0` B TLS, `73,957` `.pdata` functions, `7,891,534` decoded instructions, `0` AMD-only rewrites).
- Tested on a nested sandbox directory (`root.txt`, `alpha/a.txt`, `alpha/deep/bin.dat` 4 KiB binary, `beta/b.txt`, plus orphan `dst/stale.txt`):
  - `version`: printed `rclone v1.76.1` (`go1.27.5`, `windows/amd64`), **`exit_code=0`** (`hle_calls=5239`, `hle_errors=0`, `dyn_load=25`, `dyn_proc=72`, `wx_violations=0`, `wall=1463.57ms`).
  - `tree src`: reported `3 directories, 4 files`, **`exit_code=0`** (`hle_calls=8312`, `hle_errors=0`, `wx_violations=0`, `wall=14582.34ms`).
  - `sha1sum src`: printed all 4 SHA-1 digests matching host Python `hashlib.sha1` verbatim (`2b52c894... root.txt`, `081e0d48... alpha/a.txt`, `c583e452... beta/b.txt`, `e9dded8c... alpha/deep/bin.dat`), **`exit_code=0`** (`hle_calls=5999`, `hle_errors=0`, `wx_violations=0`, `wall=2676.39ms`).
  - `copy src dst_copy`: **`exit_code=0`** (`hle_calls=6702`, `hle_errors=0`, `wx_violations=0`, `wall=2533.23ms`).
  - `sync src dst`: deleted orphan `dst/stale.txt` and copied all 4 files, **`exit_code=0`** (`hle_calls=10363`, `hle_errors=0`, `wx_violations=0`, `wall=19263.97ms`).
  - `check src dst`: `0 differences found`, `4 matching files`, **`exit_code=0`** (`hle_calls=6349`, `hle_errors=0`, `wx_violations=0`, `wall=1895.71ms`).
  - `check src dst_copy`: `0 differences found`, `4 matching files`, **`exit_code=0`** (`hle_calls=6583`, `hle_errors=0`, `wx_violations=0`, `wall=2857.38ms`).
- Host `sha1sum` confirmed every file in `dst/` and `dst_copy/` matched `src/` identically.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notice)
- WSL `1.100.1` (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1070 passed; 0 failed; 1 ignored; 13.08s`)
  - `cargo run -p xtask -- policy`: passed (`1237` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
