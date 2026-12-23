# Entry #654: M12 Prebuilt `lua54.exe`, `rg.exe`, and `hugo.exe` + Live `KUSER_SHARED_DATA` Clocks

**Date:** 2026-12-23
**Branch:** `entry654-m12-prebuilt-lua-ripgrep-hugo-and-runtime-fixes`
**Milestone:** M12 (App Compatibility)

## Summary

Tested three unmodified official prebuilt Windows x64 binaries (zero recompilation) directly under `al-run --exec --no-gpu` on Linux WSL: `lua54.exe` / `luac54.exe` (LuaBinaries `5.4.2`, MIT, C), `rg.exe` (`ripgrep 16.0.0`, MIT/Unlicense, Rust), and `hugo.exe` (`v0.173.0`, Apache-2.0, Go).

- `lua54.exe` and `luac54.exe` ran a multi-module Lua script (dynamically loading `lua54.dll` and `mathutil.lua`, testing coroutines, tables, metatables, closures, pattern matching, and file I/O), compiled bytecode via `luac54.exe -o script.luac script.lua`, and executed `script.luac` cleanly with identical output. Also verified `luac54.exe -l -p`, stdin (`-`), `pcall`, `string.pack`/`unpack`, `utf8.len`, `os.time`, `os.date`, `os.clock`, and `io.tmpfile`.
- `rg.exe` ran multi-threaded searches (`-j 4`, `-j 8`, `--json`, `--stats`, `-n`, `-c`, `--sort path`, `--no-require-git`, `-P` PCRE2 lookbehind, UTF-8, and stdin piping) across a multi-directory fixture tree, matching host Python `re` line-for-line on every query (`ERR`: 21/21, `PCRE2`: 21/21, `TODO` JSON: 10/10, `FN`: 32 matched lines across 26/33 files).
- `hugo.exe` generated a multi-page static website (28 rendered pages + `style.css` = 29 files, including Markdown posts, templates, partials, tags/categories taxonomies, RSS feeds, and `sitemap.xml`), both unminified and with `--minify --cleanDestinationDir`.
- Testing `hugo.exe` uncovered a real runtime bug in `crates/al-runtime/src/linux64_exec.rs`: `map_kuser_shared_data()` mapped `0x7FFE0000` as a one-shot frozen snapshot, causing Go's monotonic timer to always report `Total in 0 ms` and suffer severe scheduling stalls (`1.67 s` to `14.22 s`, with 1/7 runs timing out at `15 s`). Fixed it with a dual-view `memfd_create` + `MAP_SHARED` mapping and a 1 ms host updater thread using Windows NT's seqlock store order. After the fix, 10/10 `hugo.exe --minify` runs finished in `1.59 s` to `2.51 s` with real `Total in 519 ms` to `841 ms` timings and zero timeouts.

Zero external crates were added. Only `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/tests.rs`, and this devlog entry were modified.

## Official Binaries

All downloads, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w97_654/`.

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `lua54.exe` | `5.4.2` | MIT | `122,006` B | `ad3fe0942417e7b29aa90193c3a2848f365033653569fd77d4c1fcda375c05a4` (zip `5f1e1385...`) | 15 sections, 0 relocs, 2 TLS callbacks, 115 SEH entries, 108 imports (`lua54.dll` 39 loaded dynamically at runtime) |
| `lua54.dll` | `5.4.2` | MIT | `356,234` B | `0fe22c4f44465370bc44dcf47370052edf19a006b1ccc3f36a19ee30eff20955` | Loaded dynamically alongside `lua54.exe` (`dyn_load=1`) |
| `luac54.exe` | `5.4.2` | MIT | `299,268` B | `9547ac767726d0c149dac5cdde2766ae5a80e506271c7c03b446c8c0f699c294` | 15 sections, 0 relocs, 2 TLS callbacks, 636 SEH entries, 85 imports (`unresolved=0`) |
| `rg.exe` | `16.0.0` | MIT/Unlicense | `4,074,496` B | `a140ac0ec5346e6aa59e13bdb09f001237632bafcede54c13b885e08efcecf64` (zip `f418ae83...` matched GitHub release digest) | 7 sections, 13,388 relocs, 0 TLS callbacks, 3,854 SEH entries, 132 imports (`unresolved=0`) |
| `hugo.exe` | `v0.173.0` | Apache-2.0 | `65,227,264` B | `cf9b4d1957a2ab1ee27b429a7b8ea93d59567a313af9f3b29af546bbd08f8dde` (zip `4c5d4d2a...` matched GitHub release digest) | 7 sections, 0 relocs, 0 TLS callbacks, 38,534 SEH entries, 50 imports (`unresolved=0`) |

## Runtime Fix (`crates/al-runtime/src/linux64_exec*`)

1. **Live dual-view `KUSER_SHARED_DATA` clocks at `0x7FFE0000` (`hugo.exe` frozen clock and stalls):**
   - Root cause: `map_kuser_shared_data()` populated `InterruptTime` (`0x0008`) with a hardcoded `10_000_000` (1 s), `TickCountQuad` (`0x0320`) with a hardcoded `1000`, and `SystemTime` (`0x0014`) once at startup, then called `mprotect(..., PROT_READ)` and never updated them again. Go's Windows runtime reads `InterruptTime` directly from `0x7FFE0008`, so `hugo.exe` always printed `Total in 0 ms` and experienced severe scheduling stalls (`1.67 s` to `14.22 s`, with 1/7 runs hitting `timeout 15s` at `RC=124`).
   - Fix: Replaced the static mapping with `KuserSharedDataGuard`, backed by `memfd_create` + two `MAP_SHARED` views (`map_kuser_shared_data_dual_view`). The guest view at `0x7FFE0000` stays strictly read-only (`PROT_READ` via `MAP_FIXED_NOREPLACE`), while a private writable host alias is refreshed every 1 ms by a dedicated `al-kuser-clock` thread that stops and joins cleanly on drop before unmapping both views. Clock updates write `TickCountLowDeprecated` (`0x0000`), `InterruptTime` (`0x0008`), `SystemTime` (`0x0014`), and `TickCountQuad` (`0x0320`, scaled for `TickCountMultiplier = 0x0FA0_0000` = 15.625 ms/tick) using `AtomicU32`/`AtomicI32` stores in Windows NT's seqlock order (`High2Time` -> `LowPart` -> `High1Time`) so lock-free readers never observe torn 64-bit timestamps. Falls back to the previous static mapping if `memfd_create` or `MAP_SHARED` is unavailable.
   - Reused existing `extern "C"` `mmap` signature (`offset: isize`) to match `linux_abi.rs` and `mapper.rs` with zero `clashing_extern_declarations` warnings.
2. **Unit test (`crates/al-runtime/src/linux64_exec/tests.rs`):**
   - `kuser_shared_data_is_read_only_and_advances_clocks_monotonically`: verifies `0x7FFE0000` has `r--` permissions in `/proc/self/maps`, reads `InterruptTime`, `SystemTime`, and `TickCountQuad` through the NT seqlock loop before and after a 40 ms sleep, confirms all three advance monotonically, and verifies clean unmapping on drop.

### Out-of-scope note (`al-hle` sandbox stubs)

- Lua's `os.execute` (`msvcrt.dll!system`) and `io.popen` (`msvcrt.dll!_popen` / `_pclose`) returned `-1` / `nil` because `crates/al-hle/src/win64_os_ext/cli_batch14_ext.rs` intentionally marks `system`, `_popen`, and `_pclose` as `ImportResolution::HleStubbed` (returning `EACCES` inside `cli_batch14_ext` rather than spawning a host shell). As a minor note, `lua54.exe` printed `No error` for `io.popen` because `cli_batch14_ext` updates its own `last_errno` field instead of the guest CRT `_errno()` slot. Left untouched because `crates/al-hle/` is outside this task's file scope and arbitrary host shell execution should stay sandboxed.

## Live Run Results (`al-run --exec --no-gpu`, `timeout 15s`)

### Before vs. After `KUSER_SHARED_DATA` Fix (`hugo.exe --minify`, 15 s timeout)

- **Before fix (7 runs):** 6 passed, 1 timed out (`RC=124` at `15,087 ms`); wall times `1,672 ms` to `14,222 ms` (`al-run` internal `1,818.96 ms` to `10,633.12 ms`); every run reported `Total in 0 ms`.
- **After fix (10 runs):** 10/10 passed (`RC=0`, `hle_errors=0`, `wx_violations=0`); total elapsed `1,586 ms` to `2,508 ms` (`al-run` internal `1,102.29 ms` to `1,844.47 ms`); Hugo reported real monotonic timings `Total in 519 ms` to `841 ms` and live UTC `<p class=built-at>2026-12-23T02:49:35Z</p>`.

### Full Workload Table (Post-Fix)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `lua54.exe -v` | `0` (`crt_exit`) | `619` / `0` | `0` | `250.73 ms` | `Lua 5.4.2` (`dyn_load=1` for `lua54.dll`) |
| `luac54.exe -v` | `0` (`crt_exit`) | `15` / `0` | `0` | `114.60 ms` | `Lua 5.4.2` |
| `lua54.exe script.lua` | `0` (`crt_exit`) | `1410` / `0` | `0` | `176.35 ms` | Loaded `mathutil.lua`, passed coroutines/tables/metatables/patterns/file I/O (`ALL_LUA_CHECKS_PASSED`, `IO_BYTES=91`) |
| `luac54.exe -o script.luac script.lua` | `0` (`crt_exit`) | `511` / `0` | `0` | `199.76 ms` | Emitted `3,615` B `script.luac` |
| `lua54.exe script.luac` | `0` (`crt_exit`) | `1322` / `0` | `0` | `119.52 ms` | Identical output and `lua_io_out.txt` (`ALL_LUA_CHECKS_PASSED`, `IO_BYTES=91`) |
| `lua54.exe extra.lua` (`pcall`/`string.pack`/`utf8`/`os.time`/`io.tmpfile`) | `0` (`crt_exit`) | `774` / `0` | `0` | `142.51 ms` | `EXTRA_LUA_OK time=1797992671 date=2026-12-23 clock=0.0930` |
| `lua54.exe -` (stdin) | `0` (`crt_exit`) | `655` / `0` | `0` | `100.80 ms` | `FROM_STDIN=42` |
| `rg.exe --version` | `0` (`ExitProcess`) | `608` / `0` | `0` | `163.49 ms` | `ripgrep 16.0.0`, `+pcre2`, `PCRE2 10.45` (JIT available) |
| `rg.exe -j 4 --no-require-git -n ERR_[A-Z0-9_]+ .` | `0` (`ExitProcess`) | - / `0` | `0` | - | Exact match vs Python `re`: `21/21` lines across 15 files |
| `rg.exe -j 4 --no-require-git --json TODO:\s+.* .` | `0` (`ExitProcess`) | - / `0` | `0` | - | Exact match vs Python `re`: `10/10` (`begin=10`, `match=10`, `end=10`, `summary=1`) |
| `rg.exe -j 4 --no-require-git -P -n (?<=ERR_)[A-Z0-9_]+ .` | `0` (`ExitProcess`) | - / `0` | `0` | - | Exact match vs Python `re`: `21/21` (PCRE2 lookbehind) |
| `rg.exe -j 4 --stats -n fn\s+\w+\( .` | `0` (`ExitProcess`) | `38544` / `0` | `0` | `291.66 ms` | `32` matches, `32` matched lines, `26` files matched, `33` files searched |
| `rg.exe --no-require-git -n café .` (UTF-8) | `0` (`ExitProcess`) | `22364` / `0` | `0` | `287.65 ms` | Matched `docs\errors.md:7` |
| `rg.exe -n ERR_` (stdin pipe) | `0` (`ExitProcess`) | `17147` / `0` | `0` | `236.67 ms` | Matched lines 3-6 from `docs/errors.md` |
| `rg.exe -j 8 --no-require-git --sort path -c ERR_[A-Z0-9_]+ .` | `0` (`ExitProcess`) | `25598` / `0` | `0` | `3054.64 ms` | Sorted per-file counts matching Python `re` |
| `hugo.exe version` | `0` (`ExitProcess`) | `1476` / `0` | `0` | `603.34 ms` | `hugo v0.173.0-25edd77351ed79b7d1d576d192f449f2f7d6bd59 windows/amd64` |
| `hugo.exe env` | `0` (`ExitProcess`) | `1512` / `0` | `0` | `885.52 ms` | `GOOS="windows"`, `GOARCH="amd64"`, `GOVERSION="go1.27.5"` |
| `hugo.exe --source site list all` | `0` (`ExitProcess`) | `2893` / `0` | `0` | `1498.33 ms` | Listed all 6 content pages in CSV |
| `hugo.exe --source site --destination D:/public` | `0` (`ExitProcess`) | `6459` / `0` | `0` | `1169.88 ms` | `Pages=28`, `Static=1`, `Total in 561 ms`, `29` files generated |
| `hugo.exe --source site --destination ../public_min --minify` (10x) | `0` (`ExitProcess`) | - / `0` | `0` | `1102.29-1844.47 ms` | 10/10 passed, `Total in 519-841 ms`, `sitemap.xml` `1956` -> `1740` B |

Note: Hugo v0.173.0 removed `languageCode` in favor of `locale` in `hugo.toml`; updating the fixture config resolved the config error. For `rg.exe`, `.gitignore` rules require a git repo or `--no-require-git` by default.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`247 passed; 0 failed; 2 ignored; 12.41s`)
  - `cargo run -p xtask -- policy`: passed (`1259` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
