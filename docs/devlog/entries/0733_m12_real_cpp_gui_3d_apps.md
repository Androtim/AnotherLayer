# Entry #733: M12 Real Prebuilt C/C++, Go, and Zig Windows Apps on Linux plus `GetProcessWorkingSetSize`

**Date:** 2026-12-23
**Branch:** `entry733-m12-real-cpp-gui-3d-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Tested official unmodified prebuilt Windows x64 open-source releases (permissive licenses only, zero recompilation, zero downloaded binaries committed) across four distinct compiler and UI stacks under `al-run` on Linux (WSL/WSLg):

- **`dfranx/SHADERed` (`v1.5.6`, MIT, C++ / MSVC / Dear ImGui / SDL2 / OpenGL shader IDE):** Launched live on WSLg and rendered a full docked IDE UI with a crisp 3D red/green/blue cube in the Preview viewport (`1654x840`, `812,797` non-black pixels, `FPS: 19.14` on `llvmpipe`). Exited `0` via `crt_exit` with `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
- **`love2d/love` (`11.5`, zlib, C++ / MSVC / LuaJIT / SDL2 / OpenAL / OpenGL 2D engine):** Loaded its 7 side-by-side DLLs (`love.dll`, `SDL2.dll`, `OpenAL32.dll`, `lua51.dll`, `mpg123.dll`, `msvcp120.dll`, `msvcr120.dll`), resolved `456` dynamic `GetProcAddress` calls, and rendered 30 live frames on WSLg showing the classic LOVE 11.5 yellow duck balloon and clouds default screen (`800x600`, `480,000/480,000` non-black pixels). Exited `0` via `ExitProcess` with `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
- **`duckdb/duckdb` (`v2.0.1`, MIT, C++ / MSVC analytical SQL engine, `62.8 MB`, `178,523` SEH entries):** Resolved `190/190` static imports (`unresolved=0`) and executed `--version` and a real SQL `SELECT` query producing a formatted Unicode table output. Both runs exited `0` via `ExitProcess` with `hle_errors=0` and `wx_violations=0`.
- **`tigerbeetle/tigerbeetle` (`v0.18.2`, Apache-2.0, Zig database):** Surfaced 1 missing static Win64 import (`KERNEL32.dll!GetProcessWorkingSetSize`, `102/103`). Implemented `GetProcessWorkingSetSize` inside `crates/al-hle/src/win64_os_ext/cli_batch14_ext.rs` (zero external crates, zero edits outside `crates/al-hle/src/win64_os_ext/`). Rebuilt `al-run`, reached **`103/103`** (`unresolved=0`), and ran `version`, `version --verbose` (parsing its own PE64 multiversioning header and checksums across 5 bundled releases), and `--help` cleanly (`exit_code=0`, `hle_errors=0`, `wx_violations=0`).
- **`ninja-build/ninja` (`v1.13.2`, Apache-2.0, C++ / MSVC build tool):** Resolved `136/136` static imports (`unresolved=0`) and passed `--version`, `-t list`, `-t graph` (emitting a valid Graphviz DAG), and `-n` dry-run build planning (`exit_code=0`, `hle_errors=0`, `wx_violations=0`). `-h` printed full usage and exited `1` (standard Ninja behavior).
- **`junegunn/fzf` (`v0.76.0`, MIT, Go fuzzy finder):** Resolved `48/48` static imports (`unresolved=0`) and passed `--version`, `--help`, and stdin fuzzy filtering (`--filter=ap` matching `apple`, `apricot`, `grape`) with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`.

Also inspected and probed two additional GUI/profiler releases as diagnostic baselines (not yet cleanly passing):
- **`wolfpld/tracy` (`v0.15.1`, BSD-3-Clause, C++):** `tracy-csvexport.exe --help` (`exit_code=0`, `144/144`) and `tracy-capture.exe --help` (`exit_code=1` usage, `150/150`) ran cleanly with `hle_errors=0` and `wx_violations=0`. `tracy-profiler.exe` (`504/504` Linux HLE coverage) wrote a `4.6 MB` capture PNG containing only the dark gray clear color and timed out at 40s.
- **`lite-xl/lite-xl` (`v2.1.8`, MIT, C / MinGW-w64 / SDL2 GDI text editor):** Static audit reached `442/442` (`unresolved=0`), and live runs timed out before producing a frame capture.

## HLE Changes (`crates/al-hle/src/win64_os_ext/cli_batch14_ext.rs`)

1. **`kernel32.dll` / `kernelbase.dll` `GetProcessWorkingSetSize`:**
   - Added `hle_get_process_working_set_size(h_process, lp_minimum_working_set_size, lp_maximum_working_set_size)` right next to the existing `GetProcessWorkingSetSizeEx` export.
   - Validates `h_process` via `is_valid_process_handle` (`ERROR_INVALID_HANDLE` on invalid handles) and both output pointers via `is_valid_guest_mut_ptr` (`ERROR_INVALID_PARAMETER` on null/low pointers).
   - Writes standard default Windows working set limits (`204_800` min, `1_413_120` max) with `ERROR_SUCCESS` and returns `1`.
   - Registered in `classify_export` (`ImportResolution::HleImplemented`) and `lookup_export` (already routed through `win64_os_ext/mod.rs`).
2. **Unit test coverage:** Extended `cli_batch14_ext::tests::cli_batch14_exports_classify_and_resolve` and the functional working-set test to verify classification, symbol lookup, valid output values, invalid handle error (`ERROR_INVALID_HANDLE`), and null pointer error (`ERROR_INVALID_PARAMETER`).

### `tigerbeetle.exe` Before and After

- Before: `Linux HLE Import Coverage: handled=102/103 unresolved=1` (`KERNEL32.dll!GetProcessWorkingSetSize`), load aborted before entry.
- After: `Linux HLE Import Coverage: handled=103/103 unresolved=0`, `version`, `version --verbose`, and `--help` all exited `0` via `ExitProcess` with `hle_errors=0` and `wx_violations=0`.

## Official Archives and Binaries

All archives were downloaded into `/tmp/al_test_733/zips/` and extracted into `/tmp/al_test_733/apps/` (outside the repo).

### Downloads

| Archive | Size | SHA-256 | Source |
| :--- | :---: | :--- | :--- |
| `shadered.zip` | `13,710,511` B | `6a2b52ceefd9d6f41456639b8a3924827a37b92e5fa02bec703fc494a7a822ec` | `dfranx/SHADERed` `v1.5.6` (`Win64.zip`) |
| `love.zip` | `4,512,260` B | `ba6e56be2685e53c81779136fe5a3ab64920508babc2e74369` | `love2d/love` `11.5` (`love-11.5-win64.zip`) |
| `duckdb.zip` | `19,890,817` B | `9df372514a06e9edbdca294cc43fdfbfc4e80799c8292d0964239cfcbb8718cf` | `duckdb/duckdb` `v2.0.1` (`duckdb-cli-windows-amd64.zip`) |
| `tigerbeetle.zip` | `7,463,093` B | `1f99eb0ef155387868f87a4249cc02382768218a17b96d832909b75c412239a8` | `tigerbeetle/tigerbeetle` `0.18.2` (`tigerbeetle-x86_64-windows.zip`) |
| `ninja.zip` | `291,570` B | `07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65` | `ninja-build/ninja` `v1.13.2` (`ninja-win.zip`) |
| `fzf.zip` | `2,620,738` B | `5d6a8aa923a912ca29e06e954387f7fae12db33e65d8b3600e370c2657763c42` | `junegunn/fzf` `v0.76.0` (`fzf-0.76.0-windows_amd64.zip`) |
| `tracy.zip` | `30,786,096` B | `1fd17683dc6b3abe9fab5c61fb9a65d1b752ba642eab4c47fa4096bac9ef6443` | `wolfpld/tracy` `v0.15.1` (`windows-0.15.1.zip`) |
| `lite-xl.zip` | `2,303,776` B | `de4983f8f537e3876d0c326423537914b576b6970e35b9c9cc62eafe72719ec2` | `lite-xl/lite-xl` `v2.1.8` (`lite-xl-v2.1.8-windows-x86_64.zip`) |

### Extracted PE64 Binaries

| Binary | Size | SHA-256 | Stack / License | Linux HLE |
| :--- | :---: | :--- | :--- | :---: |
| `SHADERed.exe` | `12,679,168` B | `2d608f339f021caa869136f79a81e488b427623c82e2db8b1c8ab80f0a193a76` | C++ MSVC, Dear ImGui + SDL2 + GL (MIT) | `469/626` (+ 3 side-by-side DLLs, all `0` unresolved) |
| `love.exe` | `387,072` B | `6f97b94fb0193b0a04080a069af5c0c04a47d92886379a4cb85d8905ebff93ce` | C++ MSVC, LuaJIT + SDL2 + OpenAL + GL (zlib) | `12/83` (+ 7 side-by-side DLLs) |
| `duckdb.exe` | `62,862,632` B | `b2b1e558a07c2a5978d01b52b1738b1573019b79b701e497a1a11631324cd924` | C++ MSVC (MIT) | `190/190` (`unresolved=0`) |
| `tigerbeetle.exe` | `21,857,792` B | `5f6f3d17fb47e20a337afe8cca3c6dae440a975af929187d6fca729beb22d575` | Zig (Apache-2.0) | `103/103` (`unresolved=0`) |
| `ninja.exe` | `603,648` B | `e52a7ad9538d9618c67a0bd777964e2eec8a30f68b810a2f6adce1f2daf847b8` | C++ MSVC (Apache-2.0) | `136/136` (`unresolved=0`) |
| `fzf.exe` | `6,393,344` B | `211bcf1da46e5053fec4d9c523183526b153b881809fdb7d014eb6bde9c5ed59` | Go (MIT) | `48/48` (`unresolved=0`) |
| `tracy-profiler.exe` | `49,399,808` B | `6d385df12b11c2e6ee28033aa2b9a1eae6b631d3afffc7a12f86988cde47962f` | C++ MSVC, Dear ImGui + GL (BSD-3-Clause) | `504/504` (`unresolved=0`) |
| `tracy-csvexport.exe` | `13,888,512` B | `1c24b96bfab585c9aedb7311075a6922e3cb06f7604f5a379cfa8537eadbb6b8` | C++ MSVC (BSD-3-Clause) | `144/144` (`unresolved=0`) |
| `tracy-capture.exe` | `13,992,960` B | `55e149623f497911cc5f9d3f6c7ec4d03fbd4be87cd2d9a600aa7f3bf3866d6c` | C++ MSVC (BSD-3-Clause) | `150/150` (`unresolved=0`) |
| `lite-xl.exe` | `4,544,000` B | `d628e44b783135db55436767ee691df27978e97412acac562054aade4fa2f792` | C MinGW-w64, SDL2 + Lua (MIT) | `442/442` (`unresolved=0`) |

## Live Run Results

All passing runs had `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

| Workload | Exit | HLE Calls | dynL / dynP | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `SHADERed.exe --max-frames 30` (WSLg) | `0` | `242,942` | `10 / 20` | `3901.69ms` | `1654x840`, `812,797` non-black px, docked IDE + 3D cube verified via PNG |
| `love.exe --max-frames 30` (WSLg) | `0` | `129,224` | `13 / 456` | `1428.12ms` | `800x600`, `480,000` non-black px, default duck balloon screen verified via PNG |
| `duckdb.exe --version` | `0` | `611,401` | `10 / 21` | `2134.95ms` | `v2.0.1 (Cyanoptera) 8d78114e90` |
| `duckdb.exe -c "SELECT ..."` | `0` | `619,064` | `10 / 21` | `2208.16ms` | Formatted 5-row SQL result table |
| `tigerbeetle.exe version` | `0` | `8` | `0 / 0` | `149.61ms` | `TigerBeetle version 0.18.2+45b27ba` |
| `tigerbeetle.exe version --verbose` | `0` | `114` | `0 / 1` | `343.66ms` | Bundled releases `{0.17.8..0.18.2}` + checksums |
| `tigerbeetle.exe --help` | `0` | `6` | `0 / 0` | `135.12ms` | Full CLI reference and examples |
| `ninja.exe --version` | `0` | `157` | `9 / 18` | `1253.21ms` | `1.13.2` |
| `ninja.exe -h` | `1` | `158` | `9 / 18` | `1233.08ms` | Standard Ninja usage output |
| `ninja.exe -C ws -t list` | `0` | `159` | `9 / 18` | `1143.22ms` | Listed all Ninja subtools |
| `ninja.exe -C ws -t graph` | `0` | `237` | `9 / 19` | `45.91ms` | Valid Graphviz DAG (`in.txt -> out.txt`) |
| `ninja.exe -C ws -n` | `0` | `367` | `9 / 19` | `49.77ms` | Dry-run build plan `[1/1]` |
| `fzf.exe --version` | `0` | `482` | `10 / 18` | `2158.52ms` | `0.76.0 (96b2a980)` |
| `fzf.exe --help` | `0` | `419` | `10 / 18` | `1685.41ms` | Full CLI help output |
| `fzf.exe --filter=ap` (stdin) | `0` | `490` | `10 / 20` | `1307.48ms` | Matched `apple`, `apricot`, `grape` |
| `tracy-csvexport.exe --help` | `0` | `23` | `0 / 0` | `76.89ms` | `tracy-csvexport 0.15.1 / 460c346` |
| `tracy-capture.exe --help` | `1` | `7` | `0 / 0` | `70.17ms` | Usage line printed cleanly |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings, `1m 32s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`7m 45s`).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 03s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`576 passed; 0 failed; 0 ignored; 10.65s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.05s`).
  - `al-run --exec tigerbeetle.exe --inspect-only` and live runs: confirmed `103/103` (`unresolved=0`).
- `xtask policy --root D:\AnotherLayer-wt-733` and `xtask devlog-check --root D:\AnotherLayer-wt-733`: run and passed.
