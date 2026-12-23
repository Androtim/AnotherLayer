# Entry #692: M12 Prebuilt `KTX-Software`, `Rerun`, and `ast-grep` on Linux plus 10 Win32/CRT/MSVCP140 Exports

**Date:** 2026-12-23
**Branch:** `entry692-m12-prebuilt-ktx-rerun-astgrep-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed three unmodified official prebuilt Windows x64 open-source suites (zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL: `KhronosGroup/KTX-Software` `v4.4.2` (`Apache-2.0`, C++ MSVC), `rerun-io/rerun` `0.47.0` (`MIT` / `Apache-2.0`, Rust MSVC), and `ast-grep/ast-grep` `0.51.4` (`MIT`, Rust MSVC).

- **10 missing Win32/CRT/MSVCP140 HLE exports implemented and unit-tested** inside `crates/al-hle/src/win64_os_ext/`:
  - `gui_apps_batch9.rs`: `ucrtbase.dll` / `msvcrt.dll` `_splitpath_s` (covering `api-ms-win-crt-filesystem-l1-1-0.dll!_splitpath_s`) and `_wmktemp_s` (covering `api-ms-win-crt-stdio-l1-1-0.dll!_wmktemp_s`).
  - `msvcp140_ext.rs`: `??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@` (`OSTREAM_VBTABLE`), `?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ`, `?clear@ios_base@std@@QEAAXH@Z`, `?id@?$numpunct@_W@std@@2V0locale@2@A`, `?id@?$numpunct@D@std@@2V0locale@2@A`, `?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z`, `?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z`, and `_Mbrtowc` (delegating to `ucrt_cli_ext::hle_crt_mbrtowc`).
- **`KhronosGroup/KTX-Software` `v4.4.2` (`Apache-2.0`, C++ MSVC):** Extracted from the official NSIS installer (`KTX-Software-4.4.2-Windows-x64.exe`) with standalone `7zz` (`26.06`). After adding the 10 exports, `ktx.dll` moved from `116/117` to `117/117` Linux HLE imports (`unresolved=0`), and every audited tool reached `0` missing OS/CRT exports (only sibling `ktx.dll` symbols remain in static single-PE `--inspect-only`). `toktx.exe --version`, `toktx.exe --help`, `ktxinfo.exe --help`, `ktxsc.exe --help`, and `ktx2ktx2.exe --help` all exited `0` (`crt_exit`) with `hle_errors=0`, `wx_violations=0`, and `rows_lost=0`. Two out-of-scope runtime blockers prevented full KTX2 encode/validate round-trips and are captured verbatim below.
- **`rerun-io/rerun` `0.47.0` (`MIT` / `Apache-2.0`, Rust MSVC, `245,222,400` B):** Resolved `572/572` static imports on Linux HLE (`unresolved=0`). `--version`, `--help`, `rrd --help`, and `analytics config` all exited `0` with `hle_errors=0`, `wx_violations=0`, and `rows_lost=0`. A `timeout 12s` `AL_HEADLESS=1` viewer probe launched the relay server on `127.0.0.1:9876`, initialized `eframe`, and captured an out-of-scope panic in `crates/al-rhi/src/vulkan_3d.rs:622:28` (`attempt to multiply with overflow`).
- **`ast-grep/ast-grep` `0.51.4` (`MIT`, Rust MSVC, `57,636,864` B):** Resolved `177/177` static imports on Linux HLE (`unresolved=0`). `sg.exe --version`, `ast-grep.exe --version`, all `7/7` structural AST JSON searches across Rust, C, and Python fixtures, and structural rewrite (`old_calc($A, $B)` to `new_calc($B, $A)` with `--update-all`) passed with `exit_code=0`, exact output match against Python verification, `hle_errors=0`, `wx_violations=0`, and `rows_lost=0`.

## Official Binaries

All downloads, standalone `7zz`, fixtures, inspection logs, trace JSONs, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w107_692/`.

- `KTX-Software-4.4.2-Windows-x64.exe` (`v4.4.2`, `6,417,024` B): `1f323b0fec19794f5e6c0425a61d4b1da396872a10be862d105f4f4b2d2957fe`
  - `https://github.com/KhronosGroup/KTX-Software/releases/download/v4.4.2/KTX-Software-4.4.2-Windows-x64.exe`
- `rerun-cli-0.47.0-x86_64-pc-windows-msvc.exe` (`0.47.0`, `245,222,400` B): `91cbff04433249f207d692502c7e85dca68485829e2786d4c5c473e627629ad9`
  - `https://github.com/rerun-io/rerun/releases/download/0.47.0/rerun-cli-0.47.0-x86_64-pc-windows-msvc.exe`
- `app-x86_64-pc-windows-msvc.zip` (`0.51.4`, `16,909,217` B): `815abb95d923b4468dc5cae419b8e5af337de2622711cff51545539294114295`
  - `https://github.com/ast-grep/ast-grep/releases/download/0.51.4/app-x86_64-pc-windows-msvc.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `ktx.exe` | `v4.4.2` | Apache-2.0 | `2,034,592` B | `9718ed380605db33e18a74621978434cedaf119fa4fe25e142a30cabe02c34ef` | 7 sections, 26 reloc blocks / 1,974 entries, 8 B TLS (0 callbacks), 4,089 SEH, 375,328 insns, 276 imports (Linux `225/276`, 51 `ktx.dll` only) |
| `toktx.exe` | `v4.4.2` | Apache-2.0 | `740,256` B | `d6de473e340d1ad643146945c49b223e3ec7bc7a8a48b3f5f7698690f8eca5d5` | 7 sections, 12 reloc blocks / 768 entries, 8 B TLS (0 callbacks), 1,228 SEH, 136,767 insns, 209 imports (Linux `195/209`, 14 `ktx.dll` only) |
| `ktxinfo.exe` | `v4.4.2` | Apache-2.0 | `62,880` B | `07abbae1f24cb4140b79798ddc8dfac281523838bf0cbbf1197234193e6acded` | 7 sections, 3 reloc blocks / 56 entries, 8 B TLS (0 callbacks), 120 SEH, 6,255 insns, 86 imports (Linux `85/86`, 1 `ktx.dll` only) |
| `ktx2check.exe` | `v4.4.2` | Apache-2.0 | `303,008` B | `170e5d447796d312f65d58a4aea3437a9b31732c4dc26ce9f852c7e52c4a9d95` | 7 sections, 6 reloc blocks / 210 entries, 620 SEH, 174 imports (Linux `161/174`, 13 `ktx.dll` only) |
| `ktx2ktx2.exe` | `v4.4.2` | Apache-2.0 | `78,240` B | `9187c27900fe48f4929d5c7e65a976d31d57e694bfda36ba5d923011e635e355` | 7 sections, 4 reloc blocks / 92 entries, 154 SEH, 115 imports (Linux `107/115`, 8 `ktx.dll` only) |
| `ktxsc.exe` | `v4.4.2` | Apache-2.0 | `133,024` B | `faa9acd10eed76342ddd7fd36f0870bd51b1cae5139e8546e26d6ba5a882a005` | 7 sections, 4 reloc blocks / 134 entries, 258 SEH, 138 imports (Linux `129/138`, 9 `ktx.dll` only) |
| `ktx.dll` | `v4.4.2` | Apache-2.0 | `2,420,128` B | `6a5bfec1731cbb41e36a54bba56c67b58a78e05acef809fed20190588178d873` | 6 sections, 18 reloc blocks / 620 entries, 0 B TLS, 1,352 SEH, 379,286 insns, 117 imports (Linux `117/117`, `unresolved=0`) |
| `rerun.exe` | `0.47.0` | MIT / Apache-2.0 | `245,222,400` B | `91cbff04433249f207d692502c7e85dca68485829e2786d4c5c473e627629ad9` | 5 sections, 3,275 reloc blocks / 342,450 entries, 2,268 B TLS (3 callbacks), 148,333 SEH, 35,725,753 insns, 572 imports (`hle=45 host=500 stub=27 unres=0`, Linux `572/572`) |
| `sg.exe` | `0.51.4` | MIT | `57,636,864` B | `3d958b8350df8434e61a0a70a10080a1cca4e45880559601314e223824bfcbbc` | 5 sections, 231 reloc blocks / 26,476 entries, 1,032 B TLS (0 callbacks), 31,992 SEH, 2,839,871 insns, 177 imports (`hle=24 host=151 stub=2 unres=0`, Linux `177/177`) |
| `ast-grep.exe` | `0.51.4` | MIT | `57,635,840` B | `1c77cb560e75d738160303c9c6fbc66332cc763d8b2e789428edecb2237fc44e` | Sibling non-deprecated CLI binary from the same official archive |

## HLE Changes (`crates/al-hle/src/win64_os_ext/`)

Before adding exports, `KTX-Software` failed to load with `10` unique missing OS/CRT/MSVCP140 exports (`ktx.dll` missed `api-ms-win-crt-filesystem-l1-1-0.dll!_splitpath_s`; `ktxsc.exe` missed `api-ms-win-crt-stdio-l1-1-0.dll!_wmktemp_s`; `ktx.exe` and `toktx.exe` missed `8` `MSVCP140.dll` exports).

1. `crates/al-hle/src/win64_os_ext/gui_apps_batch9.rs`
   - `ucrtbase.dll` / `msvcrt.dll` `_splitpath_s`: mirrors `hle_wsplitpath_s` for narrow `char` paths with drive, dir, filename, and extension splitting plus `EINVAL`/`ERANGE` validation.
   - `ucrtbase.dll` / `msvcrt.dll` `_wmktemp_s`: replaces trailing 6 UTF-16 `X` characters with a deterministic counter suffix (`a00001`..), returning `EINVAL` for null/short/malformed templates.
2. `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs`
   - `??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@`: static `[i32; 2] = [0, 0x10]` MSVC x64 virtual base table.
   - `?id@?$numpunct@_W@std@@2V0locale@2@A` and `?id@?$numpunct@D@std@@2V0locale@2@A`: static `AtomicUsize` facet identity exports (`3` and `4`).
   - `?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ`: populates the 44-byte MSVC x64 `_Cvtvec` struct (`_Page=0`, `_Mbcurmax=1`, `_Isclocale=1`, zeroed `_Isleadbyte[32]`).
   - `?clear@ios_base@std@@QEAAXH@Z`: updates `ios_base::_Mystate` at offset `+16` masked to `eofbit | failbit | badbit`.
   - `?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z`: dispatches to guest `vtable[10]` when present and distinct from `DUMMY_FACET_VTABLE`, otherwise writes `[0, -1, 0]`.
   - `?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z`: swaps `_Chcount` (`+0x08`) and `basic_ios` fields (`0x10..0x59`) via each object's `vbtable[1]`.
   - `_Mbrtowc`: wraps `ucrt_cli_ext::hle_crt_mbrtowc`, returning `i32`.

Unit tests were added in both files covering all 10 new exports, and `pre_emit_hle_catalog_has_no_duplicates_and_wires_os_ext_groups` passed with zero duplicate exports.

## Out-of-Scope Runtime Blockers

Per strict file scope, neither `crates/al-runtime/` nor `crates/al-rhi/` was modified. Exact findings:

1. **`crates/al-runtime/src/linux64_exec.rs:2397-2409` (`is_msvcp_data_export`):** Currently lists only `cout`, `cerr`, `clog`, `cin`, `ctype<char>::id`, `collate<char>::id`, and `_BADOFF`. It does not yet include `??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@`, `?id@?$numpunct@D@std@@2V0locale@2@A`, or `?id@?$numpunct@_W@std@@2V0locale@2@A`. As a result, `linux64_exec` wrapped `OSTREAM_VBTABLE` in an x86 counter tail-jump thunk instead of binding the data address directly into the guest IAT. Both `ktx.exe` and `ktx2check.exe` dereferenced `[vbtable + 4]` inside static ostream initialization and faulted with `EXCEPTION_ACCESS_VIOLATION (0xc0000005)`:
   - `ktx.exe+0x1a988` (`mov QWORD PTR [rax+rsi*1], rcx`, write fault at `0x0000776e76ebfb38` with base `0x0000776dff600000`).
   - `ktx2check.exe+0x2e356` (`mov QWORD PTR [rax+rsi*1], rcx`, write fault at `0x00007c9f91a25158` with base `0x00007c9f14ff0000`).
2. **`toktx.exe` conversion commands (`CxxThrowException`):** `toktx.exe --t2 tex_simple.ktx2 tex_128.png`, `--t2 --genmipmap --encode uastc`, `--t2 --genmipmap --encode etc1s`, and even `--t2 out.ktx2 does_not_exist.png` all loaded `ktx.dll` cleanly (`finalize_wx` succeeded for both PE images, `hle_errors=0`, `wx_violations=0`) and then terminated via `CxxThrowException (0xe06d7363)` during option/stream setup at `hle_calls=85-105`. Because `toktx.exe` did not write output files, `ktxinfo.exe` correctly returned `exit_code=2` (`could not open input file "tex_uastc.ktx2". No such file or directory`).
3. **`rerun.exe` headless viewer (`AL_HEADLESS=1`, `timeout 12s`):** After launching `re_relay_server` on `127.0.0.1:9876`, logging sandboxed relay error (`The handle is invalid. (os error 6)`) and expected sandboxed DNS failure (`Win32 error 0x00002751. (os error 10065)`), plus `WARN eframe::native::app_icon: Failed to create HICON`, thread `al-linux-pe64-main` panicked inside `crates/al-rhi/src/vulkan_3d.rs:622:28` with `attempt to multiply with overflow` (`panic in a function that cannot unwind`).

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with rebuilt `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry692-m12-prebuilt-ktx-rerun-astgrep-and-hle-exports` (based on `9fbea1d`).

### `KhronosGroup/KTX-Software` `v4.4.2` (C++ MSVC, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall (`duration_us`) | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `toktx.exe --version` | `0` (`crt_exit`) | `57` / `0` | `0` | `394,079 us` | Printed `toktx v4.4.2` |
| `toktx.exe --help` | `0` (`crt_exit`) | `71` / `0` | `0` | `323.92 ms` | Printed full `toktx` usage |
| `ktxinfo.exe --help` | `0` (`crt_exit`) | `41` / `0` | `0` | `313,665 us` | Printed full `ktxinfo` usage |
| `ktxsc.exe --help` | `0` (`crt_exit`) | `60` / `0` | `0` | `402,118 us` | Printed `ktxsc` usage |
| `ktx2ktx2.exe --help` | `0` (`crt_exit`) | `43` / `0` | `0` | `364,191 us` | Printed `ktx2ktx2` usage |
| `ktxinfo.exe tex_uastc.ktx2` | `2` (`crt_exit`) | `51` / `0` | `0` | `416.81 ms` | Clean `No such file or directory` diagnostic |
| `toktx.exe --t2 --genmipmap --encode uastc ...` | `3765269347` (`CxxThrowException`) | `95` / `0` | `0` | `1,168,195 us` | Loaded `ktx.dll`; threw `0xe06d7363` before writing output |
| `ktx.exe --version` | `3221225477` (`SignalFault`) | `249` / `0` | `0` | `647,606 us` | Blocked by `is_msvcp_data_export` missing `??_8...` |
| `ktx2check.exe tex_uastc.ktx2` | `3221225477` (`SignalFault`) | `6` / `0` | `0` | `358,718 us` | Blocked by `is_msvcp_data_export` missing `??_8...` |

### `rerun-io/rerun` `0.47.0` (Rust MSVC, MIT / Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall (`duration_us`) | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rerun.exe --version` | `0` (`crt_exit`) | `1,598` / `0` | `0` | `5,006,191 us` | Printed first-run notice and `rerun-cli 0.47.0` (`av1 ffmpeg nasm`) |
| `rerun.exe --help` | `0` (`ExitProcess`) | `204` / `0` | `0` | `7,224,537 us` | Printed full CLI usage and examples |
| `rerun.exe rrd --help` | `0` (`ExitProcess`) | `173` / `0` | `0` | `5,607,518 us` | Printed all `rrd` subcommands (`compare`, `filter`, `merge`, `migrate`, `optimize`, `print`, `route`, `split`, `stats`, `verify`) |
| `rerun.exe analytics config` | `0` (`crt_exit`) | `2,481` / `0` | `0` | `6,610,169 us` | Generated sandboxed analytics JSON (`analytics_enabled: true`) |
| `AL_HEADLESS=1 timeout 12s rerun.exe` | Panic in `al-rhi` | N/A | `0` | `12 s` | Started relay on `127.0.0.1:9876`, hit `vulkan_3d.rs:622:28` overflow panic |

### `ast-grep/ast-grep` `0.51.4` (Rust MSVC, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Result |
| :--- | :---: | :---: | :---: | :--- |
| `sg.exe --version` | `0` (`ExitProcess`) | `1,933` / `0` | `0` | `ast-grep 0.51.4` (with deprecation notice pointing to `ast-grep.exe`) |
| `ast-grep.exe --version` | `0` (`ExitProcess`) | `1,928` / `0` | `0` | `ast-grep 0.51.4` |
| `sg.exe run -p 'pub fn $NAME($$$ARGS) -> $RET { $$$BODY }' -l rust --json sample.rs` | `0` (`crt_exit`) | `6,588` / `0` | `0` | Exact match: `['add', 'greet']` |
| `sg.exe run -p 'fn $NAME($$$ARGS) -> $RET { $$$BODY }' -l rust --json sample.rs` | `0` (`crt_exit`) | `6,989` / `0` | `0` | Exact match: `['helper']` |
| `sg.exe run -p 'old_calc($$$ARGS)' -l rust --json sample.rs` | `0` (`crt_exit`) | `6,442` / `0` | `0` | Exact match: `['old_calc(x, y)', 'old_calc(y, z)']` |
| `sg.exe run -p 'int $NAME($$$ARGS) { $$$BODY }' -l c --json sample.c` | `0` (`crt_exit`) | `8,263` / `0` | `0` | Exact match: `['sum_two', 'compute_value']` |
| `sg.exe run -p 'old_calc($A, $B)' -l c --json sample.c` | `0` (`crt_exit`) | `7,931` / `0` | `0` | Exact match: `['old_calc(x, 42)']` |
| `sg.exe run -p 'def $NAME($$$ARGS): $$$BODY' -l python --json sample.py` | `0` (`crt_exit`) | `13,932` / `0` | `0` | Exact match: `['multiply', 'run_pipeline']` |
| `sg.exe run -p 'old_calc($$$ARGS)' -l python --json sample.py` | `0` (`crt_exit`) | `13,815` / `0` | `0` | Exact match: `['old_calc(x, 7)']` |
| `sg.exe run -p 'old_calc($A, $B)' -r 'new_calc($B, $A)' -l rust --update-all sample_rw.rs` | `0` (`crt_exit`) | `7,328` / `0` | `0` | Applied 2 changes; byte-exact match against Python reference |

## Fixture & Output SHA-256 Hashes

- `fixtures/tex_128.png` (`21,882` B): `2390ed22b31368527ab5d8c26cbefdeab31621411c1e4f9cc2c0c05e4efe23c7`
- `fixtures/sample.rs` (`223` B): `d1a8ffbc85c03353b9ad7b9a3245491c78b27d404fc4622d51a37a7ab34a1417`
- `fixtures/sample.c` (`127` B): `ae76eb2b587547f3a8aee790de1b57758c765c43c30f9d12f20609c9806efbe3`
- `fixtures/sample.py` (`85` B): `306c6b0e78f4e98adbf13f764cfa51663ac777148196ae23211a133962f4c55c`
- `out/astgrep/sample_rw.rs` (`223` B): `ad6d4ccde67426b7b3ae4544a08ab2a34c214c72fac91d3ee6d0c629bd137f85`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `29.55s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 13s`).
  - `cargo test -p al-hle --lib -q`: passed (`1135 passed; 0 failed; 1 ignored; 13.29s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0 ignored; 0.04s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`3m 44s`).
  - `cargo run -p xtask -- policy`: `PASS (1314 files scanned under /mnt/d/AnotherLayer-wt-692)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-692)`.
