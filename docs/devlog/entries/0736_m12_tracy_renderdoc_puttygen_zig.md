# Entry #736: M12 Battle-Tested C/C++/Zig Windows GUI & Dev Tools (`Tracy`, `RenderDoc`, `PuTTYgen`, `Zig`)

**Date:** 2026-12-23
**Branch:** `entry736-m12-tracy-renderdoc-puttygen-zig`
**Milestone:** M12 (App Compatibility)

## Summary

Tested official unmodified prebuilt Windows x64 open-source releases (permissive licenses only, downloaded into `/tmp/al_test_736/`, zero downloaded binaries committed) under `al-run` on Linux (WSL/WSLg), and closed real compatibility gaps inside `crates/al-hle/src/win64_os_ext/`:

- **`wolfpld/tracy` (`v0.15.1`, BSD-3-Clause, C++ / Dear ImGui / OpenGL):**
  - Diagnosed why `tracy-profiler.exe` previously captured only a solid dark gray clear frame and timed out in Entry #733: on `SwapBuffers #1` the buffer is black (`non_zero=false`, `non_uniform=false`), on `SwapBuffers #2` Tracy clears to solid dark gray (`non_zero=true`, `non_uniform=false`), and `should_capture_before_swap` stopped retrying once `non_black > 0`. After rendering 4 startup frames (`non_uniform=true` on frames #3 and #4), Tracy enters its idle `Sleep(16)` loop until input arrives.
  - Updated `crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs` to track `last_captured_non_uniform: AtomicBool` and retry capture while early frames remain uniform solid color. Re-running `al-run --exec tracy-profiler.exe --capture ... --max-frames 4` (with zero capture env overrides) automatically captured the full rendered **Tracy Profiler 0.15.1** window (`1650x960`, `non_black_px=1584000`, `Get started` panel with icons + `Achievements` modal, `resolved_procs=69`, `unresolved=[]`, `exit_code=0 (crt_exit)`, `hle_errors=0`, `wx_violations=0`, `wall=2567.41ms`).
  - Verified a real 3-binary trace roundtrip end-to-end (`hle_errors=0`, `wx_violations=0`, all `exit_code=0`): `tracy-import-chrome.exe` converted a 3-event Chrome JSON trace to `sample.tracy` (`387 B`, `240.73ms`), `tracy-update.exe -4` recompressed it to LZ4 `sample_z.tracy` (`390 B`, `216.24ms`), and `tracy-csvexport.exe` exported the exact CSV timing rows (`RenderScene`, `MainLoop`, `PhysicsStep`, `227.12ms`).
- **`baldurk/renderdoc` (`v1.47`, MIT, C++ graphics debugger):**
  - `renderdoccmd.exe` loaded side-by-side `renderdoc.dll` (`27.7 MB`, `59,050` SEH entries) and passed `version` (`renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd`, `687.93ms`), `--help` (`3898.97ms`), `vulkanlayer --help` (`2434.34ms`), and `convert --list-formats` (`rdc`, `chrome.json`, `xml`, `zip.xml`, `603.16ms`), all with `exit_code=0 (crt_exit)`, `hle_errors=0`, and `wx_violations=0`.
  - Auditing `qrenderdoc.exe` surfaced 8 missing `MSVCP140.dll` wide-locale exports (`ctype<wchar_t>` and `collate<wchar_t>` / `_Wcscoll` / `_Wcsxfrm`). Implemented all 8 in `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs` with unit tests, raising `qrenderdoc.exe` Linux HLE coverage from `133/3465` (`unresolved=3332`) to **`141/3465`** (`MSVCP140.dll` now `32/32`, `unresolved=0`; remaining unresolved symbols are the side-by-side Qt5, Python 3.8, Shiboken2, and `renderdoc.dll` DLL imports).
  - Note on `renderdoc.dll`: static inspection reports `408/410` (`unresolved=2`: `api-ms-win-crt-heap-l1-1-0.dll!_malloc_base` and `_free_base`). Because `renderdoc.dll` also imports `malloc`, `free`, `calloc`, and `realloc` from the same DLL, those two symbols should be aliased directly to `hle_crt_malloc` / `hle_crt_free` in `al-runtime` in a follow-up rather than backed by a disconnected allocator inside `win64_os_ext`.
- **`puttygen.exe` (PuTTY `0.85`, MIT, C native Win32 dialog app from Chiark / `the.earth.li`):**
  - Static audit reached `186/186` (`unresolved=0`). Live run on WSLg rendered the full classic **PuTTY Key Generator** native Win32 dialog (`706x548`, `non_black_px=386829`, `Key`, `Actions`, `Generate`/`Load`/`Save` buttons, `RSA`/`DSA`/`ECDSA`/`EdDSA`/`SSH-1` radio buttons, `2048` bit box) in `391.43ms` with `hle_errors=0` and `wx_violations=0` (exited `1` via `ExitProcess` under `--max-frames 20`).
- **`ziglang/zig` (`0.17.1`, MIT, official Windows x64 compiler, `190 MB`, `327,016` relocations, `190,939` SEH entries):**
  - Static audit reached `345/345` (`unresolved=0`).
  - `zig.exe version` printed `0.17.1` (`exit_code=0`, `7505.16ms`).
  - `zig.exe env` printed the full VFS environment (`zig_exe = "t:\\zig.exe"`, `lib_dir = "T:\\lib"`, `target = "x86_64-windows.win10_cu...win10_cu-gnu"`, `exit_code=0`).
  - `zig.exe fmt --check badfmt.zig` flagged the unformatted file (`exit_code=1`, standard Zig behavior, `2314.75ms`).
  - `zig.exe ast-check badfmt.zig` passed (`exit_code=0`, `2242.21ms`).
  - `zig.exe build-obj add.zig -femit-bin=add.obj --cache-dir cache` ran **`4,044,221` HLE calls** (`hle_errors=0`, `wx_violations=0`, `19619.42ms`, `exit_code=0`) and emitted a valid `4.4 MB` PE x86-64 COFF object file containing `add.add` at `.text+0x00` (verified via `objdump -t`). Full `build-exe` / `test` timed out at 60s under the debug build (future follow-up).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs` (`MSVCP140.dll` wide-locale exports):**
   - Added `CTYPE_WCHAR_ID`, `COLLATE_WCHAR_ID`, and `CTYPE_WCHAR_FACET_OBJ` (initialized in `ensure_singletons()`).
   - Added `wchar_ctype_mask` (ASCII table fast path for `< 0x80`, Unicode `char` classification for `>= 0x80` so Latin-1 code points like `É` classify accurately) and `wchar_to_lower_bmp`.
   - Implemented and exported:
     - `?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z`
     - `?id@?$ctype@_W@std@@2V0locale@2@A`
     - `?id@?$collate@_W@std@@2V0locale@2@A`
     - `?is@?$ctype@_W@std@@QEBA_NF_W@Z`
     - `?tolower@?$ctype@_W@std@@QEBA_W_W@Z`
     - `?tolower@?$ctype@_W@std@@QEBAPEB_WPEA_WPEB_W@Z`
     - `_Wcscoll`
     - `_Wcsxfrm`
   - Extended `classify_and_lookup_cover_expected_wave2_exports` and added `wide_ctype_and_wcscoll_and_wcsxfrm_work` (including Latin-1 `É`/`é`, range lowercasing, ordering, and bounded transform copy).
2. **`crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs` (uniform clear-frame capture retry):**
   - Added `last_captured_non_uniform: AtomicBool` to `WglBridgeState` (reset in `configure_capture_and_auto_close` and `reset_capture_and_auto_close`, updated alongside `last_captured` after `write_capture_atomic`).
   - Updated `should_capture_before_swap` to keep retrying when `prev_capture_non_black.is_some() && !prev_capture_non_uniform`, so apps that clear early frames to a solid non-black background automatically capture once real UI content is drawn.
   - Updated `entry514_wgl_capture_trigger_and_idle_wait_close_policy` to test the non-black uniform retry case.

## Official Archives and Binaries

All files were downloaded into `/tmp/al_test_736/` (outside the repo).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `tracy.zip` | `30,786,096` B | `1fd17683dc6b3abe9fab5c61fb9a65d1b752ba642eab4c47fa4096bac9ef6443` | `wolfpld/tracy` `v0.15.1` (BSD-3-Clause) |
| `RenderDoc_1.47_64.zip` | `101,729,763` B | `b51712e58d40066b34ca30c7869d15f72e4b5c001b2d92232f6783a636d5a3c1` | `renderdoc.org/stable/1.47/` (MIT) |
| `puttygen.exe` | `1,011,856` B | `caa8870591712c44dcc76a639ae6723c62167eab6c4f1cb436b3a05d61741302` | `the.earth.li/~sgtatham/putty/0.85/w64/` (MIT) |
| `zig-x86_64-windows-0.17.1.zip` | `100,343,666` B | `b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e` | `ziglang.org/download/0.17.1/` (MIT) |

### Key Extracted Binaries

| Binary | Size | SHA-256 | Linux HLE Coverage |
| :--- | :---: | :--- | :---: |
| `tracy-profiler.exe` | `49,399,808` B | `6d385df12b11c2e6ee28033aa2b9a1eae6b631d3afffc7a12f86988cde47962f` | `504/504` (`unresolved=0`) |
| `tracy-import-chrome.exe` | `13,950,464` B | `3ddf09278cf9365a86bd7a7d9b306415fa3b1564b24cbbdb00b116cde993831a` | `152/152` (`unresolved=0`) |
| `tracy-update.exe` | `14,035,968` B | `33ab91c62fdacc40fc6cc2dedf3bda8ed012ae905da1d67878a5ff9188feb4b9` | `228/228` (`unresolved=0`) |
| `tracy-csvexport.exe` | `13,888,512` B | `1c24b96bfab585c9aedb7311075a6922e3cb06f7604f5a379cfa8537eadbb6b8` | `144/144` (`unresolved=0`) |
| `renderdoccmd.exe` | `577,312` B | `25ea19261594486fc5ece4322b4e923df36842f059854a4279a01db2bc1734ad` | `185/201` (+ side-by-side `renderdoc.dll`) |
| `renderdoc.dll` | `27,706,656` B | `a81e3f5fda89039886f34ed6d34b6718a399cb230204d43011d90687c4da4726` | `408/410` (`unresolved=2`: `_malloc_base`, `_free_base`) |
| `qrenderdoc.exe` | `13,700,896` B | `787e3c60c4777ae46cd6c9847be49599ba5c083c554d102502b080c03d5c2f14` | `141/3465` (`MSVCP140.dll` `32/32`, up from `133/3465`) |
| `puttygen.exe` | `1,011,856` B | `caa8870591712c44dcc76a639ae6723c62167eab6c4f1cb436b3a05d61741302` | `186/186` (`unresolved=0`) |
| `zig.exe` | `190,087,680` B | `8d6f248cdb0fc2ecd5e17c5282ef3f8a4b614beac12e6d27d12462cde59fe56b` | `345/345` (`unresolved=0`) |

## Live Run Results

All passing runs recorded `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

| Workload | Exit | HLE Calls | Wall | Result |
| :--- | :---: | :---: | :---: | :--- |
| `tracy-profiler.exe --capture --max-frames 4` (WSLg) | `0` | `17,662` | `2567.41ms` | `1650x960`, `1,584,000` non-black px, full UI + icons + modal verified via PNG |
| `tracy-import-chrome.exe sample.json sample.tracy` | `0` | `1,137` | `240.73ms` | Emitted valid `387 B` `.tracy` trace |
| `tracy-update.exe -4 sample.tracy sample_z.tracy` | `0` | `254` | `216.24ms` | Recompressed trace to `390 B` |
| `tracy-csvexport.exe sample.tracy` | `0` | `723` | `227.12ms` | Exported exact CSV rows (`RenderScene`, `MainLoop`, `PhysicsStep`) |
| `renderdoccmd.exe version` | `0` | `8,041` | `687.93ms` | `renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd` |
| `renderdoccmd.exe --help` | `0` | `8,535` | `3898.97ms` | Full CLI usage output |
| `renderdoccmd.exe vulkanlayer --help` | `0` | `8,376` | `2434.34ms` | Subcommand usage output |
| `renderdoccmd.exe convert --list-formats` | `0` | `8,402` | `603.16ms` | Listed `rdc`, `chrome.json`, `xml`, `zip.xml` |
| `puttygen.exe --capture --max-frames 20` (WSLg) | `1` | `2,216` | `391.43ms` | `706x548`, `386,829` non-black px, full Win32 dialog verified via PNG |
| `zig.exe version` | `0` | `815` | `7505.16ms` | `0.17.1` |
| `zig.exe env` | `0` | - | - | Printed VFS paths and `x86_64-windows` target |
| `zig.exe fmt --check badfmt.zig` | `1` | `838` | `2314.75ms` | Flagged unformatted Zig source file |
| `zig.exe ast-check badfmt.zig` | `0` | `821` | `2242.21ms` | Parsed and checked AST cleanly |
| `zig.exe build-obj add.zig -femit-bin=add.obj` | `0` | `4,044,221` | `19619.42ms` | Emitted valid `4.4 MB` PE x86-64 COFF object with `add.add` |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `58.22s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`577 passed; 0 failed; 0 ignored; 11.22s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.07s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`5m 39s`).
- `xtask policy --root D:\AnotherLayer-wt-736` and `xtask devlog-check --root D:\AnotherLayer-wt-736`: run and verified below.
