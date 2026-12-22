# Entry 0560: Wave 57 Battle-Tested C/C++ Compatibility (dav1d AV1, Nuklear D3D11, libFLAC, simdjson, Lua 5.4)

Date: 2026-12-22
Branch: `entry560-m12-m13-wave57-av1-nuklear-flac-simdjson-lua` (base `233a7cb`)

## Summary

Wave 57 cross-compiled and tested five established, permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `videolan/dav1d` (BSD-2) decoding a real 12-frame 640x360 AV1 IVF stream (encoded via host `ffmpeg` `libaom-av1`), converting planar YUV420 to BGRA, and presenting decoded frames in a Win32 GDI window via `StretchDIBits`
- `Immediate-Mode-UI/Nuklear` (MIT/Public Domain) official `demo/d3d11/main.c` with `overview.c` and `calculator.c` rendering native Nuklear UI widgets and font atlas over Win32 + Direct3D 11
- `xiph/flac` (BSD-3) `libFLAC` 1.5.0 encoding and decoding a stereo 48 kHz 16-bit PCM signal in memory with bit-exact verification, submitting decoded PCM via WinMM `waveOut`, and drawing dual-channel waveforms plus 24 log-spaced DFT spectrum bars in a Win32 GDI window
- `simdjson/simdjson` (Apache-2.0) official C++17 single-header parser exercising AVX2 (`haswell`) DOM and On-Demand APIs, UTF-8 strings, nested objects/arrays, 64-bit numbers, and malformed JSON error diagnostics
- `lua/lua` 5.4.7 (MIT) C scripting engine exercising `setjmp`/`longjmp` protected error handling (`pcall`/`xpcall`), coroutines, metatables, weak-table garbage collection, integer/bitwise math, string patterns, and file I/O

Testing official `libFLAC` surfaced 1 missing Win64 CRT import (`api-ms-win-crt-filesystem-l1-1-0.dll!_wrename`). It was implemented as a sandboxed, path-validated pure-Rust handler under `ucrtbase.dll` / `msvcrt.dll` in `crates/al-hle/src/win64_os_ext/cli_batch21_ext.rs` and registered in `crates/al-runtime/src/linux64_exec/symbol_table.rs`, backed by a headless-CI-safe unit test. All 10 standard desktop and audio regressions were re-verified against the rebuilt `al-run`.

## Wave 57 Results

All new repositories were cloned and cross-compiled with `zig cc` / `zig c++` 0.15.2 (`-target x86_64-windows-gnu`) strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w57/`. Cached `Nuklear` and `Lua 5.4.7` sources from `w44` were reused.

| App (Upstream Commit / Version) | License | Backend / Stack | Result | Capture SHA-256 | Notes |
|---|---|---|---|---|---|
| `av1_viewer.exe` (`videolan/dav1d` `4c9e8c6`, C-only 8-bit) | BSD-2 | Win32 GDI (`StretchDIBits`) + `dav1d` | PASS (`exit_code=0`, 12/12 frames) | `8d7b35c621a27323` | 640x360 AV1 (`30642` bytes, `hash=0x21e5f11b`); `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `wall=1057.26ms` |
| `nuklear_dx11.exe` (`Immediate-Mode-UI/Nuklear` `915127a`) | MIT / PD | Win32 + Direct3D 11 (`demo/d3d11/main.c`) | PASS (`exit_code=0`, 7/7 presents) | `115e9c61a96d2db0` | `blits=7`, `quad_fallbacks=0`, `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `wall=427.72ms` |
| `flac_waveform_viewer.exe` (`xiph/flac` `59fa340`, v1.5.0) | BSD-3 | Win32 GDI + WinMM `waveOut` + `libFLAC` | PASS (`exit_code=0`, 24000/24000 frames) | `fa26be144b6e7f92` | `96000` -> `24024` B (`4.00x`), `mismatches=0`, `error=0`, `winmm=1`, `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `wall=775.59ms` |
| `simdjson_test.exe` (`simdjson/simdjson` `3964a5a`) | Apache-2.0 | Win64 console (C++17 single-header) | PASS (`exit_code=0`) | n/a | Active impl: `haswell (Intel/AMD AVX2)`; `dom=OK`, `ondemand=OK`, `sum=360`, `utf8_len=19`, `bad_caught=3/3`, `hle_errors=0`, `unresolved=0`, `wall=135.92ms` |
| `lua54_test.exe` (`lua/lua` `1ab3208`, v5.4.7) | MIT | Win64 console (C runtime) | PASS (`exit_code=0`) | n/a | `pcall=OK`, `coro=OK`, `meta=OK`, `gc=31.0KB`, `math=OK`, `str=OK`, `io=OK`, `hle_errors=0`, `unresolved=0`, `wall=145.11ms` |

### Visual Inspection Notes

All three graphical captures were inspected directly:

- `av1_viewer.png` shows decoded AV1 frame 11 (`00:00:00.458`, `11`) with crisp vertical RGB/CMY color bars, a smooth diagonal rainbow strip, a checkerboard region, and the dark bottom status bar reading `dav1d AV1 640x360 | Decoded 12/12 frames | 30642 bytes | hash=0x21e5f11b | GDI StretchDIBits`.
- `nuklear_dx11.png` shows the official Nuklear Direct3D 11 `Overview` window over the dark slate-blue D3D11 background with sharp bitmap-atlas text, `MENU`, `ADVANCED` toggle, slider, `check` box, and collapsible sections (`Window`, `Widgets`, `Chart`, `Popup`, `Layout`, `Input`).
- `flac_waveform_viewer.png` shows the top summary banner (`libFLAC 1.5.0 | 48kHz 2ch 16-bit | 96000 -> 24024 B (4.00x) | mismatches=0 | waveOut=OK`), smooth blue Left channel (`440 Hz + 880 Hz`) and orange Right channel (`554 Hz + 1320 Hz`) waveforms, and 24 log-spaced DFT spectrum bars with clear harmonic peaks.

## Runtime & HLE Fixes

Running official `xiph/flac` (`libFLAC` with `win_utf8_io.c`) reported 1 unresolved PE64 import: `api-ms-win-crt-filesystem-l1-1-0.dll!_wrename`.

- `crates/al-hle/src/win64_os_ext/cli_batch21_ext.rs`:
  - Added `hle_crt_wrename(oldname, newname)` under `ucrtbase.dll` / `msvcrt.dll` (also reachable via the `api-ms-win-crt-filesystem-l1-1-0.dll` API-set forwarder). Both UTF-16 paths are validated as non-null guest pointers, bounded-read, and resolved strictly inside the sandboxed `VfsRouter` before calling `std::fs::rename`.
  - Added headless-CI-safe unit test `entry560_crt_wrename_works_inside_sandbox_vfs` holding `lock_global_os_ext_for_test()`.
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`:
  - Registered `("ucrtbase.dll", "_wrename")` in the pre-emit HLE catalog alongside the existing `cli_batch21_ext` entries.

No changes were made to `Cargo.toml` or `Cargo.lock` (0 external crates).

## Standard 10 Desktop & Audio Regressions

Re-ran using the rebuilt `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 56 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 56 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `59dd4698cc329ad8` | `hle_errors=0`, `live_com_leaked=0`, `wall=1427.04ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 01s`)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.03s`)
- `cargo test -p al-hle --lib -q`: PASS (`1033 passed; 0 failed; 1 ignored`, `11.18s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: PASS (`1135 files scanned`)
- `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
