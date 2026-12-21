# Entry 0549: M12+M13 Wave 52 (LVGL v9.2 Widgets GDI, Mbed-TLS 3.6, xz 5.6, spdlog + jsoncpp MT, SoLoud Audio + `_controlfp`, `_futime64`, `SleepConditionVariableCS` Exit Fix)

Date: 2026-12-21
Branch: `entry549-m12-m13-wave52-lvgl-mbedtls-xz-spdlog-soloud` (base `a00922e`)

## Summary

Wave 52 built and verified five established, permissive C/C++ Win64 suites under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), visually inspected every captured GUI PNG via `read_file`, fixed two missing UCRT imports (`_controlfp`, `_futime64`) and one real `al-runtime` post-exit worker-thread segfault (`SleepConditionVariableCS`), and re-verified 10/10 standard desktop and audio regressions. All five Wave 52 binaries resolved every import cleanly (`unresolved=0`), executed with zero HLE errors (`hle_errors=0`) and zero leaked COM objects (`live_com_leaked=0`):

- **Official `lvgl/lvgl` v9.2.3 (MIT, rev `933b235`)**:
  - Compiled 192 C source files (`src/` software renderer, widgets, Montserrat 12-28 fonts, `src/osal/lv_os.c`, `src/osal/lv_os_none.c`, and `demos/widgets/` with assets) into `lvgl_widgets_gdi.exe` (`1280x720` XRGB8888 rendered directly into a Win32 GDI 32-bit top-down `DIBSection`).
  - Captured and visually inspected both **Tab 0 (Profile)** (`sha256=c5831d57de3022fe`, `flushes=8 painted=8 non_bg=95086 fb_hash=0x9a3a1fa50f980f8a`, `wall=2995.62ms`) and **Tab 1 (Analytics)** (`sha256=4edf73ba2949c024`, `flushes=6 painted=8 non_bg=270358 fb_hash=0x128ecc47fb7d6715`, `wall=2947.22ms`): crisp anti-aliased Montserrat typography, circular avatar portrait, rounded shadowed cards, buttons, text inputs, dropdown, slider, switches, gradient area line chart, and grouped bar chart (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).
- **Official `Mbed-TLS/mbedtls` 3.6 LTS (Apache-2.0, rev `7405a0a`)**:
  - Compiled 105 C library files (`mbedtls/library/*.c`) into `mbedtls_crypto_test.exe` using a minimal `mbedtls_w52_config.h` (electing Apache-2.0, no generated error/feature tables required).
  - Passed 114/114 checks covering Windows CSPRNG (`BCryptGenRandom` and `CryptAcquireContextA`/`CryptGenRandom` distinctness and entropy spread), `CTR_DRBG` seeded from platform entropy poll, FIPS 180-4 SHA-256 and SHA-512 plus 64 KB chunked streaming equality, RFC 4231 HMAC-SHA256 test cases 1 and 2, NIST AES-256-GCM plus 4 KB random roundtrip and ciphertext/AAD/tag tamper rejection, ECDSA P-256 key generation, signing, verification, tamper rejection, and DER public-key roundtrip, and ECDH P-256 shared-secret agreement (`exit_code=0`, `hle_calls=18904`, `hle_errors=0`, `live_com_leaked=0`, `wall=101.25ms`).
- **Official `tukaani-project/xz` 5.6.4 (0BSD, rev `52a2cb5`)**:
  - Compiled 99 C files from `src/liblzma`, `src/common/tuklib_*.c`, and `src/xz/*.c` (strictly excluding `lib/` LGPL `getopt_long`; using MinGW-w64 headers directly) with `MYTHREAD_VISTA` into `xz.exe`.
  - Caught missing `api-ms-win-crt-time-l1-1-0.dll!_futime64`, then caught a real 100%-reproducible post-`crt_exit` SIGSEGV (`rc=139`, `hle_calls=1,340,308`, `wall=2258.96ms`) in `al-run` caused by `hle_sleep_condition_variable_cs` failing to check `process_exit_code_if_exited(&env)`.
  - After both fixes, all 11 invocations passed cleanly with `hle_errors=0` and `live_com_leaked=0`: `--version` (`xz (XZ Utils) 5.6.4 liblzma 5.6.4`, `exit_code=0`, `wall=73.33ms`), `-1` (`180408` B, `-t` `0`, `-d` `0`, `cmp -s OK`, `wall=77.86-147.35ms`), `-6` (`179764` B, `-t` `0`, `-d` `0`, `cmp -s OK`, `wall=72.84-144.11ms`), `-T2 -6` multithreaded compression (`179764` B, `-t` `0`, `-d` `0`, `cmp -s OK`, `wall=74.26-144.00ms`), and corrupt-archive rejection (`-t payload_corrupt.xz`, expected `exit_code=1`, `wall=85.15ms`, `hle_calls=74`).
- **Official `gabime/spdlog` (MIT, rev `c8143c8`) + `open-source-parsers/jsoncpp` (MIT, rev `93acc7b`)**:
  - Compiled `spdlog_jsoncpp_mt.exe` (C++17) using `spdlog::init_thread_pool(8192, 2)`, `spdlog::async_logger`, and `spdlog::sinks::rotating_file_sink_mt` (14 KB max file size, 6 max files).
  - Spawned 4 `std::thread` workers writing 50 structured JSON log lines each (200 entries with nested objects, arrays, escaped quotes/backslashes, and FNV-1a checksums), flushed and shut down cleanly, rotated across 3 `.jsonl` files, re-parsed every line strictly with `jsoncpp`, and verified malformed JSON rejection (`files=3 parsed=200 unique=200 dup=0 bad_json=0 bad_csum=0 checks=7 fail=0`, `exit_code=0`, `hle_calls=49687`, `hle_errors=0`, `live_com_leaked=0`, `wall=374.75ms`).
- **Official `jarikomppa/soloud` (Zlib, rev `e82fd32`, speech synth Public Domain/CC0)**:
  - Compiled 33 source files (`src/core`, `audiosource/wav`, `audiosource/speech`, `biquadresonantfilter`, `echofilter`, plus `null`, `winmm`, and `wasapi` backends) into `soloud_audio_test.exe`.
  - Caught missing `api-ms-win-crt-runtime-l1-1-0.dll!_controlfp`. After adding `hle_controlfp` in `al-hle`, all 18/18 checks passed: deterministic `NULLDRIVER` DSP mixing of WAV + Klatt speech, lowpass `BiquadResonantFilter` + `EchoFilter` energy change and decaying echo tail after `stopAll()`, live `WINMM` init/mix/teardown (`winmm_rc=0 winmm_voices=2`), and live `WASAPI` init/mix/teardown (`wasapi_rc=0 wasapi_voices=1`, `rms_dry=0.1396 rms_filt=0.1813 rms_tail=0.0601`, `exit_code=0`, `hle_calls=1831`, `hle_errors=0`, `live_com_leaked=0`, `wall=322.85ms`).

## Root Causes & Runtime Fixes

- **`crates/al-hle/src/win64_os_ext/gui_apps_batch7.rs`**:
  - Added `ucrtbase.dll!_controlfp` (covering `api-ms-win-crt-runtime-l1-1-0.dll!_controlfp`) sharing a thread-local FP control word (`FPU_CONTROL_WORD`) initialized to `DEFAULT_FPU_CONTROL_WORD` with `hle_controlfp_s`, so mask updates apply accurately and queries reflect the current control word.
  - Extended the existing headless-CI-safe unit test in `gui_apps_batch7::tests` to verify read, masked update, cross-visibility with `_controlfp_s`, and restoration of the thread-local word.
- **`crates/al-runtime/src/linux64_exec.rs` and `crates/al-runtime/src/linux64_exec/symbol_table.rs`**:
  - Added `msvcrt.dll` / `ucrtbase.dll!_futime64` (`hle_crt_futime64`) updating real host file access and modification timestamps via `FileTimes` on the open CRT descriptor in `env.crt_fds`, with safe `checked_add` / `checked_sub` Unix-second conversion and `EBADF`/`EINVAL` validation.
  - Registered `("ucrtbase.dll", "_controlfp")` in the pre-emit HLE catalog in `symbol_table.rs`.
  - Fixed `hle_sleep_condition_variable_cs` to check `process_exit_code_if_exited(&env)` both before and after waiting and invoke `exit_current_guest_thread(code)` after dropping `env`/`cs_arc`, matching `hle_sleep_condition_variable_srw`. Previously, after `crt_exit`, `xz.exe`'s idle worker thread spun `1.35M` times inside `SleepConditionVariableCS(..., INFINITE)` (RVA `0xfab7`) until image teardown unmapped its `.text` page and triggered SIGSEGV (`139`).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/gui_apps_batch7.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`
- `docs/devlog/entries/0549_m12_m13_wave52_lvgl_mbedtls_xz_spdlog_soloud.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 52 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- |
| `lvgl_widgets_gdi.exe` (`--tab 0`) | LVGL v9.2.3 (`933b235`, MIT) C + Win32 GDI | `1280x720` | `2995.62ms` | `c5831d57de3022fe` | PASS (Profile tab, `flushes=8 painted=8 non_bg=95086`) |
| `lvgl_widgets_gdi.exe` (`--tab 1`) | LVGL v9.2.3 (`933b235`, MIT) C + Win32 GDI | `1280x720` | `2947.22ms` | `4edf73ba2949c024` | PASS (Analytics tab, `flushes=6 painted=8 non_bg=270358`) |
| `mbedtls_crypto_test.exe` | Mbed-TLS 3.6 (`7405a0a`, Apache-2.0) C | console | `101.25ms` | N/A | PASS (`checks=114 fail=0`, BCrypt/CryptGenRandom/GCM/ECDSA/ECDH) |
| `xz.exe` (11 runs) | xz 5.6.4 (`52a2cb5`, 0BSD) C + Win32 threads | console | `72.84-147.35ms` | N/A | PASS (`-1`, `-6`, `-T2 -6`, `cmp -s OK`, corrupt reject `rc=1`) |
| `spdlog_jsoncpp_mt.exe` | spdlog (`c8143c8`, MIT) + jsoncpp (`93acc7b`, MIT) C++17 | console | `374.75ms` | N/A | PASS (`files=3 parsed=200 unique=200 bad_json=0 bad_csum=0`) |
| `soloud_audio_test.exe` | SoLoud (`e82fd32`, Zlib) C++17 + Null/WinMM/WASAPI | console | `322.85ms` | N/A | PASS (`checks=18 fail=0`, `winmm_rc=0`, `wasapi_rc=0`) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-51). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-51). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=522.51ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-51). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-51). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=526.15ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-51). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=702.35ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-51). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=330.64ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-51). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=607.74ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-51). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=693.45ms`, `sha256=9d71ea49252b3a4c` (visually inspected via `read_file`: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=333.88ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1025` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- Wave 52 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w52`): `1.1G`
- Disk usage: WSL `/` `90G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.4G` free)
